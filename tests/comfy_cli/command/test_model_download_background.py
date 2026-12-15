"""`comfy model download --background` + the download-status / downloads /
download-cancel poll verbs.

Covers the four things that are easy to get wrong and impossible to notice
without a test: state reconciliation against a dead worker, the fail-fast
guarantee (nothing detaches until resolution has succeeded), progress-callback
accounting through the real transfer loop, and the envelope shapes agents parse.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
import typer

from comfy_cli import download_state, file_utils
from comfy_cli.command.models import models
from comfy_cli.file_utils import DownloadException, _download_file_httpx, download_file
from comfy_cli.output import Renderer, set_renderer
from comfy_cli.output.renderer import OutputMode


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Point ``models.get_workspace()`` at a per-test directory."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.setattr(models, "get_workspace", lambda: ws)
    return ws


@pytest.fixture
def json_renderer(capsys):
    """Install a JSON-mode renderer and return a reader for the emitted envelope."""
    set_renderer(Renderer(mode=OutputMode.JSON, version="test"))

    def read_envelope() -> dict:
        out = capsys.readouterr().out.strip().splitlines()
        assert out, "no envelope was written to stdout"
        return json.loads(out[-1])

    return read_envelope


def _state(**overrides) -> download_state.DownloadState:
    """A fresh DownloadState with any field overridden."""
    fields = {"url": "https://example.com/m.safetensors", "dest": "/tmp/m.safetensors"}
    fields.update(overrides)
    state = download_state.new(url=fields.pop("url"), dest=fields.pop("dest"))
    for key, value in fields.items():
        setattr(state, key, value)
    return state


# ---------------------------------------------------------------------------
# 1. state persistence
# ---------------------------------------------------------------------------


class TestStatePersistence:
    def test_round_trip(self, workspace):
        state = _state(total_bytes=100, completed_bytes=40, status="downloading", pid=1234)
        download_state.write(workspace, state)

        loaded = download_state.read(workspace, state.id)
        assert loaded is not None
        assert loaded.schema == "download-state/1"
        assert (loaded.total_bytes, loaded.completed_bytes, loaded.status, loaded.pid) == (100, 40, "downloading", 1234)

    def test_write_is_atomic_and_leaves_no_tmp_files(self, workspace):
        state = _state()
        path = download_state.write(workspace, state)
        state.completed_bytes = 999
        download_state.write(workspace, state)

        leftovers = [p.name for p in path.parent.iterdir() if p.suffix == ".tmp" or ".tmp" in p.name]
        assert leftovers == []
        assert json.loads(path.read_text())["completed_bytes"] == 999

    def test_read_missing_returns_none(self, workspace):
        assert download_state.read(workspace, "deadbeefcafe") is None

    def test_read_tolerates_unknown_keys(self, workspace):
        state = _state()
        path = download_state.write(workspace, state)
        data = json.loads(path.read_text())
        data["invented_by_a_future_version"] = True
        path.write_text(json.dumps(data))

        assert download_state.read(workspace, state.id) is not None

    def test_read_rejects_corrupt_json(self, workspace):
        state = _state()
        path = download_state.write(workspace, state)
        path.write_text("{not json")
        assert download_state.read(workspace, state.id) is None

    @pytest.mark.parametrize("bad_id", ["../../etc/passwd", "a/b", "", "x" * 65])
    def test_unsafe_ids_are_rejected(self, workspace, bad_id):
        with pytest.raises(ValueError):
            download_state.state_path(workspace, bad_id)
        # read() swallows the rejection rather than exploding on a user-typed id.
        assert download_state.read(workspace, bad_id) is None

    def test_list_all_is_newest_first(self, workspace):
        old = _state(started_at="2020-01-01T00:00:00+00:00")
        new = _state(started_at="2030-01-01T00:00:00+00:00")
        # write() stamps updated_at but leaves started_at alone.
        download_state.write(workspace, old)
        download_state.write(workspace, new)

        assert [s.id for s in download_state.list_all(workspace)] == [new.id, old.id]

    def test_list_all_on_missing_dir(self, tmp_path):
        assert download_state.list_all(tmp_path / "nope") == []


# ---------------------------------------------------------------------------
# 1.5 retention: prune() is the only thing that removes a record
# ---------------------------------------------------------------------------

_OLD_S = download_state.PRUNE_MAX_AGE_S + 3600


def _stamp(seconds_ago: float, base: datetime | None = None) -> str:
    return ((base or datetime.now(timezone.utc)) - timedelta(seconds=seconds_ago)).isoformat(timespec="seconds")


def _record(workspace, *, status="completed", age_s=0.0, dest=None, base=None):
    """Persist a state file with an exact age.

    Written by hand rather than through ``write()``, which stamps ``updated_at``
    with *now* and so can't produce the stale records prune is about.

    ``base`` fixes the instant the age is measured from. A caller writing several
    records whose *relative* order matters must pass one, because ``_stamp`` has
    one-second resolution: without it each record is aged from its own ``now``,
    so a loop that crosses a wall-clock second gives two records the same
    ``started_at``, and ``_sort_key`` then falls through to the random id.
    """
    dest = Path(dest) if dest is not None else workspace / "m.safetensors"
    state = download_state.new(url="https://example.com/m.safetensors", dest=str(dest))
    state.status = status
    state.started_at = state.updated_at = _stamp(age_s, base)
    path = download_state.state_path(workspace, state.id)
    path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    return state


def _make_partial(dest: Path) -> Path:
    """A ``.part`` sibling shaped exactly like the ones the downloader mkstemps."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.parent / f"{dest.name}.ab3d9f01.part"
    partial.write_bytes(b"partial bytes")
    assert file_utils.partial_paths_for(dest) == [partial], "test fixture is not shaped like a real .part"
    return partial


def _ids_on_disk(workspace) -> set[str]:
    return {p.stem for p in download_state.state_dir(workspace).glob("*.json")}


class TestPrune:
    def test_stale_terminal_record_is_removed(self, workspace):
        state = _record(workspace, status="completed", age_s=_OLD_S)

        assert download_state.prune(workspace) == 1
        assert download_state.read(workspace, state.id) is None

    def test_fresh_terminal_record_is_kept(self, workspace):
        state = _record(workspace, status="completed", age_s=3600)

        assert download_state.prune(workspace) == 0
        assert download_state.read(workspace, state.id) is not None

    @pytest.mark.parametrize("status", ["starting", "downloading"])
    def test_in_flight_records_are_never_removed_at_any_age(self, workspace, status):
        """An active worker still owns its record — age says nothing about that."""
        state = _record(workspace, status=status, age_s=_OLD_S * 100)

        assert download_state.prune(workspace) == 0
        assert download_state.read(workspace, state.id) is not None

    @pytest.mark.parametrize("status", ["failed", "cancelled"])
    def test_a_partial_pins_a_failed_or_cancelled_record(self, workspace, status):
        """Those bytes are on disk and this record is the only handle on them."""
        dest = workspace / "models" / "m.safetensors"
        state = _record(workspace, status=status, age_s=_OLD_S, dest=dest)
        partial = _make_partial(dest)

        assert download_state.prune(workspace) == 0
        assert download_state.read(workspace, state.id) is not None

        # Once the disk is reclaimed there is nothing left to point at.
        partial.unlink()
        assert download_state.prune(workspace) == 1
        assert download_state.read(workspace, state.id) is None

    @pytest.mark.parametrize("status", ["failed", "cancelled"])
    def test_a_tagged_partial_pins_a_failed_or_cancelled_record(self, workspace, status):
        """A background worker streams into a temp tagged with its download id, so
        prune's pin check has to find *that* shape — not just the legacy untagged
        one — or it would evict a record whose gigabytes are still on disk."""
        dest = workspace / "models" / "m.safetensors"
        state = _record(workspace, status=status, age_s=_OLD_S, dest=dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tagged = dest.parent / f"{dest.name}.{state.id}.ab3d9f01.part"
        tagged.write_bytes(b"partial bytes")
        # The fixture is only meaningful if the untagged matcher would have missed it.
        assert file_utils.partial_paths_for(dest) == []
        assert file_utils.partial_paths_for(dest, tag=state.id) == [tagged]

        assert download_state.prune(workspace) == 0
        assert download_state.read(workspace, state.id) is not None

        tagged.unlink()
        assert download_state.prune(workspace) == 1
        assert download_state.read(workspace, state.id) is None

    def test_a_partial_does_not_pin_a_completed_record(self, workspace):
        """The carve-out is about unreclaimed bytes; a completed download's are
        at `dest`, and any leftover `.part` is unrelated debris."""
        dest = workspace / "models" / "m.safetensors"
        state = _record(workspace, status="completed", age_s=_OLD_S, dest=dest)
        partial = _make_partial(dest)

        assert download_state.prune(workspace) == 1
        assert download_state.read(workspace, state.id) is None
        assert partial.exists(), "prune must not touch the user's bytes"

    def test_the_cap_keeps_the_newest_records_and_evicts_oldest_first(self, workspace):
        cap = download_state.PRUNE_MAX_TERMINAL_RECORDS
        # One base for every record: this test asserts the exact kept set at the
        # cap boundary, so the records on either side of it must not be able to
        # tie on `started_at`.
        base = datetime.now(timezone.utc)
        # All well inside the 7-day window, so only the cap can remove them.
        states = [_record(workspace, status="completed", age_s=i, base=base) for i in range(cap + 5)]
        newest = {s.id for s in states[:cap]}

        assert download_state.prune(workspace) == 5
        assert _ids_on_disk(workspace) == newest
        assert len(download_state.list_all(workspace)) == cap

    def test_the_cap_ignores_in_flight_records(self, workspace):
        cap = download_state.PRUNE_MAX_TERMINAL_RECORDS
        terminal = [_record(workspace, status="completed", age_s=i) for i in range(cap)]
        active = [_record(workspace, status="downloading", age_s=1000 + i) for i in range(5)]

        assert download_state.prune(workspace) == 0
        assert _ids_on_disk(workspace) == {s.id for s in terminal + active}

    def test_the_cap_overrides_the_partial_carve_out(self, workspace):
        """The cap is what makes the directory bounded rather than merely
        self-expiring, so unlike the age rule it applies unconditionally."""
        cap = download_state.PRUNE_MAX_TERMINAL_RECORDS
        dest = workspace / "models" / "m.safetensors"
        _make_partial(dest)
        oldest = _record(workspace, status="failed", age_s=10_000, dest=dest)
        [_record(workspace, status="completed", age_s=i) for i in range(cap)]

        assert download_state.prune(workspace) == 1
        assert download_state.read(workspace, oldest.id) is None

    def test_companion_log_and_cancel_files_go_with_the_record(self, workspace):
        state = _record(workspace, status="completed", age_s=_OLD_S)
        log = download_state.log_path(workspace, state.id)
        log.write_text("worker output")
        cancel = download_state.cancel_path(workspace, state.id)
        cancel.touch()

        assert download_state.prune(workspace) == 1
        assert not log.exists()
        assert not cancel.exists()

    def test_a_corrupt_file_is_left_alone(self, workspace):
        """`read_path` reads it as absent, so prune has no status to judge it by
        and must not guess — deleting unparseable state is not its job."""
        path = download_state.state_path(workspace, "deadbeefcafe")
        path.write_text("{not json")

        assert download_state.prune(workspace) == 0
        assert path.exists()

    def test_a_garbage_timestamp_is_not_treated_as_ancient(self, workspace):
        state = _record(workspace, status="completed", age_s=_OLD_S)
        path = download_state.state_path(workspace, state.id)
        data = json.loads(path.read_text())
        data["updated_at"] = "not a timestamp"
        path.write_text(json.dumps(data))

        assert download_state.prune(workspace) == 0
        assert path.exists()

    def test_missing_state_dir_is_a_no_op(self, tmp_path):
        assert download_state.prune(tmp_path / "nope") == 0

    def test_an_undeletable_record_is_a_silent_no_op(self, workspace, monkeypatch):
        """A read-only state directory must never raise into a download."""
        state = _record(workspace, status="completed", age_s=_OLD_S)

        def refuse(*args, **kwargs):
            raise OSError("Read-only file system")

        monkeypatch.setattr(Path, "unlink", refuse)

        assert download_state.prune(workspace) == 0
        assert download_state.read(workspace, state.id) is not None

    def test_a_raising_claim_sweep_never_escapes_prune(self, workspace, monkeypatch):
        """`prune` documents every step as best effort, and the claim sweep runs
        before the try block that used to be the only thing delivering that.
        `_sweep_claims` guards its own directory walk, but resolving the shared
        claims directory is an `mkdir`, and its record and lock calls can raise.
        """

        def boom(*_args, **_kwargs):
            raise OSError("Read-only file system")

        monkeypatch.setattr(download_state, "_sweep_claims", boom)
        state = _record(workspace, status="completed", age_s=_OLD_S)

        # Does not raise, and the records pass still runs.
        assert download_state.prune(workspace) == 1
        assert download_state.read(workspace, state.id) is None

    def test_a_failing_prune_never_blocks_a_submit(self, workspace, monkeypatch, json_renderer):
        _record(workspace, status="completed", age_s=_OLD_S)
        monkeypatch.setattr(Path, "unlink", lambda *a, **k: (_ for _ in ()).throw(OSError("Read-only file system")))
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path="models/loras",
            filename="m.safetensors",
            background=True,
        )

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["status"] == "starting"

    def test_an_exploding_prune_never_blocks_a_submit(self, workspace, monkeypatch, json_renderer):
        """Belt and braces for the call site: even a non-OSError out of prune."""

        def boom(_workspace):
            raise RuntimeError("prune blew up")

        monkeypatch.setattr(download_state, "prune", boom)
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path="models/loras",
            filename="m.safetensors",
            background=True,
        )

        assert json_renderer()["ok"] is True

    def test_submit_prunes(self, workspace, monkeypatch, json_renderer):
        calls = []
        monkeypatch.setattr(download_state, "prune", lambda ws: calls.append(ws))
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path="models/loras",
            filename="m.safetensors",
            background=True,
        )

        assert calls == [workspace]
        # The record submit just wrote must survive its own prune.
        assert download_state.read(workspace, json_renderer()["data"]["download_id"]) is not None

    def test_downloads_prunes_before_listing(self, workspace, monkeypatch, json_renderer):
        stale = _record(workspace, status="completed", age_s=_OLD_S)
        fresh = _record(workspace, status="completed", age_s=60)
        calls = []
        real_prune = download_state.prune
        monkeypatch.setattr(download_state, "prune", lambda ws: (calls.append(ws), real_prune(ws))[1])

        models.downloads(None)

        assert calls == [workspace]
        listed = {row["id"] for row in json_renderer()["data"]["downloads"]}
        assert listed == {fresh.id}
        assert download_state.read(workspace, stale.id) is None


# ---------------------------------------------------------------------------
# 2. reconciliation matrix: (pid alive|dead) x (size==total | size<total | total unknown)
# ---------------------------------------------------------------------------


class TestReconcile:
    @staticmethod
    def _with_dest(tmp_path, size: int) -> Path:
        dest = tmp_path / "model.safetensors"
        dest.write_bytes(b"x" * size)
        return dest

    @pytest.mark.parametrize(
        ("total", "size", "expected"),
        [
            (100, 100, "downloading"),  # complete but the worker hasn't said so yet
            (100, 40, "downloading"),
            (None, 40, "downloading"),
        ],
    )
    def test_pid_alive_keeps_status(self, tmp_path, total, size, expected):
        dest = self._with_dest(tmp_path, size)
        state = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=total, completed_bytes=0)

        fresh = download_state.reconcile(state, pid_alive=lambda pid: True)

        assert fresh.status == expected
        # A live stat() always wins over the last value the worker persisted.
        assert fresh.completed_bytes == size

    def test_pid_dead_and_size_equals_total_is_completed(self, tmp_path):
        dest = self._with_dest(tmp_path, 100)
        state = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=100)

        fresh = download_state.reconcile(state, pid_alive=lambda pid: False)

        assert (fresh.status, fresh.completed_bytes, fresh.error) == ("completed", 100, None)

    def test_pid_dead_and_size_exceeds_total_is_completed(self, tmp_path):
        """A server that under-reports Content-Length must not read as a failure."""
        dest = self._with_dest(tmp_path, 120)
        state = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=100)

        assert download_state.reconcile(state, pid_alive=lambda pid: False).status == "completed"

    def test_pid_dead_and_size_below_total_is_failed(self, tmp_path):
        dest = self._with_dest(tmp_path, 40)
        state = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=100)

        fresh = download_state.reconcile(state, pid_alive=lambda pid: False)

        assert fresh.status == "failed"
        assert "worker died" in fresh.error

    def test_pid_dead_and_total_unknown_is_failed(self, tmp_path):
        """Without a total there is no evidence the transfer finished."""
        dest = self._with_dest(tmp_path, 40)
        state = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=None)

        fresh = download_state.reconcile(state, pid_alive=lambda pid: False)

        assert fresh.status == "failed"

    def test_pid_dead_and_dest_missing_is_failed(self, tmp_path):
        state = _state(dest=str(tmp_path / "never-written"), status="downloading", pid=4242, total_bytes=0)

        assert download_state.reconcile(state, pid_alive=lambda pid: False).status == "failed"

    def test_starting_with_dead_pid_is_failed(self, tmp_path):
        """A worker that died before its first write is still a dead worker."""
        state = _state(dest=str(tmp_path / "nothing"), status="starting", pid=4242)

        assert download_state.reconcile(state, pid_alive=lambda pid: False).status == "failed"

    @pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
    def test_terminal_statuses_are_never_rewritten(self, tmp_path, status):
        dest = self._with_dest(tmp_path, 10)
        state = _state(dest=str(dest), status=status, pid=4242, total_bytes=100)

        assert download_state.reconcile(state, pid_alive=lambda pid: False).status == status

    def test_cancelled_does_not_adopt_a_stale_dest_size(self, tmp_path):
        """`download-cancel` removed the partial; an unrelated file reappearing at
        dest must not resurrect a byte count for a cancelled download."""
        dest = self._with_dest(tmp_path, 10)
        state = _state(dest=str(dest), status="cancelled", completed_bytes=0)

        assert download_state.reconcile(state, pid_alive=lambda pid: False).completed_bytes == 0

    def test_percent_is_none_without_a_total(self):
        assert download_state.percent(_state(total_bytes=None, completed_bytes=5)) is None
        assert download_state.percent(_state(total_bytes=0, completed_bytes=5)) is None
        assert download_state.percent(_state(total_bytes=200, completed_bytes=50)) == 25.0

    def test_percent_is_capped_at_100(self):
        assert download_state.percent(_state(total_bytes=100, completed_bytes=120)) == 100.0

    def test_elapsed_seconds_freezes_at_terminal(self):
        state = _state(
            status="completed",
            started_at="2024-01-01T00:00:00+00:00",
            updated_at="2024-01-01T00:00:30+00:00",
        )
        assert download_state.elapsed_seconds(state) == pytest.approx(30.0)

    def test_elapsed_seconds_tolerates_a_garbage_timestamp(self):
        assert download_state.elapsed_seconds(_state(started_at="not-a-date")) == 0.0


# ---------------------------------------------------------------------------
# 3. progress callback plumbing
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, chunks: list[bytes], *, total: int | None, status_code: int = 200):
        self.chunks = chunks
        self.status_code = status_code
        self.headers = {} if total is None else {"Content-Length": str(total)}

    def iter_bytes(self):
        yield from self.chunks

    def read(self):
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestProgressCallback:
    def test_counts_bytes_and_reports_the_total(self, tmp_path):
        seen: list[tuple[int, int | None]] = []
        response = _FakeResponse([b"aaaa", b"bb", b"cccccc"], total=12)

        with patch("httpx.stream", return_value=response):
            _download_file_httpx(
                "https://x/y", tmp_path / "out.bin", progress_callback=lambda c, t: seen.append((c, t))
            )

        # Fires once before the first chunk so `total_bytes` stops being null
        # as soon as the headers are read, then once per chunk.
        assert seen == [(0, 12), (4, 12), (6, 12), (12, 12)]
        assert (tmp_path / "out.bin").read_bytes() == b"aaaabbcccccc"

    def test_total_is_none_without_content_length(self, tmp_path):
        seen: list[tuple[int, int | None]] = []
        response = _FakeResponse([b"abc"], total=None)

        with patch("httpx.stream", return_value=response):
            _download_file_httpx(
                "https://x/y", tmp_path / "out.bin", progress_callback=lambda c, t: seen.append((c, t))
            )

        assert seen == [(0, None), (3, None)]

    def test_no_callback_is_fine(self, tmp_path):
        with patch("httpx.stream", return_value=_FakeResponse([b"abc"], total=3)):
            _download_file_httpx("https://x/y", tmp_path / "out.bin")
        assert (tmp_path / "out.bin").read_bytes() == b"abc"

    def test_a_raising_callback_never_breaks_the_download(self, tmp_path):
        def boom(completed, total):
            raise RuntimeError("disk full while persisting state")

        with patch("httpx.stream", return_value=_FakeResponse([b"abc"], total=3)):
            _download_file_httpx("https://x/y", tmp_path / "out.bin", progress_callback=boom)

        assert (tmp_path / "out.bin").read_bytes() == b"abc"

    def test_retry_resets_the_counter_when_the_partial_is_cleaned(self, tmp_path):
        """A retry deletes the partial file, so the observer must be told the
        count went back to zero rather than left holding a stale high-water mark."""
        seen: list[tuple[int, int | None]] = []
        attempts = {"n": 0}

        def stream(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return _FakeResponse([b"aaaa"], total=8)
            return _FakeResponse([b"bbbbbbbb"], total=8)

        original = _download_file_httpx

        def flaky(url, path, headers=None, *, state=None, progress_callback=None, part_tag=None):
            if attempts["n"] == 0:
                attempts["n"] = 1
                if state is not None:
                    state["file_opened"] = True
                path.write_bytes(b"aaaa")
                progress_callback(0, 8)
                progress_callback(4, 8)
                raise httpx.ReadTimeout("boom")
            return original(url, path, headers, state=state, progress_callback=progress_callback, part_tag=part_tag)

        with (
            patch("comfy_cli.file_utils._download_file_httpx", side_effect=flaky),
            patch("comfy_cli.file_utils.time.sleep"),
            patch("httpx.stream", side_effect=stream),
        ):
            download_file("https://x/y", tmp_path / "out.bin", progress_callback=lambda c, t: seen.append((c, t)))

        # (4, 8) from the doomed attempt, then the reset, then the clean run.
        assert (0, None) in seen
        assert seen.index((0, None)) > seen.index((4, 8))
        assert seen[-1] == (8, 8)

    def test_aria2_callback_is_fed_from_the_poll_loop(self):
        from comfy_cli.file_utils import _poll_aria2_download

        seen: list[tuple[int, int | None]] = []
        download = MagicMock()
        # total_length unknown -> known; completed_length advances; then complete.
        states = [(0, 0, False), (100, 40, False), (100, 100, True)]

        def update():
            total, completed, complete = states.pop(0)
            download.total_length = total
            download.completed_length = completed
            download.is_complete = complete
            download.has_failed = False
            download.is_removed = False

        download.update.side_effect = update

        with patch("time.sleep"):
            _poll_aria2_download(download, lambda c, t: seen.append((c, t)))

        assert (0, None) in seen  # size not yet known
        assert (40, 100) in seen
        assert seen[-1] == (100, 100)

    def test_ctrl_c_stops_the_daemon_side_aria2_transfer(self):
        """Ctrl-C has to reach *aria2c*, not just this process.

        With aria2 the bytes move inside the daemon, and the foreground
        `download_file` call passes a progress callback that never raises
        `DownloadCancelled` — so an interrupt lands here, in the poll loop, and
        nothing else would ever tell aria2c to stop. Walking away would leave the
        daemon writing to a destination whose *claim* the interrupted CLI has just
        withdrawn: the unguarded double-writer the claim exists to prevent, via
        the very keystroke `model_download_foreground_cancel` tells users to press.
        """
        from comfy_cli.file_utils import _poll_aria2_download

        download = MagicMock()
        download.total_length = 100
        download.completed_length = 10
        download.is_complete = False
        download.has_failed = False
        download.is_removed = False

        with patch("time.sleep", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                _poll_aria2_download(download)

        download.remove.assert_called_once_with(force=True, files=True)


class TestWorkerThrottle:
    def test_progress_writes_are_throttled_but_terminal_always_lands(self, workspace, monkeypatch, tmp_path):
        """~1 write/s while streaming; the completed transition is unconditional."""
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest), total_bytes=9)
        path = download_state.write(workspace, state)

        writes: list[int] = []
        real_write = download_state.write_path
        monkeypatch.setattr(
            download_state,
            "write_path",
            lambda p, s: (writes.append(s.completed_bytes), real_write(p, s))[1],
        )

        clock = {"t": 1000.0}
        monkeypatch.setattr(models.time, "monotonic", lambda: clock["t"])

        def fake_download_file(url, filepath, headers, downloader, progress_callback, part_tag=None):
            for completed, tick in [(3, 0.1), (6, 0.2), (9, 5.0)]:
                clock["t"] += tick
                progress_callback(completed, 9)
            dest.write_bytes(b"x" * 9)

        monkeypatch.setattr(models, "download_file", fake_download_file)
        models._download_worker(state_file=str(path))

        # The first callback always lands (it carries the just-learned total);
        # the one 0.2s behind it is dropped; the one 5s later lands again.
        assert writes.count(3) == 1
        assert writes.count(6) == 0
        assert writes.count(9) >= 1

        final = download_state.read(workspace, state.id)
        assert (final.status, final.completed_bytes, final.total_bytes) == ("completed", 9, 9)

    def test_worker_records_a_failure_with_a_friendly_message(self, workspace, monkeypatch, tmp_path):
        state = _state(dest=str(tmp_path / "m.safetensors"))
        path = download_state.write(workspace, state)

        def boom(*args, **kwargs):
            raise DownloadException("Failed to download file.\nFile not found on server (404)")

        monkeypatch.setattr(models, "download_file", boom)
        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        final = download_state.read(workspace, state.id)
        assert final.status == "failed"
        assert "404" in final.error

    def test_worker_writes_its_own_pid_on_startup(self, workspace, monkeypatch, tmp_path):
        state = _state(dest=str(tmp_path / "m.safetensors"), pid=None)
        path = download_state.write(workspace, state)

        recorded = {}

        def capture(url, filepath, headers, downloader, progress_callback, part_tag=None):
            recorded.update(download_state.read(workspace, state.id).to_dict())
            filepath.write_bytes(b"ok")

        monkeypatch.setattr(models, "download_file", capture)
        models._download_worker(state_file=str(path))

        assert recorded["pid"] == os.getpid()
        assert recorded["status"] == "downloading"

    def test_worker_exits_quietly_when_the_state_file_vanished(self, tmp_path):
        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(tmp_path / "gone.json"))

    def test_worker_rederives_auth_headers_from_config_not_state(self, workspace, monkeypatch, tmp_path):
        """The state file records *which* credential is needed, never the secret."""
        state = _state(
            url="https://civitai.com/api/download/models/1",
            dest=str(tmp_path / "m.safetensors"),
            needs_civitai_auth=True,
        )
        path = download_state.write(workspace, state)
        assert "Authorization" not in path.read_text()

        monkeypatch.setattr(models, "_civitai_headers", lambda: {"Authorization": "Bearer from-config"})
        seen = {}

        def capture(url, filepath, headers, downloader, progress_callback, part_tag=None):
            seen["headers"] = headers
            filepath.write_bytes(b"ok")

        monkeypatch.setattr(models, "download_file", capture)
        models._download_worker(state_file=str(path))

        assert seen["headers"] == {"Authorization": "Bearer from-config"}


class TestWorkerResultTelemetry:
    """The background worker records how its transfer ended (``model:download_finished``).

    Without it, an agent's `download --background` reads as ``ok`` the moment the
    worker spawns, and whether the model ever arrived is invisible to telemetry.
    """

    @pytest.fixture
    def events(self, monkeypatch):
        # Only this event: the poll verbs' own command events go through the same function.
        sent: list[tuple[str, dict]] = []

        def record(name, props=None, **kw):
            if name == "model:download_finished":
                sent.append((name, props))

        monkeypatch.setattr(models.tracking, "track_event", record)
        return sent

    def test_completed_transfer_reports_status_source_and_size(self, workspace, monkeypatch, tmp_path, events):
        dest = tmp_path / "m.safetensors"
        state = _state(url="https://huggingface.co/o/r/resolve/main/m.safetensors?token=secret", dest=str(dest))
        path = download_state.write(workspace, state)

        def fake_download_file(url, filepath, headers, downloader, progress_callback, part_tag=None):
            filepath.write_bytes(b"x" * 7)

        monkeypatch.setattr(models, "download_file", fake_download_file)
        models._download_worker(state_file=str(path))

        assert [name for name, _ in events] == ["model:download_finished"]
        props = events[0][1]
        assert props["status"] == "completed"
        assert props["source"] == "huggingface"
        assert props["completed_bytes"] == 7
        assert "error_type" not in props
        # Never the URL, its token, or the destination path.
        assert "secret" not in repr(props)
        assert str(dest) not in repr(props)

    def test_failed_transfer_reports_the_exception_class_not_the_message(
        self, workspace, monkeypatch, tmp_path, events
    ):
        state = _state(url="https://civitai.com/api/download/models/1", dest=str(tmp_path / "m.safetensors"))
        path = download_state.write(workspace, state)

        def boom(*args, **kwargs):
            raise DownloadException("File not found on server (404) at /home/someone/models")

        monkeypatch.setattr(models, "download_file", boom)
        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        assert len(events) == 1
        props = events[0][1]
        assert (props["status"], props["source"], props["error_type"]) == ("failed", "civitai", "DownloadException")
        assert "/home/someone" not in repr(props)

    def test_the_worker_never_reports_a_cancel(self, workspace, tmp_path, events):
        """`download-cancel` reports cancels; the worker usually dies to its SIGTERM first."""
        state = _state(dest=str(tmp_path / "m.safetensors"))
        path = download_state.write(workspace, state)
        download_state.cancel_marker_for(path).touch()

        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "cancelled"
        assert events == []

    def test_a_cooperative_mid_transfer_cancel_is_not_reported_by_the_worker(
        self, workspace, monkeypatch, tmp_path, events
    ):
        state = _state(dest=str(tmp_path / "m.safetensors"))
        path = download_state.write(workspace, state)

        def cancelled_mid_transfer(*args, **kwargs):
            raise file_utils.DownloadCancelled()

        monkeypatch.setattr(models, "download_file", cancelled_mid_transfer)
        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        assert events == []

    def test_an_already_terminal_record_sends_nothing(self, workspace, tmp_path, events):
        for status in ("cancelled", "completed", "failed"):
            state = _state(dest=str(tmp_path / f"{status}.safetensors"), status=status)
            path = download_state.write(workspace, state)
            with pytest.raises(typer.Exit):
                models._download_worker(state_file=str(path))
        assert events == []

    def test_download_cancel_reports_the_cancel_with_the_progress_it_reached(
        self, workspace, json_renderer, tmp_path, events
    ):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(
            dest=str(dest),
            status="downloading",
            downloader="aria2",
            pid=5150,
            pid_create_time=1.0,
            total_bytes=100,
            completed_bytes=10,
        )
        download_state.write(workspace, state)

        alive = [True, True, False]
        with patch.object(download_state, "is_worker_process", side_effect=lambda *a: alive.pop(0) if alive else False):
            with patch.object(download_state, "kill_worker", return_value=True):
                models.download_cancel(None, download_id=state.id)

        assert len(events) == 1
        name, props = events[0]
        assert name == "model:download_finished"
        assert (props["status"], props["reason"], props["downloader"]) == ("cancelled", "cancelled", "aria2")
        # The progress it reached, not the 0 written after the partial is removed.
        assert props["completed_bytes"] == 10
        assert props["seconds"] is not None
        assert str(dest) not in repr(props)

    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"status": "downloading", "kind": "foreground"}, id="dead-foreground"),
            pytest.param({"status": "failed"}, id="worker-failed-in-the-race"),
        ],
    )
    def test_download_cancel_does_not_report_a_download_it_did_not_end(
        self, workspace, json_renderer, tmp_path, events, overrides
    ):
        state = _state(dest=str(tmp_path / "m.safetensors"), pid=5150, pid_create_time=1.0, total_bytes=100)
        download_state.write(workspace, state)

        # The first read still sees a live background download; the re-reads after
        # stopping the worker see the overrides.
        real_read = download_state.read
        reads = {"n": 0}

        def read(ws, download_id):
            reads["n"] += 1
            record = real_read(ws, download_id)
            if reads["n"] > 1 and record is not None:
                for key, value in overrides.items():
                    setattr(record, key, value)
            return record

        with patch.object(download_state, "read", side_effect=read):
            with patch.object(download_state, "is_worker_process", return_value=False):
                with patch.object(download_state, "kill_worker", return_value=True):
                    models.download_cancel(None, download_id=state.id)

        assert events == []

    def test_download_cancel_reports_a_cancel_the_worker_acknowledged_first(
        self, workspace, json_renderer, tmp_path, events
    ):
        """The worker saw this invocation's sentinel and wrote `cancelled` before the re-read."""
        state = _state(dest=str(tmp_path / "m.safetensors"), status="starting", pid=None, total_bytes=100)
        download_state.write(workspace, state)

        real_read = download_state.read
        reads = {"n": 0}

        def read(ws, download_id):
            reads["n"] += 1
            record = real_read(ws, download_id)
            if reads["n"] > 1 and record is not None:
                record.status = "cancelled"
            return record

        with patch.object(download_state, "read", side_effect=read):
            models.download_cancel(None, download_id=state.id)

        assert [(p["status"], p["reason"]) for _, p in events] == [("cancelled", "cancelled")]

    def test_an_unknown_downloader_value_is_not_sent_verbatim(self, workspace, monkeypatch, tmp_path, events):
        state = _state(dest=str(tmp_path / "m.safetensors"), downloader="/home/someone/bin/curl")
        path = download_state.write(workspace, state)
        monkeypatch.setattr(models, "download_file", lambda url, filepath, *a, **kw: filepath.write_bytes(b"ok"))

        models._download_worker(state_file=str(path))

        assert events[0][1]["downloader"] == "other"

    def test_a_telemetry_failure_never_changes_the_result(self, workspace, monkeypatch, tmp_path):
        def explode(*args, **kwargs):
            raise RuntimeError("telemetry down")

        monkeypatch.setattr(models.tracking, "track_event", explode)
        state = _state(dest=str(tmp_path / "m.safetensors"))
        path = download_state.write(workspace, state)
        monkeypatch.setattr(models, "download_file", lambda url, filepath, *a, **kw: filepath.write_bytes(b"ok"))

        models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "completed"


class TestWorkerCredentialScoping:
    """A state file is data on disk; `needs_*_auth` and `url` can disagree.

    Whoever can write one must not be able to aim the user's bearer token at a
    host of their choosing.
    """

    @pytest.mark.parametrize(
        "url",
        [
            "https://attacker.example/m.safetensors",
            "https://civitai.com.attacker.example/m.safetensors",
            "https://notcivitai.com/m.safetensors",
        ],
    )
    def test_civitai_token_is_withheld_from_a_foreign_host(self, monkeypatch, url):
        monkeypatch.setattr(models, "_civitai_headers", lambda: {"Authorization": "Bearer secret"})
        headers = models._worker_headers(_state(url=url, needs_civitai_auth=True))
        assert "Authorization" not in (headers or {})

    @pytest.mark.parametrize("url", ["https://civitai.com/x", "https://cdn.civitai.com/x", "https://civitai.red/x"])
    def test_civitai_token_is_sent_to_civitai(self, monkeypatch, url):
        monkeypatch.setattr(models, "_civitai_headers", lambda: {"Authorization": "Bearer secret"})
        assert models._worker_headers(_state(url=url, needs_civitai_auth=True))["Authorization"] == "Bearer secret"

    def test_hf_token_is_withheld_from_a_foreign_host(self, monkeypatch):
        monkeypatch.setattr(models, "_hf_headers", lambda: {"Authorization": "Bearer secret"})
        assert models._worker_headers(_state(url="https://attacker.example/m", needs_hf_auth=True)) is None

    @pytest.mark.parametrize("url", ["https://huggingface.co/x", "https://cdn-lfs.huggingface.co/x", "https://hf.co/x"])
    def test_hf_token_is_sent_to_hugging_face(self, monkeypatch, url):
        monkeypatch.setattr(models, "_hf_headers", lambda: {"Authorization": "Bearer secret"})
        assert models._worker_headers(_state(url=url, needs_hf_auth=True))["Authorization"] == "Bearer secret"

    @pytest.mark.parametrize(
        "url",
        [
            "https://huggingface.co./org/repo/resolve/main/m.safetensors",
            "https://www.huggingface.co./org/repo/resolve/main/m.safetensors",
            "https://hf.co./org/repo/resolve/main/m.safetensors",
        ],
    )
    def test_hf_token_is_sent_to_a_fully_qualified_hugging_face_host(self, monkeypatch, url):
        """A trailing-dot FQDN is the same host, and the foreground already said so.

        `is_huggingface_host` strips the dot, so `download()` resolves the file,
        decides a token is required and sets `needs_hf_auth`. This gate did not
        strip it, so `--background` dropped the header the foreground had just
        established was required and the transfer failed unauthorized against a
        repo the token could read -- while the same URL downloaded fine in the
        foreground, which goes through `hf_hub_download(repo_id=...)` and never
        looks at the host.
        """
        monkeypatch.setattr(models, "_hf_headers", lambda: {"Authorization": "Bearer secret"})
        assert models._worker_headers(_state(url=url, needs_hf_auth=True))["Authorization"] == "Bearer secret"


# ---------------------------------------------------------------------------
# 4. submit: fail fast, then detach
# ---------------------------------------------------------------------------


@pytest.fixture
def no_spawn(monkeypatch):
    """Assert nothing detaches, by making a spawn attempt an outright failure."""
    calls = []

    def spawn(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("a worker was spawned but resolution should have failed first")

    monkeypatch.setattr(models, "_spawn_download_worker", spawn)
    return calls


class TestSubmitFailsFast:
    def test_unknown_scheme_never_detaches(self, workspace, no_spawn, monkeypatch, capsys):
        """An unrecognized source can't resolve a filename; under skip_prompting
        `ui.prompt_input` returns "" and the empty-filename guard fires — as an
        `envelope/1` error, not a raw `DownloadException`."""
        monkeypatch.setattr(models.ui, "prompt_input", lambda *a, **k: k.get("default", ""))

        with pytest.raises(typer.Exit) as exc:
            models.download(None, url="ftp://example.com/model.safetensors", background=True)

        assert exc.value.exit_code == 1
        assert "Could not determine a filename" in capsys.readouterr().out

    def test_destination_exists_never_detaches(self, workspace, no_spawn, monkeypatch, capsys):
        dest = workspace / "models" / "loras" / "already.safetensors"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"already here")
        monkeypatch.setattr(models.ui, "prompt_input", lambda *a, **k: k.get("default", ""))

        with pytest.raises(typer.Exit) as exc:
            models.download(
                None,
                url="https://example.com/already.safetensors",
                relative_path="models/loras",
                filename="already.safetensors",
                background=True,
            )

        assert exc.value.exit_code == 1
        assert "already exists" in capsys.readouterr().out

    def test_unresolvable_filename_under_skip_prompting_never_detaches(self, workspace, no_spawn, monkeypatch, capsys):
        monkeypatch.setattr(models.ui, "prompt_input", lambda *a, **k: k.get("default", ""))

        with pytest.raises(typer.Exit) as exc:
            models.download(None, url="https://example.com/", background=True)

        assert exc.value.exit_code == 1
        assert "Could not determine a filename" in capsys.readouterr().out

    def test_missing_hf_token_never_detaches(self, workspace, no_spawn, monkeypatch, capsys):
        monkeypatch.setattr(models, "check_unauthorized", lambda url, headers: True)
        monkeypatch.setattr(models.config_manager, "get_or_override", lambda *a, **k: None)

        with pytest.raises(typer.Exit) as exc:
            models.download(
                None,
                url="https://huggingface.co/org/repo/resolve/main/model.safetensors",
                relative_path="models/loras",
                filename="model.safetensors",
                background=True,
            )

        assert exc.value.exit_code == 1
        assert "Hugging Face API token" in capsys.readouterr().out


class TestSubmitRefusesAClaimedDestination:
    """A destination already claimed by a *live* background download is refused.

    `local_filepath.exists()` cannot catch this: a background transfer streams
    into a `.part` sibling and only renames onto `dest` at the very end, so the
    destination is absent for the whole transfer and a second submission would
    otherwise sail through, stream a full second copy, and silently overwrite the
    first at rename time.
    """

    DEST = ("models/loras", "m.safetensors")

    def _dest(self, workspace) -> Path:
        return workspace / self.DEST[0] / self.DEST[1]

    def _download(self, **kwargs):
        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path=self.DEST[0],
            filename=self.DEST[1],
            **kwargs,
        )

    def test_a_second_submission_is_refused(self, workspace, no_spawn, json_renderer):
        """The classic double-submit: a live worker owns the destination."""
        live = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234, total_bytes=4096)
        download_state.write(workspace, live)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download(background=True)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["ok"] is False
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == live.id
        assert env["error"]["details"]["status"] == "downloading"
        assert env["error"]["details"]["path"] == str(self._dest(workspace))
        # The refusal is read-only: the in-flight record is left exactly as it was.
        assert download_state.read(workspace, live.id).status == "downloading"
        assert len(download_state.list_all(workspace)) == 1

    def test_a_pidless_starting_record_still_blocks(self, workspace, no_spawn, json_renderer):
        """The regression test for reconcile-vs-`worker_alive`.

        A just-submitted download sits in `starting` with no pid for up to
        STARTUP_GRACE_S while its worker's interpreter boots, and `worker_alive`
        reports False for a pidless record — so a `worker_alive` predicate would
        wave through exactly the near-simultaneous double-submit this guard is
        for. `_state()` stamps `started_at` now, i.e. inside the grace window.
        """
        live = _state(dest=str(self._dest(workspace)), status="starting", pid=None)
        download_state.write(workspace, live)

        with pytest.raises(typer.Exit) as exc:
            self._download(background=True)

        assert exc.value.exit_code == 1
        assert json_renderer()["error"]["code"] == "model_download_in_flight"

    def test_a_dead_workers_record_self_clears(self, workspace, monkeypatch, json_renderer):
        """A SIGKILLed worker's stale record must never wedge the path: the scan
        reconciles first, so the record demotes to `failed` and the submit runs."""
        stale = _state(dest=str(self._dest(workspace)), status="downloading", pid=4242, total_bytes=4096)
        download_state.write(workspace, stale)
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        with patch("comfy_cli.utils.is_running", return_value=False):
            self._download(background=True)

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["download_id"] != stale.id
        # ...and the demotion was persisted, not merely computed in memory.
        assert download_state.read(workspace, stale.id).status == "failed"

    def test_a_live_download_to_another_destination_does_not_block(self, workspace, monkeypatch, json_renderer):
        other = _state(dest=str(workspace / "models" / "loras" / "other.safetensors"), status="downloading", pid=1234)
        download_state.write(workspace, other)
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        with patch("comfy_cli.utils.is_running", return_value=True):
            self._download(background=True)

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["dest"] == str(self._dest(workspace))

    def test_an_unnormalized_relative_path_does_not_slip_past(self, workspace, no_spawn, json_renderer):
        """`--relative-path` is only `expanduser`-ed, never rejected for `..`, so
        both sides of the comparison have to be normalized or a caller could
        spell the same destination differently and defeat the guard."""
        live = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234)
        download_state.write(workspace, live)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit):
                models.download(
                    None,
                    url="https://example.com/m.safetensors",
                    relative_path="models/loras/../loras",
                    filename=self.DEST[1],
                    background=True,
                )

        assert json_renderer()["error"]["details"]["download_id"] == live.id

    def test_an_unreadable_state_directory_does_not_break_the_download(self, workspace, monkeypatch, json_renderer):
        """The scan is advisory. It is now on the foreground path too, which never
        read the state directory before, so a failure there must degrade to the
        pre-guard behavior rather than become a traceback."""
        monkeypatch.setattr(download_state, "list_all", MagicMock(side_effect=OSError("state dir is not readable")))
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        self._download(background=True)

        assert json_renderer()["ok"] is True

    def test_a_foreground_download_is_refused_too(self, workspace, monkeypatch, json_renderer):
        """The guard sits before the `--background` split, so a foreground
        transfer into a claimed destination is refused before any bytes move."""
        live = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234)
        download_state.write(workspace, live)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download()

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == live.id

    def test_a_live_transfer_beats_the_exists_check(self, workspace, no_spawn, json_renderer):
        """`--downloader aria2` writes straight to the destination (it owns its
        own `.aria2` resume file), so a live aria2 transfer makes `exists()` true.
        Ordered the other way the caller would get `model_file_exists` and its
        hint to "remove the existing file" — advice that deletes the output a
        running worker is still writing."""
        dest = self._dest(workspace)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"partial aria2 output")
        live = _state(dest=str(dest), status="downloading", pid=1234, downloader="aria2", total_bytes=4096)
        download_state.write(workspace, live)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download(background=True)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == live.id
        # ...and the bytes the live worker is still writing were not implicated.
        assert dest.exists()

    def test_a_record_for_another_destination_is_not_reconciled(self, workspace, monkeypatch, json_renderer):
        """The scan filters by destination *before* reconciling.

        `_reconciled` persists a status correction, so reconciling every record
        would make a plain `comfy model download` rewrite bookkeeping for
        unrelated downloads — off `list_all`'s stale snapshot, so a worker that
        completes during the scan window could have its `completed` record
        overwritten with `failed`.
        """
        other = _state(dest=str(workspace / "models" / "loras" / "other.safetensors"), status="downloading", pid=4242)
        download_state.write(workspace, other)
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        # A dead worker: reconcile *would* demote this record to `failed`. It is
        # not this command's record to touch.
        with patch("comfy_cli.utils.is_running", return_value=False):
            self._download(background=True)

        assert json_renderer()["ok"] is True
        assert download_state.read(workspace, other.id).status == "downloading"

    def test_a_corrupt_record_does_not_break_the_download(self, workspace, monkeypatch, json_renderer):
        """The advisory scan has to degrade on a bad record, not traceback.

        Only `list_all` used to sit inside the `try`, so a record that tripped a
        lookup *inside* the loop — a tampered negative pid reaching
        `psutil.Process`, say — turned every `comfy model download` in the
        workspace, foreground included, into a bare traceback.
        """
        corrupt = _state(dest=str(self._dest(workspace)), status="downloading", pid=-1)
        download_state.write(workspace, corrupt)
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        self._download(background=True)

        assert json_renderer()["ok"] is True
        # No live worker can be behind a pid that cannot exist, so it demotes.
        assert download_state.read(workspace, corrupt.id).status == "failed"

    @pytest.mark.skipif(sys.platform == "win32", reason="symlink creation needs privileges on Windows")
    def test_a_symlinked_model_directory_is_the_same_destination(self, workspace, no_spawn, json_renderer):
        """ComfyUI model directories are routinely symlinks (`models/loras` at
        `/data/loras`) and get addressed both ways. A lexical normalization
        leaves the two spellings unequal, so both submissions would pass and
        their transfers would rename onto the same inode."""
        real_dir = workspace.parent / "data" / "loras"
        real_dir.mkdir(parents=True)
        link_dir = workspace / "models" / "loras"
        link_dir.parent.mkdir(parents=True, exist_ok=True)
        link_dir.symlink_to(real_dir, target_is_directory=True)

        # The live record names the resolved path; the submission names the link.
        live = _state(dest=str(real_dir / self.DEST[1]), status="downloading", pid=1234)
        download_state.write(workspace, live)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit):
                self._download(background=True)

        assert json_renderer()["error"]["details"]["download_id"] == live.id

    def test_a_claim_that_landed_first_wins_the_post_write_recheck(
        self, workspace, no_spawn, monkeypatch, json_renderer
    ):
        """The pre-flight scan is check-then-act: filename resolution and, for a
        Hugging Face url, a whole `check_unauthorized` round trip sit between it
        and the state write, so two near-simultaneous submissions can both pass
        it, both stream a full copy, and the later `os.replace` can silently
        overwrite the earlier. The record each one writes is its claim; the
        re-scan after that write is what turns two winners into one.

        Scope: this plants the competitor's claim *before* the re-scan, so the
        re-scan can see it. The interleaving where a competitor's write lands
        after our scan is not covered here because it is not covered by the code
        either — see `_submit_background_download`, which narrows that race
        rather than closing it.
        """
        dest = self._dest(workspace)
        competitor = _state(dest=str(dest), status="downloading", pid=1234)
        competitor.started_at = "2000-01-01T00:00:00+00:00"  # claimed first

        real_write = download_state.write
        planted: list = []

        def write_then_race(ws, state):
            path = real_write(ws, state)
            if not planted:
                # The competitor's claim lands in exactly the window between our
                # own claim and the re-check — the race this exists to lose.
                planted.append(real_write(ws, competitor))
            return path

        monkeypatch.setattr(download_state, "write", write_then_race)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download(background=True)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == competitor.id
        # The loser withdrew its own claim, so the destination is left owned by
        # exactly one record — a phantom would refuse every later submission.
        assert [s.id for s in download_state.list_all(workspace)] == [competitor.id]

    def test_a_claim_that_landed_second_does_not_take_the_destination(self, workspace, monkeypatch, json_renderer):
        """The other side of the same race: both racers compute `_claim_order`
        over the same two records, so the one that claimed first proceeds rather
        than both backing off and neither download happening."""
        dest = self._dest(workspace)
        latecomer = _state(dest=str(dest), status="starting", pid=None)
        latecomer.started_at = "2999-01-01T00:00:00+00:00"  # claimed second

        real_write = download_state.write
        planted: list = []

        def write_then_race(ws, state):
            path = real_write(ws, state)
            if not planted:
                planted.append(real_write(ws, latecomer))
            return path

        monkeypatch.setattr(download_state, "write", write_then_race)
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        self._download(background=True)

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["download_id"] != latecomer.id


def _reset_envelope() -> None:
    """Re-arm the JSON renderer: it emits at most one envelope per instance, and
    these tests submit more than once."""
    set_renderer(Renderer(mode=OutputMode.JSON, version="test"))


def _claims_root() -> Path:
    """The claims directory this test's isolation fixture points at, not created.

    Claims are host-global (comfy-cli#1095); `tests/conftest.py` redirects the
    directory into the test's tmp_path through the environment.
    """
    return Path(os.environ[download_state.CLAIMS_DIR_ENV]) / download_state.GLOBAL_CLAIMS_DIRNAME


def _squat_every_claims_directory(workspace) -> None:
    """Put a file where the shared claims directory and the workspace fallback go."""
    for squatter in (_claims_root(), download_state.workspace_claims_dir(workspace)):
        squatter.parent.mkdir(parents=True, exist_ok=True)
        squatter.write_text("not a directory", encoding="utf-8")


def _claim_files(workspace) -> list[Path]:
    """Every claim file in the claims directory. ``workspace`` is unused: kept so call sites read as before."""
    claims = _claims_root()
    return sorted(claims.glob("*.claim")) if claims.is_dir() else []


def _claim_owner(workspace) -> str | None:
    files = _claim_files(workspace)
    assert len(files) == 1, f"expected exactly one claim, found {[f.name for f in files]}"
    return download_state.read_claim(files[0])


def _plant_claim(path: Path, download_id: str, dest: str) -> None:
    """Stamp a claim payload the way a submitter does, holding no lock afterwards."""
    lock = download_state.lock_claim(path)
    assert lock is not None, f"the claim at {path} was already held"
    try:
        lock.write_payload(download_id, dest)
    finally:
        lock.release()


def _is_lockable(path: Path) -> bool:
    """True when nobody is holding the claim at ``path`` — i.e. nobody owns the destination."""
    lock = download_state.lock_claim(path)
    if lock is None:
        return False
    lock.release()
    return True


# The repo root, so a helper process started with `-c` can import `comfy_cli`
# without depending on how pytest was invoked.
_REPO_ROOT = str(Path(download_state.__file__).resolve().parents[1])

# Holds a real OS lock on a claim file in a *separate process*, which is the only
# way to prove the thing the held-lock design rests on: the lock, not the record
# it points at, is what says a destination is taken — and the kernel drops it
# when the holder dies.
_CLAIM_HOLDER_SCRIPT = """
import sys, time
sys.path.insert(0, sys.argv[1])
from comfy_cli import download_state
lock = download_state.lock_claim(sys.argv[2], blocking_timeout=20)
if lock is None:
    sys.stderr.write("could not take the lock\\n")
    sys.exit(1)
lock.write_payload(sys.argv[3], sys.argv[4], *sys.argv[5:6])
sys.stdout.write("held\\n")
sys.stdout.flush()
# Self-bounded: the parent kills this, but it must never outlive a crashed test.
time.sleep(120)
"""


# One real process submitting one background download, used by the cross-process
# race probe. Threads share a process, and a process-local mistake (a module
# global, a re-entrant guard) can make a threaded probe pass while the real
# thing — several `comfy model download --background` invocations — still races.
# Only separate processes exercise the kernel-level arbitration the lock is.
_RACE_SUBMIT_SCRIPT = """
import pathlib, sys, time
sys.path.insert(0, sys.argv[1])
from comfy_cli.command.models import models
root, ws, dest, ready, gate = (pathlib.Path(a) for a in sys.argv[1:6])
models.get_workspace = lambda: ws
models._spawn_download_worker = lambda state_file, log_file: 31337
(ready / str(__import__("os").getpid())).touch()
# Self-bounded: never outlive a crashed parent that will not open the gate.
deadline = time.monotonic() + 60
while not gate.exists():
    if time.monotonic() > deadline:
        sys.exit(4)
    time.sleep(0.001)
try:
    models._submit_background_download(
        url="https://example.com/m.safetensors",
        dest=dest,
        downloader="httpx",
        needs_civitai_auth=False,
        needs_hf_auth=False,
    )
except BaseException:
    sys.exit(3)
sys.exit(0)
"""


@contextlib.contextmanager
def _claim_holder_process(claim: Path, download_id: str, dest: str, state_file: Path | None = None):
    """Yield a live process holding the lock on ``claim``. Always reaped by pid.

    ``state_file``, when given, is stamped into the payload as the holder's
    record, the way a submitter in any workspace stamps it.
    """
    extra = [str(state_file)] if state_file is not None else []
    proc = subprocess.Popen(
        [sys.executable, "-c", _CLAIM_HOLDER_SCRIPT, _REPO_ROOT, str(claim), download_id, str(dest), *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        if (proc.stdout.readline() or "").strip() != "held":
            proc.kill()
            pytest.fail(f"the claim holder never took the lock: {proc.stderr.read()!r}")
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=30)
        proc.stdout.close()
        proc.stderr.close()


class TestAtomicDestinationClaim:
    """The held claim lock: holding it is what decides who owns a destination.

    The record-is-the-claim guard it replaces was check-then-act — a submitter
    wrote its record and then re-scanned for competitors — and a re-scan cannot
    see a record that has not landed yet. When A scanned before B wrote *and*
    `_claim_order` ranked B first, neither side withdrew and both streamed a full
    copy. An exclusive OS lock has no such window: the kernel hands it to exactly
    one caller, and — unlike the `O_EXCL` create that came between — it stays
    held for the transfer's lifetime, so ownership never has to be re-derived
    from a record that may read terminal while its worker is still running.
    """

    DEST = ("models/loras", "m.safetensors")

    def _dest(self, workspace) -> Path:
        return workspace / self.DEST[0] / self.DEST[1]

    def _submit(self, dest: Path) -> None:
        models._submit_background_download(
            url="https://example.com/m.safetensors",
            dest=dest,
            downloader="httpx",
            needs_civitai_auth=False,
            needs_hf_auth=False,
        )

    @staticmethod
    def _no_spawn(monkeypatch) -> None:
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

    def test_the_losing_interleaving_from_be_6664_yields_exactly_one_winner(
        self, workspace, monkeypatch, json_renderer
    ):
        """The deterministic repro: identical `started_at`, and the *second*
        submitter's id sorts first.

        Under the old guard this is the failing case, not an exotic one. B scans
        before A's record is visible (or ranks itself first once it is), so
        `_claim_order(B) < _claim_order(A)` lets B proceed while A never withdrew
        either — two live records, two full copies, one silently overwriting the
        other at rename time. The claim file settles it without either side
        having to see the other: A holds it, so B is refused *even though*
        `_claim_order` would have crowned B.
        """
        dest = self._dest(workspace)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        monkeypatch.setattr(download_state, "_now_iso", lambda: stamp)
        ids = iter(["bbbbbbbbbbbb", "aaaaaaaaaaaa"])
        monkeypatch.setattr(download_state, "new_id", lambda: next(ids))
        self._no_spawn(monkeypatch)

        self._submit(dest)
        assert json_renderer()["data"]["download_id"] == "bbbbbbbbbbbb"

        _reset_envelope()
        with pytest.raises(typer.Exit) as exc:
            self._submit(dest)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == "bbbbbbbbbbbb"
        # Exactly one survivor, and it is the one `_claim_order` ranks *second* —
        # the order no longer decides, the claim does.
        survivor = download_state.read(workspace, "bbbbbbbbbbbb")
        assert [s.id for s in download_state.list_all(workspace)] == ["bbbbbbbbbbbb"]
        refused_record = download_state.DownloadState(
            id="aaaaaaaaaaaa", url=survivor.url, dest=survivor.dest, started_at=survivor.started_at
        )
        assert models._claim_order(refused_record) < models._claim_order(survivor)
        assert _claim_owner(workspace) == "bbbbbbbbbbbb"

    def test_a_competitor_landing_inside_the_old_window_still_leaves_one_winner(
        self, workspace, monkeypatch, json_renderer
    ):
        """The reported double-download interleaving itself, driven deterministically.

        The old guard's window is `[our re-scan -> the competitor's write]`: a
        competitor whose record lands *after* we look is invisible to us, so our
        re-scan finds nothing and we proceed. Here the competitor is planted in
        exactly that window — after our re-scan, before our lock — with an
        identical `started_at` and a lexically smaller id, so `_claim_order`
        ranks it first and the old code's re-scan (which never saw it) could not
        have used that. The claim settles it instead.
        """
        dest = self._dest(workspace)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        monkeypatch.setattr(download_state, "_now_iso", lambda: stamp)
        monkeypatch.setattr(download_state, "new_id", lambda: "zzzzzzzzzzzz")
        self._no_spawn(monkeypatch)

        competitor = _state(id="aaaaaaaaaaaa", dest=str(dest), status="starting", pid=None)
        competitor.started_at = stamp
        real_lock = download_state.lock_claim
        planted: list = []

        def lock_claim(path, **kwargs):
            if not planted:
                # The window the old guard could only narrow: our re-scan has
                # already run and found nothing, and the competitor lands now —
                # record first, then its stamp on the claim.
                planted.append(True)
                download_state.write(workspace, competitor)
                _plant_claim(path, competitor.id, str(dest))
            return real_lock(path, **kwargs)

        monkeypatch.setattr(download_state, "lock_claim", lock_claim)

        with pytest.raises(typer.Exit) as exc:
            self._submit(dest)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == competitor.id
        # Exactly one active record and one claim, and the survivor is the
        # competitor *regardless* of `_claim_order`, which ranks it first here.
        assert [s.id for s in download_state.list_all(workspace)] == [competitor.id]
        assert _claim_owner(workspace) == competitor.id
        ours = download_state.DownloadState(id="zzzzzzzzzzzz", url="u", dest=str(dest), started_at=stamp)
        assert models._claim_order(competitor) < models._claim_order(ours)

    @pytest.mark.skipif(sys.platform == "win32", reason="inode identity is not reliable on Windows")
    def test_stealing_a_stale_claim_keeps_the_same_inode(self, workspace, monkeypatch, json_renderer):
        """The held-lock replacement for the old conditional stale-clear.

        Clearing a stale claim used to be unlink-then-re-create, and between
        those two steps another submitter could take a *live* claim at the same
        path — which the old code then had to avoid unlinking by re-reading the
        id it had just judged stale. There is no such window now: the steal is a
        rewrite of the payload on the descriptor we already hold the lock on. The
        inode is what the lock lives on, so the assertion that it never changes
        is the assertion that no competitor could have been holding a lock on a
        different file for this destination.
        """
        dest = self._dest(workspace)
        dead = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=4096)
        dead.started_at = _stamp(download_state.STARTUP_GRACE_S * 3)
        download_state.write(workspace, dead)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, dead.id, str(dest))
        before = claim.stat().st_ino
        self._no_spawn(monkeypatch)
        # `download` prunes on entry and the sweep would unlink this claim before
        # `_acquire_dest_claim` ever reaches it, so the steal under the lock —
        # the thing under test — would never run. The sweep has its own tests.
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)

        with patch("comfy_cli.utils.is_running", return_value=False):
            self._submit(dest)

        env = json_renderer()
        assert env["ok"] is True
        assert _claim_owner(workspace) == env["data"]["download_id"] != dead.id
        assert claim.stat().st_ino == before, "the claim was re-created rather than rewritten in place"

    @pytest.mark.parametrize("iteration", range(3))
    def test_twelve_simultaneous_submits_accept_exactly_one(self, workspace, monkeypatch, json_renderer, iteration):
        """The acceptance criterion for the submit race, run for real.

        Twelve threads into one destination with the spawn stubbed out. Repeated,
        because the failure mode this closes was probabilistic (2 of 3 runs at
        N=12) — a single green pass would prove very little.
        """
        dest = workspace / self.DEST[0] / f"race-{iteration}.safetensors"
        self._no_spawn(monkeypatch)

        accepted: list[str] = []
        refused: list[str] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(12)

        def submit() -> None:
            barrier.wait()
            try:
                self._submit(dest)
                accepted.append("ok")
            except typer.Exit as exit_:
                # The renderer emits one envelope per process, so the refusal is
                # read off the exception rather than off stdout. `_download_failure`
                # stashes the same message the user sees there.
                assert exit_.exit_code == 1
                refused.append(getattr(exit_, "comfy_error_message", ""))
            except BaseException as e:  # noqa: BLE001 - reported, not swallowed
                errors.append(e)

        threads = [threading.Thread(target=submit) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert len(accepted) == 1, f"{len(accepted)} submissions were accepted"
        assert len(refused) == 11
        assert all(str(dest) in message for message in refused), refused

        live = [s for s in download_state.list_all(workspace) if s.dest == str(dest)]
        assert len(live) == 1 and live[0].status in download_state.ACTIVE_STATUSES
        assert _claim_owner(workspace) == live[0].id

    def test_four_real_processes_racing_one_destination_accept_exactly_one(self, workspace, tmp_path):
        """The same acceptance criterion as the threaded probe, across real
        processes. Threads share a heap, so a threaded probe can pass on a guard
        that is only process-local; separate processes are what the kernel's lock
        actually arbitrates between, and what a user running several
        `comfy model download --background` commands actually produces."""
        dest = workspace / self.DEST[0] / "cross-process.safetensors"
        ready = tmp_path / "ready"
        ready.mkdir()
        gate = tmp_path / "gate"

        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _RACE_SUBMIT_SCRIPT,
                    _REPO_ROOT,
                    str(workspace),
                    str(dest),
                    str(ready),
                    str(gate),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(4)
        ]
        try:
            deadline = time.monotonic() + 120
            while len(list(ready.iterdir())) < len(procs):
                assert time.monotonic() < deadline, "the racers never came up"
                assert all(p.poll() is None for p in procs), "a racer died before the gate opened"
                time.sleep(0.02)
            gate.touch()
            codes = [p.wait(timeout=120) for p in procs]
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=30)
                proc.stderr.close()

        assert sorted(codes) == [0, 3, 3, 3], codes
        live = [s for s in download_state.list_all(workspace) if s.dest == str(dest)]
        assert len(live) == 1 and live[0].status in download_state.ACTIVE_STATUSES
        assert download_state.read_claim(download_state.claim_path(models._dest_key(dest))) == live[0].id

    def test_a_claim_left_by_a_killed_worker_is_taken_over(self, workspace, monkeypatch, json_renderer):
        """SIGKILL drops the lock in the kernel, so the claim file that is left on
        disk owns nothing. The next submitter locks it, finds a payload naming a
        record reconcile has already demoted, and stamps its own id in."""
        dest = self._dest(workspace)
        dead = _state(dest=str(dest), status="downloading", pid=4242, total_bytes=4096)
        dead.started_at = _stamp(download_state.STARTUP_GRACE_S * 3)
        download_state.write(workspace, dead)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, dead.id, str(dest))
        self._no_spawn(monkeypatch)

        with patch("comfy_cli.utils.is_running", return_value=False):
            self._submit(dest)

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["download_id"] != dead.id
        # The old record was demoted (persisted, not merely computed) and the
        # claim now names the new download rather than the dead one.
        assert download_state.read(workspace, dead.id).status == "failed"
        assert _claim_owner(workspace) == env["data"]["download_id"]

    def test_a_claim_whose_record_is_gone_is_stale(self, workspace, monkeypatch, json_renderer):
        """An orphan claim - its record pruned or deleted underneath it - must not
        wedge the destination forever. There is no download to point a user at."""
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, "deadbeefcafe", str(dest))
        self._no_spawn(monkeypatch)

        self._submit(dest)

        env = json_renderer()
        assert env["ok"] is True
        assert _claim_owner(workspace) == env["data"]["download_id"]

    @pytest.mark.parametrize(
        "payload",
        ["not json at all", "{", "[]", '{"dest": "/tmp/x"}', '{"download_id": "../../etc/passwd"}'],
        ids=["garbage", "truncated", "wrong-type", "no-id", "unsafe-id"],
    )
    def test_an_unreadable_claim_is_stale(self, workspace, monkeypatch, json_renderer, payload):
        """Every shape we cannot resolve to a download is treated as stale. The
        record is what proves liveness; a claim we cannot read proves nothing, and
        refusing on it would strand the destination with no way to clear it."""
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        claim.write_text(payload, encoding="utf-8")
        self._no_spawn(monkeypatch)

        self._submit(dest)

        assert json_renderer()["ok"] is True
        assert _claim_owner(workspace) is not None

    def test_a_held_claim_is_refused_on_the_first_attempt(self, workspace, monkeypatch, json_renderer):
        """A lock somebody else is holding gets no retry and no liveness check.

        The old code cleared a claim it judged stale and re-created it, so it
        needed exactly one retry and a distinct refusal for the second collision.
        Holding removes both: the lock being unavailable *is* the answer, so one
        attempt is all there is. That attempt carries a short blocking window,
        because non-owners (prune's sweep, another submit reading the payload)
        take the same lock for a moment and must not be mistaken for an owner.
        """
        dest = self._dest(workspace)
        rival_id = "cccccccccccc"
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, rival_id, str(dest))

        calls: list[int] = []

        def held(path, **kwargs):
            calls.append(kwargs.get("blocking_timeout", 0.0))
            return None

        monkeypatch.setattr(download_state, "lock_claim", held)
        self._no_spawn(monkeypatch)
        # Prune's claim sweep locks too; disabled so the count below is the
        # submit path's own attempts and nothing else.
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)

        with pytest.raises(typer.Exit) as exc:
            self._submit(dest)

        assert exc.value.exit_code == 1
        assert calls == [models.SUBMIT_CLAIM_LOCK_TIMEOUT_S], "a held lock must not be retried"
        env = json_renderer()
        # A distinct code, not `model_download_in_flight`: the holder's payload
        # did not resolve to a record, so the status/kind that code documents
        # could only have been invented.
        assert env["error"]["code"] == "model_download_claim_contested"
        assert env["error"]["details"]["download_id"] == rival_id
        # We withdrew our own record, so no phantom claim is left behind.
        assert download_state.list_all(workspace) == []

    @pytest.mark.parametrize("status", ["completed", "failed"])
    def test_a_held_claim_naming_a_finished_download_is_not_called_in_flight(
        self, workspace, monkeypatch, json_renderer, status
    ):
        """The lock and the payload are independent: a worker writes its result
        before it lets go, and a sweep can hold the lock over a long-finished id.
        "is already writing" would be false for a download that reads finished."""
        dest = self._dest(workspace)
        rival_id = "cccccccccccc"
        download_state.write(workspace, _state(id=rival_id, dest=str(dest), status=status))
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, rival_id, str(dest))
        monkeypatch.setattr(download_state, "lock_claim", lambda path, **kwargs: None)
        self._no_spawn(monkeypatch)
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)

        with pytest.raises(typer.Exit):
            self._submit(dest)

        env = json_renderer()
        assert env["error"]["code"] == "model_download_claim_contested"
        assert env["error"]["details"]["download_id"] == rival_id

    def test_a_momentarily_held_claim_is_waited_out(self, workspace, monkeypatch, json_renderer):
        """A non-owner (prune's sweep, a polling `downloads`) holding the lock for
        a moment is not a reason to refuse: the submit waits it out."""
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        blocker = download_state.lock_claim(claim)
        assert blocker is not None
        timer = threading.Timer(0.2, blocker.release)
        self._no_spawn(monkeypatch)
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)
        timer.start()
        try:
            self._submit(dest)
        finally:
            timer.cancel()
            blocker.release()

        assert json_renderer()["ok"] is True
        assert download_state.read_claim(claim) == _claim_owner(workspace)

    def test_the_spawn_gap_judgment_runs_with_the_lock_released(self, workspace, monkeypatch, json_renderer):
        """Judging a foreign payload means a record read, reconcile and a psutil
        query. A worker that owns the destination may be waiting on the lock to
        start, so none of that runs while the submit holds it."""
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, "dddddddddddd", str(dest))
        seen: list[bool] = []
        real = models._spawn_gap_holder

        def probe(holder_id, payload=None):
            seen.append(_is_lockable(claim))
            return real(holder_id, payload)

        monkeypatch.setattr(models, "_spawn_gap_holder", probe)
        self._no_spawn(monkeypatch)
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)

        self._submit(dest)

        assert seen == [True]
        assert json_renderer()["ok"] is True
        assert download_state.read_claim(claim) == _claim_owner(workspace)

    def test_a_claim_restamped_during_the_judgment_is_judged_again(self, workspace, monkeypatch, json_renderer):
        """The payload can change while it is judged unlocked. A fresh id is a
        fresh judgment — and here a live spawn-gap one, so we refuse."""
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, "dddddddddddd", str(dest))
        real = models._spawn_gap_holder
        live = _state(id="eeeeeeeeeeee", dest=str(dest))

        def probe(holder_id, payload=None):
            if holder_id == "dddddddddddd":
                download_state.write(workspace, live)
                _plant_claim(claim, live.id, str(dest))
            return real(holder_id, payload)

        monkeypatch.setattr(models, "_spawn_gap_holder", probe)
        self._no_spawn(monkeypatch)
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)

        with pytest.raises(typer.Exit):
            self._submit(dest)

        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert download_state.read_claim(claim) == live.id

    def test_an_unusable_claims_directory_degrades_to_the_advisory_guard(self, workspace, monkeypatch, json_renderer):
        """The claim is bookkeeping: a state dir we cannot write must not turn a
        download that used to work into an error. It falls back to the re-scan
        guard, which is exactly the behavior that shipped before this change."""
        dest = self._dest(workspace)
        monkeypatch.setattr(download_state, "claim_path", MagicMock(side_effect=OSError("read-only file system")))
        self._no_spawn(monkeypatch)

        self._submit(dest)
        assert json_renderer()["ok"] is True

        # ...and the advisory guard still refuses a live competitor.
        live = _state(dest=str(dest), status="downloading", pid=1234)
        live.started_at = "2000-01-01T00:00:00+00:00"
        download_state.write(workspace, live)
        _reset_envelope()
        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit):
                self._submit(dest)
        assert json_renderer()["error"]["code"] == "model_download_in_flight"

    def test_a_degraded_claim_is_reported_once(self, workspace, monkeypatch, json_renderer, caplog):
        """Degrading is right; degrading *silently* is not. The advisory guard
        re-scans rather than arbitrates, so on a filesystem that cannot lock
        every submit quietly gives up the atomicity this path exists for. Once
        per process, because it is a property of the filesystem, not of the run.
        """
        dest = self._dest(workspace)
        monkeypatch.setattr(models, "_claims_degraded_reported", False)
        monkeypatch.setattr(
            download_state,
            "lock_claim",
            MagicMock(side_effect=OSError(errno.EOPNOTSUPP, "Operation not supported")),
        )
        self._no_spawn(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=models.__name__):
            self._submit(dest)
        assert json_renderer()["ok"] is True

        warnings = [r for r in caplog.records if "atomic destination claims are unavailable" in r.message]
        assert len(warnings) == 1
        assert "does not support the exclusive lock" in warnings[0].getMessage()

        # A second submit on the same process stays quiet.
        caplog.clear()
        _reset_envelope()
        with caplog.at_level(logging.WARNING, logger=models.__name__):
            self._submit(workspace / self.DEST[0] / "other.safetensors")
        assert [r for r in caplog.records if "atomic destination claims" in r.message] == []

    def test_a_transient_claim_failure_is_reported_as_such(self, workspace, monkeypatch, json_renderer, caplog):
        """A read-only state dir is not a filesystem that cannot lock. Both
        degrade identically; only the wording differs, so the message does not
        send someone hunting a filesystem capability that is not the problem."""
        dest = self._dest(workspace)
        monkeypatch.setattr(models, "_claims_degraded_reported", False)
        monkeypatch.setattr(
            download_state,
            "lock_claim",
            MagicMock(side_effect=OSError(errno.EIO, "Input/output error")),
        )
        self._no_spawn(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=models.__name__):
            self._submit(dest)
        assert json_renderer()["ok"] is True

        warnings = [r for r in caplog.records if "atomic destination claims are unavailable" in r.message]
        assert len(warnings) == 1
        assert "the claim could not be locked" in warnings[0].getMessage()

    def test_a_failed_spawn_blanks_the_claim(self, workspace, monkeypatch, json_renderer):
        """No worker ever comes up to take the lock for this record, so the id we
        stamped names a download that will never run. Blanked rather than
        unlinked: the claim file is where the lock lives, and an empty payload
        resolves to nobody, which is the same thing every reader wanted."""
        dest = self._dest(workspace)

        def boom(state_file, log_file):
            raise OSError("fork: resource temporarily unavailable")

        monkeypatch.setattr(models, "_spawn_download_worker", boom)
        with pytest.raises(typer.Exit):
            self._submit(dest)

        assert json_renderer()["error"]["code"] == "download_worker_spawn_failed"
        claims = _claim_files(workspace)
        assert len(claims) == 1
        assert claims[0].read_bytes() == b""
        assert download_state.read_claim(claims[0]) is None
        assert _is_lockable(claims[0])

    def test_a_live_foreground_competitor_is_refused_before_any_claim_is_taken(
        self, workspace, monkeypatch, json_renderer
    ):
        """A foreground record holding no claim lock — written by an older
        version, or by a run degraded past its claim — is visible only to the
        advisory re-scan, which is exactly why that re-scan survives, and why it
        runs *before* the claim rather than after.
        Losing it here must leave no claim file behind: a claim taken and then
        abandoned would wedge the destination for everybody until it aged out."""
        dest = self._dest(workspace)
        foreground = _state(dest=str(dest), status="downloading", pid=1234, kind="foreground")
        foreground.started_at = "2000-01-01T00:00:00+00:00"
        download_state.write(workspace, foreground)
        self._no_spawn(monkeypatch)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit):
                self._submit(dest)

        assert json_renderer()["error"]["details"]["download_id"] == foreground.id
        assert _claim_files(workspace) == []
        assert [s.id for s in download_state.list_all(workspace)] == [foreground.id]

    def test_the_claims_directory_is_owner_only_and_invisible_to_the_verbs(self, workspace, monkeypatch, json_renderer):
        """It lives *inside* the state dir, so `downloads` (which globs `*.json`
        at the top level) never sees it and neither does the user."""
        dest = self._dest(workspace)
        self._no_spawn(monkeypatch)
        self._submit(dest)

        claims = _claims_root()
        assert claims.is_dir()
        assert len(download_state.list_all(workspace)) == 1
        if sys.platform != "win32":
            assert claims.stat().st_mode & 0o777 == download_state.STATE_DIR_MODE
            assert _claim_files(workspace)[0].stat().st_mode & 0o777 == download_state.STATE_FILE_MODE

    def test_the_claim_does_not_persist_the_url(self, workspace, monkeypatch, json_renderer):
        """A resolved download url can be presigned - a credential-shaped thing.
        The claim needs an id and a path, so that is all it carries."""
        dest = self._dest(workspace)
        self._no_spawn(monkeypatch)
        models._submit_background_download(
            url="https://example.com/m.safetensors?token=super-secret",
            dest=dest,
            downloader="httpx",
            needs_civitai_auth=False,
            needs_hf_auth=False,
        )

        body = _claim_files(workspace)[0].read_text(encoding="utf-8")
        assert "super-secret" not in body
        payload = json.loads(body)
        assert payload.keys() == {"download_id", "dest", "created_at", "state"}
        # The pointer names the record, so a reader in another workspace can find
        # it (comfy-cli#1095). It is a path, never a url.
        assert payload["state"] == str(download_state.state_path(workspace, payload["download_id"]))

    def test_a_cancelled_record_whose_worker_still_holds_the_lock_blocks(self, workspace, monkeypatch, json_renderer):
        """Finding 2, first leg: the record reads terminal while its worker runs.

        `download-cancel` writes `cancelled` even when `stop_worker` fails, so a
        record can say terminal while the worker is still running and still
        writing the destination. The derived guard then asked `worker_alive`,
        which needs the recorded pid *and* its start time to agree — and a start
        time that no longer matches (a recycled pid, a record written by an
        earlier run) answers "dead" for a process that is very much alive, so the
        destination was handed to a second transfer. The lock cannot be wrong
        about this: the worker is holding it. The holder is a real process here,
        because nothing about that can be faked with a record on disk.
        """
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        self._no_spawn(monkeypatch)

        with _claim_holder_process(claim, "eeeeeeeeeeee", str(dest)) as holder_proc:
            holder = _state(
                id="eeeeeeeeeeee",
                dest=str(dest),
                status="cancelled",
                pid=holder_proc.pid,
                pid_create_time=1.0,
            )
            download_state.write(workspace, holder)
            # Both halves of the derived liveness question answer "stale" here,
            # which is the whole point: this is the state in which the previous
            # design let a second transfer into the destination.
            assert download_state.reconcile(holder).is_terminal
            assert not download_state.worker_alive(holder)

            with pytest.raises(typer.Exit) as exc:
                self._submit(dest)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == holder.id
        assert env["error"]["details"]["status"] == "cancelled"
        # We withdrew our own record rather than stealing theirs.
        assert _claim_owner(workspace) == holder.id
        assert [s.id for s in download_state.list_all(workspace)] == [holder.id]

    def test_a_live_holder_blocks_even_when_its_record_cannot_be_read(self, workspace, monkeypatch, json_renderer):
        """Finding 2, second leg: the record the claim points at is unreadable.

        Deriving ownership meant resolving the payload's id to a record, so every
        way that read could come back empty — the record pruned, deleted, or
        transiently unreadable — was indistinguishable from "the download is
        gone" and cleared a claim whose worker was still transferring. Holding
        asks the kernel instead, and the kernel is not guessing.
        """
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        self._no_spawn(monkeypatch)

        with _claim_holder_process(claim, "eeeeeeeeeeee", str(dest)):
            assert download_state.read(workspace, "eeeeeeeeeeee") is None

            with pytest.raises(typer.Exit) as exc:
                self._submit(dest)

        assert exc.value.exit_code == 1
        env = json_renderer()
        # No record to quote a status or kind from, so the honest refusal is the
        # contested code rather than an in-flight one missing its fields.
        assert env["error"]["code"] == "model_download_claim_contested"
        assert env["error"]["details"]["download_id"] == "eeeeeeeeeeee"
        assert _claim_owner(workspace) == "eeeeeeeeeeee"
        assert download_state.list_all(workspace) == []

    @pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL has no Windows equivalent")
    def test_a_sigkilled_holder_frees_the_destination_with_no_grace_wait(self, workspace, monkeypatch, json_renderer):
        """The kernel drops a dead process's lock. Nothing has to sweep it, and
        nobody has to wait out `STARTUP_GRACE_S` — which the record deliberately
        sits inside here, so a grace wait would be visible as a refusal."""
        dest = self._dest(workspace)
        claim = download_state.claim_path(models._dest_key(dest))
        self._no_spawn(monkeypatch)

        with _claim_holder_process(claim, "ffffffffffff", str(dest)) as holder_proc:
            holder = _state(
                id="ffffffffffff",
                dest=str(dest),
                status="downloading",
                pid=holder_proc.pid,
                pid_create_time=download_state.process_create_time(holder_proc.pid),
                total_bytes=4096,
            )
            download_state.write(workspace, holder)
            assert not _is_lockable(claim), "the holder is not actually holding the lock"

            os.kill(holder_proc.pid, signal.SIGKILL)
            holder_proc.wait(timeout=30)

            started = time.monotonic()
            self._submit(dest)
            elapsed = time.monotonic() - started

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["download_id"] != holder.id
        assert _claim_owner(workspace) == env["data"]["download_id"]
        assert elapsed < download_state.STARTUP_GRACE_S / 2, f"the submit waited {elapsed:.1f}s"

    def test_a_submit_inside_another_submits_spawn_gap_is_refused(self, workspace, monkeypatch, json_renderer):
        """The one window a bare lock cannot arbitrate: between a submitter's
        release and its worker's lock nobody holds the claim. The payload closes
        it — an active record younger than the startup grace is a download whose
        worker has not booted yet, and the destination is its own."""
        dest = self._dest(workspace)
        starting = _state(dest=str(dest), status="starting", pid=None)
        download_state.write(workspace, starting)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, starting.id, str(dest))
        self._no_spawn(monkeypatch)

        with pytest.raises(typer.Exit) as exc:
            self._submit(dest)

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == starting.id
        assert _claim_owner(workspace) == starting.id
        assert [s.id for s in download_state.list_all(workspace)] == [starting.id]

    def test_a_spawn_gap_that_outlived_the_grace_is_stolen(self, workspace, monkeypatch, json_renderer):
        """Past the grace the arbitration stops: a download that is genuinely
        live holds the lock, so having got this far means it is not. Refusing on
        the payload alone here would be the derived-ownership guess this design
        replaced — and would wedge the destination of a submitter that died
        before it could spawn anything."""
        dest = self._dest(workspace)
        abandoned = _state(dest=str(dest), status="starting", pid=None)
        abandoned.started_at = _stamp(download_state.STARTUP_GRACE_S * 2)
        download_state.write(workspace, abandoned)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, abandoned.id, str(dest))
        self._no_spawn(monkeypatch)

        self._submit(dest)

        env = json_renderer()
        assert env["ok"] is True
        assert _claim_owner(workspace) == env["data"]["download_id"] != abandoned.id

    def test_a_payload_we_cannot_write_degrades_to_the_advisory_guard(
        self, workspace, monkeypatch, json_renderer, caplog
    ):
        """The lock is ours but the stamp will not go down (ENOSPC, EIO). A lock
        we release without stamping tells the worker we are about to spawn
        nothing, so this is the same degradation as a filesystem that cannot lock
        at all — warn, fall back to the re-scan, and do not turn a download that
        used to work into an error."""
        dest = self._dest(workspace)
        monkeypatch.setattr(models, "_claims_degraded_reported", False)
        monkeypatch.setattr(
            download_state.ClaimLock,
            "write_payload",
            MagicMock(side_effect=OSError(errno.ENOSPC, "No space left on device")),
        )
        self._no_spawn(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=models.__name__):
            self._submit(dest)

        assert json_renderer()["ok"] is True
        assert any("atomic destination claims are unavailable" in r.message for r in caplog.records)
        # The claim was left lockable rather than half-stamped.
        assert _is_lockable(_claim_files(workspace)[0])


class TestWorkerReleasesTheClaim:
    """The worker holds the claim lock for the transfer and hands it back on
    every exit — terminal transition, cancel, or an OSError on the first write.

    "Released" no longer means "unlinked": the claim file stays, because the lock
    lives on its inode and unlinking one out from under another process's open
    descriptor is how two holders end up locking two different files for one
    destination. What the assertions check is that the claim is *lockable* again,
    which is the only thing ownership was ever about.
    """

    def _prepare(self, workspace, tmp_path, **overrides) -> tuple[download_state.DownloadState, Path, Path]:
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest), **overrides)
        path = download_state.write(workspace, state)
        claim = download_state.claim_path(models._dest_key(dest))
        _plant_claim(claim, state.id, str(dest))
        return state, path, claim

    def test_a_completed_transfer_releases_it(self, workspace, monkeypatch, tmp_path):
        state, path, claim = self._prepare(workspace, tmp_path)
        monkeypatch.setattr(
            models,
            "download_file",
            lambda url, filepath, headers, downloader, progress_callback, part_tag=None: filepath.write_bytes(b"ok"),
        )

        models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "completed"
        assert _is_lockable(claim)

    def test_a_failed_transfer_releases_it(self, workspace, monkeypatch, tmp_path):
        state, path, claim = self._prepare(workspace, tmp_path)

        def boom(*args, **kwargs):
            raise DownloadException("Failed to download file.\nFile not found on server (404)")

        monkeypatch.setattr(models, "download_file", boom)
        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "failed"
        assert _is_lockable(claim)

    def test_a_cancel_that_beat_the_worker_to_the_start_releases_it(self, workspace, monkeypatch, tmp_path):
        """`download-cancel` never touches the claim itself - the worker boots,
        sees the sentinel and exits through the same terminal path."""
        state, path, claim = self._prepare(workspace, tmp_path)
        download_state.cancel_marker_for(path).touch()
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "cancelled"
        assert _is_lockable(claim)

    def test_a_mid_transfer_cancel_releases_it(self, workspace, monkeypatch, tmp_path):
        state, path, claim = self._prepare(workspace, tmp_path)
        marker = download_state.cancel_marker_for(path)

        def transfer(url, filepath, headers, downloader, progress_callback, part_tag=None):
            marker.touch()
            monkeypatch.setattr(models.time, "monotonic", lambda: 1e9)
            progress_callback(1, 2)

        monkeypatch.setattr(models, "download_file", transfer)
        with pytest.raises(typer.Exit):
            models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "cancelled"
        assert _is_lockable(claim)

    def test_the_lock_is_held_for_the_whole_transfer(self, workspace, monkeypatch, tmp_path):
        """The held-lock replacement for "a claim that is no longer ours".

        The old worker re-derived ownership at the end and had to avoid unlinking
        a claim that had changed hands while it was still running — a window that
        only existed because it was not holding anything. Here the lock is taken
        before the first byte and dropped after the last, so mid-transfer the
        destination is provably unavailable to anybody else and no competitor can
        have taken it in the first place.
        """
        state, path, claim = self._prepare(workspace, tmp_path)
        seen: list[bool] = []

        def transfer(url, filepath, headers, downloader, progress_callback, part_tag=None):
            seen.append(_is_lockable(claim))
            filepath.write_bytes(b"ok")

        monkeypatch.setattr(models, "download_file", transfer)
        models._download_worker(state_file=str(path))

        assert seen == [False], "the worker was not holding the claim lock mid-transfer"
        assert _is_lockable(claim)
        assert download_state.read_claim(claim) == state.id

    def test_a_worker_that_lost_its_destination_never_touches_it(self, workspace, monkeypatch, tmp_path):
        """The spawn gap seen from the worker's side. A competitor may have won
        the lock and stamped its own id in while our interpreter was booting; the
        payload check under the lock is what stops us writing bytes into a file
        somebody else owns. We exit refused and leave a terminal record, exactly
        as the submit-side withdraw path does."""
        state, path, claim = self._prepare(workspace, tmp_path)
        # The competitor is itself inside its spawn gap: a fresh `starting`
        # record whose worker has not come up yet.
        download_state.write(workspace, _state(id="999999999999", dest=state.dest))
        _plant_claim(claim, "999999999999", state.dest)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with pytest.raises(typer.Exit) as exc:
            models._download_worker(state_file=str(path))

        assert exc.value.exit_code == 1
        assert download_state.read(workspace, state.id).status == "failed"
        assert not Path(state.dest).exists()
        # Their claim is untouched and lockable again — we held it only to look.
        assert download_state.read_claim(claim) == "999999999999"
        assert _is_lockable(claim)

    @pytest.mark.parametrize("planted", [None, "completed", "starting-stale"])
    def test_a_worker_adopts_a_claim_naming_a_dead_download(self, workspace, monkeypatch, tmp_path, planted):
        """Payloads are never blanked on release, so a claim naming a long-gone
        download is a normal thing for a worker to find. Only a competitor still
        inside its own spawn gap is decisive — the same test the submit side
        applies — so a missing, terminal or past-the-grace owner is adopted."""
        state, path, claim = self._prepare(workspace, tmp_path)
        if planted == "completed":
            download_state.write(workspace, _state(id="999999999999", dest=state.dest, status="completed"))
        elif planted == "starting-stale":
            old = _state(id="999999999999", dest=state.dest)
            old.started_at = "2000-01-01T00:00:00+00:00"
            old.updated_at = old.started_at
            download_state.write(workspace, old)
        _plant_claim(claim, "999999999999", state.dest)
        monkeypatch.setattr(
            models,
            "download_file",
            lambda url, filepath, headers, downloader, progress_callback, part_tag=None: filepath.write_bytes(b"ok"),
        )

        models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "completed"
        assert download_state.read_claim(claim) == state.id

    def test_a_worker_adopts_an_unstamped_claim_instead_of_refusing(self, workspace, monkeypatch, tmp_path):
        """Nobody can own a destination whose lock we are holding, so a claim with
        no payload means only that nothing stamped it — a submitter that degraded
        past `write_payload` on a transient error, or a sweep that removed an
        unowned file our own `O_CREAT` then re-made. Refusing there would turn a
        recoverable submit-side hiccup into a download that never runs."""
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest))
        path = download_state.write(workspace, state)
        claim = download_state.claim_path(models._dest_key(dest))
        download_state.lock_claim(claim).release()  # created, never stamped
        assert download_state.read_claim(claim) is None
        monkeypatch.setattr(
            models,
            "download_file",
            lambda url, filepath, headers, downloader, progress_callback, part_tag=None: filepath.write_bytes(b"ok"),
        )

        models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "completed"
        assert dest.read_bytes() == b"ok"
        # And it stamped itself in, so the claim names a real download again.
        assert download_state.read_claim(claim) == state.id

    def test_a_worker_locked_out_for_the_whole_window_refuses(self, workspace, monkeypatch, tmp_path):
        """A lock held by somebody else for the entire blocking window is the
        same verdict as a payload naming somebody else: the destination is not
        ours. Kept short here so the test does not pay the real timeout."""
        state, path, claim = self._prepare(workspace, tmp_path)
        monkeypatch.setattr(models, "WORKER_CLAIM_LOCK_TIMEOUT_S", 0.05)
        monkeypatch.setattr(download_state, "lock_claim", lambda path, **kwargs: None)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with pytest.raises(typer.Exit) as exc:
            models._download_worker(state_file=str(path))

        assert exc.value.exit_code == 1
        assert download_state.read(workspace, state.id).status == "failed"
        assert not Path(state.dest).exists()

    def test_a_filesystem_that_cannot_lock_still_downloads(self, workspace, monkeypatch, tmp_path):
        """Bookkeeping must never be what stops a transfer. When the lock cannot
        be taken at all — not held, *unsupported* — the worker degrades to the
        pre-lock behavior and moves the bytes, exactly as the submitter degrades
        to the advisory guard."""
        state, path, claim = self._prepare(workspace, tmp_path)
        monkeypatch.setattr(
            download_state, "lock_claim", MagicMock(side_effect=OSError(errno.ENOLCK, "No locks available"))
        )
        monkeypatch.setattr(
            models,
            "download_file",
            lambda url, filepath, headers, downloader, progress_callback, part_tag=None: filepath.write_bytes(b"ok"),
        )

        models._download_worker(state_file=str(path))

        assert download_state.read(workspace, state.id).status == "completed"
        assert Path(state.dest).read_bytes() == b"ok"

    def test_a_finished_download_does_not_wedge_its_destination(self, workspace, monkeypatch, tmp_path):
        """The whole risk of adding a lock: one that is never handed back turns a
        working destination into a permanent refusal. Full lifecycle — submit,
        run the worker to completion, submit the same destination again.
        """
        dest = tmp_path / "m.safetensors"
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)
        monkeypatch.setattr(
            models,
            "download_file",
            lambda url, filepath, headers, downloader, progress_callback, part_tag=None: filepath.write_bytes(b"ok"),
        )

        def submit():
            models._submit_background_download(
                url="https://example.com/m.safetensors",
                dest=dest,
                downloader="httpx",
                needs_civitai_auth=False,
                needs_hf_auth=False,
            )

        submit()
        first = _claim_owner(workspace)
        models._download_worker(state_file=str(download_state.state_path(workspace, first)))
        assert download_state.read(workspace, first).status == "completed"
        assert _is_lockable(_claim_files(workspace)[0])

        _reset_envelope()
        submit()
        assert _claim_owner(workspace) != first

    def test_a_failed_first_state_write_releases_it(self, workspace, monkeypatch, tmp_path):
        """An OSError out of the very first `write_path` — before the transfer
        even starts — must not strand the claim: the record stays a pidless
        `starting` that only ages out of the startup grace, and the destination
        must not stay refused for that whole window."""
        state, path, claim = self._prepare(workspace, tmp_path)
        monkeypatch.setattr(download_state, "write_path", MagicMock(side_effect=OSError("read-only file system")))
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with pytest.raises(OSError):
            models._download_worker(state_file=str(path))

        assert _is_lockable(claim)


class TestClaimPayloadWrites:
    """The payload is rewritten **in place on the locked descriptor**.

    Never temp-file-plus-rename, which is how the previous implementation
    published a claim: a rename swaps the inode, and the lock lives on the inode,
    so the holder would be left guarding a file nobody else can see while a
    second process locks the new one.
    """

    @staticmethod
    def _patch_claim_writes(monkeypatch, claims_dir, transform):
        """Apply ``transform`` to writes on a claim's descriptor, and only it.

        `os.write` is process-wide: an unscoped patch also truncates (or fails)
        pytest's own fd-level capture flushes and anything else holding a raw
        descriptor. So the fd is identified at `os.open` time by the directory it
        was opened in, and every other descriptor writes normally. Tracked by fd
        number, which the kernel reuses after a close, so `os.close` untracks it.
        """
        real_open, real_write, real_close = os.open, os.write, os.close
        staged: set[int] = set()

        def _is_claim(path):
            try:
                return os.path.dirname(os.fsdecode(path)) == str(claims_dir)
            except TypeError:
                return False

        def tracking_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if _is_claim(path):
                staged.add(fd)
            return fd

        def scoped_write(fd, data):
            if fd in staged:
                return transform(real_write, fd, data)
            return real_write(fd, data)

        def untracking_close(fd):
            staged.discard(fd)
            return real_close(fd)

        monkeypatch.setattr(os, "open", tracking_open)
        monkeypatch.setattr(os, "write", scoped_write)
        monkeypatch.setattr(os, "close", untracking_close)

    def test_short_writes_still_land_a_complete_payload(self, workspace, monkeypatch):
        claim = download_state.claim_path("/tmp/m.safetensors")
        shortened = []

        def one_byte(write, fd, data):
            shortened.append(len(data))
            return write(fd, bytes(data)[:1])

        self._patch_claim_writes(monkeypatch, claim.parent, one_byte)

        lock = download_state.lock_claim(claim)
        assert lock is not None
        try:
            lock.write_payload("aaaaaaaaaaaa", "/tmp/m.safetensors")
            assert lock.read_payload()["download_id"] == "aaaaaaaaaaaa"
        finally:
            lock.release()
        assert download_state.read_claim(claim) == "aaaaaaaaaaaa"
        # The scoping must not quietly stop matching the claim's descriptor: that
        # would leave this asserting nothing but that a normal write works.
        assert len(shortened) > 1, "the short-write patch never reached the claim's descriptor"

    def test_a_failed_payload_write_raises_and_leaves_no_temp_file(self, workspace, monkeypatch):
        """ENOSPC mid-payload propagates so the caller can degrade to the
        advisory guard. There is nothing to clean up after it: the write went
        straight into the claim the lock is on, so no staging sibling exists to
        be orphaned, and a short payload reads as stale like any other."""
        claim = download_state.claim_path("/tmp/m.safetensors")

        def _enospc(_write, _fd, _data):
            raise OSError(errno.ENOSPC, "No space left on device")

        self._patch_claim_writes(monkeypatch, claim.parent, _enospc)

        lock = download_state.lock_claim(claim)
        assert lock is not None
        try:
            with pytest.raises(OSError):
                lock.write_payload("aaaaaaaaaaaa", "/tmp/m.safetensors")
        finally:
            lock.release()

        assert [p.name for p in claim.parent.iterdir()] == [claim.name]
        assert download_state.read_claim(claim) is None

    def test_the_payload_carries_no_url(self, workspace):
        """A resolved download url can be presigned - a credential-shaped thing.
        The claim needs an id and a path, so that is all it carries."""
        claim = download_state.claim_path("/tmp/m.safetensors")
        _plant_claim(claim, "aaaaaaaaaaaa", "/tmp/m.safetensors")
        assert json.loads(claim.read_text(encoding="utf-8")).keys() == {"download_id", "dest", "created_at"}


class TestClaimLockPrimitive:
    """`lock_claim` / `ClaimLock` on their own — the platform halves included."""

    def test_the_lock_is_exclusive_and_released_by_close(self, workspace):
        claim = download_state.claim_path("/tmp/x.safetensors")
        first = download_state.lock_claim(claim)
        assert first is not None
        assert download_state.lock_claim(claim) is None
        first.release()
        second = download_state.lock_claim(claim)
        assert second is not None
        second.release()

    def test_release_is_idempotent(self, workspace):
        claim = download_state.claim_path("/tmp/x.safetensors")
        lock = download_state.lock_claim(claim)
        lock.release()
        lock.release()
        assert not lock.held
        with pytest.raises(ValueError):
            lock.write_payload("aaaaaaaaaaaa", "/tmp/x.safetensors")

    def test_a_blocking_timeout_is_bounded(self, workspace):
        """The worker waits out a competitor's inspection, but a bounded
        non-blocking retry rather than a blocking lock: the wait can never
        outlive the caller's patience."""
        claim = download_state.claim_path("/tmp/x.safetensors")
        held = download_state.lock_claim(claim)
        try:
            started = time.monotonic()
            assert download_state.lock_claim(claim, blocking_timeout=0.15) is None
            waited = time.monotonic() - started
        finally:
            held.release()
        assert 0.1 <= waited < 5.0, waited

    def test_an_empty_or_corrupt_payload_reads_as_nobody(self, workspace):
        claim = download_state.claim_path("/tmp/x.safetensors")
        claim.write_text("not json at all", encoding="utf-8")
        lock = download_state.lock_claim(claim)
        try:
            assert lock.read_payload() is None
            lock.write_payload("aaaaaaaaaaaa", "/tmp/x.safetensors")
            lock.clear_payload()
            assert lock.read_payload() is None
        finally:
            lock.release()

    def test_a_filesystem_that_cannot_lock_raises_rather_than_reporting_contention(self, workspace, monkeypatch):
        """The distinction the caller's degradation hangs on: contention is None,
        everything else is an OSError. Reading ENOLCK as "somebody owns this"
        would refuse every download on such a filesystem, forever."""
        claim = download_state.claim_path("/tmp/x.safetensors")
        monkeypatch.setattr(
            download_state, "_lock_fd_nb", MagicMock(side_effect=OSError(errno.ENOLCK, "No locks available"))
        )
        with pytest.raises(OSError):
            download_state.lock_claim(claim)

    @pytest.mark.skipif(sys.platform == "win32", reason="the POSIX half")
    def test_posix_takes_a_non_blocking_flock(self, workspace, monkeypatch):
        import fcntl

        claim = download_state.claim_path("/tmp/x.safetensors")
        calls: list[int] = []
        real = fcntl.flock
        monkeypatch.setattr(fcntl, "flock", lambda fd, op: (calls.append(op), real(fd, op))[1])

        lock = download_state.lock_claim(claim)
        lock.release()
        assert calls == [fcntl.LOCK_EX | fcntl.LOCK_NB]

    @pytest.mark.skipif(sys.platform != "win32", reason="the Windows half")
    def test_windows_takes_a_non_blocking_msvcrt_lock_at_offset_zero(self, workspace, monkeypatch):
        import msvcrt

        claim = download_state.claim_path("/tmp/x.safetensors")
        calls: list[tuple[int, int, int]] = []
        real = msvcrt.locking

        def spy(fd, mode, nbytes):
            calls.append((os.lseek(fd, 0, os.SEEK_CUR), mode, nbytes))
            return real(fd, mode, nbytes)

        monkeypatch.setattr(msvcrt, "locking", spy)

        lock = download_state.lock_claim(claim)
        lock.release()
        assert calls == [(0, msvcrt.LK_NBLCK, 1)]

    @pytest.mark.skipif(sys.platform == "win32", reason="inode identity is not reliable on Windows")
    def test_the_payload_rewrite_keeps_the_inode(self, workspace):
        """The single property the whole design rests on: the lock lives on the
        inode, so a payload rewrite must never replace the file."""
        claim = download_state.claim_path("/tmp/x.safetensors")
        lock = download_state.lock_claim(claim)
        try:
            lock.write_payload("aaaaaaaaaaaa", "/tmp/x.safetensors")
            first = claim.stat().st_ino
            for i in range(5):
                lock.write_payload(f"bbbbbbbbbbb{i}", "/tmp/x.safetensors")
                assert claim.stat().st_ino == first
            assert os.fstat(lock._fd).st_ino == first
        finally:
            lock.release()

    @pytest.mark.skipif(sys.platform == "win32", reason="only POSIX ever unlinks a claim file")
    def test_a_claim_replaced_under_the_lock_is_locked_again(self, workspace, monkeypatch):
        """The re-stat guard. Between our `open` and our lock the file can be
        unlinked (only `prune` does this) and another created at the same path —
        leaving us holding a real lock on an orphan inode while somebody else
        holds one on the live file. `fstat` vs `stat` catches it; we close and
        retry."""
        claim = download_state.claim_path("/tmp/x.safetensors")
        real = download_state._lock_fd_nb
        calls: list[int] = []

        def swap_the_file_once(fd):
            took = real(fd)
            calls.append(fd)
            if len(calls) == 1:
                claim.unlink()
                download_state.lock_claim(claim).release()
            return took

        monkeypatch.setattr(download_state, "_lock_fd_nb", swap_the_file_once)

        lock = download_state.lock_claim(claim)
        assert lock is not None
        try:
            assert len(calls) > 1, "the guard did not retry"
            assert os.fstat(lock._fd).st_ino == claim.stat().st_ino
        finally:
            lock.release()

    @pytest.mark.skipif(sys.platform == "win32", reason="EACCES is Windows' contention signal")
    def test_eacces_on_posix_is_a_lock_failure_not_contention(self, workspace, monkeypatch):
        """A mount or LSM denying `flock` outright says nothing about an owner;
        reading it as "held" would refuse every submit to the destination forever."""
        claim = download_state.claim_path("/tmp/x.safetensors")

        def denied(fd, op):
            raise OSError(errno.EACCES, "denied")

        monkeypatch.setattr(download_state.fcntl, "flock", denied)
        with pytest.raises(OSError):
            download_state.lock_claim(claim)

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
    def test_a_symlink_at_the_claim_path_is_never_followed(self, workspace, tmp_path):
        victim = tmp_path / "victim.txt"
        victim.write_text("precious")
        claim = download_state.claim_path("/tmp/x.safetensors")
        claim.symlink_to(victim)

        with pytest.raises(OSError):
            download_state.lock_claim(claim)
        assert victim.read_text() == "precious"

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")
    def test_a_non_regular_file_at_the_claim_path_is_refused(self, workspace):
        claim = download_state.claim_path("/tmp/x.safetensors")
        os.mkfifo(claim)
        with pytest.raises(OSError):
            download_state.lock_claim(claim)

    def test_an_oversized_payload_reads_as_none(self, workspace):
        claim = download_state.claim_path("/tmp/x.safetensors")
        claim.write_bytes(b" " * (download_state.CLAIM_PAYLOAD_MAX_BYTES + 1))
        with download_state.lock_claim(claim) as lock:
            assert lock.read_payload() is None

    @pytest.mark.skipif(sys.platform == "win32", reason="only POSIX ever unlinks a claim file")
    def test_a_claim_replaced_on_every_attempt_raises_rather_than_reporting_held(self, workspace, monkeypatch):
        """Nobody was shown to hold the claim, so None ("held") would be a lie a
        worker acts on by failing a transfer nobody contested. It raises, which
        every caller already treats as "degrade and say so"."""
        claim = download_state.claim_path("/tmp/x.safetensors")
        real = download_state._lock_fd_nb

        def always_swap(fd):
            took = real(fd)
            with contextlib.suppress(OSError):
                claim.unlink()
            return took

        monkeypatch.setattr(download_state, "_lock_fd_nb", always_swap)
        with pytest.raises(OSError):
            download_state.lock_claim(claim)


class TestClaimSweep:
    """`prune` removes claim files nothing owns.

    A nicety, not a correctness step: a claim file is never unlinked on release
    (the lock lives on its inode), so without this the directory would grow to
    one ~100 byte file per destination the workspace ever downloaded to. Two
    conditions, both under the lock — we can take it, and the payload does not
    name a live download. The second is what keeps the sweep out of the spawn
    gap, where unlinking would make a booting worker refuse the destination it
    was just handed.
    """

    posix_only = pytest.mark.skipif(sys.platform == "win32", reason="a claim file is never unlinked on Windows")

    @posix_only
    def test_a_claim_with_no_record_is_swept(self, workspace):
        claim = download_state.claim_path("/tmp/a.safetensors")
        _plant_claim(claim, "abcdefabcdef", "/tmp/a.safetensors")

        download_state.prune(workspace)

        assert not claim.exists()

    @posix_only
    def test_an_empty_claim_is_swept(self, workspace):
        """The residue of a spawn that failed: blanked, owned by nobody, and with
        no payload to consult."""
        claim = download_state.claim_path("/tmp/a.safetensors")
        download_state.lock_claim(claim).release()

        download_state.prune(workspace)

        assert not claim.exists()

    @posix_only
    def test_a_dead_workers_claim_is_swept(self, workspace):
        state = _state(status="downloading", pid=4242)
        download_state.write(workspace, state)
        claim = download_state.claim_path("/tmp/b.safetensors")
        _plant_claim(claim, state.id, "/tmp/b.safetensors")

        with patch("comfy_cli.utils.is_running", return_value=False):
            download_state.prune(workspace)

        assert not claim.exists()

    @posix_only
    def test_the_liveness_judgment_runs_with_the_lock_released(self, workspace, monkeypatch):
        """A sweep runs at the head of every submit and every `downloads`. Holding
        a claim across a record read, a stat and a psutil query would make an
        unrelated submit to that destination see it held."""
        state = _state(status="downloading", pid=4242)
        download_state.write(workspace, state)
        claim = download_state.claim_path("/tmp/b.safetensors")
        _plant_claim(claim, state.id, "/tmp/b.safetensors")
        seen: list[bool] = []
        real = download_state.reconcile

        def probe(record, **kwargs):
            seen.append(_is_lockable(claim))
            return real(record, **kwargs)

        monkeypatch.setattr(download_state, "reconcile", probe)
        with patch("comfy_cli.utils.is_running", return_value=False):
            download_state.prune(workspace)

        assert seen and all(seen)
        assert not claim.exists()

    @posix_only
    def test_a_claim_restamped_during_the_judgment_is_kept(self, workspace, monkeypatch):
        """The unlink re-validates under a second lock: a submit that stamped the
        claim while the sweep was judging the old id owns it now."""
        state = _state(status="downloading", pid=4242)
        download_state.write(workspace, state)
        claim = download_state.claim_path("/tmp/b.safetensors")
        _plant_claim(claim, state.id, "/tmp/b.safetensors")
        real = download_state.reconcile

        def restamp(record, **kwargs):
            if record.id == state.id:
                _plant_claim(claim, "ffffffffffff", "/tmp/b.safetensors")
            return real(record, **kwargs)

        monkeypatch.setattr(download_state, "reconcile", restamp)
        with patch("comfy_cli.utils.is_running", return_value=False):
            download_state.prune(workspace)

        assert download_state.read_claim(claim) == "ffffffffffff"

    def test_a_live_claim_is_kept(self, workspace):
        state = _state(status="downloading", pid=1234)
        download_state.write(workspace, state)
        claim = download_state.claim_path("/tmp/c.safetensors")
        _plant_claim(claim, state.id, "/tmp/c.safetensors")

        with patch("comfy_cli.utils.is_running", return_value=True):
            download_state.prune(workspace)

        assert claim.exists()

    def test_a_terminal_record_with_a_live_worker_keeps_its_claim(self, workspace):
        """Same rule as the submit path: a terminal status does not prove the
        process is gone, and a still-running worker's claim is its to release."""
        state = _state(status="cancelled", pid=1234)
        download_state.write(workspace, state)
        claim = download_state.claim_path("/tmp/d.safetensors")
        _plant_claim(claim, state.id, "/tmp/d.safetensors")

        with patch("comfy_cli.utils.is_running", return_value=True):
            download_state.prune(workspace)

        assert claim.exists()

    def test_a_held_claim_is_never_unlinked_under_its_holder(self, workspace):
        """The lock is checked first and the unlink happens under it, so a
        transfer in progress cannot have its claim swept even when the record it
        points at reads terminal."""
        state = _state(status="cancelled", pid=None)
        download_state.write(workspace, state)
        claim = download_state.claim_path("/tmp/e.safetensors")
        holder = download_state.lock_claim(claim)
        try:
            holder.write_payload(state.id, "/tmp/e.safetensors")
            download_state.prune(workspace)
        finally:
            holder.release()

        assert claim.exists()

    def test_temp_leftovers_age_out(self, workspace):
        """A `.tmp` staging file is residue from the previous implementation's
        write-then-link publish; nothing writes them any more, but a workspace
        upgraded from that version can still be carrying one."""
        # Only a workspace's own claims directory ever held them.
        claims = download_state.workspace_claims_dir(workspace)
        claims.mkdir(parents=True)
        old_tmp = claims / f"x.claim.123.aaaaaaaaaaaa{download_state.CLAIM_TMP_SUFFIX}"
        old_tmp.write_text("{}", encoding="utf-8")
        stale_stamp = time.time() - download_state.CLAIM_TMP_MAX_AGE_S * 2
        os.utime(old_tmp, (stale_stamp, stale_stamp))
        fresh_tmp = claims / f"y.claim.456.bbbbbbbbbbbb{download_state.CLAIM_TMP_SUFFIX}"
        fresh_tmp.write_text("{}", encoding="utf-8")

        download_state.prune(workspace)

        assert not old_tmp.exists()
        assert fresh_tmp.exists()


class TestForegroundClaimsItsDestination:
    """A foreground `comfy model download` writes a claim record too.

    Before it did, the foreground path was a blind spot: it wrote no state at all,
    so a second foreground run — or a `--background` submit started during one —
    passed both the destination scan (which only saw background records) and
    `exists()` (the httpx downloader streams into a `.part` sibling, so nothing is
    at `dest` until the rename), and the two transfers landed on the same file.
    With `--downloader aria2`, which writes straight to the destination, they
    interleave into it byte by byte.
    """

    DEST = ("models/loras", "m.safetensors")

    def _dest(self, workspace) -> Path:
        return workspace / self.DEST[0] / self.DEST[1]

    def _download(self, **kwargs):
        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path=self.DEST[0],
            filename=self.DEST[1],
            **kwargs,
        )

    def _transfer(self, monkeypatch, fn=None):
        """Patch the byte transfer; returns the list of calls it recorded."""
        calls: list = []

        def download_file(*args, **kwargs):
            calls.append((args, kwargs))
            if fn is not None:
                return fn(*args, **kwargs)
            return None

        monkeypatch.setattr(models, "download_file", download_file)
        return calls

    # -- the hole this closes -------------------------------------------------

    def test_a_second_foreground_run_is_refused(self, workspace, monkeypatch, json_renderer):
        """Ticket case 1: a live *foreground* record now blocks the next run."""
        live = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234, kind="foreground")
        download_state.write(workspace, live)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download()

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == live.id
        assert env["error"]["details"]["kind"] == "foreground"
        # The refusal names Ctrl-C, not `download-cancel` — which would itself
        # refuse a live foreground record, so pointing at it would be dead advice.
        assert "Ctrl-C" in env["error"]["hint"]
        assert "download-cancel" not in env["error"]["hint"]

    def test_a_background_submit_during_a_foreground_run_is_refused(self, workspace, no_spawn, json_renderer):
        """The cross-kind direction: `--background` must see the foreground claim."""
        live = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234, kind="foreground")
        download_state.write(workspace, live)

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download(background=True)

        assert exc.value.exit_code == 1
        assert json_renderer()["error"]["details"]["download_id"] == live.id

    def test_the_record_is_written_before_any_bytes_move(self, workspace, monkeypatch, capsys):
        """Ticket case 6. Order is the whole point: `--downloader aria2` writes
        straight to the destination, so a claim published *after* the transfer
        starts leaves the window it exists to close wide open."""
        seen: list = []

        def download_file(*args, **kwargs):
            seen.append([(s.kind, s.status) for s in download_state.list_all(workspace)])

        monkeypatch.setattr(models, "download_file", download_file)

        self._download(downloader="aria2")

        assert seen == [[("foreground", "downloading")]]

    def test_the_part_temp_is_tagged_with_the_claim_records_id(self, workspace, monkeypatch, capsys):
        """An untagged foreground temp would match the legacy arm of a
        `download-cancel` of some other (dead) record for this destination, which
        would unlink the temp this run is streaming into."""
        calls = self._transfer(monkeypatch)

        self._download()

        (record,) = download_state.list_all(workspace)
        ((_, kwargs),) = calls
        assert kwargs["part_tag"] == record.id

    # -- terminal bookkeeping -------------------------------------------------

    def test_success_marks_the_record_completed(self, workspace, monkeypatch, capsys):
        """Ticket case 7a."""

        def land_the_file(url, dest, headers, **kwargs):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x" * 17)

        self._transfer(monkeypatch, land_the_file)

        self._download()

        (record,) = download_state.list_all(workspace)
        assert record.kind == "foreground"
        assert record.status == "completed"
        # The size comes off the finished file, so `download-status` reports 100%
        # rather than a bare `completed` with no bytes.
        assert record.completed_bytes == 17
        assert download_state.percent(record) == 100.0

    def test_a_failed_transfer_marks_the_record_failed(self, workspace, monkeypatch, json_renderer):
        """Ticket case 7b: the failure text is persisted, not just rendered."""
        self._transfer(monkeypatch, MagicMock(side_effect=DownloadException("connection reset by peer")))

        with pytest.raises(typer.Exit):
            self._download()

        assert json_renderer()["error"]["code"] == "download_failed"
        (record,) = download_state.list_all(workspace)
        assert record.status == "failed"
        assert "connection reset by peer" in record.error

    def test_a_keyboard_interrupt_marks_the_record_failed(self, workspace, monkeypatch, capsys):
        """Ctrl-C is a `BaseException`, and it is precisely what the foreground
        cancel hint tells users to send — so an `except Exception` here would
        leave the record pinned at `downloading` after the documented way out."""
        self._transfer(monkeypatch, MagicMock(side_effect=KeyboardInterrupt))

        with pytest.raises(KeyboardInterrupt):
            self._download()

        (record,) = download_state.list_all(workspace)
        assert record.status == "failed"

    def test_a_completed_record_does_not_block_the_next_download(self, workspace, monkeypatch, capsys):
        """The records accumulate, so they must be inert once terminal."""
        self._transfer(monkeypatch)
        self._download()
        self._download()

        assert [s.status for s in download_state.list_all(workspace)] == ["completed", "completed"]

    def test_a_dead_foreground_record_self_clears(self, workspace, monkeypatch, capsys):
        """Ticket case 5, the mirror of `test_a_dead_workers_record_self_clears`.

        A SIGKILLed foreground run never reaches its `finally`, so its record is
        left claiming `downloading` forever. Nothing else would ever clear it —
        reconcile has to, off the pid it recorded.
        """
        stale = _state(
            dest=str(self._dest(workspace)), status="downloading", pid=4242, kind="foreground", total_bytes=4096
        )
        download_state.write(workspace, stale)
        self._transfer(monkeypatch)

        with patch("comfy_cli.utils.is_running", return_value=False):
            self._download()

        assert download_state.read(workspace, stale.id).status == "failed"
        assert len(download_state.list_all(workspace)) == 2

    # -- claim-then-check, foreground side ------------------------------------

    def _race(self, monkeypatch, rival):
        """Plant `rival`'s claim in the window between our write and the re-scan."""
        real_write = download_state.write
        planted: list = []

        def write_then_race(ws, state):
            path = real_write(ws, state)
            if not planted:
                planted.append(real_write(ws, rival))
            return path

        monkeypatch.setattr(download_state, "write", write_then_race)

    def test_an_earlier_rival_takes_the_destination(self, workspace, monkeypatch, json_renderer):
        """Ticket case 2: we lose, and we take our own claim back off disk."""
        rival = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234)
        rival.started_at = "2000-01-01T00:00:00+00:00"
        self._race(monkeypatch, rival)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit) as exc:
                self._download()

        assert exc.value.exit_code == 1
        assert json_renderer()["error"]["details"]["download_id"] == rival.id
        # Our record is gone and the rival's is untouched. A withdrawn claim left
        # behind would refuse every later submission to this destination.
        assert [s.id for s in download_state.list_all(workspace)] == [rival.id]
        assert download_state.read(workspace, rival.id).status == "downloading"

    def test_a_later_rival_does_not_take_the_destination(self, workspace, monkeypatch, capsys):
        """Ticket case 3: we win and the transfer proceeds."""
        rival = _state(dest=str(self._dest(workspace)), status="starting", pid=None)
        rival.started_at = "2999-01-01T00:00:00+00:00"
        self._race(monkeypatch, rival)
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1

    @pytest.mark.parametrize(
        ("rival_id", "we_win"),
        [("zzzzzzzzzzzz", True), ("000000000000", False)],
        ids=["our-id-sorts-first", "rival-id-sorts-first"],
    )
    def test_identical_timestamps_produce_exactly_one_winner(
        self, workspace, monkeypatch, json_renderer, capsys, rival_id, we_win
    ):
        """Ticket case 4, the mutual-refusal regression.

        `started_at` is second-resolution, so two racers colliding inside the same
        second is the *common* tie, not an exotic one. Without the `id` term in
        `_claim_order` each would see the other as an equally-ranked live claim,
        both would back off, and the destination would be wedged for the user with
        no download running at all — a worse outcome than the race itself. The
        order is total, so the tie resolves the same way from both sides: exactly
        one proceeds, and it is the lower id.
        """
        rival = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234)
        rival.id = rival_id
        monkeypatch.setattr(download_state, "new_id", lambda: "mmmmmmmmmmmm")

        real_write = download_state.write
        planted: list = []

        def write_then_race(ws, state):
            path = real_write(ws, state)
            if not planted:
                # Same second, differing id — the tie the `id` term breaks.
                rival.started_at = state.started_at
                planted.append(real_write(ws, rival))
            return path

        monkeypatch.setattr(download_state, "write", write_then_race)
        calls = self._transfer(monkeypatch)

        with patch("comfy_cli.utils.is_running", return_value=True):
            if we_win:
                self._download()
            else:
                with pytest.raises(typer.Exit) as exc:
                    self._download()

        if we_win:
            assert len(calls) == 1
            assert download_state.read(workspace, "mmmmmmmmmmmm").status == "completed"
        else:
            assert calls == []
            assert exc.value.exit_code == 1
            assert json_renderer()["error"]["details"]["download_id"] == rival.id
            assert download_state.read(workspace, "mmmmmmmmmmmm") is None

    def test_a_claim_we_cannot_unlink_is_made_inert_instead(self, workspace, monkeypatch, json_renderer):
        """Withdrawing the claim is the point of losing; the unlink is only how.

        If the unlink fails, leaving our `downloading` record behind is worse than
        never having written it: it reads as a live claim to `_active_download_for`
        and would refuse every later submission to this destination until something
        reconciled it away. A terminal status is inert to the same readers, so fall
        back to that.
        """
        rival = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234)
        rival.started_at = "2000-01-01T00:00:00+00:00"
        self._race(monkeypatch, rival)
        monkeypatch.setattr(download_state, "delete", lambda workspace, download_id: False)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit):
                self._download()

        assert json_renderer()["error"]["details"]["download_id"] == rival.id
        ours = [s for s in download_state.list_all(workspace) if s.id != rival.id]
        assert [s.status for s in ours] == ["failed"]
        assert download_state.read(workspace, rival.id).status == "downloading"

    def test_an_unwritable_state_directory_still_downloads(self, workspace, monkeypatch, capsys):
        """The claim is bookkeeping. An unwritable workspace must degrade to the
        old behavior — no claim, transfer still runs — not turn a download that
        used to work into an error. (`--background` *does* fail there, because a
        detached worker has nowhere else to report from.)"""
        monkeypatch.setattr(download_state, "write", MagicMock(side_effect=OSError("read-only file system")))
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1

    def test_an_unverifiable_pid_claims_nothing(self, workspace, monkeypatch, capsys):
        """No `pid_create_time` means the claim could never retract itself.

        `worker_alive` falls back to bare pid liveness when the start time is
        missing, so once this process exits and the OS recycles its number the
        record reads *live* forever: `reconcile` never demotes it, every later
        download to that destination is refused, and `download-cancel` refuses it
        as foreground. A permanently wedged destination is worse than the race the
        claim narrows, so the claim is simply not written — the same degradation
        an unwritable state directory gets.
        """
        monkeypatch.setattr(download_state, "process_create_time", lambda pid: None)
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1
        assert download_state.list_all(workspace) == []

    def test_the_claim_does_not_persist_the_url_query(self, workspace, monkeypatch, capsys):
        """A resolved download url carries credentials — a presigned S3/SAS
        signature, or CivitAI's `?token=`. Nothing reads a *foreground* record's
        url back (only the detached worker needs the real one), so persisting it
        verbatim would write a secret into `<workspace>/.comfy-downloads/`, which
        nothing gitignores, for no reader at all."""
        signed = "https://example.com/m.safetensors?X-Amz-Signature=hunter2"
        seen: list = []
        monkeypatch.setattr(models, "download_file", lambda *a, **k: seen.append(a[0]))

        models.download(None, url=signed, relative_path=self.DEST[0], filename=self.DEST[1])

        # The transfer itself still gets the real url...
        assert seen == [signed]
        # ...but the record on disk does not.
        (record,) = download_state.list_all(workspace)
        assert record.url == "https://example.com/m.safetensors"
        assert "hunter2" not in json.dumps(record.to_dict())

    def test_progress_is_persisted_so_a_killed_run_reconciles_honestly(self, workspace, monkeypatch, capsys):
        """The record has to learn `total_bytes` *during* the transfer.

        `reconcile` resolves a dead `downloading` record to `completed` only when
        the total is known and the file reached it. With no progress callback the
        field stayed None for the whole foreground transfer, so a run SIGKILLed in
        the window between the rename and its `finally` left a *complete* model
        under a record reading `failed` forever — and `download-cancel` then
        deleted that finished file as an aria2 partial.
        """
        snapshot: list = []

        def land_the_file(url, path, headers, downloader=None, progress_callback=None, part_tag=None):
            # The size arrives before the first chunk, as it does off Content-Length.
            progress_callback(0, 4096)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * 4096)
            # A SIGKILL landing *here* runs no Python cleanup: no terminal status,
            # no `finally`. Whatever is on disk at this instant is all a later
            # reader ever sees, so that is what this asserts on.
            snapshot.extend(download_state.list_all(workspace))

        monkeypatch.setattr(models, "download_file", land_the_file)

        self._download()

        (record,) = snapshot
        assert record.status == "downloading"
        assert record.total_bytes == 4096

        # And that is enough for the next reader to call it what it is: the file
        # reached the known total, so this is a finished download, not a corpse.
        fresh = download_state.reconcile(record, pid_alive=lambda pid: False)
        assert fresh.status == "completed"

    def test_progress_writes_are_throttled(self, workspace, monkeypatch, capsys):
        """Once the total is known the record must not be rewritten per chunk — a
        multi-GB transfer would otherwise be thousands of state writes."""
        writes: list = []
        real_write = download_state.write

        def counting_write(ws, state):
            writes.append(state.completed_bytes)
            return real_write(ws, state)

        monkeypatch.setattr(download_state, "write", counting_write)

        def chunked(url, path, headers, downloader=None, progress_callback=None, part_tag=None):
            for completed in range(0, 500):
                progress_callback(completed, 4096)

        monkeypatch.setattr(models, "download_file", chunked)

        self._download()

        # The claim, the newly-learned total, and the terminal write — not 500.
        assert len(writes) <= 4


class TestForegroundAtomicDestinationClaim:
    """The held claim lock on the *foreground* path.

    The record-is-the-claim guard the foreground path used to rely on alone is
    check-then-act: `_claim_foreground` writes, `_enforce_claim` re-scans. A
    competitor whose record lands after that re-scan is invisible to it, and even
    a competitor it *does* see is only refused when `_claim_order` ranks the
    competitor first — `started_at` is second-resolution and the tie-break is a
    random 12-hex id, so a foreground run that ties on the second and draws the
    lower id sails through while the competitor already owns the claim. Both
    transfers then write one destination. An exclusive OS lock has no such
    window, and a foreground run holds it for its whole transfer, exactly as a
    background worker does.
    """

    DEST = ("models/loras", "m.safetensors")

    @pytest.fixture(autouse=True)
    def _short_lock_wait(self, monkeypatch):
        # A held lock is refused after the submit's blocking window; nothing here
        # needs the production second of patience to prove that.
        monkeypatch.setattr(models, "SUBMIT_CLAIM_LOCK_TIMEOUT_S", 0.1)

    def _dest(self, workspace) -> Path:
        return workspace / self.DEST[0] / self.DEST[1]

    def _claim(self, workspace) -> Path:
        return download_state.claim_path(models._dest_key(self._dest(workspace)))

    def _download(self, **kwargs):
        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path=self.DEST[0],
            filename=self.DEST[1],
            **kwargs,
        )

    def _transfer(self, monkeypatch, fn=None):
        calls: list = []

        def download_file(*args, **kwargs):
            calls.append((args, kwargs))
            if fn is not None:
                return fn(*args, **kwargs)
            return None

        monkeypatch.setattr(models, "download_file", download_file)
        return calls

    def _plant_in_the_window(self, workspace, monkeypatch, competitor, *, hold: bool) -> list:
        """Land `competitor`'s record *and* its claim right after our own record
        write — i.e. after `download`'s pre-flight scan, and before the
        `_enforce_claim` re-scan that used to be the whole foreground guard.

        This is the interleaving the advisory guard cannot arbitrate: the
        pre-flight scan ran too early to see the competitor at all, and the
        re-scan sees it but ranks us first. ``hold`` keeps the competitor's lock
        held (a transfer in progress); otherwise it is stamped and released (a
        submit whose worker has not come up yet). Returns the held locks so the
        caller can release them.
        """
        real_write = download_state.write
        held: list = []
        planted: list = []

        def write_then_race(ws, state):
            path = real_write(ws, state)
            if not planted:
                planted.append(True)
                real_write(workspace, competitor)
                claim = self._claim(workspace)
                if hold:
                    lock = download_state.lock_claim(claim)
                    assert lock is not None
                    lock.write_payload(competitor.id, str(self._dest(workspace)))
                    held.append(lock)
                else:
                    _plant_claim(claim, competitor.id, str(self._dest(workspace)))
            return path

        monkeypatch.setattr(download_state, "write", write_then_race)
        return held

    # -- the hole this closes -------------------------------------------------

    def test_a_foreground_competitor_that_holds_the_claim_wins(self, workspace, monkeypatch, json_renderer):
        """Foreground-vs-foreground, at the interleaving that double-downloaded.

        The rival's record ties with ours on the second and its id sorts *after*
        ours, so `_claim_order` crowns us and `_enforce_claim` lets us straight
        through — exactly as it did before this change, when the transfer then
        started on top of the rival's. The lock it is holding is what refuses us
        now.
        """
        dest = self._dest(workspace)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        monkeypatch.setattr(download_state, "_now_iso", lambda: stamp)
        monkeypatch.setattr(download_state, "new_id", lambda: "aaaaaaaaaaaa")
        rival = _state(id="zzzzzzzzzzzz", dest=str(dest), status="downloading", pid=1234, kind="foreground")
        rival.started_at = stamp
        held = self._plant_in_the_window(workspace, monkeypatch, rival, hold=True)
        calls = self._transfer(monkeypatch)

        try:
            with patch("comfy_cli.utils.is_running", return_value=True):
                with pytest.raises(typer.Exit) as exc:
                    self._download()
        finally:
            for lock in held:
                lock.release()

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == rival.id
        assert env["error"]["details"]["kind"] == "foreground"
        # No bytes moved, our record came back off disk (a withdrawn claim left
        # behind would refuse every later run at this destination), and the
        # rival's claim is untouched.
        assert calls == []
        assert [s.id for s in download_state.list_all(workspace)] == [rival.id]
        assert _claim_owner(workspace) == rival.id
        # The advisory order would have crowned us — proof the claim decided.
        ours = download_state.DownloadState(id="aaaaaaaaaaaa", url="u", dest=str(dest), started_at=stamp)
        assert models._claim_order(ours) < models._claim_order(rival)

    def test_a_foreground_run_inside_a_background_submits_spawn_gap_is_refused(
        self, workspace, monkeypatch, json_renderer
    ):
        """The cross-kind direction.

        A `--background` submit has stamped the claim and released it, and its
        worker has not come up to re-take it yet. Our foreground record lands
        after the submit's re-scan, ties on the second, and draws the lower id,
        so `_enforce_claim` passes us — and the free lock alone would too. The
        payload naming a just-submitted download is what refuses us.
        """
        dest = self._dest(workspace)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        monkeypatch.setattr(download_state, "_now_iso", lambda: stamp)
        monkeypatch.setattr(download_state, "new_id", lambda: "aaaaaaaaaaaa")
        submit = _state(id="zzzzzzzzzzzz", dest=str(dest), status="starting")
        submit.started_at = stamp
        self._plant_in_the_window(workspace, monkeypatch, submit, hold=False)
        calls = self._transfer(monkeypatch)

        with pytest.raises(typer.Exit) as exc:
            self._download()

        assert exc.value.exit_code == 1
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == submit.id
        assert env["error"]["details"]["kind"] == "background"
        assert calls == []
        assert [s.id for s in download_state.list_all(workspace)] == [submit.id]
        assert _claim_owner(workspace) == submit.id

    def test_a_background_submit_during_a_foreground_transfer_is_refused(self, workspace, monkeypatch, json_renderer):
        """And the other way round: the lock a foreground run holds refuses a
        `--background` submit that the advisory order would have let through.

        The submit's id sorts first on the same second, so its own
        `_enforce_claim` crowns it over our live foreground record; only the
        held lock stops it.
        """
        dest = self._dest(workspace)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        monkeypatch.setattr(download_state, "_now_iso", lambda: stamp)
        ids = iter(["zzzzzzzzzzzz", "aaaaaaaaaaaa"])
        monkeypatch.setattr(download_state, "new_id", lambda: next(ids))
        monkeypatch.setattr(models, "_spawn_download_worker", MagicMock(side_effect=AssertionError("spawned")))
        refusals: list = []

        def submit_mid_transfer(*args, **kwargs):
            with pytest.raises(typer.Exit) as exc:
                models._submit_background_download(
                    url="https://example.com/m.safetensors",
                    dest=dest,
                    downloader="httpx",
                    needs_civitai_auth=False,
                    needs_hf_auth=False,
                )
            refusals.append(exc.value.exit_code)

        self._transfer(monkeypatch, submit_mid_transfer)

        self._download()

        assert refusals == [1]
        env = json_renderer()
        assert env["error"]["code"] == "model_download_in_flight"
        assert env["error"]["details"]["download_id"] == "zzzzzzzzzzzz"
        assert env["error"]["details"]["kind"] == "foreground"
        # The submit withdrew; ours finished.
        assert [(s.id, s.status) for s in download_state.list_all(workspace)] == [("zzzzzzzzzzzz", "completed")]

    @pytest.mark.parametrize("iteration", range(3))
    def test_twelve_simultaneous_foreground_runs_accept_exactly_one(
        self, workspace, monkeypatch, json_renderer, iteration
    ):
        """The acceptance criterion for the foreground race, run for real.

        Twelve threads into one destination with the transfer stubbed out — the
        foreground mirror of `TestAtomicDestinationClaim`'s twelve-submit test,
        and repeated for the same reason: the failure this closes is
        probabilistic, so a single green pass would prove very little. In-process
        the window is narrow — the record writes serialize under the GIL — so the
        deterministic tests above are the real pins and this one is the
        end-to-end acceptance run.

        Every accepted run holds its claim until all twelve have resolved, so a
        refusal can never be a merely *sequential* run that arrived after the
        winner released — which the CLI allows, and
        `test_the_released_destination_is_downloadable_again` pins.
        """
        dest = workspace / self.DEST[0] / f"race-{iteration}.safetensors"
        start = threading.Barrier(12)
        resolved = threading.Barrier(12)

        def wait_resolved() -> None:
            try:
                resolved.wait(timeout=30)
            except threading.BrokenBarrierError:
                pass

        monkeypatch.setattr(models, "download_file", lambda *a, **kw: wait_resolved())

        accepted: list[str] = []
        refused: list[str] = []
        errors: list[BaseException] = []

        def run() -> None:
            start.wait()
            try:
                models.download(
                    None,
                    url="https://example.com/m.safetensors",
                    relative_path=self.DEST[0],
                    filename=dest.name,
                )
            except typer.Exit as exit_:
                # One envelope per renderer instance, so the refusal is read off
                # the exception rather than off stdout, as in the submit race.
                refused.append(f"{exit_.exit_code}:{getattr(exit_, 'comfy_error_message', '')}")
                wait_resolved()
            except BaseException as e:  # noqa: BLE001 - reported, not swallowed
                errors.append(e)
                wait_resolved()
            else:
                accepted.append("ok")

        threads = [threading.Thread(target=run) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert errors == []
        assert not any(t.is_alive() for t in threads)
        assert len(accepted) == 1, f"{len(accepted)} foreground runs were accepted"
        assert len(refused) == 11
        assert all(message.startswith("1:") and str(dest) in message for message in refused), refused

        # The winner released on its way out, and every loser withdrew: one
        # terminal record for this destination, and its claim free again.
        (mine,) = [s for s in download_state.list_all(workspace) if s.dest == str(dest)]
        assert mine.status == "completed"
        claim = download_state.claim_path(models._dest_key(dest))
        assert download_state.read_claim(claim) == mine.id
        assert _is_lockable(claim)

    def test_a_stale_claim_is_adopted_and_the_download_proceeds(self, workspace, monkeypatch, json_renderer):
        """A claim outliving the download it points at must not wedge the
        destination: nobody holds its lock, so it is restamped and held."""
        claim = self._claim(workspace)
        _plant_claim(claim, "deadbeefcafe", str(self._dest(workspace)))
        # Stub `prune`, as the `--background` equivalent does: its claim sweep
        # would clear the orphan first, and what is under test here is
        # `_acquire_dest_claim`'s own handling.
        monkeypatch.setattr(download_state, "prune", lambda ws: 0)
        held = self._held_during_transfer(workspace, monkeypatch)

        self._download()

        (record,) = download_state.list_all(workspace)
        assert record.status == "completed"
        assert held == [(record.id, False)]

    # -- release --------------------------------------------------------------

    def _held_during_transfer(self, workspace, monkeypatch, raising=None) -> list:
        """Record who owns the claim, and whether it is locked, while the bytes move.

        Asserting only that the claim is free afterwards would pass just as well
        if it had never been taken, so every release test below pins both
        halves: held during the transfer, released after it.
        """
        held: list = []

        def observe(url, dest, headers, **kwargs):
            held.append((_claim_owner(workspace), _is_lockable(self._claim(workspace))))
            if raising is not None:
                raise raising

        self._transfer(monkeypatch, observe)
        return held

    def test_a_completed_transfer_releases_the_claim(self, workspace, monkeypatch, capsys):
        held = self._held_during_transfer(workspace, monkeypatch)

        self._download()

        (record,) = download_state.list_all(workspace)
        assert held == [(record.id, False)]
        assert _is_lockable(self._claim(workspace))
        assert record.status == "completed"

    def test_a_failed_transfer_releases_the_claim(self, workspace, monkeypatch, json_renderer):
        held = self._held_during_transfer(workspace, monkeypatch, DownloadException("connection reset by peer"))

        with pytest.raises(typer.Exit):
            self._download()

        assert json_renderer()["error"]["code"] == "download_failed"
        (record,) = download_state.list_all(workspace)
        assert held == [(record.id, False)]
        assert _is_lockable(self._claim(workspace))
        assert record.status == "failed"

    def test_a_keyboard_interrupt_releases_the_claim(self, workspace, monkeypatch, capsys):
        """Ctrl-C is the documented way out of a foreground download, so it is
        the path most likely to leave a lock behind in a long-lived process."""
        held = self._held_during_transfer(workspace, monkeypatch, KeyboardInterrupt())

        with pytest.raises(KeyboardInterrupt):
            self._download()

        (record,) = download_state.list_all(workspace)
        assert held == [(record.id, False)]
        assert _is_lockable(self._claim(workspace))
        assert record.status == "failed"

    def test_the_released_destination_is_downloadable_again(self, workspace, monkeypatch, capsys):
        """The end-to-end consequence of releasing: back-to-back runs at one
        destination, each taking and dropping the claim. The second adopts the
        first's payload, which names a terminal record."""
        held = self._held_during_transfer(workspace, monkeypatch)

        self._download()
        self._download()

        assert len(held) == 2 and len({owner for owner, _ in held}) == 2
        assert all(owner is not None and not lockable for owner, lockable in held)
        assert _is_lockable(self._claim(workspace))

    def test_the_claim_is_released_only_after_the_terminal_status_lands(self, workspace, monkeypatch, capsys):
        """Order matters the other way round too. A competitor that takes the
        lock the instant we drop it reads our id from the payload, and a
        still-`downloading` record inside the startup grace is a spawn gap to it
        — so it would be refused by a run that is already over."""
        seen: list = []
        real_release = download_state.ClaimLock.release

        def release(lock):
            if lock.held:
                seen.append([s.status for s in download_state.list_all(workspace)])
            return real_release(lock)

        monkeypatch.setattr(download_state.ClaimLock, "release", release)
        self._transfer(monkeypatch)

        self._download()

        assert seen == [["completed"]]

    def test_a_foreground_run_sweeps_a_stranded_claim(self, workspace, monkeypatch, capsys):
        """The foreground path produces claim files now, and a claim file is
        never unlinked on release, so it prunes like a submit does: a claim for
        a destination never re-downloaded must not wait for a `--background`
        submit to be swept."""
        if sys.platform == "win32":
            pytest.skip("the claim sweep never unlinks on Windows")
        stranded = download_state.claim_path("/elsewhere/other.safetensors")
        _plant_claim(stranded, "abcdefabcdef", "/elsewhere/other.safetensors")
        self._transfer(monkeypatch)

        self._download()

        assert not stranded.exists()

    def test_a_failing_prune_does_not_fail_the_download(self, workspace, monkeypatch, capsys):
        monkeypatch.setattr(download_state, "prune", MagicMock(side_effect=RuntimeError("boom")))
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1
        (record,) = download_state.list_all(workspace)
        assert record.status == "completed"

    # -- degradation ----------------------------------------------------------

    def test_an_unusable_claims_directory_still_downloads(self, workspace, monkeypatch, capsys):
        """Bookkeeping must not turn a working download into an error. With
        something squatting where `claims/` should be, the foreground path
        degrades to the advisory guard — the behavior that shipped before this."""
        _squat_every_claims_directory(workspace)
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1
        (record,) = download_state.list_all(workspace)
        assert record.status == "completed"

    def test_a_filesystem_that_cannot_lock_still_downloads(self, workspace, monkeypatch, capsys):
        """Same degradation for a mount with no locking (ENOLCK): no claim is
        held, and the transfer runs under the advisory guard."""

        def cannot_lock(path, **kwargs):
            raise OSError(errno.ENOLCK, "no locks available")

        monkeypatch.setattr(download_state, "lock_claim", cannot_lock)
        monkeypatch.setattr(models, "_claims_degraded_reported", False)
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1
        (record,) = download_state.list_all(workspace)
        assert record.status == "completed"

    def test_an_unusable_claims_directory_keeps_the_advisory_guard(self, workspace, monkeypatch, json_renderer):
        """...and the guard it degrades to still refuses an earlier live rival."""
        _squat_every_claims_directory(workspace)
        rival = _state(dest=str(self._dest(workspace)), status="downloading", pid=1234)
        rival.started_at = "2000-01-01T00:00:00+00:00"
        real_write = download_state.write
        planted: list = []

        def write_then_race(ws, state):
            path = real_write(ws, state)
            if not planted:
                planted.append(real_write(workspace, rival))
            return path

        monkeypatch.setattr(download_state, "write", write_then_race)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))

        with patch("comfy_cli.utils.is_running", return_value=True):
            with pytest.raises(typer.Exit):
                self._download()

        assert json_renderer()["error"]["details"]["download_id"] == rival.id

    def test_a_record_we_could_not_write_claims_nothing(self, workspace, monkeypatch, capsys):
        """`claim is None` skips the claim deliberately: its payload would point
        at a record that does not exist, so holding it would refuse competitors
        with nothing to name them — no better than the advisory guard."""
        monkeypatch.setattr(download_state, "write", MagicMock(side_effect=OSError("read-only file system")))
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1
        assert _claim_files(workspace) == []

    def test_an_unverifiable_pid_claims_nothing(self, workspace, monkeypatch, capsys):
        """Same skip for the other `claim is None` cause."""
        monkeypatch.setattr(download_state, "process_create_time", lambda pid: None)
        calls = self._transfer(monkeypatch)

        self._download()

        assert len(calls) == 1
        assert _claim_files(workspace) == []


class TestSubmitEnvelope:
    def _submit(self, workspace, monkeypatch, **kwargs):
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)
        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path="models/loras",
            filename="m.safetensors",
            background=True,
            **kwargs,
        )

    def test_emits_the_submit_envelope(self, workspace, monkeypatch, json_renderer):
        self._submit(workspace, monkeypatch)
        env = json_renderer()

        assert env["ok"] is True
        assert env["command"] == "model download"
        data = env["data"]
        assert set(data) == {"download_id", "pid", "dest", "total_bytes", "status"}
        assert data["pid"] == 31337
        assert data["total_bytes"] is None
        assert data["status"] == "starting"
        assert data["dest"] == str(workspace / "models" / "loras" / "m.safetensors")
        assert Path(data["dest"]).is_absolute()

    def test_writes_a_state_file_the_worker_has_not_claimed_yet(self, workspace, monkeypatch, json_renderer):
        """The submitter never writes a pid — only the worker does, together
        with the start time that proves the pid is still that worker."""
        self._submit(workspace, monkeypatch)
        download_id = json_renderer()["data"]["download_id"]

        state = download_state.read(workspace, download_id)
        assert (state.pid, state.pid_create_time) == (None, None)
        assert (state.status, state.schema) == ("starting", "download-state/1")
        assert state.url == "https://example.com/m.safetensors"

    def test_a_pidless_starting_record_is_not_declared_dead_immediately(self, workspace, json_renderer, tmp_path):
        """Reconcile has to tolerate the worker's interpreter startup, or every
        poll issued in the first moments would report a phantom failure."""
        state = _state(dest=str(tmp_path / "m.safetensors"), status="starting", pid=None)
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)
        assert json_renderer()["data"]["status"] == "starting"

    def test_a_starting_record_that_never_claims_a_pid_eventually_fails(self, workspace, json_renderer, tmp_path):
        state = _state(dest=str(tmp_path / "m.safetensors"), status="starting", pid=None)
        state.started_at = "2020-01-01T00:00:00+00:00"
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)
        assert json_renderer()["data"]["status"] == "failed"

    def test_creates_the_destination_directory_up_front(self, workspace, monkeypatch, json_renderer):
        self._submit(workspace, monkeypatch)
        assert (workspace / "models" / "loras").is_dir()

    def test_a_fast_worker_is_not_clobbered_by_the_submit_writeback(
        self, workspace, monkeypatch, json_renderer, tmp_path
    ):
        """The submitter records the Popen pid after spawning. A small file can
        already be finished by then, so that write-back must not roll the state
        file back to `starting` and lose the worker's progress."""

        def spawn_and_finish(state_file, log_file):
            state = download_state.read_path(state_file)
            state.pid = 999
            state.status = "completed"
            state.total_bytes = state.completed_bytes = 4096
            download_state.write_path(state_file, state)
            return 999

        monkeypatch.setattr(models, "_spawn_download_worker", spawn_and_finish)
        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path="models/loras",
            filename="m.safetensors",
            background=True,
        )

        data = json_renderer()["data"]
        assert data["status"] == "completed"
        assert data["total_bytes"] == 4096

        persisted = download_state.read(workspace, data["download_id"])
        assert (persisted.status, persisted.completed_bytes) == ("completed", 4096)

    def test_spawn_failure_is_a_structured_error(self, workspace, monkeypatch, json_renderer):
        def boom(state_file, log_file):
            raise OSError("fork: resource temporarily unavailable")

        monkeypatch.setattr(models, "_spawn_download_worker", boom)
        with pytest.raises(typer.Exit):
            models.download(
                None,
                url="https://example.com/m.safetensors",
                relative_path="models/loras",
                filename="m.safetensors",
                background=True,
            )

        env = json_renderer()
        assert env["ok"] is False
        assert env["error"]["code"] == "download_worker_spawn_failed"
        # ...and the download is recorded as failed rather than left dangling.
        assert download_state.list_all(workspace)[0].status == "failed"

    def test_foreground_is_unchanged_by_the_new_flag(self, workspace, monkeypatch, capsys):
        """Without --background the transfer still runs inline and nothing detaches."""
        monkeypatch.setattr(models, "_spawn_download_worker", MagicMock(side_effect=AssertionError))
        calls = []
        monkeypatch.setattr(models, "download_file", lambda *a, **k: calls.append((a, k)))

        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path="models/loras",
            filename="m.safetensors",
        )

        assert len(calls) == 1
        # The foreground call site *does* pass a progress callback now — it used
        # not to, because there was no record to feed. There is one now, and
        # `total_bytes` on it is what tells `reconcile` a run killed just after
        # the rename finished rather than died mid-transfer.
        assert callable(calls[0][1]["progress_callback"])
        # It *does* now leave a record — a foreground transfer that claims nothing
        # is invisible to every other invocation, which is how two of them ended up
        # writing the same file. The record is a foreground one and it is terminal,
        # so it blocks nothing once this run is over.
        records = download_state.list_all(workspace)
        assert [(r.kind, r.status) for r in records] == [("foreground", "completed")]


class TestSpawnFlags:
    """The detach flags are platform-specific; CI runs both POSIX and Windows."""

    def _capture_popen(self, monkeypatch):
        popen = MagicMock()
        popen.return_value.pid = 4242
        monkeypatch.setattr(subprocess, "Popen", popen)
        return popen

    def test_posix_uses_a_new_session(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        popen = self._capture_popen(monkeypatch)

        pid = models._spawn_download_worker(tmp_path / "s.json", tmp_path / "s.log")

        assert pid == 4242
        kwargs = popen.call_args.kwargs
        assert kwargs["start_new_session"] is True
        assert "creationflags" not in kwargs

    def test_windows_uses_hidden_console_flags(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        # These constants only exist on Windows builds of the stdlib.
        monkeypatch.setattr(subprocess, "DETACHED_PROCESS", 0x8, raising=False)
        monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
        popen = self._capture_popen(monkeypatch)

        models._spawn_download_worker(tmp_path / "s.json", tmp_path / "s.log")

        kwargs = popen.call_args.kwargs
        assert kwargs["creationflags"] == 0x08000000 | 0x200 | 0x01000000
        assert "start_new_session" not in kwargs

    def test_worker_argv_targets_the_hidden_command(self, tmp_path, monkeypatch):
        popen = self._capture_popen(monkeypatch)
        models._spawn_download_worker(tmp_path / "s.json", tmp_path / "s.log")

        argv = popen.call_args.args[0]
        assert argv[:1] == [sys.executable]
        assert argv[1:5] == ["-m", "comfy_cli", "model", "_download-worker"]
        assert argv[-2:] == ["--state", str(tmp_path / "s.json")]

    def test_stdio_is_detached_and_the_log_is_appended(self, tmp_path, monkeypatch):
        log = tmp_path / "s.log"
        log.write_text("previous run\n")
        popen = self._capture_popen(monkeypatch)

        models._spawn_download_worker(tmp_path / "s.json", log)

        kwargs = popen.call_args.kwargs
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.STDOUT
        assert kwargs["stdout"].mode == "ab"
        # opened for append -> the prior run's output survives
        assert log.read_text() == "previous run\n"


# ---------------------------------------------------------------------------
# 5. poll verbs
# ---------------------------------------------------------------------------


class TestPollVerbs:
    def test_status_envelope_shape(self, workspace, json_renderer, tmp_path):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 50)
        state = _state(dest=str(dest), status="downloading", pid=os.getpid(), total_bytes=200)
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)
        env = json_renderer()

        assert env["ok"] is True
        assert env["command"] == "model download-status"
        assert env["data"] == {
            "id": state.id,
            "status": "downloading",
            "kind": "background",
            "completed_bytes": 50,
            "total_bytes": 200,
            "percent": 25.0,
            "elapsed_seconds": env["data"]["elapsed_seconds"],
            "dest": str(dest),
            "error": None,
        }

    def test_status_percent_is_null_without_a_total(self, workspace, json_renderer, tmp_path):
        state = _state(dest=str(tmp_path / "m"), status="downloading", pid=os.getpid(), total_bytes=None)
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)
        assert json_renderer()["data"]["percent"] is None

    def test_status_reconciles_a_dead_worker_and_persists_it(self, workspace, json_renderer, tmp_path):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 200)
        state = _state(dest=str(dest), status="downloading", pid=2**22 - 1, total_bytes=200)
        download_state.write(workspace, state)

        with patch("comfy_cli.utils.is_running", return_value=False):
            models.download_status(None, download_id=state.id)

        assert json_renderer()["data"]["status"] == "completed"
        # The correction is written back so the next poll is cheap.
        assert download_state.read(workspace, state.id).status == "completed"

    def test_polling_a_live_worker_does_not_rewind_its_state_file(self, workspace, json_renderer, tmp_path):
        """A poll re-derives byte counts from stat() every time, so it must not
        write its (already stale) in-memory copy back over a live worker."""
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(dest=str(dest), status="downloading", pid=os.getpid(), total_bytes=200, completed_bytes=10)
        path = download_state.write(workspace, state)

        # The worker races ahead between our read and any write-back.
        state.completed_bytes = 150
        download_state.write_path(path, state)
        dest.write_bytes(b"x" * 150)

        models.download_status(None, download_id=state.id)

        assert json_renderer()["data"]["completed_bytes"] == 150
        assert download_state.read(workspace, state.id).completed_bytes == 150

    def test_unknown_id_is_a_structured_error(self, workspace, json_renderer):
        with pytest.raises(typer.Exit):
            models.download_status(None, download_id="nosuchid1234")

        env = json_renderer()
        assert env["ok"] is False
        assert env["error"]["code"] == "download_not_found"
        assert env["error"]["hint"]

    def test_downloads_lists_newest_first(self, workspace, json_renderer, tmp_path):
        old = _state(dest=str(tmp_path / "a"), status="completed", started_at="2020-01-01T00:00:00+00:00")
        new = _state(dest=str(tmp_path / "b"), status="completed", started_at="2030-01-01T00:00:00+00:00")
        download_state.write(workspace, old)
        download_state.write(workspace, new)

        models.downloads(None)
        env = json_renderer()

        assert env["command"] == "model downloads"
        assert env["data"]["total"] == 2
        assert [row["id"] for row in env["data"]["downloads"]] == [new.id, old.id]
        assert set(env["data"]["downloads"][0]) == {
            "id",
            "status",
            "kind",
            "completed_bytes",
            "total_bytes",
            "percent",
            "elapsed_seconds",
            "dest",
            "error",
        }

    def test_downloads_on_an_empty_workspace(self, workspace, json_renderer):
        models.downloads(None)
        env = json_renderer()
        assert env["data"] == {"total": 0, "downloads": []}

    def test_cancel_kills_the_worker_and_removes_the_partial(self, workspace, json_renderer, tmp_path):
        # aria2 is the downloader that writes straight to the destination, so it
        # is the one whose unfinished bytes are found *at* `dest`.
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(
            dest=str(dest),
            status="downloading",
            downloader="aria2",
            pid=5150,
            pid_create_time=1.0,
            total_bytes=100,
            completed_bytes=10,
        )
        download_state.write(workspace, state)

        # Alive for the identity check, then gone once it has been signalled.
        alive = [True, True, False]
        with patch.object(download_state, "is_worker_process", side_effect=lambda *a: alive.pop(0) if alive else False):
            with patch.object(download_state, "kill_worker", return_value=True) as kill:
                models.download_cancel(None, download_id=state.id)

        kill.assert_called_once_with(5150, 1.0)
        assert not dest.exists()

        env = json_renderer()
        assert env["ok"] is True
        assert env["changed"] is True
        assert env["data"]["status"] == "cancelled"
        assert env["data"]["completed_bytes"] == 0
        assert download_state.read(workspace, state.id).status == "cancelled"

    def test_cancel_refuses_a_live_foreground_download(self, workspace, json_renderer, tmp_path):
        """Ticket case 8, and the hazard this whole guard exists for.

        `kill_worker` does `os.killpg(os.getpgid(pid), ...)`. That is safe for a
        background worker because `_spawn_download_worker` gives it its own
        session, so the group holds only it and its children. A *foreground*
        record's pid is the user's own CLI process, sharing the terminal's
        foreground process group — the same killpg would SIGTERM the surrounding
        shell job. So nothing may be signalled, and no sentinel written either.
        """
        state = _state(
            dest=str(tmp_path / "m.safetensors"),
            status="downloading",
            kind="foreground",
            pid=os.getpid(),
            pid_create_time=download_state.process_create_time(os.getpid()),
        )
        download_state.write(workspace, state)

        with patch.object(download_state, "kill_worker") as kill:
            with patch("os.killpg") as killpg:
                with pytest.raises(typer.Exit) as exc:
                    models.download_cancel(None, download_id=state.id)

        assert exc.value.exit_code == 1
        kill.assert_not_called()
        killpg.assert_not_called()
        assert not download_state.cancel_path(workspace, state.id).exists()

        env = json_renderer()
        assert env["ok"] is False
        assert env["error"]["code"] == "model_download_foreground_cancel"
        assert env["error"]["details"]["kind"] == "foreground"
        assert env["error"]["details"]["pid"] == os.getpid()
        assert "Ctrl-C" in env["error"]["hint"]
        # The refusal changed nothing.
        assert download_state.read(workspace, state.id).status == "downloading"

    def test_cancel_of_a_dead_foreground_record_still_sweeps(self, workspace, json_renderer, tmp_path):
        """The other half: once the foreground process is gone there is no group
        left to signal, and its partial file is exactly what the user is trying to
        reclaim — so a dead foreground record takes the normal path.

        Under `--downloader aria2`, which writes straight to the destination, that
        partial *is* the destination — the interleaving hazard that made the
        foreground claim necessary in the first place.
        """
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(
            dest=str(dest),
            status="downloading",
            kind="foreground",
            downloader="aria2",
            pid=5150,
            pid_create_time=1.0,
            total_bytes=100,
        )
        download_state.write(workspace, state)

        with patch.object(download_state, "is_worker_process", return_value=False):
            with patch("comfy_cli.utils.is_running", return_value=False):
                models.download_cancel(None, download_id=state.id)

        env = json_renderer()
        assert env["ok"] is True
        assert env["data"]["status"] == "cancelled"
        assert not dest.exists()

    def test_cancel_still_signals_a_live_background_worker(self, workspace, json_renderer, tmp_path):
        """The guard must key on `kind`, not merely on liveness — an unconditional
        refusal would take `download-cancel` away from the workers it is for."""
        state = _state(dest=str(tmp_path / "m.safetensors"), status="downloading", pid=5150, pid_create_time=1.0)
        download_state.write(workspace, state)
        assert state.kind == "background"

        alive = [True, True, False]
        with patch.object(download_state, "is_worker_process", side_effect=lambda *a: alive.pop(0) if alive else False):
            with patch.object(download_state, "kill_worker", return_value=True) as kill:
                models.download_cancel(None, download_id=state.id)

        kill.assert_called_once_with(5150, 1.0)
        assert json_renderer()["data"]["status"] == "cancelled"

    def test_cancel_writes_the_sentinel_before_signalling(self, workspace, json_renderer, tmp_path):
        """A worker still in interpreter startup has no pid to signal; the
        sentinel is the only thing that reaches it."""
        state = _state(dest=str(tmp_path / "m.safetensors"), status="starting", pid=None)
        download_state.write(workspace, state)

        models.download_cancel(None, download_id=state.id)

        assert download_state.cancel_path(workspace, state.id).exists()
        assert json_renderer()["data"]["status"] == "cancelled"

    def test_cancel_keeps_a_file_that_finished_during_the_kill_window(self, workspace, json_renderer, tmp_path):
        """A worker SIGKILLed after the last byte landed but before it could
        persist `completed` still reads as `downloading`. Deleting its file
        would be silent data loss."""
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 100)
        state = _state(dest=str(dest), status="downloading", pid=5150, total_bytes=100, completed_bytes=10)
        download_state.write(workspace, state)

        with patch.object(download_state, "is_worker_process", return_value=False):
            models.download_cancel(None, download_id=state.id)

        assert dest.exists(), "a fully-downloaded file must never be deleted by cancel"
        assert json_renderer()["data"]["status"] == "completed"

    def test_cancel_of_a_dead_worker_still_clears_the_partial(self, workspace, json_renderer, tmp_path):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(
            dest=str(dest), status="downloading", downloader="aria2", pid=5150, total_bytes=100, completed_bytes=10
        )
        download_state.write(workspace, state)

        with patch.object(download_state, "is_worker_process", return_value=False):
            models.download_cancel(None, download_id=state.id)

        assert not dest.exists()
        assert json_renderer()["data"]["status"] == "cancelled"

    def test_cancel_of_an_httpx_download_never_deletes_the_destination(self, workspace, json_renderer, tmp_path):
        """The httpx downloader only ever writes `dest` via the final rename, so
        a file sitting there mid-transfer is one this download did not create —
        `download_file` promises such a file survives either way — or a rename
        that just landed. Deleting it is data loss for a file we never wrote."""
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"someone else's model")
        state = _state(dest=str(dest), status="downloading", pid=5150, total_bytes=100, completed_bytes=10)
        download_state.write(workspace, state)

        with patch.object(download_state, "is_worker_process", return_value=False):
            models.download_cancel(None, download_id=state.id)

        assert dest.read_bytes() == b"someone else's model"
        assert json_renderer()["data"]["status"] == "cancelled"

    def test_cancel_keeps_an_unknown_length_file_that_the_rename_just_landed(
        self, workspace, json_renderer, monkeypatch, tmp_path
    ):
        """With no Content-Length there is no `total_bytes`, so the `finished`
        check cannot recognise a complete download — and an httpx worker killed
        between its rename and persisting `completed` leaves exactly that. The
        file at `dest` is the finished model; deleting it is silent data loss."""
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"the whole model")
        state = _state(dest=str(dest), status="downloading", pid=None, total_bytes=None)
        download_state.write(workspace, state)

        monkeypatch.setattr(download_state, "stop_worker", lambda *_a, **_k: True)
        models.download_cancel(None, download_id=state.id)

        assert dest.read_bytes() == b"the whole model"

    def test_cancel_of_a_terminal_download_is_a_no_op(self, workspace, json_renderer, tmp_path):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 100)
        state = _state(dest=str(dest), status="completed", total_bytes=100, completed_bytes=100)
        download_state.write(workspace, state)

        with patch.object(download_state, "kill_worker") as kill:
            models.download_cancel(None, download_id=state.id)

        kill.assert_not_called()
        assert dest.exists(), "a completed download's file must never be deleted"
        env = json_renderer()
        assert env["data"]["status"] == "completed"
        assert env["changed"] is False

    def test_cancel_of_an_unknown_id_is_a_structured_error(self, workspace, json_renderer):
        with pytest.raises(typer.Exit):
            models.download_cancel(None, download_id="nosuchid1234")
        assert json_renderer()["error"]["code"] == "download_not_found"


class TestHumanRendering:
    """Pretty mode writes a table to stdout and no envelope."""

    def test_status_renders_a_table(self, workspace, capsys, tmp_path):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 50)
        state = _state(dest=str(dest), status="downloading", pid=os.getpid(), total_bytes=200)
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)

        out = capsys.readouterr().out
        assert state.id in out
        assert "downloading" in out
        assert "25.0%" in out

    def test_status_renders_an_error(self, workspace, capsys, tmp_path):
        state = _state(dest=str(tmp_path / "gone"), status="failed", error="the server returned HTTP 503")
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)
        assert "503" in capsys.readouterr().out

    def test_empty_downloads_renders_a_message(self, workspace, capsys):
        models.downloads(None)
        assert "No downloads found" in capsys.readouterr().out

    def test_unknown_total_renders_without_crashing(self, workspace, capsys, tmp_path):
        state = _state(dest=str(tmp_path / "m"), status="starting", total_bytes=None)
        download_state.write(workspace, state)

        models.downloads(None)
        assert state.id in capsys.readouterr().out


class TestKillWorker:
    def test_no_pid_is_a_no_op(self):
        assert download_state.kill_worker(None) is False
        assert download_state.kill_worker(0) is False
        assert download_state.kill_worker(-1) is False

    @pytest.mark.skipif(sys.platform == "win32", reason="killpg is POSIX-only")
    def test_posix_signals_the_process_group(self, monkeypatch):
        import signal

        killed = []
        monkeypatch.setattr(download_state, "is_worker_process", lambda *a: True)
        monkeypatch.setattr(os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))

        assert download_state.kill_worker(4242, 1.0) is True
        assert killed == [(4242, signal.SIGTERM)]

        assert download_state.kill_worker(4242, 1.0, force=True) is True
        assert killed[-1] == (4242, signal.SIGKILL)

    @pytest.mark.skipif(sys.platform == "win32", reason="killpg is POSIX-only")
    def test_an_already_dead_worker_reports_false(self, monkeypatch):
        monkeypatch.setattr(os, "getpgid", MagicMock(side_effect=ProcessLookupError))
        monkeypatch.setattr("psutil.Process", MagicMock(side_effect=Exception("no such process")))

        assert download_state.kill_worker(4242) is False

    @pytest.mark.skipif(sys.platform == "win32", reason="killpg is POSIX-only")
    def test_a_recycled_pid_is_never_signalled(self, monkeypatch):
        """The worker died and the OS handed its number to something else.
        Signalling it would kill an unrelated process group."""
        killed = []
        monkeypatch.setattr(os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))
        monkeypatch.setattr("psutil.Process", MagicMock(return_value=MagicMock(create_time=lambda: 9999.0)))

        assert download_state.kill_worker(4242, 1.0) is False
        assert killed == []

    def test_a_pid_with_no_recorded_start_time_falls_back_to_argv(self, monkeypatch):
        stranger = MagicMock(cmdline=lambda: ["/usr/bin/vim", "notes.txt"])
        monkeypatch.setattr("psutil.Process", MagicMock(return_value=stranger))
        assert download_state.is_worker_process(4242, None) is False

        worker = MagicMock(cmdline=lambda: [sys.executable, "-m", "comfy_cli", "model", "_download-worker", "--state"])
        monkeypatch.setattr("psutil.Process", MagicMock(return_value=worker))
        assert download_state.is_worker_process(4242, None) is True


class TestMachineOutputIsParseable:
    """The whole point of the envelope is that `jq` / `json.loads` can read it.

    `ui.display_table` writes to its own Rich console on stdout, so a table
    rendered in JSON mode would be prepended to the envelope and break every
    strict consumer.
    """

    def test_status_emits_only_the_envelope(self, workspace, capsys, tmp_path):
        set_renderer(Renderer(mode=OutputMode.JSON, version="test"))
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 50)
        state = _state(dest=str(dest), status="downloading", pid=os.getpid(), total_bytes=200)
        download_state.write(workspace, state)

        models.download_status(None, download_id=state.id)

        out = capsys.readouterr().out
        assert json.loads(out)["data"]["id"] == state.id

    def test_downloads_emits_only_the_envelope(self, workspace, capsys, tmp_path):
        set_renderer(Renderer(mode=OutputMode.JSON, version="test"))
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 50)
        download_state.write(workspace, _state(dest=str(dest), status="downloading", pid=os.getpid(), total_bytes=200))

        models.downloads(None)

        assert json.loads(capsys.readouterr().out)["data"]["total"] == 1


class TestCancellationReachesTheWorker:
    """SIGTERM alone doesn't cancel: a worker that is still starting up has no
    pid to signal, and one wedged in a syscall can outlive the grace period.
    Either way it must not go on downloading — or resurrect a cancelled record.
    """

    def test_worker_exits_without_downloading_when_the_sentinel_is_already_there(
        self, workspace, monkeypatch, tmp_path
    ):
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest), status="starting", pid=None)
        path = download_state.write(workspace, state)
        download_state.request_cancel(download_state.cancel_path(workspace, state.id))

        monkeypatch.setattr(
            models,
            "download_file",
            MagicMock(side_effect=AssertionError("a cancelled download must never transfer bytes")),
        )
        with pytest.raises(typer.Exit) as exc:
            models._download_worker(state_file=str(path))

        assert exc.value.exit_code == 0
        assert download_state.read(workspace, state.id).status == "cancelled"
        assert not dest.exists()

    def test_worker_aborts_mid_transfer_and_clears_the_partial(self, workspace, monkeypatch, tmp_path):
        # aria2 writes through the destination, so that is where its abandoned
        # bytes are; see the httpx counterpart below.
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest), status="starting", downloader="aria2", pid=None)
        path = download_state.write(workspace, state)

        def transfer(url, filepath, headers, downloader, progress_callback, part_tag=None):
            filepath.write_bytes(b"partial")
            # The cancel lands after the transfer is already under way.
            download_state.request_cancel(download_state.cancel_path(workspace, state.id))
            progress_callback(7, 4096)

        monkeypatch.setattr(models, "download_file", transfer)
        monkeypatch.setattr(download_state, "PROGRESS_THROTTLE_S", 0.0)

        with pytest.raises(typer.Exit) as exc:
            models._download_worker(state_file=str(path))

        assert exc.value.exit_code == 0
        final = download_state.read(workspace, state.id)
        assert (final.status, final.completed_bytes) == ("cancelled", 0)
        assert not dest.exists(), "the partial file must not survive the cancel"

    def test_worker_cancel_on_httpx_leaves_the_destination_alone(self, workspace, monkeypatch, tmp_path):
        """`DownloadCancelled` unwinds out of the httpx transfer *before* the
        rename, and `_download_file_httpx` reclaims its own `.part` on the way —
        so the worker has nothing at `dest` to delete, and whatever is there
        belongs to someone else."""
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"a neighbour's file")
        state = _state(dest=str(dest), status="starting", pid=None)
        path = download_state.write(workspace, state)

        def transfer(url, filepath, headers, downloader, progress_callback, part_tag=None):
            download_state.request_cancel(download_state.cancel_path(workspace, state.id))
            progress_callback(7, 4096)

        monkeypatch.setattr(models, "download_file", transfer)
        monkeypatch.setattr(download_state, "PROGRESS_THROTTLE_S", 0.0)

        with pytest.raises(typer.Exit) as exc:
            models._download_worker(state_file=str(path))

        assert exc.value.exit_code == 0
        assert download_state.read(workspace, state.id).status == "cancelled"
        assert dest.read_bytes() == b"a neighbour's file"

    def test_a_transfer_that_beat_the_cancel_keeps_its_file(self, workspace, json_renderer, monkeypatch, tmp_path):
        """Both sides have to agree on this one, or cancel deletes a model that
        the state file calls `completed`."""
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest), status="starting", pid=None)
        path = download_state.write(workspace, state)

        def transfer(url, filepath, headers, downloader, progress_callback, part_tag=None):
            filepath.write_bytes(b"done")
            download_state.request_cancel(download_state.cancel_path(workspace, state.id))

        monkeypatch.setattr(models, "download_file", transfer)
        models._download_worker(state_file=str(path))
        assert download_state.read(workspace, state.id).status == "completed"

        with patch.object(download_state, "is_worker_process", return_value=False):
            models.download_cancel(None, download_id=state.id)

        assert dest.exists()
        assert json_renderer()["data"]["status"] == "completed"

    def test_cancel_reclaims_the_part_file_a_killed_worker_left(self, workspace, json_renderer, monkeypatch, tmp_path):
        """The httpx downloader streams into a `.part` sibling, so a SIGKILLed
        worker's gigabytes are *there*, not at `dest`. Cancel has to sweep them or
        it reports success while reclaiming nothing — the by-hand cleanup this
        command exists to spare the user.
        """
        dest = tmp_path / "m.safetensors"
        part = tmp_path / "m.safetensors.a1b2c3d4.part"
        part.write_bytes(b"y" * 3600)
        state = _state(dest=str(dest), status="downloading", pid=None, total_bytes=13000, completed_bytes=3600)
        download_state.write(workspace, state)

        monkeypatch.setattr(download_state, "stop_worker", lambda *_a, **_k: True)
        models.download_cancel(None, download_id=state.id)

        assert not part.exists(), "the killed worker's partial must be reclaimed"
        assert not dest.exists()
        payload = json_renderer()["data"]
        assert (payload["status"], payload["completed_bytes"]) == ("cancelled", 0)

    def test_cancel_reclaims_the_part_of_an_already_failed_record(self, workspace, json_renderer, tmp_path):
        """The realistic ordering: the SIGKILLed worker's *first* `download-status`
        poll persists reconcile's `failed` verdict, so by the time the user runs
        `download-cancel` the record is already terminal. If that short-circuits
        without sweeping, the multi-GB `.part` is unreclaimable — it is invisible
        to `model list` and `model remove`, which only know about `dest`."""
        dest = tmp_path / "m.safetensors"
        part = tmp_path / "m.safetensors.a1b2c3d4.part"
        part.write_bytes(b"y" * 3600)
        state = _state(
            dest=str(dest),
            status="failed",
            error="worker died before the download finished",
            pid=5150,
            total_bytes=13000,
            completed_bytes=3600,
        )
        download_state.write(workspace, state)

        with patch.object(download_state, "is_worker_process", return_value=False):
            models.download_cancel(None, download_id=state.id)

        assert not part.exists(), "a terminal record's orphaned partial is still the user's disk"
        env = json_renderer()
        assert env["changed"] is True
        assert env["data"]["completed_bytes"] == 0
        assert download_state.read(workspace, state.id).completed_bytes == 0

    def test_cancel_of_a_failed_record_whose_worker_is_alive_sweeps_nothing(self, workspace, json_renderer, tmp_path):
        """A `.part` under an live worker's pen is not ours to delete."""
        dest = tmp_path / "m.safetensors"
        part = tmp_path / "m.safetensors.a1b2c3d4.part"
        part.write_bytes(b"y" * 3600)
        state = _state(dest=str(dest), status="failed", pid=5150, pid_create_time=1.0, total_bytes=13000)
        download_state.write(workspace, state)

        with patch.object(download_state, "is_worker_process", return_value=True):
            with patch("comfy_cli.utils.is_running", return_value=True):
                models.download_cancel(None, download_id=state.id)

        assert part.exists()
        assert json_renderer()["changed"] is False

    def test_cancel_leaves_an_unrelated_neighbour_alone(self, workspace, json_renderer, monkeypatch, tmp_path):
        dest = tmp_path / "m.safetensors"
        neighbour = tmp_path / "m.safetensors.notes.part"
        neighbour.write_bytes(b"a user's own file")
        state = _state(dest=str(dest), status="downloading", pid=None, total_bytes=13000)
        download_state.write(workspace, state)

        monkeypatch.setattr(download_state, "stop_worker", lambda *_a, **_k: True)
        models.download_cancel(None, download_id=state.id)

        assert neighbour.read_bytes() == b"a user's own file"

    def test_cancel_does_not_delete_a_finished_file_when_the_total_was_unknown(
        self, workspace, json_renderer, monkeypatch, tmp_path
    ):
        """The canceller's in-memory copy predates the worker learning the size
        from the response headers; only the file on disk is up to date."""
        dest = tmp_path / "m.safetensors"
        state = _state(dest=str(dest), status="downloading", pid=None, total_bytes=None)
        download_state.write(workspace, state)

        # The worker finishes (and records the total) between our read and the kill.
        def stop(_state, **_kwargs):
            done = download_state.read(workspace, state.id)
            dest.write_bytes(b"x" * 4096)
            done.status, done.total_bytes, done.completed_bytes = "completed", 4096, 4096
            download_state.write(workspace, done)
            return True

        monkeypatch.setattr(download_state, "stop_worker", stop)
        models.download_cancel(None, download_id=state.id)

        assert dest.exists(), "cancel must not delete a model the worker had already finished"
        assert json_renderer()["data"]["status"] == "completed"


class TestCancelIsolatesSiblingDownloads:
    """Two background downloads can legitimately target one destination (the only
    submit-time guard is ``local_filepath.exists()``). Each streams into its own
    ``<dest>.<id>.<token>.part``, so cancelling A must reclaim A's temp (and any
    legacy untagged debris) while leaving B's live temp untouched — otherwise B
    keeps writing into a deleted inode and its closing rename dies with a
    non-retriable ``FileNotFoundError``.
    """

    def _siblings(self, workspace, tmp_path, *, a_status):
        dest = tmp_path / "m.safetensors"
        a = _state(dest=str(dest), status=a_status, pid=5150, total_bytes=13000, completed_bytes=3600)
        b = _state(dest=str(dest), status="downloading", pid=6000, total_bytes=13000, completed_bytes=1000)
        download_state.write(workspace, a)
        download_state.write(workspace, b)

        a_part = tmp_path / f"m.safetensors.{a.id}.a1b2c3d4.part"
        a_part.write_bytes(b"A" * 3600)
        b_part = tmp_path / f"m.safetensors.{b.id}.b2c3d4e5.part"
        b_part.write_bytes(b"B" * 1000)
        legacy = tmp_path / "m.safetensors.c3d4e5f6.part"
        legacy.write_bytes(b"legacy")
        return dest, a, b, a_part, b_part, legacy

    def test_terminal_status_cancel_of_A_spares_Bs_partial(self, workspace, json_renderer, tmp_path):
        """The ``models.py`` terminal-status sweep: A is already ``failed`` (its
        first status poll persisted reconcile's verdict) and its worker is gone."""
        dest, a, b, a_part, b_part, legacy = self._siblings(workspace, tmp_path, a_status="failed")

        with patch.object(download_state, "is_worker_process", return_value=False):
            models.download_cancel(None, download_id=a.id)

        assert not a_part.exists(), "A's own tagged temp must be reclaimed"
        assert not legacy.exists(), "an untagged legacy temp is still reclaimed"
        assert b_part.read_bytes() == b"B" * 1000, "B's live temp must survive A's cancel"
        assert json_renderer()["changed"] is True

    def test_live_cancel_of_A_spares_Bs_partial(self, workspace, json_renderer, monkeypatch, tmp_path):
        """The ``models.py`` live-cancel sweep: A is still ``downloading`` and is
        stopped before its `.part` is swept."""
        dest, a, b, a_part, b_part, legacy = self._siblings(workspace, tmp_path, a_status="downloading")

        monkeypatch.setattr(download_state, "stop_worker", lambda *_a, **_k: True)
        models.download_cancel(None, download_id=a.id)

        assert not a_part.exists(), "A's own tagged temp must be reclaimed"
        assert not legacy.exists(), "an untagged legacy temp is still reclaimed"
        assert b_part.read_bytes() == b"B" * 1000, "B's live temp must survive A's cancel"
        assert json_renderer()["data"]["status"] == "cancelled"


class TestStateFilePermissions:
    """A resolved url can carry a presigned/SAS query token, so these files are
    secrets on a shared host — and a writable one is an attack surface."""

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
    def test_directory_is_owner_only(self, workspace):
        base = download_state.state_dir(workspace)
        assert base.stat().st_mode & 0o777 == 0o700

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
    def test_state_file_is_owner_only(self, workspace):
        path = download_state.write(workspace, _state())
        assert path.stat().st_mode & 0o777 == 0o600

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
    def test_a_preexisting_loose_directory_is_tightened(self, workspace):
        base = workspace / download_state.STATE_DIRNAME
        base.mkdir(mode=0o777)
        assert download_state.state_dir(workspace).stat().st_mode & 0o777 == 0o700


class TestCorruptStateFiles:
    """A tampered or truncated file must read as *absent*, not construct a
    DownloadState that raises a TypeError deep inside kill_worker/reconcile and
    takes `downloads` down with it."""

    @pytest.mark.parametrize(
        "field,value",
        [
            ("pid", "not-a-pid"),
            ("pid", True),
            ("total_bytes", "1024"),
            ("completed_bytes", None),
            ("needs_civitai_auth", "yes"),
            ("error", 42),
            ("dest", ["/tmp/x"]),
            ("pid_create_time", "soon"),
        ],
    )
    def test_a_wrongly_typed_field_reads_as_absent(self, workspace, tmp_path, field, value):
        path = tmp_path / "corrupt.json"
        payload = _state().to_dict()
        payload[field] = value
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert download_state.read_path(path) is None

    def test_a_record_without_kind_reads_as_background(self, workspace, tmp_path):
        """Ticket case 9. Every record written before `kind` existed was a
        detached worker, which is what the dataclass default says."""
        path = tmp_path / "legacy.json"
        payload = _state().to_dict()
        del payload["kind"]
        path.write_text(json.dumps(payload), encoding="utf-8")

        state = download_state.read_path(path)
        assert state is not None
        assert state.kind == "background"
        assert state.is_foreground is False

    @pytest.mark.parametrize("value", ["worker", "", None, 3])
    def test_an_unrecognized_kind_reads_as_the_non_cancellable_one(self, workspace, tmp_path, value):
        """`kind` is the one *tolerant* field: a bad value replaces the field
        rather than rejecting the whole record — and it fails *closed*.

        Rejecting the record is the far more dangerous outcome. A record that
        reads as absent is invisible to the destination-claim scan too, so one
        unrecognized `kind` on a *live* download would un-claim its destination
        and let a second writer into the same file — the exact corruption the
        claim exists to prevent.

        But the substitute cannot be the `background` default, because `kind` is
        what gates a destructive action: `background` reaches `kill_worker`'s
        `os.killpg`. A value we could not parse is no evidence that the pid is a
        detached worker, so it reads as `foreground` — refused by
        `download-cancel`, which is the recoverable way to be wrong.
        """
        path = tmp_path / "odd-kind.json"
        payload = _state().to_dict()
        payload["kind"] = value
        path.write_text(json.dumps(payload), encoding="utf-8")

        state = download_state.read_path(path)
        assert state is not None
        assert state.kind == "foreground"
        assert state.is_foreground is True

    @pytest.mark.parametrize("kind", ["background", "foreground"])
    def test_the_status_row_reports_the_kind(self, kind):
        """`comfy model downloads` is now the only place a foreground download is
        visible, and the two kinds differ in a way a consumer has to act on: a
        live foreground row cannot be cancelled. Without this field the only way
        to find that out is to try `download-cancel` and read the refusal."""
        state = _state(status="downloading")
        state.kind = kind

        assert download_state.status_payload(state)["kind"] == kind

    def test_list_all_skips_a_corrupt_file_instead_of_crashing(self, workspace):
        good = _state()
        download_state.write(workspace, good)
        (download_state.state_dir(workspace) / "bad.json").write_text('{"pid": "nope"}', encoding="utf-8")

        assert [s.id for s in download_state.list_all(workspace)] == [good.id]

    @pytest.mark.parametrize("pid", [-1, 0])
    def test_a_nonpositive_pid_is_screened_before_psutil(self, pid):
        """The field validator only rejects non-ints, so a tampered record can
        carry a negative pid — and `psutil.Process(-1)` raises ValueError, which
        `utils.is_running` does not catch (it catches only NoSuchProcess). Every
        command that reconciles would traceback on one bad file, so screen it
        here the way `is_worker_process`/`kill_worker` already do."""
        state = _state(status="downloading", pid=pid)

        # No `pid_alive` injection: the real liveness helper must never be reached.
        assert download_state.worker_alive(state) is False


class TestWorkerIdentity:
    def test_reconcile_ignores_liveness_when_the_start_time_disagrees(self, tmp_path):
        """A live-but-recycled pid must not pin a dead transfer at `downloading`
        forever — pollers would loop on it indefinitely."""
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(dest=str(dest), status="downloading", pid=4242, pid_create_time=1.0, total_bytes=100)

        with patch("psutil.Process", MagicMock(return_value=MagicMock(create_time=lambda: 9999.0))):
            fresh = download_state.reconcile(state, pid_alive=lambda pid: True)

        assert fresh.status == "failed"

    def test_reconcile_trusts_a_matching_start_time(self, tmp_path):
        dest = tmp_path / "m.safetensors"
        dest.write_bytes(b"x" * 10)
        state = _state(dest=str(dest), status="downloading", pid=4242, pid_create_time=1.0, total_bytes=100)

        with patch("psutil.Process", MagicMock(return_value=MagicMock(create_time=lambda: 1.0))):
            fresh = download_state.reconcile(state, pid_alive=lambda pid: True)

        assert fresh.status == "downloading"


class TestCrossWorkspaceClaims:
    """Downloads run from *different* workspaces at one destination refuse each other.

    comfy-cli#1095. Claims used to live in `<workspace>/.comfy-downloads/claims`,
    so two invocations resolving different workspaces consulted disjoint claim
    directories, both won, and both wrote one file. Since #1094 a typed download
    saves into the folder the running ComfyUI scans, which on Comfy Desktop is a
    shared model library outside every workspace, so that is the default case,
    not an opt-in. The destination here is such a shared folder.
    """

    @pytest.fixture(autouse=True)
    def _short_lock_wait(self, monkeypatch):
        monkeypatch.setattr(models, "SUBMIT_CLAIM_LOCK_TIMEOUT_S", 0.1)

    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        """Two workspaces, a switch between them, and a destination outside both."""
        a = tmp_path / "ws-a"
        b = tmp_path / "ws-b"
        a.mkdir()
        b.mkdir()
        current = {"ws": a}
        monkeypatch.setattr(models, "get_workspace", lambda: current["ws"])
        monkeypatch.setattr(models, "_spawn_download_worker", lambda state_file, log_file: 31337)

        class Env:
            ws_a = a
            ws_b = b
            dest = tmp_path / "shared-library" / "loras" / "m.safetensors"

            @staticmethod
            def use(ws: Path) -> None:
                current["ws"] = ws

        return Env

    @staticmethod
    def _submit(dest: Path) -> None:
        models._submit_background_download(
            url="https://example.com/m.safetensors",
            dest=dest,
            downloader="httpx",
            needs_civitai_auth=False,
            needs_hf_auth=False,
        )

    @staticmethod
    def _foreground(dest: Path) -> None:
        # An absolute `--relative-path`, which is how a destination outside the
        # workspace is addressed; `get_workspace() / relative_path` keeps it.
        models.download(
            None,
            url="https://example.com/m.safetensors",
            relative_path=str(dest.parent),
            filename=dest.name,
        )

    @staticmethod
    def _claim(dest: Path) -> Path:
        return download_state.claim_path(models._dest_key(dest))

    # -- the shared root --------------------------------------------------------

    def test_the_override_redirects_the_claims_directory_owner_only(self, tmp_path, monkeypatch):
        """The override names a parent: comfy-cli owns, chmods and sweeps only its
        own subdirectory, never a directory the user pointed at."""
        parent = tmp_path / "elsewhere"
        parent.mkdir()
        parent.chmod(0o755)
        monkeypatch.setenv(download_state.CLAIMS_DIR_ENV, str(parent))
        root = parent / download_state.GLOBAL_CLAIMS_DIRNAME

        assert download_state.global_state_dir() == root
        assert download_state.claims_dir() == root
        assert root.is_dir()
        if sys.platform != "win32":
            assert root.stat().st_mode & 0o777 == download_state.STATE_DIR_MODE
            assert parent.stat().st_mode & 0o777 == 0o755

    def test_a_relative_override_is_refused_rather_than_resolved_per_directory(self, monkeypatch):
        """Two shells in different directories would resolve `claims` to two
        directories, both win, and both write: the race this closes."""
        monkeypatch.setenv(download_state.CLAIMS_DIR_ENV, "claims")
        with pytest.raises(OSError):
            download_state.global_state_dir()

    def test_the_suite_never_claims_outside_its_own_tmp_path(self, tmp_path):
        """The autouse fixture in tests/conftest.py, checked: a case that forgets
        about it must not lock files in the developer's real config directory."""
        assert download_state.claims_dir().is_relative_to(tmp_path)

    def test_with_no_home_directory_claims_degrade_rather_than_go_relative(self, monkeypatch):
        """`expanduser` leaves `~` in place with no home directory. A relative
        claims directory would be per working directory, so refuse it; callers
        degrade to the advisory scan and the download still runs."""
        monkeypatch.delenv(download_state.CLAIMS_DIR_ENV)
        monkeypatch.setattr(download_state, "_default_config_dir", lambda: os.path.join("~", ".config", "comfy-cli"))

        with pytest.raises(OSError):
            download_state.global_state_dir()

    def test_with_no_shared_directory_the_workspace_keeps_its_own_claims(self, env, monkeypatch, caplog):
        """No home (or a read-only one) must not cost the in-workspace refusal:
        submitter and worker both fall back to the workspace's own directory."""
        monkeypatch.setenv(download_state.CLAIMS_DIR_ENV, "relative")
        monkeypatch.setattr(models, "_shared_claims_unavailable_reported", False)
        env.use(env.ws_a)
        state_dir = download_state.state_dir(env.ws_a)
        expected = download_state.workspace_claims_dir(env.ws_a) / download_state.claim_filename(
            models._dest_key(env.dest)
        )

        with caplog.at_level(logging.WARNING):
            assert models._dest_claim_path(env.dest) == expected
        assert download_state.claim_path(models._dest_key(env.dest), state_dir) == expected
        assert "shared download claims directory is unavailable" in caplog.text

    def test_every_workspace_resolves_one_claim_for_one_destination(self, env):
        """One resolver for submitter and worker, and no workspace in it."""
        env.use(env.ws_a)
        from_a = models._dest_claim_path(env.dest)
        env.use(env.ws_b)
        from_b = models._dest_claim_path(env.dest)

        assert from_a == from_b == self._claim(env.dest)

    # -- background vs background -----------------------------------------------

    def test_a_submit_inside_another_workspaces_spawn_gap_is_refused(self, env, json_renderer):
        """The case the per-workspace claim could not see at all. A's worker has
        not taken the lock yet, so B gets it, and must read A's payload, follow it
        to A's record, and refuse rather than read "no record here" as stale."""
        env.use(env.ws_a)
        self._submit(env.dest)
        first = json_renderer()["data"]["download_id"]

        env.use(env.ws_b)
        _reset_envelope()
        with pytest.raises(typer.Exit):
            self._submit(env.dest)

        err = json_renderer()["error"]
        assert err["code"] == "model_download_in_flight"
        assert err["details"]["download_id"] == first
        assert err["details"]["kind"] == "background"
        assert download_state.list_all(env.ws_b) == []
        assert download_state.read_claim(self._claim(env.dest)) == first

    def test_a_held_claim_from_another_workspace_names_its_holder(self, env, json_renderer):
        env.use(env.ws_a)
        holder = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="downloading", pid=4242)
        state_file = download_state.write(env.ws_a, holder)

        env.use(env.ws_b)
        with _claim_holder_process(self._claim(env.dest), holder.id, str(env.dest), state_file):
            with patch("comfy_cli.utils.is_running", return_value=True):
                with pytest.raises(typer.Exit):
                    self._submit(env.dest)

        err = json_renderer()["error"]
        assert download_state.list_all(env.ws_b) == []
        if sys.platform == "win32":
            # The holder's byte-range lock blocks the unlocked payload read, so
            # the refusal cannot name the holder (see `_refuse_held_claim`).
            assert err["code"] in {"model_download_in_flight", "model_download_claim_contested"}
            return
        assert err["code"] == "model_download_in_flight"
        assert err["details"]["download_id"] == holder.id
        # The hint selects A's workspace: `download-status` looks ids up there.
        assert err["details"]["workspace"] == str(env.ws_a)
        assert f'--workspace "{env.ws_a}"' in err["hint"]

    @pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL has no Windows equivalent")
    def test_a_sigkilled_holder_in_another_workspace_frees_the_destination(self, env, json_renderer):
        env.use(env.ws_a)
        holder = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="downloading", total_bytes=4096)
        claim = self._claim(env.dest)
        with _claim_holder_process(claim, holder.id, str(env.dest)) as proc:
            holder.pid = proc.pid
            holder.pid_create_time = download_state.process_create_time(proc.pid)
            state_file = download_state.write(env.ws_a, holder)
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)

            env.use(env.ws_b)
            self._submit(env.dest)

        data = json_renderer()["data"]
        assert data["download_id"] != holder.id
        assert download_state.read_claim(claim) == data["download_id"]
        assert state_file.exists(), "B must not touch A's record"

    def test_a_finished_download_in_another_workspace_does_not_wedge_the_destination(self, env, json_renderer):
        env.use(env.ws_a)
        done = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="completed")
        state_file = download_state.write(env.ws_a, done)
        _plant_claim_with_state(self._claim(env.dest), done.id, str(env.dest), state_file)

        env.use(env.ws_b)
        self._submit(env.dest)

        data = json_renderer()["data"]
        assert download_state.read_claim(self._claim(env.dest)) == data["download_id"]
        assert download_state.read(env.ws_a, done.id).status == "completed"

    def test_an_unresolvable_payload_is_refused_only_inside_the_startup_grace(self, env, json_renderer, monkeypatch):
        """A pointer we will not follow cannot be proven dead, so it holds the
        destination for the startup grace at most, judged on the payload's own
        stamp, then reads as stale. Never forever."""
        claim = self._claim(env.dest)
        _write_claim_payload(
            claim,
            {"download_id": "aaaaaaaaaaaa", "dest": str(env.dest), "created_at": _stamp(1), "state": "relative.json"},
        )
        env.use(env.ws_b)
        with pytest.raises(typer.Exit):
            self._submit(env.dest)
        assert json_renderer()["error"]["code"] == "model_download_claim_contested"
        assert download_state.read_claim(claim) == "aaaaaaaaaaaa"

        _write_claim_payload(
            claim,
            {
                "download_id": "aaaaaaaaaaaa",
                "dest": str(env.dest),
                "created_at": _stamp(download_state.STARTUP_GRACE_S + 5),
                "state": "relative.json",
            },
        )
        _reset_envelope()
        self._submit(env.dest)
        assert download_state.read_claim(claim) == json_renderer()["data"]["download_id"]

    # -- foreground ---------------------------------------------------------------

    def test_a_foreground_download_refuses_another_workspaces_submit(self, env, json_renderer, monkeypatch):
        env.use(env.ws_a)
        self._submit(env.dest)
        first = json_renderer()["data"]["download_id"]

        env.use(env.ws_b)
        monkeypatch.setattr(models, "download_file", MagicMock(side_effect=AssertionError("a transfer started")))
        _reset_envelope()
        with pytest.raises(typer.Exit):
            self._foreground(env.dest)

        err = json_renderer()["error"]
        assert err["code"] == "model_download_in_flight"
        assert err["details"]["download_id"] == first

    def test_a_running_foreground_download_refuses_both_kinds_from_another_workspace(
        self, env, json_renderer, monkeypatch
    ):
        """Foreground-vs-foreground and background-vs-foreground: A's transfer is
        running (and holding the claim) when B tries each kind."""
        refusals: list[dict] = []

        def transfer(*args, **kwargs):
            env.use(env.ws_b)
            for attempt in (self._submit, self._foreground):
                _reset_envelope()
                with pytest.raises(typer.Exit):
                    attempt(env.dest)
                refusals.append(json_renderer()["error"])
            env.use(env.ws_a)

        monkeypatch.setattr(models, "download_file", transfer)
        env.use(env.ws_a)
        _reset_envelope()
        self._foreground(env.dest)

        assert download_state.list_all(env.ws_b) == []
        if sys.platform == "win32":
            # Same byte-range lock limit as above: the refusal may be unnamed.
            assert {r["code"] for r in refusals} <= {"model_download_in_flight", "model_download_claim_contested"}
            return
        assert [r["code"] for r in refusals] == ["model_download_in_flight"] * 2
        assert {r["details"]["kind"] for r in refusals} == {"foreground"}

    # -- the worker and the sweep ---------------------------------------------------

    def test_a_worker_treats_another_workspaces_starting_submit_as_live(self, env):
        env.use(env.ws_a)
        starting = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="starting", pid=None)
        a_file = download_state.write(env.ws_a, starting)
        mine = download_state.write(env.ws_b, _state(id="bbbbbbbbbbbb", dest=str(env.dest)))
        payload = {"download_id": starting.id, "dest": str(env.dest), "created_at": _stamp(1), "state": str(a_file)}

        assert models._claim_owner_live(mine, payload) is True

        starting.status = "completed"
        download_state.write(env.ws_a, starting)
        assert models._claim_owner_live(mine, payload) is False

    @pytest.mark.skipif(sys.platform == "win32", reason="a claim file is never unlinked on Windows")
    def test_the_sweep_keeps_a_claim_another_workspace_is_starting_and_drops_a_dead_one(self, env):
        env.use(env.ws_a)
        live = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="starting", pid=None)
        live_file = download_state.write(env.ws_a, live)
        live_claim = self._claim(env.dest)
        _plant_claim_with_state(live_claim, live.id, str(env.dest), live_file)
        other = env.dest.with_name("other.safetensors")
        dead_claim = self._claim(other)
        _plant_claim_with_state(
            dead_claim, "cccccccccccc", str(other), env.ws_a / ".comfy-downloads" / "cccccccccccc.json"
        )

        download_state.prune(env.ws_b)

        assert live_claim.exists()
        assert not dead_claim.exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="a claim file is never unlinked on Windows")
    def test_prune_drains_the_pre_1095_per_workspace_claims(self, env):
        legacy = download_state.workspace_claims_dir(env.ws_a)
        legacy.mkdir(parents=True)
        old = legacy / download_state.claim_filename(models._dest_key(env.dest))
        _plant_claim(old, "dddddddddddd", str(env.dest))

        download_state.prune(env.ws_a)

        assert not old.exists()

    def test_an_unreadable_or_corrupt_holder_record_never_crashes_the_submit(self, env, json_renderer):
        """A pointer into another workspace reaches a file we did not write. Bytes
        that are not UTF-8 JSON read as no record (stale); the submit goes on."""
        env.use(env.ws_a)
        bad = download_state.state_dir(env.ws_a) / "aaaaaaaaaaaa.json"
        bad.write_bytes(b"\xff\xfe not json")
        _plant_claim_with_state(self._claim(env.dest), "aaaaaaaaaaaa", str(env.dest), bad)

        env.use(env.ws_b)
        self._submit(env.dest)
        assert download_state.read_claim(self._claim(env.dest)) == json_renderer()["data"]["download_id"]

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permission bits")
    def test_a_holder_record_we_cannot_open_is_refused_inside_the_grace(self, env, json_renderer):
        """Unreadable is not gone. A fresh payload whose record we cannot open is
        held for the startup grace, exactly like one we cannot resolve."""
        env.use(env.ws_a)
        holder = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="starting", pid=None)
        state_file = download_state.write(env.ws_a, holder)
        _plant_claim_with_state(self._claim(env.dest), holder.id, str(env.dest), state_file)
        state_file.chmod(0)
        try:
            env.use(env.ws_b)
            with pytest.raises(typer.Exit):
                self._submit(env.dest)
        finally:
            state_file.chmod(0o600)
        assert json_renderer()["error"]["code"] == "model_download_claim_contested"
        assert download_state.read_claim(self._claim(env.dest)) == holder.id

    def test_a_pointer_with_a_nul_byte_is_unresolved_not_a_crash(self, env, json_renderer):
        claim = self._claim(env.dest)
        _write_claim_payload(
            claim,
            {
                "download_id": "aaaaaaaaaaaa",
                "dest": str(env.dest),
                "created_at": _stamp(1),
                "state": "/x\x00/.comfy-downloads/aaaaaaaaaaaa.json",
            },
        )
        env.use(env.ws_b)
        with pytest.raises(typer.Exit):
            self._submit(env.dest)
        assert json_renderer()["error"]["code"] == "model_download_claim_contested"

    def test_a_late_worker_does_not_overwrite_a_file_another_download_finished(self, env):
        """A's worker boots after the grace; B took the claim, finished, and wrote
        the file. A must not adopt B's finished claim and replace the file."""
        env.use(env.ws_a)
        late = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="starting", pid=None)
        late_file = download_state.write(env.ws_a, late)
        done = _state(id="bbbbbbbbbbbb", dest=str(env.dest), status="completed")
        done_file = download_state.write(env.ws_b, done)
        _plant_claim_with_state(self._claim(env.dest), done.id, str(env.dest), done_file)
        env.dest.parent.mkdir(parents=True)
        env.dest.write_bytes(b"B's finished file")

        transfer = MagicMock(side_effect=AssertionError("a transfer started"))
        with patch.object(models, "download_file", transfer):
            with pytest.raises(typer.Exit):
                models._download_worker(str(late_file))

        transfer.assert_not_called()
        assert env.dest.read_bytes() == b"B's finished file"
        record = download_state.read_path(late_file)
        assert record.status == "failed"
        assert record.error == "another download claimed this destination first"

    @pytest.mark.skipif(sys.platform == "win32", reason="a claim file is never unlinked on Windows")
    def test_the_sweep_keeps_a_claim_whose_record_it_cannot_open(self, env):
        if os.geteuid() == 0:
            pytest.skip("root reads any file")
        env.use(env.ws_a)
        holder = _state(id="aaaaaaaaaaaa", dest=str(env.dest), status="starting", pid=None)
        state_file = download_state.write(env.ws_a, holder)
        claim = self._claim(env.dest)
        _plant_claim_with_state(claim, holder.id, str(env.dest), state_file)
        state_file.chmod(0)
        try:
            download_state.prune(env.ws_b)
        finally:
            state_file.chmod(0o600)
        assert claim.exists()

    def test_the_shared_sweep_leaves_temp_files_alone(self, env):
        """Only a workspace's own claims directory ever held the old staging files."""
        stray = download_state.claims_dir() / "someone-elses.tmp"
        stray.write_text("x", encoding="utf-8")
        old = time.time() - download_state.CLAIM_TMP_MAX_AGE_S - 60
        os.utime(stray, (old, old))

        download_state.prune(env.ws_a)

        assert stray.exists()


def _plant_claim_with_state(path: Path, download_id: str, dest: str, state_file: Path) -> None:
    """`_plant_claim`, with the record pointer a submitter in any workspace stamps."""
    lock = download_state.lock_claim(path)
    assert lock is not None, f"the claim at {path} was already held"
    try:
        lock.write_payload(download_id, dest, state_file)
    finally:
        lock.release()


def _write_claim_payload(path: Path, payload: dict) -> None:
    """Stamp an arbitrary payload under the lock, as a hand-edited or foreign claim would read."""
    lock = download_state.lock_claim(path)
    assert lock is not None
    try:
        body = json.dumps(payload).encode("utf-8")
        fd = lock._descriptor()
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, body)
    finally:
        lock.release()
