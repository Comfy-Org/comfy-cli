"""`download-status` must not overwrite a record that moved on since it was read.

A poll loads a `downloading` record, its worker then writes `completed` and exits,
and reconciling the stale copy against the now-dead pid says `failed`. Writing that
verdict back erased the finished download's record (CodeRabbit on #1339).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from comfy_cli import download_state
from comfy_cli.command.models import models


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.setattr(models, "get_workspace", lambda: ws)
    return ws


def _downloading(workspace) -> download_state.DownloadState:
    state = download_state.new(url="https://example.com/m.safetensors", dest=str(workspace / "m.safetensors"))
    state.status = "downloading"
    state.pid = 4242
    download_state.write(workspace, state)
    return download_state.read(workspace, state.id)


def test_a_record_completed_after_the_read_is_not_overwritten(workspace):
    stale = _downloading(workspace)

    # The worker finishes between this reader's load and its write-back.
    done = download_state.read(workspace, stale.id)
    done.status = "completed"
    done.total_bytes = done.completed_bytes = 3
    (workspace / "m.safetensors").write_bytes(b"abc")
    download_state.write(workspace, done)

    with patch("comfy_cli.utils.is_running", return_value=False):
        fresh, _ = models._reconciled(stale)

    assert fresh.status == "completed"
    assert download_state.read(workspace, stale.id).status == "completed"


def test_an_unchanged_record_still_gets_its_correction(workspace):
    stale = _downloading(workspace)

    with patch("comfy_cli.utils.is_running", return_value=False):
        fresh, changed = models._reconciled(stale)

    assert (fresh.status, changed) == ("failed", True)
    assert download_state.read(workspace, stale.id).status == "failed"


def test_a_record_removed_after_the_read_is_not_recreated(workspace):
    stale = _downloading(workspace)
    download_state.state_path(workspace, stale.id).unlink()

    with patch("comfy_cli.utils.is_running", return_value=False):
        fresh, _ = models._reconciled(stale)

    assert fresh.status == "failed"
    assert download_state.read(workspace, stale.id) is None


def test_an_unreadable_state_dir_on_the_reread_reports_without_writing(workspace, monkeypatch):
    stale = _downloading(workspace)
    writes = []
    monkeypatch.setattr(download_state, "write", lambda *a, **k: writes.append(a))

    def boom(*_a, **_k):
        raise PermissionError("state dir")

    monkeypatch.setattr(download_state, "read", boom)
    with patch("comfy_cli.utils.is_running", return_value=False):
        fresh, _ = models._reconciled(stale)

    assert fresh.status == "failed"
    assert writes == []
