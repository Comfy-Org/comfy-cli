"""``comfy jobs`` — list, status, and live-watch ComfyUI prompts.

The ComfyUI server already speaks WebSocket: node-execution events are pushed
over ``/ws?clientId=…`` tagged with the ``prompt_id`` they belong to. We use
that channel as the live "push" feed — no daemon, no polling.

One thing that channel is *not* is a broadcast: the executor addresses every
execution event (``executing`` / ``executed`` / ``progress_state`` /
``execution_cached`` / ``execution_success``) to the socket of the session that
submitted the prompt (``send_sync(..., server.client_id)`` in ComfyUI's
``execution.py``, delivered by ``PromptServer.send_json`` only to that one
``sid``). A watcher that connects with a *fresh* ``clientId`` therefore receives
nothing at all — so ``jobs watch`` re-attaches with the submitting client_id
(see ``_select_watch_client_id``).

Three subcommands:

- ``comfy jobs ls``        — combine ``/queue`` (running + pending) and
                              ``/history`` (recent completions) into one
                              ordered list.
- ``comfy jobs status``    — one-shot snapshot of a single prompt_id from
                              ``/history``.
- ``comfy jobs watch``     — live-tail the WS feed, filter on prompt_id,
                              emit events as they arrive (pretty progress
                              bar or NDJSON depending on mode).
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

import typer
from websocket import WebSocket, WebSocketException, WebSocketTimeoutException

from comfy_cli import cancellation, execution_errors, jobs_state, tracking
from comfy_cli.cloud_project import CloudProjectOption
from comfy_cli.env_checker import check_comfy_server_running
from comfy_cli.host_port import report_usage_error
from comfy_cli.host_port import resolve_host_port as _resolve_host_port
from comfy_cli.http import USAGE_SOURCE_HEADERS, ResponseTooLarge, authed_urlopen, plain_urlopen, read_capped
from comfy_cli.local_address import (
    add_local_headers,
    encode_path_prefix,
    local_base_url,
    local_ws_connect,
    local_ws_url,
)
from comfy_cli.local_hints import local_not_running_hint
from comfy_cli.output import get_renderer
from comfy_cli.output.sanitize import sanitize, sanitize_markup
from comfy_cli.utils import parse_rfc3339
from comfy_cli.where import cloud_preflight_or_exit

if TYPE_CHECKING:
    from comfy_cli.jobs_state import JobState

app = typer.Typer(no_args_is_help=True, help="List, inspect, and live-watch ComfyUI prompts.")


def _is_pid_alive(pid: int) -> bool:
    """Check if a process with the given PID is still running.

    Uses ``psutil.pid_exists`` — never ``os.kill(pid, 0)``, which on Windows
    routes through ``GenerateConsoleCtrlEvent`` (0 == CTRL_C_EVENT) and, on
    Python <= 3.13.1, can fall through to ``TerminateProcess`` and kill the
    probed process (python/cpython gh-58689).
    """
    if pid <= 0:
        return False
    import psutil

    try:
        return psutil.pid_exists(pid)
    except (OverflowError, ValueError, OSError):
        # `watcher_pid` comes off a deliberately tolerant JSON load with no
        # range check, so a corrupt or hand-edited state file can carry a pid
        # psutil can't even look up (out-of-range -> OverflowError; Windows
        # OpenProcess -> OSError). One bad record must read as dead, not abort
        # the scan and take `comfy jobs ls` down with it.
        return False


# Same discriminator (and tolerance) the download-worker liveness check uses.
_PID_CREATE_TIME_TOLERANCE_S = 1.0


def _is_watcher_alive(state: JobState) -> bool:
    """True while ``state``'s watcher pid is live *and still that watcher*.

    Liveness alone is not proof of identity: pids get recycled (aggressively on
    Windows) and job state files outlive the runs that wrote them by days, so a
    bare existence check eventually pins a dead job at ``running`` behind a
    stranger's process — never reaped, never visible under ``--orphaned``. The
    watcher records its own start time next to its pid, so the pair either
    matches a live process or it doesn't; this mirrors
    ``download_state.is_worker_process``.

    Records written before that field existed carry ``None`` and fall back to
    liveness alone — exactly what they got before.
    """
    pid = state.watcher_pid
    if pid is None or pid <= 0:
        return False
    if not _is_pid_alive(pid):
        return False
    if state.watcher_pid_create_time is None:
        return True
    try:
        import psutil

        started = psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001 — gone, or not ours to inspect
        return False
    return abs(started - state.watcher_pid_create_time) <= _PID_CREATE_TIME_TOLERANCE_S


# Host/port resolution (`resolve_host_port`) is shared with `comfy run` via
# `comfy_cli.host_port`; imported above as `_resolve_host_port` to preserve the
# call sites in this module unchanged.
#
# Every machine-reachable call site is wrapped in `report_usage_error(renderer,
# command=...)`. A rejected `--host`/`--port` raises `typer.BadParameter`, which
# click renders as a human usage panel on stderr and exits 2 — leaving stdout
# *empty* in JSON/NDJSON mode, while every other failure in this module ends
# with an `ok:false` envelope. The context manager emits that terminating
# envelope and re-raises, so the exit-2 usage contract is unchanged and pretty
# mode is untouched (click still prints the message, exactly once). `command=`
# matches the subcommand each site's success envelope reports, so a consumer
# dispatching on `command` sees one value per subcommand, not `jobs` on failure
# and `jobs ls` on success. The lone exception is `_watch_ls` — pretty-only by
# construction, see the comment there.


def _server_or_error(host: str, port: int, *, raise_on_missing: bool = True) -> bool:
    """Return True if the server is up. If ``raise_on_missing`` is True (the
    default) we emit the error envelope and exit; if False, we return False so
    the caller can fall back to a different source (e.g. on-disk state files).
    """
    if check_comfy_server_running(port, host):
        return True
    if not raise_on_missing:
        return False
    renderer = get_renderer()
    renderer.error(
        code="server_not_running",
        message=f"ComfyUI not running on {host}:{port}",
        hint=local_not_running_hint(f"{host}:{port}", launch="run: comfy launch"),
        details={"host": host, "port": port},
    )
    raise typer.Exit(code=1)


def _read_before_deadline(resp, url: str, deadline: float) -> bytes:
    # A socket timeout only limits idle time. Interrupt the underlying
    # socket even if a buffered read keeps receiving individual bytes.
    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    remaining = deadline - time.monotonic()
    if remaining <= 0 or sock is None:
        raise RuntimeError("cannot read response within deadline")

    def interrupt() -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # response already closed

    timer = threading.Timer(remaining, interrupt)
    timer.daemon = True
    timer.start()
    try:
        body = read_capped(resp, url)
        # Shutdown can look like EOF even with a valid JSON prefix.
        if time.monotonic() >= deadline:
            raise RuntimeError("response deadline expired")
        return body
    finally:
        timer.cancel()


def _http_get_json(url: str, *, timeout: float = 10.0, deadline: float | None = None) -> Any:
    """GET a JSON body from the local ComfyUI server.

    The read is capped (``read_capped``) so a server streaming an endless
    ``/history`` can't OOM the CLI. Every failure — unreachable, oversize,
    non-JSON — leaves as a ``RuntimeError``, which is the single family every
    call site below already catches.

    That promise is why the net is ``OSError`` rather than ``URLError`` (a
    subclass of it). urllib only wraps what the *request* raises; a server that
    accepts the connection and hangs up before answering surfaces as a raw
    ``http.client.RemoteDisconnected`` out of ``getresponse()``, which is an
    ordinary transient — a restarting ComfyUI, a reset connection — and has no
    business reaching a caller as an uncaught traceback. ``HTTPException``
    covers its siblings that are not ``OSError`` at all (``IncompleteRead``,
    ``BadStatusLine``).
    """
    req = add_local_headers(urllib.request.Request(url, headers=USAGE_SOURCE_HEADERS))
    try:
        with plain_urlopen(req, timeout=timeout) as resp:
            body = read_capped(resp, url) if deadline is None else _read_before_deadline(resp, url, deadline)
            result = json.loads(body)
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError("response deadline expired")
            return result
    except (OSError, http.client.HTTPException) as e:
        raise RuntimeError(f"failed to GET {url}: {e}") from e
    except ResponseTooLarge as e:
        raise RuntimeError(str(e)) from e
    except ValueError as e:
        # json.JSONDecodeError is a ValueError — a non-JSON 200 (captive
        # portal, proxy error page) must look like any other GET failure to
        # callers, not crash them with an uncaught decode error.
        raise RuntimeError(f"failed to parse JSON from {url}: {e}") from e


# ---------------------------------------------------------------------------
# Terminal job verdict — shared helper for `jobs watch` (local + cloud)
# ---------------------------------------------------------------------------

# Terminal job status -> (ok, error_code, exit_code). A failed or cancelled job
# must surface ok:false + non-zero exit so `comfy --json jobs watch $ID && next`
# stops. Mirrors `run --wait` (command/run/__init__.py).
_TERMINAL_VERDICT: dict[str, tuple[bool, str | None, int]] = {
    "completed": (True, None, 0),
    "error": (False, "execution_error", 1),
    "cancelled": (False, "cancelled", 130),
}


def _emit_terminal(renderer, payload: dict, *, command: str, where: str | None = None) -> None:
    """Emit a job's terminal envelope with ok/exit derived from its status.

    completed -> ok:true exit 0; error -> ok:false exit 1; cancelled -> exit 130.
    Unknown statuses default to ok:true exit 0 (non-terminal/best-effort).
    """
    status = str(payload.get("status") or "unknown")
    ok, code, exit_code = _TERMINAL_VERDICT.get(status, (True, None, 0))
    if ok:
        renderer.emit(payload, command=command, where=where)
        return
    err = payload.get("error")
    raw = err.get("message") if isinstance(err, dict) and err.get("message") else None
    if not raw:
        # Cloud snapshots (_cloud_status_snapshot) carry the failure text at
        # top-level `error_message`; the local WS path carries the decoded
        # execution_error event dict under `details`.
        raw = payload.get("error_message") or payload.get("details")
    message = raw if isinstance(raw, str) else None
    hint = None
    # This whole payload becomes `renderer.error(details=...)`, and a cloud
    # snapshot's structured record carries the full server traceback — the very
    # blob the trimming below exists to keep out of an envelope. Cap it before
    # the status branches so the `cancelled` path is covered too; the full
    # record stays reachable via `comfy --json jobs status <prompt_id>`.
    structured = payload.get("execution_error")
    if isinstance(structured, dict):
        structured = execution_errors.trim_record(structured)
        payload["execution_error"] = structured
    # A live watch also copies the raw event to `details`, and some callers
    # carry the record as `error`. Both reach the envelope; redact them here,
    # whatever the status, because the traceback rewrite below only replaces
    # `details` when the event has a traceback.
    if isinstance(payload.get("details"), dict):
        payload["details"] = execution_errors.redact_record(payload["details"])
    if isinstance(err, dict):
        err = execution_errors.redact_record(err)
        payload["error"] = err
    if status == "error":
        # Classify the structured record itself when the cloud snapshot
        # carries one: re-parsing the flattened one-liner would JSON-sniff an
        # `exception_message` that is itself JSON (API nodes commonly raise
        # with raw JSON bodies) and decode it back into a fields-less dict.
        verdict = execution_errors.classify(structured if isinstance(structured, dict) else raw)
        code, message, hint = verdict["code"], verdict["message"], verdict["hint"]
        # The raw server text repeats the full traceback; keep the envelope to
        # the one-line cause + structured tail and leave the full record to
        # `jobs status`.
        if payload.get("error_message"):
            payload["error_message"] = verdict["message"]
        if isinstance(payload.get("details"), dict) and "traceback" in payload["details"]:
            payload["details"] = verdict["details"]
        if isinstance(err, dict):
            payload["error"] = {**err, "code": code, "message": verdict["message"], "details": verdict["details"]}
    renderer.error(
        code=code or "execution_error",
        message=message or f"job {payload.get('prompt_id')} ended in status {status!r}",
        hint=hint,
        details=payload,
        exit_code=exit_code,
        command=command,
    )
    raise typer.Exit(code=exit_code)


# ---------------------------------------------------------------------------
# `jobs ls` — combine /queue + /history
# ---------------------------------------------------------------------------


# Row statuses that mean "this job failed" — the ones an `error_code` is
# meaningful alongside. `completed` is terminal but deliberately absent.
_ERROR_STATUSES = frozenset({"error", "cancelled"})

# Cloud's raw job statuses → the row vocabulary above. One shared map, owned by
# ``jobs_state`` so ``job_watcher`` (which imports this module) can use the same
# copy without an import cycle. The failure spellings matter here — an unmapped
# `non_retryable_error` / `lost` / `canceled` misses `_ERROR_STATUSES` and
# silently drops the state file's `error_code` for exactly the jobs that failed.
_CLOUD_ROW_STATUS_MAP = jobs_state.CLOUD_STATUS_ALIASES


@dataclass(frozen=True)
class JobRow:
    prompt_id: str
    status: str  # "running" | "pending" | "completed" | "error" | "cancelled" | "allocated" | "executing"
    queue_position: int | None
    elapsed_seconds: float | None
    workflow_size: int | None  # number of nodes
    outputs: int
    where: str = "local"  # "local" | "cloud"
    workflow_path: str | None = None  # set when sourced from a state file
    updated_at: str | None = None  # ISO timestamp, set for state-file rows
    # `error.code` off the state file (e.g. "server_died", "execution_error",
    # "watcher_crashed"). Without it a listing can say a job is in `error` and
    # name its workflow, but never say *why* — which is the whole point of the
    # state file surviving a server death. Only ever set alongside a status in
    # `_ERROR_STATUSES`: the watcher parks a transient `watcher_poll_error` on
    # the state file of a job that is still healthily `running`, and that is a
    # poll blip, not this row's failure cause.
    error_code: str | None = None


def _state_error_code(err: Any, status: Any) -> str | None:
    """Pull ``error.code`` out of a state file's ``error`` blob, or None.

    Returns None unless ``status`` is one of ``_ERROR_STATUSES``. A non-failed
    job can carry an ``error`` blob: ``job_watcher._poll_local_once`` /
    ``_poll_cloud_once`` record ``watcher_poll_error`` when a single poll
    raises, leave the status at ``queued``/``running``, and only clear it on a
    later poll that actually returns a snapshot — so an in-flight job can hold
    that code for many cycles. Surfacing it as ``error_code`` would advertise a
    failure cause for a job that has not failed.

    ``jobs_state.read`` keeps known keys' values untouched, so a hand-edited or
    truncated file can carry a non-dict ``error`` (or a non-string ``code``) —
    neither may reach the emitted envelope, where ``error_code`` is typed
    ``string | null``.
    """
    if status not in _ERROR_STATUSES:
        return None
    if not isinstance(err, dict):
        return None
    code = err.get("code")
    return code if isinstance(code, str) and code else None


def _state_str(value: Any) -> str | None:
    """Narrow a state-file value to ``str | None`` for the emitted envelope.

    Same defensiveness as ``_state_error_code``, for the fields published as
    ``string | null``: ``jobs_state.read`` type-checks nothing it keeps, and a
    numeric ``updated_at`` from a hand-edited or legacy file would otherwise
    reach ``_merge_jobs``'s ``sort_key`` and raise ``TypeError`` comparing int
    against str — aborting the whole listing, not just one row.
    """
    return value if isinstance(value, str) and value else None


def _state_where(value: Any) -> str:
    """Validate a state file's routing target.

    Missing, empty, or unrecognized (a legacy ``"remote"``) reads as ``local``,
    matching the filter in ``_gather_local_state_files`` — so a row can never be
    scoped as local yet report a ``where`` the schema rejects.
    """
    if isinstance(value, str) and value.startswith("deployment:"):
        from comfy_cli.where import parse_target

        try:
            return parse_target(value)[2]
        except ValueError:
            return "local"
    return value if value in ("local", "cloud") else "local"


def _sweep_state_tmp_files() -> None:
    """Sweep atomic-write temps stranded in the jobs state dir.

    Same unclean deaths the ``watcher_crashed`` reap in
    :func:`_gather_local_state_files` exists for — a watcher SIGKILLed mid-write
    leaves a ``<prompt_id>.json.<token>.tmp`` corpse nothing will ever collect.
    Purely hygiene, so it rides the ``jobs ls`` reap rather than earning a
    command of its own, and its count is never surfaced.

    Deliberately *not* inside ``_gather_local_state_files``: that one is a
    read-only listing helper, and ``jobs ls --watch`` re-enters it every 2s —
    re-traversing the directory that often to look for hour-old corpses buys
    nothing. Called once per ``jobs ls`` instead, watch or not.
    """
    from comfy_cli import file_utils, jobs_state

    # ``stem_suffix``: every destination this dir owns is ``<prompt_id>.json``,
    # so requiring it keeps the sweep off a coincidental ``<x>.<8 chars>.tmp``
    # that mkstemp's shape alone would happily claim.
    file_utils.cleanup_stale_tmp_files(jobs_state.state_dir(), stem_suffix=".json")


def _gather_local_state_files(*, limit: int, orphaned_only: bool = False, where: str | None = None) -> list[JobRow]:
    """Read every state file in the jobs state dir → JobRow.

    This is the canonical "what did *I* submit via this CLI" view —
    independent of whether the server is reachable. Surfaces async submits
    that the user otherwise wouldn't see in `jobs ls`.

    When ``orphaned_only`` is True, return only rows whose state file
    has ``error.code == "watcher_crashed"`` — jobs where the
    background watcher died and was reaped. Useful for cleanup.

    ``where`` scopes the rows to one routing target (``"local"`` /
    ``"cloud"``) so a ``--where local`` listing can't surface cloud jobs
    submitted in an earlier run. A state file whose ``where`` is missing or
    empty counts as ``"local"``. ``None`` (the default) keeps the unfiltered
    union view — used by ``jobs ls --all`` and ``--orphaned``.
    """
    import re as _re

    from comfy_cli import jobs_state

    # Reasonable prompt_ids are alphanumeric + dashes + underscores (UUIDs,
    # short hex IDs). Anything wilder (e.g. legacy MagicMock leak from tests)
    # is filtered so ``jobs ls`` stays clean.
    _SANE_ID = _re.compile(r"^[A-Za-z0-9_-]{1,128}$")
    rows: list[JobRow] = []
    state_dir = jobs_state.state_dir()
    for path in sorted(state_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not _SANE_ID.match(path.stem):
            continue
        state = jobs_state.read(path.stem)
        if state is None:
            continue
        # Reap stale watchers: if the job is non-terminal and the watcher
        # PID is recorded but dead, mark the job as errored so it doesn't
        # sit as "running" forever.
        #
        # The verdict is re-derived from a re-read INSIDE the record's own
        # lock, because everything above is a snapshot and this scan races
        # live writers: `run --wait` now stamps its foreground pid too, so the
        # window between the liveness probe and this write is one an ordinary
        # `comfy run --wait` finishing normally can land its terminal
        # `completed` write in — and `jobs ls --watch` re-runs the whole scan
        # every refresh tick. Writing the snapshot back unconditionally would
        # overwrite that verdict, and the outputs recorded with it, with a
        # generic `watcher_crashed`.
        if (
            not state.is_terminal
            and state.watcher_pid is not None
            and state.watcher_pid > 0
            and not _is_watcher_alive(state)
        ):
            # Keyed on the filename, not `state.prompt_id`: the stem is what
            # was read (and is already filter-validated above), so a record
            # whose stored id disagrees with its file can't send the lock and
            # the re-read to a different record than the one being reaped.
            with jobs_state.locked(path.stem) as fresh:
                if fresh is not None:
                    if (
                        not fresh.is_terminal
                        and fresh.watcher_pid is not None
                        and fresh.watcher_pid > 0
                        and not _is_watcher_alive(fresh)
                    ):
                        fresh.status = "error"
                        fresh.error = {
                            "code": "watcher_crashed",
                            "message": f"Background watcher (pid {fresh.watcher_pid}) is no longer running.",
                            "hint": "re-submit the workflow, or check `comfy jobs status <id>` against the server",
                        }
                        fresh.watcher_pid = None
                        fresh.watcher_pid_create_time = None
                        jobs_state.write(fresh)
                    # Report what is actually on disk either way — whether we
                    # reaped it or the writer we raced beat us to a verdict.
                    state = fresh
        # Scope to the resolved --where target. Done *after* the stale-watcher
        # reap above so cleanup stays where-agnostic no matter which view the
        # caller asked for.
        if where is not None and _state_where(state.where) != where:
            continue
        if orphaned_only:
            err = state.error or {}
            if not (isinstance(err, dict) and err.get("code") == "watcher_crashed"):
                continue
        rows.append(
            JobRow(
                prompt_id=state.prompt_id,
                status=state.status,
                queue_position=None,
                elapsed_seconds=None,
                workflow_size=None,
                outputs=len(state.outputs or []),
                # Same narrowing the filter above uses, so a row can never be
                # scoped as local yet report a `where` outside the published
                # enum (JobRow.where is typed `str` and defaults to "local").
                where=_state_where(state.where),
                workflow_path=_state_str(state.workflow),
                updated_at=_state_str(state.updated_at),
                error_code=_state_error_code(state.error, state.status),
            )
        )
        if len(rows) >= limit:
            break
    return rows


def _parse_epoch(ts: str | None) -> float:
    """Parse an ISO ``updated_at`` to epoch seconds; 0.0 if missing/unparseable.

    Shares the wire parser rather than calling ``fromisoformat`` directly, whose
    Python 3.10 spelling rejects a bare ``Z`` and any sub-second precision but 3
    or 6 digits. State files are stamped whole-second UTC, so nothing written
    today needs the wider grammar — but a row that did hit it would silently
    sort to epoch 0, below every dated one, exactly where ``jobs ls`` slices its
    ``[:limit]`` and drops a fresh completion.
    """
    if not isinstance(ts, str) or not ts:
        return 0.0
    try:
        return parse_rfc3339(ts).timestamp()
    except ValueError:
        return 0.0


def _merge_jobs(state_rows: list[JobRow], server_rows: list[JobRow]) -> list[JobRow]:
    """Server's view wins for prompts it knows about (fresher status); state
    files fill in everything else (jobs the server doesn't see, e.g. cloud
    jobs viewed from a local-only `jobs ls`).

    "Wins" is per-row, not per-field: several fields exist only on the state
    file, and a server row that supersedes one would otherwise blank them.

    - ``error_code``: neither ``/queue``/``/history`` nor the cloud job list
      carries one, so the cause the state file recorded would be lost. Carried
      across only when *both* views call the job failed — the state file's,
      because a code recorded next to a healthy status is a watcher poll blip
      rather than this job's cause; the server's, so a state file left holding
      a stale ``server_died`` can't contradict a server that now reports the
      prompt as completed.
    - ``workflow_path`` / ``updated_at``: also state-file-only. Blanking
      ``workflow_path`` drops the one field that says *which workflow* a
      prompt_id was, and blanking ``updated_at`` sorts a terminal row to epoch
      0 below every dated one, where the caller's ``[:limit]`` slice can drop a
      fresh completion. Carried whenever the server row has nothing to say.

    ``where`` is deliberately *not* carried: server rows now set it themselves
    (``_cloud_job_to_row`` marks cloud, ``_gather_jobs`` is local by
    construction), so the server row is authoritative.

    The prior row is looked up from a snapshot of ``state_rows`` rather than
    from the accumulating map: ``/queue`` and ``/history`` are fetched
    separately, so one gather can yield two rows for a transitioning prompt
    (``running``, then ``error``), and reading the map would let the first one
    clobber the state row before the second one gets to inherit from it.
    """
    state_by_id: dict[str, JobRow] = {r.prompt_id: r for r in state_rows}
    by_id: dict[str, JobRow] = dict(state_by_id)
    for r in server_rows:
        prior = state_by_id.get(r.prompt_id)
        if prior is not None:
            carried: dict[str, Any] = {}
            if (
                r.error_code is None
                and prior.error_code is not None
                and prior.status in _ERROR_STATUSES
                and r.status in _ERROR_STATUSES
            ):
                carried["error_code"] = prior.error_code
            if r.workflow_path is None and prior.workflow_path is not None:
                carried["workflow_path"] = prior.workflow_path
            if r.updated_at is None and prior.updated_at is not None:
                carried["updated_at"] = prior.updated_at
            if carried:
                r = replace(r, **carried)
        by_id[r.prompt_id] = r

    # Sort: non-terminal first (running/pending/allocated/executing), then
    # terminal ones by updated_at desc (freshest completions first, so the
    # caller's slice keeps the newest results).
    def sort_key(r: JobRow) -> tuple[int, float | str]:
        terminal = r.status in {"completed", "error", "cancelled"}
        if terminal:
            return (1, -_parse_epoch(r.updated_at))
        return (0, "" if not r.updated_at else r.updated_at)

    return sorted(by_id.values(), key=sort_key, reverse=False)


# The five keys the LOCAL listing counts, and the only ones it counts.
_LOCAL_LISTING_MEDIA_KEYS = ("images", "gifs", "videos", "audio", "files")


def _media_item_count(outputs: Any) -> int:
    """The local `jobs ls` output count for a `/history` record's outputs map.

    `len()` of the five media keys, nulls included, every other key ignored.
    Shared with `_nothing_to_show_note` rather than inlined at the one call
    site, so the note that reconciles this number and the row that reports it
    cannot drift onto two different rules.
    """
    if not isinstance(outputs, dict):
        return 0
    return sum(
        len(items)
        for v in outputs.values()
        if isinstance(v, dict)
        for key in _LOCAL_LISTING_MEDIA_KEYS
        for items in [v.get(key) or []]
        if isinstance(items, list)
    )


def _gather_jobs(host: str, port: int, *, limit: int) -> list[JobRow]:
    """Pull running + pending + recent history; merge into a single ordered list."""
    rows: list[JobRow] = []
    try:
        queue = _http_get_json(f"{local_base_url(host, port)}/queue")
    except RuntimeError:
        queue = {"queue_running": [], "queue_pending": []}

    for i, entry in enumerate(queue.get("queue_running") or []):
        prompt_id, wf = _safe_queue_entry(entry)
        rows.append(
            JobRow(
                prompt_id=prompt_id,
                status="running",
                queue_position=None,
                elapsed_seconds=None,
                workflow_size=len(wf) if isinstance(wf, dict) else None,
                outputs=0,
            )
        )
    for i, entry in enumerate(queue.get("queue_pending") or []):
        prompt_id, wf = _safe_queue_entry(entry)
        rows.append(
            JobRow(
                prompt_id=prompt_id,
                status="pending",
                queue_position=i + 1,
                elapsed_seconds=None,
                workflow_size=len(wf) if isinstance(wf, dict) else None,
                outputs=0,
            )
        )

    try:
        history = _http_get_json(f"{local_base_url(host, port)}/history")
    except RuntimeError:
        history = {}
    if not isinstance(history, dict):
        history = {}

    history_items = list(history.items())
    # /history is keyed by prompt_id; values include prompt + outputs. Order
    # isn't documented but recent entries are typically last — pull the tail.
    history_items = history_items[-limit:]
    for prompt_id, body in reversed(history_items):
        if not isinstance(body, dict):
            continue
        status_obj = body.get("status") or {}
        completed = status_obj.get("completed")
        # error: status_str == "error" OR any message of type execution_error
        status_str = "completed" if completed else "error"
        messages = status_obj.get("messages") or []
        for msg in messages:
            if isinstance(msg, list) and msg and msg[0] == "execution_error":
                status_str = "error"
                break
        output_count = _media_item_count(body.get("outputs") or {})
        wf = body.get("prompt") or [None, None, None, None]
        wf_dict = wf[2] if isinstance(wf, list) and len(wf) > 2 else None
        rows.append(
            JobRow(
                prompt_id=str(prompt_id),
                status=status_str,
                queue_position=None,
                elapsed_seconds=None,
                workflow_size=len(wf_dict) if isinstance(wf_dict, dict) else None,
                outputs=output_count,
            )
        )
    return rows


def _safe_queue_entry(entry: Any) -> tuple[str, Any]:
    """ComfyUI /queue rows are [<num>, <prompt_id>, <prompt_dict>, ...]."""
    if isinstance(entry, list) and len(entry) >= 3:
        return str(entry[1]), entry[2]
    return ("?", None)


@app.command(
    "ls",
    help=(
        "List jobs: locally-tracked async submits + server queue/history, "
        "scoped to the resolved --where target (use --all for every target)."
    ),
)
@tracking.track_command("jobs")
def ls_cmd(
    host: Annotated[str | None, typer.Option(help="Server host (defaults to background or 127.0.0.1).")] = None,
    port: Annotated[int | None, typer.Option(help="Server port (defaults to background or 8188).")] = None,
    limit: Annotated[int, typer.Option(help="How many history entries to include.")] = 10,
    where: Annotated[
        str | None,
        typer.Option("--where", help="'local', 'cloud', or 'deployment:<id>'."),
    ] = None,
    local_only: Annotated[
        bool,
        typer.Option(
            "--local-only",
            show_default=False,
            help="Only read the on-disk state files; skip the server query. Useful when offline.",
        ),
    ] = False,
    orphaned: Annotated[
        bool,
        typer.Option(
            "--orphaned",
            show_default=False,
            help=(
                "Show only jobs whose background watcher died (error.code == "
                "watcher_crashed). Implies --local-only because the server "
                "doesn't track watcher liveness."
            ),
        ),
    ] = False,
    all_wheres: Annotated[
        bool,
        typer.Option(
            "--all",
            show_default=False,
            help="Show state-file rows for every target, not just the resolved --where.",
        ),
    ] = False,
    watch: Annotated[
        bool,
        typer.Option(
            "--watch",
            show_default=False,
            help="Live-refresh the table every 2s (pretty mode only). Ctrl-C to exit.",
        ),
    ] = False,
    cloud_project: CloudProjectOption = None,
):
    renderer = get_renderer()

    # Resolve the routing target once: per-command --where flag > COMFY_WHERE
    # env (how the top-level `comfy --where` arrives) > config default. Both
    # the server query and the state-file scope key off this single decision,
    # and it is stamped on the renderer so error envelopes carry it too.
    target_where = _stamp_where(renderer, where, command="jobs ls", host=host, port=port)

    # --orphaned only makes sense for state files (the server doesn't know
    # whether a watcher crashed), so skip the server query in that mode.
    if orphaned:
        local_only = True

    # State-file rows are scoped to the resolved target, so a `--where local`
    # listing can't surface cloud jobs from an earlier run; `--all` restores
    # the union view. `--orphaned` stays unfiltered — watcher cleanup is
    # where-agnostic. `server_rows` are never filtered: they are already
    # scoped by which backend we queried.
    #
    # Both decisions are made *before* the --watch branch so the live table
    # applies exactly the same filters as the one-shot listing.
    state_where = None if (all_wheres or orphaned) else target_where

    if watch and not renderer.is_pretty():
        renderer.error(
            code="json_incompatible",
            message="--watch requires pretty mode (TTY). For JSON, poll with a shell loop.",
            hint="drop --json, or run `while true; do comfy --json jobs ls; sleep 2; done`",
        )
        raise typer.Exit(code=1)

    if target_where == "deployment":
        return _deployment_ls(
            _deployment_decision(where, command="jobs ls"), limit, watch, local_only, orphaned, all_wheres
        )

    # Once per invocation, and above the watch branch rather than inside the
    # gatherer: the live table re-gathers every 2s and would otherwise re-sweep
    # on every refresh. Below the validation above so a rejected invocation
    # touches nothing on disk.
    _sweep_state_tmp_files()

    if watch:
        _watch_ls(
            host=host,
            port=port,
            limit=limit,
            where=where,
            local_only=local_only,
            state_where=state_where,
            orphaned_only=orphaned,
        )
        return

    state_rows = _gather_local_state_files(limit=limit, orphaned_only=orphaned, where=state_where)

    server_rows: list[JobRow] = []
    with report_usage_error(renderer, command="jobs ls"):
        h, p = _resolve_host_port(host, port)
    if not local_only:
        if target_where == "cloud":
            # A missing or rejected credential already emitted an error envelope
            # (preflight, `_cloud_client`, or `_cloud_list_rows`); exit non-zero
            # like `jobs status --where cloud` instead of falling through to a
            # state-only view that would exit 0 after an `ok: false` envelope.
            cloud_preflight_or_exit()
            client = _cloud_client()
            server_rows = _cloud_list_rows(client, limit)
        else:
            try:
                _server_or_error(h, p, raise_on_missing=False)
                server_rows = _gather_jobs(h, p, limit=limit)
            except RuntimeError:
                # Server unreachable — that's fine, state files cover us.
                pass

    rows = _merge_jobs(state_rows, server_rows)[:limit]

    if renderer.is_pretty():
        _render_jobs_pretty(rows, host=h if target_where != "cloud" else "cloud.comfy.org", port=p)
    renderer.emit(
        {
            "host": h,
            "port": p,
            "where": target_where,
            # Which state-file view the caller got: the resolved target, or
            # "all" when the union view was requested (--all/--orphaned).
            "scope": state_where or "all",
            "count": len(rows),
            "jobs": [_row_to_dict(r) for r in rows],
        },
        command="jobs ls",
    )


def _cloud_list_rows(client, limit: int) -> list[JobRow]:
    """``client.list_jobs`` with a refused or unreadable response as a classified envelope."""
    from comfy_cli.comfy_client import CloudProjectRefused, HTTPError, Unauthenticated
    from comfy_cli.command._cloud_errors import emit_status_error

    renderer = get_renderer()
    try:
        return [_cloud_job_to_row(job) for job in client.list_jobs(limit=limit)]
    except CloudProjectRefused:
        # Preserve the project-specific envelope handled by the root command.
        raise
    except Unauthenticated as e:
        renderer.error(code="cloud_unauthorized", message=str(e), hint="run: comfy cloud login")
        raise typer.Exit(code=1) from e
    except HTTPError as e:
        emit_status_error(
            renderer,
            status=e.status,
            retry_after=e.retry_after,
            operation="list",
            message=f"Cloud server refused the job listing (HTTP {e.status}): {e.message}",
            hint="check `details.body` for the server's message",
            details={"status": e.status, "body": (e.body or "")[:1000], "operation": "list"},
            scope_body=e.body,
            www_authenticate=getattr(e, "www_authenticate", None),
            is_cloud=True,
            classify_auth=True,
        )
        raise typer.Exit(code=1) from e
    except (
        http.client.HTTPException,
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as e:
        renderer.error(
            code="cloud_http_error",
            message="Could not read the Cloud job list.",
            hint="check network / `comfy cloud whoami`",
            details={"operation": "list"},
        )
        raise typer.Exit(code=1) from e


def _watch_ls(*, host, port, limit, where, local_only, state_where=None, orphaned_only=False):
    """Rich Live refresh of the jobs table every 2s until Ctrl-C.

    ``state_where`` scopes the state-file rows exactly as the one-shot path
    does (``None`` = the unfiltered union view, i.e. ``--all``), and
    ``orphaned_only`` mirrors ``--orphaned``, so the live table shows the same
    jobs as ``jobs ls``.
    """
    import time

    from rich.live import Live
    from rich.table import Table

    from comfy_cli.output.glyphs import status_glyph

    renderer = get_renderer()
    console = renderer.console()
    # No `report_usage_error` here, unlike every other resolver call site in
    # this module: `ls_cmd` rejects a non-pretty renderer with
    # `json_incompatible` before it can reach `--watch`, so this path is
    # pretty-only by construction and the helper could never emit. Pretty mode
    # wants exactly what click already does — the usage panel on stderr, once.
    h, p = _resolve_host_port(host, port)

    cloud = _is_cloud(where)
    if cloud and not local_only:
        cloud_preflight_or_exit()

    def build_table() -> Table:
        state_rows = _gather_local_state_files(limit=limit, where=state_where, orphaned_only=orphaned_only)
        server_rows: list[JobRow] = []
        if not local_only:
            if cloud:
                server_rows = _cloud_list_rows(_cloud_client(), limit)
            else:
                try:
                    server_rows = _gather_jobs(h, p, limit=limit)
                except Exception:  # noqa: BLE001 — keep watching when the local server is offline
                    pass
        rows = _merge_jobs(state_rows, server_rows)[:limit]

        title_loc = "cloud.comfy.org" if cloud else f"{h}:{p}"
        tbl = Table(
            title=f"Jobs ({title_loc}) — refreshing every 2s · Ctrl-C to exit",
            show_header=True,
            header_style="bold magenta",
            border_style="cyan",
            pad_edge=False,
        )
        tbl.add_column("prompt_id", style="bold white", no_wrap=True, overflow="fold")
        tbl.add_column("status", no_wrap=True)
        tbl.add_column("where", style="dim", no_wrap=True)
        tbl.add_column("outputs", no_wrap=True, justify="right")
        tbl.add_column("workflow", style="dim", overflow="fold")
        for r in rows:
            wf_display = ""
            if r.workflow_path:
                from pathlib import Path

                wf_display = Path(r.workflow_path).name
            tbl.add_row(
                sanitize_markup(r.prompt_id[:8] + "…" if len(r.prompt_id) > 8 else r.prompt_id),
                status_glyph(r.status),
                sanitize_markup(r.where),
                str(r.outputs) if r.outputs else "—",
                sanitize_markup(wf_display),
            )
        if not rows:
            tbl.add_row("[dim]no jobs[/dim]", "", "", "", "")
        return tbl

    try:
        with Live(build_table(), console=console, refresh_per_second=2) as live:
            while True:
                time.sleep(2)
                live.update(build_table())
    except KeyboardInterrupt:
        # Clean exit — Rich Live tears down automatically.
        return


def _row_to_dict(r: JobRow) -> dict:
    return {
        "prompt_id": r.prompt_id,
        "status": r.status,
        "queue_position": r.queue_position,
        "workflow_size": r.workflow_size,
        "outputs": r.outputs,
        "where": r.where,
        "workflow_path": r.workflow_path,
        "updated_at": r.updated_at,
        # Why an `error` row failed, when the state file knows. `jobs status`
        # points callers at `comfy jobs ls` as the escape hatch after a server
        # death, so the hatch has to be able to name the cause.
        "error_code": r.error_code,
    }


def _render_jobs_pretty(rows: list[JobRow], *, host: str, port: int) -> None:
    from rich.table import Table

    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.output.branding import branded_panel
    from comfy_cli.output.glyphs import status_glyph

    renderer = get_renderer()
    is_cloud = str(host).startswith("http") or host == "cloud.comfy.org"
    where_label = "cloud" if is_cloud else "local"
    host_label = host if is_cloud else f"{host}:{port}"

    if not rows:
        empty = "[dim]No jobs.[/dim]\n[dim]→ comfy run --workflow X.json[/dim]"
        renderer.console().print(
            branded_panel(
                empty,
                title="jobs",
                version=ConfigManager().get_cli_version(),
                where=where_label,
                host=host_label,
            )
        )
        return

    tbl = Table(
        show_header=True,
        header_style="bold magenta",
        border_style="dim",
        pad_edge=False,
        expand=True,
    )
    tbl.add_column("prompt_id", style="bold white", no_wrap=True, overflow="fold")
    tbl.add_column("status", no_wrap=True)
    tbl.add_column("queue", no_wrap=True, justify="right")
    tbl.add_column("nodes", no_wrap=True, justify="right")
    tbl.add_column("outputs", no_wrap=True, justify="right")
    for r in rows:
        tbl.add_row(
            sanitize_markup(r.prompt_id[:8] + "…" if len(r.prompt_id) > 8 else r.prompt_id),
            status_glyph(r.status),
            str(r.queue_position) if r.queue_position is not None else "—",
            str(r.workflow_size) if r.workflow_size is not None else "—",
            str(r.outputs) if r.outputs else "—",
        )

    renderer.console().print(
        branded_panel(
            tbl,
            title="jobs",
            version=ConfigManager().get_cli_version(),
            where=where_label,
            host=host_label,
        )
    )


# ---------------------------------------------------------------------------
# `jobs status` — single prompt_id from /history (or /queue if still in flight)
# ---------------------------------------------------------------------------


# What a completed run with an empty outputs map means. `jobs status` and
# `jobs wait` used to report it as a bare `status: completed` with no outputs
# and say nothing else, while `comfy download` explains the case — so the tools
# an agent calls on one job disagreed, and the cloud agent read the silence as
# a dead generation service and re-ran the graph. `wait_cmd` carries this on
# its row too, so a wait answers the question instead of deferring it.
#
# Every clause is deliberately only as strong as the record supports, since a
# note written to stop the agent overstating an outcome must not overstate one
# itself:
#
# * "reported no outputs", not "saved nothing" — a node can write a file and
#   report nothing (ComfyUI's own `CheckpointSave` has `RETURN_TYPES = ()` and
#   returns no UI output).
# * a cache hit is named as *possible*, not as the cause. An empty outputs map
#   does not establish one, and the presence of a save node does not either —
#   `CheckpointSave` is a counterexample to both.
# * the save/preview check comes before the seed advice, as the `download`
#   hint does. Telling a graph with no save node to change its seed walks
#   straight back into the re-run loop this note exists to stop.
_EMPTY_COMPLETION_NOTE = (
    "completed and reported no outputs. Waiting will not produce files. Check that the workflow has "
    "a save or preview node. A cache hit is also possible, so change an input or the seed if you need "
    "to force fresh execution. Some nodes write files without reporting them. This is not a service "
    "outage."
)


# The OTHER way a completion arrives with nothing to show, and the one that
# was still silent: the record DID report output entries, and not one of them
# resolves to a file this tool can fetch or to text it can read.
#
# It is also the half of "the listing and the status must agree on the output
# count" that is fixable in this tool, and the reason they can disagree.
# `jobs ls` counts raw record items — cloud's `/api/jobs` `outputs_count` takes
# every non-null item under every node-output key bar `animated`/`result`, and
# the local listing takes `len()` of the five media keys, nulls included — while
# `jobs status` reports what the extractors can turn into a `/view` URL or a
# text string: dicts carrying a `filename`, and a `text` list of `str`. The
# vocabularies are not the same, so one job legitimately reads as `outputs: 1`
# in the listing and `outputs: []` in the status, with nothing said about why.
# That contradiction is what the reported session read as a dead generation
# service.
#
# Same discipline as the note above: it states what the record carries and
# names a possible cause as possible.
#
# * "cannot resolve", not "produced nothing" — the entry IS a report, in a
#   shape this tool does not consume (a tagger's `{"tags": [...]}`, a
#   bare-string `text`, a dict with no `filename`).
# * a null item gets its own note, because it is the one case where something
#   went wrong rather than merely being unreadable here: a hosted deployment
#   writes `null` into the array for an output it recorded and could not
#   upload. That note does NOT end in "this is not a service outage" — a run
#   whose own output never stored is a failure of that run, just not a general
#   outage — and does not claim re-reading cannot help, since this payload
#   cannot prove the record had settled.
# * it reconciles the listing's count explicitly, with THAT listing's own rule
#   and its actual number, because an agent that sees 1 there and 0 here will
#   otherwise go looking for a lost file.
_UNRESOLVED_OUTPUTS_NOTE = (
    "completed, and reported {entries} that this tool cannot resolve to a file or to text{keys}. "
    "There is nothing to download, and waiting will not change that.{listed} This is not a service outage."
)
_DROPPED_OUTPUTS_NOTE = (
    "completed, and reported {entries} that this tool cannot resolve to a file or to text{keys}. "
    "{subject} no file reference at all (a null entry){cause}. Nothing in this record can be "
    "downloaded.{listed} Re-read the job once in case its record had not settled; past that, an output "
    "was recorded and no file came with it, which is a failure of this run rather than a service outage."
)
_DROPPED_CAUSE_CLOUD = ", which is what a hosted output whose upload did not land leaves behind"
_UNRESOLVED_LISTED_CLAUSE = (
    " `jobs ls` reports {count} for this run, counting entries this payload cannot resolve, so that "
    "count is not a file this tool failed to fetch."
)

# Keys are server-supplied. Bounded and sanitized before they enter the note:
# the note is prose a consumer may print raw, and `rich.Text` forwards `\x1b`
# (the same reason the text preview sanitizes).
_MAX_NOTE_KEYS = 4
_MAX_NOTE_KEY_CHARS = 24


def _listing_output_count(record_outputs: dict, where: str) -> int:
    """What `jobs ls` would report for this record, by THAT listing's own rule.

    The two listings do not count alike, so a note that reconciles one number
    has to know which one it is reconciling:

    * cloud — `/api/jobs` `outputs_count`, written by the server from
      `common.CountOutputs`: every NON-NULL item under every node-output key
      except `animated`/`result`.
    * local — `_local_jobs_rows`' own sum: `len()` of the five media keys,
      NULLS INCLUDED, and no other key counted.

    Stating the wrong one is worse than saying nothing: locally a
    `{"tags": [...]}` run would be told the listing counts entries it shows as
    0, and a `{"images": [None]}` run shows 1 there while the cloud rule says 0.
    """
    if where == "local":
        return _media_item_count(record_outputs)
    count = 0
    for node_output in record_outputs.values():
        if not isinstance(node_output, dict):
            continue
        for key, items in node_output.items():
            if key in ("animated", "result") or not isinstance(items, list):
                continue
            count += sum(1 for item in items if item is not None)
    return count


def _nothing_to_show_note(status: Any, record_outputs: Any, *, where: str = "cloud") -> str | None:
    """What a completed run with nothing to show means, or ``None``.

    Three notes, because there are three observations and they are not the same
    claim:

    * the record reported no output items at all — ``_EMPTY_COMPLETION_NOTE``;
    * it reported items none of which this tool can resolve —
      ``_UNRESOLVED_OUTPUTS_NOTE``;
    * at least one of those items is ``null``, i.e. an output the producer
      recorded with no file reference — ``_DROPPED_OUTPUTS_NOTE``, which is the
      only one of the three where something went wrong rather than merely being
      unreadable here, and is correspondingly the only one that does not end
      "this is not a service outage" flatly or claim another read cannot help.

    ``where`` selects the listing whose count is reconciled, and is why it is a
    parameter rather than a constant: this is called from the local snapshot as
    well as the cloud one. See ``_listing_output_count``.

    Decided on the RAW record outputs rather than on this module's extracted
    `outputs` / `text_outputs` alone, for two reasons, both of which are ways
    of not asserting more than the record establishes:

    * The extractors recognize media entries and a ``text`` list of ``str``.
      A node can report in neither shape — a custom UI key such as a tagger's
      ``{"tags": [...]}``, a bare-string ``text``, non-``str`` text items — and
      deciding the EMPTY note on what they recognized would tell a run that
      *did* report something that it reported nothing. Such a run now gets the
      unresolved note instead of silence, which says what was observed without
      claiming the run reported nothing.
    * A record that carries no ``outputs`` key at all establishes nothing. On
      cloud, completion comes from ``/api/jobs/<id>`` while the record is
      fetched separately, so a status-only record that has not caught up must
      not produce "waiting will not produce files". Requiring the key is what
      closes that; a source with no record at all (the state-file fallback,
      which stores output URLs flat and no node text) passes ``None`` and
      withholds both notes entirely.

    Deliberately NOT also requiring the record's own status to confirm
    completion: ``/api/jobs/<id>`` is the authority on terminal state on cloud
    and the same body's status block already decided it on local, while the
    record's ``status`` is ``omitempty`` — requiring it would silently disable
    these notes on any deployment that omits the field.
    """
    if status != "completed" or not isinstance(record_outputs, dict):
        return None
    # Imported here, not at module scope, like every other use of the client in
    # this module.
    from comfy_cli.comfy_client import extract_output_entries, extract_text_outputs

    # Anything the caller can actually be shown means there is nothing to
    # explain: a file URL, or node text. Checked on the extracted views because
    # that is exactly the question "is there something to show?".
    record = {"outputs": record_outputs}
    if extract_output_entries(record) or extract_text_outputs(record):
        return None

    # Two counts, because they answer two different questions and collapsing
    # them is how a note starts asserting more than it saw:
    #
    # * `total` — everything the record reported that this tool cannot use. It
    #   is what the note's "N output entries" states, so a payload in a shape
    #   nothing here reads has to count: it IS a report. That includes a
    #   bare-string `text`, a non-dict node entry, a legacy `result` path
    #   string, and a present-but-falsy value like `{"text": ""}`.
    # * `dropped` — null items, an output recorded with no file reference.
    #
    # The listing's own count is NOT derived from these; it is computed by that
    # listing's rule in `_listing_output_count`, so the reconciliation sentence
    # quotes the number the caller would actually see.
    total = 0
    dropped = 0
    keys: list[str] = []
    seen_keys: set[str] = set()
    extra_keys = False

    def note_key(key: Any) -> None:
        # Sanitize and bound FIRST, then dedupe, then cap — in that order, so a
        # key that sanitizes to nothing cannot occupy a slot or trigger the
        # overflow marker, two keys that differ only in stripped bytes cannot
        # render as `a, a`, and collection stays O(1) per item however many
        # distinct keys a hostile or broken record carries.
        nonlocal extra_keys
        name = sanitize(str(key))[:_MAX_NOTE_KEY_CHARS]
        if not name or name in seen_keys:
            return
        if len(keys) >= _MAX_NOTE_KEYS:
            extra_keys = True
            return
        seen_keys.add(name)
        keys.append(name)

    for node_output in record_outputs.values():
        if not isinstance(node_output, dict):
            # A node entry that is not a map at all. Unusable, and still a
            # report — there is no key to name for it. An empty container is
            # not a report, the same way an empty array under a key is not.
            if node_output is not None and node_output != [] and node_output != ():
                total += 1
            continue
        for key, items in node_output.items():
            # `animated` holds `(True,)` boolean flags, which neither listing
            # counts and which are not outputs in any reading.
            if key == "animated":
                continue
            if key == "result":
                # Legacy PreviewUI3D: a dict with a `filename` here IS resolved
                # by the extractor (so this function already returned), and
                # what is left is bare path strings — a report, in a shape
                # nothing here reads. `None` under this key means "no
                # background supplied", not a dropped output, so it is skipped
                # rather than counted as either. Neither listing counts
                # `result` at all, which is why these never reach `dropped` or
                # the reconciliation.
                if isinstance(items, list):
                    present = [item for item in items if item is not None]
                    if present:
                        total += len(present)
                        note_key(key)
                continue
            if not isinstance(items, list):
                # A non-list payload under an output key: `{"text": "a
                # description"}` is the shape the text extractor misses.
                # Tested for absence, not for truthiness — `{"text": ""}` is a
                # node that reported, badly, and must not be called empty.
                if items is not None:
                    total += 1
                    note_key(key)
                continue
            for item in items:
                total += 1
                if item is None:
                    dropped += 1
                note_key(key)

    if total == 0:
        # No node reported a single item — `{}`, `{"images": []}`, or flags
        # only. That is the empty completion, whatever shape the map took.
        return _EMPTY_COMPLETION_NOTE

    entries = "1 output entry" if total == 1 else f"{total} output entries"
    keys_clause = ""
    if keys:
        label = "key" if len(keys) == 1 else "keys"
        more = ", …" if extra_keys else ""
        keys_clause = f" ({label}: {', '.join(keys)}{more})"
    listing = _listing_output_count(record_outputs, where)
    listed_clause = _UNRESOLVED_LISTED_CLAUSE.format(count=listing) if listing else ""

    if not dropped:
        return _UNRESOLVED_OUTPUTS_NOTE.format(entries=entries, keys=keys_clause, listed=listed_clause)
    if dropped == total:
        subject = "It carries" if total == 1 else "All of them carry"
    else:
        subject = "1 of them carries" if dropped == 1 else f"{dropped} of them carry"
    # The upload explanation is a hosted-deployment behaviour; naming it on a
    # local record would be inventing a cause for a shape local ComfyUI does
    # not produce.
    cause = _DROPPED_CAUSE_CLOUD if where != "local" else ""
    return _DROPPED_OUTPUTS_NOTE.format(
        entries=entries, keys=keys_clause, subject=subject, cause=cause, listed=listed_clause
    )


def _state_file_snapshot(st: JobState, *, prompt_id: str, host: str, port: int, server_running: bool) -> dict:
    """Shape a `jobs status` payload out of the on-disk state file.

    Used by both fallback paths — the server being down, and a live server
    that has no record of the prompt — so the two agree on field names.
    ``server_running`` is the one thing that differs between them, and it is
    what tells the caller which fallback it is looking at.
    """
    return {
        "prompt_id": prompt_id,
        "status": st.status,
        # `jobs_state.read` drops unknown keys but does not type-check the ones
        # it keeps, so a hand-edited or truncated file can carry a non-list
        # `outputs`. `list()` would shred a str into characters and raise on a
        # scalar — only trust an actual list.
        "outputs": list(st.outputs) if isinstance(st.outputs, list) else [],
        # Every live `_snapshot()` result carries these three, so a consumer
        # that indexes them on a `jobs status` success payload would hit a
        # `KeyError` on this source alone. The state file records output URLs
        # flat, with no node or item association, so the grouped views cannot
        # be reconstructed from it — they are present but empty, which is the
        # same thing the live queue-hit payload emits.
        "outputs_by_node": {},
        "outputs_by_item": {},
        # Same reasoning, and the same reason it cannot be reconstructed: the
        # state file records output URLs flat and no node text at all. Present
        # but empty, so a consumer indexing it on any `jobs status` success
        # payload stays safe. `source: "state_file"` is how a caller tells this
        # apart from a record-backed `{}` — which is also why this path has no
        # history record to pass to `_nothing_to_show_note` and so never
        # carries either nothing-to-show note.
        "text_outputs": {},
        "workflow_size": None,
        "error": st.error,
        "host": host,
        "port": port,
        "server_running": server_running,
        "source": "state_file",
        "submitted_at": st.submitted_at,
        "updated_at": st.updated_at,
        "workflow": st.workflow,
    }


# Spellings that all name "the local machine". Folded together before a
# state file's recorded host is compared with the queried one, because the two
# are written by different code paths that do NOT agree on spelling:
#
#   * `comfy run`'s `execute()` substitutes the wildcard bind `0.0.0.0` with
#     `127.0.0.1` before it writes the state file, while `resolve_host_port`
#     canonicalizes a wildcard only when it came from `config.background` — an
#     explicit `--host 0.0.0.0`, or a `COMFY_LOCAL_URL` naming it, reaches
#     `jobs status` verbatim. Same env var, same server, two spellings.
#   * `localhost` vs `127.0.0.1` is just which flag the caller happened to type;
#     `resolve_host_port` passes both through unchanged.
#
# A missed match here is a silent FALSE NEGATIVE — the record is discarded and
# the command falls back to the bare `prompt_not_found` envelope, throwing away
# the very `server_died` attribution this fallback exists to preserve.
_LOOPBACK_HOST_SPELLINGS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"})


def _canonical_local_host(host: str) -> str:
    """Fold one host spelling into a form comparable for same-server checks.

    Unbrackets IPv6 literals (``[::1]`` and ``::1`` are the same address —
    brackets are a URL encoding, and `Target.host` stores the raw literal while
    `resolve_host_port` returns the bracketed one), lowercases (hostnames are
    case-insensitive), and collapses every loopback/wildcard spelling onto one.
    Anything else is returned as-is, so a genuinely different host still fails
    the comparison.
    """
    from comfy_cli.env_checker import _unbracket_host

    h = _unbracket_host(str(host).strip()).lower()
    return "127.0.0.1" if h in _LOOPBACK_HOST_SPELLINGS else h


def _read_wait_receipt(prompt_id: str) -> JobState | None:
    """Only return None for a missing file. An unreadable receipt cannot prove absence."""
    record = jobs_state.read(prompt_id)
    if record is not None:
        return record
    # read() also returns None for malformed or unreadable files. stat()
    # distinguishes a missing path from a permission or other I/O failure.
    try:
        jobs_state.state_path(prompt_id).stat()
    except FileNotFoundError:
        return None
    raise OSError("unreadable job state")


def _state_file_for_local_target(
    prompt_id: str, *, host: str, port: int, require_readable: bool = False
) -> JobState | None:
    """Read `prompt_id`'s state file, but only if it answers for THIS local target.

    The file is keyed by prompt_id alone, so an unscoped read will happily
    return a cloud run, or a job from a second local instance on another port,
    and `_state_file_snapshot` would then stamp the *queried* host/port onto
    output URLs belonging to a different server. Everything below is a reason
    the record is not an answer about ``host:port``.
    """
    from comfy_cli import jobs_state

    try:
        st = _read_wait_receipt(prompt_id) if require_readable else jobs_state.read(prompt_id)
    except UnicodeDecodeError:
        if require_readable:
            raise
        return None
    except ValueError:  # unsafe prompt_id — no state file to read
        return None
    except OSError:
        if require_readable:
            raise
        # `read` goes through `state_path` -> `state_dir`, which mkdirs the
        # config root and can fail (read-only or permission-denied home). A
        # traceback here would replace a clean envelope, so treat it as absent
        # — the same guard `_gather_waitable_ids` puts on this call.
        return None
    if st is None or not _record_answers_for_local_target(st, prompt_id, host=host, port=port):
        return None
    return st


def _wait_local_untracked(prompt_id: str, *, host: str, port: int) -> bool:
    try:
        return _state_file_for_local_target(prompt_id, host=host, port=port, require_readable=True) is None
    except (OSError, UnicodeDecodeError):
        return False


def _record_answers_for_local_target(st: JobState, prompt_id: str, *, host: str, port: int) -> bool:
    """True when the state record ``st`` is about ``prompt_id`` on the local ``host:port``."""
    # `state_path` maps "/" and "\" to "_" *before* validating, so read("a/b")
    # resolves to the file for the distinct prompt "a_b". Require the record to
    # name the id we actually asked about.
    if st.prompt_id != prompt_id:
        return False
    if st.where != "local":
        return False
    # host/port are None on files written before they were recorded, so only a
    # positive mismatch disqualifies a record. Compare canonicalized spellings:
    # a literal `!=` rejects `localhost` against `127.0.0.1` (see
    # `_canonical_local_host`), which would silently break this whole fallback.
    if st.host is not None and _canonical_local_host(st.host) != _canonical_local_host(host):
        return False
    if st.port is not None and str(st.port) != str(port):
        return False
    # Two ComfyUI instances behind one proxy share host:port and differ only
    # in path prefix (or scheme). base_url is None on local records written
    # before it was recorded, so those keep the host:port answer above.
    # A malformed saved value (hand-edited, or a non-string the reader kept as
    # is) cannot say which instance ran the job, so the record does not answer;
    # it must not abort the query or a `jobs wait --all` scan either.
    if st.base_url is not None:
        saved = _scheme_and_prefix(st.base_url)
        if saved is None or saved != _scheme_and_prefix(local_base_url(host, port)):
            return False
    return True


def _scheme_and_prefix(url: object) -> tuple[str, str] | None:
    """The scheme and path prefix of a local base URL, for same-server checks.

    Host and port are compared separately with their own canonicalization
    (``localhost`` and ``127.0.0.1`` are one server), so only the parts that
    tell two instances on one address apart are returned here. ``None`` when
    ``url`` is not a parseable string.
    """
    if not isinstance(url, str):
        return None
    try:
        parts = urllib.parse.urlsplit(url)
        # Records written before prefixes were percent-encoded hold the raw
        # spelling (`/a{b}`); encode both sides so they still match (`/a%7Bb%7D`).
        return parts.scheme.lower(), encode_path_prefix(parts.path).rstrip("/")
    except ValueError:
        return None


def _record_terminal_snapshot(prompt_id: str, snap: dict, *, host: str, port: int) -> None:
    """Write a terminal verdict the live server just gave into the job's state record.

    ``comfy jobs ls`` reads the state record, and only the background watcher
    writes a verdict into it. When that watcher is gone (killed, crashed, or
    never started), ``jobs status`` / ``jobs wait`` can see the job finish on
    the server while ``jobs ls`` keeps showing it ``queued`` forever. Record it
    here, under the record's lock, and only when no live watcher owns the record:
    a live watcher writes its own verdict, and a terminal record is never
    overwritten except a synthetic ``watcher_crashed`` reap, which was a guess
    made without the server. ``jobs watch`` does not call this yet. Best effort: a failed write must not change what the command
    reports, because the server's answer is already in hand.
    """
    if snap.get("status") not in ("completed", "error", "cancelled"):
        return
    from comfy_cli.command.job_watcher import apply_local_snapshot

    try:
        # Cheap unlocked look first: taking the lock creates `<id>.lock`, and a
        # prompt this CLI never tracked (UI-submitted, another client) must not
        # leave one behind on every `jobs status`.
        peek = jobs_state.read(prompt_id)
        if peek is None or not _record_may_take_server_verdict(peek):
            return
        # Short lock timeout: this is bookkeeping, and a stuck holder must not
        # hang a read-only command whose answer is already in hand.
        with jobs_state.locked(prompt_id, timeout=_RECORD_LOCK_TIMEOUT_S) as fresh:
            if fresh is None or not _record_may_take_server_verdict(fresh):
                return
            if not _record_answers_for_local_target(fresh, prompt_id, host=host, port=port):
                return
            if fresh.watcher_pid is None and _within_spawn_window(fresh):
                # Async `comfy run` writes the record before it spawns the
                # watcher, which then stamps its pid with a write of its own
                # earlier read. Saving a verdict inside that gap could be
                # walked back to `queued`, so leave a fresh record to its watcher.
                return
            if fresh.watcher_pid is not None and not _is_usable_pid(fresh.watcher_pid):
                # A corrupt or hand-edited pid proves nothing about whether a
                # watcher owns the record, so leave the record as it is. The
                # command still reports the server's answer.
                return
            if fresh.watcher_pid is not None and _is_watcher_alive(fresh):
                return
            if not apply_local_snapshot(fresh, snap):
                return
            fresh.watcher_pid = None
            fresh.watcher_pid_create_time = None
            jobs_state.write(fresh)
    except (OSError, ValueError, TypeError, AttributeError):
        # A corrupt or hand-edited record (wrong field types survive the
        # tolerant reader) must not turn a server answer into a traceback.
        return


# Bound on waiting for a job record's lock in `_record_terminal_snapshot`.
_RECORD_LOCK_TIMEOUT_S = 2.0
# How long after submit a record with no watcher pid is presumed to be awaiting
# the watcher `comfy run` is about to spawn.
_WATCHER_SPAWN_WINDOW_S = 30.0
# Terminal codes that are a guess made without the server's answer (the `jobs
# ls` reap of a dead watcher). A live server verdict may replace these.
_SYNTHETIC_TERMINAL_CODES = frozenset({"watcher_crashed"})


def _is_usable_pid(pid) -> bool:
    """A positive int (not a bool), the only shape a watcher ever stamps."""
    return isinstance(pid, int) and not isinstance(pid, bool) and pid > 0


def _record_may_take_server_verdict(st) -> bool:
    """Non-terminal, or terminal only by a synthetic dead-watcher verdict."""
    if not st.is_terminal:
        return True
    return isinstance(st.error, dict) and st.error.get("code") in _SYNTHETIC_TERMINAL_CODES


def _within_spawn_window(st) -> bool:
    try:
        submitted = datetime.fromisoformat(str(st.submitted_at).replace("Z", "+00:00"))
    except ValueError:
        return False
    if submitted.tzinfo is None:
        submitted = submitted.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - submitted).total_seconds() < _WATCHER_SPAWN_WINDOW_S


def _hint_for_missing_local(prompt_id: str, default: str) -> str:
    """Redirect to `--where cloud` when that is why the local lookup came up empty.

    ``_state_file_for_local_target`` rejects a cloud record silently, which
    leaves the commonest mistake — a cloud job asked about without
    ``--where cloud`` — indistinguishable from a job that never existed. The
    default hints both point at ``comfy jobs ls``, whose scope follows the same
    resolved target, so it would not list that job either. Name the query that
    does work instead.
    """
    from comfy_cli import jobs_state

    try:
        st = jobs_state.read(prompt_id)
    except (ValueError, OSError):
        return default
    if st is None or st.prompt_id != prompt_id or st.where != "cloud":
        return default
    return f"this prompt_id is tracked as a cloud job — try: comfy jobs status {prompt_id} --where cloud"


def _server_confirms_no_record(host: str, port: int, prompt_id: str, *, deadline: float | None = None) -> bool:
    """True only if both `/queue` and `/history` answered and neither knows `prompt_id`.

    `_snapshot` returns None for two very different things: the server has no
    record, or the fetch failed (every `_http_get_json` failure is a
    `RuntimeError`, and `_snapshot` swallows it). Only the first licenses the
    "this job died with an earlier process" inference — reading a stale verdict
    out of a busy or briefly unreachable server would manufacture a
    `server_died` report for a job that is still running fine. The watcher is
    equally careful here (it keeps a grace window before drawing the same
    conclusion), so this demands a positive confirmation rather than trusting
    an absence of evidence.

    ``deadline`` (a ``time.monotonic()`` instant) bounds both requests: none is
    started once it has passed, and each is capped to the time left, so the
    check cannot outlive a caller's overall timeout. Out of time is "not
    confirmed".
    """

    def get_json(url: str) -> Any:
        if deadline is None:
            return _http_get_json(url)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("confirmation deadline expired")
        return _http_get_json(url, timeout=min(10.0, remaining), deadline=deadline)

    try:
        q = get_json(f"{local_base_url(host, port)}/queue")
        hist = get_json(f"{local_base_url(host, port)}/history/{urllib.parse.quote(prompt_id, safe='')}")
    except RuntimeError:
        return False
    return _responses_confirm_absence(q, hist, prompt_id)


def _responses_confirm_absence(q: Any, hist: Any, prompt_id: str) -> bool:
    if not isinstance(q, dict) or not isinstance(hist, dict):
        return False
    if hist:
        # The per-id endpoint returns {} for a miss. An error object or a
        # record for some other id is not confirmation.
        return False
    for key in ("queue_running", "queue_pending"):
        entries = q.get(key)
        if not isinstance(entries, list):
            return False
        for entry in entries:
            pid, _wf = _safe_queue_entry(entry)
            if pid in ("?", prompt_id) or not isinstance(entry[1], str):
                return False
    return True


@app.command("status", help="Show the status of a single prompt_id (local or --where cloud).")
@tracking.track_command("jobs")
def status_cmd(
    prompt_id: Annotated[str, typer.Argument(help="The prompt_id returned by `comfy run`.")],
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
    where: Annotated[
        str | None,
        typer.Option("--where", help="'local' (default), 'cloud', or 'deployment:<id>'."),
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    renderer = get_renderer()
    _label = _stamp_where(renderer, where, command="jobs status", host=host, port=port)
    if _label == "deployment":
        return _deployment_status(prompt_id, _deployment_decision(where, command="jobs status"))
    if _label == "cloud":
        return _cloud_status(prompt_id)

    with report_usage_error(renderer, command="jobs status"):
        h, p = _resolve_host_port(host, port)
    if not _server_or_error(h, p, raise_on_missing=False):
        # Server is down. The on-disk state file (written by `comfy run` and
        # maintained by the async watcher) still knows what this prompt was
        # doing when the server was last seen — a bare `server_not_running`
        # throws that attribution away.
        st = _state_file_for_local_target(prompt_id, host=h, port=p)

        if st is None:
            # Untracked prompt: same envelope as before, byte for byte.
            renderer.error(
                code="server_not_running",
                message=f"ComfyUI not running on {h}:{p}",
                hint=_hint_for_missing_local(prompt_id, local_not_running_hint(f"{h}:{p}", launch="run: comfy launch")),
                details={"host": h, "port": p},
            )
            raise typer.Exit(code=1)

        if st.is_terminal:
            # The job finished before the server stopped — the state file is
            # the authoritative record, so this is a normal result, not an
            # error. Callers branch on `status`/`error`.
            snapshot = _state_file_snapshot(st, prompt_id=prompt_id, host=h, port=p, server_running=False)
            if renderer.is_pretty():
                _render_status_pretty(snapshot, host=h, port=p)
            renderer.emit(snapshot, command="jobs status")
            return

        # Non-terminal: the job was queued/running when the server was last
        # seen, so the server most likely died underneath it. Keep the
        # `server_not_running` code (callers key on it) and attribute.
        renderer.error(
            code="server_not_running",
            message=(
                f"ComfyUI not running on {h}:{p} — job {prompt_id} was {st.status!r} when the server "
                f"was last seen (submitted {st.submitted_at}, last update {st.updated_at}). The server "
                f"may have died while executing it (e.g. killed by the OS on an out-of-memory allocation)."
            ),
            hint=local_not_running_hint(f"{h}:{p}", launch="run: comfy launch")
            + " — then check `comfy jobs ls` for the job's last recorded state",
            details={
                "host": h,
                "port": p,
                "prompt_id": prompt_id,
                "last_known_status": st.status,
                "submitted_at": st.submitted_at,
                "updated_at": st.updated_at,
                "workflow": st.workflow,
            },
        )
        raise typer.Exit(code=1)

    snapshot = _snapshot(h, p, prompt_id)
    if snapshot is None:
        # The server answered, but neither /queue nor /history knows this
        # prompt. That is *not* only "pruned from /history": the documented
        # recovery from a server death is `comfy launch` and then check, and a
        # relaunched ComfyUI is a FRESH process — its empty /queue and /history
        # are precisely what a job that died with the old process looks like.
        # So the state file, which still holds the verdict the watcher wrote
        # (e.g. error.code == "server_died"), is the better answer here.
        #
        # This is the same inference the async watcher already makes: see
        # `_LOST_AFTER_RESTART_S` in `comfy_cli/command/job_watcher.py`, where a
        # prompt missing from a server that came back is finalized as
        # `server_died`. `jobs status` reading the file it wrote keeps the two
        # in agreement rather than having them contradict each other.
        st = _state_file_for_local_target(prompt_id, host=h, port=p)

        # `_snapshot` returning None is not by itself proof the server has no
        # record — it swallows fetch failures too. Confirm before inferring.
        confirmed_absent = _server_confirms_no_record(h, p, prompt_id) if st is not None else False

        if st is not None and st.is_terminal and confirmed_absent:
            # The state file holds a final verdict and the server has positively
            # disowned the prompt — emit the verdict as a normal result, exactly
            # as the server-down path does. The one difference is
            # `server_running: True`, so a caller can tell it is looking at a
            # live server with no record rather than a dead one.
            snapshot = _state_file_snapshot(st, prompt_id=prompt_id, host=h, port=p, server_running=True)
            if renderer.is_pretty():
                _render_status_pretty(snapshot, host=h, port=p)
            renderer.emit(snapshot, command="jobs status")
            return

        if st is not None:
            # Either the record is non-terminal (the watcher never got to write
            # a verdict — it may still be inside its grace window, or it died
            # too), or the server would not confirm the absence. Keep the
            # `prompt_not_found` code — callers key on it — and attach what the
            # file does know, mirroring the server-down non-terminal branch.
            if confirmed_absent:
                tail = "The server may have been restarted since, in which case the job died with the previous process."
            else:
                # Don't assert a death the code has not established.
                tail = (
                    "The server did not answer /queue and /history reliably, so whether it still has a "
                    "record of this job is unknown — retry before treating this as the job's outcome."
                )
            renderer.error(
                code="prompt_not_found",
                message=(
                    f"No prompt with id {prompt_id!r} on {h}:{p} — the local state file last recorded it as "
                    f"{st.status!r} (submitted {st.submitted_at}, last update {st.updated_at}). {tail}"
                ),
                hint="check `comfy jobs ls`; very old prompts may have been pruned from /history",
                details={
                    "prompt_id": prompt_id,
                    "host": h,
                    "port": p,
                    "last_known_status": st.status,
                    "submitted_at": st.submitted_at,
                    "updated_at": st.updated_at,
                    "workflow": st.workflow,
                    "server_confirmed_no_record": confirmed_absent,
                },
            )
            raise typer.Exit(code=1)

        # Untracked prompt: same envelope as before, byte for byte.
        renderer.error(
            code="prompt_not_found",
            message=f"No prompt with id {prompt_id!r} on {h}:{p}.",
            hint=_hint_for_missing_local(
                prompt_id, "check `comfy jobs ls`; very old prompts may have been pruned from /history"
            ),
            details={"prompt_id": prompt_id, "host": h, "port": p},
        )
        raise typer.Exit(code=1)

    _record_terminal_snapshot(prompt_id, snapshot, host=h, port=p)
    if renderer.is_pretty():
        _render_status_pretty(snapshot, host=h, port=p)
    renderer.emit(snapshot, command="jobs status")


def _snapshot(
    host: str, port: int, prompt_id: str, *, deadline: float | None = None, inconclusive: Any = None
) -> dict | None:
    def get_json(url: str) -> Any:
        if deadline is None:
            return _http_get_json(url)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("snapshot deadline expired")
        # Preserve the ordinary per-request cap while ensuring the request
        # cannot outlive the wait command's shared deadline.
        return _http_get_json(url, timeout=min(10.0, remaining), deadline=deadline)

    # First: is it in the queue?
    try:
        q = get_json(f"{local_base_url(host, port)}/queue")
    except RuntimeError:
        q = {}
    for state, key in (("running", "queue_running"), ("pending", "queue_pending")):
        entries = q.get(key) if isinstance(q, dict) else None
        if not isinstance(entries, list):
            continue
        for entry in entries:
            pid, wf = _safe_queue_entry(entry)
            if pid == prompt_id:
                return {
                    "prompt_id": prompt_id,
                    "status": state,
                    "workflow_size": len(wf) if isinstance(wf, dict) else None,
                    "outputs": [],
                    "outputs_by_node": {},
                    "outputs_by_item": {},
                    "text_outputs": {},
                    "host": host,
                    "port": port,
                }

    # Then: history.
    try:
        h = get_json(f"{local_base_url(host, port)}/history/{urllib.parse.quote(prompt_id, safe='')}")
    except RuntimeError:
        return inconclusive
    if not isinstance(h, dict) or prompt_id not in h:
        return None if _responses_confirm_absence(q, h, prompt_id) else inconclusive
    body = h[prompt_id]
    if not isinstance(body, dict):
        return inconclusive
    status_obj = body.get("status") or {}
    completed = bool(status_obj.get("completed"))
    error_detail = None
    interrupted = False
    for msg in status_obj.get("messages") or []:
        if isinstance(msg, list) and msg:
            if msg[0] == "execution_error":
                error_detail = msg[1] if len(msg) > 1 else None
            elif msg[0] == "execution_interrupted":
                interrupted = True
    # Flatten the node-keyed /history outputs into URL entries that keep
    # their producing-node association — same flatten the cloud snapshot
    # uses, so the grouped keys match the cloud envelope shape exactly.
    from comfy_cli import jobs_state
    from comfy_cli.comfy_client import _group_outputs, extract_output_entries, extract_text_outputs

    node_outputs: list[dict] = []
    for entry in extract_output_entries(body):
        q = urllib.parse.urlencode({k: entry[k] for k in ("filename", "subfolder", "type")})
        node_outputs.append({**entry, "url": f"{local_base_url(host, port)}/view?{q}"})
    output_urls = [o["url"] for o in node_outputs]
    # The compose item_map (foreach item -> node ids) lives on the job state
    # file, written at submit time by `comfy run`.
    try:
        job = jobs_state.read(prompt_id)
    except (ValueError, OSError):  # unsafe id or unavailable state dir — no local record
        job = None
    item_map = job.item_map if job is not None else None
    outputs_by_node, outputs_by_item = _group_outputs(node_outputs, item_map)
    # Text/STRING node outputs (image descriptions, ShowText, …) live under
    # outputs[node]["text"] as bare strings, which the URL flatten drops.
    # Additive key: full untruncated strings for `--json`; the pretty
    # renderer previews them. Empty {} when the run emitted no text.
    text_outputs = extract_text_outputs(body)
    status = "error" if error_detail else "completed" if completed else "cancelled" if interrupted else "queued"

    snap: dict[str, Any] = {
        "prompt_id": prompt_id,
        "status": status,
        "workflow_size": None,
        "outputs": output_urls,
        "outputs_by_node": outputs_by_node,
        "outputs_by_item": outputs_by_item,
        "text_outputs": text_outputs,
        "error": error_detail,
        "host": host,
        "port": port,
    }
    if note := _nothing_to_show_note(status, body.get("outputs"), where="local"):
        snap["note"] = note
    return snap


_TEXT_PREVIEW_LIMIT = 20


def _text_preview_lines(text_outputs: Any) -> list:
    """Bounded `text` rows for a status table, or `[]`.

    First non-blank line, ~120 chars per entry, capped at
    ``_TEXT_PREVIEW_LIMIT`` entries total. The full untruncated text ships on
    the ``--json`` path (``renderer.emit``). Built as ``Text`` (not markup
    strings) since node ids / node text are server-supplied and may contain
    ``[...]`` that Rich would otherwise interpret as style markup. Shared by
    the local and cloud pretty views so the two render the same text the same
    way; the cloud one previously rendered none at all.

    Both the node id and the text go through ``sanitize``. A ``Text`` cell
    declines to *parse* markup but still forwards ``\\x1b``, as the badge in
    ``_render_status_pretty`` already notes — and node text is the one cell
    here whose content can come from a model describing an attacker-supplied
    input, so an ANSI/OSC sequence in it would reach the terminal. The node id
    is bounded as well: only the text body was length-capped before.
    """
    from rich.text import Text

    if not isinstance(text_outputs, dict) or not text_outputs:
        return []
    preview_lines: list[Text] = []
    total = sum(len(texts) for texts in text_outputs.values())
    for node_id, texts in text_outputs.items():
        for text in texts:
            if len(preview_lines) >= _TEXT_PREVIEW_LIMIT:
                break
            # Slice before splitting: only the first ~120 chars of the first
            # line survive, and `splitlines()` on a multi-megabyte single
            # output would otherwise allocate one list entry per line of it.
            stripped = str(text).strip()[:4096]
            first = sanitize(stripped.splitlines()[0]) if stripped else ""
            if len(first) > 120:
                first = first[:117] + "…"
            preview_lines.append(Text(f"[{sanitize(str(node_id))[:64]}] {first}"))
        if len(preview_lines) >= _TEXT_PREVIEW_LIMIT:
            break
    if total > len(preview_lines):
        preview_lines.append(Text(f"… ({total - len(preview_lines)} more)", style="dim"))
    return preview_lines


def _render_status_pretty(snap: dict, *, host: str, port: int) -> None:
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    renderer = get_renderer()
    status = snap["status"]
    # An unrecognized status falls through to the server's own string. `Text`
    # declines to *parse* markup, but it still forwards `\x1b` — rich's
    # `strip_control_codes` covers only BEL/BS/VT/FF/CR — so the escape bytes
    # need the plain `sanitize`. Not `sanitize_markup`: a `Text` would print its
    # backslashes verbatim, which is why the cell is control-stripped, not
    # markup-escaped.
    badge = {
        "running": Text.assemble(("● ", "bold green"), ("running", "bold green")),
        "pending": Text.assemble(("◌ ", "bold yellow"), ("pending", "bold yellow")),
        "completed": Text.assemble(("✓ ", "bold green"), ("completed", "bold green")),
        "queued": Text.assemble(("◌ ", "dim"), ("queued", "dim")),
        "error": Text.assemble(("✗ ", "bold red"), ("error", "bold red")),
    }.get(status, Text(sanitize(str(status))))

    tbl = Table.grid(padding=(0, 2), expand=False)
    tbl.add_column(justify="right", style="dim", no_wrap=True)
    tbl.add_column(overflow="fold")
    # `Table.add_row` parses markup in a `str` cell; every value below is
    # chosen by the host answering `/queue` and `/history`. `badge` is the one
    # exception — a `Text`, already control-stripped above.
    tbl.add_row("prompt_id", sanitize_markup(snap["prompt_id"]))
    tbl.add_row("status", badge)
    if snap.get("outputs"):
        tbl.add_row("outputs", "\n".join(sanitize_markup(o) for o in snap["outputs"]))
    if preview_lines := _text_preview_lines(snap.get("text_outputs")):
        tbl.add_row("text", Text("\n").join(preview_lines))
    if snap.get("note"):
        # A completed run that saved nothing: say so here too, so the pretty
        # view does not look like a successful run whose files went missing.
        tbl.add_row("note", sanitize_markup(str(snap["note"])))
    if snap.get("error"):
        # Truncate first, escape second: the 600-char budget stays a budget on
        # the server's text rather than on the backslashes we add to it, and
        # escaping last is what guarantees no half-written tag survives the cut.
        tbl.add_row("error", sanitize_markup(str(snap["error"])[:600]))

    renderer.console().print(
        Panel(
            Group(tbl),
            title=Text(f"job on {host}:{port}", style="bold cyan"),
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )
    )


# ---------------------------------------------------------------------------
# `jobs wait` — block until N prompt_ids are all terminal (multi-job wait)
# ---------------------------------------------------------------------------


_WAIT_NODE_ERROR_FIELDS = ("node_id", "node_type", "exception_type", "exception_message")


def _wait_node_error_for_export(record: dict) -> dict:
    """Select scalar node diagnostics and a bounded traceback from ``record``."""
    exported = {
        key: value
        for key in _WAIT_NODE_ERROR_FIELDS
        if key in record and ((value := record[key]) is None or isinstance(value, (str, int, float, bool)))
    }
    for key in ("traceback", "traceback_tail"):
        value = record.get(key)
        frames = [value] if isinstance(value, str) else value
        if isinstance(frames, (list, tuple)):
            exported[key] = [str(frame) for frame in frames[-2:]]
    return exported


def _wait_error_for_export(record: dict) -> dict:
    """Project a structured failure to the diagnostics a wait row exports.

    Live local/cloud snapshots carry the execution-error record directly.
    State files written by older releases carry the same record under the
    persisted envelope's ``details.error``.  State files written today also
    keep the full failure snapshot in ``details``.  Select fields at this
    output boundary so workflow text, inputs and arbitrary metadata stay in
    storage and the full ``jobs status`` view, not in a wait result.
    """
    details = record.get("details")
    is_envelope = any(key in record for key in ("code", "message", "hint")) or (
        isinstance(details, dict) and isinstance(details.get("error"), dict)
    )
    if not is_envelope:
        return _wait_node_error_for_export(record)

    exported = {
        key: value
        for key in ("code", "message", "hint")
        if key in record and ((value := record[key]) is None or isinstance(value, (str, int, float, bool)))
    }
    if not isinstance(details, dict):
        return exported
    exported_details = _wait_node_error_for_export(details)
    if isinstance(details.get("error"), dict):
        exported_details["error"] = _wait_node_error_for_export(details["error"])
    exported["details"] = exported_details
    return exported


def _wait_fetch_snapshot(
    prompt_id: str,
    *,
    cloud: bool,
    host: str | None,
    port: int | None,
    server_up: bool,
    deadline: float | None = None,
) -> dict | None:
    """Best-effort single-job status snapshot for the wait loop.

    cloud -> /api/jobs/<id>; local -> live /history when the server is up,
    else fall back to the on-disk state file the async watcher maintains.
    """
    if cloud:
        return _cloud_status_snapshot(prompt_id, missing=_WAIT_CLOUD_404)
    snap = None
    if server_up and host is not None and port is not None:
        snap = (
            _snapshot(host, port, prompt_id, deadline=deadline, inconclusive=_WAIT_INCONCLUSIVE)
            if deadline is not None
            else _snapshot(host, port, prompt_id)
        )
        if snap is not None and snap is not _WAIT_INCONCLUSIVE:
            _record_terminal_snapshot(prompt_id, snap, host=host, port=port)
            return snap
    if host is None or port is None:
        return None
    st = _state_file_for_local_target(prompt_id, host=host, port=port)
    if st is None:
        return snap
    err_msg = st.error.get("message") if isinstance(st.error, dict) else None
    return {
        "prompt_id": prompt_id,
        "status": st.status,
        "outputs": list(st.outputs or []),
        "error_message": err_msg,
        # Match `jobs status`'s state-file fallback: this is the persisted
        # error envelope, including its already-redacted structured cause when
        # the watcher recorded one.
        "error": st.error,
    }


# Internal snapshot marker (never published as a row status) for an id the
# target has positively disowned. Not a job status (no job exists), so it is
# not in `jobs_state.TERMINAL_STATUSES`; the wait loop settles on it so a
# mistyped or foreign id answers in seconds instead of blocking for the whole
# `--timeout` and then saying "may still be running". The row publishes it as
# the existing `unknown` status plus the additive `reason: "not_found"`, so the
# closed `status` vocabulary of envelope/1 does not change.
_WAIT_NOT_FOUND = "not_found"
# Even a zero poll interval must leave time for a concurrent submit to enqueue.
_WAIT_LOCAL_CONFIRM_DELAY_S = 1.0
# Comfy Cloud can 404 a just-submitted job while it replicates, so a cloud id
# settles as not found only after it has been missing this long.
_WAIT_CLOUD_NOT_FOUND_GRACE_S = 60.0
# Returned by `_wait_fetch_snapshot` for an explicit cloud 404, as opposed to
# None (an empty or `null` 200 body, which says nothing about absence).
_WAIT_CLOUD_404: Any = object()
_WAIT_INCONCLUSIVE: Any = object()


def _wait_loop(prompt_ids, fetch, *, poll_interval: float, deadline: float, renderer):
    """Poll ``fetch(pid)`` for each id until all are terminal or the deadline
    passes. Emits a ``settled`` NDJSON event as each job finishes. Returns
    ``(snapshots, still_pending)``.
    """
    from comfy_cli import cancellation, jobs_state

    pending = list(prompt_ids)
    snapshots: dict[str, dict] = {}
    total = len(pending)
    cancel_token = cancellation.get_token()
    while pending:
        still: list[str] = []
        for pid in pending:
            snap = fetch(pid)
            status = (snap or {}).get("status")
            if status in jobs_state.TERMINAL_STATUSES or status == _WAIT_NOT_FOUND:
                snapshots[pid] = snap if isinstance(snap, dict) else {"prompt_id": pid, "status": status}
                fields = {"status": "unknown", "reason": status} if status == _WAIT_NOT_FOUND else {"status": status}
                renderer.event("settled", prompt_id=pid, settled=len(snapshots), total=total, **fields)
            else:
                still.append(pid)
        pending = still
        if not pending:
            break
        if time.time() >= deadline or (cancel_token is not None and cancel_token.is_set()):
            break
        time.sleep(max(0.0, min(poll_interval, deadline - time.time())))
    return snapshots, pending


def _gather_waitable_ids(cloud: bool, *, host: str | None, port: int | None) -> list[str]:
    """Every non-terminal tracked prompt_id for the resolved wait target."""
    from comfy_cli import jobs_state

    out: list[str] = []
    try:
        paths = sorted(jobs_state.state_dir().glob("*.json"))
    except OSError:
        return out
    for path in paths:
        st = jobs_state.read(path.stem)
        if st is None:
            continue
        if cloud:
            if st.where != "cloud":
                continue
        elif host is None or port is None:
            if st.where != "local":
                continue
        elif not _record_answers_for_local_target(st, path.stem, host=host, port=port):
            continue
        if st.is_terminal:
            continue
        out.append(st.prompt_id)
    return out


def _render_wait_pretty(summary: dict) -> None:
    from rich.table import Table
    from rich.text import Text

    badge = {
        "completed": ("✓", "bold green"),
        "error": ("✗", "bold red"),
        "cancelled": ("⊘", "bold yellow"),
        "timed_out": ("⏱", "bold yellow"),
    }
    tbl = Table(
        title=f"waited on {summary['total']} job(s) — {summary['elapsed_seconds']}s",
        border_style="cyan",
        show_header=True,
    )
    tbl.add_column("prompt_id", style="dim", no_wrap=True)
    tbl.add_column("status")
    for r in summary["jobs"]:
        glyph, style = badge.get(r["status"], ("•", "white"))
        # The status cell is a `Text`, which never parses markup — so it takes
        # the plain `sanitize` (escape bytes still pass through `Text`) rather
        # than `sanitize_markup`, whose backslashes it would print verbatim.
        tbl.add_row(
            sanitize_markup(r["prompt_id"]),
            Text(f"{glyph} {sanitize(str(r['status']))}", style=style),
        )
    get_renderer().console().print(tbl)


@app.command("wait", help="Block until ALL given prompt_ids reach a terminal state; emit a summary.")
@tracking.track_command("jobs")
def wait_cmd(
    prompt_ids: Annotated[
        list[str] | None,
        typer.Argument(help="prompt_ids to wait on (omit and use --all to wait on every tracked job)."),
    ] = None,
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
    where: Annotated[
        str | None, typer.Option("--where", help="'local' (default), 'cloud', or 'deployment:<id>'.")
    ] = None,
    poll_interval: Annotated[
        float,
        typer.Option("--poll-interval", help="Seconds between status polls (these are long jobs; don't hammer)."),
    ] = 5.0,
    timeout: Annotated[float, typer.Option("--timeout", help="Give up after this many seconds total.")] = 1800.0,
    wait_all: Annotated[bool, typer.Option("--all", help="Wait on all locally-tracked non-terminal jobs.")] = False,
    cloud_project: CloudProjectOption = None,
):
    renderer = get_renderer()
    where_label = _stamp_where(renderer, where, command="jobs wait", host=host, port=port)
    cloud = where_label == "cloud"
    deployment = where_label == "deployment"
    deployment_decision = _deployment_decision(where, command="jobs wait") if deployment else None

    h: str | None = None
    p: int | None = None
    ids = list(prompt_ids or [])
    if wait_all:
        if not cloud and not deployment:
            with report_usage_error(renderer, command="jobs wait"):
                h, p = _resolve_host_port(host, port)
        ids.extend(_gather_waitable_ids(cloud, host=h, port=p))
    ids = list(dict.fromkeys(ids))  # de-dup, preserve order
    if not ids:
        renderer.error(
            code="no_prompt_ids",
            message="no prompt_ids to wait on",
            hint="pass one or more prompt_ids, or --all to wait on every tracked job",
        )
        raise typer.Exit(code=2)

    server_up = False
    if cloud:
        cloud_preflight_or_exit()
    elif not deployment:
        if h is None or p is None:
            with report_usage_error(renderer, command="jobs wait"):
                h, p = _resolve_host_port(host, port)
        server_up = _server_or_error(h, p, raise_on_missing=False)
        if not server_up:
            # In a mixed request keep polling the state files. A failed
            # startup probe cannot establish that any id is missing.
            untracked = [pid for pid in ids if _wait_local_untracked(pid, host=h, port=p)]
            if len(untracked) == len(ids):
                renderer.error(
                    code="server_not_running",
                    message=f"ComfyUI not running on {h}:{p}",
                    hint=_hint_for_missing_local(
                        untracked[0], local_not_running_hint(f"{h}:{p}", launch="run: comfy launch")
                    ),
                    details={"host": h, "port": p, "untracked_prompt_ids": untracked},
                    command="jobs wait",
                )
                raise typer.Exit(code=1)

    start = time.time()
    deadline = start + timeout
    snapshot_deadline = time.monotonic() + max(0.0, timeout)

    local_absences: dict[str, float] = {}
    cloud_missing_since: dict[str, float] = {}

    def fetch(pid: str) -> dict | None:
        if deployment:
            assert deployment_decision is not None
            return _deployment_snapshot(pid, deployment_decision)
        snap = _wait_fetch_snapshot(
            pid,
            cloud=cloud,
            host=h,
            port=p,
            server_up=server_up,
            deadline=snapshot_deadline,
        )
        if snap is _WAIT_INCONCLUSIVE:
            # A failed poll breaks the sequence even inside the one-second delay.
            local_absences.pop(pid, None)
            return None
        if snap is _WAIT_CLOUD_404:
            first_miss = cloud_missing_since.setdefault(pid, time.monotonic())
            if time.monotonic() - first_miss >= _WAIT_CLOUD_NOT_FOUND_GRACE_S:
                # A receipt is evidence of submission even during a long
                # replication delay. Do not invite a duplicate paid run.
                try:
                    receipt_id = pid.strip()  # Client.get_job_status strips the same id.
                    record = _read_wait_receipt(receipt_id)
                except (OSError, UnicodeDecodeError):
                    return None
                except ValueError:
                    record = None  # not a valid state file name
                if record is not None and record.prompt_id == receipt_id and record.where == "cloud":
                    return None
                return {"prompt_id": pid, "status": _WAIT_NOT_FOUND}
            return None
        if snap is not None:
            local_absences.pop(pid, None)
            cloud_missing_since.pop(pid, None)
            return snap
        if cloud:
            # An empty or `null` 200 body is not a 404: no verdict, and it
            # breaks any run of 404s.
            cloud_missing_since.pop(pid, None)
            return None
        # A failed fetch is not an absence: only a server that answered both
        # /queue and /history without this id, for an id no state file tracks,
        # counts (the same bar `jobs status` sets before saying not found).
        if server_up and h is not None and p is not None and _wait_local_untracked(pid, host=h, port=p):
            first = local_absences.get(pid)
            if first is not None and time.monotonic() - first < _WAIT_LOCAL_CONFIRM_DELAY_S:
                return None
            if _server_confirms_no_record(h, p, pid, deadline=snapshot_deadline):
                if first is not None:
                    return {"prompt_id": pid, "status": _WAIT_NOT_FOUND}
                local_absences[pid] = time.monotonic()
                return None
        local_absences.pop(pid, None)
        return None

    if renderer.is_pretty():
        renderer.console().print(
            f"[bold]Waiting on {len(ids)} job(s)[/bold] [dim](poll {poll_interval}s, timeout {timeout:.0f}s)[/dim]"
        )

    snapshots, pending = _wait_loop(ids, fetch, poll_interval=poll_interval, deadline=deadline, renderer=renderer)

    jobs_list: list[dict] = []
    for pid in ids:
        if pid in pending:
            jobs_list.append({"prompt_id": pid, "status": "timed_out", "ok": False})
            continue
        snap = snapshots.get(pid) or {"prompt_id": pid, "status": "unknown"}
        status = str(snap.get("status") or "unknown")
        if status == _WAIT_NOT_FOUND:
            jobs_list.append({"prompt_id": pid, "status": "unknown", "ok": False, "reason": _WAIT_NOT_FOUND})
            continue
        row: dict = {"prompt_id": pid, "status": status, "ok": status == "completed"}
        if snap.get("outputs"):
            row["outputs"] = snap["outputs"]
        if snap.get("error_message"):
            row["error_message"] = snap["error_message"]
        if status == "error":
            # Keep each snapshot's published structured-error key: local
            # /history snapshots call it `error`, while cloud job details call
            # it `execution_error`.  The row is the complete result of a wait,
            # so dropping either one forces a second `jobs status` call to find
            # the failed node and exception.  Redact local `current_inputs`
            # before this machine-readable error envelope reaches logs.
            for key in ("error", "execution_error"):
                if isinstance(snap.get(key), dict):
                    # ``execution_error`` is the cloud detail endpoint's flat
                    # node record.  A scalar field named ``code`` there is
                    # upstream diagnostic metadata, not proof that the object
                    # is one of our persisted local envelopes.  The snapshot
                    # key supplies the provenance that the object alone cannot.
                    projector = _wait_node_error_for_export if key == "execution_error" else _wait_error_for_export
                    row[key] = projector(snap[key])
        if snap.get("note"):
            # Without this the row is a bare `completed` with no `outputs`, and
            # the caller has to go and ask `jobs status` the same question it
            # just waited for an answer to. The row is the whole result of a
            # wait, so the one thing that explains an empty one belongs on it.
            row["note"] = snap["note"]
        if "warnings" in snap:
            # The --output-node-ids verdict of a targeted cloud job: the row
            # is the whole result of the wait, so it carries the verdict too.
            row["warnings"] = snap["warnings"]
        if deployment:
            for key in ("requested_target", "selection_mode", "job_backend", "deployment_id", "release_id", "catalog"):
                if key in snap:
                    row[key] = snap[key]
        jobs_list.append(row)

    completed = sum(1 for r in jobs_list if r["status"] == "completed")
    failed = sum(1 for r in jobs_list if r["status"] == "error")
    cancelled = sum(1 for r in jobs_list if r["status"] == "cancelled")
    timed_out = sum(1 for r in jobs_list if r["status"] == "timed_out")
    not_found = sum(1 for r in jobs_list if r.get("reason") == _WAIT_NOT_FOUND)
    summary = {
        "total": len(ids),
        "completed": completed,
        "failed": failed,
        "cancelled": cancelled,
        "timed_out": timed_out,
        "not_found": not_found,
        "elapsed_seconds": round(time.time() - start, 2),
        "jobs": jobs_list,
    }

    if renderer.is_pretty():
        _render_wait_pretty(summary)

    if deployment:
        summary = {
            **summary,
            **{
                k: jobs_list[0][k]
                for k in ("requested_target", "selection_mode", "job_backend", "deployment_id", "release_id", "catalog")
                if jobs_list and k in jobs_list[0]
            },
        }
    if failed == 0 and cancelled == 0 and timed_out == 0 and not_found == 0:
        renderer.emit(summary, command="jobs wait", where=None if deployment else where_label)
        return

    # Literal codes (not a variable) so the error-code registry ratchet can
    # AST-scan them. execution_error/cancelled are already registered; wait_timeout
    # is registered alongside no_prompt_ids in comfy_cli/error_codes.py.
    msg = f"{completed}/{len(ids)} completed — {failed} failed, {cancelled} cancelled, {timed_out} timed out"
    if not_found:
        msg += f", {not_found} not found"
    if failed:
        renderer.error(code="execution_error", message=msg, details=summary, exit_code=1, command="jobs wait")
        raise typer.Exit(code=1)
    if cancelled:
        renderer.error(code="cancelled", message=msg, details=summary, exit_code=130, command="jobs wait")
        raise typer.Exit(code=130)
    if not_found:
        missing = next(r["prompt_id"] for r in jobs_list if r.get("reason") == _WAIT_NOT_FOUND)
        if cloud:
            hint = (
                f"Comfy Cloud did not know this id for {_WAIT_CLOUD_NOT_FOUND_GRACE_S:.0f}s — check the "
                "prompt_id and that it was submitted from this account; `comfy jobs ls --where cloud` lists them"
            )
        else:
            hint = _hint_for_missing_local(
                missing,
                f"{h}:{p} has no record of this id in /queue or /history and no local state file tracks it — "
                "check the prompt_id with `comfy jobs ls`",
            )
        if timed_out:
            hint += f". Timed out and may still be running: {', '.join(pending)}. Check status before resubmitting."
        renderer.error(
            code="prompt_not_found", message=msg, hint=hint, details=summary, exit_code=1, command="jobs wait"
        )
        raise typer.Exit(code=1)
    renderer.error(
        code="wait_timeout",
        message=msg,
        hint="the jobs may still be running — raise `--timeout`, or check `comfy jobs status <id>`",
        details=summary,
        exit_code=1,
        command="jobs wait",
    )
    raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# `jobs cancel` — stop a running or pending prompt, locally or on cloud
# ---------------------------------------------------------------------------


@app.command(
    "cancel",
    help="Cancel a job. Idempotent for known jobs; unknown ids error with prompt_not_found.",
)
@tracking.track_command("jobs")
def cancel_cmd(
    prompt_id: Annotated[str, typer.Argument(help="The prompt_id to cancel.")],
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
    where: Annotated[
        str | None,
        typer.Option("--where", help="'local', 'cloud', or 'deployment:<id>'."),
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    renderer = get_renderer()
    label = _stamp_where(renderer, where, command="jobs cancel", host=host, port=port)
    if label == "deployment":
        decision = _deployment_decision(where, command="jobs cancel")
        snap = _deployment_snapshot(prompt_id, decision, cancel=True)
        if renderer.is_pretty():
            renderer.info(f"Job {prompt_id} on {decision.raw}: {snap['status_raw']}")
        renderer.emit(snap, command="jobs cancel")
        return
    if label == "cloud":
        return _cloud_cancel(prompt_id)
    with report_usage_error(renderer, command="jobs cancel"):
        h, p = _resolve_host_port(host, port)
    _server_or_error(h, p)
    return _local_cancel(prompt_id, h, p)


def _local_cancel(prompt_id: str, host: str, port: int) -> None:
    """Cancel a local prompt by removing it from the pending queue AND
    interrupting any in-flight execution. ComfyUI splits these into two
    endpoints; we hit both so the call works regardless of phase.

    Idempotent for prompts we can prove exist — running, pending, in the
    server's history, or in the local state store — including already-terminal
    ones, which return ok. An id that is nowhere is a `prompt_not_found` error
    (exit 1), matching what the cloud path does with a 404: ``POST /queue
    {"delete": [id]}`` 200s for unknown ids, so without the probe below a
    typo'd id is indistinguishable from a real cancel.
    """
    renderer = get_renderer()
    base = local_base_url(host, port)
    from comfy_cli import jobs_state

    # 0. An empty/whitespace id can never name a real prompt, and it would turn
    #    the /history/<id> probe below into `GET /history/` — the list-ALL
    #    endpoint, whose non-empty body would read as "found". Reject it up
    #    front, before any probe or mutation.
    if not prompt_id.strip():
        renderer.error(
            code="prompt_not_found",
            message="prompt id must be a non-empty string",
            hint="check `comfy jobs ls`",
            details={"prompt_id": prompt_id, "host": host, "port": port},
        )
        raise typer.Exit(code=1)

    # 1. Existence probe, BEFORE mutating anything — the queue delete in step 2
    #    would erase the only evidence that a pending prompt ever existed.
    try:
        queue = _http_get_json(f"{base}/queue")
        queue_reachable_pre = True
    except RuntimeError:
        queue = {}
        queue_reachable_pre = False
    if not isinstance(queue, dict):
        queue = {}
    running_ids = {str(_safe_queue_entry(entry)[0]) for entry in (queue.get("queue_running") or [])}
    pending_ids = {str(_safe_queue_entry(entry)[0]) for entry in (queue.get("queue_pending") or [])}

    # A state file means WE submitted it, so it existed even if the server has
    # since forgotten it (restart, history trimmed). Read for existence only —
    # the status write at the end re-reads, so a concurrent `jobs watch` update
    # in the meantime isn't clobbered.
    found = prompt_id in running_ids or prompt_id in pending_ids or jobs_state.read(prompt_id) is not None
    probes_reachable = queue_reachable_pre
    if not found and queue_reachable_pre:
        # /history/<id> is `{}` for an unknown id, and a dict keyed by the id
        # for a known one (running, completed, errored, or cancelled). Quote the
        # id into the path so a hostile value can't escape the segment — same
        # defense in depth as the cloud path.
        try:
            history = _http_get_json(f"{base}/history/{urllib.parse.quote(prompt_id, safe='')}")
            found = isinstance(history, dict) and bool(history)
        except RuntimeError:
            # Unreachable is not "absent" — absence of evidence isn't evidence
            # of absence, so fall through to the idempotent path instead.
            probes_reachable = False

    if not found and probes_reachable:
        renderer.error(
            code="prompt_not_found",
            message=f"no local job with id {prompt_id!r}",
            hint="check `comfy jobs ls`",
            details={"prompt_id": prompt_id, "host": host, "port": port},
        )
        raise typer.Exit(code=1)

    # 2. Remove from the pending queue (no-op if not pending).
    queue_body = json.dumps({"delete": [prompt_id]}).encode("utf-8")
    queue_req = urllib.request.Request(
        f"{base}/queue",
        data=queue_body,
        method="POST",
        headers={"Content-Type": "application/json", **USAGE_SOURCE_HEADERS},
    )
    queue_ok = True
    try:
        with plain_urlopen(add_local_headers(queue_req), timeout=10) as resp:
            _ = resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError, OSError):
        # Server refused the delete; common when the prompt isn't in queue.
        # Don't fail the whole command — try the interrupt next.
        queue_ok = False

    # 3. Interrupt only if THIS prompt is the one currently executing.
    #    /interrupt takes NO prompt_id — it kills whatever is running — so
    #    blindly posting it after a pending-job delete would also abort an
    #    unrelated running job ("cancel B" silently cancelling A). Gate on a
    #    FRESH read of /queue's queue_running: the step-1 snapshot predates the
    #    delete round-trip, and in that window our prompt can go pending→running
    #    (missing it = silent cancel failure) or a different prompt can take
    #    over the running slot (interrupting it = cancelling A instead of B).
    try:
        queue_now = _http_get_json(f"{base}/queue")
        queue_reachable = True
        if not isinstance(queue_now, dict):
            queue_now = {}
        is_running = prompt_id in {str(_safe_queue_entry(entry)[0]) for entry in (queue_now.get("queue_running") or [])}
    except RuntimeError:
        # Can't confirm; fall back to the step-1 snapshot. The server is very
        # likely down, in which case /interrupt fails harmlessly too — better
        # a best-effort interrupt than a silently skipped cancel.
        queue_reachable = False
        is_running = prompt_id in running_ids

    interrupt_ok = True
    if is_running:
        interrupt_req = urllib.request.Request(f"{base}/interrupt", method="POST", headers=USAGE_SOURCE_HEADERS)
        try:
            with plain_urlopen(add_local_headers(interrupt_req), timeout=10) as resp:
                _ = resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, OSError):
            interrupt_ok = False

    if not queue_ok and not queue_reachable:
        renderer.error(
            code="cancel_failed",
            message=f"both /queue delete and /queue status failed on {host}:{port}",
            hint="check the server is still reachable",
            details={"host": host, "port": port, "prompt_id": prompt_id},
        )
        raise typer.Exit(code=1)

    payload = {
        "prompt_id": prompt_id,
        "where": "local",
        "host": host,
        "port": port,
        "found": found,
        "queue_delete_ok": queue_ok,
        "interrupt_ok": interrupt_ok,
    }

    # Re-read right before the write: the step-1 read predates three network
    # round-trips, and a concurrent `jobs watch` may have recorded newer
    # status/outputs in the meantime (the per-file lock stops torn writes, not
    # stale overwrites). Already-terminal jobs keep their recorded outcome —
    # cancelling a finished job is an idempotent ok, not a re-labelling of a
    # 'completed' run as 'cancelled'.
    existing = jobs_state.read(prompt_id)
    if existing is not None and not existing.is_terminal:
        existing.status = "cancelled"
        jobs_state.write(existing)

    if renderer.is_pretty():
        from rich.text import Text

        msg = Text.from_markup(f"  [bold green]✓[/bold green]  cancel sent for [cyan]{prompt_id[:8]}…[/cyan]")
        renderer.console().print(msg)
    renderer.emit(payload, command="jobs cancel")


def _cloud_cancel(prompt_id: str) -> None:
    """Cancel a cloud job via ``POST /api/jobs/<id>/cancel`` — idempotent."""
    cloud_preflight_or_exit()
    renderer = get_renderer()

    from comfy_cli.target import resolve_target

    target = resolve_target(where="cloud")
    # Quote prompt_id into the path segment so a hostile/malformed value can't
    # escape (e.g. ``../foo`` → ``%2E%2E%2Ffoo``). Cloud rejects bad UUIDs
    # upstream too; encoding here is defense in depth.
    url = target.url("jobs", urllib.parse.quote(prompt_id, safe=""), "cancel")

    try:
        with authed_urlopen(url, target, method="POST", data=b"", timeout=15) as resp:
            body = resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as e:
        from comfy_cli.command._cloud_errors import handle_cloud_http_error

        raise handle_cloud_http_error(
            renderer,
            e,
            operation="cancel",
            not_found_code="prompt_not_found",
            not_found_message=f"no cloud job with id {prompt_id!r}",
            not_found_hint="check `comfy jobs ls --where cloud`",
            id_label="prompt_id",
            resource_id=prompt_id,
            is_cloud=target.is_cloud,
        ) from e

    parsed: dict | None
    try:
        parsed = json.loads(body) if body else None
    except json.JSONDecodeError:
        parsed = None
    payload = {
        "prompt_id": prompt_id,
        "where": "cloud",
        "base_url": target.base_url,
        "response": parsed if isinstance(parsed, dict) else None,
    }
    if renderer.is_pretty():
        from rich.text import Text

        renderer.console().print(
            Text.from_markup(f"  [bold green]✓[/bold green]  cancel sent for [cyan]{prompt_id[:8]}…[/cyan]")
        )
    renderer.emit(payload, command="jobs cancel", where="cloud")


# ---------------------------------------------------------------------------
# `jobs watch` — tail WS events live, filtered on prompt_id
# ---------------------------------------------------------------------------


def _client_id_from_extra_data(extra: Any) -> str | None:
    """Pull ``client_id`` out of a queue/history entry's ``extra_data`` slot."""
    if isinstance(extra, dict):
        cid = extra.get("client_id")
        if isinstance(cid, str) and cid.strip():
            return cid
    return None


def _borrowed_from_extra_data(extra: Any) -> bool:
    """Read ``comfy run --client-id``'s marker back off a queue/history entry.

    The marker rides ``extra_data`` rather than only our own state file because
    the submitter and the watcher are routinely different processes with
    different config roots — the in-app agent runs the CLI under a sandboxed
    ``HOME`` it deletes at turn end, so the user's own `jobs watch` can never
    see that run's state file. ComfyUI preserves unknown ``extra_data`` keys
    (only the two credential keys are stripped) and exposes the slot through
    both ``/queue`` and ``/history``, so this is the one signal every watcher
    can read.
    """
    return isinstance(extra, dict) and extra.get(jobs_state.BORROWED_CLIENT_ID_KEY) is True


# Why a watch polls instead of attaching. `borrowed` is a positive finding: the
# prompt carries the marker. `indeterminate` is the absence of one we could not
# confirm — see `_select_watch_client_id`. They are not interchangeable: only
# the first licenses "drop --client-id", the second asks for a retry.
_PollReason = Literal["borrowed", "indeterminate"]


# Four distinct situations collapse into the two published `reason` values, and
# the advice differs even where the reason does not: dropping `--client-id`
# makes a run whose own marker is set POLL, but makes the other three ATTACH
# under their own resolved id. A single message per reason told half of them the
# opposite of what happens. `reason` stays the documented pair; the cause only
# picks the wording.
_RejectCause = Literal["prompt_borrowed", "id_borrowed", "census_unread", "nothing_vouched"]

_REJECTION_TEXT: dict[_RejectCause, tuple[_PollReason, str, str]] = {
    "prompt_borrowed": (
        "borrowed",
        "This run borrowed another client's live socket and can only be watched by polling",
        "drop --client-id; comfy jobs watch will poll this run safely",
    ),
    "id_borrowed": (
        "borrowed",
        "--client-id names a client that another queued run is feeding on purpose; attaching as it "
        "would cut that client off",
        "drop --client-id — this prompt resolves its own submitting client and attaches normally",
    ),
    "census_unread": (
        "indeterminate",
        "Could not confirm --client-id is free to attach as: the /queue read that lists the clients "
        "other runs are feeding did not come back whole",
        "retry once the server answers, or drop --client-id to attach as this prompt's own submitting client",
    ),
    "nothing_vouched": (
        "indeterminate",
        "Could not confirm that --client-id is safe to attach as: this prompt has no record we "
        "could read, so whether it borrowed a live client's socket is unknown",
        "drop --client-id and comfy jobs watch will poll this run safely; if the server was "
        "briefly unreachable, retry — if the prompt_id is a typo or already pruned, no id works",
    ),
}


class _ClientIdRejected(ValueError):
    """An explicit ``--client-id`` the watch must not honour, and why.

    Subclasses ValueError so the cause rides the exception rather than being
    re-derived at the call site, where the second lookup it would need could
    disagree with the one that made the decision.
    """

    def __init__(self, cause: _RejectCause) -> None:
        super().__init__(cause)
        self.cause: _RejectCause = cause
        self.reason: _PollReason = _REJECTION_TEXT[cause][0]

    @property
    def text(self) -> tuple[str, str]:
        """The message and hint this cause should be reported with."""
        return _REJECTION_TEXT[self.cause][1:]


# How long a poll-only watch waits before reconciling. The ordinary `--timeout`
# is a silence budget for a socket that SHOULD be receiving events; here there
# is no socket at all, so it would be dead air. This raises the reconcile
# cadence for the whole watch, not just the first read, which is affordable
# against a loopback/LAN ComfyUI.
_POLL_ONLY_WATCH_POLL_S = 2.0
_WATCH_HISTORY_SETTLE_S = 2.0
_WATCH_HISTORY_RETRY_S = 0.05


def _settled_terminal_snapshot(host: str, port: int, prompt_id: str) -> dict | None:
    """Read the terminal history record after a live completion, with a short bound.

    ComfyUI can publish ``execution_success`` just before the corresponding
    history record becomes visible.  A watch must not turn that ordering gap
    into a permanently missing completion note, but it also must not wait
    indefinitely when history storage is unavailable.
    """
    deadline = time.monotonic() + _WATCH_HISTORY_SETTLE_S
    snapshot = None
    while True:
        snapshot = _snapshot(host, port, prompt_id, deadline=deadline)
        if snapshot and snapshot.get("status") in {"completed", "error", "cancelled"}:
            return snapshot
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return snapshot
        time.sleep(min(_WATCH_HISTORY_RETRY_S, remaining))


def _get_json_object(url: str) -> dict[str, Any]:
    """GET a JSON **object**, or an empty one if anything at all went wrong.

    A failed fetch and a 200 carrying valid JSON of the wrong shape (a proxy
    error page, a captive portal) collapse to the same empty mapping on
    purpose: neither is a record, and the only caller treats "no record" as "we
    did not establish anything".
    """
    try:
        body = _http_get_json(url)
    except RuntimeError:
        return {}
    return body if isinstance(body, dict) else {}


class _SubmittedRecord(NamedTuple):
    """Everything one pass over the server's two stores established.

    ``borrowed_ids`` comes from the same ``/queue`` body as ``extra`` because
    the two answer different questions and both are needed before a socket
    opens: the marker rides a PROMPT, but what it protects is a SOCKET, and a
    caller can name a live client's id while watching a different prompt
    entirely. Collected in one pass so the two cannot disagree.

    Each has its own "we actually read it" flag, and they are NOT the same
    fact. ``read`` covers this prompt's own record; ``queue_read`` covers the
    queue-wide census behind ``borrowed_ids``, which is empty both when no run
    has borrowed anything and when the fetch failed. Collapsing them would let
    a blipped ``/queue`` pass for "nobody is borrowing" — the same absence-of-
    evidence reasoning the rest of this module exists to refuse.
    """

    extra: Any
    read: bool
    borrowed_ids: frozenset[str]
    queue_read: bool


def _submitted_extra_data(host: str, port: int, prompt_id: str) -> _SubmittedRecord:
    """This prompt's ``extra_data`` as the SERVER has it, and whether that record
    was POSITIVELY READ.

    Reads ``/queue`` while the prompt is pending or running, then ``/history``
    once it has finished. The flag is the part that matters for safety: a
    caller deciding whether a prompt is marked borrowed must not read the
    failure to find the record as proof the marker is not on it. Mirrors
    ``_server_confirms_no_record`` — a negative needs a positive confirmation,
    never an absence of evidence.

    Only one thing counts as having read the record: matching ``prompt_id`` in
    one of the two stores AND being able to reach its ``extra_data`` slot. Every
    other outcome is reported as "not read" — the fetch failed, the body was the
    wrong shape, a queue section was missing or unwalkable, the prompt was
    nowhere to be found, or the matched entry was too short to carry the slot.
    Deliberately NOT reasoning about which endpoints answered: that invites
    treating a body that merely failed to mention the prompt as a conclusive
    absence, which is the very inference this exists to refuse.
    """
    queue = _get_json_object(f"{local_base_url(host, port)}/queue")
    sections = [queue.get(key) for key in ("queue_running", "queue_pending")]
    # Both, not either: a borrowed run sitting in the section we could not walk
    # would be missing from the census without the census knowing it.
    queue_read = all(isinstance(entries, list) for entries in sections)

    borrowed: set[str] = set()
    hit: tuple[Any, bool] | None = None
    for entries in sections:
        if not isinstance(entries, list):
            continue
        for entry in entries:
            # entry layout: number, prompt_id, prompt, extra_data, outputs_to_execute
            if not (isinstance(entry, list) and len(entry) > 1):
                continue
            extra = entry[3] if len(entry) > 3 else None
            if _borrowed_from_extra_data(extra):
                fed = _client_id_from_extra_data(extra)
                if fed:
                    borrowed.add(fed)
            if hit is None and entry[1] == prompt_id:
                hit = (extra, True) if isinstance(extra, dict) else (None, False)

    if hit is not None:
        return _SubmittedRecord(hit[0], hit[1], frozenset(borrowed), queue_read)

    history = _get_json_object(f"{local_base_url(host, port)}/history/{urllib.parse.quote(prompt_id, safe='')}")
    body = history.get(prompt_id)
    prompt = body.get("prompt") if isinstance(body, dict) else None
    if isinstance(prompt, list) and len(prompt) > 3 and isinstance(prompt[3], dict):
        return _SubmittedRecord(prompt[3], True, frozenset(borrowed), queue_read)
    return _SubmittedRecord(None, False, frozenset(borrowed), queue_read)


def _select_watch_client_id(
    host: str, port: int, prompt_id: str, requested: str | None
) -> tuple[str | None, _PollReason | None]:
    """Pick the socket identity to attach as, or a reason to poll instead.

    ComfyUI delivers execution events only to the submitting session's socket
    (see the module docstring), so watching with a fresh id yields silence. The
    submitting id is recoverable from our own on-disk job state, written at
    submit time by ``comfy run``, and from the ``extra_data`` the server echoes
    back through ``/queue`` and ``/history``.

    Reconnecting under an existing id is ComfyUI's own session-resume mechanism
    (its ``/ws`` handler pops the previous socket for that id), which is exactly
    what we want for a prompt whose submitter has exited — the common case, since
    ``comfy run --async`` returns immediately. The caveat is that a submitter
    still holding that socket (a browser tab, a blocking ``comfy run``) stops
    receiving events until it reconnects.

    A run submitted via ``comfy run --client-id`` is the one case where that
    caveat is a certainty rather than a risk: the recorded id belongs to a live
    client that is being fed on purpose. Those poll instead, and an explicit
    override is refused rather than honoured — a marked prompt exists precisely
    to feed another live socket, so attaching under the caller's id performs the
    eviction the marker exists to prevent.

    **Absence of that marker is evidence only once every place it could have
    been read answered.** A failed read is not an unmarked record: the state
    file is routinely invisible to the watcher (submitter and watcher run under
    different config roots — the in-app agent uses a sandboxed ``HOME`` it
    deletes at turn end), so a transient ``/queue`` + ``/history`` failure would
    otherwise leave a borrowed run looking ordinary and let an explicit
    ``--client-id`` evict the live client. Unverifiable ownership polls too, and
    says so with its own reason, because the alternatives are asymmetric: a
    retry costs a moment, a wrong attach silences the tab the run was for.

    Reads the state file and the server record once each. Looking up the marker
    and the client id separately leaves a queue-to-history transition between
    them where an explicit borrowed id can be accepted after the marker vanishes
    from the first endpoint but before it appears in the second.
    """
    try:
        job = jobs_state.read(prompt_id)
    except (ValueError, OSError):  # unsafe prompt_id / unreadable state dir
        job = None
    record = _submitted_extra_data(host, port, prompt_id)
    extra, record_read = record.extra, record.read

    if (job is not None and job.client_id_borrowed) or _borrowed_from_extra_data(extra):
        if requested:
            raise _ClientIdRejected("prompt_borrowed")
        return None, "borrowed"

    # The watched prompt is clean, but the id the caller named may not be: it
    # can belong to a client some OTHER queued run is feeding on purpose.
    # Attaching would evict it just the same, so the id is checked against
    # every borrowed run the queue is carrying, not only against this prompt.
    if requested and requested in record.borrowed_ids:
        raise _ClientIdRejected("id_borrowed")

    # ...and that check is worth exactly as much as the read behind it. An
    # empty census means "nobody is borrowing" only once the queue was actually
    # walked; otherwise it means "we have no idea", which must not read as
    # consent. Deliberately not folded into the state-file test below: a local
    # record vouches for THIS run, and says nothing about whose socket the
    # caller just named.
    if requested and not record.queue_read:
        raise _ClientIdRejected("census_unread")

    # A state file is its own positive evidence: `comfy run` wrote it, and it
    # says this run did not borrow. Failing that, only the prompt's own server
    # record can clear it — a record we could not read says nothing, and a
    # server that simply never mentioned the prompt says nothing either.
    if job is None and not record_read:
        if requested:
            raise _ClientIdRejected("nothing_vouched")
        return None, "indeterminate"

    recorded = job.client_id if job is not None and isinstance(job.client_id, str) and job.client_id.strip() else None
    return requested or recorded or _client_id_from_extra_data(extra), None


def _history_completed_nodes(host: str, port: int, prompt_id: str) -> set[str]:
    """Nodes the server itself records as having run, straight from ``/history``.

    Independent of the WS stream on purpose: the terminal envelope must list the
    nodes that ran even when no live event reached us (attached after the fact,
    an unresolvable client_id, a third-party submitter). Union of the
    ``execution_cached`` node ids, the ``executed`` list on an abnormal end, and
    every node that produced an output.
    """
    nodes: set[str] = set()
    try:
        h = _http_get_json(f"{local_base_url(host, port)}/history/{urllib.parse.quote(prompt_id, safe='')}")
    except RuntimeError:
        return nodes
    body = h.get(prompt_id) if isinstance(h, dict) else None
    if not isinstance(body, dict):
        return nodes
    status_obj = body.get("status")
    messages = status_obj.get("messages") if isinstance(status_obj, dict) else None
    for msg in messages or []:
        if not (isinstance(msg, list) and len(msg) > 1 and isinstance(msg[1], dict)):
            continue
        if msg[0] == "execution_cached":
            listed = msg[1].get("nodes")
        elif msg[0] in ("execution_error", "execution_interrupted"):
            listed = msg[1].get("executed")
        else:
            continue
        if not isinstance(listed, list):
            continue
        # Same null guard as the live `_watch_execution_cached` path: this set
        # becomes the terminal envelope's completed nodes, and `str(None)`
        # would seat a fabricated `"None"` node in it.
        nodes.update(str(n) for n in listed if n is not None)
    outputs = body.get("outputs")
    if isinstance(outputs, dict):
        nodes.update(str(n) for n in outputs)
    return nodes


@dataclass
class _WatchState:
    """Loop-local state shared across the `jobs watch` WS recv loop.

    Holds both the immutable per-watch context (renderer, prompt_id, host,
    port) and the mutable accumulators the per-type handlers and the
    connect/timeout/cancel state machine both write to (completed_nodes,
    outputs, end_reason, end_details). ``terminal`` is the handlers' way of
    signalling the recv loop to break.
    """

    renderer: Any
    prompt_id: str
    host: str
    port: int
    completed_nodes: set[str] = field(default_factory=set)
    outputs: list[str] = field(default_factory=list)
    end_reason: str | None = None
    end_details: Any = None
    # The WS `execution_error` event payload, when the watch ended on one. The
    # poll/snapshot exits carry the same record under `end_details["error"]`;
    # both are surfaced as the envelope's `execution_error`.
    execution_error: dict[str, Any] | None = None
    terminal: bool = False
    # Nodes whose final (100% / errored) `progress` line has already been
    # emitted. `progress_state` repeats EVERY non-pending node on every
    # message, so without this the un-throttled final flush would re-fire for
    # an already-finished node on each later step of the run.
    progress_final: set[str] = field(default_factory=set)


def _watch_executing(state: _WatchState, data: dict[str, Any]) -> None:
    node = data.get("node")
    if node is None:
        # A null node marks the end of execution for the prompt.
        state.end_reason = "completed"
        state.terminal = True
        return
    renderer = state.renderer
    if renderer.is_pretty():
        # ``node`` is server-controlled; escape so it can't inject Rich markup.
        from rich.markup import escape

        renderer.console().print(f"[dim]→[/dim] executing node [bold]{escape(str(node))}[/bold]")
    renderer.event("executing", node=str(node), prompt_id=state.prompt_id)


def _watch_execution_cached(state: _WatchState, data: dict[str, Any]) -> None:
    # ONE event per cached node, matching what `comfy run` emits
    # (run/execution.py `on_cached`). The two streams are documented as one
    # dialect, so a consumer counting cached nodes per event must not have to
    # special-case a list-shaped `nodes` here. `title`/`class_type` are omitted:
    # watch has no workflow map to resolve them from, and both are optional in
    # the run dialect's own emission.
    nodes = data.get("nodes")
    # A non-list (e.g. the string "34") is not a node list: iterating it
    # would invent ids from its characters and seat them in completed_nodes.
    # The /history path already ignores this shape; the live handler must too.
    if not isinstance(nodes, list):
        return
    for n in nodes:
        state.completed_nodes.add(str(n))
    renderer = state.renderer
    if renderer.is_pretty():
        renderer.console().print(f"[dim]✓[/dim] cached: {len(nodes)} node(s)")
    for n in nodes:
        renderer.event(
            "execution_cached",
            node=str(n),
            prompt_id=state.prompt_id,
        )


def _watch_progress(state: _WatchState, data: dict[str, Any]) -> None:
    state.renderer.throttled_event(
        f"progress:{data.get('node')}",
        "progress",
        max_hz=10,
        node=str(data.get("node")),
        completed=data.get("value"),
        total=data.get("max"),
        prompt_id=state.prompt_id,
    )


def _progress_int(value: Any) -> int | None:
    """Coerce a progress counter to the ``integer|null`` the event schema declares.

    The legacy ``progress`` message carries ints; ``progress_state`` carries
    floats (``NodeProgressState.value``), and an unvalidated float would break
    ``run_event.json`` for every NDJSON consumer.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return int(value)
    except (ValueError, OverflowError):  # nan / inf
        return None


def _watch_progress_state(state: _WatchState, data: dict[str, Any]) -> None:
    """Handle ComfyUI's combined per-node ``progress_state`` message.

    Current ComfyUI emits ``progress_state`` (``comfy_execution/progress.py``)
    rather than the legacy per-node ``progress``; the legacy handler is kept for
    older servers. The payload is ``{"nodes": {node_id: {value, max, state}}}``
    holding EVERY non-pending node, resent on each transition — so this is also
    the most complete source of "which nodes actually ran", including compute
    nodes that never fire an ``executed`` event (that one only fires for nodes
    with UI output).
    """
    nodes = data.get("nodes")
    if not isinstance(nodes, dict):
        return
    renderer = state.renderer
    for node_id, node_state in nodes.items():
        if not isinstance(node_state, dict):
            continue
        node = str(node_id)
        if node in state.progress_final:
            continue
        phase = node_state.get("state")
        fields = {
            "node": node,
            "completed": _progress_int(node_state.get("value")),
            "total": _progress_int(node_state.get("max")),
            "prompt_id": state.prompt_id,
        }
        if phase in ("finished", "error"):
            state.progress_final.add(node)
            if phase == "finished":
                state.completed_nodes.add(node)
            # Emit the final line unthrottled: a 100%/errored step must not be
            # swallowed by the rate limiter (`progress_final` keeps it to once).
            renderer.event("progress", **fields)
        else:
            renderer.throttled_event(f"progress:{node}", "progress", max_hz=10, **fields)


def _watch_executed(state: _WatchState, data: dict[str, Any]) -> None:
    renderer = state.renderer
    node = str(data.get("node"))
    state.completed_nodes.add(node)
    output = data.get("output") or {}
    for key in ("images", "gifs", "videos", "audio", "files"):
        for item in output.get(key) or []:
            if isinstance(item, dict) and "filename" in item:
                q = urllib.parse.urlencode({k: item[k] for k in ("filename", "subfolder", "type") if k in item})
                url = f"{local_base_url(state.host, state.port)}/view?{q}"
                state.outputs.append(url)
                if renderer.is_pretty():
                    renderer.console().print(f"[bold green]✓[/bold green] output: [cyan]{url}[/cyan]")
                renderer.event("output", url=url, prompt_id=state.prompt_id)
    renderer.event("executed", node=node, prompt_id=state.prompt_id)


def _absorb_executed_list(state: _WatchState, data: dict[str, Any]) -> None:
    """Fold an event's ``executed`` node list into ``completed_nodes``.

    ``execution_error`` and ``execution_interrupted`` both carry the full list
    of nodes that had already run when the prompt ended — the only place that
    list is available on an abnormal exit.
    """
    for n in data.get("executed") or []:
        state.completed_nodes.add(str(n))


def _watch_execution_error(state: _WatchState, data: dict[str, Any]) -> None:
    _absorb_executed_list(state, data)
    state.end_reason = "error"
    state.end_details = data
    state.execution_error = data
    state.terminal = True


def _watch_execution_success(state: _WatchState, data: dict[str, Any]) -> None:
    """Current ComfyUI's end-of-prompt signal.

    Older servers marked the end with ``executing`` + ``node: null`` (still
    handled above). Without this, a successful watch only ended once a ``recv``
    timed out and the ``/history`` snapshot showed completion — i.e. it sat idle
    for the full ``--timeout`` (30s by default) after the job was already done.
    """
    state.end_reason = "completed"
    state.terminal = True


def _watch_execution_interrupted(state: _WatchState, data: dict[str, Any]) -> None:
    _absorb_executed_list(state, data)
    state.end_reason = "cancelled"
    state.end_details = data
    state.terminal = True


# type → pure per-message handler. Each mutates ``state`` (and sets
# ``state.terminal`` for the terminal events); the recv loop owns the break.
_WATCH_HANDLERS = {
    "executing": _watch_executing,
    "execution_cached": _watch_execution_cached,
    "progress": _watch_progress,
    "progress_state": _watch_progress_state,
    "executed": _watch_executed,
    "execution_error": _watch_execution_error,
    "execution_success": _watch_execution_success,
    "execution_interrupted": _watch_execution_interrupted,
}


@app.command("watch", help="Tail live execution events for a prompt_id (WS local / polling cloud).")
@tracking.track_command("jobs")
def watch_cmd(
    prompt_id: Annotated[str, typer.Argument(help="The prompt_id returned by `comfy run`.")],
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int | None, typer.Option()] = None,
    timeout: Annotated[
        int,
        typer.Option(
            help=(
                "Per-recv (or per-poll) timeout in seconds. A watch that polls instead of "
                "attaching (a borrowed run, or one whose record cannot be read) has no recv to "
                "time out: it reconciles every 2s, and this only sizes its not-found deadline."
            )
        ),
    ] = 30,
    where: Annotated[
        str | None,
        typer.Option("--where", help="'local' (WebSocket), 'cloud' or 'deployment:<id>' (HTTP polling)."),
    ] = None,
    poll_interval: Annotated[
        float,
        typer.Option("--poll-interval", help="Cloud or deployment: seconds between status polls."),
    ] = 1.5,
    max_wait: Annotated[
        float,
        typer.Option("--max-wait", help="Cloud or deployment: give up after this many seconds total."),
    ] = 600.0,
    client_id: Annotated[
        str | None,
        typer.Option(
            "--client-id",
            help=(
                "Local-only: attach as this WS client_id instead of the submitting one. "
                "ComfyUI sends execution events only to the submitting session, so watch "
                "resolves that id automatically; override it as a last resort if resolution "
                "picks wrong. Refused on a run that borrowed a live client's socket, on an id "
                "another queued run borrowed, and whenever the records that would show either "
                "cannot be read — attaching could cut that client off."
            ),
        ),
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    renderer = get_renderer()

    # Ahead of the cloud branch and the server probe, because this needs
    # neither: it reads one string. `comfy run` validates it just as early, and
    # anywhere later the flag is silently dropped on the paths that return
    # first — a cloud target, or a local server that is down. Left unstripped,
    # "  " would be attached as a literal client_id that can never receive
    # anything.
    if client_id is not None and not client_id.strip():
        renderer.error(
            code="client_id_rejected",
            message="--client-id must not be empty",
            hint="pass the submitting client's id, or omit --client-id to resolve it automatically",
            details={"reason": "empty"},
        )
        raise typer.Exit(code=1)
    client_id = client_id.strip() if client_id is not None else None

    label = _stamp_where(renderer, where, command="jobs watch", host=host, port=port)
    if label == "deployment":
        from comfy_cli.deployment_target import load_context

        if client_id:
            renderer.error(code="client_id_rejected", message="--client-id is local only")
            raise typer.Exit(1)
        context = load_context(
            _deployment_decision(where, command="jobs watch"), renderer=renderer, command="jobs watch"
        )
        return _cloud_watch(prompt_id, poll_interval=poll_interval, max_wait=max_wait, deployment=context)
    if label == "cloud":
        return _cloud_watch(prompt_id, poll_interval=poll_interval, max_wait=max_wait)

    with report_usage_error(renderer, command="jobs watch"):
        h, p = _resolve_host_port(host, port)
    _server_or_error(h, p)

    # If the job already finished, just print status and return — there will
    # be no more WS events.
    snap = _snapshot(h, p, prompt_id)
    if snap and snap["status"] in {"completed", "error", "cancelled"}:
        # No stream to summarise, so the node list has to come from /history —
        # `completed_nodes` is part of the watch envelope on every exit path.
        snap["completed_nodes"] = sorted(_history_completed_nodes(h, p, prompt_id))
        # Same envelope shape as the live path — a consumer reading
        # `data.attached` must never hit a missing key. The prompt already
        # ended, so no session was attached and there is no id to report.
        snap["client_id"] = None
        snap["attached"] = False
        # No socket, but not withheld either — the prompt simply ended first.
        # The key is still published so a consumer that branches on it never
        # hits a missing one, as with `client_id` and `attached`.
        snap["poll_reason"] = None
        if renderer.is_pretty():
            renderer.console().print(f"[dim]Prompt {prompt_id} already {snap['status']}; nothing more to watch.[/dim]")
            # Before the promotion below, which moves the key this renders from.
            _render_status_pretty(snap, host=h, port=p)
        # Same promotion the live path does when it ends. `_emit_terminal`
        # keys its trimming and redaction on `execution_error`, so a failure
        # left where `_snapshot` puts it reaches the envelope whole — full
        # traceback, and a `current_inputs` that can hold an api_key.
        if isinstance(snap.get("error"), dict):
            snap["execution_error"] = snap.pop("error")
        _emit_terminal(renderer, snap, command="jobs watch")
        return

    # Re-attach as the submitting session, otherwise the server addresses every
    # execution event to a socket we are not holding and this watch sees nothing.
    try:
        attached_client_id, poll_reason = _select_watch_client_id(h, p, prompt_id, client_id)
    except _ClientIdRejected as e:
        message, hint = e.text
        renderer.error(
            code="client_id_rejected",
            message=message,
            hint=hint,
            details={"reason": e.reason},
        )
        raise typer.Exit(code=1)

    poll_only = poll_reason is not None
    token = cancellation.get_token()
    ws = None
    ws_client_id = None
    if not poll_only:
        ws = WebSocket()
        ws_client_id = attached_client_id or str(uuid.uuid4())
        try:
            ws_url = local_ws_url(h, p, f"/ws?clientId={urllib.parse.quote(ws_client_id, safe='')}")
            local_ws_connect(ws, ws_url)
        except (WebSocketException, ConnectionError, OSError) as e:
            renderer.error(
                code="ws_disconnected",
                message=f"Could not open WebSocket: {e}",
                hint="check the server is reachable; try `comfy jobs status` instead",
            )
            raise typer.Exit(code=1)
        token.on_cancel(lambda: _safe_close_ws(ws))
        ws.settimeout(timeout)

    state = _WatchState(renderer=renderer, prompt_id=prompt_id, host=h, port=p)
    saw_any_event = False
    missing_deadline: float | None = None
    start = time.time()

    if renderer.is_pretty():
        renderer.console().print(f"[bold]Watching prompt[/bold] {prompt_id} on {h}:{p}   [dim](Ctrl-C to stop)[/dim]")
        if poll_reason == "borrowed":
            renderer.console().print(
                "[yellow]![/yellow] [dim]this run was submitted for another client (comfy run "
                "--client-id) so that client receives its live events; attaching as it would cut "
                "it off, so this watch polls status instead[/dim]"
            )
        elif poll_reason == "indeterminate":
            renderer.console().print(
                "[yellow]![/yellow] [dim]could not confirm whether this run was submitted for another "
                "client — no record of it could be read, so no socket was opened and this watch polls "
                "status instead[/dim]"
            )
        elif attached_client_id is None:
            renderer.console().print(
                "[yellow]![/yellow] [dim]could not resolve the submitting client_id — the server "
                "may not send live events for this prompt; pass --client-id if you know it[/dim]"
            )

    try:
        while True:
            raw = None
            poll_now = poll_only
            if poll_only:
                if token.wait(_POLL_ONLY_WATCH_POLL_S):
                    state.end_reason = "cancelled"
                    break
            else:
                try:
                    raw = ws.recv()
                except WebSocketTimeoutException:
                    poll_now = True
                except (WebSocketException, ConnectionError, OSError) as e:
                    # Cancellation closes the socket out from under recv(). Check
                    # the token before classifying as "server disconnected".
                    if token.is_set():
                        state.end_reason = "cancelled"
                        break
                    renderer.error(
                        code="ws_disconnected",
                        message=f"Lost connection while watching {prompt_id}: {e}",
                        hint="re-run `comfy jobs status` to check final state",
                    )
                    raise typer.Exit(code=1) from e

            if poll_now:
                # If the job moved to completed between recvs, exit cleanly.
                snap = _snapshot(h, p, prompt_id)
                if snap and snap["status"] in {"completed", "error", "cancelled"}:
                    state.end_reason = snap["status"]
                    state.end_details = snap
                    state.outputs.extend(snap.get("outputs") or [])
                    break
                # Bounded wait for an unknown prompt: if the server has never
                # heard of this prompt_id (no snapshot) and no events have
                # arrived, don't loop forever on a typoed/already-pruned id —
                # mirror the cloud path's deadline and surface prompt_not_found.
                if snap is None and not saw_any_event:
                    if missing_deadline is None:
                        missing_deadline = time.time() + max(timeout, 1)
                    elif time.time() >= missing_deadline:
                        # The enclosing `finally` closes the socket.
                        renderer.error(
                            code="prompt_not_found",
                            message=f"prompt {prompt_id} not found on {h}:{p}",
                            hint="check the prompt_id; it may be a typo or already pruned",
                            details={"prompt_id": prompt_id, "host": h, "port": p},
                        )
                        raise typer.Exit(code=1)
                else:
                    missing_deadline = None
                continue
            if not isinstance(raw, str):
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            data = msg.get("data") or {}
            if data.get("prompt_id") != prompt_id:
                continue
            saw_any_event = True
            # ``type`` is server-controlled: a JSON array/object is unhashable
            # and would make dict.get() raise TypeError, so only dispatch on a
            # str key (unknown types fall through to be ignored, as before).
            mtype = msg.get("type")
            handler = _WATCH_HANDLERS.get(mtype) if isinstance(mtype, str) else None
            if handler is not None:
                handler(state, data)
                if state.terminal:
                    break
    finally:
        if ws is not None:
            _safe_close_ws(ws)

    elapsed = time.time() - start
    final_status = state.end_reason or ("completed" if state.completed_nodes else "unknown")
    # Union in the server's own record of what ran. Strictly additive and done
    # AFTER `final_status` is derived, so it can only correct an under-reported
    # node list — never invent a terminal status the stream did not observe.
    state.completed_nodes |= _history_completed_nodes(h, p, prompt_id)
    if renderer.is_pretty():
        from rich.text import Text

        if final_status == "completed":
            renderer.console().print(
                Text.assemble(("\n✓ ", "bold green"), ("completed", "bold green"), (f"  in {elapsed:.1f}s", "dim"))
            )
        elif final_status == "error":
            renderer.console().print(Text.assemble(("\n✗ ", "bold red"), ("error", "bold red")))
        elif final_status == "cancelled":
            renderer.console().print(Text.assemble(("\n⊘ ", "yellow"), ("cancelled", "yellow")))

    payload = {
        "prompt_id": prompt_id,
        "status": final_status,
        "outputs": state.outputs,
        "completed_nodes": sorted(state.completed_nodes),
        "elapsed_seconds": elapsed,
        "host": h,
        "port": p,
        # Which session this watch listened as, and whether that was the
        # prompt's real submitter — the difference between a live stream and
        # silence, so it belongs in the envelope rather than only in the logs.
        "client_id": ws_client_id,
        "attached": attached_client_id is not None,
        # Why no socket was opened, when none was. Pretty mode explains this in
        # prose; without it here a --json consumer sees `attached: false` and
        # cannot tell the two apart, though they want opposite responses —
        # `borrowed` means drop --client-id, `indeterminate` means retry.
        "poll_reason": poll_reason,
    }
    if final_status == "completed":
        # A live WebSocket completion does not carry the raw /history outputs
        # that `_snapshot` classifies.  Copy only its explanatory note into the
        # live envelope; the stream remains authoritative for output URLs and
        # all of the watch metadata above.
        terminal_snapshot = state.end_details if isinstance(state.end_details, dict) else None
        if not terminal_snapshot or terminal_snapshot.get("status") not in {"completed", "error", "cancelled"}:
            terminal_snapshot = _settled_terminal_snapshot(h, p, prompt_id)
        if isinstance(terminal_snapshot, dict) and isinstance(terminal_snapshot.get("note"), str):
            payload["note"] = terminal_snapshot["note"]
            if renderer.is_pretty():
                from rich.text import Text

                renderer.console().print(Text(sanitize(payload["note"]), style="dim"))
    if state.end_details is not None:
        details = dict(state.end_details) if isinstance(state.end_details, dict) else {"raw": state.end_details}
        if final_status == "error" and isinstance(details.get("error"), dict):
            payload["execution_error"] = details.pop("error")
        payload["details"] = details
    if final_status == "error" and "execution_error" not in payload and isinstance(state.execution_error, dict):
        # Live exit: the event itself is the structured record (the same shape
        # `/history` stores under `status.messages`), so promote it too — one
        # key for the failure whichever way the watch ended.
        payload["execution_error"] = dict(state.execution_error)
    if not saw_any_event and final_status == "unknown":
        payload["hint"] = "watch returned without events; the prompt may already have completed"
    _emit_terminal(renderer, payload, command="jobs watch")


# ---------------------------------------------------------------------------
# Cloud handlers — /api/jobs, /api/jobs/<id>, /api/history_v2/<id>
# ---------------------------------------------------------------------------


def _resolve_jobs_decision(where: str | None, *, command: str = "jobs"):
    from comfy_cli import where as where_module

    try:
        return where_module.resolve_default(flag=where)
    except where_module.WhereUnsupportedError as exc:
        raise where_module.where_error_exit(exc, command=command, supported=("local", "cloud")) from exc
    except ValueError:
        try:
            return where_module.resolve(flag=where, config_value=None)
        except ValueError as exc:
            raise where_module.where_error_exit(exc, command=command, supported=("local", "cloud")) from exc


def _is_cloud(where: str | None) -> bool:
    """Resolve the effective backend for ``jobs`` commands: per-command
    ``--where`` flag > global ``--where`` > ``COMFY_WHERE`` env var > project >
    persisted ``where_default`` config > default ``local``.
    """
    from comfy_cli import where as where_module

    decision = _resolve_jobs_decision(where, command="jobs")
    return decision.target is where_module.WhereTarget.CLOUD


def _stamp_where(
    renderer,
    where: str | None,
    *,
    command: str = "jobs",
    host: str | None = None,
    port: int | None = None,
) -> str:
    """Resolve this invocation's routing target and stamp it on the renderer."""
    from comfy_cli import where as where_module

    decision = _resolve_jobs_decision(where, command=command)
    where_module.refuse_host_port_for_deployment(
        decision, host=host, port=port, command=command, supported=("local", "cloud", "deployment")
    )
    renderer.where = decision.envelope_where
    return decision.target.value


def _deployment_decision(where: str | None, *, command: str):
    return _resolve_jobs_decision(where, command=command)


def _deployment_snapshot(prompt_id: str, decision, *, cancel=False, context=None) -> dict:
    """Read or cancel a gateway job and return its snapshot with receipt fields."""
    from comfy_cli import deployment_target
    from comfy_cli.deploy_api_errors import DeployAPIError

    renderer = get_renderer()
    command = "jobs cancel" if cancel else renderer.command or "jobs status"
    try:
        context = context or deployment_target.load_context(decision, renderer=renderer, command=command)
        operation = deployment_target.cancel_job if cancel else deployment_target.get_job
        job = operation(context, prompt_id)
    except DeployAPIError as e:
        from comfy_cli import where as where_module
        from comfy_cli.cql.loader import last_deployment_catalog

        where_module.emit_deployment_preflight_error(
            renderer, e, decision=decision, command=command, catalog_result=last_deployment_catalog()
        )
        raise typer.Exit(code=1) from e
    status, raw = deployment_target.gateway_status(job)
    outputs = job.get("outputs") if isinstance(job.get("outputs"), list) else []
    receipt = deployment_target.receipt_fields(decision, context.catalog, job)
    return {
        "prompt_id": prompt_id,
        "status": status,
        "status_raw": raw,
        "outputs": outputs,
        **receipt,
    }


def _deployment_ls(decision, limit, watch, local_only, orphaned, all_wheres):
    from comfy_cli import deployment_target, where
    from comfy_cli.deploy_api_errors import DeployAPIError

    renderer = get_renderer()
    context = None if local_only else deployment_target.load_context(decision, renderer=renderer, command="jobs ls")
    scope = None if all_wheres or orphaned else decision.raw
    while True:
        rows = _gather_local_state_files(limit=limit, where=scope, orphaned_only=orphaned)
        receipts = {}
        if context:
            try:
                jobs = deployment_target.list_jobs(context, limit)
            except DeployAPIError as exc:
                where.emit_deployment_preflight_error(renderer, exc, decision=decision, catalog_result=context.catalog)
                raise typer.Exit(1) from exc
            server_rows = []
            for job in jobs:
                status, _ = deployment_target.gateway_status(job)
                server_rows.append(
                    JobRow(
                        job["id"], status, None, None, None, 0, where=decision.raw, updated_at=job.get("update_time")
                    )
                )
                receipts[job["id"]] = deployment_target.receipt_fields(decision, context.catalog, job)
            rows = _merge_jobs(rows, server_rows)[:limit]
        if renderer.is_pretty():
            _render_jobs_pretty(rows, host=decision.raw, port=443)
        if not watch:
            payload = {
                "jobs": [{**_row_to_dict(row), **receipts.get(row.prompt_id, {})} for row in rows],
                "count": len(rows),
                "scope": scope or "all",
                "where": decision.raw,
            }
            where.attach_deployment_target_fields(
                payload, decision=decision, catalog_result=context.catalog if context else None
            )
            renderer.emit(payload, command="jobs ls")
            return
        if cancellation.get_token().is_set():
            return
        time.sleep(2)


def _deployment_status(prompt_id: str, decision) -> None:
    renderer = get_renderer()
    snap = _deployment_snapshot(prompt_id, decision)
    if renderer.is_pretty():
        renderer.console().print(f"[bold]{snap['status']}[/bold] job {prompt_id} on deployment {snap['deployment_id']}")
    renderer.emit(snap, command="jobs status", where=None)


def _cloud_job_to_row(j: dict) -> JobRow:
    """Map a /api/jobs entry to our JobRow shape.

    Statuses go through the same map the watcher uses, so cloud's other failure
    spellings (``non_retryable_error``, ``lost``, ``canceled``) normalize to the
    row vocabulary instead of passing through raw. Beyond keeping the rendered
    status consistent with `jobs status`/`jobs watch`, it is what lets
    ``_merge_jobs`` recognize those rows as failures and keep the state file's
    ``error_code`` — the failures that most need a named cause.
    """
    raw_status = (j.get("status") or "").lower()
    status = _CLOUD_ROW_STATUS_MAP.get(raw_status, raw_status or "pending")
    outputs = int(j.get("outputs_count") or 0)
    return JobRow(
        prompt_id=str(j.get("id") or ""),
        status=status,
        queue_position=None,
        elapsed_seconds=None,
        workflow_size=None,
        outputs=outputs,
        # These rows come from the cloud job list; without this they'd take
        # JobRow's "local" default and supersede the state row that correctly
        # said "cloud", so `jobs ls --where cloud` would emit an envelope
        # saying cloud with every row inside claiming local.
        where="cloud",
    )


def _cloud_client():
    """Construct a unified Client targeting cloud. Raises if not signed in.

    Observer commands (status/ls/watch snapshots) must never clear the shared
    OAuth session on a fatal refresh error: batch workloads run dozens of these
    concurrently, and one spurious invalid_grant wiping the login mid-run turns
    a transient hiccup into a hard logout. Session lifecycle belongs to
    login/logout and the foreground submit path.
    """
    from comfy_cli.comfy_client import Client, Unauthenticated
    from comfy_cli.target import resolve_target

    target = resolve_target(where="cloud")
    try:
        return Client(target, clear_session_on_auth_failure=False)
    except Unauthenticated as e:
        renderer = get_renderer()
        renderer.error(code="cloud_unauthorized", message=str(e), hint="run: comfy cloud login")
        raise typer.Exit(code=1) from e


def _execution_error_line(err: Any) -> str | None:
    """Render a ``JobDetailResponse.execution_error`` object as one human line.

    ``/api/jobs/<id>`` serves a failed job's cause as a structured object
    (``node_id``, ``node_type``, ``exception_message``, ``exception_type``,
    ``traceback``, ``current_inputs``) — unlike the deprecated
    ``/api/job/<id>/status``, which served a single JSON-encoded
    ``error_message`` string. Flatten it back to the one-line shape the pretty
    `error` row and the snapshot's top-level ``error_message`` both consume
    (``_emit_terminal`` classifies the structured record directly, so it never
    round-trips through this line). Returns ``None`` when the record carries
    nothing nameable, so a present-but-empty record never fabricates an error
    line.

    Parsing is delegated to ``execution_errors.parse_error_message`` so this
    path and the watcher's ``classify`` path agree on *what the record says*
    whatever shape it arrives in — dict, JSON-encoded string or plain text.
    Only the rendering differs: the line below keeps ``exception_type``, which
    ``classify``'s envelope message drops in favour of the node prefix, and the
    pretty `error` row is the one place that type is surfaced to a human.
    """
    parsed = execution_errors.parse_error_message(err)

    def _one_line(value: Any) -> str:
        # `split()` on arbitrary whitespace, not `strip()`: an
        # `exception_message` with internal newlines (common for multi-line
        # server errors) would otherwise blow up a helper documented as
        # rendering "one human line" into a multi-row Rich cell.
        return " ".join(str(value or "").split())

    exception_message = _one_line(parsed.get("exception_message"))
    exception_type = _one_line(parsed.get("exception_type"))
    node_id = _one_line(parsed.get("node_id"))
    node_type = _one_line(parsed.get("node_type"))

    # Joining the present parts (rather than formatting both unconditionally)
    # is what keeps a record missing one field from rendering `ValueError: `
    # with a dangling separator.
    head = ": ".join(part for part in (exception_type, exception_message) if part)
    where = " ".join(part for part in (f"node {node_id}" if node_id else "", node_type) if part)
    if not where:
        return head or None
    # A record with node fields but no exception text used to render the bare
    # parenthetical `(node 5 KSampler)` — a cause-less error row. Borrow
    # `classify`'s stand-in cause so the line always states one.
    return f"{head or 'ComfyUI reported an execution error.'} ({where})"


def _ms_to_iso(value: Any) -> str | None:
    """Convert a Unix-millisecond timestamp to an ISO-8601 UTC string.

    ``JobDetailResponse`` serves ``create_time``/``update_time`` as integer
    milliseconds, where the deprecated status endpoint served ready-made
    ``created_at``/``updated_at`` strings. Callers (the pretty table rows, the
    JSON fields) expect the string shape, so normalize here. Anything that
    isn't a finite, representable number returns ``None`` rather than raising —
    a malformed timestamp must not take down a `jobs status` call.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _recorded_id_list(value: Any) -> list[str] | None:
    """A node-id list read back from a job state file, or None when it is not
    one. ``jobs_state.read`` checks keys, not types, so a hand-edited file can
    carry a bare string (which iterates as one id per character) or nested
    lists; neither may reach the targets check."""
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(v, (str, int)) and not isinstance(v, bool) for v in value):
        return None
    return [str(v) for v in value]


def _recorded_targets_warnings(prompt_id: str, record: Any) -> list[dict] | None:
    """The ``--output-node-ids`` verdict for a completed cloud job, judged
    against the targets ``comfy run`` recorded on its state file. None for a
    job with no (usable) recorded targets, so its snapshot keeps its shape.

    The history record can lag ``completed`` (absent, or status-only with no
    ``outputs``). Judging then would report every target missing, so the
    verdict says the check could not run yet instead."""
    from comfy_cli import jobs_state

    job = jobs_state.read(prompt_id)
    if job is None:
        return None
    targets = _recorded_id_list(job.output_node_ids)
    if targets is None:
        return None
    run_graph = _recorded_id_list(job.run_graph_node_ids) if job.run_graph_node_ids is not None else targets
    if run_graph is None:
        return None
    if not isinstance(record, dict) or not isinstance(record.get("outputs"), dict):
        unchecked_warnings: list[dict] = []
        unchecked_warnings.append(
            {
                "code": "output_node_ids_unchecked",
                "message": (
                    "the cloud has not returned this job's outputs yet, so --output-node-ids could not be "
                    f"checked; run `comfy jobs status {prompt_id} --where cloud` again"
                ),
            }
        )
        return unchecked_warnings
    from comfy_cli.command.run import _targeted_run_warnings

    graph_outputs = _recorded_id_list(job.graph_output_node_ids) if job.graph_output_node_ids is not None else None
    return _targeted_run_warnings(
        record, targets, dict.fromkeys(run_graph), bool(job.output_node_ids_checked), graph_outputs
    )


def _print_snapshot_warnings(renderer, snap: dict) -> None:
    for w in snap.get("warnings") or []:
        if isinstance(w, dict) and w.get("message"):
            renderer.console().print(f"[yellow]⚠ {sanitize_markup(str(w['message']))}[/yellow]")


def _emit_cloud_check_refused(prompt_id: str, e) -> None:
    """Render a refused status check of a cloud job with the same verdicts as ``run --wait``'s poll.

    A 402 gets ``cloud_poll_payment_required`` rather than "nothing was queued",
    a 429 says to check again, and every other status keeps ``cloud_http_error``
    with the job id. Unhandled, the ``HTTPError`` became ``internal_error`` with a
    "report as a comfy-cli bug" hint and no reason.

    ``jobs status/wait/watch`` take typed ids, so "the job was accepted, do not
    re-run it" is said only when this machine holds the job's submit record
    (``jobs_state``, written by ``comfy run``); a refused read of any other id
    does not show the job exists. The follow-up command keeps ``--where cloud``
    and the resolved project, so following it asks the same place.
    """
    import shlex

    from comfy_cli import jobs_state
    from comfy_cli.cloud_project import get_project_id
    from comfy_cli.command._cloud_errors import emit_status_error

    # The same id ``get_job_status`` sent: it strips surrounding whitespace, and
    # ``jobs_state`` rejects an id it would not have written.
    prompt_id = (prompt_id or "").strip()
    project = get_project_id()
    check = f"comfy jobs status {shlex.quote(prompt_id)} --where cloud" + (
        f" --cloud-project {shlex.quote(project)}" if project else ""
    )
    try:
        known = jobs_state.read(prompt_id) is not None
    except (OSError, ValueError):
        # An unreadable state dir (read-only config root) or an id no submit
        # record could carry leaves the id unknown; it must not replace the
        # server's refusal with an internal error.
        known = False
    if known:
        hint = f"the job was accepted; do not re-run it. Check it again with `{check}`"
        next_step = f"check it again with `{check}`; the job was accepted and may still be running"
    else:
        hint = f"the refusal does not show whether job {prompt_id} exists. Check it again with `{check}`"
        next_step = f"check it again with `{check}`"
    details: dict = {"status": e.status, "prompt_id": prompt_id}
    if project:
        details["cloud_project"] = project
    emit_status_error(
        get_renderer(),
        status=e.status,
        retry_after=e.retry_after,
        operation="poll",
        message=f"Cloud server refused the status check for job {prompt_id} (HTTP {e.status}): {e.message}",
        hint=hint,
        details=details,
        rate_limited_next_step=next_step,
        unauthorized_next_step=next_step,
        scope_body=e.body,
        www_authenticate=getattr(e, "www_authenticate", None),
        is_cloud=True,
        submitted_prompt_id=prompt_id,
        cloud_project=project,
        submission_known=known,
    )


def _cloud_status_snapshot(prompt_id: str, *, missing: Any = None) -> dict | None:
    """Compose a cloud snapshot from /api/jobs/<id> + /api/history_v2/<id>.

    Returns None when there is nothing usable. ``missing`` is returned instead
    for an explicit HTTP 404 only, so a caller can tell an absent job from an
    empty or `null` 200 body (both of which stay None).
    """
    from comfy_cli import jobs_state
    from comfy_cli.comfy_client import HTTPError, _group_outputs, extract_text_outputs

    client = _cloud_client()
    try:
        status = (
            client.get_job_status(prompt_id) if missing is None else client.get_job_status(prompt_id, missing=missing)
        )
    except HTTPError as e:
        _emit_cloud_check_refused(prompt_id, e)
        raise typer.Exit(code=1) from e
    if status is None or status is missing:
        return status
    raw = (status.get("status") or "").lower()
    # The shared alias map: /api/jobs serves ingest's filter enum, whose
    # `in_progress` is not in the published `status` enum and whose `cancelled`
    # only landed correctly by fall-through. Mapping here keeps the snapshot —
    # and everything downstream of it (`jobs status`, `jobs watch` state events,
    # `_TERMINAL_VERDICT`) — inside the vocabulary `schemas/jobs.json` declares.
    #
    # An unmapped status resolves to `unknown` rather than passing through raw:
    # unlike the per-row `jobs[].status` (deliberately unconstrained, so a new
    # server spelling widens the listing instead of breaking it), this top-level
    # `status` is a closed enum, and a raw `allocated` / `uploading` / future
    # addition emitted here is a payload a strict consumer must reject. `unknown`
    # is in that enum for exactly this case, and — like the passthrough it
    # replaces — is non-terminal, so nothing about when `_cloud_watch` stops
    # changes. The server's own word is kept verbatim in `status_raw` so no
    # diagnostic detail is lost to the canonicalization.
    state = jobs_state.CLOUD_STATUS_ALIASES.get(raw, "unknown") if raw else "pending"

    outputs: list[str] = []
    outputs_by_node: dict[str, list[str]] = {}
    outputs_by_item: dict[str, list[str]] = {}
    text_outputs: dict[str, list[str]] = {}
    record_outputs: Any = None
    targeted_warnings: list[dict] | None = None
    record: Any = None
    if state == "completed":
        try:
            record = client.get_history(prompt_id)
        except HTTPError as e:
            _emit_cloud_check_refused(prompt_id, e)
            raise typer.Exit(code=1) from e
        if record:
            # The raw map, for `_nothing_to_show_note`'s own census — see there
            # for why WHICH note is chosen cannot be decided on the extracted
            # views below (they recognize a narrower set of shapes than the
            # record, and than cloud's own output count).
            record_outputs = record.get("outputs")
            node_outputs = client.extract_outputs(record)
            outputs = [o["url"] for o in node_outputs]
            # Text/STRING node outputs live under outputs[node]["text"] as bare
            # strings, which the media flatten above drops. The local snapshot
            # has carried them since the key was added; cloud did not, so
            # `comfy download`'s text-only hint ("read the text with
            # `comfy jobs status <id>`") pointed at a cloud payload that could
            # not answer it. Same source record, so no extra request.
            text_outputs = extract_text_outputs(record)
            # The compose item_map (foreach item -> node ids) lives on the
            # job state file, written at submit time by `comfy run`.
            job = jobs_state.read(prompt_id)
            item_map = job.item_map if job is not None else None
            outputs_by_node, outputs_by_item = _group_outputs(node_outputs, item_map)
        # A `comfy run --output-node-ids` job is judged on its targets here,
        # the same check `comfy run --wait` runs, so an async run, `jobs watch`
        # and `jobs wait` also warn when the server ignored the targets.
        targeted_warnings = _recorded_targets_warnings(prompt_id, record)

    # `/api/jobs/<id>` (JobDetailResponse) serves the failure cause as a
    # structured `execution_error` object and the timestamps as Unix-ms ints —
    # the deprecated `/api/job/<id>/status` served `error_message` /
    # `created_at` / `updated_at` instead. Read both dialects: the timestamps
    # keep the old names as first choice (they carry the same information in a
    # ready-made shape), while the failure cause prefers the structured record
    # — see below.
    raw_execution_error = status.get("execution_error")
    # `current_inputs` — the failing node's widget values — can carry API keys,
    # and this record is emitted verbatim by `jobs status`. Redact before it
    # enters the payload at all, not at each rendering site.
    execution_error = (
        execution_errors.redact_record(raw_execution_error) if isinstance(raw_execution_error, dict) else None
    )
    # Only a *failed* job gets a cause synthesized from the record: a stale
    # `execution_error` left on a retried-then-succeeded job would otherwise
    # fabricate an `error` row on a green one. `canceled` is spelled out
    # alongside `_ERROR_STATUSES` because the state map above deliberately
    # leaves cloud's one-l spelling unmapped.
    failed = state in _ERROR_STATUSES or state == "canceled"
    # The structured record wins over `error_message` when the server sent
    # one: a deployment that fills `error_message` with a short generic string
    # ("job failed") alongside a detailed object would otherwise discard the
    # only copy of the real cause. Non-dict shapes (the deprecated dialect's
    # JSON-encoded string) still parse — `_execution_error_line` routes
    # everything through `execution_errors.parse_error_message`.
    error_message = (_execution_error_line(raw_execution_error) if failed else None) or status.get("error_message")

    snap: dict[str, Any] = {
        "prompt_id": prompt_id,
        "status": state,
        # The server's own spelling, before canonicalization. Always present so
        # an agent can tell `in_progress` from `executing` (and read a status
        # this CLI has not learned yet) without the closed `status` enum having
        # to widen for every server-side addition.
        "status_raw": raw or None,
        "outputs": outputs,
        "outputs_by_node": outputs_by_node,
        "outputs_by_item": outputs_by_item,
        # Same always-present additive key the local snapshot carries: full
        # untruncated strings for `--json`. `{}` when the run emitted no text —
        # and also, for now, on any non-completed status, since the history
        # record is only fetched in the completed branch above. So a failed
        # cloud run reports `{}` even if an earlier node emitted text, where
        # the local snapshot would surface that partial text; fetching history
        # for a failed cloud job is a separate change.
        "text_outputs": text_outputs,
        # Not served by the plural jobs-detail endpoint at all — kept so an
        # older deployment still populates it; never synthesized.
        "assigned_inference": status.get("assigned_inference"),
        "error_message": error_message,
        # The full structured record rides along for `--json` consumers; the
        # flattened one-liner above is what the pretty row and the envelope
        # classification read.
        "execution_error": execution_error,
        "created_at": status.get("created_at") or _ms_to_iso(status.get("create_time")),
        "updated_at": status.get("updated_at") or _ms_to_iso(status.get("update_time")),
        "base_url": client.target.base_url,
    }
    if targeted_warnings is not None:
        # Present only for a targeted job, so every other snapshot keeps its
        # shape. Same entries as `comfy run --wait`'s `data.warnings`.
        snap["warnings"] = targeted_warnings
    if note := _nothing_to_show_note(state, record_outputs, where="cloud"):
        snap["note"] = note
    return snap


def _cloud_status(prompt_id: str) -> None:
    cloud_preflight_or_exit()
    renderer = get_renderer()
    snap = _cloud_status_snapshot(prompt_id)
    if snap is None:
        renderer.error(
            code="prompt_not_found",
            message=f"No cloud prompt with id {prompt_id!r}.",
            hint="check `comfy jobs ls --where cloud`",
            details={"prompt_id": prompt_id},
        )
        raise typer.Exit(code=1)

    if renderer.is_pretty():
        from rich.table import Table

        # Rich parses a `str` table title as markup too, so the id belongs in
        # the same escaping regime as the cells — an unbalanced `[/]` there
        # raises `MarkupError` before a single row is added.
        tbl = Table(title=f"Cloud prompt {sanitize_markup(prompt_id[:8])}…", border_style="cyan", show_header=False)
        tbl.add_column(style="bold cyan")
        tbl.add_column()
        # Every cell below comes straight off `/api/jobs/<id>`. `status` is the
        # canonicalized one; when the server's spelling differs (an alias, or a
        # status this CLI does not know and canonicalized to `unknown`), show it
        # alongside so the pretty view never hides the server's actual word.
        raw_status = snap.get("status_raw")
        if raw_status and raw_status != snap["status"]:
            tbl.add_row("status", f"{sanitize_markup(snap['status'])} [dim]({sanitize_markup(raw_status)})[/dim]")
        else:
            tbl.add_row("status", sanitize_markup(snap["status"]))
        if snap.get("assigned_inference"):
            tbl.add_row("inference", sanitize_markup(snap["assigned_inference"]))
        if snap.get("created_at"):
            tbl.add_row("created", sanitize_markup(snap["created_at"]))
        if snap.get("updated_at"):
            tbl.add_row("updated", sanitize_markup(snap["updated_at"]))
        if snap.get("error_message"):
            # Same 600-char budget the local `/history` error cell uses, and for
            # the same reason: an unbounded API string becomes an unbounded Rich
            # cell. Truncate first, escape second (see `_render_status_pretty`).
            tbl.add_row("error", sanitize_markup(str(snap["error_message"])[:600]))
        for u in snap.get("outputs") or []:
            tbl.add_row("output", sanitize_markup(u))
        if preview_lines := _text_preview_lines(snap.get("text_outputs")):
            from rich.text import Text

            tbl.add_row("text", Text("\n").join(preview_lines))
        if snap.get("note"):
            tbl.add_row("note", sanitize_markup(str(snap["note"])))
        for w in snap.get("warnings") or []:
            if isinstance(w, dict) and w.get("message"):
                tbl.add_row("warning", f"[yellow]{sanitize_markup(str(w['message']))}[/yellow]")
        renderer.console().print(tbl)
    renderer.emit(snap, command="jobs status", where="cloud")


def _cloud_watch(prompt_id: str, *, poll_interval: float, max_wait: float, deployment=None) -> None:
    """Poll the selected job host, emitting NDJSON events on each transition."""
    renderer = get_renderer()
    if deployment:
        base_url = deployment.endpoint_origin
    else:
        cloud_preflight_or_exit()
        base_url = _cloud_client().target.base_url

    cancel_token = cancellation.get_token()
    deadline = time.time() + max_wait
    last_state: str | None = None
    start = time.time()

    if renderer.is_pretty():
        renderer.console().print(
            f"[bold]Watching {'deployment' if deployment else 'cloud'} prompt[/bold] {sanitize_markup(prompt_id)}   "
            f"[dim]({sanitize_markup(base_url)}, Ctrl-C to stop)[/dim]"
        )

    final_snap: dict | None = None
    while not cancel_token.is_set():
        snap = (
            _deployment_snapshot(prompt_id, deployment.decision, context=deployment)
            if deployment
            else _cloud_status_snapshot(prompt_id)
        )
        if snap is None:
            # Not yet known to the cloud — wait briefly.
            if time.time() >= deadline:
                renderer.error(
                    code="prompt_not_found",
                    message=f"prompt {prompt_id} not found on cloud after {max_wait}s",
                    details={"prompt_id": prompt_id, "base_url": base_url},
                )
                raise typer.Exit(code=1)
            time.sleep(max(0, min(poll_interval, deadline - time.time())))
            continue

        if snap["status"] != last_state:
            last_state = snap["status"]
            if renderer.is_pretty():
                # `_cloud_status` hardens the one-shot view of this same
                # snapshot; the streaming sibling prints the same server-chosen
                # `status` into markup on every transition, and a `[/]` in it
                # would raise `MarkupError` mid-poll. The `renderer.event` line
                # below stays raw on purpose — JSON escapes it already.
                renderer.console().print(f"[dim]→[/dim] state [bold]{sanitize_markup(last_state)}[/bold]")
            renderer.event("state", prompt_id=prompt_id, status=last_state)

        if snap["status"] in {"completed", "error", "cancelled"}:
            for u in snap.get("outputs") or []:
                renderer.event("output", url=u, prompt_id=prompt_id)
                if renderer.is_pretty():
                    renderer.console().print(
                        f"[bold green]✓[/bold green] output: [cyan]{sanitize_markup(str(u))}[/cyan]"
                    )
            if renderer.is_pretty():
                _print_snapshot_warnings(renderer, snap)
            final_snap = snap
            break

        if time.time() >= deadline:
            # The server's own spelling when we have it: "still unknown" names
            # nothing, and a timeout on a status this CLI cannot map is exactly
            # when the raw word is the whole diagnostic.
            stuck_at = snap.get("status_raw") or snap["status"]
            renderer.error(
                code="cloud_timeout",
                message=f"prompt {prompt_id} still {stuck_at} after {max_wait}s",
                hint="raise --max-wait" if deployment else "raise --max-wait or re-run with --where cloud",
                details=snap,
            )
            raise typer.Exit(code=1)

        time.sleep(max(0, min(poll_interval, deadline - time.time())))

    payload = final_snap or {"prompt_id": prompt_id, "status": "cancelled"}
    payload["elapsed_seconds"] = time.time() - start
    _emit_terminal(renderer, payload, command="jobs watch", where=None if deployment else "cloud")


def _safe_close_ws(ws) -> None:
    try:
        ws.close()
    except Exception:  # noqa: BLE001
        pass
