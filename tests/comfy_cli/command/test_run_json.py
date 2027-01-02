"""Unit tests for `comfy run --json` (NDJSON streaming through the renderer).

One dialect: the legacy `JsonEmitter` (`{"event": …, "error": {"kind": …}}`)
is gone. `comfy run --json` now emits the renderer's `event/1` stream —
`{"schema": "event/1", "type": …}` lines — terminated by a single
`{"schema": "envelope/1", "type": "envelope", ok, data, error}` line.
See `docs/json-output.md` for the contract these tests pin in place.

The tests cover:
  - every event type emitted at the right time and shape
  - every error.code for each documented failure path (all registered
    in `comfy_cli.error_codes`)
  - the final envelope on both success and failure, with exit codes
    (1 for errors, 130 for cancellation)
  - stream archetypes from the spec table
  - the duck-typed output filter rule
  - the cached/executed overlap semantics
"""

from __future__ import annotations

import io
import itertools
import json
import os
import sys
import tempfile
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
import typer
from websocket import WebSocketException, WebSocketTimeoutException

import comfy_cli
from comfy_cli.command.run import (
    WorkflowExecution,
    _classify_api_workflow,
    execute,
)
from comfy_cli.output import Renderer, set_renderer
from comfy_cli.output.renderer import OutputMode, reset_renderer_for_testing


@pytest.fixture(autouse=True)
def ndjson_renderer():
    """Install a fresh NDJSON renderer per test (the state `comfy run --json`
    runs in after `force_stream()`), and reset the singleton afterwards."""
    renderer = Renderer(mode=OutputMode.NDJSON, command="run")
    set_renderer(renderer)
    yield renderer
    reset_renderer_for_testing()


@pytest.fixture(autouse=True)
def local_preflight_catalog(monkeypatch):
    """Keep event/queue tests independent of any real server on localhost.

    Validation still runs against complete schemas. Tests for conversion HTTP
    and deliberately invalid catalogs override their specific boundary below.
    """
    from copy import deepcopy

    monkeypatch.setattr("comfy_cli.command.run._fetch_object_info", lambda *a, **k: deepcopy(OBJECT_INFO))

    def unexpected_catalog_request(*args, **kwargs):
        pytest.fail("unexpected real catalog request; mock the specific object_info transport")

    monkeypatch.setattr("comfy_cli.http._PLAIN_OPENER.open", unexpected_catalog_request)


@pytest.fixture
def simple_workflow():
    return {
        "1": {
            "class_type": "EmptyImage",
            "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0},
            "_meta": {"title": "Image"},
        },
        "2": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "x", "images": ["1", 0]},
            "_meta": {"title": "Save"},
        },
    }


@pytest.fixture
def workflow_file(simple_workflow):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(simple_workflow, f)
        f.flush()
        path = f.name
    yield path
    os.unlink(path)


def _parse_lines(out: str) -> list[dict]:
    lines = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        lines.append(json.loads(line))
    return lines


def _events(lines: list[dict]) -> list[dict]:
    return [ln for ln in lines if ln.get("type") != "envelope"]


def _envelope(lines: list[dict]) -> dict:
    assert lines, "expected at least one NDJSON line"
    last = lines[-1]
    assert last.get("type") == "envelope", f"last line is not the envelope: {last}"
    return last


def _run_execute_capture(workflow_path, capsys, **overrides):
    """Run execute() and return (parsed stdout lines, exit_code)."""
    kwargs = dict(
        host="127.0.0.1",
        port=8188,
        wait=True,
        verbose=False,
        timeout=30,
    )
    kwargs.update(overrides)
    exit_code = 0
    try:
        execute(workflow_path, **kwargs)
    except typer.Exit as e:
        exit_code = e.exit_code or 0
    out, _err = capsys.readouterr()
    return _parse_lines(out), exit_code


def _make_http_error(code: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="http://127.0.0.1:8188/prompt",
        code=code,
        msg=f"HTTP {code}",
        hdrs=None,
        fp=io.BytesIO(body),
    )


def _make_workflow_execution(workflow, *, with_progress: bool = False):
    """Build a `WorkflowExecution`. `with_progress=True` attaches a MagicMock
    progress object — needed by tests that exercise `update_overall_progress`."""
    progress = None
    if with_progress:
        progress = MagicMock()
        progress.add_task.return_value = 0
    return WorkflowExecution(
        workflow=workflow,
        host="127.0.0.1",
        port=8188,
        verbose=False,
        local_paths=False,
        progress=progress,
        timeout=30,
    )


class TestStreamShape:
    """Dialect-level invariants: schema fields, pretty-mode no-op, UTF-8."""

    def test_events_are_noop_in_pretty_mode(self, simple_workflow, capsys):
        set_renderer(Renderer(mode=OutputMode.PRETTY))
        ex = _make_workflow_execution(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed({"node": "2", "output": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]}})
        ex.on_cached({"nodes": ["1"]})
        out, _ = capsys.readouterr()
        # No NDJSON lines in pretty mode (event() is a no-op there).
        for line in out.splitlines():
            assert not line.strip().startswith("{"), f"unexpected JSON in pretty mode: {line!r}"

    def test_every_line_carries_schema_and_type(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "1"}}),
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        assert exit_code == 0
        for ln in _events(lines):
            assert ln["schema"] == "event/1", ln
            assert isinstance(ln["type"], str) and ln["type"], ln
        env = _envelope(lines)
        assert env["schema"] == "envelope/1"
        assert env["ok"] is True

    def test_non_ascii_round_trips_as_utf8(self, capsys, ndjson_renderer):
        # The renderer writes UTF-8 (ensure_ascii=False); consumers get the
        # original characters back after json.loads.
        ndjson_renderer.error(code="workflow_not_found", message="found: 猫_00001_.png")
        out, _ = capsys.readouterr()
        env = json.loads(out.strip())
        assert env["error"]["message"] == "found: 猫_00001_.png"
        assert "猫" in out

    def test_error_envelope_is_emitted_once(self, capsys, ndjson_renderer):
        ndjson_renderer.error(code="workflow_not_found", message="first")
        ndjson_renderer.error(code="workflow_empty", message="second")
        out, _ = capsys.readouterr()
        lines = _parse_lines(out)
        assert len(lines) == 1
        assert lines[0]["error"]["code"] == "workflow_not_found"


class TestClassifyApiWorkflow:
    def test_well_formed(self):
        assert _classify_api_workflow({"1": {"class_type": "X", "inputs": {}}})[0] == "ok"

    def test_empty_dict(self):
        assert _classify_api_workflow({})[0] == "empty"

    def test_invalid_first_node(self):
        assert _classify_api_workflow({"foo": "bar"})[0] == "invalid"

    def test_invalid_not_a_dict(self):
        assert _classify_api_workflow([])[0] == "invalid"


class TestPreFlightFailures:
    """Single error envelope, no events, exit 1."""

    def test_workflow_not_found(self, capsys):
        lines, exit_code = _run_execute_capture("/nonexistent.json", capsys)
        assert exit_code == 1
        assert len(lines) == 1
        env = _envelope(lines)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_not_found"

    def test_workflow_invalid_json(self, capsys):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{ this is not json")
            path = f.name
        try:
            with patch("comfy_cli.command.run.check_comfy_server_running", return_value=True):
                lines, exit_code = _run_execute_capture(path, capsys)
            assert exit_code == 1
            assert _envelope(lines)["error"]["code"] == "workflow_invalid_json"
        finally:
            os.unlink(path)

    def test_workflow_read_error_unicode(self, capsys):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".json", delete=False) as f:
            f.write(b"\xff\xfe\xfa\x00")  # invalid UTF-8
            path = f.name
        try:
            with patch("comfy_cli.command.run.check_comfy_server_running", return_value=True):
                lines, exit_code = _run_execute_capture(path, capsys)
            assert exit_code == 1
            assert _envelope(lines)["error"]["code"] == "workflow_read_error"
        finally:
            os.unlink(path)

    def test_workflow_empty_api(self, capsys):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({}, f)
            path = f.name
        try:
            with patch("comfy_cli.command.run.check_comfy_server_running", return_value=True):
                lines, exit_code = _run_execute_capture(path, capsys)
            assert _envelope(lines)["error"]["code"] == "workflow_empty"
        finally:
            os.unlink(path)

    def test_workflow_not_api_format(self, capsys):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"foo": "bar"}, f)
            path = f.name
        try:
            with patch("comfy_cli.command.run.check_comfy_server_running", return_value=True):
                lines, exit_code = _run_execute_capture(path, capsys)
            assert _envelope(lines)["error"]["code"] == "workflow_not_api_format"
        finally:
            os.unlink(path)

    def test_server_not_running(self, workflow_file, capsys):
        with patch("comfy_cli.command.run.check_comfy_server_running", return_value=False):
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        assert exit_code == 1
        env = _envelope(lines)
        assert env["error"]["code"] == "server_not_running"
        assert env["error"]["details"]["port"] == 8188


class TestSuccessfulRun:
    def test_no_wait_emits_prompt_preview_then_queued(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p123"}).encode()
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)
        assert exit_code == 0
        # prompt_preview is always emitted before queued so agents have a
        # full audit trail of the submitted workflow graph.
        assert [e["type"] for e in _events(lines)] == ["prompt_preview", "queued"]
        assert _events(lines)[0]["prompt"]
        queued = _events(lines)[1]
        assert queued["prompt_id"] == "p123"
        assert queued["validation_warnings"] == []
        env = _envelope(lines)
        assert env["ok"] is True
        assert env["data"]["status"] == "queued"
        assert env["data"]["prompt_id"] == "p123"

    def test_queued_envelope_field_set_local_golden(self, workflow_file, capsys):
        """Golden field set *and order* of the local async ``queued`` envelope.
        The shared ``_announce_async_queued`` helper must never
        silently drop/add/reorder a key — the envelope is a public agent-mode
        JSON contract. Local carries ``host``/``port`` as its locator."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
            patch("comfy_cli.jobs_state.write", return_value="/tmp/state.json"),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "pL"}).encode()
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)
        assert exit_code == 0
        data = _envelope(lines)["data"]
        assert list(data) == [
            "workflow",
            "status",
            "prompt_id",
            "client_id",
            "outputs",
            "elapsed_seconds",
            "host",
            "port",
            "state_file",
            "watcher_spawned",
        ]
        assert data["status"] == "queued"
        assert data["host"] == "127.0.0.1"
        assert data["port"] == 8188
        assert data["state_file"] == "/tmp/state.json"
        assert data["watcher_spawned"] is True
        assert data["outputs"] == []
        assert data["elapsed_seconds"] is None

    def test_queued_envelope_field_set_cloud_golden(self, monkeypatch, workflow_file, capsys):
        """Golden field set *and order* of the cloud non-wait ``queued``
        envelope. Cloud carries ``base_url`` (not ``host``/``port``) as its
        locator, and — like local — ``watcher_spawned``: docs/json-output.md
        documents the async envelope as the same on both targets,
        ``watcher_spawned`` included."""
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit=_FakeSubmit(prompt_id="pC")))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)
        assert exit_code == 0
        data = _envelope(lines)["data"]
        assert list(data) == [
            "workflow",
            "status",
            "prompt_id",
            "client_id",
            "outputs",
            "elapsed_seconds",
            "base_url",
            "state_file",
            "watcher_spawned",
        ]
        assert data["status"] == "queued"
        assert data["prompt_id"] == "pC"
        assert data["base_url"] == _FakeTarget.base_url
        assert data["state_file"] == "/tmp/state.json"
        assert data["watcher_spawned"] is True
        assert data["outputs"] == []
        assert data["elapsed_seconds"] is None

    def test_envelope_after_success(self, workflow_file, capsys):
        """Mocked WS flow → queued + executing/executed/output events + ok envelope."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance

            def msg(t, **d):
                return json.dumps({"type": t, "data": {"prompt_id": "p", **d}})

            ws_instance.recv.side_effect = [
                msg("executing", node="1"),
                msg(
                    "executed", node="1", output={"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]}
                ),
                msg("executing", node=None),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=True)

        assert exit_code == 0
        types = [e["type"] for e in _events(lines)]
        assert types == ["prompt_preview", "queued", "executing", "executed", "output"]
        executed = next(e for e in _events(lines) if e["type"] == "executed")
        assert executed["outputs"][0]["filename"] == "x.png"
        assert executed["outputs"][0]["category"] == "images"
        env = _envelope(lines)
        assert env["ok"] is True
        assert env["data"]["status"] == "completed"
        assert env["data"]["prompt_id"] == "p"
        assert len(env["data"]["outputs"]) == 1
        assert env["data"]["executed_node_ids"] == ["1"]


class TestQueueHttpErrors:
    """Verify the HTTP error mapping for /prompt failures."""

    def _setup_and_run(self, workflow_file, http_response, capsys, status=None, body=b""):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket"),
        ):
            if status is None:
                # Success path mock
                mock_open.return_value.__enter__.return_value.read.return_value = http_response
            else:
                mock_open.side_effect = _make_http_error(status, body)
            return _run_execute_capture(workflow_file, capsys)

    def test_400_with_node_errors_routes_to_prompt_rejected(self, workflow_file, capsys):
        body = json.dumps(
            {
                "error": {"type": "x", "message": "y"},
                "node_errors": {"1": {"errors": [{"type": "z", "message": "bad"}], "class_type": "X"}},
            }
        ).encode()
        lines, exit_code = self._setup_and_run(workflow_file, None, capsys, status=400, body=body)
        assert exit_code == 1
        env = _envelope(lines)
        assert env["error"]["code"] == "prompt_rejected"
        node_errors = env["error"]["details"]["node_errors"]
        assert isinstance(node_errors, list)
        assert any(rec["node_id"] == "1" for rec in node_errors)

    @pytest.mark.parametrize(
        "status,body,code",
        [
            (400, b"plain bad request", "client_error"),
            (401, b"unauthorized", "client_error"),
            (403, b"forbidden", "client_error"),
            (429, b"too many", "client_error"),
            (500, b"oops", "server_error"),
            (503, b"down", "server_error"),
        ],
    )
    def test_http_status_routes_to_code(self, workflow_file, capsys, status, body, code):
        lines, exit_code = self._setup_and_run(workflow_file, None, capsys, status=status, body=body)
        assert exit_code == 1
        env = _envelope(lines)
        assert env["error"]["code"] == code
        assert env["error"]["details"]["status"] == status
        assert env["error"]["details"]["body"] == body.decode()

    def test_200_with_non_json_body_routes_to_invalid_response(self, workflow_file, capsys):
        lines, exit_code = self._setup_and_run(workflow_file, b"<html>garbage</html>", capsys)
        env = _envelope(lines)
        assert env["error"]["code"] == "invalid_response"
        assert env["error"]["details"]["status"] == 200

    def test_200_without_prompt_id_routes_to_invalid_response(self, workflow_file, capsys):
        lines, exit_code = self._setup_and_run(workflow_file, json.dumps({"other": "x"}).encode(), capsys)
        assert _envelope(lines)["error"]["code"] == "invalid_response"

    def test_200_with_utf16_bom_body_routes_to_invalid_response(self, workflow_file, capsys):
        # `json.loads(bytes)` sniffs encoding before parsing — a UTF-16 BOM
        # makes it raise `UnicodeDecodeError`, not `JSONDecodeError`.
        lines, exit_code = self._setup_and_run(workflow_file, b"\x00\x01\xff\xfeNOT JSON \x80\x81", capsys)
        env = _envelope(lines)
        assert env["error"]["code"] == "invalid_response"
        assert env["error"]["details"]["status"] == 200

    def test_url_error_routes_to_connection_error(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket"),
        ):
            mock_open.side_effect = urllib.error.URLError("refused")
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        assert _envelope(lines)["error"]["code"] == "connection_error"

    def test_validation_warnings_on_200_with_partial_node_errors(self, workflow_file, capsys):
        """200 + non-empty node_errors → `queued` with validation_warnings populated."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            body = json.dumps(
                {
                    "prompt_id": "p",
                    "node_errors": {"3": {"errors": [{"type": "x", "message": "skipped"}], "class_type": "X"}},
                }
            ).encode()
            mock_open.return_value.__enter__.return_value.read.return_value = body
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        queued = next(e for e in _events(lines) if e["type"] == "queued")
        warnings = queued["validation_warnings"]
        assert isinstance(warnings, list)
        rec = next(rec for rec in warnings if rec["node_id"] == "3")
        assert rec["class_type"] == "X"
        assert rec["errors"][0]["message"] == "skipped"


class TestQueuedEventShape:
    def test_queued_nodes_manifest_from_workflow(self, workflow_file, capsys, simple_workflow):
        """`nodes` lists one entry per workflow node with node_id, class_type, title."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)
        queued = next(e for e in _events(lines) if e["type"] == "queued")
        assert queued["client_id"]
        nodes = queued["nodes"]
        assert len(nodes) == 2
        by_id = {n["node_id"]: n for n in nodes}
        assert by_id["1"]["class_type"] == "EmptyImage"
        assert by_id["1"]["title"] == "Image"  # _meta.title wins
        assert by_id["2"]["class_type"] == "SaveImage"
        assert by_id["2"]["title"] == "Save"


class TestWebSocketEvents:
    def _run_with_ws_messages(self, workflow_file, recv_side_effect, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = recv_side_effect
            return _run_execute_capture(workflow_file, capsys)

    def test_websocket_timeout(self, workflow_file, capsys):
        # Advance a fake clock past the 30s budget on the first poll so the
        # wall-clock backstop fires without a real 30s wait.
        fake_time = MagicMock()
        fake_time.time.side_effect = itertools.count(1000.0, 31.0).__next__
        fake_time.monotonic.side_effect = itertools.count(1000.0, 31.0).__next__
        with patch("comfy_cli.command.run.execution.time", fake_time):
            lines, exit_code = self._run_with_ws_messages(
                workflow_file,
                WebSocketTimeoutException("timed out"),
                capsys,
            )
        assert exit_code == 1
        env = _envelope(lines)
        assert env["error"]["code"] == "ws_timeout"
        assert env["error"]["details"]["timeout"] == 30
        # A job was queued, so the hint names it for `comfy jobs status`.
        assert "comfy jobs status p" in env["error"]["hint"]

    def test_connect_timeout_hint_names_no_job(self, workflow_file, capsys):
        """A timeout raised by the websocket handshake fires before anything is
        queued, so the hint must not send the user to a job that doesn't exist."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open"),
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            MockWs.return_value.connect.side_effect = WebSocketTimeoutException("handshake timed out")
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        assert exit_code == 1
        env = _envelope(lines)
        assert env["error"]["code"] == "ws_timeout"
        assert "prompt_id" not in env["error"]["details"]
        assert "jobs status" not in env["error"]["hint"]

    def test_connection_lost_websocket(self, workflow_file, capsys):
        lines, exit_code = self._run_with_ws_messages(
            workflow_file,
            WebSocketException("dropped"),
            capsys,
        )
        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "ws_disconnected"

    def test_keyboard_interrupt_maps_to_cancelled_exit_130(self, workflow_file, capsys):
        lines, exit_code = self._run_with_ws_messages(
            workflow_file,
            KeyboardInterrupt(),
            capsys,
        )
        assert exit_code == 130
        env = _envelope(lines)
        assert env["ok"] is False
        assert env["error"]["code"] == "cancelled"

    def test_malformed_frame_is_skipped_run_completes(self, workflow_file, capsys):
        """Malformed JSON frames are silently skipped mid-stream. A valid
        executing(node=None) frame following the bad one still terminates
        the run normally with an ok envelope."""
        lines, exit_code = self._run_with_ws_messages(
            workflow_file,
            ["{not json", json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}})],
            capsys,
        )
        assert exit_code == 0
        env = _envelope(lines)
        assert env["ok"] is True
        assert env["data"]["status"] == "completed"

    def test_execution_error(self, workflow_file, capsys):
        messages = [
            json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "1"}}),
            json.dumps(
                {
                    "type": "execution_error",
                    "data": {
                        "prompt_id": "p",
                        "node_id": "1",
                        "node_type": "EmptyImage",
                        "exception_type": "RuntimeError",
                        "exception_message": "boom",
                        "traceback": ['  File "x.py"\n', "    raise RuntimeError\n"],
                    },
                }
            ),
        ]
        lines, exit_code = self._run_with_ws_messages(workflow_file, messages, capsys)
        assert exit_code == 1
        # An `execution_error` event precedes the error envelope.
        assert any(e["type"] == "execution_error" for e in _events(lines))
        env = _envelope(lines)
        assert env["error"]["code"] == "execution_error"
        assert env["error"]["message"] == "EmptyImage (node 1): boom"
        details = env["error"]["details"]
        assert details["node_id"] == "1"
        assert details["class_type"] == "EmptyImage"
        assert details["exception_type"] == "RuntimeError"
        assert details["title"] == "Image"  # from _meta.title
        # The envelope carries only the traceback tail; the full traceback
        # stays on the execution_error event.
        assert isinstance(details["traceback_tail"], list)
        assert any("raise RuntimeError" in frame for frame in details["traceback_tail"])
        assert "traceback" not in details

    def test_execution_error_node_id_coerced_to_str(self, workflow_file, capsys):
        # If ComfyUI ever sends node_id as an int, the contract still
        # requires a string in details.node_id.
        messages = [
            json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "1"}}),
            json.dumps(
                {
                    "type": "execution_error",
                    "data": {
                        "prompt_id": "p",
                        "node_id": 7,
                        "node_type": "EmptyImage",
                        "exception_type": "RuntimeError",
                        "exception_message": "boom",
                        "traceback": [],
                    },
                }
            ),
        ]
        lines, exit_code = self._run_with_ws_messages(workflow_file, messages, capsys)
        env = _envelope(lines)
        assert env["error"]["code"] == "execution_error"
        assert env["error"]["details"]["node_id"] == "7"
        assert isinstance(env["error"]["details"]["node_id"], str)

    def test_server_side_interrupt_maps_to_cancelled_exit_130(self, workflow_file, capsys):
        messages = [
            json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "1"}}),
            json.dumps({"type": "execution_interrupted", "data": {"prompt_id": "p"}}),
        ]
        lines, exit_code = self._run_with_ws_messages(workflow_file, messages, capsys)
        assert exit_code == 130
        assert _envelope(lines)["error"]["code"] == "cancelled"


class TestOutputObject:
    def _exec(self, simple_workflow):
        return _make_workflow_execution(simple_workflow, with_progress=True)

    def _executed_event(self, capsys):
        events = _parse_lines(capsys.readouterr().out)
        return next(e for e in events if e["type"] == "executed")

    def test_duck_typed_filter_skips_strings(self, simple_workflow, capsys):
        """ComfyUI's `text` output key emits a list of strings; the filter must skip non-file shapes."""
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed(
            {
                "node": "2",
                "output": {
                    "text": ["hello"],
                    "images": [{"filename": "x.png", "subfolder": "", "type": "output"}],
                },
            }
        )
        executed = self._executed_event(capsys)
        assert len(executed["outputs"]) == 1
        assert executed["outputs"][0]["category"] == "images"

    def test_duck_typed_filter_skips_booleans(self, simple_workflow, capsys):
        """`animated` key emits list of bool — must be skipped."""
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed(
            {
                "node": "2",
                "output": {
                    "animated": [True],
                    "images": [{"filename": "x.png", "subfolder": "", "type": "output"}],
                },
            }
        )
        executed = self._executed_event(capsys)
        assert len(executed["outputs"]) == 1

    def test_audio_category_recognized(self, simple_workflow, capsys):
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed(
            {
                "node": "2",
                "output": {
                    "audio": [{"filename": "a.wav", "subfolder": "sf", "type": "output"}],
                },
            }
        )
        executed = self._executed_event(capsys)
        assert executed["outputs"][0]["category"] == "audio"
        assert executed["outputs"][0]["filename"] == "a.wav"
        assert executed["outputs"][0]["subfolder"] == "sf"

    def test_output_url_has_correct_format(self, simple_workflow, capsys):
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed(
            {
                "node": "2",
                "output": {
                    "images": [{"filename": "x.png", "subfolder": "", "type": "output"}],
                },
            }
        )
        executed = self._executed_event(capsys)
        url = executed["outputs"][0]["url"]
        assert url.startswith("http://127.0.0.1:8188/view?")
        assert "filename=x.png" in url
        assert "type=output" in url

    def test_missing_subfolder_defaults_to_empty_string(self, simple_workflow, capsys):
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed(
            {
                "node": "2",
                "output": {
                    "images": [{"filename": "x.png", "type": "output"}],
                },
            }
        )
        executed = self._executed_event(capsys)
        assert executed["outputs"][0]["subfolder"] == ""


class TestNodeBookkeeping:
    """`cached_node_ids` / `executed_node_ids` aggregation surfaced in the
    success envelope (ported from the emitter's `completed` event)."""

    def test_cached_and_executed_can_overlap(self, simple_workflow):
        """Cached output-bearing nodes appear in both lists."""
        ex = _make_workflow_execution(simple_workflow)
        ex.prompt_id = "p"
        ex.on_cached({"nodes": ["2"]})
        ex.on_executed({"node": "2"})
        assert "2" in ex.cached_node_ids
        assert "2" in ex.executed_node_ids

    def test_node_ids_coerced_to_str(self, simple_workflow, capsys):
        ex = _make_workflow_execution(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executing({"node": 2})
        ex.on_cached({"nodes": [1]})
        ex.on_executed({"node": 2})
        assert ex.executed_node_ids == ["2"]
        assert ex.cached_node_ids == ["1"]
        events = _parse_lines(capsys.readouterr().out)
        for ev in events:
            assert isinstance(ev["node"], str), f"{ev['type']} node is {type(ev['node']).__name__}"

    def test_title_falls_back_to_class_type(self):
        ex = _make_workflow_execution({"1": {"class_type": "EmptyImage", "inputs": {}}})
        assert ex.get_node_title("1") == "EmptyImage"

    def test_title_falls_back_to_node_id_for_unknown(self):
        ex = _make_workflow_execution({})
        assert ex.get_node_title("unknown") == "unknown"


UI_WORKFLOW = {
    "nodes": [
        {
            "id": 1,
            "type": "EmptyImage",
            "inputs": [],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [10]}],
            "widgets_values": [64, 64, 1, 0],
            "mode": 0,
        },
        {
            "id": 2,
            "type": "PreviewImage",
            "inputs": [{"name": "images", "link": 10}],
            "outputs": [],
            "mode": 0,
        },
    ],
    "links": [[10, 1, 0, 2, 0, "IMAGE"]],
}

OBJECT_INFO = {
    "EmptyImage": {
        "input": {
            "required": {
                "width": ["INT", {"default": 512}],
                "height": ["INT", {"default": 512}],
                "batch_size": ["INT", {"default": 1}],
                "color": ["INT", {"default": 0}],
            }
        },
        "input_order": {"required": ["width", "height", "batch_size", "color"]},
        "output": ["IMAGE"],
        "output_name": ["IMAGE"],
        "output_node": False,
        "display_name": "Empty Image",
    },
    "SaveImage": {
        "input": {"required": {"filename_prefix": ["STRING", {"default": "ComfyUI"}], "images": ["IMAGE"]}},
        "input_order": {"required": ["filename_prefix", "images"]},
        "output": [],
        "output_node": True,
    },
    "PreviewImage": {
        "input": {"required": {"images": ["IMAGE"]}},
        "input_order": {"required": ["images"]},
        "output_node": True,
        "display_name": "Preview Image",
    },
}


@pytest.fixture
def ui_workflow_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(UI_WORKFLOW, f)
        f.flush()
        path = f.name
    yield path
    os.unlink(path)


class TestWorkflowPathExpansion:
    """Regression: `~/wf.json` must be expanded before the existence check.
    Otherwise scripted callers passing literal `~/...` see a misleading
    workflow_not_found."""

    def test_tilde_path_is_expanded_before_existence_check(self, capsys, monkeypatch, tmp_path):
        workflow_path = tmp_path / "wf.json"
        workflow_path.write_text(json.dumps({"1": {"class_type": "X", "inputs": {}}}))
        monkeypatch.setenv("HOME", str(tmp_path))
        lines, exit_code = _run_execute_capture("~/wf.json", capsys, print_prompt=True)
        assert _events(lines)[0]["type"] == "prompt_preview", lines

    def test_tilde_path_to_missing_file_reports_expanded_path(self, capsys, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        lines, exit_code = _run_execute_capture("~/missing.json", capsys, print_prompt=True)
        env = _envelope(lines)
        assert env["error"]["code"] == "workflow_not_found"
        # The error message should name the resolved path so the user can
        # see exactly where we looked.
        assert str(tmp_path) in env["error"]["message"]


class TestCliRunnerIntegration:
    """End-to-end: the typer entry callback chain (consent prompt, decorators,
    config init) must not leak any prose to stdout in stream mode. Direct
    `execute()` tests bypass this seam; agents on a fresh machine with
    no recorded consent are exactly where the original prompt-corrupts-stream
    bug would have hidden."""

    def _make_workflow_file(self, tmp_path):
        wf_path = tmp_path / "wf.json"
        wf_path.write_text(json.dumps({"1": {"class_type": "X", "inputs": {}}}))
        return str(wf_path)

    def test_cli_json_print_prompt_emits_clean_ndjson(self, tmp_path):
        # Smoke: default config state, --json --print-prompt → every stdout
        # line is valid JSON with `schema` and `type`, ending in an envelope.
        from typer.testing import CliRunner

        from comfy_cli.cmdline import app

        runner = CliRunner()  # non-TTY by default
        result = runner.invoke(
            app,
            ["run", "--workflow", self._make_workflow_file(tmp_path), "--json", "--print-prompt"],
            env={"COMFY_WHERE": "local"},
        )
        assert result.exit_code == 0, f"stdout={result.stdout!r}\nexc={result.exception!r}"
        lines = _parse_lines(result.stdout)
        assert lines, "expected at least one NDJSON line"
        for ln in lines:
            assert "schema" in ln
            assert "type" in ln
        env = _envelope(lines)
        assert env["ok"] is True
        # Consent prompt text must not appear.
        assert "Do you agree" not in result.stdout
        assert "improve the application" not in result.stdout

    def test_cli_json_with_fresh_consent_state_stays_clean(self, tmp_path):
        # The exact regression scenario: a fresh machine where consent has
        # never been recorded. The entry callback enables session-only
        # tracking via the non-TTY branch (PROVIDERS swapped out so no
        # network), and the resulting stdout must still be clean NDJSON.
        from typer.testing import CliRunner

        from comfy_cli.cmdline import app
        from comfy_cli.config_manager import ConfigManager

        _Cls = ConfigManager.__closure__[0].cell_contents
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir()
        with (
            patch.object(_Cls, "get_config_path", return_value=str(cfg_dir)),
            patch("comfy_cli.tracking.PROVIDERS", []),
        ):
            runner = CliRunner()
            result = runner.invoke(
                app,
                ["run", "--workflow", self._make_workflow_file(tmp_path), "--json", "--print-prompt"],
                env={"COMFY_WHERE": "local"},
            )
        assert result.exit_code == 0, f"stdout={result.stdout!r}\nexc={result.exception!r}"
        for ln in _parse_lines(result.stdout):
            assert "type" in ln
        assert "Do you agree" not in result.stdout
        assert "tracking" not in result.stdout.lower()


class TestPromptPreviewAlwaysEmitted:
    """In stream mode the converted workflow graph is always emitted as a
    `prompt_preview` event before `queued`. Agents debugging conversions
    or building an audit trail get full visibility without re-running
    with a flag."""

    def test_api_input_emits_prompt_preview_before_queued(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        types = [e["type"] for e in _events(lines)]
        assert types[0] == "prompt_preview"
        assert "queued" in types
        assert types.index("prompt_preview") < types.index("queued")
        assert _events(lines)[0]["prompt"]["1"]["class_type"] == "EmptyImage"

    def test_ui_input_emits_converted_then_prompt_preview_then_queued(self, ui_workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=OBJECT_INFO),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_post,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_post.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys)
        types = [e["type"] for e in _events(lines)]
        # Ordering: converted, prompt_preview, queued (then per-node events).
        c = types.index("converted")
        p = types.index("prompt_preview")
        q = types.index("queued")
        assert c < p < q

    def test_prompt_preview_excludes_client_id_and_extra_data(self, workflow_file, capsys):
        # The audit trail must carry only the workflow graph, never the
        # POST envelope's runtime fields (client_id, extra_data with api_key).
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys, api_key="sk-secret")
        preview = next(e for e in _events(lines) if e["type"] == "prompt_preview")
        prompt = preview["prompt"]
        assert "client_id" not in prompt
        assert "extra_data" not in prompt
        assert "sk-secret" not in json.dumps(prompt)


class TestPrintPrompt:
    """`--print-prompt` returns the would-be `/prompt` body and exits 0
    without POSTing. UI input still needs `/object_info`; API input
    doesn't touch the server at all."""

    def test_api_input_emits_prompt_preview_and_envelope_only(self, workflow_file, capsys):
        # No server probe, no /object_info fetch — API input is printed as-is.
        with (
            patch("comfy_cli.command.run.check_comfy_server_running") as mock_check,
            patch("comfy_cli.command.run.fetch_object_info") as mock_fetch,
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_post,
        ):
            lines, exit_code = _run_execute_capture(workflow_file, capsys, print_prompt=True)
        assert mock_check.call_count == 0
        assert mock_fetch.call_count == 0
        assert mock_post.call_count == 0
        assert exit_code == 0
        assert [e["type"] for e in _events(lines)] == ["prompt_preview"]
        preview = _events(lines)[0]
        assert preview["schema"] == "event/1"
        assert preview["prompt"]["1"]["class_type"] == "EmptyImage"
        env = _envelope(lines)
        assert env["ok"] is True
        assert env["data"]["status"] == "preview"

    def test_ui_input_emits_converted_then_prompt_preview(self, ui_workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=OBJECT_INFO),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_post,
        ):
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys, print_prompt=True)
        assert mock_post.call_count == 0
        assert [e["type"] for e in _events(lines)] == ["converted", "prompt_preview"]
        prompt = _events(lines)[1]["prompt"]
        assert isinstance(prompt, dict)
        # The converted prompt should have entries for the UI nodes.
        assert len(prompt) >= 1
        for entry in prompt.values():
            assert "class_type" in entry

    def test_ui_input_with_unreachable_object_info_routes_to_connection_error(self, ui_workflow_file, capsys):
        # --print-prompt skips the pre-flight server probe, but UI conversion
        # still needs /object_info, so an unreachable host surfaces here.
        with (
            patch("comfy_cli.http._PLAIN_OPENER.open", side_effect=urllib.error.URLError("Connection refused")),
        ):
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys, print_prompt=True)
        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "connection_error"

    def test_api_input_works_with_offline_server(self, workflow_file, capsys):
        # Hard-fail the server probe — the API path must not call it under --print-prompt.
        with patch(
            "comfy_cli.command.run.check_comfy_server_running", side_effect=AssertionError("must not be called")
        ):
            lines, exit_code = _run_execute_capture(workflow_file, capsys, print_prompt=True)
        assert _events(lines)[0]["type"] == "prompt_preview"

    def test_print_prompt_does_not_include_api_key_or_client_id(self, workflow_file, capsys):
        # The prompt_preview body should only carry the workflow graph,
        # not the runtime POST envelope (which would otherwise leak the api_key).
        lines, exit_code = _run_execute_capture(workflow_file, capsys, print_prompt=True, api_key="sk-secret")
        prompt = _events(lines)[0]["prompt"]
        assert "extra_data" not in prompt
        assert "client_id" not in prompt
        assert "sk-secret" not in json.dumps(prompt)

    def test_print_prompt_text_mode_pretty_prints_json(self, workflow_file, capsys):
        set_renderer(Renderer(mode=OutputMode.PRETTY))
        try:
            execute(workflow_file, host="127.0.0.1", port=8188, print_prompt=True)
        except typer.Exit:
            pass
        out, _err = capsys.readouterr()
        parsed = json.loads(out)
        assert "1" in parsed
        assert parsed["1"]["class_type"] == "EmptyImage"

    def test_print_prompt_does_not_post_when_workflow_invalid(self, capsys):
        # Pre-flight failures (workflow_not_found, workflow_not_api_format)
        # still produce an error envelope and exit 1 under --print-prompt.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"not": "a workflow"}, f)
            path = f.name
        try:
            lines, exit_code = _run_execute_capture(path, capsys, print_prompt=True)
            assert exit_code == 1
            assert _envelope(lines)["error"]["code"] == "workflow_not_api_format"
        finally:
            os.unlink(path)


class TestConvertedAndConversionErrors:
    """UI-input event path and the conversion_error / conversion_crash codes."""

    def test_converted_event_for_ui_input(self, ui_workflow_file, capsys):
        """`converted` is the first event when input is UI format."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=OBJECT_INFO),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys)

        converted = _events(lines)[0]
        assert converted["type"] == "converted"
        assert converted["schema"] == "event/1"
        assert converted["node_count"] == 2  # the UI workflow has 2 nodes

    def test_conversion_error_code(self, ui_workflow_file, capsys):
        """WorkflowConversionError → code=conversion_error."""
        from comfy_cli.workflow_to_api import WorkflowConversionError

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=OBJECT_INFO),
            patch(
                "comfy_cli.command.run.convert_ui_to_api",
                side_effect=WorkflowConversionError("broken graph"),
            ),
        ):
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys)

        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "conversion_error"

    def test_conversion_crash_code_with_exception_type(self, ui_workflow_file, capsys):
        """Unexpected converter crash → code=conversion_crash with details.exception_type."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=OBJECT_INFO),
            patch(
                "comfy_cli.command.run.convert_ui_to_api",
                side_effect=KeyError("missing field"),
            ),
        ):
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys)

        env = _envelope(lines)
        assert env["error"]["code"] == "conversion_crash"
        assert env["error"]["details"]["exception_type"] == "KeyError"

    def test_workflow_empty_after_conversion(self, capsys):
        """UI conversion producing {} → workflow_empty."""
        empty_ui = {"nodes": [], "links": []}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(empty_ui, f)
            f.flush()
            path = f.name
        try:
            with (
                patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
                patch("comfy_cli.command.run.fetch_object_info", return_value=OBJECT_INFO),
                patch("comfy_cli.command.run.convert_ui_to_api", return_value={}),
            ):
                lines, exit_code = _run_execute_capture(path, capsys)
            assert _envelope(lines)["error"]["code"] == "workflow_empty"
        finally:
            os.unlink(path)


class TestObjectInfoFailures:
    """HTTP and network errors on /object_info."""

    def test_object_info_unavailable_on_http_error(self, ui_workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._PLAIN_OPENER.open") as mock_open,
        ):
            # _make_http_error builds a /prompt URL by default — build the
            # /object_info HTTPError inline so the test exercises that path.
            mock_open.side_effect = urllib.error.HTTPError(
                url="http://127.0.0.1:8188/object_info",
                code=503,
                msg="HTTP 503",
                hdrs=None,
                fp=io.BytesIO(b"service unavailable"),
            )
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys)

        env = _envelope(lines)
        assert env["error"]["code"] == "object_info_unavailable"
        assert env["error"]["details"]["status"] == 503
        assert "service unavailable" in env["error"]["details"]["body"]

    def test_object_info_connection_error_on_urlerror(self, ui_workflow_file, capsys):
        """URLError on /object_info → connection_error (NOT object_info_unavailable)."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._PLAIN_OPENER.open") as mock_open,
        ):
            mock_open.side_effect = urllib.error.URLError("connection refused")
            lines, exit_code = _run_execute_capture(ui_workflow_file, capsys)

        assert _envelope(lines)["error"]["code"] == "connection_error"


class TestNodeCachedIntegration:
    """`execution_cached` WS message → execution_cached events with class_type / title."""

    def test_execution_cached_event_shape(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "execution_cached", "data": {"prompt_id": "p", "nodes": ["1", "2"]}}),
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys)

        cached_events = [e for e in _events(lines) if e["type"] == "execution_cached"]
        assert len(cached_events) == 2
        # Node 1 has _meta.title="Image"; class_type=EmptyImage
        n1 = next(e for e in cached_events if e["node"] == "1")
        assert n1["class_type"] == "EmptyImage"
        assert n1["title"] == "Image"
        # Node 2 has _meta.title="Save"; class_type=SaveImage
        n2 = next(e for e in cached_events if e["node"] == "2")
        assert n2["class_type"] == "SaveImage"
        assert n2["title"] == "Save"

        # All cached nodes also appear in the envelope's cached_node_ids.
        env = _envelope(lines)
        assert env["ok"] is True
        assert set(env["data"]["cached_node_ids"]) == {"1", "2"}


class TestNodeExecutedFiresEvenWithoutOutputs:
    """`executed` must fire whenever the server emits `executed` for our
    prompt, even when there's no `output` dict or it's empty (outputs=[])."""

    def _exec(self, simple_workflow):
        return _make_workflow_execution(simple_workflow, with_progress=True)

    def test_output_node_id_coerced_to_str(self, simple_workflow, capsys):
        # If the server ever sends `node` as an int, every emit site coerces —
        # outputs[i].node_id must too, since the contract says node_id is str.
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed(
            {
                "node": 2,
                "output": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]},
            }
        )
        events = _parse_lines(capsys.readouterr().out)
        executed = next(e for e in events if e["type"] == "executed")
        assert isinstance(executed["node"], str)
        assert executed["outputs"]
        for out in executed["outputs"]:
            assert isinstance(out["node_id"], str), (
                f"outputs[i].node_id leaked non-str: {type(out['node_id']).__name__}"
            )
            assert out["node_id"] == "2"

    def test_executed_with_missing_output(self, simple_workflow, capsys):
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed({"node": "2"})  # no `output` key at all
        events = _parse_lines(capsys.readouterr().out)
        executed = [e for e in events if e["type"] == "executed"]
        assert len(executed) == 1
        assert executed[0]["outputs"] == []
        assert executed[0]["node"] == "2"

    def test_executed_with_non_dict_output(self, simple_workflow, capsys):
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed({"node": "2", "output": []})  # list instead of dict
        events = _parse_lines(capsys.readouterr().out)
        executed = [e for e in events if e["type"] == "executed"]
        assert len(executed) == 1
        assert executed[0]["outputs"] == []

    def test_executed_with_empty_dict_output(self, simple_workflow, capsys):
        ex = self._exec(simple_workflow)
        ex.prompt_id = "p"
        ex.on_executed({"node": "2", "output": {}})
        events = _parse_lines(capsys.readouterr().out)
        executed = [e for e in events if e["type"] == "executed"]
        assert len(executed) == 1
        assert executed[0]["outputs"] == []


class TestFormatImagePathDefensive:
    """`format_image_path` must be defensive against missing `type` / `subfolder`
    keys — the duck-type filter only requires `filename`."""

    def _exec(self, simple_workflow):
        return _make_workflow_execution(simple_workflow, with_progress=True)

    def test_no_keyerror_on_missing_type(self, simple_workflow):
        ex = self._exec(simple_workflow)
        # Should not raise — `type` missing, should default to "output"
        url = ex.format_image_path({"filename": "x.png", "subfolder": ""})
        assert "filename=x.png" in url
        assert "type=output" in url

    def test_no_keyerror_on_missing_subfolder(self, simple_workflow):
        ex = self._exec(simple_workflow)
        url = ex.format_image_path({"filename": "x.png", "type": "output"})
        assert "filename=x.png" in url


class TestVerboseNoOpInJsonMode:
    """`--verbose` has no effect in stream mode. Regression against a bug
    where `log_node()` printed Rich-formatted lines to stdout when
    verbose=True, corrupting the NDJSON stream."""

    def test_verbose_does_not_corrupt_json_stream(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "execution_cached", "data": {"prompt_id": "p", "nodes": ["1"]}}),
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "2"}}),
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            try:
                execute(
                    workflow_file,
                    host="127.0.0.1",
                    port=8188,
                    wait=True,
                    verbose=True,
                    timeout=30,
                )
            except typer.Exit:
                pass
            out, _err = capsys.readouterr()
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            # Any Rich-formatted leak would make json.loads raise on a bare
            # "Cached : ..." line.
            json.loads(line)


class TestErrorPathCoverage:
    """Less-trodden paths: /object_info timeout/non-JSON, queue()
    TimeoutError/OSError, on_executed/on_progress None guards, on_cached
    None entries, two consecutive executing pattern."""

    def _make_workflow(self):
        return {
            "1": {
                "class_type": "EmptyImage",
                "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0},
                "_meta": {"title": "Image"},
            },
            "2": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "x", "images": ["1", 0]},
            },
        }

    def _make_exec(self, workflow):
        return _make_workflow_execution(workflow)

    def test_object_info_timeout_routes_to_connection_error(self, capsys):
        """fetch_object_info(timeout → connection_error)."""
        ui_wf = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyImage",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [64, 64, 1, 0],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(ui_wf, f)
            path = f.name
        try:
            with (
                patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
                patch("comfy_cli.http._PLAIN_OPENER.open", side_effect=TimeoutError("timed out")) as mock_open,
            ):
                lines, exit_code = _run_execute_capture(path, capsys)
            mock_open.assert_called_once_with("http://127.0.0.1:8188/object_info", timeout=30)
            assert _envelope(lines)["error"]["code"] == "connection_error"
        finally:
            os.unlink(path)

    def test_object_info_non_json_body_routes_to_object_info_unavailable(self, capsys):
        """fetch_object_info(200 + non-JSON body → object_info_unavailable status=200)."""
        ui_wf = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyImage",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [64, 64, 1, 0],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(ui_wf, f)
            path = f.name
        try:
            mock_resp = MagicMock()
            mock_resp.read.return_value = b"<html>not json</html>"
            mock_resp.__enter__ = MagicMock(return_value=mock_resp)
            mock_resp.__exit__ = MagicMock(return_value=False)
            with (
                patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
                patch("comfy_cli.http._PLAIN_OPENER.open", return_value=mock_resp),
            ):
                lines, exit_code = _run_execute_capture(path, capsys)
            env = _envelope(lines)
            assert env["error"]["code"] == "object_info_unavailable"
            assert env["error"]["details"]["status"] == 200
        finally:
            os.unlink(path)

    def test_queue_timeout_error_routes_to_connection_error(self, workflow_file, capsys):
        """queue()'s urlopen TimeoutError → connection_error."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open", side_effect=TimeoutError("post timed out")),
            patch("comfy_cli.command.run.WebSocket"),
        ):
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        assert _envelope(lines)["error"]["code"] == "connection_error"

    def test_queue_oserror_routes_to_connection_error(self, workflow_file, capsys):
        """queue()'s urlopen OSError → connection_error."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open", side_effect=OSError("network unreachable")),
            patch("comfy_cli.command.run.WebSocket"),
        ):
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        assert _envelope(lines)["error"]["code"] == "connection_error"

    def test_on_executed_none_node_id_does_not_emit(self, capsys):
        """If server emits `executed` without `node`, skip rather than emit
        a malformed event with node=null."""
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        # Missing "node" key entirely
        ex.on_executed({"output": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]}})
        # Explicit None
        ex.on_executed({"node": None})
        out, _ = capsys.readouterr()
        # No events emitted because we skipped pathological frames
        assert out.strip() == "", f"unexpected output for None node: {out!r}"

    def test_on_progress_none_node_id_does_not_emit(self, capsys):
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        ex.on_progress({"value": 1, "max": 10})  # missing node
        ex.on_progress({"node": None, "value": 2, "max": 10})
        out, _ = capsys.readouterr()
        assert out.strip() == ""

    def test_on_progress_emits_progress_event(self, capsys):
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        ex.on_progress({"node": "1", "value": 5, "max": 10})
        events = _parse_lines(capsys.readouterr().out)
        assert len(events) == 1
        ev = events[0]
        assert ev["type"] == "progress"
        assert ev["node"] == "1"
        assert ev["completed"] == 5
        assert ev["total"] == 10
        assert ev["prompt_id"] == "p"

    @pytest.mark.parametrize("malformed", [None, 42, "string", [1, 2, 3], True])
    def test_on_message_skips_non_dict_payloads(self, capsys, malformed):
        # A bad JSON frame (scalar, array, etc.) must not raise out of the
        # recv loop — that would tear down the run without a terminal
        # envelope and break the stream contract.
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        assert ex.on_message(malformed) is True
        out, _err = capsys.readouterr()
        assert out == ""

    def test_on_message_skips_when_data_is_not_dict(self, capsys):
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        # message is a dict but `data` is the wrong shape.
        assert ex.on_message({"type": "executing", "data": "not a dict"}) is True
        assert ex.on_message({"type": "executing", "data": [1, 2, 3]}) is True
        assert ex.on_message({"type": "executing", "data": None}) is True
        out, _err = capsys.readouterr()
        assert out == ""

    def test_on_executing_skips_when_node_key_missing(self, capsys):
        # Missing `node` key is a protocol violation; we skip rather than
        # treating it as None (which means "execution done").
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        assert ex.on_executing({"prompt_id": "p"}) is True

    def test_on_cached_skips_none_entries(self, capsys):
        wf = self._make_workflow()
        ex = self._make_exec(wf)
        ex.prompt_id = "p"
        ex.on_cached({"nodes": ["1", None, "2"]})
        events = _parse_lines(capsys.readouterr().out)
        assert len(events) == 2
        assert {ev["node"] for ev in events} == {"1", "2"}

    def test_two_consecutive_executing_includes_intermediate(self, workflow_file, capsys):
        """`executed_node_ids` is the union of nodes that emitted `executing`
        OR `executed` — intermediate compute nodes that only fire `executing`
        are still included so consumers see the complete 'what ran' picture."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "1"}}),
                # node 2 starts without an executed for 1 — intermediate compute node
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "2"}}),
                json.dumps(
                    {
                        "type": "executed",
                        "data": {
                            "prompt_id": "p",
                            "node": "2",
                            "output": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]},
                        },
                    }
                ),
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            lines, exit_code = _run_execute_capture(workflow_file, capsys)
        env = _envelope(lines)
        assert env["ok"] is True
        # Both nodes ran; both should appear in executed_node_ids
        # (1 via executing only, 2 via both events with dedup)
        assert set(env["data"]["executed_node_ids"]) == {"1", "2"}
        # And node 2 should only appear once (dedup verified)
        assert env["data"]["executed_node_ids"].count("2") == 1


class TestTimeoutAppliesToConnectAndPost:
    """`--timeout` must bound every blocking network call (ws.connect, /prompt
    POST, ws.recv) so the terminal-envelope guarantee holds under server hangs."""

    def test_queue_passes_timeout_to_urlopen(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            # Single executing(node=None) → on_executing returns False → loop exits
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            try:
                execute(
                    workflow_file,
                    host="127.0.0.1",
                    port=8188,
                    wait=True,
                    verbose=False,
                    timeout=42,
                )
            except typer.Exit:
                pass
            _ = capsys.readouterr()
        # Verify urlopen was called with timeout=42
        assert mock_open.called
        call = mock_open.call_args
        timeout_arg = call.kwargs.get("timeout")
        if timeout_arg is None and len(call.args) >= 2:
            timeout_arg = call.args[1]
        assert timeout_arg == 42, f"urlopen not called with timeout=42, got {timeout_arg!r}"

    def test_preflight_probe_passes_timeout(self, workflow_file, capsys):
        # Pre-flight probe gets the same --timeout as everything else,
        # otherwise a slow-to-respond ComfyUI would be falsely reported
        # "not running" by the probe's default 5s.
        with patch("comfy_cli.command.run.check_comfy_server_running", return_value=False) as mock_probe:
            try:
                execute(
                    workflow_file,
                    host="127.0.0.1",
                    port=8188,
                    timeout=55,
                )
            except typer.Exit:
                pass
            _ = capsys.readouterr()
        assert mock_probe.called
        call = mock_probe.call_args
        timeout_arg = call.kwargs.get("timeout")
        if timeout_arg is None and len(call.args) >= 3:
            timeout_arg = call.args[2]
        assert timeout_arg == 55, f"check_comfy_server_running not called with timeout=55, got {timeout_arg!r}"

    def test_connect_passes_timeout_to_ws_connect(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ws_instance = MagicMock()
            MockWs.return_value = ws_instance
            ws_instance.recv.side_effect = [
                json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
            ]
            try:
                execute(
                    workflow_file,
                    host="127.0.0.1",
                    port=8188,
                    wait=True,
                    verbose=False,
                    timeout=37,
                )
            except typer.Exit:
                pass
            _ = capsys.readouterr()
        # Verify ws.connect was called with timeout=37
        assert ws_instance.connect.called
        connect_call = ws_instance.connect.call_args
        timeout_arg = connect_call.kwargs.get("timeout")
        if timeout_arg is None and len(connect_call.args) >= 2:
            timeout_arg = connect_call.args[1]
        assert timeout_arg == 37, f"ws.connect not called with timeout=37, got {timeout_arg!r}"


class TestNoWaitQueueErrorRegression:
    """--no-wait + queue HTTPError must not crash on the progress-stop path
    (progress is None in --no-wait mode)."""

    def test_no_wait_with_400_emits_prompt_rejected(self, workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
        ):
            body = json.dumps(
                {
                    "error": {"type": "x", "message": "y"},
                    "node_errors": {"1": {"errors": [{"type": "z", "message": "bad"}], "class_type": "X"}},
                }
            ).encode()
            mock_open.side_effect = _make_http_error(400, body)
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)
        assert _envelope(lines)["error"]["code"] == "prompt_rejected"
        # The big invariant: it didn't crash with AttributeError on `progress.stop()`


def test_on_executed_emits_output_event():
    from comfy_cli.command.run.execution import WorkflowExecution

    ex = WorkflowExecution(
        workflow={"9": {}},
        host="127.0.0.1",
        port=8188,
        verbose=False,
        progress=None,
        local_paths=None,
        timeout=5,
    )
    events = []
    ex.renderer = MagicMock()
    ex.renderer.event.side_effect = lambda typ, **kw: events.append((typ, kw))
    ex.prompt_id = "p1"

    ex.on_executed({"node": "9", "output": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}})

    output_events = [e for e in events if e[0] == "output"]
    assert len(output_events) == 1, events
    assert "a.png" in output_events[0][1]["url"]
    # And outputs are still recorded exactly once for the state file.
    assert sum(1 for u in ex.outputs if "a.png" in u) == 1


def test_on_executed_records_node_keyed_output_entries():
    """Local parity with the cloud history record: the execution keeps a
    node-keyed `output_entries` list alongside the flat `outputs` URLs so
    `run --wait` can group local outputs by node / foreach item."""
    from comfy_cli.command.run.execution import WorkflowExecution

    ex = WorkflowExecution(
        workflow={"9": {}, "12": {}},
        host="127.0.0.1",
        port=8188,
        verbose=False,
        progress=None,
        local_paths=None,
        timeout=5,
    )
    ex.renderer = MagicMock()
    ex.prompt_id = "p1"

    ex.on_executed({"node": "9", "output": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}})
    ex.on_executed({"node": "12", "output": {"videos": [{"filename": "v.mp4", "subfolder": "", "type": "output"}]}})
    # Duplicate frame: outputs and entries both stay deduped.
    ex.on_executed({"node": "9", "output": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}})

    assert [e["node_id"] for e in ex.output_entries] == ["9", "12"]
    assert ex.output_entries[0]["filename"] == "a.png"
    assert ex.output_entries[0]["type"] == "output"
    # Entry URLs are the same values recorded in the flat list (1:1, in order).
    assert [e["url"] for e in ex.output_entries] == ex.outputs


def test_cloud_route_load_failure_emits_envelope(tmp_path, capsys):
    """execute_cloud must emit a workflow_not_found envelope, not crash on e.code."""
    import json

    import pytest
    import typer

    from comfy_cli.command.run import execute_cloud

    with pytest.raises(typer.Exit) as exc:
        execute_cloud(str(tmp_path / "missing.json"), wait=True, timeout=5)
    assert exc.value.exit_code == 1
    out, _ = capsys.readouterr()
    lines = [ln for ln in out.splitlines() if ln.strip()]
    env = json.loads(lines[-1])
    assert env["ok"] is False and env["error"]["code"] == "workflow_not_found"


# --------------------------------------------------------------------------
# Cloud (`--where cloud`) NDJSON contract
#
# The cloud pipeline is a separate ~400-line function from the local one, and
# its event stream had drifted from docs/json-output.md: no `converted`, a
# `prompt_preview` only under `--print-prompt`, and a `queued` emitted BEFORE
# the submit carrying `{workflow, base_url}` instead of the documented
# `{prompt_id, client_id, validation_warnings, nodes}`. These tests pin the
# conformed stream so the two targets can't silently drift apart again.
# --------------------------------------------------------------------------


_DEEPLY_NESTED_402 = '{"error":{"type":"CLOUD_SUBSCRIPTION_REQUIRED","extra":' + "[" * 100_000 + "]" * 100_000 + "}}"


class _FakeTarget:
    base_url = "https://api.comfy.org"
    is_cloud = True
    auth_token = "tok"
    api_key = None
    project_id = None


def _install_cloud_stubs(monkeypatch, *, client_cls, object_info=None, watcher_spawned=True):
    """Patch out everything execute_cloud reaches for besides the renderer."""
    import comfy_cli.comfy_client as cc
    import comfy_cli.cql.engine as cql_engine
    import comfy_cli.jobs_state as jobs_state_mod
    import comfy_cli.target as target_mod
    from comfy_cli.command import run as run_pkg

    monkeypatch.setattr(cc, "Client", client_cls)
    monkeypatch.setattr(target_mod, "resolve_target", lambda **_kw: _FakeTarget())
    # Empty object_info keeps CQL preflight + partner detection fail-open, so
    # these tests exercise the event contract and nothing else.
    monkeypatch.setattr(cql_engine, "_load_from_target", lambda **_kw: object_info or {})
    monkeypatch.setattr(jobs_state_mod, "write", lambda state: "/tmp/state.json")
    monkeypatch.setattr(run_pkg, "_spawn_watcher", lambda *a, **k: watcher_spawned)


def _cloud_capture(capsys, workflow_path, **kwargs):
    """Run execute_cloud() and return (parsed stdout lines, exit_code)."""
    from comfy_cli.command.run import execute_cloud

    exit_code = 0
    try:
        execute_cloud(workflow_path, **kwargs)
    except typer.Exit as e:
        exit_code = e.exit_code or 0
    out, _err = capsys.readouterr()
    return _parse_lines(out), exit_code


class _FakeSubmit:
    def __init__(self, prompt_id="cloud-pid", node_errors=None):
        self.prompt_id = prompt_id
        self.number = 1
        self.node_errors = node_errors or {}


def _fake_client(*, submit=None, submit_exc=None, record=None):
    class FakeClient:
        submitted = []

        def __init__(self, *a, **k):
            pass

        def submit_prompt(self, workflow, client_id, **k):
            FakeClient.submitted.append((workflow, client_id))
            if submit_exc is not None:
                raise submit_exc
            return submit if submit is not None else _FakeSubmit()

        def get_job_status(self, prompt_id):
            return {"status": "running"}

        def wait_for_completion(self, prompt_id, **k):
            return record if record is not None else {"status": {"status_str": "success"}, "outputs": {}}

        def extract_outputs(self, rec):
            return []

    FakeClient.submitted = []
    return FakeClient


class TestCloudStreamContract:
    def test_api_workflow_async_stream_matches_documented_archetype(
        self, monkeypatch, workflow_file, simple_workflow, capsys
    ):
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 0
        assert [ln["type"] for ln in lines] == ["prompt_preview", "queued", "envelope"]
        assert lines[0]["prompt"] == simple_workflow

        queued = lines[1]
        assert queued["schema"] == "event/1"
        assert queued["prompt_id"] == "cloud-pid"
        assert isinstance(queued["client_id"], str) and queued["client_id"]
        assert queued["validation_warnings"] == []
        assert queued["nodes"] == [
            {"node_id": "1", "class_type": "EmptyImage", "title": "Image"},
            {"node_id": "2", "class_type": "SaveImage", "title": "Save"},
        ]
        assert queued["base_url"] == "https://api.comfy.org"

        env = _envelope(lines)
        assert env["ok"] is True and env["where"] == "cloud"
        assert env["data"]["status"] == "queued"
        # Parity with the local async envelope (docs/json-output.md).
        assert env["data"]["watcher_spawned"] is True

    def test_async_envelope_reports_a_watcher_that_did_not_start(self, monkeypatch, workflow_file, capsys):
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(), watcher_spawned=False)
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)
        assert exit_code == 0
        assert _envelope(lines)["data"]["watcher_spawned"] is False

    def test_ui_workflow_emits_converted_before_prompt_preview(self, monkeypatch, tmp_path, capsys):
        from comfy_cli.command import run as run_pkg

        ui = tmp_path / "ui.json"
        ui.write_text(json.dumps({"nodes": [{"id": 1, "type": "SaveImage"}], "links": []}))
        converted = {"1": {"class_type": "SaveImage", "inputs": {}}}
        monkeypatch.setattr(run_pkg, "convert_ui_to_api", lambda *_a, **_k: converted)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())

        lines, exit_code = _cloud_capture(capsys, str(ui), wait=False, timeout=5)

        assert exit_code == 0
        assert [ln["type"] for ln in lines] == ["converted", "prompt_preview", "queued", "envelope"]
        assert lines[0]["node_count"] == 1
        assert lines[1]["prompt"] == converted

    def test_print_prompt_stream_is_preview_only(self, monkeypatch, workflow_file, simple_workflow, capsys):
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, print_prompt=True, timeout=5)

        assert exit_code == 0
        assert [ln["type"] for ln in lines] == ["prompt_preview", "envelope"]
        # Emitted exactly once — the unconditional emission must not double up
        # with the dry-run branch.
        assert lines[0]["prompt"] == simple_workflow
        env = _envelope(lines)
        assert env["ok"] is True and env["data"]["status"] == "preview"

    def test_no_queued_when_the_submit_fails(self, monkeypatch, workflow_file, capsys):
        """`queued` means the server accepted the prompt — so a failed submit
        must not produce one (it did before: the event preceded the POST)."""
        from comfy_cli.comfy_client import HTTPError

        _install_cloud_stubs(
            monkeypatch,
            client_cls=_fake_client(submit_exc=HTTPError(500, "boom", "boom")),
        )
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        assert [ln["type"] for ln in lines] == ["prompt_preview", "envelope"]
        assert _envelope(lines)["error"]["code"] == "cloud_http_error"

    def test_no_queued_when_the_server_rejects_nodes(self, monkeypatch, workflow_file, capsys):
        rejected = _FakeSubmit(node_errors={"1": {"class_type": "X", "errors": [{"message": "bad"}]}})
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit=rejected))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        assert "queued" not in [ln["type"] for ln in lines]
        err = _envelope(lines)["error"]
        assert err["code"] == "prompt_rejected"
        # Documented node_errors shape: an array of self-contained records
        # carrying `node_id`, not the server's id-keyed dict.
        assert err["details"]["node_errors"] == [{"node_id": "1", "class_type": "X", "errors": [{"message": "bad"}]}]

    def test_wait_stream_emits_queued_not_a_bogus_executing_event(self, monkeypatch, workflow_file, capsys):
        """`--wait` used to announce the submit as `executing` — a per-node
        event type — with `{workflow, base_url}` and no `node` field."""
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 0
        assert [ln["type"] for ln in lines] == ["prompt_preview", "queued", "envelope"]
        assert _envelope(lines)["data"]["status"] == "completed"

    def test_queued_node_manifest_matches_the_local_path(self, simple_workflow):
        """Both targets build `queued.nodes` from the same helper, so a
        divergence in the manifest shape can't reappear on one side only."""
        from comfy_cli.command.run import workflow_manifest

        ex = WorkflowExecution(
            workflow=simple_workflow,
            host="127.0.0.1",
            port=8188,
            verbose=False,
            progress=None,
            local_paths=None,
            timeout=5,
        )
        assert ex.workflow_manifest() == workflow_manifest(simple_workflow)

    @pytest.mark.parametrize("wait", [False, True])
    def test_cloud_stream_validates_against_the_published_schemas(self, monkeypatch, workflow_file, capsys, wait):
        """`comfy --json discover` publishes run_event.json / run.json as the
        machine-readable half of this contract. A consumer validating against
        them must not reject a real cloud stream — which is exactly how the
        undocumented pre-submit `queued` and the missing `prompt_preview`
        would have surfaced."""
        import jsonschema

        schemas = os.path.join(os.path.dirname(comfy_cli.__file__), "schemas")
        with open(os.path.join(schemas, "run_event.json")) as f:
            event_schema = json.load(f)
        with open(os.path.join(schemas, "run.json")) as f:
            data_schema = json.load(f)

        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=wait, timeout=5)

        assert exit_code == 0
        for event in _events(lines):
            jsonschema.Draft202012Validator(event_schema).validate(event)
        jsonschema.Draft202012Validator(data_schema).validate(_envelope(lines)["data"])

    def test_local_stream_validates_against_the_published_schemas(self, monkeypatch, workflow_file, capsys):
        """Same gate for the local async stream — `converted` /
        `prompt_preview` were absent from the published event enum too, so a
        strict consumer rejected valid output on BOTH targets."""
        import jsonschema

        schemas = os.path.join(os.path.dirname(comfy_cli.__file__), "schemas")
        with open(os.path.join(schemas, "run_event.json")) as f:
            event_schema = json.load(f)
        with open(os.path.join(schemas, "run.json")) as f:
            data_schema = json.load(f)

        from comfy_cli.command import run as run_pkg

        monkeypatch.setattr(run_pkg, "_fetch_object_info", lambda *a, **k: {})
        monkeypatch.setattr(run_pkg, "_spawn_watcher", lambda *a, **k: True)
        monkeypatch.setattr(run_pkg.jobs_state, "write", lambda state: "/tmp/state.json")

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"prompt_id": "local-pid"}
            ).encode()
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)

        assert exit_code == 0
        # A real submit, so the local `queued` event is in this stream.
        assert [ln["type"] for ln in lines] == ["prompt_preview", "queued", "envelope"]
        for event in _events(lines):
            jsonschema.Draft202012Validator(event_schema).validate(event)
        jsonschema.Draft202012Validator(data_schema).validate(_envelope(lines)["data"])


class TestNodeErrorsRecordShape:
    """`_node_errors_to_list` is the single transform behind both
    `prompt_rejected.details.node_errors` and `queued.validation_warnings`, and
    since this PR it also carries less-trusted cloud payloads."""

    def test_non_dict_records_survive_instead_of_vanishing(self):
        """A server reporting a bare value (`{"1": "missing input"}`) must not
        yield an empty array under a "rejected 1 node(s)" message — that leaves
        the user with a hint pointing at nothing."""
        from comfy_cli.command.run.loader import _node_errors_to_list

        assert _node_errors_to_list({"1": "missing input"}) == [{"node_id": "1", "errors": ["missing input"]}]
        assert _node_errors_to_list({"2": ["a", "b"]}) == [{"node_id": "2", "errors": ["a", "b"]}]
        # The count in the message always matches the array length.
        payload = {"1": "bare", "2": {"errors": [{"message": "structured"}]}}
        assert len(_node_errors_to_list(payload)) == len(payload)

    def test_map_key_wins_over_a_server_supplied_node_id(self):
        """A record carrying its own `node_id` must not shadow the authoritative
        map key — agents correlate this id against the per-node events."""
        from comfy_cli.command.run.loader import _node_errors_to_list

        out = _node_errors_to_list({"7": {"node_id": "999", "errors": [{"message": "x"}]}})
        assert out == [{"node_id": "7", "errors": [{"message": "x"}]}]

    def test_well_formed_records_are_unchanged(self):
        from comfy_cli.command.run.loader import _node_errors_to_list

        assert _node_errors_to_list({"1": {"class_type": "X", "errors": [{"message": "bad"}]}}) == [
            {"node_id": "1", "class_type": "X", "errors": [{"message": "bad"}]}
        ]
        assert _node_errors_to_list({}) == []
        assert _node_errors_to_list(None) == []


class TestEventSchemaDiscriminatesNodesShape:
    """`nodes` serves two events with different item shapes. Typing it as
    `["object", "string"]` would let a `queued` that regressed to bare node-id
    strings validate — precisely the drift these schema tests exist to catch."""

    @staticmethod
    def _validator():
        import jsonschema

        schemas = os.path.join(os.path.dirname(comfy_cli.__file__), "schemas")
        with open(os.path.join(schemas, "run_event.json")) as f:
            return jsonschema.Draft202012Validator(json.load(f))

    def test_queued_requires_object_node_records(self):
        import jsonschema

        good = {
            "schema": "event/1",
            "type": "queued",
            "nodes": [{"node_id": "1", "class_type": "X", "title": "X"}],
        }
        self._validator().validate(good)

        regressed = {"schema": "event/1", "type": "queued", "nodes": ["1", "2"]}
        with pytest.raises(jsonschema.ValidationError):
            self._validator().validate(regressed)

    def test_execution_cached_still_accepts_bare_node_ids(self):
        """Legacy shape: comfy-cli 1.16.0's `comfy jobs watch` emitted one
        `execution_cached` carrying a plain array of node ids. Nothing emits it
        any more — watch now fans out one event per node, matching `comfy run` —
        but a stream captured from 1.16.0 must keep validating."""
        self._validator().validate({"schema": "event/1", "type": "execution_cached", "nodes": ["1", "2"]})

    def test_execution_cached_per_node_shape_validates(self):
        """The shape BOTH streams emit today — one event, one `node`."""
        self._validator().validate(
            {
                "schema": "event/1",
                "type": "execution_cached",
                "node": "1",
                "title": "Latent",
                "class_type": "EmptyLatentImage",
                "prompt_id": "p",
            }
        )
        # `comfy jobs watch` has no workflow map, so it omits title/class_type.
        self._validator().validate({"schema": "event/1", "type": "execution_cached", "node": "1", "prompt_id": "p"})


class TestMalformedRejectionPayloadStillYieldsAnEnvelope:
    """Every field of the cloud's `node_errors` is server-supplied and only
    documented by convention. A shape the CLI did not expect must still produce
    exactly one terminal envelope — a traceback would emit none at all."""

    def test_bare_string_record_keeps_the_diagnostic(self, monkeypatch, workflow_file, capsys):
        rejected = _FakeSubmit(node_errors={"1": "missing input"})
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit=rejected))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        err = _envelope(lines)["error"]
        assert err["code"] == "prompt_rejected"
        # Not an empty array under a "rejected 1 node(s)" message.
        assert err["details"]["node_errors"] == [{"node_id": "1", "errors": ["missing input"]}]
        assert "missing input" in err["hint"]

    def test_non_dict_error_items_do_not_crash_the_hint_builder(self, monkeypatch, workflow_file, capsys):
        rejected = _FakeSubmit(node_errors={"1": {"class_type": "X", "errors": ["bad"]}})
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit=rejected))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "prompt_rejected"
        assert "node 1 (X): bad" in _envelope(lines)["error"]["hint"]


# --------------------------------------------------------------------------
# `queued` is emitted only after the job's durable state exists
#
# The event used to precede `jobs_state.write` on every path. That made
# state-file-backed follow-ups (`jobs ls`, `jobs wait`, compose's item_map)
# raceable against a just-queued job, and — worse — let a `BrokenPipeError` at
# the emit (`comfy run … --json-stream | head -n1`) abort setup before the
# record was ever written, while `__main__`'s broken-pipe handling still exited
# 0: a billable cloud job with no journal entry, no state file and no watcher.
# These tests pin the ordering and the propagation on all four paths.
# --------------------------------------------------------------------------


class _TapStream:
    """Stand-in for the renderer's machine stream.

    `on_line` sees every NDJSON line before it is written and may raise to
    simulate a closed stdout. Writes delegate to ``sys.stdout`` at call time so
    `capsys` still captures the stream.
    """

    def __init__(self, on_line):
        self.on_line = on_line

    def write(self, s: str) -> int:
        self.on_line(s)
        return sys.stdout.write(s)

    def flush(self) -> None:
        sys.stdout.flush()


def _tap_queued(renderer, callback):
    """Invoke `callback` just before each `queued` line reaches the stream."""

    def on_line(s: str) -> None:
        try:
            payload = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return
        if isinstance(payload, dict) and payload.get("type") == "queued":
            callback()

    renderer.machine_stream = _TapStream(on_line)


def _raise_broken_pipe() -> None:
    """What writing an NDJSON line to a closed stdout (`… | head -n1`) does."""
    raise BrokenPipeError(32, "Broken pipe")


def _recording_write(writes: list):
    """A ``jobs_state.write`` stand-in that records each persisted prompt_id."""

    def fake_write(state):
        writes.append(state.prompt_id)
        return "/tmp/s.json"

    return fake_write


def _recording_spawn(spawned: list):
    """A ``_spawn_watcher`` stand-in that records each spawn attempt."""

    def fake_spawn(prompt_id, **_kw):
        spawned.append(prompt_id)
        return True

    return fake_spawn


def _log_state_writes(monkeypatch, log):
    """Record every ``jobs_state.write`` (which ``_write_state`` delegates to)
    in `log`, keeping the real return contract (a path)."""
    from comfy_cli import jobs_state as jobs_state_mod

    def fake_write(state):
        log.append(("state_write",))
        return "/tmp/state.json"

    monkeypatch.setattr(jobs_state_mod, "write", fake_write)


def _local_ws_that_finishes(MockWs):
    ws_instance = MagicMock()
    MockWs.return_value = ws_instance
    ws_instance.recv.side_effect = [
        json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": None}}),
    ]
    return ws_instance


class TestQueuedFollowsStatePersistence:
    """Ordering spies: `state_write` must precede `queued_emit` on all four
    target × wait-mode combinations."""

    def test_local_async(self, monkeypatch, workflow_file, capsys, ndjson_renderer):
        log: list[tuple] = []
        _log_state_writes(monkeypatch, log)
        _tap_queued(ndjson_renderer, lambda: log.append(("queued_emit",)))
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            _lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)
        assert exit_code == 0
        assert ("queued_emit",) in log
        assert log.index(("state_write",)) < log.index(("queued_emit",))

    def test_local_wait(self, monkeypatch, workflow_file, capsys, ndjson_renderer):
        log: list[tuple] = []
        _log_state_writes(monkeypatch, log)
        _tap_queued(ndjson_renderer, lambda: log.append(("queued_emit",)))
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            _local_ws_that_finishes(MockWs)
            _lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=True)
        assert exit_code == 0
        assert ("queued_emit",) in log
        assert log.index(("state_write",)) < log.index(("queued_emit",))

    @pytest.mark.parametrize("wait", [False, True])
    def test_cloud(self, monkeypatch, workflow_file, capsys, ndjson_renderer, wait):
        log: list[tuple] = []
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())
        # After the stubs, so this write spy wins over their no-op one.
        _log_state_writes(monkeypatch, log)
        _tap_queued(ndjson_renderer, lambda: log.append(("queued_emit",)))
        _lines, exit_code = _cloud_capture(capsys, workflow_file, wait=wait, timeout=5)
        assert exit_code == 0
        assert ("queued_emit",) in log
        assert log.index(("state_write",)) < log.index(("queued_emit",))


class TestStateWriteFailureIsNotADisconnect:
    """A local filesystem failure writing the job-state file must never be
    reported to the caller as a lost server connection.

    The state file lives under `constants.DEFAULT_CONFIG`, which resolves from
    `expanduser("~")`. When that root is unwritable — a launcher that does not
    pass through the environment variable the platform expands `~` from, a
    sandboxed or read-only home, a full disk — `jobs_state.write` raises an
    `OSError` (ENOENT/EACCES). The async submit branch called it raw inside the
    try whose handler is `except (WebSocketException, ConnectionError,
    OSError)`, so a purely local write error came back to the caller as
    `ws_disconnected` with a "re-run the command" hint. The server had accepted
    the prompt every time, so a caller that obeys the hint queues a second GPU
    job for one request — and an automated caller obeys it every time.

    The fix routes both async call sites through the file's existing
    best-effort `_write_state` wrapper, so a submit the server accepted still
    reports `queued`, just with `state_file: null`.
    """

    # Where the `OSError` surfaces, outermost call last. Patching each in turn
    # pins the behaviour on the *handler*, not on one mock shape.
    #
    # Each value builds a FRESH exception per raise. A shared instance would
    # pin its `__traceback__` — and so every frame it passed through — on a
    # class attribute for the rest of the session; this suite has already been
    # OOM-killed once by retained frames (see `_mock_exec` in `test_run.py`).
    FAILURE_POINTS = {
        # `state_dir()`'s mkdir under an unwritable config root — the shape
        # this was reported as in the field.
        "state_dir": lambda: FileNotFoundError(2, "No such file or directory"),
        # The atomic write itself, where the directory lookup happened to work
        # but the file did not (sandboxed/read-only root).
        "atomic_write_text": lambda: PermissionError(13, "Permission denied"),
        # `jobs_state.write` whole, which is what the call site actually sees.
        "write": lambda: OSError(5, "Input/output error"),
    }

    @staticmethod
    def _break_state_writes(monkeypatch, failure_point):
        from comfy_cli import jobs_state as jobs_state_mod

        make_exc = TestStateWriteFailureIsNotADisconnect.FAILURE_POINTS[failure_point]

        def _boom(*_a, **_k):
            raise make_exc()

        monkeypatch.setattr(jobs_state_mod, failure_point, _boom)

    @staticmethod
    def _assert_queued_without_disconnect(lines, exit_code, prompt_id):
        assert exit_code == 0, "a local state-file failure must not fail an accepted submit"
        env = _envelope(lines)
        assert env["ok"] is True
        data = env["data"]
        assert data["status"] == "queued"
        assert data["prompt_id"] == prompt_id
        # The visible consequences of the swallowed failure: no durable record
        # to point the caller at, and no watcher claimed to be keeping one
        # fresh. `watcher_spawned: true` here would tell a consumer something
        # is updating a file that does not exist.
        assert data["state_file"] is None
        assert data["watcher_spawned"] is False
        # (a) nothing told the caller the server went away, and (b) nothing
        # told it to re-run — that hint is what multiplied the GPU jobs.
        blob = json.dumps(lines)
        assert "ws_disconnected" not in blob
        assert "re-run the command" not in blob
        # (c) the caller still gets the whole documented async stream.
        assert [ln["type"] for ln in lines] == ["prompt_preview", "queued", "envelope"]

    @pytest.mark.parametrize("failure_point", sorted(FAILURE_POINTS))
    def test_local_async(self, failure_point, monkeypatch, workflow_file, capsys):
        self._break_state_writes(monkeypatch, failure_point)
        spawned = []
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch(
                "comfy_cli.command.run._spawn_watcher",
                side_effect=lambda pid, **_k: spawned.append(pid) or True,
            ),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"prompt_id": "statefail-local"}
            ).encode()
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=False)
        self._assert_queued_without_disconnect(lines, exit_code, "statefail-local")
        # Not merely reported as unspawned — never launched. `_watch-job` opens
        # with `jobs_state.read`, so it would exit immediately or die on the
        # same error, and on cloud it inherits credentials while doing so.
        assert spawned == [], "no record to update, so no watcher should have been launched"

    @pytest.mark.parametrize("failure_point", sorted(FAILURE_POINTS))
    def test_local_wait_still_completes(self, failure_point, monkeypatch, workflow_file, capsys):
        """`--wait` writes twice — at submit and at completion — and both already
        went through `_write_state`. Pinned here because the documented envelope
        differs from the async one: this path runs to completion in the
        foreground, so it ends `completed` with its outputs, not `queued`."""
        self._break_state_writes(monkeypatch, failure_point)
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            # "p" is what `_local_ws_that_finishes` stamps on its `executing`
            # frame; any other id leaves the recv loop waiting forever.
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            _local_ws_that_finishes(MockWs)
            lines, exit_code = _run_execute_capture(workflow_file, capsys, wait=True)

        assert exit_code == 0
        data = _envelope(lines)["data"]
        # NOT `queued`: this path ran to completion in the foreground, so the
        # lost record costs the caller the record and nothing else.
        assert data["status"] == "completed"
        assert data["state_file"] is None
        assert data["prompt_id"] == "p"
        blob = json.dumps(lines)
        assert "ws_disconnected" not in blob
        assert "re-run the command" not in blob

    @pytest.mark.parametrize(
        ("evil", "expect"),
        [("x[/]y", "[/]"), ("x[bold red]y[/bold red]", "[bold red]")],
        ids=["stray_closing_tag", "well_formed_tag"],
    )
    def test_a_markup_bearing_prompt_id_does_not_abort_the_pretty_panel(
        self, evil, expect, monkeypatch, workflow_file, capsys
    ):
        """`prompt_id` reaches the pretty queued panel TWICE: on its own line,
        and inside `watch_command`, which both callers build as
        `comfy jobs watch <prompt_id>`.

        Reachable from this PR's change: an id carrying markup also fails
        `_SAFE_PROMPT_ID`, so it used to stop at the submit-time write.

        Two payloads, because they fail differently. A stray CLOSING tag raises
        `MarkupError` — a crash after the server accepted the job. A WELL-FORMED
        tag raises nothing at all and simply lets the server restyle the user's
        terminal, which is the quieter half of the same hole.
        """
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        set_renderer(Renderer(mode=OutputMode.PRETTY, command="run"))
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
            patch("comfy_cli.command.run._tail_state_file"),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": evil}).encode()
            execute(workflow_file, host="127.0.0.1", port=8188, wait=False, verbose=False, timeout=30)
        combined = "".join(capsys.readouterr())

        assert "comfy jobs watch" in combined, "the panel must still render"
        # Escaped means SHOWN LITERALLY, so PRESENCE is the proof: an
        # interpreted tag would have been consumed and absent from the text.
        # Twice, because both sinks carry the id.
        assert combined.count(expect) >= 2, f"{expect!r} should appear inert on both lines, got:\n{combined}"

    @pytest.mark.parametrize("failure_point", sorted(FAILURE_POINTS))
    def test_cloud_async(self, failure_point, monkeypatch, workflow_file, capsys):
        """Same shared helper, the other call site. `execute_cloud`'s non-wait
        branch has no broad handler at all, so there the raw write turned an
        already-accepted — and billable — cloud job into an uncaught
        traceback."""
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.command import run as run_pkg

        real_write = jobs_state_mod.write
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit=_FakeSubmit(prompt_id="statefail-cloud")))
        # The stubs no-op `jobs_state.write`; restore the real one so the
        # failure injected below is actually reached.
        monkeypatch.setattr(jobs_state_mod, "write", real_write)
        self._break_state_writes(monkeypatch, failure_point)
        spawned = []
        monkeypatch.setattr(run_pkg, "_spawn_watcher", lambda pid, **_k: spawned.append(pid) or True)
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)
        self._assert_queued_without_disconnect(lines, exit_code, "statefail-cloud")
        assert spawned == [], "a cloud watcher inherits credentials; do not launch one with no record"


class TestBrokenPipeAtTheQueuedEmit:
    """A closed stdout at the `queued` line is the consumer leaving. It must
    propagate as itself — `__main__` turns that into the documented silent exit
    0 — and only ever after the durable record (and the watcher) exist."""

    def test_local_async_persists_before_it_raises(self, monkeypatch, workflow_file, capsys, ndjson_renderer):
        writes: list[str] = []
        spawned: list[str] = []
        from comfy_cli import jobs_state as jobs_state_mod

        monkeypatch.setattr(jobs_state_mod, "write", _recording_write(writes))
        _tap_queued(ndjson_renderer, _raise_broken_pipe)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run._spawn_watcher", side_effect=_recording_spawn(spawned)),
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            with pytest.raises(BrokenPipeError):
                execute(workflow_file, host="127.0.0.1", port=8188, wait=False, verbose=False, timeout=30)
        capsys.readouterr()
        assert writes == ["p"]
        assert spawned == ["p"]

    def test_cloud_async_persists_before_it_raises(self, monkeypatch, workflow_file, capsys, ndjson_renderer):
        from comfy_cli.command.run import execute_cloud

        writes: list[str] = []
        spawned: list[str] = []
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client())
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.command import run as run_pkg

        monkeypatch.setattr(jobs_state_mod, "write", _recording_write(writes))
        monkeypatch.setattr(run_pkg, "_spawn_watcher", _recording_spawn(spawned))
        _tap_queued(ndjson_renderer, _raise_broken_pipe)

        with pytest.raises(BrokenPipeError):
            execute_cloud(workflow_file, wait=False, timeout=5)
        capsys.readouterr()
        assert writes == ["cloud-pid"]
        assert spawned == ["cloud-pid"]

    def test_local_wait_leaves_the_running_record_intact(self, monkeypatch, workflow_file, capsys, ndjson_renderer):
        """The relocated emit sits inside the `except (WebSocketException,
        ConnectionError, OSError)` block's try. Without the handler's
        BrokenPipeError guard a closed stdout would be misreported as
        `ws_disconnected` *and* rewrite this healthy record to error/server_died."""
        from comfy_cli import jobs_state as jobs_state_mod

        _tap_queued(ndjson_renderer, _raise_broken_pipe)
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open,
            patch("comfy_cli.command.run.WebSocket") as MockWs,
        ):
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            _local_ws_that_finishes(MockWs)
            with pytest.raises(BrokenPipeError):
                execute(workflow_file, host="127.0.0.1", port=8188, wait=True, verbose=False, timeout=30)
        capsys.readouterr()
        record = jobs_state_mod.read("p")
        assert record is not None, "the submit-time state file must exist"
        assert record.status == "running"
        assert record.error is None


class TestQueueStashesWarningsWithoutEmitting:
    """`WorkflowExecution.queue()` no longer emits — it stashes the warnings so
    the caller can emit the identical event after persisting state."""

    def test_queue_emits_nothing_and_stashes_the_warnings(self, simple_workflow, capsys):
        ex = _make_workflow_execution(simple_workflow)
        body = json.dumps(
            {
                "prompt_id": "p",
                "node_errors": {"3": {"errors": [{"type": "x", "message": "skipped"}], "class_type": "X"}},
            }
        ).encode()
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = body
            ex.queue()
        out, _err = capsys.readouterr()
        assert "queued" not in out, f"queue() must not emit the event itself: {out!r}"
        assert ex.prompt_id == "p"
        assert ex.validation_warnings[0]["node_id"] == "3"

    def test_no_node_errors_leaves_the_warnings_empty(self, simple_workflow, capsys):
        ex = _make_workflow_execution(simple_workflow)
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "p"}).encode()
            ex.queue()
        capsys.readouterr()
        assert ex.validation_warnings == []


class TestErrorEnvelopeCarriesRoutedTarget:
    """Run-path *error* envelopes carry `where` (the routed target),
    matching the failure examples in docs/json-output.md.

    These go through the real CLI (`comfy run --json --where …`) rather than
    calling `execute()` directly, because the assignment under test —
    `renderer.where = decision.target.value` — lives in the `run` command
    right after the routing decision resolves.
    """

    # Deliberately does NOT describe the fixture workflow's node classes, so
    # the CQL preflight reports them as unknown and fails the run.
    MISMATCHED_OBJECT_INFO = {
        "SomeOtherNode": {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output_node": False,
            "display_name": "Some Other Node",
        },
    }

    @staticmethod
    def _invoke(argv):
        from typer.testing import CliRunner

        from comfy_cli import cmdline

        result = CliRunner().invoke(cmdline.app, argv)
        return _envelope(_parse_lines(result.stdout)), result

    def test_local_preflight_failure_envelope_says_local(self, workflow_file, monkeypatch):
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.MISMATCHED_OBJECT_INFO),
        ):
            env, result = self._invoke(["run", "--json", "--where", "local", "--workflow", workflow_file])
        assert result.exit_code == 1
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_unknown_nodes"
        assert env["where"] == "local"

    def test_cloud_preflight_failure_envelope_says_cloud(self, workflow_file, monkeypatch):
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        with (
            patch("comfy_cli.where.cloud_preflight", return_value=None),
            patch("comfy_cli.cql.engine._load_from_target", return_value=self.MISMATCHED_OBJECT_INFO),
        ):
            env, result = self._invoke(["run", "--json", "--where", "cloud", "--workflow", workflow_file])
        assert result.exit_code == 1
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_unknown_nodes"
        assert env["where"] == "cloud"

    def test_local_error_without_explicit_where_falls_back_to_decision(self, workflow_file, monkeypatch):
        """`server_not_running` passes no explicit `where` — it inherits the
        routed target purely through `renderer.where`."""
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        with patch("comfy_cli.command.run.check_comfy_server_running", return_value=False):
            env, result = self._invoke(["run", "--json", "--where", "local", "--workflow", workflow_file])
        assert result.exit_code == 1
        assert env["error"]["code"] == "server_not_running"
        assert env["where"] == "local"

    def test_cloud_error_without_explicit_where_falls_back_to_decision(self, workflow_file, monkeypatch):
        """The cloud sign-in preflight passes no explicit `where` either."""
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        from comfy_cli import where as where_module

        err = where_module.CloudError(
            code="cloud_not_configured",
            message="not signed in",
            hint="run: comfy cloud login",
            details={},
        )
        with patch("comfy_cli.where.cloud_preflight", return_value=err):
            env, result = self._invoke(["run", "--json", "--where", "cloud", "--workflow", workflow_file])
        assert result.exit_code == 1
        assert env["error"]["code"] == "cloud_not_configured"
        assert env["where"] == "cloud"

    def test_where_invalid_before_the_decision_stays_null(self, workflow_file, monkeypatch):
        """Errors raised BEFORE routing resolves keep `where: null` — the
        envelope schema keeps the field nullable for exactly this case."""
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        env, result = self._invoke(["run", "--json", "--where", "nowhere", "--workflow", workflow_file])
        assert result.exit_code == 1
        assert env["error"]["code"] == "where_invalid"
        assert env["where"] is None

    def test_routed_target_does_not_leak_to_a_later_invocation(self, workflow_file, monkeypatch):
        """`Renderer` is a process-wide singleton, so `run` must scope its
        stamped target to one invocation. Without that, a second in-process run
        that fails *before* routing would inherit the first run's target and
        mislabel its envelope."""
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        from comfy_cli import where as where_module

        err = where_module.CloudError(
            code="cloud_not_configured",
            message="not signed in",
            hint="run: comfy cloud login",
            details={},
        )
        with patch("comfy_cli.where.cloud_preflight", return_value=err):
            first, _ = self._invoke(["run", "--json", "--where", "cloud", "--workflow", workflow_file])
        assert first["where"] == "cloud"

        # ...and the stamp is gone once the invocation is over, so anything
        # emitting later in this process (atexit/tracking) isn't mislabelled.
        from comfy_cli.output.renderer import get_renderer

        assert get_renderer().where is None

        second, result = self._invoke(["run", "--json", "--where", "nowhere", "--workflow", workflow_file])
        assert result.exit_code == 1
        assert second["error"]["code"] == "where_invalid"
        assert second["where"] is None


class TestCloudRateLimited:
    """A 429 from Comfy Cloud is throttling, not a rejected workflow.

    The submit path used to report it as `cloud_http_error` with the hint
    "check the workflow is valid and the cloud server has the required nodes",
    sending the agent off to rewrite a valid workflow.
    """

    def test_submit_429_is_cloud_rate_limited(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        exc = HTTPError(429, "Too Many Requests", '{"error":{"message":"slow down"}}', retry_after=12.0)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_rate_limited"
        assert err["details"]["status"] == 429
        assert err["details"]["retry_after"] == 12
        assert "slow down" in err["details"]["body"]
        assert "workflow is valid" not in err["hint"]
        assert "retry" in err["hint"].lower()

    def test_submit_429_hint_checks_for_the_job_before_resubmitting(self, monkeypatch, workflow_file, capsys):
        """A 429 does not prove the submit had no effect. The hint must not say
        "not rejected" / "retry unchanged"; it sends the caller to the job list
        first, so a submit that did go through is not repeated."""
        from comfy_cli.comfy_client import HTTPError

        exc = HTTPError(429, "Too Many Requests", "", retry_after=12.0)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        hint = _envelope(lines)["error"]["hint"]
        assert "comfy jobs ls --where cloud" in hint
        assert "not rejected" not in hint
        assert "unchanged" not in hint
        assert "12s" in hint

    def test_submit_429_without_retry_after_omits_it(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=HTTPError(429, "Too Many Requests")))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_rate_limited"
        assert "retry_after" not in err["details"]

    def test_submit_429_plan_refusal_is_cloud_payment_required(self, monkeypatch, workflow_file, capsys):
        """The cloud answers a submit the account's plan does not allow with a
        429 and a typed body. That is a refusal, not throttling: the envelope
        says so and carries the server's message, and does not send the caller
        to wait, retry, or look for a job that was never queued."""
        from comfy_cli.comfy_client import HTTPError

        body = '{"error":{"message":"You\'ve used all your free generations. Upgrade to keep creating.","type":"FREE_TIER_EXHAUSTED"}}'
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=HTTPError(429, "Too Many Requests", body)))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_payment_required"
        assert "used all your free generations" in err["message"]
        assert err["details"]["reason"] == "FREE_TIER_EXHAUSTED"
        assert "comfy jobs ls" not in err["hint"]
        assert "retry" in err["hint"].lower()

    def test_submit_402_is_cloud_payment_required(self, monkeypatch, workflow_file, capsys):
        """The cloud's plan refusal on submit is a 402 with a typed body."""
        from comfy_cli.comfy_client import HTTPError

        body = '{"error":{"message":"A cloud subscription is required to queue workflows.","type":"CLOUD_SUBSCRIPTION_REQUIRED"}}'
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=HTTPError(402, "Payment Required", body)))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_payment_required"
        assert "subscription is required" in err["message"]
        assert err["details"]["reason"] == "CLOUD_SUBSCRIPTION_REQUIRED"
        assert err["details"]["status"] == 402
        assert "comfy jobs ls" not in err["hint"]

    def test_submit_403_scope_detected_past_the_rendered_body_cap(self, monkeypatch, workflow_file, capsys):
        """Detection reads the full body; only ``details.body`` is capped."""
        import json as _json

        from comfy_cli.comfy_client import HTTPError

        body = _json.dumps({"padding": "x" * 3000, "error": "insufficient_scope: comfy-cloud:agent:write"})
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=HTTPError(403, "Forbidden", body)))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_unauthorized"
        assert err["details"]["required_scope"] == "comfy-cloud:agent:write"
        assert len(err["details"]["body"]) == 2000

    def test_submit_401_is_cloud_unauthorized_not_a_workflow_problem(self, monkeypatch, workflow_file, capsys):
        """A rejected API key is a credential problem. It used to get the
        workflow hint, so an agent edited a valid workflow instead of the key."""
        from comfy_cli.comfy_client import HTTPError

        exc = HTTPError(401, "Unauthorized", '{"error":"invalid api key"}')
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        assert exit_code == 1
        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_unauthorized"
        assert "credential" in err["message"]
        assert "workflow" not in err["message"]
        assert "comfy cloud set-key --key <KEY>" in err["hint"]
        assert "workflow is valid" not in err["hint"]
        assert "COMFY_CLOUD_API_KEY" in err["hint"]
        # An env credential outranks a stored sign-in, so login alone cannot fix it.
        assert "COMFY_CLOUD_AUTH_TOKEN" in err["hint"]
        assert "replace or unset" in err["hint"]
        assert "comfy cloud login" in err["hint"]
        assert err["details"]["status"] == 401
        assert "invalid api key" in err["details"]["body"]

    def test_submit_400_keeps_cloud_http_error(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        exc = HTTPError(400, "nope", "body", retry_after=5.0)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_http_error"
        assert err["hint"] == "check the workflow is valid and the cloud server has the required nodes"
        assert err["details"] == {"status": 400, "body": "body"}

    @pytest.mark.parametrize("status", [500, 502, 503])
    def test_submit_5xx_is_cloud_not_the_workflow(self, monkeypatch, workflow_file, capsys, status):
        """A 5xx is Cloud being unavailable; the old hint sent an agent to edit
        a valid workflow. The job may still exist, so check before re-running."""
        from comfy_cli.comfy_client import HTTPError

        exc = HTTPError(status, "Service Unavailable", "body", retry_after=5.0)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_http_error"
        assert "workflow is valid" not in err["hint"]
        assert "comfy jobs ls --where cloud" in err["hint"]
        assert "could not take the submit" in err["message"]
        assert err["details"] == {"status": status, "body": "body"}

    def test_submit_queue_limit_says_nothing_was_queued_with_clouds_reason(self, monkeypatch, workflow_file, capsys):
        """Cloud returns QUEUE_LIMIT before creating the job, so the hint can say
        nothing was queued, and the message carries Cloud's own reason."""
        from comfy_cli.comfy_client import HTTPError

        body = (
            '{"error":{"message":"Maximum queued jobs limit reached (10 jobs in this workspace)",'
            '"details":"Please wait for some jobs to complete","type":"QUEUE_LIMIT"}}'
        )
        exc = HTTPError(429, "Too Many Requests", body)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_rate_limited"
        assert "Maximum queued jobs limit reached" in err["message"]
        assert "Nothing was queued" in err["hint"]
        assert "not queued twice" not in err["hint"]
        assert err["details"]["reason"] == "QUEUE_LIMIT"

    def test_submit_429_other_reason_keeps_the_check_first_hint(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        body = '{"error":{"message":"Billing is temporarily unavailable","type":"BILLING_UNAVAILABLE"}}'
        exc = HTTPError(429, "Too Many Requests", body, retry_after=5.0)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert "Billing is temporarily unavailable" in err["message"]
        assert "Nothing was queued" not in err["hint"]
        assert "comfy jobs ls --where cloud" in err["hint"]

    def test_submit_429_far_future_retry_after_is_not_printed_as_seconds(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        exc = HTTPError(429, "Too Many Requests", "", retry_after=340818619.0)
        _install_cloud_stubs(monkeypatch, client_cls=_fake_client(submit_exc=exc))
        lines, _ = _cloud_capture(capsys, workflow_file, wait=False, timeout=5)

        err = _envelope(lines)["error"]
        assert "340818619s" not in err["hint"]
        assert "retry later" in err["hint"]
        assert err["details"]["retry_after"] == 340818619

    def test_poll_429_is_cloud_rate_limited(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Throttled(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(429, "Too Many Requests", retry_after=3.0)

        _install_cloud_stubs(monkeypatch, client_cls=Throttled)
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_rate_limited"
        assert err["details"]["prompt_id"] == "cloud-pid"
        assert err["details"]["retry_after"] == 3

    def test_poll_500_keeps_cloud_http_error(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Broken(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(500, "Internal Server Error")

        _install_cloud_stubs(monkeypatch, client_cls=Broken)
        lines, _ = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_http_error"
        assert err["details"] == {"status": 500, "prompt_id": "cloud-pid"}


class TestPollRateLimitedPointsAtTheSubmittedJob:
    """A 429 while polling happens AFTER the prompt was accepted. "Retry it
    unchanged" would re-run `comfy run`, submitting a second cloud job and
    spending again — the hint must send the caller to the existing job."""

    def test_poll_429_hint_watches_the_job_instead_of_resubmitting(self, monkeypatch, workflow_file, capsys):
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Throttled(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(429, "Too Many Requests", retry_after=3.0)

        _install_cloud_stubs(monkeypatch, client_cls=Throttled)
        lines, _ = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        err = _envelope(lines)["error"]
        assert err["code"] == "cloud_rate_limited"
        assert "comfy jobs watch cloud-pid --where cloud" in err["hint"]
        assert "retry it unchanged" not in err["hint"]
        assert "3s" in err["hint"]

    def test_documented_poll_guidance_targets_the_cloud(self):
        """Without `--where cloud`, `comfy jobs watch` follows the default
        (often local) target and cannot see the submitted cloud job."""
        from pathlib import Path

        doc = (Path(__file__).resolve().parents[3] / "docs" / "json-output.md").read_text()
        row = next(line for line in doc.splitlines() if line.startswith("| `cloud_rate_limited`"))
        assert "comfy jobs watch <prompt_id> --where cloud" in row


class TestPollRateLimitedIsNotTerminal:
    """A 429 while `--wait` polls says nothing about the job, which was already
    accepted and may still be running. The record must stay non-terminal (so a
    later `comfy jobs watch` / status poll can finish it and clear the error),
    and the recorded error keeps the prompt id and Retry-After."""

    def test_poll_429_leaves_the_record_non_terminal(self, monkeypatch, workflow_file, capsys):
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Throttled(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(429, "Too Many Requests", retry_after=3.0)

        _install_cloud_stubs(monkeypatch, client_cls=Throttled)
        writes: list[tuple] = []

        def fake_write(state):
            writes.append((state.status, dict(state.error) if state.error else None))
            return "/tmp/state.json"

        monkeypatch.setattr(jobs_state_mod, "write", fake_write)
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "cloud_rate_limited"
        status, error = writes[-1]
        assert status not in jobs_state_mod.TERMINAL_STATUSES
        assert error["code"] == "cloud_rate_limited"
        assert error["details"]["prompt_id"] == "cloud-pid"
        assert error["details"]["retry_after"] == 3
        assert error["details"]["status"] == 429

    def test_poll_project_refusal_leaves_the_record_non_terminal(self, monkeypatch, workflow_file, capsys):
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import CloudProjectRefused

        base = _fake_client()

        class Refused(base):
            def wait_for_completion(self, prompt_id, **k):
                raise CloudProjectRefused(
                    404, "Not Found", project_id="p-x", reason="not_found", server_message="Not found"
                )

        _install_cloud_stubs(monkeypatch, client_cls=Refused)
        monkeypatch.setattr(_FakeTarget, "project_id", "p-x")
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "cloud_project_refused"
        status, error = writes[-1]
        assert status not in jobs_state_mod.TERMINAL_STATUSES
        assert error["code"] == "cloud_project_refused"
        assert error["details"]["cloud_project"] == "p-x"
        assert error["details"]["prompt_id"] == "cloud-pid"

    def test_poll_500_still_records_a_terminal_error(self, monkeypatch, workflow_file, capsys):
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Broken(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(500, "Internal Server Error")

        _install_cloud_stubs(monkeypatch, client_cls=Broken)
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        status, error = writes[-1]
        assert status == "error"
        assert error["code"] == "cloud_http_error"

    @pytest.mark.parametrize("project_id", [None, "project one"])
    def test_poll_401_records_cloud_unauthorized(self, monkeypatch, workflow_file, capsys, project_id):
        """The saved error matches the emitted one, so `jobs ls --local-only` shows it."""
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Rejected(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(401, "Unauthorized", '{"error":"invalid api key"}')

        _install_cloud_stubs(monkeypatch, client_cls=Rejected)
        monkeypatch.setattr(_FakeTarget, "project_id", project_id)
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        rendered = _envelope(lines)["error"]
        status, error = writes[-1]
        assert status not in jobs_state_mod.TERMINAL_STATUSES
        assert error["code"] == rendered["code"] == "cloud_unauthorized"
        assert error["details"] == rendered["details"] == {"status": 401, "prompt_id": "cloud-pid"}
        assert error["hint"] == rendered["hint"]
        assert "COMFY_CLOUD_API_KEY" in error["hint"]
        project_arg = " --cloud-project 'project one'" if project_id else ""
        assert f"`comfy jobs watch cloud-pid --where cloud{project_arg}`" in error["hint"]
        assert "do not re-run" in error["hint"]

    def test_poll_403_insufficient_scope_records_the_relogin_reason(self, monkeypatch, workflow_file, capsys):
        """The job record keeps the same re-login verdict the envelope renders."""
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Denied(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(
                    403,
                    "Forbidden",
                    "denied",
                    www_authenticate=(
                        'Basic realm="x"',
                        'Bearer error="insufficient_scope", scope="comfy-cloud:jobs:read"',
                    ),
                )

        _install_cloud_stubs(monkeypatch, client_cls=Denied)
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        rendered = _envelope(lines)["error"]
        status, error = writes[-1]
        assert status == "error"
        assert error["code"] == rendered["code"] == "cloud_unauthorized"
        assert error["details"]["reason"] == "insufficient_scope"
        assert error["details"]["required_scope"] == "comfy-cloud:jobs:read"
        assert error["details"]["prompt_id"] == "cloud-pid"

    @pytest.mark.parametrize(
        ("body", "code"),
        [
            (
                '{"error":{"message":"API key auth unavailable","type":"FREE_TIER_NOT_ALLOWED"}}',
                "cloud_api_key_not_allowed",
            ),
            ('{"error":{"message":"nope","type":"SOMETHING_ELSE"}}', "cloud_http_error"),
        ],
    )
    def test_poll_403_free_tier_record_matches_the_rendered_code(self, monkeypatch, workflow_file, capsys, body, code):
        """A typed FREE_TIER_NOT_ALLOWED 403 is persisted as rendered; any other 403 stays generic in both."""
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Refused(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(403, "Forbidden", body)

        _install_cloud_stubs(monkeypatch, client_cls=Refused)
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        rendered = _envelope(lines)["error"]
        status, error = writes[-1]
        assert status == "error"
        assert error["code"] == rendered["code"] == code

    def test_poll_402_names_the_submitted_job_instead_of_promising_nothing_was_queued(
        self, monkeypatch, workflow_file, capsys
    ):
        """A plan refusal while polling must not say "nothing was queued": the submit already returned a job id."""
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Refused(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(
                    402,
                    "Payment Required",
                    '{"error":{"message":"Subscription required","type":"CLOUD_SUBSCRIPTION_REQUIRED"}}',
                )

        _install_cloud_stubs(monkeypatch, client_cls=Refused)
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        rendered = _envelope(lines)["error"]
        assert rendered["code"] == "cloud_poll_payment_required"
        assert "nothing was queued" not in rendered["hint"]
        assert "cloud-pid" in rendered["hint"]
        assert "do not re-run" in rendered["hint"]
        assert rendered["details"]["prompt_id"] == "cloud-pid"
        assert rendered["details"]["status"] == 402
        assert rendered["details"]["reason"] == "CLOUD_SUBSCRIPTION_REQUIRED"
        assert "Subscription required" in rendered["message"]
        # The job record keeps the same verdict, so `comfy jobs status` does not fall back to a generic error.
        _, error = writes[-1]
        assert error["code"] == "cloud_poll_payment_required"
        assert error["details"]["prompt_id"] == "cloud-pid"

    @staticmethod
    def _poll_402(monkeypatch, body, *, project=None):
        """Install a client whose poll answers 402 with ``body``; return (FakeClient, recorded writes)."""
        from comfy_cli import jobs_state as jobs_state_mod
        from comfy_cli.comfy_client import HTTPError

        base = _fake_client()

        class Refused(base):
            def wait_for_completion(self, prompt_id, **k):
                raise HTTPError(402, "Payment Required", body)

        _install_cloud_stubs(monkeypatch, client_cls=Refused)
        if project is not None:
            monkeypatch.setattr(_FakeTarget, "project_id", project)
        writes: list[tuple] = []
        monkeypatch.setattr(
            jobs_state_mod, "write", lambda state: writes.append((state.status, state.error)) or "/tmp/state.json"
        )
        return Refused, writes

    def test_deeply_nested_body_overflows_this_interpreters_parser(self):
        """Guards the deep-nesting case below: it only proves the fix while the body still overflows."""
        import json

        with pytest.raises(RecursionError):
            json.loads(_DEEPLY_NESTED_402)

    @pytest.mark.parametrize(
        "body",
        [
            # Nesting past the parser's recursion limit. 1,200 levels is enough on 3.10/3.11 (the
            # CodeRabbit repro); 3.12+ parse that, so use the depth `test_cloud_errors.py` uses.
            _DEEPLY_NESTED_402,
            "<html>402</html>",
            '{"error":["not","an","object"]}',
            '{"error":{"type":[],"message":{},"reason":[]}}',
            "",
        ],
        ids=["deep-nesting", "not-json", "error-not-object", "unhashable-fields", "empty"],
    )
    def test_poll_402_with_a_malformed_body_still_saves_the_submitted_job_verdict(
        self, monkeypatch, workflow_file, capsys, body
    ):
        """A malformed 402 poll body degrades to the default message; it must not escape before the record is saved."""
        client_cls, writes = self._poll_402(monkeypatch, body)
        lines, exit_code = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        assert exit_code == 1
        rendered = _envelope(lines)["error"]
        assert rendered["code"] == "cloud_poll_payment_required"
        assert "the account plan does not allow this" in rendered["message"]
        assert "cause" not in rendered["details"]
        status, error = writes[-1]
        assert status == "error"
        assert error["code"] == "cloud_poll_payment_required"
        assert error["details"]["prompt_id"] == "cloud-pid"
        # The refusal names the job already queued; nothing is submitted again.
        assert len(client_cls.submitted) == 1

    def test_poll_402_follow_up_asks_the_explicit_cloud_project(self, monkeypatch, workflow_file, capsys):
        """`--cloud-project` on the run reaches the 402 hint, rendered and saved, so the status check asks that project."""
        from typer.testing import CliRunner

        import comfy_cli.target as target_mod
        from comfy_cli import cloud_project as cloud_project_mod
        from comfy_cli.cmdline import app

        client_cls, writes = self._poll_402(
            monkeypatch, '{"error":{"message":"Subscription required","type":"CLOUD_SUBSCRIPTION_REQUIRED"}}'
        )
        monkeypatch.delenv("COMFY_CLOUD_PROJECT_ID", raising=False)
        # Synthetic credential: it only passes the CLI's sign-in preflight; the client is stubbed.
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "synthetic-test-key")
        monkeypatch.setattr(cloud_project_mod, "saved_project_id", lambda: None)

        class _ProjectTarget(_FakeTarget):
            pass

        def resolve(**_kw):
            target = _ProjectTarget()
            target.project_id = cloud_project_mod.get_project_id()
            return target

        monkeypatch.setattr(target_mod, "resolve_target", resolve)
        result = CliRunner().invoke(
            app,
            ["--json", "run", "--workflow", str(workflow_file), "--where", "cloud", "--wait", "--cloud-project", "p'x"],
        )

        assert result.exit_code == 1, result.output
        rendered = _envelope(_parse_lines(result.stdout))["error"]
        expected = "comfy jobs status cloud-pid --where cloud --cloud-project 'p'\"'\"'x'"
        assert rendered["code"] == "cloud_poll_payment_required"
        assert expected in rendered["hint"]
        assert rendered["details"]["cloud_project"] == "p'x"
        _, error = writes[-1]
        assert error["code"] == "cloud_poll_payment_required"
        assert expected in error["hint"]
        assert error["details"]["cloud_project"] == "p'x"
        assert len(client_cls.submitted) == 1

    def test_poll_402_without_a_project_keeps_the_default_project_command(self, monkeypatch, workflow_file, capsys):
        """No project selected: the follow-up names none, rather than an empty or stale one."""
        _, writes = self._poll_402(monkeypatch, '{"error":{"type":"CLOUD_SUBSCRIPTION_REQUIRED"}}')
        lines, _ = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        rendered = _envelope(lines)["error"]
        assert "`comfy jobs status cloud-pid --where cloud`" in rendered["hint"]
        assert "cloud_project" not in rendered["details"]
        assert writes[-1][1]["hint"] == rendered["hint"]

    def test_poll_402_google_sign_in_cause_keeps_the_sign_in_guidance(self, monkeypatch, workflow_file, capsys):
        """`google_sign_in_required` on a poll keeps #1382's sign-in step without promising nothing was queued."""
        client_cls, writes = self._poll_402(
            monkeypatch,
            '{"error":{"message":"Subscription required","type":"CLOUD_SUBSCRIPTION_REQUIRED",'
            '"reason":"google_sign_in_required"}}',
            project="p-x",
        )
        lines, _ = _cloud_capture(capsys, workflow_file, wait=True, timeout=5)

        rendered = _envelope(lines)["error"]
        assert rendered["code"] == "cloud_poll_payment_required"
        assert rendered["details"]["cause"] == "google_sign_in_required"
        assert "comfy cloud login" in rendered["hint"] and "Google" in rendered["hint"]
        assert "nothing was queued" not in rendered["hint"]
        assert "do not re-run" in rendered["hint"]
        assert "--cloud-project p-x" in rendered["hint"]
        _, error = writes[-1]
        assert error["details"]["cause"] == "google_sign_in_required"
        assert error["hint"] == rendered["hint"]
        assert len(client_cls.submitted) == 1


# ---------------------------------------------------------------------------
# --output-node-ids → partial_execution_targets
# ---------------------------------------------------------------------------

_TARGET_OBJECT_INFO = {
    "EmptyLatentImage": {"category": "latent", "output_node": False},
    "SaveImage": {"category": "image", "output_node": True},
}


@pytest.fixture
def two_output_workflow_file(tmp_path):
    wf = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
        "2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "a", "images": ["1", 0]}},
        "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "b", "images": ["1", 0]}},
    }
    path = tmp_path / "two_outputs.json"
    path.write_text(json.dumps(wf))
    return str(path)


_PARTNER_TARGET_OBJECT_INFO = {
    **_TARGET_OBJECT_INFO,
    "PaidImageNode": {"category": "partner/image", "output_node": True},
}


@pytest.fixture
def partner_branch_workflow_file(tmp_path):
    """Node 2 is a paid partner-API output node; target 3 does not depend on it."""
    wf = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
        "2": {"class_type": "PaidImageNode", "inputs": {"prompt": "x"}},
        "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "b", "images": ["1", 0]}},
    }
    path = tmp_path / "partner_branch.json"
    path.write_text(json.dumps(wf))
    return str(path)


def _recording_client(record=None):
    base = _fake_client(record=record)

    class Recording(base):
        submit_kwargs: list[dict] = []

        def submit_prompt(self, workflow, client_id, **k):
            Recording.submit_kwargs.append(k)
            return super().submit_prompt(workflow, client_id, **k)

    Recording.submit_kwargs = []
    return Recording


class TestOutputNodeIdsCloud:
    @pytest.fixture(autouse=True)
    def _no_preflight(self, monkeypatch):
        from comfy_cli.command import run as run_pkg

        # The CQL preflight is not under test; the minimal object_info here
        # carries no input specs for it to check against.
        monkeypatch.setattr(run_pkg, "_preflight_validate", lambda *a, **k: None)

    def test_targets_are_forwarded_to_submit(self, monkeypatch, two_output_workflow_file, capsys):
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_TARGET_OBJECT_INFO)
        _lines, exit_code = _cloud_capture(
            capsys, two_output_workflow_file, wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 0
        assert client.submit_kwargs[-1]["output_node_ids"] == ["3"]

    def test_no_flag_forwards_no_targets(self, monkeypatch, two_output_workflow_file, capsys):
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_TARGET_OBJECT_INFO)
        _cloud_capture(capsys, two_output_workflow_file, wait=False, timeout=5)
        assert client.submit_kwargs[-1]["output_node_ids"] is None

    @pytest.mark.parametrize(
        ("ids", "field", "bad"),
        [(["9"], "unknown_node_ids", ["9"]), (["1", "2"], "non_output_node_ids", ["1"])],
    )
    def test_bad_ids_error_before_submit(self, monkeypatch, two_output_workflow_file, capsys, ids, field, bad):
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(capsys, two_output_workflow_file, wait=False, timeout=5, output_node_ids=ids)
        assert exit_code == 1
        assert client.submitted == []
        err = _envelope(lines)["error"]
        assert err["code"] == "invalid_output_node_ids"
        assert err["details"][field] == bad

    def test_guard_counts_only_the_targets(self, monkeypatch, two_output_workflow_file, capsys):
        """Node 3 alone was targeted and returned: no `partial_execution`
        warning, though node 2 (also an output node) produced nothing."""
        record = {"status": {"status_str": "success"}, "outputs": {"3": {"images": [{"filename": "b.png"}]}}}
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(capsys, two_output_workflow_file, wait=True, timeout=5, output_node_ids=["3"])
        assert exit_code == 0
        assert _envelope(lines)["data"]["warnings"] == []

    def test_untargeted_run_still_warns_on_the_unreturned_output(self, monkeypatch, two_output_workflow_file, capsys):
        record = {"status": {"status_str": "success"}, "outputs": {"3": {"images": [{"filename": "b.png"}]}}}
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=_TARGET_OBJECT_INFO)
        lines, _exit_code = _cloud_capture(capsys, two_output_workflow_file, wait=True, timeout=5)
        [warning] = _envelope(lines)["data"]["warnings"]
        assert warning["code"] == "partial_execution"
        assert "missing_output_node_ids" not in warning

    def test_untargeted_outputs_do_not_stand_in_for_a_missing_target(
        self, monkeypatch, two_output_workflow_file, capsys
    ):
        """A cloud executor that ignores the targets and runs the whole graph
        can return outputs for node 2 while target 3 produced nothing; that is
        not a success for 3."""
        record = {"status": {"status_str": "success"}, "outputs": {"2": {"images": [{"filename": "a.png"}]}}}
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(capsys, two_output_workflow_file, wait=True, timeout=5, output_node_ids=["3"])
        assert exit_code == 0
        warning, ignored = _envelope(lines)["data"]["warnings"]
        assert warning["code"] == "partial_execution"
        assert warning["submitted_output_nodes"] == 1
        assert warning["returned_output_nodes"] == 0
        assert warning["missing_output_node_ids"] == ["3"]
        # Node 2 is outside target 3's subgraph, so the server ran more than asked.
        assert ignored["code"] == "partial_execution_targets_ignored"
        assert ignored["untargeted_output_node_ids"] == ["2"]

    def test_cached_preview_from_an_untargeted_intermediate_node_is_not_a_whole_graph_run(
        self, monkeypatch, tmp_path, capsys
    ):
        """At the end of a run ComfyUI replays cached previews of
        intermediate-output nodes (Crop Image, Painter, ...) even outside the
        targets' subgraph. Those nodes are not output nodes, so their preview
        does not mean the server ran the whole graph."""
        wf = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
            "2": {"class_type": "ImageCrop", "inputs": {"image": ["1", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "b", "images": ["1", 0]}},
        }
        path = tmp_path / "intermediate.json"
        path.write_text(json.dumps(wf))
        object_info = {**_TARGET_OBJECT_INFO, "ImageCrop": {"category": "image", "output_node": False}}
        record = {
            "status": {"status_str": "success"},
            "outputs": {"2": {"images": [{"filename": "crop.png"}]}, "3": {"images": [{"filename": "b.png"}]}},
        }
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=object_info)
        lines, exit_code = _cloud_capture(capsys, str(path), wait=True, timeout=5, output_node_ids=["3"])
        assert exit_code == 0
        assert _envelope(lines)["data"]["warnings"] == []

    def test_async_run_records_targets_for_a_later_watch(self, monkeypatch, two_output_workflow_file, capsys):
        """Without --wait nothing checks the returned outputs at submit time,
        so the job record keeps the targets and their subgraph for
        `comfy jobs watch` / `jobs status` to judge, and the queued envelope
        says the check happens there."""
        import comfy_cli.jobs_state as jobs_state_mod

        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(), object_info=_TARGET_OBJECT_INFO)
        written = []
        monkeypatch.setattr(jobs_state_mod, "write", lambda state: written.append(state) or "/tmp/state.json")
        lines, exit_code = _cloud_capture(
            capsys, two_output_workflow_file, wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 0
        state = written[-1]
        assert state.output_node_ids == ["3"]
        # Target 3 and the latent it reads; node 2 is outside the run graph.
        assert sorted(state.run_graph_node_ids) == ["1", "3"]
        assert state.output_node_ids_checked is True
        # Output-class nodes of the whole graph, so `jobs watch` (no node
        # catalog) can tell an extra output from a replayed intermediate preview.
        assert sorted(state.graph_output_node_ids) == ["2", "3"]
        data = _envelope(lines)["data"]
        assert data["status"] == "queued"
        assert "comfy jobs watch cloud-pid --where cloud" in data["note"]

    def test_async_run_without_a_state_file_promises_no_watch_check(
        self, monkeypatch, two_output_workflow_file, capsys
    ):
        """When the state file could not be written the targets were never
        stored, so pointing at `jobs watch` for the check would be false."""
        import comfy_cli.jobs_state as jobs_state_mod

        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(), object_info=_TARGET_OBJECT_INFO)
        monkeypatch.setattr(jobs_state_mod, "write", lambda state: None)
        lines, exit_code = _cloud_capture(
            capsys, two_output_workflow_file, wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 0
        assert "note" not in _envelope(lines)["data"]

    def test_async_untargeted_run_records_no_targets(self, monkeypatch, two_output_workflow_file, capsys):
        import comfy_cli.jobs_state as jobs_state_mod

        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(), object_info=_TARGET_OBJECT_INFO)
        written = []
        monkeypatch.setattr(jobs_state_mod, "write", lambda state: written.append(state) or "/tmp/state.json")
        lines, _exit_code = _cloud_capture(capsys, two_output_workflow_file, wait=False, timeout=5)
        assert written[-1].output_node_ids is None
        assert written[-1].run_graph_node_ids is None
        assert "note" not in _envelope(lines)["data"]

    def test_empty_output_lists_count_as_missing(self, monkeypatch, two_output_workflow_file, capsys):
        record = {"status": {"status_str": "success"}, "outputs": {"3": {"images": [], "animated": [False]}}}
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=_TARGET_OBJECT_INFO)
        lines, _exit_code = _cloud_capture(
            capsys, two_output_workflow_file, wait=True, timeout=5, output_node_ids=["3"]
        )
        [warning] = _envelope(lines)["data"]["warnings"]
        assert warning["code"] == "partial_execution"
        assert warning["missing_output_node_ids"] == ["3"]

    def test_text_outputs_count_as_returned(self, monkeypatch, two_output_workflow_file, capsys):
        record = {"status": {"status_str": "success"}, "outputs": {"3": {"text": ["hello"]}}}
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=_TARGET_OBJECT_INFO)
        lines, _exit_code = _cloud_capture(
            capsys, two_output_workflow_file, wait=True, timeout=5, output_node_ids=["3"]
        )
        assert _envelope(lines)["data"]["warnings"] == []

    def test_missing_target_warns_without_object_info(self, monkeypatch, two_output_workflow_file, capsys):
        """No catalog: the ids were only checked to exist, but a target that
        produced nothing still must not pass as a clean success."""
        record = {"status": {"status_str": "success"}, "outputs": {}}
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(record), object_info=None)
        lines, exit_code = _cloud_capture(capsys, two_output_workflow_file, wait=True, timeout=5, output_node_ids=["3"])
        assert exit_code == 0
        [warning] = _envelope(lines)["data"]["warnings"]
        assert warning["code"] == "partial_execution"
        assert warning["missing_output_node_ids"] == ["3"]
        assert "could not be checked" in warning["message"]

    def test_preflight_sees_only_the_targets_subgraph(self, monkeypatch, two_output_workflow_file, capsys):
        from comfy_cli.command import run as run_pkg

        seen: dict = {}
        monkeypatch.setattr(run_pkg, "_preflight_validate", lambda r, wf, *a, **k: seen.setdefault("preflight", wf))
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_TARGET_OBJECT_INFO)
        _lines, exit_code = _cloud_capture(
            capsys, two_output_workflow_file, wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 0
        assert sorted(seen["preflight"]) == ["1", "3"]
        # The full graph is still what gets submitted.
        assert sorted(client.submitted[-1][0]) == ["1", "2", "3"]

    def test_spend_gate_covers_untargeted_partner_nodes(self, monkeypatch, partner_branch_workflow_file, capsys):
        """The server may ignore the targets and run the paid branch, so
        consent is asked for every partner node that gets submitted."""
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_PARTNER_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(
            capsys, partner_branch_workflow_file, wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 1
        assert client.submitted == []
        err = _envelope(lines)["error"]
        assert err["code"] == "spend_consent_required"
        assert err["details"]["partner_nodes"] == ["PaidImageNode"]

    def test_allow_spend_submits_with_untargeted_partner_nodes(self, monkeypatch, partner_branch_workflow_file, capsys):
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_PARTNER_TARGET_OBJECT_INFO)
        _lines, exit_code = _cloud_capture(
            capsys, partner_branch_workflow_file, wait=False, timeout=5, output_node_ids=["3"], allow_spend=True
        )
        assert exit_code == 0
        assert len(client.submitted) == 1

    def test_print_prompt_shows_targets(self, monkeypatch, two_output_workflow_file, capsys):
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(), object_info=_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(capsys, two_output_workflow_file, print_prompt=True, output_node_ids=["3"])
        assert exit_code == 0
        assert _envelope(lines)["data"]["partial_execution_targets"] == ["3"]
        preview = next(e for e in _events(lines) if e["type"] == "prompt_preview")
        assert preview["partial_execution_targets"] == ["3"]

    def test_print_prompt_validates_ids(self, monkeypatch, two_output_workflow_file, capsys):
        _install_cloud_stubs(monkeypatch, client_cls=_recording_client(), object_info=_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(capsys, two_output_workflow_file, print_prompt=True, output_node_ids=["99"])
        assert exit_code == 1
        assert _envelope(lines)["error"]["code"] == "invalid_output_node_ids"


class TestOutputNodeIdsLocal:
    def _run(self, workflow_path, capsys, **kwargs):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=_TARGET_OBJECT_INFO),
            patch("comfy_cli.command.run._preflight_validate"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.outputs = []
            MockExec.return_value = mock_exec
            lines, exit_code = _run_execute_capture(workflow_path, capsys, wait=True, **kwargs)
        return lines, exit_code, MockExec

    def test_targets_reach_the_execution(self, two_output_workflow_file, capsys):
        _lines, _exit_code, MockExec = self._run(two_output_workflow_file, capsys, output_node_ids=["2"])
        assert MockExec.call_args.kwargs["output_node_ids"] == ["2"]

    def test_non_output_id_errors_before_submit(self, two_output_workflow_file, capsys):
        lines, exit_code, MockExec = self._run(two_output_workflow_file, capsys, output_node_ids=["1"])
        assert exit_code == 1
        assert not MockExec.called
        err = _envelope(lines)["error"]
        assert err["code"] == "invalid_output_node_ids"
        assert err["details"]["non_output_node_ids"] == ["1"]

    def test_unknown_id_errors_before_submit(self, two_output_workflow_file, capsys):
        lines, exit_code, MockExec = self._run(two_output_workflow_file, capsys, output_node_ids=["2", "99"])
        assert exit_code == 1
        assert not MockExec.called
        assert _envelope(lines)["error"]["details"]["unknown_node_ids"] == ["99"]

    def test_preflight_and_partner_check_see_only_the_targets_subgraph(self, two_output_workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=_TARGET_OBJECT_INFO),
            patch("comfy_cli.command.run._preflight_validate") as preflight,
            patch("comfy_cli.command.run._detect_partner_nodes", return_value=[]) as partner,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            MockExec.return_value.outputs = []
            _run_execute_capture(two_output_workflow_file, capsys, wait=True, output_node_ids=["2"])
        assert sorted(preflight.call_args.args[1]) == ["1", "2"]
        # The credential check scans the subgraph; the spend gate, the whole
        # submitted graph.
        assert [sorted(c.args[0]) for c in partner.call_args_list] == [["1", "2"], ["1", "2", "3"]]
        assert sorted(MockExec.call_args.args[0]) == ["1", "2", "3"]

    def test_spend_gate_covers_untargeted_partner_nodes(self, partner_branch_workflow_file, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=_PARTNER_TARGET_OBJECT_INFO),
            patch("comfy_cli.command.run._preflight_validate"),
            patch("comfy_cli.command.run._resolve_partner_credential") as resolve,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            lines, exit_code = _run_execute_capture(
                partner_branch_workflow_file, capsys, wait=True, output_node_ids=["3"], api_key="k"
            )
        assert exit_code == 1
        assert not MockExec.called
        assert not resolve.called
        err = _envelope(lines)["error"]
        assert err["code"] == "spend_consent_required"
        assert err["details"]["partner_nodes"] == ["PaidImageNode"]

    def test_allow_spend_needs_no_credential_for_an_untargeted_partner_node(self, partner_branch_workflow_file, capsys):
        """Consent covers the whole graph, but the credential check stays on
        the nodes that run: no credential is resolved for the skipped branch."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=_PARTNER_TARGET_OBJECT_INFO),
            patch("comfy_cli.command.run._preflight_validate"),
            patch("comfy_cli.command.run._resolve_partner_credential", return_value=None) as resolve,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            MockExec.return_value.outputs = []
            MockExec.return_value.borrowed_client_id = False
            _lines, exit_code = _run_execute_capture(
                partner_branch_workflow_file, capsys, wait=True, output_node_ids=["3"], allow_spend=True
            )
        assert exit_code == 0
        assert MockExec.called
        assert not resolve.called
        assert MockExec.call_args.kwargs["extra_data"] is None

    def test_print_prompt_shows_targets(self, two_output_workflow_file, capsys):
        lines, exit_code = _run_execute_capture(
            two_output_workflow_file, capsys, print_prompt=True, output_node_ids=["2"]
        )
        assert exit_code == 0
        assert _envelope(lines)["data"]["partial_execution_targets"] == ["2"]

    def test_print_prompt_checks_ids(self, two_output_workflow_file, capsys):
        lines, exit_code = _run_execute_capture(
            two_output_workflow_file, capsys, print_prompt=True, output_node_ids=["99"]
        )
        assert exit_code == 1
        assert _envelope(lines)["error"]["details"]["unknown_node_ids"] == ["99"]

    def test_execution_gets_the_run_graph_preflight_checked(self, two_output_workflow_file, capsys):
        """The targets' subgraph is computed once: preflight and the progress
        count read the same graph, so they cannot disagree."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=_TARGET_OBJECT_INFO),
            patch("comfy_cli.command.run._preflight_validate") as preflight,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            MockExec.return_value.outputs = []
            MockExec.return_value.borrowed_client_id = False
            _run_execute_capture(two_output_workflow_file, capsys, wait=True, output_node_ids=["2"])
        assert MockExec.call_args.kwargs["run_graph"] is preflight.call_args.args[1]

    def test_progress_uses_the_given_run_graph(self, two_output_workflow_file):
        workflow = json.loads(open(two_output_workflow_file).read())
        run_graph = {"1": workflow["1"], "2": workflow["2"]}
        with patch("comfy_cli.command.run.execution.target_subgraph") as recompute:
            ex = WorkflowExecution(
                workflow, "127.0.0.1", 8188, False, None, False, 5, output_node_ids=["2"], run_graph=run_graph
            )
        assert not recompute.called
        assert ex.remaining_nodes == {"1", "2"}
        assert ex.total_nodes == 2

    def test_run_graph_without_targets_counts_the_whole_graph(self, two_output_workflow_file):
        """Without targets the whole graph is submitted, so a stray subgraph
        must not shrink the progress count."""
        workflow = json.loads(open(two_output_workflow_file).read())
        ex = WorkflowExecution(workflow, "127.0.0.1", 8188, False, None, False, 5, run_graph={"2": workflow["2"]})
        assert ex.remaining_nodes == set(workflow)

    def test_progress_counts_only_the_targets_subgraph(self, two_output_workflow_file):
        workflow = json.loads(open(two_output_workflow_file).read())
        ex = WorkflowExecution(workflow, "127.0.0.1", 8188, False, None, False, 5, output_node_ids=["2"])
        assert ex.remaining_nodes == {"1", "2"}
        assert ex.total_nodes == 2

    def test_queue_sends_partial_execution_targets(self, simple_workflow):
        ex = WorkflowExecution(
            workflow=simple_workflow,
            host="127.0.0.1",
            port=8188,
            verbose=False,
            progress=None,
            local_paths=False,
            timeout=5,
            output_node_ids=["2"],
        )
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        body = json.loads(mock_open.call_args[0][0].data)
        assert body["partial_execution_targets"] == ["2"]

    @pytest.mark.parametrize("output_node_ids", [None, []])
    def test_queue_omits_partial_execution_targets_without_targets(self, simple_workflow, output_node_ids):
        """Without targets the local body must stay exactly what it was before the flag existed."""
        ex = WorkflowExecution(
            workflow=simple_workflow,
            host="127.0.0.1",
            port=8188,
            verbose=False,
            progress=None,
            local_paths=False,
            timeout=5,
            output_node_ids=output_node_ids,
        )
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        body = json.loads(mock_open.call_args[0][0].data)
        assert "partial_execution_targets" not in body


class TestOutputNodeIdsFlag:
    def test_parse_splits_strips_and_dedupes(self):
        from comfy_cli.command.run import parse_output_node_ids

        assert parse_output_node_ids(" 9, 12,,9 ,5:3") == ["9", "12", "5:3"]
        assert parse_output_node_ids(" , ") == []
        assert parse_output_node_ids(["9,12", "12", "5"]) == ["9", "12", "5"]

    def test_target_subgraph_follows_input_links(self):
        from comfy_cli.command.run import target_subgraph

        wf = {
            "1": {"class_type": "A", "inputs": {"x": 1}},
            "2": {"class_type": "B", "inputs": {"a": ["1", 0], "pair": ["x", "y"]}},
            "3": {"class_type": "Save", "inputs": {"b": ["2", 0], "dangling": ["77", 0]}},
            "4": {"class_type": "Save", "inputs": {"a": ["1", 0]}},
        }
        assert sorted(target_subgraph(wf, ["3"])) == ["1", "2", "3"]
        assert sorted(target_subgraph(wf, ["4"])) == ["1", "4"]

    def test_repeated_flag_merges(self, tmp_path):
        from typer.testing import CliRunner

        from comfy_cli.cmdline import app

        wf = tmp_path / "wf.json"
        wf.write_text('{"1": {"class_type": "X", "inputs": {}}}')
        with patch("comfy_cli.command.run.execute") as mock_execute:
            result = CliRunner().invoke(
                app,
                ["run", "--workflow", str(wf), "--output-node-ids", "9", "--output-node-ids", "12,9"],
                env={"COMFY_WHERE": "local"},
            )
        assert result.exit_code == 0, result.output
        assert mock_execute.call_args.kwargs["output_node_ids"] == ["9", "12"]

    def test_flag_reaches_execute(self, tmp_path):
        from typer.testing import CliRunner

        from comfy_cli.cmdline import app

        wf = tmp_path / "wf.json"
        wf.write_text('{"1": {"class_type": "X", "inputs": {}}}')
        with patch("comfy_cli.command.run.execute") as mock_execute:
            result = CliRunner().invoke(
                app,
                ["run", "--workflow", str(wf), "--output-node-ids", "1, 2"],
                env={"COMFY_WHERE": "local"},
            )
        assert result.exit_code == 0, result.output
        assert mock_execute.call_args.kwargs["output_node_ids"] == ["1", "2"]

    def test_flag_absent_passes_none(self, tmp_path):
        from typer.testing import CliRunner

        from comfy_cli.cmdline import app

        wf = tmp_path / "wf.json"
        wf.write_text('{"1": {"class_type": "X", "inputs": {}}}')
        with patch("comfy_cli.command.run.execute") as mock_execute:
            result = CliRunner().invoke(app, ["run", "--workflow", str(wf)], env={"COMFY_WHERE": "local"})
        assert result.exit_code == 0, result.output
        assert mock_execute.call_args.kwargs["output_node_ids"] is None

    def test_empty_flag_errors_without_running(self, tmp_path):
        from typer.testing import CliRunner

        from comfy_cli.cmdline import app

        wf = tmp_path / "wf.json"
        wf.write_text('{"1": {"class_type": "X", "inputs": {}}}')
        with patch("comfy_cli.command.run.execute") as mock_execute:
            result = CliRunner().invoke(
                app,
                ["--json", "run", "--workflow", str(wf), "--output-node-ids", " , "],
                env={"COMFY_WHERE": "local"},
            )
        assert result.exit_code == 1
        assert not mock_execute.called
        assert "invalid_output_node_ids" in result.output


class TestOutputNodeIdsFullGraphClassCheck:
    """ComfyUI's validate_prompt rejects an unknown class anywhere in the
    submitted graph before it looks at partial_execution_targets, so the CLI's
    preflight must catch it too, not only inside the targets' subgraph."""

    @staticmethod
    def _workflow(tmp_path, skipped_node):
        wf = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
            "2": skipped_node,
            "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "b", "images": ["1", 0]}},
        }
        path = tmp_path / "skipped_branch.json"
        path.write_text(json.dumps(wf))
        return str(path)

    @pytest.mark.parametrize(
        ("skipped_node", "code"),
        [
            ({"class_type": "NotInstalledNode", "inputs": {}}, "unknown_class_type"),
            ({"inputs": {}}, "missing_class_type"),
        ],
    )
    def test_cloud_rejects_bad_class_in_skipped_branch_before_submit(
        self, monkeypatch, tmp_path, capsys, skipped_node, code
    ):
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_TARGET_OBJECT_INFO)
        lines, exit_code = _cloud_capture(
            capsys, self._workflow(tmp_path, skipped_node), wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 1
        assert client.submitted == []
        err = _envelope(lines)["error"]
        assert err["code"] == "workflow_unknown_nodes"
        assert [(e["node_id"], e["code"]) for e in err["details"]["errors"]] == [("2", code)]

    def test_local_rejects_unknown_class_in_skipped_branch_before_submit(self, tmp_path, capsys):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=_TARGET_OBJECT_INFO),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            lines, exit_code = _run_execute_capture(
                self._workflow(tmp_path, {"class_type": "NotInstalledNode", "inputs": {}}),
                capsys,
                wait=True,
                output_node_ids=["3"],
            )
        assert exit_code == 1
        assert not MockExec.called
        assert _envelope(lines)["error"]["code"] == "workflow_unknown_nodes"

    def test_input_errors_in_skipped_branch_still_do_not_block(self, monkeypatch, tmp_path, capsys):
        """Only class existence is graph-wide; input checks stay scoped to what runs."""
        client = _recording_client()
        _install_cloud_stubs(monkeypatch, client_cls=client, object_info=_TARGET_OBJECT_INFO)
        skipped = {"class_type": "SaveImage", "inputs": {"filename_prefix": "a", "images": ["404", 0]}}
        _lines, exit_code = _cloud_capture(
            capsys, self._workflow(tmp_path, skipped), wait=False, timeout=5, output_node_ids=["3"]
        )
        assert exit_code == 0
        assert len(client.submitted) == 1
