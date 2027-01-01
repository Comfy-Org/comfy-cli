import io
import json
import os
import tempfile
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
import typer
from websocket import WebSocketException, WebSocketTimeoutException

from comfy_cli.caller import Caller, usage_source_for
from comfy_cli.command.run import (
    _TELEMETRY_NODE_NAME_MAX_LEN,
    WorkflowExecution,
    _count_output_nodes,
    _detect_partner_nodes,
    _resolve_partner_credential,
    _returned_output_node_count,
    execute,
    execution,
    fetch_object_info,
    is_ui_workflow,
    preflight,
)


def _mcp_usage_source() -> str:
    """What ``usage_source()`` returns under ``COMFY_USER_AGENT=comfy-mcp``.

    Built through the real mapper so these tests pin the wiring, not a
    hand-copied string; only the environment probe is stubbed out.
    """
    return usage_source_for(Caller(kind="comfy-mcp", agentic=True, source_env="COMFY_USER_AGENT"))


@pytest.fixture
def workflow():
    return {
        "1": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 64, "height": 64, "batch_size": 1},
            "_meta": {"title": "Empty Latent"},
        },
        "2": {
            "class_type": "PreviewAny",
            "inputs": {"source": ["1", 0]},
            "_meta": {"title": "Preview"},
        },
    }


@pytest.fixture
def workflow_file(workflow):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(workflow, f)
        f.flush()
        yield f.name
    os.unlink(f.name)


@pytest.fixture
def mock_execution(workflow):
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


class _FakeClock:
    """Independent wall/monotonic clocks for ``watch_execution``'s silence budget."""

    START = 1000.0

    def __init__(self):
        self.wall = self.mono = self.START

    def advance(self, seconds):
        self.wall += seconds
        self.mono += seconds

    def patched(self):
        fake_time = MagicMock()
        fake_time.time.side_effect = lambda: self.wall
        fake_time.monotonic.side_effect = lambda: self.mono
        return patch("comfy_cli.command.run.execution.time", fake_time)


def _make_msg(msg_type, prompt_id, **data_fields):
    return json.dumps({"type": msg_type, "data": {"prompt_id": prompt_id, **data_fields}})


class TestIsUiWorkflow:
    def test_detects_ui_workflow(self):
        assert is_ui_workflow({"nodes": [{"id": 1}], "links": []})

    def test_rejects_api_workflow(self):
        assert not is_ui_workflow({"1": {"class_type": "X", "inputs": {}}})

    def test_rejects_non_dict(self):
        assert not is_ui_workflow(["nodes", "links"])
        assert not is_ui_workflow(None)

    def test_requires_both_keys(self):
        assert not is_ui_workflow({"nodes": []})
        assert not is_ui_workflow({"links": []})

    def test_rejects_api_workflow_with_nodes_and_links_as_keys(self):
        # A pathological API workflow where node IDs happen to be the strings
        # "nodes" and "links" should not be mistaken for UI format.
        api = {
            "nodes": {"class_type": "Foo", "inputs": {}},
            "links": {"class_type": "Bar", "inputs": {}},
        }
        assert not is_ui_workflow(api)

    def test_rejects_when_values_are_not_lists(self):
        assert not is_ui_workflow({"nodes": "string", "links": "string"})
        assert not is_ui_workflow({"nodes": 1, "links": 2})


def _make_http_error(code: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="http://127.0.0.1:8188/object_info",
        code=code,
        msg=f"HTTP {code}",
        hdrs=None,
        fp=io.BytesIO(body),
    )


def _ok_response(body: bytes) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    return resp


class TestFetchObjectInfo:
    def test_returns_parsed_json_on_success(self):
        payload = {"KSampler": {"input": {}, "output_node": False}}
        with patch(
            "comfy_cli.http._PLAIN_OPENER.open",
            return_value=_ok_response(json.dumps(payload).encode()),
        ) as mock_open:
            result = fetch_object_info("127.0.0.1", 8188, timeout=30)
        assert result == payload
        req = mock_open.call_args[0][0]
        assert req.full_url == "http://127.0.0.1:8188/object_info"
        assert req.get_header("Comfy-usage-source") == "comfy-cli"

    def test_http_error_exits_cleanly(self):
        with patch(
            "comfy_cli.http._PLAIN_OPENER.open",
            side_effect=_make_http_error(500, b"server exploded"),
        ):
            with pytest.raises(typer.Exit) as exc_info:
                fetch_object_info("127.0.0.1", 8188, timeout=30)
            assert exc_info.value.exit_code == 1

    def test_network_error_exits_cleanly(self):
        with patch(
            "comfy_cli.http._PLAIN_OPENER.open",
            side_effect=urllib.error.URLError("Connection refused"),
        ):
            with pytest.raises(typer.Exit) as exc_info:
                fetch_object_info("127.0.0.1", 8188, timeout=30)
            assert exc_info.value.exit_code == 1

    def test_timeout_exits_cleanly(self):
        with patch("comfy_cli.http._PLAIN_OPENER.open", side_effect=TimeoutError("timed out")):
            with pytest.raises(typer.Exit) as exc_info:
                fetch_object_info("127.0.0.1", 8188, timeout=5)
            assert exc_info.value.exit_code == 1

    def test_invalid_json_exits_cleanly(self):
        with patch(
            "comfy_cli.http._PLAIN_OPENER.open",
            return_value=_ok_response(b"<html>not json</html>"),
        ):
            with pytest.raises(typer.Exit) as exc_info:
                fetch_object_info("127.0.0.1", 8188, timeout=30)
            assert exc_info.value.exit_code == 1

    def test_error_body_read_is_capped(self):
        """The success path bounds the read; the error path must too, or a
        hostile server just has to return a 500 to stream us out of memory."""
        err = _make_http_error(500, b"boom")
        with patch.object(err, "read", wraps=err.read) as err_read:
            with patch("comfy_cli.http._PLAIN_OPENER.open", side_effect=err):
                with pytest.raises(typer.Exit):
                    fetch_object_info("127.0.0.1", 8188, timeout=30)
        assert err_read.call_args.args[0] == preflight._MAX_OBJECT_INFO_BYTES


class TestWorkflowExecutionAuth:
    """X-API-Key is the credential the ComfyUI server forwards to Partner Nodes."""

    def _make_exec(self, workflow, api_key=None, extra_data=None):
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
            api_key=api_key,
            extra_data=extra_data,
        )

    def test_queue_embeds_api_key_in_extra_data(self, workflow):
        ex = self._make_exec(workflow, api_key="sk-secret")
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        req = mock_open.call_args[0][0]
        body = json.loads(req.data)
        assert body["extra_data"] == {"comfy_usage_source": "comfy-cli", "api_key_comfy_org": "sk-secret"}

    def test_queue_does_not_send_x_api_key_header(self, workflow):
        ex = self._make_exec(workflow, api_key="sk-secret")
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        req = mock_open.call_args[0][0]
        assert req.get_header("X-api-key") is None

    def test_queue_omits_api_key_when_not_set(self, workflow):
        ex = self._make_exec(workflow)
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        req = mock_open.call_args[0][0]
        body = json.loads(req.data)
        assert body == {
            "prompt": workflow,
            "client_id": ex.client_id,
            "extra_data": {"comfy_usage_source": "comfy-cli"},
        }

    def test_queue_derives_usage_source_from_the_caller(self, workflow, monkeypatch):
        """An agentic caller is attributed as ``comfy-cli/<kind>`` in the
        ``/prompt`` payload so partner-node billing can tell MCP-driven runs
        from human ones. (The assertions above pin the human case, via the
        conftest fixture.)"""
        monkeypatch.setattr(execution, "usage_source", _mcp_usage_source)
        ex = self._make_exec(workflow)
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        body = json.loads(mock_open.call_args[0][0].data)
        assert body["extra_data"] == {"comfy_usage_source": "comfy-cli/comfy-mcp"}

    def test_queue_lets_explicit_extra_data_override_the_usage_source(self, workflow, monkeypatch):
        """``self.extra_data`` is applied with ``update()`` after the derived
        default, so an explicit value still wins — ordering unchanged."""
        monkeypatch.setattr(execution, "usage_source", _mcp_usage_source)
        ex = self._make_exec(workflow, extra_data={"comfy_usage_source": "some-other-surface"})
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        body = json.loads(mock_open.call_args[0][0].data)
        assert body["extra_data"] == {"comfy_usage_source": "some-other-surface"}

    def test_queue_sends_extra_pnginfo_in_the_body(self, workflow):
        """The canvas graph handed in as ``extra_data`` reaches the ``/prompt``
        body under ``extra_pnginfo.workflow``."""
        canvas = {"nodes": [{"id": 1}], "links": []}
        ex = self._make_exec(workflow, extra_data={"extra_pnginfo": {"workflow": canvas}})
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        body = json.loads(mock_open.call_args[0][0].data)
        assert body["extra_data"]["extra_pnginfo"] == {"workflow": canvas}

    def test_queue_sends_usage_source_header(self, workflow):
        ex = self._make_exec(workflow)
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        req = mock_open.call_args[0][0]
        assert req.get_header("Comfy-usage-source") == "comfy-cli"

    def test_queue_submits_through_the_no_redirect_opener(self, workflow):
        """The api_key rides the request body, so the submit must go through the
        opener that refuses a 30x rather than the redirect-following one."""
        ex = self._make_exec(workflow, api_key="sk-secret")
        with patch("comfy_cli.http._PLAIN_OPENER.open") as plain:
            with patch("comfy_cli.http._AUTHED_OPENER.open") as authed:
                authed.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
                ex.queue()
        assert authed.call_count == 1
        assert plain.call_count == 0

    def test_queue_surfaces_a_refused_redirect_as_an_error(self, workflow):
        """A 30x on /prompt is a misconfiguration or an attack, not something to
        follow with a credential in the body — it exits rather than resubmitting."""
        ex = self._make_exec(workflow, api_key="sk-secret")
        redirect = urllib.error.HTTPError(
            url="http://127.0.0.1:8188/prompt",
            code=307,
            msg="redirect refused",
            hdrs=None,
            fp=io.BytesIO(b"redirect refused"),
        )
        with patch("comfy_cli.http._AUTHED_OPENER.open", side_effect=redirect):
            with pytest.raises(typer.Exit) as exc_info:
                ex.queue()
        assert exc_info.value.exit_code == 1

    def test_queue_closes_the_response(self, workflow):
        """The submit reads inside a `with`, so the connection doesn't linger
        until GC while the run moves on to the websocket."""
        ex = self._make_exec(workflow)
        with patch("comfy_cli.http._AUTHED_OPENER.open") as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = json.dumps({"prompt_id": "abc"}).encode()
            ex.queue()
        assert mock_open.return_value.__exit__.called


class TestWatchExecution:
    def test_successful_execution(self, mock_execution):
        prompt_id = "test-prompt"
        mock_execution.prompt_id = prompt_id

        messages = [
            _make_msg("executing", prompt_id, node="1"),
            _make_msg("executed", prompt_id, node="1"),
            _make_msg("executing", prompt_id, node="2"),
            _make_msg("executed", prompt_id, node="2"),
            _make_msg("executing", prompt_id, node=None),
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = messages
        mock_execution.ws = mock_ws

        mock_execution.watch_execution()
        assert len(mock_execution.remaining_nodes) == 0

    def test_wall_clock_backstop_aborts_after_sleep(self, mock_execution):
        """A dead connection whose socket timeout under-counted a system sleep
        must still abort: once the WALL clock is past the silence budget, a
        recv timeout re-raises instead of hanging."""
        mock_execution.prompt_id = "p"
        clock = _FakeClock()
        mock_ws = MagicMock()

        def recv():
            # A ~999s sleep: the wall clock jumps, the monotonic one does not.
            clock.wall += 999
            raise WebSocketTimeoutException("timed out")

        mock_ws.recv.side_effect = recv
        mock_execution.ws = mock_ws

        with clock.patched(), pytest.raises(WebSocketTimeoutException):
            mock_execution.watch_execution()
        assert mock_ws.recv.call_count == 1

    def test_recv_timeout_within_budget_keeps_waiting(self, mock_execution):
        """A poll-interval timeout BEFORE the wall-clock budget elapses must not
        abort — the loop keeps waiting for the server."""
        mock_execution.prompt_id = "p"
        clock = _FakeClock()
        mock_ws = MagicMock()
        replies = iter(
            [
                WebSocketTimeoutException("poll tick"),  # 5s in — under the 30s budget
                _make_msg("executing", "p", node=None),  # then the server finishes
            ]
        )

        def recv():
            clock.advance(5)
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        mock_ws.recv.side_effect = recv
        mock_execution.ws = mock_ws

        with clock.patched():
            mock_execution.watch_execution()  # returns normally, no raise

    def test_recv_poll_interval_is_capped(self, mock_execution):
        """The per-recv socket timeout is capped so the loop regains control
        regularly even when --timeout is large."""
        mock_execution.timeout = 3600
        mock_execution.prompt_id = "p"
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = [_make_msg("executing", "p", node=None)]
        mock_execution.ws = mock_ws

        mock_execution.watch_execution()
        mock_ws.settimeout.assert_called_once_with(30)

    def test_abort_lands_on_requested_deadline(self, mock_execution):
        """A budget that is not a multiple of the poll interval must abort at
        the requested deadline, not round up to the next poll boundary."""
        mock_execution.timeout = 45
        mock_execution.prompt_id = "p"
        clock = _FakeClock()
        mock_ws = MagicMock()

        def recv():
            # A silent server: each recv blocks for its full socket timeout.
            clock.advance(mock_ws.settimeout.call_args.args[0])
            raise WebSocketTimeoutException("timed out")

        mock_ws.recv.side_effect = recv
        mock_execution.ws = mock_ws

        with clock.patched(), pytest.raises(WebSocketTimeoutException):
            mock_execution.watch_execution()
        assert [c.args[0] for c in mock_ws.settimeout.call_args_list] == [30, 15]
        assert clock.mono == pytest.approx(_FakeClock.START + 45)

    def test_backward_wall_clock_step_cannot_extend_wait(self, mock_execution):
        """A wall clock stepped BACKWARD (an NTP correction) must not keep the
        loop waiting past --timeout: the monotonic elapsed time still counts."""
        mock_execution.prompt_id = "p"
        clock = _FakeClock()
        mock_ws = MagicMock()

        def recv():
            clock.mono += mock_ws.settimeout.call_args.args[0]
            clock.wall -= 1000
            raise WebSocketTimeoutException("timed out")

        mock_ws.recv.side_effect = recv
        mock_execution.ws = mock_ws

        with clock.patched(), pytest.raises(WebSocketTimeoutException):
            mock_execution.watch_execution()
        assert mock_ws.recv.call_count == 1

    def test_skips_other_prompt_messages(self, mock_execution):
        prompt_id = "my-prompt"
        mock_execution.prompt_id = prompt_id

        messages = [
            _make_msg("executing", "other-prompt", node="1"),
            _make_msg("executing", prompt_id, node=None),
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = messages
        mock_execution.ws = mock_ws

        mock_execution.watch_execution()
        assert "1" in mock_execution.remaining_nodes

    def test_unknown_node_ids_do_not_crash(self, mock_execution):
        prompt_id = "test-prompt"
        mock_execution.prompt_id = prompt_id

        messages = [
            _make_msg("executing", prompt_id, node="1"),
            _make_msg("executing", prompt_id, node="406.0.0.428"),
            json.dumps(
                {"type": "progress", "data": {"prompt_id": prompt_id, "node": "406.0.0.428", "value": 5, "max": 10}}
            ),
            _make_msg("executed", prompt_id, node="406.0.0.428"),
            json.dumps({"type": "execution_cached", "data": {"prompt_id": prompt_id, "nodes": ["999"]}}),
            _make_msg("executing", prompt_id, node=None),
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = messages
        mock_execution.ws = mock_ws

        mock_execution.watch_execution()

    def test_unknown_node_ids_verbose(self, workflow):
        prompt_id = "test-prompt"
        progress = MagicMock()
        progress.add_task.return_value = 0
        execution = WorkflowExecution(
            workflow=workflow,
            host="127.0.0.1",
            port=8188,
            verbose=True,
            local_paths=False,
            progress=progress,
            timeout=30,
        )
        execution.prompt_id = prompt_id

        messages = [
            _make_msg("executing", prompt_id, node="406.0.0.428"),
            json.dumps({"type": "execution_cached", "data": {"prompt_id": prompt_id, "nodes": ["999"]}}),
            _make_msg("executing", prompt_id, node=None),
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = messages
        execution.ws = mock_ws

        execution.watch_execution()

    def test_no_progress_bar_survives_cached_and_executing(self, workflow):
        """In --json mode the renderer passes progress=None; cached + executing events must not NPE."""
        prompt_id = "test-prompt"
        execution = WorkflowExecution(
            workflow=workflow,
            host="127.0.0.1",
            port=8188,
            verbose=False,
            progress=None,
            local_paths=False,
            timeout=30,
        )
        execution.prompt_id = prompt_id

        messages = [
            json.dumps({"type": "execution_cached", "data": {"prompt_id": prompt_id, "nodes": ["1"]}}),
            _make_msg("executing", prompt_id, node="2"),
            _make_msg("executed", prompt_id, node="2"),
            _make_msg("executing", prompt_id, node=None),
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = messages
        execution.ws = mock_ws

        execution.watch_execution()
        assert len(execution.remaining_nodes) == 0

    def test_collects_image_outputs(self, mock_execution):
        prompt_id = "test-prompt"
        mock_execution.prompt_id = prompt_id

        executed_msg = json.dumps(
            {
                "type": "executed",
                "data": {
                    "prompt_id": prompt_id,
                    "node": "2",
                    "output": {
                        "images": [{"filename": "result.png", "subfolder": "", "type": "output"}],
                    },
                },
            }
        )
        messages = [
            _make_msg("executing", prompt_id, node="2"),
            executed_msg,
            _make_msg("executing", prompt_id, node=None),
        ]
        mock_ws = MagicMock()
        mock_ws.recv.side_effect = messages
        mock_execution.ws = mock_ws

        mock_execution.watch_execution()
        assert len(mock_execution.outputs) == 1
        assert "result.png" in mock_execution.outputs[0]


class TestExecuteErrorHandling:
    @pytest.fixture(autouse=True)
    def local_preflight_catalog(self, monkeypatch):
        """Keep execute() off a live server: an empty catalog skips preflight."""

        def target_catalog(host, port):
            assert (host, port) == ("127.0.0.1", 8188)
            return {}

        monkeypatch.setattr("comfy_cli.command.run._fetch_object_info", target_catalog)

        def unexpected_catalog_request(*args, **kwargs):
            pytest.fail("unexpected real catalog request; mock the specific object_info transport")

        monkeypatch.setattr("comfy_cli.http._PLAIN_OPENER.open", unexpected_catalog_request)
        monkeypatch.setattr("comfy_cli.cql.engine._load_from_target", unexpected_catalog_request)

    def _run_execute_expect_exit(self, workflow_file, **overrides):
        kwargs = dict(host="127.0.0.1", port=8188, wait=True, verbose=False, timeout=30)
        kwargs.update(overrides)
        with pytest.raises(typer.Exit) as exc_info:
            execute(workflow_file, **kwargs)
        return exc_info.value.exit_code

    def test_timeout_exits_with_code_1(self, workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.watch_execution.side_effect = WebSocketTimeoutException("timed out")

            code = self._run_execute_expect_exit(workflow_file)
            assert code == 1

    def test_connection_error_exits_with_code_1(self, workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.connect.side_effect = ConnectionError("Connection refused")

            code = self._run_execute_expect_exit(workflow_file)
            assert code == 1

    def test_websocket_exception_exits_with_code_1(self, workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.watch_execution.side_effect = WebSocketException("Connection lost")

            code = self._run_execute_expect_exit(workflow_file)
            assert code == 1

    def test_successful_execution(self, workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.ExecutionProgress") as MockProgress,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_progress = MagicMock()
            MockProgress.return_value = mock_progress
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []

            execute(workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            mock_exec.connect.assert_called_once()
            mock_exec.queue.assert_called_once()
            mock_exec.watch_execution.assert_called_once()
            # The run WebSocket must be closed on the success path —
            # the finally-block _safe_close, not left open until teardown.
            mock_exec.ws.close.assert_called_once()

    def test_websocket_closed_on_watch_failure(self, workflow_file):
        # The finally-block close also fires when watch_execution
        # raises, so a mid-run error doesn't linger the server-side session.
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.watch_execution.side_effect = WebSocketTimeoutException("timed out")

            with pytest.raises(typer.Exit):
                execute(workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            mock_exec.ws.close.assert_called_once()

    def test_file_not_found_exits(self):
        with pytest.raises(typer.Exit) as exc_info:
            execute("/nonexistent/workflow.json", host="127.0.0.1", port=8188)
        assert exc_info.value.exit_code == 1

    def test_rejects_invalid_workflow_format(self):
        bad = {"1": {"no_class_type_here": "X"}}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(bad, f)
            f.flush()
            path = f.name
        try:
            with patch("comfy_cli.command.run.check_comfy_server_running", return_value=True):
                with pytest.raises(typer.Exit) as exc_info:
                    execute(path, host="127.0.0.1", port=8188)
                assert exc_info.value.exit_code == 1
        finally:
            os.unlink(path)

    def test_rejects_malformed_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{ this is not valid json")
            f.flush()
            path = f.name
        try:
            with patch("comfy_cli.command.run.check_comfy_server_running", return_value=True):
                with pytest.raises(typer.Exit) as exc_info:
                    execute(path, host="127.0.0.1", port=8188)
                assert exc_info.value.exit_code == 1
        finally:
            os.unlink(path)

    def test_rejects_unreadable_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            path = f.name
        try:
            real_open = open

            def fake_open(file, *args, **kwargs):
                if file == path:
                    raise PermissionError(13, "Permission denied", path)
                return real_open(file, *args, **kwargs)

            with (
                patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
                patch("builtins.open", side_effect=fake_open),
            ):
                with pytest.raises(typer.Exit) as exc_info:
                    execute(path, host="127.0.0.1", port=8188)
                assert exc_info.value.exit_code == 1
        finally:
            os.unlink(path)

    def test_progress_stopped_on_error(self, workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.ExecutionProgress") as MockProgress,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_progress = MagicMock()
            MockProgress.return_value = mock_progress
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.watch_execution.side_effect = WebSocketTimeoutException("timed out")

            with pytest.raises(typer.Exit):
                execute(workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            mock_progress.stop.assert_called()


class TestWaitStateFile:
    """`comfy run --wait` writes the jobs state file at SUBMIT time, not only
    on success — so a server that dies mid-run still leaves an
    on-disk record of the prompt that was in flight, and the emitted error
    names it."""

    @pytest.fixture
    def fresh_token(self):
        """The cancellation token is process-wide; reset it around any test
        that cancels so the flag can't leak into the rest of the suite."""
        from comfy_cli import cancellation

        cancellation.reset_for_testing()
        yield cancellation
        cancellation.reset_for_testing()

    def _mock_exec(self, prompt_id):
        mock_exec = MagicMock()
        mock_exec.borrowed_client_id = False
        mock_exec.prompt_id = prompt_id
        mock_exec.client_id = "cid-wait"
        # Explicit, not the MagicMock default: an unconfigured attribute
        # auto-vivifies as a truthy MagicMock(), which would make every test
        # using this fixture look like a borrowed-client run to
        # _reject_borrowed_wait.
        mock_exec.borrowed_client_id = False
        mock_exec.outputs = []
        mock_exec.output_entries = []
        mock_exec.cached_node_ids = []
        mock_exec.executed_node_ids = []
        return mock_exec

    def _capture_errors(self, monkeypatch):
        from comfy_cli.output.renderer import Renderer

        captured = []
        original_error = Renderer.error

        def capture_error(self, *, code, message, hint=None, details=None, exit_code=1):
            captured.append({"code": code, "message": message, "hint": hint, "details": details})
            return original_error(self, code=code, message=message, hint=hint, details=details, exit_code=exit_code)

        monkeypatch.setattr(Renderer, "error", capture_error)
        return captured

    def _run(self, workflow_file, mock_exec, **overrides):
        kwargs = dict(host="127.0.0.1", port=8188, wait=True, timeout=30)
        kwargs.update(overrides)
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value={}),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution", return_value=mock_exec),
        ):
            execute(workflow_file, **kwargs)

    def test_state_file_is_running_before_watch_returns(self, workflow_file):
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-happy")
        mock_exec.outputs = ["http://127.0.0.1:8188/view?filename=a.png"]
        mid_run = {}

        def _observe_mid_run():
            state = jobs_state.read("wait-happy")
            mid_run["state"] = state

        mock_exec.watch_execution.side_effect = _observe_mid_run

        self._run(workflow_file, mock_exec)

        # Submit-time record: on disk and non-terminal while the job runs.
        assert mid_run["state"] is not None, "no state file existed while the job was running"
        assert mid_run["state"].status == "running"
        assert mid_run["state"].completed_at is None
        # Completion updates that same record in place.
        final = jobs_state.read("wait-happy")
        assert final is not None
        assert final.status == "completed"
        assert final.outputs == ["http://127.0.0.1:8188/view?filename=a.png"]
        assert final.completed_at is not None
        assert final.submitted_at == mid_run["state"].submitted_at

    def test_submit_time_record_carries_watcher_identity(self, workflow_file):
        """The foreground --wait process IS the watcher, and the submit-time
        record says so: pid + create_time stamped exactly like the
        detached watcher's, so a --wait process killed from outside leaves a
        record the stale-watcher reap can finalize instead of a permanent
        phantom `running`."""
        import psutil

        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-stamped")
        mid_run = {}

        def _observe_mid_run():
            mid_run["state"] = jobs_state.read("wait-stamped")

        mock_exec.watch_execution.side_effect = _observe_mid_run

        self._run(workflow_file, mock_exec)

        state = mid_run["state"]
        assert state is not None
        assert state.watcher_pid == os.getpid()
        assert state.watcher_pid_create_time is not None
        assert abs(state.watcher_pid_create_time - psutil.Process().create_time()) <= 1.0

    def test_disconnect_mid_run_records_server_died(self, workflow_file, monkeypatch):
        from comfy_cli import jobs_state

        errors = self._capture_errors(monkeypatch)
        mock_exec = self._mock_exec("wait-died")
        mock_exec.watch_execution.side_effect = ConnectionError("server went away")

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 1

        err = next(e for e in errors if e["code"] == "ws_disconnected")
        assert "wait-died" in err["message"]
        assert err["details"]["prompt_id"] == "wait-died"
        assert err["details"]["state_file"].endswith("wait-died.json")

        state = jobs_state.read("wait-died")
        assert state is not None
        assert state.status == "error"
        assert state.error["code"] == "server_died"
        assert "wait-died" in state.error["message"]
        assert "server went away" in state.error["message"]

    def test_disconnect_before_prompt_id_writes_no_state(self, workflow_file, monkeypatch):
        from comfy_cli import jobs_state

        errors = self._capture_errors(monkeypatch)
        # The submit itself blew up, so no prompt_id was ever assigned.
        mock_exec = self._mock_exec(None)
        mock_exec.queue.side_effect = ConnectionError("connection refused")

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 1

        # Today's bare error, unchanged — nothing to enrich it with.
        err = next(e for e in errors if e["code"] == "ws_disconnected")
        assert err["details"] is None
        assert list(jobs_state.state_dir().glob("*.json")) == []

    def test_timeout_names_prompt_id_and_leaves_state_running(self, workflow_file, monkeypatch):
        from comfy_cli import jobs_state

        errors = self._capture_errors(monkeypatch)
        mock_exec = self._mock_exec("wait-slow")
        mock_exec.watch_execution.side_effect = WebSocketTimeoutException("timed out")

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 1

        err = next(e for e in errors if e["code"] == "ws_timeout")
        assert err["details"] == {"timeout": 30, "prompt_id": "wait-slow"}

        # A timed-out watch says nothing about the job — it may still be
        # running server-side, so the record stays non-terminal. The watcher
        # stamp must be CLEARED on this one exit: this process is gone after
        # the raise, and a recorded-but-dead pid on a non-terminal record is
        # exactly what the stale-watcher reap flips to `watcher_crashed` —
        # which would mark a healthy long-running job as errored.
        state = jobs_state.read("wait-slow")
        assert state is not None
        assert state.status == "running"
        assert state.completed_at is None
        assert state.watcher_pid is None
        assert state.watcher_pid_create_time is None

        # And the reap agrees: the record survives `jobs ls` untouched and is
        # never surfaced as an orphan.
        from comfy_cli.command import jobs as jobs_mod

        rows = jobs_mod._gather_local_state_files(limit=100)
        row = next(r for r in rows if r.prompt_id == "wait-slow")
        assert row.status == "running"
        assert row.error_code is None
        orphans = jobs_mod._gather_local_state_files(limit=100, orphaned_only=True)
        assert "wait-slow" not in {r.prompt_id for r in orphans}
        assert jobs_state.read("wait-slow").status == "running"

    def test_timeout_does_not_walk_back_a_concurrent_terminal_verdict(self, workflow_file, monkeypatch):
        """`wait_state` is a snapshot taken at submit and never re-read, and a
        `--wait` that times out is precisely the case where the prompt sat
        queued long enough for someone to run `comfy jobs cancel` on it. The
        stamp-clearing write must therefore re-read under the lock: writing the
        stale snapshot back would walk a persisted terminal `cancelled` to a
        non-terminal `running` with no pid — a record that is neither terminal
        nor reapable, i.e. a permanent phantom."""
        from comfy_cli import jobs_state

        self._capture_errors(monkeypatch)
        mock_exec = self._mock_exec("wait-raced")

        def _cancel_then_timeout():
            # Stand-in for a concurrent `comfy jobs cancel`: a terminal record
            # lands on disk while this process is still blocked in the watch.
            racer = jobs_state.read("wait-raced")
            racer.status = "cancelled"
            racer.error = {"code": "cancelled", "message": "Cancelled by user", "details": {}}
            jobs_state.write(racer)
            raise WebSocketTimeoutException("timed out")

        mock_exec.watch_execution.side_effect = _cancel_then_timeout

        with pytest.raises(typer.Exit):
            self._run(workflow_file, mock_exec)

        state = jobs_state.read("wait-raced")
        assert state is not None
        assert state.status == "cancelled", "the timeout handler overwrote a terminal verdict"
        assert state.error["code"] == "cancelled"

    def test_timeout_before_submit_writes_no_state(self, workflow_file, monkeypatch):
        """`connect()` can raise WebSocketTimeoutException before `queue()`
        ever returns a prompt_id — `wait_state` is still None there, so the
        handler's stamp-clearing must not blow up, and no state file exists
        to rewrite."""
        from comfy_cli import jobs_state

        errors = self._capture_errors(monkeypatch)
        mock_exec = self._mock_exec(None)
        mock_exec.connect.side_effect = WebSocketTimeoutException("connect timed out")

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 1

        err = next(e for e in errors if e["code"] == "ws_timeout")
        assert err["details"] == {"timeout": 30}
        assert list(jobs_state.state_dir().glob("*.json")) == []

    def test_token_cancel_records_cancelled_state(self, workflow_file, fresh_token):
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-cancel")
        mock_exec.watch_execution.side_effect = lambda: fresh_token.get_token().cancel()

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 130

        state = jobs_state.read("wait-cancel")
        assert state is not None
        assert state.status == "cancelled"
        assert state.error["code"] == "cancelled"

    def test_keyboard_interrupt_records_cancelled_state(self, workflow_file):
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-ctrlc")
        mock_exec.watch_execution.side_effect = KeyboardInterrupt()

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 130

        state = jobs_state.read("wait-ctrlc")
        assert state is not None
        assert state.status == "cancelled"
        assert state.error["code"] == "cancelled"

    @pytest.mark.parametrize("boom", [OSError(13, "Permission denied"), ValueError("unsafe prompt_id")])
    def test_state_write_failure_does_not_fail_the_run(self, workflow_file, monkeypatch, boom):
        """A state file that can't be written must never sink an otherwise
        successful run — same tolerance the async path gives its watcher. The
        submit-time write in particular must not stop us watching a run the
        server already accepted."""
        from comfy_cli import jobs_state

        def _boom(_state):
            raise boom

        monkeypatch.setattr(jobs_state, "write", _boom)
        mock_exec = self._mock_exec("wait-unwritable")

        self._run(workflow_file, mock_exec)  # must not raise

        mock_exec.watch_execution.assert_called_once()

    def test_server_execution_error_finalizes_the_record(self, workflow_file):
        """`watch_execution` signals a failed node by raising `typer.Exit(1)`
        after rendering the error — the ordinary failure path, not an
        exception the disconnect handlers see. The submit-time `running`
        record must still be moved to a terminal status here: the stale-
        watcher reap would eventually flip it to a generic `watcher_crashed`
        once this process exits, but the real classified verdict is known
        right now and must not be lost to that fallback."""
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-exec-error")
        mock_exec.last_error = {
            "code": "out_of_memory",
            "message": "CUDA out of memory in KSampler",
            "details": {"node_id": "3"},
        }
        mock_exec.watch_execution.side_effect = typer.Exit(code=1)

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 1

        state = jobs_state.read("wait-exec-error")
        assert state is not None
        assert state.status == "error"
        # The classified verdict `on_error` stashed, not a generic placeholder.
        assert state.error["code"] == "out_of_memory"
        assert state.error["message"] == "CUDA out of memory in KSampler"
        assert state.completed_at is not None

    def test_server_execution_error_without_verdict_falls_back(self, workflow_file):
        """A mocked/older execution with no usable `last_error` still gets a
        terminal record — a generic `execution_error` beats a phantom."""
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-exec-bare")
        mock_exec.last_error = None
        mock_exec.watch_execution.side_effect = typer.Exit(code=1)

        with pytest.raises(typer.Exit):
            self._run(workflow_file, mock_exec)

        state = jobs_state.read("wait-exec-bare")
        assert state is not None
        assert state.status == "error"
        assert state.error["code"] == "execution_error"

    def test_server_interrupt_finalizes_as_cancelled(self, workflow_file):
        """`execution_interrupted` exits 130 — a cancellation, not a failure."""
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("wait-interrupted")
        mock_exec.watch_execution.side_effect = typer.Exit(code=130)

        with pytest.raises(typer.Exit) as exc_info:
            self._run(workflow_file, mock_exec)
        assert exc_info.value.exit_code == 130

        state = jobs_state.read("wait-interrupted")
        assert state is not None
        assert state.status == "cancelled"
        assert state.error["code"] == "cancelled"

    def test_broken_pipe_while_rendering_keeps_the_completed_record(self, workflow_file, monkeypatch):
        """`comfy run --wait … | head` closes stdout under us. The resulting
        BrokenPipeError (a ConnectionError/OSError subclass) is raised AFTER
        the job completed and was persisted, so it must not be mistaken for
        the server disconnecting: no rewrite of the `completed` record to
        `error`/`server_died`, and no bogus `ws_disconnected` exit 1."""
        from comfy_cli import jobs_state
        from comfy_cli.output.renderer import Renderer

        errors = self._capture_errors(monkeypatch)
        mock_exec = self._mock_exec("wait-brokenpipe")
        mock_exec.outputs = ["http://127.0.0.1:8188/view?filename=a.png"]

        def _broken_pipe(self, *args, **kwargs):
            raise BrokenPipeError(32, "Broken pipe")

        monkeypatch.setattr(Renderer, "emit", _broken_pipe)

        with pytest.raises(BrokenPipeError):
            self._run(workflow_file, mock_exec)

        assert [e["code"] for e in errors] == []
        state = jobs_state.read("wait-brokenpipe")
        assert state is not None
        assert state.status == "completed"
        assert state.error is None

    def test_ctrl_c_after_completion_does_not_uncomplete_the_record(self, workflow_file):
        """The KeyboardInterrupt handler is shared by the whole run. A Ctrl-C
        landing after the completion write must leave the terminal record
        alone rather than walking it back to `cancelled`."""
        from comfy_cli import jobs_state
        from comfy_cli.command.run import _mark_cancelled

        mock_exec = self._mock_exec("wait-late-ctrlc")
        self._run(workflow_file, mock_exec)

        state = jobs_state.read("wait-late-ctrlc")
        assert state.status == "completed"

        assert _mark_cancelled(state) is None
        assert state.status == "completed"
        assert jobs_state.read("wait-late-ctrlc").status == "completed"

    def test_failed_terminal_write_reports_no_state_file(self, workflow_file, monkeypatch):
        """When the completion write fails, don't hand back the submit-time
        path: that file still says `running`, contradicting the `completed`
        result we just reported."""
        from comfy_cli import jobs_state
        from comfy_cli.output.renderer import Renderer

        emitted = []
        monkeypatch.setattr(Renderer, "emit", lambda self, data=None, **kw: emitted.append(data))

        real_write = jobs_state.write
        calls = {"n": 0}

        def _fail_after_first(state):
            calls["n"] += 1
            if calls["n"] == 1:
                return real_write(state)
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(jobs_state, "write", _fail_after_first)
        mock_exec = self._mock_exec("wait-nospace")

        self._run(workflow_file, mock_exec)

        assert emitted and emitted[-1]["status"] == "completed"
        assert emitted[-1]["state_file"] is None


class TestCloudWaitWatcherStamp:
    """Cloud `--wait` polls from the foreground with no watcher subprocess, so
    the submit-time record stamps THIS process as the watcher — an
    external kill then leaves a non-terminal record with a dead pid, which
    `jobs ls`'s stale-watcher reap finalizes as `watcher_crashed`. Every
    in-process exit writes a terminal record the reap ignores."""

    @pytest.fixture
    def fake_target(self):
        from comfy_cli.target import Target

        return Target(
            kind="cloud",
            base_url="https://cloud.example.com",
            path_prefix="/api",
            history_path="history_v2",
            jobs_path="jobs",
            api_key="test-api-key",
        )

    def _run_cloud(self, workflow_file, fake_target, mock_client):
        from comfy_cli.command.run import execute_cloud

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            # Empty cloud object_info: preflight and partner detection both
            # fail open, keeping the test on the submit/poll path under test.
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
        ):
            execute_cloud(workflow_file, wait=True, timeout=30)

    def _mock_client(self, prompt_id):
        from comfy_cli.comfy_client import SubmitResult

        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id=prompt_id, number=1, node_errors={})
        mock_client.extract_outputs.return_value = []
        return mock_client

    def test_submit_time_record_carries_watcher_identity(self, workflow_file, fake_target):
        import psutil

        from comfy_cli import jobs_state

        mock_client = self._mock_client("cloud-wait-stamped")
        mid_run = {}

        def _observe_then_succeed(*args, **kwargs):
            mid_run["state"] = jobs_state.read("cloud-wait-stamped")
            return {"status": {"status_str": "success"}, "outputs": {}}

        mock_client.wait_for_completion.side_effect = _observe_then_succeed

        self._run_cloud(workflow_file, fake_target, mock_client)

        state = mid_run["state"]
        assert state is not None
        assert state.watcher_pid == os.getpid()
        assert state.watcher_pid_create_time is not None
        assert abs(state.watcher_pid_create_time - psutil.Process().create_time()) <= 1.0

    def test_success_writes_terminal_record_reap_is_noop(self, workflow_file, fake_target):
        from comfy_cli import jobs_state
        from comfy_cli.command import jobs as jobs_mod

        mock_client = self._mock_client("cloud-wait-done")
        mock_client.wait_for_completion.return_value = {"status": {"status_str": "success"}, "outputs": {}}

        self._run_cloud(workflow_file, fake_target, mock_client)

        state = jobs_state.read("cloud-wait-done")
        assert state is not None
        assert state.status == "completed"

        rows = jobs_mod._gather_local_state_files(limit=100)
        row = next(r for r in rows if r.prompt_id == "cloud-wait-done")
        assert row.status == "completed"
        assert row.error_code is None
        assert jobs_state.read("cloud-wait-done").status == "completed"

    def test_cloud_timeout_writes_terminal_record_reap_is_noop(self, workflow_file, fake_target):
        """The cloud-side `--timeout` exit is TERMINAL (`cloud_timeout`) by
        long-standing design — unlike the local ws_timeout, nothing needs to
        clear the stamp, because the reap never touches terminal records."""
        from comfy_cli import jobs_state
        from comfy_cli.command import jobs as jobs_mod

        mock_client = self._mock_client("cloud-wait-slow")
        mock_client.wait_for_completion.side_effect = TimeoutError("job went silent for 30s")

        with pytest.raises(typer.Exit) as exc_info:
            self._run_cloud(workflow_file, fake_target, mock_client)
        assert exc_info.value.exit_code == 1

        state = jobs_state.read("cloud-wait-slow")
        assert state is not None
        assert state.status == "error"
        assert state.error["code"] == "cloud_timeout"

        rows = jobs_mod._gather_local_state_files(limit=100)
        row = next(r for r in rows if r.prompt_id == "cloud-wait-slow")
        assert row.status == "error"
        assert row.error_code == "cloud_timeout", "the reap must not overwrite a terminal record's cause"

    def test_unhandled_network_error_clears_stamp(self, workflow_file, fake_target):
        """`Client._request` only converts `urllib.error.HTTPError`, so a DNS
        failure / connection reset / TLS error escapes `wait_for_completion` as
        a bare `URLError` matching none of the handlers. That kills this
        process with the record non-terminal; the stamp must come off on the
        way out or the next `jobs ls` reaps a cloud job that is still running
        server-side into `error`/`watcher_crashed`, destroying the one thing
        that made it reconcilable against the API."""
        import urllib.error

        from comfy_cli import jobs_state
        from comfy_cli.command import jobs as jobs_mod

        mock_client = self._mock_client("cloud-wait-urlerror")
        mock_client.wait_for_completion.side_effect = urllib.error.URLError("dns went away")

        with pytest.raises(urllib.error.URLError):
            self._run_cloud(workflow_file, fake_target, mock_client)

        state = jobs_state.read("cloud-wait-urlerror")
        assert state is not None
        # Still the submit-time `queued` — an unhandled escape must not invent
        # a terminal verdict about a job the cloud may well still be running.
        assert not state.is_terminal, "an unhandled escape must not invent a terminal verdict"
        assert state.watcher_pid is None
        assert state.watcher_pid_create_time is None

        rows = jobs_mod._gather_local_state_files(limit=100)
        row = next(r for r in rows if r.prompt_id == "cloud-wait-urlerror")
        assert row.status == state.status
        assert row.error_code is None

    def test_unhandled_error_after_poll_clears_stamp(self, workflow_file, fake_target):
        """Same guarantee past the polling loop: `extract_outputs` and the
        rendering after it run before/after the terminal write with no handler
        of their own."""
        from comfy_cli import jobs_state

        mock_client = self._mock_client("cloud-wait-extract-boom")
        mock_client.wait_for_completion.return_value = {"status": {"status_str": "success"}, "outputs": {}}
        mock_client.extract_outputs.side_effect = TypeError("malformed record")

        with pytest.raises(TypeError):
            self._run_cloud(workflow_file, fake_target, mock_client)

        state = jobs_state.read("cloud-wait-extract-boom")
        assert state is not None
        assert not state.is_terminal
        assert state.watcher_pid is None


class TestDetectPartnerNodes:
    """Partner-API nodes (category `partner/...` or the authoritative
    `api_node: true` flag) must be detected before a local submit so we can
    refuse early instead of failing opaquely at execute time with
    `Unauthorized: Please login first`."""

    def _info(self, **categories):
        # Build a minimal /object_info-shape dict from class_type → category.
        return {ct: {"category": cat} for ct, cat in categories.items()}

    def test_finds_partner_nodes_in_workflow(self):
        wf = {
            "1": {"class_type": "Veo3VideoGenerationNode", "inputs": {}},
            "2": {"class_type": "SaveVideo", "inputs": {}},
            "3": {"class_type": "KlingImage2VideoNode", "inputs": {}},
        }
        info = self._info(
            Veo3VideoGenerationNode="partner/video/Veo",
            SaveVideo="video",
            KlingImage2VideoNode="partner/video/Kling",
        )
        assert _detect_partner_nodes(wf, info) == [
            "KlingImage2VideoNode",
            "Veo3VideoGenerationNode",
        ]

    def test_returns_empty_when_no_partner_nodes(self):
        wf = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {}},
            "2": {"class_type": "KSampler", "inputs": {}},
        }
        info = self._info(EmptyLatentImage="latent", KSampler="sampling")
        assert _detect_partner_nodes(wf, info) == []

    def test_ignores_unknown_class_types(self):
        """A workflow with a class_type the server doesn't advertise (custom
        node, typo) is not treated as a partner node — we only flag when
        the server explicitly categorizes it under `partner/*`."""
        wf = {"1": {"class_type": "SomeUnknownThing", "inputs": {}}}
        info = self._info(KSampler="sampling")
        assert _detect_partner_nodes(wf, info) == []

    def test_handles_malformed_workflow_entries(self):
        wf = {
            "1": "not-a-dict",
            "2": {"class_type": None, "inputs": {}},
            "3": {"inputs": {}},  # no class_type
            "4": {"class_type": "Veo3VideoGenerationNode", "inputs": {}},
        }
        info = self._info(Veo3VideoGenerationNode="partner/video/Veo")
        assert _detect_partner_nodes(wf, info) == ["Veo3VideoGenerationNode"]

    def test_finds_partner_nodes_with_partner_prefix(self):
        """Current cloud/ComfyUI categorizes partner nodes under `partner/...`
        (e.g. `partner/video/ByteDance`)."""
        wf = {
            "1": {"class_type": "ByteDanceTextToVideoNode", "inputs": {}},
            "2": {"class_type": "SaveVideo", "inputs": {}},
        }
        info = self._info(
            ByteDanceTextToVideoNode="partner/video/ByteDance",
            SaveVideo="video",
        )
        assert _detect_partner_nodes(wf, info) == ["ByteDanceTextToVideoNode"]

    def test_finds_partner_nodes_via_api_node_flag(self):
        """The authoritative signal is `api_node: true`, even if the category
        doesn't match either prefix."""
        wf = {"1": {"class_type": "SomePartnerNode", "inputs": {}}}
        info = {"SomePartnerNode": {"category": "weird/category", "api_node": True}}
        assert _detect_partner_nodes(wf, info) == ["SomePartnerNode"]

    def test_legacy_api_node_prefix_no_longer_detected(self):
        """One name per concept: the legacy `api node/...` category alias is
        dropped — current servers publish `partner/*` and the authoritative
        `api_node: true` flag, and the CLI speaks only those."""
        wf = {"1": {"class_type": "OldServerNode", "inputs": {}}}
        info = self._info(OldServerNode="api node/video/Veo")
        assert _detect_partner_nodes(wf, info) == []


class TestPartialExecutionDiff:
    """The cloud prunes branches that fail server-side validation and still
    reports `completed`. We diff submitted output nodes against returned ones
    so a vanished branch surfaces instead of passing as a clean success."""

    def _info(self):
        return {
            "SaveVideo": {"category": "video", "output_node": True},
            "SaveImage": {"category": "image", "output_node": True},
            "KSampler": {"category": "sampling", "output_node": False},
        }

    def test_counts_output_nodes(self):
        wf = {
            "1": {"class_type": "KSampler", "inputs": {}},
            "2": {"class_type": "SaveVideo", "inputs": {}},
            "3": {"class_type": "SaveImage", "inputs": {}},
        }
        assert _count_output_nodes(wf, self._info()) == 2

    def test_returns_none_when_object_info_empty(self):
        wf = {"2": {"class_type": "SaveVideo", "inputs": {}}}
        assert _count_output_nodes(wf, {}) is None

    def test_returned_output_node_count(self):
        record = {
            "outputs": {
                "2": {"videos": [{"filename": "a.mp4"}]},
                "3": {},  # produced nothing
            }
        }
        assert _returned_output_node_count(record) == 1

    def test_returned_count_handles_missing_outputs(self):
        assert _returned_output_node_count({}) == 0
        assert _returned_output_node_count({"outputs": None}) == 0

    def test_diff_detects_pruned_branch(self):
        wf = {
            "1": {"class_type": "SaveVideo", "inputs": {}},
            "2": {"class_type": "SaveVideo", "inputs": {}},
        }
        record = {"outputs": {"1": {"videos": [{"filename": "a.mp4"}]}}}
        submitted = _count_output_nodes(wf, self._info())
        returned = _returned_output_node_count(record)
        assert submitted == 2
        assert returned == 1
        assert returned < submitted  # the partial-execution warning trigger


class TestResolvePartnerCredential:
    """The credential a submit injects into ``extra_data`` so a partner-API node
    finds it. Precedence session > env > stored key.

    One resolver for both submit paths (``comfy_cli.credentials``): the local
    exec path ran this chain while ``deploy run`` ran one that ignored the
    session entirely.

    The OAuth session is refreshed when possible (``refresh=True``) but never
    cleared from this best-effort path (``allow_clear=False``): access tokens
    are short-lived, so a signed-in user's token routinely lapses between
    commands — refreshing keeps local runs working, without ever logging the
    user off the shared session. The refresh happens inside
    ``oauth.ensure_fresh_session`` (mocked here); its allow_clear semantics are
    exercised end-to-end in ``tests/comfy_cli/test_credentials.py``.
    """

    @pytest.fixture(autouse=True)
    def _no_ambient_keys(self, monkeypatch: pytest.MonkeyPatch):
        """No ambient credential may leak in from the developer's shell.

        All three, not just the two API keys: leaving COMFY_CLOUD_AUTH_TOKEN set
        would let the forwarded-bearer case pass by accident, and leaving it
        unset in the fixture would let a resolver that DROPPED it pass too.
        """
        for name in ("COMFY_API_KEY", "COMFY_CLOUD_API_KEY", "COMFY_CLOUD_AUTH_TOKEN"):
            monkeypatch.delenv(name, raising=False)

    def test_uses_the_forwarded_bearer_when_there_is_no_session(self, monkeypatch: pytest.MonkeyPatch):
        """COMFY_CLOUD_AUTH_TOKEN is how a trusted caller — the cloud agent
        forwarding a validated token — authenticates without an interactive
        login. `purpose="partner"` skips it, so a resolver that only consulted
        that purpose would silently stop honouring a credential the local path
        already worked with."""
        monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "forwarded-bearer")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("auth_token_comfy_org", "forwarded-bearer")

    def test_the_forwarded_bearer_outranks_every_ambient_key(self, monkeypatch: pytest.MonkeyPatch):
        """A token forwarded for THIS request must not lose to a key that
        happens to be configured on the machine: the run would authenticate as a
        different account and spend that account's credits. Same rule the module
        applies to a live session — only a deliberate per-call value outranks a
        request-scoped credential."""
        monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "forwarded-bearer")
        monkeypatch.setenv("COMFY_API_KEY", "partner-key")
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "cloud-key")
        from comfy_cli.auth import store as auth_store
        from comfy_cli.target import CLOUD_API_KEY_PROVIDER

        record = MagicMock()
        record.key = "stored-key"
        monkeypatch.setattr(auth_store, "get", lambda name: record if name == CLOUD_API_KEY_PROVIDER else None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("auth_token_comfy_org", "forwarded-bearer")

    def test_the_forwarded_bearer_outranks_a_live_session(self, monkeypatch: pytest.MonkeyPatch):
        """The token handed in for this run wins; the stored session is not even read."""
        monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "forwarded-bearer")
        from comfy_cli.auth import store as auth_store
        from comfy_cli.cloud import oauth

        session = MagicMock()
        session.is_expired.return_value = False
        session.access_token = "live-session"
        session.base_url = "https://cloud.comfy.org"
        monkeypatch.setattr(auth_store, "get", lambda _: None)
        refreshed = []
        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **kw: refreshed.append(kw) or session)
        assert _resolve_partner_credential() == ("auth_token_comfy_org", "forwarded-bearer")
        assert refreshed == []

    def test_the_forwarded_bearer_outranks_the_cloud_api_key(self, monkeypatch: pytest.MonkeyPatch):
        """Same order the `purpose="cloud"` chain uses: bearer, then env key."""
        monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "forwarded-bearer")
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "cloud-key")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("auth_token_comfy_org", "forwarded-bearer")

    def _no_session(self, monkeypatch: pytest.MonkeyPatch):
        from comfy_cli.cloud import oauth

        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **kw: None)

    def test_prefers_the_partner_env_var_over_the_cloud_one(self, monkeypatch: pytest.MonkeyPatch):
        """One resolver now serves both submit paths, and each had read only one
        of the two vars: local read ``COMFY_CLOUD_API_KEY``, ``deploy run`` read
        ``COMFY_API_KEY``. Both are honoured so neither path loses a credential
        it already worked with, and the partner-purpose var — the one ComfyUI
        itself reads — wins when both are set."""
        monkeypatch.setenv("COMFY_API_KEY", "partner-key")
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "cloud-key")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "partner-key")

    def test_uses_the_partner_env_var_alone(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("COMFY_API_KEY", "  partner-key  ")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "partner-key")

    def test_the_cloud_env_key_outranks_the_stored_key(self, monkeypatch: pytest.MonkeyPatch):
        """An env var is a value the caller set for THIS invocation; the stored
        key is machine state. Resolving the partner env var and the stored key
        together — as one `find_api_key` call does — lets the stored key win over
        the OTHER env var, and the run then authenticates as, and bills, an
        account the caller did not choose."""
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "invocation-key")
        from comfy_cli.auth import store as auth_store
        from comfy_cli.target import CLOUD_API_KEY_PROVIDER

        record = MagicMock()
        record.key = "stored-key"
        monkeypatch.setattr(auth_store, "get", lambda name: record if name == CLOUD_API_KEY_PROVIDER else None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "invocation-key")

    def test_the_stored_key_is_used_when_no_env_var_is_set(self, monkeypatch: pytest.MonkeyPatch):
        from comfy_cli.auth import store as auth_store
        from comfy_cli.target import CLOUD_API_KEY_PROVIDER

        record = MagicMock()
        record.key = "stored-key"
        monkeypatch.setattr(auth_store, "get", lambda name: record if name == CLOUD_API_KEY_PROVIDER else None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "stored-key")

    def test_a_whitespace_only_cloud_key_is_absent_not_a_credential(self, monkeypatch: pytest.MonkeyPatch):
        """``find_api_key(purpose="cloud")`` passes ambient values verbatim, so
        padding would otherwise reach a partner header."""
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "   ")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() is None

    def test_uses_env_var_when_no_session(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "env-key-123")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "env-key-123")

    def test_falls_back_to_stored_provider_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        from comfy_cli.auth import store as auth_store
        from comfy_cli.target import CLOUD_API_KEY_PROVIDER

        record = MagicMock()
        record.key = "stored-key-456"
        monkeypatch.setattr(
            auth_store,
            "get",
            lambda name: record if name == CLOUD_API_KEY_PROVIDER else None,
        )
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "stored-key-456")

    def test_refreshes_and_uses_oauth_token(self, monkeypatch: pytest.MonkeyPatch):
        """A signed-in user whose access token lapsed gets a REFRESHED token
        here — the whole point of the refresh fix — rather than being skipped and
        hitting ``partner_node_requires_credential``."""
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        from comfy_cli.auth import store as auth_store
        from comfy_cli.cloud import oauth

        # ensure_fresh_session refreshes the lapsed token and returns a fresh,
        # non-expired session carrying the NEW access token.
        refreshed = MagicMock()
        refreshed.is_expired.return_value = False
        refreshed.access_token = "refreshed-bearer-789"
        refreshed.base_url = "https://cloud.comfy.org"
        monkeypatch.setattr(auth_store, "get", lambda _: None)
        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **kw: refreshed)
        assert _resolve_partner_credential() == ("auth_token_comfy_org", "refreshed-bearer-789")

    def test_passes_allow_clear_false_to_refresh(self, monkeypatch: pytest.MonkeyPatch):
        """This best-effort injector must NEVER clear the shared session on a
        fatal refresh: it refreshes with ``allow_clear=False``."""
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        from comfy_cli.auth import store as auth_store
        from comfy_cli.cloud import oauth

        seen: dict = {}

        def _refresh(**kw):
            seen.update(kw)
            return None

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        monkeypatch.setattr(oauth, "ensure_fresh_session", _refresh)
        _resolve_partner_credential()
        assert seen.get("allow_clear") is False

    def test_returns_none_when_nothing_configured(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        self._no_session(monkeypatch)
        assert _resolve_partner_credential() is None

    def test_stale_session_from_transient_failure_falls_through(self, monkeypatch: pytest.MonkeyPatch):
        """A transient refresh failure returns the STALE (expired) session; it
        fails its own expiry check and the resolver falls through — unchanged
        from the earlier behavior on a network flake."""
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        from comfy_cli.auth import store as auth_store
        from comfy_cli.cloud import oauth

        stale = MagicMock()
        stale.is_expired.return_value = True
        stale.access_token = "stale"
        stale.base_url = "https://cloud.comfy.org"
        monkeypatch.setattr(auth_store, "get", lambda _: None)
        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **kw: stale)
        assert _resolve_partner_credential() is None

    def test_refresh_path_error_falls_through_to_env_key(self, monkeypatch: pytest.MonkeyPatch):
        """The refresh leg does network + file-locked persist; ``ensure_fresh_session``
        only swallows transient/timeout cases, so an unexpected ``OSError`` (lock
        acquire / token persist) would otherwise abort the run. This best-effort
        injector must catch it and still return the env/stored key network-free."""
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "env-key-fallback")
        from comfy_cli.auth import store as auth_store
        from comfy_cli.cloud import oauth

        def _boom(**kw):
            raise OSError("cannot acquire refresh lock")

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        # refresh=True raises; the network-free fallback reads the store as-is.
        monkeypatch.setattr(oauth, "ensure_fresh_session", _boom)
        monkeypatch.setattr(auth_store, "get_cloud_session", lambda: None)
        assert _resolve_partner_credential() == ("api_key_comfy_org", "env-key-fallback")


class TestExecutePartnerNodePreflight:
    """Submitting a partner-API workflow to a local server with no
    credentials must fail with the structured envelope error
    ``partner_node_requires_credential`` before /prompt is hit — not at
    execute time with an opaque "Unauthorized" string buried in
    /history."""

    PARTNER_WF = {
        "1": {"class_type": "Veo3VideoGenerationNode", "inputs": {"prompt": "x"}},
        "2": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0]}},
    }
    OBJECT_INFO = {
        "Veo3VideoGenerationNode": {
            "category": "partner/video/Veo",
            "output": ["VIDEO"],
            "output_name": ["VIDEO"],
        },
        "SaveVideo": {
            "category": "video",
            "output": [],
            "output_name": [],
            "output_node": True,
        },
    }

    def _wf_file(self, tmp_path):
        path = tmp_path / "partner.json"
        path.write_text(json.dumps(self.PARTNER_WF))
        return str(path)

    def test_refuses_when_no_credential(self, tmp_path, monkeypatch: pytest.MonkeyPatch):
        wf_file = self._wf_file(tmp_path)
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)

        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        monkeypatch.setattr(auth_store, "get_cloud_session", lambda: None)

        renderer_errors = []
        from comfy_cli.output.renderer import Renderer

        original_error = Renderer.error

        def capture_error(self, *, code, message, hint=None, details=None, exit_code=1):
            renderer_errors.append({"code": code, "message": message, "hint": hint, "details": details})
            return original_error(self, code=code, message=message, hint=hint, details=details, exit_code=exit_code)

        monkeypatch.setattr(Renderer, "error", capture_error)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                # allow_spend=True: consent is granted, so the spend gate is a
                # no-op and we reach the credential-resolution path under test.
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)
            assert exc_info.value.exit_code == 1
            # /prompt must NOT be hit — refuse pre-submit.
            MockExec.assert_not_called()

        codes = [e["code"] for e in renderer_errors]
        assert "partner_node_requires_credential" in codes, f"got error codes: {codes}"
        err = next(e for e in renderer_errors if e["code"] == "partner_node_requires_credential")
        assert "Veo3VideoGenerationNode" in (err["details"] or {}).get("partner_nodes", [])

    def test_proceeds_and_injects_credential_when_available(self, tmp_path, monkeypatch: pytest.MonkeyPatch):
        """With creds available, the local submit injects them into
        ``extra_data`` so the partner-API node can call out — same as the
        cloud route does. Closes the silent-failure loop."""
        wf_file = self._wf_file(tmp_path)
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "test-key-abc")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            # allow_spend=True: consent granted, so the spend gate is a no-op
            # and the credential is resolved + injected as before.
            execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

            # WorkflowExecution receives the credential via the
            # ``extra_data`` constructor kwarg.
            kwargs = MockExec.call_args.kwargs
            extra = kwargs.get("extra_data") or {}
            assert extra.get("api_key_comfy_org") == "test-key-abc"

    @pytest.mark.parametrize(
        ("host", "partner_node_token"),
        [("127.0.0.1", True), ("localhost", True), ("[::1]", True), ("10.0.0.5", False), ("gpu-box.lan", False)],
    )
    def test_only_a_loopback_comfyui_gets_a_partner_node_token(self, tmp_path, host, partner_node_token):
        wf_file = self._wf_file(tmp_path)
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch(
                "comfy_cli.command.run._resolve_partner_credential",
                return_value=("auth_token_comfy_org", "partner-node-token"),
            ) as MockCred,
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(wf_file, host=host, port=8188, wait=True, timeout=30, allow_spend=True)

        MockCred.assert_called_once_with(partner_node_token=partner_node_token)
        assert MockExec.call_args.kwargs["extra_data"] == {"auth_token_comfy_org": "partner-node-token"}

    @pytest.mark.parametrize(("host", "resolves"), [("127.0.0.1", True), ("10.0.0.5", False)])
    def test_bundled_list_detection_sends_credential_only_to_loopback(self, tmp_path, host, resolves):
        """With no catalog, a detection comes from the bundled name list alone.
        It still gates spend, but must not ship the user's credential to a
        non-loopback host over plain http."""
        from comfy_cli.command.run.preflight import _static_partner_class_types

        paid = sorted(_static_partner_class_types())[0]
        path = tmp_path / "bundled.json"
        path.write_text(json.dumps({"1": {"class_type": paid, "inputs": {}}}))
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value={}),
            patch(
                "comfy_cli.command.run._resolve_partner_credential",
                return_value=("auth_token_comfy_org", "tok"),
            ) as MockCred,
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(str(path), host=host, port=8188, wait=True, timeout=30, allow_spend=True)

        assert MockCred.called is resolves
        extra = MockExec.call_args.kwargs.get("extra_data")
        if resolves:
            assert extra == {"auth_token_comfy_org": "tok"}
        else:
            assert not extra

    def test_non_partner_workflow_skips_preflight(self, workflow_file, monkeypatch):
        """The preflight must not gate ordinary workflows. ``_fetch_object_info``
        is allowed to be skipped when no partner nodes are present (or
        called but the workflow has no api-node class types)."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch(
                "comfy_cli.command.run._fetch_object_info",
                return_value={
                    "EmptyLatentImage": {"category": "latent", "output": ["LATENT"], "output_name": ["LATENT"]},
                    "PreviewAny": {"category": "image", "output": [], "output_name": [], "output_node": True},
                },
            ),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            MockExec.assert_called_once()


class TestPartnerNodesDetectedTelemetry:
    """Partner-node detection runs on every local `comfy run`; this is the
    telemetry that makes partner-API usage measurable. It fires whenever the
    workflow has partner nodes — including runs that are then rejected for a
    missing credential, which is exactly the funnel the metric is for."""

    PARTNER_WF = {
        "1": {"class_type": "SomePartnerNode", "inputs": {"prompt": "x"}},
        "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
    }
    # The authoritative signal is `api_node: true` (category prefix is a fallback).
    OBJECT_INFO = {
        "SomePartnerNode": {
            "category": "image",
            "api_node": True,
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
        },
        "PreviewAny": {"category": "image", "output": [], "output_name": [], "output_node": True},
    }

    def _wf_file(self, tmp_path, workflow=None):
        path = tmp_path / "partner-telemetry.json"
        path.write_text(json.dumps(self.PARTNER_WF if workflow is None else workflow))
        return str(path)

    @staticmethod
    def _partner_events(mock_track):
        """Props of every ``partner_nodes_detected`` call on the mock."""
        return [
            call.args[1] for call in mock_track.call_args_list if call.args and call.args[0] == "partner_nodes_detected"
        ]

    def _no_credentials(self, monkeypatch):
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)
        monkeypatch.setattr(auth_store, "get_cloud_session", lambda: None)

    def test_fires_with_credential_present_when_api_key_supplied(self, tmp_path, monkeypatch):
        wf_file = self._wf_file(tmp_path)
        self._no_credentials(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, api_key="k", allow_spend=True)

        events = self._partner_events(mock_track)
        assert len(events) == 1
        assert events[0] == {
            "partner_nodes": ["SomePartnerNode"],
            "partner_node_count": 1,
            "where": "local",
            "credential_present": True,
        }

    def test_fires_with_credential_present_when_env_key_available(self, tmp_path, monkeypatch):
        wf_file = self._wf_file(tmp_path)
        monkeypatch.setenv("COMFY_CLOUD_API_KEY", "test-key-abc")
        from comfy_cli.auth import store as auth_store

        monkeypatch.setattr(auth_store, "get", lambda _: None)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        events = self._partner_events(mock_track)
        assert len(events) == 1
        assert events[0]["credential_present"] is True
        assert events[0]["partner_nodes"] == ["SomePartnerNode"]

    def test_does_not_fire_for_partner_free_workflow(self, workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch(
                "comfy_cli.command.run._fetch_object_info",
                return_value={
                    "EmptyLatentImage": {"category": "latent", "output": ["LATENT"], "output_name": ["LATENT"]},
                    "PreviewAny": {"category": "image", "output": [], "output_name": [], "output_node": True},
                },
            ),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)

        assert self._partner_events(mock_track) == []

    def test_fires_even_when_run_is_rejected_for_missing_credential(self, tmp_path, monkeypatch):
        """The rejected-for-missing-credential funnel is what this metric is
        for — the event must precede the error branch, with
        ``credential_present: False`` marking those runs."""
        wf_file = self._wf_file(tmp_path)
        self._no_credentials(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)
            assert exc_info.value.exit_code == 1
            MockExec.assert_not_called()

        events = self._partner_events(mock_track)
        assert len(events) == 1
        assert events[0]["credential_present"] is False
        assert events[0]["partner_node_count"] == 1

    def test_does_not_fire_when_the_spend_gate_refuses(self, tmp_path, monkeypatch):
        """Documents the one funnel this event does NOT cover: the spend
        gate refuses before any credential resolution (so a refusal never
        triggers a network OAuth refresh), and ``credential_present`` depends on
        that resolution — so a run declined for lack of ``--allow-spend`` emits
        nothing. That funnel needs its own event, not an early resolve here."""
        wf_file = self._wf_file(tmp_path)
        self._no_credentials(monkeypatch)
        monkeypatch.setattr("comfy_cli.command.run.sys.stdin.isatty", lambda: False, raising=False)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run._resolve_partner_credential") as MockCred,
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            MockCred.assert_not_called()

        assert self._partner_events(mock_track) == []

    def test_partner_nodes_list_is_capped_but_count_is_exact(self, tmp_path, monkeypatch):
        """A pathological graph must not ship an unbounded property; the count
        stays exact so the cap never distorts the metric."""
        workflow = {str(i): {"class_type": f"PartnerNode{i:02d}", "inputs": {}} for i in range(30)}
        object_info = {f"PartnerNode{i:02d}": {"category": "image", "api_node": True} for i in range(30)}
        wf_file = self._wf_file(tmp_path, workflow)
        self._no_credentials(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=object_info),
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        events = self._partner_events(mock_track)
        assert len(events) == 1
        assert events[0]["partner_node_count"] == 30
        assert events[0]["partner_nodes"] == [f"PartnerNode{i:02d}" for i in range(20)]

    def test_each_node_name_is_truncated_not_just_the_list(self, tmp_path, monkeypatch):
        """The element cap alone doesn't bound the payload: class_type strings
        come verbatim from untrusted workflow JSON, so a single multi-megabyte
        name would still ship whole. Each name is capped too."""
        huge = "A" * 5000
        workflow = {"1": {"class_type": huge, "inputs": {}}}
        object_info = {huge: {"category": "image", "api_node": True}}
        wf_file = self._wf_file(tmp_path, workflow)
        self._no_credentials(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=object_info),
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        events = self._partner_events(mock_track)
        assert len(events) == 1
        (shipped,) = events[0]["partner_nodes"]
        assert shipped == "A" * _TELEMETRY_NODE_NAME_MAX_LEN
        assert events[0]["partner_node_count"] == 1

    def test_missing_credential_error_truncates_a_huge_node_list(self, tmp_path, monkeypatch):
        """The prose error echoes the node names; a graph with hundreds of
        partner nodes must not render an unbounded wall of text. `details` is
        bounded the same way — `error_panel` prints it as key=value rows right
        under the message in pretty mode, so capping only the prose would bound
        nothing. `partner_node_count` carries the exact total instead."""
        workflow = {str(i): {"class_type": f"PartnerNode{i:02d}", "inputs": {}} for i in range(30)}
        object_info = {f"PartnerNode{i:02d}": {"category": "image", "api_node": True} for i in range(30)}
        wf_file = self._wf_file(tmp_path, workflow)
        self._no_credentials(monkeypatch)

        errors = []
        from comfy_cli.output.renderer import Renderer

        original_error = Renderer.error

        def capture_error(self, *, code, message, hint=None, details=None, exit_code=1):
            errors.append({"code": code, "message": message, "details": details})
            return original_error(self, code=code, message=message, hint=hint, details=details, exit_code=exit_code)

        monkeypatch.setattr(Renderer, "error", capture_error)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=object_info),
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event"),
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        err = next(e for e in errors if e["code"] == "partner_node_requires_credential")
        assert "PartnerNode00" in err["message"]
        assert "and 10 more" in err["message"]
        assert "PartnerNode29" not in err["message"]
        # The structured field is bounded identically, with the exact total
        # alongside it so no information is actually lost.
        assert err["details"]["partner_nodes"] == [f"PartnerNode{i:02d}" for i in range(20)]
        assert err["details"]["partner_node_count"] == 30

    def test_names_are_deduplicated_after_truncation_not_before(self, tmp_path, monkeypatch):
        """Truncating to 64 chars can collapse two distinct class_types that
        share a prefix into the same string. De-duplicating before the cap (the
        order `_detect_partner_nodes` gives us) would then list one name twice
        while the count called them distinct."""
        prefix = "P" * _TELEMETRY_NODE_NAME_MAX_LEN
        names = [prefix + "alpha", prefix + "beta"]
        workflow = {str(i): {"class_type": n, "inputs": {}} for i, n in enumerate(names)}
        object_info = {n: {"category": "image", "api_node": True} for n in names}
        wf_file = self._wf_file(tmp_path, workflow)
        self._no_credentials(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=object_info),
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        events = self._partner_events(mock_track)
        assert len(events) == 1
        # Both truncate to the same string — it appears once, not twice.
        assert events[0]["partner_nodes"] == [prefix]
        # The count is over the real class_types, so it still says two.
        assert events[0]["partner_node_count"] == 2

    def test_prefix_collisions_do_not_burn_output_slots(self, tmp_path, monkeypatch):
        """Slicing the first 20 names up front would let a run of prefix-colliding
        names consume the cap and silently drop later, genuinely distinct ones.
        The cap is on DISTINCT truncated names, so all 20 slots carry signal."""
        prefix = "C" * _TELEMETRY_NODE_NAME_MAX_LEN
        # 25 names collapsing to one, then 20 distinct short ones.
        names = [f"{prefix}{i:02d}" for i in range(25)] + [f"Distinct{i:02d}" for i in range(20)]
        workflow = {str(i): {"class_type": n, "inputs": {}} for i, n in enumerate(names)}
        object_info = {n: {"category": "image", "api_node": True} for n in names}
        wf_file = self._wf_file(tmp_path, workflow)
        self._no_credentials(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=object_info),
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event") as mock_track,
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        shipped = self._partner_events(mock_track)[0]["partner_nodes"]
        assert len(shipped) == 20
        assert len(set(shipped)) == 20
        # The collapsed prefix takes exactly one slot; the other 19 are distinct
        # names that a naive `names[:20]` slice would have thrown away.
        assert shipped.count(prefix) == 1

    def test_overflow_suffix_counts_only_what_the_cap_omitted(self, tmp_path, monkeypatch):
        """`and N more` must not conflate entries dropped by the 20-item cap with
        entries collapsed by de-duplication — with 20 or fewer nodes sharing a
        prefix, nothing was omitted, so promising more nodes would be a lie."""
        prefix = "D" * _TELEMETRY_NODE_NAME_MAX_LEN
        names = [f"{prefix}{i:02d}" for i in range(5)]
        workflow = {str(i): {"class_type": n, "inputs": {}} for i, n in enumerate(names)}
        object_info = {n: {"category": "image", "api_node": True} for n in names}
        wf_file = self._wf_file(tmp_path, workflow)
        self._no_credentials(monkeypatch)

        errors = []
        from comfy_cli.output.renderer import Renderer

        original_error = Renderer.error

        def capture_error(self, *, code, message, hint=None, details=None, exit_code=1):
            errors.append({"code": code, "message": message, "details": details})
            return original_error(self, code=code, message=message, hint=hint, details=details, exit_code=exit_code)

        monkeypatch.setattr(Renderer, "error", capture_error)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=object_info),
            patch("comfy_cli.command.run.WorkflowExecution"),
            patch("comfy_cli.tracking.track_event"),
        ):
            with pytest.raises(typer.Exit):
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, allow_spend=True)

        err = next(e for e in errors if e["code"] == "partner_node_requires_credential")
        assert "more" not in err["message"]
        assert err["details"]["partner_nodes"] == [prefix]
        assert err["details"]["partner_node_count"] == 5


class TestExecuteSpendGate:
    """`comfy run` gates partner-API (paid) workflows on `--allow-spend`,
    mirroring `comfy run-template`'s spend gate. A partner-node
    workflow must not silently spend Comfy credits: machine mode fails closed
    with `spend_consent_required`; a TTY prompts; consent (flag or "yes") lets
    the run proceed to the credential path unchanged. Partner-free workflows
    are byte-identical (no gate)."""

    PARTNER_WF = {
        "1": {"class_type": "Veo3VideoGenerationNode", "inputs": {"prompt": "x"}},
        "2": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0]}},
    }
    OBJECT_INFO = {
        "Veo3VideoGenerationNode": {
            "category": "partner/video/Veo",
            "output": ["VIDEO"],
            "output_name": ["VIDEO"],
        },
        "SaveVideo": {"category": "video", "output": [], "output_name": [], "output_node": True},
    }

    def _wf_file(self, tmp_path):
        path = tmp_path / "partner.json"
        path.write_text(json.dumps(self.PARTNER_WF))
        return str(path)

    def _capture_errors(self, monkeypatch):
        """Patch Renderer.error to record every emitted code/details."""
        errors = []
        from comfy_cli.output.renderer import Renderer

        original_error = Renderer.error

        def capture_error(self, *, code, message, hint=None, details=None, exit_code=1):
            errors.append({"code": code, "message": message, "details": details})
            return original_error(self, code=code, message=message, hint=hint, details=details, exit_code=exit_code)

        monkeypatch.setattr(Renderer, "error", capture_error)
        return errors

    def test_paid_node_machine_mode_fails_closed_without_flag(self, tmp_path, monkeypatch):
        """No `--allow-spend`, non-TTY: exit 1, `spend_consent_required`,
        `partner_nodes` in details, and /prompt never hit."""
        wf_file = self._wf_file(tmp_path)
        monkeypatch.setattr("comfy_cli.command.run.sys.stdin.isatty", lambda: False, raising=False)
        errors = self._capture_errors(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run._resolve_partner_credential") as MockCred,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            assert exc_info.value.exit_code == 1
            # Nothing submitted, and the gate fired BEFORE credential resolution
            # (no network OAuth refresh on a refusal).
            MockExec.assert_not_called()
            MockCred.assert_not_called()

        assert errors and errors[0]["code"] == "spend_consent_required"
        assert "Veo3VideoGenerationNode" in (errors[0]["details"] or {}).get("partner_nodes", [])

    def test_paid_node_with_allow_spend_proceeds(self, tmp_path, monkeypatch):
        """`--allow-spend` skips the gate and reaches submission unchanged."""
        wf_file = self._wf_file(tmp_path)
        errors = self._capture_errors(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run._resolve_partner_credential", return_value=None),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            # A stored api_key means the missing-credential path is satisfied,
            # so the run submits.
            execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, api_key="k", allow_spend=True)
            MockExec.assert_called_once()

        assert not any(e["code"] == "spend_consent_required" for e in errors)

    def test_no_paid_nodes_never_gates(self, workflow_file, monkeypatch):
        """A partner-free workflow submits with no gate, flag or not."""
        errors = self._capture_errors(monkeypatch)
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch(
                "comfy_cli.command.run._fetch_object_info",
                return_value={
                    "EmptyLatentImage": {"category": "latent", "output": ["LATENT"], "output_name": ["LATENT"]},
                    "PreviewAny": {"category": "image", "output": [], "output_name": [], "output_node": True},
                },
            ),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            MockExec.assert_called_once()
        assert not any(e["code"] == "spend_consent_required" for e in errors)

    def test_tty_confirm_declined_blocks(self, tmp_path, monkeypatch):
        """Pretty + TTY: a declined confirm blocks with `spend_consent_required`
        and submits nothing."""
        wf_file = self._wf_file(tmp_path)
        from comfy_cli.output.renderer import Renderer

        monkeypatch.setattr(Renderer, "is_pretty", lambda self: True)
        monkeypatch.setattr("comfy_cli.command.run.sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("typer.confirm", lambda *a, **k: False)
        errors = self._capture_errors(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run._resolve_partner_credential") as MockCred,
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            assert exc_info.value.exit_code == 1
            MockExec.assert_not_called()
            MockCred.assert_not_called()

        assert any(e["code"] == "spend_consent_required" for e in errors)

    def test_tty_confirm_accepted_proceeds(self, tmp_path, monkeypatch):
        """Pretty + TTY: an accepted confirm proceeds to submission."""
        wf_file = self._wf_file(tmp_path)
        from comfy_cli.output.renderer import Renderer

        monkeypatch.setattr(Renderer, "is_pretty", lambda self: True)
        monkeypatch.setattr("comfy_cli.command.run.sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("typer.confirm", lambda *a, **k: True)
        errors = self._capture_errors(monkeypatch)

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run._resolve_partner_credential", return_value=None),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(wf_file, host="127.0.0.1", port=8188, wait=True, timeout=30, api_key="k")
            MockExec.assert_called_once()

        assert not any(e["code"] == "spend_consent_required" for e in errors)


class TestSpendGateStdinAndMarkup:
    """Robustness of the interactive spend prompt: a missing/closed
    stdin must fall through to the fail-closed machine-mode error rather than
    crash, and partner class_type names must not be interpreted as Rich markup."""

    PARTNER_NODES = ["Veo3VideoGenerationNode"]

    def _capture_errors(self, monkeypatch):
        errors = []
        from comfy_cli.output.renderer import Renderer

        original_error = Renderer.error

        def capture_error(self, *, code, message, hint=None, details=None, exit_code=1):
            errors.append({"code": code, "message": message, "details": details})
            return original_error(self, code=code, message=message, hint=hint, details=details, exit_code=exit_code)

        monkeypatch.setattr(Renderer, "error", capture_error)
        return errors

    def test_stdin_none_is_non_interactive(self, monkeypatch):
        """`sys.stdin is None` (detached/pythonw) → non-interactive, no crash."""
        from comfy_cli.command.run import _stdin_is_interactive

        monkeypatch.setattr("comfy_cli.command.run.sys.stdin", None)
        assert _stdin_is_interactive() is False

    def test_stdin_closed_is_non_interactive(self, monkeypatch):
        """A closed stdin raises ValueError on `.isatty()` → non-interactive."""
        from comfy_cli.command.run import _stdin_is_interactive

        closed = io.StringIO()
        closed.close()
        monkeypatch.setattr("comfy_cli.command.run.sys.stdin", closed)
        assert _stdin_is_interactive() is False

    def test_pretty_with_dead_stdin_fails_closed_not_crash(self, monkeypatch):
        """Pretty renderer + None stdin: the gate must emit the fail-closed
        machine-mode error and Exit(1), never an uncontrolled AttributeError."""
        from comfy_cli.command.run import _spend_gate
        from comfy_cli.output.renderer import Renderer

        monkeypatch.setattr(Renderer, "is_pretty", lambda self: True)
        monkeypatch.setattr("comfy_cli.command.run.sys.stdin", None)
        errors = self._capture_errors(monkeypatch)
        renderer = Renderer()

        with pytest.raises(typer.Exit) as exc_info:
            _spend_gate(renderer, self.PARTNER_NODES, False, details={"partner_nodes": self.PARTNER_NODES})
        assert exc_info.value.exit_code == 1
        assert any(e["code"] == "spend_consent_required" for e in errors)

    def test_markup_in_node_name_does_not_crash_confirm(self, monkeypatch):
        """A class_type containing Rich markup like `[bold]` must be escaped,
        not parsed — the interactive confirm renders without MarkupError."""
        from comfy_cli.command.run import _spend_gate
        from comfy_cli.output.renderer import Renderer

        monkeypatch.setattr(Renderer, "is_pretty", lambda self: True)
        monkeypatch.setattr("comfy_cli.command.run._stdin_is_interactive", lambda: True)
        # Accept the prompt so the gate returns cleanly; the point is the render
        # of the warning line above the prompt must not raise.
        monkeypatch.setattr("typer.confirm", lambda *a, **k: True)
        renderer = Renderer()

        # Should not raise (MarkupError/StyleSyntaxError) despite the `[bold]`.
        _spend_gate(renderer, ["Evil[bold]Node"], False, details={"partner_nodes": ["Evil[bold]Node"]})


class TestExecuteUiWorkflow:
    @pytest.fixture(autouse=True)
    def local_preflight_catalog(self, monkeypatch):
        """Validate against the complete conversion fixture without a live server."""
        from copy import deepcopy

        def target_catalog(host, port):
            assert (host, port) == ("127.0.0.1", 8188)
            return deepcopy(self.OBJECT_INFO)

        monkeypatch.setattr("comfy_cli.command.run._fetch_object_info", target_catalog)

        def unexpected_catalog_request(*args, **kwargs):
            pytest.fail("unexpected real catalog request; mock the specific object_info transport")

        monkeypatch.setattr("comfy_cli.http._PLAIN_OPENER.open", unexpected_catalog_request)
        monkeypatch.setattr("comfy_cli.cql.engine._load_from_target", unexpected_catalog_request)

    # The conversion success fixture must also be an executable graph:
    # PreviewImage consumes IMAGE, not an EmptyLatentImage's LATENT output.
    UI = {
        "nodes": [
            {
                "id": 1,
                "type": "EmptyImage",
                "inputs": [],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [10]}],
                "widgets_values": [512, 512, 1, 0],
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
        "PreviewImage": {
            "input": {"required": {"images": ["IMAGE"]}},
            "input_order": {"required": ["images"]},
            "output": [],
            "output_name": [],
            "output_node": True,
            "display_name": "Preview Image",
        },
    }

    @pytest.fixture
    def ui_workflow_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(self.UI, f)
            f.flush()
            path = f.name
        yield path
        os.unlink(path)

    def test_ui_workflow_is_converted_then_executed(self, ui_workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=self.OBJECT_INFO) as mock_fetch,
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []

            execute(ui_workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)

            mock_fetch.assert_called_once()
            assert mock_fetch.call_args.args == ("127.0.0.1", 8188, 30)
            api_workflow = MockExec.call_args.args[0]
            assert set(api_workflow) == {"1", "2"}
            assert api_workflow["1"]["class_type"] == "EmptyImage"
            assert api_workflow["2"]["inputs"]["images"] == ["1", 0]
            mock_exec.queue.assert_called_once()

    def test_ui_workflow_exits_when_server_not_running(self, ui_workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=False),
            patch("comfy_cli.command.run.fetch_object_info") as mock_fetch,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute(ui_workflow_file, host="127.0.0.1", port=8188)
            assert exc_info.value.exit_code == 1
            mock_fetch.assert_not_called()

    def test_ui_workflow_exits_cleanly_on_unexpected_converter_crash(self, ui_workflow_file):
        # If the experimental converter crashes with an unexpected error, the
        # CLI should still exit with code 1 and a friendly message — not let a
        # Python traceback escape to the user.
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=self.OBJECT_INFO),
            patch(
                "comfy_cli.command.run.convert_ui_to_api",
                side_effect=RuntimeError("simulated converter bug"),
            ),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute(ui_workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30)
            assert exc_info.value.exit_code == 1
            MockExec.assert_not_called()

    def test_ui_workflow_plumbs_api_key_through_to_execution(self, ui_workflow_file):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=self.OBJECT_INFO) as mock_fetch,
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []

            execute(ui_workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30, api_key="sk-test")

            mock_fetch.assert_called_once()
            assert mock_fetch.call_args.args == ("127.0.0.1", 8188, 30)
            assert MockExec.call_args.kwargs["extra_data"]["api_key_comfy_org"] == "sk-test"

    def test_ui_workflow_run_carries_the_canvas_graph_as_extra_pnginfo(self, ui_workflow_file):
        """The editor's Queue button sends the canvas graph as
        ``extra_data.extra_pnginfo.workflow``; save nodes write it into the
        output file, which is what lets the file drag back as a workflow. A UI
        run from the CLI (how the Comfy agent submits) must send the same."""
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []

            execute(ui_workflow_file, host="127.0.0.1", port=8188, wait=True, timeout=30, api_key="sk-test")

            extra = MockExec.call_args.kwargs["extra_data"]
            assert extra["extra_pnginfo"] == {"workflow": self.UI}
            # The explicit key still rides alongside it.
            assert extra["api_key_comfy_org"] == "sk-test"

    def test_api_workflow_run_sends_no_extra_pnginfo(self, tmp_path):
        """An API-format input has no canvas graph to send."""
        path = tmp_path / "api.json"
        path.write_text(json.dumps({"1": {"class_type": "PreviewImage", "inputs": {}}}))
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run.fetch_object_info", return_value=self.OBJECT_INFO),
            patch("comfy_cli.command.run._preflight_validate"),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []

            execute(str(path), host="127.0.0.1", port=8188, wait=True, timeout=30)

            assert "extra_pnginfo" not in (MockExec.call_args.kwargs["extra_data"] or {})

    def test_ui_workflow_exits_when_conversion_yields_nothing(self):
        # All nodes are UI-only (Note/PrimitiveNode/Reroute/GetNode/SetNode) and
        # therefore stripped by the converter → execute() should bail before
        # ever instantiating WorkflowExecution.
        empty_ui = {
            "nodes": [
                {"id": 1, "type": "Note", "inputs": [], "outputs": [], "widgets_values": ["x"]},
                {"id": 2, "type": "Reroute", "inputs": [{"link": None}], "outputs": [{"links": []}]},
            ],
            "links": [],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(empty_ui, f)
            f.flush()
            path = f.name
        try:
            with (
                patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
                patch("comfy_cli.command.run.fetch_object_info", return_value=self.OBJECT_INFO),
                patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
            ):
                with pytest.raises(typer.Exit) as exc_info:
                    execute(path, host="127.0.0.1", port=8188, wait=True, timeout=30)
                assert exc_info.value.exit_code == 1
                MockExec.assert_not_called()
        finally:
            os.unlink(path)


class TestLanHostUsesPlainWs:
    """LAN hosts (non-loopback, plain HTTP) must connect over ws://, not wss://."""

    def test_lan_host_uses_plain_ws(self, monkeypatch):
        captured = {}
        fake_ws = MagicMock()
        fake_ws.connect.side_effect = lambda url, **kw: captured.setdefault("url", url)
        import comfy_cli.command.run as run_pkg

        monkeypatch.setattr(run_pkg, "WebSocket", lambda: fake_ws)

        ex = WorkflowExecution(
            workflow={},
            host="192.168.1.50",
            port=8188,
            verbose=False,
            progress=None,
            local_paths=None,
            timeout=5,
        )
        ex.connect()

        assert captured["url"].startswith("ws://192.168.1.50:8188/ws"), captured["url"]


class TestWildcardHostSubstitution:
    """0.0.0.0 is a wildcard bind that macOS/Windows clients can't connect to;
    execute() substitutes it with the canonical loopback so downstream uses
    (server probe, /prompt POST, emitted URLs) are portable."""

    def test_zero_zero_zero_zero_substituted_at_entry(self, workflow_file):
        captured = {}

        def fake_check(port, host, *args, **kwargs):
            captured["check_host"] = host
            return False  # short-circuits execute() with a clean exit

        with patch("comfy_cli.command.run.check_comfy_server_running", side_effect=fake_check):
            with pytest.raises(typer.Exit):
                execute(workflow_file, host="0.0.0.0", port=8188)
        assert captured["check_host"] == "127.0.0.1"

    def test_other_local_hosts_not_substituted(self, workflow_file):
        captured = {}

        def fake_check(port, host, *args, **kwargs):
            captured["check_host"] = host
            return False

        with patch("comfy_cli.command.run.check_comfy_server_running", side_effect=fake_check):
            with pytest.raises(typer.Exit):
                execute(workflow_file, host="localhost", port=8188)
        assert captured["check_host"] == "localhost"


# ---------------------------------------------------------------------------
# execute_cloud auto-convert
# ---------------------------------------------------------------------------


class TestExecuteCloudAutoConvert:
    """The cloud path used to bail with `cloud_ui_workflow_unsupported` on any
    frontend-format workflow. It now converts via convert_ui_to_api against the
    cached cloud object_info, mirroring the local path's behavior.
    """

    UI_WORKFLOW = {
        "nodes": [{"id": 1, "type": "KSampler", "inputs": [], "outputs": [], "widgets_values": []}],
        "links": [],
    }
    CONVERTED = {"1": {"class_type": "KSampler", "inputs": {"steps": 20}}}

    @pytest.fixture
    def ui_workflow_file(self, tmp_path):
        path = tmp_path / "ui.json"
        path.write_text(json.dumps(self.UI_WORKFLOW))
        return str(path)

    @pytest.fixture
    def fake_target(self):
        from comfy_cli.target import Target

        return Target(
            kind="cloud",
            base_url="https://cloud.example.com",
            path_prefix="/api",
            history_path="history_v2",
            jobs_path="jobs",
            api_key="test-api-key",
        )

    def test_ui_workflow_converts_and_submits(self, ui_workflow_file, fake_target):
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud

        # Wire the conversion path: object_info loader returns a non-empty dict,
        # convert_ui_to_api returns our pre-cooked API workflow, Client submits
        # successfully. The watcher subprocess is stubbed so the test doesn't
        # actually fork.
        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id="prompt-abc", number=1, node_errors={})

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.command.run.convert_ui_to_api", return_value=self.CONVERTED) as mock_convert,
            patch(
                "comfy_cli.cql.engine._load_from_target",
                # An output-node KSampler so preflight's no-outputs check passes
                # (the converter is mocked and ignores object_info anyway).
                return_value={"KSampler": {"output_node": True}},
            ),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
            patch("comfy_cli.command.run._spawn_watcher"),
        ):
            execute_cloud(ui_workflow_file, wait=False)

        # Convert was called against our UI workflow + the cloud object_info.
        assert mock_convert.called
        # The CONVERTED workflow was passed to the submit call — not the raw UI form.
        submitted_args, _ = mock_client.submit_prompt.call_args
        assert submitted_args[0] == self.CONVERTED

    def test_ui_workflow_submit_carries_the_canvas_graph_as_extra_pnginfo(self, ui_workflow_file, fake_target):
        """Cloud path: the API graph is what runs, and the UI graph it
        came from rides ``extra_data.extra_pnginfo.workflow`` like an editor run."""
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud

        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id="prompt-png", number=1, node_errors={})

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.command.run.convert_ui_to_api", return_value=self.CONVERTED),
            patch("comfy_cli.cql.engine._load_from_target", return_value={"KSampler": {"output_node": True}}),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
            patch("comfy_cli.command.run._spawn_watcher"),
        ):
            execute_cloud(ui_workflow_file, wait=False)

        submitted_args, submitted_kwargs = mock_client.submit_prompt.call_args
        assert submitted_args[0] == self.CONVERTED
        assert submitted_kwargs["extra_data"] == {"extra_pnginfo": {"workflow": self.UI_WORKFLOW}}

    def test_ui_workflow_conversion_honors_object_info_file_env(
        self, ui_workflow_file, fake_target, tmp_path, monkeypatch
    ):
        """Both cloud object_info loads on this path (UI→API conversion, then
        preflight-validate) are routed through resilient_load_object_info, so
        COMFY_OBJECT_INFO_FILE — a pre-warmed/baked catalog an agent host
        provides — must be read with NO live /object_info fetch at all."""
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud

        dump_path = tmp_path / "object_info.json"
        # `output_node: True`: preflight now rejects a prompt with zero output
        # nodes (prompt_no_outputs), and this fixture is about the catalog SOURCE,
        # not about validation — so give the catalog an output node.
        dump_path.write_text(json.dumps({"KSampler": {"output_node": True}}))
        monkeypatch.setenv("COMFY_OBJECT_INFO_FILE", str(dump_path))

        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id="prompt-env", number=1, node_errors={})

        def _network_fetch_should_not_run(**_kwargs):
            raise AssertionError("network object_info fetch should not run with COMFY_OBJECT_INFO_FILE set")

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.command.run.convert_ui_to_api", return_value=self.CONVERTED) as mock_convert,
            patch("comfy_cli.cql.engine._load_from_target", side_effect=_network_fetch_should_not_run),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
            patch("comfy_cli.command.run._spawn_watcher"),
        ):
            execute_cloud(ui_workflow_file, wait=False)

        assert mock_convert.called
        submitted_args, _ = mock_client.submit_prompt.call_args
        assert submitted_args[0] == self.CONVERTED

    def test_ui_workflow_conversion_failure_surfaces_conversion_error(self, ui_workflow_file, fake_target):
        from comfy_cli.command.run import execute_cloud
        from comfy_cli.workflow_to_api import WorkflowConversionError

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch(
                "comfy_cli.cql.engine._load_from_target",
                return_value={"KSampler": {}},
            ),
            patch(
                "comfy_cli.command.run.convert_ui_to_api",
                side_effect=WorkflowConversionError("missing required field"),
            ),
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute_cloud(ui_workflow_file, wait=False)
            assert exc_info.value.exit_code == 1

    def test_ui_workflow_no_object_info_surfaces_cql_no_graph(self, ui_workflow_file, fake_target):
        from comfy_cli.command.run import execute_cloud

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch(
                "comfy_cli.cql.engine._load_from_target",
                side_effect=RuntimeError("no cache and no live server"),
            ),
        ):
            with pytest.raises(typer.Exit) as exc_info:
                execute_cloud(ui_workflow_file, wait=False)
            assert exc_info.value.exit_code == 1


class TestExecuteCloudSpendGate:
    """The cloud submit also bills partner-API nodes server-side, so the same
    consent gate applies there. Detection is fail-open (empty cloud
    object_info → no gate), and the gate fires before cloud auth/submit."""

    PARTNER_WF = {"1": {"class_type": "Veo3VideoGenerationNode", "inputs": {"prompt": "x"}}}
    CLOUD_OI = {
        "Veo3VideoGenerationNode": {"category": "partner/video/Veo", "output": ["VIDEO"], "output_name": ["VIDEO"]}
    }

    def _wf(self, tmp_path):
        p = tmp_path / "cloud_partner.json"
        p.write_text(json.dumps(self.PARTNER_WF))
        return str(p)

    def test_cloud_partner_node_machine_mode_fails_closed(self, tmp_path, monkeypatch):
        from comfy_cli.command.run import execute_cloud

        monkeypatch.setattr("comfy_cli.command.run.sys.stdin.isatty", lambda: False, raising=False)
        with (
            patch("comfy_cli.cql.engine._load_from_target", return_value=self.CLOUD_OI),
            patch("comfy_cli.command.run._preflight_validate"),
            patch("comfy_cli.target.resolve_target") as mock_target,
            patch("comfy_cli.comfy_client.Client") as MockClient,
        ):
            with pytest.raises(typer.Exit) as exc:
                execute_cloud(self._wf(tmp_path), wait=False)
            assert exc.value.exit_code == 1
            # The gate fires before cloud auth/submit.
            mock_target.assert_not_called()
            MockClient.assert_not_called()

    def test_cloud_spend_gate_fires_before_the_library_lookup(self, tmp_path, monkeypatch):
        # Preflight may look a refused model up in the workspace's library, which
        # resolves a cloud credential; the spend gate must refuse before that.
        from comfy_cli.command.run import execute_cloud

        monkeypatch.setattr("comfy_cli.command.run.sys.stdin.isatty", lambda: False, raising=False)
        with (
            patch("comfy_cli.cql.engine._load_from_target", return_value=self.CLOUD_OI),
            patch("comfy_cli.command.run._preflight_validate") as preflight,
            patch("comfy_cli.cloud_own_models.for_cloud") as for_cloud,
            patch("comfy_cli.target.resolve_target") as mock_target,
        ):
            with pytest.raises(typer.Exit) as exc:
                execute_cloud(self._wf(tmp_path), wait=False)
            assert exc.value.exit_code == 1
            preflight.assert_not_called()
            for_cloud.assert_not_called()
            mock_target.assert_not_called()

    def test_cloud_partner_node_allow_spend_proceeds(self, tmp_path):
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud
        from comfy_cli.target import Target

        target = Target(
            kind="cloud",
            base_url="https://cloud.example.com",
            path_prefix="/api",
            history_path="history_v2",
            jobs_path="jobs",
            api_key="k",
        )
        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id="p1", number=1, node_errors={})
        with (
            patch("comfy_cli.cql.engine._load_from_target", return_value=self.CLOUD_OI),
            patch("comfy_cli.command.run._preflight_validate"),
            patch("comfy_cli.target.resolve_target", return_value=target),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
            patch("comfy_cli.command.run._spawn_watcher"),
        ):
            execute_cloud(self._wf(tmp_path), wait=False, allow_spend=True)
        assert mock_client.submit_prompt.called


# ---------------------------------------------------------------------------
# execute_cloud --wait terminal handling
# ---------------------------------------------------------------------------


class TestExecuteCloudWait:
    """The --wait success path: the final cloud history record is stashed on
    the state file (state.record) so downstream consumers (grouped outputs,
    item-named downloads) don't need a second API call."""

    API_WORKFLOW = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    RECORD = {
        "status": {"completed": True, "status_str": "success"},
        "outputs": {
            "9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]},
            "12": {"videos": [{"filename": "v.mp4", "subfolder": "", "type": "output"}]},
        },
    }

    @pytest.fixture
    def api_workflow_file(self, tmp_path):
        path = tmp_path / "api.json"
        path.write_text(json.dumps(self.API_WORKFLOW))
        return str(path)

    @pytest.fixture
    def fake_target(self):
        from comfy_cli.target import Target

        return Target(
            kind="cloud",
            base_url="https://cloud.example.com",
            path_prefix="/api",
            history_path="history_v2",
            jobs_path="jobs",
            api_key="test-api-key",
        )

    def _client(self, fake_target, record=None):
        """A real Client (real extract_* helpers) with the network calls mocked."""
        from comfy_cli import comfy_client
        from comfy_cli.comfy_client import SubmitResult

        client = comfy_client.Client(fake_target)
        client.submit_prompt = MagicMock(return_value=SubmitResult(prompt_id="prompt-wait", number=1, node_errors={}))
        client.wait_for_completion = MagicMock(return_value=record or self.RECORD)
        client.get_job_status = MagicMock(return_value=None)
        return client

    def _run_wait(self, workflow_file, fake_target, client):
        from comfy_cli.command.run import execute_cloud

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=client),
        ):
            execute_cloud(workflow_file, wait=True, timeout=5)

    def test_wait_success_stashes_record_in_state_file(self, api_workflow_file, fake_target):
        from comfy_cli import jobs_state

        client = self._client(fake_target)
        self._run_wait(api_workflow_file, fake_target, client)

        state = jobs_state.read("prompt-wait")
        assert state is not None
        assert state.status == "completed"
        assert state.record == self.RECORD

    def _wait_envelope(self, workflow_file, fake_target, client, capsys):
        """Run --wait with an NDJSON renderer and return the final envelope."""
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        set_renderer(Renderer(mode=OutputMode.NDJSON, command="run"))
        self._run_wait(workflow_file, fake_target, client)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["type"] == "envelope"
        return envelope

    def test_wait_envelope_has_outputs_by_node(self, api_workflow_file, fake_target, capsys):
        client = self._client(fake_target)
        env = self._wait_envelope(api_workflow_file, fake_target, client, capsys)

        data = env["data"]
        url_a = "https://cloud.example.com/api/view?filename=a.png&subfolder=&type=output"
        url_v = "https://cloud.example.com/api/view?filename=v.mp4&subfolder=&type=output"
        assert data["outputs"] == [url_a, url_v]  # flat list untouched
        assert data["outputs_by_node"] == {"9": [url_a], "12": [url_v]}
        # No item_map on the state → key present, empty dict.
        assert data["outputs_by_item"] == {}

    def test_wait_envelope_groups_outputs_by_item_when_item_map_present(self, tmp_path, fake_target, capsys):
        # The real mechanism: compose embeds `_meta.items` in the compiled
        # workflow; run pops it at submit and stashes it on the state file.
        wf = dict(self.API_WORKFLOW)
        wf["_meta"] = {
            "schema": "compose/1",
            "blueprint": "/abs/story.yaml",
            "items": {
                "s1": {"nodes": ["1", "9"], "save_node": "9", "prefix": "outputs/s1"},
                "s2": {"nodes": ["12"], "save_node": "12", "prefix": "outputs/s2"},
            },
        }
        composed_file = tmp_path / "composed.json"
        composed_file.write_text(json.dumps(wf))

        client = self._client(fake_target)
        env = self._wait_envelope(str(composed_file), fake_target, client, capsys)

        url_a = "https://cloud.example.com/api/view?filename=a.png&subfolder=&type=output"
        url_v = "https://cloud.example.com/api/view?filename=v.mp4&subfolder=&type=output"
        assert env["data"]["outputs_by_item"] == {"s1": [url_a], "s2": [url_v]}

    @pytest.mark.parametrize(
        ("exc", "may_have_queued", "hint_part"),
        [
            (urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")), False, "nothing was sent"),
            (
                urllib.error.URLError(__import__("socket").gaierror(-2, "Name or service not known")),
                False,
                "nothing was sent",
            ),
            (TimeoutError("timed out"), True, "comfy jobs ls --where cloud"),
            (urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer")), True, "queued twice"),
            (__import__("http.client").client.IncompleteRead(b"{"), True, "queued twice"),
        ],
    )
    def test_submit_network_failure_is_connection_error_not_crash(
        self, api_workflow_file, fake_target, capsys, exc, may_have_queued, hint_part
    ):
        """Cloud unreachable at submit used to escape as `internal_error` with a
        traceback and "report as a comfy-cli bug". It is a network state: one
        envelope, and a hint that says whether re-running could queue a second
        paid job."""
        from comfy_cli import comfy_client
        from comfy_cli.command.run import execute_cloud
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        client = comfy_client.Client(fake_target)
        client.submit_prompt = MagicMock(side_effect=exc)

        set_renderer(Renderer(mode=OutputMode.NDJSON, command="run"))
        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=client),
        ):
            with pytest.raises(typer.Exit) as excinfo:
                execute_cloud(api_workflow_file, wait=False)

        assert excinfo.value.exit_code == 1
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is False
        assert envelope["error"]["code"] == "connection_error"
        assert envelope["error"]["details"]["may_have_queued"] is may_have_queued
        assert envelope["error"]["details"]["operation"] == "submit"
        assert hint_part in envelope["error"]["hint"]

    def test_submit_maybe_queued_hint_names_the_selected_project(self, api_workflow_file, fake_target, capsys):
        """A maybe-queued hint must look in the project the submit went to, or an
        accepted job in a non-default project is missed and queued again."""
        import dataclasses

        from comfy_cli import comfy_client
        from comfy_cli.command.run import execute_cloud
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        target = dataclasses.replace(fake_target, project_id="p-selected")
        client = comfy_client.Client(target)
        client.submit_prompt = MagicMock(side_effect=TimeoutError("timed out"))

        set_renderer(Renderer(mode=OutputMode.NDJSON, command="run"))
        with (
            patch("comfy_cli.target.resolve_target", return_value=target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=client),
        ):
            with pytest.raises(typer.Exit):
                execute_cloud(api_workflow_file, wait=False)

        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        hint = json.loads(lines[-1])["error"]["hint"]
        assert "comfy jobs ls --where cloud --cloud-project p-selected" in hint

    def test_wait_permanent_500_fails_with_cloud_http_error_after_budget(self, api_workflow_file, fake_target, capsys):
        """Transient 429/5xx mid-poll back off and retry (fennec friction #2);
        a PERMANENT 500 exhausts the poll budget and lands on the existing
        cloud_http_error path — never a traceback."""
        import typer

        from comfy_cli import comfy_client
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        client = comfy_client.Client(fake_target)
        client.submit_prompt = MagicMock(return_value=SubmitResult(prompt_id="prompt-500", number=1, node_errors={}))
        client.get_job_status = MagicMock(return_value=None)
        client.get_history = MagicMock(side_effect=comfy_client.HTTPError(500, "Internal Server Error"))

        set_renderer(Renderer(mode=OutputMode.NDJSON, command="run"))
        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=client),
            patch("comfy_cli.comfy_client.time.sleep"),
        ):
            with pytest.raises(typer.Exit) as excinfo:
                execute_cloud(api_workflow_file, wait=True, timeout=5)

        assert excinfo.value.exit_code == 1
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is False
        assert envelope["error"]["code"] == "cloud_http_error"
        # The poll budget was actually spent before giving up.
        assert client.get_history.call_count == comfy_client._MAX_POLL_FAILURES

    def _run_wait_on_job_statuses(self, workflow_file, fake_target, statuses, histories=(None,)):
        """Run --wait with a real wait loop over faked /jobs/<id> and history sequences.

        By default history never reports done, which is what cloud does for a
        job that fails before it executes. The last status and the last history
        record repeat for any later poll. Returns (exit code, client); a run
        that returns normally exits 0.
        """
        import itertools

        import typer

        from comfy_cli import comfy_client
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        client = comfy_client.Client(fake_target)
        client.submit_prompt = MagicMock(return_value=SubmitResult(prompt_id="prompt-ended", number=1, node_errors={}))
        client.get_history = MagicMock(side_effect=itertools.chain(histories, itertools.repeat(histories[-1])))
        client.get_job_status = MagicMock(side_effect=itertools.chain(statuses, itertools.repeat(statuses[-1])))

        # Each poll's sleep advances a fake clock, so a wait that misses the
        # terminal status reaches its silence deadline (cloud_timeout) quickly.
        clock = [1_000_000.0]

        def _sleep(seconds):
            clock[0] += seconds

        set_renderer(Renderer(mode=OutputMode.NDJSON, command="run"))
        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=client),
            patch("comfy_cli.comfy_client.time.sleep", side_effect=_sleep),
            patch("comfy_cli.comfy_client.time.time", side_effect=lambda: clock[0]),
        ):
            try:
                execute_cloud(workflow_file, wait=True, timeout=600)
            except typer.Exit as e:
                return e.exit_code, client
        return 0, client

    def test_wait_ends_on_failed_job_status_with_its_error(self, api_workflow_file, fake_target, capsys):
        """A job the jobs endpoint reports failed ends the wait at once with
        the job's error, instead of waiting out --timeout to cloud_timeout."""
        from comfy_cli import jobs_state

        failed = {
            "id": "prompt-ended",
            "status": "failed",
            "execution_error": {
                "node_id": "10",
                "node_type": "LoadImage",
                "exception_type": "ImageDownloadError",
                "exception_message": "Failed to download image missing.png",
                "traceback": ["frame 1", "frame 2", "frame 3"],
                "current_inputs": {"image": "missing.png"},
            },
        }
        exit_code, client = self._run_wait_on_job_statuses(
            api_workflow_file, fake_target, [{"id": "prompt-ended", "status": "pending"}, failed]
        )

        assert exit_code == 1
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is False
        assert envelope["error"]["code"] == "execution_error"
        assert envelope["error"]["message"] == "LoadImage (node 10): Failed to download image missing.png"
        details = envelope["error"]["details"]
        assert details["prompt_id"] == "prompt-ended"
        assert details["exception_type"] == "ImageDownloadError"
        assert details["node_id"] == "10"
        assert "current_inputs" not in details
        # Ended on the second poll, not after 600s of silence.
        assert client.get_job_status.call_count == 2
        state = jobs_state.read("prompt-ended")
        assert state.status == "error"
        assert state.error["code"] == "execution_error"

    def test_wait_on_completed_job_status_waits_for_the_done_history(self, api_workflow_file, fake_target, capsys):
        """`/jobs/<id>` can say completed while the history fetched in the same
        poll is still a running record. The wait must not end on that record:
        it would report success without the outputs."""
        from comfy_cli import jobs_state

        running = {"status": {"status_str": "running", "completed": False}, "outputs": {}}
        exit_code, client = self._run_wait_on_job_statuses(
            api_workflow_file,
            fake_target,
            [{"id": "prompt-ended", "status": "completed"}],
            histories=[running, running, self.RECORD],
        )

        assert exit_code == 0
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is True
        assert envelope["data"]["outputs_by_node"] == {
            "9": ["https://cloud.example.com/api/view?filename=a.png&subfolder=&type=output"],
            "12": ["https://cloud.example.com/api/view?filename=v.mp4&subfolder=&type=output"],
        }
        assert client.get_history.call_count == 3
        assert jobs_state.read("prompt-ended").record == self.RECORD

    def test_wait_ends_on_cancelled_job_status(self, api_workflow_file, fake_target, capsys):
        from comfy_cli import jobs_state

        exit_code, client = self._run_wait_on_job_statuses(
            api_workflow_file,
            fake_target,
            [{"id": "prompt-ended", "status": "in_progress"}, {"id": "prompt-ended", "status": "cancelled"}],
        )

        assert exit_code == 130
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is False
        assert envelope["error"]["code"] == "cancelled"
        assert client.get_job_status.call_count == 2
        assert jobs_state.read("prompt-ended").status == "cancelled"

    def test_wait_envelope_data_validates_against_run_schema(self, api_workflow_file, fake_target, capsys):
        from pathlib import Path

        import jsonschema

        client = self._client(fake_target)
        env = self._wait_envelope(api_workflow_file, fake_target, client, capsys)

        schema_path = Path(__file__).parents[3] / "comfy_cli" / "schemas" / "run.json"
        schema = json.loads(schema_path.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema).validate(env["data"])
        # The new keys are part of the documented contract, not just tolerated.
        assert "outputs_by_node" in schema["properties"]
        assert "outputs_by_item" in schema["properties"]


# ---------------------------------------------------------------------------
# pop_compose_meta — strip compose provenance before preflight/submit
# ---------------------------------------------------------------------------


class TestPopComposeMeta:
    """`compose` embeds `_meta` (compose/1 provenance) in the compiled
    workflow; `run` must pop it before validation and POST. A node that is
    legitimately keyed "_meta" (has a class_type) must be left alone."""

    ITEMS = {"s1": {"nodes": ["1", "9"], "save_node": "9", "prefix": "o/s1"}}

    def test_pops_meta_dict_without_class_type(self):
        from comfy_cli.command.run.loader import pop_compose_meta

        meta = {"schema": "compose/1", "blueprint": "/abs/b.yaml", "items": self.ITEMS}
        wf = {"_meta": dict(meta), "1": {"class_type": "KSampler", "inputs": {}}}
        popped = pop_compose_meta(wf)
        assert popped == meta
        assert "_meta" not in wf
        assert "1" in wf  # nodes untouched

    def test_returns_none_when_absent(self):
        from comfy_cli.command.run.loader import pop_compose_meta

        wf = {"1": {"class_type": "KSampler", "inputs": {}}}
        assert pop_compose_meta(wf) is None
        assert wf == {"1": {"class_type": "KSampler", "inputs": {}}}

    def test_node_keyed_meta_with_class_type_is_preserved(self):
        from comfy_cli.command.run.loader import pop_compose_meta

        node = {"class_type": "Note", "inputs": {"text": "hi"}}
        wf = {"_meta": node, "1": {"class_type": "KSampler", "inputs": {}}}
        assert pop_compose_meta(wf) is None
        assert wf["_meta"] is node

    def test_non_dict_meta_left_alone(self):
        from comfy_cli.command.run.loader import pop_compose_meta

        wf = {"_meta": "garbage", "1": {"class_type": "KSampler", "inputs": {}}}
        assert pop_compose_meta(wf) is None
        assert wf["_meta"] == "garbage"

    def test_node_level_meta_titles_not_confused_with_top_level(self):
        from comfy_cli.command.run.loader import pop_compose_meta

        # Per-node `_meta: {title}` blocks live INSIDE nodes — not stripped.
        wf = {"1": {"class_type": "KSampler", "inputs": {}, "_meta": {"title": "K"}}}
        assert pop_compose_meta(wf) is None
        assert wf["1"]["_meta"] == {"title": "K"}

    def test_meta_is_clean_in_preflight_and_stripped_for_submit(self):
        """`_meta` (compose provenance) is recognized by validation — it never
        warns, stripped or not — and `pop_compose_meta` still removes it before
        the submit POST (so the server never sees the provenance block)."""
        from comfy_cli.command.run.loader import pop_compose_meta
        from comfy_cli.cql.engine import Graph

        object_info = {"KSampler": {"output": ["LATENT"], "output_name": ["LATENT"], "input": {"required": {}}}}
        graph = Graph.from_object_info(object_info)

        def meta_warnings(validation):
            return [w for w in validation.get("warnings", []) if "_meta" in str(w)]

        wf = {"_meta": {"schema": "compose/1"}, "1": {"class_type": "KSampler", "inputs": {}}}
        # Recognized provenance: preflight is clean even WITH `_meta` present
        # (the composer adds it; warning on it would be self-inflicted noise).
        assert not meta_warnings(graph.validate_workflow(dict(wf)))

        # And it's still stripped for the submit path, leaving preflight clean.
        pop_compose_meta(wf)
        assert "_meta" not in wf
        assert not meta_warnings(graph.validate_workflow(wf))


class TestRunStripsComposeMeta:
    """Both submit paths strip `_meta` before the POST and stash its `items`
    map on the job state file so downstream consumers (grouped outputs,
    item-named downloads) can join outputs back to foreach items."""

    ITEMS = {"s1": {"nodes": ["1", "9"], "save_node": "9", "prefix": "o/s1"}}
    META = {"schema": "compose/1", "blueprint": "/abs/b.yaml", "items": ITEMS}
    API_WORKFLOW = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    RECORD = {
        "status": {"completed": True, "status_str": "success"},
        "outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}},
    }

    @pytest.fixture
    def composed_workflow_file(self, tmp_path):
        wf = dict(self.API_WORKFLOW)
        wf["_meta"] = dict(self.META)
        path = tmp_path / "composed.json"
        path.write_text(json.dumps(wf))
        return str(path)

    @pytest.fixture
    def fake_target(self):
        from comfy_cli.target import Target

        return Target(
            kind="cloud",
            base_url="https://cloud.example.com",
            path_prefix="/api",
            history_path="history_v2",
            jobs_path="jobs",
            api_key="test-api-key",
        )

    def test_cloud_nowait_strips_meta_and_stashes_item_map(self, composed_workflow_file, fake_target):
        from comfy_cli import jobs_state
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud

        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id="prompt-meta-nw", number=1, node_errors={})

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
            patch("comfy_cli.command.run._spawn_watcher"),
        ):
            execute_cloud(composed_workflow_file, wait=False)

        submitted = mock_client.submit_prompt.call_args.args[0]
        assert "_meta" not in submitted
        assert set(submitted) == set(self.API_WORKFLOW)

        state = jobs_state.read("prompt-meta-nw")
        assert state is not None
        assert state.item_map == self.ITEMS

    def test_cloud_wait_strips_meta_and_stashes_item_map(self, composed_workflow_file, fake_target):
        from comfy_cli import comfy_client, jobs_state
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud

        client = comfy_client.Client(fake_target)
        client.submit_prompt = MagicMock(return_value=SubmitResult(prompt_id="prompt-meta-w", number=1, node_errors={}))
        client.wait_for_completion = MagicMock(return_value=self.RECORD)
        client.get_job_status = MagicMock(return_value=None)

        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=client),
        ):
            execute_cloud(composed_workflow_file, wait=True, timeout=5)

        submitted = client.submit_prompt.call_args.args[0]
        assert "_meta" not in submitted

        state = jobs_state.read("prompt-meta-w")
        assert state is not None
        assert state.status == "completed"
        assert state.item_map == self.ITEMS

    def test_local_execute_strips_meta_before_submit(self, tmp_path):
        wf = {
            "1": {"class_type": "EmptyLatentImage", "inputs": {}, "_meta": {"title": "latent"}},
            "_meta": dict(self.META),
        }
        path = tmp_path / "composed_local.json"
        path.write_text(json.dumps(wf))

        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value={}),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution") as MockExec,
        ):
            mock_exec = MagicMock()
            mock_exec.borrowed_client_id = False
            MockExec.return_value = mock_exec
            mock_exec.outputs = []
            execute(str(path), host="127.0.0.1", port=8188, wait=True, timeout=30)

        submitted = MockExec.call_args.args[0]
        assert "_meta" not in submitted
        # Node-interior `_meta` titles survive untouched.
        assert submitted["1"]["_meta"] == {"title": "latent"}


class TestLocalExecuteItemMapAndGroupedOutputs:
    """Local-path parity with execute_cloud: `execute` stashes the compose
    item_map on the job state file (both --wait and async paths) and the
    --wait envelope carries outputs_by_node / outputs_by_item grouped from
    the execution's node-keyed output entries."""

    ITEMS = {
        "s1": {"nodes": ["1", "9"], "save_node": "9", "prefix": "o/s1"},
        "s2": {"nodes": ["12"], "save_node": "12", "prefix": "o/s2"},
    }
    META = {"schema": "compose/1", "blueprint": "/abs/b.yaml", "items": ITEMS}
    API_WORKFLOW = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    URL_A = "http://127.0.0.1:8188/view?filename=a.png&subfolder=&type=output"
    URL_V = "http://127.0.0.1:8188/view?filename=v.mp4&subfolder=&type=output"

    @pytest.fixture
    def composed_workflow_file(self, tmp_path):
        wf = dict(self.API_WORKFLOW)
        wf["_meta"] = dict(self.META)
        path = tmp_path / "composed_local.json"
        path.write_text(json.dumps(wf))
        return str(path)

    def _mock_exec(self, prompt_id):
        mock_exec = MagicMock()
        mock_exec.borrowed_client_id = False
        mock_exec.prompt_id = prompt_id
        mock_exec.client_id = "cid-local"
        mock_exec.outputs = []
        mock_exec.output_entries = []
        mock_exec.cached_node_ids = []
        mock_exec.executed_node_ids = []
        # `_emit_queued_event` hands these to `json.dumps` in NDJSON mode. Unstubbed
        # MagicMocks make its `default` hook recurse forever on `isoformat`,
        # retaining every child mock — ~28GB, and the OOM killed the suite.
        mock_exec.validation_warnings = []
        mock_exec.workflow_manifest.return_value = []
        return mock_exec

    def _run(self, workflow_file, mock_exec, *, wait, extra_patches=()):
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value={}),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution", return_value=mock_exec),
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
            patch("comfy_cli.command.run._tail_state_file"),
        ):
            execute(workflow_file, host="127.0.0.1", port=8188, wait=wait, timeout=30)

    def test_local_wait_stashes_item_map(self, composed_workflow_file):
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("local-meta-wait")
        self._run(composed_workflow_file, mock_exec, wait=True)

        state = jobs_state.read("local-meta-wait")
        assert state is not None
        assert state.status == "completed"
        assert state.item_map == self.ITEMS

    def test_local_async_stashes_item_map(self, composed_workflow_file):
        from comfy_cli import jobs_state

        mock_exec = self._mock_exec("local-meta-async")
        self._run(composed_workflow_file, mock_exec, wait=False)

        state = jobs_state.read("local-meta-async")
        assert state is not None
        assert state.item_map == self.ITEMS

    @pytest.mark.parametrize("wait", [True, False], ids=["wait", "async"])
    def test_local_record_saves_prefixed_base_url(self, composed_workflow_file, monkeypatch, wait):
        # Both submission paths must record the proxy prefix, or two instances
        # behind one proxy answer each other's `comfy jobs` queries again.
        from comfy_cli import jobs_state

        monkeypatch.setenv("COMFY_LOCAL_URL", "https://127.0.0.1:8188/inst-a/")
        prompt_id = f"local-base-url-{'wait' if wait else 'async'}"
        self._run(composed_workflow_file, self._mock_exec(prompt_id), wait=wait)

        state = jobs_state.read(prompt_id)
        assert state is not None
        assert state.base_url == "https://127.0.0.1:8188/inst-a"

    def _wait_envelope(self, workflow_file, mock_exec, capsys):
        from comfy_cli.output import Renderer, set_renderer
        from comfy_cli.output.renderer import OutputMode

        set_renderer(Renderer(mode=OutputMode.NDJSON, command="run"))
        self._run(workflow_file, mock_exec, wait=True)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["type"] == "envelope"
        return envelope

    def test_local_wait_envelope_groups_by_node_and_item(self, composed_workflow_file, capsys):
        mock_exec = self._mock_exec("local-grouped")
        mock_exec.outputs = [self.URL_A, self.URL_V]
        mock_exec.output_entries = [
            {"node_id": "9", "url": self.URL_A, "filename": "a.png", "type": "output"},
            {"node_id": "12", "url": self.URL_V, "filename": "v.mp4", "type": "output"},
        ]

        env = self._wait_envelope(composed_workflow_file, mock_exec, capsys)

        data = env["data"]
        assert data["outputs"] == [self.URL_A, self.URL_V]  # flat list untouched
        assert data["outputs_by_node"] == {"9": [self.URL_A], "12": [self.URL_V]}
        assert data["outputs_by_item"] == {"s1": [self.URL_A], "s2": [self.URL_V]}

    def test_local_wait_envelope_without_item_map_has_empty_by_item(self, tmp_path, capsys):
        # Plain workflow (no _meta) → outputs_by_node still grouped from the
        # node-keyed entries, outputs_by_item stays {}.
        path = tmp_path / "plain.json"
        path.write_text(json.dumps(self.API_WORKFLOW))
        mock_exec = self._mock_exec("local-plain")
        mock_exec.outputs = [self.URL_A]
        mock_exec.output_entries = [{"node_id": "9", "url": self.URL_A, "filename": "a.png", "type": "output"}]

        env = self._wait_envelope(str(path), mock_exec, capsys)

        assert env["data"]["outputs_by_node"] == {"9": [self.URL_A]}
        assert env["data"]["outputs_by_item"] == {}


class TestRunJournal:
    """Successful submits journal one runs.jsonl line into the governing
    project (cwd-anchored); failures of the journal itself never fail the run."""

    API_WORKFLOW = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }

    @pytest.fixture
    def proj_dir(self, tmp_path, monkeypatch):
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "comfy.yaml").write_text("schema: project/1\ndefaults:\n  where: cloud\n")
        monkeypatch.chdir(proj)
        return proj

    @pytest.fixture
    def fake_target(self):
        from comfy_cli.target import Target

        return Target(
            kind="cloud",
            base_url="https://cloud.example.com",
            path_prefix="/api",
            history_path="history_v2",
            jobs_path="jobs",
            api_key="test-api-key",
        )

    def _workflow_file(self, proj_dir):
        path = proj_dir / "wf.json"
        path.write_text(json.dumps(self.API_WORKFLOW))
        return str(path)

    def _journal_events(self, proj_dir):
        path = proj_dir / ".comfy" / "runs.jsonl"
        if not path.exists():
            return []
        return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]

    def _execute_cloud_nowait(self, workflow_file, fake_target):
        from comfy_cli.comfy_client import SubmitResult
        from comfy_cli.command.run import execute_cloud

        mock_client = MagicMock()
        mock_client.submit_prompt.return_value = SubmitResult(prompt_id="prompt-journal", number=1, node_errors={})
        with (
            patch("comfy_cli.target.resolve_target", return_value=fake_target),
            patch("comfy_cli.cql.engine._load_from_target", return_value={}),
            # `execute_cloud` reaches object_info through the RESILIENT loader,
            # not `engine._load_from_target` directly. Patching only the latter
            # left the loader's own cache/refresh/stale-fallback path live, so
            # this test performed a real cloud fetch — ~9s in isolation, and an
            # indefinite hang once an earlier test in the file had populated the
            # credential/cache state it depends on. Stub the loader itself so the
            # test is hermetic regardless of which path the implementation picks.
            patch("comfy_cli.cql.loader.resilient_load_object_info", return_value={}),
            patch("comfy_cli.comfy_client.Client", return_value=mock_client),
            patch("comfy_cli.command.run._spawn_watcher"),
        ):
            execute_cloud(workflow_file, wait=False)

    def test_cloud_submit_journals_inside_project(self, proj_dir, fake_target):
        workflow_file = self._workflow_file(proj_dir)
        self._execute_cloud_nowait(workflow_file, fake_target)

        events = self._journal_events(proj_dir)
        assert len(events) == 1
        ev = events[0]
        assert ev["cmd"] == "run"
        assert ev["workflow"] == workflow_file
        assert ev["prompt_id"] == "prompt-journal"
        assert ev["where"] == "cloud"
        assert "ts" in ev

    def test_local_submit_journals_inside_project(self, proj_dir):
        workflow_file = self._workflow_file(proj_dir)
        mock_exec = MagicMock()
        mock_exec.borrowed_client_id = False
        mock_exec.prompt_id = "prompt-local-journal"
        mock_exec.client_id = "cid"
        mock_exec.outputs = []
        mock_exec.output_entries = []
        with (
            patch("comfy_cli.command.run.check_comfy_server_running", return_value=True),
            patch("comfy_cli.command.run._fetch_object_info", return_value={}),
            patch("comfy_cli.command.run.ExecutionProgress"),
            patch("comfy_cli.command.run.WorkflowExecution", return_value=mock_exec),
            patch("comfy_cli.command.run._spawn_watcher", return_value=True),
            patch("comfy_cli.command.run._tail_state_file"),
        ):
            execute(workflow_file, host="127.0.0.1", port=8188, wait=False, timeout=30)

        events = self._journal_events(proj_dir)
        assert len(events) == 1
        ev = events[0]
        assert ev["cmd"] == "run"
        assert ev["workflow"] == workflow_file
        assert ev["prompt_id"] == "prompt-local-journal"
        assert ev["where"] == "local"

    def test_run_outside_project_writes_no_journal(self, tmp_path, monkeypatch, fake_target):
        plain = tmp_path / "plain"
        plain.mkdir()
        monkeypatch.chdir(plain)
        workflow_file = plain / "wf.json"
        workflow_file.write_text(json.dumps(self.API_WORKFLOW))
        self._execute_cloud_nowait(str(workflow_file), fake_target)
        assert not (plain / ".comfy").exists()

    def test_journal_failure_does_not_fail_run(self, proj_dir, fake_target, monkeypatch):
        import comfy_cli.project as project_mod

        def _boom(*a, **kw):
            raise RuntimeError("journal exploded")

        monkeypatch.setattr(project_mod, "journal", _boom)
        workflow_file = self._workflow_file(proj_dir)
        # Must not raise — the wrapped hook swallows the failure.
        self._execute_cloud_nowait(workflow_file, fake_target)

        from comfy_cli import jobs_state

        state = jobs_state.read("prompt-journal")
        assert state is not None  # submit completed normally
