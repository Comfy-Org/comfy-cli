"""A local run queued again, once, after a partner node's token is refused."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import typer

from comfy_cli import jobs_state
from comfy_cli.command import run
from comfy_cli.command.run import WorkflowExecution
from comfy_cli.output import Renderer, set_renderer
from comfy_cli.output.renderer import OutputMode, reset_renderer_for_testing

WORKFLOW = {"1": {"class_type": "IdeogramV4", "inputs": {}}, "2": {"class_type": "PreviewImage", "inputs": {}}}
REFUSED = {
    "node_id": "1",
    "node_type": "IdeogramV4",
    "exception_message": "Unauthorized: Please login first to use this node.",
}


@pytest.fixture(autouse=True)
def ndjson_renderer():
    renderer = Renderer(mode=OutputMode.NDJSON, command="run")
    set_renderer(renderer)
    yield renderer
    reset_renderer_for_testing()


def _lines(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]


def _execution(refresh=None, extra_data=None) -> WorkflowExecution:
    execution = WorkflowExecution(
        WORKFLOW,
        "127.0.0.1",
        8188,
        False,
        None,
        False,
        extra_data=extra_data if extra_data is not None else {"auth_token_comfy_org": "stale", "other": "kept"},
        refresh_credential=refresh,
    )
    execution.prompt_id = "p1"
    sent: list[dict] = []

    def queue():
        sent.append(dict(execution.extra_data))
        execution.prompt_id = f"p{len(sent) + 1}"

    execution.queue = queue
    execution.sent = sent
    return execution


def _fail(execution, data=REFUSED):
    execution.on_message({"type": "execution_error", "data": {**data, "prompt_id": execution.prompt_id}})


class TestRequeue:
    def test_a_refused_token_queues_the_run_again_with_a_fresh_one(self, capsys):
        refresh = MagicMock(return_value={"auth_token_comfy_org": "fresh"})
        execution = _execution(refresh)
        _fail(execution)
        assert execution.sent == [{"auth_token_comfy_org": "fresh", "other": "kept"}]
        assert execution.prompt_id == "p2"
        assert execution.requeued_from == "p1"
        events = _lines(capsys)
        assert [event["type"] for event in events] == ["requeued"]
        assert events[0]["prompt_id"] == "p2"
        assert events[0]["replaces"] == "p1"
        assert events[0]["reason"] == "transient_auth"
        # The watch goes on for the new prompt; the old one's frames are ignored.
        assert execution.on_message({"type": "executing", "data": {"node": None, "prompt_id": "p2"}}) is False

    def test_a_second_refusal_is_reported_and_not_queued_again(self, capsys):
        refresh = MagicMock(return_value={"auth_token_comfy_org": "fresh"})
        execution = _execution(refresh)
        _fail(execution)
        with pytest.raises(typer.Exit):
            _fail(execution)
        refresh.assert_called_once()
        assert len(execution.sent) == 1
        assert _lines(capsys)[-1]["error"]["code"] == "transient_auth"

    def test_the_same_credential_is_not_sent_again(self, capsys):
        refresh = MagicMock(return_value={"auth_token_comfy_org": "stale"})
        execution = _execution(refresh)
        with pytest.raises(typer.Exit):
            _fail(execution)
        assert execution.sent == []
        assert _lines(capsys)[-1]["error"]["code"] == "transient_auth"

    @pytest.mark.parametrize("answer", [None, RuntimeError("store locked")])
    def test_no_fresh_credential_reports_the_refusal(self, capsys, answer):
        refresh = MagicMock(side_effect=answer) if isinstance(answer, Exception) else MagicMock(return_value=answer)
        execution = _execution(refresh)
        with pytest.raises(typer.Exit):
            _fail(execution)
        assert execution.sent == []

    def test_another_node_error_is_not_retried(self, capsys):
        refresh = MagicMock()
        execution = _execution(refresh)
        with pytest.raises(typer.Exit):
            _fail(execution, {"node_id": "1", "exception_message": "out of memory"})
        refresh.assert_not_called()
        assert execution.sent == []

    def test_a_run_without_a_refresher_is_not_retried(self, capsys):
        execution = _execution(None)
        with pytest.raises(typer.Exit):
            _fail(execution)
        assert execution.sent == []

    def test_a_key_is_replaced_by_the_fresh_token(self, capsys):
        execution = _execution(
            MagicMock(return_value={"auth_token_comfy_org": "fresh"}), extra_data={"api_key_comfy_org": "old"}
        )
        _fail(execution)
        assert execution.sent == [{"auth_token_comfy_org": "fresh"}]


class TestCredentialRefresher:
    @pytest.mark.parametrize("cred", [None, ("api_key_comfy_org", "key")])
    def test_a_key_or_no_credential_gets_no_refresher(self, cred):
        assert run._credential_refresher(cred, "127.0.0.1") is None

    @pytest.mark.parametrize(("host", "loopback"), [("127.0.0.1", True), ("[::1]", True), ("gpu-box.lan", False)])
    def test_a_token_is_resolved_again(self, host, loopback):
        refresher = run._credential_refresher(("auth_token_comfy_org", "stale"), host)
        with patch.object(run, "_resolve_partner_credential", return_value=("auth_token_comfy_org", "fresh")) as mock:
            assert refresher() == {"auth_token_comfy_org": "fresh"}
        mock.assert_called_once_with(partner_node_token=loopback)

    def test_nothing_resolved_gives_nothing(self):
        refresher = run._credential_refresher(("auth_token_comfy_org", "stale"), "127.0.0.1")
        with patch.object(run, "_resolve_partner_credential", return_value=None):
            assert refresher() is None


class TestFollowRequeue:
    def _state(self):
        state = jobs_state.new(prompt_id="p1", client_id="c", workflow="wf", where="local", host="h", port=1)
        state.status = "running"
        state.item_map = {"a": {"nodes": ["1"]}}
        return state

    def test_without_a_requeue_the_record_is_kept(self):
        state = self._state()
        execution = MagicMock(prompt_id="p1", requeued_from=None)
        with patch.object(run, "_write_state") as write:
            assert run._follow_requeue(state, execution) is state
        write.assert_not_called()

    def test_a_requeue_closes_the_old_record_and_opens_one_for_the_new_prompt(self):
        state = self._state()
        execution = MagicMock(prompt_id="p2", requeued_from="p1", client_id="c", borrowed_client_id=False)
        with patch.object(run, "_write_state") as write:
            follow = run._follow_requeue(state, execution)
        assert state.status == "error"
        assert state.error["code"] == "transient_auth"
        assert state.error["details"] == {"requeued_as": "p2"}
        assert (follow.prompt_id, follow.status, follow.workflow, follow.item_map) == (
            "p2",
            "running",
            "wf",
            state.item_map,
        )
        assert [call.args[0] for call in write.call_args_list] == [state, follow]
