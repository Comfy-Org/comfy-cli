"""`comfy storage grant offer|accept|show|revoke` against a loopback stub of Asset Manager's admin API.

A test that reads every request the stub received shows a resend or a request that should never have gone out.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_storage_location  # type: ignore[import-not-found]
from test_storage_location import Reply, _envelope, _validate  # type: ignore[import-not-found]
from typer.testing import CliRunner

from comfy_cli.caller import Caller
from comfy_cli.cmdline import app

#: The location commands' stub of Asset Manager, a fixture each test names.
admin_api = test_storage_location.admin_api
_LOCATIONS = "/asset-manager/v1/storage-locations"
_GRANTS = "/asset-manager/v1/storage-location-grants"
_USER_SCOPE = "user:u-41@workspace:w-7"
_WORKSPACE_SCOPE = "workspace:w-7"
_OFFERED = {
    "grant_id": "g-1",
    "storage_location_id": "assets",
    "scope": _USER_SCOPE,
    "state": "offered",
    "created_at": "2026-12-18T10:00:00Z",
}
_ACCEPTED = {**_OFFERED, "state": "accepted", "accepted_at": "2026-12-18T10:05:00Z"}
_REVOKED = {**_ACCEPTED, "state": "revoked", "revoked_at": "2026-12-18T10:09:00Z"}


def _invoke(*args: str, pretty: bool = False, columns: int = 400):
    output_flag = "--no-json" if pretty else "--json"
    return CliRunner().invoke(app, [output_flag, "storage", "grant", *args], env={"COLUMNS": str(columns)})


def _lines(result) -> list[str]:
    return [line.strip() for line in result.output.splitlines() if line.strip()]


def _sent(admin_api) -> list[tuple[str, str]]:
    return [(request.method, request.path) for request in admin_api.received]


def _promptable(monkeypatch, answer: bool, asked: list[str]) -> None:
    monkeypatch.setattr("comfy_cli.interaction.detect_caller", lambda: Caller("user", agentic=False, source_env=None))
    monkeypatch.setattr("comfy_cli.interaction._skip_prompt_flag", lambda: False)
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda question: asked.append(question) or answer)


# --- Scenario 1: offer --------------------------------------------------------


def test_a_new_offer_prints_the_grant_id_and_offered(admin_api) -> None:
    admin_api.replies = [Reply(201, _OFFERED)]

    result = _invoke("offer", "assets", "--scope", _USER_SCOPE, pretty=True)

    assert result.exit_code == 0, result.output
    assert _sent(admin_api) == [("POST", f"{_LOCATIONS}/assets/grants")]
    assert admin_api.received[0].body == {"scope": _USER_SCOPE}
    lines = _lines(result)
    assert "Offered storage location assets: grant g-1, offered." in " ".join(lines)
    assert "g-1" in lines
    assert "STATE: offered" in lines
    assert "already holds" not in result.output
    assert "Next: the person it is to runs `comfy storage grant accept g-1`." in " ".join(lines)


def test_an_offer_to_a_workspace_says_nobody_can_accept_it_yet(admin_api) -> None:
    admin_api.replies = [Reply(201, {**_OFFERED, "storage_location_id": "cli-proof-1", "scope": _WORKSPACE_SCOPE})]

    result = _invoke("offer", "cli-proof-1", "--scope", _WORKSPACE_SCOPE, pretty=True)

    assert result.exit_code == 0, result.output
    output = " ".join(_lines(result))
    assert "Nobody can accept a workspace's grant yet: Asset Manager admits no workspace admin" in output
    assert "grant accept" not in output


def test_a_new_offer_json_is_the_grant_and_changed(admin_api) -> None:
    admin_api.replies = [Reply(201, _OFFERED)]

    envelope = _envelope(_invoke("offer", "assets", "--scope", _USER_SCOPE))

    assert envelope["command"] == "storage grant offer"
    assert envelope["changed"] is True
    assert envelope["data"] == _OFFERED
    _validate(envelope["data"], "storage_grant_offer")


@pytest.mark.parametrize("held", [_OFFERED, _ACCEPTED], ids=["offered", "accepted"])
def test_an_offer_the_scope_already_holds_prints_it_was_there_and_is_unchanged(admin_api, held) -> None:
    admin_api.replies = [Reply(200, held), Reply(200, held)]

    pretty = _invoke("offer", "assets", "--scope", _USER_SCOPE, pretty=True)
    envelope = _envelope(_invoke("offer", "assets", "--scope", _USER_SCOPE))

    assert pretty.exit_code == 0, pretty.output
    assert f"The scope already holds grant g-1 of this location, {held['state']}; nothing changed." in " ".join(
        _lines(pretty)
    )
    assert "Offered storage location" not in pretty.output
    assert envelope["changed"] is False
    assert envelope["data"] == held
    _validate(envelope["data"], "storage_grant_offer")


def test_an_offer_passes_the_scope_as_written(admin_api) -> None:
    admin_api.default = Reply(400, {"code": "invalid_scope", "message": "the scope is not a grant scope"})

    _invoke("offer", "assets", "--scope", " Workspace:W-7 ")

    assert [request.body for request in admin_api.received] == [{"scope": " Workspace:W-7 "}]


def test_an_offer_escapes_the_location_id_in_the_path(admin_api) -> None:
    admin_api.replies = [Reply(201, _OFFERED)]

    _invoke("offer", "a/b?c", "--scope", _USER_SCOPE)

    assert _sent(admin_api) == [("POST", f"{_LOCATIONS}/a%2Fb%3Fc/grants")]


# --- Scenario 2: accept -------------------------------------------------------


def test_accept_prints_accepted(admin_api) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED)]

    result = _invoke("accept", "g-1", pretty=True)

    assert result.exit_code == 0, result.output
    assert _sent(admin_api) == [("POST", f"{_GRANTS}/g-1/accept")]
    lines = _lines(result)
    assert "Grant g-1 is accepted." in " ".join(lines)
    assert "ACCEPTED: 2026-12-18T10:05:00Z" in lines


def test_accept_json_is_the_grant_with_no_changed(admin_api) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED)]

    envelope = _envelope(_invoke("accept", "g-1"))

    assert envelope["command"] == "storage grant accept"
    # Asset Manager answers an accept of a grant already accepted the same way.
    assert "changed" not in envelope
    assert envelope["data"] == _ACCEPTED
    _validate(envelope["data"], "storage_grant_accept")


# --- Scenario 3: show ---------------------------------------------------------


def test_show_prints_every_field(admin_api) -> None:
    admin_api.replies = [Reply(200, _REVOKED)]

    result = _invoke("show", "g-1", pretty=True)

    assert result.exit_code == 0, result.output
    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-1")]
    assert _lines(result) == [
        "g-1",
        "LOCATION: assets",
        f"SCOPE: {_USER_SCOPE}",
        "STATE: revoked",
        "OFFERED: 2026-12-18T10:00:00Z",
        "ACCEPTED: 2026-12-18T10:05:00Z",
        "REVOKED: 2026-12-18T10:09:00Z",
    ]


def test_show_prints_a_dash_for_a_time_the_grant_does_not_hold(admin_api) -> None:
    admin_api.replies = [Reply(200, _OFFERED)]

    lines = _lines(_invoke("show", "g-1", pretty=True))

    assert "ACCEPTED: -" in lines
    assert "REVOKED: -" in lines


def test_show_json_is_the_grant_as_the_api_answered(admin_api) -> None:
    admin_api.replies = [Reply(200, _REVOKED)]

    envelope = _envelope(_invoke("show", "g-1"))

    assert envelope["command"] == "storage grant show"
    assert envelope["changed"] is False
    assert envelope["data"] == _REVOKED
    _validate(envelope["data"], "storage_grant_show")


def test_show_escapes_the_grant_id_in_the_path(admin_api) -> None:
    admin_api.replies = [Reply(200, _OFFERED)]

    _invoke("show", "a/b?c")

    assert _sent(admin_api) == [("GET", f"{_GRANTS}/a%2Fb%3Fc")]


@pytest.mark.parametrize(
    ("args", "refusal"),
    [
        (("show", ""), "a grant id is not empty"),
        (("accept", " "), "a grant id is not empty"),
        (("revoke", "", "--yes"), "a grant id is not empty"),
        (("offer", "", "--scope", _USER_SCOPE), "a storage location id is not empty"),
    ],
    ids=["show", "accept", "revoke", "offer-location"],
)
def test_an_empty_id_is_refused_before_any_call(admin_api, args, refusal) -> None:
    result = _invoke(*args)

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert refusal in error["message"]
    assert admin_api.received == []


@pytest.mark.parametrize("scope", ["", "  "], ids=["empty", "blank"])
def test_an_empty_scope_is_refused_before_any_call(admin_api, scope) -> None:
    result = _invoke("offer", "assets", "--scope", scope)

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert "a scope is not empty" in error["message"]
    assert admin_api.received == []


def test_an_offer_without_a_scope_is_refused_before_any_call(admin_api) -> None:
    result = _invoke("offer", "assets")

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert "--scope" in error["message"]
    assert admin_api.received == []


# --- Scenario 4: revoke -------------------------------------------------------


def test_revoke_reads_the_grant_warns_naming_it_asks_then_prints_revoked(admin_api, monkeypatch) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED), Reply(204)]
    asked: list[str] = []
    _promptable(monkeypatch, True, asked)

    result = _invoke("revoke", "g-1", pretty=True)

    assert result.exit_code == 0, result.output
    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-1"), ("DELETE", f"{_GRANTS}/g-1")]
    assert asked == [f"Revoke grant g-1 of storage location assets to {_USER_SCOPE}?"]
    output = " ".join(_lines(result))
    assert f"Once revoked, {_USER_SCOPE} can no longer use storage location assets through this grant." in output
    # A person's grant of Comfy's bucket is not the workspace's, so no workspace's uploads end with it.
    assert "Comfy's own bucket" not in output
    assert f"Revoked grant g-1 of storage location assets to {_USER_SCOPE}." in output


@pytest.mark.parametrize("flags", [(), ("--yes",)], ids=["asked", "yes"])
def test_revoking_a_workspaces_grant_of_comfys_bucket_warns_its_uploads_end(admin_api, monkeypatch, flags) -> None:
    grant = {**_ACCEPTED, "scope": _WORKSPACE_SCOPE}
    admin_api.replies = [Reply(200, grant), Reply(204)]
    _promptable(monkeypatch, True, [])

    output = " ".join(_lines(_invoke("revoke", "g-1", *flags, pretty=True)))

    assert f"Once revoked, {_WORKSPACE_SCOPE} can no longer use storage location assets through this grant." in output
    assert "This is Comfy's own bucket: the workspace's uploads there end too, unless something else grants it" in (
        output
    )


def test_revoking_a_workspaces_grant_of_another_location_does_not_name_comfys_bucket(admin_api, monkeypatch) -> None:
    grant = {**_ACCEPTED, "storage_location_id": "cli-proof-1", "scope": _WORKSPACE_SCOPE}
    admin_api.replies = [Reply(200, grant), Reply(204)]
    _promptable(monkeypatch, True, [])

    output = " ".join(_lines(_invoke("revoke", "g-1", pretty=True)))

    assert "can no longer use storage location cli-proof-1 through this grant." in output
    assert "Comfy's own bucket" not in output


def test_revoke_declined_sends_only_the_read(admin_api, monkeypatch) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED)]
    _promptable(monkeypatch, False, [])

    result = _invoke("revoke", "g-1", pretty=True)

    assert result.exit_code == 0
    assert "Not revoked." in result.output
    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-1")]


def test_revoke_yes_skips_the_question_but_not_the_read(admin_api, monkeypatch) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED), Reply(204)]
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda _question: pytest.fail("asked despite --yes"))

    result = _invoke("revoke", "g-1", "--yes")
    envelope = _envelope(result)

    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-1"), ("DELETE", f"{_GRANTS}/g-1")]
    assert "can no longer use storage location assets through this grant" in result.stderr
    assert envelope["ok"] is True
    assert envelope["command"] == "storage grant revoke"
    # Asset Manager answers a repeated revoke the same way, so whether anything changed is unknown.
    assert "changed" not in envelope
    assert envelope["data"] == {
        "grant_id": "g-1",
        "storage_location_id": "assets",
        "scope": _USER_SCOPE,
        "revoked": True,
    }
    _validate(envelope["data"], "storage_grant_revoke")


def test_revoke_without_yes_where_nothing_can_answer_sends_only_the_read(admin_api) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED)]

    result = _invoke("revoke", "g-1")

    assert result.exit_code == 1
    envelope = _envelope(result)
    assert envelope["command"] == "storage grant revoke"
    error = envelope["error"]
    assert error["code"] == "storage_grant_revoke_needs_confirm"
    assert error["details"]["grant_id"] == "g-1"
    assert error["details"]["storage_location_id"] == "assets"
    assert error["details"]["scope"] == _USER_SCOPE
    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-1")]


def test_revoke_of_an_unknown_grant_is_refused_before_asking(admin_api, monkeypatch) -> None:
    admin_api.default = Reply(404, {"code": "missing", "message": "no such grant"})
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda _question: pytest.fail("prompted"))

    result = _invoke("revoke", "g-404")

    assert result.exit_code == 1
    assert _envelope(result)["error"]["code"] == "storage_grant_not_found"
    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-404")]


# --- Scenario 5: refusals -----------------------------------------------------

_COMMANDS = {
    "offer": (("offer", "assets", "--scope", _WORKSPACE_SCOPE), [("POST", f"{_LOCATIONS}/assets/grants")], "offer"),
    "accept": (("accept", "g-1"), [("POST", f"{_GRANTS}/g-1/accept")], "accept"),
    "show": (("show", "g-1"), [("GET", f"{_GRANTS}/g-1")], "show"),
    # The read comes first, so a refusal of it is the revoke's refusal.
    "revoke": (("revoke", "g-1", "--yes"), [("GET", f"{_GRANTS}/g-1")], "show"),
}
_REFUSALS = [
    ("offer", 400, "invalid_scope", "the scope is not a grant scope", "storage_invalid_scope"),
    ("offer", 404, "missing", "Comfy owns no storage location with this id", "storage_location_not_found"),
    ("offer", 409, "implicit_grant", "the workspace already uses Comfy's bucket", "storage_implicit_grant"),
    ("accept", 404, "missing", "no such grant", "storage_grant_not_found"),
    ("accept", 409, "revoked", "the grant is revoked", "storage_grant_revoked"),
    ("show", 404, "missing", "no such grant", "storage_grant_not_found"),
    ("revoke", 404, "missing", "no such grant", "storage_grant_not_found"),
    ("offer", 403, "not_permitted", "the token is not from comfy-cli's sign-in", "storage_not_permitted"),
    ("accept", 403, "not_permitted", "the token is not from comfy-cli's sign-in", "storage_not_permitted"),
    ("show", 403, "not_permitted", "the token is not from comfy-cli's sign-in", "storage_not_permitted"),
    ("revoke", 403, "not_permitted", "the token is not from comfy-cli's sign-in", "storage_not_permitted"),
]


@pytest.mark.parametrize(
    ("command", "status", "server_code", "message", "code"),
    _REFUSALS,
    ids=[f"{r[0]}-{r[1]}-{r[2]}" for r in _REFUSALS],
)
def test_each_refusal_exits_1_with_its_own_code_and_sends_once(
    admin_api, command, status, server_code, message, code
) -> None:
    args, sent, operation = _COMMANDS[command]
    admin_api.default = Reply(status, {"code": server_code, "message": message})

    result = _invoke(*args)

    assert result.exit_code == 1
    envelope = _envelope(result)
    assert envelope["ok"] is False
    assert envelope["command"] == f"storage grant {command}"
    assert envelope["error"]["code"] == code
    assert envelope["error"]["message"] == message
    assert envelope["error"]["details"] == {"operation": operation, "status": status, "server_code": server_code}
    assert _sent(admin_api) == sent


@pytest.mark.parametrize("command", list(_COMMANDS))
def test_a_refused_sign_in_on_a_grant_route_is_not_told_to_sign_in_as_an_admin(admin_api, command) -> None:
    admin_api.default = Reply(403, {"code": "not_permitted", "message": "only comfy-cli's own sign-in may call"})

    error = _envelope(_invoke(*_COMMANDS[command][0]))["error"]

    assert error["code"] == "storage_not_permitted"
    assert error["hint"].endswith("otherwise sign in with `comfy cloud login`")
    assert "admins" not in error["hint"]


def test_an_offer_to_a_missing_location_says_a_caller_who_is_not_an_admin_gets_it_too(admin_api) -> None:
    admin_api.default = Reply(404, {"code": "missing", "message": "Comfy owns no storage location with this id"})

    error = _envelope(_invoke("offer", "assets", "--scope", _WORKSPACE_SCOPE))["error"]

    assert error["code"] == "storage_location_not_found"
    assert "a person who is not one of Comfy's admins gets this answer for every id" in error["hint"]


@pytest.mark.parametrize("command", ["show", "revoke"])
def test_a_missing_grant_says_a_caller_administering_neither_side_gets_it_too(admin_api, command) -> None:
    admin_api.default = Reply(404, {"code": "missing", "message": "no such grant"})

    error = _envelope(_invoke(*_COMMANDS[command][0]))["error"]

    assert error["code"] == "storage_grant_not_found"
    assert error["hint"].endswith("a person administering neither side of this grant gets this answer for it")


def test_a_missing_grant_on_accept_says_only_the_person_it_is_to_may_accept(admin_api) -> None:
    admin_api.default = Reply(404, {"code": "missing", "message": "no such grant"})

    error = _envelope(_invoke("accept", "g-1"))["error"]

    assert error["code"] == "storage_grant_not_found"
    assert "signed in as the person the grant is to" in error["hint"]
    assert error["hint"].endswith(
        "anyone else gets this answer for this grant, the admin who offered it to another person included"
    )


def test_the_revoke_itself_refused_exits_1_with_its_code(admin_api) -> None:
    admin_api.replies = [Reply(200, _ACCEPTED), Reply(404, {"code": "missing", "message": "no such grant"})]

    result = _invoke("revoke", "g-1", "--yes")

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_grant_not_found"
    assert error["details"]["operation"] == "revoke"
    assert _sent(admin_api) == [("GET", f"{_GRANTS}/g-1"), ("DELETE", f"{_GRANTS}/g-1")]


_MALFORMED = [
    (("show", "g-1"), Reply(200, {"grant_id": "g-1"}), "storage_location_id, scope, state, created_at"),
    (("show", "g-1"), Reply(200, {**_OFFERED, "grant_id": ""}), "grant_id"),
    (("accept", "g-1"), Reply(200, {**_ACCEPTED, "accepted_at": 5}), "accepted_at"),
    (("offer", "assets", "--scope", _USER_SCOPE), Reply(201, [_OFFERED]), "the grant itself"),
]


@pytest.mark.parametrize(
    ("args", "reply", "fields"), _MALFORMED, ids=["id-only", "empty-id", "number-accept-time", "not-an-object"]
)
def test_an_answer_its_schema_would_refuse_is_a_server_error_naming_its_fields(admin_api, args, reply, fields) -> None:
    admin_api.replies = [reply]

    result = _invoke(*args)

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_server_error"
    assert error["message"].endswith(f"missing or of the wrong type: {fields}")


def test_an_offer_answered_with_a_status_other_than_200_or_201_is_a_server_error(admin_api) -> None:
    admin_api.replies = [Reply(202, _OFFERED)]

    error = _envelope(_invoke("offer", "assets", "--scope", _USER_SCOPE))["error"]

    assert error["code"] == "storage_server_error"
    assert "HTTP 202" in error["message"]


# --- Scenario 6: machine output -----------------------------------------------


def test_discover_lists_each_command_with_its_schema() -> None:
    schemas = Path(__file__).resolve().parents[3] / "comfy_cli" / "schemas"
    result = CliRunner().invoke(app, ["--json", "discover"])

    command_schemas = json.loads(result.stdout)["data"]["command_schemas"]
    for command in ("offer", "accept", "show", "revoke"):
        name = command_schemas[f"comfy storage grant {command}"]
        assert name == f"storage_grant_{command}"
        assert (schemas / f"{name}.json").is_file()


def test_the_grant_id_and_scope_are_redacted_in_tracking() -> None:
    from comfy_cli.tracking import filter_command_kwargs

    assert filter_command_kwargs({"grant_id": "g-1", "grant_scope": _USER_SCOPE, "location_id": "assets"}) == {
        "grant_id": "<redacted>",
        "grant_scope": "<redacted>",
        "location_id": "<redacted>",
    }
