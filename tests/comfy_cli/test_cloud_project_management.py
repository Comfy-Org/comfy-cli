"""`comfy cloud project list|create|members|set-role|remove-member`."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from typer.testing import CliRunner

from comfy_cli import cloud_project

BASE = "https://cloud.comfy.org/api/projects"


@pytest.fixture
def signed_in(monkeypatch):
    monkeypatch.setenv("COMFY_CLOUD_API_KEY", "test-key")
    monkeypatch.delenv("COMFY_CLOUD_BASE_URL", raising=False)


class _Resp(io.BytesIO):
    def __init__(self, status: int, body: bytes):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def server(monkeypatch, signed_in):
    """Record each request and answer with the queued ``(status, body)`` or ``HTTPError``."""
    import comfy_cli.http as http_mod

    state = {"sent": [], "answer": (200, {})}

    def _open(req, timeout=None):
        state["sent"].append(
            {
                "method": req.get_method(),
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(req.data) if req.data else None,
            }
        )
        answer = state["answer"]
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return _Resp(status, b"" if body is None else json.dumps(body).encode())

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", _open)
    return state


def _invoke(*args: str, json_mode: bool = True):
    from comfy_cli.cmdline import app

    return CliRunner().invoke(app, [*(["--json"] if json_mode else ["--no-json"]), "cloud", "project", *args])


def _envelope(output: str) -> dict:
    return json.loads([line for line in output.splitlines() if line.strip()][-1])


def _refusal(status: int, code: str, details: dict | None = None) -> urllib.error.HTTPError:
    err = {"code": code, "message": "server says no"}
    if details is not None:
        err["details"] = details
    return urllib.error.HTTPError(BASE, status, "err", {}, io.BytesIO(json.dumps(err).encode()))


# --- success -----------------------------------------------------------------


LISTING = {
    "projects": [{"id": "p-1", "name": "Alpha", "description": "first"}, {"id": "p-2", "name": "Beta"}],
    "quota": {"max_active": 5, "active": 2, "can_create": True, "denied_reasons": None},
    "projects_in_use": True,
}


@pytest.mark.parametrize("source", ["env", "config"])
def test_list_ignores_a_malformed_project_selection(server, monkeypatch, source):
    from comfy_cli.config_manager import ConfigManager

    if source == "env":
        monkeypatch.setenv(cloud_project.ENV_VAR, "p 1")
    else:
        ConfigManager().config.set("DEFAULT", cloud_project.CONFIG_KEY, "%(user_id)s")
    server["answer"] = (200, LISTING)
    result = _invoke("list")
    assert result.exit_code == 0, result.output
    assert "x-comfy-project-id" not in server["sent"][0]["headers"]


def test_list_normalizes_a_mistyped_quota(server):
    quota = {"max_active": "2", "active": 1, "can_create": False, "denied_reasons": 7, "extra": 1}
    server["answer"] = (200, {**LISTING, "quota": quota})
    data = _envelope(_invoke("list").output)["data"]
    assert data["quota"] == {"max_active": None, "active": 1, "can_create": False, "denied_reasons": None}
    result = _invoke("list", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Active projects: 1\n" in result.output
    assert "New projects cannot be created." in result.output


def test_list_pretty_omits_a_missing_limit_and_count(server):
    server["answer"] = (200, {**LISTING, "quota": {"can_create": True}})
    result = _invoke("list", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Active projects" not in result.output


def test_list_emits_projects_and_quota_without_the_project_header(server, monkeypatch):
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-selected")
    server["answer"] = (200, LISTING)
    result = _invoke("list")
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["ok"] is True
    assert env["command"] == "cloud project list"
    assert env["data"] == LISTING
    sent = server["sent"][0]
    assert (sent["method"], sent["url"]) == ("GET", BASE)
    assert "x-comfy-project-id" not in sent["headers"]
    assert sent["headers"]["x-api-key"] == "test-key"


def test_list_pretty_shows_the_table_and_a_blocked_quota(server):
    server["answer"] = (
        200,
        {
            **LISTING,
            "quota": {
                "max_active": 2,
                "active": 2,
                "can_create": False,
                "denied_reasons": {"can_create": "limit_reached"},
            },
        },
    )
    result = _invoke("list", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Alpha" in result.output and "p-2" in result.output
    assert "Active projects: 2 of 2" in result.output
    assert "New projects cannot be created: the workspace is at its project limit" in result.output


@pytest.mark.parametrize(
    ("reason", "shown"),
    [
        ("permission_denied", "your role does not allow creating projects"),
        ("frozen", "the workspace's plan no longer includes Projects"),
        ("some_new_rule", "some_new_rule"),
    ],
)
def test_list_pretty_names_why_create_is_denied(server, reason, shown):
    quota = {"max_active": 2, "active": 0, "can_create": False, "denied_reasons": {"can_create": reason}}
    server["answer"] = (200, {**LISTING, "quota": quota})
    result = _invoke("list", json_mode=False)
    assert result.exit_code == 0, result.output
    assert f"New projects cannot be created: {shown}" in " ".join(result.output.split())


def test_list_json_passes_denied_reasons_through_and_validates(server):
    import jsonschema

    from comfy_cli.discovery import COMMAND_SCHEMAS, _read_schema

    quota = {"max_active": 2, "active": 2, "can_create": False, "denied_reasons": {"can_create": "limit_reached"}}
    server["answer"] = (200, {**LISTING, "quota": quota})
    data = _envelope(_invoke("list").output)["data"]
    assert data["quota"]["denied_reasons"] == {"can_create": "limit_reached"}
    assert data["projects_in_use"] is True
    jsonschema.validate(data, _read_schema(COMMAND_SCHEMAS["comfy cloud project list"]))


def test_list_rejects_a_body_without_projects(server):
    server["answer"] = (200, {"items": []})
    result = _invoke("list")
    assert result.exit_code == 1
    assert _envelope(result.output)["error"]["code"] == "cloud_http_error"


def test_create_posts_name_and_description(server):
    server["answer"] = (201, {"id": "p-new", "name": "Gamma", "description": "d"})
    result = _invoke("create", "Gamma", "--description", "d")
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"] == {"project": {"id": "p-new", "name": "Gamma", "description": "d"}}
    assert env["changed"] is True
    sent = server["sent"][0]
    assert (sent["method"], sent["url"], sent["body"]) == ("POST", BASE, {"name": "Gamma", "description": "d"})


def test_create_without_description_sends_only_the_name(server):
    server["answer"] = (201, {"id": "p-new", "name": "Gamma"})
    result = _invoke("create", "Gamma", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Created cloud project Gamma (p-new)" in result.output
    assert server["sent"][0]["body"] == {"name": "Gamma"}


def test_members_escapes_the_project_id_and_passes_workspace_access(server, monkeypatch):
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-selected")
    body = {"members": [{"user_id": "u-1", "role": "editor"}], "workspace_access": [{"role": "owner"}]}
    server["answer"] = (200, body)
    result = _invoke("members", "a/b%c?d")
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"] == {"project_id": "a/b%c?d", **body}
    sent = server["sent"][0]
    assert sent["url"] == f"{BASE}/a%2Fb%25c%3Fd/members"
    assert "x-comfy-project-id" not in sent["headers"]


def test_members_without_workspace_access_omits_it(server):
    server["answer"] = (200, {"members": []})
    result = _invoke("members", "p-1")
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"] == {"project_id": "p-1", "members": []}


def test_set_role_puts_an_open_string_role(server):
    server["answer"] = (200, {"user_id": "u/1", "role": "custom_role"})
    result = _invoke("set-role", "p-1", "u/1", "--role", "custom_role")
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["command"] == "cloud project set-role"
    assert env["changed"] is True
    assert env["data"] == {
        "project_id": "p-1",
        "user_id": "u/1",
        "role": "custom_role",
        "member": {"user_id": "u/1", "role": "custom_role"},
    }
    sent = server["sent"][0]
    assert (sent["method"], sent["url"], sent["body"]) == ("PUT", f"{BASE}/p-1/members/u%2F1", {"role": "custom_role"})


def test_create_pretty(server):
    server["answer"] = (201, {"id": "p-new", "name": "[red]Gamma"})
    result = _invoke("create", "Gamma", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Created cloud project [red]Gamma (p-new)" in result.output


def test_members_pretty(server):
    server["answer"] = (200, {"members": [{"user_id": "u-1", "email": "a@example.com", "role": "editor"}]})
    result = _invoke("members", "p-1", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "u-1" in result.output and "a@example.com" in result.output and "editor" in result.output


def test_set_role_pretty(server):
    server["answer"] = (200, None)
    result = _invoke("set-role", "p-1", "u-1", "--role", "viewer", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "u-1 → viewer" in result.output


def test_remove_member_pretty(server):
    server["answer"] = (204, None)
    result = _invoke("remove-member", "p-1", "u-1", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Removed u-1 from the cloud project" in result.output


@pytest.mark.parametrize(("args", "body"), [(("create", "Gamma"), [1]), (("members", "p-1"), {"members": "x"})])
def test_create_and_members_reject_an_unexpected_body(server, args, body):
    server["answer"] = (200, body)
    result = _invoke(*args)
    assert result.exit_code == 1
    assert _envelope(result.output)["error"]["code"] == "cloud_http_error"


def test_remove_member_deletes_and_accepts_an_empty_204(server):
    server["answer"] = (204, None)
    result = _invoke("remove-member", "p-1", "u-1")
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"] == {"project_id": "p-1", "user_id": "u-1", "removed": True}
    assert env["changed"] is True
    sent = server["sent"][0]
    assert (sent["method"], sent["url"], sent["body"]) == ("DELETE", f"{BASE}/p-1/members/u-1", None)


def test_payloads_validate_against_their_schemas(server):
    import jsonschema

    from comfy_cli.discovery import COMMAND_SCHEMAS, _read_schema

    cases = [
        (("list",), (200, LISTING)),
        (("create", "Gamma"), (201, {"id": "p-new"})),
        (("members", "p-1"), (200, {"members": [], "workspace_access": []})),
        (("set-role", "p-1", "u-1", "--role", "editor"), (200, {})),
        (("remove-member", "p-1", "u-1"), (204, None)),
    ]
    for args, answer in cases:
        server["answer"] = answer
        result = _invoke(*args)
        assert result.exit_code == 0, result.output
        schema = _read_schema(COMMAND_SCHEMAS[f"comfy cloud project {args[0]}"])
        jsonschema.validate(_envelope(result.output)["data"], schema)


# --- refusals ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (403, "projects_not_available", "Projects is not enabled for this workspace"),
        (403, "permission_denied", "Your role does not allow this"),
        (403, "project_frozen", "frozen"),
        (404, "not_found", "no such cloud project or member"),
        (409, "project_name_taken", "already exists"),
        (409, "project_limit_reached", "limit of active cloud projects"),
        (422, "not_workspace_member", "not a member of this workspace"),
        (400, "invalid_request", "not valid"),
    ],
)
def test_each_refusal_maps_to_a_clear_message(server, status, code, message):
    server["answer"] = _refusal(status, code)
    result = _invoke("set-role", "p-secret", "u-1", "--role", "viewer")
    assert result.exit_code == 1
    error = _envelope(result.output)["error"]
    assert error["code"] == "cloud_project_management_refused"
    assert message in error["message"]
    assert error["hint"]
    assert error["details"]["reason"] == code
    assert error["details"]["status"] == status
    assert "server_message" not in error["details"]
    assert "p-secret" not in error["message"]


def test_permission_denied_names_the_permission(server):
    server["answer"] = _refusal(403, "permission_denied", {"permission": "project.members.manage"})
    error = _envelope(_invoke("set-role", "p-1", "u-1", "--role", "editor").output)["error"]
    assert "project.members.manage" in error["message"]
    assert error["details"]["permission"] == "project.members.manage"


def test_permission_denied_without_a_named_permission(server):
    server["answer"] = _refusal(403, "permission_denied", {})
    error = _envelope(_invoke("set-role", "p-1", "u-1", "--role", "editor").output)["error"]
    assert error["message"] == "Your role does not allow this"
    assert "permission" not in error["details"]


def test_not_workspace_member_lists_the_user_ids(server):
    server["answer"] = _refusal(422, "not_workspace_member", {"user_ids": ["u-7", "u-8"]})
    error = _envelope(_invoke("set-role", "p-1", "u-7", "--role", "viewer").output)["error"]
    assert "u-7, u-8" in error["message"]
    assert error["details"]["user_ids"] == ["u-7", "u-8"]


def test_project_limit_on_create(server):
    server["answer"] = _refusal(409, "project_limit_reached", {"max_active": 2, "active": 2})
    result = _invoke("create", "Gamma")
    assert result.exit_code == 1
    error = _envelope(result.output)["error"]
    assert error["code"] == "cloud_project_management_refused"
    assert "limit of active cloud projects" in error["message"]
    assert error["details"] == {"status": 409, "reason": "project_limit_reached", "operation": "create"}


def test_invalid_request_on_create_names_the_fields(server):
    server["answer"] = _refusal(400, "invalid_request", {"fields": ["name", "description", "\x1b[31mbad"]})
    result = _invoke("create", "x" * 81)
    assert result.exit_code == 1
    error = _envelope(result.output)["error"]
    assert error["code"] == "cloud_project_management_refused"
    assert error["message"] == "Comfy Cloud refused these fields as not valid: name, description"
    assert error["details"]["reason"] == "invalid_request"
    assert error["details"]["fields"] == ["name", "description"]
    assert "80" in error["hint"]


def test_invalid_request_without_fields(server):
    server["answer"] = _refusal(400, "invalid_request")
    error = _envelope(_invoke("set-role", "p-1", "u-1", "--role", "boss").output)["error"]
    assert error["message"] == "Comfy Cloud refused the request as not valid"
    assert "fields" not in error["details"]


def test_a_5xx_carrying_a_refusal_code_is_a_server_failure(server):
    server["answer"] = _refusal(502, "not_found")
    error = _envelope(_invoke("members", "p-1").output)["error"]
    assert error["code"] == "cloud_http_error"


def test_selected_project_never_turns_a_refusal_into_cloud_project_refused(server, monkeypatch):
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-selected")
    server["answer"] = _refusal(404, "not_found")
    error = _envelope(_invoke("members", "p-1").output)["error"]
    assert error["code"] == "cloud_project_management_refused"


def test_a_refusal_wrapped_in_an_error_object_is_not_mapped(server):
    body = json.dumps({"error": {"code": "not_found"}}).encode()
    server["answer"] = urllib.error.HTTPError(BASE, 404, "err", {}, io.BytesIO(body))
    error = _envelope(_invoke("members", "p-1").output)["error"]
    assert error["code"] == "cloud_http_error"


def test_a_signed_in_session_sends_its_bearer_token(server, monkeypatch):
    monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "session-jwt")
    server["answer"] = (200, LISTING)
    result = _invoke("list")
    assert result.exit_code == 0, result.output
    headers = server["sent"][0]["headers"]
    assert headers["authorization"] == "Bearer session-jwt"
    assert "x-api-key" not in headers


@pytest.mark.parametrize(("status", "code"), [(401, "cloud_unauthorized"), (500, "cloud_http_error")])
def test_other_http_errors_use_the_shared_mapping(server, status, code):
    server["answer"] = urllib.error.HTTPError(BASE, status, "err", {}, io.BytesIO(b"oops"))
    error = _envelope(_invoke("list").output)["error"]
    assert error["code"] == code
    assert error["details"]["operation"] == "list"


@pytest.mark.parametrize("failure", ["url", "os", "http_client"])
def test_network_failure_does_not_echo_the_url(server, failure):
    import http.client

    server["answer"] = {
        "url": urllib.error.URLError(f"connection refused by {BASE}/p-secret"),
        "os": OSError(f"cannot reach {BASE}/p-secret"),
        "http_client": http.client.IncompleteRead(b"", 10),
    }[failure]
    result = _invoke("members", "p-secret")
    assert result.exit_code == 1
    error = _envelope(result.output)["error"]
    assert error["code"] == "cloud_http_error"
    assert error["message"] == "members failed: connection error"
    assert "p-secret" not in json.dumps(error)


def test_no_credential_is_cloud_not_configured(server, monkeypatch):
    from comfy_cli.target import Target

    monkeypatch.setattr(
        "comfy_cli.target.resolve_target", lambda **kw: Target(kind="cloud", base_url="https://cloud.comfy.org")
    )
    result = _invoke("list")
    assert result.exit_code == 1
    assert _envelope(result.output)["error"]["code"] == "cloud_not_configured"
    assert server["sent"] == []


# --- local id validation -----------------------------------------------------


@pytest.mark.parametrize("bad", ["", ".", "..", "x" * 129, "p 1", "p-é", "p\tq"])
def test_bad_project_ids_are_refused_before_any_request(server, bad):
    for args in (["members", bad], ["remove-member", bad, "u-1"], ["set-role", bad, "u-1", "--role", "viewer"]):
        result = _invoke(*args)
        assert result.exit_code == 2, result.output
        assert "1-128 visible ASCII characters" in result.output
        if len(bad) > 2:
            assert bad not in result.output
    assert server["sent"] == []


@pytest.mark.parametrize("bad", ["", ".", "..", "y" * 129, "u 1", "u-\u00e9", "u\tv"])
def test_bad_user_ids_are_refused_before_any_request(server, bad):
    for args in (["remove-member", "p-1", bad], ["set-role", "p-1", bad, "--role", "viewer"]):
        result = _invoke(*args)
        assert result.exit_code == 2, result.output
        assert "a user id is 1-128 visible ASCII characters" in result.output
        if len(bad) > 2:
            assert bad not in result.output
    assert server["sent"] == []


def test_telemetry_redacts_management_arguments():
    from comfy_cli import tracking

    props = tracking.filter_command_kwargs(
        {"project_id": "p", "user_id": "u", "project_name": "n", "project_description": "d", "role": "viewer"}
    )
    assert props == {
        "project_id": "<redacted>",
        "user_id": "<redacted>",
        "project_name": "<redacted>",
        "project_description": "<redacted>",
        "role": "<redacted>",
    }


def test_project_group_help_shows_the_preview_marker():
    result = _invoke("--help", json_mode=False)
    assert result.exit_code == 0, result.output
    assert "Preview: available to workspaces with Projects enabled" in " ".join(result.output.split())


@pytest.mark.parametrize("body", [None, [1], "x"])
def test_create_with_an_unreadable_2xx_body_says_it_was_likely_created(server, body):
    server["answer"] = (201, body)
    result = _invoke("create", "Gamma")
    assert result.exit_code == 1
    error = _envelope(result.output)["error"]
    assert error["code"] == "cloud_http_error"
    assert "likely created" in error["message"]
    assert "comfy cloud project list" in error["hint"]
    assert "retry shortly" not in error["hint"]


@pytest.mark.parametrize(
    "args", [("create", "Gamma"), ("set-role", "p-1", "u-1", "--role", "viewer"), ("remove-member", "p-1", "u-1")]
)
@pytest.mark.parametrize("failure", ["timeout", "incomplete", "reset", "too_large"])
def test_a_mutation_that_lost_its_answer_reports_an_unknown_outcome(server, args, failure):
    import http.client

    from comfy_cli.http import ResponseTooLarge

    server["answer"] = {
        "timeout": TimeoutError("timed out"),
        "incomplete": http.client.IncompleteRead(b"", 10),
        "reset": ConnectionResetError("reset"),
        "too_large": ResponseTooLarge(f"response from {BASE}/p-1 exceeds cap"),
    }[failure]
    error = _envelope(_invoke(*args).output)["error"]
    assert error["code"] == "cloud_http_error"
    assert "unknown" in error["message"]
    assert "before retrying" in error["hint"]
    assert ("project list" if args[0] == "create" else "project members") in error["hint"]


def test_a_mutation_that_never_connected_is_a_connection_error(server):
    server["answer"] = urllib.error.URLError("connection refused")
    error = _envelope(_invoke("create", "Gamma").output)["error"]
    assert error["message"] == "create failed: connection error"


def test_a_plain_http_base_url_is_an_unsafe_url(server, monkeypatch):
    monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "http://cloud.example.test")
    error = _envelope(_invoke("list").output)["error"]
    assert error["message"] == "list failed: unsafe URL"
    assert "set-base-url" in error["hint"]
    assert server["sent"] == []


@pytest.mark.parametrize("key", ["k\u00e9y-\u20ac", "key\nX-Evil: 1"])
def test_a_credential_no_header_can_carry_is_refused_before_sending(server, monkeypatch, key):
    monkeypatch.setenv("COMFY_CLOUD_API_KEY", key)
    error = _envelope(_invoke("create", "Gamma").output)["error"]
    assert error["code"] == "cloud_http_error"
    assert "credential" in error["message"]
    assert "unsafe" not in error["message"]
    assert "comfy cloud login" in error["hint"]
    assert server["sent"] == []


@pytest.mark.parametrize(
    "args", [("create", "Gamma"), ("set-role", "p-1", "u-1", "--role", "viewer"), ("remove-member", "p-1", "u-1")]
)
def test_a_value_error_after_sending_a_mutation_is_an_unknown_outcome(server, args):
    server["answer"] = ValueError("bad response")
    error = _envelope(_invoke(*args).output)["error"]
    assert "unknown" in error["message"]
    assert "credential" not in error["message"]
    assert "before retrying" in error["hint"]


def test_a_value_error_after_sending_a_read_is_an_unexpected_response(server):
    server["answer"] = ValueError("bad response")
    error = _envelope(_invoke("list").output)["error"]
    assert error["message"] == "unexpected response from Comfy Cloud during list"


def test_create_answered_with_an_oversized_integer_says_it_was_likely_created(server, monkeypatch):
    import comfy_cli.http as http_mod

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", lambda req, timeout=None: _Resp(201, b"9" * 5000))
    error = _envelope(_invoke("create", "Gamma").output)["error"]
    assert "likely created" in error["message"]


def test_not_workspace_member_drops_odd_ids_and_caps_the_list(server):
    ids = [f"u-{n}" for n in range(30)]
    server["answer"] = _refusal(422, "not_workspace_member", {"user_ids": ["\x1b[31mevil", "u x", *ids]})
    error = _envelope(_invoke("set-role", "p-1", "u-1", "--role", "viewer").output)["error"]
    assert error["details"]["user_ids"] == ids[:20]
    assert "\x1b" not in error["message"] and "u-20" not in error["message"]


@pytest.mark.parametrize(
    ("args", "hint"),
    [
        (("list",), "may not be available for this workspace"),
        (("create", "Gamma"), "may not be available for this workspace"),
        (("members", "p-1"), "check the ids"),
    ],
)
@pytest.mark.parametrize("coded", [True, False])
def test_404_hint_depends_on_the_operation(server, args, hint, coded):
    server["answer"] = (
        _refusal(404, "not_found") if coded else urllib.error.HTTPError(BASE, 404, "err", {}, io.BytesIO(b"nope"))
    )
    error = _envelope(_invoke(*args).output)["error"]
    assert hint in error["hint"]


@pytest.mark.parametrize(
    ("args", "command"),
    [
        (("list",), "cloud project list"),
        (("create", "demo"), "cloud project create"),
        (("members", "p1"), "cloud project members"),
        (("set-role", "p1", "u1", "--role", "editor"), "cloud project set-role"),
        (("remove-member", "p1", "u1"), "cloud project remove-member"),
    ],
)
def test_a_refusal_envelope_names_the_subcommand(server, args, command):
    server["answer"] = _refusal(403, "permission_denied", {"permission": "project_members write"})
    env = _envelope(_invoke(*args).output)
    assert env["ok"] is False
    assert env["command"] == command


def test_an_uncoded_refusal_envelope_names_the_subcommand(server):
    server["answer"] = urllib.error.HTTPError(BASE, 403, "err", {}, io.BytesIO(b'{"message":"Forbidden"}'))
    env = _envelope(_invoke("set-role", "p1", "u1", "--role", "editor").output)
    assert env["error"]["code"] == "cloud_unauthorized"
    assert env["command"] == "cloud project set-role"


def test_no_credential_envelope_names_the_subcommand(server, monkeypatch):
    from comfy_cli.target import Target

    monkeypatch.setattr(
        "comfy_cli.target.resolve_target", lambda **kw: Target(kind="cloud", base_url="https://cloud.comfy.org")
    )
    env = _envelope(_invoke("members", "p1").output)
    assert env["error"]["code"] == "cloud_not_configured"
    assert env["command"] == "cloud project members"
    assert server["sent"] == []
