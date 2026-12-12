"""`comfy storage daemon-credential issue|ls|revoke` against a loopback stub of Asset Manager's admin API.

Each test reads what the stub received, so a resend or a request that should never have gone out shows.
"""

from __future__ import annotations

import http.server
import json
import os
import stat
import sys
import threading
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli import storage_api
from comfy_cli.caller import Caller
from comfy_cli.cmdline import app

_SCHEMAS = Path(__file__).resolve().parents[3] / "comfy_cli" / "schemas"
_ROUTE = "/asset-manager/v1/storage-daemon-credentials"
_ID = "cred-0123456789abcdef0123456789abcdef"
_SECRET = f"{_ID}.c2VjcmV0LW9ubHktdGhlLXN0dWItaG9sZHMtdGhpcy10b2tlbg"
_ISSUED = {"credential_id": _ID, "secret": _SECRET}
_REVOKE_TEXT = f"Revoke storage daemon credential {_ID}?"


@dataclass
class Reply:
    status: int
    body: object = None
    raw: bytes | None = None
    #: Send half the body as one chunk, then close before the last chunk, as a cut-off answer does.
    truncated: bool = False


@dataclass
class Received:
    method: str
    path: str
    query: dict[str, list[str]]
    authorization: str | None
    api_key: str | None


@dataclass
class AdminAPI:
    """Answers each request with the next scripted reply, or with `default` once they run out."""

    replies: list[Reply] = field(default_factory=list)
    default: Reply | None = None
    received: list[Received] = field(default_factory=list)

    def answer(self, request: Received) -> Reply:
        self.received.append(request)
        if self.replies:
            return self.replies.pop(0)
        assert self.default is not None, f"unscripted request {request.method} {request.path}"
        return self.default

    def sent(self, method: str) -> list[Received]:
        return [request for request in self.received if request.method == method]


def _refusal(status: int, code: str, message: str) -> Reply:
    return Reply(status, {"code": code, "message": message})


@pytest.fixture
def admin_api(monkeypatch) -> Iterator[AdminAPI]:
    api = AdminAPI()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            reply = api.answer(
                Received(
                    method=self.command,
                    path=parsed.path,
                    query=urllib.parse.parse_qs(parsed.query),
                    authorization=self.headers.get("Authorization"),
                    api_key=self.headers.get("X-API-Key"),
                )
            )
            payload = (
                reply.raw if reply.raw is not None else b"" if reply.body is None else json.dumps(reply.body).encode()
            )
            self.send_response(reply.status)
            if payload:
                self.send_header("Content-Type", "application/json")
            if reply.truncated:
                half = payload[: len(payload) // 2]
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(half):x}\r\n".encode() + half + b"\r\n")
                self.close_connection = True
                return
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_DELETE = _answer

        def log_message(self, *_args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("COMFY_ASSET_MANAGER_URL", f"http://127.0.0.1:{server.server_address[1]}/asset-manager")
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "person-token")
    try:
        yield api
    finally:
        server.shutdown()
        server.server_close()


def _invoke(*args: str, pretty: bool = False, input: str | None = None, columns: int = 400):
    output_flag = "--no-json" if pretty else "--json"
    return CliRunner().invoke(
        app, [output_flag, "storage", "daemon-credential", *args], env={"COLUMNS": str(columns)}, input=input
    )


def _envelope(result) -> dict:
    envelope = json.loads([line for line in result.stdout.splitlines() if line.strip()][-1])
    jsonschema.Draft202012Validator(
        json.loads((_SCHEMAS / "envelope.json").read_text(encoding="utf-8")),
        registry=_registry(),
    ).validate(envelope)
    return envelope


def _registry():
    from referencing import Registry, Resource

    error = json.loads((_SCHEMAS / "error.json").read_text(encoding="utf-8"))
    return Registry().with_resources(
        [(name, Resource.from_contents(error)) for name in ("error.json", "https://comfy.org/schemas/error.json")]
    )


def _validate(data: dict, schema: str) -> None:
    jsonschema.Draft202012Validator(json.loads((_SCHEMAS / f"{schema}.json").read_text(encoding="utf-8"))).validate(
        data
    )


def _signed_in(monkeypatch, token: str = "session-token", refreshed: str | None = "refreshed-token") -> list[str]:
    """Replace the env token with a stored sign-in; returns the tokens each refresh was told were refused."""
    monkeypatch.delenv("COMFY_CLOUD_AUTH_TOKEN")
    session = type("Session", (), {"access_token": token, "base_url": "https://testcloud.comfy.org"})()
    monkeypatch.setattr("comfy_cli.storage_api.credentials.get_session", lambda *, refresh: session)
    refused: list[str] = []
    monkeypatch.setattr(
        "comfy_cli.storage_api.credentials.refreshed_access_token",
        lambda rejected: refused.append(rejected) or refreshed,
    )
    return refused


def _promptable(monkeypatch, answer: bool, asked: list[str]) -> None:
    monkeypatch.setattr("comfy_cli.interaction.detect_caller", lambda: Caller("user", agentic=False, source_env=None))
    monkeypatch.setattr("comfy_cli.interaction._skip_prompt_flag", lambda: False)
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda question: asked.append(question) or answer)


# --- Scenario 1: issue to a file ---------------------------------------------


@pytest.mark.parametrize("pretty", [True, False], ids=["pretty", "json"])
def test_issue_writes_the_token_to_a_new_owner_only_file_and_never_prints_it(admin_api, tmp_path, pretty) -> None:
    admin_api.replies = [Reply(201, _ISSUED)]
    secret_file = tmp_path / "daemon.token"

    result = _invoke("issue", "--secret-file", str(secret_file), pretty=pretty)

    assert result.exit_code == 0, result.output
    assert secret_file.read_text(encoding="utf-8") == _SECRET
    if sys.platform != "win32":
        assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    lines = result.output.splitlines()
    assert lines and all(_SECRET not in line and _SECRET.split(".", 1)[1] not in line for line in lines)
    if pretty:
        assert _ID in result.output
        assert str(secret_file) in result.output
        assert f"Next: run each storage daemon with {secret_file} as its credential file" in result.output
    else:
        data = _envelope(result)["data"]
        assert data == {"credential_id": _ID, "secret_file": str(secret_file)}
        _validate(data, "storage_daemon_credential_issue")
    assert [(request.method, request.path) for request in admin_api.received] == [("POST", _ROUTE)]


def test_issue_refuses_an_existing_secret_file_before_any_call(admin_api, tmp_path) -> None:
    secret_file = tmp_path / "daemon.token"
    secret_file.write_text("a running daemon's token", encoding="utf-8")

    result = _invoke("issue", "--secret-file", str(secret_file))

    assert result.exit_code == 1
    assert _envelope(result)["error"]["code"] == "storage_secret_file_exists"
    assert secret_file.read_text(encoding="utf-8") == "a running daemon's token"
    assert admin_api.received == []


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need privileges on Windows")
def test_issue_refuses_a_dangling_symlink_as_an_existing_file(admin_api, tmp_path) -> None:
    secret_file = tmp_path / "daemon.token"
    secret_file.symlink_to(tmp_path / "elsewhere")

    result = _invoke("issue", "--secret-file", str(secret_file))

    assert _envelope(result)["error"]["code"] == "storage_secret_file_exists"
    assert not (tmp_path / "elsewhere").exists()
    assert admin_api.received == []


def test_issue_refuses_a_file_it_cannot_create_before_any_call(admin_api, tmp_path) -> None:
    result = _invoke("issue", "--secret-file", str(tmp_path / "missing-folder" / "daemon.token"))

    assert result.exit_code == 1
    assert _envelope(result)["error"]["code"] == "storage_secret_file_unwritable"
    assert admin_api.received == []


def test_a_failed_issue_leaves_no_secret_file_behind(admin_api, tmp_path) -> None:
    admin_api.replies = [_refusal(403, "not_permitted", "not one of Comfy's admins")]
    secret_file = tmp_path / "daemon.token"

    result = _invoke("issue", "--secret-file", str(secret_file))

    assert result.exit_code == 1
    assert not secret_file.exists()


def test_issue_without_a_secret_file_prints_the_token_once(admin_api) -> None:
    admin_api.replies = [Reply(201, _ISSUED)]

    result = _invoke("issue", pretty=True)

    assert result.exit_code == 0, result.output
    assert result.output.count(_SECRET) == 1
    assert [line.strip() for line in result.output.splitlines()].count(_SECRET) == 1


def test_an_81_character_secret_stays_on_one_line_at_80_columns(admin_api) -> None:
    secret = f"{'6f1c2b9e-3d4a-4f5b-8c7d-9e0f1a2b3c4d'}.{'A' * 44}"
    assert len(secret) == 81
    admin_api.replies = [Reply(201, {"credential_id": "6f1c2b9e-3d4a-4f5b-8c7d-9e0f1a2b3c4d", "secret": secret})]

    result = _invoke("issue", pretty=True, columns=80)

    assert result.exit_code == 0, result.output
    assert secret in result.output.splitlines()


# --- Scenario 2: list ---------------------------------------------------------


def _row(number: int, **extra: str) -> dict:
    return {"credential_id": f"cred-{number}", "scope": "comfy", "created_at": f"2026-12-1{number}T10:00:00Z", **extra}


_PAGES = [
    Reply(200, {"credentials": [_row(5), _row(4)], "next_page_token": "after-4"}),
    Reply(
        200,
        {
            "credentials": [
                _row(
                    3,
                    revoked_at="2026-12-13T11:00:00Z",
                    last_poll_at="2026-12-13T10:59:50Z",
                    last_daemon_version="1.0.0",
                )
            ],
            "next_page_token": "after-3",
        },
    ),
    Reply(200, {"credentials": [_row(2)]}),
]


def test_ls_walks_every_page_and_prints_a_row_per_credential(admin_api) -> None:
    admin_api.replies = list(_PAGES)

    result = _invoke("ls", pretty=True)

    assert result.exit_code == 0, result.output
    assert [request.query.get("page_token") for request in admin_api.received] == [None, ["after-4"], ["after-3"]]
    assert all(request.query["page_size"] == ["100"] for request in admin_api.received)
    lines = result.output.splitlines()
    assert lines[0].split() == ["ID", "SCOPE", "ISSUED", "REVOKED", "LAST", "POLL", "RELEASE"]
    rows = [line.split() for line in lines[1:] if line.strip()]
    assert [row[0] for row in rows] == ["cred-5", "cred-4", "cred-3", "cred-2"]
    assert rows[2] == [
        "cred-3",
        "comfy",
        "2026-12-13T10:00:00Z",
        "2026-12-13T11:00:00Z",
        "2026-12-13T10:59:50Z",
        "1.0.0",
    ]
    assert rows[0] == ["cred-5", "comfy", "2026-12-15T10:00:00Z", "-", "-", "-"]


def test_ls_too_wide_for_the_terminal_prints_each_credential_whole(admin_api) -> None:
    credential_id = "6f1c2b9e-3d4a-4f5b-8c7d-9e0f1a2b3c4d"
    polled = "2026-12-13T10:59:50.123456Z"
    admin_api.replies = [
        Reply(
            200,
            {"credentials": [_row(3, credential_id=credential_id, last_poll_at=polled, last_daemon_version="1.0.0")]},
        )
    ]

    result = _invoke("ls", pretty=True, columns=80)

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines()]
    assert credential_id in lines
    assert f"LAST POLL: {polled}" in lines
    assert "RELEASE: 1.0.0" in lines
    assert "…" not in result.output


def test_ls_json_holds_every_page_as_the_api_answered(admin_api) -> None:
    admin_api.replies = list(_PAGES)

    data = _envelope(_invoke("ls"))["data"]

    assert [row["credential_id"] for row in data["credentials"]] == ["cred-5", "cred-4", "cred-3", "cred-2"]
    assert data["credentials"][2]["last_daemon_version"] == "1.0.0"
    _validate(data, "storage_daemon_credential_ls")


def test_ls_stops_at_the_page_ceiling(admin_api, monkeypatch) -> None:
    pages = iter(range(10_000))
    admin_api.default = None
    monkeypatch.setattr(
        admin_api,
        "answer",
        lambda request: (
            admin_api.received.append(request)
            or Reply(200, {"credentials": [], "next_page_token": f"page-{next(pages)}"})
        ),
    )

    error = _envelope(_invoke("ls"))["error"]

    assert error["code"] == "storage_server_error"
    assert error["details"]["pages"] == storage_api.MAX_PAGES == 1000
    assert len(admin_api.received) == 1000


def test_ls_refuses_a_repeated_page_token(admin_api) -> None:
    admin_api.default = Reply(200, {"credentials": [], "next_page_token": "same"})

    error = _envelope(_invoke("ls"))["error"]

    assert error["code"] == "storage_server_error"
    assert len(admin_api.received) == 2


def test_ls_with_no_credentials_says_so(admin_api) -> None:
    admin_api.replies = [Reply(200, {"credentials": []})]

    result = _invoke("ls", pretty=True)

    assert result.exit_code == 0
    assert "No storage daemon credentials." in result.output


# --- Scenario 3: revoke -------------------------------------------------------


def test_revoke_warns_asks_then_prints_revoked(admin_api, monkeypatch) -> None:
    admin_api.replies = [Reply(204)]
    asked: list[str] = []
    _promptable(monkeypatch, True, asked)

    result = _invoke("revoke", _ID, pretty=True)

    assert result.exit_code == 0, result.output
    assert asked == [_REVOKE_TEXT]
    assert "Every storage daemon holding credential" in result.output
    assert f"Revoked storage daemon credential {_ID}." in result.output
    assert [(request.method, request.path) for request in admin_api.received] == [("DELETE", f"{_ROUTE}/{_ID}")]


def test_revoke_declined_sends_nothing(admin_api, monkeypatch) -> None:
    asked: list[str] = []
    _promptable(monkeypatch, False, asked)

    result = _invoke("revoke", _ID, pretty=True)

    assert result.exit_code == 0
    assert asked == [_REVOKE_TEXT]
    assert "Revoked" not in result.output
    assert admin_api.received == []


def test_revoke_yes_skips_the_question(admin_api, monkeypatch) -> None:
    admin_api.replies = [Reply(204)]
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda _question: pytest.fail("asked despite --yes"))

    envelope = _envelope(_invoke("revoke", _ID, "--yes"))

    assert envelope["ok"] is True
    # Asset Manager answers a repeated revoke the same way, so whether anything changed is unknown.
    assert "changed" not in envelope
    _validate(envelope["data"], "storage_daemon_credential_revoke")
    assert envelope["data"] == {"credential_id": _ID, "revoked": True}


def test_revoke_without_yes_where_nothing_can_answer_is_refused(admin_api) -> None:
    error = _envelope(_invoke("revoke", _ID))["error"]

    assert error["code"] == "storage_revoke_needs_confirm"
    assert error["details"]["credential_id"] == _ID
    assert admin_api.received == []


def test_revoke_escapes_the_id_in_the_path(admin_api) -> None:
    admin_api.replies = [_refusal(404, "missing", "Comfy holds no credential with this id")]

    _invoke("revoke", "a/b?c", "--yes")

    assert admin_api.received[0].path == f"{_ROUTE}/a%2Fb%3Fc"


@pytest.mark.parametrize("credential_id", ["", "  ", _SECRET], ids=["empty", "blank", "pasted-secret"])
def test_revoke_refuses_an_id_asset_manager_never_issues_before_any_call_or_prompt(
    admin_api, monkeypatch, credential_id
) -> None:
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda _question: pytest.fail("prompted"))

    result = _invoke("revoke", credential_id, pretty=True)

    assert result.exit_code == 1
    assert "storage_invalid_credential_id" in result.output
    assert _SECRET.split(".", 1)[1] not in result.output
    assert admin_api.received == []


# --- Scenario 4: refusals -----------------------------------------------------

_COMMANDS = {
    "issue": (("issue",), "POST"),
    "ls": (("ls",), "GET"),
    "revoke": (("revoke", _ID, "--yes"), "DELETE"),
}
_REFUSALS = [
    (401, "invalid_token", "a valid Cloud token is required", "storage_not_signed_in"),
    (403, "not_permitted", "not one of Comfy's admins", "storage_not_permitted"),
    (404, "missing", "Comfy holds no credential with this id", "storage_credential_not_found"),
    (503, "unavailable", "the token could not be checked; retry later", "storage_unavailable"),
    (500, "internal", "internal error", "storage_server_error"),
    (400, "invalid_request", "page_size must be 1 to 100", "storage_bad_request"),
]


@pytest.mark.parametrize("command", list(_COMMANDS))
@pytest.mark.parametrize(("status", "server_code", "message", "code"), _REFUSALS, ids=[r[1] for r in _REFUSALS])
def test_each_refusal_exits_1_with_its_code_and_message_and_sends_once(
    admin_api, command, status, server_code, message, code
) -> None:
    args, method = _COMMANDS[command]
    admin_api.default = _refusal(status, server_code, message)

    result = _invoke(*args)

    assert result.exit_code == 1
    envelope = _envelope(result)
    assert envelope["ok"] is False
    assert envelope["command"] == f"storage daemon-credential {command}"
    assert envelope["error"]["code"] == code
    assert envelope["error"]["message"] == message
    operation = {"ls": "list"}.get(command, command)
    assert envelope["error"]["details"] == {"operation": operation, "status": status, "server_code": server_code}
    # A handed-in token is never refreshed, so even a 401 is sent once.
    assert [request.method for request in admin_api.received] == [method]


@pytest.mark.parametrize("command", list(_COMMANDS))
def test_a_refusal_in_pretty_mode_prints_its_code_and_message(admin_api, command) -> None:
    admin_api.default = _refusal(403, "not_permitted", "not one of Comfy's admins")

    result = _invoke(*_COMMANDS[command][0], pretty=True)

    assert result.exit_code == 1
    assert "not_permitted" in result.output
    assert "not one of Comfy's admins" in result.output


def test_a_404_with_another_code_keeps_asset_managers_message(admin_api) -> None:
    admin_api.default = _refusal(404, "not_found", "no route matches DELETE /v1/storage-daemon-credentials/")

    error = _envelope(_invoke("ls"))["error"]

    assert error["code"] == "storage_endpoint_not_found"
    assert error["message"] == "no route matches DELETE /v1/storage-daemon-credentials/"
    assert error["details"]["server_code"] == "not_found"


@pytest.mark.parametrize("command", list(_COMMANDS))
def test_a_bare_404_names_the_url_not_a_missing_credential(admin_api, command) -> None:
    admin_api.default = Reply(404)

    error = _envelope(_invoke(*_COMMANDS[command][0]))["error"]

    assert error["code"] == "storage_endpoint_not_found"
    assert "?" not in error["message"]


@pytest.mark.parametrize("command", list(_COMMANDS))
def test_a_401_on_the_stored_sign_in_refreshes_once_and_resends(admin_api, monkeypatch, command) -> None:
    args, method = _COMMANDS[command]
    refused = _signed_in(monkeypatch)
    success = {"issue": Reply(201, _ISSUED), "ls": Reply(200, {"credentials": []}), "revoke": Reply(204)}[command]
    admin_api.replies = [_refusal(401, "invalid_token", "a valid Cloud token is required"), success]

    result = _invoke(*args)

    assert result.exit_code == 0, result.output
    assert refused == ["session-token"]
    assert [(r.method, r.authorization) for r in admin_api.received] == [
        (method, "Bearer session-token"),
        (method, "Bearer refreshed-token"),
    ]


def test_a_second_401_after_the_refresh_is_not_sent_a_third_time(admin_api, monkeypatch) -> None:
    _signed_in(monkeypatch)
    admin_api.default = _refusal(401, "invalid_token", "a valid Cloud token is required")

    error = _envelope(_invoke("ls"))["error"]

    assert error["code"] == "storage_not_signed_in"
    assert len(admin_api.received) == 2


def test_a_refresh_that_yields_no_new_token_surfaces_the_401(admin_api, monkeypatch) -> None:
    _signed_in(monkeypatch, refreshed=None)
    admin_api.default = _refusal(401, "invalid_token", "a valid Cloud token is required")

    assert _envelope(_invoke("issue"))["error"]["code"] == "storage_not_signed_in"
    assert len(admin_api.received) == 1


@pytest.mark.parametrize(
    "reply",
    [
        _refusal(500, "internal", "internal error"),
        _refusal(503, "unavailable", "the token could not be checked; retry later"),
        _refusal(502, "bad_gateway", "upstream"),
        Reply(201, {"credential_id": _ID}),
    ],
    ids=["500", "503", "502", "no-secret"],
)
def test_issue_is_never_resent_after_any_other_failure(admin_api, monkeypatch, reply) -> None:
    _signed_in(monkeypatch)
    admin_api.default = reply

    result = _invoke("issue")

    assert result.exit_code == 1
    assert len(admin_api.sent("POST")) == 1


def test_an_unreachable_asset_manager_is_a_server_error(monkeypatch) -> None:
    monkeypatch.setenv("COMFY_ASSET_MANAGER_URL", "http://127.0.0.1:9/asset-manager")
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "person-token")

    result = _invoke("ls")

    assert result.exit_code == 1
    assert _envelope(result)["error"]["code"] == "storage_server_error"


# --- Scenario 5: machine output -----------------------------------------------


def test_issue_json_without_a_secret_file_is_the_only_output_holding_the_secret(admin_api, tmp_path) -> None:
    admin_api.replies = [Reply(201, _ISSUED), Reply(201, _ISSUED), Reply(200, {"credentials": [_row(1)]})]

    issued = _envelope(_invoke("issue"))
    to_file = _invoke("issue", "--secret-file", str(tmp_path / "daemon.token"))
    listed = _invoke("ls")

    assert issued["data"] == _ISSUED
    assert issued["changed"] is True
    _validate(issued["data"], "storage_daemon_credential_issue")
    assert _SECRET not in to_file.output
    assert _SECRET not in listed.output


def test_every_command_is_registered_with_its_schema() -> None:
    from comfy_cli.discovery import COMMAND_SCHEMAS

    for command in ("issue", "ls", "revoke"):
        name = COMMAND_SCHEMAS[f"comfy storage daemon-credential {command}"]
        assert (_SCHEMAS / f"{name}.json").is_file()


# --- Scenario 6: where it calls -----------------------------------------------


def test_the_default_url_is_production_platform_apis_asset_manager_path(monkeypatch) -> None:
    monkeypatch.delenv("COMFY_ASSET_MANAGER_URL", raising=False)
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "person-token")

    client = storage_api.StorageClient.from_credentials()

    assert client.target.url("storage-daemon-credentials") == (
        "https://platformapi.comfy.org/asset-manager/v1/storage-daemon-credentials"
    )


def test_the_environment_overrides_the_url(monkeypatch) -> None:
    monkeypatch.setenv("COMFY_ASSET_MANAGER_URL", "https://testplatformapi.comfy.org/asset-manager/")
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "person-token")

    client = storage_api.StorageClient.from_credentials()

    assert client.target.base_url == "https://testplatformapi.comfy.org/asset-manager"


@pytest.mark.parametrize("command", list(_COMMANDS))
def test_a_plain_http_url_off_loopback_is_refused_before_any_token_is_read(monkeypatch, command) -> None:
    monkeypatch.setenv("COMFY_ASSET_MANAGER_URL", "http://platformapi.example/asset-manager")
    monkeypatch.setattr(
        "comfy_cli.storage_api.credentials.get_session", lambda **_kwargs: pytest.fail("read the sign-in")
    )
    monkeypatch.setattr("comfy_cli.http.target_auth_headers", lambda _target: pytest.fail("built auth headers"))

    error = _envelope(_invoke(*_COMMANDS[command][0]))["error"]

    assert error["code"] == "storage_insecure_url"
    assert error["details"]["source"] == "COMFY_ASSET_MANAGER_URL"


# --- Scenario 7: which token --------------------------------------------------


def test_the_handed_in_token_outranks_the_sign_in(admin_api, monkeypatch) -> None:
    monkeypatch.setattr(
        "comfy_cli.storage_api.credentials.get_session", lambda **_kwargs: pytest.fail("read the sign-in")
    )
    admin_api.replies = [Reply(200, {"credentials": []})]

    assert _invoke("ls").exit_code == 0
    assert admin_api.received[0].authorization == "Bearer person-token"


def test_the_stored_sign_in_is_sent_without_a_handed_in_token(admin_api, monkeypatch) -> None:
    _signed_in(monkeypatch)
    admin_api.replies = [Reply(200, {"credentials": []})]

    assert _invoke("ls").exit_code == 0
    assert admin_api.received[0].authorization == "Bearer session-token"


def test_a_workspace_api_key_is_never_sent(admin_api, monkeypatch) -> None:
    monkeypatch.delenv("COMFY_CLOUD_AUTH_TOKEN")
    monkeypatch.setenv("COMFY_CLOUD_API_KEY", "workspace-key")
    monkeypatch.setattr("comfy_cli.storage_api.credentials.get_session", lambda *, refresh: None)

    error = _envelope(_invoke("issue"))["error"]

    assert error["code"] == "storage_not_signed_in"
    assert "workspace API key is not accepted" in error["message"]
    assert admin_api.received == []


def test_another_clients_token_gets_not_permitted(admin_api, monkeypatch) -> None:
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "mcp-client-token")
    admin_api.default = _refusal(
        403, "not_permitted", "only Comfy's admins, signed in to Comfy's workspace through comfy-cli"
    )

    error = _envelope(_invoke("ls"))["error"]

    assert error["code"] == "storage_not_permitted"
    assert admin_api.received[0].authorization == "Bearer mcp-client-token"
    assert admin_api.received[0].api_key is None


def test_the_secret_file_path_is_not_tracked() -> None:
    from comfy_cli.tracking import filter_command_kwargs

    assert "secret_file" not in filter_command_kwargs({"secret_file": Path("/home/someone/daemon.token")})


def test_the_credential_id_is_redacted_in_tracking() -> None:
    from comfy_cli.tracking import filter_command_kwargs

    assert filter_command_kwargs({"credential_id": _ID}) == {"credential_id": "<redacted>"}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
def test_on_windows_the_secret_file_grants_access_to_its_owner_alone(admin_api, tmp_path) -> None:
    import subprocess

    admin_api.replies = [Reply(201, _ISSUED)]
    secret_file = tmp_path / "daemon.token"
    # pytest's folder grants only accounts the test allows, so let Users read it: a copied entry then shows.
    subprocess.run(["icacls", str(tmp_path), "/grant", "*S-1-5-32-545:(OI)(CI)R"], capture_output=True, check=True)

    result = _invoke("issue", "--secret-file", str(secret_file))

    assert result.exit_code == 0, result.output
    listed = subprocess.run(["icacls", str(secret_file)], capture_output=True, text=True, check=True).stdout
    entries = [line.lower() for line in listed.splitlines() if ":(" in line]
    # Nothing inherited from the folder, so its readers such as Users lose access. Beyond the
    # owner, only accounts that read every file, as root does on POSIX, may stay listed.
    assert not [entry for entry in entries if "(i)" in entry], listed
    others = ("nt authority\\system:", "builtin\\administrators:", "owner rights:")
    owner = f"\\{os.environ['USERNAME'].lower()}:(f)"
    assert [entry for entry in entries if owner in entry], listed
    assert [entry for entry in entries if owner not in entry and not any(o in entry for o in others)] == [], listed


def test_a_file_whose_access_cannot_be_limited_is_removed_before_any_call(admin_api, tmp_path, monkeypatch) -> None:
    def refused(_path) -> None:
        raise OSError("icacls, which sets the file's access, was not found")

    monkeypatch.setattr("comfy_cli.command.storage.command._restrict_to_owner", refused)
    secret_file = tmp_path / "daemon.token"

    error = _envelope(_invoke("issue", "--secret-file", str(secret_file)))["error"]

    assert error["code"] == "storage_secret_file_unwritable"
    assert not secret_file.exists()
    assert admin_api.received == []


def test_a_failed_write_whose_file_cannot_be_removed_names_the_file(admin_api, tmp_path, monkeypatch) -> None:
    admin_api.replies = [Reply(201, _ISSUED)]
    secret_file = tmp_path / "daemon.token"

    def full_disk(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("comfy_cli.command.storage.command.os.fsync", full_disk)
    monkeypatch.setattr("comfy_cli.command.storage.command._remove_quietly", lambda _path: False)

    error = _envelope(_invoke("issue", "--secret-file", str(secret_file)))["error"]

    assert f"{secret_file} may still hold it" in error["message"]
    assert "no copy of it is left" not in error["message"]
    assert f"revoke {_ID}" in error["message"]


def test_an_error_body_json_cannot_parse_still_maps_by_status(admin_api) -> None:
    admin_api.default = Reply(503, raw=b'{"code": ' + b"9" * 5000 + b"}")

    error = _envelope(_invoke("ls"))["error"]

    assert error["code"] == "storage_unavailable"


@pytest.mark.parametrize("command", list(_COMMANDS))
def test_a_cut_off_answer_is_a_server_error_and_never_resent(admin_api, command) -> None:
    args, method = _COMMANDS[command]
    admin_api.default = Reply(201 if command == "issue" else 200, _ISSUED, truncated=True)

    result = _invoke(*args)

    assert result.exit_code == 1
    assert _envelope(result)["error"]["code"] == "storage_server_error"
    assert [request.method for request in admin_api.received] == [method]


def test_os_open_creates_the_file_owner_only_even_under_a_permissive_umask(admin_api, tmp_path) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX modes")
    admin_api.replies = [Reply(201, _ISSUED)]
    previous = os.umask(0)
    try:
        result = _invoke("issue", "--secret-file", str(tmp_path / "daemon.token"))
    finally:
        os.umask(previous)

    assert result.exit_code == 0, result.output
    assert stat.S_IMODE((tmp_path / "daemon.token").stat().st_mode) == 0o600


def test_a_write_that_fails_after_issuing_names_the_credential_to_revoke_and_shows_no_secret(
    admin_api, tmp_path, monkeypatch
) -> None:
    admin_api.replies = [Reply(201, _ISSUED)]
    secret_file = tmp_path / "daemon.token"

    def full_disk(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("comfy_cli.command.storage.command.os.fsync", full_disk)

    result = _invoke("issue", "--secret-file", str(secret_file))

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_secret_file_unwritable"
    assert error["details"] == {"secret_file": str(secret_file), "credential_id": _ID}
    assert f"comfy storage daemon-credential revoke {_ID}" in error["message"]
    assert _SECRET not in result.output
    assert not secret_file.exists()


def test_a_file_created_after_the_existence_check_is_still_refused_and_kept(admin_api, tmp_path, monkeypatch) -> None:
    secret_file = tmp_path / "daemon.token"
    secret_file.write_text("a running daemon's token", encoding="utf-8")
    # The file appears between the check and the create, as a second issue racing this one would make it.
    monkeypatch.setattr("comfy_cli.command.storage.command.os.path.lexists", lambda _path: False)

    result = _invoke("issue", "--secret-file", str(secret_file))

    assert _envelope(result)["error"]["code"] == "storage_secret_file_exists"
    assert secret_file.read_text(encoding="utf-8") == "a running daemon's token"
    assert admin_api.received == []
