"""`comfy storage location ls|show|test` against a loopback stub of Asset Manager's admin API.

Each test reads what the stub received, so a resend or a request that should never have gone out shows.
"""

from __future__ import annotations

import http.server
import json
import threading
import time
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli.cmdline import app

_SCHEMAS = Path(__file__).resolve().parents[3] / "comfy_cli" / "schemas"
_ROUTE = "/asset-manager/v1/storage-locations"


@dataclass
class Reply:
    status: int
    body: object = None
    #: Seconds the stub waits before answering, as Asset Manager does while a test waits on a storage daemon.
    delay: float = 0.0


@dataclass
class Received:
    method: str
    path: str
    query: dict[str, list[str]]
    authorization: str | None
    #: The parsed JSON body, None where the request sent none.
    body: object = None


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


@pytest.fixture
def admin_api(monkeypatch) -> Iterator[AdminAPI]:
    api = AdminAPI()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            reply = api.answer(
                Received(
                    method=self.command,
                    path=parsed.path,
                    query=urllib.parse.parse_qs(parsed.query),
                    authorization=self.headers.get("Authorization"),
                    body=json.loads(sent) if sent else None,
                )
            )
            time.sleep(reply.delay)
            payload = b"" if reply.body is None else json.dumps(reply.body).encode()
            self.send_response(reply.status)
            if payload:
                self.send_header("Content-Type", "application/json")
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


def _invoke(*args: str, pretty: bool = False, columns: int = 400):
    output_flag = "--no-json" if pretty else "--json"
    return CliRunner().invoke(app, [output_flag, "storage", "location", *args], env={"COLUMNS": str(columns)})


def _envelope(result) -> dict:
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, f"stdout holds more than one envelope line: {lines}"
    envelope = json.loads(lines[0])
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


def _location(location_id: str, created_at: str, **extra: str) -> dict:
    return {
        "storage_location_id": location_id,
        "provider": "gcs",
        "bucket": f"{location_id}-bucket",
        "prefix": "",
        "state": "active",
        "created_at": created_at,
        **extra,
    }


_ASSETS = _location(
    "assets",
    "2026-12-01T09:00:00Z",
    bucket="comfy-assets-dev",
    principal="loc-assets@comfy-dev.iam.gserviceaccount.com",
)
_PAGES = [
    Reply(
        200,
        {
            "storage_locations": [
                _location("cli-proof-3", "2026-12-17T10:00:00Z", state="pending"),
                _location("cli-proof-2", "2026-12-16T10:00:00Z", state="denied"),
            ],
            "next_page_token": "after-2",
        },
    ),
    Reply(200, {"storage_locations": [_location("cli-proof-1", "2026-12-15T10:00:00Z")], "next_page_token": "after-1"}),
    Reply(200, {"storage_locations": [_ASSETS]}),
]


# --- Scenario 1: list ---------------------------------------------------------


def test_ls_walks_every_page_and_prints_a_row_per_location(admin_api) -> None:
    admin_api.replies = list(_PAGES)

    result = _invoke("ls", pretty=True)

    assert result.exit_code == 0, result.output
    assert [request.path for request in admin_api.received] == [_ROUTE] * 3
    assert [request.query.get("page_token") for request in admin_api.received] == [None, ["after-2"], ["after-1"]]
    lines = result.output.splitlines()
    assert lines[0].split() == ["ID", "PROVIDER", "BUCKET", "STATE", "PRINCIPAL", "REGISTERED"]
    rows = [line.split() for line in lines[1:] if line.strip()]
    assert [row[0] for row in rows] == ["cli-proof-3", "cli-proof-2", "cli-proof-1", "assets"]
    assert rows[0] == ["cli-proof-3", "gcs", "cli-proof-3-bucket", "pending", "-", "2026-12-17T10:00:00Z"]
    assert rows[3] == [
        "assets",
        "gcs",
        "comfy-assets-dev",
        "active",
        "loc-assets@comfy-dev.iam.gserviceaccount.com",
        "2026-12-01T09:00:00Z",
    ]


def test_ls_too_wide_for_the_terminal_prints_each_location_whole(admin_api) -> None:
    admin_api.replies = [Reply(200, {"storage_locations": [_ASSETS]})]

    result = _invoke("ls", pretty=True, columns=60)

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines()]
    assert lines[0] == "assets"
    assert "PRINCIPAL: loc-assets@comfy-dev.iam.gserviceaccount.com" in lines
    assert "REGISTERED: 2026-12-01T09:00:00Z" in lines
    assert "…" not in result.output


def test_ls_json_holds_every_page_as_the_api_answered(admin_api) -> None:
    admin_api.replies = list(_PAGES)

    envelope = _envelope(_invoke("ls"))

    assert envelope["command"] == "storage location ls"
    data = envelope["data"]
    assert [row["storage_location_id"] for row in data["storage_locations"]] == [
        "cli-proof-3",
        "cli-proof-2",
        "cli-proof-1",
        "assets",
    ]
    assert data["storage_locations"][3] == _ASSETS
    _validate(data, "storage_location_ls")


def test_ls_refuses_a_repeated_page_token(admin_api) -> None:
    looping = Reply(200, {"storage_locations": [_ASSETS], "next_page_token": "same"})
    admin_api.replies = [looping, looping]

    result = _invoke("ls")

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_server_error"
    assert error["details"] == {"operation": "list", "page_token": "same"}
    assert len(admin_api.received) == 2


# --- Scenario 2: show ---------------------------------------------------------


def test_show_prints_every_field(admin_api) -> None:
    admin_api.replies = [Reply(200, _ASSETS)]

    result = _invoke("show", "assets", pretty=True)

    assert result.exit_code == 0, result.output
    assert [(request.method, request.path) for request in admin_api.received] == [("GET", f"{_ROUTE}/assets")]
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert lines == [
        "assets",
        "PROVIDER: gcs",
        "BUCKET: comfy-assets-dev",
        "PREFIX: (whole bucket)",
        "STATE: active",
        "PRINCIPAL: loc-assets@comfy-dev.iam.gserviceaccount.com",
        "REGISTERED: 2026-12-01T09:00:00Z",
    ]


def test_show_json_is_the_location_as_the_api_answered(admin_api) -> None:
    admin_api.replies = [Reply(200, _ASSETS)]

    envelope = _envelope(_invoke("show", "assets"))

    assert envelope["command"] == "storage location show"
    assert envelope["data"] == _ASSETS
    _validate(envelope["data"], "storage_location_show")


def test_show_escapes_the_id_in_the_path(admin_api) -> None:
    admin_api.default = Reply(404, {"code": "missing", "message": "no such storage location"})

    _invoke("show", "a/b?c")

    assert [request.path for request in admin_api.received] == [f"{_ROUTE}/a%2Fb%3Fc"]


@pytest.mark.parametrize("command", ["show", "test"])
@pytest.mark.parametrize("location_id", ["", "  "], ids=["empty", "blank"])
def test_an_empty_id_is_refused_before_any_call(admin_api, command, location_id) -> None:
    result = _invoke(command, location_id)

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert "a storage location id is not empty" in error["message"]
    assert admin_api.received == []


# --- Scenario 3: a test that passes -------------------------------------------

_PASSED = {"outcome": "succeeded", "warnings": ["cors_missing"], "state": "active"}


def test_a_passing_test_prints_succeeded_its_warnings_and_the_state_and_exits_0(admin_api) -> None:
    admin_api.replies = [Reply(200, _PASSED)]

    result = _invoke("test", "assets", pretty=True)

    assert result.exit_code == 0, result.output
    assert [(request.method, request.path) for request in admin_api.received] == [("POST", f"{_ROUTE}/assets/test")]
    lines = [line.strip() for line in result.output.splitlines()]
    assert "OUTCOME: succeeded" in lines
    assert "WARNING: cors_missing" in lines
    assert "STATE AFTER IT: active" in lines
    assert "Storage location assets passed its test." in lines


def test_a_passing_test_json_holds_the_answer(admin_api) -> None:
    admin_api.replies = [Reply(200, _PASSED)]

    result = _invoke("test", "assets")

    assert result.exit_code == 0, result.output
    envelope = _envelope(result)
    assert envelope["ok"] is True
    assert envelope["command"] == "storage location test"
    assert envelope["data"] == {"storage_location_id": "assets", **_PASSED}
    _validate(envelope["data"], "storage_location_test")


def test_a_passing_test_names_the_location_it_tested_whatever_the_answer_holds(admin_api) -> None:
    admin_api.replies = [Reply(200, {**_PASSED, "storage_location_id": "another-location"})]

    data = _envelope(_invoke("test", "assets"))["data"]

    assert data["storage_location_id"] == "assets"


# --- Scenario 4: a test that fails --------------------------------------------

_FAILED = [
    {
        "outcome": "storage_location_denied",
        "failed_step": "write",
        "error": "403 caller lacks storage.objects.create",
        "warnings": [],
        "state": "denied",
    },
    {
        "outcome": "storage_error",
        "failed_step": "read",
        "error": "503 backend error",
        "warnings": [],
        "state": "active",
    },
    {"outcome": "unsupported", "error": "the location names no principal", "warnings": [], "state": "pending"},
    {"outcome": "some_outcome_not_yet_defined", "warnings": [], "state": "active"},
]


@pytest.mark.parametrize("answer", _FAILED, ids=[answer["outcome"] for answer in _FAILED])
def test_any_other_outcome_exits_1_with_the_whole_answer(admin_api, answer) -> None:
    admin_api.replies = [Reply(200, answer)]

    result = _invoke("test", "cli-proof-1")

    assert result.exit_code == 1
    envelope = _envelope(result)
    assert envelope["ok"] is False
    assert envelope["command"] == "storage location test"
    assert envelope["error"]["code"] == "storage_location_test_failed"
    assert answer["outcome"] in envelope["error"]["message"]
    assert envelope["error"]["details"] == {"operation": "test", "storage_location_id": "cli-proof-1", "result": answer}
    if "failed_step" in answer:
        assert f"at the {answer['failed_step']} step" in envelope["error"]["hint"]
    elif "error" in answer:
        assert envelope["error"]["hint"].startswith("the test ran no step")
    else:
        assert envelope["error"]["hint"].startswith(f"the outcome {answer['outcome']} names no step or error")
    assert len(admin_api.received) == 1


def test_a_failed_test_prints_its_failed_step_and_error(admin_api) -> None:
    admin_api.replies = [Reply(200, _FAILED[0])]

    result = _invoke("test", "cli-proof-1", pretty=True, columns=200)

    assert result.exit_code == 1
    lines = [line.strip() for line in result.output.splitlines()]
    assert "OUTCOME: storage_location_denied" in lines
    assert "FAILED STEP: write" in lines
    assert "ERROR: 403 caller lacks storage.objects.create" in lines
    assert "STATE AFTER IT: denied" in lines
    assert "storage_location_test_failed" in result.output
    assert "passed its test" not in result.output


# --- Scenario 5: refusals -----------------------------------------------------

_COMMANDS = {
    "ls": (("ls",), "GET", "list"),
    "show": (("show", "assets"), "GET", "show"),
    "test": (("test", "assets"), "POST", "test"),
}
_SHARED_REFUSALS = [
    (401, "invalid_token", "a valid Cloud token is required", "storage_not_signed_in"),
    (403, "not_permitted", "not one of Comfy's admins", "storage_not_permitted"),
    (503, "unavailable", "the token could not be checked; retry later", "storage_unavailable"),
    (500, "internal", "internal error", "storage_server_error"),
]
_LOCATION_REFUSALS = [
    ("show", 404, "missing", "Comfy holds no storage location with this id", "storage_location_not_found"),
    ("test", 404, "missing", "Comfy holds no storage location with this id", "storage_location_not_found"),
    ("test", 404, "storage_location_removed", "the storage location is removed", "storage_location_removed"),
    ("show", 404, "storage_location_removed", "the storage location is removed", "storage_endpoint_not_found"),
    ("ls", 400, "invalid_request", "page_size must be 1 to 100", "storage_bad_request"),
]


def _assert_refused(admin_api, command: str, status: int, server_code: str, message: str, code: str) -> None:
    args, method, operation = _COMMANDS[command]
    admin_api.default = Reply(status, {"code": server_code, "message": message})

    result = _invoke(*args)

    assert result.exit_code == 1
    envelope = _envelope(result)
    assert envelope["ok"] is False
    assert envelope["command"] == f"storage location {command}"
    assert envelope["error"]["code"] == code
    assert envelope["error"]["message"] == message
    assert envelope["error"]["details"] == {"operation": operation, "status": status, "server_code": server_code}
    assert [request.method for request in admin_api.received] == [method]


@pytest.mark.parametrize("command", list(_COMMANDS))
@pytest.mark.parametrize(
    ("status", "server_code", "message", "code"), _SHARED_REFUSALS, ids=[r[1] for r in _SHARED_REFUSALS]
)
def test_each_shared_refusal_keeps_the_credential_commands_code_and_sends_once(
    admin_api, command, status, server_code, message, code
) -> None:
    _assert_refused(admin_api, command, status, server_code, message, code)


@pytest.mark.parametrize(
    ("command", "status", "server_code", "message", "code"),
    _LOCATION_REFUSALS,
    ids=[f"{r[0]}-{r[2]}" for r in _LOCATION_REFUSALS],
)
def test_each_location_refusal_exits_1_with_its_own_code_and_sends_once(
    admin_api, command, status, server_code, message, code
) -> None:
    _assert_refused(admin_api, command, status, server_code, message, code)


def test_a_test_no_daemon_answers_in_30_seconds_is_unavailable_never_a_timeout(admin_api) -> None:
    admin_api.default = Reply(
        503,
        {"code": "storage_location_unavailable", "message": "no storage daemon's result within 30 seconds"},
        delay=31.0,
    )
    started = time.monotonic()

    result = _invoke("test", "assets")

    assert time.monotonic() - started >= 31.0
    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_location_unavailable"
    assert error["message"] == "no storage daemon's result within 30 seconds"
    assert len(admin_api.received) == 1


def test_only_the_test_reads_past_the_default_30_seconds(admin_api, monkeypatch) -> None:
    from comfy_cli import http

    timeouts: dict[str, float] = {}
    real_open = http._AUTHED_OPENER.open

    def recording_open(request, *args, timeout, **kwargs):
        timeouts[urllib.parse.urlsplit(request.full_url).path] = timeout
        return real_open(request, *args, timeout=timeout, **kwargs)

    monkeypatch.setattr(http._AUTHED_OPENER, "open", recording_open)
    admin_api.replies = [Reply(200, {"storage_locations": [_ASSETS]}), Reply(200, _ASSETS), Reply(200, _PASSED)]

    assert _invoke("ls").exit_code == 0
    assert _invoke("show", "assets").exit_code == 0
    assert _invoke("test", "assets").exit_code == 0

    assert timeouts == {_ROUTE: 30.0, f"{_ROUTE}/assets": 30.0, f"{_ROUTE}/assets/test": 60.0}


def test_a_refusals_other_fields_stay_in_details_beside_the_operation(admin_api) -> None:
    admin_api.default = Reply(
        404, {"code": "missing", "message": "no such storage location", "status": 999, "storage_location_id": "x"}
    )

    error = _envelope(_invoke("show", "x"))["error"]

    assert error["code"] == "storage_location_not_found"
    assert error["details"] == {
        "operation": "show",
        "status": 404,
        "server_code": "missing",
        "storage_location_id": "x",
    }


_MALFORMED = [
    ("show", ("show", "assets"), {"storage_location_id": "assets"}, "provider, bucket, prefix, state, created_at"),
    ("show", ("show", "assets"), {**_ASSETS, "storage_location_id": ""}, "storage_location_id"),
    ("show", ("show", "assets"), {**_ASSETS, "principal": None}, "principal"),
    ("ls", ("ls",), {"storage_locations": [_ASSETS, {**_ASSETS, "state": 3}]}, "state"),
    ("test", ("test", "assets"), {**_PASSED, "warnings": [7]}, "warnings"),
    ("test", ("test", "assets"), {**_PASSED, "outcome": ""}, "outcome"),
    ("test", ("test", "assets"), {**_PASSED, "error": 500}, "error"),
]


@pytest.mark.parametrize(
    ("command", "args", "body", "fields"),
    _MALFORMED,
    ids=[
        "show-id-only",
        "show-empty-id",
        "show-null-principal",
        "ls-number-state",
        "test-number-warning",
        "test-no-outcome",
        "test-number-error",
    ],
)
def test_an_answer_its_schema_would_refuse_is_a_server_error_naming_its_fields(
    admin_api, command, args, body, fields
) -> None:
    admin_api.replies = [Reply(200, body)]

    result = _invoke(*args)

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_server_error"
    assert error["message"].endswith(f"missing or of the wrong type: {fields}")
    assert error["details"] == {"operation": {"ls": "list"}.get(command, command)}


# --- Scenario 6: machine output -----------------------------------------------


def test_discover_lists_each_command_with_its_schema() -> None:
    result = CliRunner().invoke(app, ["--json", "discover"])

    command_schemas = json.loads(result.stdout)["data"]["command_schemas"]
    for command in ("ls", "show", "test"):
        name = command_schemas[f"comfy storage location {command}"]
        assert name == f"storage_location_{command}"
        assert (_SCHEMAS / f"{name}.json").is_file()


def test_the_location_id_is_redacted_in_tracking() -> None:
    from comfy_cli.tracking import filter_command_kwargs

    assert filter_command_kwargs({"location_id": "assets"}) == {"location_id": "<redacted>"}
