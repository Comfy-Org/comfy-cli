"""`comfy storage location ls|show|test|register|remove` against a loopback stub of Asset Manager's admin API.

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

    # Windows monotonic() ticks in milliseconds, so 31.000 s measured as 270.234 - 239.234
    # is 30.99999999999997 in floats. Allow one clock tick; the point is "waited ~31 s".
    assert time.monotonic() - started >= 31.0 - 0.02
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


# --- Register -----------------------------------------------------------------

_PENDING = _location(
    "cli-proof-1",
    "2026-12-18T11:00:00Z",
    bucket="comfy-release-check-test",
    state="pending",
    principal="loc-cli-proof-1@comfy-locations.iam.gserviceaccount.com",
)
_PENDING["binding"] = {
    "member": "serviceAccount:loc-cli-proof-1@comfy-locations.iam.gserviceaccount.com",
    "role": "roles/storage.objectUser",
}
_BIND_COMMAND = (
    "gcloud storage buckets add-iam-policy-binding gs://comfy-release-check-test "
    "--member=serviceAccount:loc-cli-proof-1@comfy-locations.iam.gserviceaccount.com --role=roles/storage.objectUser"
)


def _lines(result) -> list[str]:
    return [line.strip() for line in result.output.splitlines() if line.strip()]


@pytest.mark.parametrize("status", [201, 200], ids=["new", "repeat"])
def test_register_prints_the_pending_location_its_principal_the_bind_command_and_the_test(admin_api, status) -> None:
    admin_api.replies = [Reply(status, _PENDING)]

    result = _invoke("register", "cli-proof-1", "--bucket", "comfy-release-check-test", pretty=True)

    assert result.exit_code == 0, result.output
    assert [(request.method, request.path) for request in admin_api.received] == [("POST", _ROUTE)]
    assert admin_api.received[0].body == {
        "storage_location_id": "cli-proof-1",
        "provider": "gcs",
        "bucket": "comfy-release-check-test",
    }
    lines = _lines(result)
    assert lines[0] == "Storage location cli-proof-1 is registered, pending."
    assert "PRINCIPAL: loc-cli-proof-1@comfy-locations.iam.gserviceaccount.com" in lines
    assert "BINDING MEMBER: serviceAccount:loc-cli-proof-1@comfy-locations.iam.gserviceaccount.com" in lines
    assert "BINDING ROLE: roles/storage.objectUser" in lines
    assert lines[-4:] == [
        "Next: the bucket's owner adds the location's principal to the bucket:",
        _BIND_COMMAND,
        "Then test it; a passing test makes the location active:",
        "comfy storage location test cli-proof-1",
    ]


@pytest.mark.parametrize("status", [201, 200], ids=["new", "repeat"])
def test_register_json_is_the_location_with_no_changed(admin_api, status) -> None:
    admin_api.replies = [Reply(status, _PENDING)]

    envelope = _envelope(_invoke("register", "cli-proof-1", "--bucket", "comfy-release-check-test"))

    assert envelope["ok"] is True
    assert envelope["command"] == "storage location register"
    assert envelope["data"] == _PENDING
    assert envelope.get("changed") is None
    _validate(envelope["data"], "storage_location_register")


def test_register_shell_quotes_each_value_of_the_bind_command(admin_api) -> None:
    quoted = {
        **_PENDING,
        "storage_location_id": "it's",
        "bucket": "b; rm -rf ~",
        "binding": {"member": "serviceAccount:a b@p", "role": "roles/x'y"},
    }
    admin_api.replies = [Reply(201, quoted)]

    result = _invoke("register", "it's", "--bucket", "b; rm -rf ~", pretty=True)

    assert result.exit_code == 0, result.output
    assert _lines(result)[-3:] == [
        "gcloud storage buckets add-iam-policy-binding 'gs://b; rm -rf ~' "
        "--member='serviceAccount:a b@p' --role='roles/x'\"'\"'y'",
        "Then test it; a passing test makes the location active:",
        "comfy storage location test 'it'\"'\"'s'",
    ]


def test_register_answered_with_no_binding_is_a_server_error(admin_api) -> None:
    admin_api.replies = [Reply(201, {key: value for key, value in _PENDING.items() if key != "binding"})]

    result = _invoke("register", "cli-proof-1", "--bucket", "comfy-release-check-test")

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_server_error"
    assert error["message"].endswith("missing or of the wrong type: binding")
    assert error["details"] == {"operation": "register"}


def test_register_with_no_principal_made_exits_1_unavailable_saying_to_run_it_again(admin_api) -> None:
    message = (
        "this server makes no principals yet, so the storage location stays pending with no principal; "
        "the same request gives it one only once principals are on"
    )
    admin_api.default = Reply(503, {"code": "unavailable", "message": message})

    result = _invoke("register", "cli-proof-1", "--bucket", "comfy-release-check-test")

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_unavailable"
    assert error["message"] == message
    assert error["hint"] == "run the same command again"
    assert error["details"] == {"operation": "register", "status": 503, "server_code": "unavailable"}
    assert len(admin_api.received) == 1


@pytest.mark.parametrize("bucket", ["", "  "], ids=["empty", "blank"])
def test_an_empty_bucket_is_refused_before_any_call(admin_api, bucket) -> None:
    result = _invoke("register", "cli-proof-1", "--bucket", bucket)

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert "a bucket is not empty" in error["message"]
    assert admin_api.received == []


@pytest.mark.parametrize("location_id", ["", "  "], ids=["empty", "blank"])
def test_register_with_an_empty_id_asks_for_the_new_id_before_any_call(admin_api, location_id) -> None:
    result = _invoke("register", location_id, "--bucket", "comfy-release-check-test")

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert "pass the new location's id" in error["message"]
    assert admin_api.received == []


def test_register_answered_removing_shows_the_bind_command_not_to_run_and_no_test(admin_api) -> None:
    admin_api.replies = [Reply(200, {**_PENDING, "state": "removing"})]

    result = _invoke("register", "cli-proof-1", "--bucket", "comfy-release-check-test", pretty=True)

    assert result.exit_code == 0, result.output
    assert _lines(result)[-2:] == [
        "Asset Manager is removing this location: do not run its binding command, shown here:",
        f"# {_BIND_COMMAND}",
    ]
    assert "comfy storage location test" not in result.output


def test_register_without_a_bucket_is_refused_before_any_call(admin_api) -> None:
    result = _invoke("register", "cli-proof-1")

    assert result.exit_code == 2
    error = _envelope(result)["error"]
    assert error["code"] == "usage_error"
    assert error["message"] == "Missing option '--bucket'."
    assert admin_api.received == []


# --- Remove -------------------------------------------------------------------

_REMOVED = {**_PENDING, "state": "removed"}


def _promptable(monkeypatch, answer: bool, asked: list[str]) -> None:
    from comfy_cli.caller import Caller

    monkeypatch.setattr("comfy_cli.interaction.detect_caller", lambda: Caller("user", agentic=False, source_env=None))
    monkeypatch.setattr("comfy_cli.interaction._skip_prompt_flag", lambda: False)
    monkeypatch.setattr("comfy_cli.interaction._ask_confirm", lambda question: asked.append(question) or answer)


def test_remove_warns_it_is_final_asks_then_prints_the_state_answered(admin_api, monkeypatch) -> None:
    asked: list[str] = []
    _promptable(monkeypatch, True, asked)
    admin_api.replies = [Reply(200, _REMOVED)]

    result = _invoke("remove", "cli-proof-1", pretty=True)

    assert result.exit_code == 0, result.output
    assert asked == ["Remove storage location cli-proof-1?"]
    assert [(request.method, request.path) for request in admin_api.received] == [("DELETE", f"{_ROUTE}/cli-proof-1")]
    output = " ".join(_lines(result))
    assert (
        "Removing storage location cli-proof-1 is final: it takes no upload and serves no read, and its id is never "
        "given to another location." in output
    )
    assert _lines(result)[-1] == "Storage location cli-proof-1 is removed."


def test_remove_answered_removing_prints_removing(admin_api) -> None:
    admin_api.replies = [Reply(200, {**_PENDING, "state": "removing"})]

    result = _invoke("remove", "cli-proof-1", "--yes", pretty=True)

    assert result.exit_code == 0, result.output
    assert _lines(result)[-1] == "Storage location cli-proof-1 is removing."


def test_remove_json_is_the_location_with_no_changed(admin_api) -> None:
    admin_api.replies = [Reply(200, _REMOVED)]

    envelope = _envelope(_invoke("remove", "cli-proof-1", "--yes"))

    assert envelope["ok"] is True
    assert envelope["command"] == "storage location remove"
    assert envelope["data"] == _REMOVED
    assert envelope.get("changed") is None
    _validate(envelope["data"], "storage_location_remove")


def _no_sign_in_read(monkeypatch) -> None:
    def read(*_args, **_kwargs):
        pytest.fail("read the sign-in before the remove was confirmed")

    monkeypatch.setattr("comfy_cli.storage_api.credentials.platform_env_token", read)
    monkeypatch.setattr("comfy_cli.storage_api.credentials.get_session", read)


def test_remove_declined_sends_nothing_and_reads_no_sign_in(admin_api, monkeypatch) -> None:
    _promptable(monkeypatch, False, [])
    _no_sign_in_read(monkeypatch)

    result = _invoke("remove", "cli-proof-1", pretty=True)

    assert result.exit_code == 0, result.output
    assert "Not removed." in result.output
    assert admin_api.received == []


def test_remove_without_yes_where_nothing_can_answer_sends_nothing_and_reads_no_sign_in(admin_api, monkeypatch) -> None:
    _no_sign_in_read(monkeypatch)

    result = _invoke("remove", "cli-proof-1")

    assert result.exit_code == 1
    envelope = _envelope(result)
    assert envelope["command"] == "storage location remove"
    assert envelope["error"]["code"] == "storage_remove_needs_confirm"
    assert envelope["error"]["details"]["storage_location_id"] == "cli-proof-1"
    assert admin_api.received == []


def test_remove_escapes_the_id_in_the_path(admin_api) -> None:
    admin_api.default = Reply(404, {"code": "missing", "message": "no such storage location"})

    _invoke("remove", "a/b?c", "--yes")

    assert [request.path for request in admin_api.received] == [f"{_ROUTE}/a%2Fb%3Fc"]


def test_a_location_in_use_exits_1_with_each_count_in_details_and_printed(admin_api) -> None:
    admin_api.default = Reply(
        409,
        {
            "code": "in_use",
            "message": "the storage location is in use",
            "assets": 1000,
            "commands": 2,
            "defaults": 1,
            "grants": 3,
            "comfy_bucket": True,
        },
    )

    result = _invoke("remove", "assets", "--yes")

    assert result.exit_code == 1
    error = _envelope(result)["error"]
    assert error["code"] == "storage_location_in_use"
    assert error["message"] == "the storage location is in use"
    assert error["details"] == {
        "operation": "remove",
        "status": 409,
        "server_code": "in_use",
        "assets": 1000,
        "commands": 2,
        "defaults": 1,
        "grants": 3,
        "comfy_bucket": True,
    }
    assert len(admin_api.received) == 1

    pretty = _invoke("remove", "assets", "--yes", pretty=True)

    assert pretty.exit_code == 1
    rows = [line.strip("│ ").split() for line in pretty.output.splitlines()]
    for row in (["assets", "1000"], ["commands", "2"], ["defaults", "1"], ["grants", "3"], ["comfy_bucket", "True"]):
        assert row in rows


_REGISTER_AND_REMOVE_REFUSALS = [
    ("register", 400, "invalid_request", "the bucket must be 3 to 63 characters", "storage_invalid_location"),
    ("register", 409, "id_taken", "the storage location id is taken", "storage_location_id_taken"),
    ("remove", 404, "missing", "Comfy holds no storage location with this id", "storage_location_not_found"),
    ("register", 401, "invalid_token", "a valid Cloud token is required", "storage_not_signed_in"),
    ("remove", 403, "not_permitted", "not one of Comfy's admins", "storage_not_permitted"),
]
_COMMANDS["register"] = (("register", "cli-proof-1", "--bucket", "comfy-release-check-test"), "POST", "register")
_COMMANDS["remove"] = (("remove", "cli-proof-1", "--yes"), "DELETE", "remove")


@pytest.mark.parametrize(
    ("command", "status", "server_code", "message", "code"),
    _REGISTER_AND_REMOVE_REFUSALS,
    ids=[f"{r[0]}-{r[2]}" for r in _REGISTER_AND_REMOVE_REFUSALS],
)
def test_each_register_and_remove_refusal_exits_1_with_its_own_code_and_sends_once(
    admin_api, command, status, server_code, message, code
) -> None:
    _assert_refused(admin_api, command, status, server_code, message, code)


# --- Show: the binding --------------------------------------------------------


def test_show_prints_the_bindings_member_and_role(admin_api) -> None:
    admin_api.replies = [Reply(200, _PENDING)]

    result = _invoke("show", "cli-proof-1", pretty=True)

    assert result.exit_code == 0, result.output
    assert _lines(result)[-2:] == [
        "BINDING MEMBER: serviceAccount:loc-cli-proof-1@comfy-locations.iam.gserviceaccount.com",
        "BINDING ROLE: roles/storage.objectUser",
    ]


@pytest.mark.parametrize("schema", ["storage_location_show", "storage_location_register", "storage_location_remove"])
def test_each_location_schema_holds_a_binding_to_its_member_and_role(schema) -> None:
    _validate(_PENDING, schema)
    with pytest.raises(jsonschema.ValidationError):
        _validate({**_PENDING, "binding": {"member": _PENDING["binding"]["member"]}}, schema)


def test_ls_lists_a_location_whatever_its_binding_holds(admin_api) -> None:
    odd = {**_PENDING, "binding": {"member": "", "role": "roles/storage.objectUser"}}
    admin_api.replies = [Reply(200, {"storage_locations": [odd, _ASSETS]})]

    envelope = _envelope(_invoke("ls"))

    assert envelope["data"]["storage_locations"] == [odd, _ASSETS]


@pytest.mark.parametrize("binding", [None, {"member": "serviceAccount:x@p"}, {"member": "", "role": "r"}])
def test_show_answered_with_a_malformed_binding_is_a_server_error(admin_api, binding) -> None:
    admin_api.replies = [Reply(200, {**_PENDING, "binding": binding})]

    error = _envelope(_invoke("show", "cli-proof-1"))["error"]

    assert error["code"] == "storage_server_error"
    assert error["message"].endswith("missing or of the wrong type: binding")


# --- Machine output and tracking ----------------------------------------------


def test_discover_lists_register_and_remove_with_their_schemas() -> None:
    result = CliRunner().invoke(app, ["--json", "discover"])

    command_schemas = json.loads(result.stdout)["data"]["command_schemas"]
    for command in ("register", "remove"):
        name = command_schemas[f"comfy storage location {command}"]
        assert name == f"storage_location_{command}"
        assert (_SCHEMAS / f"{name}.json").is_file()


def test_the_bucket_is_redacted_in_tracking() -> None:
    from comfy_cli.tracking import filter_command_kwargs

    assert filter_command_kwargs({"bucket": "comfy-release-check-test"}) == {"bucket": "<redacted>"}
