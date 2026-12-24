from __future__ import annotations

import http.client
import inspect
import io
import json
import urllib.error
import urllib.parse
from typing import Any

import pytest
from deploy_api_cases import (
    BASE_URL as _BASE_URL,
)
from deploy_api_cases import (
    COMPUTE as _COMPUTE,
)
from deploy_api_cases import (
    MAX_JSON as _MAX_JSON,
)
from deploy_api_cases import (
    STATUS_CASES as _STATUS_CASES,
)
from deploy_api_cases import (
    WIRES as _WIRES,
)
from deploy_api_cases import (
    StatusCase,
    Wire,
)

from comfy_cli import deploy_api
from comfy_cli import http as http_mod
from comfy_cli.deploy_api import DeployAPIError, DeployAuthError, DeployClient
from comfy_cli.http import ResponseTooLarge


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        url,
        target,
        *,
        method="GET",
        body=None,
        timeout=30.0,
        max_bytes,
        headers=None,
    ):
        self.calls.append(
            {
                "url": url,
                "target": target,
                "method": method,
                "body": body,
                "max_bytes": max_bytes,
                "headers": headers,
            }
        )
        return 200, {
            "id": "dep-1",
            "status": "ready",
            "deployments": [],
            "hasMore": False,
            "total": 0,
            "events": [],
            "comfyuiLog": "",
            "regions": [],
        }


@pytest.fixture
def recorder(monkeypatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr("comfy_cli.deploy_api.request_json", rec)
    return rec


@pytest.mark.parametrize("wire", _WIRES, ids=lambda wire: wire.operation)
def test_each_method_emits_the_openapi_request(recorder, wire: Wire):
    # Given
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    getattr(client, wire.method_name)(*wire.args, **wire.kwargs)

    # Then
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert (call["method"], call["url"], call["body"]) == (wire.http_method, wire.url, wire.body)
    assert call["headers"] == wire.headers
    assert call["max_bytes"] == wire.max_bytes
    assert call["target"] is client.target
    assert client.target.path_prefix == "/v1" and client.target.auth_token == "jwt-token"


@pytest.mark.parametrize("source", [None, "run_on_cloud"])
def test_create_attaches_the_idempotency_key_through_the_real_authed_http_path(monkeypatch, source):
    # Given
    seen = []

    class Response:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, count):
            return b'{"id":"dep-1","status":"queued","statusUrl":"/v1/deployments/dep-1"}'

    def open_request(req, timeout=None):
        seen.append(req)
        return Response()

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", open_request)
    if source:
        monkeypatch.setenv("COMFY_WORKFLOW_SOURCE", source)
    else:
        monkeypatch.delenv("COMFY_WORKFLOW_SOURCE", raising=False)

    # When
    DeployClient(_BASE_URL, "jwt-token").create_deployment("v1", _COMPUTE, idempotency_key="idem-1")

    # Then
    assert seen[0].get_header("Idempotency-key") == "idem-1"
    assert seen[0].get_header("Comfy-workflow-source") == source
    assert seen[0].get_header("Authorization") == "Bearer jwt-token"


def _invoke(client: DeployClient, operation: str) -> Any:
    wire = next(row for row in _WIRES if row.operation == operation)
    return getattr(client, wire.method_name)(*wire.args, **wire.kwargs)


def test_base_url_resolution_prefers_explicit_then_environment_then_default(monkeypatch):
    # Given / When
    monkeypatch.setenv("COMFY_DEPLOY_URL", "https://env.test/deploy/")
    explicit = DeployClient("https://flag.test/deploy/", "token")
    environment = DeployClient(None, "token")
    monkeypatch.delenv("COMFY_DEPLOY_URL")
    default = DeployClient(None, "token")

    # Then
    assert explicit.target.base_url == "https://flag.test/deploy"
    assert environment.target.base_url == "https://env.test/deploy"
    assert default.target.base_url == deploy_api.DEFAULT_DEPLOY_URL


def test_from_session_refreshes_and_uses_the_resolved_url(monkeypatch):
    # Given
    seen: list[bool] = []
    session = type("Session", (), {"access_token": "fresh-jwt", "base_url": "https://cloud.comfy.org"})()
    monkeypatch.setattr(
        "comfy_cli.deploy_api.credentials.get_session", lambda *, refresh: seen.append(refresh) or session
    )

    # When
    client = DeployClient.from_session("https://flag.test/deploy")

    # Then
    assert seen == [True]
    assert client.target.auth_token == "fresh-jwt"


def test_from_session_without_a_jwt_raises_the_registered_auth_error(monkeypatch):
    # Given
    monkeypatch.setattr("comfy_cli.deploy_api.credentials.get_session", lambda *, refresh: None)

    # When / Then
    with pytest.raises(DeployAuthError) as exc_info:
        DeployClient.from_session()
    assert exc_info.value.code == "deploy_not_signed_in"


def test_plaintext_non_loopback_is_rejected_before_session_or_header_construction(monkeypatch):
    # Given
    session_calls: list[bool] = []
    header_calls: list[bool] = []
    monkeypatch.setattr(
        "comfy_cli.deploy_api.credentials.get_session", lambda *, refresh: session_calls.append(refresh)
    )
    monkeypatch.setattr("comfy_cli.http.target_auth_headers", lambda target: header_calls.append(True) or {})

    # When / Then
    with pytest.raises(DeployAPIError) as exc_info:
        DeployClient.from_session("http://example.com/deploy")
    assert exc_info.value.code == "deploy_insecure_url"
    assert "non-https" in str(exc_info.value)
    assert session_calls == []
    assert header_calls == []


def test_plaintext_deploy_url_env_var_is_named_in_the_refusal(monkeypatch):
    # Given
    monkeypatch.setenv("COMFY_DEPLOY_URL", "http://example.com/deploy")

    # When / Then
    with pytest.raises(DeployAPIError) as exc_info:
        DeployClient(None, "jwt-token")
    assert exc_info.value.code == "deploy_insecure_url"
    assert exc_info.value.details["source"] == "COMFY_DEPLOY_URL"


class _HTTPFailure:
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message
        self.calls = 0

    def __call__(self, url, target, **kwargs):
        self.calls += 1
        payload = io.BytesIO(json.dumps({"error": "SERVER_CODE", "message": self.message}).encode())
        raise urllib.error.HTTPError(url, self.status, self.message, http.client.HTTPMessage(), payload)


@pytest.mark.parametrize(
    "case",
    _STATUS_CASES,
    ids=lambda case: f"{case.operation}-{case.status}-{case.code}",
)
def test_every_operation_status_pair_has_the_required_mapping(monkeypatch, case: StatusCase):
    # Given
    failure = _HTTPFailure(case.status, case.message)
    monkeypatch.setattr("comfy_cli.deploy_api.request_json", failure)
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        _invoke(client, case.operation)

    # Then
    assert exc_info.value.code == case.code
    assert exc_info.value.status == case.status
    assert case.message in str(exc_info.value)
    assert failure.calls == 1


class _UnreadableBody(io.RawIOBase):
    """An error body whose read fails in transport, after the status line came."""

    def __init__(self, failure: Exception) -> None:
        self.failure = failure

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        raise self.failure


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "deploy_not_signed_in"), (403, "deploy_forbidden"), (404, "deploy_not_found"), (503, "deploy_server_error")],
)
@pytest.mark.parametrize(
    "failure",
    [
        lambda: TimeoutError("timed out"),
        lambda: ConnectionResetError(54, "Connection reset by peer"),
        lambda: http.client.IncompleteRead(b'{"error"', 64),
    ],
    ids=["timeout", "connection_reset", "incomplete_read"],
)
def test_an_error_whose_body_cannot_be_read_maps_by_its_status_alone(monkeypatch, status, code, failure):
    """The status is known before the body is read, so a body that stalls or is
    cut off must not hide it: the error maps as if the body were empty."""

    # Given
    def refused(url, target, **kwargs):
        raise urllib.error.HTTPError(url, status, "Refused", http.client.HTTPMessage(), _UnreadableBody(failure()))

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", refused)

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        DeployClient(_BASE_URL, "jwt-token").get_deployment("dep-1")

    # Then
    assert exc_info.value.code == code
    assert exc_info.value.status == status
    assert exc_info.value.details == {"operation": "get", "status": status}


def test_an_oversized_error_body_is_still_refused_rather_than_ignored(monkeypatch):
    # Given a 404 whose body is past the cap, which the reader refuses on purpose
    def refused(url, target, **kwargs):
        payload = io.BytesIO(b"x" * (_MAX_JSON + 1))
        raise urllib.error.HTTPError(url, 404, "Not Found", http.client.HTTPMessage(), payload)

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", refused)

    # When / Then
    with pytest.raises(ResponseTooLarge):
        DeployClient(_BASE_URL, "jwt-token").get_deployment("dep-1")


@pytest.mark.parametrize("operation", ["create", "scale", "start"])
def test_structural_400_is_bad_request_not_compute_unavailable(monkeypatch, operation: str):
    # Given
    failure = _HTTPFailure(400, "computeConfig.min must be >= 0")
    monkeypatch.setattr("comfy_cli.deploy_api.request_json", failure)

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        _invoke(DeployClient(_BASE_URL, "jwt-token"), operation)

    # Then
    assert exc_info.value.code == "deploy_bad_request"


@pytest.mark.parametrize("operation", ["scale", "start"])
def test_nonspecial_409_is_conflict_and_keeps_the_current_status(monkeypatch, operation: str):
    # Given
    failure = _HTTPFailure(409, "current status is stopping")
    monkeypatch.setattr("comfy_cli.deploy_api.request_json", failure)

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        _invoke(DeployClient(_BASE_URL, "jwt-token"), operation)

    # Then
    assert exc_info.value.code == "deploy_conflict"
    assert "stopping" in str(exc_info.value)


@pytest.mark.parametrize(
    ("compute_config", "idempotency_key"),
    [
        (
            {**_COMPUTE, "min": -1},
            "idem",
        ),
        (
            {**_COMPUTE, "max": 0},
            "idem",
        ),
        (
            {**_COMPUTE, "min": 2, "max": 1},
            "idem",
        ),
        (_COMPUTE, "x" * 256),
    ],
)
def test_create_validates_structural_400_causes_before_the_request(recorder, compute_config, idempotency_key):
    # Given
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        client.create_deployment("v1", compute_config, idempotency_key=idempotency_key)

    # Then
    assert exc_info.value.code == "deploy_bad_request"
    assert recorder.calls == []


@pytest.mark.parametrize(
    "compute_config",
    [
        pytest.param({"gpuClass": "l4", "region": "US-MO-2", "min": 5}, id="min-without-max"),
        pytest.param({"gpuClass": "l4", "region": "US-MO-2", "max": 3}, id="max-without-min"),
        pytest.param({"gpuClass": "l4", "region": "US-MO-2"}, id="neither-bound"),
    ],
)
def test_scale_accepts_a_compute_config_carrying_only_one_bound(recorder, compute_config):
    """`run_scale` sends only the bounds the flags and the stored config supply,
    so comparing against a bound synthesized here refuses `--min 5` on behalf of
    a maximum nobody set."""
    # Given
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    client.update_deployment("dep-1", compute_config)

    # Then
    assert recorder.calls[0]["body"] == {"computeConfig": compute_config}


def test_scale_still_rejects_a_min_above_an_explicit_max(recorder):
    # Given
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        client.update_deployment("dep-1", {**_COMPUTE, "min": 2, "max": 1})

    # Then
    assert exc_info.value.code == "deploy_bad_request"
    assert recorder.calls == []


@pytest.mark.parametrize("wire", _WIRES, ids=lambda wire: wire.operation)
def test_a_redirect_from_every_control_plane_endpoint_is_not_followed(monkeypatch, wire: Wire):
    # Given
    opens: list[str] = []

    def redirect(req, timeout=None):
        opens.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 302, "redirect refused", http.client.HTTPMessage(), io.BytesIO())

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", redirect)
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        getattr(client, wire.method_name)(*wire.args, **wire.kwargs)

    # Then
    assert exc_info.value.status == 302
    assert opens == [wire.url]


def test_an_oversized_control_plane_response_raises_response_too_large(monkeypatch):
    # Given
    body = b"x" * (_MAX_JSON + 1)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, count):
            return body[:count]

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", lambda req, timeout=None: Response())

    # When / Then
    with pytest.raises(ResponseTooLarge):
        DeployClient(_BASE_URL, "jwt-token").get_deployment("dep-1")


def test_iter_deployments_is_lazy_and_walks_three_pages(monkeypatch):
    # Given
    calls: list[str] = []
    pages = {
        "": {"deployments": [{"id": "dep-1"}], "nextCursor": "c1", "hasMore": True, "total": 3},
        "c1": {"deployments": [{"id": "dep-2"}], "nextCursor": "c2", "hasMore": True, "total": 3},
        "c2": {"deployments": [{"id": "dep-3"}], "hasMore": False, "total": 3},
    }

    def page_request(url, target, **kwargs):
        after = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("after", [""])[0]
        calls.append(after)
        return 200, pages[after]

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", page_request)
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    iterator = client.iter_deployments(limit=1)
    assert calls == []
    yielded = list(iterator)

    # Then
    assert calls == ["", "c1", "c2"]
    assert [page["deployments"][0]["id"] for page in yielded] == ["dep-1", "dep-2", "dep-3"]


def test_a_non_string_next_cursor_ends_pagination_instead_of_being_sent_back(monkeypatch):
    # Given
    calls: list[str] = []

    def page_request(url, target, **kwargs):
        after = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("after", [""])[0]
        calls.append(after)
        return 200, {"deployments": [{"id": "dep-1"}], "nextCursor": 5}

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", page_request)

    # When
    yielded = list(DeployClient(_BASE_URL, "jwt-token").iter_deployments())

    # Then
    assert calls == [""]
    assert len(yielded) == 1


def test_a_repeated_cursor_is_reported_rather_than_walked_forever(monkeypatch):
    # Given
    calls: list[str] = []

    def page_request(url, target, **kwargs):
        after = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("after", [""])[0]
        calls.append(after)
        return 200, {"deployments": [{"id": "dep-1"}], "nextCursor": "stuck"}

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", page_request)

    # When / Then
    with pytest.raises(DeployAPIError) as exc_info:
        list(DeployClient(_BASE_URL, "jwt-token").iter_deployments())
    assert exc_info.value.code == "deploy_server_error"
    assert exc_info.value.details["cursor"] == "stuck"
    assert calls == ["", "stuck"]


def test_an_endless_stream_of_fresh_cursors_stops_at_the_page_ceiling(monkeypatch):
    # Given
    calls: list[str] = []

    def page_request(url, target, **kwargs):
        after = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("after", [""])[0]
        calls.append(after)
        return 200, {"deployments": [{"id": "dep-1"}], "nextCursor": f"c{len(calls)}"}

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", page_request)

    # When / Then
    with pytest.raises(DeployAPIError) as exc_info:
        list(DeployClient(_BASE_URL, "jwt-token").iter_deployments())
    assert exc_info.value.details["pages"] == deploy_api._MAX_PAGES
    assert len(calls) == deploy_api._MAX_PAGES


def test_list_all_deployments_collects_all_three_pages_on_top_of_the_iterator(monkeypatch):
    # Given
    pages = iter(
        [
            {"deployments": [{"id": "dep-1"}]},
            {"deployments": [{"id": "dep-2"}]},
            {"deployments": [{"id": "dep-3"}]},
        ]
    )
    client = DeployClient(_BASE_URL, "jwt-token")
    monkeypatch.setattr(client, "iter_deployments", lambda **kwargs: pages)

    # When
    deployments = client.list_all_deployments()

    # Then
    assert [row["id"] for row in deployments] == ["dep-1", "dep-2", "dep-3"]


def test_public_pagination_primitives_do_not_expose_the_raw_cursor():
    # Given / When: only the page walk takes a cursor, and only as where it starts
    # (`deploy ls --cursor` resumes a listing); the client still follows every page itself.
    signatures = [
        inspect.signature(DeployClient.list_deployments),
        inspect.signature(DeployClient.list_all_deployments),
    ]

    # Then
    assert all("after" not in signature.parameters for signature in signatures)


def test_a_walk_resumed_from_a_cursor_still_refuses_to_page_back_to_it(monkeypatch):
    # Given: the server answers the start cursor with itself.
    calls: list[str] = []

    def page_request(url, target, **kwargs):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        calls.append(query.get("after", [""])[0])
        return 200, {"deployments": [{"id": "dep-1"}], "nextCursor": "resume"}

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", page_request)

    # When / Then
    with pytest.raises(DeployAPIError) as exc_info:
        list(DeployClient(_BASE_URL, "jwt-token").iter_deployments(after="resume"))
    assert exc_info.value.details["cursor"] == "resume"
    assert calls == ["resume"]


def test_a_walk_resends_the_build_and_name_filters_with_every_page(monkeypatch):
    # Given
    queries: list[dict[str, list[str]]] = []
    pages = {"": "c1", "c1": None}

    def page_request(url, target, **kwargs):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        queries.append(query)
        next_cursor = pages[query.get("after", [""])[0]]
        return 200, {"deployments": [], **({"nextCursor": next_cursor} if next_cursor else {})}

    monkeypatch.setattr("comfy_cli.deploy_api.request_json", page_request)

    # When
    list(DeployClient(_BASE_URL, "jwt-token").iter_deployments(build_id="bld-1", name="render"))

    # Then
    assert [(query["buildId"], query["name"]) for query in queries] == [(["bld-1"], ["render"])] * 2


def test_a_stale_revision_keeps_the_server_code_beside_deploy_conflict(monkeypatch):
    # Given
    monkeypatch.setattr("comfy_cli.deploy_api.request_json", _HTTPFailure(409, "the deployment changed"))
    client = DeployClient(_BASE_URL, "jwt-token")

    # When
    with pytest.raises(DeployAPIError) as exc_info:
        client.move_deployment("dep-1", 3, "v2")

    # Then
    assert exc_info.value.code == "deploy_conflict"
    assert exc_info.value.details["server_code"] == "SERVER_CODE"
