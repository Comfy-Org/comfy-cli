"""Tests for ``COMFY_LOCAL_HEADERS``: extra headers on local ComfyUI requests (#1412)."""

from __future__ import annotations

import json
import urllib.request
from unittest.mock import MagicMock, patch

import pytest

import comfy_cli.local_address as la
from comfy_cli.local_address import (
    ENV_LOCAL_HEADERS,
    add_local_headers,
    local_headers,
    local_ws_headers,
    merge_local_headers,
)


@pytest.fixture(autouse=True)
def _clear_warned():
    la._warned.clear()
    yield
    la._warned.clear()


def _env(value):
    return {ENV_LOCAL_HEADERS: value}


def test_unset_and_blank_give_no_headers():
    assert local_headers({}) == {}
    assert local_headers(_env("  ")) == {}


def test_object_of_strings_is_used():
    v = json.dumps({"X-Api-Key": "s3cret", "User-Agent": "my-agent/1.0"})
    assert local_headers(_env(v)) == {"X-Api-Key": "s3cret", "User-Agent": "my-agent/1.0"}


@pytest.mark.parametrize(
    "value,problem",
    [
        ("{not json", "not valid JSON"),
        ('["X-Api-Key"]', "not a JSON object"),
        ('{"X-Api-Key": 5}', "is not a string"),
        ('{"Bad Name": "v"}', "invalid header name"),
        ('{"X-Api-Key": "a\\r\\nX-Evil: 1"}', "line break"),
    ],
)
def test_invalid_value_warns_once_and_is_ignored_without_echoing_values(value, problem, capsys):
    assert local_headers(_env(value)) == {}
    assert local_headers(_env(value)) == {}
    err = capsys.readouterr().err
    assert err.count("warning: ignoring COMFY_LOCAL_HEADERS") == 1
    assert problem in err
    assert "X-Evil" not in err


def test_cli_header_wins_case_insensitively():
    env = _env(json.dumps({"content-type": "text/plain", "X-Api-Key": "k"}))
    merged = merge_local_headers({"Content-Type": "application/json"}, env=env)
    assert merged == {"Content-Type": "application/json", "X-Api-Key": "k"}


def test_add_local_headers_keeps_request_own_headers():
    env = _env(json.dumps({"comfy-usage-source": "spoof", "X-Api-Key": "k"}))
    req = urllib.request.Request("http://127.0.0.1:8188/prompt")
    req.add_header("Comfy-Usage-Source", "comfy-cli")
    add_local_headers(req, env=env)
    assert req.get_header("Comfy-usage-source") == "comfy-cli"
    assert req.get_header("X-api-key") == "k"


def test_ws_headers_format():
    assert local_ws_headers(_env(json.dumps({"X-Api-Key": "k"}))) == ["X-Api-Key: k"]
    assert local_ws_headers({}) == []


def test_jobs_http_get_json_sends_the_headers(monkeypatch):
    from comfy_cli.command import jobs

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    seen = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        seen["key"] = req.get_header("X-api-key")
        return _Resp()

    with (
        patch.object(jobs, "plain_urlopen", side_effect=fake_urlopen),
        patch.object(jobs, "read_capped", return_value=b"{}"),
    ):
        assert jobs._http_get_json("http://127.0.0.1:8188/queue") == {}
    assert seen["key"] == "k"


def test_server_probe_sends_the_headers(monkeypatch):
    from comfy_cli import env_checker

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    with patch("comfy_cli.http.local_probe_status", return_value=200) as probe:
        assert env_checker.check_comfy_server_running(8188, "127.0.0.1")
    assert probe.call_args.kwargs["headers"] == {"X-Api-Key": "k"}


def test_run_websocket_sends_the_headers(monkeypatch):
    from comfy_cli.command.run.execution import WorkflowExecution

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    ex = WorkflowExecution.__new__(WorkflowExecution)
    ex.borrowed_client_id = False
    ex.host, ex.port, ex.client_id, ex.timeout = "127.0.0.1", 8188, "cid", 5
    ws = MagicMock()
    ws.getstatus.return_value = 101
    with patch("comfy_cli.command.run.WebSocket", return_value=ws):
        ex.connect()
    assert ws.connect.call_args.kwargs["header"] == ["X-Api-Key: k"]
    assert ws.connect.call_args.kwargs["redirect_limit"] == 0


def test_preflight_object_info_sends_the_headers(monkeypatch):
    from comfy_cli.command.run import preflight

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    resp = MagicMock()
    resp.__enter__.return_value.read.return_value = b"{}"
    with patch.object(preflight, "plain_urlopen", return_value=resp) as op:
        preflight.fetch_object_info("127.0.0.1", 8188, 5)
    req = op.call_args[0][0]
    assert req.full_url == "http://127.0.0.1:8188/object_info"
    assert req.get_header("X-api-key") == "k"


def _capture_templates_request(monkeypatch, where, extra_env=None):
    from comfy_cli.command import templates

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    monkeypatch.setenv("COMFY_WHERE", where)
    monkeypatch.delenv("COMFY_TEMPLATES_BASE_URL", raising=False)
    for k, v in (extra_env or {}).items():
        monkeypatch.setenv(k, v)
    seen = {}
    resp = MagicMock(status=200)
    resp.__enter__.return_value = resp

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["key"] = req.get_header("X-api-key")
        seen["usage_source"] = req.get_header("Comfy-usage-source")
        return resp

    with (
        patch.object(templates, "plain_urlopen", side_effect=fake_urlopen),
        patch.object(templates, "read_capped", return_value=b"{}"),
    ):
        templates._fetch_template_workflow("flux_dev")
    return seen


def test_templates_local_target_sends_the_headers(monkeypatch):
    seen = _capture_templates_request(monkeypatch, "local", {"COMFY_LOCAL_URL": "http://127.0.0.1:8189"})
    assert seen["url"] == "http://127.0.0.1:8189/templates/flux_dev.json"
    assert seen["key"] == "k"


@pytest.mark.parametrize(
    "where,extra",
    [
        ("", None),  # GitHub main
        ("local", {"COMFY_TEMPLATES_BASE_URL": "https://example.com/t"}),  # explicit override is never local
    ],
)
def test_templates_non_local_source_gets_no_headers(monkeypatch, where, extra):
    seen = _capture_templates_request(monkeypatch, where, extra)
    assert seen["key"] is None
    assert seen["usage_source"] is None


def test_templates_local_target_sends_usage_source(monkeypatch):
    seen = _capture_templates_request(monkeypatch, "local", {"COMFY_LOCAL_URL": "http://127.0.0.1:8189"})
    assert seen["usage_source"] == "comfy-cli"


def test_templates_cloud_target_sends_usage_source_but_not_local_headers(monkeypatch):
    with patch("comfy_cli.cloud.get_base_url", return_value="https://cloud.comfy.org/api"):
        seen = _capture_templates_request(monkeypatch, "cloud")
    assert seen["url"] == "https://cloud.comfy.org/api/templates/flux_dev.json"
    assert seen["usage_source"] == "comfy-cli"
    assert seen["key"] is None


def _local_target():
    from comfy_cli.target import local_target

    return local_target("127.0.0.1", 8188)


def _cloud_target():
    from comfy_cli.target import Target

    return Target(kind="cloud", base_url="https://cloud.comfy.org", path_prefix="/api", auth_token="tok")


def test_build_authed_request_local_target_gets_the_headers(monkeypatch):
    from comfy_cli.http import build_authed_request

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k", "Accept": "nope"}))
    req = build_authed_request("http://127.0.0.1:8188/api/userdata", _local_target(), headers={"Accept": "a/b"})
    assert req.get_header("X-api-key") == "k"
    assert req.get_header("Accept") == "a/b"


def test_build_authed_request_cloud_target_never_gets_the_headers(monkeypatch):
    from comfy_cli.http import build_authed_request

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    req = build_authed_request("https://cloud.comfy.org/api/x", _cloud_target())
    assert req.get_header("X-api-key") is None
    assert req.get_header("Authorization") == "Bearer tok"


def _capture_opener(monkeypatch, module, attr):
    seen = {}
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = 200
    resp.read.side_effect = [b"{}", b""]
    resp.headers = {}

    def fake_open(req, timeout=None):
        seen["req"] = req
        return resp

    monkeypatch.setattr(getattr(module, attr), "open", fake_open)
    return seen


def test_request_json_local_target_gets_the_headers(monkeypatch):
    import comfy_cli.http as http_mod

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k"}))
    seen = _capture_opener(monkeypatch, http_mod, "_AUTHED_OPENER")
    try:
        http_mod.request_json("http://127.0.0.1:8188/api/x", _local_target(), max_bytes=1024)
    except Exception:
        pass
    assert seen["req"].get_header("X-api-key") == "k"


@pytest.mark.parametrize("target_fn, expected", [(_local_target, "k"), (_cloud_target, None)])
def test_comfy_client_sends_the_headers_to_local_only(monkeypatch, target_fn, expected):
    import comfy_cli.comfy_client as cc

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Api-Key": "k", "Comfy-Usage-Source": "spoof"}))
    seen = _capture_opener(monkeypatch, cc, "_OPENER")
    try:
        cc.Client(target_fn(), clear_session_on_auth_failure=False).get_system_stats()
    except Exception:
        pass
    assert seen["req"].get_header("X-api-key") == expected
    assert seen["req"].get_header("Comfy-usage-source") == "comfy-cli"


def test_header_name_must_match_whole_string(capsys):
    # `$` matches before a trailing newline; the whole name must be a token.
    assert local_headers(_env(json.dumps({"X-Test\n": "ok"}))) == {}
    assert "invalid header name" in capsys.readouterr().err


def test_value_http_cannot_encode_ignores_variable(capsys):
    assert local_headers(_env(json.dumps({"X-Label": "☃"}))) == {}
    err = capsys.readouterr().err
    assert "cannot carry" in err and "☃" not in err
    assert local_headers(_env(json.dumps({"X-Label": "café"}))) == {"X-Label": "café"}


def test_ws_headers_leave_host_out():
    assert local_ws_headers(_env(json.dumps({"Host": "h.test", "X-Api-Key": "k"}))) == ["X-Api-Key: k"]


class _FakeWS:
    def __init__(self, status=101):
        self.status, self.calls, self.closed = status, [], False

    def connect(self, url, **options):
        self.calls.append((url, options))

    def getstatus(self):
        return self.status

    def close(self):
        self.closed = True


def test_ws_connect_without_headers_is_unchanged():
    ws = _FakeWS()
    la.local_ws_connect(ws, "ws://h:1/ws", env={}, timeout=5)
    assert ws.calls == [("ws://h:1/ws", {"timeout": 5})]


def test_ws_connect_sends_one_host_and_refuses_redirects():
    ws = _FakeWS()
    la.local_ws_connect(ws, "ws://h:1/ws", env=_env(json.dumps({"host": "front.test", "X-Api-Key": "k"})), timeout=5)
    assert ws.calls == [
        ("ws://h:1/ws", {"timeout": 5, "redirect_limit": 0, "header": ["X-Api-Key: k"], "host": "front.test"})
    ]


def test_ws_connect_redirect_answer_closes_and_raises():
    from websocket import WebSocketException

    ws = _FakeWS(status=302)
    with pytest.raises(WebSocketException, match="302"):
        la.local_ws_connect(ws, "ws://h:1/ws", env=_env(json.dumps({"X-Api-Key": "k"})))
    assert ws.closed


def test_ws_connect_real_client_does_not_follow_redirect_with_headers():
    # Drive websocket-client itself: a 302 handshake must not be replayed.
    from websocket import WebSocket, WebSocketException

    resp = MagicMock(status=302, headers={"location": "ws://elsewhere.test/ws"})
    sock = MagicMock()
    with (
        patch("websocket._core.connect", return_value=(sock, ("h", 1, "/ws"))) as conn,
        patch("websocket._core.handshake", return_value=resp),
    ):
        ws = WebSocket()
        # The socket is a mock; a real close() would wait for a close frame.
        with patch.object(ws, "close") as close, pytest.raises(WebSocketException):
            la.local_ws_connect(ws, "ws://h:1/ws", env=_env(json.dumps({"X-Api-Key": "k"})))
    assert conn.call_count == 1
    # websocket-client 1.8 reports the 302 as connected and local_ws_connect closes it;
    # 1.9 raises "Redirect limit exhausted" itself and closes the socket first.
    assert close.call_count + sock.close.call_count == 1


_KEY = json.dumps({"X-Api-Key": "s3cret"})


@pytest.mark.parametrize(
    "url",
    ["http://proxy.example:8188/prompt", "http://192.168.1.20:8188/queue"],
)
def test_headers_over_plain_http_to_another_host_warn_once_without_the_value(url, capsys):
    add_local_headers(urllib.request.Request(url), env=_env(_KEY))
    add_local_headers(urllib.request.Request(url), env=_env(_KEY))
    err = capsys.readouterr().err
    assert err.count("unencrypted http://") == 1
    assert "s3cret" not in err


@pytest.mark.parametrize(
    "url",
    [
        "https://proxy.example/prompt",
        "http://127.0.0.1:8188/prompt",
        "http://127.3.4.5:8188/prompt",
        "http://localhost:8188/prompt",
        "http://[::1]:8188/prompt",
    ],
)
def test_headers_over_https_or_loopback_do_not_warn(url, capsys):
    req = add_local_headers(urllib.request.Request(url), env=_env(_KEY))
    assert req.get_header("X-api-key") == "s3cret"
    assert capsys.readouterr().err == ""


def test_plain_http_without_headers_does_not_warn(capsys):
    add_local_headers(urllib.request.Request("http://proxy.example:8188/prompt"), env={})
    assert capsys.readouterr().err == ""


def test_ws_connect_to_another_host_over_ws_warns(monkeypatch, capsys):
    monkeypatch.setenv(ENV_LOCAL_HEADERS, _KEY)
    ws = MagicMock()
    ws.getstatus.return_value = 101
    la.local_ws_connect(ws, "ws://proxy.example:8188/ws?clientId=x")
    la.local_ws_connect(MagicMock(getstatus=MagicMock(return_value=101)), "wss://proxy.example/ws")
    err = capsys.readouterr().err
    assert err.count("unencrypted ws://") == 1
    assert "s3cret" not in err


def test_urllib_redirect_drops_the_headers():
    req = add_local_headers(urllib.request.Request("http://127.0.0.1:8188/api/templates"), env=_env(_KEY))
    req.add_header("Accept", "application/json")
    new = urllib.request.HTTPRedirectHandler().redirect_request(
        req, None, 302, "Found", {}, "https://login.example/sso"
    )
    assert new.get_header("X-api-key") is None
    assert new.get_header("Accept") == "application/json"
    assert req.get_header("X-api-key") == "s3cret"


@pytest.mark.parametrize("probe", ["env_checker", "job_watcher"])
def test_probes_do_not_follow_redirects_with_headers(monkeypatch, probe):
    from comfy_cli import env_checker, http
    from comfy_cli.command import job_watcher

    monkeypatch.setenv(ENV_LOCAL_HEADERS, _KEY)
    resp = MagicMock(status=200)
    resp.__enter__.return_value = resp
    with (
        patch.object(http, "no_redirect_urlopen", return_value=resp) as no_redirect,
        patch.object(http, "plain_urlopen") as plain,
    ):
        if probe == "env_checker":
            env_checker.check_comfy_server_running(8188, "127.0.0.1")
        else:
            job_watcher._probe_local_server("127.0.0.1", 8188)
    plain.assert_not_called()
    request = no_redirect.call_args.args[0]
    assert request.get_header("X-api-key") == "s3cret"


def test_probe_without_headers_keeps_following_redirects(monkeypatch):
    from comfy_cli import env_checker, http

    monkeypatch.delenv(ENV_LOCAL_HEADERS, raising=False)
    resp = MagicMock(status=200)
    resp.__enter__.return_value = resp
    with (
        patch.object(http, "plain_urlopen", return_value=resp) as plain,
        patch.object(http, "no_redirect_urlopen") as no_redirect,
    ):
        assert env_checker.check_comfy_server_running(8188, "127.0.0.1")
    no_redirect.assert_not_called()
    assert plain.call_args.args[0].full_url == "http://127.0.0.1:8188/history"


def test_refused_redirect_reads_as_its_status(monkeypatch):
    # With a header attached the opener refuses a 30x; the probe reports the
    # 3xx rather than raising, so the server reads as not alive.
    import urllib.error

    from comfy_cli import http

    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 302, "Found", {}, None)

    monkeypatch.setattr(http, "no_redirect_urlopen", refuse)
    assert http.local_probe_status("http://127.0.0.1:8188/history", headers={"X": "y"}, timeout=1) == 302


class _Resp:
    def __init__(self, body=b"{}"):
        self._body = body

    def read(self, *a):
        b, self._body = self._body, b""
        return b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_upload_sends_the_headers_to_local(monkeypatch, tmp_path):
    from comfy_cli.command import transfer
    from comfy_cli.target import local_target

    monkeypatch.setenv(ENV_LOCAL_HEADERS, _KEY)
    seen = {}

    def fake_open(req, timeout=None):
        seen["req"] = req
        return _Resp(b'{"name": "a.png"}')

    monkeypatch.setattr(transfer._TRANSFER_OPENER, "open", fake_open)
    f = tmp_path / "a.png"
    f.write_bytes(b"\x89PNG")
    transfer._upload_file(f, local_target("127.0.0.1", 8188), overwrite=False)
    assert seen["req"].get_header("X-api-key") == "s3cret"
    assert seen["req"].get_header("Content-type").startswith("multipart/form-data")


def test_object_info_load_sends_the_headers_to_local(monkeypatch):
    from comfy_cli.cql import engine

    monkeypatch.setenv(ENV_LOCAL_HEADERS, _KEY)
    monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
    seen = {}

    def fake_open(req, timeout=None):
        seen["req"] = req
        return _Resp(b"{}")

    monkeypatch.setattr(engine._opener, "open", fake_open)
    try:
        engine._load_from_target(mode="local", host="127.0.0.1", port=8188)
    except Exception:
        pass  # only the outgoing request matters here
    assert seen["req"].get_header("X-api-key") == "s3cret"
    assert seen["req"].get_header("Accept") == "application/json"


def test_download_headers_local_only_and_unredirected(monkeypatch):
    from comfy_cli.command import transfer
    from comfy_cli.target import local_target

    monkeypatch.setenv(ENV_LOCAL_HEADERS, json.dumps({"X-Proxy-Token": "s3cret"}))
    local = transfer._with_local_headers({}, local_target("127.0.0.1", 8188))
    assert local == {"X-Proxy-Token": "s3cret"}
    cloud = MagicMock(kind="cloud")
    assert transfer._with_local_headers({"Authorization": "Bearer t"}, cloud) == {"Authorization": "Bearer t"}

    seen = {}

    def fake_open(req, timeout=None):
        seen["req"] = req
        raise OSError("stop")

    monkeypatch.setattr(transfer._DOWNLOAD_OPENER, "open", fake_open)
    try:
        transfer._stream_http_one(
            "http://127.0.0.1:8188/view?filename=a.png", 0, "/nonexistent/a.png", local, MagicMock()
        )
    except BaseException:
        pass
    req = seen["req"]
    assert req.get_header("X-proxy-token") == "s3cret"
    new = transfer._DownloadRedirectHandler().redirect_request(req, None, 302, "Found", {}, "https://cdn.example/a.png")
    assert new.get_header("X-proxy-token") is None
