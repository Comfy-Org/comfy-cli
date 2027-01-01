"""Tests for ``comfy_cli.local_address`` — COMFY_LOCAL_URL parsing + the
local host/port precedence resolver, plus its use at the real resolution sites
(``resolve_target``, the ``jobs`` resolver, and ``comfy env``)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from comfy_cli.local_address import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ENV_LOCAL_URL,
    local_base_url,
    local_ws_url,
    parse_local_url,
    parse_local_url_parts,
    resolve_local_host_port,
)

# ---------------------------------------------------------------------------
# parse_local_url
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("http://127.0.0.1:8189", ("127.0.0.1", 8189)),
        ("127.0.0.1:8189", ("127.0.0.1", 8189)),
        ("http://localhost", ("localhost", None)),  # scheme, no port -> None (falls through)
        ("localhost", ("localhost", None)),  # bare host -> no port
        ("http://example.test:9000/", ("example.test", 9000)),  # trailing path dropped
        ("[::1]:8189", ("::1", 8189)),  # bracketed IPv6 + port
        ("http://[::1]:8189", ("::1", 8189)),  # scheme + bracketed IPv6
        ("[::1]", ("::1", None)),  # bracketed IPv6, no port
        ("::1", ("::1", None)),  # bare IPv6 literal (2+ colons) -> no port
        ("  http://127.0.0.1:8189  ", ("127.0.0.1", 8189)),  # whitespace stripped
        ("HTTP://127.0.0.1:8189", ("127.0.0.1", 8189)),  # scheme case-insensitive
    ],
)
def test_parse_local_url_valid(value, expected):
    assert parse_local_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",  # empty
        "   ",  # whitespace only
        "ws://127.0.0.1:8189",  # unsupported scheme
        "ftp://host:21",  # non-http scheme
        "http://",  # missing host
        ":8189",  # empty host
        "host:notaport",  # non-numeric port
        "host:0",  # port out of range (low)
        "host:70000",  # port out of range (high)
        "[::1:8189",  # unterminated bracket
        "[::1]x8189",  # junk after bracket
        "user@evil.com:8189",  # URL-special char (userinfo '@') in the authority
        "a[xyz]",  # stray brackets in a non-IPv6 authority (markup-injection vector)
        "a[xyz]:8189",  # same, with a port
    ],
)
def test_parse_local_url_invalid_raises(value):
    with pytest.raises(ValueError):
        parse_local_url(value)


# ---------------------------------------------------------------------------
# resolve_local_host_port — precedence
# ---------------------------------------------------------------------------


def test_resolve_defaults_when_nothing_set():
    assert resolve_local_host_port(None, None, env={}) == (DEFAULT_HOST, DEFAULT_PORT)


def test_resolve_flag_wins_over_everything():
    env = {ENV_LOCAL_URL: "http://envhost:9000"}
    bg = ("bghost", 9001, 4242)
    assert resolve_local_host_port("flaghost", 7000, background=bg, env=env) == ("flaghost", 7000)


def test_resolve_env_wins_over_background_and_default():
    env = {ENV_LOCAL_URL: "http://envhost:9000"}
    bg = ("bghost", 9001, 4242)
    assert resolve_local_host_port(None, None, background=bg, env=env) == ("envhost", 9000)


def test_resolve_background_wins_over_default():
    assert resolve_local_host_port(None, None, background=("bghost", 9001, 4242), env={}) == ("bghost", 9001)


def test_resolve_host_and_port_are_independent():
    # Explicit --port with no --host still takes the env var's host.
    env = {ENV_LOCAL_URL: "http://envhost:9000"}
    assert resolve_local_host_port(None, 7000, env=env) == ("envhost", 7000)
    # Explicit --host with no --port still takes the env var's port.
    assert resolve_local_host_port("flaghost", None, env=env) == ("flaghost", 9000)


def test_resolve_env_port_only_keeps_default_host():
    # COMFY_LOCAL_URL carrying only a host still contributes just its host;
    # the port falls through to the default (no port in the URL -> 8188).
    env = {ENV_LOCAL_URL: "http://envhost"}
    assert resolve_local_host_port(None, None, env=env) == ("envhost", DEFAULT_PORT)


def test_resolve_host_only_env_falls_through_to_background_port():
    # A host-only COMFY_LOCAL_URL must NOT shadow a recorded background port
    # with a defaulted 8188: host comes from the env, port from background.
    env = {ENV_LOCAL_URL: "http://envhost"}
    assert resolve_local_host_port(None, None, background=("bghost", 9001, 4242), env=env) == ("envhost", 9001)


def test_resolve_env_brackets_in_host_are_ignored_with_warning(capsys):
    # A stray-bracket authority is malformed: ignored (not a live target), and
    # never flows into a URL / Rich markup where it would corrupt output.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "http://a[xyz]:8189"}
    assert resolve_local_host_port(None, None, background=("bghost", 9001), env=env) == ("bghost", 9001)
    assert ENV_LOCAL_URL in capsys.readouterr().err


def test_resolve_invalid_env_warning_redacts_userinfo(capsys):
    # Credentials in a mistyped value must not be echoed to stderr / CI logs.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "http://user:s3cret@host/path"}  # '@' fails validation
    resolve_local_host_port(None, None, env=env)
    err = capsys.readouterr().err
    assert "s3cret" not in err and "user" not in err
    assert "***@host" in err


def test_resolve_invalid_env_is_ignored_with_warning(capsys):
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "ftp://not-http:9000"}
    # Falls through to background/default; the bad value is ignored, not raised.
    assert resolve_local_host_port(None, None, background=("bghost", 9001), env=env) == ("bghost", 9001)
    err = capsys.readouterr().err
    assert ENV_LOCAL_URL in err and "ftp://not-http:9000" in err


def test_resolve_invalid_env_warning_is_deduplicated(capsys):
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "garbage://x"}
    resolve_local_host_port(None, None, env=env)
    resolve_local_host_port(None, None, env=env)
    # Only one warning line for the same bad value across the process.
    assert capsys.readouterr().err.count(ENV_LOCAL_URL) == 1


def test_resolve_env_path_prefix_is_kept_without_warning(capsys):
    # A reverse-proxy prefix is now honoured, so it is no longer warned about.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "http://proxy.test:8080/comfyui"}
    assert resolve_local_host_port(None, None, env=env) == ("proxy.test", 8080)
    assert capsys.readouterr().err == ""
    assert local_base_url("proxy.test", 8080, env=env) == "http://proxy.test:8080/comfyui"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("http://h.test:8080/comfyui", ("http", "h.test", 8080, "/comfyui")),
        ("http://h.test:8080/comfyui/", ("http", "h.test", 8080, "/comfyui")),
        ("https://h.test:443/a/b/?x=1#y", ("https", "h.test", 443, "/a/b")),
        ("HTTPS://h.test", ("https", "h.test", 443, "")),  # https with no port is 443
        ("h.test:8189", ("http", "h.test", 8189, "")),
        ("http://[::1]:8189/p", ("http", "::1", 8189, "/p")),
        ("http://h.test:8080?next=/a/b", ("http", "h.test", 8080, "")),  # '/' inside a query is not a path
        ("http://h.test:8080/caf\u00e9", ("http", "h.test", 8080, "/caf%C3%A9")),
        ("http://h.test:8080/[/x]", ("http", "h.test", 8080, "/%5B/x%5D")),
        ("http://h.test:8080/a%20b/c", ("http", "h.test", 8080, "/a%20b/c")),  # existing escapes kept
    ],
)
def test_parse_local_url_parts(value, expected):
    assert parse_local_url_parts(value) == expected


@pytest.mark.parametrize("prefix", ["/caf\u00e9", "/[/x]", "/[bold]x"])
def test_env_prefix_reaches_urllib_and_rich_markup_safely(prefix):
    # urllib's request line is ASCII-only, and the base URL is printed inside
    # Rich markup by `comfy jobs watch` and `comfy env`.
    import http.client

    from rich.text import Text

    env = {ENV_LOCAL_URL: f"http://proxy.test:8080{prefix}"}
    url = local_base_url("proxy.test", 8080, env=env)
    assert url.isascii() and "[" not in url and "]" not in url
    conn = http.client.HTTPConnection("proxy.test", 8080)
    conn.putrequest("GET", url.split("8080", 1)[1] + "/object_info")  # raised UnicodeEncodeError before
    assert Text.from_markup(f"[cyan]{url}[/cyan]").plain == url


def test_local_base_url_keeps_scheme_and_prefix_only_for_the_env_address():
    env = {ENV_LOCAL_URL: "https://proxy.test:8443/comfyui"}
    assert local_base_url("proxy.test", 8443, env=env) == "https://proxy.test:8443/comfyui"
    assert local_base_url("PROXY.test", 8443, env=env) == "https://PROXY.test:8443/comfyui"
    # A --host / --port naming another address is plain http at the root, as before.
    assert local_base_url("127.0.0.1", 8188, env=env) == "http://127.0.0.1:8188"
    assert local_base_url("proxy.test", 9000, env=env) == "http://proxy.test:9000"
    assert local_base_url("127.0.0.1", 8188, env={}) == "http://127.0.0.1:8188"
    # Host-only http value: the prefix applies at whatever port the resolver chose.
    env2 = {ENV_LOCAL_URL: "http://proxy.test/comfyui"}
    assert local_base_url("proxy.test", 8188, env=env2) == "http://proxy.test:8188/comfyui"
    # An https value with no port means 443, not 8188.
    env3 = {ENV_LOCAL_URL: "https://proxy.test/comfyui"}
    assert local_base_url("proxy.test", 443, env=env3) == "https://proxy.test:443/comfyui"
    assert local_base_url("proxy.test", 8188, env=env3) == "http://proxy.test:8188"


def test_https_local_url_without_port_defaults_to_443():
    assert parse_local_url_parts("https://comfy.example.com/comfyui") == ("https", "comfy.example.com", 443, "/comfyui")
    assert parse_local_url("https://comfy.example.com") == ("comfy.example.com", 443)
    # Plain http keeps "no port" so a background server's port can be used.
    assert parse_local_url("http://comfy.example.com") == ("comfy.example.com", None)


@pytest.mark.parametrize(
    "env_host,flag_host", [("localhost", "127.0.0.1"), ("127.0.0.1", "localhost"), ("[::1]", "localhost")]
)
def test_local_base_url_folds_loopback_spellings(env_host, flag_host):
    env = {ENV_LOCAL_URL: f"https://{env_host}:8443/comfyui"}
    url_host = "[::1]" if flag_host == "::1" else flag_host
    assert local_base_url(flag_host, 8443, env=env) == f"https://{url_host}:8443/comfyui"


def test_local_base_url_brackets_ipv6_once():
    env = {ENV_LOCAL_URL: "http://[::1]:8189/p"}
    assert local_base_url("::1", 8189, env=env) == "http://[::1]:8189/p"
    assert local_base_url("[::1]", 8189, env=env) == "http://[::1]:8189/p"
    assert local_base_url("[::1]", 8188, env={}) == "http://[::1]:8188"


def test_local_ws_url_follows_the_scheme():
    assert local_ws_url("proxy.test", 8443, "/ws?clientId=a", env={ENV_LOCAL_URL: "https://proxy.test:8443/c"}) == (
        "wss://proxy.test:8443/c/ws?clientId=a"
    )
    assert local_ws_url("127.0.0.1", 8188, "/ws", env={}) == "ws://127.0.0.1:8188/ws"


def test_local_target_carries_https_and_prefix(monkeypatch):
    from comfy_cli.target import local_target

    monkeypatch.setenv(ENV_LOCAL_URL, "https://proxy.test:8443/comfyui")
    with patch("comfy_cli.local_address.resolve_local_host_port", return_value=("proxy.test", 8443)):
        t = local_target()
    assert t.base_url == "https://proxy.test:8443/comfyui"
    assert t.url("history") == "https://proxy.test:8443/comfyui/history"


def test_parse_local_url_rejects_control_chars_in_path():
    with pytest.raises(ValueError):
        parse_local_url_parts("http://h.test:8080/a\nb")


def test_resolve_env_query_text_is_never_echoed(capsys):
    # A query or fragment can carry a token; the warning names it, never prints it.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "http://proxy.test:8080/?token=SECRET#access_token=OTHER"}
    assert resolve_local_host_port(None, None, env=env) == ("proxy.test", 8080)
    err = capsys.readouterr().err
    assert "query and fragment" in err
    assert "SECRET" not in err and "OTHER" not in err and "token" not in err


@pytest.mark.parametrize("value", ["http://127.0.0.1:8189", "http://127.0.0.1:8189/", "127.0.0.1:8189"])
def test_resolve_env_without_path_does_not_warn(capsys, value):
    import comfy_cli.local_address as la

    la._warned.clear()
    resolve_local_host_port(None, None, env={ENV_LOCAL_URL: value})
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# Integration — the env var reaches the real resolution sites
# ---------------------------------------------------------------------------


def test_resolve_target_local_honors_env(monkeypatch):
    from comfy_cli.target import resolve_target

    monkeypatch.setenv(ENV_LOCAL_URL, "http://127.0.0.1:8189")
    target = resolve_target(where="local")
    assert target.kind == "local"
    assert target.base_url == "http://127.0.0.1:8189"
    assert target.host == "127.0.0.1"
    assert target.port == 8189


def test_resolve_target_local_brackets_ipv6_in_url_only(monkeypatch):
    """``base_url`` gets the bracketed literal; ``Target.host`` stays bare.

    The two are deliberately different representations: the URL needs RFC 3986
    §3.2.2 brackets, while ``host`` is the bracket-stripped value the address
    resolver validated. Pins that distinction across the shared
    ``_bracket_host`` choke point.
    """
    from comfy_cli.target import resolve_target

    monkeypatch.setenv(ENV_LOCAL_URL, "http://[::1]:8189")
    target = resolve_target(where="local")
    assert target.base_url == "http://[::1]:8189"
    assert target.host == "::1"
    assert target.port == 8189


def test_resolve_target_local_flag_beats_env(monkeypatch):
    from comfy_cli.target import resolve_target

    monkeypatch.setenv(ENV_LOCAL_URL, "http://127.0.0.1:8189")
    target = resolve_target(where="local", port=8188)
    # Explicit --port wins; host still comes from the env var.
    assert target.base_url == "http://127.0.0.1:8188"
    assert target.port == 8188


def test_resolve_target_cloud_forwards_allow_clear(monkeypatch):
    import comfy_cli.credentials
    from comfy_cli.target import resolve_target

    seen: dict = {}

    def fake_resolve(**kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(comfy_cli.credentials, "resolve_cloud_credential", fake_resolve)
    target = resolve_target(where="cloud", allow_clear=False)
    assert target.kind == "cloud"
    assert seen["allow_clear"] is False


def test_jobs_resolver_honors_env(monkeypatch):
    from comfy_cli.command.jobs import _resolve_host_port

    monkeypatch.setenv(ENV_LOCAL_URL, "http://127.0.0.1:8189")
    with patch("comfy_cli.host_port.ConfigManager") as cm:
        cm.return_value.background = None
        assert _resolve_host_port(None, None) == ("127.0.0.1", 8189)
        # Explicit flag still wins over the env var.
        assert _resolve_host_port(None, 8188) == ("127.0.0.1", 8188)


def test_run_resolver_precedence(monkeypatch):
    from comfy_cli.host_port import resolve_host_port

    monkeypatch.setenv(ENV_LOCAL_URL, "http://envhost:8189")
    with patch("comfy_cli.host_port.ConfigManager") as cm:
        # env beats background beats default.
        cm.return_value.background = ("bghost", 9001, 4242)
        assert resolve_host_port(None, None) == ("envhost", 8189)
        # explicit flag beats env.
        assert resolve_host_port("flaghost", 7000) == ("flaghost", 7000)


def test_env_json_reports_url_from_env_var(monkeypatch):
    """`comfy env --json` server.url honors COMFY_LOCAL_URL (mocked probe)."""
    from comfy_cli.env_checker import EnvChecker

    monkeypatch.setenv(ENV_LOCAL_URL, "http://127.0.0.1:8189")
    checker = EnvChecker()
    with (
        patch("comfy_cli.env_checker.check_comfy_server_running", return_value=True),
        patch("comfy_cli.env_checker.ConfigManager") as cm,
    ):
        cm.return_value.background = None
        cm.return_value.get_data.return_value = {}
        data = checker.fill_data()
    assert data["server"]["running"] is True
    assert data["server"]["url"] == "http://127.0.0.1:8189"


def test_env_probe_uses_resolved_address(monkeypatch):
    """The probe must hit the env-resolved address, not hardcoded :8188."""
    from comfy_cli import env_checker

    monkeypatch.setenv(ENV_LOCAL_URL, "http://127.0.0.1:8189")
    checker = env_checker.EnvChecker()
    with (
        patch("comfy_cli.env_checker.check_comfy_server_running", return_value=False) as probe,
        patch("comfy_cli.env_checker.ConfigManager") as cm,
    ):
        cm.return_value.background = None
        cm.return_value.get_data.return_value = {}
        checker.fill_data()
    assert probe.call_args.kwargs == {"port": 8189, "host": "127.0.0.1"}


def test_env_json_reports_bracketed_ipv6(monkeypatch):
    from comfy_cli.env_checker import EnvChecker

    monkeypatch.setenv(ENV_LOCAL_URL, "http://[::1]:8189")
    checker = EnvChecker()
    with (
        patch("comfy_cli.env_checker.check_comfy_server_running", return_value=True),
        patch("comfy_cli.env_checker.ConfigManager") as cm,
    ):
        cm.return_value.background = None
        cm.return_value.get_data.return_value = {}
        data = checker.fill_data()
    assert data["server"]["url"] == "http://[::1]:8189"


def test_job_watcher_state_beats_env(monkeypatch):
    """Per-job recorded state wins over the env var: flag > state > env > default."""
    from comfy_cli.command import job_watcher

    monkeypatch.setenv(ENV_LOCAL_URL, "http://envhost:8189")
    state = MagicMock()
    state.host = "recorded-host"
    state.port = 9999
    state.prompt_id = "pid"
    captured = {}

    def fake_snapshot(h, p, pid):
        captured["h"], captured["p"] = h, p
        return None  # no record yet -> watcher keeps polling, returns False

    with patch("comfy_cli.command.jobs._snapshot", side_effect=fake_snapshot):
        job_watcher._poll_local_once(state, host=None, port=None)
    assert (captured["h"], captured["p"]) == ("recorded-host", 9999)


# ---------------------------------------------------------------------------
# wildcard bind-address canonicalization
# ---------------------------------------------------------------------------
#
# `config.background` records the raw `--listen` value `comfy launch` passed to
# ComfyUI — a BIND address. `--listen 0.0.0.0` (or `::`) means "every
# interface"; as a *destination* it isn't a real address. Windows refuses to
# connect to it, and the object_info fetch's loopback guard rejects it as a
# non-loopback local host — so feeding it through unchanged turned a reachable
# background server into a hard failure for `comfy validate` / `comfy nodes`.


@pytest.mark.parametrize(
    ("listen", "expected"),
    [
        ("0.0.0.0", DEFAULT_HOST),
        ("::", "::1"),
        ("[::]", "::1"),
        (" 0.0.0.0 ", DEFAULT_HOST),  # the recorded value is not pre-stripped
    ],
)
def test_wildcard_background_host_becomes_loopback(listen, expected, monkeypatch):
    monkeypatch.delenv(ENV_LOCAL_URL, raising=False)
    assert resolve_local_host_port(None, None, background=(listen, 8388, 42)) == (expected, 8388)


def test_non_wildcard_background_host_is_untouched(monkeypatch):
    """Only the wildcards are rewritten — a real recorded address passes through."""
    monkeypatch.delenv(ENV_LOCAL_URL, raising=False)
    assert resolve_local_host_port(None, None, background=("::1", 8388, 42)) == ("::1", 8388)


def test_explicit_wildcard_host_flag_is_not_rewritten(monkeypatch):
    """The canonicalization is scoped to the recorded BIND address. An explicit
    `--host 0.0.0.0` is the user naming a destination; leave it alone so the
    downstream guards judge what they were actually given."""
    monkeypatch.delenv(ENV_LOCAL_URL, raising=False)
    assert resolve_local_host_port("0.0.0.0", None, background=("127.0.0.1", 8388, 42)) == ("0.0.0.0", 8388)


def test_jobs_requests_use_the_env_scheme_and_prefix(monkeypatch):
    # comfy jobs ls against a ComfyUI behind an https, path-prefixed proxy.
    from comfy_cli.command import jobs

    monkeypatch.setenv(ENV_LOCAL_URL, "https://proxy.test:8443/comfyui")
    seen = []

    def fake_get(url, **_kw):
        seen.append(url)
        return {"queue_running": [], "queue_pending": []} if url.endswith("/queue") else {}

    monkeypatch.setattr(jobs, "_http_get_json", fake_get)
    jobs._gather_jobs("proxy.test", 8443, limit=5)
    assert seen and all(u.startswith("https://proxy.test:8443/comfyui/") for u in seen), seen


def test_run_execution_urls_follow_the_env_scheme_and_prefix(monkeypatch):
    # comfy run: POST /prompt, the websocket and /view links all reach the proxy URL.
    from comfy_cli.command.run.execution import WorkflowExecution

    monkeypatch.setenv(ENV_LOCAL_URL, "https://proxy.test:8443/comfyui")
    ex = WorkflowExecution.__new__(WorkflowExecution)
    ex.host, ex.port = "proxy.test", 8443
    assert ex._base_url() == "https://proxy.test:8443/comfyui"
    assert ex._view_url("a.png", "", "output").startswith("https://proxy.test:8443/comfyui/view?")
    ex.host, ex.port = "127.0.0.1", 8188  # a --host elsewhere is unchanged
    assert ex._view_url("a.png", "", "output").startswith("http://127.0.0.1:8188/view?")


def test_run_websocket_follows_the_env_scheme_and_prefix(monkeypatch):
    from comfy_cli.command import run as run_pkg
    from comfy_cli.command.run.execution import WorkflowExecution

    monkeypatch.setenv(ENV_LOCAL_URL, "https://proxy.test:8443/comfyui")
    ws = MagicMock()
    monkeypatch.setattr(run_pkg, "WebSocket", lambda: ws)
    ex = WorkflowExecution.__new__(WorkflowExecution)
    ex.host, ex.port, ex.client_id, ex.timeout = "proxy.test", 8443, "cid", 5
    ex.borrowed_client_id = False
    ex.connect()
    assert ws.connect.call_args[0][0] == "wss://proxy.test:8443/comfyui/ws?clientId=cid"


def test_server_probe_follows_the_env_scheme_and_prefix(monkeypatch):
    # `comfy jobs` gates on this probe, so it must reach the proxy URL too.
    import requests

    from comfy_cli.env_checker import check_comfy_server_running

    monkeypatch.setenv(ENV_LOCAL_URL, "https://proxy.test:8443/comfyui")
    resp = MagicMock(status_code=200)
    with patch.object(requests, "get", return_value=resp) as get:
        assert check_comfy_server_running(8443, "proxy.test") is True
    assert get.call_args[0][0] == "https://proxy.test:8443/comfyui/history"


def test_resolve_invalid_env_warning_omits_query_and_fragment(capsys):
    # A query or fragment can carry a token; the malformed-value warning must not echo it.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "http://proxy.test:8080/a b?token=SECRET#OTHER"}
    resolve_local_host_port(None, None, env=env)
    err = capsys.readouterr().err
    assert "SECRET" not in err and "OTHER" not in err
    assert "proxy.test:8080/a b?<omitted>" in err


def test_resolve_invalid_env_warning_masks_userinfo_holding_query_delimiter(capsys):
    # A ``?`` inside the password must not stop the userinfo mask: redact first, then cut.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "ftp://user:SECRET?x@proxy.test/path"}
    resolve_local_host_port(None, None, env=env)
    err = capsys.readouterr().err
    assert "warning: ignoring invalid" in err
    assert "SECRET" not in err


def test_resolve_invalid_env_parse_error_masks_password_cut_by_query(capsys):
    # The strip cuts ``user:SECRET?x@host`` to ``user:SECRET``; the port error must not quote SECRET.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "http://user:SECRET?x@proxy.test"}
    resolve_local_host_port(None, None, env=env)
    err = capsys.readouterr().err
    assert "invalid port" in err
    assert "SECRET" not in err


def test_parse_scheme_detection_ignores_scheme_marker_in_query(capsys):
    # ``://`` inside a query is not a scheme: the address parses and the token is never echoed.
    import comfy_cli.local_address as la

    la._warned.clear()
    assert parse_local_url_parts("proxy.test:8080/?next=x://TOKEN") == ("http", "proxy.test", 8080, "")
    resolve_local_host_port(None, None, env={ENV_LOCAL_URL: "proxy.test:8080/?next=x://TOKEN"})
    assert "TOKEN" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "value",
    ["http://user:SECRET?x/y@proxy.test", "http://user:SECRET#x/y@proxy.test"],
)
def test_resolve_invalid_env_masks_password_holding_slash_after_delimiter(capsys, value):
    # ``/`` after the ``?``/``#`` hid the ``@`` from both the value mask and the error mask.
    import comfy_cli.local_address as la

    la._warned.clear()
    resolve_local_host_port(None, None, env={ENV_LOCAL_URL: value})
    err = capsys.readouterr().err
    assert "warning: ignoring invalid" in err
    assert "SECRET" not in err


def test_resolve_env_query_warning_never_names_an_overridden_destination(capsys):
    # The warning runs before flag precedence, so it must not claim the env address is used.
    import comfy_cli.local_address as la

    la._warned.clear()
    env = {ENV_LOCAL_URL: "https://proxy.test:8443/comfyui?mode=test"}
    assert resolve_local_host_port("localhost", 9191, env=env) == ("localhost", 9191)
    err = capsys.readouterr().err
    assert err.count("ignoring the query") == 1
    assert "proxy.test" not in err


def test_local_base_url_matches_wildcard_env_host_after_loopback_rewrite():
    # ``comfy run`` turns ``0.0.0.0`` into ``127.0.0.1`` before building the URL.
    env = {ENV_LOCAL_URL: "https://0.0.0.0:8443/comfyui"}
    assert local_base_url("127.0.0.1", 8443, env=env) == "https://127.0.0.1:8443/comfyui"


@pytest.mark.parametrize(
    "value",
    [
        "http://user:SECRET@proxy.test:bad?token=OTHER",
        "http://user:SECRET@proxy.test:bad#token=OTHER",
        "http://user:SECRET@proxy.test:bad?token=OTHER#frag=THIRD",
    ],
)
def test_resolve_invalid_env_warning_hides_userinfo_and_query_or_fragment_secrets(capsys, value):
    # Userinfo plus a token in the query or fragment: neither secret reaches stderr.
    import comfy_cli.local_address as la

    la._warned.clear()
    resolve_local_host_port(None, None, env={ENV_LOCAL_URL: value})
    err = capsys.readouterr().err
    assert "warning: ignoring invalid" in err
    for secret in ("SECRET", "OTHER", "THIRD"):
        assert secret not in err
