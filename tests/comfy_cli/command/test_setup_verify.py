"""``comfy setup``'s verify step reports its outcome, not that it ran.

A key Cloud refuses (401/403) or a Cloud that cannot be reached used to print
"Cloud reachable" and emit ``verified: true``, so a mistyped or revoked key
passed setup silently.
"""

from __future__ import annotations

import urllib.error

import pytest

from comfy_cli import comfy_client
from comfy_cli.command import setup as setup_inner


def _client_raising(exc):
    class _Client:
        def __init__(self, _target):
            pass

        def get_job_status(self, _pid, **_kw):
            raise exc

    return _Client


@pytest.fixture
def cloud(monkeypatch):
    printed: list[str] = []
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **_k: printed.append(" ".join(map(str, a))))
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **_k: object())
    # The node-count subprocess must not run: it would reach a real server.
    monkeypatch.setattr("subprocess.run", lambda *a, **k: (_ for _ in ()).throw(OSError("blocked")))

    def use(exc):
        monkeypatch.setattr(comfy_client, "Client", _client_raising(exc))
        return printed

    return use


def test_refused_credential_is_not_verified(cloud):
    printed = cloud(comfy_client.HTTPError(401, "refused"))
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "refused the credential" in text
    assert "Cloud reachable" not in text


def test_403_is_a_refusal_with_the_server_reason_not_a_bad_key(cloud):
    # A plan or workspace limit answers 403 too; re-entering the key cannot fix it.
    printed = cloud(comfy_client.HTTPError(403, "[b]workspace[/b] suspended\x1b[2J"))
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "refused access (403)" in text
    assert "check the API key" not in text
    assert "\\[b]workspace" in text
    assert "\x1b" not in text


def test_403_insufficient_scope_says_re_authorize(cloud):
    printed = cloud(
        comfy_client.HTTPError(
            403,
            "insufficient_scope",
            "insufficient_scope: comfy:jobs",
            www_authenticate=('Bearer error="insufficient_scope", scope="comfy:jobs"',),
        )
    )
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "predates a permission change" in text
    assert "check the API key" not in text


def test_unreachable_cloud_is_not_verified(cloud):
    printed = cloud(urllib.error.URLError("no route"))
    assert setup_inner._verify_cloud(None) is False
    assert "Cloud reachable" not in "\n".join(printed)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (302, False),
        (401, False),
        (402, False),
        (403, False),
        (404, True),
        (407, False),
        (429, False),
        (500, False),
        (503, False),
    ],
)
def test_only_an_accepted_credential_is_verified(monkeypatch, status, expected):
    # Through the real Client.get_job_status: a 404 on the made-up job id is
    # "missing" (accepted credential); nothing else proves Cloud accepted it.
    import subprocess
    from types import SimpleNamespace

    target = SimpleNamespace(is_cloud=True, api_key="test", auth_token=None, jobs_path="/jobs")
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: target)

    def fail(self, method, path, **kw):
        raise comfy_client.HTTPError(status, "probe")

    monkeypatch.setattr(comfy_client.Client, "_request", fail)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    messages: list[str] = []
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **_k: messages.append(" ".join(map(str, a))))
    assert setup_inner._verify_cloud(None) is expected
    assert any("Cloud reachable" in line for line in messages) is expected


def test_local_config_error_keeps_its_reason(monkeypatch):
    import typer

    printed: list[str] = []
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **_k: printed.append(" ".join(map(str, a))))

    def bad(**_k):
        raise typer.BadParameter("COMFY_CLOUD_PROJECT_ID is not a valid id")

    monkeypatch.setattr("comfy_cli.target.resolve_target", bad)
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "COMFY_CLOUD_PROJECT_ID is not a valid id" in text


def _probe_capture(monkeypatch, active):
    """resolve_target returns ``active``; record the Target the probe used."""
    import subprocess
    from types import SimpleNamespace

    from comfy_cli.target import Target

    seen: dict = {}

    class _Client:
        def __init__(self, target):
            seen["target"] = target

        def get_job_status(self, _pid, **_kw):
            return {"status": "missing"}

    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **_k: active)
    monkeypatch.setattr(comfy_client, "Client", _Client)

    def run(*a, **kw):
        seen["env"] = kw.get("env")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, "run", run)
    printed: list[str] = []
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **_k: printed.append(" ".join(map(str, a))))
    return Target, seen, printed


def test_supplied_key_is_the_one_probed_when_a_session_outranks_it(monkeypatch):
    from types import SimpleNamespace

    Target, seen, printed = _probe_capture(monkeypatch, None)
    active = Target(kind="cloud", base_url="http://127.0.0.1:1", path_prefix="/api", jobs_path="jobs", auth_token="jwt")
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **_k: active)
    monkeypatch.setattr(
        "comfy_cli.credentials.resolve_cloud_credential",
        lambda **_k: SimpleNamespace(kind="oauth", value="jwt", source="session"),
    )
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "env-jwt")
    assert setup_inner._verify_cloud(None, api_key="typed-key") is True
    assert seen["target"].api_key == "typed-key"
    assert seen["target"].auth_token is None
    assert seen["env"]["COMFY_CLOUD_API_KEY"] == "typed-key"
    assert "COMFY_CLOUD_AUTH_TOKEN" not in seen["env"]
    text = "\n".join(printed)
    assert "your signed-in session ahead of it" in text


def test_no_outrank_warning_when_the_supplied_key_is_the_active_one(monkeypatch):
    Target, seen, printed = _probe_capture(monkeypatch, None)
    active = Target(kind="cloud", base_url="http://127.0.0.1:1", path_prefix="/api", jobs_path="jobs", api_key="k")
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **_k: active)
    assert setup_inner._verify_cloud(None, api_key="k") is True
    assert seen["target"].api_key == "k"
    assert not any("ahead of it" in line for line in printed)


def test_failed_check_changes_the_final_banner():
    import io

    from rich.console import Console

    buf = io.StringIO()
    setup_inner._print_done(Console(file=buf, width=120), "cloud", check_failed=True)
    assert "connection check failed" in buf.getvalue()
    assert "You're all set" not in buf.getvalue()
    buf = io.StringIO()
    setup_inner._print_done(Console(file=buf, width=120), "cloud")
    assert "You're all set" in buf.getvalue()


def test_unauthenticated_is_not_verified(cloud):
    cloud(comfy_client.Unauthenticated("no credential"))
    assert setup_inner._verify_cloud(None) is False


def test_do_verify_returns_the_cloud_outcome(monkeypatch):
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **k: None)
    monkeypatch.setattr(setup_inner, "_verify_cloud", lambda _c, **_k: False)
    assert setup_inner._do_verify(None, "cloud") is False
    monkeypatch.setattr(setup_inner, "_verify_cloud", lambda _c, **_k: True)
    assert setup_inner._do_verify(None, "cloud") is True


def test_do_verify_local_not_running_is_not_verified(monkeypatch):
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **k: None)
    monkeypatch.setattr("comfy_cli.env_checker.check_comfy_server_running", lambda *_a: False)
    monkeypatch.setattr("comfy_cli.local_address.resolve_local_host_port", lambda *a, **k: ("127.0.0.1", 8188))
    assert setup_inner._do_verify(None, "local") is False


@pytest.mark.parametrize(
    ("status", "reason"),
    [(404, "not_found"), (400, "project_id_invalid"), (403, "project_frozen")],
)
def test_refused_project_is_not_verified_and_names_the_project(cloud, status, reason):
    printed = cloud(
        comfy_client.CloudProjectRefused(
            status, "refused", project_id="proj-stale", reason=reason, server_message="[no] such project"
        )
    )
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "Cloud reachable" not in text
    assert "proj-stale" in text
    assert "comfy cloud project clear" in text
    # A project refusal is not a credential problem.
    assert "check the API key" not in text
    # Server text is printed literally, not parsed as Rich markup.
    assert "\\[no]" in text


def test_refused_project_message_cannot_drive_the_terminal(cloud):
    # Rich's escape() handles markup only; a raw CSI in the server text would
    # reach the terminal and could clear earlier setup diagnostics.
    printed = cloud(
        comfy_client.CloudProjectRefused(
            404, "refused", project_id="proj-stale", reason="not_found", server_message="\x1b[2Jrefused"
        )
    )
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "\x1b" not in text
    assert "proj-stale" in text


def test_403_reason_comes_from_the_body(cloud):
    # The real client puts the status text in `message` and the payload in `body`.
    printed = cloud(comfy_client.HTTPError(403, "Forbidden", '{"error":{"message":"workspace suspended"}}'))
    assert setup_inner._verify_cloud(None) is False
    assert "workspace suspended" in "\n".join(printed)


def test_header_error_never_prints_the_key(cloud):
    key = "synthetic-key\nextra"
    printed = cloud(ValueError(f"Invalid header value {key.encode()!r}"))
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "synthetic-key" not in text
    assert "extra" not in text
    assert "invalid characters" in text


def test_other_exception_prints_only_its_type(cloud):
    printed = cloud(RuntimeError("token=secret-value in a url"))
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "secret-value" not in text
    assert "RuntimeError" in text


def test_key_with_control_characters_is_not_saved(monkeypatch):
    from comfy_cli.auth import store

    saved = []
    monkeypatch.setattr(store, "set", lambda *a: saved.append(a))
    printed: list[str] = []
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **_k: printed.append(" ".join(map(str, a))))
    assert setup_inner._auth_api_key_direct("abc\ndef") is False
    assert saved == []
    assert "control characters" in "\n".join(printed)
    assert "abc" not in "\n".join(printed)


@pytest.mark.parametrize(
    ("status", "skip", "passed"),
    [
        (404, False, True),
        (429, False, False),
        (500, False, False),
        (401, False, False),
        (403, False, False),
        (None, True, False),
    ],
)
def test_setup_emits_the_check_outcome_through_execute(monkeypatch, status, skip, passed):
    """Drives `setup.execute`, not the helper: the emitted `verified`, the key
    probed and the banner all follow the check's outcome."""
    import subprocess
    from dataclasses import dataclass
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from comfy_cli import config_manager, credentials, target, where

    @dataclass
    class Route:
        is_cloud: bool = True
        jobs_path: str = "/jobs"
        api_key: str = "other"
        auth_token: str = "dummy"
        base_url: str = "http://127.0.0.1:1"

    renderer = MagicMock()
    monkeypatch.setattr(credentials, "resolve_cloud_credential", lambda **kw: None)
    monkeypatch.setattr(setup_inner, "get_renderer", lambda: renderer)
    for name in (
        "_auth_api_key_direct",
        "_do_project_dir",
        "_do_preview",
        "_do_consent",
        "_print_welcome",
        "_print_done",
        "pprint",
    ):
        monkeypatch.setattr(setup_inner, name, MagicMock(return_value=True))
    monkeypatch.setattr(config_manager, "ConfigManager", MagicMock())
    monkeypatch.setattr(where, "get_global_flag", lambda: None)
    monkeypatch.setattr(target, "resolve_target", lambda **kw: Route())
    observed = []

    def request(self, *a, **kw):
        observed.append((self.target.api_key, self.target.auth_token))
        raise comfy_client.HTTPError(status, "probe")

    monkeypatch.setattr(comfy_client.Client, "_request", request)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    setup_inner.execute(where="cloud", api_key="dummy-input", non_interactive=True, skip_skills=True, skip_verify=skip)
    assert observed == ([] if skip else [("dummy-input", None)])
    assert renderer.emit.call_args.args[0]["verified"] is passed
    assert setup_inner._print_done.call_args.kwargs["check_failed"] is (not skip and not passed)
