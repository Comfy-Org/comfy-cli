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


@pytest.mark.parametrize("status", [401, 403])
def test_refused_credential_is_not_verified(cloud, status):
    printed = cloud(comfy_client.HTTPError(status, "refused"))
    assert setup_inner._verify_cloud(None) is False
    text = "\n".join(printed)
    assert "refused the credential" in text
    assert "Cloud reachable" not in text


def test_unreachable_cloud_is_not_verified(cloud):
    printed = cloud(urllib.error.URLError("no route"))
    assert setup_inner._verify_cloud(None) is False
    assert "Cloud reachable" not in "\n".join(printed)


def test_other_http_answer_means_connected(cloud):
    printed = cloud(comfy_client.HTTPError(404, "no such job"))
    assert setup_inner._verify_cloud(None) is True
    assert "Cloud reachable" in "\n".join(printed)


def test_unauthenticated_is_not_verified(cloud):
    cloud(comfy_client.Unauthenticated("no credential"))
    assert setup_inner._verify_cloud(None) is False


def test_do_verify_returns_the_cloud_outcome(monkeypatch):
    monkeypatch.setattr(setup_inner, "pprint", lambda *a, **k: None)
    monkeypatch.setattr(setup_inner, "_verify_cloud", lambda _c: False)
    assert setup_inner._do_verify(None, "cloud") is False
    monkeypatch.setattr(setup_inner, "_verify_cloud", lambda _c: True)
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
