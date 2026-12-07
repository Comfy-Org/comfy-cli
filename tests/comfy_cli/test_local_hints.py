import json
import urllib.error

import pytest

from comfy_cli.http import ResponseTooLarge
from comfy_cli.local_hints import (
    LAUNCH_HINT,
    local_http_error_hint,
    local_not_running_hint,
    local_unreachable_hint,
)
from comfy_cli.local_hints import _install_hint as _REAL_INSTALL_HINT

REFUSED = urllib.error.URLError(ConnectionRefusedError(111, "refused"))


@pytest.mark.parametrize("addr", ["127.0.0.1:8188", "localhost:8188", "http://127.0.0.1:8188", "http://[::1]:8188"])
def test_loopback_not_running_says_launch(addr):
    assert local_not_running_hint(addr) == LAUNCH_HINT
    assert local_not_running_hint(addr, launch="run: comfy launch") == "run: comfy launch"


@pytest.mark.parametrize("addr", ["192.168.1.20:8188", "http://gpu-box.lan:8188"])
def test_remote_not_running_names_address_not_launch(addr):
    hint = local_not_running_hint(addr)
    assert "comfy launch" not in hint
    assert addr in hint
    assert "COMFY_LOCAL_URL" in hint


def test_refused_loopback_launches():
    assert local_unreachable_hint(REFUSED, "http://127.0.0.1:8188") == LAUNCH_HINT


def test_refused_remote_names_address():
    hint = local_unreachable_hint(REFUSED, "http://10.0.0.5:8188")
    assert "comfy launch" not in hint and "10.0.0.5" in hint


def test_bare_connection_refused_counts_as_refused():
    assert local_unreachable_hint(ConnectionRefusedError(), "http://localhost:8188") == LAUNCH_HINT


@pytest.mark.parametrize("err", [urllib.error.URLError(TimeoutError("timed out")), TimeoutError("timed out")])
def test_hung_server_is_did_not_respond_even_on_loopback(err):
    hint = local_unreachable_hint(err, "http://127.0.0.1:8188")
    assert "comfy launch" not in hint and "did not respond" in hint


@pytest.mark.parametrize("err", [json.JSONDecodeError("x", "<html>", 0), ResponseTooLarge("too big")])
def test_non_comfy_answer(err):
    hint = local_unreachable_hint(err, "http://127.0.0.1:8188")
    assert "comfy launch" not in hint and "not as ComfyUI" in hint


def test_http_error_never_says_launch():
    hint = local_http_error_hint("http://127.0.0.1:8188")
    assert "comfy launch" not in hint and "running" in hint


@pytest.mark.parametrize("addr", ["0.0.0.0:8188", "http://0.0.0.0:8188", "http://[::]:8188"])
def test_wildcard_target_is_this_machine(addr):
    assert local_not_running_hint(addr) == LAUNCH_HINT


def test_http_error_means_running_not_unresponsive():
    err = urllib.error.HTTPError("http://10.0.0.5:8188/models/checkpoints", 500, "boom", None, None)
    assert local_unreachable_hint(err, "http://10.0.0.5:8188") == local_http_error_hint("http://10.0.0.5:8188")


def test_dns_failure_says_resolve_not_running():
    import socket

    err = urllib.error.URLError(socket.gaierror(-2, "Name or service not known"))
    hint = local_unreachable_hint(err, "http://gpu-bxo.lan:8188")
    assert "resolved" in hint and "did not respond" not in hint and "comfy launch" not in hint


def test_unparseable_address_does_not_raise():
    # an unmatched bracket makes urlsplit raise ValueError; the hint must still render
    hint = local_not_running_hint("http://[::1:8188")
    assert "comfy launch" not in hint


@pytest.fixture
def install_probe(_isolate_config_path, monkeypatch):
    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.workspace_manager import WorkspaceManager

    manager = WorkspaceManager()
    monkeypatch.setattr(manager, "config_manager", ConfigManager())
    monkeypatch.setattr("comfy_cli.local_hints._install_hint", _REAL_INSTALL_HINT)
    monkeypatch.setattr(manager, "_resolved", None)
    monkeypatch.setattr(manager, "_flags_set", True)
    monkeypatch.setattr(manager, "specified_workspace", None)
    monkeypatch.setattr(manager, "use_here", None)
    monkeypatch.setattr(manager, "use_recent", None)
    return manager


def test_loopback_with_explicit_missing_workspace_says_install(install_probe, tmp_path):
    path = tmp_path / "custom workspace"
    install_probe.specified_workspace = str(path)
    hint = local_not_running_hint("127.0.0.1:8188", launch="run: comfy launch")
    assert "comfy --workspace <path> install" in hint
    assert str(path) in hint
    assert "keep `--workspace` for local commands" in hint
    assert hint.endswith("run: comfy launch")


def test_loopback_with_here_preserves_selector(install_probe, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    install_probe.use_here = True
    hint = local_not_running_hint("127.0.0.1:8188")
    assert "comfy --here install" in hint and str(tmp_path / "ComfyUI") in hint


def test_loopback_with_untracked_install_uses_conditional_advice(install_probe, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("comfy_cli.utils.get_not_user_set_default_workspace", lambda: str(tmp_path / "ComfyUI"))
    hint = local_not_running_hint("127.0.0.1:8188")
    assert hint == f"{LAUNCH_HINT}; if you have not installed ComfyUI yet, run `comfy install` first"


def test_loopback_with_implicit_empty_workspace_says_install(install_probe, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "ComfyUI"
    workspace.mkdir()
    monkeypatch.setattr("comfy_cli.utils.get_not_user_set_default_workspace", lambda: str(workspace))
    hint = local_not_running_hint("127.0.0.1:8188", launch="run: comfy launch")
    assert f"no ComfyUI installation at {workspace}" in hint
    assert "choose a path that does not exist" in hint
    assert "`comfy --workspace <new-path> install`" in hint
    assert hint.endswith("then run: comfy launch")


def test_loopback_with_partial_workspace_preserves_directory(install_probe, tmp_path):
    (tmp_path / "main.py").touch()
    install_probe.specified_workspace = str(tmp_path)
    hint = local_not_running_hint("127.0.0.1:8188")
    assert "not a complete ComfyUI installation" in hint
    assert "comfy install" not in hint


def test_loopback_with_install_says_launch(install_probe, tmp_path):
    for name in ("main.py", "nodes.py", "comfy", "comfy_extras"):
        (tmp_path / name).touch()
    install_probe.specified_workspace = str(tmp_path)
    assert local_not_running_hint("127.0.0.1:8188") == LAUNCH_HINT


def test_remote_never_probes_workspace(install_probe, monkeypatch):
    def fail_if_called():
        pytest.fail("a remote address must not trigger a local workspace lookup")

    monkeypatch.setattr(install_probe, "workspace_for_hint", fail_if_called)
    hint = local_not_running_hint("10.0.0.5:8188")
    assert "comfy install" not in hint and "10.0.0.5" in hint


@pytest.mark.parametrize("requested_recent", [True, None])
def test_hint_does_not_warn_or_clear_recent_workspace(install_probe, monkeypatch, tmp_path, capsys, requested_recent):
    from comfy_cli import constants

    monkeypatch.chdir(tmp_path)
    stale = str(tmp_path / "stale") if requested_recent is None else ""
    monkeypatch.setattr(
        install_probe.config_manager, "get", lambda key: stale if key == constants.CONFIG_KEY_RECENT_WORKSPACE else None
    )

    def fail_if_called(*args):
        pytest.fail("generating a hint must not write config")

    monkeypatch.setattr(install_probe.config_manager, "set", fail_if_called)
    install_probe.use_recent = requested_recent
    assert LAUNCH_HINT in local_not_running_hint("localhost:8188")
    assert capsys.readouterr().out == ""
    assert install_probe._resolved is None


def test_workspace_resolution_failure_falls_back_to_launch(install_probe, monkeypatch):
    def boom():
        raise RuntimeError("no workspace")

    monkeypatch.setattr(install_probe, "workspace_for_hint", boom)
    assert local_not_running_hint("localhost:8188") == LAUNCH_HINT
