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
from comfy_cli.local_hints import _missing_install_path as _REAL_MISSING_INSTALL_PATH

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


def _real_probe(monkeypatch):
    # conftest stubs the probe to "installed"; these tests exercise the real one
    monkeypatch.setattr("comfy_cli.local_hints._missing_install_path", _REAL_MISSING_INSTALL_PATH)


def _workspace(monkeypatch, path):
    from comfy_cli.workspace_manager import WorkspaceManager

    _real_probe(monkeypatch)
    monkeypatch.setattr(WorkspaceManager(), "workspace_path", path)


def test_loopback_with_no_install_says_install(monkeypatch, tmp_path):
    _workspace(monkeypatch, str(tmp_path))
    hint = local_not_running_hint("127.0.0.1:8188", launch="run: comfy launch")
    assert "comfy install" in hint and str(tmp_path) in hint and hint.endswith("run: comfy launch")


def test_loopback_with_install_says_launch(monkeypatch, tmp_path):
    (tmp_path / "main.py").write_text("")
    _workspace(monkeypatch, str(tmp_path))
    assert local_not_running_hint("127.0.0.1:8188", launch="run: comfy launch") == "run: comfy launch"


def test_remote_never_says_install(monkeypatch, tmp_path):
    _workspace(monkeypatch, str(tmp_path))
    hint = local_not_running_hint("10.0.0.5:8188")
    assert "comfy install" not in hint and "10.0.0.5" in hint


def test_workspace_resolution_failure_falls_back_to_launch(monkeypatch):
    from comfy_cli.workspace_manager import WorkspaceManager

    def boom(self):
        raise RuntimeError("no workspace")

    _real_probe(monkeypatch)
    monkeypatch.setattr(type(WorkspaceManager()), "_resolve", boom)
    assert local_not_running_hint("localhost:8188") == LAUNCH_HINT
