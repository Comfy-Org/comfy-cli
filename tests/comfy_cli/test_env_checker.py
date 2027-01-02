import os
import ssl
import sys
import urllib.error
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from comfy_cli.env_checker import EnvChecker, check_comfy_server_running, format_python_version

_EnvCheckerCls = EnvChecker.__closure__[0].cell_contents


class TestFormatPythonVersion:
    def test_modern_python(self):
        v = SimpleNamespace(major=3, minor=12, micro=1)
        assert format_python_version(v) == "3.12.1"

    def test_python_39_is_modern(self):
        v = SimpleNamespace(major=3, minor=9, micro=0)
        assert format_python_version(v) == "3.9.0"

    def test_python_38_is_old(self):
        v = SimpleNamespace(major=3, minor=8, micro=5)
        result = format_python_version(v)
        assert "bold red" in result
        assert "3.8.5" in result

    def test_python_37_is_old(self):
        v = SimpleNamespace(major=3, minor=7, micro=0)
        result = format_python_version(v)
        assert "bold red" in result


_PROBE = "comfy_cli.http.local_probe_status"


class TestCheckComfyServerRunning:
    @patch(_PROBE, return_value=200)
    def test_server_running(self, mock_probe):
        assert check_comfy_server_running() is True

    @patch(_PROBE, side_effect=urllib.error.URLError(ConnectionRefusedError()))
    def test_server_not_running(self, mock_probe):
        assert check_comfy_server_running() is False

    @patch(_PROBE, side_effect=urllib.error.URLError(ssl.SSLCertVerificationError("certificate verify failed")))
    def test_tls_failure_reads_as_not_running_without_raising(self, mock_probe):
        assert check_comfy_server_running() is False

    @patch(_PROBE, side_effect=UnicodeEncodeError("ascii", "caf\u00e9", 3, 4, "ordinal not in range"))
    def test_unencodable_url_reads_as_not_running_without_raising(self, mock_probe):
        assert check_comfy_server_running() is False

    @patch(_PROBE, return_value=500)
    def test_non_200_status(self, mock_probe):
        assert check_comfy_server_running() is False

    @patch(_PROBE, return_value=200)
    def test_custom_port_and_host(self, mock_probe):
        check_comfy_server_running(port=9999, host="0.0.0.0")
        mock_probe.assert_called_once()
        assert mock_probe.call_args.args == ("http://0.0.0.0:9999/api/history",)
        # Pin the default timeout — a silent change to this value would
        # alter user-visible "is the server up?" behaviour on slow hosts.
        assert mock_probe.call_args.kwargs["timeout"] == 5.0

    @patch(_PROBE, return_value=200)
    def test_plain_probe_ignores_local_url_scheme_and_prefix(self, mock_probe, monkeypatch):
        # `comfy launch` asks whether a ComfyUI on this machine holds the port;
        # https or a proxy prefix sent to a plain server would fail and call
        # the port free.
        monkeypatch.setenv("COMFY_LOCAL_URL", "https://localhost/comfyui")
        check_comfy_server_running(8188, plain=True)
        assert mock_probe.call_args.args == ("http://localhost:8188/api/history",)
        check_comfy_server_running(8188, host="::1", plain=True)
        assert mock_probe.call_args.args == ("http://[::1]:8188/api/history",)
        # Without `plain`, the env address keeps its scheme and prefix.
        check_comfy_server_running(443, host="localhost")
        assert mock_probe.call_args.args == ("https://localhost:443/comfyui/api/history",)

    @patch(_PROBE, return_value=200)
    def test_plain_probe_does_not_send_proxy_headers(self, mock_probe, monkeypatch):
        # A plain probe asks about a port on this machine, not the proxy the
        # headers are for; the non-plain probe still sends them.
        monkeypatch.setenv("COMFY_LOCAL_URL", "https://localhost/comfyui")
        monkeypatch.setenv("COMFY_LOCAL_HEADERS", '{"X-Api-Key": "secret"}')
        check_comfy_server_running(8188, plain=True)
        assert mock_probe.call_args.kwargs["headers"] == {}
        check_comfy_server_running(443, host="localhost")
        assert mock_probe.call_args.kwargs["headers"] == {"X-Api-Key": "secret"}

    @patch(_PROBE, return_value=200)
    def test_caller_can_override_timeout(self, mock_probe):
        check_comfy_server_running(port=8188, host="127.0.0.1", timeout=42)
        assert mock_probe.call_args.kwargs["timeout"] == 42

    @patch(_PROBE, return_value=200)
    def test_bare_ipv6_host_is_bracketed_in_probe_url(self, mock_probe):
        # A bare IPv6 literal must be bracketed or the probe URL is malformed
        # (``http://::1:8189/history``) and the server always reads as "down".
        check_comfy_server_running(port=8189, host="::1")
        assert mock_probe.call_args.args == ("http://[::1]:8189/api/history",)

    @patch(_PROBE, return_value=200)
    def test_already_bracketed_ipv6_host_is_not_double_bracketed(self, mock_probe):
        # Callers that pre-bracket (e.g. host_port.resolve_host_port) must not
        # yield ``http://[[::1]]:8189``.
        check_comfy_server_running(port=8189, host="[::1]")
        assert mock_probe.call_args.args == ("http://[::1]:8189/api/history",)


class TestEnvChecker:
    @pytest.fixture
    def checker(self):
        inst = _EnvCheckerCls.__new__(_EnvCheckerCls)
        inst.python_version = sys.version_info
        inst.virtualenv_path = None
        inst.conda_env = None
        return inst

    def test_check_detects_virtualenv(self, checker):
        with patch.dict(os.environ, {"VIRTUAL_ENV": "/path/to/venv"}):
            checker.check()
        assert checker.virtualenv_path == "/path/to/venv"

    def test_check_detects_conda(self, checker):
        with patch.dict(os.environ, {"CONDA_DEFAULT_ENV": "myenv"}):
            checker.check()
        assert checker.conda_env == "myenv"

    def test_check_no_isolated_env(self, checker):
        env = os.environ.copy()
        env.pop("VIRTUAL_ENV", None)
        env.pop("CONDA_DEFAULT_ENV", None)
        with patch.dict(os.environ, env, clear=True):
            checker.check()
        assert checker.virtualenv_path is None
        assert checker.conda_env is None

    def test_get_isolated_env_prefers_venv(self, checker):
        checker.virtualenv_path = "/venv"
        checker.conda_env = "conda"
        assert checker.get_isolated_env() == "/venv"

    def test_get_isolated_env_falls_back_to_conda(self, checker):
        checker.conda_env = "conda"
        assert checker.get_isolated_env() == "conda"

    @patch("comfy_cli.env_checker.check_comfy_server_running", return_value=True)
    @patch("comfy_cli.env_checker.ConfigManager")
    def test_fill_print_table_server_running(self, mock_cm, mock_server, checker):
        mock_cm.return_value.get_env_data.return_value = []
        data = dict(checker.fill_print_table())
        assert "Yes" in data["Comfy Server Running"]

    @patch("comfy_cli.env_checker.check_comfy_server_running", return_value=False)
    @patch("comfy_cli.env_checker.ConfigManager")
    def test_fill_print_table_server_not_running(self, mock_cm, mock_server, checker):
        mock_cm.return_value.get_env_data.return_value = []
        data = dict(checker.fill_print_table())
        assert "No" in data["Comfy Server Running"]
