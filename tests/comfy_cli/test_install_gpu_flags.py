"""``comfy install`` must reject a GPU flag that its platform cannot honor.

``--m-series`` selects ``GPU_OPTION.MAC_M_SERIES``, which installs the nightly
CPU torch wheels. That is right on Apple Silicon and wrong everywhere else: on
Linux/Windows it silently hands the user a CPU-only nightly build and no GPU
support. The check used to print a warning and fall through, so the bad install
still happened — it now exits like the symmetric ``--nvidia``-on-macOS guard.
"""

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from comfy_cli import constants
from comfy_cli.cmdline import app, g_exclusivity, g_gpu_exclusivity

runner = CliRunner()


@pytest.fixture
def stub_install_env():
    """Neutralize everything ``install`` touches before the platform checks."""
    # The mutual-exclusivity validators are module-level and accumulate across
    # in-process CliRunner invocations; without this the second GPU flag in the
    # file fails as "mutually exclusive" with the first test's.
    g_exclusivity.reset_for_testing()
    g_gpu_exclusivity.reset_for_testing()
    with (
        patch("comfy_cli.cmdline.EnvChecker") as checker,
        patch("comfy_cli.cmdline.workspace_manager.get_workspace_path", return_value=("/tmp/ComfyUI", None)),
        patch("comfy_cli.cmdline.check_comfy_repo", return_value=(False, None)),
        patch("comfy_cli.cmdline.install_inner.execute") as execute,
    ):
        checker.return_value.python_version = MagicMock(major=3, minor=12)
        yield execute


@pytest.mark.parametrize("plat", [constants.OS.LINUX, constants.OS.WINDOWS])
def test_m_series_on_non_macos_exits_without_installing(stub_install_env, plat):
    with patch("comfy_cli.cmdline.utils.get_os", return_value=plat):
        result = runner.invoke(app, ["install", "--m-series", "--skip-manager"])

    assert result.exit_code == 1
    # The whole point: no install runs with the Apple-Silicon GPU option.
    stub_install_env.assert_not_called()
    # The message must name the paths that do work, not just deny the flag.
    assert "--cpu" in result.output


def test_m_series_on_macos_still_installs(stub_install_env):
    with patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.MACOS):
        result = runner.invoke(app, ["install", "--m-series", "--skip-manager"])

    assert result.exit_code == 0
    stub_install_env.assert_called_once()
    assert stub_install_env.call_args.kwargs["gpu"] is constants.GPU_OPTION.MAC_M_SERIES


def test_nvidia_on_macos_exits_without_installing(stub_install_env):
    """The guard --m-series is now symmetric with."""
    with patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.MACOS):
        result = runner.invoke(app, ["install", "--nvidia", "--skip-manager"])

    assert result.exit_code == 1
    stub_install_env.assert_not_called()


def test_python_below_39_exits_without_installing(stub_install_env):
    """The 3.9+ message printed and execution continued: the install ran,
    exited 0, and only failed later at first launch. Exit at the check."""
    with patch("comfy_cli.cmdline.EnvChecker") as checker:
        checker.return_value.python_version = MagicMock(major=3, minor=8)
        with patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.LINUX):
            result = runner.invoke(app, ["install", "--nvidia", "--skip-manager"])

    assert result.exit_code == 1


def test_python_below_39_emits_the_registered_envelope_in_json_mode(stub_install_env):
    """The version gate is a typer.Exit, which the outer envelope handler
    treats as control flow: in --json mode its refusal left stdout empty and
    exited 1, outside the error contract. It now emits the registered
    envelope - and the version is spelled plainly, because
    format_python_version wraps an old one in rich markup that would sit
    inside the message as a literal "[bold red]"."""
    import json

    with patch("comfy_cli.cmdline.EnvChecker") as checker:
        checker.return_value.python_version = MagicMock(major=3, minor=8, micro=1)
        with patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.LINUX):
            result = runner.invoke(app, ["--json", "install", "--nvidia", "--skip-manager"])

    assert result.exit_code == 1
    stub_install_env.assert_not_called()
    envelope = json.loads(result.output.strip())
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "install_python_version_unsupported"
    assert "3.9 or higher" in envelope["error"]["message"]
    assert "3.8.1" in envelope["error"]["message"]
    assert "[bold red]" not in envelope["error"]["message"], "no rich markup in the envelope"
    assert envelope["error"]["hint"], "the registered hint reaches JSON callers"


def test_python_below_39_still_prints_the_refusal_in_pretty_mode(stub_install_env):
    """Pretty mode keeps the message through the renderer's error panel."""
    with patch("comfy_cli.cmdline.EnvChecker") as checker:
        checker.return_value.python_version = MagicMock(major=3, minor=8)
        with patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.LINUX):
            result = runner.invoke(app, ["install", "--nvidia", "--skip-manager"])

    assert result.exit_code == 1
    assert "3.9 or higher" in result.output
    stub_install_env.assert_not_called()


def test_python_4_dot_0_is_not_refused_as_below_39(stub_install_env):
    """`major < 3 or minor < 9` refused every hypothetical 4.x release
    (4 < 3 is false, but 0 < 9 is true) — cosmetic while the branch only
    printed, but now the check is a hard Exit(1), so a future Python 4
    would be refused installation entirely. Compare (major, minor) as a
    tuple instead."""
    with patch("comfy_cli.cmdline.EnvChecker") as checker:
        checker.return_value.python_version = MagicMock(major=4, minor=0)
        with patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.LINUX):
            result = runner.invoke(app, ["install", "--nvidia", "--skip-manager"])

    assert "3.9 or higher" not in result.output
    assert result.exit_code == 0
    stub_install_env.assert_called_once()
