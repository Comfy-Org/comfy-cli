"""Wiring tests for past bug fixes whose original tests only covered a helper.

Each test drives the call site that produced the user-visible bug, so
reverting that line fails here even though the helper tests stay green.
See https://github.com/Comfy-Org/comfy-cli/issues/750.
"""

import inspect
import subprocess
from unittest.mock import MagicMock, Mock, patch

import git
import pytest
import typer.testing

from comfy_cli import cmdline, constants, file_utils, ui
from comfy_cli.command import install, launch
from comfy_cli.command.custom_nodes import bisect_custom_nodes
from comfy_cli.command.models.models import app as models_app
from comfy_cli.cuda_detect import DEFAULT_CUDA_TAG
from comfy_cli.uv import DependencyCompiler
from comfy_cli.workspace_manager import check_comfy_repo

runner = typer.testing.CliRunner()


def test_civitai_token_is_sent_on_lookup_and_download(tmp_path):
    """#322: the configured CivitAI token reaches both HTTP calls as a Bearer header."""
    cfg = Mock()
    cfg.get_or_override.side_effect = lambda env_key, key, override: (
        "tok-123" if key == constants.CIVITAI_API_TOKEN_KEY else None
    )
    cfg.get.return_value = None

    with (
        patch("comfy_cli.command.models.models.get_workspace", return_value=tmp_path),
        patch("comfy_cli.command.models.models.config_manager", cfg),
        patch(
            "comfy_cli.command.models.models.request_civitai_model_version_api",
            return_value=("model.safetensors", "https://civitai.com/api/download/models/42", "LORA", "SDXL"),
        ) as lookup,
        patch("comfy_cli.command.models.models.download_file") as download,
        patch("comfy_cli.tracking.track_event"),
    ):
        result = runner.invoke(
            models_app,
            [
                "download",
                "--url",
                "https://civitai.com/api/download/models/42",
                "--relative-path",
                "models/loras",
                "--filename",
                "model.safetensors",
            ],
        )

    assert result.exit_code == 0, result.output
    lookup_headers = lookup.call_args[0][1]
    assert lookup_headers["Authorization"] == "Bearer tok-123"
    download.assert_called_once()
    assert download.call_args[0][2]["Authorization"] == "Bearer tok-123"


def test_launch_applies_default_launch_extras(tmp_path):
    """#311: `comfy launch` with no extras uses the configured default_launch_extras."""
    (tmp_path / "main.py").touch()
    config_manager = MagicMock()
    config_manager.config = {"DEFAULT": {constants.CONFIG_KEY_DEFAULT_LAUNCH_EXTRAS: "--cpu --port 9001"}}

    with (
        patch.object(launch.workspace_manager, "workspace_path", str(tmp_path)),
        patch.object(launch.workspace_manager, "workspace_type", launch.WorkspaceType.DEFAULT),
        patch.object(launch.workspace_manager, "config_manager", config_manager),
        patch.object(launch.workspace_manager, "set_recent_workspace"),
        patch.object(cmdline.workspace_manager, "setup_workspace_manager"),
        patch("comfy_cli.command.launch.resolve_workspace_python", return_value="/resolved/python"),
        patch("comfy_cli.command.launch._get_manager_flags", return_value=[]),
        patch("comfy_cli.command.launch.os.chdir"),
        patch("comfy_cli.command.launch.launch_comfyui") as launch_comfyui,
        patch("comfy_cli.tracking.track_event"),
    ):
        result = runner.invoke(cmdline.app, ["launch"])

    assert result.exit_code == 0, result.output
    assert launch_comfyui.call_args[0][0] == ["--cpu", "--port", "9001"]


def test_update_survives_cm_cli_failing(tmp_path, capsys):
    """#403: during `comfy update`, a cm-cli that exits non-zero only warns; the update completes."""
    with (
        patch("comfy_cli.cmdline.resolve_workspace_python", return_value="/resolved/python"),
        patch.object(cmdline.workspace_manager, "workspace_path", str(tmp_path)),
        patch("comfy_cli.cmdline.os.chdir"),
        patch("comfy_cli.cmdline.ensure_pip"),
        patch("comfy_cli.cmdline.subprocess.run"),
        patch(
            "comfy_cli.cmdline.custom_nodes.command.update_node_id_cache",
            side_effect=subprocess.CalledProcessError(1, ["cm-cli"]),
        ) as cache,
        patch("comfy_cli.tracking.track_event"),
    ):
        cmdline.update(target="comfy")

    cache.assert_called_once()
    assert "Failed to update node id cache" in capsys.readouterr().out


def test_install_survives_cm_cli_failing(tmp_path, capsys):
    """#403: the same guard in `comfy install`: a cm-cli that exits non-zero only warns."""
    repo = str(tmp_path / "ComfyUI")
    with (
        patch.object(install.workspace_manager, "skip_prompting", True),
        patch.object(install.workspace_manager, "setup_workspace_manager"),
        patch("comfy_cli.command.install.clone_comfyui"),
        patch("comfy_cli.command.install._is_comfy_repo_root", return_value=True),
        patch("comfy_cli.command.install.ensure_workspace_python", return_value="/resolved/python"),
        patch("comfy_cli.command.install.ensure_pip"),
        patch("comfy_cli.command.install.pip_install_comfyui_dependencies"),
        patch("comfy_cli.command.install.WorkspaceManager"),
        patch("comfy_cli.command.install._install_manager_with_fallback"),
        patch(
            "comfy_cli.command.install.update_node_id_cache",
            side_effect=subprocess.CalledProcessError(1, ["cm-cli"]),
        ) as cache,
        patch("comfy_cli.command.install.os.chdir"),
    ):
        install.execute(
            url="https://example.invalid/ComfyUI", comfy_path=repo, restore=False, skip_manager=False, version="nightly"
        )

    cache.assert_called_once()
    assert "Failed to update node id cache" in capsys.readouterr().out


def test_root_help_renders():
    """#264: the root `comfy --help` (not a subcommand's) renders and exits 0."""
    result = runner.invoke(cmdline.app, ["--help"])

    assert result.exit_code == 0, result.output
    assert "Usage" in result.output


@pytest.fixture
def stub_install():
    """Run `comfy install` up to install.execute, on Linux, without touching the machine."""
    cmdline.g_exclusivity.reset_for_testing()
    cmdline.g_gpu_exclusivity.reset_for_testing()
    with (
        patch("comfy_cli.cmdline.EnvChecker") as checker,
        patch("comfy_cli.cmdline.workspace_manager.get_workspace_path", return_value=("/tmp/ComfyUI", None)),
        patch("comfy_cli.cmdline.check_comfy_repo", return_value=(False, None)),
        patch("comfy_cli.cmdline.utils.get_os", return_value=constants.OS.LINUX),
        patch("comfy_cli.cmdline.install_inner.execute") as execute,
        patch("comfy_cli.tracking.track_event"),
    ):
        checker.return_value.python_version = MagicMock(major=3, minor=12)
        yield execute


def test_install_nvidia_uses_the_detected_cuda_wheel(stub_install):
    """#397: `comfy install --nvidia` passes the tag resolved from the driver, not the cu126 fallback."""
    with patch("comfy_cli.cmdline.detect_cuda_driver_version", return_value=(13, 0)):
        result = runner.invoke(cmdline.app, ["install", "--nvidia", "--skip-manager"])

    assert result.exit_code == 0, result.output
    assert stub_install.call_args.kwargs["cuda_tag"] == "cu130"
    assert stub_install.call_args.kwargs["cuda_tag"] != DEFAULT_CUDA_TAG


def _newest_rocm() -> constants.ROCmVersion:
    return max(constants.ROCmVersion, key=lambda v: tuple(int(p) for p in v.value.split(".")))


def test_install_amd_defaults_to_the_newest_rocm(stub_install):
    """#472: with no --rocm-version, `comfy install --amd` asks for the newest ROCm comfy-cli knows.

    Adding a newer ROCmVersion without moving the defaults fails here on purpose:
    a stale default is the bug #472 reported.
    """
    result = runner.invoke(cmdline.app, ["install", "--amd", "--skip-manager"])

    assert result.exit_code == 0, result.output
    assert stub_install.call_args.kwargs["rocm_version"] is _newest_rocm()


def test_install_layer_rocm_defaults_are_the_newest():
    """#472: the defaults one layer down (install.execute and the pip step) match the CLI's."""
    newest = _newest_rocm()
    assert inspect.signature(install.execute).parameters["rocm_version"].default is newest
    assert inspect.signature(install.pip_install_comfyui_dependencies).parameters["rocm_version"].default is newest

    with (
        patch("comfy_cli.command.install.os.chdir"),
        patch("comfy_cli.command.install._pip_install_torch", return_value=Mock(returncode=0)) as torch_install,
    ):
        install.pip_install_comfyui_dependencies(
            "/tmp/ComfyUI",
            constants.GPU_OPTION.AMD,
            constants.OS.LINUX,
            None,
            skip_torch_or_directml=False,
            skip_requirement=True,
            python="/resolved/python",
        )

    assert torch_install.call_args[0][1] == ["--index-url", f"https://download.pytorch.org/whl/rocm{newest.value}"]


def test_fast_deps_rocm_fallback_is_the_newest():
    """#472: the uv path (`--fast-deps`, `comfy dependency`) falls back to the same newest ROCm."""
    newest = _newest_rocm()
    assert DependencyCompiler.rocmTorchBackend == f"rocm{newest.value}"
    assert DependencyCompiler.rocmPytorchUrl == f"https://download.pytorch.org/whl/rocm{newest.value}"


def test_bisect_start_keeps_only_node_entries(tmp_path):
    """#271: `comfy node bisect start` records node names, not cm-cli progress lines, and skips pinned nodes."""
    cm_output = (
        "FETCH ComfyRegistry Data: 5/85\n"
        "[ComfyUI-Manager] network mode: public\n"
        "ComfyUI-KJNodes@nightly\n"
        "ComfyUI-GGUF@1.2.0\n"
        "pinned-node@1.0.0\n"
    )
    state_file = tmp_path / "bisect_state.json"

    with (
        patch.object(bisect_custom_nodes, "default_state_file", state_file),
        patch.object(bisect_custom_nodes, "execute_cm_cli", return_value=cm_output),
        patch.object(bisect_custom_nodes, "bad"),
    ):
        bisect_custom_nodes.start(pinned_nodes="pinned-node@1.0.0", extra=None)

    state = bisect_custom_nodes.BisectState.load(state_file)
    assert state.all == ["ComfyUI-KJNodes@nightly", "ComfyUI-GGUF@1.2.0"]


def test_check_comfy_repo_returns_the_git_root_from_a_subdirectory(tmp_path):
    """#205: a ComfyUI git checkout is recognised by its remote and resolves to the repo root.

    No marker files exist, so only the git-success branch can return the root.
    """
    repo = git.Repo.init(tmp_path)
    repo.create_remote("origin", "https://github.com/Comfy-Org/ComfyUI.git")
    sub = tmp_path / "custom_nodes"
    sub.mkdir()

    assert check_comfy_repo(str(sub)) == (True, str(tmp_path))


def test_download_progress_bar_is_transient():
    """#430: the download progress bar clears itself instead of leaving glitched lines behind."""
    with patch.object(ui, "Progress", MagicMock()) as progress:
        assert list(ui.show_progress([b"ab", b"c"], total=3)) == [b"ab", b"c"]

    assert progress.call_args.kwargs["transient"] is True


def test_aria2_progress_bar_is_transient():
    """#430: the aria2 poll loop's progress bar is transient too."""
    download = Mock(total_length=3, completed_length=3, is_complete=True)

    with patch("rich.progress.Progress", MagicMock()) as progress:
        file_utils._poll_aria2_download(download)

    assert progress.call_args.kwargs["transient"] is True
