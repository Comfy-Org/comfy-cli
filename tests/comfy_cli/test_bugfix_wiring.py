"""Wiring tests for past bug fixes whose original tests only covered a helper.

Each test drives the call site that produced the user-visible bug, so
reverting that line fails here even though the helper tests stay green.
See https://github.com/Comfy-Org/comfy-cli/issues/750.
"""

import subprocess
from unittest.mock import MagicMock, Mock, patch

import typer.testing

from comfy_cli import cmdline, constants
from comfy_cli.command import launch
from comfy_cli.command.models.models import app as models_app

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


def test_root_help_renders():
    """#264: the root `comfy --help` (not a subcommand's) renders and exits 0."""
    result = runner.invoke(cmdline.app, ["--help"])

    assert result.exit_code == 0, result.output
    assert "Usage" in result.output
