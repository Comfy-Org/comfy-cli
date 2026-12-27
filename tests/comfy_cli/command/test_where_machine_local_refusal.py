"""An explicit remote ``--where`` on a command that acts on this machine is refused, not run here."""

from __future__ import annotations

import json
from typing import Any

import pytest
from typer.testing import CliRunner

from comfy_cli import cmdline
from comfy_cli import where as where_module


@pytest.fixture(autouse=True)
def _clean_where(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.delenv("COMFY_WHERE", raising=False)
    monkeypatch.setenv("COMFY_SECRETS_PATH", str(tmp_path / "secrets.json"))

    def _must_not_run(*args: Any, **kwargs: Any):
        pytest.fail("a refused command reached its local implementation")

    monkeypatch.setattr("comfy_cli.command.custom_nodes.command.execute_cm_cli", _must_not_run)
    where_module.set_global_flag(None)
    # `--workspace` shares a process-wide exclusivity group with `--recent`/`--here`;
    # an earlier test in this process can leave a name in it.
    cmdline.g_exclusivity.reset_for_testing()
    yield
    where_module.set_global_flag(None)
    cmdline.g_exclusivity.reset_for_testing()


def _invoke(argv: list[str], env: dict[str, str] | None = None):
    run_env = {"NO_COLOR": "1", "COMFY_OUTPUT": "json", "AI_AGENT": "1", **(env or {})}
    return CliRunner().invoke(cmdline.app, argv, env=run_env)


REFUSED = [
    (["node", "install", "comfyui-impact-pack"], "node install"),
    (["node", "registry-install", "comfyui-impact-pack"], "node registry-install"),
    (["node", "uninstall", "x"], "node uninstall"),
    (["node", "show", "installed"], "node show"),
    (["node", "save-snapshot"], "node save-snapshot"),
    (["launch"], "launch"),
    (["stop"], "stop"),
    (["update", "comfy"], "update"),
    (["manager", "disable"], "manager"),
    (["extension", "list"], "extension"),
]


@pytest.mark.parametrize("target", ["cloud", "deployment:dep-1"])
@pytest.mark.parametrize(("argv", "command"), REFUSED)
def test_explicit_remote_target_is_refused_before_any_local_action(argv, command, target):
    result = _invoke(["--json", "--where", target, *argv])
    assert result.exit_code == 1, result.stdout
    env = json.loads(result.stdout)
    assert env["ok"] is False
    assert env["where"] is None
    err = env["error"]
    assert err["code"] == "where_unsupported"
    assert err["hint"] == "omit --where, or pass --where local"
    assert err["details"]["command"] == command
    assert err["details"]["requested_target"] == target
    assert err["details"]["source"] == "global_flag"
    assert err["details"]["supported"] == ["local"]


def test_explicit_local_target_is_not_refused(monkeypatch: pytest.MonkeyPatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "comfy_cli.command.custom_nodes.command.execute_cm_cli", lambda args, *a, **k: calls.append(args)
    )
    result = _invoke(["--json", "--where", "local", "node", "save-snapshot"])
    assert calls, result.stdout


@pytest.mark.parametrize("ambient", ["cloud", "deployment:dep-env-1"])
def test_ambient_target_is_still_ignored(monkeypatch: pytest.MonkeyPatch, ambient):
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "comfy_cli.command.custom_nodes.command.execute_cm_cli", lambda args, *a, **k: calls.append(args)
    )
    result = _invoke(["--json", "node", "save-snapshot"], env={"COMFY_WHERE": ambient})
    assert calls, result.stdout


@pytest.mark.parametrize("argv", [["node", "install", "--help"], ["launch", "--help"], ["manager", "--help"]])
def test_help_is_not_refused(argv):
    result = _invoke(["--where", "cloud", *argv])
    assert result.exit_code == 0, result.stdout
    assert "where_unsupported" not in result.stdout


@pytest.mark.parametrize(
    "argv",
    [["manager", "disable", "--help"], ["extension", "list", "--help"], ["node", "bisect", "start", "--help"]],
)
def test_help_on_a_nested_leaf_is_not_refused(argv):
    # A group's parser stops at the nested leaf's name; its --help is still help.
    result = _invoke(["--where", "cloud", *argv])
    assert result.exit_code == 0, result.stdout
    assert "where_unsupported" not in result.stdout


@pytest.mark.parametrize(
    ("argv", "command"), [(["manager", "disable"], "manager"), (["extension", "list"], "extension")]
)
def test_a_nested_leaf_without_help_is_still_refused(argv, command):
    result = _invoke(["--json", "--where", "cloud", *argv])
    assert result.exit_code == 1, result.stdout
    assert json.loads(result.stdout)["error"]["code"] == "where_unsupported"


@pytest.mark.parametrize("leaf", ["registry-list", "validate", "pack", "publish", "init", "scaffold"])
def test_target_independent_node_leaves_are_not_refused(leaf):
    assert leaf not in where_module.MACHINE_LOCAL_NODE_COMMANDS
    result = _invoke(["--where", "cloud", "node", leaf, "--help"])
    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["launch", "--", "--help"], "launch"),
        (["launch", "--background", "--", "--help"], "launch"),
        (["node", "install", "x", "--", "--help"], "node install"),
    ],
)
def test_a_forwarded_help_token_is_not_cli_help(argv, command):
    # After `--` the token is an argument for ComfyUI or a node name, so the
    # explicit remote target is still refused rather than run here.
    result = _invoke(["--json", "--where", "cloud", *argv])
    assert result.exit_code == 1, result.stdout
    err = json.loads(result.stdout)["error"]
    assert err["code"] == "where_unsupported"
    assert err["details"]["command"] == command


def test_help_after_a_positional_is_still_cli_help():
    result = _invoke(["--where", "cloud", "launch", "extra-arg", "--help"])
    assert result.exit_code == 0, result.stdout
    assert "where_unsupported" not in result.stdout


@pytest.mark.parametrize("target", ["cloud", "deployment:dep-1"])
@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["model", "list"], "model list"),
        (["model", "remove", "--model-names", "checkpoints/keep.safetensors", "--confirm"], "model remove"),
        (["outdated"], "outdated"),
    ],
)
def test_models_folder_and_outdated_refuse_an_explicit_remote_target(tmp_path, argv, command, target):
    # `--where cloud model remove` deleted the file in this machine's models folder.
    ws = tmp_path / "ws"
    (ws / "models" / "checkpoints").mkdir(parents=True)
    kept = ws / "models" / "checkpoints" / "keep.safetensors"
    kept.write_bytes(b"")
    (ws / "main.py").write_text("")
    result = _invoke(["--json", "--workspace", str(ws), "--where", target, *argv])
    assert result.exit_code == 1, result.stdout
    err = json.loads(result.stdout)["error"]
    assert err["code"] == "where_unsupported"
    assert err["details"]["command"] == command
    assert kept.exists()


@pytest.mark.parametrize("leaf", ["list-folders", "search", "show", "download", "upload"])
def test_target_routed_model_leaves_are_not_refused_here(leaf):
    assert leaf not in where_module.MACHINE_LOCAL_MODEL_COMMANDS


@pytest.mark.parametrize("target", ["cloud", "deployment:dep-1"])
@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["model", "downloads"], "model downloads"),
        (["model", "download-status", "task-1"], "model download-status"),
        (["model", "download-cancel", "task-1"], "model download-cancel"),
    ],
)
def test_download_record_leaves_refuse_an_explicit_remote_target(tmp_path, argv, command, target):
    # `--where cloud model downloads` answered ok with "0 downloads" while a cloud import ran,
    # and `download-status <cloud task id>` said download_not_found with no way back to it.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "main.py").write_text("")
    result = _invoke(["--json", "--workspace", str(ws), "--where", target, *argv])
    assert result.exit_code == 1, result.stdout
    env = json.loads(result.stdout)
    assert env["ok"] is False and env["where"] is None
    err = env["error"]
    assert err["code"] == "where_unsupported"
    assert err["details"]["command"] == command
    assert err["details"]["supported"] == ["local"]
    assert err["hint"] == where_module.DOWNLOAD_RECORD_HINT
    assert "model download --where cloud" in err["hint"]


@pytest.mark.parametrize("where", [[], ["--where", "local"]])
@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["model", "download-status", "nope"], "model download-status"),
        (["model", "download-cancel", "nope"], "model download-cancel"),
    ],
)
def test_download_record_leaves_still_read_this_machine(tmp_path, where, argv, command):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "main.py").write_text("")
    result = _invoke(["--json", "--workspace", str(ws), *where, *argv])
    assert result.exit_code == 1, result.stdout
    env = json.loads(result.stdout)
    assert env["error"]["code"] == "download_not_found"
    # The envelope names the leaf, not just the `model` group.
    assert env["command"] == command


def test_download_records_list_is_not_refused_without_a_remote_target(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "main.py").write_text("")
    result = _invoke(["--json", "--workspace", str(ws), "--where", "local", "model", "downloads"])
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["data"]["total"] == 0
