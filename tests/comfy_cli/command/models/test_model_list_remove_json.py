"""`comfy --json model list` / `model remove` put exactly one `envelope/1` on stdout.

Before this, `model list` printed its Rich table to stdout under `--json` and
`model remove` printed plain text, exited 0 when it deleted nothing, and crashed
as `internal_error` when no `--model-names` was given (the selection prompt hit
EOF). An exit-0 call with no envelope reads as success to a caller that
synthesizes one from the exit code.
"""

from __future__ import annotations

import io
import json
import pathlib
from typing import Any
from unittest.mock import patch

import pytest
import typer.testing

from comfy_cli.command.models.models import app
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

runner = typer.testing.CliRunner()
_MACHINE = io.StringIO()


@pytest.fixture(autouse=True)
def json_renderer():
    global _MACHINE
    reset_renderer_for_testing()
    _MACHINE = io.StringIO()
    r = Renderer()
    r.mode = OutputMode.JSON
    r.machine_stream = _MACHINE
    r.pretty_stream = io.StringIO()
    set_renderer(r)
    yield r
    reset_renderer_for_testing()


def _envelope() -> dict[str, Any]:
    lines = [line for line in _MACHINE.getvalue().splitlines() if line.strip()]
    objects = []
    for line in lines:
        try:
            objects.append(json.loads(line))
        except json.JSONDecodeError:
            pytest.fail(f"non-JSON line on stdout in --json mode: {line!r}")
    assert len(objects) == 1, f"expected exactly one envelope, got {len(objects)}: {_MACHINE.getvalue()}"
    assert objects[0]["schema"] == "envelope/1"
    return objects[0]


def _tree(tmp_path: pathlib.Path) -> pathlib.Path:
    model_dir = tmp_path / "models"
    (model_dir / "checkpoints").mkdir(parents=True)
    (model_dir / "checkpoints" / "sd15.safetensors").write_bytes(b"x" * 200)
    (model_dir / "root.safetensors").write_bytes(b"x" * 100)
    return model_dir


def _invoke(tmp_path, args):
    with patch("comfy_cli.command.models.models.get_workspace", return_value=tmp_path):
        return runner.invoke(app, [*args, "--relative-path", "models"])


def _assert_refused(result, code: str) -> dict[str, Any]:
    assert result.exit_code == 1, result.output
    env = _envelope()
    assert env["ok"] is False
    assert env["error"]["code"] == code
    assert env["error"]["hint"]
    assert env["command"] == "model remove"
    return env


def test_list_emits_rows_not_a_table(tmp_path):
    _tree(tmp_path)
    result = _invoke(tmp_path, ["list"])
    assert result.exit_code == 0
    env = _envelope()
    assert env["ok"] is True
    assert env["command"] == "model list"
    assert env["data"]["models"] == [
        {"name": "sd15.safetensors", "path": "checkpoints/sd15.safetensors", "type": "checkpoints", "size_bytes": 200},
        {"name": "root.safetensors", "path": "root.safetensors", "type": "", "size_bytes": 100},
    ]


def test_list_empty_is_an_empty_list(tmp_path):
    result = _invoke(tmp_path, ["list"])
    assert result.exit_code == 0
    assert _envelope()["data"]["models"] == []


def test_remove_deletes_and_reports(tmp_path):
    model_dir = _tree(tmp_path)
    target = model_dir / "checkpoints" / "sd15.safetensors"
    result = _invoke(
        tmp_path, ["remove", "--model-names", "checkpoints/sd15.safetensors", "--model-names", "nope.bin", "--confirm"]
    )
    assert result.exit_code == 0, result.output
    env = _envelope()
    assert env["ok"] is True
    assert env["changed"] is True
    assert env["data"]["deleted"] == [str(target.resolve())]
    assert env["data"]["not_found"] == ["nope.bin"]
    assert not target.exists()


def test_remove_nothing_found_exits_1(tmp_path):
    model_dir = _tree(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("s")
    result = _invoke(tmp_path, ["remove", "--model-names", "nope.bin", "--model-names", "../secret.txt", "--confirm"])
    env = _assert_refused(result, "model_remove_not_found")
    assert env["error"]["details"]["not_found"] == ["nope.bin"]
    assert env["error"]["details"]["invalid"] == ["../secret.txt"]
    assert secret.exists()
    assert (model_dir / "root.safetensors").exists()


def test_remove_without_confirm_refuses_and_keeps_files(tmp_path):
    model_dir = _tree(tmp_path)
    result = _invoke(tmp_path, ["remove", "--model-names", "root.safetensors"])
    env = _assert_refused(result, "model_remove_needs_confirm")
    assert env["error"]["details"]["would_delete"] == [str((model_dir / "root.safetensors").resolve())]
    assert (model_dir / "root.safetensors").exists()


def test_remove_without_names_refuses_instead_of_prompting(tmp_path):
    model_dir = _tree(tmp_path)
    with patch("comfy_cli.command.models.models.ui") as mock_ui:
        result = _invoke(tmp_path, ["remove", "--confirm"])
    _assert_refused(result, "model_remove_needs_names")
    mock_ui.prompt_multi_select.assert_not_called()
    assert (model_dir / "root.safetensors").exists()


@pytest.mark.parametrize(
    ("args", "schema"),
    [
        (["list"], "model_list.json"),
        (["remove", "--model-names", "root.safetensors", "--confirm"], "model_remove.json"),
    ],
)
def test_payload_matches_registered_schema(tmp_path, args, schema):
    import jsonschema

    _tree(tmp_path)
    result = _invoke(tmp_path, args)
    assert result.exit_code == 0, result.output
    schemas = pathlib.Path(__file__).parents[4] / "comfy_cli" / "schemas"
    jsonschema.validate(_envelope()["data"], json.loads((schemas / schema).read_text()))
