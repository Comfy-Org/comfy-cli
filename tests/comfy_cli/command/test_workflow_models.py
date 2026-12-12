"""`comfy workflow models <workflow>`: which model files the local ComfyUI lacks, and where each goes.

The local server's node list is mocked; the comparing rules are covered in
tests/comfy_cli/test_workflow_coverage.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli.caller import Caller
from comfy_cli.command import workflow as workflow_cmd
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

_SCHEMA = json.loads(
    (Path(__file__).resolve().parents[3] / "comfy_cli" / "schemas" / "workflow_models.json").read_text()
)

# A fresh install: the checkpoint folder holds one file, the VAE folder is empty.
OBJECT_INFO = {
    "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd15.safetensors"], {}]}}},
    "VAELoader": {"input": {"required": {"vae_name": [[], {}]}}},
    "UNETLoader": {"input": {"required": {"unet_name": ["COMBO", {"options": ["flux/flux1-dev.safetensors"]}]}}},
    "KSampler": {"input": {"required": {"seed": ["INT", {}]}}},
}
VAE_URL = "https://huggingface.co/org/repo/resolve/main/ae.safetensors"


@pytest.fixture(autouse=True)
def reset_singleton():
    reset_renderer_for_testing()
    yield
    reset_renderer_for_testing()


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict[str, Any]] = []

    def fake_load(**kw):
        calls.append(kw)
        return OBJECT_INFO

    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", fake_load)
    return calls


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    r = Renderer.resolve(
        is_stdout_tty=False, env={}, caller=Caller(kind="user", agentic=False, source_env=None), json_flag=True
    )
    r.mode = OutputMode.JSON
    set_renderer(r)
    result = CliRunner().invoke(workflow_cmd.app, ["models", *args], standalone_mode=False)
    captured = capsys.readouterr().out or result.stdout or ""
    assert captured.strip(), f"no envelope on stdout (rc={result.exit_code}, exc={result.exception})"
    return json.loads(captured.strip().splitlines()[-1])


def _ok(env: dict[str, Any]) -> dict[str, Any]:
    assert env["ok"] is True, env
    assert env["command"] == "workflow models"
    assert env["where"] == "local"
    jsonschema.validate(env["data"], _SCHEMA)
    return env["data"]


def _write(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(data))
    return path


def _ui(*nodes, models: list[dict] | None = None):
    wf: dict[str, Any] = {
        "nodes": [{"id": i, "type": t, "mode": 0, "widgets_values": v} for i, t, v in nodes],
        "links": [],
    }
    if models is not None:
        wf["models"] = models
    return wf


def test_ready_when_every_model_is_installed(local, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"]), (2, "KSampler", [1])))
    data = _ok(_run([str(wf)], capsys))
    assert data["ready"] is True
    assert data["missing"] == [] and data["nodes_missing"] == []
    [row] = data["models"]
    assert row["status"] == "present" and row["installed_as"] == "sd15.safetensors"
    assert local[0]["mode"] == "local"


def test_an_empty_model_folder_still_reports_its_missing_file(local, tmp_path, capsys):
    # The fresh-install case: a loader whose dropdown is empty must not be skipped.
    wf = _write(
        tmp_path,
        _ui(
            (1, "VAELoader", ["ae.safetensors"]),
            models=[{"name": "ae.safetensors", "url": VAE_URL, "directory": "vae"}],
        ),
    )
    data = _ok(_run([str(wf)], capsys))
    assert data["ready"] is False
    [missing] = data["missing"]
    assert missing["filename"] == "ae.safetensors" and missing["folder"] == "vae"
    assert missing["reason"] is None
    assert missing["download"] == {"url": VAE_URL, "relative_path": "models/vae", "filename": "ae.safetensors"}


def test_folder_comes_from_the_stock_loader_when_the_workflow_has_no_notes(local, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "VAELoader", ["ae.safetensors"])))
    [missing] = _ok(_run([str(wf)], capsys))["missing"]
    assert missing["folder"] == "vae"
    assert missing["download"] is None and missing["reason"] == "no_url"


def test_node_level_download_notes_are_read(local, tmp_path, capsys):
    workflow = _ui((1, "VAELoader", ["ae.safetensors"]))
    workflow["nodes"][0]["properties"] = {"models": [{"name": "ae.safetensors", "url": VAE_URL, "directory": "vae"}]}
    [missing] = _ok(_run([str(_write(tmp_path, workflow))], capsys))["missing"]
    assert missing["download"]["url"] == VAE_URL


def test_one_file_name_two_folders_gives_two_offers(local, tmp_path, capsys):
    # A VAE and a checkpoint that share a file name each keep their own folder and
    # link, so each offer installs the file its loader reads.
    ckpt_url = "https://huggingface.co/org/repo/resolve/main/ckpt/ae.safetensors"
    workflow = _ui(
        (1, "VAELoader", ["ae.safetensors"]),
        (2, "CheckpointLoaderSimple", ["ae.safetensors"]),
        models=[
            {"name": "ae.safetensors", "url": ckpt_url, "directory": "checkpoints"},
            {"name": "ae.safetensors", "url": VAE_URL, "directory": "vae"},
        ],
    )
    missing = _ok(_run([str(_write(tmp_path, workflow))], capsys))["missing"]
    offers = sorted((m["download"]["relative_path"], m["download"]["url"]) for m in missing)
    assert offers == [("models/checkpoints", ckpt_url), ("models/vae", VAE_URL)]


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_a_link_on_any_use_of_the_file_is_offered(local, tmp_path, capsys, order):
    # Two VAE loaders name one file; only one node's note has the link. The offer
    # must not depend on which node is read first.
    notes = {
        1: {"name": "ae.safetensors", "directory": "vae"},
        2: {"name": "ae.safetensors", "url": VAE_URL, "directory": "vae"},
    }
    workflow = _ui(*[(i, "VAELoader", ["ae.safetensors"]) for i in order])
    for node in workflow["nodes"]:
        node["properties"] = {"models": [notes[node["id"]]]}
    [missing] = _ok(_run([str(_write(tmp_path, workflow))], capsys))["missing"]
    assert missing["reason"] is None and missing["download"]["url"] == VAE_URL


@pytest.mark.parametrize(
    "directory, url, reason",
    [
        ("../../etc", VAE_URL, "no_folder"),
        ("vae/../..", VAE_URL, "no_folder"),
        ("vae", "http://example.com/ae.safetensors", "no_url"),
        ("vae", "file:///etc/passwd", "no_url"),
        ("vae\n", VAE_URL, "no_folder"),
        ("vae", "https://", "no_url"),
        ("vae", "https:///ae.safetensors", "no_url"),
    ],
)
def test_unsafe_notes_are_never_offered_as_a_download(local, tmp_path, capsys, directory, url, reason):
    # Download notes are third-party content: a folder that escapes models/ or a
    # non-https link is reported, never turned into download arguments.
    wf = _write(
        tmp_path,
        _ui(
            (1, "UNETLoader", ["x.safetensors"]), models=[{"name": "x.safetensors", "url": url, "directory": directory}]
        ),
    )
    [missing] = _ok(_run([str(wf)], capsys))["missing"]
    assert missing["download"] is None
    assert missing["reason"] == reason


def test_a_file_one_widget_lists_is_not_installed_for_another_widget(monkeypatch, tmp_path, capsys):
    # One node, two dropdowns: the file sits in the checkpoint list only, so the
    # VAE that names it is still missing (its own dropdown is empty).
    info = {
        "CheckpointVAELoader": {"input": {"required": {"ckpt_name": [["x.safetensors"], {}], "vae_name": [[], {}]}}}
    }
    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", lambda **kw: info)
    wf = _write(
        tmp_path,
        {
            "1": {
                "class_type": "CheckpointVAELoader",
                "inputs": {"ckpt_name": "x.safetensors", "vae_name": "x.safetensors"},
            }
        },
    )
    data = _ok(_run([str(wf)], capsys))
    statuses = {r["widget"]: r["status"] for r in data["models"]}
    assert statuses == {"ckpt_name": "present", "vae_name": "missing"}
    assert data["ready"] is False


@pytest.mark.parametrize("order", [("clip_name1", "clip_name2"), ("clip_name2", "clip_name1")])
def test_one_ambiguous_use_makes_the_merged_row_ambiguous_in_any_order(monkeypatch, tmp_path, capsys, order):
    # One file, two widgets: one dropdown is empty, the other lists the name under
    # two subfolders. The merged row is ambiguous whichever widget is read first.
    dropdowns = {"clip_name1": [[], {}], "clip_name2": [["a/x.safetensors", "b/x.safetensors"], {}]}
    info = {"DualCLIPLoader": {"input": {"required": {name: dropdowns[name] for name in order}}}}
    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", lambda **kw: info)
    inputs = {name: "x.safetensors" for name in order}
    wf = _write(tmp_path, {"1": {"class_type": "DualCLIPLoader", "inputs": inputs}})
    [missing] = _ok(_run([str(wf)], capsys))["missing"]
    assert missing["reason"] == "ambiguous" and missing["download"] is None
    assert sorted(missing["candidates"]) == ["a/x.safetensors", "b/x.safetensors"]


def test_a_file_installed_under_another_subfolder_is_a_remap_not_a_download(local, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "UNETLoader", ["flux1-dev.safetensors", "default"])))
    data = _ok(_run([str(wf)], capsys))
    assert data["missing"] == []
    [row] = data["models"]
    assert row["status"] == "remap" and row["installed_as"] == "flux/flux1-dev.safetensors"
    assert data["ready"] is False


def test_one_file_used_twice_is_one_download(local, tmp_path, capsys):
    wf = _write(
        tmp_path,
        _ui(
            (1, "VAELoader", ["ae.safetensors"]),
            (2, "VAELoader", ["ae.safetensors"]),
            models=[{"name": "ae.safetensors", "url": VAE_URL, "directory": "vae"}],
        ),
    )
    [missing] = _ok(_run([str(wf)], capsys))["missing"]
    assert missing["node_ids"] == ["1", "2"]


def test_a_missing_node_type_is_named_and_its_models_are_not_checked(local, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "SomePackLoader", ["thing.safetensors"])))
    data = _ok(_run([str(wf)], capsys))
    assert data["nodes_missing"] == [{"class_type": "SomePackLoader", "node_ids": ["1"]}]
    assert [r["status"] for r in data["models"]] == ["not_checked"]
    assert data["missing"] == [] and data["ready"] is False


def test_api_export_is_read(local, tmp_path, capsys):
    wf = _write(tmp_path, {"1": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}}})
    data = _ok(_run([str(wf)], capsys))
    assert data["format"] == "api"
    assert [m["filename"] for m in data["missing"]] == ["ae.safetensors"]


def test_input_catalog_is_passed_through(local, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    _ok(_run([str(wf), "--input", "/saved/object_info.json"], capsys))
    assert local[0]["input_path"] == "/saved/object_info.json"


def test_unreachable_server_is_an_error_not_an_empty_answer(monkeypatch, tmp_path, capsys):
    from comfy_cli.cql.engine import LoadError

    def boom(**kw):
        raise LoadError("connection refused")

    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", boom)
    wf = _write(tmp_path, _ui((1, "VAELoader", ["ae.safetensors"])))
    env = _run([str(wf)], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "cql_no_graph"


def test_a_stale_catalog_is_flagged(monkeypatch, tmp_path, capsys):
    def stale(**kw):
        kw["on_stale"]("http://127.0.0.1:8188", "connection refused")
        return OBJECT_INFO

    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", stale)
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    data = _ok(_run([str(wf)], capsys))
    assert data["stale"] is True
    assert [w["code"] for w in data["warnings"]] == ["object_info_stale"]


def test_missing_file_is_an_error(local, tmp_path, capsys):
    env = _run([str(tmp_path / "nope.json")], capsys)
    assert env["ok"] is False and env["error"]["code"] == "workflow_not_found"
