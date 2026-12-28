"""`set-widget`, `apply` and `foreach` on ``--where cloud`` accept a model the
workspace uploaded to its Comfy Cloud library.

Cloud's ``object_info`` lists Cloud's own models only, so these edits refused every
upload with ``unknown_enum_value``. The refusal now asks the library first (see
``comfy_cli.cloud_own_models``); a value nobody holds is still refused, and the
hint says the library was checked.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_workflow_edit import (  # type: ignore[import-not-found]
    _run,
    reset_singleton,  # noqa: F401  (autouse fixture)
)

from comfy_cli import cloud_own_models, workflow_ops
from comfy_cli.cloud_own_models import OwnModels
from comfy_cli.command import workflow_edit
from comfy_cli.cql.engine import Graph

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

UPLOAD = {"name": "my_finetune_v1.safetensors", "tags": ["models", "checkpoints"]}

CHECKPOINT_LOADER = {
    "input": {"required": {"ckpt_name": [["sd_xl_base_1.0.safetensors"], {}]}},
    "input_order": {"required": ["ckpt_name"]},
    "output": ["MODEL", "CLIP", "VAE"],
    "output_name": ["MODEL", "CLIP", "VAE"],
    "category": "loaders",
    "display_name": "Load Checkpoint",
    "description": "",
    "output_node": False,
    "python_module": "nodes",
}


class Library:
    def __init__(self, *rows: dict):
        self.rows = list(rows)
        self.asked: list[str] = []

    def __call__(self, name: str) -> list[dict]:
        self.asked.append(name)
        return [r for r in self.rows if name in r["name"]]


@pytest.fixture
def library(monkeypatch) -> Library:
    lib = Library(UPLOAD)
    monkeypatch.setattr(cloud_own_models, "for_cloud", lambda: OwnModels(lib))
    return lib


def _forbidden_library():
    raise AssertionError("the library must not be consulted for an offline catalog")


def _checkpoint_workflow(tmp_path, monkeypatch) -> tuple[Path, int]:
    graph = Graph.from_object_info({"CheckpointLoaderSimple": CHECKPOINT_LOADER})
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: graph)
    wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0, "version": 0.4}
    wf, op = workflow_ops.add_node(wf, graph, "CheckpointLoaderSimple")
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(wf))
    return path, op["node_id"]


def _widgets(path: Path) -> list:
    return json.loads(path.read_text())["nodes"][0]["widgets_values"]


def test_cloud_set_widget_writes_an_upload_the_library_holds(tmp_path, capsys, monkeypatch, library):
    path, node_id = _checkpoint_workflow(tmp_path, monkeypatch)
    env = _run(["set-widget", str(path), f"{node_id}.ckpt_name", UPLOAD["name"], "--where", "cloud"], capsys)
    assert env["ok"] is True, env
    assert env["data"]["op"]["value"] == UPLOAD["name"]
    assert _widgets(path) == [UPLOAD["name"]]
    assert library.asked == [UPLOAD["name"]]


def test_cloud_set_widget_refuses_a_model_nobody_holds(tmp_path, capsys, monkeypatch, library):
    path, node_id = _checkpoint_workflow(tmp_path, monkeypatch)
    before = path.read_text()
    env = _run(["set-widget", str(path), f"{node_id}.ckpt_name", "nobody.safetensors", "--where", "cloud"], capsys)
    assert env["ok"] is False
    err = env["error"]
    assert err["code"] == "unknown_enum_value"
    assert err["hint"].startswith("no model in your Comfy Cloud model library is named 'nobody.safetensors'"), err
    assert "comfy model upload" in err["details"]["library"]
    assert path.read_text() == before


def test_cloud_set_widget_never_asks_about_a_non_model_value(tmp_path, capsys, monkeypatch, library):
    path, node_id = _checkpoint_workflow(tmp_path, monkeypatch)
    env = _run(["set-widget", str(path), f"{node_id}.ckpt_name", "not a file", "--where", "cloud"], capsys)
    assert env["error"]["code"] == "unknown_enum_value"
    assert "library" not in env["error"]["details"]
    assert library.asked == []


@pytest.mark.parametrize("catalog", [["--where", "local"], ["--input", "object_info.json"]])
def test_set_widget_off_clouds_live_catalog_reads_no_library(tmp_path, capsys, monkeypatch, library, catalog):
    path, node_id = _checkpoint_workflow(tmp_path, monkeypatch)
    env = _run(["set-widget", str(path), f"{node_id}.ckpt_name", UPLOAD["name"], *catalog], capsys)
    assert env["error"]["code"] == "unknown_enum_value"
    assert library.asked == []


def test_cloud_set_widget_admits_an_upload_into_a_promoted_subgraph_widget(tmp_path, capsys, monkeypatch, library):
    graph = Graph.from_object_info(json.loads((_FIXTURES / "object_info_subgraph_promoted.json").read_text()))
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: graph)
    library.rows = [{"name": "my_unet.safetensors"}]
    path = tmp_path / "wf.json"
    path.write_text((_FIXTURES / "gallery" / "image_z_image_turbo.json").read_text(encoding="utf-8"))
    env = _run(["set-widget", str(path), "57.unet_name", "my_unet.safetensors", "--where", "cloud"], capsys)
    assert env["ok"] is True, env
    host = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == 57)
    assert "my_unet.safetensors" in host["widgets_values"]


# --- apply / foreach --------------------------------------------------------------


def _checkpoint_graph(monkeypatch) -> Graph:
    graph = Graph.from_object_info({"CheckpointLoaderSimple": CHECKPOINT_LOADER})
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: graph)
    return graph


RECIPE = {
    "recipe": "ckpt",
    "params": {"ckpt": {"type": "string"}},
    "ops": [
        {"op": "add_node", "class_type": "CheckpointLoaderSimple", "as": "loader"},
        {"op": "set_widget", "node": "loader", "widget": "ckpt_name", "value": "${ckpt}"},
    ],
}


def _apply(tmp_path, capsys, ckpt: str, *catalog: str) -> tuple[dict, Path, str]:
    path = tmp_path / "wf.json"
    path.write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0, "version": 0.4}))
    before = path.read_text()
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(RECIPE))
    env = _run(["apply", str(path), "--ops", str(recipe), "--param", f"ckpt={ckpt}", *catalog], capsys)
    return env, path, before


def test_cloud_apply_writes_an_upload_the_library_holds(tmp_path, capsys, monkeypatch, library):
    _checkpoint_graph(monkeypatch)
    env, path, _ = _apply(tmp_path, capsys, UPLOAD["name"], "--where", "cloud")
    assert env["ok"] is True, env
    nodes = json.loads(path.read_text())["nodes"]
    # The retry started from the untouched document: the failed attempt's
    # add_node is not left behind as a second loader.
    assert [n["widgets_values"] for n in nodes] == [[UPLOAD["name"]]]
    assert env["data"]["count"] == 2
    assert library.asked == [UPLOAD["name"]]


def test_cloud_apply_refuses_a_model_nobody_holds(tmp_path, capsys, monkeypatch, library):
    _checkpoint_graph(monkeypatch)
    env, path, before = _apply(tmp_path, capsys, "nobody.safetensors", "--where", "cloud")
    assert env["ok"] is False
    err = env["error"]
    assert err["code"] == "unknown_enum_value"
    assert err["hint"].startswith("no model in your Comfy Cloud model library is named 'nobody.safetensors'"), err
    assert "comfy model upload" in err["details"]["library"]
    assert path.read_text() == before


def test_apply_on_the_local_catalog_reads_no_library(tmp_path, capsys, monkeypatch, library):
    _checkpoint_graph(monkeypatch)
    env, path, before = _apply(tmp_path, capsys, UPLOAD["name"], "--where", "local")
    assert env["error"]["code"] == "unknown_enum_value"
    assert path.read_text() == before
    assert library.asked == []


def _foreach(tmp_path, capsys, *ckpts: str) -> tuple[dict, Path]:
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(RECIPE))
    params = tmp_path / "params.json"
    params.write_text(json.dumps([{"ckpt": c} for c in ckpts]))
    out = tmp_path / "out"
    env = _run(
        ["foreach", str(recipe), "--params", str(params), "--out-dir", str(out), "--where", "cloud"],
        capsys,
    )
    return env, out


def test_cloud_foreach_materializes_uploads_and_clouds_own_models(tmp_path, capsys, monkeypatch, library):
    _checkpoint_graph(monkeypatch)
    env, out = _foreach(tmp_path, capsys, UPLOAD["name"], "sd_xl_base_1.0.safetensors", UPLOAD["name"])
    assert env["ok"] is True, env
    written = [json.loads(Path(f).read_text())["nodes"] for f in env["data"]["written"]]
    assert [[n["widgets_values"] for n in nodes] for nodes in written] == [
        [[UPLOAD["name"]]],
        [["sd_xl_base_1.0.safetensors"]],
        [[UPLOAD["name"]]],
    ]
    # Asked once: the admitted option and the answer both last the whole command.
    assert library.asked == [UPLOAD["name"]]


def test_cloud_foreach_refuses_a_model_nobody_holds(tmp_path, capsys, monkeypatch, library):
    _checkpoint_graph(monkeypatch)
    env, _out = _foreach(tmp_path, capsys, "nobody.safetensors")
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert "no model in your Comfy Cloud model library is named 'nobody.safetensors'" in env["error"]["hint"]


def test_cloud_set_widget_with_offline_catalog_env_reads_no_library(tmp_path, capsys, monkeypatch, library):
    monkeypatch.setenv("COMFY_OBJECT_INFO_FILE", str(tmp_path / "object_info.json"))
    monkeypatch.setattr(cloud_own_models, "for_cloud", _forbidden_library)
    path, node_id = _checkpoint_workflow(tmp_path, monkeypatch)
    before = path.read_text()
    env = _run(["set-widget", str(path), f"{node_id}.ckpt_name", UPLOAD["name"], "--where", "cloud"], capsys)
    assert env["error"]["code"] == "unknown_enum_value"
    assert path.read_text() == before
    assert library.asked == []


def test_cloud_apply_with_offline_catalog_env_reads_no_library(tmp_path, capsys, monkeypatch, library):
    monkeypatch.setenv("COMFY_OBJECT_INFO_FILE", str(tmp_path / "object_info.json"))
    monkeypatch.setattr(cloud_own_models, "for_cloud", _forbidden_library)
    _checkpoint_graph(monkeypatch)
    env, path, before = _apply(tmp_path, capsys, UPLOAD["name"], "--where", "cloud")
    assert env["error"]["code"] == "unknown_enum_value"
    assert path.read_text() == before
    assert library.asked == []


def test_cloud_foreach_with_offline_catalog_env_reads_no_library(tmp_path, capsys, monkeypatch, library):
    monkeypatch.setenv("COMFY_OBJECT_INFO_FILE", str(tmp_path / "object_info.json"))
    monkeypatch.setattr(cloud_own_models, "for_cloud", _forbidden_library)
    _checkpoint_graph(monkeypatch)
    env, _out = _foreach(tmp_path, capsys, UPLOAD["name"])
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert library.asked == []


# --- one upload is never rewritten to another ----------------------------------


TWO_LOADERS = {
    "recipe": "two",
    "params": {"first": {"type": "string"}, "second": {"type": "string"}},
    "ops": [
        {"op": "add_node", "class_type": "CheckpointLoaderSimple", "as": "a"},
        {"op": "add_node", "class_type": "CheckpointLoaderSimple", "as": "b"},
        {"op": "set_widget", "node": "a", "widget": "ckpt_name", "value": "${first}"},
        {"op": "set_widget", "node": "b", "widget": "ckpt_name", "value": "${second}"},
    ],
}


def _apply_two(tmp_path, capsys, first: str, second: str) -> tuple[dict, Path, str]:
    path = tmp_path / "wf.json"
    path.write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0, "version": 0.4}))
    before = path.read_text()
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(TWO_LOADERS))
    env = _run(
        ["apply", str(path), "--ops", str(recipe), "--param", f"first={first}", "--param", f"second={second}"]
        + ["--where", "cloud"],
        capsys,
    )
    return env, path, before


def test_cloud_apply_keeps_each_held_upload_that_shares_a_basename(tmp_path, capsys, monkeypatch, library):
    _checkpoint_graph(monkeypatch)
    library.rows = [{"name": "team-a/custom.safetensors"}, {"name": "team-b/custom.safetensors"}]
    env, path, _ = _apply_two(tmp_path, capsys, "team-a/custom.safetensors", "team-b/custom.safetensors")
    assert env["ok"] is True, env
    nodes = json.loads(path.read_text())["nodes"]
    assert [n["widgets_values"] for n in nodes] == [["team-a/custom.safetensors"], ["team-b/custom.safetensors"]]


def test_cloud_apply_refuses_an_unheld_upload_instead_of_rewriting_it_to_an_admitted_one(
    tmp_path, capsys, monkeypatch, library
):
    _checkpoint_graph(monkeypatch)
    library.rows = [{"name": "team-a/custom.safetensors"}]
    env, path, before = _apply_two(tmp_path, capsys, "team-a/custom.safetensors", "team-c/custom.safetensors")
    assert env["ok"] is False
    assert env["error"]["code"] == "unknown_enum_value"
    assert path.read_text() == before


def test_cloud_set_widget_keeps_a_held_upload_sharing_a_catalog_basename(tmp_path, capsys, monkeypatch, library):
    library.rows = [{"name": "a/sub/sd_xl_base_1.0.safetensors", "tags": ["models", "checkpoints"]}]
    path, node_id = _checkpoint_workflow(tmp_path, monkeypatch)
    env = _run(
        ["set-widget", str(path), f"{node_id}.ckpt_name", "a/sub/sd_xl_base_1.0.safetensors", "--where", "cloud"],
        capsys,
    )
    assert env["ok"] is True, env
    assert _widgets(path) == ["a/sub/sd_xl_base_1.0.safetensors"]
    assert not [w for w in env["data"].get("warnings") or [] if w.get("code") == "normalized_value"]
    assert library.asked == ["sd_xl_base_1.0.safetensors"]


def test_cloud_apply_keeps_a_held_upload_sharing_a_catalog_basename_and_still_normalizes_unheld(
    tmp_path, capsys, monkeypatch, library
):
    _checkpoint_graph(monkeypatch)
    library.rows = [{"name": "a/sub/sd_xl_base_1.0.safetensors", "tags": ["models", "checkpoints"]}]
    env, path, _ = _apply_two(
        tmp_path, capsys, "a/sub/sd_xl_base_1.0.safetensors", "wrong/dir/sd_xl_base_1.0.safetensors"
    )
    assert env["ok"] is True, env
    nodes = json.loads(path.read_text())["nodes"]
    assert [n["widgets_values"] for n in nodes] == [
        ["a/sub/sd_xl_base_1.0.safetensors"],
        ["sd_xl_base_1.0.safetensors"],
    ]


def test_cloud_apply_admitted_upload_does_not_become_default_for_empty_enum_loader(
    tmp_path, capsys, monkeypatch, library
):
    info = {
        "UNETLoader": {
            "input": {"required": {"unet_name": [[], {}], "weight_dtype": [["default", "fp8_e4m3fn"], {}]}},
            "input_order": {"required": ["unet_name", "weight_dtype"]},
            "output": ["MODEL"],
            "output_name": ["MODEL"],
            "category": "loaders",
            "display_name": "Load Diffusion Model",
            "description": "",
            "output_node": False,
            "python_module": "nodes",
        }
    }
    graph = Graph.from_object_info(info)
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: graph)
    library.rows = [{"name": "private_unet.safetensors", "tags": ["models", "diffusion_models"]}]
    path = tmp_path / "wf.json"
    path.write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0, "version": 0.4}))
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "recipe": "empty-enum",
                "params": {},
                "ops": [
                    {"op": "add_node", "class_type": "UNETLoader", "as": "a"},
                    {"op": "set_widget", "node": "a", "widget": "unet_name", "value": "private_unet.safetensors"},
                    {"op": "add_node", "class_type": "UNETLoader", "as": "b"},
                ],
            }
        )
    )
    env = _run(["apply", str(path), "--ops", str(recipe), "--where", "cloud"], capsys)
    assert env["ok"] is True, env
    nodes = json.loads(path.read_text())["nodes"]
    assert [n["widgets_values"] for n in nodes] == [
        ["private_unet.safetensors", "default"],
        [None, "default"],
    ]
