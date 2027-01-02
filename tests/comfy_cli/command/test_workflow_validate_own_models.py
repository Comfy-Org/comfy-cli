"""`comfy workflow validate --where cloud` accepts a model the workspace uploaded to
its Comfy Cloud library.

Cloud's ``object_info`` lists Cloud's own models only, so validate reported every
upload as ``unknown_enum_value`` although Cloud runs it. It now asks the library
about each refused model value, as ``comfy run`` does (see
``comfy_cli.cloud_own_models``); a value nobody holds is still an error, and its
hint says the library was checked.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_workflow_validate import (  # type: ignore[import-not-found]
    _run,
    _write,
    reset_singleton,  # noqa: F401  (autouse fixture)
)
from typer.testing import CliRunner

from comfy_cli import cloud_own_models
from comfy_cli.caller import Caller
from comfy_cli.cloud_own_models import OwnModels
from comfy_cli.command import workflow as workflow_cmd
from comfy_cli.cql import loader
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

UPLOAD = "my_finetune_v1.safetensors"

OBJECT_INFO = {
    "CheckpointLoaderSimple": {
        "input": {"required": {"ckpt_name": [["sd_xl_base_1.0.safetensors"], {}]}},
        "input_order": {"required": ["ckpt_name"]},
        "output": ["MODEL", "CLIP", "VAE"],
        "output_name": ["MODEL", "CLIP", "VAE"],
        "category": "loaders",
        "display_name": "Load Checkpoint",
        "description": "",
        "output_node": True,
        "python_module": "nodes",
    }
}


class Library:
    def __init__(self, *names: str):
        self.names = list(names)
        self.asked: list[str] = []

    def __call__(self, name: str) -> list[dict]:
        self.asked.append(name)
        return [{"name": n, "tags": ["models"]} for n in self.names if name in n]


@pytest.fixture
def library(monkeypatch) -> Library:
    lib = Library(UPLOAD)
    monkeypatch.setattr(cloud_own_models, "for_cloud", lambda: OwnModels(lib))
    return lib


@pytest.fixture
def cloud_catalog(monkeypatch) -> list[dict]:
    """Serve ``OBJECT_INFO`` as the live catalog, recording each load's arguments."""
    loads: list[dict] = []

    def load(**kw):
        loads.append(kw)
        return json.loads(json.dumps(OBJECT_INFO))

    monkeypatch.setattr(loader, "resilient_load_object_info", load)
    return loads


def _checkpoint(tmp_path, ckpt_name: str) -> str:
    return _write(
        tmp_path, "wf.json", {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}}}
    )


def _validate(wf: str, capsys, *extra: str) -> tuple[int, dict]:
    code, env, _ = _run(workflow_cmd.app, ["validate", "--workflow", wf, *extra], capsys)
    return code, env


def test_cloud_validate_accepts_an_upload_the_library_holds(tmp_path, capsys, library, cloud_catalog):
    code, env = _validate(_checkpoint(tmp_path, UPLOAD), capsys, "--where", "cloud")
    assert code == 0, env
    data = env["data"]
    assert data["valid"] is True and data["errors"] == []
    assert data["library_models"] == [
        {"node_id": "1", "class_type": "CheckpointLoaderSimple", "field": "ckpt_name", "value": UPLOAD}
    ]
    assert library.asked == [UPLOAD]
    assert cloud_catalog[0]["mode"] == "cloud"


def test_cloud_validate_refuses_a_model_nobody_holds(tmp_path, capsys, library, cloud_catalog):
    code, env = _validate(_checkpoint(tmp_path, "nobody.safetensors"), capsys, "--where", "cloud")
    assert code == 1
    data = env["data"]
    assert data["valid"] is False and "library_models" not in data
    [err] = data["errors"]
    assert err["code"] == "unknown_enum_value"
    assert "no model in your Comfy Cloud model library is named 'nobody.safetensors'" in err["hint"], err


def test_cloud_validate_says_when_the_library_could_not_be_read(tmp_path, capsys, monkeypatch, cloud_catalog):
    def down(name):
        raise ConnectionError("assets endpoint unreachable")

    monkeypatch.setattr(cloud_own_models, "for_cloud", lambda: OwnModels(down))
    code, env = _validate(_checkpoint(tmp_path, UPLOAD), capsys, "--where", "cloud")
    assert code == 1
    [err] = env["data"]["errors"]
    assert "could not check your Comfy Cloud model library: ConnectionError" in err["hint"], err


def test_cloud_validate_never_looks_up_cloud_s_own_model(tmp_path, capsys, library, cloud_catalog):
    code, env = _validate(_checkpoint(tmp_path, "sd_xl_base_1.0.safetensors"), capsys, "--where", "cloud")
    assert code == 0, env
    assert "library_models" not in env["data"]
    assert library.asked == []


def test_local_validate_does_not_ask_the_library(tmp_path, capsys, library, cloud_catalog):
    code, env = _validate(_checkpoint(tmp_path, UPLOAD), capsys, "--where", "local")
    assert code == 1
    assert env["data"]["errors"][0]["code"] == "unknown_enum_value"
    assert library.asked == []


def test_offline_input_catalog_does_not_ask_the_library(tmp_path, capsys, library):
    oi = _write(tmp_path, "object_info.json", OBJECT_INFO)
    code, env = _validate(_checkpoint(tmp_path, UPLOAD), capsys, "--where", "cloud", "--input", oi)
    assert code == 1
    assert env["data"]["errors"][0]["code"] == "unknown_enum_value"
    assert library.asked == []


def test_cloud_validate_admits_uploads_inside_a_subgraph_by_their_canvas_address(
    tmp_path, capsys, monkeypatch, library
):
    """A canvas is lowered before validating; the admitted rows speak its addresses."""
    catalog = json.loads((_FIXTURES / "object_info_subgraph_promoted.json").read_text())
    pristine = json.dumps(catalog, sort_keys=True)
    monkeypatch.setattr(loader, "resilient_load_object_info", lambda **kw: catalog)
    library.names = ["qwen_3_4b.safetensors", "ae.safetensors", "z_image_turbo_bf16.safetensors"]

    wf = str(_FIXTURES / "gallery" / "image_z_image_turbo.json")
    code, env = _validate(wf, capsys, "--where", "cloud")
    assert code == 0, env
    data = env["data"]
    assert data["converted_from_ui"] is True and data["valid"] is True
    assert {(r["node_id"], r["field"], r["value"]) for r in data["library_models"]} == {
        ("57:30", "clip_name", "qwen_3_4b.safetensors"),
        ("57:29", "vae_name", "ae.safetensors"),
        ("57:28", "unet_name", "z_image_turbo_bf16.safetensors"),
    }
    # The catalog payload itself is not widened: only this command's graph is.
    assert json.dumps(catalog, sort_keys=True) == pristine


def test_cloud_validate_with_offline_catalog_env_never_reaches_the_library(
    tmp_path, capsys, monkeypatch, library, cloud_catalog
):
    def forbidden():
        raise AssertionError("the library must not be consulted for an offline catalog")

    monkeypatch.setattr(cloud_own_models, "for_cloud", forbidden)
    monkeypatch.setenv("COMFY_OBJECT_INFO_FILE", _write(tmp_path, "object_info.json", OBJECT_INFO))
    code, env = _validate(_checkpoint(tmp_path, UPLOAD), capsys, "--where", "cloud")
    assert code == 1
    assert env["data"]["errors"][0]["code"] == "unknown_enum_value"
    assert library.asked == []


def test_pretty_cloud_validate_prints_the_library_guidance_and_escapes_markup(tmp_path, capsys, library, cloud_catalog):
    wf = _checkpoint(tmp_path, "[red]nobody[/red].safetensors")
    reset_renderer_for_testing()
    r = Renderer.resolve(is_stdout_tty=True, env={}, caller=Caller(kind="user", agentic=False, source_env=None))
    r.mode = OutputMode.PRETTY
    set_renderer(r)

    result = CliRunner().invoke(workflow_cmd.app, ["validate", "--workflow", wf, "--where", "cloud"])
    out = " ".join((result.stdout or "").split())

    assert result.exit_code == 1
    assert "is named '[red]nobody[/red].safetensors' either: upload it with `comfy model upload`" in out, out


def test_cloud_validate_reports_upload_accepted_by_model_asset_lookup(tmp_path, capsys, library, cloud_catalog):
    from comfy_cli.cql import model_assets

    calls: list[str] = []

    def lookup(name: str) -> bool:
        calls.append(name)
        return name == "legacy_upload.safetensors"

    model_assets.set_lookup(lookup)
    code, env = _validate(_checkpoint(tmp_path, "legacy_upload.safetensors"), capsys, "--where", "cloud")
    assert code == 0
    assert env["data"]["valid"] is True
    assert env["data"]["library_models"] == [
        {
            "node_id": "1",
            "class_type": "CheckpointLoaderSimple",
            "field": "ckpt_name",
            "value": "legacy_upload.safetensors",
        }
    ]
    assert calls == ["legacy_upload.safetensors"]
    assert library.asked == []


def test_cloud_validate_merges_asset_lookup_and_own_model_receipts_without_duplicates(
    tmp_path, capsys, library, cloud_catalog
):
    from comfy_cli.cql import model_assets

    calls: list[str] = []

    def lookup(name: str) -> bool:
        calls.append(name)
        return name == "legacy_upload.safetensors"

    model_assets.set_lookup(lookup)
    wf = tmp_path / "wf.json"
    wf.write_text(
        json.dumps(
            {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "legacy_upload.safetensors"}},
                "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": UPLOAD}},
            }
        )
    )
    code, env = _validate(str(wf), capsys, "--where", "cloud")
    assert code == 0
    assert env["data"]["valid"] is True
    assert sorted(env["data"]["library_models"], key=lambda r: r["node_id"]) == [
        {
            "node_id": "1",
            "class_type": "CheckpointLoaderSimple",
            "field": "ckpt_name",
            "value": "legacy_upload.safetensors",
        },
        {
            "node_id": "2",
            "class_type": "CheckpointLoaderSimple",
            "field": "ckpt_name",
            "value": UPLOAD,
        },
    ]
    assert calls == ["legacy_upload.safetensors", UPLOAD]
