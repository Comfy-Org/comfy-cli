"""Scenarios for `comfy workflow add-node/connect/set-widget/delete` — the
CRDT-ready structured-edit primitives.

These are the observation layer for the red→green loop. Each command must:
  * mutate a frontend-format workflow file (or --stdout), and
  * emit a structured, CRDT-mergeable op in the envelope's `data.op`.

The op-model correctness properties (fidelity / idempotency / convergence /
conflict-detection / name-safety / api-validity) are exercised directly against
`comfy_cli.workflow_ops`, which the commands wrap.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from comfy_cli import layout, workflow_ops
from comfy_cli.caller import Caller
from comfy_cli.command import workflow as workflow_cmd
from comfy_cli.command import workflow_edit
from comfy_cli.cql.engine import Graph
from comfy_cli.output.renderer import (
    OutputMode,
    Renderer,
    reset_renderer_for_testing,
    set_renderer,
)


@pytest.fixture(autouse=True)
def reset_singleton():
    reset_renderer_for_testing()
    yield
    reset_renderer_for_testing()


def _force_json_renderer():
    r = Renderer.resolve(
        is_stdout_tty=False,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
        json_flag=True,
    )
    r.mode = OutputMode.JSON
    set_renderer(r)
    return r


def _object_info() -> dict[str, Any]:
    return {
        "CheckpointLoaderSimple": {
            "input": {"required": {"ckpt_name": [["a.safetensors", "b.safetensors"]]}},
            "input_order": {"required": ["ckpt_name"]},
            "output": ["MODEL", "CLIP", "VAE"],
            "output_name": ["MODEL", "CLIP", "VAE"],
            "category": "loaders",
            "display_name": "Load Checkpoint",
            "python_module": "nodes",
        },
        "CLIPTextEncode": {
            "input": {"required": {"text": ["STRING", {"multiline": True}], "clip": "CLIP"}},
            "input_order": {"required": ["clip", "text"]},
            "output": ["CONDITIONING"],
            "output_name": ["CONDITIONING"],
            "category": "conditioning",
            "display_name": "CLIP Text Encode",
            "python_module": "nodes",
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": "MODEL",
                    "positive": "CONDITIONING",
                    "negative": "CONDITIONING",
                    "latent_image": "LATENT",
                    "seed": ["INT", {"default": 0, "min": 0, "max": 2**32, "control_after_generate": True}],
                    "steps": ["INT", {"default": 20, "min": 1, "max": 10000}],
                    "cfg": ["FLOAT", {"default": 8.0}],
                    "sampler_name": [["euler", "euler_ancestral"]],
                    "scheduler": [["normal", "karras"]],
                    "denoise": ["FLOAT", {"default": 1.0}],
                },
            },
            "input_order": {
                "required": [
                    "model",
                    "positive",
                    "negative",
                    "latent_image",
                    "seed",
                    "steps",
                    "cfg",
                    "sampler_name",
                    "scheduler",
                    "denoise",
                ]
            },
            "output": ["LATENT"],
            "output_name": ["LATENT"],
            "category": "sampling",
            "display_name": "KSampler",
            "python_module": "nodes",
        },
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512}],
                    "height": ["INT", {"default": 512}],
                    "batch_size": ["INT", {"default": 1}],
                }
            },
            "input_order": {"required": ["width", "height", "batch_size"]},
            "output": ["LATENT"],
            "output_name": ["LATENT"],
            "category": "latent",
            "display_name": "Empty Latent Image",
            "python_module": "nodes",
        },
        "VAEDecode": {
            "input": {"required": {"samples": "LATENT", "vae": "VAE"}},
            "input_order": {"required": ["samples", "vae"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "category": "latent",
            "display_name": "VAE Decode",
            "python_module": "nodes",
        },
        "KlingFLFTest": {
            "input": {
                "required": {
                    "first_frame": "IMAGE",
                    "last_frame": "IMAGE",
                    "prompt": ["STRING", {"default": ""}],
                    "model": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "kling-v3",
                                    "inputs": {
                                        "required": {
                                            "resolution": [
                                                "COMBO",
                                                {"default": "1080p", "options": ["4k", "1080p", "720p"]},
                                            ]
                                        }
                                    },
                                }
                            ]
                        },
                    ],
                }
            },
            "input_order": {"required": ["first_frame", "last_frame", "prompt", "model"]},
            "output": ["VIDEO"],
            "output_name": ["VIDEO"],
            "category": "video",
            "display_name": "Kling FLF (test)",
            "python_module": "nodes",
        },
        "PrimitiveFloat": {
            "input": {"required": {"value": ["FLOAT", {"default": 1.0}]}},
            "input_order": {"required": ["value"]},
            "output": ["FLOAT"],
            "output_name": ["FLOAT"],
            "category": "primitive",
            "display_name": "Float",
            "python_module": "nodes",
        },
        "BatchImagesNode": {
            "input": {"required": {"images": "COMFY_AUTOGROW_V3"}},
            "input_order": {"required": ["images"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "category": "image/batch",
            "display_name": "Batch Images",
            "python_module": "nodes",
        },
    }


def _graph() -> Graph:
    return Graph.from_object_info(_object_info())


def _object_info_with_autogrow_template(template: dict) -> dict[str, Any]:
    """``_object_info()`` with ``BatchImagesNode.images`` carrying a V3 autogrow
    element-naming template — the shape checked into
    ``tests/comfy_cli/fixtures/subgraph_object_info.json`` for the live cloud
    BatchImagesNode: ``["COMFY_AUTOGROW_V3", {"template": {"prefix": ..., ...}}]``.
    ``template`` here is just the ``names``/``prefix`` pair the engine consumes."""
    info = copy.deepcopy(_object_info())
    info["BatchImagesNode"]["input"]["required"]["images"] = ["COMFY_AUTOGROW_V3", {"template": template}]
    return info


def _graph_with_autogrow_template(template: dict) -> Graph:
    return Graph.from_object_info(_object_info_with_autogrow_template(template))


def _object_info_with_inputcount() -> dict[str, Any]:
    """``_object_info()`` plus ``ImageBatchMulti`` — the kijai KJNodes family
    (also MaskBatchMulti, ConditioningMultiCombine, JoinStringMulti, …) that
    is NOT autogrow-typed: the schema declares fixed ``image_1``/``image_2``
    inputs plus a required INT ``inputcount`` widget the node reads at
    runtime to decide how many ``image_N`` slots to look at. Shape pinned
    against the production catalog snapshot
    (``services/ingest/data/object_info.json``, key ``ImageBatchMulti``):

        "required": {
          "inputcount": ["INT", {"default": 2, "min": 2, "max": 1000, "step": 1}],
          "image_1": ["IMAGE"]
        },
        "optional": {"image_2": ["IMAGE"]}

    Detection signal for the connect path (see ``_inputcount_family_match`` in
    ``workflow_ops.py``): a required INT widget literally named ``inputcount``
    PLUS a ``{elem}_1`` sibling input for the requested element — both must be
    present so an unrelated node with a coincidental ``foo_1`` input is never
    misclassified. Bare 1-based keys (``image_3``) are the CORRECT wire
    address for this family — unlike autogrow's dotted ``base.elemN`` — which
    is exactly what agents send and the CLI used to wrongly refuse.
    """
    info = copy.deepcopy(_object_info())
    info["ImageBatchMulti"] = {
        "input": {
            "required": {
                "inputcount": ["INT", {"default": 2, "min": 2, "max": 1000, "step": 1}],
                "image_1": ["IMAGE"],
            },
            "optional": {"image_2": ["IMAGE"]},
        },
        "input_order": {"required": ["inputcount", "image_1"], "optional": ["image_2"]},
        "output": ["IMAGE"],
        "output_name": ["images"],
        "category": "KJNodes/image",
        "display_name": "Image Batch Multi",
        "python_module": "custom_nodes.ComfyUI-KJNodes",
    }
    return info


def _graph_with_inputcount() -> Graph:
    return Graph.from_object_info(_object_info_with_inputcount())


def _inputcount_workflow(existing: int = 2) -> dict:
    """An ``ImageBatchMulti`` node (id 20) with ``existing`` numbered
    ``image_N`` inputs already wired (from dummy VAEDecode sources 21, 22,
    …), plus one more unwired VAEDecode source (id 20 + existing + 1) to
    connect the next slot from."""
    nodes = []
    links = []
    link_id = 0
    for i in range(1, existing + 1):
        src_id = 20 + i
        nodes.append(
            {
                "id": src_id,
                "type": "VAEDecode",
                "pos": [0, i * 100],
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [link_id]}],
                "widgets_values": [],
            }
        )
        links.append([link_id, src_id, 0, 20, i - 1, "IMAGE"])
        link_id += 1
    batch_inputs = [{"name": f"image_{i}", "type": "IMAGE", "link": i - 1} for i in range(1, existing + 1)]
    nodes.append(
        {
            "id": 20,
            "type": "ImageBatchMulti",
            "pos": [400, 0],
            "inputs": batch_inputs,
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
            "widgets_values": [existing],
        }
    )
    extra_src_id = 20 + existing + 1
    nodes.append(
        {
            "id": extra_src_id,
            "type": "VAEDecode",
            "pos": [0, (existing + 1) * 100],
            "inputs": [
                {"name": "samples", "type": "LATENT", "link": None},
                {"name": "vae", "type": "VAE", "link": None},
            ],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
            "widgets_values": [],
        }
    )
    return {"last_node_id": extra_src_id, "last_link_id": link_id, "nodes": nodes, "links": links}


@pytest.fixture
def patched_graph(monkeypatch):
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: _graph())


def _base_workflow() -> dict:
    """A minimal but wired frontend-format graph: EmptyLatentImage -> KSampler."""
    return {
        "last_node_id": 7,
        "last_link_id": 1,
        "nodes": [
            {
                "id": 3,
                "type": "KSampler",
                "pos": [100, 100],
                "inputs": [
                    {"name": "model", "type": "MODEL", "link": None},
                    {"name": "positive", "type": "CONDITIONING", "link": None},
                    {"name": "negative", "type": "CONDITIONING", "link": None},
                    {"name": "latent_image", "type": "LATENT", "link": 1},
                ],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": []}],
                "widgets_values": [42, "fixed", 20, 8.0, "euler", "normal", 1.0],
            },
            {
                "id": 7,
                "type": "EmptyLatentImage",
                "pos": [0, 0],
                "inputs": [],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": [1]}],
                "widgets_values": [512, 512, 1],
            },
        ],
        "links": [[1, 7, 0, 3, 3, "LATENT"]],
    }


def _autogrow_workflow() -> dict:
    """A BatchImagesNode (autogrow `images` input) plus two IMAGE sources, so
    two connects can race onto the same autogrow base."""
    return {
        "last_node_id": 21,
        "last_link_id": 0,
        "nodes": [
            {
                "id": 10,
                "type": "BatchImagesNode",
                "pos": [200, 0],
                "inputs": [{"name": "images", "type": "COMFY_AUTOGROW_V3", "link": None}],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                "widgets_values": [],
            },
            {
                "id": 20,
                "type": "VAEDecode",
                "pos": [0, 0],
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                "widgets_values": [],
            },
            {
                "id": 21,
                "type": "VAEDecode",
                "pos": [0, 100],
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                "widgets_values": [],
            },
        ],
        "links": [],
    }


def _convergence_base() -> dict:
    """A graph rich enough to exercise every op kind concurrently: two widget
    nodes (KSampler 3, EmptyLatentImage 7), an autogrow sink (BatchImagesNode 10),
    and two IMAGE sources (20, 21)."""
    wf = _base_workflow()
    wf["nodes"].append(
        {
            "id": 10,
            "type": "BatchImagesNode",
            "pos": [300, 0],
            "inputs": [{"name": "images", "type": "COMFY_AUTOGROW_V3", "link": None}],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
            "widgets_values": [],
        }
    )
    for nid, y in ((20, 0), (21, 120)):
        wf["nodes"].append(
            {
                "id": nid,
                "type": "VAEDecode",
                "pos": [150, y],
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                "widgets_values": [],
            }
        )
    wf["last_node_id"] = 21
    return wf


# Each spec mints one well-formed op against a fresh _convergence_base(); all are
# causally independent (they reference only base nodes), so any subset is a valid
# concurrent batch off the same base_version.
_CONVERGENCE_OP_SPECS = [
    "set_steps",
    "set_cfg",
    "set_width",
    "set_steps2",  # a second write to steps => LWW race with set_steps
    "del_ksampler",
    "del_latent",
    "connect_latent",
    "connect_latent2",  # a second link into the same concrete slot => a conflict
    "autogrow_20",
    "autogrow_21",  # a second autogrow onto the same base
    "add_vae",
]


def _make_convergence_op(spec: str, rng, g) -> dict:
    b = _convergence_base()
    a = rng.choice("abc")
    v = rng.randint(0, 3)
    if spec == "set_steps":
        _, op = workflow_ops.set_widget(b, g, 3, "steps", rng.randint(1, 40), actor=a, base_version=v)
    elif spec == "set_cfg":
        _, op = workflow_ops.set_widget(b, g, 3, "cfg", float(rng.randint(1, 15)), actor=a, base_version=v)
    elif spec == "set_width":
        _, op = workflow_ops.set_widget(b, g, 7, "width", rng.choice([256, 512, 768, 1024]), actor=a, base_version=v)
    elif spec == "set_steps2":
        _, op = workflow_ops.set_widget(b, g, 3, "steps", rng.randint(41, 80), actor=a, base_version=v)
    elif spec == "del_ksampler":
        _, op = workflow_ops.delete_node(b, g, 3, actor=a)
    elif spec == "del_latent":
        _, op = workflow_ops.delete_node(b, g, 7, actor=a)
    elif spec == "connect_latent":
        _, op = workflow_ops.connect(b, g, 7, "LATENT", 3, "latent_image", actor=a, base_version=v)
    elif spec == "connect_latent2":
        _, op = workflow_ops.connect(b, g, 7, "LATENT", 3, "latent_image", actor=a, base_version=v)
    elif spec == "autogrow_20":
        _, op = workflow_ops.connect(b, g, 20, "IMAGE", 10, "images", actor=a, base_version=v)
    elif spec == "autogrow_21":
        _, op = workflow_ops.connect(b, g, 21, "IMAGE", 10, "images", actor=a, base_version=v)
    elif spec == "add_vae":
        _, op = workflow_ops.add_node(b, g, "VAEDecode", actor=a)
    else:  # pragma: no cover - guard against a typo in the spec list
        raise AssertionError(f"unknown convergence op spec {spec!r}")
    return op


def _two_instance_subgraph_workflow() -> dict:
    """Two top-level instances (57, 58) of ONE shared subgraph definition, so an
    interior write must fork the shared def before mutating it."""
    wf = _subgraph_workflow()
    inst57 = next(n for n in wf["nodes"] if n["id"] == 57)
    inst58 = copy.deepcopy(inst57)
    inst58["id"] = 58
    inst58["pos"] = [400, 0]
    wf["nodes"].append(inst58)
    wf["last_node_id"] = 58
    return wf


def _write(tmp_path: Path, data: dict, name: str = "wf.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


def _force_pretty_renderer():
    r = Renderer.resolve(
        is_stdout_tty=True,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
        no_json_flag=True,
    )
    r.mode = OutputMode.PRETTY
    set_renderer(r)
    return r


def _invoke_raw(args: list[str], capsys, force=_force_json_renderer) -> tuple[str, str, Any]:
    """Invoke and return raw (stdout, stderr, result) — for asserting on the
    stream contract itself rather than the parsed envelope."""
    force()
    runner = CliRunner()
    result = runner.invoke(workflow_cmd.app, args, standalone_mode=False)
    captured = capsys.readouterr()
    out = captured.out
    if not out.strip():
        out = result.stdout or ""
    return out, captured.err, result


def _run(args: list[str], capsys) -> dict[str, Any]:
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(workflow_cmd.app, args, standalone_mode=False)
    captured = capsys.readouterr().out
    if not captured.strip():
        captured = result.stdout or ""
    lines = [ln for ln in captured.strip().splitlines() if ln.strip()]
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise AssertionError(f"no JSON envelope (rc={result.exit_code}, exc={result.exception}, out={captured[:600]})")


# ---------------------------------------------------------------------------
# add-node
# ---------------------------------------------------------------------------


class TestInsertWorkflow:
    def test_reads_template_from_stdin_when_path_is_dash(self, monkeypatch, tmp_path):
        workflow = _write(tmp_path, {"nodes": [], "links": [], "groups": []})
        template = {"nodes": [{"id": 12, "type": "ServerValidatedNode"}], "links": [], "groups": []}
        renderer = _force_json_renderer()
        transport = Mock()
        monkeypatch.setattr(renderer, "emit", transport)

        result = CliRunner().invoke(
            workflow_cmd.app,
            ["insert-workflow", str(workflow), "-"],
            input=json.dumps(template),
            standalone_mode=False,
        )

        assert result.exit_code == 0
        assert transport.call_args.args[0]["op"]["workflow"] == template

    def test_transmits_op_once_through_renderer(self, monkeypatch, tmp_path):
        workflow = _write(tmp_path, {"nodes": [], "links": [], "groups": []})
        template = _write(tmp_path, {"nodes": [], "links": [], "groups": []}, "template.json")
        original = workflow.read_text(encoding="utf-8")
        renderer = _force_json_renderer()
        transport = Mock()
        monkeypatch.setattr(renderer, "emit", transport)

        result = CliRunner().invoke(
            workflow_cmd.app,
            ["insert-workflow", str(workflow), str(template), "--actor", "agent", "--base-version", "4"],
            standalone_mode=False,
        )

        assert result.exit_code == 0
        transport.assert_called_once()
        payload = transport.call_args.args[0]
        assert transport.call_args.kwargs == {"command": "workflow insert-workflow", "changed": False}
        assert payload["workflow"] == str(workflow)
        assert payload["base_version"] == 4
        assert payload["wrote"] is None
        assert payload["op"]["op"] == "insert_workflow"
        assert payload["op"]["actor"] == "agent"
        assert payload["op"]["stamp"] == [4, "agent"]
        assert payload["op"]["workflow"] == {"nodes": [], "links": [], "groups": []}
        assert workflow.read_text(encoding="utf-8") == original

    def test_stdout_is_not_offered_for_emit_only_command(self):
        result = CliRunner().invoke(workflow_cmd.app, ["insert-workflow", "--help"])

        assert result.exit_code == 0
        assert "emit-only" in result.output
        assert "file is not modified" in result.output
        assert "--stdout" not in result.output
        assert "--in-place" not in result.output

    def test_command_is_discoverable_in_schema_and_bundled_skill(self):
        from comfy_cli.discovery import COMMAND_SCHEMAS

        skill = Path(workflow_edit.__file__).parent.parent / "skills" / "comfy" / "SKILL.md"

        assert COMMAND_SCHEMAS["comfy workflow insert-workflow"] == "workflow"
        assert "insert-workflow" in skill.read_text(encoding="utf-8")

    def test_local_validation_error_is_reported(self, tmp_path, capsys):
        workflow = _write(tmp_path, {"nodes": [], "links": []})
        template = _write(tmp_path, {"links": []}, "template.json")
        _force_json_renderer()

        with pytest.raises(typer.Exit) as exc:
            workflow_edit.insert_workflow_cmd(str(workflow), str(template))

        assert exc.value.exit_code == 1
        assert "missing required field: nodes" in capsys.readouterr().out


class TestAddNode:
    def test_adds_node_and_emits_op(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["add-node", str(path), "VAEDecode"], capsys)
        assert env["ok"] is True
        op = env["data"]["op"]
        assert op["op"] == "add_node"
        assert op["class_type"] == "VAEDecode"
        assert isinstance(op["op_id"], str) and op["op_id"]
        nid = op["node_id"]
        on_disk = json.loads(path.read_text())
        node = next(n for n in on_disk["nodes"] if n["id"] == nid)
        assert node["type"] == "VAEDecode"
        # inputs/outputs materialized from object_info so it is connectable
        assert {i["name"] for i in node["inputs"]} == {"samples", "vae"}
        assert [o["name"] for o in node["outputs"]] == ["IMAGE"]

    def test_combo_widgets_default_to_first_choice(self, patched_graph, tmp_path, capsys):
        """A fresh node must not leave COMBO widgets null (would fail at runtime)."""
        path = _write(tmp_path, _base_workflow())
        env = _run(["add-node", str(path), "KSampler"], capsys)
        nid = env["data"]["op"]["node_id"]
        node = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == nid)
        assert None not in node["widgets_values"], node["widgets_values"]
        assert "euler" in node["widgets_values"]  # sampler_name first choice
        assert "normal" in node["widgets_values"]  # scheduler first choice

    def test_where_flag_threads_to_catalog_resolver(self, monkeypatch, tmp_path, capsys):
        captured: dict = {}

        def fake_get_graph(input_path, host, port, where=None):
            captured["where"] = where
            return _graph()

        monkeypatch.setattr(workflow_edit, "_get_graph", fake_get_graph)
        path = _write(tmp_path, _base_workflow())
        env = _run(["add-node", str(path), "VAEDecode", "--where", "cloud"], capsys)
        assert env["ok"] is True
        assert captured["where"] == "cloud"

    def test_ids_follow_agent_partition(self, patched_graph, tmp_path, capsys, monkeypatch):
        """Agent IDs set bit 40 and stay below the documented ``2**52`` bound."""
        draws = iter([0, (1 << 52) - 1])

        def draw(bits: int) -> int:
            assert bits == 52
            return next(draws)

        monkeypatch.setattr(workflow_ops.random, "getrandbits", draw)
        path = _write(tmp_path, _base_workflow())
        env1 = _run(["add-node", str(path), "VAEDecode"], capsys)
        env2 = _run(["add-node", str(path), "VAEDecode"], capsys)
        id1, id2 = env1["data"]["op"]["node_id"], env2["data"]["op"]["node_id"]
        assert id1 == 1 << 40
        assert id2 == (1 << 52) - 1
        assert all(isinstance(node_id, int) for node_id in (id1, id2))
        assert all(node_id & (1 << 40) for node_id in (id1, id2))

    def test_add_node_without_at_does_not_stack(self):
        """No explicit `pos` → the layout-aware cascade default, not the old
        blind [0, 0] every node used to land on (they used to stack exactly)."""
        g = _graph()
        wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        wf, op1 = workflow_ops.add_node(wf, g, "KSampler")
        wf, op2 = workflow_ops.add_node(wf, g, "KSampler")
        n1, n2 = wf["nodes"][-2], wf["nodes"][-1]
        assert n1["pos"] != [0, 0] and n2["pos"] != [0, 0]
        assert n1["pos"] != n2["pos"]
        # position is frozen into the op for convergent replay
        assert op1["pos"] == n1["pos"]
        assert op2["pos"] == n2["pos"]

    def test_add_node_explicit_pos_is_honored(self):
        """`pos=` still passes straight through unchanged — Task 3's pre-pass
        depends on this."""
        g = _graph()
        wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        wf, op = workflow_ops.add_node(wf, g, "KSampler", pos=[400, 200])
        assert wf["nodes"][-1]["pos"] == [400, 200]
        assert op["pos"] == [400, 200]

    def test_add_node_can_set_title_at_creation(self):
        """Applying a title when creating a node should show the requested
        title immediately, not the node's default class-derived title."""
        g = _graph()
        wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        wf, op = workflow_ops.add_node(wf, g, "KSampler", title="My Sampler")
        node = wf["nodes"][-1]
        assert node.get("title") == "My Sampler"
        # The op is the unit of replay (P1 fidelity) — a title set at
        # creation must be frozen into it, not just the local node dict.
        assert op.get("title") == "My Sampler"

    def test_add_node_size_reflects_widget_count(self):
        """Size is estimated from the node's real inputs/outputs/widgets, not
        the old blind [210, 100] default."""
        g = _graph()
        wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        wf, _ = workflow_ops.add_node(wf, g, "KSampler")
        node = wf["nodes"][-1]
        assert node["size"] != [210, 100]  # no longer the blind default
        assert node["size"][1] >= 60

    def test_add_node_cmd_rejects_single_coordinate(self, patched_graph, tmp_path, capsys):
        """`--at 400` (no comma, so `--at=400`) used to silently become a
        length-1 `pos` list instead of erroring — arity must be enforced."""
        path = _write(tmp_path, _base_workflow())
        env = _run(["add-node", str(path), "KSampler", "--at", "400"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "workflow_edit_invalid"

    @pytest.mark.parametrize("coordinate", ["nan", "inf", "-inf", "1e400"])
    def test_add_node_cmd_rejects_non_finite_coordinate(self, patched_graph, tmp_path, capsys, coordinate):
        path = _write(tmp_path, _base_workflow())
        env = _run(["add-node", str(path), "KSampler", "--at", f"0,{coordinate}"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "workflow_edit_invalid"
        assert json.loads(path.read_text())["nodes"] == _base_workflow()["nodes"]

    def test_add_node_batch_rejects_non_finite_coordinate(self):
        workflow = _base_workflow()
        with pytest.raises(ValueError, match="node position must be two finite numbers"):
            workflow_ops.apply_specs(
                workflow,
                _graph(),
                [{"op": "add_node", "class_type": "KSampler", "at": [0, float("nan")]}],
            )
        assert workflow == _base_workflow()


# ---------------------------------------------------------------------------
# set-widget addressed by name
# ---------------------------------------------------------------------------


class TestSetWidget:
    def test_sets_widget_by_name_and_records_old_new(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["set-widget", str(path), "3.steps", "35"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["op"] == "set_widget"
        assert op["node_id"] == 3
        assert op["widget"] == "steps"
        assert op["value"] == 35
        assert op["old"] == 20
        on_disk = json.loads(path.read_text())
        ks = next(n for n in on_disk["nodes"] if n["id"] == 3)
        # widget_order: seed, control_after_generate, steps -> index 2
        assert ks["widgets_values"][2] == 35

    def test_unknown_widget_errors(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["set-widget", str(path), "3.nope", "1"], capsys)
        assert env["ok"] is False

    def test_shape_mismatch_rejected(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["set-widget", str(path), "3.steps", "notanumber"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"

    def test_error_envelope_command_is_qualified(self, patched_graph, tmp_path, capsys):
        """The error envelope's `command` must match the success one (not bare `workflow`)."""
        path = _write(tmp_path, _base_workflow())
        env = _run(["set-widget", str(path), "3.nope", "1"], capsys)
        assert env["command"] == "workflow set-widget"


# ---------------------------------------------------------------------------
# set-widget on SUBGRAPH-based templates (the modern gallery templates)
#
# Modern ComfyUI templates wrap their real nodes inside a subgraph *instance*
# (a top-level node whose `type` is a subgraph UUID). `slots` advertises the
# instance's promoted inputs as flat `<instance>.<input>` addresses (e.g.
# `57.text`). set-widget MUST accept the SAME address slots emits — descending
# into the subgraph definition and writing the interior node's widget — plus the
# nested `<instance>/<inner>.<input>` form the skill documents.
# ---------------------------------------------------------------------------


_SG_UUID = "f2fdebf6-dfaf-43b6-9eb2-7f70613cfdc1"


def _subgraph_workflow() -> dict:
    """A minimal LEGACY subgraph template, shaped like the pre-ADR-SUBGRAPH-PROMOTION-0009 saves
    in the gallery (e.g. ``flux_dev_checkpoint_example.json`` node 56 → 52):
    a top-level subgraph instance `57` whose promoted `text`/`seed`/`steps`
    exist ONLY as `properties.proxyWidgets` entries routing to interior
    CLIPTextEncode `27` and KSampler `3` — the definition declares no input
    for them — plus a plain top-level node `9` so we can prove top-level edits
    still work alongside subgraph edits.

    History: an earlier version of this fixture also DECLARED `text`/`seed`/
    `steps` as (unlinked) subgraph inputs. The frontend never writes that
    shape for a promotion — a declared input nobody links is a dangling
    socket — and under the frontend's forward migration (which the CLI now
    runs before writing a legacy promotion) such a declaration collides with
    the input the repair mints, so `text` would become `text_1`
    (``nextUniqueName``). See ``test_declared_unlinked_socket_collides_with_the_repair``
    for that pin; the realistic shape is what the rest of the class uses.
    """
    return {
        "last_node_id": 60,
        "last_link_id": 0,
        "nodes": [
            {
                "id": 57,
                "type": _SG_UUID,
                "pos": [0, 0],
                "inputs": [],
                "outputs": [],
                "properties": {"proxyWidgets": [["27", "text"], ["3", "seed"], ["3", "steps"]]},
            },
            {
                "id": 9,
                "type": "EmptyLatentImage",
                "pos": [10, 10],
                "inputs": [],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": []}],
                "widgets_values": [512, 512, 1],
            },
        ],
        "links": [],
        "definitions": {
            "subgraphs": [
                {
                    "id": _SG_UUID,
                    "name": "Text to Image",
                    "inputs": [],
                    "nodes": [
                        {"id": 27, "type": "CLIPTextEncode", "widgets_values": ["old prompt"]},
                        {"id": 3, "type": "KSampler", "widgets_values": [42, "fixed", 20, 8.0, "euler", "normal", 1.0]},
                    ],
                    "links": [],
                }
            ]
        },
    }


def _interior(wf: dict, inner_id) -> dict:
    sg = wf["definitions"]["subgraphs"][0]
    return next(n for n in sg["nodes"] if str(n["id"]) == str(inner_id))


def _instance(wf: dict, node_id=57) -> dict:
    return next(n for n in wf["nodes"] if n["id"] == node_id)


class TestSetWidgetSubgraph:
    """Legacy ``proxyWidgets`` promotions under the migration semantics.

    These pins changed with the legacy-proxy repair. Before, ``57.text``
    followed ``proxyWidgets`` into CLIPTextEncode 27 and wrote its
    ``widgets_values`` — the "layer 2" edit the subgraph-editing report is about: the frontend's
    load-time migration re-seeds the host from that interior value, so it
    *looked* right, but the value lived where no other promoted write puts
    it and ``comfy run`` had no host value to submit. Now the write mirrors
    the frontend exactly: the definition gains a linked input per legacy
    entry (``text``/``seed``/``steps``, boundary-linked from the subgraph
    input node), the instance carries the value, and the interior widget is
    only the default. The op is a HOST write (no ``path``), carrying the
    repair it performed so a replica replays to the same document.
    """

    def test_flat_promoted_address_repairs_and_writes_the_host(self, patched_graph, tmp_path, capsys):
        """`57.text` — the exact address `slots` advertises — writes the HOST value
        of the input the repair mints for CLIPTextEncode 27's `text`."""
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57.text", "a cat on a bicycle"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["op"] == "set_widget"
        assert op["node_id"] == 57
        assert op["widget"] == "text"
        assert op["value"] == "a cat on a bicycle"
        assert op["old"] == "old prompt"
        # op is self-describing + replayable: a host write plus the repair it ran.
        assert "path" not in op
        assert op["promoted"]["instance_path"] == ["57"]
        assert op["promoted"]["value_index"] == 0
        assert op["promoted"]["repair"]["entry"] == ["27", "text"]
        assert set(op["promoted"]["repair"]["ids"]) == {"27.text", "3.seed", "3.steps"}
        # CRDT stamping preserved.
        assert isinstance(op["op_id"], str) and op["op_id"]
        assert op["stamp"] == [0, "cli"]
        # on disk: the definition is repaired, the host owns the value, the
        # interior widget keeps its default, the legacy route is consumed.
        wf = json.loads(path.read_text())
        sg = wf["definitions"]["subgraphs"][0]
        assert [i["name"] for i in sg["inputs"]] == ["text", "seed", "steps"]
        assert [(ln["origin_id"], ln["origin_slot"], ln["target_id"]) for ln in sg["links"]] == [
            (-10, 0, 27),
            (-10, 1, 3),
            (-10, 2, 3),
        ]
        assert _interior(wf, 27)["inputs"] == [
            {
                "localized_name": "text",
                "name": "text",
                "type": "STRING",
                "widget": {"name": "text"},
                "link": sg["links"][0]["id"],
            }
        ]
        assert _instance(wf)["widgets_values"] == ["a cat on a bicycle", 42, 20]
        assert _interior(wf, 27)["widgets_values"][0] == "old prompt"
        assert "proxyWidgets" not in _instance(wf)["properties"]

    def test_flat_promoted_int_input_writes_the_host_slot(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57.seed", "12345"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["op"]["promoted"]["value_index"] == 1
        wf = json.loads(path.read_text())
        assert _instance(wf)["widgets_values"] == ["old prompt", 12345, 20]
        assert _interior(wf, 3)["widgets_values"][0] == 42  # interior default untouched

    def test_flat_promoted_int_input_writes_a_digit_string_as_the_number(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57.seed", '"424242"'], capsys)
        assert env["ok"] is True, env
        assert env["data"]["op"]["value"] == 424242
        notes = [w for w in env["data"]["op"].get("warnings", []) if w["code"] == "normalized_value"]
        assert [(n["from"], n["to"]) for n in notes] == [("424242", 424242)]
        wf = json.loads(path.read_text())
        assert _instance(wf)["widgets_values"] == ["old prompt", 424242, 20]

    def test_nested_interior_address_is_redirected_to_the_host(self, patched_graph, tmp_path, capsys):
        """`57/27.text` (the nested form the skill documents) is the widget a
        legacy promotion owns: the write is redirected to the host, like the
        interior address of any linked promotion."""
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57/27.text", "a nested cat"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["node_id"] == 57 and op["widget"] == "text"
        assert op["redirected_from"] == "57/27.text"
        assert "path" not in op
        wf = json.loads(path.read_text())
        assert _instance(wf)["widgets_values"][0] == "a nested cat"
        assert _interior(wf, 27)["widgets_values"][0] == "old prompt"

    def test_flattened_colon_address_is_redirected_to_the_host(self, patched_graph, tmp_path, capsys):
        """`57:27.text` — the FLATTENED id namespace `validate` and server
        node_errors report after UI→API lowering (workflow_to_api composes inner
        ids as `<outer>:<inner>`) — is accepted as an alias for `57/27.text`.
        Without this, an agent that copies a node id out of a validate error gets
        `node 57:27 not found in workflow` from the very tool that should fix it."""
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57:27.text", "a flattened cat"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["node_id"] == 57 and op["widget"] == "text"
        assert op["redirected_from"] == "57/27.text"
        wf = json.loads(path.read_text())
        assert _instance(wf)["widgets_values"][0] == "a flattened cat"

    def test_flattened_colon_converges_with_nested_form(self):
        """`57:27.text` and `57/27.text` resolve to the SAME CRDT write target."""
        wf = _subgraph_workflow()
        _, colon = workflow_ops.set_widget(copy.deepcopy(wf), _graph(), "57:27", "text", "A")
        _, nested = workflow_ops.set_widget(copy.deepcopy(wf), _graph(), "57/27", "text", "B")
        assert workflow_ops._write_target(colon) == workflow_ops._write_target(nested)

    def test_flattened_colon_address_unknown_interior_errors(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57:99.text", "x"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"
        assert "interior node 99 not found" in env["error"]["message"]

    def test_flat_and_nested_share_a_conflict_target(self):
        """Flat `57.text` and nested `57/27.text` land on the same host value,
        so their ops must resolve to the SAME CRDT write target (they
        converge — one does not silently clobber the other undetected)."""
        wf = _subgraph_workflow()
        _, flat = workflow_ops.set_widget(copy.deepcopy(wf), _graph(), 57, "text", "A")
        _, nested = workflow_ops.set_widget(copy.deepcopy(wf), _graph(), "57/27", "text", "B")
        assert workflow_ops._write_target(flat) == workflow_ops._write_target(nested) == ("widget", "57", "text")
        assert workflow_ops.detect_conflict(flat, nested) is True  # different values, same target

    def test_repair_replays_identically_on_a_fresh_copy(self):
        base = _subgraph_workflow()
        applied, op = workflow_ops.set_widget(copy.deepcopy(base), _graph(), 57, "seed", 7)
        replayed = workflow_ops.apply_op(copy.deepcopy(base), op, _graph())
        for w in (applied, replayed):
            w.pop("_applied_ops", None)
            w.pop("_applied_op_digests", None)
            w.pop("_widget_stamps", None)
        assert json.dumps(replayed, sort_keys=True) == json.dumps(applied, sort_keys=True)

    def test_slots_and_set_widget_agree(self, patched_graph, monkeypatch, tmp_path, capsys):
        """The self-consistency the bug broke: every flat address `slots` emits
        for the subgraph instance is accepted by set-widget — before the repair
        (the legacy entries are advertised where the frontend will show them)
        and after it (they are ordinary promoted widgets)."""
        # slots resolves its graph via workflow.py's _get_graph; set-widget via
        # workflow_edit.py's. patched_graph covers the latter; patch the former too.
        monkeypatch.setattr(workflow_cmd, "_get_graph", lambda *a, **kw: _graph())
        path = _write(tmp_path, _subgraph_workflow())
        slots_env = _run(["slots", str(path)], capsys)
        by_addr = {s["address"]: s for s in slots_env["data"]["slots"]}
        addrs = [a for a in by_addr if a.startswith("57.")]
        assert addrs, slots_env  # the instance's promoted inputs are advertised flat
        assert by_addr["57.text"]["current_value"] == "old prompt"
        assert "57/27.text" not in by_addr  # the interior behind a promotion is not advertised
        for addr in ("57.text", "57.seed", "57.steps"):
            assert addr in addrs
            env = _run(["set-widget", str(path), addr, "3" if addr != "57.text" else "x"], capsys)
            assert env["ok"] is True, (addr, env)
        slots_env = _run(["slots", str(path)], capsys)
        after = {s["address"]: s for s in slots_env["data"]["slots"]}
        assert after["57.text"]["current_value"] == "x" and after["57.seed"]["current_value"] == 3

    def test_declared_unlinked_socket_collides_with_the_repair(self, patched_graph, tmp_path, capsys):
        """The shape this fixture USED to have: `text` declared as a subgraph
        input nobody links, plus the legacy `['27','text']` entry. The frontend's
        migration keeps the dangling socket and mints `text_1` for the widget
        (``nextUniqueName``); addressing `57.text` still reaches the widget —
        by its legacy source-widget name — and reports the redirect."""
        wf = _subgraph_workflow()
        wf["definitions"]["subgraphs"][0]["inputs"] = [{"name": "text", "type": "STRING"}]
        path = _write(tmp_path, wf)
        env = _run(["set-widget", str(path), "57.text", "a cat"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["widget"] == "text_1" and op["redirected_from"] == "57.text"
        saved = json.loads(path.read_text())
        assert [i["name"] for i in saved["definitions"]["subgraphs"][0]["inputs"]] == [
            "text",
            "text_1",
            "seed",
            "steps",
        ]
        assert _instance(saved)["widgets_values"] == ["a cat", 42, 20]

    def test_unknown_promoted_input_errors_cleanly(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57.nope", "1"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"
        assert "not found on subgraph node 57" in env["error"]["message"]

    def test_type_mismatch_on_promoted_int_rejected(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "57.seed", '"notanumber"'], capsys)
        assert env["ok"] is False
        # unchanged on disk (edit rejected before write — and before any repair).
        wf = json.loads(path.read_text())
        assert wf == _subgraph_workflow()

    def test_top_level_edit_still_works_with_subgraphs_present(self, patched_graph, tmp_path, capsys):
        """A plain top-level node in a workflow that also contains subgraphs is
        still edited directly (no regression)."""
        path = _write(tmp_path, _subgraph_workflow())
        env = _run(["set-widget", str(path), "9.width", "768"], capsys)
        assert env["ok"] is True, env
        assert "path" not in env["data"]["op"]  # direct top-level op, not a subgraph op
        wf = json.loads(path.read_text())
        node9 = next(n for n in wf["nodes"] if n["id"] == 9)
        assert node9["widgets_values"][0] == 768


# ---------------------------------------------------------------------------
# connect
# ---------------------------------------------------------------------------


class TestConnect:
    def test_connects_and_wires_slots(self, patched_graph, tmp_path, capsys):
        wf = _base_workflow()
        path = _write(tmp_path, wf)
        # add a VAEDecode then connect KSampler.LATENT -> VAEDecode.samples
        add = _run(["add-node", str(path), "VAEDecode"], capsys)
        vae_id = add["data"]["op"]["node_id"]
        env = _run(["connect", str(path), "3.LATENT", f"{vae_id}.samples"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["op"] == "connect"
        link_id = op["link_id"]
        on_disk = json.loads(path.read_text())
        link = next(ln for ln in on_disk["links"] if ln[0] == link_id)
        assert link[1] == 3 and link[3] == vae_id  # from KSampler -> to VAEDecode
        vae = next(n for n in on_disk["nodes"] if n["id"] == vae_id)
        samples = next(i for i in vae["inputs"] if i["name"] == "samples")
        assert samples["link"] == link_id

    def test_disconnect_removes_link_and_both_endpoint_references(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["disconnect", str(path), "3.latent_image"], capsys)
        assert env["ok"] is True, env
        expected = {
            "op": "disconnect",
            "link_id": 1,
            "to_node": 3,
            "to_slot": 3,
        }
        assert expected.items() <= env["data"]["op"].items()
        on_disk = json.loads(path.read_text())
        assert on_disk["links"] == []
        sampler = next(n for n in on_disk["nodes"] if n["id"] == 3)
        source = next(n for n in on_disk["nodes"] if n["id"] == 7)
        assert sampler["inputs"][3]["link"] is None
        assert source["outputs"][0]["links"] == []

    def test_disconnect_rejects_an_empty_input(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["disconnect", str(path), "3.model"], capsys)
        assert env["ok"] is False
        assert "not connected" in env["error"]["message"]
        assert json.loads(path.read_text()) == _base_workflow()

    def test_autogrow_input_grows_a_slot_per_connection(self, patched_graph, tmp_path, capsys):
        """COMFY_AUTOGROW inputs (BatchImagesNode.images) grow images.image0/1… — the
        assembly wiring the CRDT/apply path needs for video."""
        path = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})
        a = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        b = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        batch = _run(["add-node", str(path), "BatchImagesNode"], capsys)["data"]["op"]["node_id"]
        e1 = _run(["connect", str(path), f"{a}.IMAGE", f"{batch}.images"], capsys)
        e2 = _run(["connect", str(path), f"{b}.IMAGE", f"{batch}.images"], capsys)
        assert e1["ok"] and e2["ok"], (e1, e2)
        assert e1["data"]["op"]["grow"]["name"] == "images.image0"
        assert e2["data"]["op"]["grow"]["name"] == "images.image1"
        bn = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == batch)
        grown = [i for i in bn["inputs"] if i["name"].startswith("images.image")]
        assert {i["name"] for i in grown} == {"images.image0", "images.image1"}
        assert all(i["link"] is not None and i["type"] == "IMAGE" for i in grown)

    def test_disconnect_preserves_dynamic_input_identity(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _autogrow_workflow())
        connected = _run(["connect", str(path), "20.IMAGE", "10.images"], capsys)
        grow_id = connected["data"]["op"]["link_id"]

        disconnected = _run(["disconnect", str(path), "10.images.image0"], capsys)

        assert disconnected["ok"] is True, disconnected
        assert disconnected["data"]["op"]["grow_id"] == grow_id

    def test_disconnect_preserves_widget_converted_input_identity(self, patched_graph):
        wf = _base_workflow()
        sampler = next(n for n in wf["nodes"] if n["id"] == 3)
        sampler["inputs"].append(
            {
                "name": "cfg",
                "type": "FLOAT",
                "link": 41,
                "widget": {"name": "cfg"},
                "grow_id": 41,
            }
        )
        wf["links"].append([41, 7, 0, 3, len(sampler["inputs"]) - 1, "FLOAT"])

        updated, op = workflow_ops.disconnect(wf, patched_graph, 3, "cfg")

        assert op["grow_id"] == 41
        assert all(link[0] != 41 for link in updated["links"])

    def test_autogrow_rejects_malformed_slot_targets(self, patched_graph, tmp_path, capsys):
        """A dotted autogrow target that is not the next sequential slot — an index gap
        (images.image2), a doubled prefix (images.images.image0), a stray element
        (images.foo), or a trailing dot — is rejected with the fix, not silently grown
        into a key the server cannot map. Regression: connects that mis-addressed
        autogrow slots made the CLI grow bogus inputs that failed only at submit time."""
        path = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})
        src = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        batch = _run(["add-node", str(path), "BatchImagesNode"], capsys)["data"]["op"]["node_id"]

        for bad in ("images.image2", "images.images.image0", "images.foo", "images."):
            env = _run(["connect", str(path), f"{src}.IMAGE", f"{batch}.{bad}"], capsys)
            assert env["ok"] is False, (bad, env)
            assert env["error"]["code"] == "workflow_edit_invalid", (bad, env)
            # Actionable: names the base and the exact next free key to use instead.
            assert "images.image0" in env["error"]["message"], (bad, env)
            # And the bogus target is never minted onto the node.
            bn = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == batch)
            assert not any(i["name"] == bad for i in bn["inputs"]), (bad, bn["inputs"])

    def test_autogrow_accepts_the_exact_next_slot_key(self, patched_graph, tmp_path, capsys):
        """The bare base auto-appends, and the EXACT next sequential key is also accepted,
        so an agent addressing images.image0 then images.image1 still wires cleanly."""
        path = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})
        a = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        b = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        batch = _run(["add-node", str(path), "BatchImagesNode"], capsys)["data"]["op"]["node_id"]
        e1 = _run(["connect", str(path), f"{a}.IMAGE", f"{batch}.images.image0"], capsys)  # exact next
        assert e1["ok"] is True, e1
        assert e1["data"]["op"]["grow"]["name"] == "images.image0"
        e2 = _run(["connect", str(path), f"{b}.IMAGE", f"{batch}.images.image1"], capsys)  # exact next
        assert e2["ok"] is True, e2
        assert e2["data"]["op"]["grow"]["name"] == "images.image1"

    def test_autogrow_accepts_bare_element_names(self, patched_graph, tmp_path, capsys):
        """A bare element name (`image0`, `image1` — no `images.` prefix) is the guess
        agents make on classic batch nodes, and was the top alpha workflow-edit
        failure. The canonical next element grows; a non-next element is rejected
        with an error that names the base and the exact next free key."""
        path = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})
        a = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        b = _run(["add-node", str(path), "VAEDecode"], capsys)["data"]["op"]["node_id"]
        batch = _run(["add-node", str(path), "BatchImagesNode"], capsys)["data"]["op"]["node_id"]

        # 1-indexed first guess (`image1` on an empty base) is rejected, and the
        # error teaches both recovery paths.
        env = _run(["connect", str(path), f"{a}.IMAGE", f"{batch}.image1"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "workflow_edit_invalid", env
        assert "images.image0" in env["error"]["message"], env
        assert "'images'" in env["error"]["message"], env

        # 0-indexed sequential guesses just work.
        e0 = _run(["connect", str(path), f"{a}.IMAGE", f"{batch}.image0"], capsys)
        assert e0["ok"] is True, e0
        assert e0["data"]["op"]["grow"]["name"] == "images.image0"
        e1 = _run(["connect", str(path), f"{b}.IMAGE", f"{batch}.image1"], capsys)
        assert e1["ok"] is True, e1
        assert e1["data"]["op"]["grow"]["name"] == "images.image1"

        # A name unrelated to any autogrow element still gets the generic error.
        env = _run(["connect", str(path), f"{a}.IMAGE", f"{batch}.frames3"], capsys)
        assert env["ok"] is False and "not found" in env["error"]["message"], env

    def test_connect_converts_widget_to_input(self, patched_graph, tmp_path, capsys):
        """connect onto a widget-backed input (KSampler.cfg) converts it to a link;
        widgets_values stays intact and the converter uses the link (fps-style wiring)."""
        path = _write(tmp_path, _base_workflow())  # KSampler id 3, widgets len 7
        src = _run(["add-node", str(path), "PrimitiveFloat"], capsys)["data"]["op"]["node_id"]
        env = _run(["connect", str(path), f"{src}.FLOAT", "3.cfg"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["op"]["grow"] == {"name": "cfg", "type": "FLOAT", "widget": "cfg"}
        wf = json.loads(path.read_text())
        ks = next(n for n in wf["nodes"] if n["id"] == 3)
        cfg_in = next(i for i in ks["inputs"] if i["name"] == "cfg")
        assert cfg_in["link"] is not None and cfg_in["widget"] == {"name": "cfg"}
        assert len(ks["widgets_values"]) == 7  # value kept → positional alignment holds

        from comfy_cli.workflow_to_api import convert_ui_to_api

        api = convert_ui_to_api(wf, _object_info())
        assert api["3"]["inputs"]["cfg"] == [str(src), 0]  # cfg is a link now
        assert api["3"]["inputs"]["steps"] == 20  # other widgets still aligned

    def test_type_mismatch_rejected(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        add = _run(["add-node", str(path), "VAEDecode"], capsys)
        vae_id = add["data"]["op"]["node_id"]
        # KSampler LATENT output cannot feed a VAE-typed input.
        env = _run(["connect", str(path), "3.LATENT", f"{vae_id}.vae"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"

    def test_replacing_input_link_scrubs_the_old_one(self, patched_graph, tmp_path, capsys):
        """Re-wiring an occupied input must retire the previous link, not orphan it."""
        path = _write(tmp_path, _base_workflow())
        # KSampler.latent_image already holds link 1 (from EmptyLatentImage 7).
        add = _run(["add-node", str(path), "EmptyLatentImage"], capsys)
        new_src = add["data"]["op"]["node_id"]
        env = _run(["connect", str(path), f"{new_src}.LATENT", "3.latent_image"], capsys)
        assert env["ok"] is True, env
        new_link = env["data"]["op"]["link_id"]
        wf = json.loads(path.read_text())
        # old link 1 is gone entirely; only the new link references latent_image
        assert all(ln[0] != 1 for ln in wf["links"])
        ks = next(n for n in wf["nodes"] if n["id"] == 3)
        assert next(i for i in ks["inputs"] if i["name"] == "latent_image")["link"] == new_link
        # old source's out-links no longer carry the retired link
        old_src = next(n for n in wf["nodes"] if n["id"] == 7)
        assert 1 not in (old_src["outputs"][0]["links"] or [])

    def test_inputcount_family_bare_key_grows_and_bumps_count(self):
        """kijai ``inputcount`` family (ImageBatchMulti et al.): bare 1-based
        ``image_3`` IS the correct wire address (unlike autogrow's dotted
        ``base.elemN``) — agents send exactly this and the CLI used to wrongly
        refuse it. Growing the slot must ALSO bump the ``inputcount`` widget
        to N, or the node never reads the new slot at runtime. Detection
        signal pinned against ImageBatchMulti's real object_info entry (see
        ``_object_info_with_inputcount``): a required INT ``inputcount``
        widget plus a ``{elem}_1`` sibling input."""
        g = _graph_with_inputcount()
        wf = _inputcount_workflow(existing=2)  # image_1, image_2 already wired
        wf, op = workflow_ops.connect(wf, g, 23, "IMAGE", 20, "image_3", actor="a")
        assert op["grow"]["name"] == "image_3"
        node = next(n for n in wf["nodes"] if n["id"] == 20)
        assert any(i["name"] == "image_3" and i["link"] is not None for i in node["inputs"])
        idx = g.widget_order("ImageBatchMulti").index("inputcount")
        assert node["widgets_values"][idx] == 3

    def test_inputcount_family_out_of_sequence_rejected_with_next_key(self):
        """Skipping ahead (``image_5`` when only 2 slots exist) is rejected
        with the guided next-free-key error, mirroring autogrow's
        out-of-sequence guidance — never a silent/bogus grow."""
        g = _graph_with_inputcount()
        wf = _inputcount_workflow(existing=2)
        with pytest.raises(ValueError, match="image_3"):
            workflow_ops.connect(wf, g, 23, "IMAGE", 20, "image_5", actor="a")
        node = next(n for n in wf["nodes"] if n["id"] == 20)
        assert not any(i["name"] == "image_5" for i in node["inputs"])

    def test_inputcount_family_concurrent_connects_stay_bare_and_converge(self):
        """Two concurrent connects both minted against the same next slot
        (``image_3``) must both survive (no clobber, mirroring autogrow's P9
        commutativity) — and the loser's collision-resolved name MUST stay a
        bare inputcount key (``image_4``), never autogrow's dotted
        ``base.elemN`` fallback, which the server can't map. The inputcount
        widget bump uses each op's mint-time-planned value (not one re-derived
        from its post-collision slot number) specifically so the two apply
        orders converge to the SAME final value — a value derived from the
        renamed slot would make the winning stamp carry different values in
        each order and break convergence (P9)."""
        g = _graph_with_inputcount()
        base = _inputcount_workflow(existing=2)
        extra_src_id = base["last_node_id"]  # the unwired VAEDecode _inputcount_workflow adds
        base["nodes"].append(
            {
                "id": extra_src_id + 1,
                "type": "VAEDecode",
                "pos": [0, 999],
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                "widgets_values": [],
            }
        )
        _, op1 = workflow_ops.connect(copy.deepcopy(base), g, extra_src_id, "IMAGE", 20, "image_3", actor="a")
        _, op2 = workflow_ops.connect(copy.deepcopy(base), g, extra_src_id + 1, "IMAGE", 20, "image_3", actor="b")
        ab = workflow_ops.apply_op(workflow_ops.apply_op(copy.deepcopy(base), op1, g), op2, g)
        ba = workflow_ops.apply_op(workflow_ops.apply_op(copy.deepcopy(base), op2, g), op1, g)
        idx = g.widget_order("ImageBatchMulti").index("inputcount")
        for out in (ab, ba):
            node = next(n for n in out["nodes"] if n["id"] == 20)
            names = {i["name"] for i in node["inputs"]}
            assert names == {"image_1", "image_2", "image_3", "image_4"}, names  # both survive, bare
            assert not any("." in n for n in names)  # never the dotted autogrow fallback
            assert node["widgets_values"][idx] == 3  # each op planned 3 at mint time
        assert workflow_ops.canonical(ab) == workflow_ops.canonical(ba)

    def test_non_family_unknown_input_error_unchanged(self):
        """A non-family node (BatchImagesNode, autogrow-typed but NOT in the
        inputcount family) keeps the exact generic not-found error text for a
        key that matches neither autogrow nor inputcount shapes."""
        g = _graph()
        wf = _autogrow_workflow()
        with pytest.raises(ValueError, match="not found on node"):
            workflow_ops.connect(wf, g, 20, "IMAGE", 10, "bogus_7", actor="a")


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_deletes_node_and_incident_links(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["delete-node", str(path), "7"], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["op"] == "delete_node"
        assert op["node_id"] == 7
        on_disk = json.loads(path.read_text())
        assert all(n["id"] != 7 for n in on_disk["nodes"])
        # link 1 (7 -> 3) must be gone, and KSampler.latent_image cleared
        assert all(ln[1] != 7 and ln[3] != 7 for ln in on_disk["links"])
        ks = next(n for n in on_disk["nodes"] if n["id"] == 3)
        latent = next(i for i in ks["inputs"] if i["name"] == "latent_image")
        assert latent["link"] is None

    def test_nested_subgraph_address_missing_interior_node_errors(self, patched_graph, tmp_path, capsys):
        # A nested address into a graph with no such subgraph/interior node fails
        # cleanly (the top-level workflow here has no subgraph instance 10).
        path = _write(tmp_path, _base_workflow())
        env = _run(["set-widget", str(path), "10/9.prompt", "x"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"

    def test_success_and_error_envelopes_name_the_same_command(self, patched_graph, tmp_path, capsys):
        """Both envelopes must say ``workflow delete-node`` — the invoked command.

        Regression: the success path passed ``"workflow delete"`` to ``_finish``
        while the error path fell back to ``renderer.command``, so the two
        envelopes disagreed and the success one named a DIFFERENT, real command
        (the cloud/local CRUD ``comfy workflow delete``). Because that name is
        itself registered in ``COMMAND_SCHEMAS``, the discovery ratchet stayed
        green while agents were routed to the wrong command and schema — a name
        that only looked registered.
        """
        ok = _run(["delete-node", str(_write(tmp_path, _base_workflow(), "ok.json")), "7"], capsys)
        err = _run(["delete-node", str(_write(tmp_path, _base_workflow(), "err.json")), "999"], capsys)
        assert ok["ok"] is True, ok
        assert err["ok"] is False, err
        assert ok["command"] == "workflow delete-node"
        assert err["command"] == "workflow delete-node"
        assert ok["command"] == err["command"]

    def test_delete_node_command_name_resolves_to_a_registered_schema(self):
        """The emitted name must be the registered one, not a near-miss sibling."""
        from comfy_cli.discovery import COMMAND_SCHEMAS

        assert COMMAND_SCHEMAS["comfy workflow delete-node"] == "workflow"


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


class TestClear:
    def test_clear_empties_graph_but_preserves_id_counters(self):
        g = _graph()
        wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        wf, _ = workflow_ops.add_node(wf, g, "KSampler")
        wf, _ = workflow_ops.add_node(wf, g, "KSampler")
        wf["groups"] = [{"title": "g"}]
        last_node = wf["last_node_id"]
        wf, op = workflow_ops.clear(wf)
        assert wf["nodes"] == [] and wf["links"] == [] and wf["groups"] == []
        assert wf["last_node_id"] == last_node  # ids stay monotonic across a clear
        assert op["op"] == "clear"

    def test_clear_op_replays_idempotently(self):
        g = _graph()
        wf = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        wf, _ = workflow_ops.add_node(wf, g, "KSampler")
        cleared, op = workflow_ops.clear(copy.deepcopy(wf))
        replay = workflow_ops.apply_op(copy.deepcopy(wf), op, g)
        replay = workflow_ops.apply_op(replay, op, g)  # second apply is a no-op
        assert replay["nodes"] == cleared["nodes"] == []

    def test_clear_cmd_empties_workflow_and_emits_op(self, patched_graph, tmp_path, capsys):
        wf = _base_workflow()
        wf["groups"] = [{"title": "g"}]
        path = _write(tmp_path, wf)
        env = _run(["clear", str(path)], capsys)
        assert env["ok"] is True, env
        op = env["data"]["op"]
        assert op["op"] == "clear"
        on_disk = json.loads(path.read_text())
        assert on_disk["nodes"] == [] and on_disk["links"] == [] and on_disk["groups"] == []

    # `generate --emit-workflow` can leave an API-format draft in a tab's
    # scratch file; `apply_ops` then `clear_canvas` both failed
    # `workflow_not_frontend_format`, leaving the tab unusable. Clearing
    # discards the content, so its format cannot be a reason to refuse — the
    # empty document that results is frontend-format regardless.
    _API_DRAFT = {
        "1": {"class_type": "GeminiImageNode", "inputs": {"prompt": "a fox", "seed": 1}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "generate"}},
    }

    def test_clear_accepts_an_api_format_draft(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, self._API_DRAFT)
        env = _run(["clear", str(path)], capsys)
        assert env["ok"] is True, env
        assert env["data"]["op"]["op"] == "clear"
        on_disk = json.loads(path.read_text())
        assert on_disk["nodes"] == [] and on_disk["links"] == [] and on_disk["groups"] == []
        # The API-format node entries are gone: the file is an editable
        # frontend document now, so the next add-node/apply succeeds.
        assert "1" not in on_disk and "2" not in on_disk
        env = _run(["add-node", str(path), "KSampler"], capsys)
        assert env["ok"] is True, env

    def test_reset_doc_accepts_an_api_format_draft(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, self._API_DRAFT)
        env = _run(["reset-doc", str(path), "--confirm"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["op"]["op"] == "reset_doc"
        on_disk = json.loads(path.read_text())
        assert on_disk["nodes"] == [] and on_disk["links"] == []
        assert on_disk["last_node_id"] == 0 and on_disk["last_link_id"] == 0
        assert "1" not in on_disk and "2" not in on_disk

    def test_clear_still_refuses_a_non_workflow_document(self, patched_graph, tmp_path, capsys):
        """Accepting either format is not accepting anything: a JSON list is
        not a workflow of either kind."""
        path = tmp_path / "w.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        env = _run(["clear", str(path)], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_not_frontend_format"


# ---------------------------------------------------------------------------
# invariant: the edit surface operates on UI (frontend) format ONLY
# (API format is a throwaway produced only at `run`)
# ---------------------------------------------------------------------------


class TestUiFormatOnly:
    _API = {"3": {"class_type": "KSampler", "inputs": {}}}  # API format: dict keyed by ids

    def test_add_node_rejects_api_format(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, self._API)
        env = _run(["add-node", str(path), "VAEDecode"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_not_frontend_format"

    def test_apply_rejects_api_format(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, self._API)
        ops = tmp_path / "ops.json"
        ops.write_text("[]", encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(ops)], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_not_frontend_format"

    def test_set_widget_rejects_api_format(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, self._API)
        env = _run(["set-widget", str(path), "3.steps", "20"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_not_frontend_format"


# ---------------------------------------------------------------------------
# ls-nodes
# ---------------------------------------------------------------------------


class TestLsNodes:
    def test_lists_nodes(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["ls-nodes", str(path)], capsys)
        assert env["ok"] is True
        ids = {n["id"] for n in env["data"]["nodes"]}
        assert ids == {3, 7}
        types = {n["type"] for n in env["data"]["nodes"]}
        assert types == {"KSampler", "EmptyLatentImage"}

    def test_pretty_table_surfaces_node_state(self, patched_graph, tmp_path, capsys):
        workflow = _base_workflow()
        workflow["nodes"][0]["mode"] = 4
        workflow["nodes"].append({"id": 20, "type": "Reroute", "inputs": [], "outputs": []})
        path = _write(tmp_path, workflow)

        out, _err, result = _invoke_raw(["ls-nodes", str(path)], capsys, _force_pretty_renderer)

        assert result.exit_code == 0
        assert "state" in out
        assert "bypass" in out
        assert "ui-only" in out

    def test_pretty_table_treats_workflow_cells_as_literal_text(self, patched_graph, tmp_path, capsys):
        workflow = _base_workflow()
        workflow["nodes"][0].update({"id": "[link=https://example.test]3[/link]", "type": "[fp16]", "title": "[/]"})
        path = _write(tmp_path, workflow)

        out, _err, result = _invoke_raw(["ls-nodes", str(path)], capsys, _force_pretty_renderer)

        assert result.exit_code == 0
        assert "[link=https://example.test]3[/link]" in out
        assert "[fp16]" in out
        assert "[/]" in out


# ---------------------------------------------------------------------------
# apply — batch with aliases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["add-node", "apply"])
@pytest.mark.parametrize("parked", [None, [-8000, 0], [0, 20000]], ids=["control", "far-left", "far-below"])
def test_unwired_turns_follow_addition_order(command, parked, patched_graph, tmp_path, capsys, monkeypatch):
    workflow = {
        "nodes": [{"id": i + 1, "type": "Note", "pos": [i * 450, 0], "size": [300, 260]} for i in range(5)],
        "links": [],
        "last_node_id": 5,
        "last_link_id": 0,
    }
    if parked is not None:
        workflow["nodes"].insert(0, {"id": 6, "type": "Note", "pos": parked, "size": [210, 100]})
        workflow["last_node_id"] = 6
    path = _write(tmp_path, workflow)
    draws = iter(range(9_000, 8_982, -1))
    monkeypatch.setattr(workflow_ops.random, "getrandbits", lambda bits: next(draws))
    if command == "apply":
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(
            json.dumps(
                [
                    {"op": "add_node", "class_type": "CheckpointLoaderSimple", "as": "loader"},
                    {"op": "add_node", "class_type": "CLIPTextEncode", "as": "encoder"},
                    {"op": "connect", "from": "loader.CLIP", "to": "encoder.clip"},
                ]
            ),
            encoding="utf-8",
        )
        args = ["apply", str(path), "--ops", str(ops_path)]
    else:
        args = ["add-node", str(path), "CheckpointLoaderSimple"]

    turns = []
    for _ in range(6):
        result = _run(args, capsys)
        assert result["ok"], result
        saved = json.loads(path.read_text())
        old_nodes = workflow["nodes"]
        assert saved["nodes"][: len(old_nodes)] == old_nodes
        turns.append(saved["nodes"][len(old_nodes)]["pos"])
        workflow = saved

    # Follow the previous piece across each row, then wrap when the batch no longer fits.
    if command == "apply":
        assert turns == [[0, 330], [830, 330], [0, 636], [830, 636], [0, 942], [830, 942]]
    else:
        assert turns == [[x, 330] for x in range(0, 2100, 350)]


def test_unwired_batch_clears_a_dense_column(patched_graph, tmp_path, capsys):
    workflow = {
        "nodes": [{"id": i + 1, "type": "Note", "pos": [290, 50 + 300 * i], "size": [700, 270]} for i in range(1001)]
        + [{"id": 1002, "type": "Note", "pos": [0, 0], "size": [210, 10]}],
        "links": [],
        "last_node_id": 1002,
        "last_link_id": 0,
    }
    path = _write(tmp_path, workflow)
    ops_path = tmp_path / "ops.json"
    ops_path.write_text(
        json.dumps(
            [
                {"op": "add_node", "class_type": "CheckpointLoaderSimple", "as": "loader"},
                {"op": "add_node", "class_type": "CLIPTextEncode", "as": "encoder"},
                {"op": "connect", "from": "loader.CLIP", "to": "encoder.clip"},
                {"op": "add_node", "class_type": "Note", "at": [290, 300360]},
            ]
        ),
        encoding="utf-8",
    )

    result = _run(["apply", str(path), "--ops", str(ops_path)], capsys)
    assert result["ok"], result
    saved = json.loads(path.read_text())["nodes"]
    assert saved[:1002] == workflow["nodes"]
    loader, encoder, pinned = saved[1002:]
    assert pinned["pos"] == [290, 300360]
    assert loader["pos"][0] == 290
    assert encoder["pos"][0] - loader["pos"][0] == 350
    assert encoder["pos"][1] == loader["pos"][1]
    assert loader["pos"][1] - 30 >= pinned["pos"][1] + pinned["size"][1] + 10


class TestApplyBatch:
    def _empty(self, tmp_path):
        return _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})

    def test_builds_graph_in_one_pass_with_aliases(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        specs = [
            {"op": "add_node", "class_type": "CheckpointLoaderSimple", "as": "ckpt"},
            {"op": "add_node", "class_type": "CLIPTextEncode", "as": "pos"},
            {"op": "add_node", "class_type": "KSampler", "as": "ks"},
            {"op": "add_node", "class_type": "EmptyLatentImage", "as": "lat"},
            {"op": "connect", "from": "ckpt.MODEL", "to": "ks.model"},
            {"op": "connect", "from": "ckpt.CLIP", "to": "pos.clip"},
            {"op": "connect", "from": "pos.CONDITIONING", "to": "ks.positive"},
            {"op": "connect", "from": "lat.LATENT", "to": "ks.latent_image"},
            {"op": "set_widget", "node": "pos", "widget": "text", "value": "a cat"},
            {"op": "set_widget", "node": "ks", "widget": "steps", "value": 30},
        ]
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(json.dumps(specs), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(ops_path)], capsys)
        assert env["ok"] is True, env
        assert env["data"]["count"] == 10
        assert set(env["data"]["aliases"]) == {"ckpt", "pos", "ks", "lat"}
        # the aliased KSampler really got wired
        from comfy_cli.workflow_to_api import convert_ui_to_api

        api = convert_ui_to_api(json.loads(path.read_text()), _object_info())
        ks_id = str(env["data"]["aliases"]["ks"])
        assert ks_id in api
        assert api[ks_id]["inputs"]["model"][0] == str(env["data"]["aliases"]["ckpt"])

    def test_batch_is_atomic_on_failure(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        before = path.read_text()
        specs = [
            {"op": "add_node", "class_type": "KSampler", "as": "ks"},
            {"op": "add_node", "class_type": "NoSuchNode"},  # fails
        ]
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(json.dumps(specs), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(ops_path)], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"
        assert path.read_text() == before, "failed batch must not write a partial graph"

    def test_deferred_op_batch_is_not_persisted_locally(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        before = path.read_text()
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(
            json.dumps(
                [{"op": "define_subgraph", "subgraph_definition": {"id": "12345678-1234-4123-8123-123456789abc"}}]
            )
        )

        env = _run(["apply", str(path), "--ops", str(ops_path)], capsys)

        assert env["ok"] is False
        assert "deferred operation" in env["error"]["message"]
        assert path.read_text() == before

    def test_typed_batch_failure_keeps_summary_receipt(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        before = path.read_text()
        specs = [
            {
                "op": "set_widget",
                "node": 3,
                "widget": "sampler_name",
                "value": "totally_made_up",
            }
        ]
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(json.dumps(specs), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(ops_path), "--ack", "summary"], capsys)

        assert env["ok"] is False
        error = env["error"]
        assert error["code"] == "unknown_enum_value"
        assert error["message"].startswith("batch failed: ")
        assert error["details"]["value"] == "totally_made_up"
        assert error["details"]["failed"] == {
            "index": 0,
            "op": "set_widget",
            "code": "unknown_enum_value",
        }
        assert error["details"]["applied_count"] == 0
        assert "retry the whole batch" in error["hint"]
        assert path.read_text() == before

    def test_typed_error_details_are_strict_json_safe(self):
        finding = workflow_ops.FatalFindingError(
            {"code": "unknown_enum_value", "message": "bad value", "value": float("inf")}
        )
        assert workflow_edit._json_safe_evidence(finding.finding)["value"] == "inf"

    def test_duplicate_alias_is_rejected(self, patched_graph, tmp_path, capsys):
        """A repeated `as` name would silently clobber the earlier node — reject it."""
        path = self._empty(tmp_path)
        before = path.read_text()
        specs = [
            {"op": "add_node", "class_type": "KSampler", "as": "ks"},
            {"op": "add_node", "class_type": "KSampler", "as": "ks"},  # duplicate alias
        ]
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(json.dumps(specs), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(ops_path)], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"
        assert "ks" in env["error"]["message"] and "already defined" in env["error"]["message"]
        assert path.read_text() == before

    def test_missing_field_names_the_spec(self, patched_graph, tmp_path, capsys):
        """A bare KeyError becomes an actionable `spec #i (...) is missing ...`."""
        path = self._empty(tmp_path)
        specs = [{"op": "add_node", "class_type": "KSampler", "as": "ks"}, {"op": "set_widget", "node": "ks"}]
        ops_path = tmp_path / "ops.json"
        ops_path.write_text(json.dumps(specs), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(ops_path)], capsys)
        assert env["ok"] is False
        assert "spec #1" in env["error"]["message"] and "missing required field" in env["error"]["message"]

    def test_apply_specs_batch_has_no_stacked_nodes(self):
        """apply_specs must layout-assign positions for a batch of add_nodes
        that don't specify `at`, so they don't all land stacked at the origin."""
        wf: dict = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        specs = [
            {"op": "add_node", "class_type": "KSampler", "as": "a"},
            {"op": "add_node", "class_type": "KSampler", "as": "b"},
            {"op": "add_node", "class_type": "KSampler", "as": "c"},
        ]
        wf, ops, _ = workflow_ops.apply_specs(wf, _graph(), specs)
        positions = [tuple(n["pos"]) for n in wf["nodes"]]
        assert len(set(positions)) == len(positions)
        assert (0, 0) not in positions

    def test_apply_specs_unwired_placement_does_not_depend_on_id_order(self, monkeypatch):
        """PR #1220 review (KishoreBot): ``mint_id`` is random, so the highest id is not
        the newest node. Six unwired two-node turns must land in the same places whether
        the minted ids ascend or descend; with descending ids turn 1 holds the maximum
        forever, and an id-keyed anchor stacked every later turn under it."""

        def turns(ids):
            it = iter(ids)
            monkeypatch.setattr(workflow_ops, "mint_id", lambda: next(it))
            wf: dict = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
            for _ in range(6):
                specs = [
                    {"op": "add_node", "class_type": "KSampler", "as": "a"},
                    {"op": "add_node", "class_type": "KSampler", "as": "b"},
                ]
                wf, _, _ = workflow_ops.apply_specs(wf, _graph(), specs)
            return wf["nodes"]

        up = turns(range(2**52, 2**53, 7919))
        down = turns(range(2**53, 2**52, -7919))
        assert [n["id"] for n in down] == sorted((n["id"] for n in down), reverse=True)
        assert [n["pos"] for n in down] == [n["pos"] for n in up]
        assert len({tuple(n["pos"]) for n in down}) == len(down)

    def test_apply_specs_unwired_batches_wrap_into_rows(self):
        """#1225: two unconnected nodes per turn used to stack in a column, and the next
        turn anchored on the lower one, so six turns stepped diagonally. A batch with no
        wiring now sits in a row, and repeated turns wrap at the row width."""
        wf: dict = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        for _ in range(6):
            specs = [
                {"op": "add_node", "class_type": "KSampler", "as": "a"},
                {"op": "add_node", "class_type": "KSampler", "as": "b"},
            ]
            wf, _, _ = workflow_ops.apply_specs(wf, _graph(), specs)
        nodes = wf["nodes"]
        # Each batch's two nodes share a row.
        for i in range(0, len(nodes), 2):
            assert nodes[i]["pos"][1] == nodes[i + 1]["pos"][1]
            assert nodes[i]["pos"][0] < nodes[i + 1]["pos"][0]
        left = min(n["pos"][0] for n in nodes)
        right = max(n["pos"][0] + n["size"][0] for n in nodes)
        assert right - left <= layout._WRAP_W
        assert len({n["pos"][1] for n in nodes}) >= 2  # wrapped, not one ribbon
        rects = [layout.occupied(n["pos"], n["size"]) for n in nodes]
        assert not any(layout._overlaps(a, b, 0) for i, a in enumerate(rects) for b in rects[i + 1 :])

    def test_apply_specs_preserves_typed_catalog_refusal(self):
        workflow = _base_workflow()
        before = json.loads(json.dumps(workflow))

        with pytest.raises(workflow_ops.FatalFindingError) as exc:
            workflow_ops.apply_specs(
                workflow,
                _graph(),
                [{"op": "set_widget", "node": 3, "widget": "sampler_name", "value": "totally_made_up"}],
            )

        assert exc.value.finding["code"] == "unknown_enum_value"
        assert exc.value.finding["value"] == "totally_made_up"
        assert "No changes were applied" in exc.value.finding["message"]
        assert exc.value.spec_index == 0
        assert exc.value.spec_op == "set_widget"
        assert exc.value.applied_count == 0
        assert workflow == before


# ---------------------------------------------------------------------------
# dynamic combo (COMFY_DYNAMICCOMBO_V3) — set_widget on model + model.resolution
# ---------------------------------------------------------------------------


class TestDynamicCombo:
    def test_add_node_fills_dynamiccombo_defaults(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})
        nid = _run(["add-node", str(path), "KlingFLFTest"], capsys)["data"]["op"]["node_id"]
        g = _graph()
        node = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == nid)
        wv = node["widgets_values"]
        # Index against the node's ACTUAL values: `widget_order` is value-
        # independent (selector only), so a dynamic combo's sub-inputs only
        # appear once the selection is known.
        order = g.widget_order_for_node("KlingFLFTest", wv)
        assert "model" in order and "model.resolution" in order
        assert wv[order.index("model")] == "kling-v3"  # first key
        assert wv[order.index("model.resolution")] == "1080p"  # sub default

    def test_set_widget_dynamiccombo_selector_and_sub(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})
        nid = _run(["add-node", str(path), "KlingFLFTest"], capsys)["data"]["op"]["node_id"]
        e1 = _run(["set-widget", str(path), f"{nid}.model", "kling-v3"], capsys)
        e2 = _run(["set-widget", str(path), f"{nid}.model.resolution", "720p"], capsys)
        assert e1["ok"] and e2["ok"], (e1, e2)
        g = _graph()
        wv = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == nid)["widgets_values"]
        order = g.widget_order_for_node("KlingFLFTest", wv)
        assert wv[order.index("model.resolution")] == "720p"

        from comfy_cli.workflow_to_api import convert_ui_to_api

        api = convert_ui_to_api(json.loads(path.read_text()), _object_info())
        assert api[str(nid)]["inputs"]["model"] == "kling-v3"
        assert api[str(nid)]["inputs"]["model.resolution"] == "720p"


# ---------------------------------------------------------------------------
# recipes — parameterized op-batches (apply --param)
# ---------------------------------------------------------------------------


class TestRecipes:
    def _recipe(self):
        return {
            "recipe": "t2i",
            "params": {"positive": {"type": "string"}, "steps": {"type": "int", "default": 20}},
            "ops": [
                {"op": "add_node", "class_type": "KSampler", "as": "ks"},
                {"op": "set_widget", "node": "ks", "widget": "steps", "value": "${steps}"},
                {"op": "add_node", "class_type": "CLIPTextEncode", "as": "pos"},
                {"op": "set_widget", "node": "pos", "widget": "text", "value": "a ${positive} scene"},
            ],
        }

    def _empty(self, tmp_path):
        return _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0})

    def test_param_substitution_is_typed(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(self._recipe()), encoding="utf-8")
        env = _run(
            ["apply", str(path), "--ops", str(rp), "--param", "positive=quiet forest", "--param", "steps=35"], capsys
        )
        assert env["ok"] is True, env
        wf = json.loads(path.read_text())
        g = _graph()
        ks = next(n for n in wf["nodes"] if n["type"] == "KSampler")
        pos = next(n for n in wf["nodes"] if n["type"] == "CLIPTextEncode")
        assert ks["widgets_values"][g.widget_order("KSampler").index("steps")] == 35  # int, not "35"
        assert pos["widgets_values"][g.widget_order("CLIPTextEncode").index("text")] == "a quiet forest scene"

    def test_default_used_when_param_omitted(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(self._recipe()), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(rp), "--param", "positive=x"], capsys)
        assert env["ok"] is True
        wf = json.loads(path.read_text())
        g = _graph()
        ks = next(n for n in wf["nodes"] if n["type"] == "KSampler")
        assert ks["widgets_values"][g.widget_order("KSampler").index("steps")] == 20  # declared default

    def test_missing_required_param_errors(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(self._recipe()), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(rp)], capsys)  # positive omitted, no default
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"
        assert "positive" in env["error"]["message"]

    def test_unknown_param_errors(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(self._recipe()), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(rp), "--param", "positive=x", "--param", "nope=1"], capsys)
        assert env["ok"] is False
        assert "nope" in env["error"]["message"]

    def test_bad_type_errors(self, patched_graph, tmp_path, capsys):
        path = self._empty(tmp_path)
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(self._recipe()), encoding="utf-8")
        env = _run(["apply", str(path), "--ops", str(rp), "--param", "positive=x", "--param", "steps=notanint"], capsys)
        assert env["ok"] is False
        assert "int" in env["error"]["message"]


# ---------------------------------------------------------------------------
# foreach — bulk-instantiate a recipe over N param-sets
# ---------------------------------------------------------------------------


class TestForeach:
    def _recipe(self, tmp_path):
        rp = tmp_path / "r.json"
        rp.write_text(
            json.dumps(
                {
                    "recipe": "t2i",
                    "params": {"positive": {"type": "string"}, "steps": {"type": "int", "default": 20}},
                    "ops": [
                        {"op": "add_node", "class_type": "KSampler", "as": "ks"},
                        {"op": "set_widget", "node": "ks", "widget": "steps", "value": "${steps}"},
                        {"op": "add_node", "class_type": "CLIPTextEncode", "as": "pos"},
                        {"op": "set_widget", "node": "pos", "widget": "text", "value": "${positive}"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        return rp

    def test_foreach_materializes_one_workflow_per_param_set(self, patched_graph, tmp_path, capsys):
        rp = self._recipe(tmp_path)
        params = tmp_path / "sets.jsonl"
        params.write_text('{"positive":"a cat","steps":10}\n{"positive":"a dog","steps":30}\n', encoding="utf-8")
        out = tmp_path / "out"
        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)
        assert env["ok"] is True, env
        assert env["data"]["count"] == 2
        files = sorted(out.glob("*.json"))
        assert len(files) == 2
        g = _graph()
        seen = []
        for f in files:
            wf = json.loads(f.read_text())
            pos = next(n for n in wf["nodes"] if n["type"] == "CLIPTextEncode")
            ks = next(n for n in wf["nodes"] if n["type"] == "KSampler")
            seen.append(
                (
                    pos["widgets_values"][g.widget_order("CLIPTextEncode").index("text")],
                    ks["widgets_values"][g.widget_order("KSampler").index("steps")],
                )
            )
        assert seen == [("a cat", 10), ("a dog", 30)]  # each param-set → its own workflow

    def test_foreach_accepts_json_array(self, patched_graph, tmp_path, capsys):
        rp = self._recipe(tmp_path)
        params = tmp_path / "sets.json"
        params.write_text(json.dumps([{"positive": "x"}, {"positive": "y"}, {"positive": "z"}]), encoding="utf-8")
        out = tmp_path / "out"
        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)
        assert env["ok"] is True
        assert env["data"]["count"] == 3  # steps uses the default

    def test_foreach_bad_param_set_fails(self, patched_graph, tmp_path, capsys):
        rp = self._recipe(tmp_path)
        params = tmp_path / "sets.jsonl"
        params.write_text('{"steps":10}\n', encoding="utf-8")  # missing required positive
        out = tmp_path / "out"
        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)
        assert env["ok"] is False
        assert "positive" in env["error"]["message"]

    def test_foreach_rejects_deferred_ops_before_writing(self, patched_graph, tmp_path, capsys):
        rp = tmp_path / "deferred.json"
        rp.write_text(
            json.dumps(
                {
                    "ops": [
                        {"op": "define_subgraph", "subgraph_definition": {"id": "12345678-1234-4123-8123-123456789abc"}}
                    ]
                }
            )
        )
        params = tmp_path / "sets.json"
        params.write_text("[{}]")
        out = tmp_path / "out"

        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)

        assert env["ok"] is False
        assert "deferred operation" in env["error"]["message"]
        assert not list(out.glob("*.json"))

    def test_foreach_gives_insert_workflow_its_registered_not_batchable_code(self, patched_graph, tmp_path, capsys):
        """`insert_workflow` is deferred AND standalone-only. The deferred guard
        must not swallow it into the generic `workflow_edit_invalid`: §1.7 of
        `docs/op-vocabulary-v1.md` promises the registered
        `workflow_insert_workflow_not_batchable` code and a hint naming the
        standalone command, which is what `apply` already returns."""
        rp = tmp_path / "insert.json"
        rp.write_text(
            json.dumps({"ops": [{"op": "insert_workflow", "template": str(tmp_path / "t.json")}]}),
            encoding="utf-8",
        )
        params = tmp_path / "sets.json"
        params.write_text("[{}]", encoding="utf-8")
        out = tmp_path / "out"

        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)

        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_insert_workflow_not_batchable"
        assert "comfy workflow insert-workflow" in env["error"]["hint"]
        assert "deferred operation" not in env["error"]["message"]
        assert not list(out.glob("*.json"))

    def test_foreach_rejects_deferred_op_kind_that_only_appears_after_substitution(
        self, patched_graph, tmp_path, capsys
    ):
        """The op kind itself may be a `${param}`. The up-front deferred check sees
        only the template, so a param-set that resolves the kind to a deferred op
        must still be refused as a deferred operation (not fall through to the
        generic `unknown op` failure), and the earlier, valid set stays reported."""
        rp = tmp_path / "kind.json"
        rp.write_text(
            json.dumps(
                {
                    "params": {"kind": {"type": "string"}},
                    "ops": [
                        {"op": "${kind}", "class_type": "KSampler", "as": "ks"},
                    ],
                }
            )
        )
        params = tmp_path / "sets.jsonl"
        params.write_text('{"kind":"add_node"}\n{"kind":"define_subgraph"}\n', encoding="utf-8")
        out = tmp_path / "out"

        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)

        assert env["ok"] is False
        assert "deferred operation" in env["error"]["message"]
        assert "define_subgraph" in env["error"]["message"]
        assert "unknown op" not in env["error"]["message"]
        written = env["error"]["details"]["written"]
        assert len(written) == 1 and written[0].endswith("_000.json")

    def test_foreach_surfaces_partial_writes_on_mid_batch_failure(self, patched_graph, tmp_path, capsys):
        """foreach writes per param-set; a mid-batch failure leaves earlier files
        on disk, so the error must surface them (not leave the caller blind)."""
        rp = self._recipe(tmp_path)
        params = tmp_path / "sets.jsonl"
        # #0 valid → written; #1 missing required `positive` → fails.
        params.write_text('{"positive":"a cat"}\n{"steps":10}\n', encoding="utf-8")
        out = tmp_path / "out"
        env = _run(["foreach", str(rp), "--params", str(params), "--out-dir", str(out)], capsys)
        assert env["ok"] is False
        written = env["error"]["details"]["written"]
        assert len(written) == 1 and written[0].endswith("_000.json")
        assert list(out.glob("*.json"))  # the partial file really is on disk
        assert "before the failure" in env["error"]["hint"]


# ---------------------------------------------------------------------------
# capture — project a graph into a recipe; round-trips through apply
# ---------------------------------------------------------------------------


class TestCapture:
    def test_capture_roundtrips_through_apply(self, patched_graph, tmp_path, capsys):
        src = _write(tmp_path, _base_workflow())
        cap = _run(["capture", str(src), "--name", "base"], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        # a non-default widget (KSampler seed=42) is captured; defaults are not
        assert any(o["op"] == "set_widget" and o["widget"] == "seed" and o["value"] == 42 for o in recipe["ops"])
        assert not any(o.get("widget") == "steps" for o in recipe["ops"])  # steps=20 is the default

        empty = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}, "empty.json")
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        applied = _run(["apply", str(empty), "--ops", str(rp)], capsys)
        assert applied["ok"] is True, applied

        rebuilt = json.loads(empty.read_text())
        orig = _base_workflow()
        assert sorted(n["type"] for n in rebuilt["nodes"]) == sorted(n["type"] for n in orig["nodes"])
        assert len(rebuilt["links"]) == len(orig["links"])
        g = _graph()
        ks = next(n for n in rebuilt["nodes"] if n["type"] == "KSampler")
        assert ks["widgets_values"][g.widget_order("KSampler").index("seed")] == 42  # preserved

        from comfy_cli.workflow_to_api import convert_ui_to_api

        api = convert_ui_to_api(rebuilt, _object_info())
        ks_api = next(v for v in api.values() if v["class_type"] == "KSampler")
        assert isinstance(ks_api["inputs"].get("latent_image"), list)  # wiring preserved

    def test_capture_lifts_widget_to_param_even_at_default(self, patched_graph, tmp_path, capsys):
        """`--param` promotes a widget to a ${param} hole even when its value is the
        node default (the footgun: capture would otherwise drop it)."""
        # EmptyLatentImage.width=512 IS the default → normally not captured.
        src = _write(tmp_path, _base_workflow())
        lat_id = next(n["id"] for n in _base_workflow()["nodes"] if n["type"] == "EmptyLatentImage")
        cap = _run(["capture", str(src), "--param", f"{lat_id}.width=w"], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        assert "w" in recipe["params"] and recipe["params"]["w"]["type"] == "int"
        assert any(o["op"] == "set_widget" and o.get("value") == "${w}" for o in recipe["ops"])
        # and it applies with an override
        empty = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}, "e.json")
        rp = tmp_path / "r.json"
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        env = _run(["apply", str(empty), "--ops", str(rp), "--param", "w=768"], capsys)
        assert env["ok"] is True, env
        g = _graph()
        lat = next(n for n in json.loads(empty.read_text())["nodes"] if n["type"] == "EmptyLatentImage")
        assert lat["widgets_values"][g.widget_order("EmptyLatentImage").index("width")] == 768

    def test_capture_param_rejects_unknown_target(self, patched_graph, tmp_path, capsys):
        src = _write(tmp_path, _base_workflow())
        env = _run(["capture", str(src), "--param", "3.nope=x"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "workflow_edit_invalid"

    def test_capture_rejects_subgraphs(self, patched_graph, tmp_path, capsys):
        wf = _base_workflow()
        wf["definitions"] = {"subgraphs": [{"id": "sg", "name": "x", "nodes": []}]}
        path = _write(tmp_path, wf)
        env = _run(["capture", str(path)], capsys)
        assert env["ok"] is False
        assert "subgraph" in env["error"]["message"].lower()

    def test_capture_tolerates_a_non_dict_definitions_block(self, patched_graph, tmp_path, capsys):
        """A truthy non-dict ``definitions`` used to raise AttributeError past the
        ``RecipeError`` handler; it now reads as "no subgraphs"."""
        wf = _base_workflow()
        wf["definitions"] = [1]
        path = _write(tmp_path, wf)
        env = _run(["capture", str(path)], capsys)
        assert env["ok"] is True, env

    @pytest.mark.parametrize("subgraphs", [{"sg": {}}, "corrupt", 1])
    def test_capture_tolerates_a_non_list_subgraphs_block(self, patched_graph, tmp_path, capsys, subgraphs):
        """A truthy non-list ``definitions.subgraphs`` reads as "no subgraphs"
        (as every other reader treats it) rather than refusing the capture."""
        wf = _base_workflow()
        wf["definitions"] = {"subgraphs": subgraphs}
        path = _write(tmp_path, wf)
        env = _run(["capture", str(path)], capsys)
        assert env["ok"] is True, env


# ---------------------------------------------------------------------------
# capture ↔ apply agreement on UI-only nodes (review finding 1):
# capture must not emit ops apply refuses — one MarkdownNote in the source
# used to discard the whole atomic batch (114/306 official templates).
# ---------------------------------------------------------------------------


class TestCaptureUiOnlyNodes:
    def _apply_on_empty(self, recipe: dict, tmp_path, capsys) -> dict:
        empty = _write(tmp_path, {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}, "empty.json")
        rp = tmp_path / "recipe.json"
        rp.write_text(json.dumps(recipe), encoding="utf-8")
        env = _run(["apply", str(empty), "--ops", str(rp)], capsys)
        assert env["ok"] is True, env
        return json.loads(empty.read_text())

    def test_capture_skips_markdown_note_and_apply_accepts(self, patched_graph, tmp_path, capsys):
        wf = _base_workflow()
        wf["nodes"].append(
            {
                "id": 40,
                "type": "MarkdownNote",
                "pos": [0, 300],
                "inputs": [],
                "outputs": [],
                "widgets_values": ["# doc"],
            }
        )
        wf["last_node_id"] = 40
        src = _write(tmp_path, wf)
        cap = _run(["capture", str(src)], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        assert not any(o.get("class_type") == "MarkdownNote" for o in recipe["ops"])
        warns = cap["data"]["warnings"]
        assert any(w["code"] == "ui_only_node_skipped" and w["class_type"] == "MarkdownNote" for w in warns)
        # The headline contract: the captured recipe round-trips through apply.
        rebuilt = self._apply_on_empty(recipe, tmp_path, capsys)
        assert sorted(n["type"] for n in rebuilt["nodes"]) == ["EmptyLatentImage", "KSampler"]
        assert len(rebuilt["links"]) == 1

    def test_capture_reports_dropped_canvas_groups(self, patched_graph, tmp_path, capsys):
        """A captured branch that was framed comes back unframed, and says so.

        No frozen op kind creates a canvas group, so the recipe cannot rebuild
        one — which is exactly the "build one branch, capture it, re-apply per
        copy" path. The loss used to be silent.
        """
        wf = _base_workflow()
        wf["groups"] = [
            {"title": "Sampling", "bounding": [0, 0, 400, 300]},
            {"title": "Latent", "bounding": [0, 320, 400, 200]},
        ]
        src = _write(tmp_path, wf)
        cap = _run(["capture", str(src)], capsys)
        assert cap["ok"] is True, cap
        warns = cap["data"]["warnings"]
        dropped = [w for w in warns if w["code"] == "group_dropped"]
        assert len(dropped) == 1, warns
        assert dropped[0]["count"] == 2
        assert dropped[0]["titles"] == ["Sampling", "Latent"]
        # The recipe itself carries no group, and still round-trips.
        recipe = cap["data"]["recipe_doc"]
        assert "groups" not in recipe
        assert not any("group" in str(o.get("op", "")) for o in recipe["ops"])
        rebuilt = self._apply_on_empty(recipe, tmp_path, capsys)
        assert sorted(n["type"] for n in rebuilt["nodes"]) == ["EmptyLatentImage", "KSampler"]
        assert not rebuilt.get("groups")

    def test_capture_without_groups_warns_nothing(self, patched_graph, tmp_path, capsys):
        cap = _run(["capture", str(_write(tmp_path, _base_workflow()))], capsys)
        assert cap["ok"] is True, cap
        assert not [w for w in cap["data"].get("warnings", []) if w["code"] == "group_dropped"]

    def test_group_title_with_rich_markup_does_not_crash_pretty(self, patched_graph, tmp_path, capsys):
        """A group title is untrusted text, and the warning prints through Rich.

        `[/yellow]` is an unmatched closing tag: unescaped it raises MarkupError
        from inside the warning that exists to report the dropped group — after
        `--out` has already been written, so the recipe is on disk and the
        command still fails.
        """
        wf = _base_workflow()
        wf["groups"] = [{"title": "[/yellow]", "bounding": [0, 0, 400, 300]}]
        src = _write(tmp_path, wf)
        out_path = tmp_path / "recipe.json"
        out, err, result = _invoke_raw(["capture", str(src), "--out", str(out_path)], capsys, _force_pretty_renderer)
        assert result.exit_code == 0, (result.exception, out, err)
        assert out_path.exists()
        # The title survives verbatim rather than being swallowed as a tag.
        assert "[/yellow]" in out + err

    def test_group_title_markup_escaped_on_the_stderr_path_too(self, patched_graph, tmp_path, capsys):
        """Same title, no `--out`: warnings go to stderr so stdout stays pure JSON."""
        wf = _base_workflow()
        wf["groups"] = [{"title": "[link=http://evil]x[/link]", "bounding": [0, 0, 4, 3]}]
        out, err, result = _invoke_raw(["capture", str(_write(tmp_path, wf))], capsys, _force_pretty_renderer)
        assert result.exit_code == 0, (result.exception, out, err)
        # CliRunner installs its own stderr, so the warning lands in
        # result.stderr rather than in capsys.
        assert "[link=http://evil]" in result.stderr
        # stdout is the recipe JSON and nothing else.
        assert json.loads(out)["recipe"]

    def test_capture_reports_malformed_groups_field_without_raising(self, patched_graph, tmp_path, capsys):
        """`groups` is unvalidated on the way in, so capture must not trip over it.

        `_load_workflow_or_fail` checks `nodes`/`links` only, and `capture_cmd`
        catches `RecipeError` alone — so iterating a non-list `groups` surfaced
        as a traceback on a file that used to capture clean.
        """
        # The falsy half (`False`, `0`, `""`, `{}`) is the interesting half: a
        # truthiness test folds those in with an absent field and reports
        # nothing at all, which is the silent loss this warning exists to end.
        bad_values = (1, True, "Sampling", {"title": "Sampling"}, False, 0, "", {}, None)
        for i, bad in enumerate(bad_values):
            wf = _base_workflow()
            wf["groups"] = bad
            cap = _run(["capture", str(_write(tmp_path, wf, f"wf-bad-{i}.json"))], capsys)
            assert cap["ok"] is True, (bad, cap)
            warns = cap["data"]["warnings"]
            malformed = [w for w in warns if w["code"] == "group_field_malformed"]
            assert len(malformed) == 1, (bad, warns)
            assert malformed[0]["found_type"] == type(bad).__name__
            # Not reported as a dropped group — we do not know that it was one.
            assert not [w for w in warns if w["code"] == "group_dropped"]
            assert cap["data"]["recipe_doc"]["ops"]

    def test_absent_and_empty_groups_are_not_reported_as_malformed(self, patched_graph, tmp_path, capsys):
        """The other side of the presence/type check: both honestly mean "no groups"."""
        for i, wf in enumerate((_base_workflow(), {**_base_workflow(), "groups": []})):
            cap = _run(["capture", str(_write(tmp_path, wf, f"wf-ok-{i}.json"))], capsys)
            assert cap["ok"] is True, cap
            assert not [w for w in cap["data"].get("warnings", []) if w["code"].startswith("group_")]

    def test_group_warning_ellipsis_counts_untitled_groups(self, patched_graph, tmp_path, capsys):
        """Five groups, three titled: three names must not read as the whole list."""
        wf = _base_workflow()
        wf["groups"] = [
            {"title": "A", "bounding": [0, 0, 1, 1]},
            {"title": "B", "bounding": [0, 0, 1, 1]},
            {"title": "C", "bounding": [0, 0, 1, 1]},
            {"bounding": [0, 0, 1, 1]},
            {"bounding": [0, 0, 1, 1]},
        ]
        cap = _run(["capture", str(_write(tmp_path, wf))], capsys)
        dropped = [w for w in cap["data"]["warnings"] if w["code"] == "group_dropped"][0]
        assert dropped["count"] == 5
        assert "…" in dropped["message"], dropped["message"]

    def test_group_warning_has_no_ellipsis_when_the_names_are_complete(self, patched_graph, tmp_path, capsys):
        wf = _base_workflow()
        wf["groups"] = [{"title": "A", "bounding": [0, 0, 1, 1]}, {"title": "B", "bounding": [0, 0, 1, 1]}]
        cap = _run(["capture", str(_write(tmp_path, wf))], capsys)
        dropped = [w for w in cap["data"]["warnings"] if w["code"] == "group_dropped"][0]
        assert "…" not in dropped["message"], dropped["message"]

    def test_capture_reports_dropped_native_reroute_points(self, patched_graph, tmp_path, capsys):
        """The third unexpressible structure, dropped as silently as groups were.

        A native reroute is a waypoint in `extra.reroutes` bound to a link by
        `extra.linkExtensions` — not a `Reroute` node. The link keeps its real
        source and target, so the rebuilt graph executes identically and only
        the routing the user laid out disappears.
        """
        wf = _base_workflow()
        wf["extra"] = {
            "reroutes": [{"id": 1, "pos": [200, 100]}, {"id": 2, "pos": [250, 140]}],
            "linkExtensions": [{"id": 1, "parentId": 1}],
        }
        cap = _run(["capture", str(_write(tmp_path, wf))], capsys)
        assert cap["ok"] is True, cap
        dropped = [w for w in cap["data"]["warnings"] if w["code"] == "reroute_dropped"]
        assert len(dropped) == 1, cap["data"]["warnings"]
        assert dropped[0]["count"] == 2
        # The executable graph is untouched by the loss.
        rebuilt = self._apply_on_empty(cap["data"]["recipe_doc"], tmp_path, capsys)
        assert sorted(n["type"] for n in rebuilt["nodes"]) == ["EmptyLatentImage", "KSampler"]
        assert len(rebuilt["links"]) == 1

    def test_capture_reports_reroutes_known_only_from_link_extensions(self, patched_graph, tmp_path, capsys):
        """`extra` is unvalidated too, so an uncountable waypoint set still reports."""
        wf = _base_workflow()
        wf["extra"] = {"linkExtensions": [{"id": 1, "parentId": 7}]}
        cap = _run(["capture", str(_write(tmp_path, wf))], capsys)
        assert cap["ok"] is True, cap
        dropped = [w for w in cap["data"]["warnings"] if w["code"] == "reroute_dropped"][0]
        assert dropped["count"] is None
        assert "native reroute points" in dropped["message"]

    def test_capture_without_extra_reports_no_reroute_warning(self, patched_graph, tmp_path, capsys):
        cap = _run(["capture", str(_write(tmp_path, _base_workflow()))], capsys)
        assert not [w for w in cap["data"].get("warnings", []) if w["code"] == "reroute_dropped"]

    def test_capture_splices_links_through_reroute(self, patched_graph, tmp_path, capsys):
        """EmptyLatentImage → Reroute → KSampler must capture as a direct
        connect — skipping the Reroute must not lose the wire."""
        wf = _base_workflow()
        ks = next(n for n in wf["nodes"] if n["id"] == 3)
        ks["inputs"][3]["link"] = 2
        lat = next(n for n in wf["nodes"] if n["id"] == 7)
        lat["outputs"][0]["links"] = [1]
        wf["nodes"].append(
            {
                "id": 30,
                "type": "Reroute",
                "pos": [50, 50],
                "inputs": [{"name": "", "type": "*", "link": 1}],
                "outputs": [{"name": "", "type": "LATENT", "links": [2]}],
                "widgets_values": [],
            }
        )
        wf["links"] = [[1, 7, 0, 30, 0, "LATENT"], [2, 30, 0, 3, 3, "LATENT"]]
        wf["last_node_id"] = 30
        wf["last_link_id"] = 2
        src = _write(tmp_path, wf)
        cap = _run(["capture", str(src)], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        connects = [o for o in recipe["ops"] if o["op"] == "connect"]
        assert connects == [{"op": "connect", "from": "emptylatentimage.LATENT", "to": "ksampler.latent_image"}]
        rebuilt = self._apply_on_empty(recipe, tmp_path, capsys)
        assert len(rebuilt["links"]) == 1  # spliced wire survives the round-trip

    def test_capture_splices_links_through_get_set_nodes(self, patched_graph, tmp_path, capsys):
        wf = _base_workflow()
        ks = next(n for n in wf["nodes"] if n["id"] == 3)
        ks["inputs"][3]["link"] = 2
        lat = next(n for n in wf["nodes"] if n["id"] == 7)
        lat["outputs"][0]["links"] = [1]
        wf["nodes"].extend(
            [
                {
                    "id": 32,
                    "type": "SetNode",
                    "pos": [50, 0],
                    "inputs": [{"name": "LATENT", "type": "LATENT", "link": 1}],
                    "outputs": [],
                    "widgets_values": ["lat"],
                },
                {
                    "id": 33,
                    "type": "GetNode",
                    "pos": [50, 100],
                    "inputs": [],
                    "outputs": [{"name": "LATENT", "type": "LATENT", "links": [2]}],
                    "widgets_values": ["lat"],
                },
            ]
        )
        wf["links"] = [[1, 7, 0, 32, 0, "LATENT"], [2, 33, 0, 3, 3, "LATENT"]]
        wf["last_node_id"] = 33
        wf["last_link_id"] = 2
        src = _write(tmp_path, wf)
        cap = _run(["capture", str(src)], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        connects = [o for o in recipe["ops"] if o["op"] == "connect"]
        assert connects == [{"op": "connect", "from": "emptylatentimage.LATENT", "to": "ksampler.latent_image"}]

    def test_capture_carries_primitive_value_into_widget(self, patched_graph, tmp_path, capsys):
        """A PrimitiveNode feeding a widget-input captures as the widget's
        value, not a wire — the primitive itself is skipped."""
        wf = _base_workflow()
        lat = next(n for n in wf["nodes"] if n["id"] == 7)
        lat["inputs"] = [{"name": "width", "type": "INT", "link": 5, "widget": {"name": "width"}}]
        wf["nodes"].append(
            {
                "id": 31,
                "type": "PrimitiveNode",
                "pos": [0, 200],
                "inputs": [],
                "outputs": [{"name": "INT", "type": "INT", "links": [5]}],
                "widgets_values": [768, "fixed"],
            }
        )
        wf["links"].append([5, 31, 0, 7, 0, "INT"])
        wf["last_node_id"] = 31
        wf["last_link_id"] = 5
        src = _write(tmp_path, wf)
        cap = _run(["capture", str(src)], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        assert not any(o.get("class_type") == "PrimitiveNode" for o in recipe["ops"])
        assert not any(o["op"] == "connect" and "primitive" in o.get("from", "") for o in recipe["ops"])
        assert any(o["op"] == "set_widget" and o["widget"] == "width" and o["value"] == 768 for o in recipe["ops"])
        rebuilt = self._apply_on_empty(recipe, tmp_path, capsys)
        g = _graph()
        lat = next(n for n in rebuilt["nodes"] if n["type"] == "EmptyLatentImage")
        assert lat["widgets_values"][g.widget_order("EmptyLatentImage").index("width")] == 768

    def test_capture_preserves_node_mode(self, patched_graph, tmp_path, capsys):
        """A bypassed (mode 4) node must come back bypassed — reviving it
        changes what executes (api_elevenLabs_speech_to_text: 4 API nodes in,
        5 out)."""
        wf = _base_workflow()
        next(n for n in wf["nodes"] if n["id"] == 3)["mode"] = 4
        src = _write(tmp_path, wf)
        cap = _run(["capture", str(src)], capsys)
        assert cap["ok"] is True, cap
        recipe = cap["data"]["recipe_doc"]
        add = next(o for o in recipe["ops"] if o["op"] == "add_node" and o["class_type"] == "KSampler")
        assert add["mode"] == 4
        rebuilt = self._apply_on_empty(recipe, tmp_path, capsys)
        assert next(n for n in rebuilt["nodes"] if n["type"] == "KSampler")["mode"] == 4


# ---------------------------------------------------------------------------
# --stdout envelope contract (review finding 2): same rules set-slot
# pins — JSON mode puts ONE envelope on stdout with the document riding in
# data.workflow_json; human mode puts exactly the raw workflow on stdout (the
# ✓ line used to land inside `> new.json` redirects and corrupt them).
# ---------------------------------------------------------------------------


class TestStdoutEnvelopeContract:
    def test_add_node_stdout_json_is_single_envelope(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        original = path.read_text()
        out, _err, _ = _invoke_raw(["add-node", str(path), "VAEDecode", "--stdout"], capsys)
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        assert len(lines) == 1, f"JSON mode must put exactly one envelope on stdout, got {len(lines)} lines"
        env = json.loads(lines[0])
        assert env["schema"] == "envelope/1" and env["ok"] is True
        assert env["changed"] is False, "--stdout writes nothing, so the envelope must not claim a change"
        data = env["data"]
        assert data["out"] == "stdout" and data["wrote"] is None
        assert any(n["type"] == "VAEDecode" for n in data["workflow_json"]["nodes"])
        assert path.read_text() == original

    def test_add_node_stdout_human_prints_raw_workflow(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        out, _err, _ = _invoke_raw(["add-node", str(path), "VAEDecode", "--stdout"], capsys, _force_pretty_renderer)
        wf = json.loads(out)  # the WHOLE stream must parse as one document
        assert any(n["type"] == "VAEDecode" for n in wf["nodes"])

    def test_delete_nodes_stdout_json_carries_workflow(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        original = path.read_text()
        out, _err, _ = _invoke_raw(["delete-nodes", str(path), "7", "--stdout"], capsys)
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        assert len(lines) == 1
        env = json.loads(lines[0])
        assert env["ok"] is True and env["changed"] is False
        data = env["data"]
        assert data["out"] == "stdout" and data["wrote"] is None
        assert all(n["id"] != 7 for n in data["workflow_json"]["nodes"])
        assert path.read_text() == original

    def test_delete_nodes_stdout_human_prints_raw_workflow(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        out, _err, _ = _invoke_raw(["delete-nodes", str(path), "7", "--stdout"], capsys, _force_pretty_renderer)
        wf = json.loads(out)
        assert all(n["id"] != 7 for n in wf["nodes"])

    def _ops_file(self, tmp_path) -> Path:
        rp = tmp_path / "ops.json"
        rp.write_text(json.dumps([{"op": "add_node", "class_type": "VAEDecode"}]), encoding="utf-8")
        return rp

    def test_apply_stdout_json_carries_workflow(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        original = path.read_text()
        out, _err, _ = _invoke_raw(["apply", str(path), "--ops", str(self._ops_file(tmp_path)), "--stdout"], capsys)
        lines = [ln for ln in out.strip().splitlines() if ln.strip()]
        assert len(lines) == 1
        env = json.loads(lines[0])
        assert env["ok"] is True and env["changed"] is False
        data = env["data"]
        assert data["out"] == "stdout" and data["wrote"] is None
        assert any(n["type"] == "VAEDecode" for n in data["workflow_json"]["nodes"])
        assert path.read_text() == original

    def test_apply_stdout_human_prints_raw_workflow(self, patched_graph, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        out, _err, _ = _invoke_raw(
            ["apply", str(path), "--ops", str(self._ops_file(tmp_path)), "--stdout"], capsys, _force_pretty_renderer
        )
        wf = json.loads(out)
        assert any(n["type"] == "VAEDecode" for n in wf["nodes"])


# ---------------------------------------------------------------------------
# op-model correctness — direct against workflow_ops (P1..P7)
# ---------------------------------------------------------------------------


class TestOpModel:
    def _ops(self):
        from comfy_cli import workflow_ops

        return workflow_ops

    def test_p1_fidelity_apply_equals_primitive(self):
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        for make in (
            lambda w: ops.add_node(w, g, "VAEDecode"),
            lambda w: ops.set_widget(w, g, 3, "steps", 33),
            lambda w: ops.delete_node(w, g, 7),
        ):
            direct, op = make(copy.deepcopy(base))
            replayed = ops.apply_op(copy.deepcopy(base), op, g)
            assert ops.canonical(replayed) == ops.canonical(direct)

    def test_p2_idempotency(self):
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        _, op = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 33)
        once = ops.apply_op(copy.deepcopy(base), op, g)
        twice = ops.apply_op(ops.apply_op(copy.deepcopy(base), op, g), op, g)
        assert ops.canonical(once) == ops.canonical(twice)

    def test_p3_convergence_nonoverlapping(self):
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        _, op_add = ops.add_node(copy.deepcopy(base), g, "VAEDecode", actor="agent")
        _, op_set = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 50, actor="human")
        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_add, g), op_set, g)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_set, g), op_add, g)
        assert ops.canonical(ab) == ops.canonical(ba)

    def test_p4_conflict_detection(self):
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        _, a = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 10, actor="human")
        _, b = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 20, actor="agent")
        _, c = ops.set_widget(copy.deepcopy(base), g, 3, "cfg", 7.0, actor="agent")
        assert ops.detect_conflict(a, b) is True
        assert ops.detect_conflict(a, c) is False

    def test_p5_widget_name_safe_under_layout_shift(self):
        """Name-addressed op survives a concurrent widget-layout shift."""
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        _, op = ops.set_widget(copy.deepcopy(base), g, 3, "denoise", 0.5, actor="agent")
        # Simulate another peer prepending a widget slot on the same node
        # (indices all shift by one); a name-keyed op must still hit denoise.
        shifted = copy.deepcopy(base)
        ks = next(n for n in shifted["nodes"] if n["id"] == 3)
        ks["widgets_values"] = ["INJECTED", *ks["widgets_values"]]
        # apply must re-resolve by name, not blindly by the original index
        out = ops.apply_op(shifted, op, g)
        ks_out = next(n for n in out["nodes"] if n["id"] == 3)
        order = g.widget_order("KSampler")
        assert ks_out["widgets_values"][order.index("denoise")] == 0.5
        assert ks_out["widgets_values"][0] == "INJECTED"

    def test_p7_api_convert_valid(self):
        ops = self._ops()
        from comfy_cli.workflow_to_api import convert_ui_to_api

        g = _graph()
        wf = _base_workflow()
        wf, _ = ops.add_node(wf, g, "VAEDecode")
        vae_id = next(n["id"] for n in wf["nodes"] if n["type"] == "VAEDecode")
        wf, _ = ops.connect(wf, g, 3, "LATENT", vae_id, "samples")
        api = convert_ui_to_api(wf, _object_info())
        assert isinstance(api, dict)
        # the added VAEDecode survives conversion with an int-keyed id
        assert str(vae_id) in api

    # -- convergence properties (P8..P11): a merge consumer replays ops in any
    #    order; apply must be TOTAL (never crash) and ORDER-INDEPENDENT (both
    #    orders reach the same canonical graph). One property per convergence
    #    bug the deep review flagged.

    def test_p8_totality_delete_wins_over_concurrent_edit(self):
        """A write to a concurrently-deleted node is a no-op (delete wins),
        never a crash. {delete(3), set_widget(3)} converges in either order."""
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        _, op_del = ops.delete_node(copy.deepcopy(base), g, 3, actor="human")
        _, op_set = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 99, actor="agent")
        # neither order may raise; both must converge to "node 3 gone".
        del_then_set = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_del, g), op_set, g)
        set_then_del = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_set, g), op_del, g)
        assert ops.canonical(del_then_set) == ops.canonical(set_then_del)
        assert all(n["id"] != 3 for n in del_then_set["nodes"])

    def test_p8_totality_connect_to_deleted_node_is_noop(self):
        """A connect whose endpoint was concurrently deleted no-ops without
        crashing or leaving a dangling link."""
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        # wire EmptyLatentImage(7).LATENT -> KSampler(3).latent_image, then race a
        # delete of the source node 7.
        _, op_conn = ops.connect(copy.deepcopy(base), g, 7, "LATENT", 3, "latent_image", actor="agent")
        _, op_del = ops.delete_node(copy.deepcopy(base), g, 7, actor="human")
        out = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_del, g), op_conn, g)
        assert all(n["id"] != 7 for n in out["nodes"])
        # no link may reference the deleted node 7 (as source or target).
        assert all(ln[1] != 7 and ln[3] != 7 for ln in out.get("links") or [])

    def test_p9_autogrow_connects_are_commutative(self):
        """Two concurrent autogrow connects to the same base must both survive
        (no clobber) and converge regardless of apply order."""
        ops = self._ops()
        g = _graph()
        base = _autogrow_workflow()
        _, op1 = ops.connect(copy.deepcopy(base), g, 20, "IMAGE", 10, "images", actor="a")
        _, op2 = ops.connect(copy.deepcopy(base), g, 21, "IMAGE", 10, "images", actor="b")
        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), op1, g), op2, g)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), op2, g), op1, g)
        # both source links survive in either order (no silent connection loss).
        for out in (ab, ba):
            link_srcs = {ln[1] for ln in out.get("links") or []}
            assert {20, 21} <= link_srcs, out.get("links")
        # ...and the two orders converge.
        assert ops.canonical(ab) == ops.canonical(ba)

    def test_p9_autogrow_display_order_uses_total_stamp_rank(self):
        """Concurrent grows get identical names/order in both replay orders."""
        ops = self._ops()
        g = _graph()
        base = _autogrow_workflow()
        _, lower = ops.connect(copy.deepcopy(base), g, 20, "IMAGE", 10, "images", actor="a", base_version=4)
        _, higher = ops.connect(copy.deepcopy(base), g, 21, "IMAGE", 10, "images", actor="a", base_version=4)
        lower["op_id"] = "0" * 32
        higher["op_id"] = "f" * 32

        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), lower, g), higher, g)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), higher, g), lower, g)

        def display(workflow):
            node = next(n for n in workflow["nodes"] if n["id"] == 10)
            return [(i["name"], i.get("grow_id"), i.get("link")) for i in node["inputs"]]

        assert display(ab) == display(ba)
        assert [name for name, grow_id, _ in display(ab) if grow_id is not None] == [
            "images.image0",
            "images.image1",
        ]
        assert ops.canonical(ab) == ops.canonical(ba)
        # Still a conflict, deliberately: the rank map does not survive a write
        # (`_autogrow_ranks` is stripped by `strip_internal`/`canonical`), so the
        # convergence asserted above is scoped to one replay session and
        # `detect_conflict` keeps the ask-to-merge net for the cross-invocation
        # case it cannot distinguish. Amendment v1.19; #826 review, finding 2.
        assert ops.detect_conflict(lower, higher) is True

    def test_p9_autogrow_display_order_ranks_on_source_slot_drift(self):
        """A grow whose source SLOT has drifted exits `_apply_connect` early,
        and its group must still be ranked.

        The slot is appended and its rank recorded before that exit, so when the
        sort ran only on the fully successful tail this pair came back in
        ARRIVAL order — `[lo, hi]` one way and `[hi, lo]` the other — while
        `canonical()` folded the difference away and reported convergence.
        #826 review, finding 1.
        """
        ops = self._ops()
        g = _graph()
        base = _autogrow_workflow()
        _, lower = ops.connect(copy.deepcopy(base), g, 20, "IMAGE", 10, "images", actor="a", base_version=4)
        _, higher = ops.connect(copy.deepcopy(base), g, 21, "IMAGE", 10, "images", actor="a", base_version=4)
        lower["op_id"] = "0" * 32
        higher["op_id"] = "f" * 32
        # Source slot 9 does not exist on node 20, so `lower` grows its slot,
        # claims its register and then returns before any link is installed.
        # It has to be the LOWER-ranked op that drifts: a healthy op applied
        # afterwards re-sorts the whole group from its own tail, so the
        # divergence only survives when the drifted op is both last to apply in
        # one order and first in rank. That asymmetry is why the tail-only
        # placement looked correct under the commutativity tests above.
        lower["from_slot"] = 9

        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), lower, g), higher, g)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), higher, g), lower, g)

        def grown(workflow):
            node = next(n for n in workflow["nodes"] if n["id"] == 10)
            return [(i["name"], i.get("grow_id"), i.get("link")) for i in node["inputs"] if i.get("grow_id")]

        # Rank order is by op_id here, so the lower op_id takes images.image0 in
        # BOTH apply orders. Asserted on the name/grow_id pairing rather than on
        # canonical(), which folds exactly this difference out by design.
        assert grown(ab) == grown(ba), (grown(ab), grown(ba))
        assert [name for name, _, _ in grown(ab)] == ["images.image0", "images.image1"]
        assert dict((gid, name) for name, gid, _ in grown(ab)) == {
            lower["link_id"]: "images.image0",
            higher["link_id"]: "images.image1",
        }
        # The drifted op installs no link; the healthy one keeps its own.
        assert dict((gid, link) for _, gid, link in grown(ab)) == {
            lower["link_id"]: None,
            higher["link_id"]: higher["link_id"],
        }

    def test_autogrow_replay_with_existing_slot_is_idempotent(self):
        """A replay can reach an existing grow slot after applied-op history is lost."""
        ops = self._ops()
        graph = _graph_with_autogrow_template({"prefix": "frame"})
        base = _autogrow_workflow()
        applied, op = ops.connect(base, graph, 20, "IMAGE", 10, "images", actor="a")
        expected = ops.canonical(applied)

        applied.pop("_applied_ops", None)
        replayed = ops.apply_op(applied, op, graph)

        assert ops.canonical(replayed) == expected

    def test_autogrow_uses_schema_prefix_zero_based(self):
        """A ``{"prefix": "frame"}`` template names grown slots verbatim from
        the schema, 0-based (images.frame0, images.frame1) — a prefix that
        deliberately differs from the ``{base[:-1]}`` pluralization guess
        ("image"), so this only passes when the name truly comes from the
        schema template, not the heuristic."""
        ops = self._ops()
        g = _graph_with_autogrow_template({"prefix": "frame"})
        wf = _autogrow_workflow()
        wf, op1 = ops.connect(wf, g, 20, "IMAGE", 10, "images", actor="a")
        wf, op2 = ops.connect(wf, g, 21, "IMAGE", 10, "images", actor="a")
        assert op1["grow"]["name"] == "images.frame0"
        assert op2["grow"]["name"] == "images.frame1"
        grown = [
            i["name"]
            for i in next(n for n in wf["nodes"] if n["id"] == 10)["inputs"]
            if str(i["name"]).startswith("images.")
        ]
        assert grown == ["images.frame0", "images.frame1"]

    def test_autogrow_uses_schema_names_verbatim(self):
        """A ``{"names": [...]}`` template uses the literal element names from
        the schema, not a pluralization guess — e.g. a node whose V3 definition
        calls its slots "first"/"second" rather than "image0"/"image1"."""
        ops = self._ops()
        g = _graph_with_autogrow_template({"names": ["first", "second"]})
        wf = _autogrow_workflow()
        wf, op1 = ops.connect(wf, g, 20, "IMAGE", 10, "images", actor="a")
        wf, op2 = ops.connect(wf, g, 21, "IMAGE", 10, "images", actor="a")
        assert op1["grow"]["name"] == "images.first"
        assert op2["grow"]["name"] == "images.second"
        grown = [
            i["name"]
            for i in next(n for n in wf["nodes"] if n["id"] == 10)["inputs"]
            if str(i["name"]).startswith("images.")
        ]
        assert grown == ["images.first", "images.second"]

    def test_autogrow_without_template_keeps_heuristic(self):
        """No schema template (offline edit, or a catalog entry — like this
        file's ``_object_info()`` — that never populated one) keeps the
        historical ``{base}.{base[:-1]}{N}`` guess. Regression: the existing
        fixture's contract must not change just because the feature shipped."""
        ops = self._ops()
        g = _graph()  # BatchImagesNode.images is bare "COMFY_AUTOGROW_V3": no template
        wf = _autogrow_workflow()
        wf, op = ops.connect(wf, g, 20, "IMAGE", 10, "images", actor="a")
        assert op["grow"]["name"] == "images.image0"
        grown = [
            i["name"]
            for i in next(n for n in wf["nodes"] if n["id"] == 10)["inputs"]
            if str(i["name"]).startswith("images.")
        ]
        assert grown == ["images.image0"]

    def test_autogrow_fills_a_gap_instead_of_colliding(self):
        """A gapped legacy run (``image0`` + ``image2``) must not mint a SECOND
        ``image2``. Both namers used to seed N from the count of ``images.``-
        prefixed inputs, so a gap made the count land on an occupied slot and
        the grow clobbered a wired input."""
        from comfy_cli.workflow_ops import _next_autogrow_name, _plan_autogrow

        ins = [{"name": "images.image0"}, {"name": "images.image2"}]
        assert _plan_autogrow(ins, "images", "IMAGE")["name"] == "images.image1"
        assert _next_autogrow_name(ins, "images.image0") == "images.image1"

    def test_autogrow_ignores_non_conforming_siblings(self):
        """A sibling that isn't a mintable slot name (``images.foo``) must not
        advance the counter — counting prefix matches skipped ``image0``."""
        from comfy_cli.workflow_ops import _next_autogrow_name, _plan_autogrow

        ins = [{"name": "images.foo"}]
        assert _plan_autogrow(ins, "images", "IMAGE")["name"] == "images.image0"
        assert _next_autogrow_name(ins, "images.foo") == "images.image0"

    def test_autogrow_gap_fill_respects_a_names_template(self):
        """Gap-filling is computed from the names we'd actually mint, so a
        ``names`` template fills its own vocabulary rather than a guessed stem."""
        from comfy_cli.workflow_ops import _plan_autogrow

        tpl = {"names": ["first", "second", "third"]}
        ins = [{"name": "images.first"}, {"name": "images.third"}]
        assert _plan_autogrow(ins, "images", "IMAGE", tpl)["name"] == "images.second"

    def test_autogrow_still_appends_on_a_clean_run(self):
        """The common case is unchanged: a gapless run grows at the end."""
        from comfy_cli.workflow_ops import _plan_autogrow

        ins = [{"name": "images.image0"}, {"name": "images.image1"}]
        assert _plan_autogrow(ins, "images", "IMAGE")["name"] == "images.image2"
        assert _plan_autogrow([], "images", "IMAGE")["name"] == "images.image0"

    def test_p9_autogrow_names_template_converges(self):
        """Two concurrent autogrow connects onto a ``names``-templated base still
        converge to the schema's two literal element names in either apply
        order — the conflict-resolution path (``_next_autogrow_name``) must
        derive from the schema too, not just the first-planned request."""
        ops = self._ops()
        g = _graph_with_autogrow_template({"names": ["first", "second"]})
        base = _autogrow_workflow()
        _, op1 = ops.connect(copy.deepcopy(base), g, 20, "IMAGE", 10, "images", actor="a")
        _, op2 = ops.connect(copy.deepcopy(base), g, 21, "IMAGE", 10, "images", actor="b")
        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), op1, g), op2, g)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), op2, g), op1, g)
        for out in (ab, ba):
            ins = next(n for n in out["nodes"] if n["id"] == 10)["inputs"]
            names = {i["name"] for i in ins if str(i["name"]).startswith("images.")}
            assert names == {"images.first", "images.second"}, names
        assert ops.canonical(ab) == ops.canonical(ba)

    def test_p9_autogrow_template_converges_without_catalog(self):
        """The mint-time template travels with an op so catalog-free replicas
        preserve schema names while reranking concurrent grows."""
        ops = self._ops()
        graph = _graph_with_autogrow_template({"prefix": "frame"})
        base = _autogrow_workflow()
        _, op1 = ops.connect(copy.deepcopy(base), graph, 20, "IMAGE", 10, "images", actor="a")
        _, op2 = ops.connect(copy.deepcopy(base), graph, 21, "IMAGE", 10, "images", actor="b")

        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), op1, None), op2, None)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), op2, None), op1, None)

        for out in (ab, ba):
            inputs = next(node for node in out["nodes"] if node["id"] == 10)["inputs"]
            names = {item["name"] for item in inputs if item.get("grow_id") is not None}
            assert names == {"images.frame0", "images.frame1"}
        assert ops.canonical(ab) == ops.canonical(ba)

    def test_p9_legacy_autogrow_op_keeps_minted_name_without_catalog(self):
        """An op stored before `grow.template` existed, replayed with no
        catalog, keeps its minted schema name instead of being renamed to the
        pluralization guess (#826 review, Kishore P2)."""
        ops = self._ops()
        graph = _graph_with_autogrow_template({"prefix": "frame"})
        base = _autogrow_workflow()
        _, op1 = ops.connect(copy.deepcopy(base), graph, 20, "IMAGE", 10, "images", actor="a")
        _, op2 = ops.connect(copy.deepcopy(base), graph, 21, "IMAGE", 10, "images", actor="b")
        for op in (op1, op2):
            op["grow"].pop("template", None)  # legacy shape
        assert op1["grow"]["name"] == "images.frame0"

        def grown(out):
            inputs = next(node for node in out["nodes"] if node["id"] == 10)["inputs"]
            return [item["name"] for item in inputs if item.get("grow_id") is not None]

        alone = ops.apply_op(copy.deepcopy(base), op1, None)
        assert grown(alone) == ["images.frame0"]

        ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), op1, None), op2, None)
        ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), op2, None), op1, None)
        assert "images.frame0" in grown(ab)
        assert len(set(grown(ab))) == 2
        assert ops.canonical(ab) == ops.canonical(ba)

    # ---------------------------------------------------------------------
    # replace_ops on autogrow canvases: the CLI's repeated-edit
    # paths leave sparse numbering where the FE compacts; the bulk-writer
    # batch must round-trip both shapes.
    # ---------------------------------------------------------------------

    @staticmethod
    def _autogrow_replace_canvas(n_sources: int = 3) -> dict:
        """A BatchImagesNode whose autogrow base carries ``n_sources`` wired
        connects, built through the CLI's own ``connect`` path with no removal,
        so its numbering is contiguous (the same shape the FE's compaction
        produces after a removal). Ready to feed ``replace_ops`` as ``new``.

        ``_autogrow_workflow()`` ships two IMAGE sources; one more is appended
        per requested slot beyond that, so ``n_sources`` is honoured rather
        than silently connecting from a node id that does not exist."""
        from comfy_cli import workflow_ops

        g = _graph()
        wf = _autogrow_workflow()
        source_ids = [node["id"] for node in wf["nodes"] if node["type"] == "VAEDecode"]
        while len(source_ids) < n_sources:
            node_id = max(source_ids) + 1
            wf["nodes"].append(
                {
                    "id": node_id,
                    "type": "VAEDecode",
                    "pos": [0, 100 * len(source_ids)],
                    "inputs": [
                        {"name": "samples", "type": "LATENT", "link": None},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                    "widgets_values": [],
                }
            )
            source_ids.append(node_id)
        wf["last_node_id"] = max(node["id"] for node in wf["nodes"])
        for src in source_ids[:n_sources]:
            wf, _ = workflow_ops.connect(wf, g, src, "IMAGE", 10, "images", actor="a")
        return wf

    @staticmethod
    def _batchimages_slots(workflow: dict) -> list[tuple[str, bool]]:
        """``(name, wired)`` per input slot. "Wired" means the slot's link id
        resolves to a real tuple in ``links`` — ``replace_ops`` writes re-minted
        link ids into the ``add_node`` payload, so a slot can carry a link id
        before any ``connect`` replays. Reading ``inputs[].link`` alone would
        report a dropped connect (or a dangling link) as wired."""
        node = next(n for n in workflow["nodes"] if n["type"] == "BatchImagesNode")
        live = {link[0] for link in workflow.get("links") or []}
        return [(i["name"], i.get("link") in live) for i in node["inputs"]]

    @staticmethod
    def _batchimages_topology(workflow: dict) -> list[tuple[str, tuple[str, int], int]]:
        """``(slot name, source identity, source output index)`` per wired slot.

        The source is keyed by ``(class type, ordinal among nodes of that type)``
        rather than by ``pos``: node ids are re-minted across a replay so they
        cannot be compared, and positions are not unique on a canvas, so two
        sources sharing one would let a cross-wired replay compare equal. A link
        id with no tuple resolves to ``None`` rather than raising, so a dropped
        connect fails as a readable list mismatch instead of a ``KeyError``.
        """
        ordinal: dict[int, tuple[str, int]] = {}
        seen: dict[str, int] = {}
        for node in workflow["nodes"]:
            seen[node["type"]] = seen.get(node["type"], 0) + 1
            ordinal[node["id"]] = (node["type"], seen[node["type"]])
        links = {link[0]: link for link in workflow["links"]}
        batch = next(node for node in workflow["nodes"] if node["type"] == "BatchImagesNode")
        topology = []
        for slot in batch["inputs"]:
            link = links.get(slot.get("link"))
            if link is None:
                continue
            topology.append((slot["name"], ordinal.get(link[1]), link[2]))
        return topology

    @staticmethod
    def _replay_ops(batch: list[dict], graph, base: dict | None = None) -> dict:
        """Replay a ``replace_ops`` batch through the op path onto ``base``.

        ``base`` must be the ``old`` the batch was computed against: the batch
        opens with a ``delete_node`` for every node in ``old``, so replaying
        onto anything else makes that half a silent no-op and never exercises
        the delete-then-re-add ordering."""
        from comfy_cli import workflow_ops

        doc = (
            copy.deepcopy(base)
            if base is not None
            else {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        )
        for op in batch:
            doc = workflow_ops.apply_op(doc, op, graph)
        return doc

    def test_replace_ops_replays_autogrow_wiring_verbatim(self):
        """replace_ops + apply_op reproduces a contiguous autogrow canvas
        exactly: every grown slot keeps its name and its link, no slot is
        re-grown, and no link is dropped. Contiguous numbering is what the FE
        holds after a removal (it compacts); the sparse CLI shape is covered by
        the holed-canvas tests below.

        "Verbatim" here is scoped to slot names, wiring, source topology and
        link count. It deliberately excludes ``inputs[].grow_id``, which
        ``replace_ops`` does NOT re-mint — that divergence is real and is pinned
        separately by ``test_replace_ops_does_not_remint_grow_id`` rather than
        left for this oracle to miss (Comfy-Org/comfy-cli#1035)."""
        from comfy_cli import workflow_ops

        g = _graph()
        new = self._autogrow_replace_canvas()
        old = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        batch = workflow_ops.replace_ops(old, new)
        doc = self._replay_ops(batch, g, old)
        assert self._batchimages_slots(doc) == self._batchimages_slots(new)
        assert self._batchimages_topology(doc) == self._batchimages_topology(new)
        assert len(doc["links"]) == len(new["links"])

    @staticmethod
    def _holed_autogrow_canvas() -> dict:
        """A holed canvas: sparse NAMES, dense slot array.

        ``images.image0`` + ``images.image2``, no ``image1``. The numbering gap
        is the CLI side: after a removal the CLI keeps ``image2``'s name where
        the FE would bubble it down to ``image1`` and compact. (The CLI also
        leaves the emptied ``image1`` slot in place with ``link: None``; this
        fixture omits that slot so the numbering gap is the only difference
        from the contiguous canvas.)
        """
        return {
            "last_node_id": 22,
            "last_link_id": 2,
            "nodes": [
                {
                    "id": 10,
                    "type": "BatchImagesNode",
                    "pos": [200, 0],
                    "inputs": [
                        {"name": "images", "type": "COMFY_AUTOGROW_V3", "link": None},
                        {"name": "images.image0", "type": "IMAGE", "link": 1},
                        {"name": "images.image2", "type": "IMAGE", "link": 2},
                    ],
                    "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                    "widgets_values": [],
                },
                {
                    "id": 20,
                    "type": "VAEDecode",
                    "pos": [0, 0],
                    "inputs": [
                        {"name": "samples", "type": "LATENT", "link": None},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [1]}],
                    "widgets_values": [],
                },
                {
                    "id": 22,
                    "type": "VAEDecode",
                    "pos": [0, 200],
                    "inputs": [
                        {"name": "samples", "type": "LATENT", "link": None},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    "widgets_values": [],
                },
            ],
            "links": [[1, 20, 0, 10, 1, "IMAGE"], [2, 22, 0, 10, 2, "IMAGE"]],
        }

    def test_replace_ops_replays_a_holed_autogrow_canvas_verbatim(self):
        """The CLI's repeated-edit numbering is sparse where the FE compacts:
        a canvas carrying images.image0 + images.image2 with NO image1 must
        survive a replace_ops replay byte-for-byte in its slot names — the
        replay must neither renumber the grown slots (silent compaction the
        CLI never performed) nor mint a gap-filled duplicate for the hole."""
        from comfy_cli import workflow_ops

        g = _graph()
        new = self._holed_autogrow_canvas()
        old = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        batch = workflow_ops.replace_ops(old, new)
        doc = self._replay_ops(batch, g, old)
        assert self._batchimages_slots(doc) == [
            ("images", False),
            ("images.image0", True),
            ("images.image2", True),
        ]
        assert self._batchimages_topology(doc) == self._batchimages_topology(new)
        assert len(doc["links"]) == len(new["links"])

    def test_replace_ops_holed_batch_is_refused_by_apply_specs(self):
        """The dual-consumer half of the HOLED canvas, pinned at the refusal.

        The same batch the op path replays verbatim above is rejected in full by
        the spec path, and for a different reason than the dotted-name bug this
        PR fixes: ``apply_specs`` re-mints the node from the catalog, so at the
        second connect it holds only ``images.image0`` and
        ``_resolve_schema_autogrow`` refuses the gap by deliberate policy — one
        sequential slot per connection, with an explicit diagnostic.

        So the §8.8 "one artifact, both consumers" contract is now true for
        CONTIGUOUS autogrow canvases and still false for holed ones. Closing
        that means ruling on whether the spec path compacts the hole (making the
        two consumers disagree about slot identity) or mints a gapped key
        (weakening the sequential-slot invariant, and needing a rule for a later
        connect that targets the skipped index). That is the same slot-identity
        question the CLI-vs-frontend numbering difference raises, so it is an
        owner call and is NOT decided here — tracked as
        Comfy-Org/comfy-cli#1036, which carries both candidate resolutions.

        This is a real assertion on today's behaviour, not an xfail: the gap is
        executable rather than only prose, the diagnostic is pinned so an
        unrelated ``ValueError`` cannot pass as this one, and whichever way #1036
        is ruled this test is the thing that has to change.
        """
        from comfy_cli import workflow_ops

        new = self._holed_autogrow_canvas()
        old = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        batch = workflow_ops.replace_ops(old, new)

        # The refs themselves are correct — by name, holes preserved. It is the
        # applier's sequential-slot rule that refuses them, not the mint.
        connects = [op for op in batch if op.get("op") == "connect"]
        assert [op["to"] for op in connects] == [
            "$batchimagesnode.images.image0",
            "$batchimagesnode.images.image2",
        ]

        with pytest.raises(ValueError, match=r"'images\.image2' is not a valid autogrow slot"):
            workflow_ops.apply_specs(copy.deepcopy(old), _graph(), batch)

    def test_replace_ops_does_not_remint_grow_id(self):
        """Characterisation pin for Comfy-Org/comfy-cli#1035, so the "verbatim"
        oracle above is not silently blind to it.

        ``replace_ops`` re-mints ``inputs[].link`` but NOT ``inputs[].grow_id``,
        so an op-path replay leaves each grown slot's convergence identity
        pointing at the SOURCE document's link id. The spec path re-mints each
        node from the catalog and wires it with real ``connect`` ops, so it comes
        out consistent (``grow_id == link``, asserted in
        ``test_replace_ops_batch_is_replayable_through_apply_specs``). The two
        consumers of the one artifact therefore differ in kind on this field.

        This asserts today's MEASURED behaviour, not desired behaviour. §8.8
        enumerates what gets remapped and omits ``grow_id`` without comment, so
        whether that is a bug or an intended carve-out is an owner call on frozen
        mint semantics (§1.5 / §8.6) — #1035 carries both candidate resolutions.
        Either ruling flips this test, which is the point: the divergence cannot
        drift in either direction unnoticed while it is pending.
        """
        from comfy_cli import workflow_ops

        g = _graph()
        new = self._autogrow_replace_canvas()
        old = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        batch = workflow_ops.replace_ops(old, new)
        doc = self._replay_ops(batch, g, old)

        def grown(workflow: dict) -> list[tuple[str, Any, Any]]:
            node = next(n for n in workflow["nodes"] if n["type"] == "BatchImagesNode")
            return [(i["name"], i.get("link"), i.get("grow_id")) for i in node["inputs"] if i["name"] != "images"]

        source = grown(new)
        replayed = grown(doc)
        assert [name for name, _, _ in replayed] == [name for name, _, _ in source]
        # In the source document the invariant _apply_connect establishes holds.
        assert all(gid == link for _, link, gid in source), source
        # After an op-path replay it does not: the link is fresh, the grow_id is
        # the source's. Both halves are asserted so neither can change silently.
        assert all(gid != link for _, link, gid in replayed), replayed
        assert [gid for _, _, gid in replayed] == [gid for _, _, gid in source], (replayed, source)

    def test_replace_ops_batch_is_replayable_through_apply_specs(self):
        """The other half of §8.8: the same array must be accepted verbatim by
        apply_specs. ``_slot_ref`` used to refuse a dotted autogrow name and
        fall back to ``$alias.<slot index>``; apply_specs re-mints each node
        from the live catalog, so the fresh BatchImagesNode carried only the
        bare ``images`` input and every index ref resolved to nothing
        (``ValueError: input '1' not found``) — the whole batch discarded.
        Regression pin for Comfy-Org/comfy-cli#1034."""
        from comfy_cli import workflow_ops

        g = _graph()
        new = self._autogrow_replace_canvas()
        old = {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}
        batch = workflow_ops.replace_ops(old, new)

        # Precondition the oracle depends on: the slots are NOT pre-wired by
        # the add_node spec. Replaying the batch minus its connects leaves the
        # catalog-minted node with nothing but its bare autogrow base, so every
        # grown slot asserted below was grown by a connect spec.
        bare, _, _ = workflow_ops.apply_specs(
            copy.deepcopy(old), _graph(), [op for op in batch if op.get("op") != "connect"]
        )
        assert self._batchimages_slots(bare) == [("images", False)]

        wf2, _applied, _aliases = workflow_ops.apply_specs(copy.deepcopy(old), g, batch)
        # Names, not just arity: the spec path must address grown slots by the
        # same dotted names the op path mints, or the two consumers of the one
        # artifact have diverged again.
        assert self._batchimages_slots(wf2) == [
            ("images", False),
            ("images.image0", True),
            ("images.image1", True),
            ("images.image2", True),
        ]
        assert self._batchimages_slots(wf2) == self._batchimages_slots(self._replay_ops(batch, _graph(), old))
        assert self._batchimages_topology(wf2) == self._batchimages_topology(new)
        assert len(wf2["links"]) == len(new["links"])

        # Every grown slot carries its own convergence identity (`grow_id`),
        # equal to the link that grew it — the invariant `_apply_connect`
        # establishes. Without this the batch could "replay" into slots the
        # engine will not later recognise as the same ones.
        node = next(n for n in wf2["nodes"] if n["type"] == "BatchImagesNode")
        grown = [(s["name"], s.get("link"), s.get("grow_id")) for s in node["inputs"] if s["name"] != "images"]
        assert all(isinstance(gid, int) for _, _, gid in grown), grown
        assert all(gid == link for _, link, gid in grown), grown
        assert len({gid for _, _, gid in grown}) == len(grown), grown
        # Deliberately NOT asserted here: that the two paths agree on this
        # value. They do not — the op path inherits the source document's
        # grow_id while this path mints a fresh one, which is a separate open
        # defect in the mint (Comfy-Org/comfy-cli#1035) and an owner call on
        # frozen semantics. `test_replace_ops_does_not_remint_grow_id` pins the
        # divergence as measured rather than freezing a preferred answer.

    def test_p9_autogrow_grow_id_survives_api_conversion(self):
        """The ``grow_id`` bookkeeping (persisted on grown slots as their
        convergence identity) must not break API conversion — both wired sources
        reach the flat API prompt."""
        ops = self._ops()
        from comfy_cli.workflow_to_api import convert_ui_to_api

        g = _graph()
        base = _autogrow_workflow()
        _, op1 = ops.connect(copy.deepcopy(base), g, 20, "IMAGE", 10, "images", actor="a")
        _, op2 = ops.connect(copy.deepcopy(base), g, 21, "IMAGE", 10, "images", actor="b")
        wf = ops.apply_op(ops.apply_op(copy.deepcopy(base), op1, g), op2, g)
        assert any(i.get("grow_id") for i in next(n for n in wf["nodes"] if n["id"] == 10)["inputs"])
        api = convert_ui_to_api(wf, _object_info())
        wired = list(api["10"]["inputs"].values())
        assert ["20", 0] in wired and ["21", 0] in wired, wired

    def test_p10_subgraph_fork_is_deterministic(self):
        """Forking a shared subgraph definition must mint a deterministic id, so
        two replicas replaying the same ops reach byte-identical graphs."""
        ops = self._ops()
        g = _graph()
        base = _two_instance_subgraph_workflow()
        _, op_a = ops.set_widget(copy.deepcopy(base), g, "57/27", "text", "A", actor="a")
        _, op_b = ops.set_widget(copy.deepcopy(base), g, "58/27", "text", "B", actor="b")
        replica1 = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_a, g), op_b, g)
        replica2 = ops.apply_op(ops.apply_op(copy.deepcopy(base), op_a, g), op_b, g)
        # deterministic fork ids => two independent replays are identical.
        assert ops.canonical(replica1) == ops.canonical(replica2)

    def test_p11_concurrent_widget_writes_resolve_by_stamp(self):
        """Two concurrent writes to the same widget converge on the higher-stamp
        value regardless of apply order (last-writer-wins by causal stamp)."""
        ops = self._ops()
        g = _graph()
        base = _base_workflow()
        _, lo = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 10, actor="human", base_version=5)
        _, hi = ops.set_widget(copy.deepcopy(base), g, 3, "steps", 20, actor="agent", base_version=7)
        lo_hi = ops.apply_op(ops.apply_op(copy.deepcopy(base), lo, g), hi, g)
        hi_lo = ops.apply_op(ops.apply_op(copy.deepcopy(base), hi, g), lo, g)
        assert ops.canonical(lo_hi) == ops.canonical(hi_lo)
        order = g.widget_order("KSampler")
        ks = next(n for n in lo_hi["nodes"] if n["id"] == 3)
        assert ks["widgets_values"][order.index("steps")] == 20  # higher base_version wins

    # -- sufficiency (P12..P13): P8..P11 prove specific bugs are fixed; these
    #    prove the op model's CONTRACT holds across randomized inputs — every op
    #    pair either converges or is flagged (never silently diverges), and
    #    canonical() is a sound equality oracle (folds only immaterial detail).

    def test_p12_every_op_pair_converges_or_is_flagged(self):
        """The load-bearing invariant: any two concurrent ops EITHER converge
        under replay OR are reported by ``detect_conflict``. A silent divergence
        (order matters, but nothing flagged it) is the failure this rules out.
        Proved over randomized pairs with a fixed seed (reproducible)."""
        import itertools
        import random

        ops = self._ops()
        g = _graph()
        rng = random.Random(20260707)
        checked = 0
        for _ in range(400):
            specs = rng.sample(_CONVERGENCE_OP_SPECS, k=rng.randint(2, 4))
            pool = [_make_convergence_op(s, rng, g) for s in specs]
            for a, b in itertools.combinations(pool, 2):
                base = _convergence_base()
                ab = ops.apply_op(ops.apply_op(copy.deepcopy(base), a, g), b, g)
                ba = ops.apply_op(ops.apply_op(copy.deepcopy(base), b, g), a, g)
                if ops.canonical(ab) != ops.canonical(ba):
                    assert ops.detect_conflict(a, b), (
                        "SILENT DIVERGENCE",
                        (a["op"], a.get("widget") or a.get("to_node")),
                        (b["op"], b.get("widget") or b.get("to_node")),
                    )
                checked += 1
        assert checked > 1000  # the harness genuinely exercised many pairs

    def test_p12b_conflict_free_sets_fully_converge(self):
        """Higher-order: a set of pairwise-non-conflicting ops converges across
        ALL apply orders (not just pairs) — catches 3-way interactions."""
        import itertools
        import random

        ops = self._ops()
        g = _graph()
        rng = random.Random(4242)
        trials = 0
        for _ in range(300):
            specs = rng.sample(_CONVERGENCE_OP_SPECS, k=rng.randint(2, 4))
            pool = [_make_convergence_op(s, rng, g) for s in specs]
            free: list[dict] = []
            for op in pool:  # greedily keep a maximal conflict-free subset
                if all(not ops.detect_conflict(op, kept) for kept in free):
                    free.append(op)
            if len(free) < 2:
                continue
            perms = list(itertools.permutations(free))
            if len(perms) > 24:
                perms = rng.sample(perms, 24)
            cans = []
            for perm in perms:
                wf = _convergence_base()
                for op in perm:
                    wf = ops.apply_op(wf, op, g)
                cans.append(ops.canonical(wf))
            for c in cans[1:]:
                assert c == cans[0], "conflict-free set diverged across apply orders"
            trials += 1
        assert trials > 50

    def test_p13_canonical_is_a_sound_equality_oracle(self):
        """``canonical`` must fold away ONLY immaterial detail (apply
        bookkeeping, node/link/def ordering, a grown slot's display name) and
        must PRESERVE every material difference — otherwise a real divergence
        could hide behind a false ``canonical`` match."""
        ops = self._ops()
        g = _graph()
        base = _convergence_base()
        c0 = ops.canonical(base)
        assert c0 == ops.canonical(copy.deepcopy(base))  # stable / reflexive

        # Immaterial differences must NOT change canonical.
        immaterial = copy.deepcopy(base)
        immaterial["nodes"] = list(reversed(immaterial["nodes"]))
        immaterial["links"] = list(reversed(immaterial["links"]))
        immaterial["_applied_ops"] = ["deadbeef"]
        immaterial["_widget_stamps"] = {"('widget', 3, 'steps')": [9, "z", "op"]}
        assert ops.canonical(immaterial) == c0

        # Material differences MUST change canonical.
        widget = copy.deepcopy(base)
        next(n for n in widget["nodes"] if n["id"] == 3)["widgets_values"][2] = 999
        assert ops.canonical(widget) != c0  # a changed widget value
        removed_node = copy.deepcopy(base)
        removed_node["nodes"] = [n for n in removed_node["nodes"] if n["id"] != 7]
        assert ops.canonical(removed_node) != c0  # a removed node
        removed_link = copy.deepcopy(base)
        removed_link["links"] = []
        assert ops.canonical(removed_link) != c0  # a removed link

        # Autogrow: the grown slot's DISPLAY NAME is immaterial (order-dependent),
        # but WHICH SOURCE it wires is material. Prove canonical draws that line.
        _, o20 = ops.connect(_convergence_base(), g, 20, "IMAGE", 10, "images", actor="a")
        _, o21 = ops.connect(_convergence_base(), g, 21, "IMAGE", 10, "images", actor="b")
        grown = ops.apply_op(ops.apply_op(_convergence_base(), o20, g), o21, g)
        renamed = copy.deepcopy(grown)
        for inp in next(n for n in renamed["nodes"] if n["id"] == 10)["inputs"]:
            if inp.get("grow_id") is not None:
                inp["name"] = f"images.renamed{inp['grow_id']}"  # cosmetic only
        assert ops.canonical(renamed) == ops.canonical(grown)  # name is immaterial
        rewired = copy.deepcopy(grown)
        for ln in rewired["links"]:
            if ln[1] == 21:
                ln[1] = 20  # a grown slot now sourced from a different node
        assert ops.canonical(rewired) != ops.canonical(grown)  # source is material


class TestOpResolutionSuggestions:
    """The edit ops enrich a *not-found* error with the real id/address, so an
    agent that rebuilt an identifier from memory (hitting a wrong node, a real
    sibling, or a nonexistent id) self-corrects in one step instead of looping.
    Covers the whole edit surface: set_widget, connect, delete_node."""

    def test_set_widget_wrong_node_suggests_the_widgets_real_address(self):
        # 'steps' lives on KSampler (3), not EmptyLatentImage (7).
        g, wf = _graph(), _base_workflow()
        with pytest.raises(ValueError, match=r"Did you mean:.*3\.steps \(KSampler\)"):
            workflow_ops.set_widget(wf, g, 7, "steps", 20)

    def test_set_widget_missing_node_suggests_the_widgets_real_address(self):
        # Node 999 doesn't exist (mirrors a wrong id/separator); 'steps' is on 3.
        g, wf = _graph(), _base_workflow()
        with pytest.raises(ValueError, match=r"Did you mean:.*3\.steps \(KSampler\)"):
            workflow_ops.set_widget(wf, g, 999, "steps", 20)

    def test_set_widget_unknown_widget_no_false_suggestion(self):
        g, wf = _graph(), _base_workflow()
        with pytest.raises(ValueError) as ei:
            workflow_ops.set_widget(wf, g, 3, "no_such_widget", 1)
        assert "Did you mean" not in str(ei.value)

    def test_set_widget_shape_error_is_not_enriched(self):
        g, wf = _graph(), _base_workflow()
        with pytest.raises(ValueError) as ei:
            workflow_ops.set_widget(wf, g, 3, "steps", "not_an_int")
        assert "Did you mean" not in str(ei.value)

    def test_connect_missing_node_lists_available_nodes(self):
        g, wf = _graph(), _base_workflow()
        with pytest.raises(ValueError, match=r"Nodes in this workflow:.*KSampler"):
            workflow_ops.connect(wf, g, 999, "LATENT", 3, "latent_image")

    def test_delete_missing_node_lists_available_nodes(self):
        g, wf = _graph(), _base_workflow()
        with pytest.raises(ValueError, match=r"Nodes in this workflow:.*KSampler"):
            workflow_ops.delete_node(wf, g, 999)


class TestSetWidgetModelNormalization:
    """set_widget auto-corrects a mangled COMBO/model value to the real option so
    the model actually loads even when the agent rebuilds the name from memory
    (e.g. adds a directory prefix) — the reliable fix for 'model not found'."""

    def test_prefixed_combo_value_is_normalized_in_the_op(self):
        g, wf = _graph(), _base_workflow()
        _, op = workflow_ops.set_widget(wf, g, 3, "sampler_name", "samplers/euler")
        assert op["value"] == "euler"  # the real option, prefix stripped
        assert any(w.get("code") == "normalized_value" for w in op.get("warnings", []))

    def test_exact_value_is_untouched_and_unwarned(self):
        g, wf = _graph(), _base_workflow()
        _, op = workflow_ops.set_widget(wf, g, 3, "sampler_name", "euler")
        assert op["value"] == "euler"
        assert not any(w.get("code") == "normalized_value" for w in op.get("warnings", []))

    def test_unknown_value_is_refused_not_written(self):
        """An unknown COMBO value on a non-upload-backed port is FATAL.

        It used to be applied and reported as a soft warning on an ``ok:true``
        envelope, so the bad value reached the canvas and only failed at run
        time — the agent grew ~750 lines of Go re-deriving that this "warning"
        was actually fatal. `validate` already refused it; the edit path now
        agrees, and the document is left untouched.
        """
        g, wf = _graph(), _base_workflow()
        before = json.loads(json.dumps(wf))
        with pytest.raises(workflow_ops.FatalFindingError) as ei:
            workflow_ops.set_widget(wf, g, 3, "sampler_name", "totally_made_up")

        f = ei.value.finding
        assert f["code"] == "unknown_enum_value"
        assert f["severity"] == "error"
        # The offending operand is a FIELD, not something to regex out of prose.
        assert f["value"] == "totally_made_up"
        assert f["field"] == "sampler_name"
        assert f["valid_options"]
        # Refused means refused: the scratch document is byte-identical.
        assert wf == before


class TestWhereInvalid:
    """A bad --where surfaces the agent-first error envelope, not a raw traceback.

    Regression: _get_graph only caught LoadError, so resolve_default's ValueError
    on an invalid --where escaped uncaught out of every edit command.
    """

    def test_set_widget_bad_where_emits_envelope(self, tmp_path, capsys):
        path = _write(tmp_path, _base_workflow())
        env = _run(["set-widget", str(path), "3.seed", "5", "--where", "clowd"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "where_invalid"
