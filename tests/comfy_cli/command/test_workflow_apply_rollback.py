"""A FAILED atomic `workflow apply` batch must not advertise node ids that the
rollback discards.

Regression guard. An illustrative sequence:

  apply_ops  ok=false  "batch failed: input 'image' not found on node 2;
                        inputs: ['images','files']. Nodes in this workflow:
                        1 (LoadImage), 2 (GeminiNanoBanana2),
                        3 (KlingStartEndFrameNode), …"
  connect    ok=false  "node 1 not found in workflow"
  … more connects, all "not found", every one using an id from that hint

A "node <id> not found in workflow" edit failure of this kind uses an id that
only an earlier FAILED batch ever advertised.

Cause: `apply_specs` threads an accumulating `workflow` dict through the batch,
so when spec #N fails that dict already holds the nodes added by specs #0..N-1,
and `_enrich_resolution_error` renders its inventory from it. The batch is
atomic, so those ids never reach disk — but the hint is phrased as an
instruction ("Use an id from ... never rebuild it"), so a model treats them as
real and addresses them next.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from test_workflow_edit import (  # type: ignore[import-not-found]
    _base_workflow,
    _object_info,
    _run,
    _write,
    patched_graph,  # noqa: F401  (pytest fixture)
    reset_singleton,  # noqa: F401  (autouse fixture)
)

from comfy_cli import workflow_ops
from comfy_cli.cql.engine import Graph


def _failing_batch(tmp_path) -> Path:
    """add VAEDecode + BatchImagesNode, then connect into 'image' — which does
    not exist on BatchImagesNode (its autogrow input is 'images'). Same shape as
    the sequence above: two adds succeed in memory, the third spec fails."""
    ops = tmp_path / "ops.json"
    ops.write_text(
        json.dumps(
            [
                {"op": "add_node", "class_type": "VAEDecode", "as": "dec"},
                {"op": "add_node", "class_type": "BatchImagesNode", "as": "batch"},
                {"op": "connect", "from": "dec.IMAGE", "to": "batch.image"},
            ]
        )
    )
    return ops


def test_failed_batch_does_not_advertise_discarded_node_ids(patched_graph, tmp_path, capsys):  # noqa: F811
    path = _write(tmp_path, _base_workflow())
    ids_before = {n["id"] for n in json.loads(Path(path).read_text())["nodes"]}

    env = _run(["apply", str(path), "--ops", str(_failing_batch(tmp_path))], capsys)
    assert env["ok"] is False, env
    msg = env["error"]["message"]
    assert "batch failed" in msg, msg

    # The batch is atomic — the file is untouched.
    after = {n["id"] for n in json.loads(Path(path).read_text())["nodes"]}
    assert after == ids_before, "batch must be atomic"

    # Every id the message names as present must actually exist.
    advertised = {int(m) for m in re.findall(r"(\d+) \(", msg)}
    assert not (advertised - ids_before), (
        f"failed batch advertised discarded node ids: {sorted(advertised - ids_before)}\n{msg}"
    )


def test_failed_batch_states_nothing_was_applied(patched_graph, tmp_path, capsys):  # noqa: F811
    """The caller must be told the graph is unchanged, and be pointed at the
    real inventory — otherwise it re-addresses ids from the failed batch."""
    path = _write(tmp_path, _base_workflow())
    env = _run(["apply", str(path), "--ops", str(_failing_batch(tmp_path))], capsys)
    msg = env["error"]["message"]

    assert "No changes were applied" in msg, msg
    assert "The workflow still contains:" in msg, msg
    # The pre-batch nodes ARE named, so the hint stays actionable.
    assert "3 (KSampler)" in msg and "7 (EmptyLatentImage)" in msg, msg
    # And the stale mid-batch inventory is gone.
    assert "Nodes in this workflow:" not in msg, msg
    # Punctuation survives the clause strip.
    assert "] No changes" not in msg, f"missing separator before the suffix: {msg}"


def test_successful_batch_is_unaffected(patched_graph, tmp_path, capsys):  # noqa: F811
    """The re-hint must only fire on failure — a good batch still applies."""
    path = _write(tmp_path, _base_workflow())
    ops = tmp_path / "ok.json"
    ops.write_text(
        json.dumps(
            [
                {"op": "add_node", "class_type": "VAEDecode", "as": "dec"},
                {"op": "add_node", "class_type": "BatchImagesNode", "as": "batch"},
                {"op": "connect", "from": "dec.IMAGE", "to": "batch.images"},
            ]
        )
    )
    env = _run(["apply", str(path), "--ops", str(ops)], capsys)
    assert env["ok"] is True, env
    after = json.loads(Path(path).read_text())
    types = {n["type"] for n in after["nodes"]}
    assert {"VAEDecode", "BatchImagesNode"} <= types, types


def test_apply_rejects_add_node_path_before_writing_batch(patched_graph, tmp_path, capsys):  # noqa: F811
    path = Path(_write(tmp_path, _base_workflow()))
    before = path.read_bytes()
    ops = tmp_path / "interior.json"
    ops.write_text(
        json.dumps(
            [
                {"op": "add_node", "class_type": "VAEDecode"},
                {"op": "add_node", "class_type": "VAEDecode", "path": ["90"]},
            ]
        )
    )

    env = _run(["apply", str(path), "--ops", str(ops)], capsys)
    assert env["ok"] is False, env
    assert "spec #1 (add_node)" in env["error"]["message"]
    assert "path" in env["error"]["message"]
    assert "top level" in env["error"]["message"]
    assert path.read_bytes() == before


_COLLIDING_SG_ID = "5a1c362b-0000-4000-8000-0000000000aa"


def _colliding_subgraph_workflow() -> dict:
    """Workflow with node 22 both at the root and inside subgraph instance 70."""

    def _clip(node_id: int, text: str) -> dict:
        return {
            "id": node_id,
            "type": "CLIPTextEncode",
            "pos": [0, 0],
            "inputs": [
                {"name": "clip", "type": "CLIP", "link": None},
                {"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": None},
            ],
            "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": []}],
            "widgets_values": [text],
        }

    wf = _base_workflow()
    wf["nodes"].append(_clip(22, "root-text"))
    wf["nodes"].append({"id": 70, "type": _COLLIDING_SG_ID, "pos": [0, 0], "inputs": [], "outputs": []})
    wf["last_node_id"] = 200
    wf["definitions"] = {
        "subgraphs": [
            {
                "id": _COLLIDING_SG_ID,
                "name": "Prompts",
                "inputs": [],
                "outputs": [],
                "widgets": [],
                "nodes": [_clip(22, "interior-text"), _clip(23, "interior-peer")],
                "links": [],
                "groups": [],
            }
        ]
    }
    return wf


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"op": "delete_node", "node": "22"},
        {"op": "set_widget", "node": "22", "widget": "text", "value": "changed"},
        {"op": "set_node_field", "node": "22", "field": "title", "value": "renamed"},
        {"op": "connect", "from": "4.CLIP", "to": "22.clip"},
        {"op": "disconnect", "to": "22.clip"},
        {"op": "set_dynamic_group_rows", "node": "22", "group": "items", "rows": []},
    ],
    ids=["delete_node", "set_widget", "set_node_field", "connect", "disconnect", "set_dynamic_group_rows"],
)
@pytest.mark.parametrize("path_value", [["70"], [], None], ids=["nonempty", "empty", "null"])
def test_apply_rejects_target_spec_path_atomically(
    patched_graph,  # noqa: F811
    tmp_path,
    capsys,
    bad_spec,
    path_value,
):
    """Any `path` key (including `[]` and `null`) rejects the whole batch before
    preflight or mutation, so colliding root/interior IDs cannot be mis-targeted."""
    path = Path(_write(tmp_path, _colliding_subgraph_workflow()))
    before = path.read_bytes()
    ops = tmp_path / "ops_with_path.json"
    ops.write_text(
        json.dumps(
            [
                {"op": "add_node", "class_type": "VAEDecode"},
                {**bad_spec, "path": path_value},
            ]
        )
    )

    env = _run(["apply", str(path), "--ops", str(ops)], capsys)
    assert env["ok"] is False, env
    msg = env["error"]["message"]
    assert f"spec #1 ({bad_spec['op']})" in msg, msg
    assert "path" in msg, msg
    assert path.read_bytes() == before


def test_apply_specs_rejects_path_on_empty_workflow():
    graph = Graph.from_object_info(_object_info())
    empty_wf = {"last_node_id": 0, "last_link_id": 0, "nodes": [], "links": []}
    with pytest.raises(ValueError, match=r"spec #0 \(delete_node\): `path` is unsupported") as exc_info:
        workflow_ops.apply_specs(empty_wf, graph, [{"op": "delete_node", "node": "22", "path": ["70"]}])
    assert exc_info.value.spec_index == 0  # type: ignore[attr-defined]
    assert exc_info.value.applied_count == 0  # type: ignore[attr-defined]


@pytest.mark.parametrize("addr", ["70:22", "70/22"])
def test_apply_delete_node_preserves_interior_execution_id(patched_graph, tmp_path, capsys, addr):  # noqa: F811
    """Supported execution-ID forms delete only interior 22 and leave root 22 intact."""
    path = Path(_write(tmp_path, _colliding_subgraph_workflow()))
    ops = tmp_path / "interior_delete.json"
    ops.write_text(json.dumps([{"op": "delete_node", "node": addr}]))

    env = _run(["apply", str(path), "--ops", str(ops)], capsys)
    assert env["ok"] is True, env
    after = json.loads(path.read_text())
    root_22 = [n for n in after["nodes"] if n["id"] == 22]
    sg_ids = [n["id"] for n in after["definitions"]["subgraphs"][0]["nodes"]]
    assert len(root_22) == 1 and root_22[0]["widgets_values"] == ["root-text"]
    assert 22 not in sg_ids and 23 in sg_ids
    assert env["data"]["ops"][0]["path"] == ["70"]
    assert env["data"]["ops"][0]["node_id"] == 22


def test_apply_set_widget_preserves_interior_execution_id(patched_graph, tmp_path, capsys):  # noqa: F811
    path = Path(_write(tmp_path, _colliding_subgraph_workflow()))
    ops = tmp_path / "interior_widget.json"
    ops.write_text(json.dumps([{"op": "set_widget", "node": "70:22", "widget": "text", "value": "updated"}]))

    env = _run(["apply", str(path), "--ops", str(ops)], capsys)
    assert env["ok"] is True, env
    after = json.loads(path.read_text())
    root_22 = next(n for n in after["nodes"] if n["id"] == 22)
    sg_22 = next(n for n in after["definitions"]["subgraphs"][0]["nodes"] if n["id"] == 22)
    assert root_22["widgets_values"] == ["root-text"]
    assert sg_22["widgets_values"] == ["updated"]
