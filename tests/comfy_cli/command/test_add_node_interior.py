"""`add_node` with a subgraph instance as its destination (op-vocabulary §31).

"Add a LoRA to this template" needs a loader between two nodes that live inside
one subgraph. `connect` could already wire them; `add_node` could only reach the
top level, where the new node cannot be linked to the interior.
"""

from __future__ import annotations

import copy
import json

import pytest
from test_connect_interior import SG, _graph, _sg, _workflow  # type: ignore[import-not-found]
from test_workflow_edit import (  # type: ignore[import-not-found]
    _object_info,
    _run,
    _write,
    reset_singleton,  # noqa: F401  (autouse fixture)
)

from comfy_cli import workflow_ops
from comfy_cli.command import workflow_edit
from comfy_cli.cql.engine import Graph

OUTER = "5a1c362b-0000-4000-8000-000000000099"


@pytest.fixture(autouse=True)
def patched_graph(monkeypatch):
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: _graph())


def _apply(tmp_path, capsys, workflow: dict, specs: list, *extra: str) -> tuple[dict, dict]:
    path = _write(tmp_path, workflow)
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps(specs))
    env = _run(["apply", str(path), "--ops", str(ops), *extra], capsys)
    return env, json.loads(path.read_text())


def _nested() -> dict:
    """Instance 5 of the outer definition holds instance 70 of SG."""
    wf = _workflow()
    inner_host = wf["nodes"].pop()
    wf["nodes"] = [{"id": 5, "type": OUTER, "pos": [0, 0], "inputs": [], "outputs": []}]
    wf["definitions"]["subgraphs"].append(
        {"id": OUTER, "name": "Outer", "inputs": [], "outputs": [], "nodes": [inner_host], "links": []}
    )
    return wf


def test_add_node_path_adds_inside_the_definition(tmp_path, capsys):
    path = _write(tmp_path, _workflow())
    env = _run(["add-node", str(path), "StringSource", "--path", "70"], capsys)
    assert env["ok"] is True, env
    op = env["data"]["op"]
    assert op["path"] == ["70"]
    wf = json.loads(path.read_text())
    assert [n["id"] for n in wf["nodes"]] == [70]
    assert wf["last_node_id"] == 80, "the document's id register is for top-level nodes"
    added = _sg(wf)["nodes"][-1]
    assert (added["id"], added["type"], added["pos"]) == (op["node_id"], "StringSource", op["pos"])


def _lora_graph() -> Graph:
    info = copy.deepcopy(_object_info())
    info["LoraLoaderModelOnly"] = {
        "input": {
            "required": {
                "model": ["MODEL"],
                "lora_name": [["head_swap.safetensors"]],
                "strength_model": ["FLOAT", {"default": 1.0}],
            }
        },
        "input_order": {"required": ["model", "lora_name", "strength_model"]},
        "output": ["MODEL"],
        "output_name": ["MODEL"],
        "category": "loaders",
        "display_name": "LoraLoaderModelOnly",
        "output_node": False,
        "python_module": "nodes",
    }
    return Graph.from_object_info(info)


def test_batch_puts_a_lora_between_the_interior_model_and_sampler(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: _lora_graph())
    before = _workflow()
    _sg(before)["nodes"].append(
        {"id": 2013, "type": "KSampler", "inputs": [{"name": "model", "type": "MODEL", "link": 9002}], "outputs": []}
    )
    _sg(before)["nodes"][2]["outputs"][0]["links"] = [9002]
    _sg(before)["links"].append(
        {"id": 9002, "origin_id": 2012, "origin_slot": 0, "target_id": 2013, "target_slot": 0, "type": "MODEL"}
    )
    env, wf = _apply(
        tmp_path,
        capsys,
        before,
        [
            {"op": "add_node", "class_type": "LoraLoaderModelOnly", "path": "70", "as": "lora"},
            {"op": "connect", "from": "70:2012.MODEL", "to": "$lora.model"},
            {"op": "connect", "from": "lora.MODEL", "to": "70:2013.model"},
            {"op": "set_widget", "node": "$lora", "widget": "strength_model", "value": 0.8},
        ],
    )
    assert env["ok"] is True, env
    add, feed, out, widget = env["data"]["ops"]
    assert env["data"]["aliases"] == {"lora": f"70:{add['node_id']}"}
    assert add["path"] == feed["path"] == out["path"] == ["70"]
    assert widget["path"] == ["70", str(add["node_id"])]
    assert [n["id"] for n in wf["nodes"]] == [70]
    model_links = [(row["origin_id"], row["target_id"]) for row in _sg(wf)["links"] if row["type"] == "MODEL"]
    assert model_links == [(2012, add["node_id"]), (add["node_id"], 2013)], "the direct link must be replaced"
    lora = next(n for n in _sg(wf)["nodes"] if n["id"] == add["node_id"])
    assert lora["widgets_values"] == ["head_swap.safetensors", 0.8]


def test_batch_can_delete_what_it_added_inside(tmp_path, capsys):
    env, wf = _apply(
        tmp_path,
        capsys,
        _workflow(),
        [
            {"op": "add_node", "class_type": "StringSource", "path": ["70"], "as": "s"},
            {"op": "delete_node", "node": "$s"},
        ],
    )
    assert env["ok"] is True, env
    assert [n["id"] for n in _sg(wf)["nodes"]] == [2005, 2011, 2012]


@pytest.mark.parametrize("path", ["5:70", "5/70", ["5", "70"], [5, 70]])
def test_nested_instance_path(path):
    wf, op = workflow_ops.add_node(_nested(), _graph(), "StringSource", path=path)
    assert op["path"] == ["5", "70"]
    assert _sg(wf)["nodes"][-1]["id"] == op["node_id"]
    assert [n["id"] for n in wf["definitions"]["subgraphs"][1]["nodes"]] == [70]


@pytest.mark.parametrize("path", ["70", 70, ["70"]])
def test_template_id_resolves_to_the_inserted_instance(path):
    """After the doc host's insert_workflow, instance 70 is `insert:<op>:root:node:70`."""
    wf = _workflow()
    wf["nodes"][0]["id"] = "insert:abc:root:node:70"
    wf, op = workflow_ops.add_node(wf, _graph(), "StringSource", path=path)
    assert op["path"] == ["insert:abc:root:node:70"]
    assert _sg(wf)["nodes"][-1]["id"] == op["node_id"]


def test_note_can_be_added_inside():
    wf, op = workflow_ops.add_node(_workflow(), _graph(), "Note", path="70", text="hello")
    assert op["path"] == ["70"]
    assert _sg(wf)["nodes"][-1]["widgets_values"] == ["hello"]


def test_default_position_is_beside_the_definition_nodes():
    wf = _workflow()
    wf["nodes"][0]["pos"] = [90000, 90000]
    for i, node in enumerate(_sg(wf)["nodes"]):
        node.update(pos=[i * 400, 0], size=[300, 100])
    specs = [
        {"op": "add_node", "class_type": "StringSource", "path": "70"},
        {"op": "add_node", "class_type": "StringSource"},
    ]
    wf, (inside, outside), _ = workflow_ops.apply_specs(wf, _graph(), specs)
    assert inside["pos"][0] < 5000
    assert outside["pos"][0] > 80000
    _, alone, _ = workflow_ops.apply_specs(_workflow(), _graph(), specs[1:])
    _, mixed, _ = workflow_ops.apply_specs(_workflow(), _graph(), specs)
    assert mixed[1]["pos"] == alone[0]["pos"], "an interior add must not move the top-level layout"


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (None, "got null"),
        ("", "must name a subgraph instance"),
        ([], "must name a subgraph instance"),
        ([""], "must name a subgraph instance"),
        ([["70"]], "must name a subgraph instance"),
        (True, "must name a subgraph instance"),
        ("404", "node 404 not found"),
        ("70:2005", "not a subgraph"),
        ("70:404", "interior node 404 not found"),
    ],
)
def test_bad_path_writes_nothing(tmp_path, capsys, path, message):
    before = _workflow()
    env, after = _apply(
        tmp_path,
        capsys,
        before,
        [
            {"op": "add_node", "class_type": "StringSource"},
            {"op": "add_node", "class_type": "StringSource", "path": path},
        ],
    )
    assert env["ok"] is False, env
    assert message in env["error"]["message"]
    assert after == before


def test_shared_definition_is_refused(tmp_path, capsys):
    before = _workflow(instances=2)
    path = _write(tmp_path, before)
    env = _run(["add-node", str(path), "StringSource", "--path", "70"], capsys)
    assert env["ok"] is False, env
    assert "2 instances" in env["error"]["message"]
    assert json.loads(path.read_text()) == before


def test_subgraph_definition_is_not_reused_inside_another():
    with pytest.raises(ValueError, match="top level only"):
        workflow_ops.add_node(_workflow(), _graph(), SG, path="70")


def test_replay_matches_the_minting_replica_and_is_idempotent():
    base = _workflow()
    _sg(base)["node_order"] = [2005, 2011, 2012]
    minted, op = workflow_ops.add_node(copy.deepcopy(base), _graph(), "StringSource", path="70")
    replayed = workflow_ops.apply_op(copy.deepcopy(base), op, None)
    assert workflow_ops.canonical(replayed) == workflow_ops.canonical(minted)
    assert _sg(replayed)["node_order"] == [2005, 2011, 2012, op["node_id"]]
    workflow_ops.apply_op(replayed, {**op, "op_id": "f" * 32}, None)
    assert [n["id"] for n in _sg(replayed)["nodes"]].count(op["node_id"]) == 1


@pytest.mark.parametrize("instances", [0, 2])
def test_replay_is_a_no_op_when_the_instance_is_gone_or_shared(instances):
    _, op = workflow_ops.add_node(_workflow(), _graph(), "StringSource", path="70")
    target = _workflow(instances=instances)
    before = copy.deepcopy(target)
    after = workflow_ops.apply_op(target, op, None)
    assert after["nodes"] == before["nodes"]
    assert after["definitions"] == before["definitions"]


def test_write_target_is_scoped_by_path():
    wf, add = workflow_ops.add_node(_workflow(), _graph(), "StringSource", path="70")
    _, delete = workflow_ops.delete_node(wf, _graph(), f"70:{add['node_id']}")
    assert workflow_ops._write_target(add) == ("node", ("70",), str(add["node_id"]))
    assert workflow_ops.detect_conflict(add, delete)
    top = {k: v for k, v in add.items() if k != "path"}
    assert not workflow_ops.detect_conflict(add, top)
