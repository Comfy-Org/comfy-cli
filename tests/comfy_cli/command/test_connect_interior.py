"""`workflow connect` between two nodes INSIDE one subgraph definition.

When interior links of a subgraph point at an input slot their target nodes
no longer have, the inputs they should feed sit empty. The repair is a
re-wire inside the definition (`70/2005.0` -> `70/2011.text_prompt`), but
connect used to refuse every interior address ("a link cannot cross a
subgraph boundary").

A link between two interior nodes of the same definition crosses no
boundary. connect now wires it and emits a `connect` op carrying the
instance `path`, the shape the doc host's applier (comfy-multi-player
applyInteriorConnect) already accepts. Crossing a boundary is still refused.
"""

from __future__ import annotations

import copy
import json

import pytest
from test_workflow_edit import (  # type: ignore[import-not-found]
    _object_info,
    _run,
    _write,
    reset_singleton,  # noqa: F401  (autouse fixture)
)

from comfy_cli import workflow_ops
from comfy_cli.command import workflow_edit
from comfy_cli.cql.engine import Graph

SG = "5a1c362b-0000-4000-8000-000000000070"


def _graph() -> Graph:
    info = copy.deepcopy(_object_info())
    info["StringSource"] = {
        "input": {"required": {"value": ["STRING", {"default": ""}]}},
        "input_order": {"required": ["value"]},
        "output": ["STRING"],
        "output_name": ["STRING"],
        "category": "utils",
        "display_name": "String Source",
        "output_node": False,
        "python_module": "nodes",
    }
    return Graph.from_object_info(info)


@pytest.fixture(autouse=True)
def patched_graph(monkeypatch):
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: _graph())


def _workflow(instances: int = 1) -> dict:
    nodes = [{"id": 70 + i, "type": SG, "pos": [0, 0], "inputs": [], "outputs": []} for i in range(instances)]
    return {
        "last_node_id": 80,
        "last_link_id": 0,
        "nodes": nodes,
        "links": [],
        "definitions": {
            "subgraphs": [
                {
                    "id": SG,
                    "name": "Region prompts",
                    "inputs": [],
                    "outputs": [],
                    "nodes": [
                        {
                            "id": 2005,
                            "type": "StringSource",
                            "inputs": [{"name": "value", "type": "STRING", "widget": {"name": "value"}, "link": None}],
                            "outputs": [{"name": "STRING", "type": "STRING", "links": [9001]}],
                            "widgets_values": ["a red car"],
                        },
                        {
                            "id": 2011,
                            "type": "CLIPTextEncode",
                            "inputs": [
                                {"name": "clip", "type": "CLIP", "link": None},
                                {"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": None},
                            ],
                            "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": []}],
                            "widgets_values": [""],
                        },
                        {
                            "id": 2012,
                            "type": "CheckpointLoaderSimple",
                            "inputs": [],
                            "outputs": [
                                {"name": "MODEL", "type": "MODEL", "links": []},
                                {"name": "CLIP", "type": "CLIP", "links": []},
                                {"name": "VAE", "type": "VAE", "links": []},
                            ],
                            "widgets_values": ["a.safetensors"],
                        },
                    ],
                    # The stale row: aimed at input slot 6, which 2011 does not have.
                    "links": [
                        {
                            "id": 9001,
                            "origin_id": 2005,
                            "origin_slot": 0,
                            "target_id": 2011,
                            "target_slot": 6,
                            "type": "STRING",
                        }
                    ],
                }
            ]
        },
    }


def _sg(wf: dict) -> dict:
    return wf["definitions"]["subgraphs"][0]


def _node(wf: dict, nid: int) -> dict:
    return next(n for n in _sg(wf)["nodes"] if n["id"] == nid)


def test_connect_two_interior_nodes_wires_inside_the_definition(tmp_path, capsys):
    path = _write(tmp_path, _workflow())
    env = _run(["connect", str(path), "70/2005.STRING", "70/2011.text"], capsys)
    assert env["ok"] is True, env
    op = env["data"]["op"]
    assert op["op"] == "connect"
    assert op["path"] == ["70"]
    assert (str(op["from_node"]), op["from_slot"], str(op["to_node"]), op["to_slot"]) == ("2005", 0, "2011", 1)
    assert op["link_type"] == "STRING"
    import json

    wf = json.loads(path.read_text())
    link_id = op["link_id"]
    assert _node(wf, 2011)["inputs"][1]["link"] == link_id
    assert link_id in _node(wf, 2005)["outputs"][0]["links"]
    row = next(lk for lk in _sg(wf)["links"] if lk["id"] == link_id)
    assert (row["origin_id"], row["origin_slot"], row["target_id"], row["target_slot"]) == (2005, 0, 2011, 1)
    # Top level untouched.
    assert wf["links"] == []


def test_interior_connect_into_a_link_input_by_slot_name(tmp_path, capsys):
    path = _write(tmp_path, _workflow())
    env = _run(["connect", str(path), "70/2012.CLIP", "70/2011.clip"], capsys)
    assert env["ok"] is True, env
    assert env["data"]["op"]["to_slot"] == 0


def test_interior_connect_replaces_the_incumbent_link(tmp_path, capsys):
    import json

    path = _write(tmp_path, _workflow())
    first = _run(["connect", str(path), "70/2005.STRING", "70/2011.text", "--base-version", "1"], capsys)
    second = _run(["connect", str(path), "70/2005.STRING", "70/2011.text", "--base-version", "2"], capsys)
    first_id, second_id = first["data"]["op"]["link_id"], second["data"]["op"]["link_id"]
    wf = json.loads(path.read_text())
    ids = [lk["id"] for lk in _sg(wf)["links"]]
    assert second_id in ids and first_id not in ids
    assert _node(wf, 2011)["inputs"][1]["link"] == second_id
    assert first_id not in _node(wf, 2005)["outputs"][0]["links"]


def test_disconnect_interior_link_removes_both_endpoint_references(tmp_path, capsys):
    import json

    path = _write(tmp_path, _workflow())
    connected = _run(["connect", str(path), "70/2005.STRING", "70/2011.text"], capsys)
    link_id = connected["data"]["op"]["link_id"]

    disconnected = _run(["disconnect", str(path), "70/2011.text"], capsys)

    assert disconnected["ok"] is True, disconnected
    op = disconnected["data"]["op"]
    assert op["path"] == ["70"]
    assert (str(op["to_node"]), op["to_slot"], op["link_id"]) == ("2011", 1, link_id)
    wf = json.loads(path.read_text())
    assert link_id not in [link["id"] for link in _sg(wf)["links"]]
    assert _node(wf, 2011)["inputs"][1]["link"] is None
    assert link_id not in _node(wf, 2005)["outputs"][0]["links"]


def test_interior_disconnect_op_replays_to_the_same_document():
    base = _workflow()
    graph = _graph()
    wired, _ = workflow_ops.connect(copy.deepcopy(base), graph, "70/2005", "STRING", "70/2011", "text")
    out, op = workflow_ops.disconnect(copy.deepcopy(wired), graph, "70/2011", "text")

    replayed = workflow_ops.apply_op(copy.deepcopy(wired), op, graph)

    assert replayed["definitions"] == out["definitions"]
    assert workflow_ops._write_target(op) == ("input", ("70",), "2011", 1)


def test_delete_interior_node_removes_it_and_its_definition_links(tmp_path, capsys):
    import json

    base = _workflow()
    base["definitions"]["subgraphs"][0]["links"].append(
        {"id": 9002, "origin_id": 2012, "origin_slot": 1, "target_id": 2011, "target_slot": 0, "type": "CLIP"}
    )
    _node(base, 2012)["outputs"][1]["links"] = [9002]
    _node(base, 2011)["inputs"][0]["link"] = 9002
    path = _write(tmp_path, base)

    env = _run(["delete-node", str(path), "70/2012"], capsys)

    assert env["ok"] is True, env
    op = env["data"]["op"]
    assert op["path"] == ["70"]
    assert op["node_id"] == 2012
    assert op["removed_links"] == [9002]
    result = json.loads(path.read_text())
    assert [node["id"] for node in _sg(result)["nodes"]] == [2005, 2011]
    assert [link["id"] for link in _sg(result)["links"]] == [9001]
    assert _node(result, 2011)["inputs"][0]["link"] is None
    assert result["nodes"][0]["id"] == 70


def test_delete_interior_node_scrubs_its_links_from_the_boundary_slots(tmp_path, capsys):
    import json

    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [{"id": "in-clip", "name": "clip", "type": "CLIP", "linkIds": [9101, 9103]}]
    sg["outputs"] = [{"id": "out-cond", "name": "CONDITIONING", "type": "CONDITIONING", "linkIds": [9102]}]
    sg["links"] += [
        {"id": 9101, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 0, "type": "CLIP"},
        {"id": 9102, "origin_id": 2011, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "CONDITIONING"},
        # The same boundary input also feeds a surviving node; that id must stay.
        {"id": 9103, "origin_id": -10, "origin_slot": 0, "target_id": 2005, "target_slot": 0, "type": "CLIP"},
    ]
    _node(base, 2011)["inputs"][0]["link"] = 9101
    _node(base, 2011)["outputs"][0]["links"] = [9102]
    _node(base, 2005)["inputs"][0]["link"] = 9103
    path = _write(tmp_path, base)

    env = _run(["delete-node", str(path), "70/2011"], capsys)

    assert env["ok"] is True, env
    result = _sg(json.loads(path.read_text()))
    assert result["inputs"][0]["linkIds"] == [9103]
    assert result["outputs"][0]["linkIds"] == []
    assert [link["id"] for link in result["links"]] == [9103]
    replayed = workflow_ops.apply_op(copy.deepcopy(base), env["data"]["op"], _graph())
    assert _sg(replayed)["inputs"] == result["inputs"]
    assert _sg(replayed)["outputs"] == result["outputs"]


def test_delete_interior_node_demotes_its_promotion_and_realigns_the_host(tmp_path, capsys):
    """Deleting a node that backs a promoted widget removes the promotion too:
    the definition loses that input and the host's remaining values shift onto
    the surviving widgets (issue #1316) — declared and legacy alike."""
    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [
        {"id": "in-text", "name": "prompt", "type": "STRING", "linkIds": [9101]},
        {"id": "in-tail", "name": "tail", "type": "STRING", "linkIds": [9103]},
    ]
    sg["links"] += [
        {"id": 9101, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"},
        {"id": 9103, "origin_id": -10, "origin_slot": 1, "target_id": 2005, "target_slot": 0, "type": "STRING"},
    ]
    _node(base, 2011)["inputs"][1]["link"] = 9101
    _node(base, 2005)["inputs"][0]["link"] = 9103
    base["nodes"][0]["widgets_values"] = ["the prompt text", "the tail text"]

    legacy = copy.deepcopy(_workflow())
    legacy["nodes"][0]["properties"] = {"proxyWidgets": [["-1", "preview1"], ["2012", "ckpt_name"], ["2005", "value"]]}
    legacy["nodes"][0]["widgets_values"] = ["p1", "b.safetensors", "v1"]

    for workflow, target in ((base, "70/2011"), (legacy, "70/2012")):
        path = _write(tmp_path, workflow)

        env = _run(["delete-node", str(path), target], capsys)

        assert env["ok"] is True, env
        result = json.loads(path.read_text())
        rsg = _sg(result)
        assert rsg["inputs"][0]["name"] != ("prompt" if target == "70/2011" else "ckpt_name")
        assert [n["id"] for n in rsg["nodes"]] == ([2005, 2012] if target == "70/2011" else [2005, 2011])
        kept_value = "the tail text" if target == "70/2011" else "v1"
        assert result["nodes"][0]["widgets_values"] == [kept_value]

        replayed = workflow_ops.apply_op(copy.deepcopy(workflow), env["data"]["op"], _graph())
        assert _sg(replayed) == rsg
        assert replayed["nodes"][0]["widgets_values"] == result["nodes"][0]["widgets_values"]


def test_legacy_demote_removes_the_migration_name_of_the_deleted_entry(tmp_path, capsys):
    """A legacy layout whose two entries expose the SAME widget name gets
    migration names ``value`` and ``value_1``. Deleting the second entry's
    source must remove ``value_1``: the raw proxy name no longer addresses
    it, and removing IT would take the other node's promotion while keeping
    the deleted one's value (second-round review finding)."""
    legacy = copy.deepcopy(_workflow())
    sg = _sg(legacy)
    sg["nodes"].append(
        {
            "id": 2006,
            "type": "StringSource",
            "inputs": [{"name": "value", "type": "STRING", "widget": {"name": "value"}, "link": None}],
            "outputs": [{"name": "STRING", "type": "STRING", "links": [9006]}],
            "widgets_values": ["v2"],
        }
    )
    legacy["nodes"][0]["properties"] = {"proxyWidgets": [["2005", "value"], ["2006", "value"]]}
    legacy["nodes"][0]["widgets_values"] = ["v1", "v2"]
    path = _write(tmp_path, legacy)

    env = _run(["delete-node", str(path), "70/2006"], capsys)

    assert env["ok"] is True, env
    assert env["data"]["op"]["demote_promotions"]["removed"] == ["value_1"]
    result = json.loads(path.read_text())
    rsg = _sg(result)
    assert [i["name"] for i in rsg["inputs"]] == ["value"]
    assert result["nodes"][0]["widgets_values"] == ["v1"]
    assert [n["id"] for n in rsg["nodes"]] == [2005, 2011, 2012]

    replayed = workflow_ops.apply_op(copy.deepcopy(legacy), env["data"]["op"], _graph())
    assert _sg(replayed) == rsg
    assert replayed["nodes"][0]["widgets_values"] == ["v1"]


def test_interior_set_widget_after_interior_delete_is_a_no_op_in_either_order():
    base = _workflow()
    graph = _graph()
    _, delete = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/2012", actor="a", base_version=1)
    _, write = workflow_ops.set_widget(copy.deepcopy(base), graph, "70/2012", "ckpt_name", "b.safetensors", actor="b")

    results = []
    for ops in ((delete, write), (write, delete)):
        doc = copy.deepcopy(base)
        for op in ops:
            workflow_ops.apply_op(doc, copy.deepcopy(op), graph)
        results.append(doc["definitions"])

    assert results[0] == results[1]
    assert [node["id"] for node in _sg({"definitions": results[0]})["nodes"]] == [2005, 2011]


def test_interior_delete_op_replays_to_the_same_document():
    base = _workflow()
    graph = _graph()
    out, op = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/2012", actor="agent", base_version=4)

    replayed = workflow_ops.apply_op(copy.deepcopy(base), copy.deepcopy(op), graph)

    assert replayed["definitions"] == out["definitions"]
    assert workflow_ops._write_target(op) == ("node", ("70",), "2012")


def test_delete_interior_node_refuses_a_shared_definition_without_writing(tmp_path, capsys):
    path = _write(tmp_path, _workflow(instances=2))
    before = path.read_bytes()

    env = _run(["delete-node", str(path), "70/2012"], capsys)

    assert env["ok"] is False
    assert "shares its definition" in env["error"]["message"]
    assert path.read_bytes() == before


def test_interior_grown_reconnect_and_disconnect_share_path_register():
    base = _workflow()
    _node(base, 2011)["inputs"][1]["grow_id"] = 7001
    wired, reconnect = workflow_ops.connect(
        copy.deepcopy(base),
        _graph(),
        "70/2005",
        "STRING",
        "70/2011",
        "text",
        actor="agent",
        base_version=5,
    )
    _, disconnect = workflow_ops.disconnect(
        copy.deepcopy(wired),
        _graph(),
        "70/2011",
        "text",
        actor="human",
        base_version=9,
    )

    assert reconnect["grow_id"] == disconnect["grow_id"] == 7001
    target = ("input", ("70",), "2011", "grow_id", 7001)
    assert workflow_ops._write_target(reconnect) == target
    assert workflow_ops._write_target(disconnect) == target
    results = []
    for order in ((reconnect, disconnect), (disconnect, reconnect)):
        result = copy.deepcopy(base)
        for op in order:
            workflow_ops.apply_op(result, copy.deepcopy(op), _graph())
        results.append(result)
    assert workflow_ops.canonical(results[0]) == workflow_ops.canonical(results[1])
    assert _node(results[0], 2011)["inputs"][1]["link"] is None


def test_interior_grown_disconnect_follows_identity_after_slot_shift():
    base = _workflow()
    _node(base, 2011)["inputs"][1]["grow_id"] = 7001
    wired, _ = workflow_ops.connect(
        copy.deepcopy(base), _graph(), "70/2005", "STRING", "70/2011", "text", base_version=5
    )
    _, disconnect = workflow_ops.disconnect(copy.deepcopy(wired), _graph(), "70/2011", "text", base_version=9)
    link_id = disconnect["link_id"]
    shifted = copy.deepcopy(wired)
    _node(shifted, 2011)["inputs"].insert(0, {"name": "new", "type": "STRING", "link": None})
    for link in _sg(shifted)["links"]:
        if link["id"] == link_id:
            link["target_slot"] = 2

    workflow_ops.apply_op(shifted, disconnect, _graph())

    assert _node(shifted, 2011)["inputs"][0]["link"] is None
    grown = next(inp for inp in _node(shifted, 2011)["inputs"] if inp.get("grow_id") == 7001)
    assert grown["link"] is None
    assert link_id not in [link["id"] for link in _sg(shifted)["links"]]


def test_disconnect_interior_link_from_boundary_is_refused(tmp_path, capsys):
    wf = _workflow()
    sg = _sg(wf)
    sg["inputs"] = [{"id": "in-1", "name": "prompt", "type": "STRING", "linkIds": [8001]}]
    sg["links"].append(
        {"id": 8001, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"}
    )
    _node(wf, 2011)["inputs"][1]["link"] = 8001
    path = _write(tmp_path, wf)

    env = _run(["disconnect", str(path), "70/2011.text"], capsys)

    assert env["ok"] is False
    assert "crosses the subgraph boundary" in env["error"]["message"]


def test_disconnect_shared_interior_definition_is_refused(tmp_path, capsys):
    wf = _workflow(instances=2)
    _node(wf, 2011)["inputs"][1]["link"] = 9001
    path = _write(tmp_path, wf)

    env = _run(["disconnect", str(path), "70/2011.text"], capsys)

    assert env["ok"] is False
    assert "2 instances" in env["error"]["message"]


def test_disconnect_legacy_name_keyed_shared_definition_is_refused(tmp_path, capsys):
    wf = _workflow(instances=2)
    definition = _sg(wf)
    definition.pop("id")
    definition["name"] = "Legacy region prompts"
    for host in wf["nodes"]:
        host["type"] = definition["name"]
    _node(wf, 2011)["inputs"][1]["link"] = 9001
    definition["links"][0]["target_slot"] = 1
    path = _write(tmp_path, wf)

    env = _run(["disconnect", str(path), "70/2011.text"], capsys)

    assert env["ok"] is False
    assert "2 instances" in env["error"]["message"]


def test_replayed_disconnect_refuses_a_definition_that_became_shared():
    graph = _graph()
    wired, _ = workflow_ops.connect(copy.deepcopy(_workflow()), graph, "70/2005", "STRING", "70/2011", "text")
    _, disconnect = workflow_ops.disconnect(copy.deepcopy(wired), graph, "70/2011", "text", base_version=9)
    shared = copy.deepcopy(wired)
    shared["nodes"].append({"id": 71, "type": SG, "pos": [0, 0], "inputs": [], "outputs": []})

    workflow_ops.apply_op(shared, disconnect, graph)

    assert _node(shared, 2011)["inputs"][1]["link"] == disconnect["link_id"]


def test_replayed_disconnect_does_not_remove_a_new_boundary_link():
    graph = _graph()
    wired, _ = workflow_ops.connect(copy.deepcopy(_workflow()), graph, "70/2005", "STRING", "70/2011", "text")
    _, disconnect = workflow_ops.disconnect(copy.deepcopy(wired), graph, "70/2011", "text", base_version=9)
    definition = _sg(wired)
    link = next(row for row in definition["links"] if row["id"] == disconnect["link_id"])
    link["origin_id"] = -10
    definition["inputs"] = [{"id": "in-1", "name": "prompt", "type": "STRING", "linkIds": [disconnect["link_id"]]}]

    workflow_ops.apply_op(wired, disconnect, graph)

    assert _node(wired, 2011)["inputs"][1]["link"] == disconnect["link_id"]
    assert disconnect["link_id"] in definition["inputs"][0]["linkIds"]


def test_interior_connect_type_mismatch_is_refused(tmp_path, capsys):
    path = _write(tmp_path, _workflow())
    env = _run(["connect", str(path), "70/2012.MODEL", "70/2011.clip"], capsys)
    assert env["ok"] is False
    assert "type mismatch" in env["error"]["message"]


def test_crossing_the_boundary_is_still_refused(tmp_path, capsys):
    wf = _workflow()
    wf["nodes"].append(
        {"id": 9, "type": "EmptyLatentImage", "inputs": [], "outputs": [{"name": "LATENT", "type": "LATENT"}]}
    )
    path = _write(tmp_path, wf)
    env = _run(["connect", str(path), "9.LATENT", "70/2011.text"], capsys)
    assert env["ok"] is False
    assert "inside subgraph 70" in env["error"]["message"]


def test_a_shared_definition_is_refused(tmp_path, capsys):
    path = _write(tmp_path, _workflow(instances=2))
    env = _run(["connect", str(path), "70/2005.STRING", "70/2011.text"], capsys)
    assert env["ok"] is False
    assert "2 instances" in env["error"]["message"]


def test_the_op_replays_to_the_same_document():
    wf = _workflow()
    graph = _graph()
    out, op = workflow_ops.connect(copy.deepcopy(wf), graph, "70/2005", "STRING", "70/2011", "text")
    replayed = workflow_ops.apply_op(copy.deepcopy(wf), op, graph)
    assert replayed["definitions"] == out["definitions"]
    assert workflow_ops._write_target(op) == ("input", ("70",), "2011", 1)


def test_print_before_and_after_the_rewire():
    """Before: print names the stale row and the exact re-wire. After: the
    interior input renders from its source and the row is called a harmless
    leftover, so a caller is not sent round the loop again."""
    from comfy_cli.workflow_print import render_py

    wf = _workflow()
    graph = _graph()
    before = render_py(copy.deepcopy(wf), graph)
    (stale,) = [w for w in before.warnings if "link 9001" in w]
    assert "`connect 70/2005.0 70/2011.<input>`" in stale
    out, _op = workflow_ops.connect(wf, graph, "70/2005", "STRING", "70/2011", "text")
    after = render_py(out, graph)
    (leftover,) = [w for w in after.warnings if "link 9001" in w]
    assert "nothing needs re-wiring" in leftover and "'text'" in leftover
    assert "text=string_source" in after.source


def test_replacing_a_boundary_link_drops_it_from_the_boundary_input():
    wf = _workflow()
    sg = _sg(wf)
    sg["inputs"] = [{"id": "in-1", "name": "prompt", "type": "STRING", "linkIds": [8001, 8002]}]
    sg["links"].append(
        {"id": 8001, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"}
    )
    _node(wf, 2011)["inputs"][1]["link"] = 8001
    out, op = workflow_ops.connect(wf, _graph(), "70/2005", "STRING", "70/2011", "text")
    assert _sg(out)["inputs"][0]["linkIds"] == [8002]
    assert 8001 not in [lk["id"] for lk in _sg(out)["links"]]


OUTER = "5a1c362b-0000-4000-8000-0000000000aa"


def _nested_workflow(outer_instances: int) -> dict:
    """``outer_instances`` top-level instances of OUTER, whose definition holds
    ONE instance (node 300) of the inner definition SG. Each OUTER instance
    therefore carries its own live SG instance, all sharing SG's one body."""
    wf = _workflow(instances=0)
    wf["nodes"] = [
        {"id": 80 + i, "type": OUTER, "pos": [0, 0], "inputs": [], "outputs": []} for i in range(outer_instances)
    ]
    wf["definitions"]["subgraphs"].append(
        {
            "id": OUTER,
            "name": "Outer",
            "inputs": [],
            "outputs": [],
            "nodes": [{"id": 300, "type": SG, "pos": [0, 0], "inputs": [], "outputs": []}],
            "links": [],
        }
    )
    return wf


def test_a_definition_shared_through_its_ancestor_is_refused(tmp_path, capsys):
    # Two OUTER instances each hold one SG instance: SG has 2 live instances,
    # though its body appears once in OUTER's definition. Wiring inside it
    # would rewire both, so connect must refuse as for a flat shared def.
    path = _write(tmp_path, _nested_workflow(outer_instances=2))
    before = path.read_text()
    env = _run(["connect", str(path), "80/300/2005.STRING", "80/300/2011.text"], capsys)
    assert env["ok"] is False, env
    assert "2 instances" in env["error"]["message"]
    assert path.read_text() == before


def test_a_nested_single_instance_definition_is_wired(tmp_path, capsys):
    path = _write(tmp_path, _nested_workflow(outer_instances=1))
    env = _run(["connect", str(path), "80/300/2005.STRING", "80/300/2011.text"], capsys)
    assert env["ok"] is True, env
    assert env["data"]["op"]["path"] == ["80", "300"]


def test_instance_count_multiplies_through_ancestors():
    assert workflow_ops._definition_instance_count(_nested_workflow(3), SG) == 3
    assert workflow_ops._definition_instance_count(_nested_workflow(3), OUTER) == 3


def test_instance_count_terminates_on_a_self_instantiating_definition():
    wf = _workflow(instances=1)
    _sg(wf)["nodes"].append({"id": 2099, "type": SG, "pos": [0, 0], "inputs": [], "outputs": []})
    # A definition that names itself cannot be expanded; it must not hang and
    # must report it as shared (more than one live instance).
    assert workflow_ops._definition_instance_count(wf, SG) > 1


def test_delete_preserves_a_concurrent_write_to_a_surviving_widget(tmp_path, capsys):
    """Replay is identity-based: a write to a surviving widget that lands
    between planning and applying this delete is not overwritten by the
    creation-time values (issue #1316 + review)."""
    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [
        {"id": "in-a", "name": "a", "type": "STRING", "linkIds": [9101]},
        {"id": "in-b", "name": "b", "type": "STRING", "linkIds": [9102]},
    ]
    sg["links"] += [
        {"id": 9101, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"},
        {"id": 9102, "origin_id": -10, "origin_slot": 1, "target_id": 2005, "target_slot": 0, "type": "STRING"},
    ]
    _node(base, 2011)["inputs"][1]["link"] = 9101
    _node(base, 2005)["inputs"][0]["link"] = 9102
    base["nodes"][0]["widgets_values"] = ["a-value", "b-value"]

    _, delete_op = workflow_ops.delete_node(copy.deepcopy(base), _graph(), "70/2011", actor="a", base_version=1)

    # a concurrent write to the survivor lands first
    concurrent = copy.deepcopy(base)
    concurrent["nodes"][0]["widgets_values"] = ["a-value", "b-CHANGED"]
    replayed = workflow_ops.apply_op(concurrent, copy.deepcopy(delete_op), _graph())

    result = _sg(replayed)
    assert [i["name"] for i in result["inputs"]] == ["b"]
    assert replayed["nodes"][0]["widgets_values"] == ["b-CHANGED"]


def test_two_demotions_of_sibling_inputs_compose(tmp_path, capsys):
    """Two independently planned demotes applied in sequence leave the host
    with neither value — no snapshot residue (issue #1316 + review)."""
    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [
        {"id": "in-a", "name": "a", "type": "STRING", "linkIds": [9101]},
        {"id": "in-b", "name": "b", "type": "STRING", "linkIds": [9102]},
    ]
    sg["links"] += [
        {"id": 9101, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"},
        {"id": 9102, "origin_id": -10, "origin_slot": 1, "target_id": 2005, "target_slot": 0, "type": "STRING"},
    ]
    _node(base, 2011)["inputs"][1]["link"] = 9101
    _node(base, 2005)["inputs"][0]["link"] = 9102
    base["nodes"][0]["widgets_values"] = ["a-value", "b-value"]

    graph = _graph()
    _, op_a = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/2011", actor="a", base_version=1)
    _, op_b = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/2005", actor="b", base_version=1)

    doc = copy.deepcopy(base)
    workflow_ops.apply_op(doc, copy.deepcopy(op_a), graph)
    workflow_ops.apply_op(doc, copy.deepcopy(op_b), graph)

    assert _sg(doc)["inputs"] == []
    assert doc["nodes"][0]["widgets_values"] == []


def test_delete_removes_parent_links_into_the_demoted_input(tmp_path, capsys):
    """A parent-scope link into a demoted host input is removed with it, the
    surviving link re-indexes, and the source output drops the dead reference."""
    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [
        {"id": "in-a", "name": "a", "type": "STRING", "linkIds": [9101]},
        {"id": "in-b", "name": "b", "type": "STRING", "linkIds": [9102]},
    ]
    sg["links"] += [
        {"id": 9101, "origin_id": -10, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"},
        {"id": 9102, "origin_id": -10, "origin_slot": 1, "target_id": 2005, "target_slot": 0, "type": "STRING"},
    ]
    _node(base, 2011)["inputs"][1]["link"] = 9101
    _node(base, 2005)["inputs"][0]["link"] = 9102
    base["nodes"][0]["widgets_values"] = ["a-value", "b-value"]
    base["nodes"][0]["inputs"] = [
        {"name": "a", "type": "STRING", "link": 4242},
        {"name": "b", "type": "STRING", "link": 4243},
    ]
    base["links"] = [[4242, 99, 0, 70, 0, "STRING"], [4243, 99, 0, 70, 1, "STRING"]]
    base["nodes"].append(
        {
            "id": 99,
            "type": "StringSource",
            "inputs": [],
            "outputs": [{"name": "STRING", "type": "STRING", "links": [4242, 4243]}],
            "widgets_values": ["src"],
        }
    )

    out, _op = workflow_ops.delete_node(copy.deepcopy(base), _graph(), "70/2011", actor="a", base_version=1)

    host = out["nodes"][0]
    assert [i["name"] for i in host["inputs"]] == ["b"]
    assert out["links"] == [[4243, 99, 0, 70, 0, "STRING"]]
    src = next(n for n in out["nodes"] if n["id"] == 99)
    assert src["outputs"][0]["links"] == [4243]


def test_nested_demote_realigns_the_ancestor_host(tmp_path, capsys):
    """Deleting the source behind a nested promoted input demotes it, and the
    OUTER host's values shift with it: `ob` keeps its own value instead of
    inheriting the removed `oa`'s slot (review finding on this PR)."""
    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [
        {"id": "in-oa", "name": "oa", "type": "STRING", "linkIds": [9201]},
        {"id": "in-ob", "name": "ob", "type": "STRING", "linkIds": [9202]},
    ]
    inner_def = {
        "id": "inner-def-1",
        "name": "Inner",
        "inputs": [
            {"id": "ia", "name": "ia", "type": "STRING", "linkIds": [9301]},
            {"id": "ib", "name": "ib", "type": "STRING", "linkIds": [9302]},
        ],
        "outputs": [],
        "nodes": [
            {
                "id": 301,
                "type": "StringSource",
                "inputs": [{"name": "value", "type": "STRING", "widget": {"name": "value"}, "link": 9301}],
                "outputs": [{"name": "STRING", "type": "STRING", "links": []}],
                "widgets_values": ["deep-a"],
            },
            {
                "id": 302,
                "type": "StringSource",
                "inputs": [{"name": "value", "type": "STRING", "widget": {"name": "value"}, "link": 9302}],
                "outputs": [{"name": "STRING", "type": "STRING", "links": []}],
                "widgets_values": ["deep-b"],
            },
        ],
        "links": [
            {"id": 9301, "origin_id": -10, "origin_slot": 0, "target_id": 301, "target_slot": 0, "type": "STRING"},
            {"id": 9302, "origin_id": -10, "origin_slot": 1, "target_id": 302, "target_slot": 0, "type": "STRING"},
        ],
    }
    base["definitions"]["subgraphs"].append(inner_def)
    sg["nodes"].append(
        {
            "id": 300,
            "type": "inner-def-1",
            "inputs": [
                {"name": "ia", "type": "STRING", "link": 9201},
                {"name": "ib", "type": "STRING", "link": 9202},
            ],
            "outputs": [],
            "widgets_values": ["A", "B"],
        }
    )
    sg["links"] += [
        {"id": 9201, "origin_id": -10, "origin_slot": 0, "target_id": 300, "target_slot": 0, "type": "STRING"},
        {"id": 9202, "origin_id": -10, "origin_slot": 1, "target_id": 300, "target_slot": 1, "type": "STRING"},
    ]
    base["nodes"][0]["widgets_values"] = ["OA-value", "OB-value"]
    path = _write(tmp_path, base)

    env = _run(["delete-node", str(path), "70/300/301"], capsys)

    assert env["ok"] is True, env
    result = json.loads(path.read_text())
    assert result["nodes"][0]["widgets_values"] == ["OB-value"]
    inner_host = [n for n in _sg(result)["nodes"] if n["id"] == 300][0]
    assert inner_host["widgets_values"] == ["B"]
    replayed = workflow_ops.apply_op(copy.deepcopy(base), env["data"]["op"], _graph())
    assert replayed["nodes"][0]["widgets_values"] == ["OB-value"]
    assert _sg(replayed) == _sg(result)


def _nested_ancestor_workflow() -> dict:
    """The nested fixture with THREE promoted inputs: outer ``oa/ob/oc``
    project through inner ``ia/ib/ic``, each backed by its own StringSource
    (301/302/303). The OUTER host's ``widgets_values`` is the array under
    realignment."""
    base = _workflow()
    sg = _sg(base)
    sg["inputs"] = [
        {"id": "in-oa", "name": "oa", "type": "STRING", "linkIds": [9201]},
        {"id": "in-ob", "name": "ob", "type": "STRING", "linkIds": [9202]},
        {"id": "in-oc", "name": "oc", "type": "STRING", "linkIds": [9203]},
    ]
    inner_def = {
        "id": "inner-def-1",
        "name": "Inner",
        "inputs": [
            {"id": "ia", "name": "ia", "type": "STRING", "linkIds": [9301]},
            {"id": "ib", "name": "ib", "type": "STRING", "linkIds": [9302]},
            {"id": "ic", "name": "ic", "type": "STRING", "linkIds": [9303]},
        ],
        "outputs": [],
        "nodes": [
            {
                "id": nid,
                "type": "StringSource",
                "inputs": [{"name": "value", "type": "STRING", "widget": {"name": "value"}, "link": link}],
                "outputs": [{"name": "STRING", "type": "STRING", "links": []}],
                "widgets_values": [f"deep-{name}"],
            }
            for nid, name, link in ((301, "a", 9301), (302, "b", 9302), (303, "c", 9303))
        ],
        "links": [
            {"id": 9301, "origin_id": -10, "origin_slot": 0, "target_id": 301, "target_slot": 0, "type": "STRING"},
            {"id": 9302, "origin_id": -10, "origin_slot": 1, "target_id": 302, "target_slot": 0, "type": "STRING"},
            {"id": 9303, "origin_id": -10, "origin_slot": 2, "target_id": 303, "target_slot": 0, "type": "STRING"},
        ],
    }
    base["definitions"]["subgraphs"].append(inner_def)
    sg["nodes"].append(
        {
            "id": 300,
            "type": "inner-def-1",
            "inputs": [
                {"name": "ia", "type": "STRING", "link": 9201},
                {"name": "ib", "type": "STRING", "link": 9202},
                {"name": "ic", "type": "STRING", "link": 9203},
            ],
            "outputs": [],
            "widgets_values": ["A", "B", "C"],
        }
    )
    sg["links"] += [
        {"id": 9201, "origin_id": -10, "origin_slot": 0, "target_id": 300, "target_slot": 0, "type": "STRING"},
        {"id": 9202, "origin_id": -10, "origin_slot": 1, "target_id": 300, "target_slot": 1, "type": "STRING"},
        {"id": 9203, "origin_id": -10, "origin_slot": 2, "target_id": 300, "target_slot": 2, "type": "STRING"},
    ]
    base["nodes"][0]["widgets_values"] = ["OA-value", "OB-value", "OC-value"]
    return base


def _two_input_nested() -> dict:
    """The same nested fixture trimmed to two promoted inputs (oa/ob through
    ia/ib) - the shape the interior-connect identity findings use."""
    base = _nested_ancestor_workflow()
    sg = _sg(base)
    sg["inputs"] = sg["inputs"][:2]
    inner = [d for d in base["definitions"]["subgraphs"] if d["id"] == "inner-def-1"][0]
    inner["inputs"] = inner["inputs"][:2]
    inner["nodes"] = inner["nodes"][:2]
    inner["links"] = inner["links"][:2]
    host = [n for n in sg["nodes"] if n["id"] == 300][0]
    host["inputs"] = host["inputs"][:2]
    host["widgets_values"] = host["widgets_values"][:2]
    sg["links"] = [lk for lk in sg["links"] if lk["id"] in (9201, 9202)]
    base["nodes"][0]["widgets_values"] = base["nodes"][0]["widgets_values"][:2]
    return base


def test_two_nested_demotions_realign_the_ancestor_live(tmp_path, capsys):
    """Two INDEPENDENTLY planned nested demotions converge on one ancestor
    array in either order. The plan's survivor count cannot decide it - the
    second demote sees a length equal to its plan - so the ancestor's
    widget set is read from the live document and each survivor's value from
    the layout the writes resolved against (review: two independently
    planned nested demotions satisfy the length check while the array stays
    misaligned)."""
    base = _nested_ancestor_workflow()
    graph = _graph()
    _, del_a = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/301", actor="a", base_version=1)
    _, del_b = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/302", actor="b", base_version=1)

    ab = copy.deepcopy(base)
    workflow_ops.apply_op(ab, copy.deepcopy(del_a), graph)
    workflow_ops.apply_op(ab, copy.deepcopy(del_b), graph)
    ba = copy.deepcopy(base)
    workflow_ops.apply_op(ba, copy.deepcopy(del_b), graph)
    workflow_ops.apply_op(ba, copy.deepcopy(del_a), graph)

    # Only oc is still widget-backed; its positional value is C's, not
    # whatever slot the compaction left underneath it.
    assert ab["nodes"][0]["widgets_values"] == ["OC-value"]
    assert ba["nodes"][0]["widgets_values"] == ["OC-value"]
    assert _sg(ab) == _sg(ba)


def test_an_unrelated_unlink_does_not_shift_the_realigned_value(tmp_path, capsys):
    """A demote replayed AFTER an interior connect (which unlinked the
    promoted input's boundary link without realigning the ancestor array)
    still reads each survivor's value from where it SITS: the live ordinal
    re-indexes survivors onto the head of the stale array and would hand
    `ob` the removed `oa`'s value."""
    base = _two_input_nested()
    graph = _graph()
    wired, connect_op = workflow_ops.connect(copy.deepcopy(base), graph, "70/2005", "STRING", "70/300", "ia")
    assert connect_op["to_name"] == "ia"
    _, delete_op = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/301", actor="d", base_version=1)

    connect_first = copy.deepcopy(wired)
    workflow_ops.apply_op(connect_first, copy.deepcopy(delete_op), graph)
    delete_first = copy.deepcopy(base)
    workflow_ops.apply_op(delete_first, copy.deepcopy(delete_op), graph)
    workflow_ops.apply_op(delete_first, copy.deepcopy(connect_op), graph)

    # connect-first leaves the array stale by one slot (nothing realigned it
    # when the boundary link went); the demote must still land ob's value.
    assert connect_first["nodes"][0]["widgets_values"] == ["OB-value"]
    assert delete_first["nodes"][0]["widgets_values"] == ["OB-value"]
    assert _sg(connect_first) == _sg(delete_first)
    assert connect_first["nodes"] == delete_first["nodes"]
    assert connect_first["links"] == delete_first["links"]


def test_interior_connect_replays_by_input_name_not_slot(tmp_path, capsys):
    """A connect into a host input that a concurrent demote removed replays
    as the no-op it always was: the mint-time slot now addresses the
    surviving sibling, so the op resolves its own slot from the input NAME
    it carries (review: interior connect replay uses slot 0 without
    checking its original identity, so it connects to ib)."""
    base = _two_input_nested()
    graph = _graph()
    wired, connect_op = workflow_ops.connect(copy.deepcopy(base), graph, "70/2005", "STRING", "70/300", "ia")
    assert connect_op["to_name"] == "ia"
    assert connect_op["to_slot"] == 0
    _, delete_op = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/301", actor="d", base_version=1)

    connect_first = copy.deepcopy(wired)
    workflow_ops.apply_op(connect_first, copy.deepcopy(delete_op), graph)
    delete_first = copy.deepcopy(base)
    workflow_ops.apply_op(delete_first, copy.deepcopy(delete_op), graph)
    workflow_ops.apply_op(delete_first, copy.deepcopy(connect_op), graph)

    # delete wins in either order: no link of the stale connect survives,
    # and ib keeps its OWN boundary link instead of being rewired.
    link_id = connect_op["link_id"]
    for doc in (connect_first, delete_first):
        host_row = [n for n in _sg(doc)["nodes"] if n["id"] == 300][0]
        assert [i["name"] for i in host_row["inputs"]] == ["ib"]
        assert host_row["inputs"][0]["link"] == 9202
        assert link_id not in [str(row.get("id")) for row in _sg(doc)["links"]]
        assert all(
            link_id not in (out.get("links") or []) for node in _sg(doc)["nodes"] for out in node.get("outputs") or []
        )
    assert _sg(connect_first) == _sg(delete_first)
    assert connect_first["nodes"] == delete_first["nodes"]


def test_interior_disconnect_replays_by_input_name_not_slot(tmp_path, capsys):
    """A disconnect of the host input a concurrent demote removed replays as
    the no-op it always was: the mint-time slot now addresses the surviving
    sibling, so the op resolves its own slot from the input NAME it carries -
    otherwise the replay unlinks the SIBLING's wire (the same finding as the
    connect side, one operation over)."""
    base = _two_input_nested()
    graph = _graph()
    wired, connect_op = workflow_ops.connect(copy.deepcopy(base), graph, "70/2005", "STRING", "70/300", "ia")
    unlinked, disconnect_op = workflow_ops.disconnect(copy.deepcopy(wired), graph, "70/300", "ia")
    assert disconnect_op["to_name"] == "ia"
    assert disconnect_op["to_slot"] == 0
    _, delete_op = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/301", actor="d", base_version=1)

    disconnect_first = copy.deepcopy(unlinked)
    workflow_ops.apply_op(disconnect_first, copy.deepcopy(delete_op), graph)
    delete_first = copy.deepcopy(wired)
    workflow_ops.apply_op(delete_first, copy.deepcopy(delete_op), graph)
    workflow_ops.apply_op(delete_first, copy.deepcopy(disconnect_op), graph)

    # The connect's own link is gone in both orders, and ib keeps its OWN
    # boundary link rather than being unlinked by the stale disconnect.
    for doc in (disconnect_first, delete_first):
        host_row = [n for n in _sg(doc)["nodes"] if n["id"] == 300][0]
        assert [i["name"] for i in host_row["inputs"]] == ["ib"]
        assert host_row["inputs"][0]["link"] == 9202
        assert connect_op["link_id"] not in [str(row.get("id")) for row in _sg(doc)["links"]]
    assert _sg(disconnect_first) == _sg(delete_first)
    assert disconnect_first["nodes"] == delete_first["nodes"]


def test_a_connect_minted_before_the_compaction_loses_to_one_minted_after():
    """The LWW register is slot-keyed on both sides of the wire, so a connect
    minted BEFORE the demotion cannot claim the register a connect minted
    AFTER it holds against the same name: refusing the shifted replay keeps
    the winner independent of arrival order, which is what the register
    exists for (review finding)."""
    base = _two_input_nested()
    graph = _graph()
    # X minted against the pre-delete layout: ib sits at slot 1
    _, x = workflow_ops.connect(copy.deepcopy(base), graph, "70/2005", "STRING", "70/300", "ib")
    assert x["to_slot"] == 1 and x["to_name"] == "ib"
    # the delete removes ia and compacts ib onto slot 0
    deleted, delete_op = workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/301", actor="d", base_version=1)
    # Y minted against the post-delete layout: ib sits at slot 0
    _, y = workflow_ops.connect(copy.deepcopy(deleted), graph, "70/2005", "STRING", "70/300", "ib")
    assert y["to_slot"] == 0

    for first, second in ((x, y), (y, x)):
        doc = copy.deepcopy(base)
        workflow_ops.apply_op(doc, copy.deepcopy(delete_op), graph)
        workflow_ops.apply_op(doc, copy.deepcopy(first), graph)
        workflow_ops.apply_op(doc, copy.deepcopy(second), graph)
        host = [n for n in _sg(doc)["nodes"] if n["id"] == 300][0]
        assert host["inputs"][0]["link"] == y["link_id"], "the post-compaction connect wins in either order"
        assert x["link_id"] not in [str(row.get("id")) for row in _sg(doc)["links"]]

    # single writer: the demotion re-maps the surviving link itself, so the
    # refusal above costs the replay path nothing
    doc = copy.deepcopy(base)
    wired, solo = workflow_ops.connect(doc, graph, "70/2005", "STRING", "70/300", "ib")
    workflow_ops.apply_op(wired, copy.deepcopy(delete_op), graph)
    host = [n for n in _sg(wired)["nodes"] if n["id"] == 300][0]
    assert host["inputs"][0]["link"] == solo["link_id"], "the link survives the compaction, re-targeted"


def test_deleting_a_legacy_primitive_source_removes_its_promotion(tmp_path, capsys):
    """A legacy PrimitiveNode promotion is migrated to its CONSUMERS, so the
    promoted input's source_node names a consumer, not the primitive: reading
    the demoted names off the replica alone finds nothing, the primitive is
    deleted, and its proxy tuple and positional value stay behind (review
    finding). The migration entry knows the original node, and its resolved
    name is what the demotion removes."""
    base = _workflow()
    sg = _sg(base)
    sg["nodes"].append(
        {
            "id": 301,
            "type": "PrimitiveNode",
            "outputs": [{"name": "STRING", "type": "STRING", "links": [9501], "widget": {"name": "text"}}],
            "widgets_values": ["old prompt"],
        }
    )
    sg["links"].append(
        {"id": 9501, "origin_id": 301, "origin_slot": 0, "target_id": 2011, "target_slot": 1, "type": "STRING"}
    )
    _node(base, 2011)["inputs"][1]["link"] = 9501
    base["nodes"][0]["properties"] = {"proxyWidgets": [["301", "value"]]}
    base["nodes"][0]["widgets_values"] = ["old prompt"]
    path = _write(tmp_path, base)

    env = _run(["delete-node", str(path), "70/301"], capsys)

    assert env["ok"] is True, env
    assert env["data"]["op"]["demote_promotions"]["removed"] == ["value"]
    result = json.loads(path.read_text())
    host = result["nodes"][0]
    assert [n["id"] for n in _sg(result)["nodes"]] == [2005, 2011, 2012], "the primitive is gone"
    assert "value" not in [i["name"] for i in _sg(result)["inputs"]], "its promotion is removed with it"
    assert "proxyWidgets" not in host.get("properties", {}), "the legacy tuple is flushed"
    assert host["widgets_values"] == [], "and the positional value with it"


def test_a_nested_delete_refuses_while_an_ancestor_holds_legacy_tuples(tmp_path, capsys):
    """An ancestor whose values still sit in proxyWidgets order is a layout
    the demotion cannot read: its indices are declaration-ordered while that
    ancestor's array is proxy-ordered, so the realignment would read the
    wrong slot. Refusing before any mutation beats demoting into a
    misalignment no later flush can repair (review finding)."""
    base = _two_input_nested()
    # the OUTER host (node 70) keeps its two values in proxy order, pending
    # migration: OA declared first, but the array holds OB's value first
    base["nodes"][0]["properties"] = {"proxyWidgets": [["300", "ob"], ["300", "oa"]]}
    base["nodes"][0]["widgets_values"] = ["OB-value", "OA-value"]
    path = _write(tmp_path, base)
    before = path.read_text()

    env = _run(["delete-node", str(path), "70/300/301"], capsys)

    assert env["ok"] is False, env
    assert "legacy proxyWidgets" in env["error"]["message"]
    assert path.read_text() == before, "nothing was written"
    # and the op it did not mint replays to a refusal, not a mutation
    graph = _graph()
    with pytest.raises(ValueError, match="value layout reconciled first"):
        workflow_ops.delete_node(copy.deepcopy(base), graph, "70/300/301", actor="a", base_version=1)
