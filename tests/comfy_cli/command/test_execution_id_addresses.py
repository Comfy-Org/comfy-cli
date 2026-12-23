"""Execution IDs are the node address comfy-cli accepts and emits.

The frontend's execution-ID convention — root ``5``, interior ``70:1``, nested
``70:3:7`` — is what an agent reads out of ``print``/``slots``/``ls-nodes``/
``validate`` and pastes back into an edit. Two cases are the whole reason the
resolver has to parse against the graph instead of splitting on ``:``:

* **A colon-bearing raw id.** A doc-host-inserted node carries its own id
  (``insert:<op>:root:node:27``). Under a host that is ``70:insert:op:root:node:27``
  — one host segment plus one interior segment, not six. ``str.split(":")``
  shreds it.
* **A colliding spelling.** A literal root node whose id is the string ``70:1``
  and interior node ``1`` under host ``70`` are the same text. Neither
  precedence nor a different delimiter makes that encoding unique, so the only
  honest answer is to refuse — and to refuse without touching the document,
  batch included.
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

from comfy_cli import node_address, workflow_ops
from comfy_cli.command import workflow as workflow_cmd
from comfy_cli.command import workflow_edit
from comfy_cli.cql.engine import Graph

SG = "5a1c362b-0000-4000-8000-0000000000aa"
RAW_INTERIOR_ID = "insert:op-7:root:node:27"


def _graph() -> Graph:
    return Graph.from_object_info(copy.deepcopy(_object_info()))


@pytest.fixture(autouse=True)
def patched_graph(monkeypatch):
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: _graph())
    monkeypatch.setattr(workflow_cmd, "_get_graph", lambda *a, **kw: _graph())


def _encode(node_id, text: str) -> dict:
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


def _workflow(top: list[dict], interior: list[dict]) -> dict:
    return {
        "last_node_id": 200,
        "last_link_id": 0,
        "nodes": top,
        "links": [],
        "groups": [],
        "definitions": {
            "subgraphs": [
                {
                    "id": SG,
                    "name": "Prompts",
                    "inputs": [],
                    "outputs": [],
                    "widgets": [],
                    "nodes": interior,
                    "links": [],
                    "groups": [],
                }
            ]
        },
    }


def _instance(node_id) -> dict:
    return {"id": node_id, "type": SG, "pos": [0, 0], "inputs": [], "outputs": []}


def _raw_id_workflow() -> dict:
    """Host ``70`` whose single interior node carries a colon-bearing raw id."""
    return _workflow([_instance(70)], [_encode(RAW_INTERIOR_ID, "")])


def _colliding_workflow() -> dict:
    """``70:1`` is BOTH a literal root id and host ``70`` → interior ``1``."""
    return _workflow(
        [_instance(70), _encode("70:1", "root spelling")],
        [_encode(1, "interior spelling")],
    )


def _interior(workflow: dict, node_id) -> dict:
    nodes = workflow["definitions"]["subgraphs"][0]["nodes"]
    return next(n for n in nodes if str(n["id"]) == str(node_id))


# ---------------------------------------------------------------------------
# Heart case 1 — a raw id that itself contains colons
# ---------------------------------------------------------------------------


def test_resolver_keeps_a_colon_bearing_raw_id_in_one_segment():
    workflow = _raw_id_workflow()
    assert node_address.split_node_address(workflow, f"70:{RAW_INTERIOR_ID}") == ["70", RAW_INTERIOR_ID]
    # The legacy slash spelling of the same address resolves identically.
    assert node_address.split_node_address(workflow, f"70/{RAW_INTERIOR_ID}") == ["70", RAW_INTERIOR_ID]


def test_set_widget_writes_through_a_colon_bearing_raw_interior_id(tmp_path, capsys):
    workflow = _raw_id_workflow()
    path = _write(tmp_path, workflow)
    env = _run(
        ["set-widget", str(path), f"70:{RAW_INTERIOR_ID}.text", "a white wolf"],
        capsys,
    )
    assert env["ok"] is True, env
    written = json.loads(path.read_text(encoding="utf-8"))
    assert _interior(written, RAW_INTERIOR_ID)["widgets_values"][0] == "a white wolf"


def test_ops_resolve_a_colon_bearing_raw_interior_id(capsys):
    """The library path agrees with the CLI path: one resolver, one answer."""
    graph = _graph()
    written, _ = workflow_ops.set_widget(_raw_id_workflow(), graph, f"70:{RAW_INTERIOR_ID}", "text", "a white wolf")
    assert _interior(written, RAW_INTERIOR_ID)["widgets_values"][0] == "a white wolf"


# ---------------------------------------------------------------------------
# Heart case 2 — one spelling, two instances
# ---------------------------------------------------------------------------


def test_resolver_refuses_a_colliding_spelling():
    workflow = _colliding_workflow()
    with pytest.raises(node_address.AmbiguousNodeAddress) as exc:
        node_address.split_node_address(workflow, "70:1")
    assert exc.value.interpretations == [["70", "1"], ["70:1"]]
    assert "70:1" in str(exc.value)


def test_set_widget_refuses_a_colliding_spelling_without_mutating(tmp_path, capsys):
    workflow = _colliding_workflow()
    path = _write(tmp_path, workflow)
    before = path.read_bytes()
    env = _run(["set-widget", str(path), "70:1.text", "clobbered"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert env["error"]["details"]["paths"] == [["70", "1"], ["70:1"]]
    assert env["error"]["details"]["interpretations"] == [
        "interior node '1' inside subgraph '70'",
        "root node '70:1'",
    ]
    assert path.read_bytes() == before


def test_delete_nodes_batch_refuses_a_colliding_spelling_without_mutating(tmp_path, capsys):
    """An ambiguous id in an atomic batch leaves the file byte-identical."""
    workflow = _colliding_workflow()
    workflow["nodes"].append(_encode(9, "a deletable node"))
    path = _write(tmp_path, workflow)
    before = path.read_bytes()
    env = _run(["delete-nodes", str(path), "9", "70:1"], capsys)
    assert env["ok"] is False
    assert path.read_bytes() == before


def test_an_unambiguous_root_id_containing_a_colon_still_resolves():
    """Collision refusal is not a blanket refusal of colon-bearing ids."""
    workflow = _workflow([_instance(70), _encode("70:9", "root")], [_encode(1, "interior")])
    assert node_address.split_node_address(workflow, "70:9") == ["70:9"]
    assert node_address.split_node_address(workflow, "70:1") == ["70", "1"]


# ---------------------------------------------------------------------------
# Round trip — every emitted id is an accepted id
# ---------------------------------------------------------------------------


def test_slots_emits_execution_ids_that_resolve_back(tmp_path, capsys):
    workflow = _raw_id_workflow()
    path = _write(tmp_path, workflow)
    env = _run(["slots", str(path)], capsys)
    assert env["ok"] is True, env
    addresses = [s["instance_id"] for s in env["data"]["slots"]]
    assert f"70:{RAW_INTERIOR_ID}" in addresses
    for address in addresses:
        assert node_address.split_node_address(workflow, address)


def test_ls_nodes_emits_execution_ids(tmp_path, capsys):
    workflow = _raw_id_workflow()
    path = _write(tmp_path, workflow)
    env = _run(["ls-nodes", str(path)], capsys)
    assert env["ok"] is True, env
    paths = [row["path"] for row in env["data"]["subgraph_nodes"]]
    assert paths == [f"70:{RAW_INTERIOR_ID}"]


def test_format_execution_id_joins_with_colons():
    assert node_address.format_execution_id(["5"]) == "5"
    assert node_address.format_execution_id(["70", "1"]) == "70:1"
    assert node_address.format_execution_id([70, 3, 7]) == "70:3:7"


def test_set_slot_refuses_a_colliding_spelling_without_mutating(tmp_path, capsys):
    """`set-slot` goes through the slot applier, not `workflow_ops` — same answer."""
    workflow = _colliding_workflow()
    path = _write(tmp_path, workflow)
    before = path.read_bytes()
    env = _run(["set-slot", str(path), "70:1.text=clobbered"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert path.read_bytes() == before


def test_apply_batch_refuses_a_colliding_spelling_without_mutating(tmp_path, capsys):
    """`apply` stamps the failing spec's position and still writes nothing."""
    workflow = _colliding_workflow()
    path = _write(tmp_path, workflow)
    before = path.read_bytes()
    ops = tmp_path / "ops.json"
    ops.write_text(
        json.dumps(
            [
                {"op": "set_node_field", "node": 70, "field": "title", "value": "fine"},
                {"op": "set_widget", "node": "70:1", "widget": "text", "value": "clobbered"},
            ]
        ),
        encoding="utf-8",
    )
    env = _run(["apply", str(path), "--ops", str(ops), "--ack", "summary"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert env["error"]["details"]["failed"]["index"] == 1
    assert env["error"]["details"]["applied_count"] == 0
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["connect", "{path}", "9.CONDITIONING", "70:1.text"], id="connect"),
        pytest.param(["disconnect", "{path}", "70:1.text"], id="disconnect"),
        pytest.param(["delete-node", "{path}", "70:1"], id="delete-node"),
    ],
)
def test_every_node_targeting_verb_refuses_a_colliding_spelling(args, tmp_path, capsys):
    """Consistency is the point: one undecidable address, one answer."""
    workflow = _colliding_workflow()
    workflow["nodes"].append(_encode(9, "a source"))
    path = _write(tmp_path, workflow)
    before = path.read_bytes()
    env = _run([a.format(path=str(path)) for a in args], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert env["error"]["details"]["paths"] == [["70", "1"], ["70:1"]]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "verb,operand",
    [
        ("delete-node", "70:clip_text_encode"),
        ("disconnect", "70:clip_text_encode.text"),
        ("set-widget", "70:clip_text_encode.text"),
        ("delete-node", "70/clip_text_encode"),
    ],
)
def test_binding_collision(verb, operand, tmp_path, capsys):
    path = _write(tmp_path, _colliding_workflow())
    before = path.read_bytes()
    env = _run([verb, str(path), operand, *(["changed"] if verb == "set-widget" else [])], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert env["error"]["details"]["paths"] == [["70", "1"], ["70:1"]]


def test_budget_collision(tmp_path, capsys):
    # Longest-first finds the literal first. Empty hosts consume the budget
    # before the shortest prefix can expose the second reading.
    suffix = ":".join(["a"] * 320)
    target = "70:" + suffix
    wf = _workflow([_encode(target, "root"), _instance(70)], [_encode(suffix, "inside")])
    empty = dict(wf["definitions"]["subgraphs"][0], id=SG[:-1] + "b", nodes=[])
    wf["definitions"]["subgraphs"].append(empty)
    wf["nodes"].extend(dict(_instance("70" + ":a" * i), type=empty["id"]) for i in range(1, 320))
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    env = _run(["delete-node", str(path), target], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_node_address_limit"
    assert env["error"]["details"]["paths"] == [[target]]


def test_slot_enrichment_collision(tmp_path, capsys):
    wf = _workflow([_instance(70), _encode("70:not found", "root")], [_encode("not found", "inside")])
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    env = _run(["set-slot", str(path), "70:not found.text=x"], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_node_address_ambiguous"


def test_slot_backtracking(tmp_path, capsys):
    wf = _workflow([_instance(70), _encode("70:1", "root")], [_encode("1:5", "inside")])
    env = _run(["slots", str(_write(tmp_path, wf)), "--node", "70"], capsys)
    assert "70:1:5" in [s["instance_id"] for s in env["data"]["slots"]]


@pytest.mark.parametrize("verb", ["delete-node", "set-widget"])
def test_template_collision(verb, tmp_path, capsys):
    wf = _workflow(
        [_instance("insert:op"), _encode("insert:op:root:node:27", "root")], [_encode("root:node:27", "inside")]
    )
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    env = _run([verb, str(path), *(["27.text", "changed"] if verb == "set-widget" else ["27"])], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_node_address_ambiguous"


def test_legacy_binding_write(tmp_path, capsys):
    path = _write(tmp_path, _workflow([_instance(70)], [_encode(1, "inside")]))
    env = _run(["set-widget", str(path), "70/clip_text_encode.text", "changed"], capsys)
    assert env["ok"], env
    assert _interior(json.loads(path.read_bytes()), 1)["widgets_values"] == ["changed"]


def test_host_slots_warn_on_shared_address(tmp_path, capsys):
    path = _write(tmp_path, _colliding_workflow())
    env = _run(["slots", str(path), "--node", "70"], capsys)
    assert "70:1.text" in [s["address"] for s in env["data"]["slots"]]
    assert env["data"]["warnings"][0]["code"] == "workflow_node_address_ambiguous"


def test_vary_collision(tmp_path, capsys):
    path = _write(tmp_path, _colliding_workflow())
    before = path.read_bytes()
    env = _run(["vary", str(path), "--slot", '70:1.text=["x"]'], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert env["error"]["details"]["paths"] == [["70", "1"], ["70:1"]]


@pytest.mark.parametrize("literal", [True, False])
def test_binding_requires_real_host_and_no_literal(tmp_path, capsys, literal):
    root = {"id": "70/clip_text_encode", "type": "EmptyLatentImage", "widgets_values": [512, 512, 1]}
    wf = _workflow([_instance(70), root] if literal else [_instance("70:3")], [_encode(1, "inside")])
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    operand = "70/clip_text_encode.text" if literal else "70/3/clip_text_encode.text"
    env = _run(["set-widget", str(path), operand, "x"], capsys)
    assert path.read_bytes() == before
    assert not env["ok"]


@pytest.mark.parametrize("same", [True, False])
def test_host_filter_preserves_path(tmp_path, capsys, same):
    root = (
        _encode("70:1", "root") if same else {"id": "70:1", "type": "EmptyLatentImage", "widgets_values": [512, 512, 1]}
    )
    path = _write(tmp_path, _workflow([root, _instance(70)], [_encode(1, "inside")]))
    env = _run(["slots", str(path), "--node", "70"], capsys)
    assert env["data"]["warnings"][0]["code"] == "workflow_node_address_ambiguous"
    assert [s["address"] for s in env["data"]["slots"]] == ["70:1.text"]
    assert env["data"]["slots"][0]["current_value"] == "inside"
    listing = _run(["slots", str(path)], capsys)
    assert listing["data"]["warnings"][0]["details"]["paths"] == [["70", "1"], ["70:1"]]
    before = path.read_bytes()
    refused = _run(["set-slot", str(path), "70:1.text=x"], capsys)
    assert refused["error"]["code"] == "workflow_node_address_ambiguous"
    assert path.read_bytes() == before
    assert _run(["set-slot", str(path), "70/1.text=x"], capsys)["ok"]
    edited = json.loads(path.read_bytes())
    assert edited["nodes"][0] == root
    assert _interior(edited, 1)["widgets_values"] == ["x"]


def test_filter_ignores_unrelated_budget(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(node_address, "_MAX_PARSE_STEPS", 1)
    path = _write(tmp_path, _workflow([_encode(9, "wanted"), _encode("a:b:c", "other")], []))
    env = _run(["slots", str(path), "--node", "9"], capsys)
    assert env["data"]["count"] == 1


def test_depth_refusal(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("comfy_cli.cql.engine._MAX_SUBGRAPH_DEPTH", 0)
    path = _write(tmp_path, _colliding_workflow())
    before = path.read_bytes()
    env = _run(["delete-node", str(path), "70:1"], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_node_address_limit"


@pytest.mark.parametrize("args", [["slots", "--node", "70/1"], ["set-slot", "70/1.text=x"]])
def test_missing_interior_never_selects_root(args, tmp_path, capsys):
    path = _write(tmp_path, _workflow([_instance(70), _encode("70:1", "root")], []))
    before = path.read_bytes()
    env = _run([args[0], str(path), *args[1:]], capsys)
    assert path.read_bytes() == before
    assert env["error"]["code"] == "workflow_slot_invalid"


@pytest.mark.parametrize("budget", [1, 3])
def test_incomplete_readings(tmp_path, capsys, monkeypatch, budget):
    monkeypatch.setattr(node_address, "_MAX_PARSE_STEPS", budget)
    target = "70:3:1"
    wf = _workflow([_instance("70:3"), _encode(target, "root")] if budget == 3 else [], [_encode(1, "inside")])
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    error = _run(["delete-node", str(path), target], capsys)["error"]
    assert path.read_bytes() == before
    if budget == 1:
        assert error["code"] == "workflow_node_address_limit"
        assert error["details"]["paths"] == []
        assert "rename" not in error["hint"].lower()
    else:
        assert error["code"] == "workflow_node_address_ambiguous"
        assert error["details"]["paths"] == [["70:3", "1"], [target]]
