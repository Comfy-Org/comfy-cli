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


def _promoted_workflow(outer_id, host_id):
    source = _encode(1, "default")
    source["inputs"][1]["link"] = 2
    host = _instance(host_id)
    host["widgets_values"] = ["before"]
    workflow = _workflow([host], [source])
    definitions = workflow["definitions"]["subgraphs"]
    definitions[0]["inputs"] = [{"name": "text", "type": "STRING", "linkIds": [2]}]
    definitions[0]["links"] = [
        {"id": 2, "origin_id": -10, "origin_slot": 0, "target_id": 1, "target_slot": 1, "type": "STRING"}
    ]
    if outer_id is not None:
        outer = "5a1c362b-0000-4000-8000-0000000000bb"
        definitions.append({"id": outer, "inputs": [], "outputs": [], "nodes": [host], "links": []})
        workflow["nodes"] = [{**_instance(outer_id), "type": outer}]
    return workflow


@pytest.mark.parametrize("outer", [None, "insert:op-5:root:node:70"])
def test_promoted_write_preserves_host_ids_in_the_wire_address(outer, tmp_path, capsys):
    host = RAW_INTERIOR_ID
    workflow = _promoted_workflow(outer, host)
    path = _write(tmp_path, workflow)
    address = f"{outer}:{host}" if outer else host
    env = _run(["set-widget", str(path), f"{address}.text", "after"], capsys)
    assert env["ok"] is True, env
    op = env["data"]["op"]
    assert op["promoted"]["instance_path"] == ([outer, host] if outer else [host])
    assert op["promoted"]["host_widgets_values"] == ["after"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    hosts = saved["definitions"]["subgraphs"][1] if outer else saved
    assert hosts["nodes"][0]["widgets_values"] == ["after"]
    replayed = workflow_ops.apply_op(workflow, op, _graph())
    assert workflow_ops.strip_internal(replayed) == saved
    assert op["node_id"] == (f"{outer}/{host}" if outer else host)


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
    assert env["error"]["code"] == "workflow_node_address_ambiguous"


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


def test_separator_heavy_address_cost_is_bounded(monkeypatch):
    # A self-nesting definition whose ids are short, addressed by a text with
    # 20,000 separators. Every candidate longer than the longest id at a level
    # is skipped unbuilt, so the characters copied stay small. The parent
    # copied each candidate in full and fallback_segments was quadratic.
    # https://github.com/Comfy-Org/comfy-cli/pull/1357#discussion_r5026829671
    wf = _workflow([_instance(70)], [_instance("a"), _instance("a:a")])
    address = "70:" + ":".join(["a"] * 20_000)
    copied = 0
    join = node_address._join

    def counting_join(tokens, start, end):
        nonlocal copied
        out = join(tokens, start, end)
        copied += len(out)
        return out

    monkeypatch.setattr(node_address, "_join", counting_join)
    with pytest.raises(node_address.AmbiguousNodeAddress):
        node_address.split_node_address(wf, address)
    node_address.fallback_segments(wf, address)
    assert copied < 1_000_000


@pytest.mark.parametrize("host,target", [("70", "70:1"), ("insert:op", "27")])
def test_delete_batch_preserves_original_ambiguity(host, target, tmp_path, capsys):
    wf = (
        _colliding_workflow()
        if host == "70"
        else _workflow(
            [_instance(host), _encode("insert:op:root:node:27", "root")], [_encode("root:node:27", "inside")]
        )
    )
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    env = _run(["delete-nodes", str(path), host, target], capsys)
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert path.read_bytes() == before


def test_missing_legacy_host_cannot_select_literal_binding(tmp_path, capsys):
    path = _write(tmp_path, _workflow([_instance("70:1")], [_encode(9, "inside")]))
    before = path.read_bytes()
    env = _run(["delete-node", str(path), "70/1/clip_text_encode"], capsys)
    assert not env["ok"]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "later",
    [
        {"op": "delete_node", "node": "70:1"},
        {"op": "set_widget", "node": "70:1", "widget": "text", "value": "changed"},
        {"op": "connect", "from": "70:1.0", "to": "9.0"},
    ],
)
def test_apply_preserves_original_ambiguity(later, tmp_path, capsys):
    path = _write(tmp_path, _colliding_workflow())
    before = path.read_bytes()
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps([{"op": "delete_node", "node": 70}, later]))
    env = _run(["apply", str(path), "--ops", str(ops), "--ack", "summary"], capsys)
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert env["error"]["details"]["failed"]["index"] == 1
    assert path.read_bytes() == before


@pytest.mark.parametrize("apply", [False, True])
def test_delete_cannot_choose_between_inserts_after_removing_one(apply, tmp_path, capsys):
    first, second = ("insert:A:root:node:57", "insert:B:root:node:57")
    path = _write(tmp_path, _workflow([_encode(first, "a"), _encode(second, "b")], []))
    before = path.read_bytes()
    args = ["delete-nodes", str(path), first, "57"]
    if apply:
        ops = tmp_path / "ops.json"
        ops.write_text(json.dumps([{"op": "delete_node", "node": n} for n in (first, 57)]))
        args = ["apply", str(path), "--ops", str(ops), "--ack", "summary"]
    env = _run(args, capsys)
    assert env["error"]["code"] == "workflow_node_address_ambiguous"
    assert path.read_bytes() == before


@pytest.mark.parametrize("owns_text", [False, True])
def test_widget_retry_checks_original_insert_collision(owns_text, tmp_path, capsys):
    literal = _encode(27, "literal") if owns_text else {"id": 27, "type": "KSampler", "widgets_values": []}
    wf = _workflow(
        [literal, _instance("insert:op"), _encode("insert:op:root:node:27", "root")],
        [_encode("root:node:27", "inside")],
    )
    path = _write(tmp_path, wf)
    before = path.read_bytes()
    ops = tmp_path / "ops.json"
    ops.write_text(
        json.dumps(
            [
                {"op": "delete_node", "node": "insert:op"},
                {"op": "set_widget", "node": 27, "widget": "text", "value": "changed"},
            ]
        )
    )
    env = _run(["apply", str(path), "--ops", str(ops), "--ack", "summary"], capsys)
    if owns_text:
        assert env["ok"]
        assert [n["widgets_values"] for n in json.loads(path.read_bytes())["nodes"]] == [["changed"], ["root"]]
    else:
        assert env["error"]["code"] == "workflow_node_address_ambiguous"
        assert path.read_bytes() == before


def test_preflight_allows_sequential_creation():
    wf, _, aliases = workflow_ops.apply_specs(
        _workflow([_encode(5, "existing")], []),
        _graph(),
        [
            {"op": "add_node", "class_type": "CLIPTextEncode", "as": "new"},
            {"op": "set_widget", "node": "$new", "widget": "text", "value": "created"},
        ],
    )
    assert next(n for n in wf["nodes"] if n["id"] == aliases["new"])["widgets_values"] == ["created"]


@pytest.mark.parametrize("apply", [False, True])
def test_repeated_literal_delete_never_falls_through_to_insert(apply, tmp_path, capsys):
    path = _write(tmp_path, _workflow([_encode(57, "literal"), _encode("insert:B:root:node:57", "b")], []))
    before = path.read_bytes()
    args = ["delete-nodes", str(path), "57", "57"]
    if apply:
        ops = tmp_path / "ops.json"
        ops.write_text(json.dumps([{"op": "delete_node", "node": 57}] * 2))
        args = ["apply", str(path), "--ops", str(ops), "--ack", "summary"]
    assert not _run(args, capsys)["ok"]
    assert path.read_bytes() == before
