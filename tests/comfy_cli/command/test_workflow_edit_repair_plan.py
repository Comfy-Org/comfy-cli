"""``promoted.repair.plan``: the resolved migration a legacy ``proxyWidgets``
repair carries, so a doc host can apply the declaration and the value together.

comfy-multi-player's applier (its promoted-repair contract) refuses a
promoted write whose ``repair`` holds only ``ids``
(``promoted_repair_unresolved``): it cannot know the socket type or which
legacy entries have a backing slot. comfy-cli resolves both in
``plan_proxy_migration``, so it sends that plan. ``_host_accepts`` below
restates the host's checks so a drift between the two shows up here.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from comfy_cli import workflow_ops
from comfy_cli.cql import promoted
from comfy_cli.cql.engine import Graph

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_GALLERY = _FIXTURES / "gallery"
OBJECT_INFO = _FIXTURES / "object_info_legacy_proxy.json"
FLUX = "flux_dev_checkpoint_example.json"
RECOMPOSER = "templates_graphic_design_recomposer.json"


@pytest.fixture(scope="module")
def graph() -> Graph:
    return Graph.from_object_info(json.loads(OBJECT_INFO.read_text()))


def _load(name: str) -> dict:
    return json.loads((_GALLERY / name).read_text(encoding="utf-8"))


def _node(wf: dict, node_id: Any) -> dict:
    return next(n for n in wf["nodes"] if str(n["id"]) == str(node_id))


def _def_of(wf: dict, instance: dict) -> dict:
    return next(d for d in wf["definitions"]["subgraphs"] if d["id"] == instance["type"])


def _inner(sg: dict, node_id: Any) -> dict:
    return next(n for n in sg["nodes"] if str(n["id"]) == str(node_id))


def _key(entry: list) -> str:
    return json.dumps([str(x) for x in entry])


def _host_accepts(pre: dict, op: dict) -> None:
    """The checks comfy-multi-player's applier runs before it writes a repair, on
    the document as the host holds it BEFORE the op (no local flush)."""
    repair = op["promoted"]["repair"]
    plan = repair["plan"]
    ids = repair["ids"]
    decls = plan["declarations"]
    for d in decls:
        entry = d["entry"]
        assert len(d["links"]) == 1
        assert ids[f"{entry[0]}.{entry[1]}"] == {"input": d["input"]["id"], "links": d["links"]}
        assert str(d["backing"]["node"]) == entry[0] and d["backing"]["widget"] == entry[1]
        assert isinstance(d["backing"]["create"], bool)
        assert d["input"]["name"] and d["input"]["type"]
    assert set(ids) == {f"{d['entry'][0]}.{d['entry'][1]}" for d in decls}
    for s in plan["skipped"]:
        assert s["reason"]
    planned = [d["entry"] for d in decls] + plan["consumed"] + [s["entry"] for s in plan["skipped"]]
    planned += plan.get("remaining", [])
    keys = [_key(e) for e in planned]
    assert len(keys) == len(set(keys)), "an entry is listed twice"

    instance = _node(pre, op["promoted"]["instance_path"][-1])
    assert sorted(keys) == sorted(_key(e) for e in instance["properties"]["proxyWidgets"])
    sg = _def_of(pre, instance)
    created: dict[str, int] = {}
    for d in decls:
        b = d["backing"]
        slots = _inner(sg, b["node"]).get("inputs") or []
        if b["create"]:
            assert b["slot"] == len(slots) + created.get(str(b["node"]), 0)
            created[str(b["node"])] = created.get(str(b["node"]), 0) + 1
        else:
            slot = slots[b["slot"]]
            assert b["widget"] in (slot.get("name"), (slot.get("widget") or {}).get("name"))
            assert slot.get("link") is None
        assert d["input"]["name"] not in {i["name"] for i in sg.get("inputs") or []}


def _matches_local_flush(post: dict, op: dict) -> None:
    """The plan describes the repair comfy-cli itself applied."""
    instance = _node(post, op["promoted"]["instance_path"][-1])
    sg = _def_of(post, instance)
    links = {link["id"]: link for link in sg["links"]}
    for d in op["promoted"]["repair"]["plan"]["declarations"]:
        declared = next(i for i in sg["inputs"] if i["id"] == d["input"]["id"])
        assert declared["name"] == d["input"]["name"] and declared["type"] == d["input"]["type"]
        assert declared.get("label") == d["input"].get("label")
        assert declared["linkIds"] == d["links"]
        link = links[d["links"][0]]
        assert (str(link["target_id"]), link["target_slot"]) == (str(d["backing"]["node"]), d["backing"]["slot"])
    remaining = op["promoted"]["repair"]["plan"].get("remaining", [])
    assert instance["properties"].get("proxyWidgets", []) == remaining
    quarantined = {_key(q["originalEntry"]): q for q in instance["properties"].get("proxyWidgetErrorQuarantine", [])}
    for s in op["promoted"]["repair"]["plan"]["skipped"]:
        assert quarantined[_key(s["entry"])]["reason"] == s["reason"]


def test_legacy_write_carries_the_resolved_plan(graph):
    pre = _load(FLUX)
    post, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    plan = op["promoted"]["repair"]["plan"]
    assert [d["entry"] for d in plan["declarations"]] == [["52", "seed"]]
    decl = plan["declarations"][0]
    assert decl["input"]["name"] == "seed" and decl["input"]["type"] == "INT"
    assert decl["backing"]["node"] == "52" and decl["backing"]["widget"] == "seed"
    assert plan["skipped"] == [{"entry": ["52", "control_after_generate"], "reason": "missingSubgraphInput"}]
    assert len(plan["consumed"]) == 7
    assert plan["remaining"] == []
    assert len(op["promoted"]["host_widgets_values"]) == len(_def_of(post, _node(post, 56))["inputs"])
    _host_accepts(pre, op)
    _matches_local_flush(post, op)


def test_already_linked_write_that_flushes_a_repair_carries_the_plan(graph):
    """The second ``repair`` site: a write to an input the definition already
    links, on a host whose ``proxyWidgets`` still holds a repairable entry."""
    pre = _load(FLUX)
    post, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "text", "a new prompt")
    assert "entry" not in op["promoted"]["repair"]
    assert [d["entry"] for d in op["promoted"]["repair"]["plan"]["declarations"]] == [["52", "seed"]]
    _host_accepts(pre, op)
    _matches_local_flush(post, op)


def test_plan_replays_to_the_same_document(graph):
    pre = _load(FLUX)
    applied, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    replayed = workflow_ops.apply_op(copy.deepcopy(pre), op, graph)
    strip = ("_applied_ops", "_applied_op_digests", "_widget_stamps")
    assert {k: v for k, v in replayed.items() if k not in strip} == {k: v for k, v in applied.items() if k not in strip}


def test_primitive_bypass_sends_no_plan(graph):
    """The host plan shape covers one boundary link per declaration. A
    primitive fan-out is not covered yet, so the write keeps the ids-only
    repair and the host refuses it whole instead of storing half of it."""
    _, op = workflow_ops.set_widget(_load(RECOMPOSER), graph, 143, "resolution", "1K")
    assert "plan" not in op["promoted"]["repair"]
    assert op["promoted"]["repair"]["ids"]


def test_a_plan_too_large_for_the_op_bounds_falls_back_to_ids(graph):
    """A skipped entry's host value rides in the plan. When that would push the
    op past the payload bounds, the write keeps the ids-only repair instead of
    failing locally. The host refuses that op whole, as before this plan."""
    pre = _load(FLUX)
    inst = _node(pre, 56)
    inst["properties"]["proxyWidgets"].append(["missing", "prompt"])
    inst["widgets_values"] = [None] * 9 + ["x" * 270_000]
    _, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    assert "plan" not in op["promoted"]["repair"]
    assert op["promoted"]["repair"]["ids"]


def test_two_creates_sharing_a_repair_key_send_no_plan():
    """``plan_repair_ids`` mints one id pair per ``<node>.<widget>``, so two
    tuples that differ only in the disambiguator would share an input id and
    a link: no plan can describe the flush that follows."""

    def create(original):
        return promoted.LegacyEntry(
            original, 0, "52", "seed", None, promoted.PLAN_CREATE, name="seed", type="INT", slot_index=0
        )

    entries = [create(["52", "seed"]), create(["52", "seed", "other"])]
    ids = {"52.seed": {"input": "i", "links": [1]}}
    assert promoted.plan_repair_payload({"nodes": []}, {}, entries, ids) is None


def test_a_plan_whose_host_values_exceed_the_bounds_after_the_write_falls_back_to_ids(graph):
    """``host_widgets_values`` is added after the local apply. If the plan
    then pushes the finished op past the bounds, the op drops the plan so it
    still replays here and on redelivery."""
    pre = _load(FLUX)
    big = "y" * 100_000
    pre_inst = _node(pre, 56)
    pre_inst["properties"]["proxyWidgets"].append(["missing", "prompt"])
    pre_inst["widgets_values"] = [None] * 9 + [big]
    post, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "text", big)
    assert "plan" not in op["promoted"]["repair"]
    replayed = workflow_ops.apply_op(copy.deepcopy(pre), op, graph)
    assert _node(replayed, 56)["widgets_values"] == _node(post, 56)["widgets_values"]
    workflow_ops.apply_op(replayed, op, graph)


def test_an_existing_backing_slot_fed_by_an_interior_link_sends_no_plan(graph):
    """The local flush drops the incumbent interior link before it wires the
    boundary link. The plan has no way to say that, so it is not sent."""
    pre = _load(FLUX)
    sg = _def_of(pre, _node(pre, 56))
    seed = _inner(sg, 52)
    seed.setdefault("inputs", []).append({"name": "seed", "type": "INT", "widget": {"name": "seed"}, "link": 999})
    sg["links"].append({"id": 999, "origin_id": 51, "origin_slot": 0, "target_id": 52, "target_slot": 0, "type": "INT"})
    _, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    assert "plan" not in op["promoted"]["repair"]


def test_a_catalog_gap_entry_with_a_host_value_sends_no_plan(graph):
    """The local flush stashes a still-pending entry's legacy value; the plan's
    ``remaining`` carries bare tuples, so a host following it would lose it."""
    pre = _load(FLUX)
    inst = _node(pre, 56)
    sg = _def_of(pre, inst)
    sg["nodes"].append({"id": 77, "type": "NotInstalledNode", "inputs": [], "outputs": [], "widgets_values": ["v"]})
    inst["properties"]["proxyWidgets"].append(["77", "mystery"])
    inst["widgets_values"] = [None] * 9 + ["legacy"]
    _, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    assert "plan" not in op["promoted"]["repair"]


def test_a_skip_reports_the_quarantine_record_the_flush_keeps(graph):
    """An entry already quarantined keeps its stored record in the local flush,
    so the plan reports that record, not a freshly computed one."""
    pre = _load(FLUX)
    inst = _node(pre, 56)
    inst["properties"]["proxyWidgetErrorQuarantine"] = [
        {
            "originalEntry": ["52", "control_after_generate"],
            "reason": "older",
            "attemptedAtVersion": 1,
            "hostValue": "fixed",
        }
    ]
    post, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    assert op["promoted"]["repair"]["plan"]["skipped"] == [
        {"entry": ["52", "control_after_generate"], "reason": "older", "host_value": "fixed"}
    ]
    _matches_local_flush(post, op)


def test_a_quarantine_record_with_a_non_string_tuple_is_not_the_kept_record(graph):
    """The flush matches records by exact tuple, so ``[52, ...]`` is not the
    record for ``["52", ...]`` and the plan reports the fresh one."""
    pre = _load(FLUX)
    inst = _node(pre, 56)
    inst["properties"]["proxyWidgetErrorQuarantine"] = [
        {"originalEntry": [52, "control_after_generate"], "reason": "older", "attemptedAtVersion": 1}
    ]
    post, op = workflow_ops.set_widget(copy.deepcopy(pre), graph, 56, "seed", 5)
    assert op["promoted"]["repair"]["plan"]["skipped"] == [
        {"entry": ["52", "control_after_generate"], "reason": "missingSubgraphInput"}
    ]
