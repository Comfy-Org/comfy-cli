"""The spend gate must not fail open when object_info is unavailable."""

import json
from pathlib import Path

from comfy_cli.command.run.preflight import _detect_partner_nodes, _static_partner_class_types

DATA = Path(__file__).resolve().parents[3] / "comfy_cli" / "cql" / "data" / "partner_node_class_types.json"


def _wf(*class_types):
    return {str(i): {"class_type": ct, "inputs": {}} for i, ct in enumerate(class_types, 1)}


def test_bundled_list_loads_and_is_sorted_unique():
    listed = json.loads(DATA.read_text("utf-8"))["class_types"]
    assert listed == sorted(set(listed))
    assert len(listed) > 100
    assert _static_partner_class_types() == frozenset(listed)


def test_empty_catalog_flags_known_partner_node():
    paid = sorted(_static_partner_class_types())[0]
    assert _detect_partner_nodes(_wf("KSampler", paid), {}) == [paid]


def test_empty_catalog_free_graph_stays_unflagged():
    assert _detect_partner_nodes(_wf("CheckpointLoaderSimple", "KSampler", "SaveImage"), {}) == []


def test_catalog_entry_wins_over_bundled_list():
    paid = sorted(_static_partner_class_types())[0]
    # The live catalog describes the node and does not mark it paid: trust it.
    assert _detect_partner_nodes(_wf(paid), {paid: {"category": "image"}}) == []


def test_class_missing_from_nonempty_catalog_is_left_to_preflight():
    # A server whose catalog lacks the class cannot run it; preflight reports
    # workflow_unknown_nodes instead of a spend prompt for a node that won't run.
    paid = sorted(_static_partner_class_types())[0]
    assert _detect_partner_nodes(_wf(paid, "KSampler"), {"KSampler": {"category": "sampling"}}) == []


def test_generator_check_passes_on_its_own_output(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[3] / "scripts" / "generate_partner_node_list.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    listed = json.loads(DATA.read_text("utf-8"))["class_types"]
    dump = tmp_path / "oi.json"
    dump.write_text(json.dumps({ct: {"api_node": True} for ct in listed} | {"KSampler": {"category": "sampling"}}))
    assert gen.main(["--object-info", str(dump), "--check"]) == 0
    # A Cloud-only node the list lacks is drift.
    dump.write_text(
        json.dumps(
            {ct: {"api_node": True} for ct in listed}
            | {"BrandNewPaidNode": {"api_node": True}, "KSampler": {"category": "sampling"}}
        )
    )
    assert gen.main(["--object-info", str(dump), "--check"]) == 1
    # One source alone never reports removals: the list is a union.
    dump.write_text(json.dumps({ct: {"api_node": True} for ct in listed[1:]} | {"KSampler": {}}))
    assert gen.main(["--object-info", str(dump), "--check"]) == 0
    # A one-source rewrite would shrink the list, so it is refused.
    assert gen.main(["--object-info", str(dump)]) == 2
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    assert gen.main(["--object-info", str(empty)]) == 2
    # An HTTP error body is a non-empty dict with no partner nodes.
    err = tmp_path / "err.json"
    err.write_text(json.dumps({"error": "unauthorized"}))
    assert gen.main(["--object-info", str(err), "--check"]) == 2
    # A --core path that is not a ComfyUI checkout is an error, not an empty source.
    assert gen.main(["--core", str(tmp_path / "nope"), "--check"]) == 2


def test_core_scanner_reads_v1_and_v3_node_ids(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[3] / "scripts" / "generate_partner_node_list.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    nodes = tmp_path / "comfy_api_nodes"
    nodes.mkdir()
    (nodes / "nodes_a.py").write_text('class A:\n    NODE_ID = "PaidV1Node"\n', "utf-8")
    (nodes / "nodes_b.py").write_text('IO.Schema(\n    node_id="PaidV3Node",\n)\n', "utf-8")
    (nodes / "nodes_c.py").write_text(
        'class C:\n    NODE_ID: str = "PaidAnnotated"\n    parent_node_id = "NotANode"\n', "utf-8"
    )
    assert gen.core_class_types(tmp_path) == ["PaidAnnotated", "PaidV1Node", "PaidV3Node"]
