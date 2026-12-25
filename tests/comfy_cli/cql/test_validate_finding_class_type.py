"""Validate findings name the node's catalog class.

A caller counting findings by node type (the agent's validate metrics) cannot
resolve ``node_id`` itself for a converted UI workflow, so each node-scoped
finding carries ``class_type`` when that class is in the catalog. A class the
catalog does not know is model- or user-written text and is never stamped
into ``class_type``. Diagnostic messages may still include it.
"""

from typing import Any

from comfy_cli.cql.engine import Graph


def _object_info() -> dict[str, Any]:
    return {
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512, "min": 16, "max": 8192}],
                    "height": ["INT", {"default": 512, "min": 16, "max": 8192}],
                    "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],
                }
            },
            "input_order": {"required": ["width", "height", "batch_size"]},
            "output": ["LATENT"],
            "output_name": ["LATENT"],
            "output_node": False,
        },
        "PreviewAny": {
            "input": {"required": {"source": ["*"]}},
            "input_order": {"required": ["source"]},
            "output": [],
            "output_name": [],
            "output_node": True,
        },
    }


def _graph() -> Graph:
    return Graph.from_object_info(_object_info())


def test_catalog_class_is_stamped_on_a_node_finding():
    wf = {
        "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 99999, "height": 512, "batch_size": 1}},
        "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
    }
    result = _graph().validate_workflow(wf)
    above = [e for e in result["errors"] if e["code"] == "above_max"]
    assert above, result
    assert all(e["class_type"] == "EmptyLatentImage" for e in above)


def test_unknown_class_is_not_stamped():
    wf = {
        "1": {"class_type": "customer_jane_doe", "inputs": {}},
        "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
    }
    result = _graph().validate_workflow(wf)
    unknown = [e for e in result["errors"] if e["code"] == "unknown_class_type"]
    assert unknown, result
    assert all("class_type" not in e for e in unknown)


def test_non_node_finding_gets_no_class():
    wf = {
        "nodes": [],
        "2": {"class_type": "PreviewAny", "inputs": {"source": "x"}},
    }
    result = _graph().validate_workflow(wf)
    non_node = [w for w in result["warnings"] if w["code"] == "non_node_key"]
    assert non_node, result
    assert all("class_type" not in w for w in non_node)


def test_missing_class_is_not_stamped_even_with_an_empty_catalog_key():
    catalog = _object_info()
    catalog[""] = {}
    result = Graph.from_object_info(catalog).validate_workflow({"1": {"class_type": "", "inputs": {}}})
    missing = [e for e in result["errors"] if e["code"] == "missing_class_type"]
    assert missing, result
    assert all("class_type" not in e for e in missing)
