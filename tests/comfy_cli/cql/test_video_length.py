"""Video lengths can pass ordinary range validation but lose frames in the latent."""

import pytest

from comfy_cli.cql.engine import Graph


def validate(node, length, step=8, minimum=1, maximum=16384, connected=True):
    graph = Graph.from_object_info(
        {
            node: {
                "input": {"required": {"length": ["INT", {"min": minimum, "max": maximum, "step": step}]}},
                "output": ["LATENT"],
                "output_name": ["samples"],
            },
            "SaveLatent": {"input": {"required": {"samples": ["LATENT"]}}, "output": [], "output_node": True},
            "Source": {"input": {"required": {}}, "output": ["INT"], "output_name": ["n"]},
        }
    )
    workflow = {
        "1": {"class_type": node, "inputs": {"length": length}},
        "2": {"class_type": "SaveLatent", "inputs": {"samples": ["1", 0]}},
    }
    if isinstance(length, list):
        workflow["3"] = {"class_type": "Source", "inputs": {}}
    if not connected:
        workflow["4"] = {"class_type": node, "inputs": {"length": 97}}
        workflow["2"]["inputs"]["samples"] = ["4", 0]
    return graph.validate_workflow(workflow)


def findings(result):
    return [w for w in result["warnings"] if w["code"] == "video_length_alignment"]


@pytest.mark.parametrize(
    ("node", "step", "minimum", "requested", "effective"),
    [
        ("EmptyLTXVLatentVideo", 8, 1, 96, 89),
        ("LTXVImgToVideo", 8, 9, "120", 113),
        ("WanImageToVideo", 4, 1, 120, 117),
        ("WanFirstLastFrameToVideo", 4, 1, 80, 77),
        ("WanFirstLastFrameToVideo", 4, 1, 80.0, 77),
        ("WanFunControlToVideo", 4, 1, 80, 77),
        ("Wan22FunControlToVideo", 4, 1, 80, 77),
    ],
)
def test_video_length_preflight(node, step, minimum, requested, effective):
    result = validate(node, requested, step, minimum)
    assert result["valid"], result
    (warning,) = findings(result)
    assert warning["node_id"] == "1" and warning["class_type"] == node
    assert warning["field"] == f"1.{node}.length"
    assert warning["severity"] == "warning"
    assert str(effective) in warning["message"]
    assert str(effective + step) in warning["hint"]


@pytest.mark.parametrize(
    ("length", "options"),
    [
        (1, {}),
        (97, {}),
        (96, {"connected": False}),
        (96, {"step": 1}),
        (96, {"minimum": 2}),
        (["3", 0], {}),
        (0, {}),
        (True, {}),
        (96.5, {}),
        (97.0, {}),
        (99999, {}),
    ],
)
def test_skip_aligned_unresolved_or_out_of_scope(length, options):
    assert not findings(validate("EmptyLTXVLatentVideo", length, **options))


def test_no_generic_step_rule_or_out_of_bounds_suggestion():
    assert not findings(validate("CustomVideo", 96))
    (warning,) = findings(validate("EmptyLTXVLatentVideo", 96, maximum=96))
    assert "97" not in warning["hint"]
