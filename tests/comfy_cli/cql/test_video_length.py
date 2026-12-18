"""Video lengths can pass ordinary range validation but lose frames in the latent."""

import json

import pytest
from typer.testing import CliRunner

from comfy_cli.cmdline import app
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


def validate_cli(tmp_path, length):
    tmp_path.mkdir(parents=True, exist_ok=True)
    object_info = tmp_path / "object_info.json"
    object_info.write_text(
        json.dumps(
            {
                "WanFirstLastFrameToVideo": {
                    "input": {"required": {"length": ["INT", {"min": 1, "max": 16384, "step": 4}]}},
                    "output": ["LATENT"],
                    "output_name": ["samples"],
                },
                "SaveLatent": {
                    "input": {"required": {"samples": ["LATENT"]}},
                    "output": [],
                    "output_node": True,
                },
            }
        )
    )
    workflow = tmp_path / "workflow.json"
    workflow.write_text(
        json.dumps(
            {
                "1": {"class_type": "WanFirstLastFrameToVideo", "inputs": {"length": length}},
                "2": {"class_type": "SaveLatent", "inputs": {"samples": ["1", 0]}},
            }
        )
    )
    original = workflow.read_text()
    result = CliRunner().invoke(
        app,
        ["--json", "validate", "--workflow", str(workflow), "--input", str(object_info)],
        env={"COMFY_WHERE": "local"},
    )
    assert workflow.read_text() == original
    return result, json.loads(result.stdout.strip().splitlines()[-1])["data"]


def test_integral_float_gets_the_same_cli_advisory_without_rewriting_workflow(tmp_path):
    integer_result, integer_data = validate_cli(tmp_path / "integer", 80)
    float_result, float_data = validate_cli(tmp_path / "float", 80.0)
    assert integer_result.exit_code == float_result.exit_code == 0
    assert findings(integer_data) == findings(float_data)


@pytest.mark.parametrize("length", [True, 80.5])
def test_cli_keeps_invalid_int_shapes_out_of_the_advisory(tmp_path, length):
    result, data = validate_cli(tmp_path, length)
    assert result.exit_code == 1
    assert not findings(data)
    assert any(error["code"] == "shape_mismatch" for error in data["errors"])


@pytest.mark.parametrize(
    ("node", "step", "minimum", "requested", "effective"),
    [
        ("EmptyLTXVLatentVideo", 8, 1, 96, 89),
        ("LTXVImgToVideo", 8, 9, "120", 113),
        ("WanImageToVideo", 4, 1, 120, 117),
        ("WanFirstLastFrameToVideo", 4, 1, 80, 77),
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
        (99999, {}),
    ],
)
def test_skip_aligned_unresolved_or_out_of_scope(length, options):
    assert not findings(validate("EmptyLTXVLatentVideo", length, **options))


def test_no_generic_step_rule_or_out_of_bounds_suggestion():
    assert not findings(validate("CustomVideo", 96))
    (warning,) = findings(validate("EmptyLTXVLatentVideo", 96, maximum=96))
    assert "97" not in warning["hint"]
