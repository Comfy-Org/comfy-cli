"""`comfy validate` must lower a frontend/canvas graph to API format first.

Regression for the bug where ``validate_workflow`` (which only inspects the
API/prompt shape ``{id: {class_type, inputs}}``) never iterated the nodes of a
frontend ``{nodes: [...], links: [...]}`` graph and therefore returned
``valid:true`` for a structurally broken canvas workflow. The ``validate``
command now converts a frontend graph with the SAME converter the ``run`` path
uses before calling ``validate_workflow``.

Layered:
  * direct convert + ``Graph.validate_workflow`` (the empirical core), and
  * CLI-level envelope tests via ``CliRunner``.
"""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from comfy_cli.cql.engine import Graph
from comfy_cli.workflow_to_api import convert_ui_to_api, is_api_format

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Fixtures: a small /object_info covering the SD1.5 text-to-image fixture, plus
# helpers to load and break that frontend workflow.
# ---------------------------------------------------------------------------


def _object_info() -> dict:
    """Schemas for every node type in ``sd15_ui_workflow.json``.

    ``ckpt_name`` lists the exact checkpoint the fixture uses so the valid
    graph validates clean (no spurious ``unknown_enum_value``).
    """
    return {
        "CheckpointLoaderSimple": {
            "input": {"required": {"ckpt_name": [["v1-5-pruned-emaonly-fp16.safetensors", "sd_xl_base.safetensors"]]}},
            "input_order": {"required": ["ckpt_name"]},
            "output": ["MODEL", "CLIP", "VAE"],
            "output_name": ["MODEL", "CLIP", "VAE"],
            "display_name": "Load Checkpoint",
            "output_node": False,
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": "MODEL",
                    "positive": "CONDITIONING",
                    "negative": "CONDITIONING",
                    "latent_image": "LATENT",
                    "seed": ["INT", {"default": 0, "control_after_generate": True}],
                    "steps": ["INT", {"default": 20}],
                    "cfg": ["FLOAT", {"default": 8.0}],
                    "sampler_name": [["euler", "euler_ancestral"]],
                    "scheduler": [["normal", "karras"]],
                    "denoise": ["FLOAT", {"default": 1.0}],
                }
            },
            "input_order": {
                "required": [
                    "model",
                    "positive",
                    "negative",
                    "latent_image",
                    "seed",
                    "steps",
                    "cfg",
                    "sampler_name",
                    "scheduler",
                    "denoise",
                ]
            },
            "output": ["LATENT"],
            "output_name": ["LATENT"],
            "display_name": "KSampler",
            "output_node": False,
        },
        "CLIPTextEncode": {
            "input": {"required": {"text": ["STRING", {"multiline": True}], "clip": "CLIP"}},
            "input_order": {"required": ["clip", "text"]},
            "output": ["CONDITIONING"],
            "output_name": ["CONDITIONING"],
            "display_name": "CLIP Text Encode",
            "output_node": False,
        },
        "VAEDecode": {
            "input": {"required": {"samples": "LATENT", "vae": "VAE"}},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "VAE Decode",
            "output_node": False,
        },
        "SaveImage": {
            "input": {"required": {"images": "IMAGE", "filename_prefix": ["STRING", {"default": "ComfyUI"}]}},
            "input_order": {"required": ["images", "filename_prefix"]},
            "output": [],
            "output_name": [],
            "display_name": "Save Image",
            "output_node": True,
        },
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512}],
                    "height": ["INT", {"default": 512}],
                    "batch_size": ["INT", {"default": 1}],
                }
            },
            "input_order": {"required": ["width", "height", "batch_size"]},
            "output": ["LATENT"],
            "output_name": ["LATENT"],
            "display_name": "Empty Latent Image",
            "output_node": False,
        },
    }


def _sd15_ui() -> dict:
    return json.loads((FIXTURES / "sd15_ui_workflow.json").read_text(encoding="utf-8"))


def _break_model_link(wf: dict) -> dict:
    """Delete the litegraph link (id 1) that feeds KSampler(id=3).model.

    Mirrors a user deleting a required-input wire on the canvas: the link is
    removed from ``links`` and the target input's ``link`` is nulled. After
    conversion the ``model`` input becomes ABSENT (not a dangling reference).
    """
    wf = json.loads(json.dumps(wf))
    wf["links"] = [link for link in wf["links"] if link[0] != 1]
    for node in wf["nodes"]:
        if node.get("id") == 3:
            for inp in node.get("inputs", []):
                if inp.get("name") == "model":
                    inp["link"] = None
    return wf


# ---------------------------------------------------------------------------
# Layer 1 — the empirical core: convert a frontend graph, then validate.
# ---------------------------------------------------------------------------


class TestConvertThenValidate:
    def test_deleted_required_link_becomes_absent_and_is_flagged(self):
        """A deleted required-input wire → absent input → required_input_missing.

        This is the exact real-world failure the fix targets: the agent's
        canvas graph had a required KSampler input unwired, yet the API-only
        validator passed it. Verifies (a) the converter drops the input rather
        than emitting a dangling edge, and (b) validate_workflow catches the
        absent required input.
        """
        oi = _object_info()
        api = convert_ui_to_api(_break_model_link(_sd15_ui()), oi)

        # The required input is gone from the lowered node (not a dangling ref).
        assert "model" not in api["3"]["inputs"]

        result = Graph.from_object_info(oi).validate_workflow(api)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing"]
        assert any(e["node_id"] == "3" and e["field"] == "model" for e in missing)

    def test_valid_frontend_graph_lowers_and_validates_clean(self):
        oi = _object_info()
        api = convert_ui_to_api(_sd15_ui(), oi)
        # Lowered form is API-shaped; the KSampler's model IS wired.
        assert is_api_format(api)
        assert api["3"]["inputs"]["model"] == ["4", 0]

        result = Graph.from_object_info(oi).validate_workflow(api)
        assert result["valid"] is True, result["errors"]


# ---------------------------------------------------------------------------
# Layer 2 — CLI envelope tests: `comfy validate` end-to-end.
# ---------------------------------------------------------------------------


def _run_validate(tmp_path: Path, workflow: dict, object_info: dict):
    from comfy_cli.cmdline import app

    wf_path = tmp_path / "workflow.json"
    wf_path.write_text(json.dumps(workflow), encoding="utf-8")
    oi_path = tmp_path / "object_info.json"
    oi_path.write_text(json.dumps(object_info), encoding="utf-8")

    return CliRunner().invoke(
        app,
        ["validate", "--workflow", str(wf_path), "--input", str(oi_path), "--where", "local"],
        env={"COMFY_OUTPUT": "json"},
    )


def _envelope(result) -> dict:
    lines = [ln for ln in result.stdout.splitlines() if ln.strip().startswith("{")]
    assert lines, f"no JSON envelope in output: {result.stdout!r}"
    return json.loads(lines[-1])


_SG_UUID = "f2fdebf6-dfaf-43b6-9eb2-7f70613cfdc1"


def _subgraph_ui_workflow() -> dict:
    """A frontend graph whose only real node is a SaveImage INSIDE a subgraph
    instance (id 57), with none of its link inputs wired — so lowering expands
    it to the composite id ``57:3`` and validation flags its missing inputs.

    An OUTPUT node specifically: validation prunes output-unreachable nodes before
    the required-input check, so a non-output interior node would produce no
    errors for this test to inspect the ids of."""
    return {
        "last_node_id": 60,
        "last_link_id": 0,
        "nodes": [
            {
                "id": 57,
                "type": _SG_UUID,
                "pos": [0, 0],
                "inputs": [],
                "outputs": [],
                "properties": {},
            }
        ],
        "links": [],
        "definitions": {
            "subgraphs": [
                {
                    "id": _SG_UUID,
                    "name": "Sampler",
                    "inputs": [],
                    "outputs": [],
                    "nodes": [
                        {
                            "id": 3,
                            "type": "SaveImage",
                            "inputs": [],
                            "widgets_values": ["ComfyUI"],
                        }
                    ],
                    "links": [],
                }
            ]
        },
    }


class TestValidateSubgraphExecutionIds:
    """Validate reports a subgraph interior by its EXECUTION ID (`57:3`) — the
    same id the lowering mints, the frontend renders, and `set-widget`/`slots`
    accept. It used to rewrite that id to a `57/3` slash address and keep the
    raw one in `api_node_id`, so one node carried two spellings and every
    consumer had to know which surface wanted which. There is one now, so
    nothing is translated and `api_node_id` is gone."""

    def test_lowered_subgraph_error_uses_the_execution_id(self, tmp_path):
        result = _run_validate(tmp_path, _subgraph_ui_workflow(), _object_info())
        assert result.exit_code == 1
        env = _envelope(result)
        missing = [e for e in env["data"]["errors"] if e["code"] == "required_input_missing"]
        assert missing, env["data"]["errors"]
        for e in missing:
            assert e["node_id"] == "57:3", e
            assert "api_node_id" not in e, e

    def test_api_format_input_keeps_raw_ids(self, tmp_path):
        # A caller that hands us an already-lowered API doc addresses THAT doc;
        # its ids pass through untouched, exactly as a canvas input's now do.
        api = {"57:3": {"class_type": "SaveImage", "inputs": {}}}  # output node: reachable
        result = _run_validate(tmp_path, api, _object_info())
        assert result.exit_code == 1
        env = _envelope(result)
        missing = [e for e in env["data"]["errors"] if e["code"] == "required_input_missing"]
        assert missing
        for e in missing:
            assert e["node_id"] == "57:3", e
            assert "api_node_id" not in e, e

    def test_the_reported_id_is_the_id_an_edit_takes(self, tmp_path):
        """The acceptance property: the id validate prints resolves back."""
        from comfy_cli import node_address

        wf = _subgraph_ui_workflow()
        result = _run_validate(tmp_path, wf, _object_info())
        env = _envelope(result)
        ids = {e["node_id"] for e in env["data"]["errors"]} | {w["node_id"] for w in env["data"]["warnings"]}
        assert "57:3" in ids
        for node_id in ids:
            assert node_address.split_node_address(wf, str(node_id)) == ["57", "3"]

    def test_coercible_widget_hint_uses_the_execution_id(self, tmp_path):
        wf = _subgraph_ui_workflow()
        wf["definitions"]["subgraphs"][0]["nodes"][0]["widgets_values"] = [123]

        result = _run_validate(tmp_path, wf, _object_info())

        # The unwired SaveImage remains invalid, but its independently useful
        # coercion warning must name an address `set-widget` accepts as given.
        assert result.exit_code == 1
        data = _envelope(result)["data"]
        [finding] = [w for w in data["warnings"] if w["code"] == "coercible_type"]
        assert finding["node_id"] == "57:3"
        assert "api_node_id" not in finding
        assert finding["field"] == "57:3.SaveImage.filename_prefix"
        assert "57:3.filename_prefix" in finding["hint"]

    def test_coercible_hint_keeps_a_dotted_class_name(self, tmp_path):
        wf = _subgraph_ui_workflow()
        wf["definitions"]["subgraphs"][0]["nodes"][0]["type"] = "Save.Image"
        wf["definitions"]["subgraphs"][0]["nodes"][0]["widgets_values"] = [123]
        object_info = _object_info()
        object_info["Save.Image"] = object_info.pop("SaveImage")

        data = _envelope(_run_validate(tmp_path, wf, object_info))["data"]

        [finding] = [w for w in data["warnings"] if w["code"] == "coercible_type"]
        assert "57:3.filename_prefix" in finding["hint"]

    def test_every_companion_field_keeps_the_execution_id(self, tmp_path, monkeypatch):
        def validate_with_companion(_graph, _workflow):
            return {
                "valid": False,
                "errors": [
                    {
                        "node_id": "57:3",
                        "field": "57:3.SaveImage.filename_prefix",
                        "code": "above_max",
                        "message": "outside the catalog range",
                    }
                ],
                "warnings": [],
            }

        monkeypatch.setattr(Graph, "validate_workflow", validate_with_companion)

        data = _envelope(_run_validate(tmp_path, _subgraph_ui_workflow(), _object_info()))["data"]

        [finding] = data["errors"]
        assert finding["node_id"] == "57:3"
        assert "api_node_id" not in finding
        assert finding["field"] == "57:3.SaveImage.filename_prefix"


class TestValidateCLI:
    def test_broken_frontend_graph_is_flagged(self, tmp_path):
        result = _run_validate(tmp_path, _break_model_link(_sd15_ui()), _object_info())
        assert result.exit_code == 1
        env = _envelope(result)
        assert env["ok"] is False
        assert env["data"]["valid"] is False
        codes = {(e["code"], e["node_id"], e["field"]) for e in env["data"]["errors"]}
        assert ("required_input_missing", "3", "model") in codes

    def test_valid_frontend_graph_passes(self, tmp_path):
        result = _run_validate(tmp_path, _sd15_ui(), _object_info())
        assert result.exit_code == 0
        env = _envelope(result)
        assert env["ok"] is True
        assert env["data"]["valid"] is True
        assert env["data"]["error_count"] == 0

    def test_numeric_string_widget_is_a_warning_not_an_error(self, tmp_path):
        # A template that saved an INT widget as the string "512" runs (the
        # server converts it), so the canvas validates and names the fix.
        wf = _sd15_ui()
        next(n for n in wf["nodes"] if n["id"] == 5)["widgets_values"][0] = "512"

        result = _run_validate(tmp_path, wf, _object_info())

        assert result.exit_code == 0, result.stdout
        data = _envelope(result)["data"]
        assert data["valid"] is True
        [finding] = [w for w in data["warnings"] if w["code"] == "coercible_type"]
        assert (finding["node_id"], finding["value"], finding["coerced_value"]) == ("5", "512", 512)
        assert finding["severity"] == "warning"
        assert finding["field"] == "5.EmptyLatentImage.width"
        assert "5.width -- 512" in finding["hint"]

    def test_already_api_format_is_validated_unchanged(self, tmp_path):
        # A pre-lowered (already-API) graph must still be validated, and must
        # NOT be double-converted. Feeding the lowered valid graph stays valid.
        api = convert_ui_to_api(_sd15_ui(), _object_info())
        assert is_api_format(api)
        result = _run_validate(tmp_path, api, _object_info())
        assert result.exit_code == 0
        assert _envelope(result)["data"]["valid"] is True

    def test_already_api_format_broken_is_still_flagged(self, tmp_path):
        # Drop the model input from the already-API KSampler node: since the
        # graph is already API-shaped, no conversion happens, but validation
        # still runs and catches the absent required input.
        api = convert_ui_to_api(_sd15_ui(), _object_info())
        del api["3"]["inputs"]["model"]
        result = _run_validate(tmp_path, api, _object_info())
        assert result.exit_code == 1
        env = _envelope(result)
        assert env["data"]["valid"] is False
        assert any(
            e["code"] == "required_input_missing" and e["node_id"] == "3" and e["field"] == "model"
            for e in env["data"]["errors"]
        )
