"""Unit tests for the UI -> API workflow converter."""

import json
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from comfy_cli.workflow_to_api import (
    WorkflowConversionError,
    _markers_omit_a_filled_widget,
    convert_ui_to_api,
    is_api_format,
    is_subgraph_uuid,
    process_dynamic_prompt,
)

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Reusable fixtures: a tiny `/object_info` covering the schemas the tests use.
# ---------------------------------------------------------------------------


@pytest.fixture
def object_info():
    return {
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512}],
                    "height": ["INT", {"default": 512}],
                    "batch_size": ["INT", {"default": 1}],
                }
            },
            "input_order": {"required": ["width", "height", "batch_size"]},
            "output_node": False,
            "output": ["LATENT"],
            "display_name": "Empty Latent Image",
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": ["MODEL"],
                    "seed": ["INT", {"default": 0, "control_after_generate": True}],
                    "steps": ["INT", {"default": 20}],
                    "cfg": ["FLOAT", {"default": 8.0}],
                    "sampler_name": [["euler", "ddim"], {"default": "euler"}],
                    "scheduler": [["normal", "karras"], {"default": "normal"}],
                    "positive": ["CONDITIONING"],
                    "negative": ["CONDITIONING"],
                    "latent_image": ["LATENT"],
                    "denoise": ["FLOAT", {"default": 1.0}],
                }
            },
            "input_order": {
                "required": [
                    "model",
                    "seed",
                    "steps",
                    "cfg",
                    "sampler_name",
                    "scheduler",
                    "positive",
                    "negative",
                    "latent_image",
                    "denoise",
                ]
            },
            "output_node": False,
            "output": ["LATENT"],
            "display_name": "KSampler",
        },
        "PreviewImage": {
            "input": {"required": {"images": ["IMAGE"]}},
            "input_order": {"required": ["images"]},
            "output_node": True,
            "output": [],
            "display_name": "Preview Image",
        },
        "CLIPTextEncode": {
            "input": {
                "required": {
                    "text": ["STRING", {"multiline": True}],
                    "clip": ["CLIP"],
                }
            },
            "input_order": {"required": ["text", "clip"]},
            "output_node": False,
            "output": ["CONDITIONING"],
            "display_name": "CLIP Text Encode",
        },
        "VAEDecode": {
            "input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}},
            "input_order": {"required": ["samples", "vae"]},
            "output_node": False,
            "output": ["IMAGE"],
            "display_name": "VAE Decode",
        },
    }


def _node(node_id, node_type, *, inputs=None, outputs=None, widgets=None, mode=0, **extra):
    """Helper to build a minimal UI node entry."""
    n = {
        "id": node_id,
        "type": node_type,
        "inputs": inputs or [],
        "outputs": outputs or [],
        "mode": mode,
    }
    if widgets is not None:
        n["widgets_values"] = widgets
    n.update(extra)
    return n


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", [{"type": "STRING"}, 7, []])
def test_named_widget_survives_non_sequence_input_spec(object_info, spec):
    object_info["CLIPTextEncode"]["input"]["required"]["text"] = spec
    workflow = {"nodes": [_node(1, "CLIPTextEncode", widgets={"text": "keep this text"})], "links": []}

    prompt = convert_ui_to_api(workflow, object_info)

    assert prompt["1"]["inputs"] == {"text": "keep this text"}


class TestIsApiFormat:
    def test_recognizes_api(self):
        assert is_api_format({"1": {"class_type": "Foo", "inputs": {}}})

    def test_ui_is_not_api(self):
        assert not is_api_format({"nodes": [], "links": []})

    def test_non_dict_is_not_api(self):
        assert not is_api_format([])
        assert not is_api_format("string")
        assert not is_api_format(None)

    def test_empty_dict_is_not_api(self):
        assert not is_api_format({})

    def test_metadata_only_is_not_api(self):
        # Keys exist but none has a class_type
        assert not is_api_format({"prompt": "x", "client_id": "y"})


class TestIsSubgraphUuid:
    def test_real_uuid(self):
        assert is_subgraph_uuid("b43bb7e6-178c-4f1a-b014-ac4d6a50fca2")

    def test_class_name_is_not_uuid(self):
        assert not is_subgraph_uuid("ImageScaleToTotalPixels")

    def test_wrong_length(self):
        assert not is_subgraph_uuid("b43bb7e6-178c-4f1a-b014-ac4d6a50fc")

    def test_wrong_dash_count(self):
        assert not is_subgraph_uuid("b43bb7e6_178c_4f1a_b014_ac4d6a50fca2x")

    def test_non_string(self):
        assert not is_subgraph_uuid(123)
        assert not is_subgraph_uuid(None)


# ---------------------------------------------------------------------------
# Core conversion: end-to-end shape
# ---------------------------------------------------------------------------


class TestConvertCore:
    def test_already_api_is_returned_unchanged(self, object_info):
        api = {"1": {"class_type": "EmptyLatentImage", "inputs": {}, "_meta": {"title": "x"}}}
        assert convert_ui_to_api(api, object_info) == api

    def test_minimal_workflow(self, object_info):
        # EmptyLatentImage(1) -> PreviewImage(2): mark via the VAEDecode chain
        # is overkill — just connect a single link.
        workflow = {
            "nodes": [
                _node(
                    1,
                    "EmptyLatentImage",
                    outputs=[{"name": "LATENT", "type": "LATENT", "links": [100]}],
                    widgets=[512, 512, 1],
                ),
                _node(
                    2,
                    "PreviewImage",
                    inputs=[{"name": "images", "link": 100}],
                    outputs=[],
                ),
            ],
            "links": [[100, 1, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert set(result) == {"1", "2"}
        assert result["1"]["class_type"] == "EmptyLatentImage"
        assert result["1"]["inputs"] == {"width": 512, "height": 512, "batch_size": 1}
        assert result["2"]["class_type"] == "PreviewImage"
        assert result["2"]["inputs"] == {"images": ["1", 0]}

    def test_input_order_follows_schema(self, object_info):
        # KSampler should emit widget values first in schema order, then link inputs.
        # Producer nodes use EmptyLatentImage stand-ins for all three connection
        # inputs; the converter doesn't typecheck, so this is enough to keep the
        # links from being treated as orphans.
        workflow = {
            "nodes": [
                _node(
                    1,
                    "KSampler",
                    inputs=[
                        {"name": "model", "link": 10},
                        {"name": "positive", "link": 11},
                        {"name": "negative", "link": 12},
                        {"name": "latent_image", "link": 13},
                    ],
                    outputs=[{"name": "LATENT", "type": "LATENT", "links": [20]}],
                    widgets=[42, "randomize", 20, 8.0, "euler", "normal", 1.0],
                ),
                _node(2, "EmptyLatentImage", outputs=[{"links": [13]}], widgets=[512, 512, 1]),
                _node(91, "EmptyLatentImage", outputs=[{"links": [10]}], widgets=[64, 64, 1]),
                _node(92, "EmptyLatentImage", outputs=[{"links": [11]}], widgets=[64, 64, 1]),
                _node(93, "EmptyLatentImage", outputs=[{"links": [12]}], widgets=[64, 64, 1]),
                _node(3, "PreviewImage", inputs=[{"name": "images", "link": 20}], outputs=[]),
            ],
            "links": [
                [10, 91, 0, 1, 0, "MODEL"],
                [11, 92, 0, 1, 6, "CONDITIONING"],
                [12, 93, 0, 1, 7, "CONDITIONING"],
                [13, 2, 0, 1, 8, "LATENT"],
                [20, 1, 0, 3, 0, "LATENT"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        # All widget values come before all link inputs, both in schema order.
        keys = list(inputs)
        widget_keys = ["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"]
        link_keys = ["model", "positive", "negative", "latent_image"]
        # Each group should appear in this order.
        assert [k for k in keys if k in widget_keys] == widget_keys
        assert [k for k in keys if k in link_keys] == link_keys
        # Widgets come before links overall
        assert keys.index("denoise") < keys.index("model")
        # Control-after-generate "randomize" was stripped from after seed
        assert inputs["seed"] == 42

    def test_unknown_node_type_uses_class_name_as_title(self, object_info):
        workflow = {
            "nodes": [
                _node(
                    1,
                    "TotallyUnknownNode",
                    outputs=[{"links": [1]}],
                ),
                _node(
                    2,
                    "PreviewImage",
                    inputs=[{"name": "images", "link": 1}],
                    outputs=[],
                ),
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["_meta"]["title"] == "TotallyUnknownNode"

    def test_node_title_overrides_display_name(self, object_info):
        workflow = {
            "nodes": [
                _node(
                    1,
                    "EmptyLatentImage",
                    outputs=[{"links": [1]}],
                    widgets=[512, 512, 1],
                    title="My Custom Title",
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}]),
            ],
            "links": [[1, 1, 0, 2, 0, "LATENT"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["_meta"]["title"] == "My Custom Title"

    def test_invalid_workflow_raises(self, object_info):
        with pytest.raises(WorkflowConversionError):
            convert_ui_to_api({"nodes": "not a list"}, object_info)


# ---------------------------------------------------------------------------
# Special node types
# ---------------------------------------------------------------------------


class TestSpecialNodes:
    def test_primitive_node_inlines_value(self, object_info):
        # PrimitiveNode(1, value=1024) -> EmptyLatentImage(2).width
        workflow = {
            "nodes": [
                _node(
                    1,
                    "PrimitiveNode",
                    outputs=[{"links": [5]}],
                    widgets=[1024, "fixed"],
                ),
                _node(
                    2,
                    "EmptyLatentImage",
                    inputs=[{"name": "width", "link": 5}],
                    outputs=[{"links": [99]}],
                    widgets=[1024, 512, 1],
                ),
                _node(3, "PreviewImage", inputs=[{"name": "images", "link": 99}]),
            ],
            "links": [
                [5, 1, 0, 2, 0, "INT"],
                [99, 2, 0, 3, 0, "LATENT"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "1" not in result  # PrimitiveNode excluded
        # The value flowed from primitive into the consuming node's inputs
        assert result["2"]["inputs"]["width"] == 1024

    @pytest.mark.parametrize("named", [None, {"width": 800, "height": 512, "batch_size": 1}])
    def test_primitive_value_beats_stale_target_slot(self, object_info, named):
        target = _node(2, "EmptyLatentImage", inputs=[{"name": "width", "link": 5}], widgets=[640, 512, 1])
        if named is not None:
            target["widgets_values_named"] = named
        workflow = {
            "nodes": [
                _node(1, "PrimitiveNode", outputs=[{"links": [5]}], widgets=[1024, "fixed"]),
                {**target, "outputs": [{"links": [99]}]},
                _node(3, "PreviewImage", inputs=[{"name": "images", "link": 99}]),
            ],
            "links": [[5, 1, 0, 2, 0, "INT"], [99, 2, 0, 3, 0, "LATENT"]],
        }
        inputs = convert_ui_to_api(workflow, object_info)["2"]["inputs"]
        assert (inputs["width"], inputs["height"]) == (1024, 512)

    @pytest.mark.parametrize(
        ("value", "expected", "properties"),
        [
            ("a {red|blue} hat/* comment */", {"a red hat", "a blue hat"}, {}),
            ("", {""}, {}),
            (None, {None}, {}),
            ("%date:yyyy%", {"saved text"}, {"Run widget replace on values": True}),
        ],
    )
    def test_direct_primitive_uses_target_serialization(self, object_info, value, expected, properties):
        object_info["CLIPTextEncode"]["input"]["required"]["text"][1]["dynamicPrompts"] = True
        workflow = {
            "nodes": [
                {**_node(1, "PrimitiveNode", outputs=[{"links": [5]}], widgets=[value]), "properties": properties},
                _node(2, "CLIPTextEncode", inputs=[{"name": "text", "link": 5}], widgets=["saved text"]),
            ],
            "links": [[5, 1, 0, 2, 0, "STRING"]],
        }
        assert convert_ui_to_api(workflow, object_info)["2"]["inputs"]["text"] in expected

    def test_direct_primitive_keeps_saved_dynamic_combo_branch(self):
        object_info = {
            "Shape": {
                "input": {
                    "required": {
                        "shape": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": "circle", "inputs": {"required": {"radius": ["FLOAT"]}}},
                                    {"key": "square", "inputs": {"required": {"side": ["FLOAT"]}}},
                                ],
                            },
                        ],
                    },
                },
            },
        }
        workflow = {
            "nodes": [
                _node(1, "PrimitiveNode", widgets=["square"]),
                _node(2, "Shape", inputs=[{"name": "shape", "link": 5}], widgets=["circle", 2.0]),
            ],
            "links": [[5, 1, 0, 2, 0, "COMBO"]],
        }
        assert convert_ui_to_api(workflow, object_info)["2"]["inputs"] == {"shape": "circle", "shape.radius": 2.0}

    def test_primitive_behind_reroute_does_not_overwrite_target(self, object_info):
        # The frontend copies a PrimitiveNode's value only to directly linked widgets.
        workflow = {
            "nodes": [
                _node(1, "PrimitiveNode", outputs=[{"links": [4]}], widgets=[1024, "fixed"]),
                _node(4, "Reroute", inputs=[{"name": "", "link": 4}], outputs=[{"links": [5]}]),
                _node(
                    2,
                    "EmptyLatentImage",
                    inputs=[{"name": "width", "link": 5}],
                    outputs=[{"links": [99]}],
                    widgets=[640, 512, 1],
                ),
                _node(3, "PreviewImage", inputs=[{"name": "images", "link": 99}]),
            ],
            "links": [[4, 1, 0, 4, 0, "INT"], [5, 4, 0, 2, 0, "INT"], [99, 2, 0, 3, 0, "LATENT"]],
        }
        assert convert_ui_to_api(workflow, object_info)["2"]["inputs"]["width"] == 640

    def test_reroute_is_transparent(self, object_info):
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "Reroute",
                    inputs=[{"name": "in", "link": 1}],
                    outputs=[{"links": [2]}],
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}]),
            ],
            "links": [
                [1, 1, 0, 99, 0, "LATENT"],
                [2, 99, 0, 2, 0, "LATENT"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "99" not in result  # Reroute excluded
        # The reroute's downstream consumer points at the reroute's source
        assert result["2"]["inputs"]["images"] == ["1", 0]

    def test_get_set_node_pair(self, object_info):
        # SetNode publishes node 1's output as variable "myvar"
        # GetNode reads "myvar" and forwards to node 2
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [10]}], widgets=[512, 512, 1]),
                _node(
                    20,
                    "SetNode",
                    inputs=[{"name": "value", "link": 10}],
                    widgets=["myvar"],
                ),
                _node(
                    21,
                    "GetNode",
                    outputs=[{"links": [11]}],
                    widgets=["myvar"],
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 11}]),
            ],
            "links": [
                [10, 1, 0, 20, 0, "LATENT"],
                [11, 21, 0, 2, 0, "LATENT"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "20" not in result  # SetNode excluded
        assert "21" not in result  # GetNode excluded
        assert result["2"]["inputs"]["images"] == ["1", 0]

    def test_muted_node_is_excluded(self, object_info):
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    2,
                    "PreviewImage",
                    inputs=[{"name": "images", "link": 1}],
                    mode=2,  # muted
                ),
            ],
            "links": [[1, 1, 0, 2, 0, "LATENT"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        # Both 1 (no downstream consumer after 2 is muted, and not OUTPUT_NODE
        # because it has no connected output) and 2 (muted) are excluded.
        assert "2" not in result

    def test_bypassed_node_passes_through(self, object_info):
        # 1 -> 99 (bypassed) -> 2; result should connect 1 directly to 2.
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "VAEDecode",  # any passthrough-able node will do
                    inputs=[
                        {"name": "samples", "type": "LATENT", "link": 1},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    outputs=[{"name": "IMAGE", "type": "LATENT", "links": [2]}],
                    mode=4,  # bypassed
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}]),
            ],
            "links": [
                [1, 1, 0, 99, 0, "LATENT"],
                [2, 99, 0, 2, 0, "LATENT"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "99" not in result  # bypassed
        assert result["2"]["inputs"]["images"] == ["1", 0]

    def test_load_image_output_excluded(self, object_info):
        # LoadImageOutput is the only hardcoded UI-only exclusion.
        workflow = {
            "nodes": [
                _node(
                    1,
                    "LoadImageOutput",
                    outputs=[{"links": [1]}],
                    widgets=["pic.png"],
                ),
                _node(
                    2,
                    "PreviewImage",
                    inputs=[{"name": "images", "link": 1}],
                ),
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "1" not in result

    def test_note_node_excluded(self, object_info):
        workflow = {
            "nodes": [
                _node(1, "Note", widgets=["just text"]),
                _node(2, "EmptyLatentImage", outputs=[{"links": []}], widgets=[512, 512, 1]),
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "1" not in result

    def test_output_node_kept_even_without_outgoing_links(self, object_info):
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                # PreviewImage's `output_node` is True in the schema → kept.
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}], outputs=[]),
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "2" in result

    def test_unwired_node_still_emitted(self, object_info):
        # A node with no connected outputs and no schema-declared output_node
        # used to be dropped by an aggressive "dead-branch" heuristic. The
        # frontend's graphToPrompt() emits every non-virtual, non-muted,
        # non-bypassed node regardless — the executor only runs nodes
        # reachable from sinks, so leftover unwired nodes are harmless.
        # See cloud-mcp-server/src/converter/nodeFilter.ts shouldIncludeInOutput.
        workflow = {
            "nodes": [
                _node(
                    99,
                    "EmptyLatentImage",
                    outputs=[{"links": []}],
                    widgets=[64, 64, 1],
                ),
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "99" in result
        assert result["99"]["class_type"] == "EmptyLatentImage"
        assert result["99"]["inputs"] == {"width": 64, "height": 64, "batch_size": 1}

    def test_unwired_load_node_still_emitted(self, object_info):
        # Real cloud-mcp regression: a saved workflow has a LoadAudio that the
        # user added but didn't yet wire to anything. The frontend's
        # graphToPrompt() emits it; we used to drop it via dead-branch
        # exclusion, losing the node entirely from the API output.
        load_audio_schema = {
            "LoadAudio": {
                "input": {
                    "required": {
                        "audio": [["song.mp3"], {}],
                    }
                },
                "input_order": {"required": ["audio"]},
                "output_node": False,
                "output": ["AUDIO"],
                "display_name": "Load Audio",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "LoadAudio",
                    "inputs": [],
                    "outputs": [{"name": "AUDIO", "type": "AUDIO", "links": None}],
                    "widgets_values": ["song.mp3"],
                    "mode": 0,
                },
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, load_audio_schema)
        assert "1" in result
        assert result["1"]["inputs"] == {"audio": "song.mp3"}

    def test_markdown_note_excluded(self, object_info):
        # MarkdownNote is a UI-only documentation node with no Python class
        # behind it. Must never appear in the API output even when not
        # otherwise filtered out by dead-branch logic (which we no longer
        # apply).
        workflow = {
            "nodes": [
                _node(
                    1,
                    "MarkdownNote",
                    outputs=[],
                    widgets=["# Heading\n\nSome documentation"],
                ),
                _node(2, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(3, "PreviewImage", inputs=[{"name": "images", "link": 1}], outputs=[]),
            ],
            "links": [[1, 2, 0, 3, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "1" not in result
        assert {"2", "3"} <= set(result)


# ---------------------------------------------------------------------------
# Schema-aware behaviors
# ---------------------------------------------------------------------------


class TestSchemaAwareBehavior:
    def test_combo_value_normalized_case_insensitively(self, object_info):
        workflow = {
            "nodes": [
                _node(
                    1,
                    "KSampler",
                    inputs=[],
                    outputs=[{"links": []}],
                    widgets=[1, "fixed", 1, 1.0, "EULER", "Normal", 1.0],
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": None}]),
            ],
            "links": [],
        }
        # KSampler with no inputs is not a viable workflow, but we just want the
        # combo normalization assertion. Bypass the dead-branch exclusion by
        # giving it a real downstream link.
        workflow["nodes"][0]["outputs"] = [{"links": [1]}]
        workflow["nodes"][1]["inputs"][0]["link"] = 1
        workflow["links"] = [[1, 1, 0, 2, 0, "LATENT"]]

        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"]["sampler_name"] == "euler"  # normalized to lowercase
        assert result["1"]["inputs"]["scheduler"] == "normal"

    def test_defaults_filled_when_widget_values_absent(self, object_info):
        # Node with only one widget value; the others should come from schema defaults
        # (object_info["EmptyLatentImage"]["input"]["required"]["height"]["default"] = 512)
        workflow = {
            "nodes": [
                _node(
                    1,
                    "EmptyLatentImage",
                    outputs=[{"links": [1]}],
                    widgets=[1024],  # only width supplied
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}]),
            ],
            "links": [[1, 1, 0, 2, 0, "LATENT"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"]["width"] == 1024
        assert result["1"]["inputs"]["height"] == 512  # filled from schema default
        assert result["1"]["inputs"]["batch_size"] == 1


# ---------------------------------------------------------------------------
# Subgraph expansion
# ---------------------------------------------------------------------------


class TestMalformedInputHardening:
    """The converter must never crash on a malformed workflow — only raise a
    typed :class:`WorkflowConversionError` (or skip the offending pieces with a
    log warning). The CLI wraps those into a clean exit; uncaught exceptions
    would bubble up as a raw Python traceback, which is unacceptable for an
    experimental feature.
    """

    def test_rejects_non_dict_workflow(self, object_info):
        with pytest.raises(WorkflowConversionError):
            convert_ui_to_api(None, object_info)
        with pytest.raises(WorkflowConversionError):
            convert_ui_to_api("nope", object_info)

    def test_rejects_non_dict_object_info(self):
        with pytest.raises(WorkflowConversionError):
            convert_ui_to_api({"nodes": [], "links": []}, "not a dict")

    def test_rejects_missing_nodes_or_links(self, object_info):
        with pytest.raises(WorkflowConversionError):
            convert_ui_to_api({}, object_info)
        with pytest.raises(WorkflowConversionError):
            convert_ui_to_api({"nodes": "oops", "links": []}, object_info)

    def test_skips_non_dict_node_entries(self, object_info):
        # A workflow with mixed garbage in the nodes list should still convert
        # the well-formed nodes and ignore the rest.
        workflow = {
            "nodes": [
                None,
                42,
                "string",
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}], outputs=[]),
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert set(result) == {"1", "2"}

    def test_tolerates_garbage_in_inputs_and_outputs(self, object_info):
        # Outputs/inputs containing non-dict garbage shouldn't crash collection.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "inputs": [None, 42, {"name": "x", "link": None}],
                    "outputs": [None, 42, {"name": "LATENT", "links": [1]}],
                    "widgets_values": [512, 512, 1],
                    "mode": 0,
                },
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}], outputs=[]),
            ],
            "links": [[1, 1, 2, 2, 0, "IMAGE"]],
        }
        # Should not raise.
        result = convert_ui_to_api(workflow, object_info)
        assert "1" in result
        assert "2" in result

    def test_tolerates_non_list_widgets_values(self, object_info):
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}]),  # no widgets at all
                {
                    "id": 2,
                    "type": "EmptyLatentImage",
                    "outputs": [{"links": [2]}],
                    "widgets_values": 42,  # invalid: an int
                    "mode": 0,
                },
                _node(3, "PreviewImage", inputs=[{"name": "images", "link": 2}], outputs=[]),
            ],
            "links": [[1, 1, 0, 3, 0, "IMAGE"], [2, 2, 0, 3, 0, "IMAGE"]],
        }
        # Should not raise; the node with int widgets_values just emits no widgets.
        result = convert_ui_to_api(workflow, object_info)
        assert "2" in result

    def test_tolerates_non_numeric_slot_in_link(self, object_info):
        # A bypass-time link with a string slot index should fall back to slot 0.
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                {
                    "id": 99,
                    "type": "VAEDecode",
                    "inputs": [{"name": "samples", "type": "LATENT", "link": 1}],
                    "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    "mode": 4,
                },
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}], outputs=[]),
            ],
            # Note: source_slot is the string "weird" instead of an int.
            "links": [[1, 1, 0, 99, 0, "LATENT"], [2, 99, "weird", 2, 0, "IMAGE"]],
        }
        # Should not raise.
        result = convert_ui_to_api(workflow, object_info)
        assert "2" in result

    def test_tolerates_garbage_definitions(self, object_info):
        # definitions could be a list, None, or otherwise wrong-shape.
        for bad_defs in ([], "string", 42, {"subgraphs": "not a list"}):
            workflow = {
                "nodes": [
                    _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                    _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}], outputs=[]),
                ],
                "links": [[1, 1, 0, 2, 0, "IMAGE"]],
                "definitions": bad_defs,
            }
            result = convert_ui_to_api(workflow, object_info)
            assert set(result) == {"1", "2"}, f"failed with definitions={bad_defs!r}"

    def test_set_get_node_with_unhashable_var_name_does_not_crash(self, object_info):
        # SetNode/GetNode publish/read a variable name that becomes a dict key
        # in the tracer. If the saved widgets_values[0] is a list or dict,
        # using it as a key raises TypeError. _collect_get_set_mappings runs
        # before the per-node try/except wrapper, so an unguarded SetNode in
        # particular aborts the whole conversion.
        for bad_var in (["list-as-var"], {"dict": "as-var"}, None, ""):
            workflow = {
                "nodes": [
                    _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                    {
                        "id": 20,
                        "type": "SetNode",
                        "inputs": [{"name": "v", "link": 1}],
                        "widgets_values": [bad_var],
                        "mode": 0,
                    },
                ],
                "links": [[1, 1, 0, 20, 0, "LATENT"]],
            }
            # Should not raise, no matter how unhashable the var name is.
            convert_ui_to_api(workflow, object_info)

    def test_unhashable_link_value_in_global_helpers_does_not_crash(self, object_info):
        # ``link_id in link_map`` raises TypeError on unhashable values, so
        # _collect_reroute_sources / _collect_get_set_mappings / subgraph
        # linkIds resolution used to abort the entire conversion when a
        # single saved Reroute / SetNode / subgraph input had ``link: []``
        # (or ``{}``, etc.).
        cases = [
            (
                "reroute_list",
                {
                    "nodes": [{"id": 1, "type": "Reroute", "inputs": [{"link": []}], "outputs": [], "mode": 0}],
                    "links": [],
                },
            ),
            (
                "reroute_dict",
                {
                    "nodes": [{"id": 1, "type": "Reroute", "inputs": [{"link": {}}], "outputs": [], "mode": 0}],
                    "links": [],
                },
            ),
            (
                "setnode_list",
                {
                    "nodes": [
                        {
                            "id": 1,
                            "type": "SetNode",
                            "inputs": [{"link": []}],
                            "outputs": [],
                            "widgets_values": ["myvar"],
                            "mode": 0,
                        }
                    ],
                    "links": [],
                },
            ),
            (
                "subgraph_linkIds_list",
                {
                    "nodes": [
                        {
                            "id": 1,
                            "type": "11111111-2222-3333-4444-555555555555",
                            "inputs": [],
                            "outputs": [],
                        }
                    ],
                    "links": [],
                    "definitions": {
                        "subgraphs": [
                            {
                                "id": "11111111-2222-3333-4444-555555555555",
                                "nodes": [],
                                "links": [],
                                "inputs": [{"name": "x", "linkIds": [["bad"]]}],
                                "outputs": [],
                            }
                        ]
                    },
                },
            ),
            (
                "subgraph_linkIds_scalar",
                {
                    "nodes": [
                        {
                            "id": 1,
                            "type": "11111111-2222-3333-4444-555555555555",
                            "inputs": [],
                            "outputs": [],
                        }
                    ],
                    "links": [],
                    "definitions": {
                        "subgraphs": [
                            {
                                "id": "11111111-2222-3333-4444-555555555555",
                                "nodes": [],
                                "links": [],
                                "inputs": [{"name": "x", "linkIds": 1}],
                                "outputs": [],
                            }
                        ]
                    },
                },
            ),
        ]
        for _label, workflow in cases:
            # Should not raise — each malformed link is silently skipped.
            convert_ui_to_api(workflow, object_info)

    def test_subgraph_link_with_unhashable_id_is_skipped(self, object_info):
        # Internal link IDs are dict keys; an unhashable id used to crash
        # the whole subgraph expansion (which runs before the per-node
        # try/except), aborting conversion before anything could be emitted.
        SG_UUID = "11111111-2222-3333-4444-555555555555"
        for bad_id in (["x"], {"k": 1}, None):
            workflow = {
                "nodes": [{"id": 1, "type": SG_UUID, "inputs": [], "outputs": []}],
                "links": [],
                "definitions": {
                    "subgraphs": [
                        {
                            "id": SG_UUID,
                            "nodes": [],
                            "links": [{"id": bad_id, "origin_id": 1, "target_id": 2}],
                            "inputs": [],
                            "outputs": [],
                        }
                    ]
                },
            }
            # Should not raise — bad link is just dropped.
            convert_ui_to_api(workflow, object_info)

    def test_inner_node_with_unhashable_link_id_does_not_crash(self, object_info):
        # An inner subgraph node whose input's ``link`` field is not an int
        # used to crash _rewrite_internal_input's ``internal_link_map.get``
        # / ``link_id in link_id_remap`` lookup.
        SG_UUID = "22222222-3333-4444-5555-666666666666"
        workflow = {
            "nodes": [{"id": 1, "type": SG_UUID, "inputs": [], "outputs": []}],
            "links": [],
            "definitions": {
                "subgraphs": [
                    {
                        "id": SG_UUID,
                        "nodes": [
                            {
                                "id": 9,
                                "type": "Foo",
                                "inputs": [{"link": ["weird"]}],
                                "outputs": [],
                            }
                        ],
                        "links": [{"id": 5, "origin_id": 1, "target_id": 9}],
                        "inputs": [],
                        "outputs": [],
                    }
                ]
            },
        }
        # Should not raise.
        convert_ui_to_api(workflow, object_info)

    def test_malformed_subgraph_definition_does_not_crash(self, object_info):
        # Subgraph expansion runs before the per-node try/except wrapper, so
        # the defensive checks live in the helpers themselves. Each of these
        # malformed-definition shapes used to leak an AttributeError/TypeError
        # before the helpers were guarded.
        sg_uuid = "11111111-2222-3333-4444-555555555555"
        cases = [
            # sg.inputs contains non-dict entries
            {"id": sg_uuid, "nodes": [], "links": [], "inputs": [None, 42, ["x"]]},
            # sg.outputs contains non-dict entries
            {"id": sg_uuid, "nodes": [], "links": [], "outputs": [None, 42]},
            # sg.id is unhashable; the def is silently dropped
            {"id": {"weird": True}, "nodes": [], "links": []},
            {"id": ["x"], "nodes": [], "links": []},
        ]
        for sg in cases:
            workflow = {
                "nodes": [{"id": 1, "type": sg_uuid, "inputs": [], "outputs": []}],
                "links": [],
                "definitions": {"subgraphs": [sg]},
            }
            # Should not raise, regardless of how malformed the subgraph def is.
            convert_ui_to_api(workflow, object_info)

    def test_outer_subgraph_node_with_non_dict_inputs_does_not_crash(self, object_info):
        sg_uuid = "11111111-2222-3333-4444-555555555555"
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": sg_uuid,
                    "inputs": [None, 42, {"name": "x"}],
                    "outputs": [],
                }
            ],
            "links": [],
            "definitions": {
                "subgraphs": [{"id": sg_uuid, "nodes": [], "links": [], "inputs": [{"name": "x"}], "outputs": []}]
            },
        }
        # Should not raise.
        convert_ui_to_api(workflow, object_info)

    def test_overlay_accepts_scalar_definition_nodes_and_instance_inputs(self, object_info):
        sg_uuid = "11111111-2222-3333-4444-555555555555"
        workflow = {
            "nodes": [{"id": 1, "type": sg_uuid, "inputs": 1, "outputs": []}],
            "links": [],
            "definitions": {"subgraphs": [{"id": sg_uuid, "nodes": 1, "links": [], "inputs": []}]},
        }

        assert convert_ui_to_api(workflow, object_info) == {}

    def test_definition_expansion_metrics_are_computed_once_per_definition(self, monkeypatch):
        from comfy_cli import workflow_to_api as converter

        sg_uuid = "11111111-2222-3333-4444-555555555555"
        definition = {"id": sg_uuid, "nodes": [0, 0, 0], "links": [0, 0], "inputs": [], "outputs": []}
        calls = 0
        original = converter._definition_expansion_metrics

        def counted(candidate):
            nonlocal calls
            calls += 1
            return original(candidate)

        monkeypatch.setattr(converter, "_definition_expansion_metrics", counted)
        converter._expand_subgraphs(
            [{"id": index, "type": sg_uuid, "inputs": [], "outputs": []} for index in range(20)],
            [],
            {sg_uuid: definition},
        )

        assert calls == 1

    def test_promoted_overlay_has_one_per_conversion_visit_budget(self, monkeypatch):
        from comfy_cli import workflow_to_api as converter

        sg_uuid = "11111111-2222-3333-4444-555555555555"
        definition = {
            "id": sg_uuid,
            "nodes": [{"id": 1, "type": "Foo"}, {"id": 2, "type": "Foo"}],
            "links": [],
            "inputs": [],
        }
        workflow = {
            "nodes": [{"id": 1, "type": sg_uuid, "inputs": [], "outputs": []}],
            "links": [],
            "definitions": {"subgraphs": [definition]},
        }
        monkeypatch.setattr(converter, "_MAX_SUBGRAPH_EXPANSION_BUDGET", 2)

        with pytest.raises(WorkflowConversionError, match="overlay exceeded"):
            converter._overlay_promoted_host_values({}, workflow, {sg_uuid: definition})

    def test_v3_combo_option_with_non_dict_inputs_keeps_node(self):
        # A V3 dynamic combo option whose ``inputs`` field is malformed
        # (string / list / etc., not the expected INPUT_TYPES-shaped dict)
        # used to crash _dynamic_combo_selected_subs; the per-node wrapper
        # caught the AttributeError but silently dropped the entire node.
        # Now we degrade to "no sub-inputs" and keep the rest of the node.
        object_info = {
            "Foo": {
                "input": {
                    "required": {
                        "shape": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"key": "square", "inputs": "not-a-dict"}]},
                        ]
                    }
                },
                "input_order": {"required": ["shape"]},
                "output_node": True,
                "display_name": "Foo",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "Foo",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["square", 5.0],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        # Node emitted, no crash, no silently-dropped node.
        assert result["1"]["class_type"] == "Foo"
        assert result["1"]["inputs"]["shape"] == "square"

    def test_v3_combo_conversion_matches_server_boolean_numeric_equality(self):
        object_info = {
            "Foo": {
                "input": {
                    "required": {
                        "shape": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": 1, "inputs": {"required": {"number": ["INT", {}]}}},
                                    {"key": True, "inputs": {"required": {"boolean": ["INT", {}]}}},
                                ]
                            },
                        ]
                    }
                },
                "input_order": {"required": ["shape"]},
                "output_node": True,
                "display_name": "Foo",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "Foo",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [True, 7],
                    "mode": 0,
                }
            ],
            "links": [],
        }

        result = convert_ui_to_api(workflow, object_info)

        assert result["1"]["inputs"] == {"shape": True, "shape.number": 7}

    def test_malformed_schema_input_does_not_crash(self):
        # Several helpers do ``schema.get("input") or {}`` then ``.get(section)``.
        # If "input" was ever a non-dict, ``.get`` would AttributeError before
        # any per-node wrapper saw it. /object_info doesn't emit malformed
        # schemas today, but the rest of the converter is paranoid about
        # exactly this shape — keep the contract uniform.
        for bad_input in ([], "string", 42):
            object_info = {
                "Bar": {
                    "input": bad_input,
                    "input_order": {"required": []},
                    "output_node": True,
                    "display_name": "Bar",
                }
            }
            workflow = {
                "nodes": [
                    {
                        "id": 1,
                        "type": "Bar",
                        "inputs": [],
                        "outputs": [],
                        "widgets_values": [],
                        "mode": 0,
                    }
                ],
                "links": [],
            }
            result = convert_ui_to_api(workflow, object_info)
            assert "1" in result

    def test_malformed_schema_input_order_does_not_crash(self):
        # Same defensive contract for the ``input_order`` block.
        for bad_order in ([], "string", 42):
            object_info = {
                "Bar": {
                    "input": {"required": {"x": ["INT", {"default": 0}]}},
                    "input_order": bad_order,
                    "output_node": True,
                    "display_name": "Bar",
                }
            }
            workflow = {
                "nodes": [
                    {
                        "id": 1,
                        "type": "Bar",
                        "inputs": [],
                        "outputs": [],
                        "widgets_values": [42],
                        "mode": 0,
                    }
                ],
                "links": [],
            }
            result = convert_ui_to_api(workflow, object_info)
            assert "1" in result

    @pytest.mark.parametrize("bad_section", [None, [], "malformed"])
    @pytest.mark.parametrize("valid_section", ["required", "optional"])
    def test_widget_conversion_keeps_valid_sibling_section(self, object_info, bad_section, valid_section):
        schema = object_info["EmptyLatentImage"]
        fields = schema["input"]["required"]
        schema["input"] = {
            valid_section: fields,
            "optional" if valid_section == "required" else "required": bad_section,
        }
        schema["input_order"] = {valid_section: ["width", "height", "batch_size"]}
        workflow = {"nodes": [_node(1, "EmptyLatentImage", widgets=[640, 480, 2])], "links": []}

        result = convert_ui_to_api(workflow, object_info)

        assert result["1"]["inputs"] == {"width": 640, "height": 480, "batch_size": 2}

    def test_single_bad_node_does_not_abort_conversion(self, object_info, caplog):
        # We can't easily induce _build_api_node to throw on real input, so
        # monkeypatch it for this test.
        import logging

        from comfy_cli import workflow_to_api as mod

        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}], outputs=[]),
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }
        original_build = mod._build_api_node
        calls = {"n": 0}

        def flaky_build(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated converter bug")
            return original_build(**kwargs)

        mod._build_api_node = flaky_build
        try:
            with caplog.at_level(logging.ERROR, logger="comfy_cli.workflow_to_api"):
                result = convert_ui_to_api(workflow, object_info)
        finally:
            mod._build_api_node = original_build
        # The second node still made it in even though the first crashed.
        assert "2" in result
        assert any("Failed to convert node" in rec.message for rec in caplog.records)


class TestControlAfterGenerate:
    """The control_after_generate filter must be schema-aware so it doesn't
    silently corrupt legitimate widget values that happen to equal a control
    keyword.
    """

    def test_seed_widget_with_control_marker_strips_correctly(self):
        # KSampler has ``control_after_generate: True`` on seed → the
        # synthetic marker string after the seed value must be stripped.
        object_info = {
            "KSampler": {
                "input": {
                    "required": {
                        "seed": ["INT", {"default": 0, "control_after_generate": True}],
                        "steps": ["INT", {"default": 20}],
                        "sampler_name": [["euler", "ddim"]],
                    }
                },
                "input_order": {"required": ["seed", "steps", "sampler_name"]},
                "output_node": True,
                "display_name": "KSampler",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "KSampler",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [42, "randomize", 20, "euler"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"] == {"seed": 42, "steps": 20, "sampler_name": "euler"}

    def test_legitimate_value_named_fixed_is_preserved(self):
        # A COMBO option literally named "fixed" used to be stripped by the
        # naive filter, sliding every later widget out of alignment.
        object_info = {
            "ControlLike": {
                "input": {
                    "required": {
                        "mode": [["loose", "fixed", "strict"]],
                        "label": ["STRING", {}],
                    }
                },
                "input_order": {"required": ["mode", "label"]},
                "output_node": True,
                "display_name": "Control-like",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "ControlLike",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["fixed", "hello"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"] == {"mode": "fixed", "label": "hello"}

    def test_unknown_node_falls_back_to_legacy_filter(self):
        # No schema → no schema-aware filter possible. We fall back to the
        # positional string-match heuristic, which matches SethRobinson's
        # reference behavior for unknown nodes.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "TotallyUnknownNode",
                    "inputs": [],
                    "outputs": [{"links": [1]}],
                    "widgets_values": [42, "randomize", 20],
                    "mode": 0,
                },
                {
                    "id": 2,
                    "type": "TotallyUnknownConsumer",
                    "inputs": [{"name": "x", "link": 1}],
                    "outputs": [],
                    "mode": 0,
                },
            ],
            "links": [[1, 1, 0, 2, 0, "*"]],
        }
        # Should not raise; widget_values processing for unknown types just
        # falls back to the legacy filter and produces an empty input map.
        convert_ui_to_api(workflow, {})


class TestWildcardInputType:
    """``*`` and ``""`` are wildcard *connection* types in litegraph. The
    frontend never renders a widget for them — ``PreviewAny.source`` is the
    canonical example. They previously slipped through the lowercase-fallback
    in ``_is_widget_input`` because ``"*".isupper()`` returns ``False`` (no
    cased characters), so the converter consumed a widgets_values slot for
    them and shifted every later widget out of alignment.
    """

    OI = {
        "Source": {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output_node": False,
            "output": ["INT"],
            "display_name": "Source",
        },
        "PreviewAny": {
            "input": {
                "required": {
                    "source": ["*", {}],  # wildcard connection — NOT a widget
                }
            },
            "input_order": {"required": ["source"]},
            "output_node": True,
            "display_name": "Preview Any",
        },
        "WildEmpty": {
            "input": {
                "required": {
                    "anything": ["", {}],  # empty-string wildcard
                    "actual_widget": ["INT", {"default": 0}],
                }
            },
            "input_order": {"required": ["anything", "actual_widget"]},
            "output_node": True,
            "display_name": "WildEmpty",
        },
    }

    def test_star_wildcard_not_treated_as_widget(self):
        workflow = {
            "nodes": [
                _node(99, "Source", outputs=[{"links": [10]}]),
                {
                    "id": 1,
                    "type": "PreviewAny",
                    "inputs": [{"name": "source", "type": "*", "link": 10}],
                    "outputs": [],
                    "widgets_values": [],
                    "mode": 0,
                },
            ],
            "links": [[10, 99, 0, 1, 0, "INT"]],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"]["source"] == ["99", 0]

    def test_empty_string_wildcard_does_not_consume_widget_slot(self):
        # Old behavior would consume widgets_values[0] for the wildcard and
        # emit nothing for actual_widget. Fixed: wildcard is connection-only,
        # the single widget value maps to actual_widget.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "WildEmpty",
                    "inputs": [{"name": "anything", "type": "", "link": None}],
                    "outputs": [],
                    "widgets_values": [42],
                    "mode": 0,
                },
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"]["actual_widget"] == 42
        assert "anything" not in result["1"]["inputs"]


class TestMixedCaseLinkType:
    """A socket type without a registered frontend widget is a connection,
    whatever its letter case. ``VHS_LoadVideo.meta_batch`` (type
    ``VHS_BatchManager``) sits before the ``format`` widget; giving it a
    ``widgets_values`` slot shifted ``format="None"`` into ``meta_batch`` and
    the node crashed on the worker (`'str' object has no attribute 'inputs'`,
    117 failed cloud jobs in 30 days)."""

    OI = {
        "VHS_LoadVideo": {
            "input": {
                "required": {
                    "video": [["clip.mp4"]],
                    "select_every_nth": ["INT", {"default": 1}],
                },
                "optional": {
                    "meta_batch": ["VHS_BatchManager"],
                    "format": [["None", "AnimateDiff"], {"default": "AnimateDiff"}],
                },
            },
            "input_order": {"required": ["video", "select_every_nth"], "optional": ["meta_batch", "format"]},
            "output_node": True,
            "output": ["IMAGE"],
        },
    }

    def test_mixed_case_link_socket_owns_no_widget_slot(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "VHS_LoadVideo",
                    "mode": 0,
                    "inputs": [{"name": "meta_batch", "type": "VHS_BatchManager", "link": None}],
                    "outputs": [],
                    "widgets_values": ["clip.mp4", 1, "None"],
                }
            ],
            "links": [],
        }

        inputs = convert_ui_to_api(workflow, self.OI)["1"]["inputs"]

        assert "meta_batch" not in inputs
        assert inputs["format"] == "None"


class TestImplicitSeedCompanion:
    """The frontend's ``useIntWidget`` composable adds a
    ``control_after_generate`` companion widget for inputs named ``seed`` or
    ``noise_seed``, even when the schema doesn't declare the flag. Older
    workflows saved before this behavior may not have the companion value
    in widgets_values, so we use peek-based detection to handle both cases.
    """

    OI = {
        "Sampler": {
            "input": {
                "required": {
                    "seed": ["INT", {"default": 0}],  # no control_after_generate flag
                    "steps": ["INT", {"default": 20}],
                    "sampler_name": [["euler", "ddim"], {}],
                }
            },
            "input_order": {"required": ["seed", "steps", "sampler_name"]},
            "output_node": True,
            "display_name": "Sampler",
        },
        "NoiseUser": {
            "input": {
                "required": {
                    "noise_seed": ["INT", {"default": 0}],
                    "denoise": ["FLOAT", {"default": 1.0}],
                }
            },
            "input_order": {"required": ["noise_seed", "denoise"]},
            "output_node": True,
            "display_name": "NoiseUser",
        },
        "RegularInt": {
            "input": {
                "required": {
                    "value": ["INT", {"default": 0}],
                    "label": ["STRING", {}],
                }
            },
            "input_order": {"required": ["value", "label"]},
            "output_node": True,
            "display_name": "RegularInt",
        },
        # A seed-substring INT (unflagged, no real companion) immediately followed
        # by a COMBO that legitimately lists a control keyword among its options.
        "SeedThenCombo": {
            "input": {
                "required": {
                    "variation_seed": ["INT", {"default": 0}],
                    "mode": [["fixed", "auto", "manual"], {}],
                    "strength": ["FLOAT", {"default": 1.0}],
                }
            },
            "input_order": {"required": ["variation_seed", "mode", "strength"]},
            "output_node": True,
            "display_name": "SeedThenCombo",
        },
    }

    def test_seed_named_input_strips_implicit_companion(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "Sampler",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [42, "randomize", 25, "euler"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"] == {"seed": 42, "steps": 25, "sampler_name": "euler"}

    def test_noise_seed_named_input_strips_implicit_companion(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "NoiseUser",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [12345, "fixed", 0.85],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"] == {"noise_seed": 12345, "denoise": 0.85}

    def test_seed_input_without_companion_still_works(self):
        # Older saved workflows from before the implicit-companion era don't
        # have the marker in widgets_values. Peek-based detection avoids
        # consuming a non-control value.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "Sampler",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [42, 25, "euler"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"] == {"seed": 42, "steps": 25, "sampler_name": "euler"}

    def test_regular_int_input_does_not_strip_control_value(self):
        # A non-seed INT input has no implicit companion. A widget value that
        # happens to equal "randomize" must not be stripped — it slides into
        # the next slot. The user has bad data, but our filter shouldn't
        # silently eat it.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "RegularInt",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [99, "randomize"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"]["value"] == 99
        assert result["1"]["inputs"]["label"] == "randomize"

    def test_seed_does_not_steal_next_combos_control_keyword_value(self):
        # `variation_seed` is a seed-substring INT with NO real companion; the
        # NEXT widget is a COMBO whose legitimate saved value is "fixed" (one of
        # its own options). The converter must keep "fixed" as the combo's value
        # rather than consuming it as a phantom control_after_generate marker
        # (which would drop it and shift `strength` into the wrong slot).
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "SeedThenCombo",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [7, "fixed", 0.5],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"] == {"variation_seed": 7, "mode": "fixed", "strength": 0.5}


class TestNonExactSeedLegacyCompanion:
    """The frontend adds an implicit ``control_after_generate`` companion only
    for an INT named exactly ``seed``/``noise_seed`` (``useIntWidget``), and the
    cql engine reserves a slot on the same rule. After an unflagged
    ``image_seed``/``texture_seed`` (or a dotted ``model.seed`` sub-input) there
    is no companion, so a following ``"fixed"`` is normally the next widget's
    real value. Older CLIs did write a stray marker after such seeds, so the
    converter still drops one, but only when the next widget could not hold it.
    """

    @staticmethod
    def _convert(schema_inputs: dict, widgets_values: list) -> dict:
        object_info = {
            "N": {
                "input": {"required": schema_inputs},
                "input_order": {"required": list(schema_inputs)},
                "output_node": True,
                "display_name": "N",
            }
        }
        workflow = {
            "nodes": [{"id": 1, "type": "N", "inputs": [], "outputs": [], "widgets_values": widgets_values, "mode": 0}],
            "links": [],
        }
        return convert_ui_to_api(workflow, object_info)["1"]["inputs"]

    def test_string_widget_value_fixed_after_image_seed_is_preserved(self):
        inputs = self._convert(
            {
                "image_seed": ["INT", {"default": 0}],
                "style": ["STRING", {}],
                "steps": ["INT", {"default": 20}],
            },
            [5, "fixed", 30],
        )
        assert inputs == {"image_seed": 5, "style": "fixed", "steps": 30}

    def test_legacy_stray_fixed_after_texture_seed_before_int_is_consumed(self):
        inputs = self._convert(
            {
                "texture_seed": ["INT", {"default": 0}],
                "steps": ["INT", {"default": 20}],
            },
            [5, "fixed", 30],
        )
        assert inputs == {"texture_seed": 5, "steps": 30}

    def test_legacy_stray_fixed_after_texture_seed_before_float_is_consumed(self):
        inputs = self._convert(
            {
                "texture_seed": ["INT", {"default": 0}],
                "strength": ["FLOAT", {"default": 1.0}],
            },
            [5, "randomize", 0.5],
        )
        assert inputs == {"texture_seed": 5, "strength": 0.5}

    def test_exact_seed_still_strips_before_string(self):
        # The frontend really adds the companion after ``seed``, so the marker
        # is dropped even though the next widget is a STRING.
        inputs = self._convert(
            {"seed": ["INT", {"default": 0}], "style": ["STRING", {}]},
            [5, "fixed", "watercolor"],
        )
        assert inputs == {"seed": 5, "style": "watercolor"}

    def test_exact_noise_seed_still_strips_before_string(self):
        inputs = self._convert(
            {"noise_seed": ["INT", {"default": 0}], "style": ["STRING", {}]},
            [5, "increment", "watercolor"],
        )
        assert inputs == {"noise_seed": 5, "style": "watercolor"}

    def test_dotted_sub_seed_does_not_eat_following_top_level_string(self):
        # ``model.seed`` is the last sub-input; the widget after it is the
        # top-level STRING, whose saved value happens to be "fixed".
        inputs = self._convert(
            {
                "model": [
                    "COMFY_DYNAMICCOMBO_V3",
                    {"options": [{"key": "fast", "inputs": {"required": {"seed": ["INT", {"default": 0}]}}}]},
                ],
                "style": ["STRING", {}],
                "steps": ["INT", {"default": 20}],
            },
            ["fast", 7, "fixed", 30],
        )
        assert inputs == {"model": "fast", "model.seed": 7, "style": "fixed", "steps": 30}


class TestNodeNameForSAndRAlias:
    """When a node carries ``properties["Node name for S&R"]`` pointing at a
    different class name than its ``type`` field (legacy rename / group-node
    artifact), the schema lookup honors the alias in widget mapping. Before
    this fix, ``_meta.title``, default values, combo normalization, and the
    dead-branch exclusion all consulted ``object_info[node_type]`` directly
    and missed the schema entirely — silently dropping defaults, leaving
    combo values un-normalized, and (in some cases) excluding the node as a
    schemaless dead branch.
    """

    OI = {
        "RealClass": {
            "input": {
                "required": {
                    "sampler": [["euler", "ddim"]],
                    "missing_widget": ["INT", {"default": 99}],
                }
            },
            "input_order": {"required": ["sampler", "missing_widget"]},
            "output_node": True,
            "display_name": "Real Sampler",
        },
        "Sink": {
            "input": {"required": {"x": ["ANY"]}},
            "input_order": {"required": ["x"]},
            "output_node": True,
            "display_name": "Sink",
        },
    }

    def _aliased_workflow(self, *, widgets_values):
        return {
            "nodes": [
                {
                    "id": 1,
                    # `type` is the legacy/aliased name not in object_info.
                    "type": "OldName",
                    "properties": {"Node name for S&R": "RealClass"},
                    "inputs": [],
                    "outputs": [{"links": [10]}],
                    "widgets_values": widgets_values,
                    "mode": 0,
                },
                {
                    "id": 2,
                    "type": "Sink",
                    "inputs": [{"name": "x", "link": 10}],
                    "outputs": [],
                    "mode": 0,
                },
            ],
            "links": [[10, 1, 0, 2, 0, "ANY"]],
        }

    def test_meta_title_uses_aliased_schema(self):
        result = convert_ui_to_api(self._aliased_workflow(widgets_values=["euler"]), self.OI)
        assert result["1"]["_meta"]["title"] == "Real Sampler"

    def test_combo_normalization_uses_aliased_schema(self):
        # Wrong-case combo value must still be normalized via the aliased schema.
        result = convert_ui_to_api(self._aliased_workflow(widgets_values=["EULER"]), self.OI)
        assert result["1"]["inputs"]["sampler"] == "euler"

    def test_defaults_filled_from_aliased_schema(self):
        # Only the first widget is provided; the second should come from defaults.
        result = convert_ui_to_api(self._aliased_workflow(widgets_values=["euler"]), self.OI)
        assert result["1"]["inputs"]["missing_widget"] == 99

    def test_aliased_node_with_no_connections_still_emits(self):
        # Even with no wired connections, the node should be emitted (we no
        # longer apply a dead-branch heuristic). The aliased schema's
        # display_name and defaults still apply correctly.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "OldName",
                    "properties": {"Node name for S&R": "RealClass"},
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["euler"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert "1" in result
        assert result["1"]["_meta"]["title"] == "Real Sampler"
        assert result["1"]["inputs"]["sampler"] == "euler"
        # missing_widget filled from the aliased schema's default.
        assert result["1"]["inputs"]["missing_widget"] == 99


class TestForceInputHandling:
    """``forceInput: True`` (and the deprecated ``defaultInput`` on an
    optional input) demotes a widget-type input to a connection-only slot. The frontend
    doesn't render a widget for it and the saved workflow file has no
    corresponding entry in ``widgets_values``. Treating it as a widget
    here would consume a slot that doesn't exist and shift every later
    widget's value into the wrong input.
    """

    def test_forceinput_widget_does_not_consume_value_slot(self):
        object_info = {
            "Source": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output_node": False,
                "output": ["INT"],
                "display_name": "Source",
            },
            "Mixed": {
                "input": {
                    "required": {
                        "input_only": ["INT", {"forceInput": True}],
                        "widget_a": ["INT", {"default": 0}],
                        "widget_b": ["STRING", {}],
                    }
                },
                "input_order": {"required": ["input_only", "widget_a", "widget_b"]},
                "output_node": True,
                "display_name": "Mixed",
            },
        }
        workflow = {
            "nodes": [
                _node(99, "Source", outputs=[{"links": [10]}]),
                {
                    "id": 1,
                    "type": "Mixed",
                    "inputs": [{"name": "input_only", "type": "INT", "link": 10}],
                    "outputs": [],
                    "widgets_values": [42, "hello"],
                    "mode": 0,
                },
            ],
            "links": [[10, 99, 0, 1, 0, "INT"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"]["widget_a"] == 42
        assert result["1"]["inputs"]["widget_b"] == "hello"
        assert result["1"]["inputs"]["input_only"] == ["99", 0]

    def test_required_defaultinput_stays_a_widget(self):
        # The frontend's ``_migrateDefaultInput`` ignores ``defaultInput`` on a
        # REQUIRED input: it stays a widget and owns a ``widgets_values`` slot.
        # Impact Pack's ImpactSchedulerAdapter is the live case on Cloud: its
        # saved ``["karras", "AYS SDXL"]`` used to convert as
        # ``scheduler: "simple"`` plus ``extra_scheduler: "karras"``.
        object_info = {
            "ImpactSchedulerAdapter": {
                "input": {
                    "required": {
                        "scheduler": [["simple", "karras", "normal"], {"defaultInput": True}],
                        "extra_scheduler": [["None", "AYS SDXL", "AYS SD1"]],
                    }
                },
                "input_order": {"required": ["scheduler", "extra_scheduler"]},
                "output_node": True,
                "output": [["simple", "karras", "normal", "AYS SDXL"]],
                "display_name": "Impact Scheduler Adapter",
            },
        }
        workflow = {
            "nodes": [_node(1, "ImpactSchedulerAdapter", widgets=["karras", "AYS SDXL"])],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"] == {"scheduler": "karras", "extra_scheduler": "AYS SDXL"}

    def test_optional_defaultinput_is_a_link_that_owns_no_slot(self):
        # On an OPTIONAL input the frontend migrates ``defaultInput`` to
        # ``forceInput`` (the "seed_override" pattern): a socket only.
        object_info = {
            "Source": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output_node": False,
                "output": ["INT"],
                "display_name": "Source",
            },
            "Mixed": {
                "input": {
                    "required": {"widget_a": ["INT", {"default": 0}]},
                    "optional": {
                        "seed_override": ["INT", {"defaultInput": True}],
                        "widget_b": ["STRING", {}],
                    },
                },
                "input_order": {"required": ["widget_a"], "optional": ["seed_override", "widget_b"]},
                "output_node": True,
                "display_name": "Mixed",
            },
        }
        workflow = {
            "nodes": [
                _node(99, "Source", outputs=[{"links": [10]}]),
                {
                    "id": 1,
                    "type": "Mixed",
                    "inputs": [{"name": "seed_override", "type": "INT", "link": 10}],
                    "outputs": [],
                    "widgets_values": [42, "hello"],
                    "mode": 0,
                },
            ],
            "links": [[10, 99, 0, 1, 0, "INT"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"] == {"widget_a": 42, "widget_b": "hello", "seed_override": ["99", 0]}


class TestFrontendParity:
    """Behaviors mirrored from ComfyUI_frontend/src/utils/executionUtil.ts."""

    def test_list_widget_value_is_wrapped_to_disambiguate_from_link(self, object_info):
        # Imagine a widget value that's a 2-element [str, int] list — without the
        # ``{"__value__": ...}`` wrapper, ComfyUI's is_link() would mis-classify
        # this as a connection reference.
        object_info = {
            **object_info,
            "NodeWithListWidget": {
                "input": {"required": {"points": [["list", "of", "options"]]}},
                "input_order": {"required": ["points"]},
                "output_node": True,
                "display_name": "List Widget Node",
            },
        }
        workflow = {
            "nodes": [
                _node(
                    1,
                    "NodeWithListWidget",
                    outputs=[],
                    widgets=[["foo", 3]],  # widget value is a list
                ),
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"]["points"] == {"__value__": ["foo", 3]}

    def test_orphan_link_inputs_are_stripped(self, object_info):
        # When a referenced upstream node ends up excluded, the cleanup pass
        # should drop the now-orphan link input — never leak a dangling
        # ["999", 0] reference into the prompt.
        object_info = {
            **object_info,
            "DummyExcluded": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output_node": False,  # no outputs + no outgoing → excluded
                "display_name": "Dummy",
            },
            "DummyConsumer": {
                "input": {"required": {"upstream": ["LATENT"]}},
                "input_order": {"required": ["upstream"]},
                "output_node": True,
                "display_name": "Dummy",
            },
        }
        workflow = {
            "nodes": [
                _node(999, "DummyExcluded", outputs=[{"links": [1]}]),
                _node(2, "DummyConsumer", inputs=[{"name": "upstream", "link": 1}], outputs=[]),
            ],
            "links": [[1, 999, 0, 2, 0, "LATENT"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        # DummyExcluded has no schema-declared inputs and no downstream
        # consumer of its (zero) outputs — _collect_excluded won't prune it
        # because it has connected outputs, so this asserts the cleanup
        # branch instead by removing it via a different path.
        # Actually validate the simpler invariant: no input references a
        # node ID that's not in the result.
        for node in result.values():
            for value in node["inputs"].values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                    assert value[0] in result

    def test_bypass_matches_any_type_wildcard(self, object_info):
        # When the bypassed node's input type is ``*``, the frontend's
        # isValidConnection treats it as compatible with any output. Our
        # tracer should pass through such a node even though the types
        # don't string-match.
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "VAEDecode",
                    inputs=[
                        {"name": "samples", "type": "*", "link": 1},  # wildcard input
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    outputs=[{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    mode=4,
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}]),
            ],
            "links": [
                [1, 1, 0, 99, 0, "LATENT"],
                [2, 99, 0, 2, 0, "IMAGE"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert result["2"]["inputs"]["images"] == ["1", 0]

    def test_bypass_drops_input_when_no_input_type_matches(self, object_info):
        # The frontend's bypassInputIndex returns -1 when no input of the
        # bypassed node connects to its output type, and the link resolves to
        # nothing. Forwarding the first linked input regardless of type handed
        # a LATENT to an IMAGE consumer (comfy-cli#1350, comfy-mcp#302).
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "VAEDecode",
                    # Input types don't match the IMAGE output type.
                    inputs=[
                        {"name": "samples", "type": "LATENT", "link": 1},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    outputs=[{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    mode=4,
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}]),
            ],
            "links": [[1, 1, 0, 99, 0, "LATENT"], [2, 99, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "99" not in result
        assert "images" not in result["2"]["inputs"]

    def test_bypass_type_mismatch_into_any_typed_input_is_dropped(self, object_info):
        # comfy-mcp#302 shape: the bypassed VAEDecode feeds an ``*``-typed
        # switch input. The switch must not receive the upstream LATENT.
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "VAEDecode",
                    inputs=[
                        {"name": "samples", "type": "LATENT", "link": 1},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    outputs=[{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    mode=4,
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "type": "*", "link": 2}]),
            ],
            "links": [[1, 1, 0, 99, 0, "LATENT"], [2, 99, 0, 2, 0, "*"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "images" not in result["2"]["inputs"]

    def test_muted_node_does_not_leave_dangling_reference(self, object_info):
        # Intentional divergence from SethRobinson, who leaves a stray
        # reference to the muted node ID (the executor would reject it).
        # Our orphan cleanup pass mirrors the frontend's final pass.
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "VAEDecode",
                    inputs=[
                        {"name": "samples", "type": "LATENT", "link": 1},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    outputs=[{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    mode=2,  # muted
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}]),
            ],
            "links": [[1, 1, 0, 99, 0, "LATENT"], [2, 99, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, object_info)
        assert "99" not in result
        # Critically, PreviewImage's input must NOT reference the muted node 99.
        assert "images" not in result["2"]["inputs"]

    def test_bypass_matches_comma_separated_types(self, object_info):
        # Comma-separated types ("IMAGE,MASK") should match either alternative.
        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(
                    99,
                    "VAEDecode",
                    inputs=[
                        {"name": "samples", "type": "IMAGE,LATENT", "link": 1},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    outputs=[{"name": "IMAGE", "type": "IMAGE", "links": [2]}],
                    mode=4,
                ),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 2}]),
            ],
            "links": [
                [1, 1, 0, 99, 0, "LATENT"],
                [2, 99, 0, 2, 0, "IMAGE"],
            ],
        }
        result = convert_ui_to_api(workflow, object_info)
        # LATENT output should connect to the LATENT alternative of the comma type
        assert result["2"]["inputs"]["images"] == ["1", 0]

    def test_group_node_workflow_emits_warning(self, object_info, caplog):
        # We don't expand legacy group nodes; we should warn loudly so users
        # know the conversion may be incomplete.
        import logging

        workflow = {
            "nodes": [
                _node(1, "EmptyLatentImage", outputs=[{"links": [1]}], widgets=[512, 512, 1]),
                _node(2, "PreviewImage", inputs=[{"name": "images", "link": 1}]),
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
            "extra": {"groupNodes": {"MyGroup": {"nodes": []}}},
        }
        with caplog.at_level(logging.WARNING, logger="comfy_cli.workflow_to_api"):
            convert_ui_to_api(workflow, object_info)
        assert any("group node" in record.message.lower() for record in caplog.records)


class TestTracerChainDepth:
    """The three tracers (``trace_reroute``, ``trace_get_set``, ``trace_bypassed``)
    used to be tail-recursive. Python's default recursion limit (1000) meant
    chains longer than ~997 hit ``RecursionError`` which the per-node
    try/except then swallowed — silently dropping the downstream consumer
    from the prompt. The iterative rewrite makes them depth-unbounded.

    These tests pick chain lengths well past the old crash threshold so any
    future regression to the recursive form fails loudly.
    """

    def _consumer_id(self):
        return "999999"

    def test_long_reroute_chain(self):
        N = 2000
        nodes = [
            _node(0, "EmptyLatentImage", outputs=[{"links": [0]}], widgets=[256, 256, 1]),
        ]
        links = []
        for i in range(1, N + 1):
            nodes.append(
                _node(
                    i,
                    "Reroute",
                    inputs=[{"name": "", "type": "*", "link": i - 1}],
                    outputs=[{"name": "", "type": "*", "links": [i]}],
                )
            )
            links.append([i - 1, i - 1, 0, i, 0, "*"])
        nodes.append(_node(int(self._consumer_id()), "PreviewImage", inputs=[{"name": "images", "link": N}]))
        links.append([N, N, 0, int(self._consumer_id()), 0, "*"])
        result = convert_ui_to_api({"nodes": nodes, "links": links}, {})
        # Consumer must be present and wired through to node 0.
        assert result[self._consumer_id()]["inputs"]["images"] == ["0", 0]

    def test_long_bypass_chain(self):
        N = 2000
        nodes = [
            _node(0, "EmptyLatentImage", outputs=[{"links": [0]}], widgets=[256, 256, 1]),
        ]
        links = []
        prev = 0
        for i in range(N):
            nid = 1000 + i
            nodes.append(
                {
                    "id": nid,
                    "type": "VAEDecode",
                    "inputs": [
                        {"name": "samples", "type": "LATENT", "link": prev},
                        {"name": "vae", "type": "VAE", "link": None},
                    ],
                    "outputs": [{"name": "IMAGE", "type": "LATENT", "links": [10000 + i]}],
                    "mode": 4,  # bypassed
                }
            )
            links.append([prev, prev if i == 0 else 1000 + i - 1, 0, nid, 0, "LATENT"])
            prev = 10000 + i
        nodes.append(_node(int(self._consumer_id()), "PreviewImage", inputs=[{"name": "images", "link": prev}]))
        links.append([prev, 1000 + N - 1, 0, int(self._consumer_id()), 0, "LATENT"])
        result = convert_ui_to_api({"nodes": nodes, "links": links}, {})
        assert result[self._consumer_id()]["inputs"]["images"] == ["0", 0]

    def test_long_getset_chain(self):
        N = 2000
        nodes = [
            _node(0, "EmptyLatentImage", outputs=[{"links": [0]}], widgets=[256, 256, 1]),
        ]
        links = []
        prev = 0
        for i in range(N):
            sid = 1000 + i
            gid = 2000 + i
            nodes.append(
                {
                    "id": sid,
                    "type": "SetNode",
                    "inputs": [{"name": "value", "link": prev}],
                    "widgets_values": [f"v{i}"],
                    "mode": 0,
                }
            )
            nodes.append(
                {
                    "id": gid,
                    "type": "GetNode",
                    "outputs": [{"links": [10000 + i]}],
                    "widgets_values": [f"v{i}"],
                    "mode": 0,
                }
            )
            links.append([prev, prev if i == 0 else 2000 + i - 1, 0, sid, 0, "LATENT"])
            prev = 10000 + i
        nodes.append(_node(int(self._consumer_id()), "PreviewImage", inputs=[{"name": "images", "link": prev}]))
        links.append([prev, 2000 + N - 1, 0, int(self._consumer_id()), 0, "LATENT"])
        result = convert_ui_to_api({"nodes": nodes, "links": links}, {})
        assert result[self._consumer_id()]["inputs"]["images"] == ["0", 0]


class TestMutedBypassedSubgraph:
    """Per frontend semantics (executionUtil.ts), if the subgraph *instance*
    node is itself muted or bypassed, its inner nodes do NOT enter the prompt.
    Without this we'd unconditionally expand and silently keep running the
    workflow the user explicitly told to skip.
    """

    SG_UUID = "11111111-2222-3333-4444-555555555555"

    def _workflow(self, mode, with_external_wires=False):
        sg_def = {
            "id": self.SG_UUID,
            "name": "Inner",
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "outputs": [{"links": [10]}],
                    "widgets_values": [512, 512, 1],
                    "mode": 0,
                },
                {
                    "id": 2,
                    "type": "PreviewImage",
                    "inputs": [{"name": "images", "link": 10}],
                    "outputs": [],
                    "mode": 0,
                },
            ],
            "links": [
                {
                    "id": 10,
                    "origin_id": 1,
                    "origin_slot": 0,
                    "target_id": 2,
                    "target_slot": 0,
                    "type": "IMAGE",
                }
            ],
            "inputs": [{"name": "in_img"}] if with_external_wires else [],
            "outputs": [{"name": "out_img"}] if with_external_wires else [],
        }
        nodes = [
            {
                "id": 100,
                "type": self.SG_UUID,
                "inputs": [{"name": "in_img", "type": "IMAGE", "link": 200}] if with_external_wires else [],
                "outputs": [{"name": "out_img", "type": "IMAGE", "links": [201]}] if with_external_wires else [],
                "mode": mode,
            }
        ]
        links = []
        if with_external_wires:
            nodes.insert(
                0,
                _node(7, "EmptyLatentImage", outputs=[{"links": [200]}], widgets=[512, 512, 1]),
            )
            nodes.append(
                _node(8, "PreviewImage", inputs=[{"name": "images", "type": "IMAGE", "link": 201}], outputs=[]),
            )
            links = [[200, 7, 0, 100, 0, "LATENT"], [201, 100, 0, 8, 0, "IMAGE"]]
        return {"nodes": nodes, "links": links, "definitions": {"subgraphs": [sg_def]}}

    def test_muted_subgraph_drops_inner_nodes(self, object_info):
        result = convert_ui_to_api(self._workflow(mode=2), object_info)
        assert result == {}

    def test_bypassed_subgraph_drops_inner_nodes(self, object_info):
        result = convert_ui_to_api(self._workflow(mode=4), object_info)
        assert result == {}

    def test_normal_subgraph_still_expands(self, object_info):
        result = convert_ui_to_api(self._workflow(mode=0), object_info)
        # Both inner nodes with the subgraph-prefixed IDs.
        assert "100:1" in result
        assert "100:2" in result

    def test_bypassed_subgraph_passes_external_input_through(self, object_info):
        # When the bypassed subgraph has external wires, downstream consumers
        # should be routed to the subgraph's upstream source (same as bypass
        # behavior on a regular node).
        result = convert_ui_to_api(self._workflow(mode=4, with_external_wires=True), object_info)
        assert "100" not in result  # subgraph instance gone
        assert result["8"]["inputs"]["images"] == ["7", 0]


class TestDynamicComboAfterControlMarker:
    """Regression: the unified widget walk (_schema_widget_pairs) must consume
    the control_after_generate marker inline so a V3 dynamic combo whose schema
    sits after a seed still reads its selector from the right slot. Before the
    unified pass the selector was read from the wrong slot (the control marker),
    the option was never identified, and every sub-input value was dropped.

    Affects 38 stock API nodes that pair a seed with a dynamic combo:
    Bria*, ByteDance*, Grok*, Kling*, Meshy*, Recraft*, Reve*, Vidu*, Wan2*,
    HappyHorse*, Tencent*, Quiver*.
    """

    def test_dynamic_combo_selector_reads_from_filtered_slot(self, caplog):
        object_info = {
            "VulnerableNode": {
                "input": {
                    "required": {
                        "seed": ["INT", {"default": 0, "control_after_generate": True}],
                        "shape": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": "circle", "inputs": {"required": {"radius": ["FLOAT"]}}},
                                    {"key": "square", "inputs": {"required": {"side": ["FLOAT"]}}},
                                ]
                            },
                        ],
                    }
                },
                "input_order": {"required": ["seed", "shape"]},
                "output_node": True,
                "display_name": "VN",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "VulnerableNode",
                    "inputs": [],
                    "outputs": [],
                    # seed, control_marker, shape selector, then sub-input
                    "widgets_values": [42, "randomize", "square", 10.0],
                    "widgets_values_named": {"seed": 42, "shape": "circle", "shape.side": 10.0},
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        assert inputs["seed"] == 42
        assert inputs["shape"] == "square"
        # Without the fix the sub-input was silently dropped.
        assert inputs["shape.side"] == 10.0
        [message] = [r.getMessage() for r in caplog.records if "widgets_values_named" in r.getMessage()]
        assert "widget 'shape'" in message
        assert "uses the positional value" in message
        assert "circle" not in message and "square" not in message

    def test_dynamic_combo_sub_seed_strips_implicit_control_marker(self):
        # An INT ``seed``/``noise_seed`` *sub-input* of a
        # dynamic combo relies on the frontend's implicit companion, but its
        # dotted name (``model.seed``) never matched the leaf-name check, so the
        # trailing control marker was kept as a real value and shifted every
        # later sub-input by one slot.
        object_info = {
            "SeedInCombo": {
                "input": {
                    "required": {
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {
                                        "key": "fast",
                                        "inputs": {
                                            "required": {
                                                # implicit companion: no control_after_generate flag
                                                "seed": ["INT", {"default": 0}],
                                                "steps": ["INT", {"default": 20}],
                                            }
                                        },
                                    }
                                ]
                            },
                        ]
                    }
                },
                "input_order": {"required": ["model"]},
                "output_node": True,
                "display_name": "SIC",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "SeedInCombo",
                    "inputs": [],
                    "outputs": [],
                    # selector, seed, control_marker, steps
                    "widgets_values": ["fast", 7, "randomize", 30],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        assert inputs["model"] == "fast"
        assert inputs["model.seed"] == 7
        # Without the fix "randomize" landed here and steps was dropped.
        assert inputs["model.steps"] == 30

    def test_unresolved_selector_warns(self, caplog):
        import logging

        # A selector value that matches no option key leaves the
        # option's sub-input slots unconsumed, silently shifting later widgets.
        # We can't recover the alignment, but the mismatch must not be silent.
        object_info = {
            "StaleCombo": {
                "input": {
                    "required": {
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"key": "known", "inputs": {"required": {"x": ["FLOAT"]}}}]},
                        ]
                    }
                },
                "input_order": {"required": ["model"]},
                "output_node": True,
                "display_name": "SC",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "StaleCombo",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["renamed_server_side", 1.5],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        with caplog.at_level(logging.WARNING):
            result = convert_ui_to_api(workflow, object_info)
        assert result["1"]["inputs"]["model"] == "renamed_server_side"
        matching = [rec for rec in caplog.records if "matched no option" in rec.message]
        assert matching
        # At ERROR, so the CLI's default LOG_LEVEL does not drop it; see
        # ``test_graph_corruption_survives_the_cli_default_log_level``.
        assert [rec.levelno for rec in matching] == [logging.ERROR]

    def test_deeply_nested_dynamic_combos_do_not_recurse_forever(self, caplog):
        # An unbounded chain of nested COMFY_*COMBO* sub-inputs
        # must degrade to a warning, not an uncaught RecursionError that aborts
        # the whole conversion. Build a self-referential option chain deeper
        # than _MAX_DYNAMIC_COMBO_DEPTH.
        import logging

        from comfy_cli.workflow_to_api import _MAX_DYNAMIC_COMBO_DEPTH

        depth = _MAX_DYNAMIC_COMBO_DEPTH + 5
        # Innermost combo has a plain leaf; each outer level nests the next.
        spec = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "go", "inputs": {"required": {"leaf": ["INT"]}}}]}]
        for _ in range(depth):
            spec = [
                "COMFY_DYNAMICCOMBO_V3",
                {"options": [{"key": "go", "inputs": {"required": {"next": spec}}}]},
            ]
        object_info = {
            "DeepCombo": {
                "input": {"required": {"root": spec}},
                "input_order": {"required": ["root"]},
                "output_node": True,
                "display_name": "DC",
            }
        }
        # Every level selects "go"; only the outermost needs a value to start.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "DeepCombo",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["go"] * (depth + 2),
                    "mode": 0,
                }
            ],
            "links": [],
        }
        with caplog.at_level(logging.WARNING):
            result = convert_ui_to_api(workflow, object_info)  # must not raise
        assert "1" in result
        matching = [rec for rec in caplog.records if "exceeded depth" in rec.message]
        assert matching
        assert [rec.levelno for rec in matching] == [logging.ERROR]

    def test_graph_corruption_survives_the_cli_default_log_level(self, monkeypatch):
        """The two mismatch reports must reach a handler under the real CLI config.

        ``caplog.at_level`` forces a floor, so the two tests above prove only
        that the record is *created*. ``comfy_cli.logging.setup_logging`` — run
        by ``cmdline`` at import on every real invocation — defaults LOG_LEVEL to
        ERROR, so a WARNING record is dropped before any handler sees it and the
        caller converts a misaligned graph with nothing printed. This asserts the
        level the CLI actually runs at, not one the test chose.
        """
        import logging

        from comfy_cli.logging import setup_logging

        monkeypatch.delenv("LOG_LEVEL", raising=False)
        root = logging.getLogger()
        monkeypatch.setattr(root, "handlers", [])
        setup_logging()
        assert root.level == logging.ERROR, "guard: this test is about the ERROR default"

        seen: list[logging.LogRecord] = []

        class Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                seen.append(record)

        handler = Collect(level=root.level)
        root.addHandler(handler)
        try:
            object_info = {
                "StaleCombo": {
                    "input": {
                        "required": {
                            "model": [
                                "COMFY_DYNAMICCOMBO_V3",
                                {"options": [{"key": "known", "inputs": {"required": {"x": ["FLOAT"]}}}]},
                            ]
                        }
                    },
                    "input_order": {"required": ["model"]},
                    "output_node": True,
                    "display_name": "SC",
                }
            }
            workflow = {
                "nodes": [
                    {
                        "id": 1,
                        "type": "StaleCombo",
                        "inputs": [],
                        "outputs": [],
                        "widgets_values": ["renamed_server_side", 1.5],
                        "mode": 0,
                    }
                ],
                "links": [],
            }
            convert_ui_to_api(workflow, object_info)
        finally:
            root.removeHandler(handler)

        assert [rec.getMessage() for rec in seen if "matched no option" in rec.getMessage()], (
            "the selector-skew report was dropped at the CLI's default log level"
        )


class TestSeedControlMarkerOffByOne:
    """Regression for the partner-node seed + ``control_after_generate``
    off-by-one that made ``validate`` (which lowers the graph via
    ``convert_ui_to_api``) read a downstream widget as the stray control
    token — most visibly a Gemini / Nano Banana node whose
    ``response_modalities`` was read as ``"fixed"``.

    Two independent gaps produced the same symptom:

    1. A seed-like INT input whose name isn't literally ``seed``/``noise_seed``
       and whose schema omits the ``control_after_generate`` flag (Rodin3D's
       ``Seed``, Tripo's ``image_seed``/``model_seed``/``texture_seed``,
       ``rand_seed``, ``noise_seed_sde``, ``variation_seed``, ...). The old
       exact-name implicit heuristic missed these, so the ``"fixed"`` marker
       survived and shifted every later widget by one.

    2. A dynamic combo (``COMFY_DYNAMICCOMBO_V3``) positioned *before* the seed
       (GeminiNanoBanana2V2 / "Nano Banana 2") whose option carries a
       connection-only (non-widget) sub-input. The span walk over-counted the
       combo, reached the seed at the wrong index, and left the marker in
       place — landing ``"fixed"`` on the ``response_modalities`` widget that
       immediately follows the seed.
    """

    def test_non_canonical_seed_name_strips_control_marker(self):
        # Seed-like INT named ``image_seed`` (Tripo style), unflagged, followed
        # by a control marker and then a downstream COMBO. Before the fix the
        # marker survived and ``response_modalities`` read "fixed".
        object_info = {
            "PartnerImageNode": {
                "input": {
                    "required": {
                        "prompt": ["STRING", {"multiline": True}],
                        "image_seed": ["INT", {"default": 42}],  # no control_after_generate flag
                        "response_modalities": [["IMAGE", "IMAGE+TEXT"], {}],
                    }
                },
                "input_order": {"required": ["prompt", "image_seed", "response_modalities"]},
                "output_node": True,
                "display_name": "Partner Image",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "PartnerImageNode",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["a cat", 12345, "fixed", "IMAGE"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        assert inputs["image_seed"] == 12345
        assert inputs["response_modalities"] == "IMAGE"  # not "fixed"
        assert "fixed" not in inputs.values()

    def test_nano_banana_pro_flagged_seed_still_strips(self):
        # GeminiImage2Node / "Nano Banana Pro" shape: plain COMBO model, seed
        # carries control_after_generate. This already worked; pin it.
        object_info = {
            "GeminiImage2Node": {
                "input": {
                    "required": {
                        "prompt": ["STRING", {"multiline": True}],
                        "model": [["gemini-2.5-flash-image"], {}],
                        "seed": ["INT", {"default": 42, "control_after_generate": True}],
                        "aspect_ratio": [["auto", "1:1"], {}],
                        "resolution": [["1K", "2K"], {}],
                        "response_modalities": [["IMAGE", "IMAGE+TEXT"], {}],
                    }
                },
                "input_order": {
                    "required": ["prompt", "model", "seed", "aspect_ratio", "resolution", "response_modalities"]
                },
                "output_node": True,
                "display_name": "Nano Banana Pro (Google Gemini Image)",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "GeminiImage2Node",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["a cat", "gemini-2.5-flash-image", 999, "fixed", "auto", "1K", "IMAGE"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        assert inputs["seed"] == 999
        assert inputs["response_modalities"] == "IMAGE"
        assert "fixed" not in inputs.values()

    def test_dynamic_combo_before_seed_with_nonwidget_subinput(self):
        # GeminiNanoBanana2V2 / "Nano Banana 2" shape: dynamic ``model`` combo
        # precedes the seed and its option has a connection-only sub-input
        # (``images`` -> IMAGE) that carries no widget value. ``response_modalities``
        # sits right after the seed, so before the fix the stray control marker
        # landed on it. The non-widget sub-input must not consume a value slot.
        object_info = {
            "GeminiNanoBanana2V2": {
                "input": {
                    "required": {
                        "prompt": ["STRING", {"multiline": True}],
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {
                                        "key": "nb2",
                                        "inputs": {
                                            "required": {
                                                "aspect_ratio": [["auto", "16:9"], {}],
                                                "resolution": [["1K", "2K"], {}],
                                                "thinking_level": [["MINIMAL", "HIGH"], {}],
                                                "images": ["IMAGE", {}],  # connection-only, no widget value
                                            }
                                        },
                                    }
                                ]
                            },
                        ],
                        "seed": ["INT", {"default": 42, "control_after_generate": True}],
                        "response_modalities": [["IMAGE", "IMAGE+TEXT"], {}],
                    }
                },
                "input_order": {"required": ["prompt", "model", "seed", "response_modalities"]},
                "output_node": True,
                "display_name": "Nano Banana 2",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "GeminiNanoBanana2V2",
                    "inputs": [],
                    "outputs": [],
                    # prompt, model_key, aspect_ratio, resolution, thinking_level,
                    # seed, control_marker, response_modalities
                    "widgets_values": ["a cat", "nb2", "auto", "1K", "HIGH", 999, "fixed", "IMAGE"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        assert inputs["seed"] == 999
        assert inputs["response_modalities"] == "IMAGE"  # not "fixed"
        assert inputs["model"] == "nb2"
        assert inputs["model.aspect_ratio"] == "auto"
        assert inputs["model.resolution"] == "1K"
        assert inputs["model.thinking_level"] == "HIGH"
        assert "fixed" not in inputs.values()

    def test_non_seed_int_before_control_keyword_not_stripped(self):
        # Safety net: a non-seed INT (``steps``) followed by a COMBO whose value
        # is literally "fixed" must NOT be treated as a control companion.
        object_info = {
            "PlainNode": {
                "input": {
                    "required": {
                        "steps": ["INT", {"default": 20}],
                        "mode": [["fixed", "auto"], {}],
                    }
                },
                "input_order": {"required": ["steps", "mode"]},
                "output_node": True,
                "display_name": "Plain",
            }
        }
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "PlainNode",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [20, "fixed"],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, object_info)
        inputs = result["1"]["inputs"]
        assert inputs["steps"] == 20
        assert inputs["mode"] == "fixed"  # preserved, not eaten as a control marker


class TestDynamicPrompts:
    """Port of frontend's processDynamicPrompt behavior (formatUtil.ts).

    Tests pin ``random.choice`` deterministically; the runtime behavior is
    genuinely random, matching the frontend's ``Math.random()`` semantics.
    """

    # -- Pure algorithm --------------------------------------------------

    def test_no_braces_passes_through(self):
        assert process_dynamic_prompt("abcdef") == "abcdef"
        assert process_dynamic_prompt("") == ""

    def test_strips_line_comments(self):
        # // to end of line
        assert process_dynamic_prompt("abc // a comment\nrest") == "abc \nrest"

    def test_strips_block_comments(self):
        # /* ... */ across or within lines
        assert process_dynamic_prompt("/*\nStart\n*/Hello /* mid */ world") == "Hello  world"

    def test_picks_one_option_per_group(self):
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            assert process_dynamic_prompt("{option1|option2}") == "option1"
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[-1]):
            assert process_dynamic_prompt("{option1|option2}") == "option2"

    def test_handles_empty_alternatives(self):
        # Trailing empty
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[-1]):
            assert process_dynamic_prompt("{a|}") == ""
        # Leading empty
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            assert process_dynamic_prompt("{|a}") == ""
        # All empty
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            assert process_dynamic_prompt("{||}") == ""

    def test_handles_nested_groups(self):
        # Always pick first → outer 'a'
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            assert process_dynamic_prompt("{a|{b|{c|d}}}") == "a"
        # Always pick last → innermost 'd'
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[-1]):
            assert process_dynamic_prompt("{a|{b|{c|d}}}") == "d"

    def test_escapes_preserve_literal_characters(self):
        # Escaped braces remain literal
        assert process_dynamic_prompt("\\{a|b\\}") == "{a|b}"
        # Escaped pipe outside group
        assert process_dynamic_prompt("a\\|b") == "a|b"
        # Escapes inside group survive
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            assert process_dynamic_prompt("{\\{escaped\\}\\|escaped pipe}") == "{escaped}|escaped pipe"

    def test_unterminated_group_degrades_gracefully(self):
        # Frontend never throws on malformed input; we match that.
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            assert process_dynamic_prompt("{option1|option2|{nested1|nested2") == "option1"

    def test_multiple_groups_in_one_string(self):
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[1]):
            assert process_dynamic_prompt("1{a|b|c}2{d|e|f}3") == "1b2e3"

    # -- Integration via convert_ui_to_api -------------------------------

    OI = {
        "CLIPTextEncode": {
            "input": {
                "required": {
                    "text": ["STRING", {"multiline": True, "dynamicPrompts": True}],
                    "clip": ["CLIP"],
                }
            },
            "input_order": {"required": ["text", "clip"]},
            "output_node": False,
            "output": ["CONDITIONING"],
            "display_name": "CLIP Text Encode",
        },
        "PreviewImage": {
            "input": {"required": {"images": ["IMAGE"]}},
            "input_order": {"required": ["images"]},
            "output_node": True,
            "display_name": "Preview Image",
        },
        "PlainText": {
            "input": {"required": {"text": ["STRING", {}]}},
            "input_order": {"required": ["text"]},
            "output_node": True,
            "display_name": "Plain Text",
        },
    }

    def test_clip_text_encode_resolves_groups(self):
        with patch("comfy_cli.workflow_to_api.random.choice", side_effect=lambda opts: opts[0]):
            workflow = {
                "nodes": [
                    {
                        "id": 1,
                        "type": "CLIPTextEncode",
                        "inputs": [{"name": "clip", "link": None}],
                        "outputs": [{"links": [10]}],
                        "widgets_values": ["a {red|blue} hat"],
                        "mode": 0,
                    },
                    {
                        "id": 2,
                        "type": "PreviewImage",
                        "inputs": [{"name": "images", "link": 10}],
                        "outputs": [],
                        "mode": 0,
                    },
                ],
                "links": [[10, 1, 0, 2, 0, "IMAGE"]],
            }
            result = convert_ui_to_api(workflow, self.OI)
            assert result["1"]["inputs"]["text"] == "a red hat"

    def test_widget_without_dynamic_prompts_flag_left_alone(self):
        # PlainText.text does NOT declare dynamicPrompts → literal passthrough.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "PlainText",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["a {red|blue} hat"],
                    "mode": 0,
                },
            ],
            "links": [],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"]["text"] == "a {red|blue} hat"

    def test_non_string_value_passes_through_unchanged(self):
        # Numeric values on a dynamicPrompts input shouldn't be regex'd
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CLIPTextEncode",
                    "inputs": [{"name": "clip", "link": None}],
                    "outputs": [{"links": [10]}],
                    "widgets_values": [42],
                    "mode": 0,
                },
                {
                    "id": 2,
                    "type": "PreviewImage",
                    "inputs": [{"name": "images", "link": 10}],
                    "outputs": [],
                    "mode": 0,
                },
            ],
            "links": [[10, 1, 0, 2, 0, "IMAGE"]],
        }
        result = convert_ui_to_api(workflow, self.OI)
        assert result["1"]["inputs"]["text"] == 42

    def test_random_choice_is_deterministic_under_seed(self):
        # Sanity: seeding the global RNG fixes the choice — useful for the
        # rare downstream test/script that wants reproducible runs.
        random.seed(0)
        first = process_dynamic_prompt("{alpha|beta|gamma}")
        random.seed(0)
        second = process_dynamic_prompt("{alpha|beta|gamma}")
        assert first == second
        assert first in {"alpha", "beta", "gamma"}


class TestFixtureParity:
    """Regression test against a real workflow + the exact API output that
    ComfyUI's /workflow/convert endpoint produced for it.

    Regenerate the fixtures by running a live ComfyUI with Seth Robinson's
    /workflow/convert node and POSTing the UI JSON to the endpoint.
    """

    def test_sd15_workflow_matches_reference(self):
        ui = json.loads((FIXTURES / "sd15_ui_workflow.json").read_text())
        object_info = json.loads((FIXTURES / "sd15_object_info.json").read_text())
        expected = json.loads((FIXTURES / "sd15_expected_api.json").read_text())
        assert convert_ui_to_api(ui, object_info) == expected


class TestSubgraphExpansion:
    def test_simple_subgraph_expansion(self, object_info, caplog):
        sg_uuid = "11111111-2222-3333-4444-555555555555"
        # Outer workflow: an EmptyLatentImage feeds a subgraph instance whose
        # internal pipeline ends with a PreviewImage. After expansion the
        # PreviewImage should appear with a prefixed id ("100:50").
        workflow = {
            "nodes": [
                _node(7, "EmptyLatentImage", outputs=[{"links": [200]}], widgets=[512, 512, 1]),
                # The subgraph instance — its `type` is the UUID.
                {
                    "id": 100,
                    "type": sg_uuid,
                    "inputs": [{"name": "incoming", "link": 200}],
                    "outputs": [],
                    "mode": 0,
                },
            ],
            "links": [[200, 7, 0, 100, 0, "LATENT"]],
            "definitions": {
                "subgraphs": [
                    {
                        "id": sg_uuid,
                        "name": "MySubgraph",
                        "inputs": [{"name": "incoming", "linkIds": [301]}],
                        "outputs": [],
                        "nodes": [
                            {
                                **_node(51, "EmptyLatentImage", widgets=[512, 512, 1]),
                                "widgets_values_named": {"width": 768, "height": 512, "batch_size": 1},
                            },
                            {
                                "id": 50,
                                "type": "PreviewImage",
                                "inputs": [{"name": "images", "link": 301}],
                                "outputs": [],
                                "mode": 0,
                            },
                        ],
                        "links": [
                            {
                                "id": 301,
                                "origin_id": -10,  # subgraph input proxy
                                "origin_slot": 0,
                                "target_id": 50,
                                "target_slot": 0,
                                "type": "LATENT",
                            },
                        ],
                    }
                ]
            },
        }
        result = convert_ui_to_api(workflow, object_info)
        # The subgraph instance itself is gone; internal node appears with prefix.
        assert "100" not in result
        assert "100:50" in result
        # Link from the external EmptyLatentImage was retargeted at the internal node.
        assert result["100:50"]["inputs"]["images"] == ["7", 0]
        assert result["100:51"]["inputs"]["width"] == 768
        [message] = [r.getMessage() for r in caplog.records if "widgets_values_named" in r.getMessage()]
        assert "Node 100:51 (EmptyLatentImage) widget 'width'" in message


class TestAbsentOptionalWidgetsAreNotSynthesized:
    """An optional widget the SAVED NODE never carried is omitted, not defaulted.

    ``graphToPrompt()`` serializes the widgets a node actually has, so a widget
    the node did not carry is absent from its prompt. The evidence that it did
    not carry one is the node's own ``inputs[]`` marker list, not the length of
    ``widgets_values``: a truncated save whose later widgets ran past the end
    still HAS those widgets, and the frontend sends their defaults.

    Ground truth is the ``03_video_wan2_2_14B_i2v_subgraphed`` oracle fixture in
    ``comfy-cloud-mcp-server``. Its ``CreateVideo`` saves
    ``widgets_values: [16]`` AND ``inputs: [images, audio, fps{widget}]`` — one
    widget-flagged entry naming ``fps`` — and the golden holds exactly
    ``{"fps": 16, "images": [...]}`` while today's object_info also declares
    optional ``bit_depth`` / ``color_space`` / ``codec``.
    """

    @staticmethod
    def _convert(widget_values, required, optional, marker_names=None, all_markers_linked=False):
        object_info = {
            "N": {
                "input": {"required": required, "optional": optional},
                "input_order": {"required": list(required), "optional": list(optional)},
            }
        }
        node = {"id": 1, "type": "N", "widgets_values": widget_values}
        if marker_names is not None:
            # An UNLINKED marker is what proves the save lists every widget and
            # not just the converted ones; `all_markers_linked` builds the
            # ambiguous converted-only shape instead.
            node["inputs"] = [
                {"name": n, "widget": {"name": n}, "link": 7 if all_markers_linked else None} for n in marker_names
            ]
        return convert_ui_to_api({"nodes": [node], "links": []}, object_info)["1"]["inputs"]

    def test_a_converted_only_marker_list_is_not_an_inventory(self):
        # Every marker is linked, so this could be an older frontend that wrote
        # an entry only for a widget converted to a socket. An ordinary
        # unmarked widget may therefore exist, and its default must stand.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"codec": [["auto", "h264"], {"default": "auto"}]},
            marker_names=["fps"],
            all_markers_linked=True,
        )
        assert inputs["codec"] == "auto"

    def test_an_optional_widget_the_markers_do_not_name_is_omitted(self):
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"codec": [["auto", "h264"], {"default": "auto"}]},
            marker_names=["fps"],
        )
        assert inputs == {"fps": 16}

    def test_a_truncated_save_still_defaults_a_widget_the_node_had(self):
        # The markers name `codec`, so the node HAS that widget and its value
        # merely ran past the end of a truncated widgets_values. The frontend
        # sends the default here, so dropping it would diverge.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"codec": [["auto", "h264"], {"default": "auto"}]},
            marker_names=["fps", "codec"],
        )
        assert inputs == {"fps": 16, "codec": "auto"}

    def test_a_node_recording_no_markers_keeps_the_default(self):
        # No evidence either way: an older frontend wrote an `inputs[]` entry
        # only for a widget converted to a socket, so an empty marker set
        # proves nothing. Behaviour is unchanged from before.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"codec": [["auto", "h264"], {"default": "auto"}]},
        )
        assert inputs == {"fps": 16, "codec": "auto"}

    def test_an_absent_required_widget_still_takes_its_default(self):
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}], "quality": ["INT", {"default": 85}]},
            {},
            marker_names=["fps"],
        )
        assert inputs == {"fps": 16, "quality": 85}

    def test_an_optional_socketless_widget_is_never_dropped(self):
        # The frontend submits a socketless widget from LIVE widget state even
        # when it was never serialized, so its absence from the markers is not
        # evidence that the node lacks it.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"swatch": ["COLOR", {"default": "#000000", "socketless": True}]},
            marker_names=["fps"],
        )
        assert inputs == {"fps": 16, "swatch": "#000000"}

    def test_a_serialized_optional_widget_keeps_its_saved_value(self):
        inputs = self._convert(
            [16, "h264"],
            {"fps": ["INT", {"default": 30}]},
            {"codec": [["auto", "h264"], {"default": "auto"}]},
            marker_names=["fps", "codec"],
        )
        assert inputs == {"fps": 16, "codec": "h264"}

    def test_an_unlinked_optional_force_input_with_a_default_is_omitted(self):
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"seed": ["INT", {"forceInput": True, "default": 5}]},
            marker_names=["fps"],
        )
        assert inputs == {"fps": 16}

    def test_an_unlinked_optional_socket_with_a_null_default_is_omitted(self):
        # The frontend prompts only widgets and links, so a plain socket's
        # `default: null` is never an input.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"vae": ["VAE", {"default": None}]},
            marker_names=["fps"],
        )
        assert inputs == {"fps": 16}

    def test_a_legacy_converted_but_unconnected_marker_is_not_an_inventory(self):
        # Legacy ``convertToInput`` added the socket WITHOUT connecting it, so an
        # unlinked marker is not by itself proof of the linked-inputs model: this
        # node's only marker is a converted-and-unconnected ``cfg``, and ``steps``
        # is an ordinary unmarked widget that the save positionally filled.
        # Markers that omit a widget the save FILLED cannot be an inventory, so
        # the optional ``denoise`` default must stand.
        inputs = self._convert(
            [None, 20],  # legacy hideWidget leaves the converted slot present but empty
            {"cfg": ["FLOAT", {"default": 8.0}], "steps": ["INT", {"default": 20}]},
            {"denoise": ["FLOAT", {"default": 1.0}]},
            marker_names=["cfg"],
        )
        assert inputs == {"cfg": None, "steps": 20, "denoise": 1.0}

    def test_an_inventory_naming_every_filled_widget_is_still_trusted(self):
        # The same shape with complete markers: both filled widgets are named, so
        # nothing contradicts the inventory and the unnamed optional is dropped.
        inputs = self._convert(
            [8.0, 20],
            {"cfg": ["FLOAT", {"default": 8.0}], "steps": ["INT", {"default": 20}]},
            {"denoise": ["FLOAT", {"default": 1.0}]},
            marker_names=["cfg", "steps"],
        )
        assert inputs == {"cfg": 8.0, "steps": 20}

    def test_an_unmarked_filled_input_that_is_not_a_widget_does_not_refuse(self):
        # ``forceInput`` demotes a widget-type input to a connection-only slot, so
        # it is not a declared widget and its absence from the markers says
        # nothing about the inventory. The optional is still dropped.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}], "mask": ["INT", {"default": 1, "forceInput": True}]},
            {"codec": [["auto", "h264"], {"default": "auto"}]},
            marker_names=["fps"],
        )
        assert inputs == {"fps": 16, "mask": 1}

    def test_a_dict_widget_marked_per_leaf_counts_as_naming_its_declared_input(self):
        # A dict widget is DECLARED as ``regions`` but MARKED per leaf
        # (``regions.face_oval``, ``regions.lips``, ...), so the inventory check
        # compares against flattened names. Without that, every save carrying one
        # would be refused and lose the fix on the rest of the node. Measured over
        # the 500 oracle fixtures this is the only shape where the two differ.
        schema = {
            "input": {
                "required": {"regions": ["COMFY_DYNAMICGROUP_V3", {}]},
                "optional": {"codec": [["auto", "h264"], {"default": "auto"}]},
            }
        }
        assert (
            _markers_omit_a_filled_widget(
                {"regions.face_oval", "regions.lips"}, schema, ["regions", "regions.face_oval"]
            )
            is False
        )
        # ...while a genuinely unnamed declared widget still refuses.
        assert _markers_omit_a_filled_widget({"regions.face_oval"}, schema, ["codec"]) is True

    def test_a_dict_widget_marked_per_leaf_keeps_its_declared_default(self):
        # The same flattening on the other reader of the marker list. The save
        # marks ``regions`` only per leaf (``regions.face_oval``) and its value
        # ran past the end of a truncated ``widgets_values``, so the node HAS
        # that widget and the frontend sends its default. Comparing the
        # declared name against the raw marker strings reads the very marker
        # that proves the input exists as proof that it does not, and drops the
        # default.
        inputs = self._convert(
            [16],
            {"fps": ["INT", {"default": 30}]},
            {"regions": ["STRING", {"default": "all"}]},
            marker_names=["fps", "regions.face_oval"],
        )
        assert inputs == {"fps": 16, "regions": "all"}


class TestSeedreamDynamicCombo:
    """Regression: a pristine ``COMFY_DYNAMICCOMBO_V3`` template must convert to
    valid API JSON.

    Two defects used to compound on the ByteDance Seedream node (whose ``model``
    dynamic combo precedes a ``control_after_generate`` seed):

    1. The connection-only ``images`` sub-input (``COMFY_AUTOGROW_V3``) was
       treated as a widget, so it consumed a value slot and shifted every later
       widget by one — the seed value landed in a phantom ``model.images`` key.
    2. The control-marker filter walked the schema without dynamic expansion, so
       the ``"randomize"`` marker after the (mis-aligned) seed survived and the
       server rejected ``seed`` as a string.
    """

    @pytest.fixture
    def seedream_object_info(self):
        return json.loads((FIXTURES / "object_info_bytedance_seedream_v2.json").read_text())

    def test_pristine_pro_t2i_template_converts(self, seedream_object_info):
        ui = json.loads((FIXTURES / "seedream_5_0_pro_t2i_ui.json").read_text())
        result = convert_ui_to_api(ui, seedream_object_info)
        inputs = result["1"]["inputs"]

        assert isinstance(inputs["prompt"], str) and inputs["prompt"]
        assert inputs["model"] == "seedream 5.0 pro"
        assert inputs["model.size_preset"] == "(1K) 1024x1024 (1:1)"
        assert inputs["model.width"] == 2048
        assert inputs["model.height"] == 2048
        assert inputs["seed"] == 0
        assert isinstance(inputs["seed"], int) and not isinstance(inputs["seed"], bool)
        assert inputs["watermark"] is False
        # ``thinking`` is optional and this template records no ``inputs[]``
        # widget markers, so nothing proves the node lacked the widget and the
        # schema default still stands. See
        # TestAbsentOptionalWidgetsAreNotSynthesized for the marker rule.
        assert inputs["thinking"] is True

        # The connection-only ``images`` sub-input must never become a widget,
        # and the control marker must never leak into the value map.
        assert "model.images" not in inputs
        assert "randomize" not in inputs.values()

    def test_batch_option_maps_max_images_and_fail_on_partial(self, seedream_object_info):
        # The "seedream 5.0 lite" option carries the batch shape: max_images and
        # fail_on_partial widgets around the connection-only images sub-input.
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "ByteDanceSeedreamNodeV2",
                    "inputs": [],
                    "outputs": [{"links": None}],
                    "widgets_values": [
                        "a prompt",
                        "seedream 5.0 lite",
                        "(1K) 1024x1024 (1:1)",
                        2048,
                        2048,
                        2,
                        False,
                        7,
                        "fixed",
                        True,
                    ],
                    "mode": 0,
                }
            ],
            "links": [],
        }
        inputs = convert_ui_to_api(workflow, seedream_object_info)["1"]["inputs"]

        assert inputs["model"] == "seedream 5.0 lite"
        assert inputs["model.size_preset"] == "(1K) 1024x1024 (1:1)"
        assert inputs["model.width"] == 2048
        assert inputs["model.height"] == 2048
        assert inputs["model.max_images"] == 2
        assert inputs["model.fail_on_partial"] is False
        assert inputs["seed"] == 7
        assert inputs["watermark"] is True

        assert "model.images" not in inputs
        assert "fixed" not in inputs.values()


class TestLoad3DInjectedButtonSlots:
    """The LOAD_3D custom widget injects three button slots before its own.

    ``getCustomWidgets().LOAD_3D`` (frontend ``src/extensions/core/load3d.ts``)
    adds ``upload 3d model`` / ``upload extra resources`` / ``clear`` button
    widgets — serialized as the literal values ``"upload3dmodel"``,
    ``"uploadExtraResources"``, ``"clear"`` — and only when the node already
    carries a ``model_file`` widget, which is why ``Preview3DAdvanced`` and the
    other ``model_3d``-fed viewers get none. They are constructed BEFORE the
    LOAD_3D component widget, so they sit between ``model_file`` and the
    declared DOM-widget input rather than trailing it. Walking the schema
    positionally without them read the three button values into ``image``,
    ``width`` and ``height``; the real captured shape is the one asserted here
    (``api_hunyuan3d_model2uv.json`` and three sibling templates).
    """

    @pytest.fixture
    def object_info_3d(self):
        def load3d(dom_name):
            return {
                "input": {
                    "required": {
                        "model_file": ["COMBO", {"options": ["none"], "file_upload": True}],
                        dom_name: ["LOAD_3D", {}],
                        "width": ["INT", {"default": 1024}],
                        "height": ["INT", {"default": 1024}],
                    }
                },
                "input_order": {"required": ["model_file", dom_name, "width", "height"]},
                "output": ["IMAGE"],
                "output_name": ["image"],
            }

        return {
            "Load3D": load3d("image"),
            "Load3DAdvanced": load3d("viewport_state"),
            # model_3d is a LINK input, so the frontend finds no model_file
            # widget and injects no buttons: this node's LOAD_3D slot is the
            # one right after nothing at all.
            "Preview3DAdvanced": {
                "input": {
                    "required": {
                        "model_3d": ["MESH"],
                        "viewport_state": ["LOAD_3D", {}],
                        "width": ["INT", {"default": 1024}],
                    }
                },
                "input_order": {"required": ["model_3d", "viewport_state", "width"]},
                "output": [],
            },
        }

    def _workflow(self, node_type, widgets_values):
        return {
            "nodes": [
                {
                    "id": 13,
                    "type": node_type,
                    "inputs": [],
                    "outputs": [],
                    "mode": 0,
                    "widgets_values": widgets_values,
                }
            ],
            "links": [],
        }

    def test_load3d_button_values_do_not_become_input_values(self, object_info_3d):
        # Verbatim from api_hunyuan3d_model2uv.json node 13.
        ui = self._workflow("Load3D", ["toy.glb", "upload3dmodel", "uploadExtraResources", "clear", "", 1024, 1024])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "toy.glb", "image": "", "width": 1024, "height": 1024}

    def test_advanced_variant_skips_the_same_three_slots(self, object_info_3d):
        ui = self._workflow(
            "Load3DAdvanced", ["motor.fbx", "upload3dmodel", "uploadExtraResources", "clear", "", 800, 600]
        )
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "motor.fbx", "viewport_state": "", "width": 800, "height": 600}

    def test_current_advanced_variant_maps_without_legacy_buttons(self, object_info_3d):
        ui = self._workflow("Load3DAdvanced", ["motor.fbx", "", 800, 600])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "motor.fbx", "viewport_state": "", "width": 800, "height": 600}

    def test_advanced_variant_single_marker_is_the_viewport_value(self, object_info_3d):
        # Only two consecutive markers mark the legacy layout (the editor's
        # rule). A lone marker is the viewport's value, so width/height stay put.
        ui = self._workflow("Load3DAdvanced", ["m.fbx", "upload3dmodel", 800, 600])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "m.fbx", "viewport_state": "upload3dmodel", "width": 800, "height": 600}

    def test_load3d_still_skips_a_single_marker_run(self, object_info_3d):
        # Plain Load3D always carries its buttons, so the run-skip is unchanged.
        ui = self._workflow("Load3D", ["toy.glb", "upload3dmodel", "", 800, 600])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "toy.glb", "image": "", "width": 800, "height": 600}

    def test_truncated_legacy_advanced_variant_keeps_its_viewport_input(self, object_info_3d):
        # A legacy save cut off after the button markers still describes a
        # LOAD_3D slot; omitting viewport_state would leave a required input
        # missing. The engine pads the same shape before a named edit.
        ui = self._workflow("Load3DAdvanced", ["motor.fbx", "upload3dmodel", "uploadExtraResources"])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "motor.fbx", "viewport_state": "", "width": 1024, "height": 1024}

    def test_truncated_legacy_advanced_named_viewport_has_no_positional_disagreement(self, object_info_3d, caplog):
        ui = self._workflow("Load3DAdvanced", ["motor.fbx", "upload3dmodel", "uploadExtraResources"])
        ui["nodes"][0]["widgets_values_named"] = {"model_file": "motor.fbx", "viewport_state": "saved"}
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs["viewport_state"] == "saved"
        assert not [r for r in caplog.records if "widgets_values_named" in r.getMessage()]

    def test_link_fed_viewer_has_no_buttons_to_skip(self, object_info_3d):
        # No model_file widget -> no injected buttons. Skipping three slots
        # here would eat this node's only two values.
        ui = self._workflow("Preview3DAdvanced", ["", 512])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"viewport_state": "", "width": 512}

    def test_a_workflow_saved_without_the_buttons_still_maps_in_order(self, object_info_3d):
        # The skip is gated on the literal button values, so a shape written
        # before the extension existed (or by a non-frontend producer) keeps
        # its straight positional mapping instead of losing three values.
        ui = self._workflow("Load3D", ["toy.glb", "", 1024, 1024])
        inputs = convert_ui_to_api(ui, object_info_3d)["13"]["inputs"]
        assert inputs == {"model_file": "toy.glb", "image": "", "width": 1024, "height": 1024}


class TestSocketlessInputsOwnTheirSlot:
    """``socketless: true`` hides the input SOCKET, not the widget.

    ``litegraphService`` skips adding an input socket for such an input and
    renders the widget as usual, so the value is serialized positionally like
    any other — real templates prove it (``ColorToRGBInt ["#ffffff"]``,
    ``Painter ["p.png", 1024, 1024, "#000000"]``). Reading the type as a link
    left the slot unconsumed and the input was then refilled from the schema
    default, so a colour the user picked came back as the default: a value the
    server accepts and renders wrong.
    """

    @pytest.fixture
    def object_info_socketless(self):
        return {
            "ImageCropToMask": {
                "input": {
                    "required": {
                        "images": ["IMAGE"],
                        "width": ["INT", {"default": 1024}],
                        "background": ["COLOR", {"default": "#000000", "socketless": True}],
                    }
                },
                "input_order": {"required": ["images", "width", "background"]},
                "output": ["IMAGE"],
            },
            # socketless AND forceInput: the explicit demotion wins, so this
            # one really is a link and owns no slot.
            "CropByBBoxes": {
                "input": {
                    "required": {
                        "images": ["IMAGE"],
                        "width": ["INT", {"default": 64}],
                        "bboxes": ["BOUNDING_BOX", {"socketless": True, "forceInput": True}],
                    }
                },
                "input_order": {"required": ["images", "width", "bboxes"]},
                "output": ["IMAGE"],
            },
        }

    def _node(self, node_type, widgets_values):
        return {
            "nodes": [
                {
                    "id": 2,
                    "type": node_type,
                    "inputs": [{"name": "images", "link": None}],
                    "outputs": [],
                    "mode": 0,
                    "widgets_values": widgets_values,
                }
            ],
            "links": [],
        }

    def test_a_chosen_socketless_value_is_not_replaced_by_the_default(self, object_info_socketless):
        ui = self._node("ImageCropToMask", [1024, "#ff0000"])
        assert convert_ui_to_api(ui, object_info_socketless)["2"]["inputs"]["background"] == "#ff0000"

    def test_force_input_still_demotes_a_socketless_input_to_a_link(self, object_info_socketless):
        # Only one widget value, for `width`: if bboxes ate a slot the walk
        # would be short one and width would go missing.
        ui = self._node("CropByBBoxes", [64])
        inputs = convert_ui_to_api(ui, object_info_socketless)["2"]["inputs"]
        assert inputs["width"] == 64
        assert "bboxes" not in inputs


class TestSocketlessInputAbsentFromASavedWorkflow:
    """A socketless widget the saved workflow never persisted still has to
    reach the prompt.

    The frontend builds the prompt from LIVE widget state, not from
    `widgets_values`, so an ImageCompare saved as `widgets_values: []`
    still submits a `compare_view`. Converting it without one produces a
    prompt the server refuses outright — verified live:
    `required_input_missing: compare_view`, and the key is accepted with any
    value once present (null included). 40 of the 517 shipped templates end
    in one of these.
    """

    @pytest.fixture
    def object_info_compare(self):
        return {
            "ImageCompare": {
                "input": {
                    "required": {"compare_view": ["IMAGECOMPARE", {"socketless": True}]},
                    "optional": {"image_a": ["IMAGE", {}]},
                },
                "input_order": {"required": ["compare_view"], "optional": ["image_a"]},
                "output": [],
                "output_node": True,
            },
            "ColorNode": {
                "input": {"required": {"color": ["COLOR", {"socketless": True, "default": "#ffffff"}]}},
                "input_order": {"required": ["color"]},
                "output": ["INT"],
            },
        }

    def _one(self, node_type, widgets_values, object_info):
        ui = {
            "nodes": [
                {"id": 5, "type": node_type, "inputs": [], "outputs": [], "mode": 0, "widgets_values": widgets_values}
            ],
            "links": [],
        }
        return convert_ui_to_api(ui, object_info)["5"]["inputs"]

    def test_a_socketless_input_with_no_declared_default_is_still_emitted(self, object_info_compare):
        inputs = self._one("ImageCompare", [], object_info_compare)
        assert "compare_view" in inputs
        assert inputs["compare_view"] is None

    def test_a_socketless_input_with_a_default_uses_it(self, object_info_compare):
        assert self._one("ColorNode", [], object_info_compare)["color"] == "#ffffff"

    def test_a_saved_value_still_wins_over_the_placeholder(self, object_info_compare):
        assert self._one("ColorNode", ["#123456"], object_info_compare)["color"] == "#123456"


class TestShortOnlyByTrailingOptionals:
    """A `widgets_values` array short only by trailing optional widgets agrees
    with the schema's positional order: the missing trailing widgets take their
    defaults, as the frontend fills them (issue #1152).

    When a ComfyUI update appends a widget at the end of a node (TextGenerate's
    `mtp`), the shortness used to disqualify the correctly aligned walk, and a
    save that ALSO promotes a dynamic-combo sub-input (a partial sub-order)
    then stranded on that partial order — shifting every value after the combo
    with no error raised.
    """

    @staticmethod
    def _schema(extra_trailing_widget):
        sampling = [
            "COMFY_DYNAMICCOMBO_V3",
            {
                "options": [
                    {
                        "key": "on",
                        "inputs": {
                            "required": {
                                "temperature": ["FLOAT", {"default": 0.7}],
                                "top_p": ["FLOAT", {"default": 0.95}],
                                "seed": ["INT", {"default": 0}],
                            }
                        },
                    },
                    {"key": "off", "inputs": {"required": {}}},
                ]
            },
        ]
        optional = {"thinking": ["BOOLEAN", {"default": False}], "mode": [["auto", "off"], {"default": "auto"}]}
        order = ["thinking", "mode"]
        if extra_trailing_widget:
            optional["extra"] = [["env", "off", "on"], {"default": "env"}]
            order.append("extra")
        return {
            "Gen": {
                "input": {"required": {"prompt": ["STRING", {}], "sampling_mode": sampling}, "optional": optional},
                "input_order": {"required": ["prompt", "sampling_mode"], "optional": order},
                "output": ["STRING"],
                "output_name": ["text"],
                "name": "Gen",
                "output_node": True,
            }
        }

    @staticmethod
    def _workflow(promoted_sub_input=True):
        inputs = []
        if promoted_sub_input:
            # the save promotes one sub-input, so node.inputs records a
            # partial sub-input order
            inputs = [
                {"name": "sampling_mode.seed", "type": "INT", "widget": {"name": "sampling_mode.seed"}, "link": None}
            ]
        return {
            "nodes": [
                {
                    "id": 1,
                    "type": "Gen",
                    "mode": 0,
                    "inputs": inputs,
                    "outputs": [{"name": "text", "type": "STRING", "links": []}],
                    "widgets_values": ["hello", "on", 0.3, 0.8, 42, True, "off"],
                }
            ],
            "links": [],
        }

    @staticmethod
    def _convert(workflow, schema):
        return convert_ui_to_api(json.loads(json.dumps(workflow)), schema)["1"]["inputs"]

    def test_both_causes_keep_the_saved_values_and_default_the_new_widget(self):
        inputs = self._convert(self._workflow(), self._schema(extra_trailing_widget=True))
        assert inputs == {
            "prompt": "hello",
            "sampling_mode": "on",
            "sampling_mode.temperature": 0.3,
            "sampling_mode.top_p": 0.8,
            "sampling_mode.seed": 42,
            "thinking": True,
            "mode": "off",
            "extra": "env",
        }

    @pytest.mark.parametrize("new_trailing", [1, 2])
    def test_a_promoted_sub_of_a_partial_option_keeps_every_value(self, new_trailing):
        """cursor-review on #1315: subs `temperature, seed`, only `seed`
        promoted, k new trailing optionals. The marker-ordered walk read
        seed<-0.3 and thinking<-42; with one new optional it was even exact."""
        sampling = [
            "COMFY_DYNAMICCOMBO_V3",
            {
                "options": [
                    {
                        "key": "on",
                        "inputs": {
                            "required": {"temperature": ["FLOAT", {"default": 0.7}], "seed": ["INT", {"default": 0}]}
                        },
                    }
                ]
            },
        ]
        optional = {"thinking": ["BOOLEAN", {"default": False}]}
        optional.update({f"new{i}": ["BOOLEAN", {"default": False}] for i in range(new_trailing)})
        schema = {
            "Gen": {
                "input": {"required": {"prompt": ["STRING", {}], "sampling_mode": sampling}, "optional": optional},
                "input_order": {"required": ["prompt", "sampling_mode"], "optional": list(optional)},
                "output": ["STRING"],
                "output_name": ["text"],
                "name": "Gen",
                "output_node": True,
            }
        }
        workflow = self._workflow()
        workflow["nodes"][0]["widgets_values"] = ["hello", "on", 0.3, 42, True]
        inputs = self._convert(workflow, schema)
        assert inputs["sampling_mode.temperature"] == 0.3
        assert inputs["sampling_mode.seed"] == 42
        assert inputs["thinking"] is True
        assert all(inputs[f"new{i}"] is False for i in range(new_trailing))

    def test_a_padded_walk_still_defaults_a_required_sub_input_it_never_read(self):
        """cursor-review on #1315 (finding 4): a walk accepted by the trailing-
        optional padding is short, so it is never exact. The layout was then
        reported unconfirmed and the selected option's required sub-inputs the
        save has no slot for got no default, a prompt the server rejects. Here
        the markers name the selector and `temperature` only (the save predates
        `seed`), and the catalog has since gained the optional `extra`."""
        sampling = [
            "COMFY_DYNAMICCOMBO_V3",
            {
                "options": [
                    {
                        "key": "on",
                        "inputs": {
                            "required": {"temperature": ["FLOAT", {"default": 0.7}], "seed": ["INT", {"default": 5}]}
                        },
                    }
                ]
            },
        ]
        optional = {"thinking": ["BOOLEAN", {"default": False}], "extra": ["BOOLEAN", {"default": False}]}
        schema = {
            "Gen": {
                "input": {"required": {"prompt": ["STRING", {}], "sampling_mode": sampling}, "optional": optional},
                "input_order": {"required": ["prompt", "sampling_mode"], "optional": list(optional)},
                "output": ["STRING"],
                "output_name": ["text"],
                "name": "Gen",
                "output_node": True,
            }
        }
        workflow = self._workflow(promoted_sub_input=False)
        node = workflow["nodes"][0]
        node["inputs"] = [
            {"name": n, "type": t, "widget": {"name": n}, "link": None}
            for n, t in (("sampling_mode", "COMBO"), ("sampling_mode.temperature", "FLOAT"))
        ]
        node["widgets_values"] = ["hello", "on", 0.3, True]
        inputs = self._convert(workflow, schema)
        assert inputs["sampling_mode.temperature"] == 0.3
        assert inputs["thinking"] is True
        assert inputs["extra"] is False
        assert inputs["sampling_mode.seed"] == 5

    def test_a_save_matching_the_schema_is_unchanged(self):
        inputs = self._convert(self._workflow(), self._schema(extra_trailing_widget=False))
        assert inputs["sampling_mode.seed"] == 42
        assert inputs["thinking"] is True
        assert inputs["mode"] == "off"

    def test_a_trailing_optional_without_a_promoted_sub_input_defaults(self):
        inputs = self._convert(self._workflow(promoted_sub_input=False), self._schema(extra_trailing_widget=True))
        assert inputs["extra"] == "env"
        assert inputs["sampling_mode.seed"] == 42

    def test_a_widget_the_markers_prove_absent_is_still_omitted(self):
        """The padding follows the saved-node evidence: a complete marker
        inventory that does not name the trailing widget keeps the
        TestAbsentOptionalWidgetsAreNotSynthesized contract — omitted, not
        defaulted — while every saved value still lands on the right input.
        (With a promoted sub-input the markers cannot cover the sub-values
        the array filled, so no inventory is provable there and the default
        stands; without one the inventory is decidable.)"""
        workflow = self._workflow(promoted_sub_input=False)
        workflow["nodes"][0]["inputs"] = [
            {"name": n, "type": t, "widget": {"name": n}, "link": None}
            for n, t in (("prompt", "STRING"), ("sampling_mode", "COMBO"), ("thinking", "BOOLEAN"), ("mode", "COMBO"))
        ]
        inputs = self._convert(workflow, self._schema(extra_trailing_widget=True))
        assert "extra" not in inputs
        assert inputs["sampling_mode.seed"] == 42
        assert inputs["thinking"] is True
        assert inputs["mode"] == "off"

    def test_a_complete_inventory_with_a_promoted_sub_keeps_every_value(self):
        """cursor-review on #1315 (finding 3): a widget the node gained after
        the save is always missing from that save's markers, so a complete
        inventory used to reject the aligned catalog walk and keep the shifted
        saved-order walk (seed<-0.3). Absence decides whether to default the
        widget, not whether the walk is aligned."""
        workflow = self._workflow()
        workflow["nodes"][0]["inputs"] = [
            {"name": n, "type": t, "widget": {"name": n}, "link": None}
            for n, t in (
                ("prompt", "STRING"),
                ("sampling_mode", "COMBO"),
                ("sampling_mode.seed", "INT"),
                ("thinking", "BOOLEAN"),
                ("mode", "COMBO"),
            )
        ]
        inputs = self._convert(workflow, self._schema(extra_trailing_widget=True))
        assert inputs["sampling_mode.temperature"] == 0.3
        assert inputs["sampling_mode.top_p"] == 0.8
        assert inputs["sampling_mode.seed"] == 42
        assert inputs["thinking"] is True
        assert inputs["mode"] == "off"
        assert "extra" not in inputs


class TestTrailingOptionalPaddingReviewCases:
    """PR #1315 review: the #1152 tail acceptance must not synthesise pairs that
    named-value selection, the inventory filter or a saved combo value then see."""

    @staticmethod
    def _schema(extra_spec, seed_node=False):
        required = {"prompt": ["STRING", {}]}
        optional = {"extra": extra_spec}
        req_order, opt_order = ["prompt"], ["extra"]
        if seed_node:
            required = {"seed": ["INT", {"default": 0, "control_after_generate": True}]}
            optional = {"mode": [["randomize", "fixed"], {"default": "fixed"}], "extra": extra_spec}
            req_order, opt_order = ["seed"], ["mode", "extra"]
        return {
            "N": {
                "input": {"required": required, "optional": optional},
                "input_order": {"required": req_order, "optional": opt_order},
                "output": ["STRING"],
                "output_name": ["text"],
                "name": "N",
                "output_node": True,
            }
        }

    @staticmethod
    def _convert(node_extra, schema, widgets_values):
        node = {
            "id": 1,
            "type": "N",
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "text", "type": "STRING", "links": []}],
            "widgets_values": widgets_values,
        }
        node.update(node_extra)
        return convert_ui_to_api({"nodes": [node], "links": []}, schema)["1"]["inputs"]

    def test_named_value_still_wins_over_positional(self):
        inputs = self._convert(
            {"widgets_values_named": {"prompt": "named hello"}},
            self._schema([["env", "off"], {"default": "env"}]),
            ["hello"],
        )
        assert inputs["prompt"] == "named hello"
        assert inputs["extra"] == "env"

    def test_a_missing_default_is_omitted_not_null(self):
        inputs = self._convert({}, self._schema(["INT", {}]), ["hello"])
        assert inputs["prompt"] == "hello"
        assert "extra" not in inputs

    def test_a_null_default_with_named_values_keeps_the_node(self):
        markers = [
            {"name": n, "type": t, "widget": {"name": n}, "link": None}
            for n, t in (("prompt", "STRING"), ("extra", "INT"))
        ]
        inputs = self._convert(
            {"inputs": markers, "widgets_values_named": {"prompt": "named hello"}},
            self._schema(["INT", {"default": None}]),
            ["hello"],
        )
        assert inputs["prompt"] == "named hello"

    @pytest.mark.xfail(
        reason="pre-existing on main: strict walk reads the combo value as the seed companion", strict=True
    )
    def test_a_saved_combo_value_is_not_overwritten_by_its_default(self):
        inputs = self._convert({}, self._schema([["env", "off"], {"default": "env"}], seed_node=True), [7, "randomize"])
        assert inputs["seed"] == 7
        assert inputs["mode"] == "randomize"
