"""Tests for comfy_cli.cql.engine — the pure-Python CQL graph engine.

Layer 1: unit tests for Graph methods and slot-editing helpers.
No I/O, no CLI invocation — just the engine in isolation.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from comfy_cli.command.run.loader import _classify_api_workflow
from comfy_cli.cql import engine as cql_engine
from comfy_cli.cql.engine import (
    _MAX_DYNAMIC_COMBO_DEPTH,
    Graph,
    Port,
    _apply_one_slot,
    _count_instances,
    _extract_frontend_slots,
    _subgraph_defs_by_id,
    _SubgraphDefs,
    _write_widget,
)


def test_subgraph_definition_registration_uses_identity_refcounts():
    definitions = _SubgraphDefs()
    shared = {"id": "shared"}
    replacement = {"id": "replacement"}
    definitions["id"] = shared
    definitions["alias"] = shared

    definitions["id"] = replacement
    assert id(shared) in definitions.registered_definition_ids
    assert definitions._registered_definition_refcounts[id(shared)] == 1

    del definitions["alias"]
    assert id(shared) not in definitions.registered_definition_ids
    assert id(replacement) in definitions.registered_definition_ids


@pytest.mark.parametrize("mutation", ["overwrite", "delete", "pop", "popitem", "clear"])
def test_subgraph_definition_membership_changes_invalidate_derived_caches(mutation):
    definitions = _SubgraphDefs()
    original = {"id": "original", "inputs": [], "nodes": [], "links": []}
    definitions["id"] = original
    definitions.promotion_visit_limits[id(original)] = 7
    definitions.promotion_inputs[id(original)] = (original, ["stale"])
    definitions.promotion_budget_roots["promotion_inputs_budget"] = {id(original)}
    definitions.promotion_inputs_budget = [99]

    if mutation == "overwrite":
        definitions["id"] = {"id": "replacement"}
    elif mutation == "delete":
        del definitions["id"]
    elif mutation == "pop":
        definitions.pop("id")
    elif mutation == "popitem":
        definitions.popitem()
    else:
        definitions.clear()

    assert definitions.promotion_visit_limits == {}
    assert definitions.promotion_inputs == {}
    assert definitions.promotion_budget_roots == {}
    assert definitions.promotion_inputs_budget is None


# ---------------------------------------------------------------------------
# Shared fixture: a small but realistic object_info
# ---------------------------------------------------------------------------


def test_subgraph_name_alias_checks_preserve_every_deep_acyclic_definition():
    definitions = [
        {
            "id": f"id-{index}",
            "name": f"Alias{index}",
            "nodes": ([{"id": index, "type": f"id-{index + 1}"}] if index < 31 else []),
        }
        for index in range(32)
    ]
    workflow = {
        "nodes": [{"id": index, "type": f"Alias{index}"} for index in range(32)],
        "definitions": {"subgraphs": definitions},
    }

    resolved = _subgraph_defs_by_id(workflow)

    assert all(f"Alias{index}" in resolved for index in range(32))


def test_subgraph_alias_bit_matrix_fails_closed_above_cap(monkeypatch):
    definitions = [{"id": f"id-{index}", "name": f"Alias{index}", "nodes": []} for index in range(3)]
    workflow = {
        "nodes": [{"id": index, "type": f"Alias{index}"} for index in range(3)],
        "definitions": {"subgraphs": definitions},
    }
    monkeypatch.setattr(cql_engine, "_MAX_DEFINITION_ALIAS_MASK_BITS", 4)

    resolved = _subgraph_defs_by_id(workflow)

    assert set(resolved) == {"id-0", "id-1", "id-2"}


def test_subgraph_alias_bit_matrix_still_publishes_unused_definition_names(monkeypatch):
    definitions = [{"id": f"id-{index}", "name": f"Alias{index}", "nodes": []} for index in range(3)]
    workflow = {"nodes": [{"id": 1, "type": "Alias0"}], "definitions": {"subgraphs": definitions}}
    monkeypatch.setattr(cql_engine, "_MAX_DEFINITION_ALIAS_MASK_BITS", 4)

    resolved = _subgraph_defs_by_id(workflow)

    assert resolved["Alias0"] is definitions[0]
    assert resolved["Alias1"] is definitions[1]
    assert resolved["Alias2"] is definitions[2]


def test_subgraph_alias_conflicts_follow_name_typed_definition_edges():
    leaf = {"id": "leaf-id", "name": "LeafAlias", "nodes": [{"id": 3, "type": "OuterAlias"}]}
    outer = {"id": "outer-id", "name": "OuterAlias", "nodes": [{"id": 2, "type": "LeafAlias"}]}
    resolved = _subgraph_defs_by_id(
        {"nodes": [{"id": 1, "type": "OuterAlias"}], "definitions": {"subgraphs": [outer, leaf]}}
    )

    assert "OuterAlias" not in resolved
    assert "LeafAlias" not in resolved


def test_rejected_name_alias_does_not_hide_an_unrelated_valid_alias():
    outer = {"id": "outer-id", "name": "Outer", "nodes": [{"id": 1, "type": "KSampler"}]}
    conflicting = {
        "id": "sampler-id",
        "name": "KSampler",
        "nodes": [{"id": 2, "type": "KSampler"}, {"id": 3, "type": "Outer"}],
    }

    resolved = _subgraph_defs_by_id(
        {"nodes": [{"id": 4, "type": "Outer"}], "definitions": {"subgraphs": [outer, conflicting]}}
    )

    assert resolved["Outer"] is outer
    assert "KSampler" not in resolved


def _object_info() -> dict[str, Any]:
    """Covers: link inputs, widget inputs, COMBO/ENUM, control_after_generate,
    force_input, output_node, api_node, multiple output types."""
    return {
        "CheckpointLoaderSimple": {
            "input": {
                "required": {
                    "ckpt_name": [["sd_xl_base.safetensors", "v1-5-pruned.safetensors"]],
                },
            },
            "input_order": {"required": ["ckpt_name"]},
            "output": ["MODEL", "CLIP", "VAE"],
            "output_name": ["MODEL", "CLIP", "VAE"],
            "category": "loaders",
            "display_name": "Load Checkpoint",
            "description": "Loads a checkpoint.",
            "output_node": False,
            "python_module": "nodes",
        },
        "KSampler": {
            "input": {
                "required": {
                    "model": "MODEL",
                    "positive": "CONDITIONING",
                    "negative": "CONDITIONING",
                    "latent_image": "LATENT",
                    "seed": ["INT", {"default": 0, "min": 0, "max": 2**32, "control_after_generate": True}],
                    "steps": ["INT", {"default": 20, "min": 1, "max": 10000}],
                    "cfg": ["FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}],
                    "sampler_name": [["euler", "euler_ancestral", "dpmpp_2m"]],
                    "scheduler": [["normal", "karras", "simple"]],
                    "denoise": ["FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0}],
                },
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
            "category": "sampling",
            "display_name": "KSampler",
            "description": "Denoise latent via model.",
            "output_node": False,
            "python_module": "nodes",
        },
        "CLIPTextEncode": {
            "input": {
                "required": {
                    "text": ["STRING", {"multiline": True}],
                    "clip": "CLIP",
                },
            },
            "input_order": {"required": ["clip", "text"]},
            "output": ["CONDITIONING"],
            "output_name": ["CONDITIONING"],
            "category": "conditioning",
            "display_name": "CLIP Text Encode",
            "description": "Encode prompt text.",
            "output_node": False,
            "python_module": "nodes",
        },
        "VAEDecode": {
            "input": {
                "required": {
                    "samples": "LATENT",
                    "vae": "VAE",
                },
            },
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "category": "latent",
            "display_name": "VAE Decode",
            "output_node": False,
            "python_module": "nodes",
        },
        "SaveImage": {
            "input": {
                "required": {
                    "images": "IMAGE",
                    "filename_prefix": ["STRING", {"default": "ComfyUI"}],
                },
            },
            "input_order": {"required": ["images", "filename_prefix"]},
            "output": [],
            "output_name": [],
            "category": "image",
            "display_name": "Save Image",
            "output_node": True,
            "python_module": "nodes",
        },
        "EmptyLatentImage": {
            "input": {
                "required": {
                    "width": ["INT", {"default": 512, "min": 16, "max": 8192}],
                    "height": ["INT", {"default": 512, "min": 16, "max": 8192}],
                    "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],
                },
            },
            "input_order": {"required": ["width", "height", "batch_size"]},
            "output": ["LATENT"],
            "output_name": ["LATENT"],
            "category": "latent",
            "display_name": "Empty Latent Image",
            "output_node": False,
            "python_module": "nodes",
        },
        # V3 autogrow node mirroring the live cloud BatchImagesNode shape:
        # one declared input `images` (COMFY_AUTOGROW_V3), but the server
        # expects autogrown slot keys `images.image0`, `images.image1`, …
        # Deliberately template-LESS: this is the catalog shape that carries no
        # `template_required` signal, so it pins the historical `port.required`
        # fallback in `_check_autogrow_required`. Groups whose template IS
        # readable are covered by `TestAutogrowMinSlots`.
        "BatchImagesNode": {
            "input": {
                "required": {
                    "images": ["COMFY_AUTOGROW_V3", {}],
                },
            },
            "input_order": {"required": ["images"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "category": "image",
            "display_name": "Batch Images",
            "output_node": False,
            "python_module": "nodes",
        },
        # Partner-API video node mirroring the live cloud shape:
        #  - int-valued combos (`duration`, `fps`) — list-of-ints form
        #  - dict-form combos (`resolution`) — ["COMBO", {"options": [...]}]
        "LtxvApiTextToVideo": {
            "input": {
                "required": {
                    "prompt": ["STRING", {"default": ""}],
                    "duration": [[6, 8, 10, 12], {"default": 8}],
                    "fps": [[25, 50], {"default": 25}],
                    "resolution": ["COMBO", {"options": ["1920x1080", "2560x1440"], "default": "1920x1080"}],
                },
                "optional": {
                    "seed": ["INT", {"default": 0, "min": 0, "max": 2**31 - 1}],
                },
            },
            "input_order": {"required": ["prompt", "duration", "fps", "resolution"], "optional": ["seed"]},
            "output": ["VIDEO"],
            "output_name": ["VIDEO"],
            "category": "partner/video/LTXV",
            "display_name": "LTXV Text To Video",
            "output_node": False,
            "api_node": True,
            "python_module": "nodes",
        },
    }


@pytest.fixture
def graph() -> Graph:
    return Graph.from_object_info(_object_info())


@pytest.fixture
def graph_sd15() -> Graph:
    """Graph built from the real captured sd15 object_info fixture — the same
    catalog the repro and the acceptance criterion run against."""
    import json
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures" / "sd15_object_info.json"
    return Graph.from_object_info(json.loads(fixture.read_text()))


@pytest.fixture
def graph_path() -> Graph:
    """Graph built from the captured path-search object_info fixture: the sd15
    core nodes, the audio nodes (AUDIO is consumed but never reaches IMAGE), a
    second LATENT->IMAGE decoder, and the partner-API image node whose `model`
    widget is a COMBO of API ids rather than a MODEL input."""
    import json
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures" / "nodes_path_object_info.json"
    return Graph.from_object_info(json.loads(fixture.read_text()))


# ---------------------------------------------------------------------------
# Direct-mode workflow fixture
# ---------------------------------------------------------------------------


def _direct_workflow():
    """A regular frontend-format workflow — no subgraphs."""
    return {
        "nodes": [
            {
                "id": 3,
                "type": "KSampler",
                "widgets_values": [42, "fixed", 20, 8.0, "euler", "normal", 1.0],
            },
            {
                "id": 6,
                "type": "CLIPTextEncode",
                "widgets_values": ["a cat in space"],
            },
            {
                "id": 7,
                "type": "EmptyLatentImage",
                "widgets_values": [512, 512, 1],
            },
        ],
        "links": [],
    }


# ---------------------------------------------------------------------------
# Template-mode workflow fixture
# ---------------------------------------------------------------------------


def _template_workflow():
    """A frontend-format workflow with a subgraph instance."""
    return {
        "nodes": [
            {
                "id": 1,
                "type": "MyTemplate",
                "properties": {
                    "proxyWidgets": [
                        [10, "text"],
                        [11, "seed"],
                    ],
                },
            },
        ],
        "links": [],
        "definitions": {
            "subgraphs": [
                {
                    "name": "MyTemplate",
                    "inputs": [
                        {"name": "text", "type": "STRING"},
                        {"name": "seed", "type": "INT"},
                    ],
                    "nodes": [
                        {
                            "id": 10,
                            "type": "CLIPTextEncode",
                            "widgets_values": ["hello world"],
                        },
                        {
                            "id": 11,
                            "type": "KSampler",
                            "widgets_values": [42, "fixed", 20, 8.0, "euler", "normal", 1.0],
                        },
                    ],
                },
            ],
        },
    }


# ===========================================================================
# TestWidgetOrder
# ===========================================================================


class TestWidgetOrder:
    """Tests graph.widget_order(class_name)."""

    def test_ksampler_order(self, graph: Graph):
        order = graph.widget_order("KSampler")
        assert order == [
            "seed",
            "control_after_generate",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
        ]

    def test_clip_text_encode_order(self, graph: Graph):
        order = graph.widget_order("CLIPTextEncode")
        assert order == ["text"]

    def test_no_widgets_returns_empty(self, graph: Graph):
        order = graph.widget_order("VAEDecode")
        assert order == []

    def test_unknown_node_returns_empty(self, graph: Graph):
        order = graph.widget_order("Nonexistent")
        assert order == []


class TestWidgetOrderForNode:
    """graph.widget_order_for_node — dynamic combos expand by the node's ACTUAL
    selected key, not the schema's first key (regression for set-widget writing
    into the wrong slot when the selection expands to a different sub-widget count)."""

    @staticmethod
    def _dyn_graph() -> Graph:
        # `model` is a dynamic combo: key "a" → 1 sub-widget, key "b" → 2. `seed`
        # follows it, so its slot index depends on which key is selected.
        return Graph.from_object_info(
            {
                "DynNode": {
                    "input": {
                        "required": {
                            "model": [
                                "COMFY_DYNAMICCOMBO_V3",
                                {
                                    "options": [
                                        {
                                            "key": "a",
                                            "inputs": {
                                                "required": {"res": ["COMBO", {"options": ["x", "y"], "default": "x"}]}
                                            },
                                        },
                                        {
                                            "key": "b",
                                            "inputs": {
                                                "required": {
                                                    "res": ["COMBO", {"options": ["x", "y"], "default": "x"}],
                                                    "quality": ["COMBO", {"options": ["lo", "hi"], "default": "lo"}],
                                                }
                                            },
                                        },
                                    ]
                                },
                            ],
                            "seed": ["INT", {"default": 0}],
                        }
                    },
                    "input_order": {"required": ["model", "seed"]},
                    "output": ["IMAGE"],
                    "output_name": ["IMAGE"],
                    "category": "test",
                    "display_name": "Dyn",
                    "python_module": "nodes",
                }
            }
        )

    def test_static_order_is_selector_only(self):
        """`widget_order` is value-INDEPENDENT: a dynamic combo contributes only
        its selector, because which sub-inputs exist depends on the selection the
        node actually carries. First-key expansion moved to `widget_order_default`
        (what a fresh node has, and what the catalog publishes)."""
        g = self._dyn_graph()
        # The trailing control_after_generate is implicit: the frontend's
        # useIntWidget always companions a seed-like INT, schema flag or not —
        # every order surface must agree with the expansion path on markers.
        assert g.widget_order("DynNode") == ["model", "seed", "control_after_generate"]

    def test_default_order_uses_first_key(self):
        g = self._dyn_graph()
        assert g.widget_order_default("DynNode") == ["model", "model.res", "seed", "control_after_generate"]

    def test_invalid_declared_default_falls_back_to_first_key(self):
        info = {
            "DynNode": {
                "input": {
                    "required": {
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "default": "missing",
                                "options": [
                                    {
                                        "key": "a",
                                        "inputs": {
                                            "required": {"res": ["COMBO", {"options": ["x", "y"], "default": "x"}]}
                                        },
                                    },
                                    {"key": "b", "inputs": {"required": {}}},
                                ],
                            },
                        ],
                        "seed": ["INT", {"default": 0}],
                    }
                },
                "input_order": {"required": ["model", "seed"]},
                "output": ["IMAGE"],
                "output_name": ["IMAGE"],
                "category": "test",
                "display_name": "Dyn",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)

        assert g.widget_default_for_node("DynNode", "model") == "a"
        assert g.widget_order_default("DynNode") == [
            "model",
            "model.res",
            "seed",
            "control_after_generate",
        ]
        assert g.widget_order_for_node("DynNode", []) == [
            "model",
            "model.res",
            "seed",
            "control_after_generate",
        ]

    def test_node_order_expands_selected_key(self):
        g = self._dyn_graph()
        # Selecting "b" adds model.quality, pushing seed to index 3. The trailing
        # control_after_generate is implicit: the frontend's useIntWidget always
        # companions an INT `seed`, regardless of the schema flag.
        order = g.widget_order_for_node("DynNode", ["b", "x", "hi", 12345])
        assert order == ["model", "model.res", "model.quality", "seed", "control_after_generate"]
        assert order.index("seed") == 3

    def test_node_order_first_key_matches_static(self):
        g = self._dyn_graph()
        assert g.widget_order_for_node("DynNode", ["a", "x", 999]) == [
            "model",
            "model.res",
            "seed",
            "control_after_generate",
        ]

    def test_empty_widgets_falls_back_to_static(self):
        g = self._dyn_graph()
        # No values to read -> no selection to expand, so it degrades to the
        # selector-only static order (plus the implicit seed companion).
        assert g.widget_order_for_node("DynNode", []) == ["model", "seed", "control_after_generate"]

    def test_set_widget_writes_seed_to_selected_slot(self):
        """End-to-end: set-widget on a "b"-selected node must land seed at index 3,
        not overwrite model.quality at index 2."""
        from comfy_cli import workflow_ops

        g = self._dyn_graph()
        wf = {"nodes": [{"id": 3, "type": "DynNode", "widgets_values": ["b", "x", "hi", 111]}]}
        workflow_ops.set_widget(wf, g, 3, "seed", 424242, actor="cli", base_version=0)
        assert wf["nodes"][0]["widgets_values"] == ["b", "x", "hi", 424242]


# ===========================================================================
# TestWidgetOrderDynamicCombo
# ===========================================================================


def _dynamic_combo_object_info() -> dict:
    """A COMFY_DYNAMICCOMBO_V3 node with a nested dynamic combo among one
    option's sub-inputs, plus connection-only subs that own no value slot."""
    return {
        "DynNode": {
            "input": {
                "required": {
                    "prompt": ["STRING", {"default": ""}],
                    "model": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "alpha",
                                    "inputs": {
                                        "required": {
                                            "size": ["COMBO", {"options": ["S", "M"]}],
                                            "width": ["INT", {"default": 512}],
                                            "images": ["COMFY_AUTOGROW_V3", {"min": 0}],
                                        }
                                    },
                                },
                                {
                                    "key": "beta",
                                    "inputs": {
                                        "required": {
                                            "mode": [
                                                "COMFY_DYNAMICCOMBO_V3",
                                                {
                                                    "options": [
                                                        {
                                                            "key": "fast",
                                                            "inputs": {"required": {"steps": ["INT", {"default": 4}]}},
                                                        },
                                                        {
                                                            "key": "slow",
                                                            "inputs": {
                                                                "required": {
                                                                    "steps": ["INT", {"default": 50}],
                                                                    "refine": ["BOOLEAN", {"default": True}],
                                                                }
                                                            },
                                                        },
                                                    ]
                                                },
                                            ],
                                        }
                                    },
                                },
                            ]
                        },
                    ],
                    "seed": ["INT", {"default": 0, "control_after_generate": True}],
                },
            },
            "input_order": {"required": ["prompt", "model", "seed"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "category": "test",
            "display_name": "DynNode",
            "python_module": "nodes",
        }
    }


class TestWidgetOrderDynamicCombo:
    """Value-aware order expansion for COMFY_DYNAMICCOMBO_V3 ports."""

    @pytest.fixture
    def dyn_graph(self) -> Graph:
        return Graph.from_object_info(_dynamic_combo_object_info())

    def test_dynamic_combo_is_widget_not_link(self, dyn_graph: Graph):
        m = dyn_graph.node("DynNode")
        model = next(p for p in m.inputs if p.name == "model")
        assert model.is_link is False
        assert model.enum_values == ["alpha", "beta"]
        assert len(model.dynamic_options) == 2

    def test_value_independent_order_has_selector_only(self, dyn_graph: Graph):
        assert dyn_graph.widget_order("DynNode") == ["prompt", "model", "seed", "control_after_generate"]

    def test_value_aware_order_expands_selected_option(self, dyn_graph: Graph):
        order = dyn_graph.widget_order_for_node("DynNode", ["p", "alpha", "S", 512, 0, "fixed"])
        # connection-only sub (COMFY_AUTOGROW_V3 images) contributes no slot.
        assert order == ["prompt", "model", "model.size", "model.width", "seed", "control_after_generate"]

    def test_value_aware_order_recurses_nested_dynamic_combo(self, dyn_graph: Graph):
        order = dyn_graph.widget_order_for_node("DynNode", ["p", "beta", "slow", 50, True, 0, "fixed"])
        assert order == [
            "prompt",
            "model",
            "model.mode",
            "model.mode.steps",
            "model.mode.refine",
            "seed",
            "control_after_generate",
        ]

    def test_unknown_selector_expands_nothing(self, dyn_graph: Graph):
        order = dyn_graph.widget_order_for_node("DynNode", ["p", "gone", 0, "fixed"])
        assert order == ["prompt", "model", "seed", "control_after_generate"]

    def test_nested_selector_change_rebuilds_inner_roster(self, dyn_graph: Graph):
        wf = {"nodes": [{"id": 1, "type": "DynNode", "widgets_values": ["p", "beta", "fast", 4, 7, "fixed"]}]}
        out, warnings = dyn_graph.apply_slots(wf, {"1.model.mode": "slow"})
        assert [w["code"] for w in warnings] == ["dynamic_combo_roster_rebuilt"]
        # fast's [steps=4] roster is replaced by slow's defaults [steps=50, refine=True];
        # the trailing seed + control marker stay aligned.
        assert out["nodes"][0]["widgets_values"] == ["p", "beta", "slow", 50, True, 7, "fixed"]

    def test_outer_selector_change_replaces_nested_span(self, dyn_graph: Graph):
        wf = {"nodes": [{"id": 1, "type": "DynNode", "widgets_values": ["p", "beta", "slow", 50, True, 7, "fixed"]}]}
        out, warnings = dyn_graph.apply_slots(wf, {"1.model": "alpha"})
        assert [w["code"] for w in warnings] == ["dynamic_combo_roster_rebuilt"]
        # the whole nested span (mode, mode.steps, mode.refine) is replaced by
        # alpha's defaults (size first-enum, width default).
        assert out["nodes"][0]["widgets_values"] == ["p", "alpha", "S", 512, 7, "fixed"]

    def test_outer_selector_change_normalizes_nested_numeric_default(self):
        info = _dynamic_combo_object_info()
        model_options = info["DynNode"]["input"]["required"]["model"][1]["options"]
        mode = model_options[1]["inputs"]["required"]["mode"][1]
        mode["default"] = 2.0
        mode["options"][0]["key"] = 1
        mode["options"][1]["key"] = 2
        graph = Graph.from_object_info(info)
        wf = {"nodes": [{"id": 1, "type": "DynNode", "widgets_values": ["p", "alpha", "S", 512, 7, "fixed"]}]}

        out, warnings = graph.apply_slots(wf, {"1.model": "beta"})

        assert [warning["code"] for warning in warnings] == ["dynamic_combo_roster_rebuilt"]
        assert out["nodes"][0]["widgets_values"] == ["p", "beta", 2, 50, True, 7, "fixed"]


def _dynamic_combo_implicit_seed_object_info() -> dict:
    """A COMFY_DYNAMICCOMBO_V3 option whose sub-input is an implicit
    seed/noise_seed INT — the frontend's ``useIntWidget`` composable
    companions it with a control_after_generate marker even without the
    schema's ``control_after_generate`` flag (mirrors
    ``workflow_to_api._has_control_after_generate_companion``)."""
    return {
        "SeedComboNode": {
            "input": {
                "required": {
                    "mode": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {"options": [{"key": "a", "inputs": {"required": {"seed": ["INT", {"default": 0}]}}}]},
                    ],
                },
            },
            "input_order": {"required": ["mode"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "category": "test",
            "display_name": "SeedComboNode",
            "python_module": "nodes",
        }
    }


def _prefixed_dynamic_combo_object_info() -> dict:
    """Same as above but with a leading widget, so the combo's selector sits
    at a non-zero positional index — needed to exercise padding-before-write."""
    info = _dynamic_combo_implicit_seed_object_info()
    info["PrefixedDynNode"] = info.pop("SeedComboNode")
    info["PrefixedDynNode"]["display_name"] = "PrefixedDynNode"
    info["PrefixedDynNode"]["input"]["required"] = {
        "prefix": ["STRING", {"default": ""}],
        **info["PrefixedDynNode"]["input"]["required"],
    }
    info["PrefixedDynNode"]["input_order"] = {"required": ["prefix", "mode"]}
    return info


class TestDynamicComboImplicitControlAfterGenerate:
    """An unflagged sub-input seed gets NO control_after_generate marker: the
    frontend names it ``mode.seed``, so ``useIntWidget``'s exact
    ``seed``/``noise_seed`` rule never matches (saved TextGenerate templates
    carry no marker after ``sampling_mode.seed``)."""

    @pytest.fixture
    def seed_graph(self) -> Graph:
        return Graph.from_object_info(_dynamic_combo_implicit_seed_object_info())

    def test_value_aware_order_has_no_implicit_sub_marker(self, seed_graph: Graph):
        order = seed_graph.widget_order_for_node("SeedComboNode", ["a", 0])
        assert order == ["mode", "mode.seed"]

    def test_roster_rebuild_writes_no_implicit_sub_marker(self, seed_graph: Graph):
        wf = {"nodes": [{"id": 1, "type": "SeedComboNode", "widgets_values": [None]}]}
        out, warnings = seed_graph.apply_slots(wf, {"1.mode": "a"})
        assert [w["code"] for w in warnings] == ["dynamic_combo_roster_rebuilt"]
        assert out["nodes"][0]["widgets_values"] == ["a", 0]

    def test_roster_rebuild_respects_extend_false(self):
        graph = Graph.from_object_info(_prefixed_dynamic_combo_object_info())
        node = {"id": 1, "type": "PrefixedDynNode", "widgets_values": []}
        with pytest.raises(ValueError, match="out of range"):
            _write_widget(node, "mode", "a", graph, extend=False)

    def test_selector_write_pads_earlier_widgets_with_frontend_defaults(self):
        info = {
            "PaddedSelector": {
                "input": {
                    "required": {
                        "seed": ["INT", {"default": 0, "control_after_generate": True}],
                        "cfg": ["FLOAT", {"default": 8.0}],
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "default": "a",
                                "options": [
                                    {"key": "a", "inputs": {"required": {}}},
                                    {"key": "b", "inputs": {"required": {"size": ["INT", {"default": 512}]}}},
                                ],
                            },
                        ],
                    }
                },
                "input_order": {"required": ["seed", "cfg", "model"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            }
        }
        graph = Graph.from_object_info(info)
        node = {"id": 1, "type": "PaddedSelector", "widgets_values": []}

        _write_widget(node, "model", "b", graph, extend=True)

        assert node["widgets_values"] == [0, "fixed", 8.0, "b", 512]

    def test_writing_subwidget_materializes_a_missing_selector_default(self):
        info = _dynamic_combo_implicit_seed_object_info()
        info["SeedComboNode"]["input"]["required"]["mode"][1]["default"] = "a"
        seed_graph = Graph.from_object_info(info)
        node = {"id": 1, "type": "SeedComboNode", "widgets_values": []}

        _write_widget(node, "mode.seed", 42, seed_graph, extend=True)

        assert node["widgets_values"] == ["a", 42]
        assert seed_graph.widget_order_for_node("SeedComboNode", node["widgets_values"]) == ["mode", "mode.seed"]

    def test_writing_nested_subwidget_materializes_every_missing_selector(self):
        info = _dynamic_combo_object_info()
        beta_inputs = info["DynNode"]["input"]["required"]["model"][1]["options"][1]["inputs"]["required"]
        beta_inputs["mode"][1]["default"] = "fast"
        dyn_graph = Graph.from_object_info(info)
        node = {"id": 1, "type": "DynNode", "widgets_values": ["prompt", "beta"]}

        _write_widget(node, "model.mode.steps", 77, dyn_graph, extend=True)

        assert node["widgets_values"][:4] == ["prompt", "beta", "fast", 77]

    def test_padding_keeps_an_earlier_no_default_selector_absent(self):
        info = {
            "TwoDynNode": {
                "input": {
                    "required": {
                        "a": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {
                                        "key": "a1",
                                        "inputs": {"required": {"p": ["INT", {"default": 1}]}},
                                    }
                                ]
                            },
                        ],
                        "b": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "default": "b1",
                                "options": [
                                    {
                                        "key": "b1",
                                        "inputs": {"required": {"q": ["INT", {"default": 2}]}},
                                    }
                                ],
                            },
                        ],
                    }
                },
                "input_order": {"required": ["a", "b"]},
                "output": ["IMAGE"],
                "output_name": ["IMAGE"],
                "python_module": "nodes",
            }
        }
        graph = Graph.from_object_info(info)
        node = {"id": 1, "type": "TwoDynNode", "widgets_values": []}

        _write_widget(node, "b.q", 7, graph, extend=True)

        assert node["widgets_values"] == [None, "b1", 7]
        assert graph.widget_order_for_node("TwoDynNode", node["widgets_values"]) == ["a", "b", "b.q"]

    def test_padding_materializes_control_markers_and_plain_defaults(self):
        info = {
            "Node": {
                "input": {
                    "required": {
                        "seed": ["INT", {"default": 0, "control_after_generate": True}],
                        "cfg": ["FLOAT", {"default": 8.0}],
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "default": "a",
                                "options": [
                                    {
                                        "key": "a",
                                        "inputs": {"required": {"x": ["INT", {"default": 1}]}},
                                    }
                                ],
                            },
                        ],
                    }
                },
                "input_order": {"required": ["seed", "cfg", "model"]},
                "output": [],
                "output_name": [],
                "python_module": "nodes",
            }
        }
        graph = Graph.from_object_info(info)
        node = {"id": 1, "type": "Node", "widgets_values": []}

        _write_widget(node, "model.x", 9, graph, extend=True)

        assert node["widgets_values"] == [0, "fixed", 8.0, "a", 9]

    def test_final_padding_materializes_truncated_dynamic_subwidget_defaults(self):
        graph = Graph.from_object_info(_dynamic_combo_object_info())
        node = {"id": 1, "type": "DynNode", "widgets_values": ["prompt", "alpha"]}

        _write_widget(node, "model.width", 9, graph, extend=True)

        assert node["widgets_values"][:4] == ["prompt", "alpha", "S", 9]

    def test_many_missing_sibling_selectors_are_not_limited_by_nesting_cap(self):
        inputs = {
            f"selector_{index}": [
                "COMFY_DYNAMICCOMBO_V3",
                {
                    "default": "a",
                    "options": [
                        {
                            "key": "a",
                            "inputs": {"required": {"x": ["INT", {"default": index}]}},
                        }
                    ],
                },
            ]
            for index in range(_MAX_DYNAMIC_COMBO_DEPTH + 2)
        }
        info = {
            "ManySelectors": {
                "input": {"required": inputs},
                "input_order": {"required": list(inputs)},
                "output": [],
                "output_name": [],
                "python_module": "nodes",
            }
        }
        graph = Graph.from_object_info(info)
        node = {"id": 1, "type": "ManySelectors", "widgets_values": []}
        target = f"selector_{_MAX_DYNAMIC_COMBO_DEPTH + 1}.x"

        _write_widget(node, target, 99, graph, extend=True)

        assert node["widgets_values"][-2:] == ["a", 99]

    def test_layout_and_server_validation_share_python_key_equality(self):
        info = {
            "BoolKeys": {
                "input": {
                    "required": {
                        "mode": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": 1, "inputs": {"required": {"number": ["INT", {"default": 1}]}}},
                                    {"key": True, "inputs": {"required": {"boolean": ["INT", {"default": 2}]}}},
                                ]
                            },
                        ]
                    }
                },
                "input_order": {"required": ["mode"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            }
        }
        graph = Graph.from_object_info(info)

        assert graph.widget_order_for_node("BoolKeys", [True, 2]) == ["mode", "mode.number"]
        result = graph.validate_workflow({"1": {"class_type": "BoolKeys", "inputs": {"mode": True, "mode.number": 2}}})
        assert result["valid"] is True, result["errors"]
        assert not [warning for warning in result["warnings"] if warning["code"] == "unknown_input"]


# ===========================================================================
# TestTraversal
# ===========================================================================


class TestTraversal:
    """Tests upstream, downstream, find_paths, exact_paths."""

    def test_upstream_ksampler(self, graph: Graph):
        ups = graph.upstream("KSampler")
        ids = {m.id for m in ups}
        assert "CheckpointLoaderSimple" in ids  # produces MODEL
        assert "CLIPTextEncode" in ids  # produces CONDITIONING
        assert "EmptyLatentImage" in ids  # produces LATENT

    def test_downstream_checkpoint(self, graph: Graph):
        downs = graph.downstream("CheckpointLoaderSimple")
        ids = {m.id for m in downs}
        assert "KSampler" in ids  # accepts MODEL
        assert "CLIPTextEncode" in ids  # accepts CLIP
        assert "VAEDecode" in ids  # accepts VAE

    def test_upstream_unknown_returns_empty(self, graph: Graph):
        assert graph.upstream("Ghost") == []

    def test_downstream_unknown_returns_empty(self, graph: Graph):
        assert graph.downstream("Ghost") == []

    def test_find_paths_model_to_image(self, graph: Graph):
        paths = graph.find_paths("MODEL", "IMAGE")
        assert len(paths) >= 1
        # Every path should go from MODEL to IMAGE
        for p in paths:
            assert p["from"] == "MODEL"
            assert p["to"] == "IMAGE"

    def test_exact_paths_model_to_image(self, graph: Graph):
        paths = graph.exact_paths("MODEL", "IMAGE")
        assert len(paths) >= 1
        for p in paths:
            assert p["from"] == "MODEL"
            assert p["to"] == "IMAGE"
            # Each step's node should exist in the graph
            for step in p["steps"]:
                assert graph.node(step["node"]) is not None

    def test_find_paths_same_type_is_searched_not_declined(self, graph: Graph):
        """Same-type queries used to be refused outright; they are now walked
        like any other. This small catalog happens to hold no route back to
        MODEL — nothing here consumes MODEL and emits it — so the empty result
        is a fact about the catalog rather than an abstention. The catalog that
        *does* carry one (`LoraLoaderModelOnly`) is the `graph_path` fixture,
        pinned by `test_same_type_query_finds_the_route` below.
        """
        assert graph.find_paths("MODEL", "MODEL") == []
        result = graph.search_paths("MODEL", "MODEL", exact=False, max_depth=4)
        assert result["paths"] == []
        assert result["not_searched"] is False
        assert result["not_searched_reason"] is None

    def test_find_paths_unreachable_returns_empty(self, graph: Graph):
        # No node consumes IMAGE and produces MODEL in this fixture
        assert graph.find_paths("IMAGE", "MODEL") == []


# ===========================================================================
# TestPathConstraints
# ===========================================================================


def _node_chain(path: dict) -> tuple[str, ...]:
    return tuple(s["node"] for s in path["steps"])


class TestPathConstraints:
    """`nodes path` used to enumerate anything that *produced* the target type,
    ignoring the source type entirely: `AUDIO -> IMAGE` returned the same rows
    as `MODEL -> IMAGE`, every step carried an empty `input_type`, and the
    result was still labelled exact. These pin the source constraint, the depth
    bound, and the honesty of the exhaustiveness claim.
    """

    def test_unreachable_source_type_returns_no_paths(self, graph_path: Graph):
        # In THIS fixture AUDIO is consumed (SaveAudio, PreviewAudio) but never
        # routed to IMAGE, so the correct answer is the empty set — not MODEL's
        # rows. The emptiness is a fact about the catalog, never a hard-coded
        # denial; the next test is the falsifier that pins that distinction.
        assert graph_path.exact_paths("AUDIO", "IMAGE", max_depth=6) == []
        assert graph_path.find_paths("AUDIO", "IMAGE", max_depth=6) == []

    def test_real_audio_to_image_route_is_found_when_the_catalog_has_one(self, graph_path: Graph):
        """`AUDIO -> IMAGE` is NOT inherently impossible, and this walker must
        never treat it that way.

        Current ComfyUI ships `VAEEncodeAudio` (AUDIO + VAE -> LATENT), which
        reaches IMAGE through the ordinary `VAEDecode` hop. Add that real node
        to the catalog and the route has to appear — with the VAE it also needs
        reported as support rather than silently assumed.
        """
        info = copy.deepcopy(graph_path.object_info)
        # Faithful to comfy_extras/nodes_audio.py::VAEEncodeAudio.
        info["VAEEncodeAudio"] = {
            "input": {"required": {"audio": ["AUDIO", {}], "vae": ["VAE", {}]}},
            "input_order": {"required": ["audio", "vae"]},
            "output": ["LATENT"],
            "output_is_list": [False],
            "output_name": ["LATENT"],
            "name": "VAEEncodeAudio",
            "display_name": "VAE Encode Audio",
            "description": "",
            "category": "model/latent",
            "python_module": "comfy_extras.nodes_audio",
            "output_node": False,
            "search_aliases": ["audio to latent"],
        }
        graph = Graph.from_object_info(info)

        paths = graph.exact_paths("AUDIO", "IMAGE", max_depth=6)
        chains = {_node_chain(p) for p in paths}
        assert ("VAEEncodeAudio", "VAEDecode") in chains
        assert ("VAEEncodeAudio", "VAEDecodeTiled") in chains
        # Every hop is a declared link of the type it claims to consume.
        for p in paths:
            assert p["steps"][0]["input_type"] == "AUDIO"
            assert graph.node("VAEEncodeAudio").has_input("AUDIO")
        # The VAE that VAEEncodeAudio also needs is surfaced, not assumed away.
        route = next(p for p in paths if _node_chain(p) == ("VAEEncodeAudio", "VAEDecode"))
        assert "VAE" in {s["type"] for s in route["support"]}

    def test_unknown_source_type_returns_no_paths(self, graph_path: Graph):
        assert graph_path.exact_paths("NOT_A_TYPE", "IMAGE", max_depth=6) == []

    def test_source_type_changes_the_answer(self, graph_path: Graph):
        model = graph_path.exact_paths("MODEL", "IMAGE", max_depth=6)
        audio = graph_path.exact_paths("AUDIO", "IMAGE", max_depth=6)
        assert model, "MODEL -> IMAGE should still route through the sampler"
        assert model != audio

    def test_first_step_consumes_the_declared_source_type(self, graph_path: Graph):
        for from_type in ("MODEL", "LATENT", "CLIP", "CONDITIONING"):
            for p in graph_path.exact_paths(from_type, "IMAGE", max_depth=6):
                first = p["steps"][0]
                assert first["input_type"] == from_type
                assert graph_path.node(first["node"]).has_input(from_type)

    def test_every_step_declares_a_link_input_of_its_from_type(self, graph_path: Graph):
        for p in graph_path.exact_paths("CLIP", "IMAGE", max_depth=6):
            previous_out = "CLIP"
            for step in p["steps"]:
                node = graph_path.node(step["node"])
                assert step["input_type"] == previous_out
                assert step["input_type"], "every step reports the type it consumes"
                assert node.has_input(step["input_type"])
                assert node.has_output(step["output_type"])
                previous_out = step["output_type"]

    def test_widget_named_model_is_not_a_model_input(self, graph_path: Graph):
        """ByteDanceImageNode produces IMAGE and has a *widget* named `model`
        (a COMBO of API ids) — never a MODEL link input, so it is not a routing
        step for MODEL, nor for any other type."""
        bytedance = graph_path.node("ByteDanceImageNode")
        assert bytedance.has_output("IMAGE")
        assert bytedance.input_link_types() == []
        for from_type in ("MODEL", "AUDIO", "CLIP", "LATENT"):
            for p in graph_path.exact_paths(from_type, "IMAGE", max_depth=6):
                assert "ByteDanceImageNode" not in _node_chain(p)

    def test_max_depth_bounds_path_length(self, graph_path: Graph):
        for depth in range(1, 7):
            for p in graph_path.exact_paths("CLIP", "IMAGE", max_depth=depth):
                assert len(p["steps"]) <= depth

    def test_shallower_depth_is_a_subset(self, graph_path: Graph):
        deep = {_node_chain(p) for p in graph_path.exact_paths("CLIP", "IMAGE", max_depth=6)}
        assert deep
        for depth in range(1, 6):
            shallow = {_node_chain(p) for p in graph_path.exact_paths("CLIP", "IMAGE", max_depth=depth)}
            assert shallow <= deep
        # The reported case: depth 1 is a *strict* subset of depth 4.
        shallow = {_node_chain(p) for p in graph_path.exact_paths("MODEL", "IMAGE", max_depth=1)}
        deep = {_node_chain(p) for p in graph_path.exact_paths("MODEL", "IMAGE", max_depth=4)}
        assert shallow < deep

    def test_support_nodes_cover_the_other_required_inputs(self, graph_path: Graph):
        (path,) = [p for p in graph_path.exact_paths("MODEL", "IMAGE", max_depth=6) if "VAEDecode" in _node_chain(p)]
        support = {s["type"]: s["node"] for s in path["support"]}
        # KSampler needs conditioning + an initial latent, VAEDecode needs a VAE
        assert support["CONDITIONING"] == "CLIPTextEncode"
        assert support["LATENT"] == "EmptyLatentImage"
        assert support["VAE"] == "CheckpointLoaderSimple"
        # …and the routed type itself is never listed as support.
        assert "MODEL" not in support

    def test_free_types_excludes_types_nothing_can_produce(self, graph_path: Graph):
        free = graph_path.free_types()
        assert {"MODEL", "LATENT", "IMAGE", "AUDIO"} <= free
        assert "NOT_A_TYPE" not in free

    def test_exhausted_search_reports_no_truncation(self, graph_path: Graph):
        result = graph_path.search_paths("AUDIO", "IMAGE", max_depth=6)
        assert result["paths"] == []
        assert result["truncated"] is False
        assert result["depth_limited"] is False
        assert result["collapsed"] is False

    def test_collapsed_alternate_routes_are_reported(self, graph_path: Graph):
        """The walk explores each intermediate state once, so a second node
        offering the same hop is not re-expanded and the chains through it are
        never printed. That is a real gap in the *listing*, so it has to be
        reported — silently returning a subset while claiming exactness is the
        bug this ticket is about, one level down.
        """
        info = copy.deepcopy(graph_path.object_info)
        # A second MODEL -> LATENT sampler: a genuine alternate first hop.
        info["KSamplerAdvanced"] = copy.deepcopy(info["KSampler"])
        info["KSamplerAdvanced"]["name"] = "KSamplerAdvanced"
        graph = Graph.from_object_info(info)

        result = graph.search_paths("MODEL", "IMAGE", max_depth=3)
        chains = {_node_chain(p) for p in result["paths"]}
        # Both decoders are reported off the surviving sampler...
        assert chains == {("KSampler", "VAEDecode"), ("KSampler", "VAEDecodeTiled")}
        # ...but KSamplerAdvanced's equally valid routes are not, so the result
        # must not be advertised as the complete set.
        assert result["collapsed"] is True
        assert result["truncated"] is False
        assert result["depth_limited"] is False

    def test_max_paths_is_reported_as_truncation(self, graph_path: Graph):
        full = graph_path.search_paths("LATENT", "IMAGE", max_depth=6)
        assert len(full["paths"]) > 1 and full["truncated"] is False
        capped = graph_path.search_paths("LATENT", "IMAGE", max_depth=6, max_paths=1)
        assert len(capped["paths"]) == 1
        assert capped["truncated"] is True
        assert capped["truncated_by"] == "max_paths"

    def test_depth_cut_is_reported(self, graph_path: Graph):
        result = graph_path.search_paths("MODEL", "IMAGE", max_depth=1)
        assert result["paths"] == []
        assert result["depth_limited"] is True

    def test_state_budget_is_reported_as_truncation(self, graph_path: Graph):
        result = graph_path.search_paths("CLIP", "IMAGE", max_depth=6, max_states=1)
        assert result["truncated"] is True
        assert result["truncated_by"] == "max_states"

    def test_degenerate_bounds_return_nothing(self, graph_path: Graph):
        # `MODEL -> MODEL` used to sit here as a third degenerate case. It is no
        # longer degenerate — a same-type query is a real question with a real
        # answer (see `test_same_type_query_finds_the_route`), so only the
        # bounds no path can satisfy remain.
        assert graph_path.search_paths("MODEL", "IMAGE", max_depth=0)["paths"] == []
        assert graph_path.search_paths("MODEL", "IMAGE", max_paths=0)["paths"] == []

    @pytest.mark.parametrize(
        ("kwargs", "reason"),
        [
            ({"from_type": "MODEL", "to_type": "IMAGE", "max_depth": 0}, "degenerate_bounds"),
            ({"from_type": "MODEL", "to_type": "IMAGE", "max_paths": 0}, "degenerate_bounds"),
        ],
    )
    def test_declined_queries_declare_the_abstention(self, graph_path: Graph, kwargs, reason):
        """The query shapes the walk refuses return an empty result. An empty
        result with every limit flag false is this module's proof that no path
        exists, so a refusal that stayed silent would forge that proof. Each
        one says so instead.
        """
        from_type = kwargs.pop("from_type")
        to_type = kwargs.pop("to_type")
        result = graph_path.search_paths(from_type, to_type, **kwargs)
        assert result["paths"] == []
        assert result["not_searched"] is True
        assert result["not_searched_reason"] == reason
        # No limit flag is set — which is exactly why the abstention needs its
        # own signal rather than being inferred from the others.
        assert result["truncated"] is False
        assert result["depth_limited"] is False
        assert result["collapsed"] is False

    def test_same_type_query_finds_the_route(self, graph_path: Graph):
        """`LoraLoaderModelOnly` in the fixture takes a MODEL link input and
        emits MODEL, so `MODEL -> MODEL` is genuinely routable — and is now
        answered rather than declined. The walker used to refuse the query
        outright and report the empty result as an abstention; the no-op rule
        (`out_t == cur_type`) no longer drops the hop that answers it.
        """
        lora = graph_path.node("LoraLoaderModelOnly")
        assert lora is not None and "MODEL" in lora.output_types()
        assert lora.has_input("MODEL")

        result = graph_path.search_paths("MODEL", "MODEL")
        assert ("LoraLoaderModelOnly",) in {_node_chain(p) for p in result["paths"]}
        # A real walk, not an abstention — and the one-step route is a genuine
        # MODEL-in/MODEL-out hop, not a mislabelled edge.
        assert result["not_searched"] is False
        assert result["not_searched_reason"] is None
        one_step = next(p for p in result["paths"] if _node_chain(p) == ("LoraLoaderModelOnly",))
        assert one_step["from"] == "MODEL" and one_step["to"] == "MODEL"
        assert one_step["steps"] == [{"node": "LoraLoaderModelOnly", "input_type": "MODEL", "output_type": "MODEL"}]

    def test_no_op_hops_are_still_dropped(self, graph_path: Graph):
        """The exemption is scoped to the hop that answers a same-type query,
        and to nothing else — a step that hands back the type it consumed is
        still a no-op everywhere it is not the terminal step.

        For a FROM != TO query that means *no* step may do it at all: a step
        whose output equals the target ends the path, so a no-op-looking step
        requires the incoming type to already be the target, which only the
        first frontier item can satisfy.
        """
        for from_type in ("MODEL", "LATENT", "CLIP", "CONDITIONING"):
            for p in graph_path.exact_paths(from_type, "IMAGE", max_depth=6):
                assert all(s["input_type"] != s["output_type"] for s in p["steps"]), (
                    f"no-op hop in {from_type} -> IMAGE via {_node_chain(p)}"
                )
        # And within a same-type query it is the terminal hop only.
        same_type = graph_path.exact_paths("MODEL", "MODEL", max_depth=6)
        assert same_type, "fixture must offer at least one MODEL -> MODEL route"
        for p in same_type:
            for i, step in enumerate(p["steps"]):
                if step["input_type"] == step["output_type"]:
                    assert i == len(p["steps"]) - 1, f"no-op mid-path in {_node_chain(p)}"
                    assert step["output_type"] == "MODEL"

    def test_completed_walks_are_not_marked_as_declined(self, graph_path: Graph):
        """The abstention flag must stay off for searches that actually ran,
        whether they found routes or genuinely exhausted the space."""
        found = graph_path.search_paths("MODEL", "IMAGE", max_depth=4)
        assert found["paths"] and found["not_searched"] is False
        empty = graph_path.search_paths("AUDIO", "IMAGE", max_depth=6)
        assert empty["paths"] == [] and empty["not_searched"] is False
        assert empty["not_searched_reason"] is None


# ===========================================================================
# TestValidateWorkflow
# ===========================================================================


class TestValidateWorkflow:
    """Tests graph.validate_workflow(api_workflow)."""

    @staticmethod
    def _errors_excluding_no_outputs(result: dict) -> list[dict]:
        """Errors other than the workflow-level no-outputs check — for
        single-node fixtures that (deliberately) carry no output node."""
        return [e for e in result["errors"] if e.get("code") != "prompt_no_outputs"]

    def _valid_workflow(self) -> dict:
        # A complete, server-valid pipeline: every required input present and a
        # SaveImage output node (so it passes the required-presence and
        # no-outputs checks, not just the edge/shape checks).
        return {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "sd_xl_base.safetensors"},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["1", 1], "text": "positive prompt"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["1", 1], "text": "negative prompt"},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 512, "height": 512, "batch_size": 1},
            },
            "2": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["3", 0],
                    "negative": ["4", 0],
                    "latent_image": ["5", 0],
                    "seed": 42,
                    "steps": 20,
                    "cfg": 8.0,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            "6": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["2", 0], "vae": ["1", 2]},
            },
            "7": {
                "class_type": "SaveImage",
                "inputs": {"images": ["6", 0], "filename_prefix": "out"},
            },
        }

    def test_valid_workflow(self, graph: Graph):
        result = graph.validate_workflow(self._valid_workflow())
        assert result["valid"] is True
        assert result["errors"] == []

    def test_dict_key_without_class_type_errors(self, graph: Graph):
        """A dict key with no class_type is a REJECT, not a stray annotation.

        This asserted a warning and a valid verdict until the server was asked:
        it answers 400 `missing_node_type` ("Node 'ID #notanode' has no
        class_type") for exactly this workflow, whether or not an output
        reaches the key. A non-dict value is still only a warning — see
        test_non_dict_node_value_warns, which the server 500s on (its own bug).
        """
        wf = {**self._valid_workflow(), "notanode": {"title": "My Workflow"}}
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "missing_class_type"]
        assert len(missing) == 1
        assert missing[0]["node_id"] == "notanode"

    def test_meta_provenance_key_is_not_warned(self, graph: Graph):
        """`_meta` is the compose/run provenance block (stripped before submit),
        not a stray key — validating composed output must not nag about it."""
        wf = {"_meta": {"schema": "compose/1", "blueprint": "blueprints/x.yaml"}, **self._valid_workflow()}
        result = graph.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        assert [w for w in result["warnings"] if w["node_id"] == "_meta"] == []

    def test_non_dict_node_value_warns(self, graph: Graph):
        """A string value for a key should warn, not crash."""
        wf = {**self._valid_workflow(), "_comment": "this is a comment"}
        result = graph.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        non_node = [w for w in result["warnings"] if w["code"] == "non_node_key"]
        assert len(non_node) == 1
        assert non_node[0]["node_id"] == "_comment"

    def test_unknown_class_type(self, graph: Graph):
        wf = {"1": {"class_type": "KSamper", "inputs": {}}}
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        err = result["errors"][0]
        assert err["code"] == "unknown_class_type"
        assert "KSampler" in err["suggestions"]

    def test_shape_mismatch_string_for_int(self, graph: Graph):
        wf = {
            "1": {
                "class_type": "KSampler",
                "inputs": {"seed": "hello"},
            },
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "shape_mismatch"]
        assert len(errs) == 1
        assert errs[0]["field"] == "seed"

    def test_shape_mismatch_bool_for_int(self, graph: Graph):
        wf = {
            "1": {
                "class_type": "KSampler",
                "inputs": {"seed": True},
            },
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "shape_mismatch"]
        assert len(errs) == 1
        assert errs[0]["field"] == "seed"

    def test_unknown_enum_value(self, graph: Graph):
        wf = {
            "1": {
                "class_type": "KSampler",
                "inputs": {"sampler_name": "nonexistent_sampler"},
            },
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "unknown_enum_value"]
        assert len(errs) == 1
        assert isinstance(errs[0]["suggestions"], list)
        assert "euler" in errs[0]["suggestions"]

    def test_valid_edges_pass(self, graph: Graph):
        """Well-wired edges don't produce errors."""
        result = graph.validate_workflow(self._valid_workflow())
        assert result["valid"] is True
        assert result["errors"] == []

    def test_dangling_edge(self, graph: Graph):
        """Edge to a node that doesn't exist in the workflow."""
        wf = {
            "1": {
                "class_type": "KSampler",
                "inputs": {"model": ["99", 0]},
            },
            # Reachable from an output, so the server would validate it: an
            # unreachable node is pruned and its edges are advisory.
            "2": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0], "vae": ["99", 2]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "dangling_edge" and e["node_id"] == "1"]
        assert len(errs) == 1
        assert "99" in errs[0]["message"]

    def test_output_index_out_of_range(self, graph: Graph):
        """Edge references an output index that doesn't exist."""
        wf = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "sd_xl_base.safetensors"},
            },
            "2": {
                "class_type": "KSampler",
                # CheckpointLoaderSimple has 3 outputs (0=MODEL, 1=CLIP, 2=VAE)
                # Index 5 is out of range
                "inputs": {"model": ["1", 5]},
            },
            "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["1", 2]}},
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "output_index_out_of_range"]
        assert len(errs) == 1
        assert "3 output" in errs[0]["message"]

    def test_edge_type_mismatch(self, graph: Graph):
        """Edge connects wrong type: CLIP fed into a MODEL input.

        A hard ERROR on a node the server will run: `validate_prompt` rejects
        the same graph with `return_type_mismatch` ("Return type mismatch
        between linked nodes"), so reporting it as a warning produced an
        `ok:true, valid:true` envelope for a prompt that cannot run."""
        wf = self._valid_workflow()
        # Output index 1 is CLIP, but the model input expects MODEL. Node "2"
        # feeds SaveImage, so the server validates it.
        wf["2"]["inputs"]["model"] = ["1", 1]
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "edge_type_mismatch"]
        assert len(errs) == 1
        assert errs[0]["node_id"] == "2"
        assert errs[0]["field"] == "model"
        assert "CLIP" in errs[0]["message"]
        assert "MODEL" in errs[0]["message"]
        assert [w for w in result["warnings"] if w["code"] == "edge_type_mismatch"] == []

    def test_edge_type_mismatch_on_pruned_node_stays_a_warning(self, graph: Graph):
        """The same mismatch on a node that reaches no output stays advisory.

        The server prunes such a node and never validates it (execution.py), so
        hard-rejecting here would refuse a prompt the server would run — the
        same reachability gate `required_input_missing` and `below_min` use."""
        wf = self._valid_workflow()
        # A second KSampler wired to nothing downstream: mis-wired the identical
        # way, but unreachable from SaveImage.
        wf["20"] = {
            "class_type": "KSampler",
            "inputs": {
                **wf["2"]["inputs"],
                "model": ["1", 1],  # CLIP into MODEL
            },
        }
        result = graph.validate_workflow(wf)
        assert [e for e in result["errors"] if e["code"] == "edge_type_mismatch"] == []
        warns = [w for w in result["warnings"] if w["code"] == "edge_type_mismatch"]
        assert [w["node_id"] for w in warns] == ["20"]
        assert result["valid"] is True, result["errors"]

    def test_int_valued_combo_accepts_int(self, graph: Graph):
        """Server combos can be int-valued (LTXV duration/fps). An int value
        must not be rejected as a shape mismatch."""
        wf = {
            "1": {
                "class_type": "LtxvApiTextToVideo",
                "inputs": {"prompt": "a boat", "duration": 8, "fps": 25, "resolution": "1920x1080"},
            },
        }
        result = graph.validate_workflow(wf)
        # This single-node fixture has no output node, so the only error is the
        # workflow-level no-outputs one; the int-valued combo itself is clean.
        assert self._errors_excluding_no_outputs(result) == []

    def test_int_valued_combo_unknown_option_is_enum_error(self, graph: Graph):
        """An int outside the combo's options is an unknown_enum_value (same as
        a bad string combo) — caught by membership, not mislabeled as a shape
        mismatch."""
        wf = {
            "1": {
                "class_type": "LtxvApiTextToVideo",
                "inputs": {"prompt": "a boat", "duration": 7, "fps": 25, "resolution": "1920x1080"},
            },
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        # 7 is not in [6, 8, 10, 12]; it's an enum error, not a shape error.
        errs = [e for e in result["errors"] if e.get("field") == "duration"]
        assert len(errs) == 1
        assert errs[0]["code"] == "unknown_enum_value"

    def test_combo_rejects_wrong_shape(self, graph: Graph):
        """A list/dict for a COMBO is still a hard shape mismatch."""
        wf = {
            "1": {
                "class_type": "LtxvApiTextToVideo",
                "inputs": {"prompt": "x", "duration": {"bad": 1}, "fps": 25, "resolution": "1920x1080"},
            },
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "shape_mismatch"]
        assert any(e["field"] == "duration" for e in errs)

    def test_dict_form_combo_keeps_options(self, graph: Graph):
        """Dict-form COMBO specs (["COMBO", {"options": [...]}]) must retain
        their enum so unknown values are caught — the partner-node case."""
        m = graph._nodes["LtxvApiTextToVideo"]
        resolution = next(p for p in m.inputs if p.name == "resolution")
        assert resolution.enum_values == ["1920x1080", "2560x1440"]

        wf = {
            "1": {
                "class_type": "LtxvApiTextToVideo",
                "inputs": {"prompt": "x", "duration": 8, "fps": 25, "resolution": "640x480"},
            },
        }
        result = graph.validate_workflow(wf)
        errs = [e for e in result["errors"] if e["code"] == "unknown_enum_value"]
        assert any(e["field"] == "resolution" for e in errs)

    def test_int_combo_preserves_int_type(self, graph: Graph):
        """object_info int-valued combos must keep their int type so `nodes show`
        tells the truth and agents pass 8 (not "8") — the cloud rejects the
        string form (the Sora-2 `duration` bug)."""
        m = graph._nodes["LtxvApiTextToVideo"]
        duration = next(p for p in m.inputs if p.name == "duration")
        assert duration.enum_values == [6, 8, 10, 12]
        assert all(isinstance(v, int) for v in duration.enum_values)

    def test_enum_error_carries_full_valid_options(self, graph: Graph):
        """A rejection must surface the FULL valid list (typed), not a truncated
        preview — so an agent can pick a real value instead of guessing."""
        wf = {
            "1": {
                "class_type": "LtxvApiTextToVideo",
                "inputs": {"prompt": "x", "duration": 7, "fps": 25, "resolution": "1920x1080"},
            },
        }
        result = graph.validate_workflow(wf)
        err = next(e for e in result["errors"] if e["field"] == "duration")
        assert err["valid_options"] == [6, 8, 10, 12]

    def test_int_combo_accepts_string_form_leniently(self, graph: Graph):
        """Local validate stays lenient on type (string "8" still matches int 8)
        so it never false-warns; truthfulness comes from the displayed schema,
        not from stricter local validation."""
        wf = {
            "1": {
                "class_type": "LtxvApiTextToVideo",
                "inputs": {"prompt": "x", "duration": "8", "fps": 25, "resolution": "1920x1080"},
            },
        }
        result = graph.validate_workflow(wf)
        # Lenient on type (no combo error); the only error is the no-outputs one.
        assert self._errors_excluding_no_outputs(result) == []

    def test_wildcard_type_compatible(self, graph: Graph):
        """'*' type on either side should not trigger a mismatch."""
        # Add a wildcard node to the graph for this test
        from comfy_cli.cql.engine import Graph as G

        oi = _object_info()
        oi["Reroute"] = {
            "input": {"required": {"input": "*"}},
            "input_order": {"required": ["input"]},
            "output": ["*"],
            "output_name": ["output"],
            "category": "utils",
        }
        g = G.from_object_info(oi)
        wf = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "sd_xl_base.safetensors"},
            },
            "2": {
                "class_type": "Reroute",
                "inputs": {"input": ["1", 0]},  # MODEL into *
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {"model": ["2", 0]},  # * into MODEL
            },
        }
        result = g.validate_workflow(wf)
        edge_errs = [e for e in result["errors"] if e["code"] == "edge_type_mismatch"]
        assert edge_errs == []

    def test_multiple_edge_errors_reported(self, graph: Graph):
        """All edge errors are reported, not just the first."""
        wf = {
            "1": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["99", 0],  # dangling
                    "positive": ["98", 0],  # dangling
                    "latent_image": ["97", 0],  # dangling
                },
            },
            "2": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0], "vae": ["96", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        dangling = [e for e in result["errors"] if e["code"] == "dangling_edge" and e["node_id"] == "1"]
        assert len(dangling) == 3

    def test_below_min_error(self, graph: Graph):
        """A value below the catalog min is a hard error (the server rejects it
        with value_smaller_than_min) — was a warning previously. Node "1" is
        wired to a SaveImage output so it is server-reachable; an
        unreachable node would be pruned and the range demoted to a warning."""
        wf = {
            "1": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 0, "height": 512, "batch_size": 1},
            },
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "below_min"]
        assert len(errs) == 1
        assert errs[0]["field"] == "width"
        # The rejected value and the violated bound ride on the finding, not just the message.
        assert errs[0]["value"] == 0
        assert "bound" in errs[0]
        # No longer surfaced as a warning.
        assert "below_min" not in [w["code"] for w in result["warnings"]]

    def test_above_max_error(self, graph: Graph):
        """A value above the catalog max is a hard error (value_bigger_than_max).
        Node "1" is wired to a SaveImage output so it is server-reachable."""
        wf = {
            "1": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 999999, "height": 512, "batch_size": 1},
            },
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "above_max"]
        assert len(errs) == 1
        assert errs[0]["field"] == "width"
        assert errs[0]["value"] == 999999
        assert "bound" in errs[0]
        assert "above_max" not in [w["code"] for w in result["warnings"]]


class TestAutogrowInputs:
    """COMFY_AUTOGROW_V3 inputs (e.g. BatchImagesNode.images): the schema
    declares ONE input, the server expects autogrown slot keys
    `images.image0`, `images.image1`, … — one per connection."""

    def _loaders(self) -> dict:
        # Two IMAGE producers from the fixture catalog (VAEDecode → IMAGE).
        return {
            "10": {"class_type": "VAEDecode", "inputs": {}},
            "11": {"class_type": "VAEDecode", "inputs": {}},
        }

    def test_dotted_slots_validate_clean(self, graph: Graph):
        # A fully server-valid workflow: two IMAGE producers with all their
        # required inputs wired, autogrown into BatchImagesNode, terminating in
        # a SaveImage output node.
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base.safetensors"}},
            "2": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
            "10": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["1", 2]}},
            "11": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["1", 2]}},
            "20": {
                "class_type": "BatchImagesNode",
                "inputs": {"images.image0": ["10", 0], "images.image1": ["11", 0]},
            },
            "30": {"class_type": "SaveImage", "inputs": {"images": ["20", 0], "filename_prefix": "out"}},
        }
        result = graph.validate_workflow(wf)
        # The dotted slots must not trip type-mismatch or unknown-input noise.
        # (The bare VAEDecode loaders legitimately miss their own required
        # links — scope the check to the autogrow node.)
        errs_autogrow = [e for e in result["errors"] if e["node_id"] == "20"]
        assert errs_autogrow == [], errs_autogrow
        assert result["warnings"] == []

    def test_bare_link_wiring_errors_with_slot_hint(self, graph: Graph):
        wf = {
            **self._loaders(),
            "20": {
                "class_type": "BatchImagesNode",
                "inputs": {"images": ["10", 0]},
            },
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "autogrow_bare_input")
        assert err["node_id"] == "20"
        assert "images.image0" in err["hint"]

    def test_required_autogrow_with_no_slots_errors(self, graph: Graph):
        # BatchImagesNode "20" is wired to a SaveImage output so it is
        # server-reachable — an unreachable node would be pruned.
        wf = {
            "20": {"class_type": "BatchImagesNode", "inputs": {}},
            "30": {"class_type": "SaveImage", "inputs": {"images": ["20", 0], "filename_prefix": "out"}},
        }
        result = graph.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "autogrow_no_slots")
        assert err["node_id"] == "20"
        assert "images.image0" in err["hint"]

    def test_dangling_dotted_slot_still_checked(self, graph: Graph):
        wf = {
            "20": {
                "class_type": "BatchImagesNode",
                "inputs": {"images.image0": ["99", 0]},
            },
            # Output-reachable, so the server validates it: on a pruned node
            # the server never resolves the link and accepts the prompt.
            "21": {"class_type": "SaveImage", "inputs": {"images": ["20", 0]}},
        }
        result = graph.validate_workflow(wf)
        codes = [e["code"] for e in result["errors"]]
        assert "dangling_edge" in codes

    def test_describe_marks_autogrow(self, graph: Graph):
        desc = graph.morphism_to_dict(graph.node("BatchImagesNode"))
        images = next(i for i in desc["inputs"] if i["name"] == "images")
        assert images["autogrow"] is True
        assert "images.image0" in images["wire_as"]
        # Non-autogrow inputs don't carry the keys.
        ks = graph.morphism_to_dict(graph.node("KSampler"))
        assert all("autogrow" not in i for i in ks["inputs"])


# ===========================================================================
# TestValidateServerParity — presence, no-outputs, range = errors
# ===========================================================================


class TestValidateServerParity:
    """Validate mirrors the three server-side rejections that `validate` used to
    pass silently, against the captured sd15 catalog:
    required-input presence, the no-outputs check, and range violations."""

    def _sd15_full(self) -> dict:
        """A complete, server-valid sd15 txt2img graph (SaveImage output, every
        required input present)."""
        return {
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "a cat"}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "blurry"}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                    "seed": 42,
                    "steps": 20,
                    "cfg": 8.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "ComfyUI"}},
        }

    def test_full_workflow_is_valid(self, graph_sd15: Graph):
        """Regression guard: a KSampler with all 10 required inputs present, in a
        graph with an output node, validates clean."""
        result = graph_sd15.validate_workflow(self._sd15_full())
        assert result["valid"] is True, result["errors"]
        assert result["errors"] == []

    def test_missing_widget_inputs_each_error(self, graph_sd15: Graph):
        """KSampler missing `seed`/`steps` → one required_input_missing per
        missing input, `field` set to the input name."""
        wf = self._sd15_full()
        del wf["3"]["inputs"]["seed"]
        del wf["3"]["inputs"]["steps"]
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing"]
        assert {e["field"] for e in missing} == {"seed", "steps"}
        assert len(missing) == 2

    def test_missing_required_link_errors(self, graph_sd15: Graph):
        """A missing required *link* input (`model`) is also required_input_missing,
        and its hint tells you to wire a link."""
        wf = self._sd15_full()
        del wf["3"]["inputs"]["model"]
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "required_input_missing" and e["field"] == "model")
        assert "wire" in err["hint"] and "MODEL" in err["hint"]

    def test_be3349_repro_only_links_wired(self, graph_sd15: Graph):
        """The acceptance case: a KSampler with only its four link inputs
        wired is missing all six widget inputs → six required_input_missing errors."""
        wf = self._sd15_full()
        wf["3"]["inputs"] = {
            "model": ["4", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        }
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing" and e["node_id"] == "3"]
        assert {e["field"] for e in missing} == {"seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"}
        assert len(missing) == 6

    def test_optional_inputs_absent_no_error(self):
        """A required input that is absent errors, but an *optional* input that is
        absent does not."""
        object_info = {
            "OptNode": {
                "input": {
                    "required": {"needed": ["STRING", {}]},
                    "optional": {"maybe": ["STRING", {}]},
                },
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        g = Graph.from_object_info(object_info)
        # Optional absent, required present → clean.
        clean = g.validate_workflow({"1": {"class_type": "OptNode", "inputs": {"needed": "x"}}})
        assert clean["valid"] is True, clean["errors"]
        # Required absent → error; the optional one is never flagged.
        missing = g.validate_workflow({"1": {"class_type": "OptNode", "inputs": {}}})
        codes = {(e["field"], e["code"]) for e in missing["errors"]}
        assert ("needed", "required_input_missing") in codes
        assert not any(e["field"] == "maybe" for e in missing["errors"])

    def test_no_output_node_errors(self, graph_sd15: Graph):
        """A workflow of recognized nodes with no output node is rejected
        (prompt_no_outputs); adding SaveImage clears it."""
        wf = self._sd15_full()
        del wf["9"]  # remove the only output node (SaveImage)
        result = graph_sd15.validate_workflow(wf)
        no_out = [e for e in result["errors"] if e["code"] == "prompt_no_outputs"]
        assert len(no_out) == 1

        # With SaveImage present, no such error.
        result2 = graph_sd15.validate_workflow(self._sd15_full())
        assert [e for e in result2["errors"] if e["code"] == "prompt_no_outputs"] == []

    def test_no_output_error_emitted_once(self, graph_sd15: Graph):
        """The no-outputs error is appended once, not per node."""
        wf = self._sd15_full()
        del wf["9"]
        result = graph_sd15.validate_workflow(wf)
        assert len([e for e in result["errors"] if e["code"] == "prompt_no_outputs"]) == 1

    def test_all_unknown_nodes_no_false_no_outputs(self, graph_sd15: Graph):
        """An unknown node could itself be the (custom) output node — we can't
        see it — so we don't pile a no-outputs error on top of the
        unknown-class errors the user must resolve first."""
        result = graph_sd15.validate_workflow({"1": {"class_type": "TotallyMadeUp", "inputs": {}}})
        assert [e for e in result["errors"] if e["code"] == "prompt_no_outputs"] == []

    def test_empty_workflow_is_no_outputs(self, graph_sd15: Graph):
        """An empty prompt has zero output nodes, which the server rejects
        (prompt_no_outputs); a node-less prompt must not slip through as valid."""
        result = graph_sd15.validate_workflow({})
        no_out = [e for e in result["errors"] if e["code"] == "prompt_no_outputs"]
        assert len(no_out) == 1
        assert result["valid"] is False
        # workflow-level error still carries the node_id/field schema keys.
        assert no_out[0]["node_id"] is None
        assert no_out[0]["field"] is None

    def test_meta_only_workflow_is_no_outputs(self, graph_sd15: Graph):
        """A prompt that is only a `_meta` block (no nodes) has no outputs."""
        result = graph_sd15.validate_workflow({"_meta": {"schema": "x"}})
        assert len([e for e in result["errors"] if e["code"] == "prompt_no_outputs"]) == 1

    def test_unknown_output_node_no_double_no_outputs(self, graph_sd15: Graph):
        """A recognized non-output node plus an unknown node (which could be the
        real output) must not stack prompt_no_outputs on the unknown-class
        error — the fix is installing the custom node, not adding an output."""
        wf = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5.safetensors"}},
            "2": {"class_type": "MyCustomSaver", "inputs": {"images": ["1", 0]}},
        }
        result = graph_sd15.validate_workflow(wf)
        assert any(e["code"] == "unknown_class_type" for e in result["errors"])
        assert [e for e in result["errors"] if e["code"] == "prompt_no_outputs"] == []

    def test_width_below_min_is_error(self, graph_sd15: Graph):
        """EmptyLatentImage width below the catalog min is a hard error (was a
        warning previously)."""
        wf = self._sd15_full()
        wf["5"]["inputs"]["width"] = 1  # sd15 min is 16
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "below_min" and e["field"] == "width"]
        assert len(errs) == 1
        assert "16" in errs[0]["hint"]

    def test_meta_key_still_exempt(self, graph_sd15: Graph):
        """`_meta` provenance is still ignored — not counted as a node, never a
        required/no-outputs trigger."""
        wf = {"_meta": {"schema": "compose/1"}, **self._sd15_full()}
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        assert [e for e in result["errors"] if e.get("node_id") == "_meta"] == []

    # -- Output-reachability pruning: match the server, which only
    # validates output nodes and their transitive input ancestors. --

    def test_disconnected_node_missing_required_is_pruned(self, graph_sd15: Graph):
        """Acceptance (a): a disconnected KSampler missing all its required
        inputs, alongside a valid connected output chain, does not fail
        validation — the server prunes it (never reachable from an output), so
        we must not hard-reject the whole prompt on it."""
        wf = self._sd15_full()
        # A stray KSampler wired to nothing and referenced by nothing: not
        # reachable from SaveImage, so the server never validates it.
        wf["99"] = {"class_type": "KSampler", "inputs": {"seed": 1}}
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        assert [e for e in result["errors"] if e["node_id"] == "99"] == []

    def test_reachable_node_missing_required_still_errors(self, graph_sd15: Graph):
        """Acceptance (b): a node ON the output chain that is missing a required
        input still hard-errors — reachability doesn't weaken real validation."""
        wf = self._sd15_full()
        del wf["3"]["inputs"]["seed"]  # KSampler feeds VAEDecode → SaveImage
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing" and e["node_id"] == "3"]
        assert {e["field"] for e in missing} == {"seed"}

    def test_transitive_ancestor_missing_required_still_errors(self, graph_sd15: Graph):
        """A *transitive* ancestor (CLIPTextEncode, two hops upstream of the
        SaveImage output) is reachable and its missing required input errors —
        proving the backward walk follows link edges, not just direct parents."""
        wf = self._sd15_full()
        del wf["6"]["inputs"]["text"]  # "6" → KSampler.positive → VAEDecode → SaveImage
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing" and e["node_id"] == "6"]
        assert {e["field"] for e in missing} == {"text"}

    def test_output_node_missing_required_still_errors(self, graph_sd15: Graph):
        """The output node itself seeds the reachable set, so a required input
        missing on SaveImage still errors."""
        wf = self._sd15_full()
        del wf["9"]["inputs"]["filename_prefix"]
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        assert any(
            e["code"] == "required_input_missing" and e["node_id"] == "9" and e["field"] == "filename_prefix"
            for e in result["errors"]
        )

    def test_disconnected_out_of_range_demoted_to_warning(self, graph_sd15: Graph):
        """A below_min value on a disconnected node is a warning, not a hard
        error — the server never range-checks a pruned node. The connected chain
        stays valid."""
        wf = self._sd15_full()
        # A stray EmptyLatentImage (all required inputs present) with an
        # out-of-range width, wired to nothing.
        wf["99"] = {"class_type": "EmptyLatentImage", "inputs": {"width": 1, "height": 512, "batch_size": 1}}
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        assert [e for e in result["errors"] if e["node_id"] == "99"] == []
        warned = [w for w in result["warnings"] if w.get("code") == "below_min" and w.get("node_id") == "99"]
        assert len(warned) == 1

    def test_reachable_out_of_range_still_errors(self, graph_sd15: Graph):
        """The connected EmptyLatentImage feeding the output chain still
        hard-errors on an out-of-range width (reachability preserves the #551
        promotion where it matters)."""
        wf = self._sd15_full()
        wf["5"]["inputs"]["width"] = 1  # "5" → KSampler.latent_image → … → SaveImage
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        assert [e for e in result["errors"] if e["code"] == "below_min" and e["node_id"] == "5"]

    def test_demoted_range_warning_field_is_qualified(self, graph_sd15: Graph):
        """A range violation demoted to a warning on a pruned node uses the same
        fully-qualified `field` (`node.class.input`) as every other warning, so
        consumers (e.g. preflight renders w["field"]) see one schema."""
        wf = self._sd15_full()
        wf["99"] = {"class_type": "EmptyLatentImage", "inputs": {"width": 1, "height": 512, "batch_size": 1}}
        result = graph_sd15.validate_workflow(wf)
        warned = [w for w in result["warnings"] if w.get("code") == "below_min" and w.get("node_id") == "99"]
        assert len(warned) == 1
        assert warned[0]["field"] == "99.EmptyLatentImage.width"


class TestValidateMalformedInputs:
    """Malformed workflow JSON must yield structured output, never an unhandled
    traceback — the validator's whole contract is to catch
    bad prompts, so it may not crash on the shapes it's meant to reject."""

    def test_non_dict_inputs_does_not_crash(self, graph: Graph):
        """A truthy non-dict `inputs` (string/list from malformed JSON) slips
        past `or {}` and would crash `.items()`/`.values()`; validation must
        instead return a result. Node is wired to a SaveImage so it's reachable
        (exercises both the per-input loop and the reachability walk)."""
        wf = {
            "1": {"class_type": "EmptyLatentImage", "inputs": "not-a-dict"},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
        }
        result = graph.validate_workflow(wf)  # must not raise
        assert isinstance(result["errors"], list)
        assert isinstance(result["warnings"], list)

    def test_unhashable_class_type_does_not_crash(self, graph: Graph):
        """An unhashable class_type (list/dict) would raise TypeError in the
        `self._nodes.get(class_type)` lookup and the reachability walk's
        `graph.node(...)`; both are screened so validation returns a result."""
        wf = {
            "1": {"class_type": ["EmptyLatentImage"], "inputs": {"width": 512}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
        }
        result = graph.validate_workflow(wf)  # must not raise
        assert isinstance(result["errors"], list)

    @pytest.mark.parametrize("bad_inputs", ["model stuff", ["model", {}], [5]])
    def test_non_dict_inputs_on_dynamic_combo_node_does_not_crash(self, graph_dynamic: Graph, bad_inputs):
        """A truthy non-dict `inputs` on a node with a COMFY_DYNAMICCOMBO_V3
        selector used to crash: `_check_dynamic_combos` re-derived `present`
        from the raw, unsanitized `node_data` instead of the driver loop's
        already-`or {}`-guarded `node_inputs`, so `present[name]`/`name in
        present` blew up with a TypeError on a string or list."""
        wf = {"1": {"class_type": "ClaudeNode", "inputs": bad_inputs}}
        result = graph_dynamic.validate_workflow(wf)  # must not raise
        assert result["valid"] is False
        assert isinstance(result["errors"], list)


class TestValidateEmptyCombo:
    """A COMBO whose option list is declared but EMPTY means the server has zero
    files installed for that field — it rejects every value against it — so it
    must be reported, not skipped.

    Before this, the membership check was gated on ``self.enum_values`` being
    truthy, so detection got *worse* the emptier the install: ``VAELoader``
    ships one built-in option and its missing model was caught, while
    ``UNETLoader``/``CLIPLoader`` (no built-ins, and the two largest downloads)
    were silent on a fresh install — the exact user this check exists to serve.
    """

    def _object_info(self, **extra) -> dict[str, Any]:
        oi = {
            "UNETLoader": {
                # Bare install: `folder_paths.get_filename_list("diffusion_models")`
                # is empty and the node ships no built-in option.
                "input": {"required": {"unet_name": [[]], "weight_dtype": [["default", "fp8_e4m3fn"]]}},
                "input_order": {"required": ["unet_name", "weight_dtype"]},
                "output": ["MODEL"],
                "output_name": ["MODEL"],
                "python_module": "nodes",
            },
            "VAELoader": {
                # One built-in option (`pixel_space`) — the loader that was
                # already caught, kept here as the contrast case.
                "input": {"required": {"vae_name": [["pixel_space"]]}},
                "input_order": {"required": ["vae_name"]},
                "output": ["VAE"],
                "output_name": ["VAE"],
                "python_module": "nodes",
            },
            "SaveImage": {
                "input": {"required": {"images": "IMAGE"}},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
            # Wildcard sink: these cases only need the loader under test to be
            # output-reachable, and a loader's own type (MODEL/VAE/...) does not
            # fit SaveImage.images. Wiring it there anyway is now a real
            # edge_type_mismatch error, which would drown the combo finding the
            # test is actually about.
            "PreviewAny": {
                "input": {"required": {"source": ["*", {}]}},
                "input_order": {"required": ["source"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        oi.update(extra)
        return oi

    def _graph(self, **extra) -> Graph:
        return Graph.from_object_info(self._object_info(**extra))

    def test_empty_combo_flags_the_missing_model(self):
        """The regression: a value against a zero-option loader is an error, not
        silence."""
        g = self._graph()
        result = g.validate_workflow(
            {
                "1": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"},
                },
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "no_options_available"]
        assert len(errs) == 1
        assert errs[0]["field"] == "unet_name"
        assert errs[0]["node_id"] == "1"
        assert "flux1-dev.safetensors" in errs[0]["message"]
        assert errs[0]["valid_options"] == []
        assert "UNETLoader" in errs[0]["hint"]

    def test_populated_and_empty_loaders_are_both_reported(self):
        """The ticket's count bug: with one loader populated and one empty, only
        the populated one used to be reported. Both are now."""
        g = self._graph()
        result = g.validate_workflow(
            {
                "1": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"},
                },
                "2": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
                "3": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        codes = {(e["field"], e["code"]) for e in result["errors"]}
        assert ("unet_name", "no_options_available") in codes
        assert ("vae_name", "unknown_enum_value") in codes

    def test_same_loader_with_one_option_installed_flags_membership(self):
        """The ticket's counter-experiment, at the unit level: drop one file into
        the folder and the SAME missing model is caught by the membership check.
        Proves the mechanism was the empty list, not the loader."""
        oi = self._object_info()
        oi["UNETLoader"]["input"]["required"]["unet_name"] = [["some-other-model.safetensors"]]
        g = Graph.from_object_info(oi)
        result = g.validate_workflow(
            {
                "1": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"},
                },
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        errs = [e for e in result["errors"] if e["field"] == "unet_name"]
        assert len(errs) == 1
        assert errs[0]["code"] == "unknown_enum_value"

    def test_installed_value_on_populated_loader_still_passes(self):
        """No false positive on the field that IS populated."""
        g = self._graph()
        result = g.validate_workflow(
            {
                "1": {"class_type": "VAELoader", "inputs": {"vae_name": "pixel_space"}},
                "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
            }
        )
        assert result["valid"] is True, result["errors"]

    def test_dict_form_empty_options_is_flagged(self):
        """The partner-node dialect (``["COMBO", {"options": [...]}]``) declares
        its choices in the options dict — an empty list there is the same
        statement as an empty list-form combo."""
        g = self._graph(
            PartnerNode={
                "input": {"required": {"model_name": ["COMBO", {"options": []}]}},
                "output": ["MODEL"],
                "output_name": ["MODEL"],
                "python_module": "nodes",
            }
        )
        result = g.validate_workflow(
            {
                "1": {"class_type": "PartnerNode", "inputs": {"model_name": "seedream-5"}},
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        errs = [e for e in result["errors"] if e["code"] == "no_options_available"]
        assert [e["field"] for e in errs] == ["model_name"]

    def test_remote_combo_stays_unconstrained(self):
        """A combo whose options the frontend fetches at runtime ships NO
        ``options`` key (``prune_dict`` drops it). That is "unknown", not "zero
        installed" — validating against it would false-positive on every
        remote-backed field, so it stays silent."""
        g = self._graph(
            RemoteNode={
                "input": {"required": {"model": ["COMBO", {"remote": {"route": "/api/models"}}]}},
                "output": ["MODEL"],
                "output_name": ["MODEL"],
                "python_module": "nodes",
            }
        )
        port = next(p for p in g.node("RemoteNode").inputs if p.name == "model")
        assert port.enum_declared is False
        result = g.validate_workflow(
            {
                "1": {"class_type": "RemoteNode", "inputs": {"model": "whatever-the-route-returns"}},
                "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
            }
        )
        assert result["valid"] is True, result["errors"]

    def test_empty_combo_is_still_a_widget_not_a_link(self):
        """``enum_declared`` is deliberately separate from ``is_enum`` so the
        empty case cannot move a port between widget and link wiring."""
        g = self._graph(
            PartnerNode={
                "input": {"required": {"model_name": ["COMBO", {"options": []}]}},
                "output": ["MODEL"],
                "output_name": ["MODEL"],
                "python_module": "nodes",
            }
        )
        list_form = next(p for p in g.node("UNETLoader").inputs if p.name == "unet_name")
        dict_form = next(p for p in g.node("PartnerNode").inputs if p.name == "model_name")
        assert (list_form.is_link, list_form.enum_declared, list_form.enum_values) == (False, True, [])
        assert (dict_form.is_link, dict_form.enum_declared, dict_form.enum_values) == (False, True, [])

    def test_absent_input_is_not_reported_as_unavailable(self):
        """The check only fires on a value the workflow actually supplies — an
        input that is missing entirely stays the existing required_input_missing
        error, so the two never double-report the same field."""
        g = self._graph()
        result = g.validate_workflow(
            {
                "1": {"class_type": "UNETLoader", "inputs": {"weight_dtype": "default"}},
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        by_field = {(e["field"], e["code"]) for e in result["errors"]}
        assert ("unet_name", "required_input_missing") in by_field
        assert ("unet_name", "no_options_available") not in by_field


class TestValidateUploadBackedCombo:
    """A COMBO marked ``<kind>_upload`` in object_info lists the server's
    *installed input files*, not an install-time enum — so the catalog snapshot
    can never be authoritative for it and it must not be enum-validated.

    Found live: an agenteval run uploaded an image, wired it into
    ``LoadImage.image``, and validate answered ``no_options_available`` ("the
    server reports 0 installed options for image"). The workflow was rejected,
    the agent retried, and the loop burned two of the turn's paid run slots. The
    empty-list reasoning that ``no_options_available`` was built on holds for
    MODEL folders (``UNETLoader``/``CLIPLoader`` — static, install-time) and is
    exactly wrong for input files, which are per-user and populated at run time
    by upload. A freshly uploaded file is missing from a POPULATED snapshot just
    as surely as from an empty one, so BOTH enum branches are skipped.
    """

    def _object_info(self, **extra) -> dict[str, Any]:
        # Shapes verified against the production catalog
        # (services/ingest/data/object_info.json): LoadImage/LoadImageMask use
        # the list-form dialect with `image_upload`, while the V3 loaders
        # (LoadAudio/LoadVideo/Load3D) use `["COMBO", {"options": [...], ...}]`
        # with their own kind of marker.
        oi = {
            "LoadImage": {
                "input": {"required": {"image": [["beach.jpg", "example.png"], {"image_upload": True}]}},
                "input_order": {"required": ["image"]},
                "output": ["IMAGE", "MASK"],
                "output_name": ["IMAGE", "MASK"],
                "python_module": "nodes",
            },
            "LoadImageMask": {
                # The counter-case lives on the SAME node: `image` is
                # upload-backed, `channel` is an ordinary enum and must stay
                # constrained.
                "input": {
                    "required": {
                        "image": [["beach.jpg", "example.png"], {"image_upload": True}],
                        "channel": [["alpha", "red", "green", "blue"]],
                    }
                },
                "input_order": {"required": ["image", "channel"]},
                "output": ["MASK"],
                "output_name": ["MASK"],
                "python_module": "nodes",
            },
            "SaveImage": {
                "input": {"required": {"images": "IMAGE"}},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        oi.update(extra)
        return oi

    def _graph(self, **extra) -> Graph:
        return Graph.from_object_info(self._object_info(**extra))

    def _port(self, graph: Graph, class_type: str, name: str):
        return next(p for p in graph.node(class_type).inputs if p.name == name)

    def test_freshly_uploaded_filename_passes_against_a_populated_catalog(self):
        """The regression, populated-list half: the snapshot lists other files,
        the just-uploaded one is not among them, and that is NOT an error."""
        g = self._graph()
        result = g.validate_workflow(
            {
                "1": {"class_type": "LoadImage", "inputs": {"image": "user_upload_9f2c1a.png"}},
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        assert result["valid"] is True, result["errors"]
        assert [e for e in result["errors"] if e["field"] == "image"] == []

    def test_freshly_uploaded_filename_passes_against_an_empty_catalog(self):
        """The regression as it actually fired: a server with no sample images
        declares an EMPTY list, which used to emit ``no_options_available``."""
        oi = self._object_info()
        oi["LoadImage"]["input"]["required"]["image"] = [[], {"image_upload": True}]
        g = Graph.from_object_info(oi)
        result = g.validate_workflow(
            {
                "1": {"class_type": "LoadImage", "inputs": {"image": "user_upload_9f2c1a.png"}},
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        assert result["valid"] is True, result["errors"]
        codes = {e["code"] for e in result["errors"]}
        assert "no_options_available" not in codes
        assert "unknown_enum_value" not in codes

    def test_no_warning_on_the_edit_surface_either(self):
        """``workflow_ops._validate_widget`` (the set-widget/apply warning
        surface the agent reads) funnels through the same ``validate_catalog``,
        so assert it directly for both list states."""
        populated = self._port(self._graph(), "LoadImage", "image")
        oi = self._object_info()
        oi["LoadImage"]["input"]["required"]["image"] = [[], {"image_upload": True}]
        empty = self._port(Graph.from_object_info(oi), "LoadImage", "image")
        assert populated.validate_catalog("user_upload_9f2c1a.png") == []
        assert empty.validate_catalog("user_upload_9f2c1a.png") == []

    def test_sibling_plain_enum_on_the_same_node_still_rejects(self):
        """The anti-blanket check: exempting the upload port must not disarm
        enum checking for the node's ordinary enums."""
        g = self._graph()
        result = g.validate_workflow(
            {
                "1": {
                    "class_type": "LoadImageMask",
                    "inputs": {"image": "user_upload_9f2c1a.png", "channel": "cyan"},
                },
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "unknown_enum_value"]
        assert [e["field"] for e in errs] == ["channel"]
        assert "alpha" in errs[0]["hint"]

    def test_empty_model_folder_still_reports_no_options_available(self):
        """The behaviour ``no_options_available`` exists for is untouched: an
        unmarked (model-folder) combo with zero installed options still errors."""
        g = self._graph(
            UNETLoader={
                "input": {"required": {"unet_name": [[]]}},
                "input_order": {"required": ["unet_name"]},
                "output": ["MODEL"],
                "output_name": ["MODEL"],
                "python_module": "nodes",
            }
        )
        result = g.validate_workflow(
            {
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors"}},
                "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            }
        )
        errs = [e for e in result["errors"] if e["code"] == "no_options_available"]
        assert [e["field"] for e in errs] == ["unet_name"]

    def test_marker_is_recognized_for_every_upload_kind(self):
        """ComfyUI names the flag per loader kind — ``image_upload``,
        ``audio_upload``, ``video_upload``, ``file_upload`` all ship in the
        production catalog — and the V3 loaders declare their options in the
        dict-form dialect. All are exempt; an unmarked combo is not."""
        g = self._graph(
            LoadAudio={
                "input": {"required": {"audio": ["COMBO", {"options": ["sample.mp3"], "audio_upload": True}]}},
                "output": ["AUDIO"],
                "output_name": ["AUDIO"],
                "python_module": "nodes",
            },
            LoadVideo={
                "input": {"required": {"file": ["COMBO", {"options": ["bedroom.mp4"], "video_upload": True}]}},
                "output": ["VIDEO"],
                "output_name": ["VIDEO"],
                "python_module": "nodes",
            },
            Load3D={
                "input": {"required": {"model_file": ["COMBO", {"options": ["none"], "file_upload": True}]}},
                "output": ["MESH"],
                "output_name": ["MESH"],
                "python_module": "nodes",
            },
        )
        marked = [("LoadAudio", "audio"), ("LoadVideo", "file"), ("Load3D", "model_file")]
        for class_type, name in marked:
            port = self._port(g, class_type, name)
            assert port.is_upload_backed is True, f"{class_type}.{name}"
            assert port.validate_catalog("just-uploaded.bin") == [], f"{class_type}.{name}"
        assert self._port(g, "LoadImageMask", "channel").is_upload_backed is False

    def test_a_falsey_marker_does_not_exempt(self):
        """``image_upload: false`` is a declaration that the port is NOT
        upload-backed — it must stay constrained."""
        oi = self._object_info()
        oi["LoadImage"]["input"]["required"]["image"] = [["beach.jpg"], {"image_upload": False}]
        port = self._port(Graph.from_object_info(oi), "LoadImage", "image")
        assert port.is_upload_backed is False
        assert [w["code"] for w in port.validate_catalog("nope.png")] == ["unknown_enum_value"]

    def test_upload_port_stays_a_widget_not_a_link(self):
        """The exemption is validation-only: it must not move the port between
        widget and link wiring, nor drop the options `show_node` displays."""
        port = self._port(self._graph(), "LoadImage", "image")
        assert (port.is_link, port.enum_declared, port.enum_values) == (False, True, ["beach.jpg", "example.png"])

    def test_uploaded_filename_is_not_rewritten_to_a_sample_file(self):
        """``canonical_combo`` (set-widget's silent auto-correct) is exempt too:
        against a stale directory listing, "the option it clearly means" is
        unanswerable, and a case-only match would swap the user's upload for a
        sample and generate from the wrong image."""
        port = self._port(self._graph(), "LoadImage", "image")
        assert port.canonical_combo("Beach.JPG") is None
        assert port.canonical_combo("images/beach.jpg") is None
        # An unmarked combo keeps the auto-correct.
        g = self._graph(
            VAELoader={
                "input": {"required": {"vae_name": [["ae.safetensors"]]}},
                "output": ["VAE"],
                "output_name": ["VAE"],
                "python_module": "nodes",
            }
        )
        assert self._port(g, "VAELoader", "vae_name").canonical_combo("vae/ae.safetensors") == "ae.safetensors"


class TestValidateUnmarkedInputFileCombo:
    """A COMBO whose options are the server's INPUT-FOLDER listing is upload-
    backed even when object_info carries no ``<kind>_upload`` marker.

    For example: an agent uploads several ``.mp4`` shots to Comfy Cloud, wires
    each content hash into a ``VHS_LoadVideo.video`` widget, and ``comfy run``
    refused every node with ``unknown_enum_value '<64hex>.mp4' not in 1 known
    options for video (did you mean: bedroom.mp4?)``, so the whole assembly
    never rendered.

    The marker is the frontend's contract for CORE loaders only. VideoHelperSuite
    builds ``video`` from ``folder_paths.get_input_directory()`` filtered by its
    ``video_extensions`` (``load_video_nodes.py``) and ships its OWN upload
    button keyed on the class name (``VHS.core.js`` ``addUploadWidget``), so the
    catalog for ``VHS_LoadVideo.video`` is just ``[["bedroom.mp4"]]`` — the same
    input-folder listing ``LoadVideo.file`` shows with ``video_upload: true``.
    What identifies the port is therefore the LISTING, not the flag: every
    option is a media file name, which no install-time vocabulary (model
    folders list ``.safetensors``, channel enums list ``alpha``/``red``) ever is.
    """

    @pytest.fixture
    def graph(self) -> Graph:
        from pathlib import Path

        fixture = Path(__file__).parent.parent / "fixtures" / "object_info_vhs_loadvideo.json"
        return Graph.from_object_info(json.loads(fixture.read_text()))

    @staticmethod
    def _port(g: Graph, class_type: str, name: str) -> Port:
        return next(p for p in g.node(class_type).inputs if p.name == name)

    def _assembly(self, video: str) -> dict[str, Any]:
        return {
            "2923786287638124": {
                "class_type": "VHS_LoadVideo",
                "inputs": {
                    "video": video,
                    "force_rate": 0,
                    "custom_width": 0,
                    "custom_height": 0,
                    "frame_load_cap": 0,
                    "skip_first_frames": 0,
                    "select_every_nth": 1,
                },
            },
            "2": {"class_type": "SaveImage", "inputs": {"images": ["2923786287638124", 0], "filename_prefix": "x"}},
        }

    def test_real_catalog_entry_carries_no_marker(self, graph):
        """Pin the shape this exemption exists for: the production catalog's
        ``VHS_LoadVideo.video`` is a bare option list, no marker of any kind."""
        port = self._port(graph, "VHS_LoadVideo", "video")
        assert port.type == "COMBO" and port.enum_values == ["bedroom.mp4"]
        assert port.options.upload is False and port.options.upload_flags == ()

    def test_uploaded_content_hash_is_accepted_on_unmarked_video_combo(self, graph):
        port = self._port(graph, "VHS_LoadVideo", "video")
        assert port.is_upload_backed is True
        result = graph.validate_workflow(self._assembly("1f7db0ec" + "a" * 52 + "57b65.mp4"))
        assert result["errors"] == [], result["errors"]
        assert result["valid"] is True

    def test_uploaded_hash_is_not_rewritten_to_the_sample_file(self, graph):
        """``canonical_combo`` must not auto-correct the hash to ``bedroom.mp4``
        either — that would render the sample instead of the user's shot."""
        port = self._port(graph, "VHS_LoadVideo", "video")
        assert port.canonical_combo("1f7db0ec" + "a" * 52 + "57b65.mp4") is None

    def test_marked_and_unmarked_input_listings_agree(self, graph):
        """The V3 core loader (marked) and the VHS loader (unmarked) list the
        same input folder; they must reach the same verdict."""
        assert self._port(graph, "LoadVideo", "file").is_upload_backed is True
        assert self._port(graph, "VHS_LoadVideo", "video").is_upload_backed is True

    def test_model_folder_listing_stays_a_constrained_enum(self, graph):
        """The exemption keys off media file names. A checkpoint folder lists
        ``.safetensors`` — install-time, static — and keeps the enum check."""
        port = self._port(graph, "ImageOnlyCheckpointLoader", "ckpt_name")
        assert port.is_upload_backed is False
        assert [w["code"] for w in port.validate_catalog("a" * 64 + ".safetensors")] == ["unknown_enum_value"]

    def test_plain_vocabulary_stays_a_constrained_enum(self, graph):
        port = self._port(graph, "LoadImageMask", "channel")
        assert port.is_upload_backed is False
        assert [w["code"] for w in port.validate_catalog("alpha.png")] == ["unknown_enum_value"]

    def test_explicit_false_marker_still_wins_over_the_listing(self):
        """``image_upload: false`` is a declaration; the listing heuristic only
        fills in when the catalog says nothing at all."""
        g = Graph.from_object_info(
            {
                "LoadImage": {
                    "input": {"required": {"image": [["beach.jpg"], {"image_upload": False}]}},
                    "output": ["IMAGE"],
                    "output_name": ["IMAGE"],
                    "python_module": "nodes",
                }
            }
        )
        assert self._port(g, "LoadImage", "image").is_upload_backed is False

    def test_listing_must_be_files_all_the_way_down(self):
        """One non-file option (a sentinel like ``none``) means the list is a
        vocabulary that happens to contain file names, not a folder listing."""
        g = Graph.from_object_info(
            {
                "Picker": {
                    "input": {"required": {"choice": [["none", "beach.jpg"]]}},
                    "output": ["IMAGE"],
                    "output_name": ["IMAGE"],
                    "python_module": "nodes",
                }
            }
        )
        assert self._port(g, "Picker", "choice").is_upload_backed is False


class TestValidateDynamicCombo:
    """Validate expands a ``COMFY_DYNAMICCOMBO_V3`` selector's chosen option and
    checks the dotted sub-inputs the server will actually require.

    object_info declares only the selector (``model``); the frontend and
    ``convert_ui_to_api`` lower the selected option's own INPUT_TYPES into
    ``model.width`` / ``model.size_preset`` / … keys. Before this, none of those
    keys were reachable from the schema, so every one of the cases below came
    back ``valid: true`` and was then rejected at ``/prompt`` with
    ``required_input_missing`` / ``shape_mismatch``.
    """

    @pytest.fixture
    def seedream_graph(self) -> Graph:
        """The captured ByteDance Seedream catalog plus a minimal output node, so
        a converted single-node workflow isn't drowned in prompt_no_outputs."""
        import json
        from pathlib import Path

        fixture = Path(__file__).parent.parent / "fixtures" / "object_info_bytedance_seedream_v2.json"
        object_info = json.loads(fixture.read_text())
        object_info["SaveImageAdvanced"] = {
            "input": {"required": {"images": ["IMAGE", {}]}},
            "output": [],
            "output_name": [],
            "output_node": True,
            "python_module": "nodes",
        }
        return Graph.from_object_info(object_info)

    @pytest.fixture
    def seedream_api(self, seedream_graph: Graph) -> dict:
        """The ticket's repro payload: the pristine Seedream 5.0 Pro UI export,
        lowered to API format by the same converter ``comfy run`` / ``comfy
        validate`` use — i.e. the exact bytes that reach ``/prompt``."""
        import json
        from pathlib import Path

        from comfy_cli.workflow_to_api import convert_ui_to_api

        ui = json.loads((Path(__file__).parent.parent / "fixtures" / "seedream_5_0_pro_t2i_ui.json").read_text())
        return convert_ui_to_api(ui, seedream_graph.object_info)

    def test_converted_seedream_workflow_is_valid(self, seedream_graph: Graph, seedream_api: dict):
        """Guard against over-strictness: the pristine template — whose
        ``model.images`` autogrow sub-input is declared *required* with
        ``min: 0`` and legitimately emits no key — must still validate clean."""
        result = seedream_graph.validate_workflow(seedream_api)
        assert result["valid"] is True, result["errors"]

    def test_missing_sub_input_errors(self, seedream_graph: Graph, seedream_api: dict):
        wf = copy.deepcopy(seedream_api)
        del wf["1"]["inputs"]["model.width"]
        result = seedream_graph.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["field"] == "model.width")
        assert err["code"] == "required_input_missing"
        assert err["node_id"] == "1"

    def test_sub_input_shape_mismatch_errors(self, seedream_graph: Graph, seedream_api: dict):
        wf = copy.deepcopy(seedream_api)
        wf["1"]["inputs"]["model.width"] = "wide"  # INT declared, non-numeric string given
        result = seedream_graph.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["field"] == "model.width")
        assert err["code"] == "shape_mismatch"

    def test_sub_input_range_and_enum_checked(self, seedream_graph: Graph, seedream_api: dict):
        """Sub-inputs go through the same Port machinery as top-level inputs, so
        they inherit the range and enum-membership hard errors."""
        wf = copy.deepcopy(seedream_api)
        wf["1"]["inputs"]["model.width"] = 8  # catalog min is 1024
        wf["1"]["inputs"]["model.size_preset"] = "(9K) nope"
        result = seedream_graph.validate_workflow(wf)
        codes = {(e["field"], e["code"]) for e in result["errors"]}
        assert ("model.width", "below_min") in codes
        assert ("model.size_preset", "unknown_enum_value") in codes

    def test_selecting_another_option_switches_the_required_set(self, seedream_graph: Graph, seedream_api: dict):
        """Flipping the selector to ``seedream 5.0 lite`` — which declares
        ``max_images``/``fail_on_partial`` the pro option does not — makes those
        sub-inputs required, exactly as the server would."""
        wf = copy.deepcopy(seedream_api)
        wf["1"]["inputs"]["model"] = "seedream 5.0 lite"
        result = seedream_graph.validate_workflow(wf)
        assert result["valid"] is False
        missing = {e["field"] for e in result["errors"] if e["code"] == "required_input_missing"}
        assert missing == {"model.max_images", "model.fail_on_partial"}

    def test_unknown_selector_errors_with_options(self, seedream_graph: Graph, seedream_api: dict):
        """A selector naming no option is where the converter silently misaligns
        the following widget values, so it must not pass as valid."""
        wf = copy.deepcopy(seedream_api)
        wf["1"]["inputs"]["model"] = "seedream 9.9 ultra"
        result = seedream_graph.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["field"] == "model")
        assert err["code"] == "unknown_enum_value"
        assert "seedream 5.0 pro" in err["valid_options"]

    def test_unresolvable_selector_messages_say_execution_not_prompt(self, seedream_graph: Graph, seedream_api: dict):
        """An unresolvable selector is a hard error, but the message must NOT
        claim a ``/prompt`` rejection: with nothing to expand, the server never
        adds the selector to its finalized input set, so ``/prompt`` accepts the
        prompt and the node dies at execution — after a paid node is entered.
        Only the *sub-input* errors are genuine ``/prompt`` rejections."""
        for bad in ({"model": "seedream 9.9 ultra"}, {}):
            wf = copy.deepcopy(seedream_api)
            wf["1"]["inputs"].pop("model")
            wf["1"]["inputs"].update(bad)
            err = next(e for e in seedream_graph.validate_workflow(wf)["errors"] if e["field"] == "model")
            assert "execution" in err["message"]
            assert "will reject" not in err["message"]

    def test_missing_selector_errors_once(self, seedream_graph: Graph, seedream_api: dict):
        """The absent selector is reported by the dynamic path only —
        ``_check_required_present`` exempts it, so exactly one error, and it
        carries the valid options."""
        wf = copy.deepcopy(seedream_api)
        del wf["1"]["inputs"]["model"]
        result = seedream_graph.validate_workflow(wf)
        errs = [e for e in result["errors"] if e["field"] == "model"]
        assert len(errs) == 1
        assert errs[0]["code"] == "required_input_missing"
        assert "seedream 5.0 pro" in errs[0]["valid_options"]
        # No sub-input errors pile on top — the option set is unknown.
        assert [e for e in result["errors"] if e["field"].startswith("model.")] == []

    # -- synthetic catalogs for the shapes the captured fixture doesn't cover --

    @staticmethod
    def _dyn_object_info(options: list[dict]) -> dict:
        return {
            "DynNode": {
                "input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": options}]}},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }

    def test_optional_sub_input_absent_is_clean(self):
        """A sub-input in the option's ``optional`` section may be absent."""
        g = Graph.from_object_info(
            self._dyn_object_info(
                [{"key": "go", "inputs": {"required": {"a": ["INT", {}]}, "optional": {"b": ["INT", {}]}}}]
            )
        )
        result = g.validate_workflow({"1": {"class_type": "DynNode", "inputs": {"mode": "go", "mode.a": 1}}})
        assert result["valid"] is True, result["errors"]

    def test_optional_sub_input_present_is_still_shape_checked(self):
        g = Graph.from_object_info(
            self._dyn_object_info(
                [{"key": "go", "inputs": {"required": {"a": ["INT", {}]}, "optional": {"b": ["INT", {}]}}}]
            )
        )
        result = g.validate_workflow(
            {"1": {"class_type": "DynNode", "inputs": {"mode": "go", "mode.a": 1, "mode.b": "nope"}}}
        )
        assert result["valid"] is False
        assert next(e for e in result["errors"] if e["field"] == "mode.b")["code"] == "shape_mismatch"

    def test_nested_dynamic_combo_expands(self):
        """An option's sub-input can itself be a dynamic combo — the inner
        option's own required sub-inputs are checked at ``mode.inner.leaf``."""
        inner = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "deep", "inputs": {"required": {"leaf": ["INT", {}]}}}]}]
        g = Graph.from_object_info(self._dyn_object_info([{"key": "go", "inputs": {"required": {"inner": inner}}}]))
        wf = {"1": {"class_type": "DynNode", "inputs": {"mode": "go", "mode.inner": "deep"}}}
        result = g.validate_workflow(wf)
        assert result["valid"] is False
        assert {e["field"] for e in result["errors"]} == {"mode.inner.leaf"}

        wf["1"]["inputs"]["mode.inner.leaf"] = 3
        assert g.validate_workflow(wf)["valid"] is True

    def test_wired_selector_skips_expansion(self):
        """A selector wired as a link resolves at execution time, so there is no
        static option to expand — no phantom missing-sub-input errors."""
        object_info = self._dyn_object_info([{"key": "go", "inputs": {"required": {"a": ["INT", {}]}}}])
        object_info["IntSource"] = {
            "input": {"required": {}},
            "output": ["INT"],
            "output_name": ["INT"],
            "output_node": False,
            "python_module": "nodes",
        }
        g = Graph.from_object_info(object_info)
        result = g.validate_workflow(
            {
                "1": {"class_type": "DynNode", "inputs": {"mode": ["2", 0]}},
                "2": {"class_type": "IntSource", "inputs": {}},
            }
        )
        assert result["valid"] is True, result["errors"]

    def test_wired_sub_input_is_not_presence_or_shape_flagged(self):
        """A sub-input satisfied by a link counts as present, and its value is a
        ``[node_id, index]`` pair — not a shape violation."""
        object_info = self._dyn_object_info([{"key": "go", "inputs": {"required": {"a": ["INT", {}]}}}])
        object_info["IntSource"] = {
            "input": {"required": {}},
            "output": ["INT"],
            "output_name": ["INT"],
            "output_node": False,
            "python_module": "nodes",
        }
        g = Graph.from_object_info(object_info)
        result = g.validate_workflow(
            {
                "1": {"class_type": "DynNode", "inputs": {"mode": "go", "mode.a": ["2", 0]}},
                "2": {"class_type": "IntSource", "inputs": {}},
            }
        )
        assert result["valid"] is True, result["errors"]

    def test_malformed_option_block_does_not_crash(self):
        """object_info is server-supplied — a junk option block degrades to
        'no sub-inputs to check', never an exception."""
        g = Graph.from_object_info(self._dyn_object_info([{"key": "go", "inputs": "not-a-dict"}, "junk"]))
        result = g.validate_workflow({"1": {"class_type": "DynNode", "inputs": {"mode": "go"}}})
        assert result["valid"] is True, result["errors"]

    def test_optional_selector_absent_is_clean(self):
        """An *optional* dynamic combo that is absent is not a missing input."""
        object_info = {
            "OptDyn": {
                "input": {
                    "optional": {
                        "mode": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"key": "go", "inputs": {"required": {"a": ["INT", {}]}}}]},
                        ]
                    }
                },
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        g = Graph.from_object_info(object_info)
        result = g.validate_workflow({"1": {"class_type": "OptDyn", "inputs": {}}})
        assert result["valid"] is True, result["errors"]


# ===========================================================================
# TestDirectModeSlots
# ===========================================================================


class TestDirectModeSlots:
    """Tests _extract_frontend_slots and _apply_one_slot in direct mode."""

    def test_extract_finds_all_widget_inputs(self, graph: Graph):
        wf = _direct_workflow()
        slots = _extract_frontend_slots(wf, graph)
        # 10 widget slots expected - 6 from KSampler (seed, steps, cfg,
        # sampler_name, scheduler, denoise), 1 from CLIPTextEncode (text) and
        # 3 from EmptyLatentImage (width, height, batch_size).
        assert len(slots) == 10
        names = {s["name"] for s in slots}
        # No link inputs should appear
        assert "model" not in names
        assert "positive" not in names
        assert "negative" not in names
        assert "latent_image" not in names
        assert "clip" not in names
        assert "samples" not in names
        assert "vae" not in names

    def test_extract_addresses_are_node_id_dot_name(self, graph: Graph):
        wf = _direct_workflow()
        slots = _extract_frontend_slots(wf, graph)
        for slot in slots:
            assert slot["address"] == f"{slot['instance_id']}.{slot['name']}"

    def test_extract_current_values(self, graph: Graph):
        wf = _direct_workflow()
        slots = _extract_frontend_slots(wf, graph)
        by_addr = {s["address"]: s for s in slots}
        assert by_addr["6.text"]["current_value"] == "a cat in space"
        assert by_addr["3.seed"]["current_value"] == 42

    def test_apply_slot_updates_value(self, graph: Graph):
        wf = _direct_workflow()
        _apply_one_slot(wf, "3.seed", 999, graph)
        assert wf["nodes"][0]["widgets_values"][0] == 999

    def test_apply_slot_text(self, graph: Graph):
        wf = _direct_workflow()
        _apply_one_slot(wf, "6.text", "a dog", graph)
        assert wf["nodes"][1]["widgets_values"][0] == "a dog"

    def test_apply_slot_shape_rejection(self, graph: Graph):
        wf = _direct_workflow()
        with pytest.raises(ValueError):
            _apply_one_slot(wf, "3.seed", "not_an_int", graph)

    def test_apply_slot_unknown_node(self, graph: Graph):
        wf = _direct_workflow()
        with pytest.raises(ValueError, match="not found"):
            _apply_one_slot(wf, "99.seed", 1, graph)

    def test_apply_slot_unknown_widget(self, graph: Graph):
        wf = _direct_workflow()
        with pytest.raises(ValueError, match="not found on KSampler"):
            _apply_one_slot(wf, "3.nonexistent", 1, graph)

    def test_apply_returns_catalog_warnings(self, graph: Graph):
        wf = _direct_workflow()
        warnings = _apply_one_slot(wf, "3.steps", 99999, graph)
        codes = [w["code"] for w in warnings]
        assert "above_max" in codes
        # The rejected value and the violated bound ride on the finding too,
        # not just the message — same contract as the workflow-level path.
        above_max = next(w for w in warnings if w["code"] == "above_max")
        assert above_max["value"] == 99999
        assert "bound" in above_max

    def test_legacy_primitive_write_mirrors_a_present_widgets_values_named(self, graph: Graph):
        """jaeone94's review on #1106 (comment-6734369598): the
        ``legacy_primitive`` branch of ``_apply_one_slot_impl`` wrote
        ``widgets_values`` positionally but never touched a present
        ``widgets_values_named``, leaving it stale. A legacy ``PrimitiveNode``
        has no catalog entry, so its register key is the frontend's fixed
        ``"value"`` name (``cql.promoted._PRIMITIVE_WIDGET_ORDER``) regardless
        of which alias (``value`` or the fed widget's own name) addressed the
        write."""
        wf = {
            "nodes": [
                {
                    "id": 1,
                    "type": "PrimitiveNode",
                    "widgets_values": ["old prompt"],
                    "widgets_values_named": {"value": "old prompt"},
                }
            ],
            "links": [],
        }
        _apply_one_slot(wf, "1.value", "new prompt", graph)
        node = wf["nodes"][0]
        assert node["widgets_values"] == ["new prompt"]
        assert node["widgets_values_named"] == {"value": "new prompt"}


class TestSlotSuggestionOnNotFound:
    """A not-found address is enriched with the real address that carries the
    intended widget, so an agent that targeted the wrong node/separator (the
    common LLM failure of rebuilding an address from memory) self-corrects in
    one step instead of looping."""

    def test_wrong_node_right_widget_suggests_correct_address(self, graph: Graph):
        # 'text' lives on the CLIPTextEncode (node 6), not EmptyLatentImage (7).
        wf = _direct_workflow()
        with pytest.raises(ValueError, match=r"Did you mean:.*6\.text \(CLIPTextEncode\)"):
            _apply_one_slot(wf, "7.text", "x", graph)

    def test_missing_node_right_widget_suggests_correct_address(self, graph: Graph):
        # Node 999 doesn't exist (mirrors a wrong id/separator); 'seed' is on KSampler 3.
        wf = _direct_workflow()
        with pytest.raises(ValueError, match=r"Did you mean:.*3\.seed \(KSampler\)"):
            _apply_one_slot(wf, "999.seed", 1, graph)

    def test_unknown_widget_name_gets_no_false_suggestion(self, graph: Graph):
        # No node carries 'nonexistent' → original error, no "Did you mean".
        wf = _direct_workflow()
        with pytest.raises(ValueError) as ei:
            _apply_one_slot(wf, "3.nonexistent", 1, graph)
        assert "Did you mean" not in str(ei.value)

    def test_shape_error_is_not_enriched(self, graph: Graph):
        # The widget resolved fine; a shape rejection must pass through untouched.
        wf = _direct_workflow()
        with pytest.raises(ValueError) as ei:
            _apply_one_slot(wf, "3.seed", "not_an_int", graph)
        assert "Did you mean" not in str(ei.value)


# ===========================================================================
# TestTemplateModeSlots
# ===========================================================================


class TestTemplateModeSlots:
    """Tests _extract_frontend_slots and _apply_one_slot in template/subgraph mode."""

    def test_extract_template_slots(self, graph: Graph):
        wf = _template_workflow()
        slots = _extract_frontend_slots(wf, graph)
        assert len(slots) == 2
        by_addr = {s["address"]: s for s in slots}
        assert "1.text" in by_addr
        assert "1.seed" in by_addr
        assert by_addr["1.text"]["current_value"] == "hello world"
        assert by_addr["1.seed"]["current_value"] == 42

    def test_template_mode_takes_priority(self, graph: Graph):
        wf = _template_workflow()
        slots = _extract_frontend_slots(wf, graph)
        # Only the 2 template-declared inputs, not direct widget slots
        assert len(slots) == 2
        assert all(s["node_type"] == "MyTemplate" for s in slots)

    def test_apply_template_slot_text(self, graph: Graph):
        wf = _template_workflow()
        _apply_one_slot(wf, "1.text", "new prompt", graph)
        interior_nodes = wf["definitions"]["subgraphs"][0]["nodes"]
        clip_node = next(n for n in interior_nodes if n["id"] == 10)
        assert clip_node["widgets_values"][0] == "new prompt"

    def test_apply_template_slot_seed(self, graph: Graph):
        wf = _template_workflow()
        _apply_one_slot(wf, "1.seed", 999, graph)
        interior_nodes = wf["definitions"]["subgraphs"][0]["nodes"]
        ks_node = next(n for n in interior_nodes if n["id"] == 11)
        assert ks_node["widgets_values"][0] == 999


# ===========================================================================
# TestSubgraphIsolation
# ===========================================================================


class TestSubgraphIsolation:
    """Two instances of one subgraph definition must not alias on interior write."""

    def test_nested_slot_write_isolates_instances(self, graph: Graph):
        """Writing 10/9.text must not affect instance 12's interior node."""
        from comfy_cli.cql.engine import _apply_one_slot

        wf = {
            "nodes": [
                {"id": 10, "type": "uuid-def-1"},
                {"id": 12, "type": "uuid-def-1"},
            ],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "uuid-def-1",
                        "name": "Sub",
                        "nodes": [
                            {"id": 9, "type": "CLIPTextEncode", "widgets_values": ["orig"]},
                        ],
                    },
                ]
            },
        }
        _apply_one_slot(wf, "10/9.text", "value-for-10", graph)

        # Rebuild the definitions index from the (potentially mutated) workflow
        defs = {d["id"]: d for d in wf["definitions"]["subgraphs"]}

        # Instance 12 must still read 'orig'
        inst12 = next(n for n in wf["nodes"] if n["id"] == 12)
        inst12_def = defs[inst12["type"]]
        assert inst12_def["nodes"][0]["widgets_values"][0] == "orig"

        # Instance 10 got the new value
        inst10 = next(n for n in wf["nodes"] if n["id"] == 10)
        inst10_def = defs[inst10["type"]]
        assert inst10_def["nodes"][0]["widgets_values"][0] == "value-for-10"

    def test_second_write_to_same_instance_no_extra_fork(self, graph: Graph):
        """A second write to the same instance must not create yet another fork."""
        from comfy_cli.cql.engine import _apply_one_slot

        wf = {
            "nodes": [
                {"id": 10, "type": "uuid-def-1"},
                {"id": 12, "type": "uuid-def-1"},
            ],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "uuid-def-1",
                        "name": "Sub",
                        "nodes": [
                            {"id": 9, "type": "CLIPTextEncode", "widgets_values": ["orig"]},
                        ],
                    },
                ]
            },
        }
        _apply_one_slot(wf, "10/9.text", "FIRST", graph)
        _apply_one_slot(wf, "10/9.text", "SECOND", graph)

        # Should still be exactly 2 definitions total (one fork + one original)
        assert len(wf["definitions"]["subgraphs"]) == 2

        # Instance 10 has the latest value
        defs = {d["id"]: d for d in wf["definitions"]["subgraphs"]}
        inst10 = next(n for n in wf["nodes"] if n["id"] == 10)
        inst10_def = defs[inst10["type"]]
        assert inst10_def["nodes"][0]["widgets_values"][0] == "SECOND"

        # Instance 12 still has the original value
        inst12 = next(n for n in wf["nodes"] if n["id"] == 12)
        inst12_def = defs[inst12["type"]]
        assert inst12_def["nodes"][0]["widgets_values"][0] == "orig"

    def test_rejected_replay_does_not_leave_a_shared_definition_fork(self, graph: Graph):
        from comfy_cli import workflow_ops

        wf = {
            "nodes": [{"id": 10, "type": "uuid-def-1"}, {"id": 12, "type": "uuid-def-1"}],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "uuid-def-1",
                        "name": "Sub",
                        "nodes": [{"id": 9, "type": "CLIPTextEncode", "widgets_values": ["orig"]}],
                    }
                ]
            },
        }
        before = copy.deepcopy(wf)
        op = workflow_ops._new_op(
            "set_widget",
            "agent",
            1,
            node_id="10/9",
            widget="missing",
            value="x",
            path=["10", "9"],
            inner_widget="missing",
        )

        with pytest.raises(ValueError, match="not found"):
            workflow_ops.apply_op(wf, op, graph)

        assert wf == before

    def test_single_instance_no_fork(self, graph: Graph):
        """When only one instance of a def exists, no fork is created."""
        from comfy_cli.cql.engine import _apply_one_slot

        wf = {
            "nodes": [
                {"id": 10, "type": "uuid-def-1"},
            ],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "uuid-def-1",
                        "name": "Sub",
                        "nodes": [
                            {"id": 9, "type": "CLIPTextEncode", "widgets_values": ["orig"]},
                        ],
                    },
                ]
            },
        }
        _apply_one_slot(wf, "10/9.text", "NEW", graph)

        # No extra definition was appended
        assert len(wf["definitions"]["subgraphs"]) == 1
        # The single def got the new value directly
        assert wf["definitions"]["subgraphs"][0]["nodes"][0]["widgets_values"][0] == "NEW"


# ===========================================================================
# TestExpandVariations
# ===========================================================================


class TestExpandVariations:
    """Tests graph.expand_variations."""

    def test_produces_n_independent_copies(self, graph: Graph):
        wf = _direct_workflow()
        variations = [
            {"3.seed": 100},
            {"3.seed": 200},
            {"3.seed": 300},
        ]
        results, _ = graph.expand_variations(wf, variations)
        assert len(results) == 3
        # Each has its own seed
        assert results[0]["nodes"][0]["widgets_values"][0] == 100
        assert results[1]["nodes"][0]["widgets_values"][0] == 200
        assert results[2]["nodes"][0]["widgets_values"][0] == 300
        # Mutating one doesn't affect others
        results[0]["nodes"][0]["widgets_values"][0] = -1
        assert results[1]["nodes"][0]["widgets_values"][0] == 200

    def test_original_unchanged(self, graph: Graph):
        wf = _direct_workflow()
        original_seed = wf["nodes"][0]["widgets_values"][0]
        graph.expand_variations(wf, [{"3.seed": 999}])
        assert wf["nodes"][0]["widgets_values"][0] == original_seed

    def test_multi_slot_sweep(self, graph: Graph):
        wf = _direct_workflow()
        variations = [
            {"3.seed": 10, "6.text": "cat"},
            {"3.seed": 20, "6.text": "dog"},
            {"3.seed": 30, "6.text": "fox"},
        ]
        results, _ = graph.expand_variations(wf, variations)
        assert len(results) == 3
        for i, (seed, text) in enumerate([(10, "cat"), (20, "dog"), (30, "fox")]):
            assert results[i]["nodes"][0]["widgets_values"][0] == seed
            assert results[i]["nodes"][1]["widgets_values"][0] == text


# ===========================================================================
# TestBrowse
# ===========================================================================


class TestBrowse:
    """Quick tests for list_types, category_tree, node_count, all_nodes."""

    def test_list_types(self, graph: Graph):
        types = graph.list_types()
        for t in ["CLIP", "CONDITIONING", "IMAGE", "LATENT", "MODEL", "VAE"]:
            assert t in types
        # Should be sorted
        assert types == sorted(types)

    def test_category_tree_has_root(self, graph: Graph):
        tree = graph.category_tree()
        assert "Root" in tree

    def test_node_count(self, graph: Graph):
        assert graph.node_count() == 8

    def test_all_nodes_sorted(self, graph: Graph):
        nodes = graph.all_nodes()
        ids = [m.id for m in nodes]
        assert ids == sorted(ids)


# ===========================================================================
# TestClassifyApiWorkflow
# ===========================================================================


class TestClassifyApiWorkflow:
    def test_meta_key_first_still_ok(self):
        wf = {
            "_meta": {"title": "test"},
            "1": {"class_type": "KSampler", "inputs": {}},
        }
        kind, _ = _classify_api_workflow(wf)
        assert kind == "ok"

    def test_no_nodes_invalid(self):
        wf = {"_meta": {"title": "test"}}
        kind, _ = _classify_api_workflow(wf)
        assert kind == "invalid"

    def test_empty_dict_is_empty(self):
        kind, _ = _classify_api_workflow({})
        assert kind == "empty"

    def test_meta_with_class_type_is_ok(self):
        """A metadata key that happens to have class_type passes shape check.
        Downstream validate_workflow catches unknown class_types."""
        wf = {"_meta": {"class_type": "NotARealNode"}}
        kind, _ = _classify_api_workflow(wf)
        assert kind == "ok"


# ===========================================================================
# TestNullValuedProxy
# ===========================================================================


class TestNullValuedProxy:
    """A proxy that resolves to a legitimately-null widget value must keep the
    curated address and must NOT explode into interior-node slots."""

    def test_null_valued_proxy_stays_curated(self, graph: Graph):
        """CLIPTextEncode.text at index 0 is resolvable; widgets_values=[None]
        means the widget exists but its value is null — the slot must remain
        curated with address '10.text' and current_value None."""
        wf = {
            "nodes": [
                {
                    "id": 10,
                    "type": "uuid-def-2",
                    "properties": {"proxyWidgets": [["9", "text"]]},
                }
            ],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "uuid-def-2",
                        "name": "Sub",
                        "inputs": [{"name": "text", "type": "STRING"}],
                        "nodes": [
                            {
                                "id": 9,
                                "type": "CLIPTextEncode",
                                "widgets_values": [None],
                            }
                        ],
                    }
                ]
            },
        }
        slots = _extract_frontend_slots(wf, graph)
        addrs = [s["address"] for s in slots]
        # Curated address preserved despite null value
        assert "10.text" in addrs
        # Value is explicitly None (not missing)
        by_addr = {s["address"]: s for s in slots}
        assert by_addr["10.text"]["current_value"] is None
        # Did NOT explode into interior slots
        assert not any(a.startswith("10/") for a in addrs)


# ===========================================================================
# TestDottedInputName
# ===========================================================================


def test_slot_address_with_dotted_input_name(graph, monkeypatch):
    """Input names may contain dots; the node path never does, so parse on the
    FIRST dot: 10/9.images.image0 -> node_path '10/9', input 'images.image0'."""
    from comfy_cli.cql import engine

    class _FakeMeta:
        inputs = []  # no declared inputs -> _write_widget skips shape/catalog validation

    real_node = graph.node
    real_order = graph.widget_order_for_node
    monkeypatch.setattr(graph, "node", lambda nt: _FakeMeta() if nt == "DottedWidgetNode" else real_node(nt))
    monkeypatch.setattr(
        graph,
        "widget_order_for_node",
        lambda nt, wv, sn=None: ["images.image0"] if nt == "DottedWidgetNode" else real_order(nt, wv, sn),
    )

    wf = {
        "nodes": [{"id": 10, "type": "uuid-dot"}],
        "definitions": {
            "subgraphs": [
                {
                    "id": "uuid-dot",
                    "name": "Sub",
                    "nodes": [
                        {"id": 9, "type": "DottedWidgetNode", "widgets_values": [None]},
                    ],
                },
            ]
        },
    }
    # Must NOT raise "interior node images not found"; value lands on node 9's dotted widget.
    engine._apply_one_slot(wf, "10/9.images.image0", "X", graph)
    assert wf["definitions"]["subgraphs"][0]["nodes"][0]["widgets_values"][0] == "X"


# ===========================================================================
# SSRF loopback guard on the local object_info fetch
# ===========================================================================


def test_load_from_target_refuses_non_loopback_local_host():
    from comfy_cli.cql.engine import LoadError, _load_from_target

    with pytest.raises(LoadError, match="non-loopback"):
        _load_from_target(mode="local", host="example.com", port=8188)


class TestComboNormalizationAndSuggestions:
    """Port.canonical_combo rewrites a mangled model value (dir prefix / dropped
    subfolder / case drift) to the real option when unambiguous; suggest_combo +
    validate_catalog.did_you_mean point a rejected value at the nearest options."""

    def _port(self):
        from comfy_cli.cql.engine import Port

        return Port(
            name="ckpt_name",
            type="COMBO",
            enum_values=["sd_xl_base.safetensors", "v1-5-pruned.safetensors", "sub/model_x.safetensors"],
        )

    def test_canonical_strips_added_directory_prefix(self):
        p = self._port()
        assert p.canonical_combo("checkpoints/sd_xl_base.safetensors") == "sd_xl_base.safetensors"

    def test_canonical_matches_dropped_subfolder_by_basename(self):
        p = self._port()
        assert p.canonical_combo("model_x.safetensors") == "sub/model_x.safetensors"

    def test_canonical_case_insensitive(self):
        p = self._port()
        assert p.canonical_combo("SD_XL_BASE.SAFETENSORS") == "sd_xl_base.safetensors"

    def test_canonical_exact_value_returns_none(self):
        p = self._port()
        assert p.canonical_combo("sd_xl_base.safetensors") is None

    def test_canonical_unknown_returns_none(self):
        p = self._port()
        assert p.canonical_combo("realisticVisionV60B1.safetensors") is None

    @pytest.mark.parametrize(
        "choices", [["a/dup.safetensors", "b/dup.safetensors"], ["a/dup.safetensors", r"b\dup.safetensors"]]
    )
    def test_canonical_ambiguous_basename_returns_none(self, choices):
        from comfy_cli.cql.engine import Port

        p = Port(name="ckpt_name", type="COMBO", enum_values=choices)
        assert p.canonical_combo("dup.safetensors") is None  # two matches → don't guess

    def test_suggest_returns_close_options(self):
        p = self._port()
        got = p.suggest_combo("sd_xl_bas.safetensors")
        assert "sd_xl_base.safetensors" in got

    def test_validate_catalog_adds_did_you_mean(self):
        p = self._port()
        w = p.validate_catalog("v1-5-prund.safetensors")  # typo
        assert w and w[0]["code"] == "unknown_enum_value"
        assert "did_you_mean" in w[0]
        assert "v1-5-pruned.safetensors" in w[0]["did_you_mean"]

    def test_validate_catalog_suggests_windows_model_paths_by_filename(self):
        from comfy_cli.cql.engine import Port

        installed = r"Models\Checkpoint Collection\Production\model_x.safetensors"
        port = Port(name="ckpt_name", type="COMBO", enum_values=[installed])

        [warning] = port.validate_catalog(r"Different Library\Archived\Exports\model_x.safetensors")
        assert warning["code"] == "unknown_enum_value"
        assert warning["did_you_mean"] == [installed]


# ===========================================================================
# TestDynamicComboInputs — selection-key enum + dotted sub-inputs
# ===========================================================================


@pytest.fixture
def graph_dynamic() -> Graph:
    """Graph built from a synthetic dynamic-combo fixture:
    a COMFY_DYNAMICCOMBO_V3 `model` input with two options carrying different
    required sub-inputs (INT with min/max, an enum), one of which nests a
    second dynamic combo (`model.mode` → `model.mode.budget`)."""
    import json
    from pathlib import Path

    fixture = Path(__file__).parent.parent / "fixtures" / "dynamic_combo_object_info.json"
    return Graph.from_object_info(json.loads(fixture.read_text()))


class TestDynamicComboInputs:
    """COMFY_DYNAMICCOMBO_V3 inputs (ClaudeNode.model, …): the flat value must
    be a known selection key, and the selected option's required sub-inputs
    must be present as dotted keys — mirroring the server's
    _expand_schema_for_dynamic + required_input_missing checks."""

    def _node(self, inputs: dict) -> dict:
        return {"1": {"class_type": "ClaudeNode", "inputs": inputs}}

    def test_valid_selection_with_all_sub_keys(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "fast",
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        assert result["warnings"] == []

    def test_missing_required_sub_key_errors(self, graph_dynamic: Graph):
        """Repro 1: {"model": "Opus 4.6"} with no sub-keys."""
        wf = self._node({"prompt": "hi", "model": "Opus 4.6"})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing"]
        assert {e["field"] for e in missing} == {"model.max_tokens", "model.mode"}

    def test_invalid_selection_key_errors(self, graph_dynamic: Graph):
        """Repro 2: unknown selection is a hard unknown_enum_value
        carrying the full valid_options list."""
        wf = self._node({"prompt": "hi", "model": "NotARealModel", "model.bogus_key": 5})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "unknown_enum_value")
        assert err["field"] == "model"
        assert err["valid_options"] == ["Opus 4.6", "Haiku 4.5"]
        # Sub-keys of an unknown selection can't be judged — no pile-on warning.
        assert "unknown_input" not in [w["code"] for w in result["warnings"]]

    def test_garbage_dotted_key_warns(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "fast",
                "model.bogus_key": 5,
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        # Extra keys are ignored by the server → warning, not error.
        assert result["valid"] is True, result["errors"]
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "model.bogus_key"
        assert "model.max_tokens" in warn["hint"]

    def test_out_of_range_sub_value_errors(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 999999,
                "model.mode": "fast",
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "above_max")
        assert err["field"] == "model.max_tokens"

    def test_sub_value_shape_mismatch_errors(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": "lots",
                "model.mode": "fast",
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "shape_mismatch")
        assert err["field"] == "model.max_tokens"
        assert "model.max_tokens" in err["message"]

    def test_enum_sub_input_membership_checked(self, graph_dynamic: Graph):
        """A COMBO sub-input of the selected option gets the same hard enum
        check as a top-level combo."""
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Haiku 4.5",
                "model.max_tokens": 100,
                "model.style": "florid",
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "unknown_enum_value")
        assert err["field"] == "model.style"
        assert err["valid_options"] == ["concise", "detailed"]

    def test_required_dynamic_port_absent_errors(self, graph_dynamic: Graph):
        wf = self._node({"prompt": "hi"})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "required_input_missing")
        assert err["field"] == "model"
        assert "Opus 4.6" in err["hint"]

    def test_nested_selection_missing_required_sub_key(self, graph_dynamic: Graph):
        """Nested dynamic combo: mode=thinking requires model.mode.budget."""
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "thinking",
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        missing = [e for e in result["errors"] if e["code"] == "required_input_missing"]
        assert {e["field"] for e in missing} == {"model.mode.budget"}

    def test_nested_selection_valid_with_budget(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "thinking",
                "model.mode.budget": 2048,
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        assert result["warnings"] == []

    def test_nested_invalid_selection_errors_without_pile_on(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "warp",
                "model.mode.budget": 2048,
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "unknown_enum_value")
        assert err["field"] == "model.mode"
        assert err["valid_options"] == ["fast", "thinking"]
        # model.mode.budget sits under the unresolved selection — no warning.
        assert result["warnings"] == []

    def test_optional_sub_input_absent_is_fine_but_range_checked_when_present(self, graph_dynamic: Graph):
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "fast",
                "model.temperature": 3.5,
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "above_max")
        assert err["field"] == "model.temperature"

    def test_link_valued_selection_is_skipped(self, graph_dynamic: Graph):
        """A 2-list selection value is a link — treated as a no-op (no crash,
        no selection error), matching plain-link handling elsewhere."""
        wf = {
            "0": {
                "class_type": "ClaudeNode",
                "inputs": {"prompt": "src", "model": "Haiku 4.5", "model.max_tokens": 1, "model.style": "concise"},
            },
            "1": {"class_type": "ClaudeNode", "inputs": {"prompt": "hi", "model": ["0", 0]}},
        }
        result = graph_dynamic.validate_workflow(wf)
        codes = [e["code"] for e in result["errors"]]
        assert "unknown_enum_value" not in codes
        assert "required_input_missing" not in codes

    def test_malformed_options_are_skipped(self):
        """Non-dict options and options missing key/inputs parse to nothing —
        validation degrades to the old lenient behavior instead of crashing."""
        info = {
            "Foo": {
                "input": {
                    "required": {
                        "shape": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    "not-a-dict",
                                    {"key": 42, "inputs": {"required": {}}},
                                    {"key": "no-inputs"},
                                    {"key": "square", "inputs": "not-a-dict"},
                                ]
                            },
                        ]
                    }
                },
                "input_order": {"required": ["shape"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "Foo",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "Foo", "inputs": {"shape": "anything"}}})
        assert isinstance(result["valid"], bool)  # must not raise

    def test_unparseable_options_container_stays_lenient(self):
        """When the options CONTAINER itself doesn't parse (empty, non-list,
        garbage) — not just an individual entry — the validator has no basis to
        judge the selection and must stay lenient rather than hard-rejecting
        every value against a self-refuting zero-key set (skishore23 review)."""
        for options_value in ([], "garbage", [1, 2, 3]):
            info = {
                "Foo": {
                    "input": {"required": {"shape": ["COMFY_DYNAMICCOMBO_V3", {"options": options_value}]}},
                    "input_order": {"required": ["shape"]},
                    "output": [],
                    "output_name": [],
                    "output_node": True,
                    "display_name": "Foo",
                    "python_module": "nodes",
                }
            }
            g = Graph.from_object_info(info)
            result = g.validate_workflow({"1": {"class_type": "Foo", "inputs": {"shape": "Opus 4.6"}}})
            assert result["valid"] is True, (options_value, result["errors"])

    def test_option_missing_key_excluded_from_valid_options(self):
        """An option dict without `key` must not leak a JSON `null` into the
        agent-facing valid_options/suggestions lists (skishore23 review)."""
        info = {
            "Foo": {
                "input": {
                    "required": {
                        "shape": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"inputs": {}}, {"key": "square", "inputs": {}}]},
                        ]
                    }
                },
                "input_order": {"required": ["shape"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "Foo",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "Foo", "inputs": {"shape": "bogus"}}})
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "unknown_enum_value")
        assert None not in err["valid_options"]
        assert err["valid_options"] == ["square"]
        assert "1 known options" in err["message"]

    def test_describe_exposes_selection_keys(self, graph_dynamic: Graph):
        desc = graph_dynamic.morphism_to_dict(graph_dynamic.node("ClaudeNode"))
        model = next(i for i in desc["inputs"] if i["name"] == "model")
        assert model["selection_keys"] == ["Opus 4.6", "Haiku 4.5"]
        # enum_values contract untouched: selection keys are not flat choices.
        assert model["choices"] == []
        prompt = next(i for i in desc["inputs"] if i["name"] == "prompt")
        assert "selection_keys" not in prompt

    # -- Cursor-review hardening (PR #573 panel findings) -------------------

    def test_stale_link_valued_sub_key_no_hard_edge_error(self, graph_dynamic: Graph):
        """A stale dynamic sub-key left over from a previous selection is
        IGNORED by the server even when link-valued — the generic edge checks
        must not hard-error (dangling_edge) on it; it only warns."""
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "fast",
                # stale key from a previous selection, pointing at a node that
                # no longer exists
                "model.old_image": ["99", 0],
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        codes = [e["code"] for e in result["errors"]]
        assert "dangling_edge" not in codes
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "model.old_image"

    def test_deep_stray_key_attributed_to_nested_level(self, graph_dynamic: Graph):
        """A stray key under a RESOLVED nested combo is attributed to that
        level (model.mode='fast'), not the top-level model selection."""
        wf = self._node(
            {
                "prompt": "hi",
                "model": "Opus 4.6",
                "model.max_tokens": 800,
                "model.mode": "fast",
                "model.mode.bogus": 1,
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "model.mode.bogus"
        assert "model.mode='fast'" in warn["message"]
        assert "'fast' takes no sub-inputs" in warn["hint"]

    def test_required_missing_hint_truncates_many_selection_keys(self):
        """A dynamic combo with hundreds of options must not dump them all
        into the required_input_missing error — the first few, a count, and
        the query that lists the rest."""
        options = [{"key": f"ckpt-{i:03d}", "inputs": {"required": {}, "optional": {}}} for i in range(30)]
        info = {
            "Loader": {
                "input": {"required": {"model": ["COMFY_DYNAMICCOMBO_V3", {"options": options}]}},
                "input_order": {"required": ["model"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "Loader",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "Loader", "inputs": {}}})
        err = next(e for e in result["errors"] if e["code"] == "required_input_missing")
        hint = err["hint"]
        assert err["suggestions"] == ["ckpt-000", "ckpt-001", "ckpt-002", "ckpt-003", "ckpt-004"]
        assert err["option_count"] == 30
        assert "valid_options" not in err
        assert "ckpt-005" not in json.dumps(err)
        assert "of 30 options" in hint
        assert 'inputs.#(name=="model").selection_keys' in hint

    def test_stale_sub_key_warning_survives_on_unreachable_node(self):
        """dyn_errors/dyn_warnings used to be bundled into one reachability
        gate together with the required-presence checks. But the stale-key
        exemption in the generic per-input loop (which needs dyn_valid_keys/
        dyn_unresolved) runs for EVERY node regardless of reachability — so
        an unreachable node's dangling stray dynamic sub-key was silently
        exempted from the generic dangling_edge check with the compensating
        unknown_input warning dropped right alongside it (since THAT was
        reachability-gated), leaving zero diagnostics where an ordinary
        (non-dynamic) unreachable node's stray key would still warn."""
        info = {
            "DynNode": {
                "input": {
                    "required": {
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": "A", "inputs": {"required": {"max_tokens": ["INT", {"default": 1}]}}}
                                ]
                            },
                        ]
                    }
                },
                "input_order": {"required": ["model"]},
                "output": ["STRING"],
                "output_name": ["text"],
                "display_name": "DynNode",
                "python_module": "nodes",
            },
            "Sink": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "Sink",
                "python_module": "nodes",
            },
        }
        g = Graph.from_object_info(info)
        wf = {
            # DynNode feeds nothing — unreachable, but still validated for
            # non-required-presence diagnostics.
            "1": {
                "class_type": "DynNode",
                "inputs": {"model": "A", "model.max_tokens": 5, "model.old_image": ["99", 0]},
            },
            "2": {"class_type": "Sink", "inputs": {}},
        }
        result = g.validate_workflow(wf)
        assert "dangling_edge" not in [e["code"] for e in result["errors"]]
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "model.old_image"

    def test_required_missing_hint_not_self_refuting_when_options_unparseable(self):
        """A REQUIRED selector that's both absent AND backed by an unreadable
        options container used to emit "set 'shape' to one of its options: "
        with nothing after the colon — self-refuting, since `keys` is empty.
        The hint must say the schema didn't parse instead."""
        info = {
            "BadDyn": {
                "input": {"required": {"shape": ["COMFY_DYNAMICCOMBO_V3", {"options": "garbage"}]}},
                "input_order": {"required": ["shape"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "BadDyn",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "BadDyn", "inputs": {}}})
        err = next(e for e in result["errors"] if e["code"] == "required_input_missing")
        assert err["field"] == "shape"
        assert "one of its options: " not in err["hint"]
        assert "didn't parse" in err["hint"]

    def test_optional_absent_selector_stray_dangling_key_warns_not_errors(self):
        """An OPTIONAL selector that's simply absent is a legitimate state —
        no error for the selector. A stale dotted sub-key left under it is
        just as unused by the server as one under a resolved-but-unmatched
        selection (schema expansion is a no-op either way), so it must get
        the same unknown_input warning, not a false dangling_edge hard error
        just because the target node doesn't exist."""
        info = {
            "OptDyn": {
                "input": {
                    "optional": {
                        "mode": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"key": "go", "inputs": {"required": {"a": ["INT", {}]}}}]},
                        ]
                    }
                },
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "OptDyn", "inputs": {"mode.a": ["99", 0]}}})
        assert result["valid"] is True, result["errors"]
        assert "dangling_edge" not in [e["code"] for e in result["errors"]]
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "mode.a"

    def test_unset_optional_selector_warning_says_unset_not_none(self):
        """An absent optional selector has no entry in `resolved` OR in the
        node's inputs, so formatting its selection would render `mode=None` —
        which reads as "you set it to null" and sends the reader looking for a
        value they never wrote. The warning must name the selector as UNSET,
        and point at the options that would make the sub-key apply."""
        info = {
            "OptDyn": {
                "input": {
                    "optional": {
                        "mode": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {"key": "go", "inputs": {"required": {"a": ["INT", {}]}}},
                                    {"key": "stop", "inputs": {"required": {}}},
                                ]
                            },
                        ]
                    }
                },
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "OptDyn", "inputs": {"mode.a": 5}}})
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "mode.a"
        assert "not set" in warn["message"]
        # The old wording; a regression here is exactly the confusion this guards.
        assert "None" not in warn["message"]
        assert "None" not in warn["hint"]
        assert "go, stop" in warn["hint"]

    def test_selector_explicitly_set_to_none_still_reports_the_value(self):
        """The unset-selector wording must NOT swallow a selector the user
        really did set to null: that key IS present, so it keeps the
        `mode=None` phrasing (an unmatched selection), not "not set"."""
        info = {
            "OptDyn": {
                "input": {
                    "optional": {
                        "mode": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"key": "go", "inputs": {"required": {"a": ["INT", {}]}}}]},
                        ]
                    }
                },
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }
        g = Graph.from_object_info(info)
        result = g.validate_workflow({"1": {"class_type": "OptDyn", "inputs": {"mode": None, "mode.a": 5}}})
        # An unmatched selection is a hard error on the selector itself, and
        # its prefix goes unresolved -> the sub-key warning is suppressed as
        # redundant. Either way, nothing claims the selector was "not set".
        assert "not set" not in " ".join(w["message"] for w in result["warnings"])
        err = next(e for e in result["errors"] if e["code"] == "unknown_enum_value")
        assert err["field"] == "mode"

    def test_unknown_input_hint_truncates_many_valid_sub_keys(self):
        """The `valid sub-keys for this selection` hint on an unknown_input
        warning must truncate like its sibling required/unknown-enum hints —
        a resolved option with many sub-inputs shouldn't dump them all."""
        required = {f"field{i:02d}": ["INT", {"default": 0}] for i in range(20)}
        info = {
            "Loader": {
                "input": {
                    "required": {
                        "model": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {"options": [{"key": "big", "inputs": {"required": required, "optional": {}}}]},
                        ]
                    }
                },
                "input_order": {"required": ["model"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "Loader",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)
        inputs = {"model": "big", **{f"model.field{i:02d}": i for i in range(20)}, "model.bogus": 1}
        result = g.validate_workflow({"1": {"class_type": "Loader", "inputs": inputs}})
        warn = next(w for w in result["warnings"] if w["code"] == "unknown_input")
        assert warn["field"] == "model.bogus"
        assert "and 12 more" in warn["hint"]
        assert warn["hint"].count(",") == 7  # 8 shown keys -> 7 separators

    def test_deeply_nested_dynamic_options_degrade_without_recursion_error(self):
        """A hostile object_info with pathologically nested dynamic combos
        (deeper than _MAX_SUBGRAPH_DEPTH) parses leniently instead of
        crashing from_object_info with a RecursionError."""
        spec = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "leaf", "inputs": {"required": {}}}]}]
        for _ in range(200):
            spec = [
                "COMFY_DYNAMICCOMBO_V3",
                {"options": [{"key": "deeper", "inputs": {"required": {"next": spec}}}]},
            ]
        info = {
            "Nest": {
                "input": {"required": {"root": spec}},
                "input_order": {"required": ["root"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "display_name": "Nest",
                "python_module": "nodes",
            }
        }
        g = Graph.from_object_info(info)  # must not raise
        result = g.validate_workflow({"1": {"class_type": "Nest", "inputs": {"root": "deeper"}}})
        assert isinstance(result["valid"], bool)  # deep recursion is bounded, not a crash

    def test_depth_cap_and_malformed_sub_def_mark_prefix_unresolved(self):
        """The depth-cap bail and a resolved option whose `inputs` isn't a
        dict both DID resolve the selection but can't enumerate its
        sub-inputs — the same "cannot judge" class as an absent/invalid/
        link-valued selector. Both must report the unresolved prefix (not an
        empty set) so the generic driver loop keeps hard-checking any stray
        sub-key there instead of silently exempting it, and the
        `_check_dynamic_combos` warning loop doesn't confidently — and
        wrongly — mislabel an unparsed sub-key as "matches no sub-input"."""
        from comfy_cli.cql.engine import _MAX_DYNAMIC_COMBO_DEPTH, _check_dynamic_combo_input

        spec = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "go", "inputs": {"required": {}}}]}]
        _, _, valid_keys, unresolved = _check_dynamic_combo_input(
            "1", "Node", "root", spec, True, {"root": "go"}, {}, depth=_MAX_DYNAMIC_COMBO_DEPTH
        )
        assert valid_keys == set()
        assert unresolved == {"root."}

        spec2 = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "go", "inputs": "not-a-dict"}]}]
        _, _, valid_keys2, unresolved2 = _check_dynamic_combo_input(
            "1", "Node", "root", spec2, True, {"root": "go"}, {}
        )
        assert valid_keys2 == set()
        assert unresolved2 == {"root."}


class TestDynamicComboAutogrowSub:
    """Autogrow sub-inputs carried by a dynamic-combo option (e.g. an option
    whose schema declares `images` as COMFY_AUTOGROW_V3): slot keys wire as
    `model.images.image0`, … — mirroring the top-level autogrow path."""

    INFO = {
        "Src": {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output": ["IMAGE"],
            "output_name": ["image"],
            "display_name": "Src",
            "python_module": "nodes",
        },
        "Batch": {
            "input": {
                "required": {
                    "model": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "multi",
                                    "inputs": {"required": {"images": ["COMFY_AUTOGROW_V3", {}]}, "optional": {}},
                                },
                                {"key": "none", "inputs": {"required": {}, "optional": {}}},
                            ]
                        },
                    ]
                }
            },
            "input_order": {"required": ["model"]},
            "output": [],
            "output_name": [],
            "output_node": True,
            "display_name": "Batch",
            "python_module": "nodes",
        },
    }

    def _graph(self) -> Graph:
        return Graph.from_object_info(self.INFO)

    def test_wired_slot_keys_are_valid(self):
        wf = {
            "0": {"class_type": "Src", "inputs": {}},
            "1": {
                "class_type": "Batch",
                "inputs": {"model": "multi", "model.images.image0": ["0", 0], "model.images.image1": ["0", 0]},
            },
        }
        result = self._graph().validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        # Slot keys must NOT surface as unknown_input noise.
        assert [w for w in result["warnings"] if w["code"] == "unknown_input"] == []

    def test_autogrow_sub_with_no_slots_is_lenient(self):
        """Unlike a TOP-LEVEL autogrow input, a required autogrow sub-input
        nested inside a dynamic-combo option is NOT slot-count checked here:
        real schemas (Seedream's `model.images`) routinely declare `required`
        with an effective `min: 0`, so the converter legitimately emits zero
        slot keys. See TestValidateDynamicCombo.test_converted_seedream_workflow_is_valid."""
        wf = {"1": {"class_type": "Batch", "inputs": {"model": "multi"}}}
        result = self._graph().validate_workflow(wf)
        assert result["valid"] is True, result["errors"]

    def test_slot_edges_still_checked(self):
        """Valid slot keys keep the generic edge checks — a slot pointing at a
        missing node is still a dangling_edge error."""
        wf = {"1": {"class_type": "Batch", "inputs": {"model": "multi", "model.images.image0": ["99", 0]}}}
        result = self._graph().validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "dangling_edge")
        assert err["field"] == "model.images.image0"

    def test_bare_wired_sub_input_errors_like_top_level(self):
        """Wiring the autogrow sub-input's base name directly as a single
        connection (`model.images: [src, idx]`, no `.imageN` slot) is the
        exact same mistake `autogrow_bare_input` catches at the top level —
        the server still expects one slot key per connection. The top-level
        driver loop never sees this dotted key (`autogrow_ports` only tracks
        top-level names), so without a dedicated check it silently validated
        as an ordinary link."""
        wf = {
            "0": {"class_type": "Src", "inputs": {}},
            "1": {"class_type": "Batch", "inputs": {"model": "multi", "model.images": ["0", 0]}},
        }
        result = self._graph().validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "autogrow_bare_input")
        assert err["field"] == "model.images"
        assert "model.images.image0" in err["hint"]


class TestAutogrowMinSlots:
    """The server places autogrow slots ``i < min`` in its ``required``
    section whenever the template's own inner input is required
    (``Autogrow._expand_schema_for_dynamic``: ``if i < min and
    template_required``), and rejects the prompt when they aren't wired.
    Both the top-level group and a dynamic-combo-nested one must mirror that.

    The fixture's two groups mirror live nodes on ComfyUI master:
    ``AutogrowTopNode.images`` is ``MeshyMultiImageToModelNode.images``
    (``TemplatePrefix(min=2, max=4)``), and ``AutogrowNestedNode.model``'s
    ``strict`` option is ``GrokVideoReferenceNode.model``
    (``TemplateNames(reference_1…7, min=1)``).
    """

    def _wf(self, node: dict, *, reachable: bool = True) -> dict:
        """`node` plus an IMAGE producer and a Sink output node. `reachable`
        controls whether the Sink actually consumes the node — the server
        prunes (and never validates) anything an output can't reach."""
        return {
            "0": {"class_type": "ImageSrc", "inputs": {}},
            "1": node,
            "2": {"class_type": "Sink", "inputs": {"image": ["1", 0]} if reachable else {}},
        }

    # -- nested (dynamic-combo sub-input) --------------------------------

    def test_nested_min_one_with_zero_slots_errors(self, graph_dynamic: Graph):
        """Zero slots reports `autogrow_no_slots` at BOTH depths — the same
        authoring mistake must not carry two different codes depending on
        nesting, or a consumer filtering on one silently misses the other."""
        wf = self._wf({"class_type": "AutogrowNestedNode", "inputs": {"model": "strict"}})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        errs = [e for e in result["errors"] if e["code"] == "autogrow_no_slots"]
        assert len(errs) == 1
        assert errs[0]["node_id"] == "1"
        assert errs[0]["field"] == "model.refs"
        assert "places 1 of them in `required`" in errs[0]["message"]
        assert "model.refs.reference_1" in errs[0]["hint"]
        assert [e["code"] for e in result["errors"] if e["code"] == "autogrow_below_min"] == []

    def test_nested_min_one_with_one_slot_is_clean(self, graph_dynamic: Graph):
        wf = self._wf(
            {
                "class_type": "AutogrowNestedNode",
                "inputs": {"model": "strict", "model.refs.reference_1": ["0", 0]},
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]
        # The wired slot must stay a known key, not unknown_input noise.
        assert result["warnings"] == []

    def test_nested_below_min_still_accepts_the_slots_that_are_wired(self, graph_dynamic: Graph):
        """A short count is ONE error about the count — the slots that ARE
        present stay valid keys, rather than regressing into `unknown_input`
        noise on top of it."""
        wf = self._wf(
            {
                "class_type": "AutogrowNestedNode",
                "inputs": {"model": "strict_pair", "model.refs.reference_1": ["0", 0]},
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert [e["code"] for e in result["errors"]] == ["autogrow_below_min"]
        assert "'model.refs.reference_2'" in result["errors"][0]["message"]
        assert result["warnings"] == []

    def test_nested_seedream_style_min_zero_stays_lenient(self, graph_dynamic: Graph):
        """Regression pin: a group declaring `min: 0` INSIDE the option's
        `required` section legitimately emits no slot keys at all (Seedream's
        `model.images`), and the server accepts it."""
        wf = self._wf({"class_type": "AutogrowNestedNode", "inputs": {"model": "lenient"}})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]

    def test_optional_section_template_ignores_min(self, graph_dynamic: Graph):
        """`min: 1`, but the template's inner input sits in the TEMPLATE's
        `optional` section — the server's `template_required` gate is False,
        so it never promotes a slot to `required` ("if not required, min can
        be ignored")."""
        wf = self._wf({"class_type": "AutogrowNestedNode", "inputs": {"model": "optional_template"}})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]

    def test_nested_below_min_on_unreachable_node_is_not_a_hard_error(self, graph_dynamic: Graph):
        """The server prunes a node no output reaches and never validates it,
        so the count check must not reject one either."""
        wf = self._wf({"class_type": "AutogrowNestedNode", "inputs": {"model": "strict"}}, reachable=False)
        result = graph_dynamic.validate_workflow(wf)
        assert result["errors"] == []

    # -- top level --------------------------------------------------------

    def test_top_level_partial_fill_below_min_errors(self, graph_dynamic: Graph):
        """The false negative this closes: one wired slot against `min: 2`
        used to pass, because the old check only looked for zero slots."""
        wf = self._wf({"class_type": "AutogrowTopNode", "inputs": {"images.image0": ["0", 0]}})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "autogrow_below_min")
        assert err["node_id"] == "1"
        assert err["field"] == "images"
        assert "missing 1 of the 2 slot(s)" in err["message"]
        assert "'images.image1'" in err["message"]

    def test_top_level_sparse_slots_meet_the_count_but_not_the_names(self, graph_dynamic: Graph):
        """Two slots against `min: 2` — but the server expands `image0…image3`
        and marks `image0`/`image1` required, so a workflow that skipped
        `image0` is still a reject. Counting alone would pass this.

        Gaps are not hypothetical: `workflow_ops._first_free_autogrow_index`
        exists because legacy workflows carry them."""
        wf = self._wf(
            {
                "class_type": "AutogrowTopNode",
                "inputs": {"images.image1": ["0", 0], "images.image2": ["0", 0]},
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        err = next(e for e in result["errors"] if e["code"] == "autogrow_below_min")
        assert "'images.image0'" in err["message"]
        # Only the genuinely missing one is named — `images.image1` is wired.
        assert "'images.image1'" not in err["message"]

    def test_top_level_undeclared_slot_names_do_not_count(self, graph_dynamic: Graph):
        """Keys under the prefix that the schema never declares (`images.bogus`)
        are not slots the server expands, so they cannot satisfy the minimum."""
        wf = self._wf(
            {
                "class_type": "AutogrowTopNode",
                "inputs": {"images.image0": ["0", 0], "images.bogus": ["0", 0]},
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        err = next(e for e in result["errors"] if e["code"] == "autogrow_below_min")
        assert "'images.image1'" in err["message"]

    def test_nested_sparse_slots_meet_the_count_but_not_the_names(self, graph_dynamic: Graph):
        """The nested path owes the same precision: `min: 2` over
        `reference_1…3` requires those first two names specifically."""
        wf = self._wf(
            {
                "class_type": "AutogrowNestedNode",
                "inputs": {
                    "model": "strict_pair",
                    "model.refs.reference_2": ["0", 0],
                    "model.refs.reference_3": ["0", 0],
                },
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert [e["code"] for e in result["errors"]] == ["autogrow_below_min"]
        assert "'model.refs.reference_1'" in result["errors"][0]["message"]
        # The wired slots stay known keys even while the count is short.
        assert result["warnings"] == []

    def test_top_level_at_min_is_clean(self, graph_dynamic: Graph):
        wf = self._wf(
            {
                "class_type": "AutogrowTopNode",
                "inputs": {"images.image0": ["0", 0], "images.image1": ["0", 0]},
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is True, result["errors"]

    def test_top_level_zero_slots_keeps_the_no_slots_code(self, graph_dynamic: Graph):
        """Zero slots keeps reporting `autogrow_no_slots` — the existing code
        and wording — rather than being reclassified as below-min."""
        wf = self._wf({"class_type": "AutogrowTopNode", "inputs": {}})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        codes = [e["code"] for e in result["errors"]]
        assert "autogrow_no_slots" in codes
        assert "autogrow_below_min" not in codes

    def test_top_level_bare_wiring_does_not_also_report_a_count_error(self, graph_dynamic: Graph):
        """`images: [src, idx]` is the `autogrow_bare_input` mistake; piling a
        count error on top of it would just be noise."""
        wf = self._wf({"class_type": "AutogrowTopNode", "inputs": {"images": ["0", 0]}})
        result = graph_dynamic.validate_workflow(wf)
        codes = [e["code"] for e in result["errors"]]
        assert codes == ["autogrow_bare_input"]

    def test_top_level_below_min_on_unreachable_node_is_not_a_hard_error(self, graph_dynamic: Graph):
        wf = self._wf({"class_type": "AutogrowTopNode", "inputs": {"images.image0": ["0", 0]}}, reachable=False)
        result = graph_dynamic.validate_workflow(wf)
        assert result["errors"] == []

    def test_top_level_zero_slots_names_the_minimum_it_owes(self, graph_dynamic: Graph):
        """The zero-slot message/hint must state the count the gate actually
        applies: with `min: 2`, a user who follows a "wire one key" hint gets
        rejected a second time by `autogrow_below_min`."""
        wf = self._wf({"class_type": "AutogrowTopNode", "inputs": {}})
        result = graph_dynamic.validate_workflow(wf)
        err = next(e for e in result["errors"] if e["code"] == "autogrow_no_slots")
        assert "places 2 of them in `required`" in err["message"]
        assert "wire 2 key(s)" in err["hint"]

    @pytest.mark.parametrize(
        "bad",
        [None, "", [], ["0", 0, 1], [["0", 0], ["0", 0], ["0", 0]]],
        ids=["null", "empty-string", "empty-list", "three-tuple", "list-of-links"],
    )
    def test_base_key_wired_as_a_non_link_is_still_slot_checked(self, graph_dynamic: Graph, bad):
        """Only a bare `[src, idx]` link is `autogrow_bare_input`, so only that
        exact shape may skip the slot check. Any other value on the base key
        raises no error anywhere else (`validate_shape` no-ops for
        COMFY_AUTOGROW_V3 and `_check_required_present` exempts autogrow
        ports), so skipping on mere presence silenced the check for free while
        the server still rejected the node for the missing `images.image0`."""
        wf = self._wf({"class_type": "AutogrowTopNode", "inputs": {"images": bad}})
        result = graph_dynamic.validate_workflow(wf)
        assert result["valid"] is False
        assert "autogrow_no_slots" in [e["code"] for e in result["errors"]]

    def test_nested_undeclared_slot_key_is_not_waved_through(self, graph_dynamic: Graph):
        """A key under the group's prefix that the template never declares is
        not an input of the node at all — the server ignores it — so it owes an
        `unknown_input` warning rather than being accepted by a bare prefix
        match alongside the slots that ARE real."""
        wf = self._wf(
            {
                "class_type": "AutogrowNestedNode",
                "inputs": {
                    "model": "strict",
                    "model.refs.reference_1": ["0", 0],
                    "model.refs.bogus": ["0", 0],
                },
            }
        )
        result = graph_dynamic.validate_workflow(wf)
        assert result["errors"] == []
        assert [(w["code"], w["field"]) for w in result["warnings"]] == [("unknown_input", "model.refs.bogus")]

    def test_unreadable_template_keeps_the_historical_required_check(self, graph: Graph):
        """A template-less group (`BatchImagesNode.images`) carries no
        `template_required` signal, so the zero-slot check falls back to
        `port.required` rather than being silently dropped — but there is no
        min to enforce beyond that, so one slot is enough."""
        one_slot = {
            "10": {"class_type": "VAEDecode", "inputs": {}},
            "20": {"class_type": "BatchImagesNode", "inputs": {"images.image0": ["10", 0]}},
            "30": {"class_type": "SaveImage", "inputs": {"images": ["20", 0], "filename_prefix": "out"}},
        }
        codes = [e["code"] for e in graph.validate_workflow(one_slot)["errors"] if e["node_id"] == "20"]
        assert codes == []


class TestAutogrowSchemaEdges:
    """Reading the autogrow template itself: bounds that aren't numbers, a
    template that declares no `min`, sections in an unexpected order, and a
    `min` larger than the group's own capacity. Each is a shape the server
    either handles differently from the frontend or does not accept at all, so
    none of them may become a hard reject built on a number we synthesized."""

    _INFO = """
        {
          "ImageSrc": {"input": {"required": {}}, "input_order": {"required": []},
            "output": ["IMAGE"], "output_name": ["image"], "display_name": "S",
            "python_module": "nodes"},
          "Sink": {"input": {"required": {}, "optional": {"image": ["IMAGE", {}]}},
            "input_order": {"required": [], "optional": ["image"]},
            "output": [], "output_name": [], "output_node": true, "display_name": "K",
            "python_module": "nodes"},
          "Grow": {
            "input": {"__SECTION__": {"images": ["COMFY_AUTOGROW_V3", {"template": __TEMPLATE__}]}},
            "input_order": {"__SECTION__": ["images"]},
            "output": ["IMAGE"], "output_name": ["IMAGE"], "display_name": "G",
            "python_module": "nodes"}
        }
    """

    def _graph(self, template: str, *, required_section: bool = True) -> Graph:
        # Parsed the way the loader parses `/object_info` — plain `json.loads`,
        # which accepts the bare `NaN`/`Infinity` literals a Python-serialized
        # payload emits. Kept as raw text (not a dict) for exactly that reason.
        raw = self._INFO.replace("__SECTION__", "required" if required_section else "optional").replace(
            "__TEMPLATE__", template
        )
        return Graph.from_object_info(json.loads(raw))

    def _wf(self, inputs: dict) -> dict:
        return {
            "0": {"class_type": "ImageSrc", "inputs": {}},
            "1": {"class_type": "Grow", "inputs": inputs},
            "2": {"class_type": "Sink", "inputs": {"image": ["1", 0]}},
        }

    IMAGE_TEMPLATE_INPUT = '{"required": {"image": ["IMAGE", {}]}}'

    def _template(self, body: str, template_input: str | None = None) -> str:
        """A `template` block with `input` prefilled — `body` is the rest of it
        (`"prefix": ..., "min": ...`) verbatim."""
        return '{"input": ' + (template_input or self.IMAGE_TEMPLATE_INPUT) + ", " + body + "}"

    def test_non_finite_bounds_yield_a_diagnostic_not_a_crash(self):
        """`json.loads` accepts `NaN`/`Infinity`, and `int()` raises
        `ValueError`/`OverflowError` on them — a crash inside
        `validate_workflow` and the `run` preflight where the validator owes a
        diagnostic. Non-numeric bounds read as undeclared instead."""
        graph = self._graph(self._template('"prefix": "image", "min": NaN, "max": Infinity'))
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_declared_min is None
        assert port.autogrow_limits == (1, None)  # the frontend's default min, no max
        assert port.autogrow_effective_min == 0
        # Still validates rather than raising, and still reports the historical
        # zero-slot error through the `required` fallback.
        result = graph.validate_workflow(self._wf({}))
        assert [e["code"] for e in result["errors"]] == ["autogrow_no_slots"]
        assert graph.validate_workflow(self._wf({"images.image0": ["0", 0]}))["valid"] is True

    def test_a_template_declaring_no_min_is_not_a_hard_reject_on_a_synthesized_one(self):
        """`autogrow_limits` substitutes the FRONTEND's default of 1 when the
        template omits `min`; the server reads `template["min"]` with no
        default at all. A hard reject naming a specific slot must not be built
        on that guess, so an undeclared `min` reads as "cannot judge" and only
        the historical zero-slot check applies."""
        graph = self._graph(self._template('"prefix": "image", "max": 4'))
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_limits[0] == 1  # frontend-faithful, unchanged
        assert port.autogrow_declared_min is None
        assert port.autogrow_effective_min == 0
        # One slot wired — but not slot 0. A synthesized `min: 1` would demand
        # `images.image0` by name; nothing declared that, so it stays clean.
        assert graph.validate_workflow(self._wf({"images.image3": ["0", 0]}))["valid"] is True
        assert [e["code"] for e in graph.validate_workflow(self._wf({}))["errors"]] == ["autogrow_no_slots"]

    def test_optional_section_declared_first_wins_as_it_does_on_the_server(self):
        """`_expand_schema_for_dynamic` iterates `input.items()` and takes the
        first NON-EMPTY section, so a template listing `optional` ahead of
        `required` reads `template_required = False` and the server ignores
        `min` entirely. A hardcoded required-then-optional sweep read the
        opposite and hard-rejected a node the server accepts."""
        template_input = '{"optional": {"image": ["IMAGE", {}]}, "required": {"other": ["IMAGE", {}]}}'
        graph = self._graph(self._template('"prefix": "image", "min": 2', template_input))
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_template_required is False
        assert port.autogrow_effective_min == 0
        assert graph.validate_workflow(self._wf({}))["valid"] is True

    def test_an_empty_leading_section_is_skipped_like_the_server_skips_it(self):
        """`if len(dict_input) == 0: continue` — an empty `optional` declared
        first does not make the group optional."""
        template_input = '{"optional": {}, "required": {"image": ["IMAGE", {}]}}'
        graph = self._graph(self._template('"prefix": "image", "min": 2', template_input))
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_template_required is True
        assert port.autogrow_effective_min == 2

    def test_min_above_the_groups_capacity_is_clamped(self):
        """The server promotes slots through `for i, name in enumerate(names)`,
        so a `min` past the end of `names` simply never reaches those indices.
        Demanding three slots from a group that grows one would be an error the
        user cannot clear."""
        graph = self._graph(self._template('"names": ["a"], "min": 3'))
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_limits == (3, 1)
        assert port.autogrow_effective_min == 1
        assert graph.validate_workflow(self._wf({"images.a": ["0", 0]}))["valid"] is True

    def test_declared_slot_keys_match_only_the_servers_own_spelling(self):
        """`f"{prefix}{i}"` never emits `image01` or `image-1`, and `max: 4`
        stops the expansion at `image3`."""
        graph = self._graph(self._template('"prefix": "image", "min": 1, "max": 4'))
        port = graph.node("Grow").inputs[0]
        keys = ["images.image0", "images.image01", "images.image-1", "images.image4", "images.bogus", "other.image0"]
        assert port.autogrow_declared_slot_keys(keys) == {"images.image0"}

    def test_declared_slot_keys_survive_hostile_index_text(self):
        """Slot names come from the prompt, so the index parse must not be
        reachable with anything `int()` rejects: `isdigit()` is True for
        superscripts, and `int()` raises outright above 4300 digits."""
        graph = self._graph(self._template('"prefix": "image", "min": 1, "max": 4'))
        port = graph.node("Grow").inputs[0]
        keys = ["images.image\u00b2", "images.image" + "9" * 5000, "images.image1"]
        assert port.autogrow_declared_slot_keys(keys) == {"images.image1"}

    def test_a_definite_false_gate_is_an_answer_not_a_gap(self):
        """A template whose inner input sits in `optional` tells us the server
        ignores `min` outright — that is an answer, so it must NOT fall through
        to the historical "at least one slot" gate the way an unreadable
        template does, even when the template also declares no `min`."""
        template_input = '{"optional": {"image": ["IMAGE", {}]}}'
        graph = self._graph(self._template('"prefix": "image"', template_input))
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_template_required is False
        assert port.autogrow_declared_min is None
        assert graph.validate_workflow(self._wf({}))["valid"] is True

    def test_unreadable_template_still_errors_on_zero_slots(self):
        """The other half of `test_unreadable_template_keeps_the_historical_required_check`:
        a template with no `input` block gives no `template_required` signal,
        so the zero-slot check falls back to the historical `required` gate —
        but the declared `min: 2` never binds, and no hard error may name a
        *specific* slot on a signal the catalog never gave."""
        graph = self._graph('{"prefix": "image", "min": 2, "max": 4}')
        port = graph.node("Grow").inputs[0]
        assert port.autogrow_template_required is None
        assert port.autogrow_effective_min == 0
        assert [e["code"] for e in graph.validate_workflow(self._wf({}))["errors"]] == ["autogrow_no_slots"]
        # One slot clears it — the declared `min: 2` is NOT enforced, because
        # the signal that would make it binding is unreadable.
        assert graph.validate_workflow(self._wf({"images.image3": ["0", 0]}))["valid"] is True

    def test_unreadable_template_on_an_optional_input_is_not_checked_at_all(self):
        """The historical gate is `required`; an optional autogrow input with
        an unreadable template stays unchecked, as it always has."""
        graph = self._graph('{"prefix": "image", "min": 2}', required_section=False)
        assert graph.validate_workflow(self._wf({}))["valid"] is True

    def test_declared_slot_keys_are_none_without_a_naming_template(self):
        """No template to filter against — callers keep the historical prefix
        match rather than filtering on a pluralization guess."""
        graph = self._graph(self._template('"min": 1'))
        assert graph.node("Grow").inputs[0].autogrow_declared_slot_keys(["images.image0"]) is None


class TestAutogrowEffectiveMin:
    """`Port.autogrow_effective_min` in isolation — the `template_required`
    gate it mirrors, and the leniency it falls back to."""

    def _port(self, spec) -> Port:
        from comfy_cli.cql.engine import _port_from_spec

        return _port_from_spec("images", spec, True)

    def test_required_template_section_binds_min(self):
        p = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "prefix": "image", "min": 2, "max": 4}},
            ]
        )
        assert p.autogrow_effective_min == 2
        assert p.autogrow_limits == (2, 4)

    def test_optional_template_section_ignores_min(self):
        p = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"optional": {"image": ["IMAGE", {}]}}, "prefix": "image", "min": 2, "max": 4}},
            ]
        )
        # `autogrow_limits` still reports the DECLARED min for display; only
        # the effective (server-enforced) min is gated.
        assert p.autogrow_limits == (2, 4)
        assert p.autogrow_effective_min == 0

    def test_declared_min_zero_binds_nothing(self):
        p = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "names": ["a", "b"], "min": 0}},
            ]
        )
        assert p.autogrow_effective_min == 0

    def test_unreadable_template_reports_the_gate_as_unknown(self):
        """An older/partial capture whose `min`/`names` sit BESIDE `template`
        rather than inside it (the ByteDance Seedream v2 fixture shape) gives
        no `template_required` signal at all. That must read as `None` — NOT
        as a definite `False` — so `_check_autogrow_required` can tell "the
        server ignores min here" apart from "we cannot tell" and keep its
        historical `port.required` check for the latter."""
        p = self._port(["COMFY_AUTOGROW_V3", {"template": {"image": ["IMAGE", {}]}, "names": ["a"], "min": 0}])
        assert p.autogrow_template_required is None
        assert p.autogrow_effective_min == 0
        p2 = self._port(["COMFY_AUTOGROW_V3", {}])
        assert p2.autogrow_template_required is None
        assert p2.autogrow_effective_min == 0

    def test_gate_is_a_definite_false_when_the_template_is_readable(self):
        p = self._port(["COMFY_AUTOGROW_V3", {"template": {"input": {"optional": {"image": ["IMAGE", {}]}}, "min": 1}}])
        assert p.autogrow_template_required is False

    def test_non_autogrow_port_is_zero(self):
        p = self._port(["INT", {"min": 3}])
        assert p.autogrow_template_required is None
        assert p.autogrow_effective_min == 0

    def test_required_slot_names_from_a_prefix_template(self):
        """The server expands `[f"{prefix}{i}" for i in range(max)]` and marks
        the first `min` required — 0-based, exactly as this repo's own
        converter names them (`workflow_ops._autogrow_elem_name`)."""
        p = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "prefix": "image", "min": 2, "max": 4}},
            ]
        )
        assert p.autogrow_required_slot_names(2) == ["image0", "image1"]

    def test_required_slot_names_from_a_names_template(self):
        p = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {
                    "template": {
                        "input": {"required": {"image": ["IMAGE", {}]}},
                        "names": ["reference_1", "reference_2", "reference_3"],
                        "min": 2,
                    }
                },
            ]
        )
        assert p.autogrow_required_slot_names(2) == ["reference_1", "reference_2"]

    def test_required_slot_names_clamp_to_the_declared_maximum(self):
        """`enumerate(names)` can't run past the name list, so neither can
        this — a `min` above `max` owes only the names that exist."""
        p = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "prefix": "image", "min": 9, "max": 2}},
            ]
        )
        assert p.autogrow_required_slot_names(9) == ["image0", "image1"]
        names = self._port(
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "names": ["a"], "min": 9}},
            ]
        )
        assert names.autogrow_required_slot_names(9) == ["a"]

    def test_required_slot_names_are_none_without_a_declared_template(self):
        """No declared naming template means the only naming available is the
        pluralization GUESS — too weak to hard-error on, so callers fall back
        to counting."""
        p = self._port(["COMFY_AUTOGROW_V3", {}])
        assert p.autogrow_required_slot_names(2) is None
        # …even though the exporter-facing property still supplies the guess.
        assert p.autogrow_element_template == {"prefix": "image"}


# ===========================================================================
# `--input <dump>` is an offline path — annotation lookup must not reach out
# ===========================================================================


def test_input_path_load_does_not_touch_the_network(tmp_path, monkeypatch):
    """``comfy nodes ls --input dump.json`` reads a local file by the caller's
    explicit choice. Resolving annotations is incidental to that and must not be
    the thing that turns an offline command into a network round-trip."""
    from comfy_cli.cql import annotations_source
    from comfy_cli.cql.engine import Graph

    dump = tmp_path / "object_info.json"
    dump.write_text(json.dumps(_object_info()))

    monkeypatch.setattr(
        annotations_source,
        "fetch_pair",
        lambda **kw: pytest.fail("annotation fetch attempted on the --input path"),
    )
    monkeypatch.setenv("COMFY_CLI_NO_REMOTE_REFRESH", "0")  # network would otherwise be allowed

    seen: dict = {}
    real_load = annotations_source.load_annotation_bytes

    def spy(**kwargs):
        seen.update(kwargs)
        return real_load(**kwargs)

    monkeypatch.setattr(annotations_source, "load_annotation_bytes", spy)

    g = Graph.load(input_path=str(dump))
    assert g.node_count() > 0
    assert seen == {"allow_network": False}


def _edge_findings(result: dict) -> list[dict]:
    """Every ``edge_type_mismatch`` finding, whichever bucket it landed in.

    The check is reachability-gated — an error on a node the server runs, a
    warning on one it prunes — so a test that scans only one bucket silently
    stops testing anything when a finding moves between them.
    """
    return [f for f in [*result["errors"], *result["warnings"]] if f["code"] == "edge_type_mismatch"]


class TestMatchTypeWildcard:
    """COMFY_MATCHTYPE_V3 is the V3 schema's generic port: its concrete type is
    resolved at runtime from whatever it is wired to. It was not recognised as a
    wildcard, so every edge touching one was reported as edge_type_mismatch —
    spurious warnings on graphs that were correct (ComfySwitchNode,
    ResizeImageMaskNode). An agent then explains them away in nearly every
    reply, which teaches it to discount validator output.
    """

    @staticmethod
    def _object_info() -> dict[str, Any]:
        return {
            "LoadImage": {
                "input": {"required": {"image": [["a.png", "b.png"]]}},
                "input_order": {"required": ["image"]},
                "output": ["IMAGE"],
                "output_name": ["IMAGE"],
                "name": "LoadImage",
            },
            # Consumes anything, produces a match-type: the switch/resize shape.
            "ComfySwitchNode": {
                "input": {"required": {"on_true": ["COMFY_MATCHTYPE_V3", {}]}},
                "input_order": {"required": ["on_true"]},
                "output": ["COMFY_MATCHTYPE_V3"],
                "output_name": ["out"],
                "name": "ComfySwitchNode",
            },
            "PreviewImage": {
                "input": {"required": {"images": ["IMAGE", {}]}},
                "input_order": {"required": ["images"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "name": "PreviewImage",
            },
        }

    @pytest.fixture
    def graph(self) -> Graph:
        return Graph.from_object_info(self._object_info())

    def test_concrete_into_matchtype_input_is_not_a_mismatch(self, graph: Graph):
        """IMAGE → COMFY_MATCHTYPE_V3 input: the observed
        "input 'input' expects COMFY_MATCHTYPE_V3 but LoadImage[0] produces IMAGE".
        """
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "ComfySwitchNode", "inputs": {"on_true": ["1", 0]}},
        }
        result = graph.validate_workflow(wf)
        found = _edge_findings(result)
        assert found == [], f"match-type input must accept any type, got {found}"

    def test_matchtype_output_into_concrete_input_is_not_a_mismatch(self, graph: Graph):
        """COMFY_MATCHTYPE_V3 → IMAGE input: the observed
        "input 'images' expects IMAGE but ResizeImageMaskNode[0] produces COMFY_MATCHTYPE_V3".
        """
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "ComfySwitchNode", "inputs": {"on_true": ["1", 0]}},
            "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
        }
        result = graph.validate_workflow(wf)
        found = _edge_findings(result)
        assert found == [], f"match-type output must satisfy any input, got {found}"

    def test_genuine_mismatch_between_concrete_types_is_still_reported(self, graph: Graph):
        """The wildcard must not blanket-silence real mismatches — otherwise the
        fix trades false positives for false negatives."""
        oi = self._object_info()
        oi["MaskOnly"] = {
            "input": {"required": {"mask": ["MASK", {}]}},
            "input_order": {"required": ["mask"]},
            "output": [],
            "output_name": [],
            "output_node": True,
            "name": "MaskOnly",
        }
        g = Graph.from_object_info(oi)
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "MaskOnly", "inputs": {"mask": ["1", 0]}},
        }
        result = g.validate_workflow(wf)
        # MaskOnly is an output node, so the server validates it and rejects it.
        errs = [e for e in result["errors"] if e["code"] == "edge_type_mismatch"]
        assert len(errs) == 1, "IMAGE → MASK is a real mismatch and must still be reported"
        assert result["valid"] is False

    def test_future_matchtype_revisions_are_wildcards_too(self):
        """Prefix match, so a V4 match-type cannot silently reintroduce the
        false warnings this exists to prevent."""
        from comfy_cli.cql.engine import is_wildcard_type

        assert is_wildcard_type("*")
        assert is_wildcard_type("COMFY_MATCHTYPE_V3")
        assert is_wildcard_type("COMFY_MATCHTYPE_V4")
        assert not is_wildcard_type("IMAGE")
        assert not is_wildcard_type("")


class TestMatchTypeGroupMismatch:
    """A match-type group (the If/Else switch's on_true/on_false) resolves to
    one concrete type. INT on one input and FLOAT on the other passed every
    edge check and validated clean; the frontend then refused the links on
    load ("invalid connection")."""

    @staticmethod
    def _object_info() -> dict[str, Any]:
        matchtype = ["COMFY_MATCHTYPE_V3", {"template": {"template_id": "switch", "allowed_types": "*"}}]
        return {
            "PrimitiveInt": {
                "input": {"required": {"value": ["INT", {}]}},
                "input_order": {"required": ["value"]},
                "output": ["INT"],
                "output_name": ["INT"],
                "name": "PrimitiveInt",
            },
            "PrimitiveFloat": {
                "input": {"required": {"value": ["FLOAT", {}]}},
                "input_order": {"required": ["value"]},
                "output": ["FLOAT"],
                "output_name": ["FLOAT"],
                "name": "PrimitiveFloat",
            },
            "MathAny": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output": ["INT,FLOAT"],
                "output_name": ["value"],
                "name": "MathAny",
            },
            "ComfySwitchNode": {
                "input": {"required": {"switch": ["BOOLEAN", {}], "on_false": matchtype, "on_true": matchtype}},
                "input_order": {"required": ["switch", "on_false", "on_true"]},
                "output": ["COMFY_MATCHTYPE_V3"],
                "output_name": ["output"],
                "output_matchtypes": ["switch"],
                "name": "ComfySwitchNode",
            },
            "PreviewAny": {
                "input": {"required": {"source": ["*", {}]}},
                "input_order": {"required": ["source"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "name": "PreviewAny",
            },
        }

    @pytest.fixture
    def graph(self) -> Graph:
        return Graph.from_object_info(self._object_info())

    @staticmethod
    def _wf(on_true: list, on_false: list) -> dict[str, Any]:
        return {
            "1": {"class_type": "PrimitiveInt", "inputs": {"value": 1}},
            "2": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.5}},
            "3": {"class_type": "MathAny", "inputs": {}},
            "4": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": True, "on_true": on_true, "on_false": on_false},
            },
            "5": {"class_type": "PreviewAny", "inputs": {"source": ["4", 0]}},
        }

    @staticmethod
    def _found(result: dict) -> list[dict]:
        return [w for w in result["warnings"] if w["code"] == "matchtype_group_mismatch"]

    def test_int_and_float_in_one_switch_is_flagged(self, graph: Graph):
        result = graph.validate_workflow(self._wf(["1", 0], ["2", 0]))
        found = self._found(result)
        assert len(found) == 1
        assert found[0]["node_id"] == "4"
        assert "INT" in found[0]["message"] and "FLOAT" in found[0]["message"]
        assert found[0]["class_type"] == "ComfySwitchNode"
        # Advisory only: the server runs whichever branch is taken.
        assert result["valid"] is True

    def test_same_type_in_both_inputs_is_clean(self, graph: Graph):
        assert self._found(graph.validate_workflow(self._wf(["1", 0], ["1", 0]))) == []

    def test_union_overlap_is_compatible(self, graph: Graph):
        assert self._found(graph.validate_workflow(self._wf(["3", 0], ["2", 0]))) == []

    def test_one_input_unlinked_is_clean(self, graph: Graph):
        wf = self._wf(["1", 0], ["2", 0])
        del wf["4"]["inputs"]["on_false"]
        assert self._found(graph.validate_workflow(wf)) == []

    def test_conflict_behind_a_union_member_is_flagged(self):
        """INT,FLOAT then INT then FLOAT: each pair with the first overlaps, but
        INT and FLOAT cannot share one type."""
        oi = self._object_info()
        matchtype = oi["ComfySwitchNode"]["input"]["required"]["on_true"]
        oi["Switch3"] = {
            "input": {"required": {"a": matchtype, "b": matchtype, "c": matchtype}},
            "input_order": {"required": ["a", "b", "c"]},
            "output": ["COMFY_MATCHTYPE_V3"],
            "output_name": ["output"],
            "name": "Switch3",
        }
        g = Graph.from_object_info(oi)
        wf = {
            "1": {"class_type": "PrimitiveInt", "inputs": {"value": 1}},
            "2": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.5}},
            "3": {"class_type": "MathAny", "inputs": {}},
            "4": {"class_type": "Switch3", "inputs": {"a": ["3", 0], "b": ["1", 0], "c": ["2", 0]}},
            "5": {"class_type": "PreviewAny", "inputs": {"source": ["4", 0]}},
        }
        found = self._found(g.validate_workflow(wf))
        assert len(found) == 1
        assert found[0]["field"] == "c"
        assert "Switch3 node 4" in found[0]["message"]

    def test_wildcard_inside_a_union_source_is_not_compared(self):
        oi = self._object_info()
        oi["MathAny"]["output"] = ["INT,*"]
        g = Graph.from_object_info(oi)
        assert self._found(g.validate_workflow(self._wf(["3", 0], ["2", 0]))) == []
        assert len(self._found(g.validate_workflow(self._wf(["1", 0], ["2", 0])))) == 1

    def test_non_dict_inputs_does_not_raise(self, graph: Graph):
        wf = self._wf(["1", 0], ["2", 0])
        wf["4"]["inputs"] = "not-a-dict"
        result = graph.validate_workflow(wf)
        assert self._found(result) == []

    def test_wildcard_source_is_not_compared(self, graph: Graph):
        wf = self._wf(["1", 0], ["2", 0])
        wf["6"] = {"class_type": "ComfySwitchNode", "inputs": {"switch": True, "on_true": ["2", 0]}}
        wf["4"]["inputs"]["on_false"] = ["6", 0]
        assert self._found(graph.validate_workflow(wf)) == []


class TestMultiTypeEdge:
    """A socket type is a COMMA-SEPARATED UNION in ComfyUI: ``INT,FLOAT`` on a
    math node's operand, ``MESH,FILE_3D_GLB,FILE_3D_GLTF,…`` on a 3D importer.
    The edge check compared the raw strings, so a ``FLOAT`` output feeding an
    ``INT,FLOAT`` input — a connection the frontend's ``isValidConnection``
    accepts and the server runs — was reported as ``edge_type_mismatch``.

    Typical warnings of this shape: ``input 'b' expects INT,FLOAT but
    PrimitiveFloat[0] produces FLOAT``; ``input 'model_3d' expects
    FILE_3D_GLB,FILE_3D_GLTF,… but MeshyImageToModelNode[2] produces
    FILE_3D_GLB``. Shapes copied from the cloud catalog (``SimpleMath+``,
    ``PrimitiveFloat``).
    """

    @staticmethod
    def _object_info() -> dict[str, Any]:
        return {
            "PrimitiveFloat": {
                "input": {"required": {"value": ["FLOAT", {"min": -1e9, "max": 1e9, "step": 0.1}]}},
                "input_order": {"required": ["value"]},
                "output": ["FLOAT"],
                "output_name": ["FLOAT"],
                "name": "PrimitiveFloat",
            },
            "LoadImage": {
                "input": {"required": {"image": [["a.png"]]}},
                "input_order": {"required": ["image"]},
                "output": ["IMAGE"],
                "output_name": ["IMAGE"],
                "name": "LoadImage",
            },
            "SimpleMath+": {
                "input": {
                    "required": {"value": ["STRING", {"multiline": False, "default": ""}]},
                    "optional": {"a": ["INT,FLOAT", {"default": 0.0}], "b": ["INT,FLOAT", {"default": 0.0}]},
                },
                "input_order": {"required": ["value"], "optional": ["a", "b"]},
                "output": ["INT", "FLOAT"],
                "output_name": ["INT", "FLOAT"],
                "name": "SimpleMath+",
            },
            # A union on the SOURCE side: one output socket typed as a union
            # feeding a single-type input.
            "UnionSource": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output": ["INT,FLOAT"],
                "output_name": ["number"],
                "name": "UnionSource",
            },
            "IntSink": {
                "input": {"required": {"n": ["INT", {}]}},
                "input_order": {"required": ["n"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "name": "IntSink",
            },
            "PreviewAny": {
                "input": {"required": {"source": ["*", {}]}},
                "input_order": {"required": ["source"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "name": "PreviewAny",
            },
        }

    @pytest.fixture
    def graph(self) -> Graph:
        return Graph.from_object_info(self._object_info())

    @staticmethod
    def _mismatches(result: dict) -> list[str]:
        # Errors AND warnings: a mismatch is an error on a server-reachable node
        # and a warning on a pruned one, so a warnings-only scan would let a
        # regression pass every ``== []`` assertion below vacuously.
        return [f["message"] for f in _edge_findings(result)]

    def test_member_of_accept_list_is_not_a_mismatch(self, graph: Graph):
        result = graph.validate_workflow(
            {
                "4": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.5}},
                "5": {"class_type": "SimpleMath+", "inputs": {"value": "a+b", "a": 1, "b": ["4", 0]}},
                "6": {"class_type": "PreviewAny", "inputs": {"source": ["5", 1]}},
            }
        )
        assert self._mismatches(result) == []

    def test_union_source_into_member_input_is_not_a_mismatch(self, graph: Graph):
        result = graph.validate_workflow(
            {
                "1": {"class_type": "UnionSource", "inputs": {}},
                "2": {"class_type": "IntSink", "inputs": {"n": ["1", 0]}},
            }
        )
        assert self._mismatches(result) == []

    def test_type_outside_the_accept_list_still_warns(self, graph: Graph):
        """The split must not turn the check permissive: IMAGE is in neither
        half of ``INT,FLOAT``."""
        result = graph.validate_workflow(
            {
                "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
                "5": {"class_type": "SimpleMath+", "inputs": {"value": "a+b", "a": 1, "b": ["1", 0]}},
                "6": {"class_type": "PreviewAny", "inputs": {"source": ["5", 1]}},
            }
        )
        assert self._mismatches(result) == ["input 'b' expects INT,FLOAT but LoadImage[0] produces IMAGE"]
        # Node "5" feeds PreviewAny, so this is a hard error, not advice.
        assert [e["code"] for e in result["errors"] if e["node_id"] == "5"] == ["edge_type_mismatch"]

    def test_hint_names_the_output_whose_type_is_in_the_accept_list(self, graph: Graph):
        """When the source has a compatible output at another index, the hint
        must find it through the same union-aware test (``[1]``=FLOAT here,
        wired wrongly from a STRING)."""
        oi = self._object_info()
        oi["Splitter"] = {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output": ["STRING", "FLOAT"],
            "output_name": ["text", "number"],
            "name": "Splitter",
        }
        g = Graph.from_object_info(oi)
        result = g.validate_workflow(
            {
                "1": {"class_type": "Splitter", "inputs": {}},
                "5": {"class_type": "SimpleMath+", "inputs": {"value": "a+b", "a": 1, "b": ["1", 0]}},
                "6": {"class_type": "PreviewAny", "inputs": {"source": ["5", 1]}},
            }
        )
        [f] = _edge_findings(result)
        assert f["hint"] == "use Splitter[1] instead"


class TestEdgeTypeMismatchIsAHardError:
    """A type-mismatched link on a node the server will run is an ERROR.

    ComfyUI's ``validate_prompt`` rejects the prompt outright
    (``return_type_mismatch``, "Return type mismatch between linked nodes" —
    ``execution.py``'s ``validate_inputs``), while this validator reported it as
    a warning: the envelope came back ``ok:true, valid:true``, an agent computing
    readiness from errors alone read the graph as runnable, submitted it, and the
    run died server-side — a wasted submit and run slot every time.

    Reachability-gated like every other promoted hard check: the server prunes a
    node no output depends on and never validates it, so a mismatch there stays
    advisory.

    KNOWN over-rejection risk, accepted: the server SKIPS its type check when the
    destination node's ``VALIDATE_INPUTS`` declares an ``input_types`` argument,
    and ``object_info`` does not expose that signature. Mitigation is that only an
    exact known-type/empty-intersection mismatch is promoted — wildcards, union
    overlap, dynamic combos and blank types all stay silent or advisory.
    """

    def test_the_reported_repro_now_fails_validation(self, graph_sd15: Graph):
        """The ticket's repro against the real sd15 catalog: ``SaveImage.images``
        (IMAGE) fed from ``KSampler[0]`` (LATENT) used to validate clean."""
        wf = {
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "a cat"}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": ""}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                    "seed": 0,
                    "steps": 20,
                    "cfg": 8.0,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            # The mis-wire: LATENT straight into an IMAGE input.
            "9": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "ComfyUI"}},
        }
        result = graph_sd15.validate_workflow(wf)
        assert result["valid"] is False
        [err] = [e for e in result["errors"] if e["code"] == "edge_type_mismatch"]
        assert err["node_id"] == "9"
        assert err["field"] == "images"
        assert err["message"] == "input 'images' expects IMAGE but KSampler[0] produces LATENT"
        assert [w for w in result["warnings"] if w["code"] == "edge_type_mismatch"] == []

    def test_correctly_wired_repro_stays_clean(self, graph_sd15: Graph):
        """The counter-experiment: route the same graph through VAEDecode and
        nothing is reported — the promotion did not turn the check permissive
        in the other direction."""
        wf = {
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "a cat"}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": ""}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                    "seed": 0,
                    "steps": 20,
                    "cfg": 8.0,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "ComfyUI"}},
        }
        result = graph_sd15.validate_workflow(wf)
        assert _edge_findings(result) == []
        assert result["valid"] is True, result["errors"]

    @staticmethod
    def _object_info() -> dict[str, Any]:
        return {
            "IntSource": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output": ["INT"],
                "output_name": ["INT"],
                "python_module": "nodes",
            },
            "MaskSink": {
                "input": {"required": {"mask": ["MASK", {}]}},
                "input_order": {"required": ["mask"]},
                "output": ["MASK"],
                "output_name": ["MASK"],
                "python_module": "nodes",
            },
            "NumberSink": {
                "input": {"required": {"n": ["INT,FLOAT", {}]}},
                "input_order": {"required": ["n"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
            "AnySink": {
                "input": {"required": {"source": ["*", {}]}},
                "input_order": {"required": ["source"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
            "DynSink": {
                "input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "go"}]}]}},
                "input_order": {"required": ["mode"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "python_module": "nodes",
            },
        }

    @pytest.fixture
    def graph(self) -> Graph:
        return Graph.from_object_info(self._object_info())

    def test_mismatch_on_a_pruned_node_stays_a_warning(self, graph: Graph):
        """MaskSink is fed an INT but reaches no output, so the server never
        validates it. Hard-rejecting here would refuse a prompt that runs."""
        result = graph.validate_workflow(
            {
                "1": {"class_type": "IntSource", "inputs": {}},
                "2": {"class_type": "MaskSink", "inputs": {"mask": ["1", 0]}},
                "3": {"class_type": "AnySink", "inputs": {"source": ["1", 0]}},
            }
        )
        assert [e for e in result["errors"] if e["code"] == "edge_type_mismatch"] == []
        assert [w["node_id"] for w in result["warnings"] if w["code"] == "edge_type_mismatch"] == ["2"]
        assert result["valid"] is True, result["errors"]

    def test_the_same_mismatch_becomes_an_error_once_it_reaches_an_output(self, graph: Graph):
        """Identical wiring, one extra link: MaskSink now feeds AnySink, so the
        server validates it. This is the pair the reachability gate turns on."""
        result = graph.validate_workflow(
            {
                "1": {"class_type": "IntSource", "inputs": {}},
                "2": {"class_type": "MaskSink", "inputs": {"mask": ["1", 0]}},
                "3": {"class_type": "AnySink", "inputs": {"source": ["2", 0]}},
            }
        )
        assert [e["node_id"] for e in result["errors"] if e["code"] == "edge_type_mismatch"] == ["2"]
        assert result["valid"] is False

    def test_union_overlap_is_not_a_finding(self, graph: Graph):
        """INT into ``INT,FLOAT`` on a reachable node: the intersection is
        non-empty, so there is nothing to report — not an error, not a warning."""
        result = graph.validate_workflow(
            {
                "1": {"class_type": "IntSource", "inputs": {}},
                "2": {"class_type": "NumberSink", "inputs": {"n": ["1", 0]}},
            }
        )
        assert _edge_findings(result) == []
        assert result["valid"] is True, result["errors"]

    def test_wildcard_destination_is_not_a_finding(self, graph: Graph):
        """A ``*`` input accepts anything, on a reachable node as anywhere else."""
        result = graph.validate_workflow(
            {
                "1": {"class_type": "IntSource", "inputs": {}},
                "2": {"class_type": "AnySink", "inputs": {"source": ["1", 0]}},
            }
        )
        assert _edge_findings(result) == []
        assert result["valid"] is True, result["errors"]

    def test_wildcard_source_is_not_a_finding(self):
        """And the mirror case — a ``*`` OUTPUT satisfies any input."""
        oi = self._object_info()
        oi["AnySource"] = {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output": ["*"],
            "output_name": ["any"],
            "python_module": "nodes",
        }
        g = Graph.from_object_info(oi)
        result = g.validate_workflow(
            {
                "1": {"class_type": "AnySource", "inputs": {}},
                "2": {"class_type": "MaskSink", "inputs": {"mask": ["1", 0]}},
                "3": {"class_type": "AnySink", "inputs": {"source": ["2", 0]}},
            }
        )
        assert _edge_findings(result) == []
        assert result["valid"] is True, result["errors"]

    def test_dynamic_combo_selector_stays_advisory(self, graph: Graph):
        """A wired ``COMFY_DYNAMICCOMBO_V3`` selector resolves its option — and
        the sub-inputs that option contributes — at execution time, which is why
        the expansion checks skip it. Its declared type is not what the server
        ends up comparing, so it keeps the advisory warning it has always had
        rather than joining the promotion."""
        result = graph.validate_workflow(
            {
                "1": {"class_type": "IntSource", "inputs": {}},
                "2": {"class_type": "DynSink", "inputs": {"mode": ["1", 0]}},
            }
        )
        assert [e for e in result["errors"] if e["code"] == "edge_type_mismatch"] == []
        assert [w["node_id"] for w in result["warnings"] if w["code"] == "edge_type_mismatch"] == ["2"]
        assert result["valid"] is True, result["errors"]


class TestUnreachableNodeIsVisible:
    """A node that reaches no output is pruned by the server, and every promoted
    check here skips pruned nodes — so such a graph could validate as
    "0 errors, 0 warnings" while doing nothing the author intended.

    Repro: a depth-ControlNet whose output was never wired into the sampler
    validated completely clean. The graph would then run, produce an image with
    no pose applied, and cost paid GPU runs before the dangling link was found.
    """

    @staticmethod
    def _object_info() -> dict[str, Any]:
        return {
            "LoadImage": {
                "input": {"required": {"image": [["a.png"]]}},
                "input_order": {"required": ["image"]},
                "output": ["IMAGE"],
                "output_name": ["IMAGE"],
                "name": "LoadImage",
            },
            "DepthControlNet": {
                "input": {"required": {"image": ["IMAGE", {}]}},
                "input_order": {"required": ["image"]},
                "output": ["CONTROL_NET"],
                "output_name": ["CONTROL_NET"],
                "name": "DepthControlNet",
            },
            "SaveImage": {
                "input": {"required": {"images": ["IMAGE", {}]}},
                "input_order": {"required": ["images"]},
                "output": [],
                "output_name": [],
                "output_node": True,
                "name": "SaveImage",
            },
            "MarkdownNote": {
                "input": {"required": {}},
                "input_order": {"required": []},
                "output": [],
                "output_name": [],
                "name": "MarkdownNote",
            },
        }

    @pytest.fixture
    def graph(self) -> Graph:
        return Graph.from_object_info(self._object_info())

    def test_dangling_node_is_reported(self, graph: Graph):
        """The ControlNet is fully configured and internally valid — its OUTPUT
        just goes nowhere. That silence is the whole defect."""
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            # Wired IN, but its CONTROL_NET output feeds nothing.
            "2": {"class_type": "DepthControlNet", "inputs": {"image": ["1", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }
        result = graph.validate_workflow(wf)

        # Still valid: the server does run this graph, it just drops node 2.
        assert result["valid"] is True, result["errors"]
        warns = [w for w in result["warnings"] if w["code"] == "node_not_reachable_from_output"]
        assert len(warns) == 1, f"the dangling node must be visible, got {result['warnings']}"
        assert warns[0]["node_id"] == "2"
        assert "DepthControlNet" in warns[0]["message"]

    def test_fully_wired_graph_warns_about_nothing(self, graph: Graph):
        """No false positives on a correct graph — otherwise this becomes the
        next warning the agent learns to explain away."""
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }
        result = graph.validate_workflow(wf)
        warns = [w for w in result["warnings"] if w["code"] == "node_not_reachable_from_output"]
        assert warns == [], f"a fully wired graph must warn about nothing, got {warns}"

    def test_output_less_notes_are_not_flagged(self, graph: Graph):
        """MarkdownNote produces nothing and is supposed to feed nothing."""
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
            "3": {"class_type": "MarkdownNote", "inputs": {}},
        }
        result = graph.validate_workflow(wf)
        warns = [w for w in result["warnings"] if w["code"] == "node_not_reachable_from_output"]
        assert warns == [], f"note-style nodes legitimately feed nothing, got {warns}"

    def test_no_output_node_at_all_does_not_double_report(self, graph: Graph):
        """With no output node the graph already fails prompt_no_outputs; adding
        a reachability warning per node would just be noise on top."""
        wf = {"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}
        result = graph.validate_workflow(wf)
        assert any(e["code"] == "prompt_no_outputs" for e in result["errors"])
        warns = [w for w in result["warnings"] if w["code"] == "node_not_reachable_from_output"]
        assert warns == [], "prompt_no_outputs already says it; don't pile on"


# ---------------------------------------------------------------------------
# _subgraph_defs_by_id / _count_instances — corrupt definitions containers
# ---------------------------------------------------------------------------


class TestSubgraphDefsByIdShapeChecks:
    """A hand-edited or truncated save can put anything under ``definitions``.

    The old ``(workflow.get("definitions") or {}).get("subgraphs") or []`` only
    replaced FALSY values, so a truthy wrong-typed one survived and crashed the
    caller (``comfy workflow slots`` exited on a traceback with no envelope).
    The agreed degradation is an empty index: a document with no readable
    definitions has no subgraph instances to resolve, and every caller already
    handles ``{}``.
    """

    @pytest.mark.parametrize(
        "definitions",
        [5, "definitions", ["x"], 0.0, True],
        ids=["int", "str", "list", "float", "bool"],
    )
    def test_non_dict_definitions_reads_as_no_definitions(self, definitions):
        assert _subgraph_defs_by_id({"nodes": [], "definitions": definitions}) == {}

    @pytest.mark.parametrize(
        "subgraphs",
        [5, {"a": 1}, 3.5, True],
        ids=["int", "dict", "float", "bool"],
    )
    def test_non_list_subgraphs_reads_as_no_definitions(self, subgraphs):
        assert _subgraph_defs_by_id({"nodes": [], "definitions": {"subgraphs": subgraphs}}) == {}

    def test_string_subgraphs_is_not_walked_per_character(self):
        """A string is iterable, so a naive guard silently walks it character by
        character. It happens to yield ``{}`` too (single chars aren't dicts),
        so this case documents INTENT: the isinstance branch must reject the
        string outright rather than arrive at ``{}`` by accident."""
        assert _subgraph_defs_by_id({"nodes": [], "definitions": {"subgraphs": "abc"}}) == {}

    def test_missing_containers_still_read_as_empty(self):
        assert _subgraph_defs_by_id({"nodes": []}) == {}
        assert _subgraph_defs_by_id({"nodes": [], "definitions": None}) == {}
        assert _subgraph_defs_by_id({"nodes": [], "definitions": {}}) == {}
        assert _subgraph_defs_by_id({"nodes": [], "definitions": {"subgraphs": []}}) == {}
        # A top-level ``subgraphs`` with no ``definitions`` wrapper is not the
        # block this helper reads; it must not be picked up by accident.
        assert _subgraph_defs_by_id({"subgraphs": {"a": 1}}) == {}
        assert _subgraph_defs_by_id({"subgraphs": [{"id": "u1"}]}) == {}

    def test_well_formed_definitions_still_index_by_id_and_name(self):
        """Positive control: the shape checks must not cost the happy path."""
        wf = {"definitions": {"subgraphs": [{"id": "u1", "name": "A", "nodes": []}]}}
        by_id = _subgraph_defs_by_id(wf)
        assert by_id["u1"] is wf["definitions"]["subgraphs"][0]
        assert by_id["A"] is wf["definitions"]["subgraphs"][0], "unambiguous name stays a fallback key"

    def test_non_dict_entries_are_still_skipped(self):
        """The per-entry guard is unchanged: junk beside a real def is dropped,
        the real def is kept."""
        wf = {"definitions": {"subgraphs": ["junk", None, 7, {"id": "u1", "name": "A", "nodes": []}]}}
        assert set(_subgraph_defs_by_id(wf)) == {"u1", "A"}


class TestCountInstancesShapeChecks:
    def test_non_dict_definitions_counts_top_level_only(self):
        wf = {"nodes": [{"id": 1, "type": "u1"}], "definitions": 5}
        assert _count_instances(wf, "u1") == 1

    def test_non_list_subgraphs_counts_top_level_only(self):
        wf = {"nodes": [{"id": 1, "type": "u1"}], "definitions": {"subgraphs": "abc"}}
        assert _count_instances(wf, "u1") == 1

    def test_well_formed_definitions_still_count_interior_instances(self):
        wf = {
            "nodes": [{"id": 1, "type": "u1"}],
            "definitions": {"subgraphs": [{"id": "u2", "nodes": [{"id": 9, "type": "u1"}]}]},
        }
        assert _count_instances(wf, "u1") == 2


class TestSubgraphDefNodesShapeChecks:
    """One level deeper: a def whose ``nodes`` is truthy but not a list.

    Every caller walks ``sg.get("nodes") or []``, which only replaces a falsy
    value, so ``{"nodes": 5}`` raised ``TypeError`` once an instance resolved
    to it (``slots``) or once a sibling def was scanned (``_count_instances``).
    """

    @pytest.mark.parametrize("nodes", [5, True, "abc", {"a": 1}], ids=["int", "bool", "str", "dict"])
    def test_def_with_non_list_nodes_is_not_indexed(self, nodes):
        wf = {"definitions": {"subgraphs": [{"id": "bad", "nodes": nodes}, {"id": "u1", "nodes": []}]}}
        assert set(_subgraph_defs_by_id(wf)) == {"u1"}

    def test_def_with_missing_or_null_nodes_is_still_indexed(self):
        wf = {"definitions": {"subgraphs": [{"id": "u1"}, {"id": "u2", "nodes": None}]}}
        assert set(_subgraph_defs_by_id(wf)) == {"u1", "u2"}

    def test_count_instances_skips_a_sibling_def_with_non_list_nodes(self):
        wf = {
            "nodes": [{"id": 1, "type": "u1"}],
            "definitions": {"subgraphs": [{"id": "bad", "nodes": 5}, {"id": "u2", "nodes": [{"id": 9, "type": "u1"}]}]},
        }
        assert _count_instances(wf, "u1") == 2


class TestAutogrowSlotPorts:
    """Autogrow slot keys (``images.image0``, ``model.images.image_1``, …) are
    type-, shape- and catalog-checked exactly as ordinary inputs are.

    ``/object_info`` declares the GROUP and never its grown slots, so a slot key
    never entered ``port_by_name``: a link-valued one got ``dangling_edge`` /
    ``output_index_out_of_range`` but skipped the ``edge_type_mismatch``
    comparison, and a plain-valued one fell out at ``if port is None: continue``
    before any shape or catalog check. An ``INT`` wired into an ``IMAGE`` slot
    validated clean here and was then hard-rejected by the server as
    ``return_type_mismatch`` (``execution.validate_inputs`` →
    ``validate_node_input`` on the expanded ``template_input``). Validation now
    synthesizes one :class:`Port` per present, template-declared slot key from
    the group's own template input.

    ``Grow`` mirrors the live ``BatchImagesNode.images``
    (``prefix: image``, ``min: 1``, ``max: 50``, inner ``IMAGE``).
    """

    INFO = {
        "IntSrc": {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output": ["INT"],
            "output_name": ["value"],
            "display_name": "IntSrc",
            "python_module": "nodes",
        },
        "ImgSrc": {
            "input": {"required": {}},
            "input_order": {"required": []},
            "output": ["IMAGE"],
            "output_name": ["image"],
            "display_name": "ImgSrc",
            "python_module": "nodes",
        },
        "Grow": {
            "input": {
                "required": {
                    "images": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"image": ["IMAGE", {}]}},
                                "prefix": "image",
                                "min": 1,
                                "max": 50,
                            }
                        },
                    ]
                }
            },
            "input_order": {"required": ["images"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "Grow",
            "python_module": "nodes",
        },
        # Template inner type COMBO: the slot value is a catalog choice, so the
        # synthesized port must inherit `enum_values`/`enum_declared`.
        "GrowCombo": {
            "input": {
                "required": {
                    "opts": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"choice": ["COMBO", {"options": ["a", "b"]}]}},
                                "prefix": "opt",
                                "min": 0,
                            }
                        },
                    ]
                }
            },
            "input_order": {"required": ["opts"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "GrowCombo",
            "python_module": "nodes",
        },
        # Template inner type INT with a declared range: the synthesized port
        # must inherit `options` so the range check applies to the slot.
        "GrowInt": {
            "input": {
                "required": {
                    "counts": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"count": ["INT", {"min": 1, "max": 10}]}},
                                "prefix": "n",
                                "min": 0,
                            }
                        },
                    ]
                }
            },
            "input_order": {"required": ["counts"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "GrowInt",
            "python_module": "nodes",
        },
        # A template carrying no inner input at all: nothing declares the slot's
        # type, so no port is synthesized and the historical "no port, no
        # diagnostic" behaviour stands.
        "GrowEmpty": {
            "input": {
                "required": {
                    "blanks": [
                        "COMFY_AUTOGROW_V3",
                        {"template": {"input": {}, "prefix": "blank", "min": 0}},
                    ]
                }
            },
            "input_order": {"required": ["blanks"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "GrowEmpty",
            "python_module": "nodes",
        },
        "Sink": {
            "input": {"required": {"image": ["IMAGE", {}]}},
            "input_order": {"required": ["image"]},
            "output": [],
            "output_name": [],
            "output_node": True,
            "display_name": "Sink",
            "python_module": "nodes",
        },
        # Inner IMAGE type but no names/prefix: declared_slot_keys is None, so
        # slots must not be typed by a prefix match (a typo like images.bogus
        # used to pick up an IMAGE port and hard-error).
        "GrowNoNames": {
            "input": {
                "required": {
                    "images": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"image": ["IMAGE", {}]}},
                                "min": 1,
                            }
                        },
                    ]
                }
            },
            "input_order": {"required": ["images"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "GrowNoNames",
            "python_module": "nodes",
        },
        # Classic list-form COMBO as the template's first (and only) input —
        # autogrow_template_input_spec must not skip it for lacking a string
        # type_id.
        "GrowListCombo": {
            "input": {
                "required": {
                    "opts": [
                        "COMFY_AUTOGROW_V3",
                        {
                            "template": {
                                "input": {"required": {"choice": [["a", "b"], {}]}},
                                "prefix": "opt",
                                "min": 0,
                            }
                        },
                    ]
                }
            },
            "input_order": {"required": ["opts"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "GrowListCombo",
            "python_module": "nodes",
        },
        # A group nested under a dynamic combo's selected option, with an
        # inner type but no names/prefix: the nested twin of GrowNoNames.
        "NestedNoNames": {
            "input": {
                "required": {
                    "model": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "m1",
                                    "inputs": {
                                        "required": {
                                            "images": [
                                                "COMFY_AUTOGROW_V3",
                                                {
                                                    "template": {
                                                        "input": {"required": {"image": ["IMAGE", {}]}},
                                                        "min": 0,
                                                    }
                                                },
                                            ]
                                        }
                                    },
                                }
                            ]
                        },
                    ]
                }
            },
            "input_order": {"required": ["model"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "NestedNoNames",
            "python_module": "nodes",
        },
        # Same shape, list-form COMBO inner input: the slot type must read as
        # the string "COMBO", never the choice list itself.
        "NestedNoNamesListCombo": {
            "input": {
                "required": {
                    "model": [
                        "COMFY_DYNAMICCOMBO_V3",
                        {
                            "options": [
                                {
                                    "key": "m1",
                                    "inputs": {
                                        "required": {
                                            "images": [
                                                "COMFY_AUTOGROW_V3",
                                                {
                                                    "template": {
                                                        "input": {"required": {"image": [["a", "b"], {}]}},
                                                        "min": 0,
                                                    }
                                                },
                                            ]
                                        }
                                    },
                                }
                            ]
                        },
                    ]
                }
            },
            "input_order": {"required": ["model"]},
            "output": ["IMAGE"],
            "output_name": ["IMAGE"],
            "display_name": "NestedNoNamesListCombo",
            "python_module": "nodes",
        },
    }

    def _graph(self) -> Graph:
        return Graph.from_object_info(self.INFO)

    def _wf(self, class_type: str, inputs: dict) -> dict:
        """`class_type` fed by an INT producer (`"0"`) and an IMAGE producer
        (`"1"`), consumed by an output node so the node is output-reachable (the
        server prunes anything else, and the range checks are gated on that).
        Producers `inputs` doesn't reference are dropped, so an unused one
        doesn't add `node_not_reachable_from_output` noise to the assertions."""
        used = {str(v[0]) for v in inputs.values() if isinstance(v, list) and len(v) == 2}
        producers = {
            "0": {"class_type": "IntSrc", "inputs": {}},
            "1": {"class_type": "ImgSrc", "inputs": {}},
        }
        return {
            **{k: v for k, v in producers.items() if k in used},
            "2": {"class_type": class_type, "inputs": inputs},
            "3": {"class_type": "Sink", "inputs": {"image": ["2", 0]}},
        }

    # -- edges ------------------------------------------------------------

    def test_int_source_into_an_image_slot_is_a_type_mismatch(self):
        """The reported defect, top level: an INT output wired into
        ``Grow.images.image0`` (template inner type ``IMAGE``) used to validate
        clean and be hard-rejected by the server."""
        result = self._graph().validate_workflow(self._wf("Grow", {"images.image0": ["0", 0]}))
        errs = [e for e in result["errors"] if e["code"] == "edge_type_mismatch"]
        assert len(errs) == 1
        assert errs[0]["node_id"] == "2"
        assert errs[0]["field"] == "images.image0"
        assert "expects IMAGE but IntSrc[0] produces INT" in errs[0]["message"]
        # Reachable type mismatches are hard errors (the server would reject
        # the prompt); slot keys inherit that severity.
        assert result["valid"] is False

    def test_correctly_wired_slot_stays_clean(self):
        result = self._graph().validate_workflow(self._wf("Grow", {"images.image0": ["1", 0]}))
        assert result["valid"] is True, result["errors"]
        assert result["warnings"] == []

    def test_undeclared_slot_key_gets_no_synthesized_diagnostic(self):
        """``images.bogus`` is not a name the template grows, so the server
        never places it in the node's schema — no port is synthesized for it and
        it draws no edge diagnostic (nor a crash). The top level has no
        unknown-input check, so it stays silent there; the nested path keeps
        reporting ``unknown_input`` (see ``test_nested_autogrow.py``)."""
        result = self._graph().validate_workflow(
            self._wf("Grow", {"images.image0": ["1", 0], "images.bogus": ["0", 0]})
        )
        assert result["errors"] == []
        assert result["warnings"] == []

    def test_dangling_slot_edge_keeps_its_existing_error(self):
        """Regression pin: the checks a slot key ALREADY got must not change."""
        result = self._graph().validate_workflow(self._wf("Grow", {"images.image0": ["99", 0]}))
        err = next(e for e in result["errors"] if e["code"] == "dangling_edge")
        assert err["field"] == "images.image0"

    # -- shape / catalog --------------------------------------------------

    def test_combo_template_slot_value_is_membership_checked(self):
        """A COMBO template makes each slot a catalog choice; the synthesized
        port inherits the option list, so an unknown value is the same
        ``unknown_enum_value`` error any declared COMBO input gets."""
        result = self._graph().validate_workflow(self._wf("GrowCombo", {"opts.opt0": "zzz"}))
        errs = [e for e in result["errors"] if e["code"] == "unknown_enum_value"]
        assert len(errs) == 1
        assert errs[0]["node_id"] == "2"
        assert errs[0]["field"] == "opts.opt0"

    def test_combo_template_slot_value_in_the_enum_is_clean(self):
        result = self._graph().validate_workflow(self._wf("GrowCombo", {"opts.opt0": "a"}))
        assert result["valid"] is True, result["errors"]
        assert result["warnings"] == []

    def test_ranged_int_template_slot_value_is_range_checked(self):
        """A ranged INT template makes each slot range-checked: ``min: 1`` with
        a slot value of ``0`` is the same ``below_min`` error a declared INT
        input gets."""
        result = self._graph().validate_workflow(self._wf("GrowInt", {"counts.n0": 0}))
        errs = [e for e in result["errors"] if e["code"] == "below_min"]
        assert len(errs) == 1
        assert errs[0]["field"] == "counts.n0"

    def test_int_template_slot_shape_is_checked(self):
        result = self._graph().validate_workflow(self._wf("GrowInt", {"counts.n0": "five"}))
        errs = [e for e in result["errors"] if e["code"] == "shape_mismatch"]
        assert len(errs) == 1
        assert errs[0]["field"] == "counts.n0"

    def test_template_with_no_inner_input_synthesizes_nothing(self):
        """Nothing declares the slot's type, so there is nothing to check it
        against — no port, no diagnostic, no crash."""
        result = self._graph().validate_workflow(
            self._wf("GrowEmpty", {"blanks.blank0": ["0", 0], "blanks.blank1": "anything"})
        )
        assert result["errors"] == []
        assert result["warnings"] == []

    # -- the synthesized ports themselves ---------------------------------

    def test_autogrow_slot_port_reads_the_template_input(self):
        graph = self._graph()
        grow = graph.node("Grow")
        assert grow is not None
        port = next(p for p in grow.inputs if p.name == "images")
        slot = port.autogrow_slot_port("images.image0", required=True)
        assert slot is not None
        assert (slot.name, slot.type, slot.required) == ("images.image0", "IMAGE", True)

    def test_autogrow_slot_port_is_none_without_a_template_input(self):
        graph = self._graph()
        empty = graph.node("GrowEmpty")
        sink = graph.node("Sink")
        assert empty is not None and sink is not None
        blanks = next(p for p in empty.inputs if p.name == "blanks")
        assert blanks.autogrow_slot_port("blanks.blank0", required=False) is None
        # A non-autogrow port has no template to read at all.
        image = next(p for p in sink.inputs if p.name == "image")
        assert image.autogrow_slot_port("image.x", required=False) is None

    def test_slot_ports_mark_the_servers_required_slot_names_required(self):
        """``required`` per slot is the server's own answer — the names it
        places in the expanded schema's ``required`` section (``names[:min]``),
        not merely the first ``min`` keys the prompt happens to wire."""
        from comfy_cli.cql.engine import _autogrow_slot_ports

        graph = self._graph()
        grow = graph.node("Grow")
        assert grow is not None
        port = next(p for p in grow.inputs if p.name == "images")
        ports = _autogrow_slot_ports("images", port, ["images.image0", "images.image1"])
        # `min: 1` with the inner input in the template's own `required`
        # section, so only slot 0 is required.
        assert ports["images.image0"].required is True
        assert ports["images.image1"].required is False

    def test_slot_ports_inherit_the_template_enum_and_options(self):
        from comfy_cli.cql.engine import _autogrow_slot_ports

        graph = self._graph()
        combo, ranged = graph.node("GrowCombo"), graph.node("GrowInt")
        assert combo is not None and ranged is not None
        opts = next(p for p in combo.inputs if p.name == "opts")
        slot = _autogrow_slot_ports("opts", opts, ["opts.opt0"])["opts.opt0"]
        assert slot.type == "COMBO"
        assert slot.enum_values == ["a", "b"]
        assert slot.enum_declared is True
        counts = next(p for p in ranged.inputs if p.name == "counts")
        int_slot = _autogrow_slot_ports("counts", counts, ["counts.n0"])["counts.n0"]
        assert (int_slot.options.min, int_slot.options.max) == (1, 10)

    def test_slot_ports_skip_keys_the_template_never_declares(self):
        """The filter is the caller's (``autogrow_declared_slot_keys``), but the
        helper must not invent a port for a key it is handed either — it types
        exactly the keys it is given, and the driver only ever hands it declared
        ones."""
        from comfy_cli.cql.engine import _autogrow_slot_ports

        graph = self._graph()
        grow = graph.node("Grow")
        assert grow is not None
        port = next(p for p in grow.inputs if p.name == "images")
        assert port.autogrow_declared_slot_keys(["images.image0", "images.bogus"]) == {"images.image0"}
        assert set(_autogrow_slot_ports("images", port, ["images.image0"])) == {"images.image0"}

    def test_no_naming_template_does_not_synthesize_ports_for_typo_keys(self):
        """When the catalog names no slots, a prefix match must not invent a
        type for `images.bogus` (or a deeper key). That's the reject-what-you-
        cannot-read inversion: a typo used to hard-error as `edge_type_mismatch`
        instead of staying silent at the top level."""
        result = self._graph().validate_workflow(
            self._wf("GrowNoNames", {"images.image0": ["1", 0], "images.bogus": ["0", 0]})
        )
        assert result["errors"] == []
        assert result["warnings"] == []

    def test_list_form_combo_template_is_membership_checked(self):
        """A classic list-form COMBO (`[["a", "b"], {}]`) is a usable template
        input; skipping it for lacking a string type_id used to leave the slot
        untyped (and could pick up a later input's spec)."""
        result = self._graph().validate_workflow(self._wf("GrowListCombo", {"opts.opt0": "zzz"}))
        errs = [e for e in result["errors"] if e["code"] == "unknown_enum_value"]
        assert len(errs) == 1
        assert errs[0]["field"] == "opts.opt0"
        clean = self._graph().validate_workflow(self._wf("GrowListCombo", {"opts.opt0": "a"}))
        assert clean["valid"] is True, clean["errors"]

    def test_nested_no_naming_template_does_not_infer_a_slot_type(self):
        """The nested twin of the no-naming case: `model.images.bogus` under a
        group with no names/prefix gets no inferred IMAGE type, so an INT link
        into it is not an `edge_type_mismatch`, and a literal on it is not a
        `literal_on_link_input`."""
        wf = self._wf("NestedNoNames", {"model": "m1", "model.images.bogus": ["0", 0]})
        result = self._graph().validate_workflow(wf)
        assert [e for e in result["errors"] if e["code"] == "edge_type_mismatch"] == []
        assert [w for w in result["warnings"] if w["code"] == "edge_type_mismatch"] == []
        assert result["valid"] is True, result["errors"]
        literal = self._graph().validate_workflow(self._wf("NestedNoNames", {"model": "m1", "model.images.bogus": "x"}))
        codes = {f["code"] for f in literal["errors"] + literal["warnings"]}
        assert "literal_on_link_input" not in codes

    def test_nested_list_form_combo_slot_link_does_not_crash(self):
        """A linked nested slot under a no-naming list-form COMBO template used
        to reach `Port.type = ["a", "b"]` and raise `TypeError: unhashable
        type: 'list'` in the edge check."""
        wf = self._wf("NestedNoNamesListCombo", {"model": "m1", "model.images.image0": ["1", 0]})
        result = self._graph().validate_workflow(wf)
        assert [e for e in result["errors"] if e["code"] == "edge_type_mismatch"] == []

    def test_list_form_combo_element_type_is_the_combo_type_string(self):
        graph = self._graph()
        grow = graph.node("GrowListCombo")
        assert grow is not None
        opts = next(p for p in grow.inputs if p.name == "opts")
        assert opts.autogrow_element_type == "COMBO"

    def test_slot_ports_are_empty_when_there_are_no_slots(self):
        """A prefix template with a huge min and no max must not expand a
        billion-element required-names list just to type zero slots."""
        from comfy_cli.cql.engine import _MAX_AUTOGROW_NAMES, _autogrow_slot_ports, _port_from_spec

        port = _port_from_spec(
            "images",
            [
                "COMFY_AUTOGROW_V3",
                {
                    "template": {
                        "input": {"required": {"image": ["IMAGE", {}]}},
                        "prefix": "image",
                        "min": 10**9,
                    }
                },
            ],
            True,
        )
        assert _autogrow_slot_ports("images", port, []) == {}
        names = port.autogrow_required_slot_names(port.autogrow_effective_min)
        assert names is not None
        assert len(names) == _MAX_AUTOGROW_NAMES
        assert names[0] == "image0"
        assert names[-1] == f"image{_MAX_AUTOGROW_NAMES - 1}"

    def test_template_input_spec_skips_nested_autogrow_and_dynamic_combo(self):
        from comfy_cli.cql.engine import _port_from_spec

        nested = _port_from_spec(
            "images",
            [
                "COMFY_AUTOGROW_V3",
                {
                    "template": {
                        "input": {"required": {"inner": ["COMFY_AUTOGROW_V3", {"template": {}}]}},
                        "prefix": "image",
                    }
                },
            ],
            True,
        )
        assert nested.autogrow_template_input_spec is None
        assert nested.autogrow_slot_port("images.image0", required=False) is None
        combo = _port_from_spec(
            "images",
            [
                "COMFY_AUTOGROW_V3",
                {
                    "template": {
                        "input": {
                            "required": {"sel": ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "a", "inputs": {}}]}]}
                        },
                        "prefix": "image",
                    }
                },
            ],
            True,
        )
        assert combo.autogrow_template_input_spec is None

    def test_template_input_spec_normalizes_a_tuple_wrapper(self):
        """`_parse_input_spec` only understands str/list; a tuple wrapper must
        not yield a Port typed UNKNOWN (and a false edge_type_mismatch)."""
        from comfy_cli.cql.engine import _port_from_spec

        port = _port_from_spec(
            "images",
            [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ("IMAGE", {})}}, "prefix": "image"}},
            ],
            True,
        )
        spec = port.autogrow_template_input_spec
        assert isinstance(spec, list)
        assert spec[0] == "IMAGE"
        slot = port.autogrow_slot_port("images.image0", required=False)
        assert slot is not None
        assert slot.type == "IMAGE"

    def test_slot_ports_share_one_parsed_template_port(self):
        from comfy_cli.cql.engine import _autogrow_slot_ports

        graph = self._graph()
        combo = graph.node("GrowCombo")
        assert combo is not None
        opts = next(p for p in combo.inputs if p.name == "opts")
        ports = _autogrow_slot_ports("opts", opts, ["opts.opt0", "opts.opt1"])
        assert ports["opts.opt0"].enum_values is ports["opts.opt1"].enum_values
        assert ports["opts.opt0"].options is ports["opts.opt1"].options
        assert ports["opts.opt0"].name == "opts.opt0"
        assert ports["opts.opt1"].name == "opts.opt1"


class TestDefaultInputMigration:
    """``migrate_default_input`` follows the frontend's ``_migrateDefaultInput``:
    no effect on a required input (widget), ``forceInput`` on an optional one."""

    OBJECT_INFO = {
        "Adapter": {
            "input": {
                "required": {
                    "scheduler": [["simple", "karras"], {"defaultInput": True}],
                    "steps": ["INT", {"default": 20}],
                },
                "optional": {
                    "seed_override": ["INT", {"defaultInput": True}],
                    "cfg": ["FLOAT", {"default": 8.0}],
                },
            },
            "input_order": {"required": ["scheduler", "steps"], "optional": ["seed_override", "cfg"]},
            "output": [],
            "display_name": "Adapter",
        }
    }

    def test_migration_copies_only_affected_classes_and_is_idempotent(self):
        untouched = {"input": {"optional": {"x": ["INT", {"default": 1}]}}}
        original = {"Adapter": copy.deepcopy(self.OBJECT_INFO["Adapter"]), "Plain": untouched}
        snapshot = copy.deepcopy(original)
        migrated = cql_engine.migrate_default_input(original)
        assert original == snapshot
        assert migrated["Plain"] is untouched
        assert migrated["Adapter"]["input"]["optional"]["seed_override"][1] == {
            "defaultInput": True,
            "forceInput": True,
        }
        assert migrated["Adapter"]["input"]["required"] == snapshot["Adapter"]["input"]["required"]
        assert cql_engine.migrate_default_input(migrated) is migrated
        plain = {"Plain": untouched}
        assert cql_engine.migrate_default_input(plain) is plain

    def test_graph_widget_order_is_unchanged_until_the_doc_host_migrates(self):
        # Pins the hold documented on ``migrate_default_input``: the catalog
        # shape the doc host stores must not move in this change.
        graph = Graph.from_object_info(copy.deepcopy(self.OBJECT_INFO))
        assert graph.widget_order("Adapter") == ["scheduler", "steps", "seed_override", "cfg"]


class TestAdmittedValuesAreNotNormalizationTargets:
    """A value admitted from the workspace library is an option of the input only
    because a value named it, so basename normalization never rewrites another
    value to it; the catalog's own options normalize as before."""

    def _port(self):
        from comfy_cli.cql.engine import Port

        return Port(
            name="ckpt_name",
            type="COMBO",
            enum_values=["sd_xl_base.safetensors", "sub/model_x.safetensors"],
        )

    def _admit(self, port, *values):
        from comfy_cli.cql.engine import Graph

        graph = Graph.from_object_info(
            {
                "CheckpointLoaderSimple": {
                    "input": {"required": {"ckpt_name": [list(port.enum_values), {}]}},
                    "input_order": {"required": ["ckpt_name"]},
                    "output": ["MODEL"],
                    "output_name": ["MODEL"],
                    "category": "loaders",
                    "display_name": "Load Checkpoint",
                    "description": "",
                    "output_node": False,
                    "python_module": "nodes",
                }
            }
        )
        for v in values:
            assert graph.admit_combo_value("CheckpointLoaderSimple", "ckpt_name", v)
        return next(p for p in graph.node("CheckpointLoaderSimple").inputs if p.name == "ckpt_name")

    def test_another_upload_with_the_same_basename_is_not_rewritten(self):
        p = self._admit(self._port(), "team-a/custom.safetensors")
        assert p.canonical_combo("team-b/custom.safetensors") is None
        assert p.canonical_combo("TEAM-A/CUSTOM.SAFETENSORS") is None

    def test_catalog_options_still_normalize_beside_an_admitted_value(self):
        p = self._admit(self._port(), "team-a/custom.safetensors")
        assert p.canonical_combo("checkpoints/sd_xl_base.safetensors") == "sd_xl_base.safetensors"
        assert p.canonical_combo("model_x.safetensors") == "sub/model_x.safetensors"
        assert p.canonical_combo("SD_XL_BASE.SAFETENSORS") == "sd_xl_base.safetensors"
