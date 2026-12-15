"""Convert reads ``widgets_values_named`` with a per-widget positional fallback.

Read-side half of Amendment A23 (``converter-program`` plan.md, Item A). The
write side (mirroring the map on every widget write, comfy-cli #1106) already
merged; this is A-1 (the usability guard) and A-2 (resolving names inside the
schema walk, not by post-hoc substitution over already-built pairs).

Mirrors ``@comfyorg/api-to-workflow``'s ``usableNamedValues``/``mapPositionalWidgets``
(``src/converter/widgetMapper.ts`` in ``Comfy-Org/comfy-cloud-mcp-server``):

* A-1 -- ``widgetMapper.ts:832``'s guard: non-object, array, and empty map all
  read as absent.
* A-2 -- ``widgetMapper.ts:1140-1141``'s per-widget fallback and
  ``:1660-1664``'s candidate test (every widget the positional-only walk
  sourced from a real slot must be present, and non-``None``, in the map).
"""

from __future__ import annotations

import copy
import json
import pathlib

import pytest

from comfy_cli.workflow_to_api import _usable_named_values, convert_ui_to_api


@pytest.fixture
def object_info() -> dict:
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
    }


def _node(widgets_values, widgets_values_named=None, *, node_id=1):
    node = {
        "id": node_id,
        "type": "EmptyLatentImage",
        "inputs": [],
        "outputs": [],
        "mode": 0,
        "widgets_values": widgets_values,
    }
    if widgets_values_named is not None:
        node["widgets_values_named"] = widgets_values_named
    return node


def _convert(node, object_info):
    workflow = {"nodes": [node], "links": []}
    return convert_ui_to_api(workflow, object_info)[str(node["id"])]["inputs"]


# --------------------------------------------------------------------------- #
# A-1: the usability guard. One test per rejected shape.
# --------------------------------------------------------------------------- #


def test_non_object_named_values_is_absent():
    assert _usable_named_values({"widgets_values_named": "not a map"}) is None


def test_array_named_values_is_absent():
    assert _usable_named_values({"widgets_values_named": ["width", "height"]}) is None


def test_empty_map_named_values_is_absent():
    assert _usable_named_values({"widgets_values_named": {}}) is None


def test_missing_named_values_is_absent():
    assert _usable_named_values({}) is None


def test_non_dict_node_is_absent():
    assert _usable_named_values(None) is None


def test_usable_map_is_returned_as_is():
    named = {"width": 1024, "height": 512, "batch_size": 1}
    assert _usable_named_values({"widgets_values_named": named}) == named


@pytest.mark.parametrize(
    "named",
    [
        "not a map",
        ["width", "height", "batch_size"],
        {},
    ],
)
def test_rejected_shapes_leave_convert_reading_positionally(object_info, named):
    node = _node([1024, 512, 1], named)
    inputs = _convert(node, object_info)
    # Guard rejected the map -- the usual positional read is unaffected.
    assert inputs == {"width": 1024, "height": 512, "batch_size": 1}


# --------------------------------------------------------------------------- #
# A-2: resolve inside the walk with a per-widget fallback.
# --------------------------------------------------------------------------- #


def test_a_complete_map_matches_the_package(object_info):
    """A complete, agreeing map changes nothing observable -- it supplies the
    same values the positional array already holds, exactly as the package's
    own candidate test expects for a frontend-written (#10392) save."""
    node = _node(
        [1024, 768, 4],
        {"width": 1024, "height": 768, "batch_size": 4},
    )
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 768, "batch_size": 4}


def test_a_complete_map_with_a_different_value_is_preferred_over_the_array(object_info):
    """This is the case that actually exercises A-2's mechanism: on
    ``cql/engine.py``'s current write paths the map can disagree with the
    array (not maintained by every writer, see plan.md Item A's audit). A
    COMPLETE map -- one that covers every positionally-sourced name -- is read
    in preference to the stale array, matching ``widgets_values_named``'s role
    as the frontend's own preferred read."""
    node = _node(
        [1024, 512, 1],
        {"width": 2048, "height": 512, "batch_size": 1},
    )
    inputs = _convert(node, object_info)
    assert inputs == {"width": 2048, "height": 512, "batch_size": 1}


def test_a_partial_map_falls_back_per_widget_not_all_or_nothing(object_info):
    """The acceptance case: a map that does not name every widget is still
    used for the widgets it DOES cover, falling back to the positional slot
    only for the one it does not -- not discarded wholesale.

    ``height``'s slot is a ``None`` hole (as ``serialize()`` leaves for a
    widget it does not serialize), so it is excluded from the candidate
    test's requirement (``widgetMapper.ts:1660-1664`` only requires names
    sourced from a REAL slot) and the map need not carry it. ``width`` and
    ``batch_size`` DO come from real slots, the map covers both, so the
    candidate test passes and their values are taken FROM THE MAP -- which
    here deliberately disagrees with the array, so this fails on an
    unmodified converter that ignores the map (1024/4) and only passes once
    the map is actually consulted per widget (2048/8), with ``height`` still
    falling back to its own (``None``) slot rather than being dropped."""
    node = _node(
        [1024, None, 4],
        {"width": 2048, "batch_size": 8},  # height deliberately absent
    )
    inputs = _convert(node, object_info)
    assert inputs == {"width": 2048, "height": None, "batch_size": 8}


def test_a_map_missing_a_real_slots_name_fails_the_candidate_test(object_info):
    """Distinct from the per-widget case above: when the name missing from the
    map DID come from a real (non-``None``) positional slot, the package's
    candidate test (``widgetMapper.ts:1660-1664``) is global, not per-widget --
    the whole map is rejected and the node reads exactly as it would with no
    map at all, rather than mixing map values for the covered names with
    positional for the one real value the map dropped."""
    node = _node(
        [1024, 768, 4],
        {"width": 1024, "batch_size": 4},  # height missing, but its slot (768) is real
    )
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 768, "batch_size": 4}


def test_a_present_but_null_map_entry_also_fails_the_candidate_test(object_info):
    """Same global rejection, via a present-but-``None`` entry for a
    real-slotted name rather than a missing one (the "non-``None``" half of
    ``widgetMapper.ts:1660-1664``'s candidate test). Pins that the guard checks
    ``named[name] is not None``, not just ``name in named`` -- dropping that
    half would let this map pass the candidate test and incorrectly overwrite
    ``height``'s real value (768) with ``None``."""
    node = _node(
        [1024, 768, 4],
        {"width": 1024, "height": None, "batch_size": 4},
    )
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 768, "batch_size": 4}


def test_an_extra_name_in_the_map_is_ignored(object_info):
    """A name outside the node's schema is simply never looked up -- the walk
    only ever asks the map for names it is already visiting."""
    node = _node(
        [1024, 768, 4],
        {"width": 1024, "height": 768, "batch_size": 4, "unrelated_name": "ignored"},
    )
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 768, "batch_size": 4}
    assert "unrelated_name" not in inputs


def test_keyed_widget_values_take_precedence_over_the_named_map(object_info):
    node = _node(
        {"width": 1024, "height": 768, "batch_size": 4},
        {"width": 2048, "height": 1536, "batch_size": 8},
    )
    assert _convert(node, object_info) == {"width": 1024, "height": 768, "batch_size": 4}


def test_fallback_widget_names_read_positional_values_without_a_schema(object_info):
    node = _node([1024, 768, 4], {"width": 2048, "height": 1536, "batch_size": 8})
    node["inputs"] = [{"name": name, "widget": {"name": name}} for name in ("width", "height", "batch_size")]

    # The schema walk validates the named map against the saved widget layout.
    # Without a schema the fallback pairs saved widget sockets with array slots.
    assert _convert(copy.deepcopy(node), object_info) == {"width": 2048, "height": 1536, "batch_size": 8}
    assert _convert(node, {}) == {"width": 1024, "height": 768, "batch_size": 4}


def test_linked_input_takes_precedence_over_the_named_map(object_info, caplog):
    node = _node([1024, 768, 4], {"width": 2048, "height": 1536, "batch_size": 4})
    node["inputs"] = [{"name": "width", "type": "INT", "link": 10, "widget": {"name": "width"}}]
    source = {"id": 2, "type": "WidthSource", "outputs": [{"links": [10]}]}
    workflow = {"nodes": [source, node], "links": [[10, 2, 0, 1, 0, "INT"]]}

    assert convert_ui_to_api(workflow, object_info)["1"]["inputs"] == {
        "width": ["2", 0],
        "height": 1536,
        "batch_size": 4,
    }
    [record] = _disagreement_records(caplog)
    assert "widget 'height'" in record.getMessage()


# --------------------------------------------------------------------------- #
# A-2, structural widgets: a dynamic group's row COUNT and a dynamic combo's
# SELECTOR decide how many further slots the walk consumes, so they are read
# from ``widgets_values`` even when the map covers them.
# --------------------------------------------------------------------------- #


@pytest.fixture
def dynamic_group_fixture() -> dict:
    path = pathlib.Path(__file__).parent / "fixtures" / "dynamic_group.json"
    return json.loads(path.read_text())


def _group_case(dynamic_group_fixture: dict) -> tuple[dict, dict]:
    """The ``populated`` case: 2 LoRA rows between a ``before`` and an ``after``
    STRING, with a ``widgets_values_named`` map the frontend wrote in lockstep.
    """
    return (
        copy.deepcopy(dynamic_group_fixture["cases"]["populated"]["workflow"]),
        dynamic_group_fixture["object_info"],
    )


def test_a_disagreeing_group_count_does_not_shift_the_widgets_after_it(dynamic_group_fixture, caplog):
    """The corruption a map-sourced row count causes, and the reason the count
    is excluded from the named read.

    Every name the positional walk sources from a real slot must be in the map
    for it to be used at all — but a slot holding ``None`` is excluded from that
    requirement, so ``after`` can legitimately be absent from the map and fall
    back to its own positional slot. Let the map's ``loras`` (1) override the
    array's row count (2) and the walk expands one row while the array holds
    two, so ``after`` falls back to a slot that is no longer its own: the node's
    trailing STRING input came out holding ``C.safetensors``, a LoRA filename.

    The row count is a statement about ``widgets_values``. A map that disagrees
    with it is not reporting a different value, it is desynchronising the walk
    from the array it is walking.
    """
    workflow, object_info = _group_case(dynamic_group_fixture)
    node = workflow["nodes"][0]
    node["widgets_values"][-1] = None  # `after`'s slot is a hole...
    node["widgets_values_named"].pop("after")  # ...so the map need not carry it
    node["widgets_values_named"]["loras"] = 1  # ...and now disagrees on the count

    inputs = convert_ui_to_api(workflow, object_info)["1"]["inputs"]

    assert inputs["after"] is None
    # Both rows the ARRAY holds are still there.
    assert inputs["loras.1.lora_name"] == "C.safetensors"
    assert inputs["loras.1.strength"] == 0.5
    [record] = _disagreement_records(caplog)
    assert "widget 'loras'" in record.getMessage()
    assert "uses the positional value" in record.getMessage()


def test_a_group_count_only_the_map_could_satisfy_does_not_fail_the_conversion(dynamic_group_fixture):
    """Same exclusion, the other direction: a map-sourced count ABOVE the
    array's made ``_dynamic_group_row_count`` reject the node outright —
    ``DynamicGroup row count does not match the saved widget values`` — on a
    workflow that converts cleanly without the map."""
    workflow, object_info = _group_case(dynamic_group_fixture)
    workflow["nodes"][0]["widgets_values_named"]["loras"] = 3

    inputs = convert_ui_to_api(workflow, object_info)["1"]["inputs"]

    assert inputs["before"] == "head"
    assert inputs["after"] == "tail"
    assert "loras.2.lora_name" not in inputs


def test_a_groups_own_field_values_are_still_read_from_the_map(dynamic_group_fixture):
    """The exclusion is the count, not the group. A row's own fields are
    ordinary widgets and keep A-2's per-widget named read."""
    workflow, object_info = _group_case(dynamic_group_fixture)
    workflow["nodes"][0]["widgets_values_named"]["loras.1.strength"] = 0.25

    inputs = convert_ui_to_api(workflow, object_info)["1"]["inputs"]

    assert inputs["loras.1.strength"] == 0.25
    assert inputs["loras.0.strength"] == 1
    assert inputs["after"] == "tail"


# --------------------------------------------------------------------------- #
# A-3: a named value survives beyond a truncated positional tail.
# --------------------------------------------------------------------------- #


def test_a_map_fills_a_truncated_positional_tail(object_info):
    """The package reads by name before asking whether a slot remains.

    The positional walk still establishes the layout and candidate basis, but
    the named walk restores later schema widgets from a current frontend's map
    instead of silently replacing them with catalog defaults.
    """
    node = _node([1024], {"width": 1024, "height": 768, "batch_size": 4})
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 768, "batch_size": 4}


def test_a_none_named_tail_entry_falls_back_to_the_schema_default(object_info):
    node = _node([1024], {"width": 1024, "height": None, "batch_size": 4})
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 512, "batch_size": 4}


def test_an_empty_positional_array_does_not_authorize_a_map_only_walk(object_info):
    node = _node([], {"width": 1024, "height": 768, "batch_size": 4})
    inputs = _convert(node, object_info)
    assert inputs == {"width": 512, "height": 512, "batch_size": 1}


def test_a_complete_marker_inventory_can_exclude_a_stale_named_tail(object_info):
    node = _node([1024], {"width": 1024, "height": 768, "batch_size": 4})
    node["inputs"] = [{"name": "width", "widget": {"name": "width"}}]
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 512, "batch_size": 1}


def test_a_none_slot_does_not_make_an_unmarked_named_tail_look_saved(object_info):
    node = _node([1024, None], {"width": 2048, "height": 768, "batch_size": 4})
    node["inputs"] = [{"name": "width", "widget": {"name": "width"}}]
    inputs = _convert(node, object_info)
    assert inputs == {"width": 2048, "height": None, "batch_size": 1}


def test_an_unmarked_socketless_named_tail_is_still_restored(object_info):
    object_info = copy.deepcopy(object_info)
    object_info["EmptyLatentImage"]["input"]["required"]["batch_size"][1]["socketless"] = True
    node = _node([1024], {"width": 1024, "height": 768, "batch_size": 4})
    node["inputs"] = [{"name": "width", "widget": {"name": "width"}}]
    inputs = _convert(node, object_info)
    assert inputs == {"width": 1024, "height": 512, "batch_size": 4}


def test_a_map_may_fill_a_none_hole_the_array_left(object_info):
    """A ``None`` slot is excluded from the candidate test's requirement, so the
    map need not carry it. When it does, the map wins.

    This is the asymmetry with the case above, and it is deliberate: a ``None``
    slot EXISTS, so the save addressed that widget and simply did not serialize
    a value into it. Preferring the map there is the same preference applied
    everywhere else; the truncated case has no slot to prefer anything for.
    """
    node = _node([1024, None, 4], {"width": 1024, "height": 768, "batch_size": 4})
    inputs = _convert(node, object_info)
    assert inputs["height"] == 768


# --------------------------------------------------------------------------- #
# Preferring the map makes every writer that does not maintain it a data-loss
# path. This is the one that was left.
# --------------------------------------------------------------------------- #


def test_a_connect_that_grows_a_slot_survives_conversion():
    """``comfy workflow connect`` on a frontend-saved node must not be undone.

    ``_apply_inputcount_bump`` grows a kijai ``inputcount``-family widget as
    part of applying a connect, and it published the new count POSITIONALLY
    only. A frontend-saved node carries ``widgets_values_named``, and this read
    prefers it, so the array went to 3 while the register kept 2 and the
    conversion emitted 2 -- the grown input dropped from the prompt by the very
    edit that added it. #1106 made ``set_widget`` mirror the register under
    Amendment A23; this was the write path it missed.
    """
    from comfy_cli import workflow_ops
    from comfy_cli.cql.engine import Graph

    object_info = {
        "MultiIn": {
            "input": {"required": {"inputcount": ["INT", {"default": 2}]}},
            "input_order": {"required": ["inputcount"]},
            "output": [],
            "output_name": [],
            "category": "test",
            "display_name": "MultiIn",
            "python_module": "nodes",
        }
    }
    graph = Graph.from_object_info(object_info)
    node = {
        "id": 9,
        "type": "MultiIn",
        "inputs": [],
        "outputs": [],
        "mode": 0,
        "widgets_values": [2],
        "widgets_values_named": {"inputcount": 2},
    }
    workflow = {"nodes": [node], "links": []}
    op = workflow_ops._new_op("connect", "agent", 1, link_id=901, from_node=1, from_slot=0, to_node=9, to_slot=None)

    workflow_ops._apply_inputcount_bump(workflow, node, op, graph, "inputcount", 3)

    assert node["widgets_values"] == [3]
    assert node["widgets_values_named"] == {"inputcount": 3}
    assert convert_ui_to_api(workflow, object_info)["9"]["inputs"] == {"inputcount": 3}


def test_the_mirror_respects_a23s_gates():
    """A23 updates a register that is already a name-keyed object already
    carrying the name, and otherwise leaves it alone rather than inventing an
    entry. An absent, empty or foreign-shaped register is untouched, and the
    conversion then reads the array, which is correct for all three."""
    from comfy_cli import workflow_ops
    from comfy_cli.cql.engine import Graph

    object_info = {
        "MultiIn": {
            "input": {"required": {"inputcount": ["INT", {"default": 2}]}},
            "input_order": {"required": ["inputcount"]},
            "output": [],
            "output_name": [],
            "category": "test",
            "display_name": "MultiIn",
            "python_module": "nodes",
        }
    }
    graph = Graph.from_object_info(object_info)
    for register in ({}, ["inputcount"], None):
        node = {"id": 9, "type": "MultiIn", "inputs": [], "outputs": [], "mode": 0, "widgets_values": [2]}
        if register is not None:
            node["widgets_values_named"] = register
        workflow = {"nodes": [node], "links": []}
        op = workflow_ops._new_op("connect", "agent", 1, link_id=901, from_node=1, from_slot=0, to_node=9, to_slot=None)

        workflow_ops._apply_inputcount_bump(workflow, node, op, graph, "inputcount", 3)

        assert node.get("widgets_values_named") == register, register
        assert convert_ui_to_api(workflow, object_info)["9"]["inputs"] == {"inputcount": 3}, register


# --------------------------------------------------------------------------- #
# Disagreement warning (comfy-cli#1212): the map still wins, but not silently.
# --------------------------------------------------------------------------- #


def _disagreement_records(caplog):
    return [r for r in caplog.records if "widgets_values_named" in r.getMessage()]


def test_a_disagreeing_map_value_is_reported_and_still_used(object_info, caplog):
    node = _node([1024, 512, 1], {"width": 2048, "height": 512, "batch_size": 1})
    with caplog.at_level("ERROR", logger="comfy_cli.workflow_to_api"):
        inputs = _convert(node, object_info)
    assert inputs["width"] == 2048
    records = _disagreement_records(caplog)
    assert len(records) == 1
    message = records[0].getMessage()
    assert "Node 1 (EmptyLatentImage) widget 'width'" in message
    assert "uses the named value" in message
    assert "Check both entries" in message
    assert "2048" not in message and "1024" not in message


def test_an_agreeing_map_reports_nothing(object_info, caplog):
    node = _node([1024, 768, 4], {"width": 1024, "height": 768, "batch_size": 4})
    with caplog.at_level("ERROR", logger="comfy_cli.workflow_to_api"):
        _convert(node, object_info)
    assert _disagreement_records(caplog) == []


def test_a_map_filling_a_none_slot_reports_nothing(object_info, caplog):
    node = _node([1024, None, 4], {"width": 1024, "height": 640, "batch_size": 4})
    with caplog.at_level("ERROR", logger="comfy_cli.workflow_to_api"):
        _convert(node, object_info)
    assert _disagreement_records(caplog) == []


def test_bool_against_int_counts_as_a_disagreement():
    from comfy_cli.workflow_to_api import _values_disagree

    assert _values_disagree(True, 1)
    assert _values_disagree(1, True)
    assert not _values_disagree(1, 1)
    assert _values_disagree(True, "cuda")

    assert _values_disagree({"enabled": [True]}, {"enabled": [1]})
    assert not _values_disagree([{"value": float("nan")}], [{"value": float("nan")}])


# --------------------------------------------------------------------------- #
# A partial saved sub-order with a map that names the whole option (#1152).
# --------------------------------------------------------------------------- #


def _seedream_like_object_info() -> dict:
    option_inputs = {
        "required": {
            "size_preset": ["COMBO", {"default": "(2K) Auto", "options": ["(2K) Auto", "Custom"]}],
            "width": ["INT", {"default": 2048}],
            "height": ["INT", {"default": 2048}],
            "background": ["COMBO", {"default": "auto", "options": ["auto", "opaque"]}],
            "images": [
                "COMFY_AUTOGROW_V3",
                {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "names": ["image_1"], "min": 0}},
            ],
            "seed": ["INT", {"default": 42, "control_after_generate": True}],
            "watermark": ["BOOLEAN", {"default": False}],
        }
    }
    return {
        "PrimitiveInt": {
            "input": {"required": {"value": ["INT", {"default": 0}]}},
            "input_order": {"required": ["value"]},
            "output": ["INT"],
            "output_node": False,
        },
        "SeedreamLike": {
            "input": {
                "required": {
                    "prompt": ["STRING", {"default": "", "multiline": True}],
                    "model": ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "seedream 5.5", "inputs": option_inputs}]}],
                }
            },
            "input_order": {"required": ["prompt", "model"]},
            "output": ["IMAGE"],
            "output_node": True,
        },
    }


# The Seedream 5.5 image edit template's save: only the two promoted subs carry
# a ``widget`` marker, and a second trailing control value follows watermark.
_SEEDREAM_VALUES = ["a prompt", "seedream 5.5", "Custom", 1024, 768, "opaque", 7, "fixed", True, "fixed"]
_SEEDREAM_NAMED = {
    "prompt": "a prompt",
    "model": "seedream 5.5",
    "model.size_preset": "Custom",
    "model.width": 1024,
    "model.height": 768,
    "model.background": "opaque",
    "model.seed": 7,
    "control_after_generate#1": "fixed",
    "model.watermark": True,
    "control_after_generate": "fixed",
}


def _seedream_like_workflow(named) -> dict:
    node = {
        "id": 40,
        "type": "SeedreamLike",
        "inputs": [
            {"name": "model.width", "type": "INT", "link": None, "widget": {"name": "model.width"}},
            {"name": "model.height", "type": "INT", "link": None, "widget": {"name": "model.height"}},
            {"name": "model.images.image_1", "type": "IMAGE", "link": None},
        ],
        "outputs": [],
        "mode": 0,
        "widgets_values": list(_SEEDREAM_VALUES),
    }
    if named is not None:
        node["widgets_values_named"] = dict(named)
    return {"nodes": [node], "links": []}


def test_a_map_naming_the_whole_option_overrides_a_partial_saved_sub_order():
    inputs = convert_ui_to_api(_seedream_like_workflow(_SEEDREAM_NAMED), _seedream_like_object_info())["40"]["inputs"]

    assert inputs == {
        "prompt": "a prompt",
        "model": "seedream 5.5",
        "model.size_preset": "Custom",
        "model.width": 1024,
        "model.height": 768,
        "model.background": "opaque",
        "model.seed": 7,
        "model.watermark": True,
    }


@pytest.mark.parametrize(
    "markers",
    [("model.size_preset", "model.width"), ("model.size_preset",)],
)
def test_a_map_backed_catalog_walk_restores_a_tail_dropped_by_prefix_markers(markers):
    workflow = _seedream_like_workflow(_SEEDREAM_NAMED)
    workflow["nodes"][0]["inputs"] = [
        {"name": name, "type": "INT", "link": None, "widget": {"name": name}} for name in markers
    ]
    inputs = convert_ui_to_api(workflow, _seedream_like_object_info())["40"]["inputs"]

    assert inputs["model.background"] == "opaque"
    assert inputs["model.seed"] == 7
    assert inputs["model.watermark"] is True


def test_sub_only_markers_are_not_a_saved_sub_order_even_with_a_leftover():
    """Markers naming sub-inputs but not their selector are a partial list (a
    promoted sub-input), not a layout, so catalog order applies with or without
    a confirming map (issue #1152). The stray value stays a leftover."""
    workflow = _seedream_like_workflow(_SEEDREAM_NAMED)
    workflow["nodes"][0]["widgets_values"].append("unexplained")
    inputs = convert_ui_to_api(workflow, _seedream_like_object_info())["40"]["inputs"]

    assert inputs["model.size_preset"] == "Custom"
    assert inputs["model.width"] == 1024
    assert inputs["model.seed"] == 7


def test_sub_only_markers_take_catalog_order_without_a_map_override(caplog):
    """Sub-only markers are not a saved layout, so catalog order applies up
    front and the map-confirmed override (#1245) has nothing left to do."""
    with caplog.at_level("ERROR", logger="comfy_cli.workflow_to_api"):
        inputs = convert_ui_to_api(_seedream_like_workflow(_SEEDREAM_NAMED), _seedream_like_object_info())["40"][
            "inputs"
        ]

    assert inputs["model.size_preset"] == "Custom"
    assert "catalog order, which widgets_values_named confirms" not in caplog.text


def test_a_map_that_disagrees_with_the_catalog_walk_no_longer_drops_required_subs():
    # Was a known limitation under #1245: the required subs stayed dropped.
    named = {**_SEEDREAM_NAMED, "model.background": "auto"}
    inputs = convert_ui_to_api(_seedream_like_workflow(named), _seedream_like_object_info())["40"]["inputs"]

    assert inputs["model.size_preset"] == "Custom"
    assert inputs["model.seed"] == 7


def test_without_a_map_sub_only_markers_still_take_catalog_order():
    # Was a known limitation under #1245: with no map there was no tie breaker.
    inputs = convert_ui_to_api(_seedream_like_workflow(None), _seedream_like_object_info())["40"]["inputs"]

    assert inputs["model.size_preset"] == "Custom"
    assert inputs["model.width"] == 1024
    assert inputs["model.height"] == 768
    assert inputs["model.seed"] == 7
