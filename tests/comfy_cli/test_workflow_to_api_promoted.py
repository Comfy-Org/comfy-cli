"""UI→API conversion honors host-owned promoted widget values.

``convert_ui_to_api`` expanded subgraph instances by reattaching *external*
links to interior inputs and otherwise reading the interior node's own
``widgets_values``. That is the pre-ADR-SUBGRAPH-PROMOTION-0009 world. A post-migration save
keeps the promoted value on the HOST instance (``widgets_values`` positional
over the widget-backed subgraph inputs), so the interior widget can be stale
or empty — ``audio_minimax_music_3`` ships an interior ``caption`` of ``''``
while the host carries the whole prompt — and the prompt the CLI submitted
(``comfy run`` / ``validate``) was not the prompt the frontend runs.

Precedence, exactly as the frontend serializes it: an external link into the
instance input wins over everything; else the host value when materialized;
else the interior widget.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import pytest

from comfy_cli import workflow_ops, workflow_to_api
from comfy_cli.cql.engine import Graph
from comfy_cli.cql.promoted import PromotionTraversalLimitError
from comfy_cli.workflow_to_api import convert_ui_to_api

_FIXTURES = Path(__file__).resolve().parent / "fixtures"
_GALLERY = _FIXTURES / "gallery"


@pytest.fixture(scope="module")
def object_info() -> dict:
    return json.loads((_FIXTURES / "object_info_subgraph_promoted.json").read_text())


@pytest.fixture(scope="module")
def graph(object_info) -> Graph:
    return Graph.from_object_info(object_info)


def _load(name: str) -> dict:
    return json.loads((_GALLERY / name).read_text(encoding="utf-8"))


def _api_node(api: dict, class_type: str, api_id: str | None = None) -> dict:
    if api_id is not None:
        return api[api_id]
    return next(v for v in api.values() if v["class_type"] == class_type)


def test_post_migration_host_values_reach_the_prompt(object_info):
    api = convert_ui_to_api(_load("audio_minimax_music_3.json"), object_info)
    enc = _api_node(api, "MiniMaxMusic3TextEncode", "37:13")["inputs"]
    assert enc["caption"].startswith("Global Metadata: Lo-fi hip-hop")
    assert enc["lyrics"].startswith("[Intro]")
    assert enc["max_duration"] == 60
    assert _api_node(api, "UNETLoader", "37:6")["inputs"]["unet_name"] == "minimax_music3_dit_fp16.safetensors"
    assert _api_node(api, "ComfySwitchNode", "37:43")["inputs"]["switch"] is True


def test_host_value_written_by_set_widget_reaches_the_prompt(object_info, graph):
    wf = _load("image_z_image_turbo.json")
    wf, _ = workflow_ops.set_widget(wf, graph, 57, "width", 768)
    api = convert_ui_to_api(wf, object_info)
    latent = _api_node(api, "EmptySD3LatentImage", "57:13")["inputs"]
    assert latent["width"] == 768
    assert latent["height"] == 1024


def test_interior_value_still_used_when_no_host_value_exists(object_info):
    api = convert_ui_to_api(_load("image_z_image_turbo.json"), object_info)
    assert _api_node(api, "EmptySD3LatentImage", "57:13")["inputs"]["width"] == 1024
    assert _api_node(api, "KSampler", "57:3")["inputs"]["steps"] == 8


def test_external_link_into_a_promoted_input_wins_over_the_host_value(object_info, graph):
    wf = _load("image_z_image_turbo.json")
    wf, _ = workflow_ops.set_widget(wf, graph, 57, "width", 768)
    wf, prim = workflow_ops.add_node(wf, graph, "PrimitiveInt")
    wf, _ = workflow_ops.set_widget(wf, graph, prim["node_id"], "value", 640)
    wf, _ = workflow_ops.connect(wf, graph, prim["node_id"], "INT", 57, "width")
    api = convert_ui_to_api(wf, object_info)
    assert _api_node(api, "EmptySD3LatentImage", "57:13")["inputs"]["width"] == [str(prim["node_id"]), 0]
    assert api[str(prim["node_id"])]["inputs"]["value"] == 640


def test_socket_links_and_host_values_coexist(object_info):
    api = convert_ui_to_api(_load("api_seedance2_5_video_extend.json"), object_info)
    pad = _api_node(api, "PrimitiveBoolean", "39:28")["inputs"]
    assert pad["value"] is False
    resize = _api_node(api, "ResizeAndPadImage", "39:6")["inputs"]
    assert resize["interpolation"] == "lanczos"
    assert resize["padding_color"] == "white"
    # the two VIDEO socket inputs are external links, reattached as before
    comps = _api_node(api, "GetVideoComponents", "39:1")["inputs"]
    assert isinstance(comps["video"], list) and len(comps["video"]) == 2


def test_list_valued_host_values_are_wrapped_not_read_as_links(object_info, graph):
    """A two-item list host value must not be mistaken for a ``[node, slot]``
    link when overlaid onto the interior node."""
    wf = _load("image_z_image_turbo.json")
    from comfy_cli.cql import promoted

    promoted.set_host_value(wf, next(n for n in wf["nodes"] if n["id"] == 57), "text", ["a", "b"], graph)
    api = convert_ui_to_api(wf, object_info)
    text = _api_node(api, "CLIPTextEncode", "57:27")["inputs"]["text"]
    plain = _api_node(convert_ui_to_api(_load("image_z_image_turbo.json"), object_info), "CLIPTextEncode", "57:27")[
        "inputs"
    ]["text"]
    assert isinstance(plain, str)
    assert text != ["a", "b"] or not (isinstance(text, list) and len(text) == 2 and isinstance(text[0], str))
    assert text == workflow_to_api._wrap_widget_value(["a", "b"])


def test_dangling_link_on_a_promoted_input_does_not_drop_the_host_value(object_info):
    """A promoted input whose serialized ``link`` id no longer exists in
    ``links`` is unlinked as far as the frontend is concerned (it drops the
    link on load): the host value must reach the prompt, exactly as
    ``resolve_write`` already treats that shape."""
    wf = _load("audio_minimax_music_3.json")
    inst = next(n for n in wf["nodes"] if n["id"] == 37)
    inst["inputs"].append({"name": "caption", "type": "STRING", "widget": {"name": "caption"}, "link": 999999})
    assert all(link[0] != 999999 for link in wf["links"])
    api = convert_ui_to_api(wf, object_info)
    assert _api_node(api, "MiniMaxMusic3TextEncode", "37:13")["inputs"]["caption"].startswith("Global Metadata")


def test_malformed_link_row_on_a_promoted_input_does_not_drop_the_host_value(object_info):
    wf = _load("audio_minimax_music_3.json")
    inst = next(n for n in wf["nodes"] if n["id"] == 37)
    inst["inputs"].append({"name": "caption", "type": "STRING", "widget": {"name": "caption"}, "link": 999999})
    wf["links"].append([999999])

    api = convert_ui_to_api(wf, object_info)

    assert _api_node(api, "MiniMaxMusic3TextEncode", "37:13")["inputs"]["caption"].startswith("Global Metadata")


def test_non_unique_nested_boundary_link_does_not_hide_the_inner_host_value():
    child_id = "11111111-2222-4333-8444-555555555555"
    parent_id = "66666666-7777-4888-8999-000000000000"
    child = {
        "id": child_id,
        "inputs": [{"name": "value", "type": "STRING", "linkIds": [1]}],
        "nodes": [
            {
                "id": "leaf",
                "type": "Plain",
                "inputs": [{"name": "value", "link": 1, "widget": {"name": "value"}}],
            }
        ],
        "links": [{"id": 1, "origin_id": -10, "target_id": "leaf", "target_slot": 0}],
    }
    parent = {
        "id": parent_id,
        "inputs": [
            {"name": "first", "linkIds": [99]},
            {"name": "second", "linkIds": [99]},
        ],
        "nodes": [
            {
                "id": "nested",
                "type": child_id,
                "inputs": [{"name": "value", "link": 99}],
                "widgets_values": ["host value"],
            }
        ],
        "links": [{"id": 99, "origin_id": -10, "target_id": "nested", "target_slot": 0}],
    }
    workflow = {"nodes": [{"id": "root", "type": parent_id}], "links": []}
    api_prompt = {"root:nested:leaf": {"class_type": "Plain", "inputs": {"value": "interior default"}}}

    workflow_to_api._overlay_promoted_host_values(api_prompt, workflow, {parent_id: parent, child_id: child})

    assert api_prompt["root:nested:leaf"]["inputs"]["value"] == "host value"


def test_stale_boundary_target_reattaches_external_value_to_the_actual_holder(object_info, graph):
    wf = _load("image_z_image_turbo.json")
    wf, primitive = workflow_ops.add_node(wf, graph, "PrimitiveInt")
    wf, _ = workflow_ops.set_widget(wf, graph, primitive["node_id"], "value", 640)
    wf, _ = workflow_ops.connect(wf, graph, primitive["node_id"], "INT", 57, "width")
    inst = next(node for node in wf["nodes"] if node["id"] == 57)
    sg = next(definition for definition in wf["definitions"]["subgraphs"] if definition["id"] == inst["type"])
    width = next(item for item in sg["inputs"] if item["name"] == "width")
    link = next(item for item in sg["links"] if item["id"] == width["linkIds"][0])
    actual = next(
        node
        for node in sg["nodes"]
        if any(isinstance(entry, dict) and entry.get("link") == link["id"] for entry in node.get("inputs") or [])
    )
    stale = next(node for node in sg["nodes"] if node is not actual and node.get("inputs"))
    link["target_id"] = stale["id"]
    link["target_slot"] = 0
    duplicate = copy.deepcopy(actual)
    duplicate["id"] = 999
    for entry in duplicate.get("inputs") or []:
        if isinstance(entry, dict):
            entry["link"] = link["id"] if entry.get("name") == "width" else None
    sg["nodes"].append(duplicate)

    api = convert_ui_to_api(wf, object_info)

    expected = [str(primitive["node_id"]), 0]
    assert _api_node(api, "EmptySD3LatentImage", "57:13")["inputs"]["width"] == expected
    assert api["57:999"]["inputs"]["width"] == expected


def test_nested_duplicate_input_holders_resolve_once_per_level():
    ctx = workflow_to_api._SubgraphCtx()
    node_id = "root"
    for _ in range(40):
        ctx.input_targets[node_id] = {0: [(7, 0)] * 8}
        node_id = f"{node_id}:7"

    with mock.patch.object(
        workflow_to_api,
        "_resolve_subgraph_input_all",
        wraps=workflow_to_api._resolve_subgraph_input_all,
    ) as resolver:
        result = workflow_to_api._resolve_subgraph_input_all("root", 0, ctx)

    assert result == [(node_id, 0)]
    assert resolver.call_count <= 41

    memo: dict = {}
    budget = [workflow_to_api._MAX_RESOLVED_SUBGRAPH_INPUTS]
    first = workflow_to_api._resolve_subgraph_input_all("root", 0, ctx, _memo=memo, _budget=budget)
    remaining = budget[0]
    second = workflow_to_api._resolve_subgraph_input_all("root", 0, ctx, _memo=memo, _budget=budget)
    assert second is first
    assert budget[0] == remaining - len(first)


@pytest.mark.parametrize("slot", [[], {}, True])
def test_malformed_subgraph_target_slots_are_left_unresolved(slot):
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["root"] = {0: [(7, 0)], 1: [(8, 0)]}

    assert workflow_to_api._resolve_subgraph_input_all("root", slot, ctx) == [("root", slot)]


def test_plain_links_do_not_consume_the_subgraph_fanout_reserve():
    count = workflow_to_api._MAX_RESOLVED_SUBGRAPH_INPUTS + 1
    links = [[index, "source", 0, "plain", 0, "*"] for index in range(count)]
    ctx = workflow_to_api._SubgraphCtx()
    # Make the rewrite path live while leaving every serialized row plain.
    ctx.input_targets["unrelated-subgraph"] = {0: [(7, 0)]}

    assert workflow_to_api._rewrite_links_for_subgraphs(links, ctx, []) == links


def test_subgraph_expansion_uses_boundary_link_membership_not_stale_row_slots():
    definition = {
        "inputs": [{"name": "wrong", "linkIds": []}, {"name": "right", "linkIds": [1]}],
        "outputs": [{"name": "wrong_out", "linkIds": []}, {"name": "right_out", "linkIds": [2]}],
        "nodes": [
            {
                "id": 7,
                "type": "Example",
                "inputs": [{"name": "value", "link": 1}],
                "outputs": [{"name": "result"}],
            }
        ],
        "links": [
            {"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 7, "target_slot": 0},
            {"id": 2, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0},
        ],
    }

    _nodes, _links, input_targets, output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert input_targets == {1: [(7, 0)]}
    assert output_sources == {1: (7, 0)}


@pytest.mark.parametrize("origin_id,origin_slot", [([], 0), ({}, 0), (7, True), (7, 0.0)])
def test_subgraph_expansion_skips_malformed_output_source_coordinates(origin_id, origin_slot):
    definition = {
        "inputs": [],
        "outputs": [{"name": "result", "linkIds": [1]}],
        "nodes": [],
        "links": [
            {
                "id": 1,
                "origin_id": origin_id,
                "origin_slot": origin_slot,
                "target_id": -20,
                "target_slot": 0,
            }
        ],
    }

    _nodes, _links, _input_targets, output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert output_sources == {}


@pytest.mark.parametrize("origin_slot", [-1, 1])
def test_subgraph_expansion_skips_out_of_range_output_sources(origin_slot):
    definition = {
        "inputs": [],
        "outputs": [{"name": "result", "linkIds": [1]}],
        "nodes": [{"id": 7, "type": "Producer", "inputs": [], "outputs": [{"name": "value"}]}],
        "links": [
            {
                "id": 1,
                "origin_id": 7,
                "origin_slot": origin_slot,
                "target_id": -20,
                "target_slot": 0,
            }
        ],
    }

    _nodes, _links, _input_targets, output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert output_sources == {}


def test_one_interior_output_can_feed_multiple_definition_outputs():
    definition = {
        "inputs": [],
        "outputs": [
            {"name": "first", "linkIds": [1]},
            {"name": "second", "linkIds": [1]},
        ],
        "nodes": [{"id": 7, "type": "Producer", "inputs": [], "outputs": [{"name": "value"}]}],
        "links": [{"id": 1, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0}],
    }

    _nodes, _links, _input_targets, output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert output_sources == {0: (7, 0), 1: (7, 0)}
    ctx = workflow_to_api._SubgraphCtx()
    ctx.output_sources["10"] = output_sources
    external = [[11, 10, 0, 20, 0, "*"], [12, 10, 1, 21, 0, "*"]]
    rewritten = workflow_to_api._rewrite_links_for_subgraphs(external, ctx, [])
    assert [link[1:3] for link in rewritten] == [["10:7", 0], ["10:7", 0]]


def test_definition_input_to_output_passthrough_uses_the_outer_input_source():
    definition = {
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [{"name": "result", "linkIds": [1]}],
        "nodes": [],
        "links": [{"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": -20, "target_slot": 0}],
    }
    _nodes, _links, input_targets, output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = input_targets
    ctx.output_sources["10"] = output_sources
    ctx.outer_to_input_idx["10"] = {0: 0}
    external = [[11, "producer", 2, 10, 0, "*"], [12, 10, 0, "consumer", 0, "*"]]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs(external, ctx, [])

    assert next(link for link in rewritten if link[0] == 12)[1:3] == ["producer", 2]


def test_unwired_input_to_output_passthrough_drops_the_consumer_row():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.output_sources["10"] = {0: (-10, 0)}

    assert workflow_to_api._rewrite_links_for_subgraphs([[12, 10, 0, "consumer", 0, "*"]], ctx, []) == []


def test_passthrough_uses_the_held_outer_input_not_stale_row_order():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.output_sources["10"] = {0: (-10, 1)}
    ctx.held_input_idx["10"] = {2: (1,)}
    ctx.input_holders[2] = [("10", 1)]
    links = [
        [1, "stale", 0, 10, 1, "*"],
        [2, "live", 3, 10, 0, "*"],
        [3, 10, 0, "consumer", 0, "*"],
    ]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs(links, ctx, [])

    assert next(link for link in rewritten if link[0] == 3)[1:3] == ["live", 3]
    assert all(link[0] != 1 for link in rewritten)


def test_nested_input_to_output_passthrough_inherits_the_parent_source():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [(7, 0)]}
    ctx.output_sources["10"] = {0: (7, 0)}
    ctx.input_targets["10:7"] = {}
    ctx.output_sources["10:7"] = {0: ("-10", 0)}
    ctx.held_input_idx["10"] = {1: (0,)}
    ctx.input_holders[1] = [("10", 0)]
    links = [
        [1, "producer", 2, 10, 0, "*"],
        [2, 10, 0, "consumer", 0, "*"],
    ]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs(links, ctx, [])

    assert next(link for link in rewritten if link[0] == 2)[1:3] == ["producer", 2]


def test_passthrough_uses_input_membership_and_accepts_string_proxy_id():
    definition = {
        "inputs": [
            {"name": "wrong", "linkIds": []},
            {"name": "right", "linkIds": [1]},
        ],
        "outputs": [{"name": "result", "linkIds": [1]}],
        "nodes": [],
        "links": [{"id": 1, "origin_id": "-10", "origin_slot": 0, "target_id": -20, "target_slot": 0}],
    }

    _nodes, _links, _inputs, output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert output_sources == {0: (-10, 1)}


def test_large_serialized_boundary_does_not_consume_the_fanout_reserve():
    count = 5_001
    definition = {
        "inputs": [{"name": f"value-{index}", "linkIds": [index]} for index in range(count)],
        "outputs": [],
        "nodes": [
            {"id": index, "type": "Example", "inputs": [{"name": "value", "link": index}], "outputs": []}
            for index in range(count)
        ],
        "links": [
            {"id": index, "origin_id": -10, "origin_slot": index, "target_id": index, "target_slot": 0}
            for index in range(count)
        ],
    }

    _nodes, _links, input_targets, _output_sources = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert len(input_targets) == count
    outer_links = [[10_000 + index, "source", 0, 10, index, "*"] for index in range(count)]
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = input_targets
    assert len(workflow_to_api._rewrite_links_for_subgraphs(outer_links, ctx, [])) == count


def test_subgraph_input_resolution_fails_closed_at_materialization_cap():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["root"] = {
        0: [(node_id, 0) for node_id in range(workflow_to_api._MAX_RESOLVED_SUBGRAPH_INPUTS + 1)]
    }

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="input resolution exceeded"):
        workflow_to_api._resolve_subgraph_input_all("root", 0, ctx)


def test_held_definition_index_is_not_mapped_through_outer_order_twice():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [("a", 0)], 1: [("b", 0)]}
    ctx.outer_to_input_idx["10"] = {0: 1, 1: 0}
    ctx.held_input_idx["10"] = {7: (1,)}
    ctx.input_holders[7] = [("10", 1)]
    nodes = [
        {"id": "10:a", "inputs": [{"name": "value", "link": None}]},
        {"id": "10:b", "inputs": [{"name": "value", "link": None}]},
    ]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, 10, 0, "*"]], ctx, nodes)

    assert rewritten[0][3:5] == ["10:b", 0]
    assert nodes[0]["inputs"][0]["link"] is None
    assert nodes[1]["inputs"][0]["link"] == 7


def test_expanded_holder_recovers_a_stale_declared_target():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [("inside", 0)]}
    ctx.held_input_idx["10"] = {7: (0,)}
    ctx.input_holders[7] = [("10", 0)]
    nodes = [{"id": "10:inside", "inputs": [{"name": "value", "link": None}]}]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, "missing", 9, "*"]], ctx, nodes)

    assert rewritten[0][3:5] == ["10:inside", 0]
    assert nodes[0]["inputs"][0]["link"] == 7


def test_one_outer_link_fans_out_to_every_instance_input_holder():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [("a", 0)], 1: [("b", 0)]}
    ctx.held_input_idx["10"] = {7: (0, 1)}
    ctx.input_holders[7] = [("10", 0), ("10", 1)]
    nodes = [
        {"id": "10:a", "inputs": [{"name": "value", "link": None}]},
        {"id": "10:b", "inputs": [{"name": "value", "link": None}]},
    ]

    workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, 10, 0, "*"]], ctx, nodes)

    assert [node["inputs"][0]["link"] for node in nodes] == [7, 7]


def test_definition_membership_requires_the_boundary_proxy_endpoints():
    definition = {
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [{"name": "result", "linkIds": [2]}],
        "nodes": [
            {
                "id": 7,
                "type": "Example",
                "inputs": [{"name": "value", "link": 1}],
                "outputs": [{"name": "result"}],
            }
        ],
        "links": [
            {"id": 1, "origin_id": 99, "origin_slot": 0, "target_id": 7, "target_slot": 0},
            {"id": 2, "origin_id": 7, "origin_slot": 0, "target_id": 99, "target_slot": 0},
        ],
    }

    _nodes, _links, inputs, outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert inputs == {}
    assert outputs == {}


def test_first_live_definition_link_for_an_output_wins():
    definition = {
        "inputs": [],
        "outputs": [{"name": "result", "linkIds": [2, 1]}],
        "nodes": [
            {"id": 7, "type": "First", "inputs": [], "outputs": [{"name": "value"}]},
            {"id": 8, "type": "Second", "inputs": [], "outputs": [{"name": "value"}]},
        ],
        "links": [
            {"id": 1, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0},
            {"id": 2, "origin_id": 8, "origin_slot": 0, "target_id": -20, "target_slot": 0},
        ],
    }

    _nodes, _links, _inputs, outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert outputs == {0: (7, 0)}


@pytest.mark.parametrize("field", ["inputs", "outputs", "nodes", "links"])
def test_subgraph_expansion_treats_non_list_containers_as_empty(field):
    definition = {"inputs": [], "outputs": [], "nodes": [], "links": []}
    definition[field] = 5

    nodes, links, inputs, outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert isinstance(nodes, list)
    assert isinstance(links, list)
    assert inputs == {}
    assert outputs == {}


def test_materialization_cap_allows_the_documented_direct_fanout():
    count = 3_434
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [(index, 0) for index in range(count)]}
    nodes = [{"id": f"10:{index}", "inputs": [{"name": "value", "link": None}]} for index in range(count)]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, 10, 0, "*"]], ctx, nodes)

    assert len(rewritten) == 1
    assert all(node["inputs"][0]["link"] == 7 for node in nodes)


def test_repeated_instances_reuse_definition_boundary_indexes():
    subgraph_id = "22222222-3333-4444-5555-666666666666"
    definition = {
        "id": subgraph_id,
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [],
        "nodes": [{"id": 7, "type": "Example", "inputs": [{"name": "value", "link": 1}], "outputs": []}],
        "links": [{"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 7, "target_slot": 0}],
    }
    nodes = [
        {"id": 10, "type": subgraph_id, "inputs": [], "outputs": []},
        {"id": 11, "type": subgraph_id, "inputs": [], "outputs": []},
    ]
    from comfy_cli.cql import promoted

    with (
        mock.patch.object(promoted, "_link_holders", wraps=promoted._link_holders) as holders,
        mock.patch.object(promoted, "_listed_link_ids", wraps=promoted._listed_link_ids) as listed,
    ):
        workflow_to_api._expand_subgraphs(nodes, [], {subgraph_id: definition})

    assert holders.call_count == 1
    assert listed.call_count == 2


def test_dangling_outer_holder_ids_are_reserved_before_interior_links_are_minted():
    subgraph_id = "22222222-3333-4444-5555-666666666666"
    definition = {
        "id": subgraph_id,
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [],
        "nodes": [
            {"id": 7, "type": "Source", "inputs": [{"name": "value", "link": 1}], "outputs": [{}]},
            {"id": 8, "type": "Target", "inputs": [{"name": "value", "link": 2}], "outputs": []},
        ],
        "links": [
            {"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 7, "target_slot": 0},
            {"id": 2, "origin_id": 7, "origin_slot": 0, "target_id": 8, "target_slot": 0},
        ],
    }
    nodes = [
        {
            "id": 10,
            "type": subgraph_id,
            "inputs": [{"name": "value", "link": 3}],
            "outputs": [],
        }
    ]

    _nodes, links, ctx = workflow_to_api._expand_subgraphs(nodes, [], {subgraph_id: definition})

    assert ctx.input_holders[3] == [("10", 0)]
    assert links and all(link[0] > 3 for link in links)


def test_expansion_preserves_raw_input_slots_for_boundary_updates():
    definition = {
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [],
        "nodes": [
            {
                "id": 7,
                "type": "Example",
                "inputs": ["malformed", {"name": "value", "link": 1}],
                "outputs": [],
            }
        ],
        "links": [{"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 7, "target_slot": 1}],
    }

    nodes, _links, input_targets, _outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = input_targets
    workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, 10, 0, "*"]], ctx, nodes)

    assert nodes[0]["inputs"][0] == "malformed"
    assert nodes[0]["inputs"][1]["link"] == 7


@pytest.mark.parametrize("target_slot", [[], {}, True, 1.0])
def test_plain_malformed_or_stale_target_slots_do_not_overwrite_holders(target_slot):
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["unrelated-subgraph"] = {0: [(7, 0)]}
    nodes = [
        {
            "id": "plain",
            "inputs": [
                {"name": "other", "link": 9},
                {"name": "actual", "link": 7},
            ],
        }
    ]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, "plain", target_slot, "*"]], ctx, nodes)

    assert nodes[0]["inputs"][0]["link"] == 9
    assert nodes[0]["inputs"][1]["link"] == 7
    assert rewritten[0][3:5] == ["plain", 1]


def test_plain_holder_keeps_a_row_when_an_expanded_holder_resolves_nowhere():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {}
    ctx.input_holders[7] = [("10", 0)]
    nodes = [{"id": "plain", "inputs": [{"name": "value", "link": 7}]}]

    rewritten = workflow_to_api._rewrite_links_for_subgraphs([[7, "source", 0, 10, 0, "*"]], ctx, nodes)

    assert rewritten == [[7, "source", 0, "plain", 0, "*"]]


def test_duplicate_rows_reuse_one_materialized_holder_route():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [(7, 0)]}
    ctx.input_holders[5] = [("10", 0)]
    nodes = [{"id": "10:7", "inputs": [{"name": "value", "link": None}]}]
    links = [[5, f"source-{index}", 0, 10, 0, "*"] for index in range(100)]

    with mock.patch.object(
        workflow_to_api,
        "_resolve_subgraph_input_all",
        wraps=workflow_to_api._resolve_subgraph_input_all,
    ) as resolve:
        workflow_to_api._rewrite_links_for_subgraphs(links, ctx, nodes)

    # One root and one leaf visit, independent of the 100 duplicate rows.
    assert resolve.call_count == 2
    assert nodes[0]["inputs"][0]["link"] == 5


def test_dangling_interior_link_id_is_cleared_before_outer_scope_indexing():
    assert workflow_to_api._rewrite_internal_input(
        {"name": "value", "link": 7},
        internal_link_map={},
        link_id_remap={},
    ) == {"name": "value", "link": None}


def test_non_interior_boundary_row_id_is_cleared_before_outer_scope_indexing():
    assert workflow_to_api._rewrite_internal_input(
        {"name": "value", "link": 7},
        internal_link_map={7: {"id": 7, "origin_id": 5, "target_id": -20}},
        link_id_remap={},
    ) == {"name": "value", "link": None}


def test_last_boundary_row_shadows_an_earlier_interior_row_with_the_same_id():
    definition = {
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [],
        "nodes": [
            {"id": 7, "type": "Source", "inputs": [], "outputs": [{}]},
            {"id": 8, "type": "Sink", "inputs": [{"name": "value", "link": 1}], "outputs": []},
        ],
        "links": [
            {"id": 1, "origin_id": 7, "origin_slot": 0, "target_id": 8, "target_slot": 0},
            {"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": 8, "target_slot": 0},
        ],
    }

    nodes, links, _inputs, _outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert links == []
    assert next(node for node in nodes if node["id"] == "10:8")["inputs"][0]["link"] is None


def test_string_input_proxy_row_is_not_expanded_as_an_interior_edge():
    definition = {
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [],
        "nodes": [{"id": 7, "type": "Example", "inputs": [{"name": "value", "link": 1}], "outputs": []}],
        "links": [{"id": 1, "origin_id": "-10", "origin_slot": 0, "target_id": 7, "target_slot": 0}],
    }

    nodes, links, input_targets, _outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert links == []
    assert input_targets == {0: [(7, 0)]}
    assert nodes[0]["inputs"][0]["link"] is None


def test_duplicate_output_rows_resolve_each_link_id_once():
    class CountingNode(dict):
        output_reads = 0

        def get(self, key, default=None):
            if key == "outputs":
                type(self).output_reads += 1
            return super().get(key, default)

    count = 200
    node = CountingNode(id=7, type="Example", inputs=[], outputs=[{"name": "value"}])
    definition = {
        "inputs": [],
        "outputs": [{"name": f"out-{index}", "linkIds": [1]} for index in range(count)],
        "nodes": [node],
        "links": [
            {"id": 1, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0} for _ in range(count)
        ],
    }

    _nodes, _links, _inputs, outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert len(outputs) == count
    assert CountingNode.output_reads == 1


@pytest.mark.parametrize(
    ("last_row", "expected"),
    [
        ({"id": 1, "origin_id": 8, "origin_slot": 0, "target_id": -20, "target_slot": 0}, (8, 0)),
        ({"id": 1, "origin_id": 8, "origin_slot": 0, "target_id": 7, "target_slot": 0}, None),
    ],
)
def test_duplicate_definition_output_rows_use_the_last_owner(last_row, expected):
    definition = {
        "inputs": [],
        "outputs": [{"name": "out", "linkIds": [1]}],
        "nodes": [
            {"id": 7, "type": "First", "inputs": [], "outputs": [{}]},
            {"id": 8, "type": "Last", "inputs": [], "outputs": [{}]},
        ],
        "links": [
            {"id": 1, "origin_id": 7, "origin_slot": 0, "target_id": -20, "target_slot": 0},
            last_row,
        ],
    }

    _nodes, _links, _inputs, outputs = workflow_to_api._expand_one_subgraph({"id": 10}, definition, [])

    assert outputs.get(0) == expected


def test_duplicate_outer_rows_use_the_link_maps_last_source():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [(7, 0)]}
    ctx.input_holders[5] = [("10", 0)]

    workflow_to_api._rewrite_links_for_subgraphs(
        [[5, "first", 0, 10, 0, "*"], [5, "last", 1, 10, 0, "*"]],
        ctx,
        [],
    )

    assert ctx.input_sources["10"][0] == ("last", 1)


def test_unwired_authoritative_passthrough_drops_every_duplicate_outer_row():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.output_sources["10"] = {0: (-10, 0)}
    links = [[5, "stale", 0, 20, 0, "*"], [5, 10, 0, 20, 0, "*"]]

    assert workflow_to_api._rewrite_links_for_subgraphs(links, ctx, []) == []


@pytest.mark.parametrize("name", [["unhashable"], {"nested": "name"}, 7])
def test_subgraph_input_name_maps_normalize_malformed_names(name):
    definition = {
        "inputs": [{"name": name, "linkIds": [1]}],
        "outputs": [],
        "nodes": [{"id": 7, "type": "Example", "inputs": [{"name": name, "link": 1}], "outputs": []}],
        "links": [{"id": 1, "origin_id": -10, "target_id": 7, "target_slot": 0}],
    }
    outer = {"id": 10, "inputs": [{"name": copy.deepcopy(name), "link": 20}]}
    cache: dict = {}

    _nodes, _links, targets, _outputs = workflow_to_api._expand_one_subgraph(
        outer, definition, [], _definition_cache=cache
    )

    assert targets == {0: [(7, 0)]}
    assert workflow_to_api._outer_slot_to_input_idx(outer, definition, _definition_cache=cache) == {0: 0}


def test_subgraph_expansion_allocates_ids_only_for_interior_rows_and_caches_indexes():
    definition = {
        "inputs": [{"name": "value", "linkIds": [1]}],
        "outputs": [],
        "nodes": [
            {"id": 7, "type": "Source", "inputs": [{"name": "value", "link": 1}], "outputs": [{}]},
            {"id": 8, "type": "Sink", "inputs": [{"name": "value", "link": 2}], "outputs": []},
        ],
        "links": [
            {"id": 1, "origin_id": -10, "target_id": 7, "target_slot": 0},
            {"id": 2, "origin_id": 7, "origin_slot": 0, "target_id": 8, "target_slot": 0},
        ],
    }
    cache: dict = {}
    counter = [10]

    _nodes, links, _inputs, _outputs = workflow_to_api._expand_one_subgraph(
        {"id": 20}, definition, [], _definition_cache=cache, _link_id_counter=counter
    )

    assert counter == [11]
    assert [link[0] for link in links] == [10]
    assert len(cache[id(definition)]) == 13
    assert set(cache[id(definition)][11]) == {1, 2}
    assert [link["id"] for link in cache[id(definition)][12]] == [2]


def test_recursive_subgraph_expansion_has_a_proportional_output_cap():
    def uuid_for(level: int) -> str:
        return f"00000000-0000-4000-8000-{level:012d}"

    definitions = []
    for level in range(10):
        node_type = uuid_for(level + 1) if level < 9 else "Plain"
        definitions.append(
            {
                "id": uuid_for(level),
                "inputs": [],
                "outputs": [],
                "nodes": [{"id": index, "type": node_type, "inputs": [], "outputs": []} for index in range(4)],
                "links": [],
            }
        )
    workflow = {
        "nodes": [{"id": 1, "type": uuid_for(0), "inputs": [], "outputs": []}],
        "links": [],
        "definitions": {"subgraphs": definitions},
    }

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="proportional safe limit"):
        convert_ui_to_api(workflow, {})


def test_expansion_charges_node_inputs_before_allocating_the_next_instance(monkeypatch):
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {
        "id": definition_id,
        "inputs": [],
        "outputs": [],
        "nodes": [{"id": 7, "type": "Plain", "inputs": [{"name": str(index)} for index in range(10)], "outputs": []}],
        "links": [],
    }
    nodes = [{"id": index, "type": definition_id, "inputs": [], "outputs": []} for index in range(3)]
    monkeypatch.setattr(workflow_to_api, "_MIN_SUBGRAPH_EXPANSION_BUDGET", 0)
    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_RATIO", 1)

    with (
        mock.patch.object(
            workflow_to_api, "_expand_one_subgraph", wraps=workflow_to_api._expand_one_subgraph
        ) as expand,
        pytest.raises(workflow_to_api.WorkflowConversionError, match="proportional safe limit"),
    ):
        workflow_to_api._expand_subgraphs(nodes, [], {definition_id: definition})

    assert expand.call_count == 1


def test_node_expansion_cost_counts_copied_mapping_keys_and_id_bytes():
    node = {
        "id": "long-id",
        "type": "Plain",
        "padding": True,
        "inputs": [{"name": "value", "link": 1, "padding": True}],
        "outputs": [{}],
    }

    assert workflow_to_api._node_expansion_cost(node) >= len(node) + len("long-id") + 3


def test_instance_expansion_cost_charges_each_repeated_outer_id_prefix():
    definition = {
        "nodes": [{"id": 1, "inputs": []}, {"id": 2, "inputs": []}],
        "links": [
            {"id": 1, "origin_id": 1, "target_id": 2},
            {"id": 2, "origin_id": 2, "target_id": 1},
        ],
    }
    outer_id = "x" * 1000

    extra = workflow_to_api._instance_expansion_cost(definition, outer_id) - workflow_to_api._definition_expansion_cost(
        definition
    )

    assert extra == (len(outer_id) + 1) * (2 + 2 * 2)


def test_definition_expansion_cost_charges_link_endpoint_id_bytes():
    definition = {
        "nodes": [],
        "links": [{"id": 1, "origin_id": "x" * 1000, "target_id": "y" * 2000}],
    }

    assert workflow_to_api._definition_expansion_cost(definition) >= 3001


def test_definition_expansion_cost_charges_declared_inputs_and_memberships():
    definition = {
        "inputs": [{"name": f"value-{index}", "linkIds": list(range(10))} for index in range(20)],
        "nodes": [],
        "links": [],
    }

    assert workflow_to_api._definition_expansion_cost(definition) >= 20 * 12


def test_promoted_overlay_budget_charges_declared_inputs(monkeypatch):
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {
        "id": definition_id,
        "inputs": [{"name": f"value-{index}"} for index in range(4)],
        "nodes": [],
        "links": [],
    }
    workflow = {"nodes": [{"id": 1, "type": definition_id}], "links": []}
    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_BUDGET", 4)

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="promoted-value overlay exceeded"):
        workflow_to_api._overlay_promoted_host_values({}, workflow, {definition_id: definition})


def test_promoted_overlay_budget_charges_cached_boundary_targets(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    workflow = {"nodes": [{"id": 1, "type": definition_id, "widgets_values": ["host"]}], "links": []}
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_BUDGET", 4)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [([str(i)], "value") for i in range(3)])

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="promoted-value overlay exceeded"):
        workflow_to_api._overlay_promoted_host_values({}, workflow, {definition_id: definition})


def test_promoted_overlay_treats_ordinary_interior_link_as_live(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    workflow = {
        "nodes": [
            {"id": 1, "type": definition_id, "inputs": [{"name": "value", "link": 9}], "widgets_values": ["host"]}
        ],
        "links": [{"id": 9, "origin_id": 2, "origin_slot": 0, "target_id": 1, "target_slot": 0}],
    }
    prompt = {"1:leaf": {"inputs": {"value": "interior"}}}
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [(["leaf"], "value")])

    workflow_to_api._overlay_promoted_host_values(prompt, workflow, {definition_id: definition})

    assert prompt["1:leaf"]["inputs"]["value"] == "interior"


def test_promoted_overlay_uses_expansion_slot_mapping_for_liveness(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": 7}, {"name": "7"}], "nodes": [], "links": []}
    workflow = {
        "nodes": [
            {
                "id": 1,
                "type": definition_id,
                "inputs": [{"name": "stale-name", "link": 9}, {"name": "7", "link": None}],
                "widgets_values": ["host"],
            }
        ],
        "links": [[9, 2, 0, 1, 0, "STRING"]],
    }
    prompt = {"1:leaf": {"inputs": {"value": "interior"}}}
    item = promoted.PromotedInput("7", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [(["leaf"], "value")])

    workflow_to_api._overlay_promoted_host_values(prompt, workflow, {definition_id: definition})

    assert prompt["1:leaf"]["inputs"]["value"] == "interior"


def test_promoted_overlay_prefers_a_live_duplicate_mapped_slot(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    workflow = {
        "nodes": [
            {
                "id": 1,
                "type": definition_id,
                "inputs": [{"name": "value", "link": None}, {"name": "value", "link": 9}],
                "widgets_values": ["host"],
            }
        ],
        "links": [[9, 2, 0, 1, 1, "STRING"]],
    }
    prompt = {"1:leaf": {"inputs": {"value": "live external value"}}}
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [(["leaf"], "value")])

    workflow_to_api._overlay_promoted_host_values(prompt, workflow, {definition_id: definition})

    assert prompt["1:leaf"]["inputs"]["value"] == "live external value"


def test_nested_overlay_keeps_a_uniquely_listed_input_proxy_value(monkeypatch):
    from comfy_cli.cql import promoted

    parent_id = "00000000-0000-4000-8000-000000000001"
    child_id = "00000000-0000-4000-8000-000000000002"
    child = {"id": child_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    parent = {
        "id": parent_id,
        "inputs": [{"name": "value", "linkIds": [7]}],
        "nodes": [
            {
                "id": "nested",
                "type": child_id,
                "inputs": [{"name": "value", "link": 7}],
                "widgets_values": ["stale nested host"],
            }
        ],
        # Holder routing makes this uniquely listed input-proxy row live even
        # when redundant endpoint fields are absent.
        "links": [{"id": 7, "origin_id": -10}],
    }
    workflow = {"nodes": [{"id": 1, "type": parent_id}], "links": []}
    prompt = {"1:nested:leaf": {"inputs": {"value": "external value"}}}
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda sg, *_args: [item] if sg is child else [])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [(["leaf"], "value")])

    workflow_to_api._overlay_promoted_host_values(prompt, workflow, {parent_id: parent, child_id: child})

    assert prompt["1:nested:leaf"]["inputs"]["value"] == "external value"


def test_promoted_overlay_ignores_unhashable_link_ids(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    workflow = {
        "nodes": [{"id": 1, "type": definition_id, "widgets_values": ["host"]}],
        "links": [{"id": [], "origin_id": -10, "target_id": 1}],
    }
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [])

    workflow_to_api._overlay_promoted_host_values({}, workflow, {definition_id: definition})


def test_promoted_overlay_ignores_incomplete_interior_link_rows(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    workflow = {
        "nodes": [
            {"id": 1, "type": definition_id, "inputs": [{"name": "value", "link": 9}], "widgets_values": ["host"]}
        ],
        "links": [{"id": 9}],
    }
    prompt = {"1:leaf": {"inputs": {"value": "interior"}}}
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [(["leaf"], "value")])

    workflow_to_api._overlay_promoted_host_values(prompt, workflow, {definition_id: definition})

    assert prompt["1:leaf"]["inputs"]["value"] == "host"


def test_duplicate_normalized_definition_input_names_use_the_first_slot():
    definition = {"inputs": [{"name": 7}, {"name": "7"}]}
    outer = {"inputs": [{"name": "7"}]}

    assert workflow_to_api._outer_slot_to_input_idx(outer, definition) == {0: 0}


def test_expansion_budget_is_clamped_to_an_absolute_cap(monkeypatch):
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {
        "id": definition_id,
        "inputs": [],
        "outputs": [],
        "nodes": [{"id": index, "type": "Plain", "inputs": [], "outputs": []} for index in range(20)],
        "links": [],
    }
    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_BUDGET", 10)

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="proportional safe limit"):
        workflow_to_api._expand_subgraphs(
            [{"id": "x" * 1000, "type": definition_id, "inputs": [], "outputs": []}],
            [],
            {definition_id: definition},
        )


def test_expansion_budget_has_a_floor_for_legitimate_reuse(monkeypatch):
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {
        "id": definition_id,
        "inputs": [],
        "outputs": [],
        "nodes": [{"id": index, "type": "Plain", "inputs": [], "outputs": []} for index in range(20)],
        "links": [],
    }
    nodes = [{"id": index, "type": definition_id, "inputs": [], "outputs": []} for index in range(20)]
    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_RATIO", 1)

    expanded, _links, _ctx = workflow_to_api._expand_subgraphs(nodes, [], {definition_id: definition})

    assert len(expanded) == 400


def test_subgraph_depth_exhaustion_fails_closed():
    def uuid_for(level: int) -> str:
        return f"00000000-0000-4000-8000-{level:012d}"

    definitions = [
        {
            "id": uuid_for(level),
            "inputs": [],
            "outputs": [],
            "nodes": [
                {
                    "id": 1,
                    "type": uuid_for(level + 1) if level < 10 else "Plain",
                    "inputs": [],
                    "outputs": [],
                }
            ],
            "links": [],
        }
        for level in range(11)
    ]
    workflow = {
        "nodes": [{"id": 1, "type": uuid_for(0), "inputs": [], "outputs": []}],
        "links": [],
        "definitions": {"subgraphs": definitions},
    }

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="iteration safe limit"):
        convert_ui_to_api(workflow, {})


def test_iteration_cap_tolerates_an_unhashable_sibling_type():
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {
        "id": definition_id,
        "inputs": [],
        "outputs": [],
        "nodes": [
            {"id": 1, "type": ["malformed"], "inputs": [], "outputs": []},
            {"id": 2, "type": definition_id, "inputs": [], "outputs": []},
        ],
        "links": [],
    }

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="iteration safe limit"):
        workflow_to_api._expand_subgraphs(
            [{"id": 1, "type": definition_id, "inputs": [], "outputs": []}], [], {definition_id: definition}
        )


def test_iteration_cap_ignores_a_non_uuid_definition_name_after_uuid_expansion():
    def uuid_for(level: int) -> str:
        return f"00000000-0000-4000-8000-{level:012d}"

    definitions = {
        uuid_for(level): {
            "id": uuid_for(level),
            "inputs": [],
            "outputs": [],
            "nodes": [
                {
                    "id": level,
                    "type": uuid_for(level + 1) if level < 9 else "named-definition",
                    "inputs": [],
                    "outputs": [],
                }
            ],
            "links": [],
        }
        for level in range(10)
    }
    definitions["named-definition"] = {
        "id": "named-definition",
        "inputs": [],
        "outputs": [],
        "nodes": [],
        "links": [],
    }

    nodes, _links, _ctx = workflow_to_api._expand_subgraphs(
        [{"id": 1, "type": uuid_for(0), "inputs": [], "outputs": []}], [], definitions
    )

    assert [node["type"] for node in nodes] == ["named-definition"]


def test_promoted_overlay_skips_non_uuid_definition_instances():
    named = {"id": "named", "inputs": [], "nodes": [], "links": []}
    workflow = {"nodes": [{"id": 1, "type": "named", "widgets_values": []}], "links": []}

    with mock.patch("comfy_cli.cql.promoted.promoted_inputs") as resolve:
        workflow_to_api._overlay_promoted_host_values({}, workflow, {"named": named})

    resolve.assert_not_called()


def test_promoted_overlay_caches_live_links_for_sibling_instances(monkeypatch):
    from comfy_cli.cql import promoted

    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "value"}], "nodes": [], "links": []}
    workflow = {
        "nodes": [
            {"id": index, "type": definition_id, "inputs": [{"name": "value", "link": None}]} for index in range(20)
        ],
        "links": [[index, "source", 0, index, 0, "STRING"] for index in range(100)],
    }
    item = promoted.PromotedInput("value", "STRING", index=0, value_index=0)
    monkeypatch.setattr(promoted, "promoted_inputs", lambda *_args: [item])
    monkeypatch.setattr(promoted, "boundary_targets", lambda *_args: [])

    with mock.patch.object(promoted, "_live_link_keys", wraps=promoted._live_link_keys) as live_keys:
        workflow_to_api._overlay_promoted_host_values({}, workflow, {definition_id: definition})

    assert live_keys.call_count == 1


def test_expansion_uses_one_mapped_winner_for_colliding_live_inputs():
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {"id": definition_id, "inputs": [{"name": "cfg"}], "nodes": [], "links": []}
    instance = {
        "id": 10,
        "type": definition_id,
        "inputs": [{"name": "cfg", "link": 5}, {"name": "cfg", "link": 6}],
    }
    links = [[5, 1, 0, 10, 0, "FLOAT"], [6, 2, 0, 10, 1, "FLOAT"]]

    _nodes, _links, ctx = workflow_to_api._expand_subgraphs([instance], links, {definition_id: definition})

    assert ctx.held_input_idx["10"] == {5: (0,)}


def test_output_boundary_row_held_by_an_input_becomes_an_interior_edge():
    definition_id = "00000000-0000-4000-8000-000000000001"
    definition = {
        "id": definition_id,
        "inputs": [],
        "outputs": [{"name": "value", "linkIds": [1]}],
        "nodes": [
            {"id": 1, "type": "Source", "inputs": [], "outputs": [{"name": "out", "links": [1]}]},
            {"id": 2, "type": "Target", "inputs": [{"name": "value", "link": 1}], "outputs": []},
        ],
        "links": [{"id": 1, "origin_id": 1, "origin_slot": 0, "target_id": -20, "target_slot": 0}],
    }

    nodes, links, _ctx = workflow_to_api._expand_subgraphs(
        [{"id": 10, "type": definition_id, "inputs": []}], [], {definition_id: definition}
    )

    target = next(node for node in nodes if node["id"] == "10:2")
    holder_id = target["inputs"][0]["link"]
    assert next(link for link in links if link[0] == holder_id)[1:5] == ["10:1", 0, "10:2", 0]


def test_passthrough_output_resolution_depth_fails_closed(monkeypatch):
    ctx = workflow_to_api._SubgraphCtx()
    ctx.output_sources["10"] = {0: (-10, 0)}
    ctx.input_sources["10"] = {0: ("10", 0)}
    monkeypatch.setattr(workflow_to_api, "_MAX_RESOLUTION_DEPTH", 2)

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="output resolution exceeded"):
        workflow_to_api._resolve_subgraph_output("10", 0, ctx)


def test_input_source_budget_charges_plain_fanout_targets():
    ctx = workflow_to_api._SubgraphCtx()
    ctx.input_targets["10"] = {0: [(7, 0), (8, 0)]}

    with pytest.raises(workflow_to_api.WorkflowConversionError, match="input-source resolution exceeded"):
        workflow_to_api._record_subgraph_input_source("10", 0, ("source", 0), ctx, budget=[2])


def test_promotion_traversal_limit_is_a_structured_conversion_failure(object_info):
    with (
        mock.patch(
            "comfy_cli.cql.promoted.promoted_inputs",
            side_effect=PromotionTraversalLimitError("promoted input traversal exceeded"),
        ),
        pytest.raises(workflow_to_api.WorkflowConversionError, match="promoted input traversal exceeded"),
    ):
        convert_ui_to_api(_load("audio_minimax_music_3.json"), object_info)


def test_qwen_image_2_1_edit_prompt_reaches_the_switch_socket(object_info):
    api = convert_ui_to_api(_load("image_qwen_image_2_1_image_edit.json"), object_info)
    prompt = _api_node(api, "TextGenerate", "459:500")["inputs"]["prompt"]
    switch = _api_node(api, "ComfySwitchNode", "459:484")["inputs"]
    assert prompt == "Replace costumes for the character"
    assert switch["on_false"] == prompt, (
        "the frontend inlines the prompt into the switch socket; without it the encoder gets 'None'"
    )
    assert switch["on_true"] == ["459:500", 0]


_SOCKET_SG = "11111111-2222-4333-8444-555555555555"


def _prompt_to_widget_and_socket(sg_id: str = _SOCKET_SG) -> dict:
    return {
        "id": sg_id,
        "inputs": [{"name": "prompt", "type": "STRING", "linkIds": [1, 2]}],
        "nodes": [
            {
                "id": "text",
                "type": "PrimitiveStringMultiline",
                "inputs": [{"name": "value", "type": "STRING", "link": 1, "widget": {"name": "value"}}],
                "widgets_values": ["interior default"],
            },
            {
                "id": "switch",
                "type": "ComfySwitchNode",
                "inputs": [{"name": "on_false", "type": "*", "link": 2}],
            },
        ],
        "links": [
            {"id": 1, "origin_id": -10, "origin_slot": 0, "target_id": "text", "target_slot": 0},
            {"id": 2, "origin_id": -10, "origin_slot": 0, "target_id": "switch", "target_slot": 0},
        ],
    }


def _nested_outer(inner_values: list | None = None) -> tuple[str, dict]:
    outer_id = "66666666-7777-4888-8999-000000000000"
    inner = {"id": "inner", "type": _SOCKET_SG, "inputs": [{"name": "prompt", "link": 99}]}
    if inner_values is not None:
        inner["widgets_values"] = inner_values
    return outer_id, {
        "id": outer_id,
        "inputs": [{"name": "prompt", "type": "STRING", "linkIds": [99]}],
        "nodes": [inner],
        "links": [{"id": 99, "origin_id": -10, "origin_slot": 0, "target_id": "inner", "target_slot": 0}],
    }


def _socket_api(prefix: str) -> dict:
    return {
        f"{prefix}:text": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "interior default"}},
        f"{prefix}:switch": {"class_type": "ComfySwitchNode", "inputs": {"switch": False}},
    }


def test_host_value_reaches_a_non_widget_socket_the_input_feeds():
    workflow = {
        "nodes": [
            {"id": 9, "type": _SOCKET_SG, "inputs": [{"name": "prompt", "link": None}], "widgets_values": ["host"]}
        ],
        "links": [],
    }
    api = _socket_api("9")

    workflow_to_api._overlay_promoted_host_values(api, workflow, {_SOCKET_SG: _prompt_to_widget_and_socket()})

    assert api["9:text"]["inputs"]["value"] == "host"
    assert api["9:switch"]["inputs"]["on_false"] == "host"


def test_host_value_reaches_a_socket_through_a_nested_instance():
    outer_id, outer = _nested_outer()
    workflow = {"nodes": [{"id": 9, "type": outer_id, "widgets_values": ["outer host"]}], "links": []}
    api = _socket_api("9:inner")

    workflow_to_api._overlay_promoted_host_values(
        api, workflow, {outer_id: outer, _SOCKET_SG: _prompt_to_widget_and_socket()}
    )

    assert api["9:inner:switch"]["inputs"]["on_false"] == "outer host"


def test_socket_only_input_gets_no_host_value():
    sg = _prompt_to_widget_and_socket()
    sg["inputs"][0]["linkIds"] = [2]
    sg["links"] = [link for link in sg["links"] if link["id"] == 2]
    sg["nodes"][0]["inputs"][0]["link"] = None
    from comfy_cli.cql import promoted

    assert [pi.is_widget for pi in promoted.promoted_inputs(sg, {_SOCKET_SG: sg})] == [False]
    workflow = {"nodes": [{"id": 9, "type": _SOCKET_SG, "widgets_values": ["stray"]}], "links": []}
    api = _socket_api("9")

    workflow_to_api._overlay_promoted_host_values(api, workflow, {_SOCKET_SG: sg})

    assert "on_false" not in api["9:switch"]["inputs"], "a socket-only input has no host widget in the frontend"


def test_external_link_into_the_input_leaves_the_socket_to_expansion(object_info):
    wf = _load("image_qwen_image_2_1_image_edit.json")
    inst = next(n for n in wf["nodes"] if n["id"] == 459)
    slot = next(i for i, entry in enumerate(inst["inputs"]) if entry.get("name") == "prompt")
    wf["nodes"].append(
        {
            "id": 900,
            "type": "PrimitiveStringMultiline",
            "outputs": [{"name": "STRING", "type": "STRING", "links": [9000]}],
            "inputs": [],
            "widgets_values": ["wired prompt"],
            "mode": 0,
        }
    )
    inst["inputs"][slot]["link"] = 9000
    wf["links"].append([9000, 900, 0, 459, slot, "STRING"])

    api = convert_ui_to_api(wf, object_info)

    assert _api_node(api, "ComfySwitchNode", "459:484")["inputs"]["on_false"] == ["900", 0]
    assert _api_node(api, "TextGenerate", "459:500")["inputs"]["prompt"] == ["900", 0]


def test_unset_host_value_feeds_the_socket_the_interior_source_value(object_info):
    wf = _load("image_qwen_image_2_1_image_edit.json")
    next(n for n in wf["nodes"] if n["id"] == 459)["widgets_values"] = []
    sg = wf["definitions"]["subgraphs"][0]
    interior = next(n for n in sg["nodes"] if n["id"] == 500)
    interior["widgets_values"][0] = "interior prompt"
    # Keep ``widgets_values_named`` in lockstep with the positional edit above --
    # a real save always writes both together (comfy-cli#1106 mirrors this on
    # every widget write); leaving the map at its old value here would make
    # this fixture a hand-edited, internally-disagreeing file instead of the
    # self-consistent save this test means to construct, and the converter now
    # reads the (disagreeing) map by design (plan.md Item A, A-2).
    interior["widgets_values_named"]["prompt"] = "interior prompt"

    api = convert_ui_to_api(wf, object_info)

    assert _api_node(api, "TextGenerate", "459:500")["inputs"]["prompt"] == "interior prompt"
    assert _api_node(api, "ComfySwitchNode", "459:484")["inputs"]["on_false"] == "interior prompt"


def test_unset_host_value_feeds_every_target_the_source_value():
    sg = _prompt_to_widget_and_socket()
    sg["nodes"].append(
        {
            "id": "other",
            "type": "PrimitiveStringMultiline",
            "inputs": [{"name": "value", "type": "STRING", "link": 3, "widget": {"name": "value"}}],
        }
    )
    sg["inputs"][0]["linkIds"].append(3)
    sg["links"].append({"id": 3, "origin_id": -10, "origin_slot": 0, "target_id": "other", "target_slot": 0})
    workflow = {"nodes": [{"id": 9, "type": _SOCKET_SG, "widgets_values": []}], "links": []}
    api = _socket_api("9")
    api["9:other"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "other default"}}

    workflow_to_api._overlay_promoted_host_values(api, workflow, {_SOCKET_SG: sg})

    assert api["9:text"]["inputs"]["value"] == "interior default"
    assert api["9:switch"]["inputs"]["on_false"] == "interior default"
    assert api["9:other"]["inputs"]["value"] == "interior default", (
        "the frontend inlines one seeded value into every target"
    )


def test_unset_host_value_reaches_a_socket_through_a_nested_instance():
    outer_id, outer = _nested_outer()
    workflow = {"nodes": [{"id": 9, "type": outer_id}], "links": []}
    api = _socket_api("9:inner")

    workflow_to_api._overlay_promoted_host_values(
        api, workflow, {outer_id: outer, _SOCKET_SG: _prompt_to_widget_and_socket()}
    )

    assert api["9:inner:switch"]["inputs"]["on_false"] == "interior default"


def test_known_divergence_unemitted_source_leaves_the_socket_empty():
    workflow = {"nodes": [{"id": 9, "type": _SOCKET_SG}], "links": []}
    api = _socket_api("9")
    del api["9:text"]

    workflow_to_api._overlay_promoted_host_values(api, workflow, {_SOCKET_SG: _prompt_to_widget_and_socket()})

    assert "on_false" not in api["9:switch"]["inputs"], "known divergence: the frontend still seeds from a muted source"


def test_unset_outer_value_seeds_from_the_concrete_widget_not_the_inner_host():
    outer_id, outer = _nested_outer(inner_values=["inner host"])
    workflow = {"nodes": [{"id": 9, "type": outer_id}], "links": []}
    api = _socket_api("9:inner")

    workflow_to_api._overlay_promoted_host_values(
        api, workflow, {outer_id: outer, _SOCKET_SG: _prompt_to_widget_and_socket()}
    )

    assert api["9:inner:text"]["inputs"]["value"] == "interior default", (
        "seeded from the deepest concrete widget, not the inner host"
    )
    assert api["9:inner:switch"]["inputs"]["on_false"] == "interior default"


def test_unset_host_value_with_the_source_widget_not_emitted_leaves_the_socket_empty():
    workflow = {"nodes": [{"id": 9, "type": _SOCKET_SG}], "links": []}
    api = _socket_api("9")
    api["9:text"]["inputs"] = {}

    workflow_to_api._overlay_promoted_host_values(api, workflow, {_SOCKET_SG: _prompt_to_widget_and_socket()})

    assert "on_false" not in api["9:switch"]["inputs"]


def test_source_widget_value_without_a_source_is_unset():
    from comfy_cli.cql import promoted

    assert workflow_to_api._source_widget_value({"9:text": {"inputs": {"value": "x"}}}, "9", None) is promoted.UNSET


def test_unset_host_value_skips_non_dict_nodes_on_the_nested_source_walk():
    outer_id, outer = _nested_outer()
    outer["nodes"].insert(0, 5)
    workflow = {"nodes": [{"id": 9, "type": outer_id}], "links": []}
    api = _socket_api("9:inner")

    workflow_to_api._overlay_promoted_host_values(
        api, workflow, {outer_id: outer, _SOCKET_SG: _prompt_to_widget_and_socket()}
    )

    assert api["9:inner:switch"]["inputs"]["on_false"] == "interior default"


def test_unset_host_value_never_fans_out_a_wired_source():
    workflow = {"nodes": [{"id": 9, "type": _SOCKET_SG}], "links": []}
    api = _socket_api("9")
    api["9:text"]["inputs"]["value"] = ["7", 0]

    workflow_to_api._overlay_promoted_host_values(api, workflow, {_SOCKET_SG: _prompt_to_widget_and_socket()})

    assert "on_false" not in api["9:switch"]["inputs"], "a link pair must not be copied into sibling targets"


def test_unset_host_value_source_walk_is_charged_to_the_overlay_budget(monkeypatch):
    workflow = {"nodes": [{"id": 8, "type": _SOCKET_SG}], "links": []}
    definitions = {_SOCKET_SG: _prompt_to_widget_and_socket()}
    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_BUDGET", 8)
    with pytest.raises(workflow_to_api.WorkflowConversionError, match="promoted-value overlay exceeded"):
        workflow_to_api._overlay_promoted_host_values(_socket_api("8"), workflow, definitions)

    monkeypatch.setattr(workflow_to_api, "_MAX_SUBGRAPH_EXPANSION_BUDGET", 9)
    api = _socket_api("8")
    workflow_to_api._overlay_promoted_host_values(api, workflow, definitions)
    assert api["8:switch"]["inputs"]["on_false"] == "interior default", (
        "visit (2 nodes + 1 input + 1) + source walk (2 nodes + 1) + 2 targets = 9 must fit"
    )


def test_known_divergence_unset_host_value_fans_out_the_processed_dynamic_prompt(object_info):
    wf = _load("image_qwen_image_2_1_image_edit.json")
    next(n for n in wf["nodes"] if n["id"] == 459)["widgets_values"] = []
    sg = wf["definitions"]["subgraphs"][0]
    interior = next(n for n in sg["nodes"] if n["id"] == 500)
    interior["widgets_values"][0] = "a {red|red} cat // note"
    # See the lockstep comment above: keep the named map agreeing with the
    # positional edit so this stays a self-consistent save.
    interior["widgets_values_named"]["prompt"] = "a {red|red} cat // note"

    api = convert_ui_to_api(wf, object_info)

    emitted = _api_node(api, "TextGenerate", "459:500")["inputs"]["prompt"]
    assert emitted == "a red cat "
    assert _api_node(api, "ComfySwitchNode", "459:484")["inputs"]["on_false"] == emitted, (
        "known divergence: the frontend sends the raw text; the converter fans out the emitted value"
    )


def test_interior_edit_keeps_a_forked_instance_printable_and_executable(object_info, graph):
    from comfy_cli.workflow_print import render_py

    wf = _load("audio_minimax_music_3.json")
    original = next(n for n in wf["nodes"] if n["id"] == 37)
    sibling = copy.deepcopy(original)
    sibling["id"] = 77
    sibling["outputs"][0]["links"] = []
    wf["nodes"].append(sibling)
    wf["last_node_id"] = 77

    expected = convert_ui_to_api(copy.deepcopy(wf), object_info)
    assert expected["77:9"]["inputs"]["steps"] == expected["37:9"]["inputs"]["steps"] == 30
    expected["37:9"]["inputs"]["steps"] = 23
    edited, _ = workflow_ops.set_widget(wf, graph, "37:9", "steps", 23)
    assert len(edited["definitions"]["subgraphs"]) == 2
    # The private copy must still expand and honor the instance's promoted
    # caption. Keep the sibling, save connection and every other input intact.
    assert convert_ui_to_api(copy.deepcopy(edited), object_info) == expected
    records = {n["id"]: n for n in render_py(edited, graph).nodes}
    assert records["37:9"]["widgets"]["steps"] == 23
    assert records["77:9"]["widgets"]["steps"] == 30


@pytest.mark.parametrize("name", ["sg-short", "sg-" + "g" * 32, "sg-" + "a" * 33])
def test_non_fork_class_is_not_expanded_just_because_a_definition_matches(name):
    assert not workflow_to_api.is_subgraph_instance_type(name, {name: {}})


def test_fork_shaped_class_needs_its_definition():
    name = "sg-" + "a" * 32
    assert not workflow_to_api.is_subgraph_instance_type(name, {})
    assert not workflow_to_api.is_subgraph_uuid(name)
