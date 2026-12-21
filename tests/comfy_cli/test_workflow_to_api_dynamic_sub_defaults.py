"""A required dynamic-combo sub-widget the save predates is still emitted."""

from copy import deepcopy

import pytest

from comfy_cli.workflow_to_api import convert_ui_to_api

OBJECT_INFO = {
    "Textured": {
        "input": {
            "required": {
                "texture": [
                    "COMFY_DYNAMICCOMBO_V3",
                    {
                        "options": [
                            {
                                "key": "on",
                                "inputs": {
                                    "required": {
                                        "pbr": ["BOOLEAN", {"default": False}],
                                        "resolution": ["COMBO", {"options": ["2k", "4k"]}],
                                        "detail": [
                                            "COMFY_DYNAMICCOMBO_V3",
                                            {
                                                "options": [
                                                    {
                                                        "key": "fine",
                                                        "inputs": {"required": {"level": ["INT", {"default": 3}]}},
                                                    }
                                                ]
                                            },
                                        ],
                                        "image": ["IMAGE", {}],
                                    },
                                    "optional": {"note": ["STRING", {"default": "x"}]},
                                },
                            },
                            {"key": "off", "inputs": {"required": {}}},
                        ]
                    },
                ]
            }
        },
        "output": [],
        "output_node": True,
    }
}


def _convert(values, *, object_info=OBJECT_INFO, **node):
    inputs = [{"name": n, "link": None, "widget": {"name": n}} for n in ("texture", "texture.pbr")]
    workflow = {
        "nodes": [{"id": 1, "type": "Textured", "widgets_values": values, "inputs": inputs, **node}],
        "links": [],
    }
    return convert_ui_to_api(workflow, object_info)["1"]["inputs"]


def test_required_subs_missing_from_the_save_take_their_defaults():
    assert _convert(["on", True]) == {
        "texture": "on",
        "texture.pbr": True,
        "texture.resolution": "2k",
        "texture.detail": "fine",
        "texture.detail.level": 3,
    }


def test_required_sub_default_with_new_top_level_catalog_tail():
    # Older Meshy saves also predate a trailing top-level widget in the catalog.
    object_info = deepcopy(OBJECT_INFO)
    object_info["Textured"]["input"]["required"]["ultra_mode"] = ["BOOLEAN", {"default": False}]

    assert _convert(["on", True], object_info=object_info) == {
        "texture": "on",
        "texture.pbr": True,
        "texture.resolution": "2k",
        "texture.detail": "fine",
        "texture.detail.level": 3,
        "ultra_mode": False,
    }


@pytest.mark.parametrize(
    ("named", "expected"),
    [
        ({"texture": "on", "texture.pbr": True, "texture.resolution": "4k"}, "4k"),
        # The map does not back ``texture.pbr``, so it is not trusted.
        ({"texture": "on", "texture.resolution": "4k"}, "2k"),
    ],
)
def test_a_named_entry_is_used_only_from_a_map_that_backs_the_save(named, expected):
    assert _convert(["on", True], widgets_values_named=named)["texture.resolution"] == expected


def test_an_option_without_subs_gains_none():
    assert _convert(["off"]) == {"texture": "off"}


def test_explicit_selector_only_layout_fills_required_children():
    assert _convert(["on"], inputs=[], widgets_values_form={"order": ["texture"]}) == {
        "texture": "on",
        "texture.pbr": False,
        "texture.resolution": "2k",
        "texture.detail": "fine",
        "texture.detail.level": 3,
    }


def test_a_link_does_not_make_an_incomplete_named_map_eligible():
    inputs = [
        {"name": "texture", "link": None, "widget": {"name": "texture"}},
        {"name": "texture.pbr", "link": 1, "widget": {"name": "texture.pbr"}},
    ]
    workflow = {
        "nodes": [
            {
                "id": 1,
                "type": "Textured",
                "inputs": inputs,
                "widgets_values": ["on", True],
                "widgets_values_named": {"texture": "on", "texture.resolution": "4k"},
            },
            {"id": 2, "type": "BooleanSource", "outputs": [{"links": [1], "type": "BOOLEAN"}]},
        ],
        "links": [[1, 2, 0, 1, 1, "BOOLEAN"]],
    }
    object_info = {**OBJECT_INFO, "BooleanSource": {"input": {}, "output": ["BOOLEAN"]}}
    converted = convert_ui_to_api(workflow, object_info)["1"]["inputs"]
    assert converted["texture.pbr"] == ["2", 0]
    assert converted["texture.resolution"] == "2k"


@pytest.mark.parametrize("mark_tail", [True, False])
def test_only_a_retained_named_tail_confirms_the_layout(mark_tail):
    names = ["texture", "texture.pbr", "texture.resolution"]
    if mark_tail:
        names.append("tail")
    object_info = deepcopy(OBJECT_INFO)
    object_info["Textured"]["input"]["optional"] = {"tail": ["STRING", {}]}
    result = _convert(
        ["on", True],
        object_info=object_info,
        inputs=[{"name": name, "link": None, "widget": {"name": name}} for name in names],
        widgets_values_named={"texture": "on", "texture.pbr": True, "texture.resolution": "4k", "tail": "saved"},
    )
    assert result["texture.resolution"] == "4k"
    if mark_tail:
        assert result["tail"] == "saved"
        assert result["texture.detail"] == "fine"
        assert result["texture.detail.level"] == 3
    else:
        assert "tail" not in result
        assert "texture.detail" not in result


@pytest.mark.parametrize("named_selector,named_resolution", [("off", "4k"), ("on", "8k")])
def test_named_fallback_must_match_the_selected_option(named_selector, named_resolution):
    result = _convert(
        ["on", True],
        widgets_values_named={"texture": named_selector, "texture.pbr": True, "texture.resolution": named_resolution},
    )
    assert result["texture.resolution"] == "2k"


@pytest.mark.parametrize("default", [None, "unknown"])
def test_nested_combo_ignores_keyless_options_and_invalid_defaults(default):
    object_info = deepcopy(OBJECT_INFO)
    detail = object_info["Textured"]["input"]["required"]["texture"][1]["options"][0]["inputs"]["required"]["detail"]
    detail[1]["options"].insert(0, {})
    detail[1]["default"] = default
    result = _convert(["on", True], object_info=object_info)
    assert result["texture.detail"] == "fine"
    assert result["texture.detail.level"] == 3


def test_non_list_options_do_not_drop_a_named_dict_node():
    object_info = deepcopy(OBJECT_INFO)
    detail = object_info["Textured"]["input"]["required"]["texture"][1]["options"][0]["inputs"]["required"]["detail"]
    detail[1]["options"] = 5
    assert _convert({"texture": "on"}, object_info=object_info) == {
        "texture": "on",
        "texture.pbr": False,
        "texture.resolution": "2k",
    }
