"""A required dynamic-combo sub-widget the save predates is still emitted."""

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


def _convert(values, **node):
    inputs = [{"name": n, "link": None, "widget": {"name": n}} for n in ("texture", "texture.pbr")]
    workflow = {
        "nodes": [{"id": 1, "type": "Textured", "widgets_values": values, "inputs": inputs, **node}],
        "links": [],
    }
    return convert_ui_to_api(workflow, OBJECT_INFO)["1"]["inputs"]


def test_required_subs_missing_from_the_save_take_their_defaults():
    assert _convert(["on", True]) == {
        "texture": "on",
        "texture.pbr": True,
        "texture.resolution": "2k",
        "texture.detail": "fine",
        "texture.detail.level": 3,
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
