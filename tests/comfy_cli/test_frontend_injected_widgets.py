"""Widgets the frontend adds after the object_info ones and serializes into the API prompt."""

import pytest

from comfy_cli.workflow_to_api import convert_ui_to_api

OBJECT_INFO = {
    "SaveGLB": {"input": {"required": {"mesh": ["MESH"], "filename_prefix": ["STRING", {}]}}},
    "SaveAudioMP3": {"input": {"required": {"audio": ["AUDIO"], "filename_prefix": ["STRING", {}]}}},
    "LoadAudio": {"input": {"required": {"audio": [["a b&c.mp3"], {"audio_upload": True}]}}},
}


def _convert(node_type, markers, values):
    node = {
        "id": 1,
        "type": node_type,
        "inputs": [{"name": n, "widget": {"name": n}, "link": None} for n in markers],
        "widgets_values": values,
    }
    return convert_ui_to_api({"nodes": [node], "links": []}, OBJECT_INFO)["1"]["inputs"]


def test_preview_image_takes_the_slot_after_the_declared_widgets():
    inputs = _convert("SaveGLB", ["filename_prefix", "image"], ["mesh/out", ""])
    assert inputs == {"filename_prefix": "mesh/out", "image": ""}


def test_audio_ui_is_empty_even_past_the_end_of_the_array():
    inputs = _convert("SaveAudioMP3", ["filename_prefix", "audioUI"], ["audio/out"])
    assert inputs == {"filename_prefix": "audio/out", "audioUI": ""}


def test_load_audio_builds_the_view_url_from_the_filename():
    inputs = _convert("LoadAudio", ["audio", "audioUI", "upload"], ["a b&c.mp3", None, None])
    assert inputs == {"audio": "a b&c.mp3", "audioUI": "/api/view?filename=a%20b%26c.mp3&type=input&subfolder=&"}


@pytest.mark.parametrize(
    ("node_type", "markers", "values"),
    [
        ("SaveGLB", ["filename_prefix"], ["mesh/out", ""]),
        ("SaveGLB", ["filename_prefix", "image"], ["mesh/out"]),
        ("SaveGLB", ["filename_prefix", "image"], ["mesh/out", "", "extra"]),
        ("SaveAudioMP3", ["filename_prefix"], ["audio/out"]),
    ],
)
def test_nothing_is_added_without_the_marker_or_the_expected_layout(node_type, markers, values):
    assert list(_convert(node_type, markers, values)) == ["filename_prefix"]


def test_a_marker_with_a_non_string_name_does_not_drop_the_node():
    inputs = _convert("SaveGLB", ["filename_prefix", ["bad"]], ["mesh/out"])
    assert inputs == {"filename_prefix": "mesh/out"}


def test_load_audio_url_splits_the_subfolder_and_uses_the_catalog_spelling():
    inputs = _convert("LoadAudio", ["audio", "audioUI"], ["A B&C.mp3", None])
    assert inputs["audioUI"] == "/api/view?filename=a%20b%26c.mp3&type=input&subfolder=&"
    inputs = _convert("LoadAudio", ["audio", "audioUI"], ["x/y/z.mp3", None])
    assert inputs["audioUI"] == "/api/view?filename=z.mp3&type=input&subfolder=x/y&"


def test_a_declared_widget_value_is_not_overwritten():
    info = {"SaveAudioMP3": {"input": {"required": {"audioUI": ["STRING", {}]}}}}
    node = {
        "id": 1,
        "type": "SaveAudioMP3",
        "inputs": [{"name": "audioUI", "widget": {"name": "audioUI"}, "link": None}],
        "widgets_values": ["kept"],
    }
    assert convert_ui_to_api({"nodes": [node], "links": []}, info)["1"]["inputs"] == {"audioUI": "kept"}


@pytest.mark.parametrize("interior_audio", ["old.wav", ""])
def test_audio_ui_follows_the_promoted_host_value(interior_audio):
    sg_id = "0ad975d5-0000-4000-8000-0000000000aa"
    marker = {"name": "audio", "type": "COMBO", "widget": {"name": "audio"}}
    interior = {
        "id": 1,
        "type": "LoadAudio",
        "inputs": [dict(marker, link=100), {"name": "audioUI", "widget": {"name": "audioUI"}, "link": None}],
        "widgets_values": [interior_audio, None],
    }
    sg = {
        "id": sg_id,
        "name": "wrap",
        "inputs": [{"id": "in0", "name": "audio", "type": "COMBO", "linkIds": [100]}],
        "outputs": [],
        "nodes": [interior],
        "links": [{"id": 100, "origin_id": -10, "origin_slot": 0, "target_id": 1, "target_slot": 0, "type": "COMBO"}],
    }
    host = {
        "id": 2,
        "type": sg_id,
        "inputs": [dict(marker, link=None)],
        "widgets_values": ["new.wav"],
    }
    info = {"LoadAudio": {"input": {"required": {"audio": [["old.wav", "new.wav"], {"audio_upload": True}]}}}}
    api = convert_ui_to_api({"nodes": [host], "links": [], "definitions": {"subgraphs": [sg]}}, info)
    inputs = api["2:1"]["inputs"]
    assert inputs["audio"] == "new.wav"
    assert inputs["audioUI"] == "/api/view?filename=new.wav&type=input&subfolder=&"
