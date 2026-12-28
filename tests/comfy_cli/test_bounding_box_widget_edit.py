"""ImageCropV2 reads ``crop_region`` with ``dict.get``, so every edit path must store an object."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from comfy_cli import workflow_ops as W
from comfy_cli.caller import Caller
from comfy_cli.command import workflow as workflow_cmd
from comfy_cli.command import workflow_edit
from comfy_cli.cql.engine import Graph
from comfy_cli.output.renderer import OutputMode, Renderer, set_renderer

# ImageCropV2 as Cloud's object_info declares it.
_OBJECT_INFO = {
    "ImageCropV2": {
        "input": {
            "required": {
                "image": ["IMAGE", {}],
                "crop_region": [
                    "BOUNDING_BOX",
                    {
                        "default": {"x": 0, "y": 0, "width": 512, "height": 512},
                        "socketless": True,
                        "component": "ImageCrop",
                    },
                ],
            }
        },
        "input_order": {"required": ["image", "crop_region"]},
        "output": ["IMAGE"],
        "output_name": ["IMAGE"],
        "category": "image/transform",
        "display_name": "Crop Image",
        "python_module": "comfy_extras.nodes_images",
    },
}

_SAVED = {"x": 0, "y": 0, "width": 512, "height": 512}
_BOX = {"x": 10, "y": 20, "width": 300, "height": 400}
_BOX_TEXT = '{"x": 10, "y": 20, "width": 300, "height": 400}'

# (value set, what the widget stores). An object is stored as given, with no note.
_CONVERTED = [
    pytest.param(_BOX_TEXT, _BOX, id="json-text-of-a-box"),
    pytest.param([10, 20, 300, 400], _BOX, id="four-numbers-as-x-y-width-height"),
    pytest.param(
        [10**309, 20, 300, 400],
        {"x": 10**309, "y": 20, "width": 300, "height": 400},
        id="four-numbers-one-past-float-range",
    ),
]
_REFUSED = [
    pytest.param([_BOX, {"x": 1, "y": 2, "width": 3, "height": 4}], id="list-of-box-objects"),
    pytest.param(7, id="number"),
    pytest.param("left half", id="text-that-is-not-a-box"),
    pytest.param('{"x": 10, "y": 20}', id="json-text-missing-width-and-height"),
    pytest.param("[" * 1100 + "0" + "]" * 1100, id="json-text-nested-past-the-parser-limit"),
    pytest.param(
        '{"x": 0, "y": 0, "width": 1, "height": 1, "extra": 1e999}', id="json-text-with-a-non-finite-extra-key"
    ),
]


@pytest.fixture
def graph() -> Graph:
    return Graph.from_object_info(_OBJECT_INFO)


def _workflow() -> dict:
    return {
        "nodes": [
            {
                "id": 5,
                "type": "ImageCropV2",
                "inputs": [
                    {"name": "image", "type": "IMAGE", "link": None},
                    {"name": "crop_region", "type": "BOUNDING_BOX", "widget": {"name": "crop_region"}, "link": None},
                ],
                "widgets_values": [copy.deepcopy(_SAVED)],
            }
        ],
        "links": [],
    }


def _stored(workflow: dict):
    return workflow["nodes"][0]["widgets_values"][0]


def _notes(warnings: list[dict]) -> list[dict]:
    return [w for w in warnings if w.get("code") == "normalized_value"]


def _assert_names_widget_and_shape(message: str) -> None:
    assert message.startswith("crop_region: ")
    assert "{x, y, width, height}" in message


class TestSetWidgetCommand:
    """``comfy workflow set-widget``, the edit an agent's script runs."""

    @pytest.fixture(autouse=True)
    def _catalog(self, monkeypatch, graph):
        monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: graph)

    def _run(self, tmp_path: Path, capsys, value) -> tuple[dict, Path]:
        path = tmp_path / "wf.json"
        path.write_text(json.dumps(_workflow()), encoding="utf-8")
        renderer = Renderer.resolve(
            is_stdout_tty=False, env={}, caller=Caller(kind="user", agentic=False, source_env=None), json_flag=True
        )
        renderer.mode = OutputMode.JSON
        set_renderer(renderer)
        args = ["set-widget", str(path), "5.crop_region", "--", json.dumps(value)]
        result = CliRunner().invoke(workflow_cmd.app, args, standalone_mode=False)
        out = capsys.readouterr().out or result.stdout or ""
        lines = [ln for ln in out.splitlines() if ln.strip()]
        return json.loads(lines[-1]), path

    def test_a_box_object_is_stored_as_given(self, tmp_path, capsys):
        env, path = self._run(tmp_path, capsys, _BOX)
        assert env["ok"] is True, env
        assert _stored(json.loads(path.read_text())) == _BOX
        assert _notes(env["data"]["op"].get("warnings", [])) == []

    @pytest.mark.parametrize(("value", "expected"), _CONVERTED)
    def test_a_convertible_value_is_stored_as_the_object(self, tmp_path, capsys, value, expected):
        env, path = self._run(tmp_path, capsys, value)
        assert env["ok"] is True, env
        assert _stored(json.loads(path.read_text())) == expected
        assert env["data"]["op"]["value"] == expected
        (note,) = _notes(env["data"]["op"]["warnings"])
        assert note["field"] == "crop_region"
        assert note["from"] == value
        assert note["to"] == expected

    @pytest.mark.parametrize("value", _REFUSED)
    def test_any_other_value_is_refused_and_nothing_is_stored(self, tmp_path, capsys, value):
        env, path = self._run(tmp_path, capsys, value)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "workflow_edit_invalid"
        _assert_names_widget_and_shape(env["error"]["message"])
        assert _stored(json.loads(path.read_text())) == _SAVED


class TestApplyBatch:
    """A ``set_widget`` spec in a batch, the agent's ``apply_ops`` path."""

    @pytest.mark.parametrize(("value", "expected"), _CONVERTED)
    def test_a_convertible_value_is_stored_as_the_object(self, graph, value, expected):
        specs = [{"op": "set_widget", "node": 5, "widget": "crop_region", "value": value}]
        wf, ops, _aliases = W.apply_specs(_workflow(), graph, specs)
        assert _stored(wf) == expected
        assert ops[0]["value"] == expected
        assert len(_notes(ops[0]["warnings"])) == 1

    @pytest.mark.parametrize("value", _REFUSED)
    def test_any_other_value_is_refused(self, graph, value):
        wf = _workflow()
        specs = [{"op": "set_widget", "node": 5, "widget": "crop_region", "value": value}]
        with pytest.raises(ValueError) as exc:
            W.apply_specs(wf, graph, specs)
        assert "crop_region: " in str(exc.value)
        assert "{x, y, width, height}" in str(exc.value)
        assert _stored(wf) == _SAVED


@pytest.mark.parametrize(("value", "expected"), _CONVERTED)
def test_a_replayed_op_carrying_the_text_or_list_writes_the_object(graph, value, expected):
    _, op = W.set_widget(_workflow(), graph, 5, "crop_region", copy.deepcopy(expected))
    replayed = W.apply_op(_workflow(), dict(op, value=value), graph)
    assert _stored(replayed) == expected


@pytest.mark.parametrize("value", _REFUSED)
def test_a_replayed_op_carrying_a_refused_value_is_rejected(graph, value):
    _, op = W.set_widget(_workflow(), graph, 5, "crop_region", copy.deepcopy(_BOX))
    wf = _workflow()
    before = copy.deepcopy(wf)
    with pytest.raises(ValueError) as exc:
        W.apply_op(wf, dict(op, value=value), graph)
    _assert_names_widget_and_shape(str(exc.value))
    assert wf == before


_SG_ID = "5d1b0c4e-0000-4000-8000-00000000c120"


def _promoted_workflow() -> dict:
    """Host 9 is an instance of a subgraph whose ImageCropV2 promotes ``crop_region``."""
    definition = {
        "id": _SG_ID,
        "name": "Crop",
        "inputs": [{"id": "in0", "name": "crop_region", "type": "BOUNDING_BOX", "linkIds": [100]}],
        "outputs": [],
        "nodes": [
            {
                "id": 1,
                "type": "ImageCropV2",
                "inputs": [
                    {"name": "image", "type": "IMAGE", "link": None},
                    {"name": "crop_region", "type": "BOUNDING_BOX", "widget": {"name": "crop_region"}, "link": 100},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": []}],
                "widgets_values": [copy.deepcopy(_SAVED)],
            }
        ],
        "links": [
            {"id": 100, "origin_id": -10, "origin_slot": 0, "target_id": 1, "target_slot": 1, "type": "BOUNDING_BOX"}
        ],
    }
    host = {
        "id": 9,
        "type": _SG_ID,
        "inputs": [{"name": "crop_region", "type": "BOUNDING_BOX", "widget": {"name": "crop_region"}, "link": None}],
        "outputs": [],
        "widgets_values": [copy.deepcopy(_SAVED)],
    }
    return {
        "last_node_id": 9,
        "last_link_id": 0,
        "nodes": [host],
        "links": [],
        "definitions": {"subgraphs": [definition]},
        "version": 0.4,
    }


def _host_value(workflow: dict):
    return workflow["nodes"][0]["widgets_values"][0]


class TestPromotedHostReplay:
    """A replayed edit to the promoted ``crop_region`` of a subgraph instance."""

    @pytest.mark.parametrize(("value", "expected"), _CONVERTED)
    def test_a_convertible_value_writes_the_object(self, graph, value, expected):
        _, op = W.set_widget(_promoted_workflow(), graph, 9, "crop_region", copy.deepcopy(expected))
        assert op.get("promoted"), op
        replayed = W.apply_op(_promoted_workflow(), dict(op, value=value), graph)
        assert _host_value(replayed) == expected

    @pytest.mark.parametrize("value", _REFUSED)
    def test_any_other_value_is_rejected(self, graph, value):
        _, op = W.set_widget(_promoted_workflow(), graph, 9, "crop_region", copy.deepcopy(_BOX))
        wf = _promoted_workflow()
        before = copy.deepcopy(wf)
        with pytest.raises(ValueError) as exc:
            W.apply_op(wf, dict(op, value=value), graph)
        _assert_names_widget_and_shape(str(exc.value))
        assert wf == before


def _prompt(crop_region) -> dict:
    return {
        "4": {"class_type": "LoadImage", "inputs": {"image": "house.png"}},
        "5": {"class_type": "ImageCropV2", "inputs": {"image": ["4", 0], "crop_region": crop_region}},
    }


class TestValidateWorkflow:
    """``validate`` on a saved prompt, which shares the shape check."""

    @pytest.fixture
    def validating_graph(self) -> Graph:
        info = dict(_OBJECT_INFO)
        info["LoadImage"] = {
            "input": {"required": {"image": [["house.png"], {"image_upload": True}]}},
            "input_order": {"required": ["image"]},
            "output": ["IMAGE", "MASK"],
            "output_name": ["IMAGE", "MASK"],
        }
        return Graph.from_object_info(info)

    @staticmethod
    def _crop_errors(graph: Graph, crop_region) -> list[dict]:
        report = graph.validate_workflow(_prompt(crop_region))
        return [e for e in report["errors"] if e.get("field") == "crop_region"]

    @pytest.mark.parametrize("saved", [_BOX, _BOX_TEXT, {"__value__": [10, 20, 300, 400]}])
    def test_an_object_or_a_convertible_value_passes(self, validating_graph, saved):
        assert self._crop_errors(validating_graph, saved) == []

    @pytest.mark.parametrize("saved", [7, "left half"])
    def test_a_number_or_non_box_text_is_a_shape_mismatch(self, validating_graph, saved):
        (error,) = self._crop_errors(validating_graph, saved)
        assert error["code"] == "shape_mismatch"
        _assert_names_widget_and_shape(error["message"])
