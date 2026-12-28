"""A BOUNDING_BOX widget set to JSON text of a box or to four numbers stores the object.

ImageCropV2 reads ``crop_region`` with ``crop_region.get("x", 0)``, so any value
that is not an object fails the job with an AttributeError. Agents send the box
as JSON text or as ``[x, y, width, height]``, and the edit paths stored either
as sent. They now store the object with a ``normalized_value`` note, and refuse
every other non-object with an error naming the widget and the object it takes.
"""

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
