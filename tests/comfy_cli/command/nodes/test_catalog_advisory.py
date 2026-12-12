"""Tests for the advisory input-order check in `comfy node validate`.

The check loads the pack's node classes in the workspace's Python, builds the
widget catalog of the classes the running ComfyUI already has, and asks the
running local agent (`POST /agent/catalog-changes`) whether the pack's version
moves their inputs. It never fails validation.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from comfy_cli.command.custom_nodes import catalog_advisory
from comfy_cli.command.custom_nodes.catalog_advisory import (
    SESSION_HEADER,
    CatalogChange,
    ask_agent,
    check_pack,
    describe,
    find_local_agent,
    load_pack_classes,
)
from comfy_cli.command.custom_nodes.command import app

runner = CliRunner()
TOKEN = "s3cret-session"


def _entry(name: str, order: list[str]) -> dict:
    return {
        "input": {"required": {n: ["INT", {"default": 0}] for n in order}},
        "input_order": {"required": list(order)},
        "output": [],
        "name": name,
        "display_name": name,
        "category": "test",
        "output_node": False,
    }


class _Agent:
    """A stand-in local agent: records each request and answers with a canned status and body."""

    def __init__(self, status: int = 200, body: dict | None = None):
        self.status, self.body, self.requests = status, body or {"changes": []}, []
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server API
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                agent.requests.append((self.path, dict(self.headers), json.loads(raw)))
                out = json.dumps(agent.body).encode()
                self.send_response(agent.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):  # noqa: N802 - http.server API
                out = json.dumps({"status": "ok", "doc_host": {"ok": True}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def agent_server():
    servers = []

    def make(status=200, body=None):
        s = _Agent(status, body)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


# --- discovery -------------------------------------------------------------


def test_find_local_agent_reads_port_and_token(tmp_path):
    (tmp_path / "agent.json").write_text(json.dumps({"port": 8086, "token": TOKEN, "pid": 1}))
    assert find_local_agent(tmp_path) == (8086, TOKEN)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "[]",
        '{"port": true, "token": "t"}',
        '{"port": 70000, "token": "t"}',
        '{"port": 8086, "token": ""}',
    ],
)
def test_find_local_agent_none_when_absent_or_unusable(tmp_path, content):
    if content is not None:
        (tmp_path / "agent.json").write_text(content)
    assert find_local_agent(tmp_path) is None


def test_find_local_agent_honours_agent_data_dir(tmp_path, monkeypatch):
    (tmp_path / "agent.json").write_text(json.dumps({"port": 9001, "token": TOKEN}))
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path))
    assert find_local_agent() == (9001, TOKEN)


# --- loading the pack's classes --------------------------------------------

V1_PACK = """\
print("pack banner {not json}")
class Cushion:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"color": ("STRING", {}), "radius": ("INT", {"default": 4})}, "optional": {"image": ("IMAGE",)}}
    RETURN_TYPES = ("IMAGE",)
    CATEGORY = "agent"

NODE_CLASS_MAPPINGS = {"Cushion": Cushion}
NODE_DISPLAY_NAME_MAPPINGS = {"Cushion": "Comfy Cushion"}
"""

V3_PACK = """\
class _Schema:
    node_id = "V3Thing"
    display_name = "V3 Thing"

class V3Thing:
    @classmethod
    def GET_SCHEMA(cls):
        return _Schema()
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"a": ("INT", {})}}

class _Ext:
    async def on_load(self):
        pass
    async def get_node_list(self):
        return [V3Thing]

async def comfy_entrypoint():
    return _Ext()
"""


def _pack(tmp_path: Path, source: str) -> Path:
    pack = tmp_path / "custom_nodes" / "agent-cushions"
    pack.mkdir(parents=True)
    (pack / "__init__.py").write_text(source)
    return pack


def test_load_pack_classes_v1_mirrors_object_info(tmp_path):
    notes: list[str] = []
    classes = load_pack_classes(_pack(tmp_path, V1_PACK), str(tmp_path), sys.executable, notes)
    assert notes == []
    info = classes["Cushion"]
    assert info["input_order"] == {"required": ["color", "radius"], "optional": ["image"]}
    assert info["display_name"] == "Comfy Cushion"
    assert info["output"] == ["IMAGE"]


def test_load_pack_classes_v3_entrypoint(tmp_path):
    notes: list[str] = []
    classes = load_pack_classes(_pack(tmp_path, V3_PACK), str(tmp_path), sys.executable, notes)
    assert notes == []
    assert classes["V3Thing"]["display_name"] == "V3 Thing"
    assert classes["V3Thing"]["input_order"] == {"required": ["a"]}


def test_load_pack_classes_import_failure_is_a_note(tmp_path):
    notes: list[str] = []
    assert load_pack_classes(_pack(tmp_path, "import not_a_module_xyz\n"), str(tmp_path), sys.executable, notes) == {}
    assert any("importing the pack failed" in n and "not_a_module_xyz" in n for n in notes)


def test_load_pack_classes_one_bad_class_keeps_the_rest(tmp_path):
    src = (
        V1_PACK
        + """
class Broken:
    @classmethod
    def INPUT_TYPES(cls):
        raise RuntimeError("boom")
NODE_CLASS_MAPPINGS["Broken"] = Broken
"""
    )
    notes: list[str] = []
    classes = load_pack_classes(_pack(tmp_path, src), str(tmp_path), sys.executable, notes)
    assert set(classes) == {"Cushion"}
    assert notes == ["Broken: RuntimeError: boom"]


def test_load_pack_classes_without_init_is_a_note(tmp_path):
    notes: list[str] = []
    assert load_pack_classes(tmp_path, str(tmp_path), sys.executable, notes) == {}
    assert "no __init__.py" in notes[0]


def test_load_pack_classes_timeout_is_a_note(tmp_path):
    notes: list[str] = []
    pack = _pack(tmp_path, "import time\ntime.sleep(30)\n")
    assert load_pack_classes(pack, str(tmp_path), sys.executable, notes, timeout=1) == {}
    assert "took over 1s" in notes[0]


# --- asking the agent ------------------------------------------------------


def test_ask_agent_sends_both_catalogs_with_the_session_header(agent_server):
    s = agent_server(body={"changes": [{"class_type": "A", "compatibility": "breaking"}]})
    notes: list[str] = []
    out = ask_agent((s.port, TOKEN), {"types": {"A": {}}}, {"types": {"A": {}}}, notes)
    assert out == [{"class_type": "A", "compatibility": "breaking"}]
    path, headers, body = s.requests[0]
    assert path == "/agent/catalog-changes"
    assert headers[SESSION_HEADER] == TOKEN
    assert set(body) == {"before_catalog", "current_catalog"}
    assert notes == []


@pytest.mark.parametrize(
    ("status", "text"),
    [(503, "document host is not running"), (401, "refused the session token"), (404, "too old"), (502, "HTTP 502")],
)
def test_ask_agent_http_errors_are_notes(agent_server, status, text):
    s = agent_server(status=status, body={"error": "x"})
    notes: list[str] = []
    assert ask_agent((s.port, TOKEN), {}, {}, notes) is None
    assert text in notes[0]


def test_ask_agent_unreachable_is_a_note(agent_server):
    s = agent_server()
    port = s.port
    s.close()
    notes: list[str] = []
    assert ask_agent((port, TOKEN), {}, {}, notes) is None
    assert f"no local agent answered on port {port}" in notes[0]


def test_ask_agent_ignores_proxy_env(agent_server, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    s = agent_server()
    assert ask_agent((s.port, TOKEN), {}, {}, []) == []


# --- end to end ------------------------------------------------------------


def test_check_pack_sends_only_overlapping_classes(tmp_path, agent_server):
    s = agent_server(body={"changes": [{"class_type": "Cushion", "compatibility": "breaking"}]})
    installed = {"Cushion": _entry("Cushion", ["radius", "color"]), "KSampler": _entry("KSampler", ["seed"])}
    notes: list[str] = []
    with patch("comfy_cli.cql.engine._load_from_target", return_value=installed):
        out = check_pack(
            _pack(tmp_path, V1_PACK), (s.port, TOKEN), str(tmp_path), sys.executable, "127.0.0.1", 8188, notes
        )
    assert notes == []
    assert out == [CatalogChange("Cushion", "breaking", ["radius", "color"], ["color", "radius"])]
    _, _, body = s.requests[0]
    assert set(body["before_catalog"]["types"]) == {"Cushion"}
    assert body["before_catalog"]["types"]["Cushion"]["widget_order"] == ["radius", "color"]
    assert body["current_catalog"]["types"]["Cushion"]["widget_order"] == ["color", "radius"]


def test_check_pack_new_classes_only_asks_nothing(tmp_path, agent_server):
    s = agent_server()
    with patch("comfy_cli.cql.engine._load_from_target", return_value={"KSampler": _entry("KSampler", ["seed"])}):
        out = check_pack(_pack(tmp_path, V1_PACK), (s.port, TOKEN), str(tmp_path), sys.executable, "h", 1, [])
    assert out == []
    assert s.requests == []


def test_check_pack_comfyui_down_is_a_note(tmp_path):
    from comfy_cli.cql.engine import LoadError

    notes: list[str] = []
    with (
        patch.object(catalog_advisory, "agent_is_live", return_value=True),
        patch("comfy_cli.cql.engine._load_from_target", side_effect=LoadError("connection refused")),
    ):
        assert check_pack(_pack(tmp_path, V1_PACK), (1, TOKEN), str(tmp_path), sys.executable, "h", 1, notes) == []
    assert "running ComfyUI" in notes[0]


def test_check_pack_stale_agent_json_never_imports_the_pack(tmp_path, agent_server):
    s = agent_server()
    port = s.port
    s.close()
    marker = tmp_path / "imported"
    pack = _pack(tmp_path, f"open({str(marker)!r}, 'w').close()\n" + V1_PACK)
    notes: list[str] = []
    assert check_pack(pack, (port, TOKEN), str(tmp_path), sys.executable, "h", 1, notes) == []
    assert not marker.exists()
    assert "may be stale" in notes[0]


def test_check_pack_reports_classes_left_out_of_the_catalog(tmp_path, agent_server):
    s = agent_server()
    installed = {"Cushion": _entry("Cushion", ["radius", "color"])}
    left_out = {
        "types": {},
        "warnings": [{"code": "dynamic_group_unsupported", "message": "Cushion left out: unsupported"}],
    }
    notes: list[str] = []
    with (
        patch("comfy_cli.cql.engine._load_from_target", return_value=installed),
        patch.object(catalog_advisory, "_catalog", return_value=left_out),
    ):
        assert check_pack(_pack(tmp_path, V1_PACK), (s.port, TOKEN), str(tmp_path), sys.executable, "h", 1, notes) == []
    assert "installed version not compared: Cushion left out: unsupported" in notes
    assert "pack version not compared: Cushion left out: unsupported" in notes


def test_check_pack_without_workspace_is_a_note(tmp_path):
    notes: list[str] = []
    assert check_pack(tmp_path, (1, TOKEN), None, sys.executable, "h", 1, notes) == []
    assert "no ComfyUI workspace" in notes[0]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (["a", "b"], ["b", "a"], "reordered b, a"),
        (["a", "b"], ["a"], "removed b"),
        (["a", "b"], ["a", "c"], "removed b; added c"),
        (["a"], ["a", "b"], "added b"),
    ],
)
def test_describe(before, after, expected):
    assert describe(CatalogChange("X", "breaking", before, after)) == expected


# --- the CLI ---------------------------------------------------------------


def _run_validate(tmp_path, monkeypatch, *args):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "__init__.py").write_text("")
    monkeypatch.chdir(pack)
    with (
        patch("comfy_cli.command.custom_nodes.command.validate_node_for_publishing"),
        patch("comfy_cli.command.custom_nodes.command._report_agent_pack_hygiene"),
    ):
        return runner.invoke(app, ["validate", *args])


def test_validate_skips_the_check_for_a_non_agent_pack(tmp_path, monkeypatch):
    with patch.object(catalog_advisory, "find_local_agent") as find:
        result = _run_validate(tmp_path, monkeypatch)
    assert result.exit_code == 0
    find.assert_not_called()


def test_validate_without_agent_notes_and_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "no-agent"))
    result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    assert "no local agent is running" in result.output


def test_validate_reports_breaking_changes_without_failing(tmp_path, monkeypatch):
    change = CatalogChange("Cushion", "breaking", ["radius", "color"], ["color", "radius"])
    with (
        patch.object(catalog_advisory, "find_local_agent", return_value=(1, TOKEN)),
        patch.object(catalog_advisory, "check_pack", return_value=[change]),
    ):
        result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    assert "1 installed node class(es) change their inputs" in result.output
    assert "Cushion (breaking): reordered color, radius" in result.output


def test_validate_survives_an_unexpected_error(tmp_path, monkeypatch):
    with (
        patch.object(catalog_advisory, "find_local_agent", return_value=(1, TOKEN)),
        patch.object(catalog_advisory, "check_pack", side_effect=RuntimeError("kaboom")),
    ):
        result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    assert "could not run: kaboom" in result.output


# --- node:validate_advisory telemetry --------------------------------------


def _capture_events(monkeypatch):
    from comfy_cli import tracking

    seen = []

    def record(name, props=None, **kw):
        if name == "node:validate_advisory":
            seen.append((name, props))

    monkeypatch.setattr(tracking, "track_event", record)
    return seen


def test_validate_advisory_event_reports_breaking_counts(tmp_path, monkeypatch):
    seen = _capture_events(monkeypatch)
    changes = [
        CatalogChange("Cushion", "breaking", ["radius", "color"], ["color", "radius"]),
        CatalogChange("Pillow", "compatible", ["a"], ["a", "b"]),
    ]
    with (
        patch.object(catalog_advisory, "find_local_agent", return_value=(1, TOKEN)),
        patch.object(catalog_advisory, "check_pack", return_value=changes),
    ):
        result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    [(name, props)] = seen
    assert name == "node:validate_advisory"
    assert props["forced"] is True
    assert props["catalog"] == "changes"
    assert props["catalog_changes"] == 2
    assert props["catalog_breaking"] == 1
    assert props["catalog_compatible"] == 1
    assert props["catalog_migrates"] == 0
    assert props["catalog_other"] == 0
    # Never the class names or paths.
    assert "Cushion" not in repr(props) and str(tmp_path) not in repr(props)


def test_validate_advisory_event_no_agent(tmp_path, monkeypatch):
    seen = _capture_events(monkeypatch)
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "no-agent"))
    result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    [(_, props)] = seen
    assert props["catalog"] == "no_agent"


def test_validate_advisory_event_error_sends_class_name_only(tmp_path, monkeypatch):
    seen = _capture_events(monkeypatch)
    with (
        patch.object(catalog_advisory, "find_local_agent", return_value=(1, TOKEN)),
        patch.object(catalog_advisory, "check_pack", side_effect=RuntimeError("secret /home/x")),
    ):
        result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    [(_, props)] = seen
    assert props["catalog"] == "error"
    assert props["catalog_error_type"] == "RuntimeError"
    assert "secret" not in repr(props)


def test_validate_advisory_event_not_sent_for_a_registry_pack(tmp_path, monkeypatch):
    seen = _capture_events(monkeypatch)
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "__init__.py").write_text("")
    monkeypatch.chdir(pack)
    with patch("comfy_cli.command.custom_nodes.command.validate_node_for_publishing"):
        result = runner.invoke(app, ["validate"])
    assert result.exit_code == 0
    assert seen == []


def test_validate_advisory_telemetry_failure_never_fails_validate(tmp_path, monkeypatch):
    from comfy_cli import tracking

    sent = []

    def boom(name, *a, **k):
        if name == "node:validate_advisory":
            sent.append(name)
            raise RuntimeError("telemetry down")

    monkeypatch.setattr(tracking, "track_event", boom)
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "no-agent"))
    result = _run_validate(tmp_path, monkeypatch, "--agent-pack")
    assert result.exit_code == 0
    assert sent == ["node:validate_advisory"]


def test_validate_advisory_event_counts_unknown_verdicts(tmp_path, monkeypatch):
    seen = _capture_events(monkeypatch)
    change = CatalogChange("Cushion", "reshuffled", ["a"], ["b"])
    with (
        patch.object(catalog_advisory, "find_local_agent", return_value=(1, TOKEN)),
        patch.object(catalog_advisory, "check_pack", return_value=[change]),
    ):
        _run_validate(tmp_path, monkeypatch, "--agent-pack")
    [(_, props)] = seen
    assert props["catalog_other"] == 1


def test_validate_advisory_failing_gate_sends_no_event(tmp_path, monkeypatch):
    from comfy_cli.command.custom_nodes import agent_pack_hygiene

    seen = _capture_events(monkeypatch)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.chdir(pack)
    with (
        patch("comfy_cli.command.custom_nodes.command.validate_node_for_publishing"),
        patch.object(agent_pack_hygiene, "is_agent_pack", side_effect=OSError("unreadable")),
    ):
        result = runner.invoke(app, ["validate"])
    assert result.exit_code == 0
    assert seen == []
