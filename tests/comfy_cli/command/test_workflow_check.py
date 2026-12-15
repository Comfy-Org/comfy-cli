"""`comfy workflow check <workflow> --where cloud`: the command around comfy_cli.workflow_coverage.

Cloud's node list and model list are mocked; the comparing rules are covered in
tests/comfy_cli/test_workflow_coverage.py.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli.caller import Caller
from comfy_cli.command import workflow as workflow_cmd
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

_SCHEMA = json.loads(
    (Path(__file__).resolve().parents[3] / "comfy_cli" / "schemas" / "workflow_check.json").read_text()
)

OBJECT_INFO = {
    "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd15.safetensors"], {}]}}},
    "LoraLoader": {"input": {"required": {"lora_name": [["styles/ink.safetensors"], {}]}}},
    "KSampler": {"input": {"required": {"seed": ["INT", {}]}}},
}
SD15 = b"sd15 weights"


@pytest.fixture(autouse=True)
def reset_singleton():
    reset_renderer_for_testing()
    yield
    reset_renderer_for_testing()


def _force_json_renderer():
    r = Renderer.resolve(
        is_stdout_tty=False,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
        json_flag=True,
    )
    r.mode = OutputMode.JSON
    set_renderer(r)


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    _force_json_renderer()
    result = CliRunner().invoke(workflow_cmd.app, ["check", *args], standalone_mode=False)
    captured = capsys.readouterr().out or result.stdout or ""
    assert captured.strip(), f"no envelope on stdout (rc={result.exit_code}, exc={result.exception})"
    return json.loads(captured.strip().splitlines()[-1])


def _cloud_target(**creds):
    from comfy_cli.target import Target

    return Target(kind="cloud", base_url="https://cloud.example.com", path_prefix="/api", **creds)


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch):
    """A signed-in Cloud: OBJECT_INFO as its node list, ``state["assets"]`` as its model list."""
    state: dict[str, Any] = {"assets": [], "requests": []}
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: _cloud_target(api_key="k"))
    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", lambda **kw: OBJECT_INFO)

    def fake_http(url, target, **kw):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        state["requests"].append(query)
        public = query["include_public"] == ["true"]
        needle = query["name_contains"][0]
        rows = [a for a in state["assets"] if needle in a["name"] and (public or not a.get("public"))]
        offset, limit = int(query.get("offset", ["0"])[0]), int(query["limit"][0])
        return 200, {"assets": rows[offset : offset + limit], "has_more": offset + limit < len(rows)}

    monkeypatch.setattr("comfy_cli.command.cloud_http.http_request", fake_http)
    return state


def _write(tmp_path: Path, data: Any, name: str = "wf.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


def _ui(*nodes):
    return {"nodes": [{"id": i, "type": t, "mode": 0, "widgets_values": v} for i, t, v in nodes], "links": []}


def _ok(env: dict[str, Any]) -> dict[str, Any]:
    assert env["ok"] is True, env
    assert env["command"] == "workflow check"
    assert env["where"] == "cloud"
    jsonschema.validate(env["data"], _SCHEMA)
    return env["data"]


# --- the four verdicts -----------------------------------------------------


def test_needs_check_when_models_are_not_proven(cloud, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"]), (2, "KSampler", [1])))
    data = _ok(_run([str(wf), "--where", "cloud"], capsys))
    assert data["verdict"] == "covered_needs_check"
    assert data["blocking"] == []
    [model] = data["models"]
    assert model["status"] == "present" and model["source"] == "cloud" and model["identity"] == "unverified"
    assert model["folder"] == "checkpoints" and model["filename"] == "sd15.safetensors"
    assert {n["class_type"]: n["on_cloud"] for n in data["nodes"]} == {"CheckpointLoaderSimple": True, "KSampler": True}
    assert data["out"] is None and data["remaps_applied"] == 0


def test_check_reports_only_the_saved_widget_disagreement(cloud, tmp_path, capsys, caplog):
    workflow = _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"]))
    workflow["nodes"][0]["widgets_values_named"] = {"ckpt_name": "synthetic-private.safetensors"}
    wf = _write(tmp_path, workflow)

    _ok(_run([str(wf), "--where", "cloud"], capsys))

    [message] = [r.getMessage() for r in caplog.records if "widgets_values_named" in r.getMessage()]
    assert "Node 1 (CheckpointLoaderSimple) widget 'ckpt_name'" in message
    assert "uses the named value" in message
    assert "synthetic-private.safetensors" not in message
    assert "sd15.safetensors" not in message
    assert "saved-at-" not in message


def test_covered_when_a_local_copy_hashes_the_same(cloud, tmp_path, capsys):
    from comfy_cli.hashing import blake3_file

    models = tmp_path / "models" / "checkpoints"
    models.mkdir(parents=True)
    (models / "sd15.safetensors").write_bytes(SD15)
    digest = blake3_file(models / "sd15.safetensors")
    cloud["assets"] = [
        {"name": "sd15.safetensors", "hash": digest, "size": len(SD15), "tags": ["models"], "public": True}
    ]
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    data = _ok(_run([str(wf), "--where", "cloud", "--models-dir", str(tmp_path / "models")], capsys))
    assert data["verdict"] == "covered"
    assert data["models"][0]["identity"] == "same"
    assert data["models"][0]["local_paths"] == [str(models / "sd15.safetensors")]


def test_a_different_local_file_blocks(cloud, tmp_path, capsys):
    (tmp_path / "sd15.safetensors").write_bytes(SD15)
    cloud["assets"] = [
        {"name": "sd15.safetensors", "hash": "f" * 64, "size": len(SD15), "tags": ["models"], "public": True}
    ]
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    data = _ok(_run([str(wf), "--where", "cloud", "--models-dir", str(tmp_path)], capsys))
    assert data["verdict"] == "needs_build"
    assert [(b["kind"], b["reason"]) for b in data["blocking"]] == [("model", "different_file")]


@pytest.mark.parametrize(
    ("size", "identity", "verdict"),
    [
        (len(SD15), "unverified", "covered_needs_check"),
        (len(SD15) + 1, "different", "needs_build"),
    ],
)
def test_a_library_model_with_a_path_for_hash_is_judged_by_size(
    cloud, monkeypatch, tmp_path, capsys, size, identity, verdict
):
    """Measured on Cloud 2026-11-05: its library models report `hash` as folder/filename."""

    def never(path):
        raise AssertionError(f"hashed {path} with nothing to compare it to")

    monkeypatch.setattr("comfy_cli.hashing.blake3_file", never)
    (tmp_path / "sd15.safetensors").write_bytes(SD15)
    cloud["assets"] = [
        {
            "name": "sd15.safetensors",
            "hash": "checkpoints/sd15.safetensors",
            "size": size,
            "tags": ["models", "checkpoints"],
            "public": True,
        }
    ]
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    data = _ok(_run([str(wf), "--where", "cloud", "--models-dir", str(tmp_path)], capsys))
    assert data["models"][0]["identity"] == identity
    assert data["verdict"] == verdict
    if identity == "different":
        assert [b["reason"] for b in data["blocking"]] == ["different_file"]


def test_remaps_and_apply_remaps_writes_a_copy(cloud, tmp_path, capsys):
    original = _ui((1, "LoraLoader", ["ink.safetensors", 1.0, 1.0]))
    wf = _write(tmp_path, original)
    before = wf.read_bytes()
    out = tmp_path / "out" / "remapped.json"
    data = _ok(_run([str(wf), "--where", "cloud", "--apply-remaps", "--out", str(out)], capsys))
    assert data["verdict"] == "covered_with_remaps"
    [model] = data["models"]
    assert (model["status"], model["value"], model["cloud_value"]) == (
        "remap",
        "ink.safetensors",
        "styles/ink.safetensors",
    )
    assert data["out"] == str(out.resolve()) and data["remaps_applied"] == 1
    assert wf.read_bytes() == before
    assert json.loads(out.read_text())["nodes"][0]["widgets_values"][0] == "styles/ink.safetensors"


def test_apply_remaps_gives_each_loader_its_own_folder_for_one_file_name(cloud, monkeypatch, tmp_path, capsys):
    object_info = {
        **OBJECT_INFO,
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["checkpoints/shared.safetensors"], {}]}}},
        "LoraLoader": {"input": {"required": {"lora_name": [["loras/shared.safetensors"], {}]}}},
    }
    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", lambda **kw: object_info)
    wf = _write(
        tmp_path,
        _ui((1, "CheckpointLoaderSimple", ["shared.safetensors"]), (2, "LoraLoader", ["shared.safetensors", 1.0, 1.0])),
    )
    out = tmp_path / "remapped.json"
    data = _ok(_run([str(wf), "--where", "cloud", "--apply-remaps", "--out", str(out)], capsys))
    assert [(m["node_id"], m["status"], m["cloud_value"]) for m in data["models"]] == [
        ("1", "remap", "checkpoints/shared.safetensors"),
        ("2", "remap", "loras/shared.safetensors"),
    ]
    assert all("loc" not in m for m in data["models"])
    assert data["remaps_applied"] == 2 and data["warnings"] == []
    written = json.loads(out.read_text())
    assert [n["widgets_values"][0] for n in written["nodes"]] == [
        "checkpoints/shared.safetensors",
        "loras/shared.safetensors",
    ]


def test_a_remap_the_copy_does_not_carry_is_a_warning(cloud, monkeypatch, tmp_path, capsys):
    from comfy_cli import workflow_coverage as cov

    real = cov.find_uses

    def unplaced(*args):
        uses = real(*args)
        for model in uses["models"]:
            model["loc"] = None  # as when the conversion cannot say where a value is saved
        return uses

    monkeypatch.setattr(cov, "find_uses", unplaced)
    wf = _write(tmp_path, _ui((1, "LoraLoader", ["ink.safetensors", 1.0, 1.0])))
    out = tmp_path / "remapped.json"
    data = _ok(_run([str(wf), "--where", "cloud", "--apply-remaps", "--out", str(out)], capsys))
    assert data["remaps_applied"] == 0
    [warning] = data["warnings"]
    assert warning["code"] == "remap_not_applied"
    assert warning["details"] == {
        "node_id": "1",
        "class_type": "LoraLoader",
        "widget": "lora_name",
        "value": "ink.safetensors",
        "cloud_value": "styles/ink.safetensors",
    }
    assert json.loads(out.read_text())["nodes"][0]["widgets_values"][0] == "ink.safetensors"


def test_needs_build_lists_missing_nodes_and_models_with_their_folder(cloud, tmp_path, capsys):
    (tmp_path / "local" / "loras").mkdir(parents=True)
    (tmp_path / "local" / "loras" / "mine.safetensors").write_bytes(b"x")
    wf = _write(
        tmp_path,
        _ui((1, "LoraLoader", ["mine.safetensors", 1, 1]), (2, "MyCustomNode", [])),
    )
    data = _ok(_run([str(wf), "--where", "cloud", "--models-dir", str(tmp_path / "local")], capsys))
    assert data["verdict"] == "needs_build"
    node, model = data["blocking"]
    assert node == {"kind": "node", "class_type": "MyCustomNode", "node_ids": ["2"], "reason": "not_on_cloud"}
    assert model["reason"] == "not_on_cloud" and model["folder"] == "loras"
    assert model["local_paths"] == [str(tmp_path / "local" / "loras" / "mine.safetensors")]
    assert {n["class_type"]: n["on_cloud"] for n in data["nodes"]}["MyCustomNode"] is False


def test_the_persons_upload_counts_and_only_private_assets_are_asked(cloud, tmp_path, capsys):
    cloud["assets"] = [{"name": "mine.safetensors", "hash": "a" * 64, "size": 1, "tags": ["models", "loras"]}]
    wf = _write(tmp_path, {"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "mine.safetensors"}}})
    data = _ok(_run([str(wf), "--where", "cloud"], capsys))
    assert data["format"] == "api"
    assert data["verdict"] == "covered_needs_check"
    assert data["models"][0]["source"] == "yours" and data["models"][0]["widget"] == "lora_name"
    assert [q["include_public"] for q in cloud["requests"]] == [["false"]]


def test_a_model_past_the_first_page_of_the_lookup_is_found(cloud, tmp_path, capsys):
    """`name_contains` is a substring match: the exact file can sit on a later page."""
    lookalikes = [
        {"name": f"v{i}-mine.safetensors", "hash": "b" * 64, "size": 1, "tags": ["models"]} for i in range(250)
    ]
    cloud["assets"] = [*lookalikes, {"name": "mine.safetensors", "hash": "a" * 64, "size": 1, "tags": ["models"]}]
    wf = _write(tmp_path, {"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "mine.safetensors"}}})
    data = _ok(_run([str(wf), "--where", "cloud"], capsys))
    assert (data["models"][0]["status"], data["models"][0]["source"]) == ("present", "yours")
    assert [q["offset"] for q in cloud["requests"]] == [["0"], ["200"]]


def test_a_lookup_that_never_ends_is_an_error(cloud, monkeypatch, tmp_path, capsys):
    def endless(url, target, **kw):
        return 200, {"assets": [{"name": "x-mine.safetensors", "tags": ["models"]}], "has_more": True}

    monkeypatch.setattr("comfy_cli.command.cloud_http.http_request", endless)
    wf = _write(tmp_path, _ui((1, "LoraLoader", ["mine.safetensors", 1, 1])))
    env = _run([str(wf), "--where", "cloud"], capsys)
    assert env["ok"] is False
    assert env["error"]["details"]["operation"] == "model lookup"


def test_a_cached_node_list_is_flagged_stale(cloud, monkeypatch, tmp_path, capsys):
    def cached(**kw):
        kw["on_stale"]("https://cloud.example.com", "timed out")
        return OBJECT_INFO

    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", cached)
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    data = _ok(_run([str(wf), "--where", "cloud"], capsys))
    assert data["stale"] is True
    [warning] = data["warnings"]
    assert warning["code"] == "object_info_stale"
    assert warning["details"] == {"source": "https://cloud.example.com", "reason": "timed out"}


def test_a_fresh_node_list_is_not_stale(cloud, tmp_path, capsys):
    data = _ok(_run([str(_write(tmp_path, _ui())), "--where", "cloud"], capsys))
    assert data["stale"] is False and data["warnings"] == []


def test_an_unreadable_local_copy_leaves_the_model_unverified(cloud, monkeypatch, tmp_path, capsys):
    def unreadable(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("comfy_cli.hashing.blake3_file", unreadable)
    (tmp_path / "sd15.safetensors").write_bytes(SD15)
    cloud["assets"] = [
        {"name": "sd15.safetensors", "hash": "f" * 64, "size": len(SD15), "tags": ["models"], "public": True}
    ]
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    data = _ok(_run([str(wf), "--where", "cloud", "--models-dir", str(tmp_path)], capsys))
    assert data["models"][0]["identity"] == "unverified"
    assert data["verdict"] == "covered_needs_check"
    assert [w["code"] for w in data["warnings"]] == ["local_model_unreadable"]


def test_muted_nodes_are_skipped(cloud, tmp_path, capsys):
    wf = _write(tmp_path, {"nodes": [{"id": 1, "type": "MyCustomNode", "mode": 4, "widgets_values": []}]})
    data = _ok(_run([str(wf), "--where", "cloud"], capsys))
    assert data["verdict"] == "covered"
    assert data["skipped"] == [{"node_id": "1", "class_type": "MyCustomNode", "why": "bypassed"}]


# --- refusals ----------------------------------------------------------------


def _err(env: dict[str, Any], code: str) -> dict[str, Any]:
    assert env["ok"] is False, env
    assert env["error"]["code"] == code, env["error"]
    return env["error"]


def test_out_without_apply_remaps_and_the_reverse(cloud, tmp_path, capsys):
    wf = _write(tmp_path, _ui())
    _err(_run([str(wf), "--where", "cloud", "--out", str(tmp_path / "o.json")], capsys), "missing_argument")
    _err(_run([str(wf), "--where", "cloud", "--apply-remaps"], capsys), "missing_argument")


def test_out_may_not_name_the_input(cloud, tmp_path, capsys):
    wf = _write(tmp_path, _ui((1, "LoraLoader", ["ink.safetensors", 1, 1])))
    before = wf.read_bytes()
    _err(_run([str(wf), "--where", "cloud", "--apply-remaps", "--out", str(wf)], capsys), "workflow_out_is_input")
    assert wf.read_bytes() == before


@pytest.mark.parametrize(
    ("content", "code"),
    [("{not json", "workflow_invalid_json"), ('{"hello": "world"}', "workflow_format_unknown")],
)
def test_bad_files(cloud, tmp_path, capsys, content, code):
    wf = tmp_path / "wf.json"
    wf.write_text(content)
    _err(_run([str(wf), "--where", "cloud"], capsys), code)


def test_a_workflow_the_converter_refuses(cloud, monkeypatch, tmp_path, capsys):
    from comfy_cli.workflow_to_api import WorkflowConversionError

    def refuse(_workflow, _object_info):
        raise WorkflowConversionError("subgraph expansion exceeded its safe limit")

    monkeypatch.setattr("comfy_cli.workflow_to_api.convert_ui_to_api", refuse)
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    error = _err(_run([str(wf), "--where", "cloud"], capsys), "workflow_conversion_failed")
    assert error["details"]["path"] == str(wf.resolve())


def test_missing_file(cloud, tmp_path, capsys):
    _err(_run([str(tmp_path / "nope.json"), "--where", "cloud"], capsys), "workflow_not_found")


def test_local_target_is_refused(monkeypatch, tmp_path, capsys):
    from comfy_cli.target import Target

    local = Target(kind="local", base_url="http://127.0.0.1:8188", host="127.0.0.1", port=8188)
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: local)
    _err(_run([str(_write(tmp_path, _ui())), "--where", "local"], capsys), "cloud_only_command")


def test_signed_out_is_refused(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: _cloud_target())
    _err(_run([str(_write(tmp_path, _ui())), "--where", "cloud"], capsys), "auth_not_signed_in")


def test_node_list_failure(monkeypatch, tmp_path, capsys):
    from comfy_cli.cql.engine import LoadError

    def boom(**kw):
        raise LoadError("down")

    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: _cloud_target(api_key="k"))
    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", boom)
    _err(_run([str(_write(tmp_path, _ui())), "--where", "cloud"], capsys), "cql_no_graph")


def test_model_list_failure_is_an_error_not_a_missing_model(cloud, monkeypatch, tmp_path, capsys):
    def unauthorized(url, target, **kw):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr("comfy_cli.command.cloud_http.http_request", unauthorized)
    wf = _write(tmp_path, _ui((1, "LoraLoader", ["mine.safetensors", 1, 1])))
    error = _err(_run([str(wf), "--where", "cloud"], capsys), "cloud_unauthorized")
    assert error["details"]["operation"] == "model lookup"


def test_the_model_lookup_never_follows_a_redirect_with_the_credential():
    """`run` and `set-widget` make this lookup unasked, so a 30x from the model list
    is refused: the API key never reaches the host it points at."""
    import http.server
    import threading

    from comfy_cli.command import cloud_http
    from comfy_cli.command.workflow_check import _fetch_model_assets
    from comfy_cli.target import Target

    seen: list[tuple[str | None, str | None]] = []

    class Elsewhere(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.headers.get("X-API-Key"), self.headers.get("X-Comfy-Project-ID")))
            body = b'{"assets": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    other = http.server.HTTPServer(("127.0.0.1", 0), Elsewhere)

    sent: list[tuple[str | None, str | None]] = []

    class Redirecting(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            sent.append((self.headers.get("X-API-Key"), self.headers.get("X-Comfy-Project-ID")))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{other.server_port}/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    cloud = http.server.HTTPServer(("127.0.0.1", 0), Redirecting)
    servers = (other, cloud)
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        target = Target(
            kind="cloud",
            base_url=f"http://127.0.0.1:{cloud.server_port}",
            path_prefix="/api",
            api_key="secret",
            project_id="p-x",
        )
        # The default opener follows it, without the key or the project.
        cloud_http.http_request(target.url("assets"), target)
        assert sent == [("secret", "p-x")]
        assert seen == [(None, None)]
        seen.clear()
        with pytest.raises(urllib.error.HTTPError) as caught:
            _fetch_model_assets(target, "mine.safetensors", include_public=False)
        assert caught.value.code == 302
        assert seen == []
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


_REFUSED = b'{"code": "not_found", "message": "Not found"}'


def test_a_refused_project_on_the_node_list_is_reported_not_a_load_error(monkeypatch, tmp_path, capsys):
    import io

    from comfy_cli.cql import engine

    def refuse(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(_REFUSED))

    monkeypatch.setenv("COMFY_OBJECT_INFO_TTL", "0")
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: _cloud_target(api_key="k", project_id="p-x"))
    monkeypatch.setattr(engine._opener, "open", refuse)
    error = _err(_run([str(_write(tmp_path, _ui())), "--where", "cloud"], capsys), "cloud_project_refused")
    assert error["details"]["cloud_project"] == "p-x"
    assert error["details"]["reason"] == "not_found"


def test_a_refused_project_on_the_file_lookup_is_reported_not_a_warning(cloud, monkeypatch, tmp_path, capsys):
    import io

    def refuse(url, target, **kw):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(_REFUSED))

    monkeypatch.setattr("comfy_cli.command.cloud_http.http_request", refuse)
    models = tmp_path / "models" / "checkpoints"
    models.mkdir(parents=True)
    (models / "sd15.safetensors").write_bytes(SD15)
    wf = _write(tmp_path, _ui((1, "CheckpointLoaderSimple", ["sd15.safetensors"])))
    error = _err(
        _run([str(wf), "--where", "cloud", "--models-dir", str(tmp_path / "models"), "--cloud-project", "p-x"], capsys),
        "cloud_project_refused",
    )
    assert error["details"]["cloud_project"] == "p-x"
