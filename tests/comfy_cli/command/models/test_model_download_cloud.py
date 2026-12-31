"""`comfy model download --where cloud` imports a Hugging Face or CivitAI model into Comfy Cloud.

The import is server side: POST /api/assets/download, then GET /api/tasks/{id}
until the task ends. Omitting `--where` keeps the local download, whatever
COMFY_WHERE says.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import typer.testing

from comfy_cli.command import assets_library
from comfy_cli.command.models import models
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer
from comfy_cli.target import Target

runner = typer.testing.CliRunner()

_HF_URL = "https://huggingface.co/org/repo/resolve/main/style.safetensors"
_FOLDERS = {"model_upload_folders": ["checkpoints", "loras", "vae"]}
_TASK = "11111111-1111-1111-1111-111111111111"
_ASSET = "22222222-2222-2222-2222-222222222222"
_DONE = {
    "id": _TASK,
    "status": "completed",
    "result": {"success": True, "asset_id": _ASSET, "filename": "style.safetensors"},
}
_RECORD = {"id": _ASSET, "name": "style.safetensors", "loader_path": "style.safetensors"}


def _patch_open(monkeypatch, fake):
    """Serve ``fake`` for both plain ``urlopen`` and ``cloud_http.http_request``'s redirect-following opener."""
    from comfy_cli.command import cloud_http

    monkeypatch.setattr("urllib.request.urlopen", fake)
    monkeypatch.setattr(cloud_http._follow_opener(), "open", fake)


class _Resp:
    def __init__(self, status: int, body: Any):
        self.status = status
        self.length = None
        self._raw = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=None):
        return self._raw


class _Cloud:
    """Answers each (method, path) from ``routes``; a list is consumed one answer per call."""

    def __init__(self, routes: dict):
        self.routes = {k: list(v) if isinstance(v, list) else v for k, v in routes.items()}
        self.calls: list[tuple[str, str, Any]] = []

    def __call__(self, req, timeout=None):
        from urllib.parse import urlsplit

        path = urlsplit(req.full_url).path
        body = json.loads(req.data) if req.data else None
        self.calls.append((req.get_method(), path, body))
        answer = self.routes[(req.get_method(), path)]
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, payload = answer if isinstance(answer, tuple) else (200, answer)
        return _Resp(status, payload)

    def paths(self) -> list[str]:
        return [p for _, p, _ in self.calls]


def _refusal(status: int, code: str, message: str) -> urllib.error.HTTPError:
    body = json.dumps({"code": code, "message": message}).encode()
    return urllib.error.HTTPError("https://cloud.example.com/api/assets/download", status, "err", {}, io.BytesIO(body))


@pytest.fixture(autouse=True)
def json_renderer(monkeypatch, tmp_path):
    from comfy_cli import constants

    monkeypatch.setattr(
        constants, "DEFAULT_CONFIG", {key: str(tmp_path / "config") for key in constants.DEFAULT_CONFIG}
    )
    reset_renderer_for_testing()
    r = Renderer()
    r.mode = OutputMode.JSON
    r.machine_stream = io.StringIO()
    r.pretty_stream = io.StringIO()
    set_renderer(r)
    yield r
    reset_renderer_for_testing()


@pytest.fixture(autouse=True)
def cloud_target(monkeypatch):
    fake = Target(kind="cloud", base_url="https://cloud.example.com", path_prefix="/api", api_key="test-key")
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: fake)
    monkeypatch.setattr("comfy_cli.where.cloud_preflight_or_exit", lambda: None)
    monkeypatch.setattr(assets_library, "_sleep", lambda s: None)
    return fake


def _import(monkeypatch, json_renderer, args: list[str], routes: dict) -> tuple[dict, int, _Cloud]:
    cloud = _Cloud(routes)
    _patch_open(monkeypatch, cloud)
    result = runner.invoke(models.app, ["download", *args])
    lines = json_renderer.machine_stream.getvalue().strip().splitlines()
    assert len(lines) == 1, f"expected one envelope, got {lines!r} (exc={result.exception!r})"
    return json.loads(lines[0]), result.exit_code, cloud


def _download_schema() -> dict:
    path = Path(models.__file__).resolve().parents[2] / "schemas" / "download.json"
    return json.loads(path.read_text())


_ROUTES = {
    ("GET", "/api/features"): _FOLDERS,
    ("POST", "/api/assets/download"): (202, {"task_id": _TASK, "status": "created"}),
    ("GET", f"/api/tasks/{_TASK}"): [{"id": _TASK, "status": "running"}, _DONE],
    ("GET", f"/api/assets/{_ASSET}"): _RECORD,
}


def test_imports_the_model_and_waits_for_the_task(monkeypatch, json_renderer):
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "LoRAs"], dict(_ROUTES)
    )

    assert rc == 0 and env["ok"] is True
    assert env["command"] == "model download" and env["where"] == "cloud" and env["changed"] is True
    assert env["data"] == {
        "id": _ASSET,
        "name": "style.safetensors",
        "folder": "loras",
        "loader_path": "style.safetensors",
        "url": _HF_URL,
        "task_id": _TASK,
        "already_in_storage": False,
    }
    jsonschema.Draft202012Validator(_download_schema()).validate(env["data"])
    assert cloud.paths() == [
        "/api/features",
        "/api/assets/download",
        f"/api/tasks/{_TASK}",
        f"/api/tasks/{_TASK}",
        f"/api/assets/{_ASSET}",
    ]
    assert cloud.calls[1] == ("POST", "/api/assets/download", {"source_url": _HF_URL, "tags": ["models", "loras"]})


def test_a_file_already_in_storage_returns_at_once(monkeypatch, json_renderer):
    routes = {
        ("GET", "/api/features"): _FOLDERS,
        ("POST", "/api/assets/download"): (200, {**_RECORD, "created_new": True}),
    }
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "loras"], routes
    )

    assert rc == 0
    assert env["data"]["id"] == _ASSET and env["data"]["task_id"] is None
    assert env["data"]["already_in_storage"] is True and env["data"]["loader_path"] == "style.safetensors"
    jsonschema.Draft202012Validator(_download_schema()).validate(env["data"])
    assert cloud.paths() == ["/api/features", "/api/assets/download"]


def test_a_hugging_face_blob_link_is_sent_as_its_resolve_link(monkeypatch, json_renderer):
    blob = _HF_URL.replace("/resolve/", "/blob/")
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", blob, "--where", "cloud", "--type", "loras"], dict(_ROUTES)
    )

    assert rc == 0
    assert cloud.calls[1][2]["source_url"] == _HF_URL


def test_a_civitai_token_is_sent_but_never_shown(monkeypatch, json_renderer):
    url = "https://civitai.com/api/download/models/123?token=SECRET"
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", url, "--where", "cloud", "--type", "loras"], dict(_ROUTES)
    )

    assert rc == 0
    assert cloud.calls[1][2]["source_url"] == url
    assert env["data"]["url"] == "https://civitai.com/api/download/models/123"
    assert "SECRET" not in json_renderer.machine_stream.getvalue()


def test_without_upload_folders_the_cloud_folder_list_decides(monkeypatch, json_renderer):
    routes = {**_ROUTES, ("GET", "/api/features"): {}}
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "diffusion_models"], routes
    )

    assert rc == 0 and env["data"]["folder"] == "diffusion_models"


def test_an_unknown_folder_is_refused_before_the_import(monkeypatch, json_renderer):
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "nope"], dict(_ROUTES)
    )

    assert rc == 1 and env["error"]["code"] == "model_import_invalid"
    assert env["error"]["details"]["reason"] == "unsupported_model_type"
    assert env["error"]["details"]["valid_types"] == ["checkpoints", "loras", "vae"]
    assert cloud.paths() == ["/api/features"]


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("http://huggingface.co/org/repo/resolve/main/x.safetensors", "insecure_url"),
        ("https://example.com/x.safetensors", "unsupported_source"),
        ("https://huggingface.co.evil.com/x.safetensors", "unsupported_source"),
        ("https://evilhuggingface.co/x.safetensors", "unsupported_source"),
    ],
)
def test_a_url_ingest_would_refuse_is_refused_before_any_request(monkeypatch, json_renderer, url, reason):
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", url, "--where", "cloud", "--type", "loras"], {})

    assert rc == 1 and env["error"]["code"] == "model_import_invalid"
    assert env["error"]["details"]["reason"] == reason
    assert cloud.calls == []


@pytest.mark.parametrize("host", ["civitai.com", "civitai.red", "www.civitai.com", "huggingface.co"])
def test_each_supported_host_is_accepted(host):
    assert assets_library._import_source_problem(f"https://{host}/models/1") is None


def test_cloud_needs_a_type(monkeypatch, json_renderer):
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud"], {})

    assert rc == 1 and env["error"]["code"] == "model_import_invalid"
    assert env["error"]["details"]["reason"] == "missing_type"
    assert cloud.calls == []


@pytest.mark.parametrize(
    ("extra", "option"),
    [
        (["--relative-path", "models/loras"], "--relative-path"),
        (["--filename", "x.safetensors"], "--filename"),
        (["--downloader", "aria2"], "--downloader"),
        (["--background"], "--background"),
        (["--set-hf-api-token", "hf_x"], "--set-hf-api-token"),
        (["--set-civitai-api-token", "c_x"], "--set-civitai-api-token"),
        (["--host", "127.0.0.1"], "--host"),
        (["--port", "8000"], "--port"),
    ],
)
def test_local_only_options_are_refused_for_cloud(monkeypatch, json_renderer, extra, option):
    args = ["--url", _HF_URL, "--where", "cloud", "--type", "loras", *extra]
    env, rc, cloud = _import(monkeypatch, json_renderer, args, {})

    assert rc == 1 and env["error"]["code"] == "model_download_option_conflict"
    assert env["error"]["details"] == {"options": [option], "where": "cloud"}
    assert cloud.calls == []


def test_a_local_type_with_a_relative_path_is_refused(monkeypatch, json_renderer):
    """Both name the destination; picking one silently would put the file where the caller did not say."""
    args = ["--url", _HF_URL, "--type", "loras", "--relative-path", "models/loras"]
    env, rc, cloud = _import(monkeypatch, json_renderer, args, {})

    assert rc == 1 and env["error"]["code"] == "model_download_option_conflict"
    assert env["error"]["details"] == {"options": ["--type", "--relative-path"], "where": "local"}
    assert cloud.calls == []


def test_an_invalid_where_is_refused(monkeypatch, json_renderer):
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloudy"], {})

    assert rc == 1 and env["error"]["code"] == "where_invalid"
    assert cloud.calls == []


@pytest.mark.parametrize("where", [[], ["--where", "local"]])
def test_without_where_cloud_the_download_stays_local(monkeypatch, json_renderer, where):
    monkeypatch.setenv("COMFY_WHERE", "cloud")
    monkeypatch.setattr(assets_library, "run_import", lambda *a, **k: pytest.fail("routed to cloud"))
    # A Hugging Face page is refused by the local path only, before any transfer.
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", "https://huggingface.co/org/repo", *where], {})

    assert rc == 1 and env["error"]["code"] == "hf_not_a_file"
    assert cloud.calls == []


def test_a_workspace_without_model_imports_keeps_the_servers_reason_and_names_every_eligible_plan(
    monkeypatch, json_renderer
):
    # Cloud's refusal is about the workspace ("Your workspace is not eligible ..."), needs an
    # ACTIVE plan, covers Enterprise, and is also what an operator's explicit disable returns.
    server_text = "Your workspace is not eligible to import private models."
    routes = {**_ROUTES, ("POST", "/api/assets/download"): _refusal(403, "PRIVATE_MODELS_DISABLED", server_text)}
    env, rc, _ = _import(monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "loras"], routes)

    assert rc == 1 and env["error"]["code"] == "model_import_refused"
    assert server_text in env["error"]["message"]
    hint = env["error"]["hint"]
    for plan in ("Creator", "Pro", "Team", "Enterprise"):
        assert plan in hint
    assert "active" in hint
    assert "whoever manages" in hint
    assert "Settings > Plan & Credits" in hint
    # The same code answers an operator's explicit disable on an eligible plan.
    assert "disabled imports" in hint
    assert env["error"]["details"]["server_code"] == "PRIVATE_MODELS_DISABLED"


def test_full_model_storage_asks_to_delete_models_not_to_upgrade(monkeypatch, json_renderer):
    message = "Your workspace has used its 1 TB of model storage."
    routes = {**_ROUTES, ("POST", "/api/assets/download"): _refusal(403, "MODEL_STORAGE_LIMIT_REACHED", message)}
    env, rc, _ = _import(monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "loras"], routes)

    assert rc == 1 and env["error"]["code"] == "model_import_refused"
    assert message in env["error"]["message"]
    assert "Model Library" in env["error"]["hint"]
    assert "plan" not in env["error"]["hint"].lower() and "upgrade" not in env["error"]["hint"].lower()


def test_a_bad_request_shows_the_servers_message(monkeypatch, json_renderer):
    routes = {**_ROUTES, ("POST", "/api/assets/download"): _refusal(400, "INVALID_URL", "not a model file")}
    env, rc, _ = _import(monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "loras"], routes)

    assert rc == 1 and env["error"]["code"] == "model_import_refused"
    assert env["error"]["message"] == "not a model file"
    assert env["error"]["details"]["status"] == 400


def test_a_failed_task_fails_the_import(monkeypatch, json_renderer):
    failed = {"id": _TASK, "status": "failed", "error_message": "remote file not found"}
    routes = {**_ROUTES, ("GET", f"/api/tasks/{_TASK}"): failed}
    env, rc, cloud = _import(
        monkeypatch, json_renderer, ["--url", _HF_URL, "--where", "cloud", "--type", "loras"], routes
    )

    assert rc == 1 and env["error"]["code"] == "model_import_failed"
    assert "remote file not found" in env["error"]["message"]
    assert env["error"]["details"]["task_id"] == _TASK
    assert f"/api/assets/{_ASSET}" not in cloud.paths()


_CIVITAI_URL = "https://civitai.com/api/download/models/123?token=SECRET"
_CIVITAI_SHOWN = "https://civitai.com/api/download/models/123"


def _server_error(status: int, text: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://cloud.example.com/api/assets/download", status, "err", {}, io.BytesIO(text.encode())
    )


@pytest.mark.parametrize(
    "route, answer",
    [
        (
            ("GET", f"/api/tasks/{_TASK}"),
            {"id": _TASK, "status": "failed", "error_message": f"GET {_CIVITAI_URL}: 401"},
        ),
        (
            ("GET", f"/api/tasks/{_TASK}"),
            {"id": _TASK, "status": "failed", "result": {"error": f"fetch {_CIVITAI_URL}"}},
        ),
        (("POST", "/api/assets/download"), _refusal(400, "INVALID_URL", f"bad url {_CIVITAI_URL}")),
        (("POST", "/api/assets/download"), _refusal(422, "", f"bad url {_CIVITAI_URL}")),
        (("POST", "/api/assets/download"), _server_error(500, f"upstream failed for {_CIVITAI_URL}")),
        (
            ("POST", "/api/assets/download"),
            _server_error(400, '{"message": "bad url https:\\/\\/civitai.com\\/x?a=1\\u0026token=SECRET\\u0026b=2"}'),
        ),
    ],
    ids=["task-error-message", "task-result-error", "refusal-400", "refusal-422-no-code", "status-500", "json-escaped"],
)
def test_server_text_never_shows_the_civitai_token(monkeypatch, json_renderer, route, answer):
    routes = {**_ROUTES, route: answer}
    env, rc, _ = _import(
        monkeypatch, json_renderer, ["--url", _CIVITAI_URL, "--where", "cloud", "--type", "loras"], routes
    )

    assert rc == 1
    assert "SECRET" not in json_renderer.machine_stream.getvalue()
    assert "SECRET" not in json_renderer.pretty_stream.getvalue()
    assert env["error"]["details"].get("url", _CIVITAI_SHOWN) == _CIVITAI_SHOWN


_CIVITAI_URL_WITH_QUERY = "https://civitai.com/api/download/models/123?a=1&token=SECRET"


@pytest.mark.parametrize(
    "route, answer",
    [
        (
            ("GET", f"/api/tasks/{_TASK}"),
            {"id": _TASK, "status": "failed", "error_message": "GET https://civitai.com/x?a=1&amp;token=SECRET 401"},
        ),
        (
            ("GET", f"/api/tasks/{_TASK}"),
            {
                "id": _TASK,
                "status": "failed",
                "error_message": "fetch https%3A%2F%2Fcivitai.com%2Fx%3Fa%3D1%26token%3DSECRET",
            },
        ),
        (("GET", f"/api/tasks/{_TASK}"), _server_error(404, f"<html>upstream {_CIVITAI_URL_WITH_QUERY}</html>")),
        (("POST", "/api/assets/download"), _server_error(502, "<a href='https://civitai.com/x?a=1&amp;token=SECRET'>")),
        (
            ("POST", "/api/assets/download"),
            _server_error(400, '{"message": "bad url https:\\/\\/civitai.com\\/x?to\\u006ben=SECRET"}'),
        ),
    ],
    ids=["html-escaped", "percent-encoded", "task-poll-refused", "status-502-html", "json-escaped-key"],
)
def test_the_token_is_hidden_however_the_server_encodes_it(monkeypatch, json_renderer, route, answer):
    routes = {**_ROUTES, route: answer}
    env, rc, _ = _import(
        monkeypatch, json_renderer, ["--url", _CIVITAI_URL_WITH_QUERY, "--where", "cloud", "--type", "loras"], routes
    )

    assert rc == 1
    assert "SECRET" not in json_renderer.machine_stream.getvalue() + json_renderer.pretty_stream.getvalue()


def test_a_task_poll_that_keeps_failing_does_not_show_the_token(monkeypatch, json_renderer):
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(assets_library, "_clock", lambda: now[0])
    monkeypatch.setattr(assets_library, "_sleep", sleep)
    routes = {**_ROUTES, ("GET", f"/api/tasks/{_TASK}"): _server_error(502, f"<html>upstream {_CIVITAI_URL}</html>")}
    env, rc, _ = _import(
        monkeypatch, json_renderer, ["--url", _CIVITAI_URL, "--where", "cloud", "--type", "loras"], routes
    )

    assert rc == 1 and env["error"]["details"]["status"] == 502
    assert "SECRET" not in json_renderer.machine_stream.getvalue() + json_renderer.pretty_stream.getvalue()


class _Interrupt:
    """A task-poll answer that interrupts the wait the way a person or an agent's timeout does."""

    def __init__(self, how: str):
        self.how = how

    def __call__(self):
        import os
        import signal

        if self.how == "SIGINT":
            raise KeyboardInterrupt
        os.kill(os.getpid(), signal.SIGTERM)
        return {"id": _TASK, "status": "running"}


@pytest.mark.parametrize(
    ("how", "exit_code"),
    [
        ("SIGINT", 130),
        # On Windows os.kill(SIGTERM) is TerminateProcess: it would end the test run, not raise.
        pytest.param("SIGTERM", 143, marks=pytest.mark.skipif(sys.platform == "win32", reason="no catchable SIGTERM")),
    ],
)
def test_an_interrupted_wait_names_the_task_and_how_to_resume(monkeypatch, json_renderer, how, exit_code):
    import signal

    before = signal.getsignal(signal.SIGTERM)
    routes = dict(_ROUTES)
    poll = _Interrupt(how)
    cloud = _Cloud(routes)
    real = cloud.__call__

    def fake(req, timeout=None):
        if "/api/tasks/" in req.full_url:
            cloud.calls.append((req.get_method(), "/api/tasks/" + _TASK, None))
            return _Resp(200, poll())
        return real(req, timeout)

    _patch_open(monkeypatch, fake)
    result = runner.invoke(models.app, ["download", "--url", _HF_URL, "--where", "cloud", "--type", "loras"])
    lines = json_renderer.machine_stream.getvalue().strip().splitlines()
    assert len(lines) == 1, f"expected one envelope, got {lines!r} (exc={result.exception!r})"
    env = json.loads(lines[0])

    assert result.exit_code == exit_code
    assert env["ok"] is False and env["command"] == "model download"
    assert env["error"]["code"] == "model_import_interrupted"
    assert env["error"]["details"] == {"task_id": _TASK, "url": _HF_URL, "type": "loras", "signal": how}
    assert "same command again" in env["error"]["hint"]
    # Only one import was started, and the wait's SIGTERM handler is gone again.
    assert cloud.paths().count("/api/assets/download") == 1
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.fixture
def global_where():
    from comfy_cli import where as where_module

    yield where_module.set_global_flag
    where_module.set_global_flag(None)


def test_the_global_where_cloud_flag_imports_like_the_leaf_flag(monkeypatch, json_renderer, global_where):
    """`comfy --where cloud model download` downloaded into the local models folder."""
    global_where("cloud")
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", _HF_URL, "--type", "loras"], dict(_ROUTES))

    assert rc == 0 and env["ok"] is True and env["where"] == "cloud"
    assert cloud.calls[1] == ("POST", "/api/assets/download", {"source_url": _HF_URL, "tags": ["models", "loras"]})


def test_the_global_where_cloud_flag_refuses_local_only_options(monkeypatch, json_renderer, global_where):
    global_where("cloud")
    args = ["--url", _HF_URL, "--type", "loras", "--filename", "x.safetensors"]
    env, rc, cloud = _import(monkeypatch, json_renderer, args, {})

    assert rc == 1 and env["error"]["code"] == "model_download_option_conflict"
    assert cloud.calls == []


def test_the_global_where_local_flag_stays_local(monkeypatch, json_renderer, global_where):
    global_where("local")
    monkeypatch.setattr(assets_library, "run_import", lambda *a, **k: pytest.fail("routed to cloud"))
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", "https://huggingface.co/org/repo"], {})

    assert rc == 1 and env["error"]["code"] == "hf_not_a_file"
    assert cloud.calls == []


@pytest.mark.parametrize(("target", "args"), [("deployment:dep-1", ["--host", "127.0.0.1"]), ("bogus:x", [])])
def test_a_global_where_refusal_names_the_global_flag(monkeypatch, json_renderer, global_where, target, args):
    """Honouring the global flag must not relabel it as the leaf's own `--where`."""
    global_where(target)
    env, rc, cloud = _import(monkeypatch, json_renderer, ["--url", _HF_URL, *args], {})

    assert rc != 0 and env["ok"] is False, env
    assert env["error"]["details"]["source"] == "global_flag", env["error"]
    assert cloud.calls == []


class _Signals:
    """Per-signal handler table standing in for the ``signal`` module's install/read calls."""

    def __init__(self, monkeypatch, on_replace=None):
        import signal

        self.table = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL}
        self.on_replace = on_replace or (lambda sig, old, new: None)
        monkeypatch.setattr(signal, "getsignal", lambda sig: self.table[sig])
        monkeypatch.setattr(signal, "signal", self.replace)

    def replace(self, sig, handler):
        old = self.table[sig]
        self.table[sig] = handler
        self.on_replace(sig, old, handler)
        return old


def _call_wait(renderer):
    from comfy_cli.command import assets_library

    return assets_library._wait_for_import(
        renderer, None, _TASK, None, redact=None, shown_url=_HF_URL, folder="loras", command="model download"
    )


@pytest.mark.parametrize("phase", ["install", "poll"])
def test_sigterm_survives_recovery_and_restores_handler(monkeypatch, phase):
    import signal
    from unittest.mock import Mock

    import typer

    from comfy_cli.command import assets_library

    fired = False

    def interrupt():
        nonlocal fired
        if not fired:
            fired = True
            signals.table[signal.SIGTERM](signal.SIGTERM, None)

    def on_replace(sig, old, new):
        if phase == "install" and sig == signal.SIGTERM and new is not signal.SIG_DFL and new is not signal.SIG_IGN:
            interrupt()

    signals = _Signals(monkeypatch, on_replace)

    def poll(*args, **kwargs):
        if phase == "poll":
            try:
                interrupt()
            except Exception:
                return {}  # Best-effort recovery, as in OAuth refresh.
        return {}

    monkeypatch.setattr(assets_library, "_wait_for_task", poll)
    renderer = Mock()
    with pytest.raises(typer.Exit) as exc:
        _call_wait(renderer)
    assert exc.value.exit_code == 143
    assert signals.table[signal.SIGTERM] is signal.SIG_DFL
    assert signals.table[signal.SIGINT] is signal.default_int_handler
    renderer.error.assert_called_once()
    assert renderer.error.call_args.kwargs["code"] == "model_import_interrupted"
    assert renderer.error.call_args.kwargs["details"]["task_id"] == _TASK


def test_a_signal_during_handler_restore_keeps_the_finished_import(monkeypatch):
    """The task ended; a SIGTERM landing while the old handler goes back must not report an interruption."""
    import signal
    from unittest.mock import Mock

    from comfy_cli.command import assets_library

    fired = False

    def on_replace(sig, old, new):
        nonlocal fired
        if sig == signal.SIGTERM and new is signal.SIG_DFL and not fired:
            fired = True
            old(signal.SIGTERM, None)

    signals = _Signals(monkeypatch, on_replace)
    task = {"id": _TASK, "status": "completed", "result": {"asset_id": "a1"}}
    monkeypatch.setattr(assets_library, "_wait_for_task", lambda *a, **k: task)
    renderer = Mock()

    assert _call_wait(renderer) is task
    assert fired
    renderer.error.assert_not_called()
    assert signals.table[signal.SIGTERM] is signal.SIG_DFL


def test_a_second_signal_cannot_interrupt_the_interruption_envelope(monkeypatch):
    """Both signals are ignored while the envelope is written, then restored."""
    import signal
    from unittest.mock import Mock

    import typer

    from comfy_cli.command import assets_library

    signals = _Signals(monkeypatch)
    seen = {}

    def error(**kwargs):
        seen.update({sig: signals.table[sig] for sig in (signal.SIGINT, signal.SIGTERM)})

    def poll(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(assets_library, "_wait_for_task", poll)
    renderer = Mock()
    renderer.error.side_effect = error
    with pytest.raises(typer.Exit) as exc:
        _call_wait(renderer)
    assert exc.value.exit_code == 130
    assert seen == {signal.SIGINT: signal.SIG_IGN, signal.SIGTERM: signal.SIG_IGN}
    assert signals.table[signal.SIGINT] is signal.default_int_handler
    assert signals.table[signal.SIGTERM] is signal.SIG_DFL
