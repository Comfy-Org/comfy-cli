"""Cloud project selection: precedence, header gating and refusal mapping (ADR-CLOUD-0021)."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from typer.testing import CliRunner

from comfy_cli import cloud_project
from comfy_cli.config_manager import ConfigManager
from comfy_cli.http import target_auth_headers
from comfy_cli.target import resolve_target

HEADER = "X-Comfy-Project-ID"


@pytest.fixture
def signed_in(monkeypatch):
    # A handed-in key resolves a cloud Target without touching a stored session.
    monkeypatch.setenv("COMFY_CLOUD_API_KEY", "test-key")
    monkeypatch.delenv("COMFY_CLOUD_BASE_URL", raising=False)


def _last_envelope(output: str) -> dict:
    return json.loads([line for line in output.splitlines() if line.strip()][-1])


def _http_error(status: int, body: dict) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://cloud.comfy.org/api/x", status, "err", {}, io.BytesIO(json.dumps(body).encode())
    )


# --- precedence --------------------------------------------------------------


@pytest.mark.parametrize(
    ("flag", "env", "config", "expected"),
    [
        (None, None, None, (None, None)),
        (None, None, "p-config", ("p-config", "config")),
        (None, "p-env", "p-config", ("p-env", "env")),
        ("p-flag", "p-env", "p-config", ("p-flag", "flag")),
        (None, "  ", "p-config", ("p-config", "config")),
    ],
)
def test_precedence_is_flag_then_env_then_config(monkeypatch, flag, env, config, expected):
    monkeypatch.setattr(cloud_project, "_flag_value", flag)
    if env is not None:
        monkeypatch.setenv(cloud_project.ENV_VAR, env)
    if config is not None:
        ConfigManager().set(cloud_project.CONFIG_KEY, config)
    assert cloud_project.resolve() == expected


@pytest.mark.parametrize("bad", ["", "  ", "p 1", "p-1\r\nX-Evil: 1", "x" * 129])
def test_validate_refuses_values_that_are_not_one_header_token(bad):
    import typer

    with pytest.raises(typer.BadParameter):
        cloud_project.validate(bad)


def test_cloud_project_use_and_clear_save_the_default():
    from comfy_cli.cmdline import app

    runner = CliRunner()
    used = runner.invoke(app, ["--json", "cloud", "project", "use", " p-saved "])
    assert used.exit_code == 0, used.output
    assert _last_envelope(used.output)["data"] == {
        "saved_cloud_project_id": "p-saved",
        "cloud_project_id": "p-saved",
        "source": "config",
    }
    assert cloud_project.resolve() == ("p-saved", "config")

    cleared = runner.invoke(app, ["--json", "cloud", "project", "clear"])
    assert cleared.exit_code == 0, cleared.output
    assert _last_envelope(cleared.output)["data"]["cloud_project_id"] is None
    assert cloud_project.resolve() == (None, None)


def test_cloud_project_use_refuses_a_bad_id_as_usage_error():
    from comfy_cli.cmdline import app

    result = CliRunner().invoke(app, ["--json", "cloud", "project", "use", "p 1"])
    assert result.exit_code == 2
    assert "one token of at most 128 printable characters" in result.output
    assert ConfigManager().get(cloud_project.CONFIG_KEY) in (None, "")


# --- the header goes to Cloud only -------------------------------------------


def test_cloud_target_carries_the_project_header(monkeypatch, signed_in):
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    target = resolve_target(where="cloud")
    assert target.project_id == "p-env"
    assert target_auth_headers(target)[HEADER] == "p-env"


def test_cloud_target_without_a_selection_sends_no_header(signed_in):
    target = resolve_target(where="cloud")
    assert target.project_id is None
    assert HEADER not in target_auth_headers(target)


def test_local_target_never_carries_the_header(monkeypatch):
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    target = resolve_target(where="local")
    assert target.project_id is None
    assert target_auth_headers(target) == {}


def test_router_generate_headers_never_carry_the_project(monkeypatch):
    from comfy_cli.command.generate import client as generate_client

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    monkeypatch.setattr(cloud_project, "_flag_value", "p-flag")
    assert HEADER not in generate_client._auth_headers("comfyui-key")


def test_flag_reaches_the_cloud_request(monkeypatch, signed_in):
    import comfy_cli.http as http_mod
    from comfy_cli.command import jobs as jobs_mod

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    monkeypatch.setattr(jobs_mod, "cloud_preflight_or_exit", lambda: None)
    sent: list[dict] = []

    class _Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _open(req, timeout=None):
        sent.append({k.lower(): v for k, v in req.header_items()})
        return _Resp(b'{"status":"cancelling"}')

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", _open)
    result = CliRunner().invoke(jobs_mod.app, ["cancel", "job-1", "--where", "cloud", "--cloud-project", "p-flag"])
    assert result.exit_code == 0, result.output
    assert sent[0]["x-comfy-project-id"] == "p-flag"


def test_watcher_is_started_with_the_runs_project(monkeypatch):
    from comfy_cli.command.run import watcher

    monkeypatch.delenv("COMFY_NO_WATCH", raising=False)
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    argvs: list[list[str]] = []
    monkeypatch.setattr(watcher.subprocess, "Popen", lambda argv, **kw: argvs.append(argv))
    assert watcher._spawn_watcher("job-1", where="cloud")
    assert watcher._spawn_watcher("job-2", where="local")
    assert argvs[0][-2:] == ["--cloud-project", "p-env"]
    assert "--cloud-project" not in argvs[1]


# --- refusal mapping ----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "refused"),
    [
        (404, "not_found", True),
        (404, "NOT_FOUND", False),  # a missing job, not the project check
        (403, "permission_denied", True),
        (403, "project_frozen", True),
        (403, "projects_not_available", True),
        (400, "project_id_invalid", True),
        (400, "not_found", False),
        (500, "not_found", False),
    ],
)
def test_refusal_recognises_only_project_codes(status, code, refused):
    assert (cloud_project.refusal(status, json.dumps({"code": code, "message": "m"})) is not None) is refused


@pytest.mark.parametrize("body", ["", "not json", "[]", '{"code": []}'])
def test_refusal_ignores_bodies_it_cannot_read(body):
    assert cloud_project.refusal(404, body) is None


def _cancel(monkeypatch, err: urllib.error.HTTPError, *extra: str) -> dict:
    import comfy_cli.http as http_mod
    from comfy_cli.command import jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "cloud_preflight_or_exit", lambda: None)

    def _open(req, timeout=None):
        raise err

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", _open)
    from comfy_cli.cmdline import app

    result = CliRunner().invoke(app, ["--json", "jobs", "cancel", "job-1", "--where", "cloud", *extra])
    assert result.exit_code == 1, result.output
    return _last_envelope(result.output)["error"]


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (404, {"code": "not_found", "message": "Not found"}, "not_found"),
        (403, {"code": "permission_denied", "message": "You do not have permission to do this"}, "permission_denied"),
        (
            400,
            {"code": "project_id_invalid", "message": "The project id is malformed or conflicting"},
            "project_id_invalid",
        ),
    ],
)
def test_refused_project_maps_to_cloud_project_refused(monkeypatch, signed_in, status, body, reason):
    error = _cancel(monkeypatch, _http_error(status, body), "--cloud-project", "p-x")
    assert error["code"] == "cloud_project_refused"
    assert error["details"]["cloud_project"] == "p-x"
    assert error["details"]["reason"] == reason
    assert "comfy cloud project clear" in error["hint"]


def test_without_a_project_the_same_answers_keep_their_old_codes(monkeypatch, signed_in):
    assert _cancel(monkeypatch, _http_error(404, {"code": "not_found"}))["code"] == "prompt_not_found"
    assert _cancel(monkeypatch, _http_error(403, {"code": "permission_denied"}))["code"] == "cloud_unauthorized"


def test_a_missing_job_in_a_project_is_still_prompt_not_found(monkeypatch, signed_in):
    error = _cancel(monkeypatch, _http_error(404, {"code": "NOT_FOUND"}), "--cloud-project", "p-x")
    assert error["code"] == "prompt_not_found"


def test_client_raises_cloud_project_refused_only_for_a_selected_project(monkeypatch):
    from comfy_cli import comfy_client
    from comfy_cli.target import Target

    def _open(req, timeout=None):
        raise _http_error(404, {"code": "not_found", "message": "Not found"})

    monkeypatch.setattr(comfy_client._OPENER, "open", _open)
    base = {"kind": "cloud", "base_url": "https://cloud.comfy.org", "path_prefix": "/api", "jobs_path": "jobs"}

    with pytest.raises(comfy_client.CloudProjectRefused) as raised:
        comfy_client.Client(Target(**base, api_key="k", project_id="p-x")).get_job_status("job-1")
    assert (raised.value.project_id, raised.value.reason) == ("p-x", "not_found")
    # Without a project a 404 is still "no such job".
    assert comfy_client.Client(Target(**base, api_key="k")).get_job_status("job-1") is None


def test_unhandled_client_refusal_is_an_envelope_not_a_traceback(monkeypatch, signed_in):
    from comfy_cli import comfy_client
    from comfy_cli.cmdline import app
    from comfy_cli.command import jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "cloud_preflight_or_exit", lambda: None)

    def _open(req, timeout=None):
        raise _http_error(403, {"code": "project_frozen", "message": "This project is frozen and takes no changes"})

    monkeypatch.setattr(comfy_client._OPENER, "open", _open)
    result = CliRunner().invoke(app, ["--json", "jobs", "ls", "--where", "cloud", "--cloud-project", "p-x"])
    assert result.exit_code == 1, result.output
    error = _last_envelope(result.output)["error"]
    assert error["code"] == "cloud_project_refused"
    assert error["details"] == {"status": 403, "cloud_project": "p-x", "reason": "project_frozen"}
    assert "Traceback" not in result.output
