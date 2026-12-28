"""Cloud project selection: precedence, header gating and refusal mapping (ADR-PROJECT-SELECTION-0021)."""

from __future__ import annotations

import io
import json
import pathlib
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


@pytest.mark.parametrize("bad", ["", "  ", "p 1", "p-1\r\nX-Evil: 1", "x" * 129, "a%b", "%(user_id)s", "p-é"])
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
    assert "1-128 visible ASCII characters" in result.output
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
    assert watcher._spawn_watcher("job-1", where="cloud", project_id="p-submitted")
    assert watcher._spawn_watcher("job-2", where="local")
    assert watcher._spawn_watcher("job-3", where="cloud")
    assert argvs[0][-2:] == ["--cloud-project", "p-submitted"]
    assert "--cloud-project" not in argvs[1] and "--cloud-project-none" not in argvs[1]
    assert argvs[2][-1] == "--cloud-project-none" and "--cloud-project" not in argvs[2]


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


# --- review fixes ----------------------------------------------------------------


@pytest.mark.parametrize("bad", ["a%b", "%(user_id)s", "p-\u00e9"])
def test_a_bad_env_value_is_a_usage_error_naming_the_variable(monkeypatch, bad):
    import typer

    monkeypatch.setenv(cloud_project.ENV_VAR, bad)
    with pytest.raises(typer.BadParameter) as raised:
        cloud_project.resolve()
    assert cloud_project.ENV_VAR in raised.value.format_message() or raised.value.param_hint == cloud_project.ENV_VAR


def test_a_bad_env_value_fails_the_command_without_a_traceback(monkeypatch, signed_in):
    from comfy_cli.cmdline import app

    monkeypatch.setenv(cloud_project.ENV_VAR, "a%b")
    result = CliRunner().invoke(app, ["--json", "cloud", "whoami"])
    assert result.exit_code == 2, result.output
    assert cloud_project.ENV_VAR in result.output
    assert "Traceback" not in result.output


def test_a_saved_value_with_percent_is_read_raw_and_refused(monkeypatch):
    import typer

    # A hand-edited config: written raw so the interpolating parser does not reject it.
    manager = ConfigManager()
    manager.config.set("DEFAULT", cloud_project.CONFIG_KEY, "%(user_id)s")
    assert cloud_project.saved_project_id() == "%(user_id)s"
    with pytest.raises(typer.BadParameter) as raised:
        cloud_project.resolve()
    assert "saved default" in str(raised.value.param_hint)


def test_a_second_invocation_does_not_inherit_the_flag(monkeypatch, signed_in):
    import comfy_cli.http as http_mod
    from comfy_cli.cmdline import app
    from comfy_cli.command import jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "cloud_preflight_or_exit", lambda: None)

    class _Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", lambda req, timeout=None: _Resp(b"{}"))
    runner = CliRunner()
    first = runner.invoke(app, ["--json", "jobs", "cancel", "job-1", "--where", "cloud", "--cloud-project", "p-flag"])
    assert first.exit_code == 0, first.output
    second = runner.invoke(app, ["--json", "cloud", "whoami"])
    assert second.exit_code == 0, second.output
    assert _last_envelope(second.output)["data"]["cloud_project_id"] is None


def test_a_local_error_is_never_a_project_refusal(monkeypatch):
    from comfy_cli.command import _cloud_errors

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")
    body = json.dumps({"code": "not_found", "message": "Not found"})
    assert _cloud_errors.project_refusal_error(404, body, {}, is_cloud=False) is None
    assert _cloud_errors.project_refusal_error(404, body, {}, is_cloud=True)["code"] == "cloud_project_refused"

    emitted: list[dict] = []

    class _Renderer:
        def error(self, **kw):
            emitted.append(kw)

    _cloud_errors.emit_status_error(
        _Renderer(),
        status=404,
        retry_after=None,
        operation="get",
        message="m",
        hint=None,
        details={"body": body},
        is_cloud=False,
    )
    assert emitted[0]["code"] == "cloud_http_error"


def test_a_missing_job_in_a_project_keeps_its_ordinary_code_in_the_client(monkeypatch):
    from comfy_cli import comfy_client
    from comfy_cli.target import Target

    def _open(req, timeout=None):
        raise _http_error(404, {"code": "NOT_FOUND", "message": "Job not found"})

    monkeypatch.setattr(comfy_client._OPENER, "open", _open)
    target = Target(
        kind="cloud",
        base_url="https://cloud.comfy.org",
        path_prefix="/api",
        jobs_path="jobs",
        api_key="k",
        project_id="p-x",
    )
    assert comfy_client.Client(target).get_job_status("job-1") is None


def test_permission_denied_hint_names_project_or_workspace_role(monkeypatch, signed_in):
    error = _cancel(monkeypatch, _http_error(403, {"code": "permission_denied"}), "--cloud-project", "p-x")
    assert "project or in the workspace" in error["hint"]


def _cloud_target(**kw):
    from comfy_cli.target import Target

    return Target(kind="cloud", base_url="https://cloud.comfy.org", path_prefix="/api", api_key="k", **kw)


class _Renderer:
    def __init__(self):
        self.errors: list[dict] = []

    def error(self, code, message, **kw):
        self.errors.append({"code": code, "message": message, **kw})


_REFUSED_404 = {"code": "not_found", "message": "Not found"}


def test_folder_check_does_not_read_a_project_refusal_as_an_empty_folder(monkeypatch):
    from comfy_cli.command import workflow as workflow_mod

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")

    def _raise(*a, **kw):
        raise _http_error(404, _REFUSED_404)

    monkeypatch.setattr(workflow_mod, "_http_request", _raise)
    with pytest.raises(urllib.error.HTTPError) as raised:
        workflow_mod._cloud_folder_is_empty(_cloud_target(), "folder")
    # The body is still there for the save path's error mapping.
    assert json.loads(raised.value.read()) == _REFUSED_404

    monkeypatch.delenv(cloud_project.ENV_VAR)
    assert workflow_mod._cloud_folder_is_empty(_cloud_target(), "folder") is True


def test_replace_read_reports_a_project_refusal_not_a_missing_file(monkeypatch):
    import typer

    from comfy_cli.command import workflow as workflow_mod

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")

    def _raise(*a, **kw):
        raise _http_error(404, _REFUSED_404)

    monkeypatch.setattr(workflow_mod, "_userdata_request", _raise)
    renderer = _Renderer()
    with pytest.raises(typer.Exit):
        workflow_mod._cloud_replace_save(
            renderer,
            _cloud_target(),
            path=pathlib.Path("wf.json"),
            text="{}",
            key="f.json",
            expected_sha256=None,
            name_ignored=False,
            description=None,
            deployment=None,
            workflow_links=False,
        )
    assert renderer.errors[0]["code"] == "cloud_project_refused"


def test_assets_ensure_reports_a_project_refusal_before_suggesting_hashes(monkeypatch, signed_in):
    from comfy_cli.cmdline import app
    from comfy_cli.command import assets_library

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")

    def _raise(*a, **kw):
        raise _http_error(404, _REFUSED_404)

    monkeypatch.setattr(assets_library, "http_request", _raise)
    monkeypatch.setattr(
        assets_library, "_near_hash_suggestions", lambda *a: pytest.fail("no suggestion lookup for a refusal")
    )
    result = CliRunner().invoke(app, ["--json", "assets", "library", "ensure", "--hash", "abc", "--where", "cloud"])
    assert result.exit_code == 1, result.output
    assert _last_envelope(result.output)["error"]["code"] == "cloud_project_refused"


# Longer than the 1000-character `details.body` cap: detection must see the whole body.
_LONG_REFUSED_404 = {"code": "not_found", "message": "x" * 1200}


@pytest.mark.parametrize("refusal", [_REFUSED_404, _LONG_REFUSED_404])
def test_upload_complete_reports_a_project_refusal_not_an_expired_session(monkeypatch, refusal):
    import typer

    from comfy_cli.command import assets_library

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")

    def _raise(*a, **kw):
        raise _http_error(404, refusal)

    monkeypatch.setattr(assets_library, "_send", _raise)
    renderer = _Renderer()
    with pytest.raises(typer.Exit):
        assets_library._complete_upload(renderer, _cloud_target(), None, "u-1", {}, resumable=True)
    assert renderer.errors[0]["code"] == "cloud_project_refused"


def test_asset_call_reports_a_long_project_refusal(monkeypatch):
    from comfy_cli.command import assets_library

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")
    renderer = _Renderer()
    assets_library._http_failure(renderer, _http_error(404, _LONG_REFUSED_404), "start")
    assert renderer.errors[0]["code"] == "cloud_project_refused"


def test_workflow_call_reports_a_long_project_refusal(monkeypatch):
    from comfy_cli.command import cloud_http

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-x")
    renderer = _Renderer()
    cloud_http.handle_cloud_http_error(renderer, _http_error(404, _LONG_REFUSED_404), operation="get", is_cloud=True)
    assert renderer.errors[0]["code"] == "cloud_project_refused"


def test_an_empty_flag_falls_back_to_the_env_value(monkeypatch):
    import click

    ctx = click.Context(click.Command("x"))
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    assert cloud_project._remember_flag(ctx, "") is None
    assert cloud_project._remember_flag(ctx, "  ") is None
    assert cloud_project.resolve() == ("p-env", "env")


@pytest.mark.parametrize("command", [["use", "p-new"], ["clear"]])
def test_a_bad_env_value_fails_use_and_clear_before_the_write(monkeypatch, command):
    from comfy_cli.cloud.command import app as cloud_app

    ConfigManager().set(cloud_project.CONFIG_KEY, "p-old")
    monkeypatch.setenv(cloud_project.ENV_VAR, "a%b")
    result = CliRunner().invoke(cloud_app, ["project", *command])
    assert result.exit_code == 2, result.output
    assert cloud_project.saved_project_id() == "p-old"


def test_an_unreadable_config_is_a_usage_error_not_the_default_project(monkeypatch):
    import typer

    import comfy_cli.config_manager as config_manager

    def _broken():
        raise RuntimeError("bad config")

    monkeypatch.setattr(config_manager, "ConfigManager", _broken)
    with pytest.raises(typer.BadParameter):
        cloud_project.resolve()


def test_the_refusal_message_is_redacted():
    body = json.dumps({"code": "not_found", "message": "no project for Bearer secret-token"})
    assert cloud_project.refusal(404, body) == ("not_found", "no project for Bearer ***")


def test_the_watcher_keeps_a_refused_project_non_terminal():
    from comfy_cli import jobs_state
    from comfy_cli.comfy_client import CloudProjectRefused
    from comfy_cli.command import job_watcher

    class _Client:
        def get_job_status(self, prompt_id):
            raise CloudProjectRefused(
                404, "Not Found", project_id="p-x", reason="not_found", server_message="Not found"
            )

    state = jobs_state.new(prompt_id="pid", client_id="c", workflow="w", where="cloud")
    assert job_watcher._poll_cloud_once(state, client=_Client()) is False
    assert state.status not in jobs_state.TERMINAL_STATUSES
    assert state.error["code"] == "cloud_project_refused"
    assert state.error["details"] == {"status": 404, "prompt_id": "pid", "cloud_project": "p-x", "reason": "not_found"}


def test_a_model_import_refusal_names_the_project(monkeypatch):
    from comfy_cli.command import assets_library

    monkeypatch.setattr(cloud_project, "_flag_value", "p-x")
    errors: list[dict] = []

    class _Renderer:
        def error(self, **kw):
            errors.append(kw)

    e = _http_error(403, {"code": "permission_denied", "message": "Forbidden"})
    assets_library._import_refusal(_Renderer(), e, lambda s: s, "u", "checkpoints", None)
    assert errors[0]["code"] == "cloud_project_refused"


# --- hardening ---------------------------------------------------------------


def _download_piped(monkeypatch, tmp_path, urls: list[str]) -> list[dict]:
    """Run ``comfy download`` on a piped ``run --wait`` envelope; return each fetch's headers."""
    from comfy_cli.command import transfer
    from comfy_cli.target import Target

    target = Target(
        kind="cloud",
        base_url="https://cloud.comfy.org",
        path_prefix="/api",
        history_path="history_v2",
        jobs_path="jobs",
        api_key="secret",
        project_id="p-x",
    )
    fetched: list[dict] = []

    class _Resp(io.BytesIO):
        headers: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _open(req, timeout=None):
        fetched.append({k.lower(): v for k, v in req.header_items()})
        return _Resp(b"png")

    envelope = {"ok": True, "command": "run", "data": {"prompt_id": "pid-12345678", "outputs": urls}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(envelope)))
    monkeypatch.setattr(transfer, "resolve_target", lambda **kw: target)
    monkeypatch.setattr(transfer._DOWNLOAD_OPENER, "open", _open)
    transfer.execute_download(None, out_dir=str(tmp_path))
    return fetched


@pytest.mark.parametrize(
    "url",
    [
        "https://attacker.example/x.png",
        "http://cloud.comfy.org/api/view?filename=a.png",
        "https://cloud.comfy.org:8443/api/view?filename=a.png",
        "https://cloud.comfy.org.attacker.example/api/view?filename=a.png",
    ],
)
def test_download_sends_no_credential_or_project_to_another_origin(monkeypatch, tmp_path, url):
    [headers] = _download_piped(monkeypatch, tmp_path, [url])
    assert not {"authorization", "x-api-key", "x-comfy-project-id"} & set(headers)


@pytest.mark.parametrize(
    "url", ["https://cloud.comfy.org/api/view?filename=a.png", "https://CLOUD.comfy.org:443/api/view?filename=a.png"]
)
def test_download_sends_the_credential_and_project_to_the_cloud_origin(monkeypatch, tmp_path, url):
    [headers] = _download_piped(monkeypatch, tmp_path, [url])
    assert headers["x-api-key"] == "secret"
    assert headers["x-comfy-project-id"] == "p-x"


def test_cloud_status_does_not_resolve_the_project(monkeypatch, signed_in):
    import urllib.error

    from comfy_cli.cloud import command as cloud_command
    from comfy_cli.cmdline import app

    monkeypatch.setenv(cloud_project.ENV_VAR, "a%b")
    targets: list = []

    def _billing_get(url, target):
        targets.append(target)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(cloud_command, "_billing_get", _billing_get)
    result = CliRunner().invoke(app, ["--json", "cloud", "status"])
    assert result.exit_code == 1, result.output
    assert _last_envelope(result.output)["error"]["code"] == "cloud_billing_unavailable"
    assert targets[0].project_id is None


@pytest.mark.parametrize(
    ("source", "recovery"),
    [("env", f"unset `{cloud_project.ENV_VAR}`"), ("config", "comfy cloud project clear")],
)
def test_a_bad_stored_project_says_how_to_recover(monkeypatch, signed_in, source, recovery):
    from comfy_cli.cmdline import app

    if source == "env":
        monkeypatch.setenv(cloud_project.ENV_VAR, "a%b")
    else:
        # A hand-edited config: valid interpolation syntax, so the parser accepts the write.
        ConfigManager().config.set("DEFAULT", cloud_project.CONFIG_KEY, "%(user_id)s")
    result = CliRunner().invoke(app, ["--json", "cloud", "whoami"])
    assert result.exit_code == 2, result.output
    error = _last_envelope(result.stdout)["error"]
    assert error["code"] == "usage_error"
    assert recovery in error["hint"]
    assert recovery in error["message"]


def test_a_refusal_after_submit_keeps_the_project_in_the_hint():
    from comfy_cli.command._cloud_errors import cloud_project_refused_error

    error = cloud_project_refused_error("p x", "not_found", "", {}, submitted_prompt_id="pid")
    assert "comfy jobs status pid --where cloud --cloud-project 'p x'" in error["hint"]
    assert "drop `--cloud-project`" not in error["hint"]
    assert "comfy cloud project clear" not in error["hint"]


def test_the_watcher_refusal_hint_follows_the_submitted_job():
    from comfy_cli import jobs_state
    from comfy_cli.comfy_client import CloudProjectRefused
    from comfy_cli.command import job_watcher

    class _Client:
        def get_job_status(self, prompt_id):
            raise CloudProjectRefused(403, "Forbidden", project_id="p-x", reason="permission_denied", server_message="")

    state = jobs_state.new(prompt_id="pid", client_id="c", workflow="w", where="cloud")
    job_watcher._poll_cloud_once(state, client=_Client())
    assert "--cloud-project p-x" in state.error["hint"]
    assert "drop `--cloud-project`" not in state.error["hint"]


def test_the_flag_is_cleared_when_its_command_ends(monkeypatch, signed_in):
    import comfy_cli.http as http_mod
    from comfy_cli.command import jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "cloud_preflight_or_exit", lambda: None)

    class _Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", lambda req, timeout=None: _Resp(b"{}"))
    # Invoked below the root command, which is how an in-process caller reaches it.
    result = CliRunner().invoke(jobs_mod.app, ["cancel", "job-1", "--where", "cloud", "--cloud-project", "p-flag"])
    assert result.exit_code == 0, result.output
    assert cloud_project._flag_value is None
    assert cloud_project.resolve() == (None, None)


def test_the_shared_error_mappers_require_is_cloud():
    from comfy_cli.command import _cloud_errors, cloud_http

    with pytest.raises(TypeError):
        _cloud_errors.emit_status_error(
            object(), status=404, retry_after=None, operation="get", message="m", hint=None, details={}
        )
    with pytest.raises(TypeError):
        cloud_http.handle_cloud_http_error(object(), _http_error(404, {}), operation="get")


# --- review follow-ups ---------------------------------------------------------

# The secret is JSON-escaped in the raw body, so only a pass over the decoded message finds it.
_ESCAPED_SECRET_BODY = b'{"code": "permission_denied", "message": "denied for sig=abc\\u0031\\u00323"}'


def _hide(text: str) -> str:
    return text.replace("abc123", "***")


def _raw_http_error(status: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://cloud.comfy.org/api/x", status, "err", {}, io.BytesIO(body))


def test_an_import_start_refusal_applies_the_callers_redactor_to_the_decoded_message(monkeypatch):
    from comfy_cli.command import assets_library

    monkeypatch.setattr(cloud_project, "_flag_value", "p-x")
    renderer = _Renderer()
    e = _raw_http_error(403, _ESCAPED_SECRET_BODY)
    assets_library._import_refusal(renderer, e, _hide, "u", "checkpoints", None)
    [error] = renderer.errors
    assert error["code"] == "cloud_project_refused"
    assert "abc123" not in error["message"] and "sig=***" in error["message"]


def test_a_task_poll_refusal_applies_the_callers_redactor_to_the_decoded_message(monkeypatch):
    import typer

    from comfy_cli.command import assets_library

    monkeypatch.setattr(cloud_project, "_flag_value", "p-x")

    def _send(target, sign_in, url, **kw):
        raise _raw_http_error(403, _ESCAPED_SECRET_BODY)

    monkeypatch.setattr(assets_library, "_send", _send)
    renderer = _Renderer()
    with pytest.raises(typer.Exit):
        assets_library._wait_for_task(renderer, _cloud_target(), "task-1", reporter=object(), redact=_hide)
    [error] = renderer.errors
    assert error["code"] == "cloud_project_refused"
    assert "abc123" not in error["message"] and "sig=***" in error["message"]


def test_a_refusal_from_the_progress_probe_ends_the_wait_instead_of_timing_out(monkeypatch):
    from comfy_cli import comfy_client
    from comfy_cli.comfy_client import CloudProjectRefused
    from comfy_cli.target import Target

    class _Resp(io.BytesIO):
        status = 200
        headers: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _open(req, timeout=None):
        if "/jobs/" in req.full_url:
            raise _http_error(403, {"code": "permission_denied", "message": "no"})
        return _Resp(b"{}")  # history: not done yet

    monkeypatch.setattr(comfy_client._OPENER, "open", _open)
    monkeypatch.setattr(comfy_client.time, "sleep", lambda s: None)
    target = Target(
        kind="cloud",
        base_url="https://cloud.comfy.org",
        path_prefix="/api",
        history_path="history_v2",
        jobs_path="jobs",
        api_key="k",
        project_id="p-x",
    )
    client = comfy_client.Client(target)
    with pytest.raises(CloudProjectRefused) as raised:
        client.wait_for_completion(
            "job-1", timeout=0.0, poll_interval=0.0, progress_probe=lambda: client.get_job_status("job-1")
        )
    assert raised.value.reason == "permission_denied"


def test_a_flaky_progress_probe_is_still_tolerated(monkeypatch):
    from comfy_cli import comfy_client
    from comfy_cli.target import Target

    class _Resp(io.BytesIO):
        status = 200
        headers: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(comfy_client._OPENER, "open", lambda req, timeout=None: _Resp(b"{}"))
    monkeypatch.setattr(comfy_client.time, "sleep", lambda s: None)
    target = Target(kind="cloud", base_url="https://cloud.comfy.org", path_prefix="/api", api_key="k")

    def _probe():
        raise RuntimeError("blip")

    with pytest.raises(TimeoutError):
        comfy_client.Client(target).wait_for_completion("job-1", timeout=0.0, poll_interval=0.0, progress_probe=_probe)


def test_a_watcher_for_a_default_project_run_ignores_env_and_saved_projects(monkeypatch):
    import click

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    ConfigManager().set(cloud_project.CONFIG_KEY, "p-saved")
    ctx = click.Context(click.Command("x"))
    with ctx:
        cloud_project._remember_force_default(ctx, True)
        assert cloud_project.resolve() == (None, None)
    assert cloud_project._force_default is False
    assert cloud_project.resolve() == ("p-env", "env")


def test_the_watcher_command_accepts_the_no_project_marker(monkeypatch):
    from comfy_cli.command import job_watcher

    seen: list = []
    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    monkeypatch.setattr(job_watcher.jobs_state, "read", lambda pid: seen.append(cloud_project.resolve()))
    result = CliRunner().invoke(job_watcher.app, ["job-1", "--where", "cloud", "--cloud-project-none"])
    assert result.exit_code == 0, result.output
    assert seen == [(None, None)]


def test_assets_ls_never_sends_the_project_across_a_redirect(monkeypatch):
    import http.server
    import threading

    from comfy_cli.command import assets_library
    from comfy_cli.output.renderer import reset_renderer_for_testing
    from comfy_cli.target import Target

    seen: list[tuple] = []
    sent: list[tuple] = []

    class Elsewhere(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.headers.get("X-API-Key"), self.headers.get("X-Comfy-Project-ID")))
            body = b'{"assets": [], "has_more": false}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    other = http.server.HTTPServer(("127.0.0.1", 0), Elsewhere)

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
    for server in (other, cloud):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    target = Target(kind="cloud", base_url=f"http://127.0.0.1:{cloud.server_port}", path_prefix="/api", api_key="k")
    monkeypatch.setattr(
        "comfy_cli.target.resolve_target", lambda **kw: Target(**{**target.__dict__, "project_id": "p-x"})
    )
    try:
        reset_renderer_for_testing()
        result = CliRunner().invoke(assets_library.app, ["ls", "--where", "cloud", "--cloud-project", "p-x"])
        assert result.exit_code == 0, result.output
    finally:
        for server in (other, cloud):
            server.shutdown()
            server.server_close()
        reset_renderer_for_testing()
    assert sent == [("k", "p-x")]
    assert seen == [(None, None)]


def test_a_rate_limited_answer_is_not_peeked_for_a_project_refusal(monkeypatch):
    from comfy_cli.command import _cloud_errors

    monkeypatch.setattr(cloud_project, "_flag_value", "p-x")
    e = _http_error(429, {"code": "permission_denied"})
    refused, returned = _cloud_errors.peek_project_refusal(e, {}, is_cloud=True)
    assert refused is None
    assert returned is e
    assert e.fp.tell() == 0  # the body stream was not read


# --- review round three ------------------------------------------------------


def test_a_fresh_catalog_cache_from_another_project_does_not_answer(monkeypatch):
    from comfy_cli.comfy_client import CloudProjectRefused
    from comfy_cli.cql import engine, loader
    from comfy_cli.target import Target

    base = dict(kind="cloud", base_url="https://cloud.comfy.org", path_prefix="/api", api_key="k")
    current: dict = {"target": Target(**base)}
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: current["target"])
    monkeypatch.delenv("COMFY_OBJECT_INFO_FILE", raising=False)
    monkeypatch.setenv("COMFY_OBJECT_INFO_TTL", "600")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(engine._opener, "open", lambda req, timeout=None: _Resp(b'{"KSampler": {}}'))
    assert loader.resilient_load_object_info(mode="cloud") == {"KSampler": {}}  # cached for the default project

    current["target"] = Target(**base, project_id="p-refused")

    def _refuse(req, timeout=None):
        raise _http_error(404, {"code": "not_found", "message": "Not found"})

    monkeypatch.setattr(engine._opener, "open", _refuse)
    with pytest.raises(CloudProjectRefused):
        loader.resilient_load_object_info(mode="cloud")


@pytest.mark.parametrize("ui_format", [True, False])
def test_run_reports_a_refused_catalog_fetch_as_a_project_refusal(monkeypatch, tmp_path, capsys, signed_in, ui_format):
    import typer

    from comfy_cli.comfy_client import CloudProjectRefused
    from comfy_cli.command import run as run_mod
    from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

    refused = CloudProjectRefused(404, "Not Found", project_id="p-x", reason="not_found", server_message="Not found")

    def _raise(**kw):
        raise refused

    monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", _raise)
    monkeypatch.setattr("comfy_cli.cql.engine._load_from_target", _raise)
    graph = (
        {"nodes": [{"id": 1, "type": "KSampler", "mode": 0, "widgets_values": []}], "links": []}
        if ui_format
        else {"1": {"class_type": "KSampler", "inputs": {}}}
    )
    wf = tmp_path / "wf.json"
    wf.write_text(json.dumps(graph))
    reset_renderer_for_testing()
    set_renderer(Renderer(mode=OutputMode.JSON, command="run"))
    try:
        with pytest.raises(typer.Exit):
            run_mod.execute_cloud(str(wf))
    finally:
        reset_renderer_for_testing()
    error = _last_envelope(capsys.readouterr().out)["error"]
    assert error["code"] == "cloud_project_refused", error
    assert error["details"] == {
        "status": 404,
        "operation": "object_info",
        "cloud_project": "p-x",
        "reason": "not_found",
    }


def test_a_parse_failure_after_the_flag_does_not_leave_it_set(monkeypatch, signed_in):
    from comfy_cli.command import jobs as jobs_mod

    # The job id is missing, so parsing fails after `--cloud-project` was read.
    result = CliRunner().invoke(jobs_mod.app, ["cancel", "--where", "cloud", "--cloud-project", "p-flag"])
    assert result.exit_code == 2, result.output
    assert cloud_project._flag_value is None
    assert cloud_project.resolve() == (None, None)


def test_a_parse_failure_after_the_no_project_marker_does_not_leave_it_set(monkeypatch):
    from comfy_cli.cmdline import app

    monkeypatch.setenv(cloud_project.ENV_VAR, "p-env")
    # `--where` is required, so parsing fails after the marker was read.
    result = CliRunner().invoke(app, ["_watch", "_watch-job", "job-1", "--cloud-project-none"])
    assert result.exit_code == 2, result.output
    assert cloud_project._force_default is False
    assert cloud_project.resolve() == ("p-env", "env")


def _redirect_servers(first_hop_status: int, same_origin: bool):
    """A Cloud server that redirects /api/x once, and where the redirect lands; both record the auth headers."""
    import http.server
    import threading

    seen: list[tuple] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("X-API-Key"), self.headers.get("X-Comfy-Project-ID")))
            if self.path == "/api/x":
                self.send_response(first_hop_status)
                self.send_header("Location", f"http://127.0.0.1:{landing.server_port}/api/x/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    cloud = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    landing = cloud if same_origin else http.server.HTTPServer(("127.0.0.1", 0), Handler)
    servers = {cloud, landing}
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return cloud, servers, seen


@pytest.mark.parametrize(("same_origin", "expected"), [(True, ("k", "p-x")), (False, (None, None))])
def test_http_request_keeps_auth_only_on_a_same_origin_redirect(same_origin, expected):
    from comfy_cli.command import cloud_http
    from comfy_cli.target import Target

    cloud, servers, seen = _redirect_servers(307, same_origin)
    try:
        target = Target(
            kind="cloud",
            base_url=f"http://127.0.0.1:{cloud.server_port}",
            path_prefix="/api",
            api_key="k",
            project_id="p-x",
        )
        assert cloud_http.http_request(target.url("x"), target) == (200, {})
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    assert seen[0] == ("/api/x", "k", "p-x")
    assert seen[1] == ("/api/x/", *expected)


def test_the_post_submit_hint_quotes_the_prompt_id():
    from comfy_cli.command._cloud_errors import cloud_project_refused_error

    error = cloud_project_refused_error("p-x", "not_found", "", {}, submitted_prompt_id="id; rm -rf ~")
    assert "comfy jobs status 'id; rm -rf ~' --where cloud --cloud-project p-x" in error["hint"]


def test_the_discover_hint_is_safe_after_a_submit():
    from comfy_cli import error_codes

    hint = error_codes.get("cloud_project_refused").hint
    assert "If a job was already submitted, keep the project" in hint
    assert "comfy jobs status <prompt_id> --where cloud --cloud-project <id>" in hint
    assert hint.index("keep the project") < hint.index("drop `--cloud-project`")


def test_an_api_format_print_prompt_preview_survives_a_refused_catalog(monkeypatch, tmp_path, capsys, signed_in):
    from comfy_cli.comfy_client import CloudProjectRefused
    from comfy_cli.command import run as run_mod
    from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

    def _raise(**kw):
        raise CloudProjectRefused(404, "Not Found", project_id="p-x", reason="not_found", server_message="Not found")

    monkeypatch.setattr("comfy_cli.cql.engine._load_from_target", _raise)
    wf = tmp_path / "wf.json"
    wf.write_text(json.dumps({"1": {"class_type": "KSampler", "inputs": {}}}))
    reset_renderer_for_testing()
    set_renderer(Renderer(mode=OutputMode.JSON, command="run"))
    try:
        run_mod.execute_cloud(str(wf), print_prompt=True)
    finally:
        reset_renderer_for_testing()
    envelope = _last_envelope(capsys.readouterr().out)
    assert envelope["ok"] is True, envelope


@pytest.mark.parametrize(
    ("url", "base", "same"),
    [
        ("https://cloud.example.com:0/x", "https://cloud.example.com", False),
        ("https://cloud.example.com/x", "https://cloud.example.com:0", False),
        ("https://cloud.example.com:443/x", "https://cloud.example.com", True),
        ("http://cloud.example.com:80/x", "http://cloud.example.com", True),
    ],
)
def test_same_origin_treats_an_explicit_port_zero_as_its_own_port(url, base, same):
    from comfy_cli.http import same_origin

    assert same_origin(url, base) is same
