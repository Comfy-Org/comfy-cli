"""CLI-level deployment-target parsing, refusal details, and Ignore-command contracts."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from comfy_cli import cmdline
from comfy_cli import where as where_module


@pytest.fixture(autouse=True)
def _no_network_and_clean_where(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Every refusal and offline Ignore check in this module must make zero HTTP requests."""
    monkeypatch.delenv("COMFY_WHERE", raising=False)
    monkeypatch.setenv("COMFY_SECRETS_PATH", str(tmp_path / "secrets.json"))

    def _forbidden(*args: Any, **kwargs: Any):
        pytest.fail(f"unexpected network request during refusal/ignore test: args={args!r}")

    monkeypatch.setattr(urllib.request, "urlopen", _forbidden)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _forbidden)
    where_module.set_global_flag(None)
    yield
    where_module.set_global_flag(None)


def _invoke_json(argv: list[str], *, env: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    run_env = {"NO_COLOR": "1", "COMFY_OUTPUT": "json", "AI_AGENT": "1"}
    if env:
        run_env.update(env)
    result = CliRunner().invoke(cmdline.app, argv, env=run_env)
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        f"unexpected uncaught exception: {result.exception!r}\nstdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
    assert (result.stdout or "").strip(), (
        f"expected JSON envelope on stdout (rc={result.exit_code}, stderr={result.stderr!r}, exc={result.exception!r})"
    )
    return result.exit_code, json.loads(result.stdout)


def _assert_refusal_envelope(
    envelope: dict[str, Any],
    *,
    code: str,
    command: str,
    target: str,
    source: str,
    supported: list[str] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    assert envelope["schema"] == "envelope/1"
    assert envelope["ok"] is False
    assert envelope["where"] is None
    err = envelope["error"]
    assert err["code"] == code
    assert err["hint"]
    details = err["details"]
    assert isinstance(details, dict)
    assert details["command"] == command
    assert details["target"] == target
    assert details["requested_target"] == target
    assert details["source"] == source
    assert details["phase"] == "preflight"
    assert details["validation_phase"] == "preflight"
    assert details["catalog"] == {"release_id": None, "coverage": "unavailable"}
    if supported is not None:
        assert details["supported"] == supported
    if reason is not None:
        assert details["reason"] == reason
    return err


class TestPermanentRefuseCommands:
    """`system-stats` and `free` cannot serve a deployment and point to `comfy deploy status`."""

    @pytest.mark.parametrize("cmd", ["system-stats", "free"])
    def test_refuses_deployment_from_env_matching_design_contract(self, cmd: str) -> None:
        rc, env = _invoke_json(["--json", cmd], env={"COMFY_WHERE": "deployment:dep-demo-001"})
        assert rc == 1
        err = _assert_refusal_envelope(
            env,
            code="where_unsupported",
            command=cmd,
            target="deployment:dep-demo-001",
            source="env",
            supported=["local", "cloud"],
        )
        assert "no single machine" in err["message"]
        assert err["hint"] == "use `comfy deploy status dep-demo-001` for deployment health"
        assert "reason" not in err["details"]

    @pytest.mark.parametrize(
        ("source_kind", "expected_source"),
        [
            ("command_flag", "flag"),
            ("global_flag", "global_flag"),
            ("env", "env"),
            ("project", "project"),
            ("config", "config"),
        ],
    )
    def test_refusal_reports_every_target_source(
        self,
        source_kind: str,
        expected_source: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        argv = ["--json", "system-stats"]
        extra_env: dict[str, str] = {}
        if source_kind == "command_flag":
            argv = ["--json", "system-stats", "--where", "deployment:dep-demo-001"]
        elif source_kind == "global_flag":
            argv = ["--json", "--where", "deployment:dep-demo-001", "system-stats"]
        elif source_kind == "env":
            extra_env["COMFY_WHERE"] = "deployment:dep-demo-001"
        elif source_kind == "project":
            proj = tmp_path / "proj"
            proj.mkdir()
            (proj / "comfy.yaml").write_text("schema: project/1\ndefaults:\n  where: deployment:dep-demo-001\n")
            monkeypatch.chdir(proj)
        elif source_kind == "config":
            from comfy_cli.config_manager import ConfigManager

            monkeypatch.setattr(
                ConfigManager(),
                "get",
                lambda key: "deployment:dep-demo-001" if key == where_module.CONFIG_KEY_WHERE_DEFAULT else None,
            )

        rc, env = _invoke_json(argv, env=extra_env)
        assert rc == 1
        expected_reason = "not_yet_supported" if source_kind in {"project", "config"} else None
        _assert_refusal_envelope(
            env,
            code="where_unsupported",
            command="system-stats",
            target="deployment:dep-demo-001",
            source=expected_source,
            supported=["local", "cloud"],
            reason=expected_reason,
        )


class TestSupportRowGroupRefusals:
    """Every Support row group in the CLI design refuses with `not_yet_supported` until implemented."""

    @pytest.mark.parametrize(
        ("argv", "use_global_where", "expected_command", "expected_supported"),
        [
            # Row 1: Run and jobs
            (["run", "--workflow", "wf.json", "--where", "deployment:dep-demo-001"], False, "run", ["local", "cloud"]),
            (["run-template", "flux_schnell"], True, "run-template", ["local"]),
            (["run-cli", "--no-pause"], True, "run-cli", ["local"]),
            (["generate", "list"], True, "generate", ["cloud"]),
            (["jobs", "ls", "--where", "deployment:dep-demo-001"], False, "jobs ls", ["local", "cloud"]),
            (
                ["jobs", "status", "job-1", "--where", "deployment:dep-demo-001"],
                False,
                "jobs status",
                ["local", "cloud"],
            ),
            (["jobs", "wait", "job-1", "--where", "deployment:dep-demo-001"], False, "jobs wait", ["local", "cloud"]),
            (["jobs", "watch", "job-1", "--where", "deployment:dep-demo-001"], False, "jobs watch", ["local", "cloud"]),
            (
                ["jobs", "cancel", "job-1", "--where", "deployment:dep-demo-001"],
                False,
                "jobs cancel",
                ["local", "cloud"],
            ),
            (
                ["_watch", "_watch-job", "job-1", "--where", "deployment:dep-demo-001"],
                False,
                "_watch _watch-job",
                ["local", "cloud"],
            ),
            # Row 2: Inputs and outputs
            (["upload", "in.png", "--where", "deployment:dep-demo-001"], False, "upload", ["local", "cloud"]),
            (["download", "job-1", "--where", "deployment:dep-demo-001"], False, "download", ["local", "cloud"]),
            (["assets", "push", "--where", "deployment:dep-demo-001"], False, "assets push", ["local", "cloud"]),
            # Row 3: Node catalogue
            (["nodes", "ls", "--where", "deployment:dep-demo-001"], False, "nodes ls", ["local", "cloud"]),
            (
                ["nodes", "show", "KSampler", "--where", "deployment:dep-demo-001"],
                False,
                "nodes show",
                ["local", "cloud"],
            ),
            (
                ["nodes", "search", "sampler", "--where", "deployment:dep-demo-001"],
                False,
                "nodes search",
                ["local", "cloud"],
            ),
            (
                ["nodes", "categories", "--where", "deployment:dep-demo-001"],
                False,
                "nodes categories",
                ["local", "cloud"],
            ),
            (["nodes", "types", "--where", "deployment:dep-demo-001"], False, "nodes types", ["local", "cloud"]),
            (
                ["nodes", "path", "MODEL", "IMAGE", "--where", "deployment:dep-demo-001"],
                False,
                "nodes path",
                ["local", "cloud"],
            ),
            (
                ["nodes", "upstream", "KSampler", "--where", "deployment:dep-demo-001"],
                False,
                "nodes upstream",
                ["local", "cloud"],
            ),
            (
                ["nodes", "downstream", "KSampler", "--where", "deployment:dep-demo-001"],
                False,
                "nodes downstream",
                ["local", "cloud"],
            ),
            (
                ["nodes", "widget-catalog", "--where", "deployment:dep-demo-001"],
                False,
                "nodes widget-catalog",
                ["local", "cloud"],
            ),
            # Row 4: Validation and checks
            (
                ["workflow", "validate", "--workflow", "wf.json", "--where", "deployment:dep-demo-001"],
                False,
                "workflow validate",
                ["local", "cloud"],
            ),
            (
                ["validate", "--workflow", "wf.json", "--where", "deployment:dep-demo-001"],
                False,
                "validate",
                ["local", "cloud"],
            ),
            (
                ["workflow", "check", "wf.json", "--where", "deployment:dep-demo-001"],
                False,
                "workflow check",
                ["cloud"],
            ),
            (["workflow", "models", "wf.json"], True, "workflow models", ["local"]),
            (["templates", "check", "flux_schnell"], True, "templates check", ["local"]),
            (["templates", "get", "--where", "name=flux"], True, "templates get", ["local", "cloud"]),
            # Row 5: Workflow edits that read node schemas
            (
                ["workflow", "add-node", "ui.json", "KSampler", "--where", "deployment:dep-demo-001"],
                False,
                "workflow add-node",
                ["local", "cloud"],
            ),
            (
                ["workflow", "set-widget", "ui.json", "1.seed", "42", "--where", "deployment:dep-demo-001"],
                False,
                "workflow set-widget",
                ["local", "cloud"],
            ),
            (
                ["workflow", "print", "ui.json", "--where", "deployment:dep-demo-001"],
                False,
                "workflow print",
                ["local", "cloud"],
            ),
            (
                ["workflow", "clear", "ui.json", "--where", "deployment:dep-demo-001"],
                False,
                "workflow clear",
                ["local", "cloud"],
            ),
            (
                ["workflow", "reset-doc", "ui.json", "--confirm", "--where", "deployment:dep-demo-001"],
                False,
                "workflow reset-doc",
                ["local", "cloud"],
            ),
            # Row 6: Models available to the deployment
            (
                ["model", "list-folders", "--where", "deployment:dep-demo-001"],
                False,
                "model list-folders",
                ["local", "cloud"],
            ),
            (
                ["model", "list-folder", "loras", "--where", "deployment:dep-demo-001"],
                False,
                "model list-folder",
                ["local", "cloud"],
            ),
            (
                ["models", "list-folders", "--where", "deployment:dep-demo-001"],
                False,
                "models list-folders",
                ["local", "cloud"],
            ),
            (
                ["models", "list-folder", "loras", "--where", "deployment:dep-demo-001"],
                False,
                "models list-folder",
                ["local", "cloud"],
            ),
            # Row 7: Logs
            (["logs", "--where", "deployment:dep-demo-001"], False, "logs", ["local"]),
            # Row 8: Workspace library and saved workflows
            (["assets", "library", "ls", "--where", "deployment:dep-demo-001"], False, "assets library ls", ["cloud"]),
            (
                ["assets", "library", "ensure", "--hash", "deadbeef", "--where", "deployment:dep-demo-001"],
                False,
                "assets library ensure",
                ["cloud"],
            ),
            (
                [
                    "assets",
                    "library",
                    "upload",
                    "m.safetensors",
                    "--type",
                    "loras",
                    "--where",
                    "deployment:dep-demo-001",
                ],
                False,
                "assets library upload",
                ["cloud"],
            ),
            (
                ["model", "upload", "m.safetensors", "--type", "loras", "--where", "deployment:dep-demo-001"],
                False,
                "model upload",
                ["cloud"],
            ),
            (
                [
                    "model",
                    "download",
                    "--url",
                    "https://example.com/m.safetensors",
                    "--where",
                    "deployment:dep-demo-001",
                ],
                False,
                "model download",
                ["local", "cloud"],
            ),
            (
                ["model", "search", "--text", "flux", "--where", "deployment:dep-demo-001"],
                False,
                "model search",
                ["local", "cloud"],
            ),
            (["model", "show", "m.safetensors", "--where", "deployment:dep-demo-001"], False, "model show", ["cloud"]),
            (
                ["models", "search", "--text", "flux", "--where", "deployment:dep-demo-001"],
                False,
                "models search",
                ["local", "cloud"],
            ),
            (
                ["models", "show", "m.safetensors", "--where", "deployment:dep-demo-001"],
                False,
                "models show",
                ["cloud"],
            ),
            (["workflow", "list", "--where", "deployment:dep-demo-001"], False, "workflow list", ["local", "cloud"]),
            (
                ["workflow", "get", "wf-1", "--where", "deployment:dep-demo-001"],
                False,
                "workflow get",
                ["local", "cloud"],
            ),
            (
                ["workflow", "delete", "wf-1", "--where", "deployment:dep-demo-001"],
                False,
                "workflow delete",
                ["local", "cloud"],
            ),
            # Row 9: Saving a default target
            (["set-default", "--where", "deployment:dep-demo-001"], False, "set-default", ["local", "cloud"]),
            (["setup", "--non-interactive", "--where", "deployment:dep-demo-001"], False, "setup", ["local", "cloud"]),
            (["project", "init", "--where", "deployment:dep-demo-001"], False, "project init", ["local", "cloud"]),
        ],
        ids=lambda val: "-".join(val[:3]) if isinstance(val, list) else None,
    )
    def test_support_command_refuses_with_not_yet_supported_and_zero_requests(
        self,
        argv: list[str],
        use_global_where: bool,
        expected_command: str,
        expected_supported: list[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "wf.json").write_text(json.dumps({"1": {"class_type": "KSampler", "inputs": {}}}))
        (tmp_path / "ui.json").write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}))
        (tmp_path / "m.safetensors").write_bytes(b"weights")

        full_argv = ["--json", "--where", "deployment:dep-demo-001", *argv] if use_global_where else ["--json", *argv]
        rc, env = _invoke_json(full_argv)
        assert rc == 1
        _assert_refusal_envelope(
            env,
            code="where_unsupported",
            command=expected_command,
            target="deployment:dep-demo-001",
            source="global_flag" if use_global_where else "flag",
            supported=expected_supported,
            reason="not_yet_supported",
        )


class TestReservedInvalidAndHostPortRefusals:
    @pytest.mark.parametrize(
        ("reserved_value", "expected_form"),
        [
            ("cloud:standard", "cloud:standard"),
            ("workspace-default", "workspace-default"),
            ("deployment:studio/render", "deployment:<build>/<name>"),
            ("127.0.0.1:8188", "host:port"),
            ("https://dep-1.run.comfy.app", "url"),
            ("deployment://dep-1", "deployment://"),
        ],
    )
    def test_reserved_forms_return_where_unsupported_from_cli(self, reserved_value: str, expected_form: str) -> None:
        rc, env = _invoke_json(["--json", "system-stats", "--where", reserved_value])
        assert rc == 1
        err = _assert_refusal_envelope(
            env,
            code="where_unsupported",
            command="system-stats",
            target=reserved_value,
            source="flag",
            supported=["local", "cloud"],
            reason="reserved",
        )
        assert err["details"]["form"] == expected_form

    @pytest.mark.parametrize("bad_value", ["deployment:", "deployment:bad", "dep-7f3a", "dep_7f3a", "bogus"])
    def test_malformed_and_bare_ids_return_where_invalid_from_cli(self, bad_value: str) -> None:
        rc, env = _invoke_json(["--json", "system-stats", "--where", bad_value])
        assert rc == 1
        _assert_refusal_envelope(
            env,
            code="where_invalid",
            command="system-stats",
            target=bad_value,
            source="flag",
            supported=["local", "cloud"],
        )

    def test_two_different_targets_in_one_call_refused_before_network(self) -> None:
        rc, env = _invoke_json(["--json", "--where", "deployment:dep-1", "system-stats", "--where", "deployment:dep-2"])
        assert rc == 1
        _assert_refusal_envelope(
            env,
            code="where_invalid",
            command="system-stats",
            target="deployment:dep-2",
            source="flag",
        )

    @pytest.mark.parametrize(
        ("argv", "expected_command"),
        [
            (
                [
                    "run",
                    "--workflow",
                    "wf.json",
                    "--where",
                    "deployment:dep-demo-001",
                    "--host",
                    "user:s3cret@10.0.0.5",
                ],
                "run",
            ),
            (["run", "--workflow", "wf.json", "--where", "deployment:dep-demo-001", "--port", "8188"], "run"),
            (["jobs", "status", "job-1", "--where", "deployment:dep-demo-001", "--host", "127.0.0.1"], "jobs status"),
            (["nodes", "ls", "--where", "deployment:dep-demo-001", "--port", "8188"], "nodes ls"),
            (
                ["validate", "--workflow", "wf.json", "--where", "deployment:dep-demo-001", "--host", "127.0.0.1"],
                "validate",
            ),
            (
                [
                    "workflow",
                    "validate",
                    "--workflow",
                    "wf.json",
                    "--where",
                    "deployment:dep-demo-001",
                    "--port",
                    "8188",
                ],
                "workflow validate",
            ),
            (["upload", "in.png", "--where", "deployment:dep-demo-001", "--host", "127.0.0.1"], "upload"),
            (["models", "search", "--where", "deployment:dep-demo-001", "--host", "127.0.0.1"], "models search"),
            (["workflow", "list", "--where", "deployment:dep-demo-001", "--port", "8188"], "workflow list"),
            (["logs", "--where", "deployment:dep-demo-001", "--port", "8188"], "logs"),
        ],
    )
    def test_host_or_port_with_deployment_target_is_refused(
        self, argv: list[str], expected_command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "wf.json").write_text(json.dumps({"1": {"class_type": "KSampler", "inputs": {}}}))
        rc, env = _invoke_json(["--json", *argv])
        assert rc == 1
        assert "s3cret" not in json.dumps(env)
        _assert_refusal_envelope(
            env,
            code="invalid_argument",
            command=expected_command,
            target="deployment:dep-demo-001",
            source="flag",
        )


class TestIgnoreCommands:
    """Commands whose result does not depend on the target ignore ambient deployment targets."""

    def test_ignore_commands_succeed_with_ambient_and_saved_deployment_targets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "comfy.yaml").write_text("schema: project/1\ndefaults:\n  where: deployment:dep-proj-001\n")
        ui_wf = proj / "ui.json"
        ui_wf.write_text(
            json.dumps(
                {
                    "nodes": [{"id": 1, "type": "Note", "title": "Readme", "widgets_values": ["hello"]}],
                    "links": [],
                    "last_node_id": 1,
                    "last_link_id": 0,
                }
            )
        )
        oi_path = proj / "oi.json"
        oi_path.write_text(json.dumps({}))
        api_wf = proj / "api.json"
        api_wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "EmptyImage",
                        "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0},
                    },
                    "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "x"}},
                }
            )
        )
        monkeypatch.chdir(proj)
        from comfy_cli.config_manager import ConfigManager

        monkeypatch.setattr(
            ConfigManager(),
            "get",
            lambda key: "deployment:dep-cfg-001" if key == where_module.CONFIG_KEY_WHERE_DEFAULT else None,
        )

        for prefix in ([], ["--where", "deployment:dep-global-001"]):
            for env_map in ({}, {"COMFY_WHERE": "deployment:dep-env-001"}):
                for cmd_args in (
                    ["env"],
                    ["discover", "--schemas-only"],
                    ["project", "status"],
                    ["workflow", "notes", str(ui_wf)],
                    ["workflow", "ls-nodes", str(ui_wf)],
                    ["workflow", "slots", str(ui_wf), "--input", str(oi_path)],
                    ["workflow", "decompose", str(api_wf), "--name", "frag", "--lib", str(proj / "frags")],
                    ["skills", "list"],
                ):
                    rc, env = _invoke_json(["--json", *prefix, *cmd_args], env=env_map)
                    assert rc == 0, f"Ignore command failed for {prefix + cmd_args} (env={env_map}): {env}"
                    assert env["ok"] is True

    def test_workflow_slots_live_path_ignores_deployment_target_without_where_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "comfy.yaml").write_text("schema: project/1\ndefaults:\n  where: deployment:dep-proj-001\n")
        ui_wf = tmp_path / "ui.json"
        ui_wf.write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}))
        monkeypatch.chdir(tmp_path)
        seen_modes: list[str | None] = []

        def _fake_load(**kw: Any) -> dict[str, Any]:
            seen_modes.append(kw.get("mode"))
            return {}

        monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", _fake_load)
        monkeypatch.setattr("comfy_cli.cql.engine.Graph._try_default_annotations", lambda self: None)
        rc, env = _invoke_json(
            ["--json", "workflow", "slots", str(ui_wf)],
            env={"COMFY_CLOUD_API_KEY": "comfyui-test-key"},
        )
        assert rc == 0, env
        assert env["ok"] is True
        assert seen_modes == ["cloud"]

    def test_where_option_on_command_without_where_stays_exit_2_usage_error(self) -> None:
        rc, env = _invoke_json(["--json", "env", "--where", "deployment:dep-demo-001"])
        assert rc == 2
        assert env["ok"] is False
        assert env["error"]["code"] == "usage_error"

    @pytest.mark.parametrize("global_where", ["local", "deployment:dep-abc"])
    def test_cloud_commands_with_internal_fixed_target_do_not_conflict_with_global_where(
        self, global_where: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        monkeypatch.delenv("COMFY_CLOUD_AUTH_TOKEN", raising=False)
        monkeypatch.setattr("comfy_cli.credentials.get_session", lambda **kw: None)
        monkeypatch.setattr("comfy_cli.credentials.find_api_key", lambda **kw: None)
        for subcmd in (["cloud", "status"], ["cloud", "project", "list"]):
            rc, env = _invoke_json(["--json", "--where", global_where, *subcmd])
            assert rc == 1, env
            assert env["ok"] is False
            assert env["where"] == "cloud"
            assert env["error"]["code"] == "cloud_not_configured"

    def test_workflow_models_with_global_cloud_where_does_not_raise_conflict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        wf = tmp_path / "wf.json"
        wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "EmptyImage",
                        "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0},
                    }
                }
            )
        )
        oi = tmp_path / "oi.json"
        oi.write_text(json.dumps({"EmptyImage": {"input": {"required": {}}, "output": ["IMAGE"]}}))
        rc, env = _invoke_json(["--json", "--where", "cloud", "workflow", "models", str(wf), "--input", str(oi)])
        assert rc == 0, env
        assert env["ok"] is True

    @pytest.mark.parametrize("ambient_where", ["deployment:dep-abc", "bogus"])
    def test_target_independent_edits_and_recovery_commands_ignore_ambient_where(
        self, ambient_where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        proj = tmp_path / f"proj_{ambient_where.replace(':', '_')}"
        proj.mkdir()
        (proj / "comfy.yaml").write_text(f"schema: project/1\ndefaults:\n  where: {ambient_where}\n")
        wf = proj / "ui.json"
        wf.write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}))
        monkeypatch.chdir(proj)
        from comfy_cli.config_manager import ConfigManager

        monkeypatch.setattr(
            ConfigManager(),
            "get",
            lambda key: ambient_where if key == where_module.CONFIG_KEY_WHERE_DEFAULT else None,
        )

        rc_clear, env_clear = _invoke_json(
            ["--json", "workflow", "clear", str(wf), "--stdout"],
            env={"COMFY_WHERE": ambient_where},
        )
        assert rc_clear == 0, env_clear
        assert env_clear["ok"] is True

        rc_reset, env_reset = _invoke_json(
            ["--json", "workflow", "reset-doc", str(wf), "--confirm", "--stdout"],
            env={"COMFY_WHERE": ambient_where},
        )
        assert rc_reset == 0, env_reset
        assert env_reset["ok"] is True

        rc_set, env_set = _invoke_json(
            ["--json", "set-default", str(proj / "nonexistent_ws")],
            env={"COMFY_WHERE": ambient_where},
        )
        assert rc_set == 1, env_set
        assert env_set["error"]["code"] not in {"where_invalid", "where_unsupported"}

        rc_setup, env_setup = _invoke_json(
            ["--json", "setup", "--non-interactive"],
            env={"COMFY_WHERE": ambient_where},
        )
        assert rc_setup == 1, env_setup
        assert env_setup["error"]["code"] == "setup_missing_where"

    def test_ignore_command_falls_through_to_saved_non_deployment_default_before_autodetect(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ui_wf = tmp_path / "ui.json"
        ui_wf.write_text(json.dumps({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}))
        monkeypatch.chdir(tmp_path)
        from comfy_cli.config_manager import ConfigManager

        monkeypatch.setattr(
            ConfigManager(),
            "get",
            lambda key: "local" if key == where_module.CONFIG_KEY_WHERE_DEFAULT else None,
        )
        seen_modes: list[str | None] = []

        def _fake_load(**kw: Any) -> dict[str, Any]:
            seen_modes.append(kw.get("mode"))
            return {}

        monkeypatch.setattr("comfy_cli.cql.loader.resilient_load_object_info", _fake_load)
        monkeypatch.setattr("comfy_cli.cql.engine.Graph._try_default_annotations", lambda self: None)
        rc, env = _invoke_json(
            ["--json", "workflow", "slots", str(ui_wf)],
            env={"COMFY_WHERE": "deployment:dep-demo-001", "COMFY_CLOUD_API_KEY": "comfyui-test-key"},
        )
        assert rc == 0, env
        assert env["ok"] is True
        assert seen_modes == ["local"]

    def test_run_cli_child_env_forwards_global_where_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from comfy_cli.command import run_cli as run_cli_mod

        monkeypatch.delenv("COMFY_WHERE", raising=False)
        where_module.set_global_flag("local")
        try:
            child_env = run_cli_mod._child_env()
        finally:
            where_module.set_global_flag(None)
        assert child_env["COMFY_WHERE"] == "local"

    def test_project_init_ignores_saved_where_default_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
        monkeypatch.delenv("COMFY_CLOUD_AUTH_TOKEN", raising=False)
        monkeypatch.setattr("comfy_cli.credentials.get_session", lambda **kw: None)
        monkeypatch.setattr("comfy_cli.credentials.find_api_key", lambda **kw: None)
        from comfy_cli.config_manager import ConfigManager

        monkeypatch.setattr(
            ConfigManager(),
            "get",
            lambda key: "bogus" if key == where_module.CONFIG_KEY_WHERE_DEFAULT else None,
        )
        rc, env = _invoke_json(["--json", "project", "init"])
        assert rc == 0, env
        assert env["ok"] is True
        assert "where: local" in (tmp_path / "comfy.yaml").read_text()

    @pytest.mark.parametrize(
        "argv",
        [
            ["--no-json", "generate", "list", "--json"],
            ["--no-json", "generate", "schema", "flux-pro", "--json"],
        ],
    )
    def test_generate_command_local_json_flag_emits_envelope_on_deployment_refusal(self, argv: list[str]) -> None:
        rc, env = _invoke_json(
            argv,
            env={"COMFY_OUTPUT": "pretty", "AI_AGENT": "", "COMFY_WHERE": "deployment:dep-demo-001"},
        )
        assert rc == 1
        _assert_refusal_envelope(
            env,
            code="where_unsupported",
            command="generate",
            target="deployment:dep-demo-001",
            source="env",
            supported=["cloud"],
            reason="not_yet_supported",
        )

    @pytest.mark.parametrize("bad_where", ["deployment:bad", "dep-demo-001"])
    def test_ambient_malformed_deployment_or_bare_id_is_refused_on_generate_refresh(
        self, bad_where: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom() -> None:
            pytest.fail("_refresh() must not run on a malformed deployment target")

        monkeypatch.setattr("comfy_cli.command.generate.app._refresh", _boom)
        rc, env = _invoke_json(["--json", "generate", "refresh"], env={"COMFY_WHERE": bad_where})
        assert rc == 1
        assert env["ok"] is False
        assert env["where"] is None
        assert env["error"]["code"] == "where_invalid"

    @pytest.mark.parametrize(
        "argv",
        [
            [
                "--json",
                "--where",
                "deployment:dep-demo-001",
                "model",
                "download",
                "--where",
                "local",
                "--url",
                "https://example.com/m.safetensors",
            ],
            [
                "--json",
                "--where",
                "cloud",
                "model",
                "download",
                "--where",
                "local",
                "--url",
                "https://example.com/m.safetensors",
            ],
            ["--json", "--where", "local", "project", "init", "--where", "cloud"],
            ["--json", "--where", "local", "setup", "--where", "cloud", "--non-interactive", "--api-key", "sk-test"],
            ["--json", "--where", "local", "set-default", "--where", "cloud"],
        ],
    )
    def test_conflicting_global_and_command_where_targets_are_refused_everywhere(
        self, argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        rc, env = _invoke_json(argv)
        assert rc == 1
        assert env["ok"] is False
        assert env["where"] is None
        assert env["error"]["code"] == "where_invalid"
        assert "conflicting" in env["error"]["message"]
        assert not (tmp_path / "comfy.yaml").exists()

    @pytest.mark.parametrize("global_where", ["local", "deployment:dep-demo-001"])
    def test_assets_push_refuses_conflicting_global_and_command_where_before_uploading(
        self, global_where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "comfy.yaml").write_text("schema: project/1\ndefaults:\n  where: local\n")
        for d in ("assets", "fragments", "blueprints", "outputs", ".comfy"):
            (tmp_path / d).mkdir()
        (tmp_path / "assets" / "a.png").write_bytes(b"img")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "comfy_cli.command.project._upload_file",
            lambda *a, **kw: pytest.fail("assets push must not upload on conflicting --where flags"),
        )
        rc, env = _invoke_json(["--json", "--where", global_where, "assets", "push", "--where", "cloud"])
        assert rc == 1
        assert env["ok"] is False
        assert env["where"] is None
        assert env["error"]["code"] == "where_invalid"
        assert not (tmp_path / ".comfy" / "assets.lock.json").exists()

    @pytest.mark.parametrize(
        ("subcmd", "extra", "cmd_name"),
        [
            ("clear", [], "workflow clear"),
            ("reset-doc", ["--confirm"], "workflow reset-doc"),
        ],
    )
    def test_global_deployment_flag_is_refused_on_workflow_clear_and_reset_doc(
        self, subcmd: str, extra: list[str], cmd_name: str, tmp_path: Path
    ) -> None:
        ui_wf = tmp_path / "ui.json"
        original = json.dumps(
            {"nodes": [{"id": 1, "type": "KSampler"}], "links": [], "last_node_id": 1, "last_link_id": 0}
        )
        ui_wf.write_text(original)
        rc, env = _invoke_json(["--json", "--where", "deployment:dep-demo-001", "workflow", subcmd, str(ui_wf), *extra])
        assert rc == 1
        _assert_refusal_envelope(
            env,
            code="where_unsupported",
            command=cmd_name,
            target="deployment:dep-demo-001",
            source="global_flag",
            supported=["local", "cloud"],
            reason="not_yet_supported",
        )
        assert ui_wf.read_text() == original
