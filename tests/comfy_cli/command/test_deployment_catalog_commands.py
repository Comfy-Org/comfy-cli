"""CLI-level tests for deployment-targeted `nodes` readers, `validate`, `workflow validate`, and `workflow check`."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli import cmdline
from comfy_cli import where as where_module
from comfy_cli.discovery import COMMAND_SCHEMAS, _read_schema

_RELEASE_CATALOG_BYTES = (
    b"{\n"
    b'  "EmptyImage": {\n'
    b'    "input": {\n'
    b'      "required": {\n'
    b'        "width": ["INT", {"default": 512, "min": 1, "max": 16384}],\n'
    b'        "height": ["INT", {"default": 512, "min": 1, "max": 16384}],\n'
    b'        "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],\n'
    b'        "color": ["INT", {"default": 0, "min": 0, "max": 16777215}]\n'
    b"      }\n"
    b"    },\n"
    b'    "output": ["IMAGE"],\n'
    b'    "output_is_list": [false],\n'
    b'    "output_name": ["IMAGE"],\n'
    b'    "name": "EmptyImage",\n'
    b'    "display_name": "EmptyImage",\n'
    b'    "description": "Create an empty image batch",\n'
    b'    "category": "image",\n'
    b'    "output_node": false\n'
    b"  },\n"
    b'  "CheckpointLoaderSimple": {\n'
    b'    "input": {\n'
    b'      "required": {\n'
    b'        "ckpt_name": [["sealed_base.safetensors"]]\n'
    b"      }\n"
    b"    },\n"
    b'    "output": ["MODEL", "CLIP", "VAE"],\n'
    b'    "output_is_list": [false, false, false],\n'
    b'    "output_name": ["MODEL", "CLIP", "VAE"],\n'
    b'    "name": "CheckpointLoaderSimple",\n'
    b'    "display_name": "Load Checkpoint",\n'
    b'    "description": "Load a checkpoint",\n'
    b'    "category": "loaders",\n'
    b'    "output_node": false\n'
    b"  },\n"
    b'  "KSampler": {\n'
    b'    "input": {\n'
    b'      "required": {\n'
    b'        "model": ["MODEL"],\n'
    b'        "z_prompt_tag": ["STRING", {"default": "tag"}],\n'
    b'        "seed": ["INT", {"default": 0, "min": 0, "max": 18446744073709551615}],\n'
    b'        "a_steps": ["INT", {"default": 20, "min": 1, "max": 10000}]\n'
    b"      }\n"
    b"    },\n"
    b'    "output": ["IMAGE"],\n'
    b'    "output_is_list": [false],\n'
    b'    "output_name": ["IMAGE"],\n'
    b'    "name": "KSampler",\n'
    b'    "display_name": "KSampler",\n'
    b'    "description": "Sample an image",\n'
    b'    "category": "sampling",\n'
    b'    "output_node": false\n'
    b"  },\n"
    b'  "SaveImage": {\n'
    b'    "input": {\n'
    b'      "required": {\n'
    b'        "images": ["IMAGE"],\n'
    b'        "filename_prefix": ["STRING", {"default": "ComfyUI"}]\n'
    b"      }\n"
    b"    },\n"
    b'    "output": [],\n'
    b'    "output_is_list": [],\n'
    b'    "output_name": [],\n'
    b'    "name": "SaveImage",\n'
    b'    "display_name": "Save Image",\n'
    b'    "description": "Save images",\n'
    b'    "category": "image",\n'
    b'    "output_node": true\n'
    b"  }\n"
    b"}"
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        msg = Message()
        for k, v in (headers or {}).items():
            msg[k] = v
        self.headers = msg

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


def _validate_envelope_and_command_schema(envelope: dict[str, Any], command_key: str) -> None:
    from referencing import Registry, Resource

    schemas_dir = Path(cmdline.__file__).resolve().parent / "schemas"
    resources = []
    for p in schemas_dir.glob("*.json"):
        doc = json.loads(p.read_text(encoding="utf-8"))
        res = Resource.from_contents(doc)
        resources.append((p.name, res))
        resources.append((f"https://comfy.org/schemas/{p.name}", res))
        if "$id" in doc:
            resources.append((doc["$id"], res))
    registry = Registry().with_resources(resources)

    envelope_schema = _read_schema("envelope")
    jsonschema.Draft202012Validator(envelope_schema, registry=registry).validate(envelope)

    schema_name = COMMAND_SCHEMAS[command_key]
    data_schema = _read_schema(schema_name)
    jsonschema.Draft202012Validator(data_schema, registry=registry).validate(envelope["data"])


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_SECRETS_PATH", str(tmp_path / "secrets.json"))
    monkeypatch.setenv("COMFY_CLOUD_API_KEY", "comfyui-test-key")
    monkeypatch.delenv("COMFY_WHERE", raising=False)
    monkeypatch.delenv("COMFY_CLOUD_BASE_URL", raising=False)
    monkeypatch.delenv("COMFY_DEPLOY_URL", raising=False)
    monkeypatch.delenv("COMFY_BUILDER_URL", raising=False)
    monkeypatch.delenv("COMFY_DEPLOY_HOST_SUFFIXES", raising=False)
    monkeypatch.delenv("COMFY_OBJECT_INFO_FILE", raising=False)
    monkeypatch.setattr("comfy_cli.cql.engine.Graph._try_default_annotations", lambda self: None)
    where_module.set_global_flag(None)
    yield
    where_module.set_global_flag(None)


class _FakeOpener:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        return self._handler(req, timeout=timeout)


def _install_mock_services(
    monkeypatch: pytest.MonkeyPatch,
    *,
    deployment: dict[str, Any] | None = None,
    catalog_status: int = 200,
    catalog_bytes: bytes = _RELEASE_CATALOG_BYTES,
    catalog_complete: bool = True,
    assets_status: int = 200,
    assets_rows: list[dict[str, Any]] | None = None,
) -> list[str]:
    dep = deployment or {
        "id": "dep-demo-001",
        "status": "ready",
        "releaseId": "rel-12",
        "endpointUrl": "https://dep-demo-001.run.comfy.app",
    }
    calls: list[str] = []

    def _fake_open(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        url = req.full_url
        calls.append(url)
        if url.endswith("/deployments/dep-demo-001/logs"):
            return _FakeHTTPResponse(json.dumps({"deploymentId": dep["id"], "comfyuiLog": "first\nlast\n"}).encode())
        if "/v1/deployments/" in url:
            return _FakeHTTPResponse(json.dumps(dep).encode("utf-8"))
        if url.endswith("/releases/rel-12/manifest"):
            return _FakeHTTPResponse(
                json.dumps({"models": [{"type": "checkpoints", "filename": "manifest.safetensors"}]}).encode()
            )
        if "/v1/releases/" in url and "/catalog" in url:
            if catalog_status >= 400:
                raise urllib.error.HTTPError(
                    url, catalog_status, f"HTTP {catalog_status}", Message(), io.BytesIO(b"{}")
                )
            return _FakeHTTPResponse(
                catalog_bytes,
                headers={"X-Catalog-Complete": "true" if catalog_complete else "false"},
            )
        if url.endswith("/api/workspaces/current"):
            return _FakeHTTPResponse(b'{"id":"w-demo"}')
        if url.endswith("/api/user"):
            return _FakeHTTPResponse(b'{"id":"account-1"}')
        if "/api/workflows?" in url:
            return _FakeHTTPResponse(b'{"data":[],"total":0}')
        if "/api/assets" in url:
            if assets_status >= 400:
                raise urllib.error.HTTPError(
                    url,
                    assets_status,
                    f"HTTP {assets_status}",
                    Message(),
                    io.BytesIO(b'{"error":"store unavailable"}'),
                )
            payload = {"assets": assets_rows or [], "has_more": False}
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))
        raise AssertionError(f"unexpected network call: {url}")

    # Library requests use a cached opener whose instance may already have a bound open method.
    monkeypatch.setattr("comfy_cli.command.cloud_http._follow_opener", lambda: _FakeOpener(_fake_open))
    monkeypatch.setattr("comfy_cli.http._AUTHED_OPENER", _FakeOpener(_fake_open))
    monkeypatch.setattr("comfy_cli.http._PLAIN_OPENER", _FakeOpener(_fake_open))
    monkeypatch.setattr(urllib.request, "urlopen", _fake_open)
    monkeypatch.setattr(
        urllib.request.OpenerDirector,
        "open",
        lambda self_opener, req, timeout=30.0: _fake_open(req, timeout=timeout),
    )
    return calls


def _invoke_json(argv: list[str], *, env: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    run_env = {"NO_COLOR": "1", "COMFY_OUTPUT": "json", "AI_AGENT": "1"}
    if env:
        run_env.update(env)
    result = CliRunner().invoke(cmdline.app, argv, env=run_env)
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        f"unexpected exception: {result.exception!r}\nstdout={result.stdout!r}\nstderr={result.stderr!r}"
    )
    return result.exit_code, json.loads(result.stdout)


class TestDeploymentNodesReaders:
    @pytest.mark.parametrize(
        ("argv", "command_key"),
        [
            (["nodes", "ls"], "comfy nodes ls"),
            (["nodes", "show", "KSampler"], "comfy nodes show"),
            (["nodes", "search", "sampler"], "comfy nodes search"),
            (["nodes", "categories"], "comfy nodes categories"),
            (["nodes", "types"], "comfy nodes types"),
            (["nodes", "path", "MODEL", "IMAGE"], "comfy nodes path"),
            (["nodes", "upstream", "SaveImage"], "comfy nodes upstream"),
            (["nodes", "downstream", "CheckpointLoaderSimple"], "comfy nodes downstream"),
            (["nodes", "widget-catalog"], "comfy nodes widget-catalog"),
        ],
    )
    def test_all_nine_nodes_readers_emit_where_null_receipt_fields_and_match_schemas(
        self,
        argv: list[str],
        command_key: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_mock_services(monkeypatch)
        rc, env = _invoke_json(["--json", *argv, "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["schema"] == "envelope/1"
        assert env["ok"] is True
        assert env["where"] is None

        data = env["data"]
        assert data["requested_target"] == "deployment:dep-demo-001"
        assert data["selection_mode"] == "explicit"
        assert data["deployment_id"] == "dep-demo-001"
        assert data["catalog"] == {"release_id": "rel-12", "coverage": "complete"}
        _validate_envelope_and_command_schema(env, command_key)

        if command_key == "comfy nodes show":
            seed_entry = next(i for i in data["inputs"] if i["name"] == "seed")
            assert seed_entry["options"]["max"] == 18446744073709551615
            input_names = [i["name"] for i in data["inputs"]]
            assert input_names == ["model", "z_prompt_tag", "seed", "a_steps"]
        elif command_key == "comfy nodes widget-catalog":
            assert data["types"]["KSampler"]["widget_order"] == [
                "z_prompt_tag",
                "seed",
                "control_after_generate",
                "a_steps",
            ]

    def test_nodes_show_under_partial_coverage_does_not_claim_deployment_lacks_node(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_mock_services(monkeypatch, catalog_complete=False)
        rc, env = _invoke_json(["--json", "nodes", "show", "UnlistedPackNode", "--where", "deployment:dep-demo-001"])
        assert rc == 1
        assert env["ok"] is False
        assert env["where"] is None
        assert env["error"]["code"] == "node_not_found"
        assert "coverage: partial" in env["error"]["message"]
        assert "may still serve it" in env["error"]["message"]
        details = env["error"]["details"]
        assert details["phase"] == "preflight"
        assert details["requested_target"] == "deployment:dep-demo-001"
        assert details["catalog"] == {"release_id": "rel-12", "coverage": "partial"}

    def test_nodes_stopped_deployment_refuses_with_deploy_not_ready_and_preflight_details(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "stopped",
                "releaseId": "rel-12",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
            },
        )
        rc, env = _invoke_json(["--json", "--where", "deployment:dep-demo-001", "nodes", "ls"])
        assert rc == 1
        assert env["where"] is None
        assert env["error"]["code"] == "deploy_not_ready"
        details = env["error"]["details"]
        assert details["phase"] == "preflight"
        assert details["requested_target"] == "deployment:dep-demo-001"
        assert details["catalog"] == {"release_id": None, "coverage": "unavailable"}
        assert all("/start" not in u and "/releases/" not in u for u in calls)


class TestDeploymentWorkflowValidationAndCheck:
    def _write_valid_wf(self, tmp_path: Path) -> Path:
        wf = tmp_path / "valid.json"
        wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "EmptyImage",
                        "inputs": {"width": 512, "height": 512, "batch_size": 1, "color": 0},
                    },
                    "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
                }
            )
        )
        return wf

    def _write_missing_node_wf(self, tmp_path: Path) -> Path:
        wf = tmp_path / "bad_node.json"
        wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "EmptyImage",
                        "inputs": {"width": 512, "height": 512, "batch_size": 1, "color": 0},
                    },
                    "2": {"class_type": "SaveImageTypo", "inputs": {"images": ["1", 0], "filename_prefix": "out"}},
                }
            )
        )
        return wf

    @pytest.mark.parametrize(
        ("cmd_prefix", "command_key"),
        [
            (["validate"], "comfy validate"),
            (["workflow", "validate"], "comfy workflow validate"),
        ],
    )
    def test_validate_succeeds_with_complete_catalog_and_emits_context_fields(
        self,
        cmd_prefix: list[str],
        command_key: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_mock_services(monkeypatch)
        wf = self._write_valid_wf(tmp_path)
        rc, env = _invoke_json(
            ["--json", *cmd_prefix, "--workflow", str(wf)],
            env={"COMFY_WHERE": "deployment:dep-demo-001"},
        )
        assert rc == 0, env
        assert env["ok"] is True
        assert env["where"] is None
        data = env["data"]
        assert data["valid"] is True
        assert data["requested_target"] == "deployment:dep-demo-001"
        assert data["selection_mode"] == "explicit"
        assert data["deployment_id"] == "dep-demo-001"
        assert data["catalog"] == {"release_id": "rel-12", "coverage": "complete"}
        assert data["object_info_source"] == {
            "mode": "deployment",
            "deployment_id": "dep-demo-001",
            "release_id": "rel-12",
            "coverage": "complete",
        }
        _validate_envelope_and_command_schema(env, command_key)

    def test_validate_reports_missing_node_only_when_coverage_is_complete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_mock_services(monkeypatch, catalog_complete=True)
        wf = self._write_missing_node_wf(tmp_path)
        rc, env = _invoke_json(
            ["--json", "workflow", "validate", "--workflow", str(wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc == 1
        assert env["ok"] is False
        assert env["where"] is None
        assert env["error"]["code"] == "workflow_unknown_nodes"
        details = env["error"]["details"]
        assert details["phase"] == "preflight"
        assert details["validation_phase"] == "preflight"
        assert details["requested_target"] == "deployment:dep-demo-001"
        assert details["catalog"] == {"release_id": "rel-12", "coverage": "complete"}
        assert any(e["code"] == "unknown_class_type" for e in details["errors"])

    @pytest.mark.parametrize(
        ("pending_move", "catalog_status", "catalog_complete", "expected_coverage"),
        [
            (True, 200, True, "partial"),
            (False, 200, False, "partial"),
            (False, 404, True, "unavailable"),
            (False, 503, True, "unavailable"),
        ],
    )
    def test_validate_makes_no_missing_node_claim_when_catalog_is_partial_or_unavailable(
        self,
        pending_move: bool,
        catalog_status: int,
        catalog_complete: bool,
        expected_coverage: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dep: dict[str, Any] = {
            "id": "dep-demo-001",
            "status": "ready",
            "releaseId": f"rel-{expected_coverage}-{catalog_status}-{'move' if pending_move else 'steady'}",
            "endpointUrl": "https://dep-demo-001.run.comfy.app",
        }
        if pending_move:
            dep["pendingUpdate"] = {
                "releaseId": "rel-next",
                "baseRevision": 1,
                "status": "provisioning",
                "since": "2026-12-23T00:00:00Z",
            }
        _install_mock_services(
            monkeypatch,
            deployment=dep,
            catalog_status=catalog_status,
            catalog_complete=catalog_complete,
        )
        wf = self._write_missing_node_wf(tmp_path)
        rc, env = _invoke_json(["--json", "validate", "--workflow", str(wf), "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["ok"] is True
        assert env["where"] is None
        assert env["data"]["valid"] is True
        assert env["data"]["errors"] == []
        assert env["data"]["catalog"]["coverage"] == expected_coverage
        assert any(w["code"] == "catalog_incomplete" for w in env["data"]["warnings"])

    def test_validate_admits_ready_added_models_on_deployment_without_cloud_assets_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-12",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
                "addedModels": [
                    {
                        "id": "mdl-1",
                        "type": "checkpoints",
                        "filename": "added_on_deploy.safetensors",
                        "status": "ready",
                        "sizeBytes": 4096,
                    }
                ],
                "readsWorkspaceModelStore": False,
            },
        )
        wf = tmp_path / "added_model.json"
        wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "added_on_deploy.safetensors"},
                    },
                    "2": {
                        "class_type": "KSampler",
                        "inputs": {"model": ["1", 0], "z_prompt_tag": "ok", "seed": 7, "a_steps": 10},
                    },
                    "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "out"}},
                }
            )
        )
        rc, env = _invoke_json(["--json", "validate", "--workflow", str(wf), "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["data"]["valid"] is True
        assert all("/api/assets" not in u for u in calls)

    def test_workflow_check_complete_vs_partial_and_unavailable_coverage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Complete catalogue, valid workflow -> covered
        _install_mock_services(monkeypatch, catalog_complete=True)
        valid_wf = self._write_valid_wf(tmp_path)
        rc_ok, env_ok = _invoke_json(
            ["--json", "workflow", "check", str(valid_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_ok == 0, env_ok
        assert env_ok["where"] is None
        assert env_ok["data"]["verdict"] == "covered"
        assert env_ok["data"]["blocking"] == []
        assert env_ok["data"]["requested_target"] == "deployment:dep-demo-001"
        assert env_ok["data"]["catalog"] == {"release_id": "rel-12", "coverage": "complete"}
        _validate_envelope_and_command_schema(env_ok, "comfy workflow check")

        # 2. Complete catalogue, missing node -> needs_build with node in blocking
        bad_wf = self._write_missing_node_wf(tmp_path)
        rc_miss, env_miss = _invoke_json(
            ["--json", "workflow", "check", str(bad_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_miss == 0, env_miss
        assert env_miss["where"] is None
        assert env_miss["data"]["verdict"] == "needs_build"
        assert env_miss["data"]["blocking"] == [
            {"kind": "node", "class_type": "SaveImageTypo", "node_ids": ["2"], "reason": "not_on_cloud"}
        ]
        _validate_envelope_and_command_schema(env_miss, "comfy workflow check")

        # 3. Partial catalogue, missing node -> ZERO missing-node claims in blocking!
        _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-partial-check",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
            },
            catalog_complete=False,
        )
        rc_part, env_part = _invoke_json(
            ["--json", "workflow", "check", str(bad_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_part == 0, env_part
        assert env_part["where"] is None
        assert env_part["data"]["blocking"] == []
        assert env_part["data"]["verdict"] == "covered_needs_check"
        assert env_part["data"]["catalog"] == {"release_id": "rel-partial-check", "coverage": "partial"}
        assert any(w["code"] == "catalog_incomplete" for w in env_part["data"]["warnings"])
        _validate_envelope_and_command_schema(env_part, "comfy workflow check")

    def test_workflow_check_pretty_output_names_deployment_not_comfy_cloud(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_mock_services(monkeypatch, catalog_complete=True)
        bad_wf = self._write_missing_node_wf(tmp_path)
        result = CliRunner().invoke(
            cmdline.app,
            ["--no-json", "workflow", "check", str(bad_wf), "--where", "deployment:dep-demo-001"],
            env={"NO_COLOR": "1", "COMFY_OUTPUT": "pretty", "AI_AGENT": ""},
        )
        assert result.exit_code == 0, result.output
        assert "deployment dep-demo-001" in result.output
        assert "Comfy Cloud" not in result.output

    def test_nodes_path_withholds_exact_exhaustiveness_when_deployment_coverage_incomplete(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-404-path",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
            },
            catalog_status=404,
        )
        rc, env = _invoke_json(["--json", "nodes", "path", "MODEL", "IMAGE", "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["data"]["mode"] == "exact"
        assert env["data"]["exact"] is False
        assert env["data"]["count"] == 0
        assert env["data"]["catalog"] == {"release_id": "rel-404-path", "coverage": "unavailable"}
        _validate_envelope_and_command_schema(env, "comfy nodes path")

    def test_staging_deployment_store_lookup_binds_to_staging_cloud_when_cloud_url_unset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("COMFY_CLOUD_BASE_URL", raising=False)
        monkeypatch.setenv("COMFY_DEPLOY_URL", "https://stagingplatformapi.comfy.org/deploy")
        calls = _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-stg-store",
                "status": "ready",
                "releaseId": "rel-stg-store",
                "endpointUrl": "https://dep-stg-store.stg.run.comfy.app",
                "readsWorkspaceModelStore": True,
            },
            assets_rows=[{"name": "stg_store_model.safetensors", "tags": ["models"], "size": 1024}],
        )
        wf = tmp_path / "stg_store_wf.json"
        wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "stg_store_model.safetensors"},
                    },
                    "2": {
                        "class_type": "KSampler",
                        "inputs": {"model": ["1", 0], "z_prompt_tag": "ok", "seed": 7, "a_steps": 10},
                    },
                    "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "out"}},
                }
            )
        )
        rc_val, env_val = _invoke_json(
            ["--json", "validate", "--workflow", str(wf), "--where", "deployment:dep-stg-store"]
        )
        assert rc_val == 0, env_val
        assert env_val["data"]["valid"] is True
        rc_chk, env_chk = _invoke_json(["--json", "workflow", "check", str(wf), "--where", "deployment:dep-stg-store"])
        assert rc_chk == 0, env_chk
        assert env_chk["data"]["blocking"] == []
        assert env_chk["data"]["models"][0]["status"] == "present"
        assert env_chk["data"]["models"][0]["source"] == "yours"
        assert env_chk["data"]["verdict"] == "covered_needs_check"
        asset_calls = [u for u in calls if "/api/assets" in u]
        assert len(asset_calls) == 2
        assert all(u.startswith("https://stagingcloud.comfy.org/api/assets?") for u in asset_calls)
        assert all("https://cloud.comfy.org" not in u for u in calls)

    def test_exact_ready_added_model_preserved_when_optional_store_lookup_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-added-fallback",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
                "addedModels": [
                    {
                        "filename": "confirmed_ready.safetensors",
                        "status": "ready",
                        "sizeBytes": 2048,
                    }
                ],
                "readsWorkspaceModelStore": True,
            },
            assets_status=502,
        )
        exact_wf = tmp_path / "exact_ready.json"
        exact_wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "confirmed_ready.safetensors"},
                    },
                    "2": {
                        "class_type": "KSampler",
                        "inputs": {"model": ["1", 0], "z_prompt_tag": "ok", "seed": 7, "a_steps": 10},
                    },
                    "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "out"}},
                }
            )
        )
        rc_val, env_val = _invoke_json(
            ["--json", "validate", "--workflow", str(exact_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_val == 0, env_val
        assert env_val["data"]["valid"] is True

        rc_chk, env_chk = _invoke_json(
            ["--json", "workflow", "check", str(exact_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_chk == 0, env_chk
        assert env_chk["data"]["blocking"] == []
        assert env_chk["data"]["models"][0]["status"] == "present"
        assert env_chk["data"]["models"][0]["source"] == "yours"
        assert env_chk["data"]["verdict"] == "covered_needs_check"

        # A model whose availability depends on the failing workspace store still fails both commands.
        store_dependent_wf = tmp_path / "store_dependent.json"
        store_dependent_wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "needs_store.safetensors"},
                    },
                    "2": {
                        "class_type": "KSampler",
                        "inputs": {"model": ["1", 0], "z_prompt_tag": "ok", "seed": 7, "a_steps": 10},
                    },
                    "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "out"}},
                }
            )
        )
        rc_val_fail, env_val_fail = _invoke_json(
            ["--json", "validate", "--workflow", str(store_dependent_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_val_fail == 1, env_val_fail
        assert env_val_fail["data"]["valid"] is False

        rc_chk_fail, env_chk_fail = _invoke_json(
            ["--json", "workflow", "check", str(store_dependent_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_chk_fail == 1, env_chk_fail
        assert env_chk_fail["ok"] is False
        assert env_chk_fail["where"] is None
        assert env_chk_fail["error"]["details"]["phase"] == "preflight"
        assert env_chk_fail["error"]["details"]["validation_phase"] == "preflight"
        assert env_chk_fail["error"]["details"]["requested_target"] == "deployment:dep-demo-001"
        assert env_chk_fail["error"]["details"]["catalog"] == {
            "release_id": "rel-added-fallback",
            "coverage": "complete",
        }

    def test_workflow_check_qualifies_covered_with_remaps_when_partial_catalog_leaves_node_unverified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        catalog_with_subdir_model = json.dumps(
            {
                "CheckpointLoaderSimple": {
                    "input": {
                        "required": {
                            "ckpt_name": [["sub/base_v1.safetensors"]],
                        }
                    },
                    "output": ["MODEL"],
                    "output_is_list": [False],
                    "output_name": ["MODEL"],
                    "name": "CheckpointLoaderSimple",
                    "category": "loaders",
                    "output_node": False,
                },
            }
        ).encode("utf-8")
        _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-remap-partial",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
            },
            catalog_bytes=catalog_with_subdir_model,
            catalog_complete=False,
        )
        remap_plus_unlisted_wf = tmp_path / "remap_plus_unlisted.json"
        remap_plus_unlisted_wf.write_text(
            json.dumps(
                {
                    "1": {
                        "class_type": "CheckpointLoaderSimple",
                        "inputs": {"ckpt_name": "base_v1.safetensors"},
                    },
                    "2": {
                        "class_type": "UnlistedCustomOutput",
                        "inputs": {"model": ["1", 0]},
                    },
                }
            )
        )
        rc, env = _invoke_json(
            ["--json", "workflow", "check", str(remap_plus_unlisted_wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc == 0, env
        assert env["data"]["verdict"] == "covered_needs_check"
        assert env["data"]["models"][0]["status"] == "remap"
        assert env["data"]["models"][0]["cloud_value"] == "sub/base_v1.safetensors"
        _validate_envelope_and_command_schema(env, "comfy workflow check")

        pretty = CliRunner().invoke(
            cmdline.app,
            ["--no-json", "workflow", "check", str(remap_plus_unlisted_wf), "--where", "deployment:dep-demo-001"],
            env={"NO_COLOR": "1", "COMFY_OUTPUT": "pretty", "AI_AGENT": ""},
        )
        assert pretty.exit_code == 0, pretty.output
        assert "remap node 1: base_v1.safetensors -> sub/base_v1.safetensors" in pretty.output
        assert "Release catalogue coverage is partial" in pretty.output

    def test_pending_move_with_remapped_and_unchecked_models_qualifies_verdict_and_partial_catalog_detects_paid_nodes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        catalog_with_two_loaders = json.dumps(
            {
                "CheckpointLoaderSimple": {
                    "input": {"required": {"ckpt_name": [["sub/base_v1.safetensors"]]}},
                    "output": ["MODEL"],
                    "output_is_list": [False],
                    "output_name": ["MODEL"],
                    "name": "CheckpointLoaderSimple",
                    "category": "loaders",
                    "output_node": False,
                },
                "VAELoader": {
                    "input": {"required": {"vae_name": [["ae.safetensors"]]}},
                    "output": ["VAE"],
                    "output_is_list": [False],
                    "output_name": ["VAE"],
                    "name": "VAELoader",
                    "category": "loaders",
                    "output_node": False,
                },
                "SaveImage": {
                    "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING"]}},
                    "output": [],
                    "output_is_list": [],
                    "output_name": [],
                    "name": "SaveImage",
                    "category": "image",
                    "output_node": True,
                },
            }
        ).encode("utf-8")
        _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-move-remap",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
                "pendingUpdate": {"kind": "promote", "releaseId": "rel-incoming"},
            },
            catalog_bytes=catalog_with_two_loaders,
            catalog_complete=True,
        )
        wf = tmp_path / "move_remap_unchecked.json"
        wf.write_text(
            json.dumps(
                {
                    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base_v1.safetensors"}},
                    "2": {"class_type": "VAELoader", "inputs": {"vae_name": "incoming_only_vae.safetensors"}},
                    "3": {"class_type": "BeebleSwitchXImageEdit", "inputs": {"model": ["1", 0]}},
                    "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "out"}},
                }
            )
        )
        rc_chk, env_chk = _invoke_json(["--json", "workflow", "check", str(wf), "--where", "deployment:dep-demo-001"])
        assert rc_chk == 0, env_chk
        assert env_chk["data"]["verdict"] == "covered_needs_check"

        rc_val, env_val = _invoke_json(
            ["--json", "validate", "--workflow", str(wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_val == 0, env_val
        assert env_val["data"]["spends_credits"] is True
        assert env_val["data"]["partner_nodes"] == ["BeebleSwitchXImageEdit"]

        # When readsWorkspaceModelStore is true and /api/assets fails, pending_move must NOT erase the store failure.
        _install_mock_services(
            monkeypatch,
            deployment={
                "id": "dep-demo-001",
                "status": "ready",
                "releaseId": "rel-move-store-fail",
                "endpointUrl": "https://dep-demo-001.run.comfy.app",
                "pendingUpdate": {"kind": "promote", "releaseId": "rel-incoming"},
                "readsWorkspaceModelStore": True,
            },
            catalog_bytes=catalog_with_two_loaders,
            catalog_complete=True,
            assets_status=502,
        )
        rc_val_fail, env_val_fail = _invoke_json(
            ["--json", "validate", "--workflow", str(wf), "--where", "deployment:dep-demo-001"]
        )
        assert rc_val_fail == 1, env_val_fail
        assert env_val_fail["data"]["valid"] is False


def test_logs_tail_uses_captured_deployment_log(monkeypatch):
    calls = _install_mock_services(monkeypatch)
    rc, env = _invoke_json(["--json", "logs", "--tail", "1", "--where", "deployment:dep-demo-001"])
    assert rc == 0 and env["where"] is None
    assert calls[-1].endswith("/deployments/dep-demo-001/logs")
    assert env["data"]["deployment_id"] == "dep-demo-001"
    assert env["data"]["lines"] == ["last\n"]
    assert not env["data"]["truncated"]


@pytest.mark.parametrize("alias", ["model", "models"])
def test_folder_union_is_scoped_and_deduplicated(monkeypatch, alias):
    dep = {
        "id": "dep-demo-001",
        "status": "ready",
        "releaseId": "rel-12",
        "endpointUrl": "https://dep-demo-001.run.comfy.app",
        "readsWorkspaceModelStore": True,
        "addedModels": [
            {"type": "checkpoints", "filename": "added.safetensors", "status": "ready"},
            {"type": "checkpoints", "filename": "pending.safetensors", "status": "pending"},
        ],
    }
    _install_mock_services(
        monkeypatch,
        deployment=dep,
        assets_rows=[
            {"name": name, "tags": ["models", "checkpoints"]} for name in ("added.safetensors", "workspace.safetensors")
        ],
    )
    prefix = ["--json", "--where", "deployment:dep-demo-001", alias]
    rc, env = _invoke_json([*prefix, "list-folders"])
    assert rc == 0 and env["where"] is None
    assert "checkpoints" in [r["name"] for r in env["data"]["folders"]]
    rc, env = _invoke_json([*prefix, "list-folder", "checkpoints"])
    assert rc == 0 and env["data"]["catalog"]["coverage"] == "complete"
    assert [f["name"] for f in env["data"]["files"]] == [
        "added.safetensors",
        "sealed_base.safetensors",
        "workspace.safetensors",
    ]


@pytest.mark.parametrize("complete", [True, False])
def test_deployment_model_and_template_checks(monkeypatch, tmp_path, complete):
    _install_mock_services(monkeypatch, catalog_complete=complete)
    target = "deployment:dep-demo-001"
    wf = tmp_path / "wf.json"
    wf.write_text('{"1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"sealed_base.safetensors"}}}')
    prefix = ["--json", "--where", target]
    rc, env = _invoke_json([*prefix, "workflow", "models", str(wf)])
    assert rc == 0, env
    assert env["data"]["models"][0]["status"] == "present" and env["where"] is None
    wf.write_text(wf.read_text().replace("sealed_base.safetensors", "manifest.safetensors"))
    rc, env = _invoke_json([*prefix, "workflow", "models", str(wf)])
    assert rc == 0 and env["data"]["models"][0]["status"] == "present"
    row = {"name": "demo", "title": "demo"}
    template = {
        "nodes": [
            {
                "type": "CheckpointLoaderSimple",
                "id": 1,
                "widgets_values": ["manifest.safetensors"],
            }
        ],
        "links": [],
    }
    monkeypatch.setattr("comfy_cli.command.templates._load_gallery", lambda *a, **kw: [{"templates": [row]}])
    monkeypatch.setattr("comfy_cli.command.templates._template_workflow", lambda *a, **kw: (row, template))
    monkeypatch.setattr("comfy_cli.command.templates._fetch_template_workflow", lambda name: json.dumps(template))
    for args in [["check", "demo"], ["get", "--where", "name=demo"]]:
        rc, env = _invoke_json([*prefix, "templates", *args])
        assert rc == 0, env
        assert env["data"]["models"]["present"] == ["manifest.safetensors"]
        assert env["data"]["verdict"] == ("runnable" if complete else "unknown")
        assert env["data"]["catalog"]["release_id"] == "rel-12"


def test_edit_uses_release_widget_order(monkeypatch, tmp_path):
    calls = _install_mock_services(monkeypatch)
    wf = tmp_path / "ui.json"
    wf.write_text('{"nodes":[],"links":[],"last_node_id":0,"last_link_id":0}')
    target = "deployment:dep-demo-001"
    rc, env = _invoke_json(["--json", "workflow", "add-node", str(wf), "EmptyImage", "--where", target])
    assert rc == 0, env
    assert env["where"] is None and env["data"]["catalog"]["release_id"] == "rel-12"
    assert any("/releases/rel-12/catalog" in url for url in calls)
    rc, env = _invoke_json(
        [
            "--json",
            "--where",
            target,
            "workflow",
            "set-widget",
            str(wf),
            f"{json.loads(wf.read_text())['nodes'][0]['id']}.height",
            "128",
        ]
    )
    assert rc == 0, env
    assert json.loads(wf.read_text())["nodes"][0]["widgets_values"] == [512, 128, 1, 0]


@pytest.mark.parametrize(
    "args", [["assets", "library", "ls"], ["workflow", "list"], ["model", "search"], ["models", "search"]]
)
def test_workspace_commands_name_authenticated_scope(monkeypatch, args):
    calls = _install_mock_services(monkeypatch)
    rc, env = _invoke_json(["--json", "--where", "deployment:dep-demo-001", *args])
    assert rc == 0, env
    assert env["where"] is None
    assert env["data"]["workspace_id"] == "w-demo"
    assert env["data"]["account_id"] == "account-1"
    assert env["data"]["deployment_id"] == "dep-demo-001"
    assert calls[-1].startswith("https://cloud.comfy.org/api/")


def test_workspace_mismatch_stops_before_delete(monkeypatch):
    calls = _install_mock_services(
        monkeypatch,
        deployment={
            "id": "dep-demo-001",
            "workspaceId": "w-other",
            "status": "ready",
            "releaseId": "rel-12",
            "endpointUrl": "https://dep-demo-001.run.comfy.app",
        },
    )
    rc, env = _invoke_json(["--json", "--where", "deployment:dep-demo-001", "workflow", "delete", "workflow-1"])
    assert rc == 1 and env["error"]["code"] == "deploy_forbidden", env
    assert calls[-1].endswith("/workspaces/current")
