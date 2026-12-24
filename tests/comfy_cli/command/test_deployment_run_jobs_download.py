"""Deployment-targeted `run`, `jobs status/wait` and `download`.

All services are faked at the HTTP opener, so each test proves which hosts
were called, that a bearer token reached comfy-deploy, comfy-builder and the
deployment host, and that refusals made no data-plane request.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from comfy_cli import cmdline
from comfy_cli import where as where_module

_CATALOG = json.dumps(
    {
        "EmptyImage": {
            "input": {"required": {"width": ["INT", {"default": 512}], "height": ["INT", {"default": 512}]}},
            "output": ["IMAGE"],
            "name": "EmptyImage",
            "category": "image",
        },
        "SaveImage": {
            "input": {"required": {"images": ["IMAGE"], "filename_prefix": ["STRING", {"default": "x"}]}},
            "output": [],
            "name": "SaveImage",
            "category": "image",
            "output_node": True,
        },
    }
).encode()

_WORKFLOW = {
    "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64}},
    "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "t"}},
}


class _Resp:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def readline(self, n: int = -1) -> bytes:
        return self._buf.readline(n)

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: Any) -> bool:
        return False


class _Opener:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _Resp:
        return self._handler(req, timeout=timeout)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_SECRETS_PATH", str(tmp_path / "secrets.json"))
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "bearer-token-1")
    monkeypatch.delenv("COMFY_CLOUD_API_KEY", raising=False)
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


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    deployment_status: str = "ready",
    catalog_complete: bool = True,
    submit_status: int = 201,
    job_status: str = "succeeded",
) -> dict[str, Any]:
    dep = {
        "id": "dep-demo-001",
        "status": deployment_status,
        "releaseId": "rel-12",
        "endpointUrl": "https://dep-demo-001.run.comfy.app",
    }
    job = {
        "id": "job-1",
        "status": job_status,
        "deployment_id": "dep-demo-001",
        "release_id": "rel-12",
        "outputs": [
            {
                "id": "out-1",
                "node_id": "2",
                "type": "image",
                "name": "t_00001.png",
                "url": "https://dep-demo-001.run.comfy.app/api/v2/outputs/out-1",
            }
        ],
        "urls": {
            "self": "/api/v2/jobs/job-1",
            "events": "/api/v2/jobs/job-1/events",
            "cancel": "/api/v2/jobs/job-1/cancel",
        },
    }
    calls: list[dict[str, Any]] = []

    def _open(req: urllib.request.Request, timeout: float = 30.0) -> _Resp:
        url = req.full_url
        body = req.data
        calls.append(
            {
                "url": url,
                "method": req.get_method(),
                "auth": req.get_header("Authorization"),
                "body": json.loads(body) if body else None,
            }
        )
        if "/v1/deployments/" in url:
            return _Resp(json.dumps(dep).encode())
        if "/v1/releases/" in url and "/catalog" in url:
            return _Resp(_CATALOG, headers={"X-Catalog-Complete": "true" if catalog_complete else "false"})
        if url.endswith("/api/v2/jobs") and req.get_method() == "POST":
            if submit_status >= 400:
                raise urllib.error.HTTPError(url, submit_status, "err", Message(), io.BytesIO(b"{}"))
            return _Resp(json.dumps({**job, "status": "queued"}).encode(), status=201)
        if "/api/v2/jobs/" in url and "/events" in url:
            return _Resp(b"")
        if "/api/v2/jobs/" in url:
            return _Resp(json.dumps(job).encode())
        if "/api/v2/outputs/" in url:
            return _Resp(b"PNGDATA")
        raise AssertionError(f"unexpected network call: {url}")

    monkeypatch.setattr("comfy_cli.http._AUTHED_OPENER", _Opener(_open))
    monkeypatch.setattr("comfy_cli.http._PLAIN_OPENER", _Opener(_open))
    monkeypatch.setattr(urllib.request, "urlopen", _open)
    monkeypatch.setattr(
        urllib.request.OpenerDirector, "open", lambda self_opener, req, timeout=30.0: _open(req, timeout=timeout)
    )
    return {"calls": calls, "job": job, "dep": dep}


def _invoke(argv: list[str]) -> tuple[int, dict[str, Any]]:
    result = CliRunner().invoke(cmdline.app, argv, env={"NO_COLOR": "1", "COMFY_OUTPUT": "json", "AI_AGENT": "1"})
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        f"{result.exception!r}\n{result.stdout}\n{result.stderr}"
    )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    return result.exit_code, json.loads(lines[-1])


def _wf(tmp_path: Path, workflow: dict[str, Any] | None = None) -> str:
    p = tmp_path / "wf.json"
    p.write_text(json.dumps(workflow or _WORKFLOW))
    return str(p)


def _assert_receipt(data: dict[str, Any]) -> None:
    assert data["requested_target"] == "deployment:dep-demo-001"
    assert data["selection_mode"] == "explicit"
    assert data["job_backend"] == "gateway"
    assert data["deployment_id"] == "dep-demo-001"
    assert data["release_id"] == "rel-12"
    assert data["catalog"] == {"release_id": "rel-12", "coverage": "complete"}


class TestDeploymentRun:
    def test_run_submits_and_returns_receipt_with_bearer_on_all_hosts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch)
        rc, env = _invoke(["--json", "run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["where"] is None
        data = env["data"]
        assert data["prompt_id"] == "job-1"
        _assert_receipt(data)
        urls = [c["url"] for c in svc["calls"]]
        assert any("/v1/deployments/" in u for u in urls), urls  # comfy-deploy
        assert any("/v1/releases/" in u and "/catalog" in u for u in urls), urls  # comfy-builder
        assert any("dep-demo-001.run.comfy.app/api/v2/jobs" in u for u in urls), urls  # deployment host
        service_calls = [
            c
            for c in svc["calls"]
            if "/v1/deployments/" in c["url"] or "/catalog" in c["url"] or "/api/v2/jobs" in c["url"]
        ]
        assert len(service_calls) == 3, svc["calls"]
        assert all(
            isinstance(c["auth"], str)
            and c["auth"].startswith("Bearer ")
            and c["auth"].removeprefix("Bearer ").lower() == "bearer-token-1"
            for c in service_calls
        ), [repr(c["auth"]) for c in service_calls]

    def test_run_unknown_outcome_is_reported_and_never_resubmitted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch, submit_status=500)
        rc, env = _invoke(["--json", "run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001"])
        assert rc == 1
        assert env["where"] is None
        err = env["error"]
        assert err["code"] == "deploy_job_submit_unknown"
        assert err["details"]["job_created"] == "unknown"
        assert err["details"]["deployment_id"] == "dep-demo-001"
        posts = [c for c in svc["calls"] if c["method"] == "POST" and c["url"].endswith("/api/v2/jobs")]
        assert len(posts) == 1

    def test_run_not_ready_deployment_is_refused_before_submit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch, deployment_status="building")
        rc, env = _invoke(["--json", "run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001"])
        assert rc == 1
        assert env["error"]["code"] == "deploy_not_ready"
        assert not [c for c in svc["calls"] if c["method"] == "POST"]

    def test_run_partial_catalog_never_claims_a_missing_node(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _install(monkeypatch, catalog_complete=False)
        wf = {**_WORKFLOW, "3": {"class_type": "NoSuchNode", "inputs": {}}}
        rc, env = _invoke(["--json", "run", "--workflow", _wf(tmp_path, wf), "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["data"]["catalog"]["coverage"] == "partial"

    def test_run_with_output_node_ids_submits_only_the_target_subgraph(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch)
        wf = {
            **_WORKFLOW,
            "3": {"class_type": "EmptyImage", "inputs": {"width": 32, "height": 32}},
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "other"}},
        }
        rc, env = _invoke(
            [
                "--json",
                "run",
                "--workflow",
                _wf(tmp_path, wf),
                "--where",
                "deployment:dep-demo-001",
                "--output-node-ids",
                "2",
            ]
        )
        assert rc == 0, env
        posts = [c for c in svc["calls"] if c["method"] == "POST"]
        assert len(posts) == 1
        submitted = posts[0]["body"]["workflow"]
        assert set(submitted) == {"1", "2"}, submitted

    def test_run_complete_catalog_refuses_a_missing_node_before_submit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch, catalog_complete=True)
        wf = {**_WORKFLOW, "3": {"class_type": "NoSuchNode", "inputs": {}}}
        rc, env = _invoke(["--json", "run", "--workflow", _wf(tmp_path, wf), "--where", "deployment:dep-demo-001"])
        assert rc == 1
        assert env["error"]["code"] == "workflow_unknown_nodes"
        assert not [c for c in svc["calls"] if c["method"] == "POST"]


class TestDeploymentJobsAndDownload:
    def test_jobs_status_carries_receipt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch)
        rc, env = _invoke(["--json", "jobs", "status", "job-1", "--where", "deployment:dep-demo-001"])
        assert rc == 0, env
        assert env["where"] is None
        assert env["data"]["status"] == "completed"
        _assert_receipt(env["data"])

    def test_jobs_wait_completes_with_receipt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch)
        rc, env = _invoke(
            ["--json", "jobs", "wait", "job-1", "--where", "deployment:dep-demo-001", "--poll-interval", "0.01"]
        )
        assert rc == 0, env
        assert env["where"] is None
        assert env["data"]["jobs"][0]["status"] == "completed"
        _assert_receipt(env["data"])

    def test_download_url_only_and_files(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _install(monkeypatch)
        rc, env = _invoke(["--json", "download", "job-1", "--where", "deployment:dep-demo-001", "--url-only"])
        assert rc == 0, env
        assert env["where"] is None
        _assert_receipt(env["data"])
        out = tmp_path / "out"
        rc, env = _invoke(["--json", "download", "job-1", "--where", "deployment:dep-demo-001", "--out-dir", str(out)])
        assert rc == 0, env
        assert (out / "t_00001.png").read_bytes() == b"PNGDATA"

    def test_jobs_ls_still_refuses_until_auo_16(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch)
        rc, env = _invoke(["--json", "jobs", "ls", "--where", "deployment:dep-demo-001"])
        assert rc == 1
        assert env["error"]["code"] == "where_unsupported"
