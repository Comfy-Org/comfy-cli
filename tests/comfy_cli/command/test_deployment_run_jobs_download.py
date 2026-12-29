"""Deployment-targeted `run`, `jobs status/wait` and `download`.

All services are faked at the HTTP opener, so each test proves which hosts
were called, that a bearer token reached comfy-deploy, comfy-builder and the
deployment host, and that refusals made no data-plane request.

A 401 from the deployment host is retried once with a refreshed token only for
a stored sign-in. ``COMFY_CLOUD_AUTH_TOKEN`` is sent unchanged and never
refreshed (``credentials.platform_env_token``), so its 401 surfaces.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from comfy_cli import cmdline
from comfy_cli import where as where_module
from comfy_cli.auth.store import CloudSession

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
    unauthorized_once: bool = False,
    block_job_reads: threading.Event | None = None,
    job_read_error: Exception | None = None,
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
    rejected: list[str] = []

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
        if "/api/v2/assets/by-hash/" in url:
            return _Resp(b"")
        if url.endswith("/api/v2/assets/from-hash"):
            return _Resp(b'{"id":"a-1","file_path":"input.png"}')
        if url.endswith("/api/v2/jobs") and req.get_method() == "POST":
            if submit_status >= 400:
                raise urllib.error.HTTPError(url, submit_status, "err", Message(), io.BytesIO(b"{}"))
            return _Resp(json.dumps({**job, "status": "queued"}).encode(), status=201)
        if "/api/v2/jobs?limit=" in url:
            return _Resp(json.dumps({"jobs": [job]}).encode())
        if url.endswith("/api/v2/jobs/job-1/cancel"):
            return _Resp(json.dumps({**job, "status": "canceled"}).encode())
        if "/api/v2/jobs/" in url and "/events" in url:
            return _Resp(b"")
        if "/api/v2/jobs/" in url:
            if unauthorized_once and not rejected:
                rejected.append(url)
                raise urllib.error.HTTPError(url, 401, "Unauthorized", Message(), io.BytesIO(b"{}"))
            if job_read_error is not None:
                raise job_read_error
            if block_job_reads is not None:
                # Hold the watch here until the test is over, so a timed-out
                # watch thread makes no further request.
                block_job_reads.wait(60)
                raise AssertionError("job read released after the test")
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
    return {"calls": calls, "job": job, "dep": dep, "rejected": rejected}


_SIGNIN_BASE_URL = "https://cloud.comfy.org"


def _stored_sign_in(monkeypatch: pytest.MonkeyPatch, *, env_token: bool = False) -> dict[str, Any]:
    """A stored sign-in holding ``signin-old``; a forced refresh stores and returns ``signin-new``.

    With ``env_token`` the fixture's ``COMFY_CLOUD_AUTH_TOKEN`` stays set beside it.
    """
    if not env_token:
        monkeypatch.delenv("COMFY_CLOUD_AUTH_TOKEN", raising=False)
    state: dict[str, Any] = {"refreshes": 0}

    def _session(token: str) -> CloudSession:
        return CloudSession(
            base_url=_SIGNIN_BASE_URL,
            resource="comfy-cli",
            client_id="test",
            scope="openid",
            access_token=token,
            refresh_token="refresh-1",
            token_type="Bearer",
            expires_at=4102444800,
            saved_at="2026-01-01T00:00:00Z",
        )

    state["session"] = _session("signin-old")

    def _get_session(**_kwargs: Any) -> CloudSession:
        return state["session"]

    def _refreshed(rejected: str | None, **_kwargs: Any) -> str:
        state["refreshes"] += 1
        state["session"] = _session("signin-new")
        return "signin-new"

    monkeypatch.setattr("comfy_cli.credentials.get_session", _get_session)
    monkeypatch.setattr("comfy_cli.credentials.refreshed_access_token", _refreshed)
    return state


def _service_calls(calls: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The calls to comfy-deploy, comfy-builder and the deployment host, by service."""
    return {
        "deploy": [c for c in calls if "/v1/deployments/" in c["url"]],
        "builder": [c for c in calls if "/v1/releases/" in c["url"] and "/catalog" in c["url"]],
        "deployment": [c for c in calls if c["url"].startswith("https://dep-demo-001.run.comfy.app/api/v2/")],
    }


def _assert_bearer_on_all_hosts(calls: list[dict[str, Any]], token: str) -> None:
    by_service = _service_calls(calls)
    assert all(by_service.values()), {k: [c["url"] for c in v] for k, v in by_service.items()}
    for service, service_calls in by_service.items():
        for c in service_calls:
            assert c["auth"] == f"Bearer {token}", (service, c["url"], c["auth"])


def _job_reads(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c for c in calls if c["method"] == "GET" and c["url"].endswith("/api/v2/jobs/job-1")]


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


def _assert_full_receipt(data: dict[str, Any]) -> None:
    """Every context-contract field (@arch:AUO.V2A/logical.context-contract)."""
    _assert_receipt(data)
    assert data["prompt_id"] == "job-1"


def _assert_watch_lost(err: dict[str, Any]) -> None:
    """A read lost after submit is a runtime error naming the accepted job, never a resubmit hint."""
    details = err["details"]
    _assert_full_receipt(details)
    assert details["phase"] == "runtime"
    assert details["job_created"] is True
    assert "comfy jobs wait job-1 --where deployment:dep-demo-001" in err["hint"], err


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
        assert env["data"]["urls_need_credential"] is True
        out = tmp_path / "out"
        rc, env = _invoke(["--json", "download", "job-1", "--where", "deployment:dep-demo-001", "--out-dir", str(out)])
        assert rc == 0, env
        assert (out / "t_00001.png").read_bytes() == b"PNGDATA"

    def test_jobs_ls_with_flag(self, monkeypatch):
        _install(monkeypatch)
        rc, env = _invoke(["--json", "jobs", "ls", "--where", "deployment:dep-demo-001"])
        assert rc == 0
        assert env["data"]["jobs"][0]["prompt_id"] == "job-1"


class TestDeploymentRunWait:
    def test_run_wait_watches_returns_receipt_and_downloads_outputs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch)
        monkeypatch.chdir(tmp_path)
        from comfy_cli.command import deploy_run_watch

        watched: list[str] = []
        real_watch = deploy_run_watch.watch_job

        def _spy(request: Any, *args: Any, **kwargs: Any) -> Any:
            watched.append(request.events_url)
            return real_watch(request, *args, **kwargs)

        monkeypatch.setattr(deploy_run_watch, "watch_job", _spy)
        rc, env = _invoke(
            ["--json", "run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001", "--wait"]
        )
        assert rc == 0, env
        assert env["where"] is None
        data = env["data"]
        assert data["status"] == "completed"
        _assert_full_receipt(data)
        # The watch is deploy run's (deploy_events.watch_job) on the deployment host.
        assert watched == ["https://dep-demo-001.run.comfy.app/api/v2/jobs/job-1/events"]
        urls = [c["url"] for c in svc["calls"]]
        assert "https://dep-demo-001.run.comfy.app/api/v2/jobs/job-1/events" in urls
        assert _job_reads(svc["calls"])
        assert data["outputs"] == [
            {
                "node_id": "2",
                "name": "t_00001.png",
                "type": "image",
                "id": "out-1",
                "path": str(Path("outputs") / "t_00001.png"),
            }
        ]
        assert (tmp_path / "outputs" / "t_00001.png").read_bytes() == b"PNGDATA"
        _assert_bearer_on_all_hosts(svc["calls"], "bearer-token-1")

    def test_run_wait_timeout_reports_the_job_locator(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        release = threading.Event()
        try:
            svc = _install(monkeypatch, block_job_reads=release)
            rc, env = _invoke(
                [
                    "--json",
                    "run",
                    "--workflow",
                    _wf(tmp_path),
                    "--where",
                    "deployment:dep-demo-001",
                    "--wait",
                    "--timeout",
                    "1",
                ]
            )
        finally:
            release.set()
        assert rc == 1, env
        assert env["where"] is None
        err = env["error"]
        assert err["code"] == "deploy_server_error"
        assert "1 seconds" in err["message"]
        details = err["details"]
        assert details["timeout"] == 1
        # A timed-out wait keeps the IDs, so the caller can wait again.
        _assert_full_receipt(details)
        posts = [c for c in svc["calls"] if c["method"] == "POST" and c["url"].endswith("/api/v2/jobs")]
        assert len(posts) == 1

    @pytest.mark.parametrize(
        "read_error",
        [urllib.error.URLError("connection reset"), TimeoutError("read timed out")],
        ids=["url_error", "timeout_error"],
    )
    def test_run_wait_unreachable_job_read_is_a_deploy_error_not_a_crash(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, read_error: Exception
    ) -> None:
        # The watch retries transport errors with backoff, then re-raises them;
        # they must surface as a deploy_* error pointing at the accepted job.
        # A TimeoutError from the read is not the --timeout deadline (on
        # Python 3.11+ it is the same class as concurrent.futures.TimeoutError).
        monkeypatch.setattr("time.sleep", lambda _s: None)
        svc = _install(monkeypatch, job_read_error=read_error)
        rc, env = _invoke(
            ["--json", "run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001", "--wait"]
        )
        assert rc == 1, env
        assert env["where"] is None
        err = env["error"]
        assert err["code"] == "deploy_server_error", err
        assert "could not reach the deployment host" in err["message"], err
        assert "timeout" not in err["details"], err
        _assert_watch_lost(err)
        posts = [c for c in svc["calls"] if c["method"] == "POST" and c["url"].endswith("/api/v2/jobs")]
        assert len(posts) == 1


class TestDeploymentJobsWaitAndDownloadBearer:
    def test_jobs_wait_sends_bearer_to_every_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        svc = _install(monkeypatch)
        rc, env = _invoke(
            ["--json", "jobs", "wait", "job-1", "--where", "deployment:dep-demo-001", "--poll-interval", "0.01"]
        )
        assert rc == 0, env
        _assert_bearer_on_all_hosts(svc["calls"], "bearer-token-1")

    def test_download_sends_bearer_to_every_host_and_the_output(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        svc = _install(monkeypatch)
        rc, env = _invoke(
            ["--json", "download", "job-1", "--where", "deployment:dep-demo-001", "--out-dir", str(tmp_path / "o")]
        )
        assert rc == 0, env
        _assert_bearer_on_all_hosts(svc["calls"], "bearer-token-1")
        output_reads = [c for c in svc["calls"] if "/api/v2/outputs/out-1" in c["url"]]
        assert [c["auth"] for c in output_reads] == ["Bearer bearer-token-1"]


_WAIT_ARGV = ["jobs", "wait", "job-1", "--where", "deployment:dep-demo-001", "--poll-interval", "0.01"]


class TestDeploymentHost401:
    """A 401 from the deployment host: refreshed once for a stored sign-in, surfaced for the env token."""

    @pytest.mark.parametrize("command", ["run --wait", "jobs wait", "download"])
    def test_stored_sign_in_retries_with_the_refreshed_token(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
    ) -> None:
        sign_in = _stored_sign_in(monkeypatch)
        svc = _install(monkeypatch, unauthorized_once=True)
        monkeypatch.chdir(tmp_path)
        argv = {
            "run --wait": ["run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001", "--wait"],
            "jobs wait": _WAIT_ARGV,
            "download": ["download", "job-1", "--where", "deployment:dep-demo-001", "--out-dir", str(tmp_path / "o")],
        }[command]
        rc, env = _invoke(["--json", *argv])
        assert rc == 0, env
        assert env["where"] is None
        assert sign_in["refreshes"] == 1
        reads = _job_reads(svc["calls"])
        assert svc["rejected"] == [reads[0]["url"]]
        assert reads[0]["auth"] == "Bearer signin-old"
        assert reads[1]["auth"] == "Bearer signin-new"
        # Every deployment-host request after the refresh carries the new token.
        after = svc["calls"][svc["calls"].index(reads[1]) :]
        assert all(c["auth"] == "Bearer signin-new" for c in after if "dep-demo-001.run.comfy.app" in c["url"]), [
            (c["url"], c["auth"]) for c in after
        ]
        # The control plane was read with the sign-in before the job read.
        by_service = _service_calls(svc["calls"])
        assert by_service["deploy"] and by_service["builder"]
        assert all(c["auth"] == "Bearer signin-old" for c in by_service["deploy"] + by_service["builder"])
        data = env["data"]
        assert data["deployment_id"] == "dep-demo-001"
        assert data["release_id"] == "rel-12"

    @pytest.mark.parametrize("command", ["run --wait", "jobs wait", "download"])
    def test_env_token_is_sent_unchanged_and_never_refreshed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
    ) -> None:
        # A stored sign-in sits beside COMFY_CLOUD_AUTH_TOKEN; neither its token
        # nor a refresh may stand in for the handed-in token.
        sign_in = _stored_sign_in(monkeypatch, env_token=True)
        svc = _install(monkeypatch, unauthorized_once=True)
        monkeypatch.chdir(tmp_path)
        argv = {
            "run --wait": ["run", "--workflow", _wf(tmp_path), "--where", "deployment:dep-demo-001", "--wait"],
            "jobs wait": _WAIT_ARGV,
            "download": ["download", "job-1", "--where", "deployment:dep-demo-001", "--out-dir", str(tmp_path / "o")],
        }[command]
        rc, env = _invoke(["--json", *argv])
        assert rc == 1, env
        assert env["where"] is None
        assert env["error"]["code"] == "deploy_not_signed_in", env["error"]
        if command == "run --wait":
            _assert_watch_lost(env["error"])
        assert sign_in["refreshes"] == 0
        reads = _job_reads(svc["calls"])
        assert len(reads) == 1, [c["url"] for c in svc["calls"]]
        assert all(c["auth"] == "Bearer bearer-token-1" for c in svc["calls"] if c["auth"] is not None), [
            (c["url"], c["auth"]) for c in svc["calls"]
        ]
        _assert_bearer_on_all_hosts(svc["calls"], "bearer-token-1")


def test_deployment_upload_and_push(monkeypatch, tmp_path):
    state = _install(monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path("comfy.yaml").write_text("schema: project/1\n")
    Path("assets").mkdir()
    Path("assets/input.png").write_bytes(b"test")
    target = "deployment:dep-demo-001"
    for args, field in [(["upload", "assets/input.png"], "uploads"), (["assets", "push"], "pushed")]:
        rc, env = _invoke([*args, "--where", target])
        assert rc == 0 and env["where"] is None
        assert env["data"]["requested_target"] == target
        assert env["data"][field][0]["asset_id"] == "a-1"
        probe, mint = state["calls"][-2:]
        assert probe["method"] == "HEAD"
        assert mint["url"] == "https://dep-demo-001.run.comfy.app/api/v2/assets/from-hash"
        assert mint["auth"] == "Bearer bearer-token-1"
    lock = json.loads(Path(".comfy/assets.lock.json").read_text())["assets"]["input.png"]
    assert lock["where"] == target and lock["asset_id"] == "a-1"


@pytest.mark.parametrize(
    ("args", "suffix", "method", "status"),
    [
        (["ls"], "?limit=10", "GET", "completed"),
        (["watch", "job-1"], "/job-1", "GET", "completed"),
        (["cancel", "job-1"], "/job-1/cancel", "POST", "cancelled"),
    ],
)
def test_gateway_jobs(monkeypatch, args, suffix, method, status):
    state = _install(monkeypatch)
    rc, env = _invoke(["--where", "deployment:dep-demo-001", "jobs", *args])
    assert rc == 0 and env["where"] is None
    data = env["data"]
    row = data["jobs"][0] if args[0] == "ls" else data
    assert row["status"] == status and row["release_id"] == "rel-12"
    assert state["calls"][-1]["url"] == "https://dep-demo-001.run.comfy.app/api/v2/jobs" + suffix
    assert state["calls"][-1]["method"] == method


@pytest.mark.parametrize("entry", ["run-template", "generate"])
def test_template_and_generate_send_gateway_workflow(monkeypatch, entry):
    state = _install(monkeypatch)
    monkeypatch.setattr(
        "comfy_cli.command.templates._load_gallery", lambda *a, **kw: [{"templates": [{"name": "demo"}]}]
    )
    monkeypatch.setattr("comfy_cli.command.templates._fetch_template_workflow", lambda name: json.dumps(_WORKFLOW))
    monkeypatch.setattr("comfy_cli.command.generate.emit.build_workflow", lambda *a, **kw: _WORKFLOW)
    args = (
        ["run-template", "demo"] if entry == "run-template" else ["generate", "flux-pro", "--prompt", "test", "--yes"]
    )
    rc, env = _invoke(["--where", "deployment:dep-demo-001", *args, "--async"])
    assert rc == 0, env
    assert env["data"]["prompt_id"] == "job-1" and env["where"] is None
    assert state["calls"][-1]["url"] == "https://dep-demo-001.run.comfy.app/api/v2/jobs"


def test_background_watcher_records_gateway_state(monkeypatch, tmp_path):
    from comfy_cli import jobs_state

    _install(monkeypatch)
    monkeypatch.setattr(jobs_state, "state_dir", lambda: tmp_path)
    where = "deployment:dep-demo-001"
    jobs_state.write(jobs_state.new("job-1", client_id=None, workflow="test", where=where))
    result = CliRunner().invoke(cmdline.app, ["_watch", "_watch-job", "job-1", "--where", where, "--no-notify"])
    assert result.exit_code == 0, result.exception
    assert jobs_state.read("job-1").status == "completed"
    rc, env = _invoke(["jobs", "ls", "--local-only", "--where", where])
    assert rc == 0 and env["data"]["jobs"][0]["where"] == where


@pytest.mark.parametrize("release", ["prior-release", None])
def test_deployment_ls_reports_job_release_not_current_release(monkeypatch, release):
    state = _install(monkeypatch)
    del state["job"]["release_id"]
    state["job"]["release_ref"] = release
    rc, env = _invoke(["jobs", "ls", "--where", "deployment:dep-demo-001"])
    assert rc == 0
    assert env["data"]["jobs"][0]["release_id"] == (release or "unattested")


def test_urls_need_credential_is_per_origin():
    from comfy_cli.deploy_download import urls_need_credential

    endpoint = "https://dep-demo-001.run.comfy.app"
    assert urls_need_credential([f"{endpoint}/api/v2/outputs/out-1"], endpoint) is True
    assert urls_need_credential(["https://storage.googleapis.com/b/o.png?sig=x"], endpoint) is False
    assert urls_need_credential([], endpoint) is False
    assert urls_need_credential(["http://insecure.example/o.png"], endpoint) is True
