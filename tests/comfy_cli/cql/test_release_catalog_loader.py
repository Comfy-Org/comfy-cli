"""Unit tests for the Release catalogue loader, coverage rules, and Release-ID caching."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from comfy_cli.builder_api import BuilderClient, BuilderCredentialRefused
from comfy_cli.cql.loader import (
    last_deployment_catalog,
    load_deployment_catalog,
    release_catalog_cache_paths,
    resilient_load_object_info,
)
from comfy_cli.deploy_api_errors import DeployAPIError

_RAW_CATALOG_BYTES = (
    b"{\n"
    b'  "KSampler": {\n'
    b'    "input": {\n'
    b'      "required": {\n'
    b'        "z_first_widget": ["STRING", {"default": "alpha"}],\n'
    b'        "seed": ["INT", {"default": 0, "min": 0, "max": 18446744073709551615}],\n'
    b'        "a_third_widget": ["FLOAT", {"default": 1.5}]\n'
    b"      }\n"
    b"    },\n"
    b'    "output": ["LATENT"],\n'
    b'    "output_is_list": [false],\n'
    b'    "output_name": ["LATENT"],\n'
    b'    "name": "KSampler",\n'
    b'    "display_name": "KSampler",\n'
    b'    "description": "Sampler",\n'
    b'    "category": "sampling",\n'
    b'    "output_node": false\n'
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


class _FakeOpener:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def open(self, req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        return self._handler(req, timeout=timeout)


def _patch_openers(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    monkeypatch.setattr("comfy_cli.http._AUTHED_OPENER", _FakeOpener(handler))
    monkeypatch.setattr("comfy_cli.http._PLAIN_OPENER", _FakeOpener(handler))
    monkeypatch.setattr(urllib.request, "urlopen", handler)
    monkeypatch.setattr(
        urllib.request.OpenerDirector,
        "open",
        lambda self_opener, req, timeout=30.0: handler(req, timeout=timeout),
    )


def _http_error(url: str, code: int, body: bytes = b'{"error":"err","message":"failed"}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, f"HTTP {code}", Message(), io.BytesIO(body))


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_SECRETS_PATH", str(tmp_path / "secrets.json"))
    monkeypatch.setenv("COMFY_CLOUD_API_KEY", "comfyui-test-key")
    monkeypatch.delenv("COMFY_CLOUD_BASE_URL", raising=False)
    monkeypatch.delenv("COMFY_DEPLOY_URL", raising=False)
    monkeypatch.delenv("COMFY_BUILDER_URL", raising=False)
    monkeypatch.delenv("COMFY_DEPLOY_HOST_SUFFIXES", raising=False)
    monkeypatch.delenv("COMFY_OBJECT_INFO_FILE", raising=False)


class TestBuilderGetReleaseCatalog:
    def test_preserves_raw_bytes_key_order_and_u64_max(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[urllib.request.Request] = []

        def _fake_open(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
            seen.append(req)
            return _FakeHTTPResponse(_RAW_CATALOG_BYTES, headers={"X-Catalog-Complete": "true"})

        _patch_openers(monkeypatch, _fake_open)
        client = BuilderClient("https://platformapi.comfy.org/builder", "jwt-token")
        resp = client.get_release_catalog("rel-12")

        assert len(seen) == 1
        assert seen[0].full_url == "https://platformapi.comfy.org/builder/v1/releases/rel-12/catalog?partial=true"
        assert resp.complete is True
        assert resp.raw_bytes == _RAW_CATALOG_BYTES

        parsed = json.loads(resp.raw_bytes.decode("utf-8"))
        req_keys = list(parsed["KSampler"]["input"]["required"].keys())
        assert req_keys == ["z_first_widget", "seed", "a_third_widget"]
        assert parsed["KSampler"]["input"]["required"]["seed"][1]["max"] == 18446744073709551615

    def test_parses_partial_header_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_openers(
            monkeypatch,
            lambda req, timeout=30.0: _FakeHTTPResponse(_RAW_CATALOG_BYTES, headers={"x-catalog-complete": "false"}),
        )
        client = BuilderClient("https://platformapi.comfy.org/builder", "jwt-token")
        resp = client.get_release_catalog("rel-partial")
        assert resp.complete is False

    @pytest.mark.parametrize("bad_id", ["", "   ", ".", ".."])
    def test_rejects_empty_or_dot_only_release_ids(self, bad_id: str) -> None:
        client = BuilderClient("https://platformapi.comfy.org/builder", "jwt-token")
        with pytest.raises(ValueError, match="release_id"):
            client.get_release_catalog(bad_id)

    def test_refreshes_session_token_once_on_401(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tokens_seen: list[str | None] = []

        def _fake_open(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
            auth = req.get_header("Authorization")
            tokens_seen.append(auth)
            if len(tokens_seen) == 1:
                raise _http_error(req.full_url, 401)
            return _FakeHTTPResponse(_RAW_CATALOG_BYTES, headers={"X-Catalog-Complete": "true"})

        _patch_openers(monkeypatch, _fake_open)
        monkeypatch.setattr("comfy_cli.credentials.refreshed_access_token", lambda old: "fresh-jwt")

        client = BuilderClient("https://platformapi.comfy.org/builder", "expired-jwt")
        client._refreshes_on_401 = True
        resp = client.get_release_catalog("rel-12")
        assert resp.raw_bytes == _RAW_CATALOG_BYTES
        assert tokens_seen == ["Bearer expired-jwt", "Bearer fresh-jwt"]

    def test_raises_credential_refused_on_unrefreshable_401(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_openers(
            monkeypatch,
            lambda req, timeout=30.0: (_ for _ in ()).throw(_http_error(req.full_url, 401)),
        )
        client = BuilderClient("https://platformapi.comfy.org/builder", "static-jwt")
        with pytest.raises(BuilderCredentialRefused):
            client.get_release_catalog("rel-12")


class TestLoadDeploymentCatalog:
    def _route_http(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        deployments: dict[str, dict[str, Any]],
        catalogs: dict[str, list[tuple[int, bytes, dict[str, str]] | Exception]],
    ) -> list[str]:
        calls: list[str] = []

        def _fake_open(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
            url = req.full_url
            calls.append(url)
            for dep_id, record in deployments.items():
                if url.endswith(f"/v1/deployments/{dep_id}"):
                    return _FakeHTTPResponse(json.dumps(record).encode("utf-8"))
            for rel_id, queue in catalogs.items():
                if f"/v1/releases/{rel_id}/catalog" in url:
                    item = queue.pop(0) if len(queue) > 1 else queue[0]
                    if isinstance(item, Exception):
                        raise item
                    status, body, headers = item
                    if status >= 400:
                        raise _http_error(url, status, body)
                    return _FakeHTTPResponse(body, status=status, headers=headers)
            raise AssertionError(f"unexpected HTTP URL: {url}")

        _patch_openers(monkeypatch, _fake_open)
        return calls

    def test_complete_coverage_and_release_id_only_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-one": {
                    "id": "dep-one",
                    "status": "ready",
                    "releaseId": "rel-shared",
                    "endpointUrl": "https://dep-one.run.comfy.app",
                },
                "dep-two": {
                    "id": "dep-two",
                    "status": "ready",
                    "releaseId": "rel-shared",
                    "endpointUrl": "https://dep-two.run.comfy.app",
                },
            },
            catalogs={"rel-shared": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})]},
        )

        first = resilient_load_object_info(mode="deployment:dep-one")
        cat_one = last_deployment_catalog()
        assert cat_one is not None
        assert cat_one.coverage == "complete"
        assert cat_one.release_id == "rel-shared"
        assert list(first["KSampler"]["input"]["required"].keys()) == [
            "z_first_widget",
            "seed",
            "a_third_widget",
        ]
        assert first["KSampler"]["input"]["required"]["seed"][1]["max"] == 18446744073709551615

        raw_path, _ = release_catalog_cache_paths("https://platformapi.comfy.org/builder", "rel-shared")
        assert raw_path.read_bytes() == _RAW_CATALOG_BYTES

        # Second deployment serving the same immutable Release hits comfy-deploy
        # for its fresh deployment->Release mapping, then reuses the Release cache
        # with zero second builder calls.
        second = resilient_load_object_info(mode="deployment:dep-two")
        cat_two = last_deployment_catalog()
        assert cat_two is not None
        assert cat_two.coverage == "complete"
        assert second == first
        builder_calls = [u for u in calls if "/releases/" in u]
        deploy_calls = [u for u in calls if "/deployments/" in u]
        assert len(builder_calls) == 1
        assert len(deploy_calls) == 2

    def test_release_move_switches_cache_and_never_uses_stale_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dep_record: dict[str, Any] = {
            "id": "dep-move",
            "status": "ready",
            "releaseId": "rel-old",
            "endpointUrl": "https://dep-move.run.comfy.app",
        }
        new_bytes = json.dumps({"NewNode": {"input": {"required": {}}, "output": ["IMAGE"]}}).encode("utf-8")
        self._route_http(
            monkeypatch,
            deployments={"dep-move": dep_record},
            catalogs={
                "rel-old": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})],
                "rel-new": [(200, new_bytes, {"X-Catalog-Complete": "true"})],
            },
        )

        old_info = resilient_load_object_info(mode="deployment:dep-move")
        assert "KSampler" in old_info

        # Once the deployment serves rel-new, rel-old's cached catalogue is never used.
        dep_record["releaseId"] = "rel-new"
        new_info = resilient_load_object_info(mode="deployment:dep-move")
        assert list(new_info.keys()) == ["NewNode"]
        assert "KSampler" not in new_info
        cat = last_deployment_catalog()
        assert cat is not None and cat.release_id == "rel-new"

    def test_partial_coverage_when_pending_move_or_incomplete_header(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._route_http(
            monkeypatch,
            deployments={
                "dep-moving": {
                    "id": "dep-moving",
                    "status": "ready",
                    "releaseId": "rel-1",
                    "pendingUpdate": {
                        "releaseId": "rel-2",
                        "baseRevision": 1,
                        "status": "provisioning",
                        "since": "2026-12-23T00:00:00Z",
                    },
                    "endpointUrl": "https://dep-moving.run.comfy.app",
                },
                "dep-partial-hdr": {
                    "id": "dep-partial-hdr",
                    "status": "ready",
                    "releaseId": "rel-partial",
                    "endpointUrl": "https://dep-partial-hdr.run.comfy.app",
                },
            },
            catalogs={
                "rel-1": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})],
                "rel-partial": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "false"})],
            },
        )

        res_moving = load_deployment_catalog("dep-moving")
        assert res_moving.pending_move is True
        assert res_moving.coverage == "partial"
        assert "KSampler" in res_moving.object_info

        res_partial = load_deployment_catalog("dep-partial-hdr")
        assert res_partial.pending_move is False
        assert res_partial.coverage == "partial"
        assert "KSampler" in res_partial.object_info

    def test_unavailable_coverage_on_404_missing_release_and_bounded_retry_on_503(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-no-rel": {
                    "id": "dep-no-rel",
                    "status": "ready",
                    "releaseId": None,
                    "endpointUrl": "https://dep-no-rel.run.comfy.app",
                },
                "dep-404": {
                    "id": "dep-404",
                    "status": "ready",
                    "releaseId": "rel-none",
                    "endpointUrl": "https://dep-404.run.comfy.app",
                },
                "dep-503": {
                    "id": "dep-503",
                    "status": "ready",
                    "releaseId": "rel-down",
                    "endpointUrl": "https://dep-503.run.comfy.app",
                },
                "dep-recovered": {
                    "id": "dep-recovered",
                    "status": "ready",
                    "releaseId": "rel-flap",
                    "endpointUrl": "https://dep-recovered.run.comfy.app",
                },
            },
            catalogs={
                "rel-none": [(404, b'{"error":"NOT_FOUND"}', {})],
                "rel-down": [
                    (503, b'{"error":"UNAVAILABLE"}', {}),
                    (503, b'{"error":"UNAVAILABLE"}', {}),
                ],
                "rel-flap": [
                    urllib.error.URLError("transient reset"),
                    (200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"}),
                ],
            },
        )

        no_rel = load_deployment_catalog("dep-no-rel")
        assert no_rel.coverage == "unavailable"
        assert no_rel.object_info == {}

        not_captured = load_deployment_catalog("dep-404")
        assert not_captured.coverage == "unavailable"
        assert not_captured.object_info == {}
        assert len([u for u in calls if "rel-none" in u]) == 1  # 404 is not retried

        still_down = load_deployment_catalog("dep-503")
        assert still_down.coverage == "unavailable"
        assert still_down.object_info == {}
        assert len([u for u in calls if "rel-down" in u]) == 2  # initial + 1 bounded retry

        recovered = load_deployment_catalog("dep-recovered")
        assert recovered.coverage == "complete"
        assert "KSampler" in recovered.object_info
        assert len([u for u in calls if "rel-flap" in u]) == 2

    def test_bypasses_comfy_object_info_file_env_for_deployment_targets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        baked_cloud = tmp_path / "baked_cloud_oi.json"
        baked_cloud.write_text(json.dumps({"CloudOnlyNode": {"input": {"required": {}}, "output": ["IMAGE"]}}))
        monkeypatch.setenv("COMFY_OBJECT_INFO_FILE", str(baked_cloud))

        self._route_http(
            monkeypatch,
            deployments={
                "dep-isolated": {
                    "id": "dep-isolated",
                    "status": "ready",
                    "releaseId": "rel-isolated",
                    "endpointUrl": "https://dep-isolated.run.comfy.app",
                }
            },
            catalogs={"rel-isolated": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})]},
        )

        loaded = resilient_load_object_info(mode="deployment:dep-isolated")
        assert "KSampler" in loaded
        assert "CloudOnlyNode" not in loaded

    @pytest.mark.parametrize("status", ["stopped", "provisioning", "failed"])
    def test_not_ready_deployment_is_refused_and_never_started(
        self, status: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-idle": {
                    "id": "dep-idle",
                    "status": status,
                    "releaseId": "rel-1",
                    "endpointUrl": "https://dep-idle.run.comfy.app",
                }
            },
            catalogs={},
        )
        with pytest.raises(DeployAPIError) as exc_info:
            load_deployment_catalog("dep-idle")
        assert exc_info.value.code == "deploy_not_ready"
        assert exc_info.value.details["status"] == status
        assert all("/start" not in u and "/releases/" not in u for u in calls)

    def test_builder_403_reports_deploy_forbidden_not_sign_in_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._route_http(
            monkeypatch,
            deployments={
                "dep-403": {
                    "id": "dep-403",
                    "status": "ready",
                    "releaseId": "rel-403",
                    "endpointUrl": "https://dep-403.run.comfy.app",
                }
            },
            catalogs={"rel-403": [(403, b'{"error":"FORBIDDEN"}', {})]},
        )
        with pytest.raises(DeployAPIError) as exc_info:
            load_deployment_catalog("dep-403")
        assert exc_info.value.code == "deploy_forbidden"
        assert exc_info.value.status == 403

    def test_cross_environment_builder_url_is_refused_before_builder_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("COMFY_BUILDER_URL", "https://stagingplatformapi.comfy.org/builder")
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-prod": {
                    "id": "dep-prod",
                    "status": "ready",
                    "releaseId": "rel-prod",
                    "endpointUrl": "https://dep-prod.run.comfy.app",
                }
            },
            catalogs={},
        )
        with pytest.raises(DeployAPIError) as exc_info:
            load_deployment_catalog("dep-prod")
        assert exc_info.value.code == "deploy_endpoint_unknown"
        assert all("stagingplatformapi.comfy.org" not in u for u in calls)

    def test_staging_deployment_auto_selects_staging_builder_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://stagingcloud.comfy.org")
        monkeypatch.setenv("COMFY_DEPLOY_URL", "https://stagingplatformapi.comfy.org/deploy")
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-stg": {
                    "id": "dep-stg",
                    "status": "ready",
                    "releaseId": "rel-stg",
                    "endpointUrl": "https://dep-stg.stg.run.comfy.app",
                }
            },
            catalogs={"rel-stg": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})]},
        )
        res = load_deployment_catalog("dep-stg")
        assert res.coverage == "complete"
        assert any(u.startswith("https://stagingplatformapi.comfy.org/builder/") for u in calls)

    def test_missing_catalog_complete_header_fails_closed_as_partial_and_is_not_cached_forever(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-upgrade": {
                    "id": "dep-upgrade",
                    "status": "ready",
                    "releaseId": "rel-upgrade",
                    "endpointUrl": "https://dep-upgrade.run.comfy.app",
                }
            },
            catalogs={
                "rel-upgrade": [
                    (200, _RAW_CATALOG_BYTES, {}),  # missing X-Catalog-Complete header
                    (200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "false"}),
                    (200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"}),
                ]
            },
        )

        # 1. Missing X-Catalog-Complete -> partial, not cached
        first = load_deployment_catalog("dep-upgrade")
        assert first.coverage == "partial"
        raw_path, meta_path = release_catalog_cache_paths("https://platformapi.comfy.org/builder", "rel-upgrade")
        assert not raw_path.exists()
        assert not meta_path.exists()

        # 2. X-Catalog-Complete: false -> partial, still not cached permanently
        second = load_deployment_catalog("dep-upgrade")
        assert second.coverage == "partial"
        assert not raw_path.exists()

        # 3. X-Catalog-Complete: true -> complete, now cached
        third = load_deployment_catalog("dep-upgrade")
        assert third.coverage == "complete"
        assert raw_path.exists()

        # 4. Subsequent call hits Release-ID cache with zero extra builder calls
        fourth = load_deployment_catalog("dep-upgrade")
        assert fourth.coverage == "complete"
        assert len([u for u in calls if "rel-upgrade" in u]) == 3

    def test_invalid_utf8_metadata_falls_back_to_cache_miss_and_refetches(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw_path, meta_path = release_catalog_cache_paths("https://platformapi.comfy.org/builder", "rel-corrupt-meta")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(_RAW_CATALOG_BYTES)
        meta_path.write_bytes(b"\xff\xfeinvalid-utf8")

        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-meta": {
                    "id": "dep-meta",
                    "status": "ready",
                    "releaseId": "rel-corrupt-meta",
                    "endpointUrl": "https://dep-meta.run.comfy.app",
                }
            },
            catalogs={"rel-corrupt-meta": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})]},
        )
        res = load_deployment_catalog("dep-meta")
        assert res.coverage == "complete"
        assert any("rel-corrupt-meta" in u for u in calls)
        assert json.loads(meta_path.read_text(encoding="utf-8"))["complete"] is True

    def test_cross_environment_builder_url_is_refused_even_when_host_suffixes_overridden(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("COMFY_DEPLOY_HOST_SUFFIXES", ".run.comfy.app")
        monkeypatch.setenv("COMFY_BUILDER_URL", "https://stagingplatformapi.comfy.org/builder")
        calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-prod": {
                    "id": "dep-prod",
                    "status": "ready",
                    "releaseId": "rel-prod",
                    "endpointUrl": "https://dep-prod.run.comfy.app",
                }
            },
            catalogs={},
        )
        with pytest.raises(DeployAPIError) as exc_info:
            load_deployment_catalog("dep-prod")
        assert exc_info.value.code == "deploy_endpoint_unknown"
        assert all("stagingplatformapi.comfy.org" not in u for u in calls)

    def test_custom_suffix_binds_default_builder_to_deploy_control_plane_and_allows_explicit_builder_on_custom_plane(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Custom suffix + staging control plane + unset COMFY_BUILDER_URL -> STAGING_BUILDER_URL (never prod!)
        monkeypatch.setenv("COMFY_DEPLOY_HOST_SUFFIXES", ".private.example")
        monkeypatch.setenv("COMFY_DEPLOY_URL", "https://stagingplatformapi.comfy.org/deploy")
        monkeypatch.delenv("COMFY_BUILDER_URL", raising=False)
        stg_calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-custom": {
                    "id": "dep-custom",
                    "status": "ready",
                    "releaseId": "rel-custom-stg",
                    "endpointUrl": "https://dep-custom.private.example",
                }
            },
            catalogs={"rel-custom-stg": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})]},
        )
        res_stg = load_deployment_catalog("dep-custom")
        assert res_stg.coverage == "complete"
        assert any(u.startswith("https://stagingplatformapi.comfy.org/builder/") for u in stg_calls)
        assert all("https://platformapi.comfy.org" not in u for u in stg_calls)

        # 2. Custom suffix + custom control plane + explicit published COMFY_BUILDER_URL -> allowed
        monkeypatch.setenv("COMFY_DEPLOY_URL", "https://deploy.private.example/deploy")
        monkeypatch.setenv("COMFY_BUILDER_URL", "https://platformapi.comfy.org/builder")
        custom_calls = self._route_http(
            monkeypatch,
            deployments={
                "dep-custom": {
                    "id": "dep-custom",
                    "status": "ready",
                    "releaseId": "rel-custom-explicit",
                    "endpointUrl": "https://dep-custom.private.example",
                }
            },
            catalogs={"rel-custom-explicit": [(200, _RAW_CATALOG_BYTES, {"X-Catalog-Complete": "true"})]},
        )
        res_custom = load_deployment_catalog("dep-custom")
        assert res_custom.coverage == "complete"
        assert any(u.startswith("https://platformapi.comfy.org/builder/") for u in custom_calls)
