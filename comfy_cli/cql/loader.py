"""Load CQL ``object_info`` graphs resiliently.

This module is the resilient object_info cache/fetch wrapper.
``resilient_load_object_info`` wraps the engine's loaders
(``comfy_cli.cql.engine._load_from_file`` / ``_load_from_target``) with a
cache-first TTL gate (cloud targets only; local targets always fetch live),
auto-caches every successful fetch per target (and per cloud caller), retries
once after a token refresh on failure, and falls back to the cached dump
(with a stderr warning) when the retry still fails.

The live network fetch and its security guards (loopback check, no-redirect
opener, byte cap, cloud HTTPS+auth) live in ``comfy_cli.cql.engine`` — this
module never opens a socket itself.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comfy_cli.file_utils import atomic_write_bytes, atomic_write_text, cache_dir

# ---------------------------------------------------------------------------
# Resilient object_info loading (cache + refresh-retry + stale fallback)
# ---------------------------------------------------------------------------
#
# The live ``/object_info`` fetch (``comfy nodes``, ``comfy workflow slots``,
# ``comfy validate``) intermittently returns HTTP 401 / ``cql_no_graph`` mid
# session when the cloud access token has gone stale. The session token DOES
# auto-refresh (see ``comfy_cli.cloud.oauth.ensure_fresh_session``), but the
# raw object_info path didn't leverage it, and there was no offline fallback.
#
# ``resilient_load_object_info`` wraps the engine's network fetch with:
#   1. a cache-first TTL gate: a cache entry younger than the TTL (default
#      10 minutes, ``COMFY_OBJECT_INFO_TTL`` seconds to override, ``0`` to
#      always fetch) is served without any network call,
#   2. auto-cache of every successful fetch (per host),
#   3. one refresh-and-retry on failure, and
#   4. a stale-cache fallback (with a clear stderr warning) when the retry
#      still fails — only raising the original error when no cache exists.
#
# An explicit ``--input <object_info.json>`` always wins and is never cached.

# Cloud object_info acquired before this schema omitted caller-imported models.
# Keep those files on disk (cache cleanup is best-effort and unrelated here),
# but never treat them as compatible with the caller-scoped response.
_CLOUD_CACHE_SCHEMA = "include-user-models-v1"


def _host_key_digest(host_key: str) -> str:
    """Short, filesystem-safe hash of the target identity.

    Local ``host_key`` values are resolved base URLs; cloud keys additionally
    include the response schema, project, credential kind and a caller
    fingerprint. The resulting filename reveals none of those values.
    """
    return hashlib.sha256(host_key.encode("utf-8")).hexdigest()[:16]


def object_info_cache_path(host_key: str) -> Path:
    """Cache-file path for a given target identity."""
    return cache_dir() / f"object_info-{_host_key_digest(host_key)}.json"


def write_object_info_cache(host_key: str, data: dict[str, Any]) -> None:
    """Persist a freshly-fetched object_info dump. Best-effort; never raises.

    Written atomically (tmp + ``os.replace``) so a SIGINT mid-write can't leave
    a half-written file that later loads as garbage.
    """
    path = object_info_cache_path(host_key)
    try:
        atomic_write_text(path, json.dumps(data))
    except OSError:
        # A cache we can't write is not worth failing the command over.
        # atomic_write_text already cleaned up its own tmp file on failure.
        pass


def read_object_info_cache(host_key: str) -> dict[str, Any] | None:
    """Return the cached object_info dump for ``host_key``, or ``None``.

    Returns ``None`` on any problem (missing file, unreadable, corrupt JSON,
    wrong shape) — the caller treats "no usable cache" uniformly.
    """
    path = object_info_cache_path(host_key)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# Cache-first TTL policy. A cache entry younger than this is served without a
# network call; the entry's age is its file mtime (``write_object_info_cache``
# writes via tmp + ``os.replace``, so mtime == fetch time).
DEFAULT_OBJECT_INFO_TTL_SECONDS = 600.0
OBJECT_INFO_TTL_ENV = "COMFY_OBJECT_INFO_TTL"


def object_info_cache_ttl() -> float:
    """TTL (seconds) for the cache-first object_info gate.

    Reads ``COMFY_OBJECT_INFO_TTL``; unset/blank/unparseable values fall back
    to the 10-minute default. ``0`` (or any value <= 0) disables the
    cache-first gate entirely — every call fetches live, restoring the
    pre-TTL behavior (the stale-cache *failure* fallback still applies).
    """
    raw = os.environ.get(OBJECT_INFO_TTL_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_OBJECT_INFO_TTL_SECONDS
    try:
        ttl = float(raw)
    except ValueError:
        return DEFAULT_OBJECT_INFO_TTL_SECONDS
    return max(ttl, 0.0)


def read_fresh_object_info_cache(host_key: str, ttl: float) -> dict[str, Any] | None:
    """Return the cached dump for ``host_key`` iff it is younger than ``ttl``.

    Freshness is judged by the cache file's mtime. Returns ``None`` when the
    TTL gate is disabled (``ttl <= 0``), the file is missing/unreadable, the
    entry has expired, or the mtime is in the future (clock skew — treat as
    expired rather than trusting a timestamp we can't reason about).
    """
    if ttl <= 0:
        return None
    path = object_info_cache_path(host_key)
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return None
    if age < 0 or age >= ttl:
        return None
    return read_object_info_cache(host_key)


@dataclass(frozen=True, slots=True)
class DeploymentCatalogResult:
    """Loaded Release catalogue and control-plane evidence for a deployment target."""

    deployment_id: str
    deployment: dict[str, Any]
    endpoint_origin: str | None
    release_id: str | None
    pending_move: bool
    coverage: str  # "complete" | "partial" | "unavailable"
    object_info: dict[str, Any]
    raw_bytes: bytes | None = None
    builder_url: str | None = None

    @property
    def catalog_evidence(self) -> dict[str, Any]:
        return {"release_id": self.release_id, "coverage": self.coverage}


_LAST_DEPLOYMENT_CATALOG: ContextVar[DeploymentCatalogResult | None] = ContextVar(
    "comfy_last_deployment_catalog", default=None
)


def last_deployment_catalog() -> DeploymentCatalogResult | None:
    """Return the ``DeploymentCatalogResult`` from the most recent deployment catalogue load."""
    return _LAST_DEPLOYMENT_CATALOG.get()


def clear_last_deployment_catalog() -> None:
    """Clear the active ``DeploymentCatalogResult`` context."""
    _LAST_DEPLOYMENT_CATALOG.set(None)


def release_catalog_cache_paths(builder_base_url: str, release_id: str) -> tuple[Path, Path]:
    """Immutable cache paths keyed strictly by Builder authority and Release ID (never deployment ID)."""
    key = f"{builder_base_url.rstrip('/')}#release={release_id}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    root = cache_dir()
    return (
        root / f"release_catalog-{digest}.json",
        root / f"release_catalog-{digest}.meta.json",
    )


def write_release_catalog_cache(
    builder_base_url: str,
    release_id: str,
    raw_bytes: bytes,
    *,
    complete: bool,
) -> None:
    """Persist verbatim Release catalogue bytes alongside completeness metadata."""
    raw_path, meta_path = release_catalog_cache_paths(builder_base_url, release_id)
    try:
        atomic_write_bytes(raw_path, raw_bytes)
        atomic_write_text(meta_path, json.dumps({"release_id": release_id, "complete": complete}))
    except OSError:
        pass


def read_release_catalog_cache(
    builder_base_url: str,
    release_id: str,
) -> tuple[dict[str, Any], bytes, bool] | None:
    """Return ``(parsed_object_info, raw_bytes, complete)`` from the Release ID cache, or ``None``."""
    raw_path, meta_path = release_catalog_cache_paths(builder_base_url, release_id)
    try:
        meta_bytes = meta_path.read_bytes()
        raw_bytes = raw_path.read_bytes()
    except OSError:
        return None
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(meta, dict) or meta.get("release_id") != release_id:
        return None
    complete = meta.get("complete")
    if complete is not True or not isinstance(data, dict):
        return None
    return (data, raw_bytes, True)


def _has_pending_release_move(deployment: Mapping[str, Any], serving_release_id: str | None) -> bool:
    pending = deployment.get("pendingUpdate")
    if isinstance(pending, dict) and not (
        pending.get("kind") == "compute" and pending.get("releaseId") == serving_release_id
    ):
        return True
    releases = deployment.get("releases")
    if isinstance(releases, list):
        current_ids = {
            row.get("releaseId")
            for row in releases
            if isinstance(row, dict)
            and row.get("current") is True
            and isinstance(row.get("releaseId"), str)
            and row.get("releaseId")
        }
        if len(current_ids) > 1 or (serving_release_id and current_ids and serving_release_id not in current_ids):
            return True
    return False


def _resolve_deployment_builder_url(
    deployment_id: str,
    endpoint_origin: str,
    *,
    deploy_base_url: str | None = None,
) -> str:
    from comfy_cli.builder_api import DEFAULT_BUILDER_URL, STAGING_BUILDER_URL
    from comfy_cli.deploy_api_errors import assert_safe_deploy_url
    from comfy_cli.deploy_download import (
        DeployEndpointUnknownError,
        _published_deploy_suffix,
        _sanitized_authority_diagnostic,
    )

    host = (urllib.parse.urlsplit(endpoint_origin).hostname or "").lower()
    is_staging_endpoint = host.endswith(".stg.run.comfy.app")
    is_prod_endpoint = not is_staging_endpoint and host.endswith(".run.comfy.app")
    expected_suffix = ".stg.run.comfy.app" if is_staging_endpoint else (".run.comfy.app" if is_prod_endpoint else None)
    if expected_suffix is None and isinstance(deploy_base_url, str) and deploy_base_url.strip():
        published_deploy = _published_deploy_suffix(deploy_base_url.strip().rstrip("/"))
        if published_deploy is not None:
            expected_suffix = published_deploy[1]

    explicit = os.environ.get("COMFY_BUILDER_URL")
    if explicit and explicit.strip():
        cleaned = explicit.strip().rstrip("/")
        assert_safe_deploy_url(cleaned, source="COMFY_BUILDER_URL")
        published = _published_deploy_suffix(cleaned)
        if published is not None:
            builder_origin, builder_suffix = published
            if expected_suffix is not None and builder_suffix != expected_suffix:
                raise DeployEndpointUnknownError(
                    "conflicting builder and deployment authorities select different environments; "
                    "align COMFY_BUILDER_URL and COMFY_DEPLOY_URL with the credential environment",
                    details={"deployment_id": deployment_id, "builder_url": builder_origin},
                )
        elif os.environ.get("COMFY_DEPLOY_HOST_SUFFIXES") is None:
            safe_builder = _sanitized_authority_diagnostic(cleaned)
            raise DeployEndpointUnknownError(
                f"no published deployment host suffix is configured for Builder authority {safe_builder}",
                details={
                    "deployment_id": deployment_id,
                    "builder_url": safe_builder,
                    "variable": "COMFY_DEPLOY_HOST_SUFFIXES",
                },
            )
        return cleaned
    if expected_suffix == ".stg.run.comfy.app":
        return STAGING_BUILDER_URL
    if expected_suffix == ".run.comfy.app":
        return DEFAULT_BUILDER_URL
    raise DeployEndpointUnknownError(
        f"no Builder authority is configured for deployment {deployment_id}; "
        "set COMFY_BUILDER_URL to the matching environment",
        details={"deployment_id": deployment_id, "variable": "COMFY_BUILDER_URL"},
    )


def fetch_release_catalog(
    builder_client: Any, builder_url: str, release_id: str
) -> tuple[dict[str, Any], bytes | None, bool | None]:
    """Read one Release's catalogue under the Catalogue evidence rules.

    Returns ``(object_info, raw_bytes, complete)``. ``complete`` is ``True``
    for a whole catalogue (served from the Release-ID cache when held),
    ``False`` for a partial one (``X-Catalog-Complete: false``), and ``None``
    when none could be read: the Release has no catalogue, or builder failed
    after one bounded retry. A 401 or 403 is the caller's to report, so its
    ``HTTPError`` propagates unread.
    """
    from comfy_cli.http import ResponseTooLarge

    cached = read_release_catalog_cache(builder_url, release_id)
    if cached is not None:
        return cached

    for attempt in range(2):
        try:
            resp = builder_client.get_release_catalog(release_id, partial=True)
        except urllib.error.HTTPError as exc:
            code = exc.code
            if code in (401, 403):
                raise
            exc.close()
            if code == 404 or (400 <= code < 500 and code != 429):
                return ({}, None, None)
            if attempt == 0:
                continue
            return ({}, None, None)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, ResponseTooLarge):
            if attempt == 0:
                continue
            return ({}, None, None)

        try:
            parsed = json.loads(resp.raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            parsed = None
        if not isinstance(parsed, dict):
            if attempt == 0:
                continue
            return ({}, None, None)
        if resp.complete:
            write_release_catalog_cache(builder_url, release_id, resp.raw_bytes, complete=True)
        return (parsed, resp.raw_bytes, resp.complete)

    return ({}, None, None)


def _fetch_release_catalog(
    builder_url: str,
    deployment_id: str,
    release_id: str,
) -> tuple[dict[str, Any], bytes | None, bool | None]:
    from comfy_cli.builder_api import BuilderAuthError, BuilderClient, BuilderCredentialRefused
    from comfy_cli.deploy_api_errors import DeployAPIError

    cached = read_release_catalog_cache(builder_url, release_id)
    if cached is not None:
        return cached

    try:
        builder_client = BuilderClient.from_credentials(builder_url)
    except BuilderAuthError as exc:
        raise DeployAPIError(
            "deploy_not_signed_in",
            str(exc),
            status=401,
            details={"deployment_id": deployment_id, "release_id": release_id},
        ) from exc

    try:
        return fetch_release_catalog(builder_client, builder_url, release_id)
    except BuilderCredentialRefused as exc:
        exc.close()
        raise DeployAPIError(
            "deploy_not_signed_in",
            "the builder refused the credential (401)",
            status=401,
            hint=exc.hint,
            details={"deployment_id": deployment_id, "release_id": release_id},
        ) from exc
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 401:
            raise DeployAPIError(
                "deploy_not_signed_in",
                "the builder refused the credential (401)",
                status=401,
                details={"deployment_id": deployment_id, "release_id": release_id},
            ) from exc
        raise DeployAPIError(
            "deploy_forbidden",
            f"missing access to release catalogue for {release_id}",
            status=403,
            details={"deployment_id": deployment_id, "release_id": release_id, "status": 403},
        ) from exc


def load_deployment_catalog(
    deployment_id: str,
    *,
    input_path: str | None = None,
) -> DeploymentCatalogResult:
    """Resolve a deployment's serving Release catalogue with coverage classification."""
    from comfy_cli.cql.engine import _load_from_file
    from comfy_cli.deploy_api import DeployClient
    from comfy_cli.deploy_api_errors import DeployAPIError
    from comfy_cli.deploy_download import validate_endpoint_origin

    _LAST_DEPLOYMENT_CATALOG.set(None)
    if input_path is not None:
        data = _load_from_file(input_path)
        offline_result = DeploymentCatalogResult(
            deployment_id=deployment_id,
            deployment={},
            endpoint_origin=None,
            release_id=None,
            pending_move=False,
            coverage="complete",
            object_info=data,
            raw_bytes=None,
        )
        _LAST_DEPLOYMENT_CATALOG.set(offline_result)
        return offline_result

    deploy_client = DeployClient.from_credentials()
    deployment = deploy_client.get_deployment(deployment_id)
    status = deployment.get("status")
    if not isinstance(status, str) or not status.strip():
        raise DeployAPIError(
            "deploy_server_error",
            f"deployment {deployment_id} response is missing status",
            details={"deployment_id": deployment_id},
        )
    if status != "ready":
        raise DeployAPIError(
            "deploy_not_ready",
            f"deployment {deployment_id} is {status}, not ready",
            details={"deployment_id": deployment_id, "status": status},
        )

    endpoint_value = deployment.get("endpointUrl")
    endpoint_url = endpoint_value if isinstance(endpoint_value, str) else None
    api_key = deploy_client.target.api_key
    sign_in_base_url = None if api_key else deploy_client.sign_in_base_url
    endpoint_origin = validate_endpoint_origin(
        deployment_id,
        endpoint_url,
        sign_in_base_url=sign_in_base_url if isinstance(sign_in_base_url, str) else None,
    )

    raw_release = deployment.get("releaseId")
    release_id = raw_release.strip() if isinstance(raw_release, str) and raw_release.strip() else None
    if release_id is not None and set(release_id) == {"."}:
        release_id = None
    pending_move = _has_pending_release_move(deployment, release_id)

    provisional = DeploymentCatalogResult(
        deployment_id=deployment_id,
        deployment=deployment,
        endpoint_origin=endpoint_origin,
        release_id=release_id,
        pending_move=pending_move,
        coverage="unavailable",
        object_info={},
        raw_bytes=None,
    )
    _LAST_DEPLOYMENT_CATALOG.set(provisional)
    if release_id is None:
        return provisional

    builder_url = _resolve_deployment_builder_url(
        deployment_id,
        endpoint_origin,
        deploy_base_url=deploy_client.target.base_url,
    )
    parsed, raw_bytes, complete_flag = _fetch_release_catalog(builder_url, deployment_id, release_id)
    if complete_flag is None:
        coverage = "unavailable"
    elif complete_flag and not pending_move:
        coverage = "complete"
    else:
        coverage = "partial"

    resolved = DeploymentCatalogResult(
        deployment_id=deployment_id,
        deployment=deployment,
        endpoint_origin=endpoint_origin,
        release_id=release_id,
        pending_move=pending_move,
        coverage=coverage,
        object_info=parsed,
        raw_bytes=raw_bytes,
        builder_url=builder_url,
    )
    _LAST_DEPLOYMENT_CATALOG.set(resolved)
    return resolved


def _resolve_host_key(mode: str, host: str | None, port: int | None) -> str:
    """Resolve the cache key (target plus cloud caller) without catalog I/O.

    Mirrors how the engine resolves its fetch target so the cache key matches
    the server actually queried. A cloud catalog includes imported models, so
    its key also versions that response contract and fingerprints the selected
    credential. The secret itself is never stored in the path or cache body.
    Local keys retain their historical base-URL shape.

    Falls back to a host:port string if Target resolution is unavailable (e.g.
    unconfigured cloud); a failed fetch under that key cannot populate a cache.
    """
    try:
        from comfy_cli.target import resolve_target

        target = resolve_target(where=mode, host=host, port=port)
        if not target.is_cloud:
            return target.base_url

        # Per cloud project and selected caller: a catalog fetched for one must
        # not answer another. Hashing the exact selected credential is stricter
        # than decoding an unverified identity claim and naturally preserves
        # env-credential priority from resolve_target.
        credential_kind = "oauth" if target.auth_token else "api-key" if target.api_key else "anonymous"
        credential = target.auth_token or target.api_key or ""
        caller = hashlib.sha256(f"{credential_kind}\0{credential}".encode()).hexdigest()[:16]
        project = target.project_id or "default"
        return (
            f"{target.base_url}#cloud-project={project}#object-info={_CLOUD_CACHE_SCHEMA}"
            f"#caller={credential_kind}:{caller}"
        )
    except Exception:  # noqa: BLE001 — never let key resolution break the fetch
        return f"{mode}:{host}:{port}"


def _cache_target_label(host_key: str) -> str:
    """Human-readable target for warnings, without the cache-only caller key."""
    label = host_key.split("#object-info=", 1)[0]
    return label.removesuffix("#cloud-project=default")


def resilient_load_object_info(
    *,
    mode: str = "local",
    host: str | None = None,
    port: int | None = None,
    input_path: str | None = None,
    _warn=None,
    on_stale=None,
) -> dict[str, Any]:
    """Fetch ``object_info`` cache-first, with refresh-retry + stale fallback.

    Resolution order:

    1. ``input_path`` — explicit offline dump always wins; never cached.
    2. Cache-first TTL gate: a per-host cache entry younger than the TTL
       (default 10 minutes; ``COMFY_OBJECT_INFO_TTL`` seconds to override,
       ``0`` to always fetch live) is returned with NO network call.
    3. Live fetch via the engine. On success, write the per-host cache.
    4. On failure: attempt ``ensure_fresh_session`` and retry the fetch ONCE.
       On success, write the cache.
    5. Still failing: fall back to the cached dump (if any, regardless of
       age) with a clear stderr WARNING that it may be stale.
    6. No cache: re-raise the original ``LoadError`` (callers map it to the
       ``cql_no_graph`` envelope with their existing hint).

    Local cache keys are resolved target base URLs. Cloud keys additionally
    include the selected project, caller credential fingerprint and response
    schema, so imported-model catalogs cannot cross those boundaries and a
    cache written by the older plain request is not reused.

    ``_warn`` is an injectable sink for the stale-cache warning (defaults to
    stderr); tests pass their own to assert on it.
    """
    from comfy_cli.cql.engine import LoadError, _load_from_file, _load_from_target

    _LAST_DEPLOYMENT_CATALOG.set(None)
    if isinstance(mode, str) and mode.strip().lower().startswith("deployment:"):
        from comfy_cli import where as where_module

        _, dep_id, _ = where_module.parse_target(mode)
        assert dep_id is not None
        return load_deployment_catalog(dep_id, input_path=input_path).object_info

    if input_path is not None:
        # Explicit dump wins and is intentionally not cached — the user is
        # already pinning a known-good file.
        return _load_from_file(input_path)

    # Offline default catalog: COMFY_OBJECT_INFO_FILE is honored exactly like an
    # explicit --input dump, so EVERY object_info consumer routed through this
    # loader — workflow edits, `nodes show`/`find`, `validate`, fragments —
    # resolves the node schema from a pre-warmed / baked file with no network
    # fetch and no cloud credential. A host (e.g. a server-side agent) sets it
    # once instead of threading --input through each command.
    env_dump = os.environ.get("COMFY_OBJECT_INFO_FILE")
    if env_dump:
        return _load_from_file(env_dump)

    host_key = _resolve_host_key(mode, host, port)

    # Cache-first TTL is CLOUD-only. The cloud catalog is stable and its remote
    # /object_info fetch is slow (multi-MB over the network), so a fresh cache hit
    # is a real win. Local is the opposite: the localhost fetch is cheap, and a
    # user installs custom nodes into their OWN server — serving a cached local
    # catalog would hide a just-added node for the whole TTL. So local always
    # fetches live. (The stale-cache *failure* fallback below still applies to
    # both: a cache is still written on a successful local fetch so a later
    # unreachable-server call can fall back to it.)
    if mode == "cloud":
        fresh = read_fresh_object_info_cache(host_key, object_info_cache_ttl())
        if fresh is not None:
            return fresh

    try:
        data = _load_from_target(mode=mode, host=host, port=port)
        write_object_info_cache(host_key, data)
        return data
    except LoadError as first_err:
        # (a) Best-effort token refresh, then retry the fetch exactly once.
        # Refresh only helps cloud auth, but it's cheap and a no-op locally.
        # ``force=True``: the fetch already failed (typically HTTP 401), and a
        # server 401 is authoritative — the access token is rejected even if
        # our local clock still thinks it is valid (skew / no recorded
        # expiry). A non-forced refresh would no-op in that case and the retry
        # would re-send the same dead token. Force-refresh spends the refresh
        # token so the retry carries a brand-new access token.
        try:
            from comfy_cli.credentials import env_credential, get_session

            # A credential handed in by env was what the fetch sent; the stored
            # sign-in is not refreshed on its behalf.
            if env_credential("cloud") is None:
                get_session(refresh=True, force=True)
        except Exception:  # noqa: BLE001 — refresh is best-effort
            pass

        try:
            # A forced OAuth refresh can replace the selected access token.
            # Re-resolve before the retry so its caller-scoped response is not
            # cached (or read as stale) under the rejected credential's key.
            host_key = _resolve_host_key(mode, host, port)
            data = _load_from_target(mode=mode, host=host, port=port)
            write_object_info_cache(host_key, data)
            return data
        except LoadError:
            # Retry failed too — fall through to the cache.
            pass

        # (b) Stale-cache fallback.
        cached = read_object_info_cache(host_key)
        if cached is not None:
            warn = _warn if _warn is not None else _default_warn
            warn(
                f"WARNING: could not refresh object_info from {_cache_target_label(host_key)} "
                f"({first_err}); using a cached copy that may be stale. "
                f"Run the command again once the server/session is reachable."
            )
            if on_stale is not None:
                on_stale(host_key, str(first_err))
            return cached

        # (c) No cache — surface the original error untouched.
        raise first_err


def _default_warn(message: str) -> None:
    print(message, file=sys.stderr)
