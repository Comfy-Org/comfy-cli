"""Shared deployment-target context for ``run``, ``jobs`` and ``download``.

One place resolves a ``deployment:<id>`` routing decision into the
control-plane evidence every targeted command needs: the deployment record
and its Release catalogue (via :func:`comfy_cli.cql.loader.load_deployment_catalog`,
which refuses a not-ready deployment and validates ``endpointUrl`` against
the environment's published host suffix before any data-plane request), the
trusted endpoint origin, and a refreshable data-plane token.

Receipt fields follow ``@arch:AUO.V2A/logical.context-contract``:
``deployment_id`` and ``release_id`` are read from the service's job record
when it names them, and otherwise from the control-plane deployment record
that ``load_deployment_catalog`` already fetched — never copied from the
requested target string. A value no service record supplies is labelled
``unattested`` rather than invented.
"""

from __future__ import annotations

import urllib.error
import urllib.parse
from dataclasses import dataclass
from typing import Any

import typer

from comfy_cli import where as where_module
from comfy_cli.deploy_api_errors import DeployAPIError
from comfy_cli.http import ResponseTooLarge, request_json
from comfy_cli.target import Target

_GATEWAY_STATUS_MAP = {
    "queued": "pending",
    "running": "running",
    "canceling": "running",
    "succeeded": "completed",
    "failed": "error",
    "canceled": "cancelled",
    "expired": "error",
}


@dataclass(frozen=True)
class DeploymentContext:
    decision: where_module.WhereResolution
    catalog: Any  # DeploymentCatalogResult
    endpoint_origin: str
    token: Any  # DataPlaneToken
    deploy_client: Any  # DeployClient

    @property
    def deployment_id(self) -> str:
        return where_module.attested_deployment_id(self.catalog)


def load_context(
    decision: where_module.WhereResolution,
    *,
    renderer: Any,
    command: str,
) -> DeploymentContext:
    """Resolve *decision* into a :class:`DeploymentContext`, or exit with the refusal envelope."""
    from comfy_cli.cql.loader import last_deployment_catalog, load_deployment_catalog
    from comfy_cli.credentials import DataPlaneToken
    from comfy_cli.deploy_api import DeployClient

    try:
        catalog = load_deployment_catalog(decision.deployment_id or "")
    except DeployAPIError as e:
        where_module.emit_deployment_preflight_error(
            renderer,
            e,
            decision=decision,
            command=command,
            catalog_result=last_deployment_catalog(),
        )
        raise typer.Exit(code=1) from e

    if catalog.endpoint_origin is None:
        # An offline (--input) catalogue carries no endpoint to submit to.
        err = DeployAPIError(
            "deploy_endpoint_unknown",
            f"deployment {decision.deployment_id} has no conforming endpointUrl",
            details={"deployment_id": decision.deployment_id},
        )
        where_module.emit_deployment_preflight_error(
            renderer, err, decision=decision, command=command, catalog_result=catalog
        )
        raise typer.Exit(code=1) from err

    deploy_client = DeployClient.from_credentials()
    api_key = deploy_client.target.api_key
    sign_in_base_url = None if api_key else deploy_client.sign_in_base_url
    data_credential = api_key or deploy_client.target.auth_token
    if not isinstance(data_credential, str) or not data_credential:
        err = DeployAPIError("deploy_not_signed_in", "the control-plane client holds no credential")
        where_module.emit_deployment_preflight_error(
            renderer, err, decision=decision, command=command, catalog_result=catalog
        )
        raise typer.Exit(code=1) from err
    token = DataPlaneToken(
        data_credential,
        refreshes=isinstance(sign_in_base_url, str),
        base_url=sign_in_base_url if isinstance(sign_in_base_url, str) else None,
    )
    return DeploymentContext(
        decision=decision,
        catalog=catalog,
        endpoint_origin=catalog.endpoint_origin,
        token=token,
        deploy_client=deploy_client,
    )


def receipt_fields(
    decision: where_module.WhereResolution,
    catalog: Any,
    job: dict[str, Any] | None,
) -> dict[str, Any]:
    """The context-contract receipt for a targeted result.

    ``job`` is the gateway's job record when one exists; ``None`` for the
    unknown-outcome report, where no job ID came back.
    """
    job = job or {}
    deployment_id = job.get("deployment_id") or job.get("deploymentId")
    if not isinstance(deployment_id, str) or not deployment_id:
        deployment_id = where_module.attested_deployment_id(catalog)
    release_id = job.get("release_id") or job.get("releaseId") or job.get("release_ref")
    if not isinstance(release_id, str) or not release_id:
        release_id = catalog.release_id if not job and catalog is not None else None
    prompt_id = job.get("id")
    return {
        "requested_target": decision.raw,
        "selection_mode": "explicit",
        "job_backend": "gateway",
        "deployment_id": deployment_id,
        "release_id": release_id if isinstance(release_id, str) and release_id else "unattested",
        "prompt_id": prompt_id if isinstance(prompt_id, str) and prompt_id else None,
        "catalog": where_module.catalog_evidence_for(catalog),
    }


def gateway_status(job: dict[str, Any]) -> tuple[str, str | None]:
    """Map a gateway job status onto the ``jobs`` vocabulary, keeping the raw word."""
    raw = job.get("status")
    raw_str = raw if isinstance(raw, str) and raw else None
    return (_GATEWAY_STATUS_MAP.get(raw_str or "", "unknown"), raw_str)


def data_target(context: DeploymentContext) -> Target:
    return Target(
        kind="cloud",
        base_url=context.endpoint_origin,
        path_prefix="/api/v2",
        auth_token=context.token.current(),
    )


def get_job(context: DeploymentContext, prompt_id: str) -> dict[str, Any]:
    """GET one job from the deployment host, refreshing the token per read.

    A 401 swaps in a refreshed sign-in token once and reads again — the read
    is idempotent, and a sign-in token minted fifteen minutes ago must not
    fail a long wait or download.
    """
    return _jobs_request(context, prompt_id)


def cancel_job(context: DeploymentContext, prompt_id: str) -> dict[str, Any]:
    return _jobs_request(context, prompt_id, cancel=True)


def list_jobs(context: DeploymentContext, limit: int) -> list[dict[str, Any]]:
    page = _jobs_request(context, limit=limit)
    jobs = page.get("jobs")
    if not isinstance(jobs, list) or not all(
        isinstance(job, dict) and isinstance(job.get("id"), str) and job["id"] for job in jobs
    ):
        raise DeployAPIError("deploy_server_error", "the deployment host returned an invalid jobs page")
    return jobs


def _jobs_request(
    context: DeploymentContext, prompt_id: str = "", *, cancel: bool = False, limit: int | None = None
) -> dict[str, Any]:
    url = f"{context.endpoint_origin}/api/v2/jobs"
    if limit is not None:
        url += f"?limit={limit}"
    else:
        url += "/" + urllib.parse.quote(prompt_id, safe="")
        if cancel:
            url += "/cancel"
    for attempt in range(2):
        try:
            _, parsed = request_json(
                url, data_target(context), method="POST" if cancel else "GET", max_bytes=8 * 1024 * 1024
            )
            break
        except urllib.error.HTTPError as e:
            if e.code == 401 and attempt == 0 and context.token.after_rejection():
                continue
            raise job_http_error(context, prompt_id, e) from e
        except ResponseTooLarge as e:
            raise DeployAPIError("deploy_server_error", "the deployment host returned an oversized response") from e
        except OSError as e:
            raise job_transport_error(context, prompt_id, e) from e
    else:  # pragma: no cover - the loop always breaks or raises
        raise AssertionError("unreachable job-read state")
    if not isinstance(parsed, dict):
        raise DeployAPIError(
            "deploy_server_error",
            "the deployment host returned an invalid job record",
            details={"deployment_id": context.deployment_id, "prompt_id": prompt_id},
        )
    return parsed


def job_http_error(context: DeploymentContext, prompt_id: str, e: urllib.error.HTTPError) -> DeployAPIError:
    """The ``deploy_*`` error for an HTTP refusal of a job read on the deployment host."""
    details = {"deployment_id": context.deployment_id, "prompt_id": prompt_id}
    if e.code == 403:
        return DeployAPIError("deploy_forbidden", "the deployment host refused access", status=403, details=details)
    if e.code == 404:
        return DeployAPIError(
            "deploy_not_found",
            f"no job {prompt_id!r} on deployment {context.deployment_id}",
            status=404,
            details=details,
        )
    if e.code == 401:
        return DeployAPIError(
            "deploy_not_signed_in",
            "the deployment host refused the credential (401)",
            status=401,
            details=details,
        )
    return DeployAPIError(
        "deploy_server_error",
        f"the deployment host answered HTTP {e.code} for job {prompt_id!r}",
        status=e.code,
        details=details,
    )


def job_transport_error(context: DeploymentContext, prompt_id: str, e: OSError) -> DeployAPIError:
    """The error for a job read that never got an HTTP answer, after the watch's own retries."""
    return DeployAPIError(
        "deploy_server_error",
        f"could not reach the deployment host for job {prompt_id!r}: {e}",
        details={"deployment_id": context.deployment_id, "prompt_id": prompt_id},
    )
