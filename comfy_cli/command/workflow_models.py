"""``comfy workflow models <workflow>``: which of a workflow's model files the local ComfyUI lacks.

The cloud question (``comfy workflow check --where cloud``) and this one share the
reading and comparing in :mod:`comfy_cli.workflow_coverage`: a model is installed
when the loader's dropdown in the server's ``object_info`` lists it. This command
asks the local server, a deployment Release or ``--input``'s saved catalog and says, for each file it
does not have, which models folder it belongs in and where the workflow says to
download it from, so an agent can fetch it with ``comfy model download`` without
the person naming a path.

It only reads. Downloading stays ``comfy model download``'s job, and the honest
proof that a download arrived is running this again: a file the server's dropdown
now lists is installed, whatever the transfer reported.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

import typer

from comfy_cli import tracking
from comfy_cli.output import get_renderer

# A models folder the download can be pointed at: one plain path segment, as
# ComfyUI names them (checkpoints, text_encoders, diffusion_models, ...). The
# folder comes from the workflow's download notes, which are third-party content,
# so anything else (a separator, `..`, an absolute path) is never offered.
_FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _safe_folder(folder: Any) -> str | None:
    if isinstance(folder, str) and _FOLDER_RE.fullmatch(folder) and ".." not in folder:
        return folder
    return None


def _download_url(url: Any) -> str | None:
    """Only an https link with a host, from the download notes, is offered as a source."""
    if not isinstance(url, str) or any(c in url for c in "\r\n\t "):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return None
    return url if parts.scheme == "https" and host else None


def missing_downloads(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per missing file (deduped by folder + file name), with what a download needs.

    ``download`` is ``{"url", "relative_path", "filename"}`` when the workflow's own
    download notes give an https URL and the folder is known, else ``None`` and
    ``reason`` says why: ``no_url``, ``no_folder`` or ``ambiguous`` (several
    installed files share the name, so which one the workflow means is not ours to
    pick).
    """
    rows: dict[tuple[str | None, str], dict[str, Any]] = {}
    for model in models:
        if model["status"] != "missing":
            continue
        folder = _safe_folder(model.get("folder"))
        key = (folder, model["filename"])
        row = rows.get(key)
        if row is None:
            url = _download_url(model.get("url"))
            reason = None
            if model.get("candidates"):
                reason = "ambiguous"
            elif url is None:
                reason = "no_url"
            elif folder is None:
                reason = "no_folder"
            row = rows[key] = {
                "filename": model["filename"],
                "folder": folder,
                "url": url,
                "values": [],
                "node_ids": [],
                "download": None
                if reason
                else {"url": url, "relative_path": f"models/{folder}", "filename": model["filename"]},
                "reason": reason,
            }
        elif row["reason"] == "no_url" and not model.get("candidates"):
            # Another use of the same file in the same folder may carry the link
            # (its own node's note); the first use found must not hide it.
            url = _download_url(model.get("url"))
            if url is not None and folder is not None:
                row.update(
                    url=url,
                    reason=None,
                    download={"url": url, "relative_path": f"models/{folder}", "filename": model["filename"]},
                )
        if model.get("candidates"):
            # Any use of this file that several installed files fit makes the
            # whole row ambiguous, whichever use came first.
            merged = row.setdefault("candidates", [])
            merged.extend(c for c in model["candidates"] if c not in merged)
            row.update(reason="ambiguous", download=None)
        if model["value"] not in row["values"]:
            row["values"].append(model["value"])
        if model["node_id"] not in row["node_ids"]:
            row["node_ids"].append(model["node_id"])
    return list(rows.values())


def release_model_files(catalog, renderer, decision) -> dict[str, set[str]]:
    """Keep only folder and filename from the serving Release manifest, never signed URLs."""
    import http.client
    from urllib.parse import quote

    from comfy_cli import where
    from comfy_cli.builder_api import BuilderAuthError, BuilderClient
    from comfy_cli.http import ResponseTooLarge

    folders: dict[str, set[str]] = {}
    if not catalog.builder_url or not catalog.release_id:
        return folders
    try:
        client = BuilderClient.from_credentials(catalog.builder_url)
        manifest = client.get_release_manifest(quote(catalog.release_id, safe=""))
        rows = manifest.get("models") if isinstance(manifest, dict) else None
        if not isinstance(rows, list):
            raise ValueError("invalid model manifest")
        for entry in rows:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("type"), str)
                or not isinstance(entry.get("filename"), str)
            ):
                raise ValueError("invalid model entry")
            folders.setdefault(entry["type"], set()).add(entry["filename"])
    except (BuilderAuthError, OSError, ValueError, ResponseTooLarge, http.client.HTTPException) as exc:
        renderer.error(
            code="deploy_server_error",
            message="Could not read the serving Release model manifest.",
            details=where.deployment_preflight_details(decision, catalog_result=catalog),
        )
        raise typer.Exit(1) from exc
    return folders


@tracking.track_command("workflow")
def models_cmd(
    workflow: Annotated[
        str,
        typer.Argument(help="Workflow JSON file: a ComfyUI save (with nodes[]) or an API export."),
    ],
    host: Annotated[
        str | None,
        typer.Option("--host", show_default=False, help="Local ComfyUI host, or host:port."),
    ] = None,
    port: Annotated[int | None, typer.Option("--port", show_default=False, help="Local ComfyUI port.")] = None,
    # Typed `Path`, not `str`: telemetry drops a Path value, so the user's local
    # path never ships (tests/comfy_cli/test_tracking_path_redaction.py).
    input_path: Annotated[
        Path | None,
        typer.Option(
            "--input",
            show_default=False,
            help="A saved object_info.json to compare against instead of asking the running server.",
        ),
    ] = None,
):
    """Report which model files a workflow needs that the selected ComfyUI does not have, and where each goes."""
    from comfy_cli import where as where_module
    from comfy_cli import workflow_coverage as cov
    from comfy_cli.command.workflow import _resolve_where_target
    from comfy_cli.command.workflow_check import _load
    from comfy_cli.cql.engine import LoadError
    from comfy_cli.cql.loader import resilient_load_object_info
    from comfy_cli.workflow_to_api import WorkflowConversionError

    renderer = get_renderer()
    decision = where_module.ambient_deployment(
        command="workflow models", supported=("local", "deployment"), host=host, port=port
    )
    target = (
        None if decision else _resolve_where_target("local", host, port, command="workflow models", fixed_target=True)
    )
    path, data = _load(renderer, workflow, decision=decision)
    from comfy_cli.cql.loader import last_deployment_catalog
    from comfy_cli.deploy_api_errors import DeployAPIError

    stale: dict[str, str] = {}
    try:
        object_info = resilient_load_object_info(
            mode=decision.raw if decision else "local",
            host=target.host if target else None,
            port=target.port if target else None,
            input_path=str(input_path) if input_path is not None else None,
            on_stale=lambda source, reason: stale.update(source=source, reason=reason),
        )
    except DeployAPIError as e:
        where_module.emit_deployment_preflight_error(
            renderer, e, decision=decision, catalog_result=last_deployment_catalog()
        )
        raise typer.Exit(1) from e
    except LoadError as e:
        renderer.error(
            code="cql_no_graph",
            message=f"Could not read the local ComfyUI's node list: {e}",
            hint="start ComfyUI (`comfy launch --background`) or pass a saved catalog with --input",
        )
        raise typer.Exit(code=1) from e

    try:
        uses = cov.find_uses(data, object_info)
    except WorkflowConversionError as e:
        renderer.error(
            code="workflow_conversion_failed",
            message=f"Could not read the workflow the way ComfyUI submits it: {e}",
            hint="open it in ComfyUI and save it again, or check its API export (Workflow > Export (API))",
            details={"path": str(path)},
        )
        raise typer.Exit(code=1) from e

    catalog = last_deployment_catalog() if decision else None
    warnings: list[dict[str, Any]] = []
    complete = catalog is None or catalog.coverage == "complete"
    if catalog:
        from comfy_cli.command.workflow_check import _deployment_own_models

        lookup, check_failures = _deployment_own_models(renderer, decision=decision, dep_catalog=catalog)
        models = cov.resolve_models(uses, object_info, lookup)
        check_failures(uses, object_info)
        cov.add_sources(models, data, None)
        if any(model["status"] == "missing" for model in models):
            sealed = release_model_files(catalog, renderer, decision)
            for model in models:
                if model["status"] == "missing" and model["value"] in sealed.get(model["folder"], ()):
                    model.update(status="present", cloud_value=model["value"])
        if not complete:
            warnings.append(
                {"code": "catalog_incomplete", "message": "The Release catalogue cannot prove missing nodes or models."}
            )
            for model in models:
                if model["status"] == "missing":
                    model["status"] = "not_checked"
    else:
        models = cov.resolve_models(uses, object_info, lambda _name: [])
        cov.add_sources(models, data, None)
    if stale:
        warnings.append(
            {
                "code": "object_info_stale",
                "message": "the local ComfyUI's node list could not be read; a cached copy answered "
                f"({stale['source']}): {stale['reason']}. A model installed since reads as missing.",
                "details": dict(stale),
            }
        )
    rows = [
        {
            "node_id": m["node_id"],
            "class_type": m["class_type"],
            "widget": m["widget"],
            "value": m["value"],
            "filename": m["filename"],
            "folder": m["folder"],
            "url": m["url"],
            "status": m["status"],
            # `remap` here: the server has a file of this name under another
            # subfolder; the workflow's value must change to `installed_as`.
            "installed_as": m["cloud_value"] if m["status"] in ("present", "remap") else None,
            **({"candidates": m["candidates"]} if m.get("candidates") else {}),
        }
        for m in models
    ]
    missing = missing_downloads(models)
    nodes_missing = [
        {"class_type": class_type, "node_ids": node_ids}
        for class_type, node_ids in sorted(uses["nodes"].items())
        if complete and class_type not in object_info
    ]
    payload: dict[str, Any] = {
        "workflow": str(path),
        "format": uses["format"],
        "ready": complete and not missing and not nodes_missing and all(r["status"] == "present" for r in rows),
        "stale": bool(stale),
        "models": rows,
        "missing": missing,
        "nodes_missing": nodes_missing,
        "skipped": uses["skipped"],
        "warnings": warnings,
    }
    if decision:
        where_module.attach_deployment_target_fields(payload, decision=decision, catalog_result=catalog)
    if renderer.is_pretty():
        _print_summary(renderer, payload)
    renderer.emit(payload, command="workflow models", where=None if decision else "local")


def _print_summary(renderer, payload: dict[str, Any]) -> None:
    from rich.markup import escape

    if payload["ready"]:
        renderer.success(f"Every model this workflow uses is installed ({len(payload['models'])}).")
    for row in payload["missing"]:
        where = f"models/{row['folder']}" if row["folder"] else "an unknown folder"
        source = row["url"] or "no download link in the workflow"
        renderer.warn(escape(f"  missing {row['filename']} -> {where} ({source})"))
    for row in payload["models"]:
        if row["status"] == "remap":
            renderer.info(escape(f"  node {row['node_id']}: {row['value']} is installed as {row['installed_as']}"))
    for node in payload["nodes_missing"]:
        renderer.warn(escape(f"  node type {node['class_type']} (node {', '.join(node['node_ids'])}) is not installed"))
    for warning in payload["warnings"]:
        renderer.warn(escape(warning["message"]))
