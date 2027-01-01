"""``comfy models`` — live model discovery against local or cloud.

Four subcommands, all routed by ``--where`` (cloud auto-detect by default);
each also accepts ``--host``/``--port`` to aim a *local* query at a specific
ComfyUI (rejected against a cloud target), mirroring ``comfy upload``:

    comfy models list-folders           # GET /api/experiment/models  | /models
    comfy models list-folder <folder>   # GET /api/experiment/models/<folder> | /models/<folder>
    comfy models search [--text] [--type] [--limit]  # cloud: /api/assets; local: /models/<folder>, all folders w/o --type
    comfy models show <name>            # exact-match name across the catalog

The search surface mirrors the asset→model extraction used by Comfy-Org's
cloud tooling: prefer ``user_metadata`` over ``metadata`` for any given key,
treat ``tags`` as the canonical type/role signal, and surface the
densely-populated fields (``source_url``, ``preview_url``, ``size``) as
first-class result columns. Sparse fields (``base_model``, ``trained_words``)
ride along when present.

Local-mode caveats:
  * ``/models/<folder>`` returns ``[{name, pathIndex}, ...]`` — filenames only,
    no enrichment. ``search`` on local degrades to a filename match: without
    ``--type`` it walks *every* folder reported by ``/models`` (so a
    diffusion_models/vae/lora file is findable by name), and ``--type`` scopes
    the walk to that single folder. ``--text`` is token-AND and
    separator-insensitive there (see ``_name_matches``).
  * The cloud asset catalog (``/api/assets``) has no local equivalent —
    local search is intentionally simpler.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
from typing import Annotated, Any, NoReturn

import typer

from comfy_cli import knowledge, tracking
from comfy_cli.command.models import external_search
from comfy_cli.deprecation import add_deprecated_alias
from comfy_cli.http import ResponseTooLarge
from comfy_cli.local_hints import LAUNCH_HINT, local_http_error_hint, local_unreachable_hint
from comfy_cli.output import get_renderer, rprint
from comfy_cli.output.sanitize import sanitize_markup

app = typer.Typer(no_args_is_help=True, help="Discover models — folders, files, and the cloud asset catalog.")

# Cap response reads from cloud/local. The largest legitimate response we see
# in practice is `/api/object_info` (~9 MB on cloud), but the model endpoints
# are far smaller. 64 MiB is generous headroom; anything beyond this is either
# a misconfigured backend or hostile and would only serve to OOM the CLI.
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024

# Folder names are interpolated into URL paths, so they must stay a *single*
# path segment. Only genuine traversal shapes are refused; everything else is
# percent-encoded before it reaches the URL (see `_is_walkable_folder_name`).


def _is_walkable_folder_name(value: str) -> bool:
    """True if ``value`` is usable as a single URL path segment.

    Applies to both server-advertised folder names (the ``models search
    --where local`` walk) and user-supplied ones (``models list-folder <folder>``,
    ``models search --type``). Real installs configure folders like ``my loras``,
    ``SDXL (base)``, or non-ASCII names; holding those to a strict-ASCII regex
    silently skipped them on the walk and rejected them outright on user input,
    leaving every model inside them unreachable even though ComfyUI serves the
    folder fine. Only genuine traversal shapes are refused here; every call site
    percent-encodes the segment with ``quote(..., safe="")`` before it reaches
    the URL, so spaces, ``?``/``#``, and control characters can't alter the
    request.
    """
    if not value or "/" in value or "\\" in value:
        return False
    # Only the *exact* segments `.` and `..` are rewritten by a URL resolver
    # (RFC 3986 remove_dot_segments); `..` merely *inside* a name (`model..v2`)
    # is an ordinary run of characters and must stay usable. `quote` leaves `.`
    # unencoded, so a bare `.` would otherwise reach the server as `/models/.`
    # and normalize back to the `/models` collection.
    if value in (".", ".."):
        return False
    try:
        # argv can carry undecodable bytes as lone surrogates (PEP 383
        # `surrogateescape`), and a JSON `"\udcff"` escape does the same for
        # server-advertised names. `quote(..., safe="")` raises
        # `UnicodeEncodeError` on those — a `ValueError` that no call site's
        # handler catches, so it would surface as an uncaught traceback.
        # Rejecting costs no reachable capability: `quote(..., errors=
        # "surrogateescape")` would encode the raw bytes instead, but a backend's
        # folder names are config-defined `str` keys (`folder_names_and_paths`,
        # `extra_model_paths.yaml`) that are always valid UTF-8, so such a segment
        # can never match one — it would only turn this clear error into a 404.
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _reject_unsafe_path_segment(value: str, *, kind: str, renderer) -> None:
    """Exit with an `invalid_argument` error if ``value`` isn't safe as a path segment."""
    if not _is_walkable_folder_name(value):
        renderer.error(
            code="invalid_argument",
            message=f"{kind} {value!r} is not usable as a single path segment",
            hint=(
                f"a {kind} name must be non-empty, must not be `.` or `..`, must not contain "
                "`/` or `\\`, and must be valid UTF-8"
            ),
        )
        raise typer.Exit(code=1)


# Maps a friendly --type to the folder used on both backends.
_TYPE_TO_FOLDER = {
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "lora": "loras",
    "loras": "loras",
    "vae": "vae",
    "controlnet": "controlnet",
    "upscale": "upscale_models",
    "upscale_models": "upscale_models",
    "clip": "clip",
    "clip_vision": "clip_vision",
    "unet": "diffusion_models",
    "diffusion": "diffusion_models",
    "diffusion_models": "diffusion_models",
    "style": "style_models",
    "style_models": "style_models",
    "embeddings": "embeddings",
    "hypernetworks": "hypernetworks",
    "gligen": "gligen",
}
# Unknown values pass through verbatim — the backend rejects bad folder
# names with 404, which the caller surfaces as `folder_not_found`.


def _models_path_parts(target) -> tuple[str, ...]:
    """Return the URL path parts for the model-listing endpoints.

    Cloud uses the ``/api/experiment/models`` family (the legacy ``/api/models``
    explicitly 404s by design). Local stays on ``/models``.
    """
    return ("experiment", "models") if target.is_cloud else ("models",)


def _http_get_json(url: str, target, timeout: float = 30.0) -> Any:
    """Issue an authenticated GET and decode JSON. Raises urllib/JSON errors verbatim.

    Response body is capped at ``_MAX_RESPONSE_BYTES`` to bound memory use on a
    misbehaving server; exceeding it raises ``ResponseTooLarge``, which every
    caller routes to an envelope error alongside the urllib/JSON families.
    """
    from comfy_cli.http import request_json

    _, body = request_json(url, target, timeout=timeout, max_bytes=_MAX_RESPONSE_BYTES)
    if body is None:
        # Callers route JSONDecodeError to an envelope error; an empty or
        # unparseable body must surface the same way, not crash on body.get().
        raise json.JSONDecodeError("empty or unparseable response body", "", 0)
    return body


def _emit_http_error(e: urllib.error.HTTPError, *, renderer, target, message: str, hint: str) -> NoReturn:
    """Emit a renderer error for an ``HTTPError`` and exit with code 1.

    Shared by the ``list-folders`` and ``search`` handlers, whose HTTPError
    branches are identical: the error ``code`` is cloud/local-routed, and the
    response body is truncated to 1 KiB and decoded (lossily) into ``details``
    for debugging. Only ``message`` and ``hint`` differ per caller. The
    single-hint ``show`` handler and the 404-special-casing ``list-folder``
    handler deliberately do NOT use this — their shapes differ.
    """
    renderer.error(
        code="cloud_http_error" if target.is_cloud else "server_not_running",
        message=message,
        hint=hint,
        details={"status": e.code, "body": (e.read() or b"")[:1000].decode("utf-8", "replace")},
    )
    raise typer.Exit(code=1) from e


# How a `cloud` routing decision was reached, in words, for the --host/--port
# rejection message. Keys are `where.WhereResolution.source` values. Mirrors the
# copy `cmdline.upload` uses — kept local rather than imported so this
# module stays free of a `cmdline` import cycle.
_WHERE_SOURCE_PHRASES = {
    "flag": "targeting cloud via --where cloud",
    "global_flag": "targeting cloud via --where cloud",
    "env": "targeting cloud via the COMFY_WHERE environment variable",
    "project": "targeting cloud via this project's configured default",
    "config": "targeting cloud via your saved `where_default` setting",
    "auto": "targeting cloud because you're signed in (no explicit --where)",
}


def _resolve_and_stamp(renderer, where: str | None, *, command: str, host: str | None = None, port: int | None = None):
    """Resolve the routing Target for a ``models`` verb and stamp it on the renderer.

    Every verb here calls this at the point it decides local-vs-cloud, so the
    error envelopes raised downstream carry ``where`` instead of ``null``.
    Errors raised *before* this (an unsafe path segment) keep ``where: null``,
    which is correct — nothing had routed yet. Explicit
    ``emit(..., where=...)`` arguments still take precedence over the stamp.

    ``host``/``port`` route a **local** ``models`` query at a specific ComfyUI
    (the ``--host``/``--port`` flags), mirroring ``comfy upload``:
    they are validated the same way, rejected against an effective ``cloud``
    target, and otherwise handed to ``resolve_target``, which applies the local
    precedence explicit flag > ``COMFY_LOCAL_URL`` > ``127.0.0.1:8188``. With
    both ``None`` (no flags), resolution is exactly what it was before the flags
    existed. The cloud target's address comes from the signed-in account and
    ignores host/port entirely, so pairing them with a cloud target is a usage
    error rather than a silently-ignored flag — the root cause of the comfy-mcp
    bug where ``search_models`` answered from the local machine regardless of
    the configured remote target.
    """
    from comfy_cli import where as where_module
    from comfy_cli.host_port import report_usage_error, validate_host
    from comfy_cli.target import resolve_target

    # Stamp the subcommand too, so every failure envelope from here down —
    # the usage-error, ``where_invalid`` and ``host_flag_cloud`` rejections
    # and the verb's own downstream errors — names the same ``command`` as
    # the verb's success envelope rather than the renderer's group default.
    effective_command = where_module.active_command_name(command)
    renderer.command = effective_command
    supported = ("cloud",) if effective_command.endswith(" show") else ("local", "cloud")

    # Validate the flags before resolving anything: the host lands verbatim in
    # ``http://{host}:{port}/...``, so a URL-special or control character is a
    # usage error (BadParameter, exit 2) regardless of target. Port range is
    # checked the same way ``comfy upload`` does. ``report_usage_error`` emits
    # the terminating envelope for that rejection in JSON/NDJSON mode; the
    # exception still escapes, so click's exit-2 usage contract is unchanged.
    with report_usage_error(renderer):
        if host is not None:
            host = validate_host(host)
            if not host.isascii():
                host = validate_host(host.encode("idna").decode("ascii"))
        if port is not None and not (1 <= port <= 65535):
            raise typer.BadParameter(f"invalid port: {port} is out of range (1-65535)")

    decision = where_module.resolve_default_or_exit(flag=where, command=effective_command, supported=supported)
    where_module.refuse_host_port_for_deployment(
        decision, host=host, port=port, command=effective_command, supported=supported
    )
    if decision.is_deployment and command in ("models list-folder", "models list-folders"):
        from comfy_cli.deployment_target import load_context

        renderer.where = None
        return load_context(decision, renderer=renderer, command=effective_command)
    if decision.is_deployment:
        from comfy_cli.command.cloud_http import deployment_workspace

        return deployment_workspace(decision, renderer, command=effective_command)

    effective_where = "cloud" if decision.target is where_module.WhereTarget.CLOUD else "local"
    # Routing is decided, so every error envelope from here down can name the
    # target — including the `host_flag_cloud` rejection immediately below.
    renderer.where = effective_where
    # --host/--port address a local ComfyUI; the cloud target's address comes
    # from the signed-in account and ignores them (``Target.host``/``port`` are
    # documented local-only). Reject the combination rather than silently
    # answering from a machine the caller didn't name.
    if effective_where == "cloud" and (host is not None or port is not None):
        # The cloud target can come from an explicit --where, but equally from
        # COMFY_WHERE, a project/config default, or credential auto-detection —
        # so name the source rather than accusing the user of a flag they may
        # never have typed.
        source = _WHERE_SOURCE_PHRASES.get(decision.source, f"resolved to cloud by {decision.source}")
        from comfy_cli.local_address import _redact_host_value

        renderer.error(
            code="host_flag_cloud",
            message=f"--host/--port target a local ComfyUI server, but this run is {source}",
            hint=(
                "pass --where local to aim at a local server; to reach a different cloud address "
                "set COMFY_CLOUD_BASE_URL or run `comfy cloud set-base-url`"
            ),
            details={
                "host": _redact_host_value(host) if host is not None else None,
                "port": port,
                "where": effective_where,
                "where_source": decision.source,
            },
        )
        raise typer.Exit(code=1)

    target = resolve_target(where=effective_where, host=host, port=port)
    renderer.where = target.kind
    return target


# ---------------------------------------------------------------------------
# list-folders / list-folder — runtime introspection
# ---------------------------------------------------------------------------


def deployment_model_folders(context, renderer) -> dict[str, set[str]]:
    """Combine sealed model choices with ready additions and the enabled workspace store."""
    import http.client

    from comfy_cli import where
    from comfy_cli.cloud_own_models import deployment_store_target
    from comfy_cli.command.cloud_http import ResponseUnparseable
    from comfy_cli.command.workflow_check import _fetch_model_assets
    from comfy_cli.deploy_api_errors import DeployAPIError
    from comfy_cli.workflow_coverage import catalog_model_folders

    folders = catalog_model_folders(context.catalog.object_info)
    deployment = context.catalog.deployment
    for item in deployment.get("addedModels") or []:
        if isinstance(item, dict) and item.get("status") == "ready":
            folder = item.get("type") or item.get("folder")
            name = item.get("filename")
            if isinstance(folder, str) and isinstance(name, str):
                folders.setdefault(folder, set()).add(name)
    if deployment.get("readsWorkspaceModelStore") is True:
        try:
            store = deployment_store_target(context.deployment_id, context.endpoint_origin)
            rows = _fetch_model_assets(store, "", include_public=False)
        except DeployAPIError as exc:
            where.emit_deployment_preflight_error(
                renderer, exc, decision=context.decision, catalog_result=context.catalog
            )
            raise typer.Exit(1) from exc
        except (OSError, ValueError, http.client.HTTPException, ResponseUnparseable, ResponseTooLarge) as exc:
            renderer.error(
                code="cloud_http_error",
                message="Could not list the deployment workspace model library.",
                details=where.deployment_preflight_details(context.decision, catalog_result=context.catalog),
            )
            raise typer.Exit(1) from exc
        for asset in rows:
            row = _asset_to_row(asset)
            if row["name"] and "missing" not in asset["tags"]:
                folders.setdefault(row["type"], set()).add(row["name"])
    return folders


def _list_deployment(context, renderer, *, folder=None, limit=None):
    from comfy_cli.where import attach_deployment_target_fields

    folders = deployment_model_folders(context, renderer)
    payload = attach_deployment_target_fields(
        {"mode": "deployment"}, decision=context.decision, catalog_result=context.catalog
    )
    if folder is None:
        names = sorted(folders)
        payload.update(count=len(names), folders=[{"name": name, "subfolders": []} for name in names])
    else:
        names = sorted(folders.get(folder, ()))
        total = len(names)
        if limit is not None:
            names = names[: max(0, limit)]
        payload.update(
            folder=folder, total=total, shown=len(names), files=[{"name": name, "pathIndex": 0} for name in names]
        )
    if renderer.is_pretty():
        for name in names:
            renderer.console().print(sanitize_markup(name))
        renderer.info(f"{len(names)} on {context.decision.raw} (catalogue: {context.catalog.coverage})")
    renderer.emit(payload, command=renderer.command)


@app.command(
    "list-folders",
    help="List model folders on the backend/cloud — the resolved server "
    "(cloud: /api/experiment/models, local server: /models). For files already "
    "on disk in your workspace, use `comfy model list`.",
)
@tracking.track_command("models")
def list_folders_cmd(
    where: Annotated[
        str | None,
        typer.Option("--where", show_default=False, help="Override the resolved routing mode."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(help="Server host (defaults to COMFY_LOCAL_URL or 127.0.0.1). Local targets only."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(help="Server port (defaults to COMFY_LOCAL_URL or 8188). Local targets only."),
    ] = None,
):
    renderer = get_renderer()
    from comfy_cli.deployment_target import DeploymentContext

    target = _resolve_and_stamp(renderer, where, command="models list-folders", host=host, port=port)
    if isinstance(target, DeploymentContext):
        return _list_deployment(target, renderer)
    url = target.url(*_models_path_parts(target))

    try:
        data = _http_get_json(url, target)
    except urllib.error.HTTPError as e:
        _emit_http_error(
            e,
            renderer=renderer,
            target=target,
            message=f"HTTP {e.code} from {url}",
            hint="run `comfy cloud whoami` to verify auth"
            if target.is_cloud
            else local_http_error_hint(target.base_url),
        )
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ResponseTooLarge) as e:
        renderer.error(
            code="server_not_running" if not target.is_cloud else "cloud_http_error",
            message=f"failed to fetch {url}: {e}",
            hint="check `--where` and network connectivity",
        )
        raise typer.Exit(code=1) from e

    # Cloud returns [{folders: [...], name: ...}, ...]; local returns a flat list of folder names.
    # Normalize both into [{name, subfolders}] so the envelope shape is identical.
    rows: list[dict[str, Any]] = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                rows.append({"name": entry.get("name", ""), "subfolders": list(entry.get("folders") or [])})
            elif isinstance(entry, str):
                rows.append({"name": entry, "subfolders": []})
    payload = {
        "mode": "cloud" if target.is_cloud else "local",
        "url": url,
        "count": len(rows),
        "folders": rows,
    }

    if renderer.is_pretty():
        from rich.table import Table

        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("folder")
        tbl.add_column("subfolders", style="dim")
        for r in rows[:200]:
            # ``add_row`` parses markup in ``str`` cells; these are server names.
            tbl.add_row(
                sanitize_markup(r["name"]),
                sanitize_markup(", ".join(r["subfolders"])) if r["subfolders"] else "",
            )
        renderer.console().print(tbl)
        rprint(f"[dim]{len(rows)} folders ({payload['mode']})[/dim]")
    renderer.emit(payload, command="models list-folders")


@app.command(
    "list-folder",
    help="List model files in a specific folder on the backend/cloud (the resolved "
    "server). Returns name + pathIndex per entry — no enrichment. For files already "
    "on disk in your workspace, use `comfy model list`.",
)
@tracking.track_command("models")
def list_folder_cmd(
    folder: Annotated[str, typer.Argument(help="Folder name (e.g. 'loras', 'checkpoints').")],
    where: Annotated[
        str | None,
        typer.Option("--where", show_default=False, help="Override the resolved routing mode."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", show_default=False, help="Cap output to N rows."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(help="Server host (defaults to COMFY_LOCAL_URL or 127.0.0.1). Local targets only."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(help="Server port (defaults to COMFY_LOCAL_URL or 8188). Local targets only."),
    ] = None,
):
    renderer = get_renderer()
    _reject_unsafe_path_segment(folder, kind="folder", renderer=renderer)
    from comfy_cli.deployment_target import DeploymentContext

    target = _resolve_and_stamp(renderer, where, command="models list-folder", host=host, port=port)
    if isinstance(target, DeploymentContext):
        return _list_deployment(target, renderer, folder=folder, limit=limit)
    # Percent-encoded for the same reason `_local_folder_matches` does it: the
    # relaxed validation above admits spaces, `?`/`#`, and non-ASCII, none of
    # which may be allowed to alter the request. Error payloads below carry the
    # decoded `folder` so the user sees what they typed.
    url = target.url(*_models_path_parts(target), urllib.parse.quote(folder, safe=""))

    try:
        data = _http_get_json(url, target)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            renderer.error(
                code="folder_not_found",
                message=f"HTTP 404 fetching {url}",
                hint=f"try `comfy models list-folders --where {'cloud' if target.is_cloud else 'local'}`",
                details={"status": 404, "folder": folder},
            )
        elif target.is_cloud:
            renderer.error(
                code="cloud_http_error",
                message=f"HTTP {e.code} fetching {url}",
                hint="check auth / connectivity",
                details={"status": e.code, "folder": folder},
            )
        else:
            renderer.error(
                code="server_not_running",
                message=f"HTTP {e.code} fetching {url}",
                hint=local_http_error_hint(target.base_url),
                details={"status": e.code, "folder": folder},
            )
        raise typer.Exit(code=1) from e
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ResponseTooLarge) as e:
        renderer.error(
            code="cloud_http_error" if target.is_cloud else "server_not_running",
            message=f"failed to fetch {url}: {e}",
            hint="check `--where` and network connectivity",
        )
        raise typer.Exit(code=1) from e

    files = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                files.append({"name": entry.get("name", ""), "pathIndex": entry.get("pathIndex", 0)})
            elif isinstance(entry, str):
                files.append({"name": entry, "pathIndex": 0})
    total = len(files)
    if limit is not None:
        files = files[: max(0, limit)]

    payload = {
        "mode": "cloud" if target.is_cloud else "local",
        "url": url,
        "folder": folder,
        "total": total,
        "shown": len(files),
        "files": files,
    }
    if renderer.is_pretty():
        from rich.table import Table

        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("name")
        tbl.add_column("pathIndex", style="dim", justify="right")
        for f in files:
            tbl.add_row(sanitize_markup(f["name"]), sanitize_markup(f["pathIndex"]))
        renderer.console().print(tbl)
        tail = f" (of {total})" if total != len(files) else ""
        rprint(f"[dim]{len(files)} files in {folder!r}{tail} ({payload['mode']})[/dim]")
    renderer.emit(payload, command="models list-folder")


# ---------------------------------------------------------------------------
# search / show — enriched catalog (cloud), filename listing (local)
# ---------------------------------------------------------------------------


def _meta_str(asset: dict[str, Any], key: str) -> str | None:
    """First-wins lookup across user_metadata then metadata. Returns None if absent."""
    for bag_key in ("user_metadata", "metadata"):
        bag = asset.get(bag_key) or {}
        val = bag.get(key)
        if isinstance(val, str) and val:
            return val
        if isinstance(val, list) and val:
            joined = ", ".join(str(x) for x in val if x)
            if joined:
                return joined
    return None


def _meta_list(asset: dict[str, Any], key: str) -> list[str]:
    """First-wins list lookup across user_metadata then metadata."""
    for bag_key in ("user_metadata", "metadata"):
        bag = asset.get(bag_key) or {}
        val = bag.get(key)
        if isinstance(val, list):
            return [str(x) for x in val if x]
        if isinstance(val, str) and val:
            return [val]
    return []


def _asset_to_row(asset: dict[str, Any]) -> dict[str, Any]:
    """Project an Asset dict into the agent-friendly model row.

    ``name`` is the on-disk filename — what goes into a LoraLoader / UNETLoader
    combo. ``display_name`` is the human-readable label kept as a separate
    field so consumers can choose which to show.
    """
    tags = [t for t in (asset.get("tags") or []) if t not in ("models", "missing")]
    type_ = tags[0] if tags else "unknown"
    return {
        "name": asset.get("name", ""),
        "display_name": asset.get("display_name") or asset.get("name", ""),
        "type": type_,
        "tags": tags + _meta_list(asset, "additional_tags"),
        "base_model": _meta_str(asset, "base_model"),
        "trained_words": _meta_list(asset, "trained_words") or None,
        "source_url": _meta_str(asset, "repo_url") or _meta_str(asset, "source_url") or _meta_str(asset, "source_arn"),
        "preview_url": asset.get("preview_url"),
        "size": asset.get("size"),
        "is_public": asset.get("is_immutable") is True,
        "id": asset.get("id"),
    }


def _cloud_search(
    target,
    *,
    text: str | None,
    type_: str | None,
    limit: int,
    include_public: bool,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Page through /api/assets, returning ``(rows, total, total_is_lower_bound)``.

    The ``include_tags`` parameter is comma-separated, not repeated — cloud
    rejects the repeated-key form (``include_tags=a&include_tags=b``) per its
    OpenAPI spec (``style: form, explode: false``).

    ``name_contains`` is one case-insensitive substring over the whole name, so
    a query the user writes with spaces ("MiniMax H3") can never match the
    filename (``minimax_h3_…``). Search therefore follows the local rule
    (``_name_matches``: every word, separators ignored) in up to two passes:

    1. Ask the server for the query's longest fragment, the cheap narrowing
       (for one plain word that is the whole query, sent unchanged), and check
       every word client-side.
    2. If that finds nothing, the fragment may be split in the filename
       (``sdxl`` vs ``sd_xl_base_1.0``), which the server cannot see. Scan
       without ``name_contains`` and match client-side.

    A scan stops after ``_CLOUD_TOKEN_SCAN_MAX_PAGES`` pages; when it stops
    with more assets left, ``total`` counts only what it saw and the third
    value is True.
    """
    tags = ["models"]
    if type_:
        tags.append(_TYPE_TO_FOLDER.get(type_, type_))
    base: dict[str, Any] = {
        "include_tags": ",".join(tags),
        "include_public": str(include_public).lower(),
    }
    tokens = _search_tokens(text)
    if tokens is None:
        # No filter: one page, the server's own total.
        body = _assets_page(target, {**base, **_EXACT_TOTAL, "limit": min(max(limit, 1), 500)})
        rows = [_asset_to_row(a) for a in body.get("assets") or [] if isinstance(a, dict)]
        return rows, int(body.get("total") or len(rows)), False
    if not tokens:
        # Only separators: a filter nothing satisfies (same as local).
        return [], 0, False

    fragments = [f for f in _NAME_SEPARATORS.split(text.lower()) if f]
    plain_word = len(fragments) == 1 and fragments[0] == text.lower().strip()
    if plain_word:
        # The server's substring match is already exact for a plain word:
        # one page, and its total, when it finds anything.
        body = _assets_page(target, {**base, **_EXACT_TOTAL, "name_contains": text, "limit": min(max(limit, 1), 500)})
        rows = [_asset_to_row(a) for a in body.get("assets") or [] if isinstance(a, dict)]
        if rows:
            return rows, int(body.get("total") or len(rows)), False
    else:
        found = _scan_assets(target, {**base, "name_contains": max(fragments, key=len)}, tokens, limit)
        if found[1]:
            return found
    return _scan_assets(target, base, tokens, limit)


# The two one-page answers above report the server's `total` as exact.
# `capped_total=false` asks Comfy Cloud for that exact count; without it the
# server may answer with a capped one. A scan counts its own matches and
# does not send it.
_EXACT_TOTAL = {"capped_total": "false"}


def _scan_assets(
    target, params: dict[str, Any], tokens: list[tuple[str, str]], limit: int
) -> tuple[list[dict[str, Any]], int, bool]:
    """Page ``/api/assets`` with ``params``, keeping assets whose name or display name passes ``tokens``.

    Returns ``(rows, total, total_is_lower_bound)``: ``rows`` holds at most
    ``limit`` matches, ``total`` counts every match seen, and the flag is True
    when the page cap stopped the scan before the server ran out.
    """
    rows: list[dict[str, Any]] = []
    total = 0
    offset = 0
    for _ in range(_CLOUD_TOKEN_SCAN_MAX_PAGES):
        body = _assets_page(target, {**params, "limit": _CLOUD_TOKEN_SCAN_PAGE, "offset": offset})
        page = [a for a in body.get("assets") or [] if isinstance(a, dict)]
        for asset in page:
            names = (asset.get("name") or "", asset.get("display_name") or "")
            if any(isinstance(n, str) and n and _name_matches(n, tokens) for n in names):
                total += 1
                if len(rows) < max(limit, 0):
                    rows.append(_asset_to_row(asset))
        offset += len(page)
        if not page or not body.get("has_more"):
            return rows, total, False
    return rows, total, True


# A scan pages until the server runs out, because the server's filter (one
# fragment, or none) returns rows the other words still reject. Capped so a
# broad query cannot page forever: 20 × 500 = 10k assets per scan.
_CLOUD_TOKEN_SCAN_PAGE = 500
_CLOUD_TOKEN_SCAN_MAX_PAGES = 20


def _assets_page(target, params: dict[str, Any]) -> dict[str, Any]:
    """GET one page of ``/api/assets`` with ``params`` and return the JSON object."""
    url = target.url("assets") + "?" + urllib.parse.urlencode(params)
    body = _http_get_json(url, target)
    if not isinstance(body, dict):
        # Callers route JSONDecodeError to an envelope error; a non-object
        # top-level body (list/scalar) must surface the same way, not crash
        # on body.get().
        raise json.JSONDecodeError(f"unexpected response shape (not an object) from {url}", "", 0)
    return body


def _local_folder_names(target) -> list[str]:
    """Fetch the backend's model-folder list, normalized to plain folder names.

    Same endpoint (and same tolerant normalizer) as ``list_folders_cmd``: local
    serves a flat list of folder-name strings, but the dict-entry shape is
    accepted too so both server generations work.
    """
    data = _http_get_json(target.url(*_models_path_parts(target)), target)
    names: list[str] = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                name = entry.get("name", "")
            elif isinstance(entry, str):
                name = entry
            else:
                continue
            if isinstance(name, str) and name:
                names.append(name)
    return names


# Characters that separate the "words" of a model filename. Model files are
# named with any of them, inconsistently, in the same catalog:
# `sd_xl_base_1.0.safetensors`, `flux1-dev.safetensors`, `ltx-video-2b-v0.9`.
_NAME_SEPARATORS = re.compile(r"[-_. ]+")


def _search_tokens(text: str | None) -> list[tuple[str, str]] | None:
    """Split ``--text`` into ``(token, separator-squashed token)`` pairs.

    Returns ``None`` when there is no filter at all — ``--text`` omitted, or
    the falsy ``--text ""``. That is the list-everything case, and it matches
    what the cloud branch does with the same input (``if text:`` is false, so
    no ``name_contains`` is sent).

    Returns an *empty list* when ``--text`` was given but held nothing
    matchable: whitespace only, or tokens that are purely separators. Those
    are a filter nothing satisfies, not the absence of a filter — a token that
    squashes to ``""`` is a substring of every name, so keeping it would turn
    ``--text "."`` into a wildcard, and testing it raw would make it one
    anyway (every name with an extension contains ``.``). Dropping such tokens
    also stops a stray separator in a real query (``--text "sd - xl"``) from
    ANDing in a literal ``-`` that ``sd_xl_base_1.0.safetensors`` fails.
    """
    if not text:
        return None
    tokens = []
    for t in text.lower().split():
        t_squashed = _NAME_SEPARATORS.sub("", t)
        if t_squashed:
            tokens.append((t, t_squashed))
    return tokens


def _name_matches(name: str, tokens: list[tuple[str, str]] | None) -> bool:
    """Token-AND, separator-insensitive filename match.

    Every whitespace-separated token of the query must be present, in any
    order, either in the raw lowercased filename or in the filename with
    ``- _ . space`` runs squashed out. The squashed pass is what lets
    ``--text "sdxl base"`` find ``sd_xl_base_1.0.safetensors``: real model
    filenames put separators wherever the uploader felt like it, so a
    whole-string contiguous substring test (what this used to be) could not
    match a multi-word query at all.

    The token is squashed too, so the match is symmetric — ``sd-xl``,
    ``sd_xl`` and ``sdxl`` all find the same file.

    ``tokens`` carries the two no-token cases apart, per ``_search_tokens``:
    ``None`` is "no filter" (everything matches), ``[]`` is "a filter nothing
    can satisfy" (nothing matches).
    """
    if tokens is None:
        return True
    if not tokens:
        return False
    name_l = name.lower()
    name_squashed = _NAME_SEPARATORS.sub("", name_l)
    return all(t in name_l or t_squashed in name_squashed for t, t_squashed in tokens)


def _local_folder_matches(target, folder: str, *, text: str | None) -> list[dict[str, Any]]:
    """Rows for one ``/models/<folder>`` listing, client-side filtered by ``text``.

    ``folder`` is percent-encoded into the path so folder names with spaces or
    non-ASCII characters resolve correctly; the emitted rows carry the decoded
    name so ``type``/``tags`` stay human-readable.
    """
    tokens = _search_tokens(text)
    segment = urllib.parse.quote(folder, safe="")
    data = _http_get_json(target.url(*_models_path_parts(target), segment), target)
    rows: list[dict[str, Any]] = []
    if isinstance(data, list):
        for entry in data:
            name = entry.get("name", "") if isinstance(entry, dict) else (entry if isinstance(entry, str) else "")
            # A dict entry's `name` is server-controlled and may not be a string;
            # `name.lower()` below (and the cross-folder sort in `_local_search`)
            # would blow up on a non-str, so drop those the way the folder-name
            # normalizer does.
            if not isinstance(name, str) or not name:
                continue
            if not _name_matches(name, tokens):
                continue
            rows.append(
                {
                    "name": name,
                    "type": folder,
                    "tags": [folder],
                    "base_model": None,
                    "trained_words": None,
                    "source_url": None,
                    "preview_url": None,
                    "size": None,
                    "is_public": False,
                    "id": None,
                }
            )
    return rows


def _local_search(
    target,
    *,
    text: str | None,
    type_: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    """Filename listing from /models/<folder>. No enrichment available on local.

    With ``--type`` this is a single-folder fetch. Without it we walk every
    folder ``/models`` reports: local has no tag-based filtering, so a
    single-folder default (historically ``checkpoints``) made every model
    outside it invisible to text search. Walking is cheap — filename-only
    listings against a localhost server, ~20 small GETs.
    """
    # `--limit -1` would otherwise become a negative slice that silently drops
    # the last N rows while `total` still reports the full count. Clamp like
    # `_cloud_search` and `list_folder_cmd` already do.
    limit = max(0, limit)

    if type_:
        scoped = _local_folder_matches(target, _TYPE_TO_FOLDER.get(type_, type_), text=text)
        return scoped[:limit], len(scoped)

    all_matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for folder in _local_folder_names(target):
        # Folder names are server-provided, so they can't be trusted into a URL
        # path. Skip traversal shapes silently — it isn't user input to reject.
        if not _is_walkable_folder_name(folder) or folder in seen:
            continue
        seen.add(folder)
        try:
            all_matches.extend(_local_folder_matches(target, folder, text=text))
        except (OSError, ValueError):
            # One misbehaving folder must not sink the whole walk: a folder the
            # listing advertises but doesn't serve (HTTPError 404), a hung or
            # refused fetch (URLError/OSError — HTTPError and URLError are both
            # OSError subclasses), a proxy serving HTML instead of JSON
            # (json.JSONDecodeError, a ValueError), or a body over the 64 MiB
            # cap (ValueError).
            continue
    all_matches.sort(key=lambda r: (r["type"], r["name"]))
    return all_matches[:limit], len(all_matches)


def _local_search_failure_hint(e: BaseException, target, *, mcp_caller: bool) -> str:
    """Hint for a failed local models search. No auth is involved locally.

    Only a refused connection on this machine means "start a server here"; a
    refused remote host, a timeout or a non-model-list answer each need a
    different fix, and none of them is `comfy launch`.
    """
    if isinstance(e, (json.JSONDecodeError, ResponseTooLarge)):
        return f"{target.base_url} answered, but not with a model list; check `--host`/`--port` or COMFY_LOCAL_URL points at ComfyUI"
    if mcp_caller:
        launch = LAUNCH_HINT
    else:
        launch = (
            "run `comfy launch` to start a local server, or search Comfy Cloud with "
            "`--where cloud` (drop `--host`/`--port`)"
        )
    return local_unreachable_hint(e, target.base_url, launch=launch)


_EXTERNAL_SOURCES = {"civitai": ["civitai"], "hf": ["hf"], "external": list(external_search.SOURCES)}


def _external_search(renderer, *, source, text, type_, base, limit, allow_nsfw, check_access) -> None:
    """``--source civitai|hf|external``: public models on Civitai or Hugging Face."""
    sources = _EXTERNAL_SOURCES.get(source)
    if sources is None:
        renderer.error(
            code="invalid_argument",
            message=f"unknown --source {source!r}",
            hint="use installed, civitai, hf or external",
        )
        raise typer.Exit(code=2)
    if not text or not text.strip():
        renderer.error(
            code="invalid_argument",
            message=f"--source {source} needs --text",
            hint='name a style or subject, e.g. --text "pixel art" --type lora',
        )
        raise typer.Exit(code=2)
    if base is not None and base not in external_search.BASE_FAMILIES:
        renderer.error(
            code="invalid_argument",
            message=f"unknown --base {base!r}",
            hint="use one of " + ", ".join(external_search.BASE_FAMILIES),
        )
        raise typer.Exit(code=2)
    if type_ is not None:
        norm = external_search.normalize_type(type_)
        if norm is None:
            renderer.error(
                code="invalid_argument",
                message=f"--source {source} cannot filter on --type {type_!r}",
                hint="use --type " + " or ".join(external_search.TYPES) + ", or drop --type",
            )
            raise typer.Exit(code=2)
        if source == "hf" and norm == "checkpoint":
            renderer.error(
                code="invalid_argument",
                message=f"--source hf cannot filter on --type {type_!r}",
                hint="use --source civitai for checkpoints, or drop --type",
            )
            raise typer.Exit(code=2)
        type_ = norm
    if limit < 1:
        renderer.error(code="invalid_argument", message=f"--limit must be >= 1, got {limit}", hint="--limit 20")
        raise typer.Exit(code=2)
    limit = min(limit, 100)
    hits, errors = external_search.search(
        text.strip(), sources=sources, type_=type_, base=base, limit=limit, allow_nsfw=allow_nsfw
    )
    if errors and not hits and len(errors) == len(sources):
        renderer.error(
            code="external_search_failed",
            message="models search failed: " + "; ".join(f"{k}: {v}" for k, v in errors.items()),
            hint="check network access to civitai.com / huggingface.co",
        )
        raise typer.Exit(code=1)
    if check_access:
        external_search.check_access(hits)
    rows = [h.as_row() for h in hits]
    tracking.note_finished(result_count=len(rows))
    payload = {
        "mode": "external",
        "filters": {
            "text": text,
            "type": type_,
            "source": source,
            "base": base,
            "allow_nsfw": allow_nsfw,
            "check_access": check_access,
        },
        "total": len(rows),
        "total_is_lower_bound": True,
        "shown": len(rows),
        "rows": rows,
        "source_errors": errors,
        "next_step": (
            "install with `comfy model download --url <download_url>`; a row with needs_token true "
            "(or null, unchecked) may need a token: a Civitai API token for civitai rows, a Hugging "
            "Face token with the repo's access granted for hf rows"
        ),
    }
    if renderer.is_pretty():
        from rich.table import Table

        tbl = Table(show_header=True, header_style="bold")
        for col in ("source", "name", "type", "base", "needs token", "download url"):
            tbl.add_column(col, overflow="fold" if col == "download url" else "ellipsis")
        for r in rows:
            tbl.add_row(
                r["source"],
                sanitize_markup(r["name"][:60]),
                r["type"],
                sanitize_markup(r["base_family"] or r["base_model"] or ""),
                {True: "yes", False: "no", None: "?"}[r["needs_token"]],
                sanitize_markup(r["download_url"] or r["page_url"]),
            )
        renderer.console().print(tbl)
        for k, v in errors.items():
            rprint(f"[yellow]{k} unavailable: {sanitize_markup(v)}[/yellow]")
        rprint(f"[dim]{len(rows)} model(s) (external)[/dim]")
    renderer.emit(payload, command="models search")


@app.command(
    "search",
    help=(
        "Search models. Cloud: enriched via /api/assets. "
        "Local: filename match across every /models folder (--type scopes it to one)."
    ),
)
@tracking.track_command("models")
def search_cmd(
    text: Annotated[
        str | None,
        typer.Option(
            "--text",
            "-t",
            show_default=False,
            help=(
                "Match the model name (case-insensitive). Cloud: substring. "
                "Local: every word must appear, in any order, ignoring - _ . separators."
            ),
        ),
    ] = None,
    type_: Annotated[
        str | None,
        typer.Option("--type", show_default=False, help="Model type: lora, checkpoint, vae, controlnet, …"),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Cap results."),
    ] = 20,
    include_public: Annotated[
        bool,
        typer.Option(
            "--include-public/--mine-only",
            help="Cloud only: include public/shared assets (default true). On local this flag is ignored.",
        ),
    ] = True,
    where: Annotated[
        str | None,
        typer.Option("--where", show_default=False, help="Override the resolved routing mode."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(help="Server host (defaults to COMFY_LOCAL_URL or 127.0.0.1). Local targets only."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(help="Server port (defaults to COMFY_LOCAL_URL or 8188). Local targets only."),
    ] = None,
    source: Annotated[
        str,
        typer.Option(
            "--source",
            help=(
                "installed (default): models the target already has. "
                "civitai, hf or external (both): public models to download, via `comfy model download --url`."
            ),
        ),
    ] = "installed",
    base: Annotated[
        str | None,
        typer.Option(
            "--base",
            show_default=False,
            help="External sources only: base family, one of " + ", ".join(external_search.BASE_FAMILIES) + ".",
        ),
    ] = None,
    allow_nsfw: Annotated[
        bool,
        typer.Option("--allow-nsfw", help="External sources only: keep results the provider marks NSFW."),
    ] = False,
    check_access: Annotated[
        bool,
        typer.Option(
            "--check-access",
            help="External sources only: probe each download URL and set needs_token (one HEAD request per row).",
        ),
    ] = False,
    ctx: typer.Context = None,
):
    renderer = get_renderer()
    if source != "installed":
        # External search routes nowhere, so stamp the command without resolving a target.
        renderer.command = "models search"
        # A target named on this command would be silently ignored, so refuse it. A
        # target inherited from `comfy --where`, COMFY_WHERE or config is a default,
        # not a request, and does not block external search. --host / --port only
        # address a local ComfyUI and comfy-mcp forwards them on every target-aware
        # call, so they are ignored here rather than refused.
        if where is not None:
            renderer.error(
                code="invalid_argument",
                message=f"--source {source} searches public sites, not a target; drop --where",
                hint="external search contacts civitai.com / huggingface.co only; use --source installed to search a target",
            )
            raise typer.Exit(code=2)
        _external_search(
            renderer,
            source=source,
            text=text,
            type_=type_,
            base=base,
            limit=limit,
            allow_nsfw=allow_nsfw,
            check_access=check_access,
        )
        return
    if type_ is not None:
        _reject_unsafe_path_segment(type_, kind="type", renderer=renderer)
    target = _resolve_and_stamp(renderer, where, command="models search", host=host, port=port)

    try:
        if target.is_cloud:
            rows, total, total_is_lower_bound = _cloud_search(
                target, text=text, type_=type_, limit=limit, include_public=include_public
            )
        else:
            rows, total = _local_search(target, text=text, type_=type_, limit=limit)
            total_is_lower_bound = False
    except urllib.error.HTTPError as e:
        _emit_http_error(
            e,
            renderer=renderer,
            target=target,
            message=f"HTTP {e.code} during models search",
            hint="check auth (`comfy cloud whoami`) or network"
            if target.is_cloud
            else "the local server answered with an error; check `--type` names a folder from `comfy models list-folders`",
        )
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ResponseTooLarge) as e:
        hint = "check connectivity / auth"
        if not target.is_cloud:
            # comfy-mcp's search tool cannot pass --where, so the Cloud clause is
            # noise there. Key on the caller comfy-mcp declares, not on
            # COMFY_WHERE: a shell user may pin local too and can still switch.
            from comfy_cli.caller import detect_caller

            hint = _local_search_failure_hint(e, target, mcp_caller=detect_caller().kind == "comfy-mcp")
        renderer.error(
            code="cloud_http_error" if target.is_cloud else "server_not_running",
            message=f"models search failed: {e}",
            hint=hint,
        )
        raise typer.Exit(code=1) from e

    payload = {
        "mode": "cloud" if target.is_cloud else "local",
        "filters": {"text": text, "type": type_, "include_public": include_public if target.is_cloud else None},
        "total": total,
        # True when the cloud scan hit its page cap: `total` counts only the
        # assets it reached, so more matches may exist. Narrow the query.
        "total_is_lower_bound": total_is_lower_bound,
        "shown": len(rows),
        "rows": rows,
    }
    if renderer.is_pretty():
        from rich.table import Table

        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("name")
        tbl.add_column("type", style="dim")
        tbl.add_column("base_model", style="dim")
        tbl.add_column("source", style="dim")
        for r in rows:
            # Truncate first, then sanitize: escaping last keeps the markup
            # escapes balanced, and a sequence cut in half by the slice is
            # cleaned up rather than left dangling.
            tbl.add_row(
                sanitize_markup(r["name"][:60]),
                sanitize_markup(r["type"] or ""),
                sanitize_markup(r["base_model"] or ""),
                sanitize_markup((r["source_url"] or "")[:48]),
            )
        renderer.console().print(tbl)
        tail = (
            f" (of {total}{'+' if total_is_lower_bound else ''} total)"
            if total != len(rows) or total_is_lower_bound
            else ""
        )
        rprint(f"[dim]{len(rows)} model(s){tail} ({payload['mode']})[/dim]")
    knowledge.attach(
        payload,
        command="models search",
        queries=[text] if text else [],
        thin=(total == 0 and bool(text)),
        qualified=bool(text),
    )
    renderer.emit(payload, command="models search")


@app.command(
    "show",
    help="Show one model by exact name. Surfaces both metadata bags verbatim alongside the projected row.",
)
@tracking.track_command("models")
def show_cmd(
    name: Annotated[str, typer.Argument(help="Exact model filename (e.g. 'wan2.2_vae.safetensors').")],
    where: Annotated[
        str | None,
        typer.Option("--where", show_default=False, help="Override the resolved routing mode."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(
            help="Server host, for parity with the other `models` verbs. `show` needs the cloud asset "
            "catalog, so a local target (including one named here) is reported as unsupported."
        ),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(
            help="Server port, for parity with the other `models` verbs. `show` needs the cloud asset "
            "catalog, so a local target (including one named here) is reported as unsupported."
        ),
    ] = None,
):
    renderer = get_renderer()
    target = _resolve_and_stamp(renderer, where, command="models show", host=host, port=port)

    if not target.is_cloud:
        # On local there's no asset catalog. We can confirm the file exists by
        # scanning the folders, but there's no enrichment to show. Surface that
        # honestly rather than returning a misleadingly empty record.
        renderer.error(
            code="models_show_local_unsupported",
            message="`models show` requires the cloud asset catalog and isn't available on local.",
            hint="for filename-only listing on local, use `comfy models list-folder <folder>`",
        )
        raise typer.Exit(code=1)

    # `name_contains` is a server-side substring filter, so for a common
    # substring the requested exact name can land on page 2+. Page through the
    # results (honoring the server's `has_more` flag) and run the exact-name
    # check client-side on every page until we find it or the server runs out.
    candidates: list[dict] = []
    match = None
    offset = 0
    page_size = 200
    max_pages = 50  # safety cap (10k results) so a misbehaving server can't loop forever
    for _ in range(max_pages):
        qs = urllib.parse.urlencode(
            {
                "include_tags": "models",
                # `show` looks the name up in the whole catalog. Said explicitly:
                # Comfy Cloud's default for an omitted include_public is planned
                # to change to own assets only.
                "include_public": "true",
                "name_contains": name,
                "limit": page_size,
                "offset": offset,
            }
        )
        url = target.url("assets") + "?" + qs
        try:
            body = _http_get_json(url, target)
            if not isinstance(body, dict):
                raise json.JSONDecodeError(f"unexpected response shape (not an object) from {url}", "", 0)
        except urllib.error.HTTPError as e:
            renderer.error(
                code="cloud_http_error",
                message=f"HTTP {e.code} from {url}",
                hint="check auth and network",
                details={"status": e.code},
            )
            raise typer.Exit(code=1) from e
        except (urllib.error.URLError, OSError, json.JSONDecodeError, ResponseTooLarge) as e:
            renderer.error(code="cloud_http_error", message=f"models show failed: {e}")
            raise typer.Exit(code=1) from e

        page = [a for a in (body.get("assets") or []) if isinstance(a, dict)]
        candidates.extend(page)
        # First exact match wins (name or display_name).
        match = next((a for a in page if a.get("name") == name or a.get("display_name") == name), None)
        if match is not None:
            break
        offset += len(page)
        if not page or not body.get("has_more"):
            break
    if match is None:
        renderer.error(
            code="model_not_found",
            message=f"no asset with exact name {name!r} ({len(candidates)} substring matches)",
            hint="try `comfy models search --text <substring>` to find candidates",
            details={
                "close_matches": [a.get("name") for a in candidates[:10] if isinstance(a, dict)],
            },
        )
        raise typer.Exit(code=1)

    payload = {
        "row": _asset_to_row(match),
        "asset": match,  # full Asset object verbatim
    }
    if renderer.is_pretty():
        row = payload["row"]
        # Every field below is catalog text the server chose, interpolated into
        # a markup-parsing sink — sanitize each one (see comfy_cli.output.sanitize).
        rprint(f"[bold]{sanitize_markup(row['name'])}[/bold]")
        rprint(f"  type:        {sanitize_markup(row['type'])}")
        if row.get("base_model"):
            rprint(f"  base_model:  {sanitize_markup(row['base_model'])}")
        if row.get("tags"):
            rprint(f"  tags:        {sanitize_markup(', '.join(row['tags']))}")
        if row.get("source_url"):
            rprint(f"  source:      {sanitize_markup(row['source_url'])}")
        if row.get("preview_url"):
            rprint(f"  preview:     {sanitize_markup(row['preview_url'])}")
        if row.get("size"):
            rprint(f"  size:        {row['size']:,} bytes")
        trained = row.get("trained_words")
        if trained:
            rprint(f"  trained:     {sanitize_markup(', '.join(trained))}")
    renderer.emit(payload, command="models show")


# `models` (plural) is now a hidden, deprecated alias for these discovery
# leaves only — the canonical mount is `comfy model`, which also merges in the
# local-filesystem ops from `models.py`. Built here, not in
# `cmdline.py`, so the `models` lazy subcommand entry stays a plain
# `getattr(module, "deprecated_alias_app")`: resolving it only imports this
# module, not the (heavier) `models.py` local-ops module the canonical `model`
# mount needs. Declared after every `@app.command` above so the alias borrows
# the fully-populated command list — `add_deprecated_alias` snapshots
# `app.registered_commands` at call time. `add_deprecated_alias` also requires
# a `parent` Typer to mount the alias onto; that mount is discarded here —
# only the returned alias app is used, by the `models` lazy-subcommand entry.
deprecated_alias_app = add_deprecated_alias(typer.Typer(), app, old_name="models", new_name="model")
