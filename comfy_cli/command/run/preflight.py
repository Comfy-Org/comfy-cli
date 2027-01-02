"""Pre-submit checks: fetch the server's ``object_info`` and validate the
workflow before we burn a queue slot.

Three concerns live here: HTTP fetch with renderer-routed error reporting,
pure-Python workflow validation (unknown class_types, shape drift), and
partner-API node detection (used to inject the right credential into
``extra_data`` for local submits — cloud handles this server-side).
"""

from __future__ import annotations

import functools
import json
import logging
import urllib.error
import urllib.request

import typer

from comfy_cli.command.run.loader import _MAX_BODY_PREVIEW
from comfy_cli.http import plain_urlopen
from comfy_cli.output import get_renderer
from comfy_cli.output import rprint as pprint
from comfy_cli.output.sanitize import sanitize_markup

# Partner-API nodes live under `partner/...` in ComfyUI/cloud object_info
# (e.g. `partner/video/ByteDance`). The category prefix is only the fallback —
# the authoritative signal is the `api_node: true` flag.
PARTNER_NODE_CATEGORY_PREFIXES = ("partner/",)


@functools.lru_cache(maxsize=1)
def _static_partner_class_types() -> frozenset[str]:
    """Bundled partner-node class types, generated from Comfy Cloud's catalog by
    ``scripts/generate_partner_node_list.py``. Used only when the target's
    ``object_info`` is empty -- the catalog could not be loaded, or the host is
    not a loopback so it was never fetched -- so a known paid node still asks
    for consent instead of failing open."""
    from importlib import resources

    try:
        raw = resources.files("comfy_cli.cql.data").joinpath("partner_node_class_types.json").read_text("utf-8")
        return frozenset(json.loads(raw)["class_types"])
    except (OSError, ValueError, KeyError, TypeError) as exc:  # a missing data file must not break run
        logging.getLogger(__name__).warning(
            "bundled partner-node list unavailable (%s); spend gate cannot use it when the catalog is empty", exc
        )
        return frozenset()


# Cap on what we'll pull off the wire for /object_info, success or error. A
# real schema dump is a few MiB at most; the bound is there so a wedged or
# hostile server can't stream us out of memory.
_MAX_OBJECT_INFO_BYTES = 64 * 1024 * 1024


def fetch_object_info(host, port, timeout):
    """GET ``/object_info`` from the running ComfyUI server.

    The response describes every loaded node class's input schema and is what
    the converter uses to map widget values to input names, fill defaults, etc.

    Failures go through ``renderer.error(...)`` (error envelope in JSON modes,
    red panel in pretty mode) and raise ``typer.Exit(code=1)``.
    """
    renderer = get_renderer()
    from comfy_cli.local_address import add_local_headers, local_base_url, local_headers

    url = f"{local_base_url(host, port)}/api/object_info"
    # A bare URL unless COMFY_LOCAL_HEADERS adds something to send.
    target = add_local_headers(urllib.request.Request(url)) if local_headers() else url
    try:
        with plain_urlopen(target, timeout=timeout) as resp:
            body = resp.read(_MAX_OBJECT_INFO_BYTES)
    except urllib.error.HTTPError as e:
        body_text = e.read(_MAX_OBJECT_INFO_BYTES).decode("utf-8", errors="replace").strip()
        renderer.error(
            code="object_info_unavailable",
            message=f"Failed to fetch /object_info (HTTP {e.code})",
            hint="check the ComfyUI server logs; restart the server",
            details={"status": e.code, "body": body_text[:_MAX_BODY_PREVIEW]},
            where="local",
        )
        raise typer.Exit(code=1) from e
    except urllib.error.URLError as e:
        renderer.error(
            code="connection_error",
            message=f"Failed to fetch /object_info from {host}:{port}: {e.reason}",
            hint="override with --host / --port",
            where="local",
        )
        raise typer.Exit(code=1) from e
    except TimeoutError as e:
        renderer.error(
            code="connection_error",
            message=f"Failed to fetch /object_info from {host}:{port}: timed out after {timeout}s",
            hint="override with --host / --port, or raise --timeout",
            where="local",
        )
        raise typer.Exit(code=1) from e
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        renderer.error(
            code="object_info_unavailable",
            message="Server returned invalid JSON for /object_info",
            hint="check that the host:port really is a ComfyUI server",
            details={"status": 200, "body": body.decode("utf-8", errors="replace")[:_MAX_BODY_PREVIEW]},
            where="local",
        )
        raise typer.Exit(code=1) from e


# Errors ComfyUI's validate_prompt raises for any node in the submitted graph,
# before partial_execution_targets narrows what runs.
_GRAPH_WIDE_ERROR_CODES = frozenset({"missing_class_type", "unknown_class_type"})


def _preflight_validate(
    renderer,
    workflow: dict,
    object_info: dict,
    *,
    target_label: str = "server",
    where: str | None = None,
    submitted_workflow: dict | None = None,
    own_models=None,
) -> None:
    """Pre-submit validation via the pure-Python CQL engine.

    ``workflow`` is what will run. On a targeted run (``--output-node-ids``)
    that is only the targets' subgraph, while ``submitted_workflow`` is the
    full graph that goes to ``/prompt``. ComfyUI rejects a missing or unknown
    class_type anywhere in the submitted graph before it applies the targets,
    so those two checks also cover nodes outside the subgraph; every other
    check stays scoped to what runs.

    Checks unknown class_types, input shape mismatches, and catalog drift.
    Raises typer.Exit(1) on hard errors. Prints warnings in pretty mode.
    Skips silently when object_info is empty (server unreachable — fail open).

    ``where`` is the routed run target (``"local"``/``"cloud"``) stamped on the
    error envelope. It is deliberately NOT ``target_label`` — that one is prose
    for the message and its local value (``"server"``) isn't in the envelope's
    ``local|cloud`` vocabulary.

    ``own_models`` (a :class:`comfy_cli.cloud_own_models.OwnModels`, Cloud only)
    is asked about each model file value the catalog refuses: Cloud's
    ``object_info`` never lists a workspace's uploads, yet Cloud runs them. A
    value the library holds is admitted and the workflow validated again; for
    the rest, the refusal's hint says what the library said.
    """
    if not object_info:
        return

    from comfy_cli.cql import model_assets
    from comfy_cli.cql.engine import Graph

    model_assets.use_where(where)
    graph = Graph.from_object_info(object_info)
    validation = graph.validate_workflow(workflow)
    admitted: list[dict] = []
    if own_models is not None and not validation.get("valid", True):
        from comfy_cli.cloud_own_models import admit_refused, note_refusals

        admitted = admit_refused(graph, workflow, validation.get("errors", []), own_models)
        if admitted:
            validation = graph.validate_workflow(workflow)
        note_refusals(graph, workflow, validation.get("errors", []), own_models)
    if admitted and renderer.is_pretty():
        for row in admitted:
            pprint(
                f"[dim]✓ node {sanitize_markup(row['node_id'])}: {sanitize_markup(str(row['value']))} "
                "is in your Comfy Cloud model library[/dim]"
            )
    errors = list(validation.get("errors", [])) if not validation.get("valid", True) else []
    if submitted_workflow is not None and submitted_workflow is not workflow:
        skipped = graph.validate_workflow({k: v for k, v in submitted_workflow.items() if k not in workflow})
        errors += [e for e in skipped.get("errors", []) if e.get("code") in _GRAPH_WIDE_ERROR_CODES]
    if errors or not validation.get("valid", True):
        hint_parts = []
        for e in errors[:5]:
            line = f"node {e.get('node_id') or '?'}: {e.get('message', '')}"
            suggestions = e.get("suggestions") or []
            if suggestions:
                line += f" (did you mean: {', '.join(suggestions)}?)"
            if e.get("library"):
                line += f" — {e['library']}"
            hint_parts.append(line)
        renderer.error(
            code="workflow_unknown_nodes",
            message=f"Workflow has {len(errors)} validation error(s) against {target_label}",
            hint="\n".join(hint_parts),
            details={"errors": errors, "warnings": validation.get("warnings", [])},
            where=where,
        )
        raise typer.Exit(code=1)

    warnings = validation.get("warnings", [])
    if warnings and renderer.is_pretty():
        for w in warnings:
            pprint(
                f"[yellow]⚠ {sanitize_markup(w.get('field', '?'))}: {sanitize_markup(w.get('message', ''))}[/yellow]"
            )


def _resolve_default_checkpoint_or_exit(renderer, workflow: dict, object_info: dict, *, where: str) -> None:
    """Runtime-resolve the bundled default's pinned checkpoint against the
    target, in place, then report the outcome through the renderer.

    Call ONLY for the bundled default graph (``workflow_name ==
    "default_text2img"``) when the user did NOT explicitly ``--set`` the
    checkpoint. Three outcomes:

    - pinned present / can't tell (object_info empty or not enumerated) → no-op
      (fail open — preflight + the server decide);
    - pinned absent but the target has ≥1 checkpoint → substitute the first
      available one and emit a ``checkpoint_substituted`` note;
    - target positively has zero checkpoints → for ``where="local"`` a hard
      ``no_checkpoint_available`` error (exit 1) instead of a cryptic
      server-side reject; for ``where="cloud"`` a no-op (fail open), since Comfy
      Cloud provisions its models per-job and the cached enum can't prove the
      run would fail.

    ``where`` is ``"local"`` or ``"cloud"`` and drives the target label + hint.
    """
    from comfy_cli.cql.default_workflow import resolve_default_checkpoint

    target_label = "the local server" if where == "local" else "Comfy Cloud"
    _, res = resolve_default_checkpoint(workflow, object_info, target=target_label)

    # Comfy Cloud provisions its models per-job at runtime, so an empty
    # checkpoint enum in the cached/bundled cloud object_info does NOT mean the
    # run would fail — hard-erroring there would wrongly block valid default
    # cloud submits. Only the local path (where the enum reflects what's
    # actually installed) treats a positively-empty enum as a hard stop.
    if res.no_checkpoint and where == "cloud":
        return

    if res.no_checkpoint:
        # Only reachable for the local path (cloud returned above).
        hint = (
            "download a checkpoint, e.g. `comfy model download --url "
            "https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/resolve/main/"
            "v1-5-pruned-emaonly-fp16.safetensors`, then re-run — or `--set checkpoint=<name>`"
        )
        renderer.error(
            code="no_checkpoint_available",
            message=(
                f"the bundled default text2img workflow needs a checkpoint, but {target_label} has none installed"
            ),
            hint=hint,
            details={"where": where},
        )
        raise typer.Exit(code=1)

    if res.note:
        # Event fires in NDJSON/stream mode only; the pretty line covers humans.
        renderer.event("checkpoint_substituted", message=res.note, checkpoint=res.substituted_to, where=where)
        if renderer.is_pretty():
            from rich.markup import escape

            # res.note embeds a target-provided checkpoint name; escape it so a
            # name containing Rich tags can't inject terminal markup.
            pprint(f"[yellow]⚠ {escape(res.note)}[/yellow]")


def _fetch_object_info(host: str, port: int) -> dict:
    """Fetch object_info for partner-node detection + validation. Fail open."""
    try:
        from comfy_cli.cql.engine import _load_from_target

        return _load_from_target(mode="local", host=host, port=port)
    except Exception:  # noqa: BLE001 — fail open
        return {}


def _detect_partner_nodes(
    workflow: dict,
    object_info: dict,
    *,
    catalog_complete: bool = True,
) -> list[str]:
    """Return sorted unique class_types in ``workflow`` that are partner-API
    nodes (Veo, Kling, BFL, Gemini, ByteDance, Bria, etc.). Pure function —
    tests pass object_info directly.

    Detection is primarily the authoritative ``api_node: true`` flag in
    object_info, with a ``partner/...`` category-prefix fallback for servers
    that don't surface the flag. When the catalog is ``{}`` (unavailable),
    every class type is checked against the bundled list from
    ``_static_partner_class_types``. A class type missing from a NON-empty
    complete catalog is one the server cannot run, so it is left to preflight
    validation (``workflow_unknown_nodes``) rather than flagged here; when
    ``catalog_complete`` is False (a partial deployment Release catalog),
    missing class types also check ``_static_partner_class_types`` so paid
    partner nodes omitted from the partial catalog are still detected.

    A partner-API node call requires an ``api_key_comfy_org`` (or the
    OAuth-equivalent ``auth_token_comfy_org``) in ``extra_data`` at
    submit time. Without it the local server happily accepts the
    workflow at /prompt and then fails the actual node at execute time
    with ``Unauthorized: Please login first to use this node`` — a
    sharp edge observed during the Veo3 video run.
    """
    used: set[str] = set()
    for node in workflow.values():
        if isinstance(node, dict):
            ct = node.get("class_type")
            if isinstance(ct, str):
                used.add(ct)
    out: list[str] = []
    if not object_info:
        # No catalog at all: fall back to the bundled list rather than
        # assuming every node is free.
        static = _static_partner_class_types()
        return sorted(ct for ct in used if ct in static)
    static_fallback = _static_partner_class_types() if not catalog_complete else frozenset()
    for ct in used:
        info = object_info.get(ct)
        if not isinstance(info, dict):
            if ct in static_fallback:
                out.append(ct)
            continue
        if info.get("api_node") is True:
            out.append(ct)
            continue
        category = info.get("category")
        if isinstance(category, str) and category.startswith(PARTNER_NODE_CATEGORY_PREFIXES):
            out.append(ct)
    return sorted(out)
