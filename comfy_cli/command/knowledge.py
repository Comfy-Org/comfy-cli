"""``comfy knowledge`` — inspect the curated model-knowledge bundle.

    comfy knowledge status [--refresh]
    comfy knowledge resolve <alias-or-id>
    comfy knowledge pick [capability] [--check-local]
    comfy knowledge playbook <name> [--slice <id>]

Backed by :mod:`comfy_cli.knowledge`. JSON mode is the contract; pretty mode
is a short courtesy view.
"""

from __future__ import annotations

import difflib
import os
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import typer

from comfy_cli import knowledge, tracking
from comfy_cli.output import get_renderer, rprint
from comfy_cli.output.sanitize import sanitize_markup

app = typer.Typer(no_args_is_help=True, help="Inspect the curated model-knowledge bundle.")

_AUTHORING_FALLBACKS = {
    "invocation": "comfy-custom-nodes-invocation",
    "ecosystem-reference": "comfy-custom-nodes-search",
    "api-schema": "comfy-custom-nodes-api-schema",
    "validation": "comfy-custom-nodes-validation",
    "dependencies-capabilities": "comfy-custom-nodes-dependencies",
    "troubleshooting": "comfy-custom-nodes-troubleshooting",
    "packaging-publishing": "comfy-custom-nodes-packaging",
    "frontend-extension": "comfy-custom-nodes-frontend",
    "v1-to-v3-migration": "comfy-custom-nodes-migration",
    "execution-caching": "comfy-custom-nodes-caching",
}
assert set(_AUTHORING_FALLBACKS) == set(knowledge.AUTHORING_CLASSES)


class AuthoringClass(str, Enum):
    invocation = "invocation"
    ecosystem_reference = "ecosystem-reference"
    api_schema = "api-schema"
    validation = "validation"
    dependencies_capabilities = "dependencies-capabilities"
    troubleshooting = "troubleshooting"
    packaging_publishing = "packaging-publishing"
    frontend_extension = "frontend-extension"
    v1_to_v3_migration = "v1-to-v3-migration"
    execution_caching = "execution-caching"


def _env_context() -> dict[str, Any]:
    return {
        "env_file": os.environ.get(knowledge.ENV_FILE, "").strip() or None,
        # Userinfo, query and fragment can carry a token; the path still shows which bundle is configured.
        "url": tracking._scrub_value(knowledge.bundle_url()),
        "ttl_seconds": knowledge.ttl_seconds(),
        "cache_path": str(knowledge.cache_paths()[0]),
    }


def _items(value: Any) -> list:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


_UNAVAILABLE_HINTS = {
    knowledge.REASON_SIGNED_OUT: "sign in with `comfy cloud login` so the bundle can be fetched, or set COMFY_KNOWLEDGE_FILE to a knowledge.json",
    knowledge.REASON_FETCH_FAILED: "check COMFY_KNOWLEDGE_URL, or set COMFY_KNOWLEDGE_FILE to a knowledge.json",
    knowledge.REASON_ENV_FILE: "check the COMFY_KNOWLEDGE_FILE path",
}


def _require_bundle(renderer) -> knowledge.Bundle:
    bundle = knowledge.load_bundle()
    if bundle is None:
        reason = knowledge.last_reason()
        hint = _UNAVAILABLE_HINTS.get(reason, "set COMFY_KNOWLEDGE_FILE to a knowledge.json")
        renderer.error(
            code="knowledge_unavailable",
            message=f"no knowledge bundle is loaded: {reason}",
            hint=f"{hint}; see `comfy knowledge status`",
        )
        raise typer.Exit(code=1)
    return bundle


@app.command("status", help="Report which knowledge bundle is loaded, where it came from, and how big it is.")
@tracking.track_command("knowledge")
def status_cmd(
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh",
            help="Reload the bundle, ignoring the cache TTL (re-reads COMFY_KNOWLEDGE_FILE when set, else re-fetches).",
        ),
    ] = False,
):
    renderer = get_renderer()
    bundle = knowledge.load_bundle(force_fetch=refresh)
    if bundle is None:
        payload: dict[str, Any] = {"loaded": False, "reason": knowledge.last_reason(), **_env_context()}
    else:
        payload = {
            "loaded": True,
            "source": bundle.source,
            "stale": bundle.stale,
            "version": bundle.version,
            "schema_version": knowledge.SCHEMA_VERSION,
            "compiled_at": bundle.compiled_at,
            "as_of": bundle.as_of,
            "path": bundle.path,
            **_env_context(),
            "counts": {
                "models": len(bundle.models),
                "capabilities": len(bundle.capabilities),
                "aliases": len(bundle.aliases),
                "deprecations": len(bundle.deprecations),
                "custom_node_authoring": len(bundle.custom_node_authoring),
            },
        }
    if renderer.is_pretty():
        for key, value in payload.items():
            if isinstance(value, dict):
                value = ", ".join(f"{k}={v}" for k, v in value.items())
            rprint(f"[bold]{key}[/bold]: {sanitize_markup(value)}")
    renderer.emit(payload, command="knowledge status")


@app.command("authoring", help="Load one bounded custom-node authoring knowledge slice.")
@tracking.track_command("knowledge")
def authoring_cmd(
    knowledge_class: Annotated[
        AuthoringClass,
        typer.Argument(help="One of: " + ", ".join(knowledge.AUTHORING_CLASSES)),
    ],
    api_generation: Annotated[
        str | None,
        typer.Option(
            "--api-generation", help="Restrict guidance to v1 or v3; omitted returns applicable slices for both."
        ),
    ] = None,
):
    """Return canonical JIT guidance, with an explicit packaged fallback."""
    renderer = get_renderer()
    knowledge_class = knowledge_class.value
    if api_generation not in (None, "v1", "v3"):
        raise typer.BadParameter("--api-generation must be v1 or v3")
    bundle = knowledge.load_bundle()
    rows = (
        []
        if bundle is None or bundle.stale
        else [
            row
            for row in bundle.custom_node_authoring
            if knowledge_class in row["retrieval_classes"]
            and (api_generation is None or api_generation in row["api_generations"])
        ]
    )
    if rows:
        generations = sorted({generation for row in rows for generation in row["api_generations"]})
        payload = {
            "class": knowledge_class,
            "content": "\n".join(row["content"].rstrip() for row in rows) + "\n",
            "applies_to": {"api_generations": [api_generation] if api_generation else generations},
            "provenance": {
                "playbook": "custom-node-authoring",
                "slice_ids": [row["id"] for row in rows],
            },
            "bundle_version": bundle.version,
            "compiled_at": bundle.compiled_at,
            "source": "comfy-knowledge",
            "degraded": False,
        }
    else:
        from comfy_cli.skills import skill_content

        reason = (
            f"knowledge bundle unavailable ({knowledge.last_reason() or 'unknown reason'})"
            if bundle is None
            else "knowledge bundle is stale"
            if bundle.stale
            else f"bundle has no usable {knowledge_class!r} authoring slice (missing or failed schema/size validation)"
        )
        fallback = _AUTHORING_FALLBACKS[knowledge_class]
        try:
            cli_version = version("comfy-cli")
        except PackageNotFoundError:
            cli_version = "unknown"
        payload = {
            "class": knowledge_class,
            "content": skill_content(fallback),
            "applies_to": {
                "api_generations": [api_generation] if api_generation else ["v1", "v3"],
                "cli_version": cli_version,
            },
            "provenance": {"kind": "packaged-fallback", "skill": fallback},
            "bundle_version": f"packaged-cli/{cli_version}",
            "compiled_at": None,
            "source": "packaged-fallback",
            "degraded": True,
            "degraded_reason": reason,
        }
    if renderer.is_pretty():
        rprint(sanitize_markup(payload["content"]))
        if payload["degraded"]:
            rprint(f"[yellow]degraded:[/yellow] {sanitize_markup(payload['degraded_reason'])}")
    renderer.emit(payload, command="knowledge authoring")


@app.command("playbook", help="List a knowledge playbook's slices, or load one with --slice.")
@tracking.track_command("knowledge")
def playbook_cmd(
    playbook: Annotated[str, typer.Argument(metavar="NAME", help="Playbook name, e.g. run-errors.")],
    slice_id: Annotated[
        str | None,
        typer.Option("--slice", help="Slice id to load; omit it to list the playbook's slices."),
    ] = None,
):
    renderer = get_renderer()
    bundle = _require_bundle(renderer)
    playbook = playbook.strip()
    slice_id = None if slice_id is None else slice_id.strip()
    logged = [(playbook if slice_id is None else f"{playbook} {slice_id}")[: knowledge.MAX_QUERY_CHARS]]
    rows = bundle.playbook_slices.get(playbook)
    row = None if rows is None or slice_id is None else next((r for r in rows if r["id"] == slice_id), None)
    if rows is None or (slice_id is not None and row is None):
        knowledge.log_query("knowledge playbook", logged, hit_ids=[], zero_hit=True, bundle=bundle)
        if rows is None:
            renderer.error(
                code="knowledge_unknown_playbook",
                message=f"no sliced playbook is named {playbook!r}",
                details={"playbooks": sorted(bundle.playbook_slices)},
            )
        else:
            renderer.error(
                code="knowledge_unknown_slice",
                message=f"playbook {playbook!r} has no slice {slice_id!r}",
                details={"slices": [r["id"] for r in rows]},
            )
        raise typer.Exit(code=1)
    hit = f"playbook:{playbook}" if row is None else f"playbook:{playbook}#{row['id']}"
    knowledge.log_query("knowledge playbook", logged, hit_ids=[hit], zero_hit=False, bundle=bundle)
    payload: dict[str, Any] = {
        "playbook": playbook,
        "bundle_version": bundle.version,
        "compiled_at": bundle.compiled_at,
        "stale": bundle.stale,
    }
    if row is None:
        payload["slices"] = [{"id": r["id"], "heading": r["heading"]} for r in rows]
    else:
        payload.update(slice_id=row["id"], content=row["content"])
    if renderer.is_pretty():
        if row is None:
            for r in rows:
                rprint(f"[bold]{sanitize_markup(r['id'])}[/bold]  {sanitize_markup(r['heading'])}")
        else:
            rprint(sanitize_markup(row["content"]))
    renderer.emit(payload, command="knowledge playbook")


@app.command("resolve", help="Resolve a model alias or id (e.g. 'Kling 3.0', minimax-h3) to its knowledge row.")
@tracking.track_command("knowledge")
def resolve_cmd(
    query: Annotated[
        str,
        typer.Argument(
            help="Model alias or id. Case, spacing, punctuation, and leading zeros are ignored ('Hailuo 3' == 'hailuo-03')."
        ),
    ],
):
    renderer = get_renderer()
    bundle = _require_bundle(renderer)
    logged = [query.strip()[: knowledge.MAX_QUERY_CHARS]]
    model_id = knowledge.resolve_id(bundle, query)
    if model_id is None:
        knowledge.log_query("knowledge resolve", logged, hit_ids=[], zero_hit=True, bundle=bundle)
        q = query.strip().lower()
        candidates = knowledge.model_candidates(bundle, query)
        hint = "run `comfy knowledge status` to confirm a bundle is loaded; try a different alias"
        details = {
            "query": query,
            "close_matches": difflib.get_close_matches(q, list(bundle.aliases), n=5, cutoff=0.6),
        }
        if candidates:
            details["candidate_ids"] = candidates
            hint = (
                f"possible model ids (up to 5): {', '.join(candidates)}; "
                "ask which model is intended, then retry `comfy knowledge resolve <exact-id>`"
            )
        renderer.error(
            code="knowledge_unknown_model",
            message=f"no knowledge row matches {query!r}",
            hint=hint,
            details=details,
        )
        raise typer.Exit(code=1)
    knowledge.log_query("knowledge resolve", logged, hit_ids=[model_id], zero_hit=False, bundle=bundle)
    row = bundle.models[model_id]
    payload = {
        "query": query,
        "id": model_id,
        "model": row,
        "deprecation": bundle.deprecations.get(model_id),
        "bundle_version": bundle.version,
        "compiled_at": bundle.compiled_at,
        "stale": bundle.stale,
    }
    if renderer.is_pretty():
        status, route = sanitize_markup(row.get("status")), sanitize_markup(row.get("route"))
        rprint(f"[bold]{sanitize_markup(model_id)}[/bold]  status={status}  route={route}")
        for line in _items(row.get("best_for")):
            rprint(f"  [green]+[/green] {sanitize_markup(line)}")
        for pitfall in _items(row.get("pitfalls")):
            text = pitfall.get("text") if isinstance(pitfall, dict) else pitfall
            rprint(f"  [yellow]![/yellow] {sanitize_markup(text)}")
    renderer.emit(payload, command="knowledge resolve")


def _emit_capabilities(
    renderer, bundle: knowledge.Bundle, *, query: str | None = None, score_query: str | None = None
) -> None:
    """The capability list, either as the bare listing or as ``query``'s miss.

    ``query`` is the echoed string, already clipped to ``MAX_QUERY_CHARS``.
    ``score_query`` is the caller's untruncated text and defaults to ``query``.
    They differ on a long request, and the suggestions have to be scored on the
    same text the resolver just failed on, or a clip that cuts a word in half
    can make the two disagree.

    A miss is an answer, not a failure: it reports the same ``zero_hit`` and
    ``nudge`` an enrichment block uses, so one concept keeps one shape.

    A MISS AND A BARE LISTING WANT DIFFERENT SHAPES, which this used to ignore.
    Both emitted every capability with its full description. For the bare
    listing that is the request. For a miss it is a catalog dump at the exact
    moment the caller has the least use for one: measured on a production agent
    turn (Langfuse ``fd9fe5890241068643aa5237f2a07980``, 2026-11-01), a single
    unresolved capability string returned about 43 KB, the model read none of it,
    picked a capability by hand and chose a family that could not serve the
    request. The descriptions are what carry the weight, so on a miss the list
    keeps its ids and drops them, and the ranked ``candidates`` carry
    descriptions for the few rows that actually scored.
    """
    missed = query is not None
    candidates = (
        knowledge.capability_candidates(bundle, score_query if score_query is not None else query) if missed else []
    )
    caps = [
        # Ids only on a miss. The caller that needs a description for one of
        # these asks for it by id, which is one cheap round trip instead of
        # sixty-odd descriptions nobody reads.
        {"id": cid}
        if missed
        else {"id": cid, "description": _text((bundle.capabilities.get(cid) or {}).get("description"))}
        for cid in sorted(bundle.capabilities)
    ]
    payload: dict[str, Any] = {
        "capabilities": caps,
        "zero_hit": missed,
        "bundle_version": bundle.version,
        "compiled_at": bundle.compiled_at,
        "stale": bundle.stale,
    }
    if missed:
        payload["query"] = query
        payload["candidates"] = [
            {"id": cid, "description": _text((bundle.capabilities.get(cid) or {}).get("description"))}
            for cid in candidates
        ]
        payload["nudge"] = f"no curated knowledge for {query!r}; " + (
            f"closest capabilities: {', '.join(candidates)}" if candidates else "query one of the listed capability ids"
        )
    if renderer.is_pretty():
        if missed:
            rprint(f"[yellow]no curated knowledge for[/yellow] {sanitize_markup(query)}")
            for cap in payload["candidates"]:
                tail = f"  {sanitize_markup(cap['description'])}" if cap["description"] else ""
                rprint(f"[green]?[/green] [bold]{sanitize_markup(cap['id'])}[/bold]{tail}")
        for cap in caps:
            # `description` is absent on a miss, so read it rather than index it.
            desc = cap.get("description")
            tail = f"  {sanitize_markup(desc)}" if desc else ""
            rprint(f"[bold]{sanitize_markup(cap['id'])}[/bold]{tail}")
    renderer.emit(payload, command="knowledge pick")


def _check_picks_locally(picks: list[dict[str, Any]]) -> str:
    """Flag each ``oss`` pick whose template the local ComfyUI cannot run.

    Returns ``ok`` when the check ran. A pick that could not be checked carries
    its own ``local_check`` instead of a flag. A failure that would repeat for
    every pick (server down, no gallery) returns its error code instead and
    marks nothing.
    """
    from comfy_cli.command import templates as templates_cmd

    marks: list[tuple[dict[str, Any], dict[str, Any]]] = []
    listings: dict[str, list[str] | None] = {}
    rows: list[dict[str, Any]] | None = None
    index_fresh = False
    try:
        for pick in picks:
            template = pick.get("template")
            if pick.get("route") != "oss" or not template:
                continue
            if rows is None:
                rows = templates_cmd._gallery_rows(None, refresh=False)
                # A failed re-fetch serves the stale cache, which cannot show that
                # a template is absent upstream.
                index_fresh = not templates_cmd._cache_is_stale(templates_cmd._cache_path())
            try:
                _row, wf = templates_cmd._template_workflow(template, rows, refresh=False)
            except templates_cmd.TemplateCheckError as e:
                if e.code == "template_not_found" and index_fresh:
                    flag = {"available_locally": False, "unavailable_reason": knowledge.UNAVAILABLE_TEMPLATE_NOT_FOUND}
                    marks.append((pick, flag))
                else:
                    marks.append((pick, {"local_check": e.code}))
                continue
            required = templates_cmd._collect_model_requirements(wf)
            _present, missing, _warnings = templates_cmd._match_local_models(required, listings)
            verdict = templates_cmd._compute_verdict(
                api_dependent=False,
                missing=missing,
                required_count=len(required),
                node_types=templates_cmd._collect_node_class_types(wf),
            )
            if verdict == "unknown":
                marks.append((pick, {"local_check": "unknown"}))
            elif missing:
                if all(listings.get(m["directory"]) is None for m in missing):
                    reason = knowledge.UNAVAILABLE_MODEL_FOLDER_NOT_FOUND
                else:
                    reason = knowledge.UNAVAILABLE_MISSING_MODELS
                flag = {"available_locally": False, "unavailable_reason": reason, "missing_models": len(missing)}
                marks.append((pick, flag))
    except templates_cmd.TemplateCheckError as e:
        return e.code
    for pick, mark in marks:
        pick.update(mark)
    return "ok"


@app.command("pick", help="Ranked model picks or unranked discovery routes; omit it to list every capability.")
@tracking.track_command("knowledge")
def pick_cmd(
    capability: Annotated[
        str | None,
        typer.Argument(help="Capability id (e.g. lipsync, text-to-video). Omit to list every capability."),
    ] = None,
    check_local: Annotated[
        bool,
        typer.Option(
            "--check-local",
            help=(
                "Check each oss pick's template against the local ComfyUI's model folders and flag "
                "the picks it cannot run. Fetches uncached template workflows and calls the local server."
            ),
        ),
    ] = False,
):
    renderer = get_renderer()
    bundle = _require_bundle(renderer)
    if capability is None or not capability.strip():
        _emit_capabilities(renderer, bundle)
        return
    logged = [capability.strip()[: knowledge.MAX_QUERY_CHARS]]
    cap = knowledge.pick(bundle, capability)
    if cap is None:
        knowledge.log_query("knowledge pick", logged, hit_ids=[], zero_hit=True, bundle=bundle)
        # `knowledge.pick` above routed on the full text, so score the suggestions
        # on it too; `logged[0]` is the clipped echo and stays the echo.
        _emit_capabilities(renderer, bundle, query=logged[0], score_query=capability.strip())
        return
    capability_id = _text(cap.get("id")) or capability.strip().lower()
    knowledge.log_query("knowledge pick", logged, hit_ids=[f"cap:{capability_id}"], zero_hit=False, bundle=bundle)
    picks = []
    for p in cap["picks"]:
        entry = knowledge.pick_entry(bundle, p)
        if "fits" in p:
            entry["fits"] = p["fits"]
        picks.append(entry)
    discovery = knowledge.discovery_entries(cap)
    payload = {
        "capability": capability_id,
        "zero_hit": False,
        "description": _text(cap.get("description")),
        "as_of": _text(cap.get("as_of")),
        "picks": picks,
        "bundle_version": bundle.version,
        "compiled_at": bundle.compiled_at,
        "stale": bundle.stale,
    }
    if discovery:
        payload["discovery"] = discovery
    if failure_policy := knowledge.discovery_failure_policy(cap):
        payload["failure_policy"] = failure_policy
    if check_local:
        payload["local_check"] = _check_picks_locally(picks)
        if discovery and payload["local_check"] == "ok":
            payload["local_check"] = "discovery_not_checked"
    if renderer.is_pretty():
        from rich.table import Table

        if picks:
            columns = ("rank", "model", "route", "template", "status", "caveat", "best_for")
            if check_local:
                columns += ("unavailable_reason", "local_check")
            tbl = Table(show_header=True, header_style="bold")
            for col in columns:
                tbl.add_column(col)
            for p in picks:
                cells = {**p, "best_for": ", ".join(p.get("best_for") or [])}
                tbl.add_row(*(sanitize_markup("" if cells.get(c) is None else cells[c]) for c in columns))
            renderer.console().print(tbl)
        if discovery:
            tbl = Table(show_header=True, header_style="bold", title="Unranked discovery routes")
            for col in ("route", "templates", "nodes", "description"):
                tbl.add_column(col)
            for route in discovery:
                cells = {
                    **route,
                    "templates": ", ".join(route.get("templates") or []),
                    "nodes": ", ".join(node["id"] for node in route.get("nodes") or []),
                }
                tbl.add_row(
                    *(
                        sanitize_markup("" if cells.get(col) is None else cells[col])
                        for col in ("route", "templates", "nodes", "description")
                    )
                )
            renderer.console().print(tbl)
        if failure_policy := payload.get("failure_policy"):
            rprint(f"[bold]Authored failure policy:[/bold] {sanitize_markup(failure_policy)}")
        if check_local and payload["local_check"] != "ok":
            rprint(f"[yellow]local check did not finish:[/yellow] {payload['local_check']}")
    renderer.emit(payload, command="knowledge pick")
