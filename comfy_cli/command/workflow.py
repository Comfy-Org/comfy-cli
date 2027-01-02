"""``comfy workflow`` — slot-based editing of ComfyUI frontend-format workflows.

Three primitives:

    comfy workflow slots <file>                        # what can I tweak?
    comfy workflow set-slot <file> ADDR=VALUE [...]    # tweak one or more
    comfy workflow vary <file> --slot ADDR='[v1,v2]'   # produce N variants

Plus one read-only reader that needs no object_info at all:

    comfy workflow notes <file>                        # what did the author write?

Workflows must be **frontend-format** (the regular ComfyUI save — has
``nodes[]`` / ``links[]``, may contain subgraphs). API-format (the export
that ``comfy run`` consumes) is rejected with a clean envelope and a hint.

Slot addresses follow CQL's format: ``<instance_id>.<input_name>``. Run
``slots`` first to discover them.
"""

from __future__ import annotations

import json
import re
import shlex
import unicodedata
from pathlib import Path
from typing import Annotated, Any

import typer

from comfy_cli import node_address, tracking
from comfy_cli.cloud_project import CloudProjectOption
from comfy_cli.file_utils import atomic_write_text

# Aliased at module scope rather than lazy-imported: a class used in ``except``
# clauses at module scope cannot be resolved lazily. ``comfy_cli.http`` is
# stdlib-only and tiny, and ``search.py``/``jobs.py`` already pull
# ``urllib.request`` in at import time, so the precedent exists.
from comfy_cli.http import ResponseTooLarge as _ResponseTooLarge
from comfy_cli.output import get_renderer, rprint
from comfy_cli.output.sanitize import sanitize_markup
from comfy_cli.workflow_source import RUN_ON_CLOUD_SOURCE, is_run_on_cloud, workflow_source_headers

app = typer.Typer(no_args_is_help=True, help="Slot-based editing of frontend-format ComfyUI workflows.")


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _is_frontend_format(data: Any) -> bool:
    """Heuristic: frontend format has ``nodes`` as a list. API format has it as a dict keyed by IDs."""
    return isinstance(data, dict) and isinstance(data.get("nodes"), list)


def _load_workflow_or_fail(renderer, path: str) -> tuple[Path, dict[str, Any]]:
    """Read + parse + format-check a workflow file. Exit with envelope on any failure."""
    p = Path(path).expanduser()
    if not p.is_file():
        renderer.error(
            code="workflow_not_found",
            message=f"Workflow file not found: {path}",
            hint="check the path",
        )
        raise typer.Exit(code=1)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as e:
        renderer.error(code="workflow_not_found", message=f"Unable to read workflow file: {e}")
        raise typer.Exit(code=1) from e
    except json.JSONDecodeError as e:
        renderer.error(
            code="workflow_invalid_json",
            message=f"Workflow file is not valid JSON: {e}",
            hint="check the file or re-export from ComfyUI",
        )
        raise typer.Exit(code=1) from e
    if not _is_frontend_format(data):
        renderer.error(
            code="workflow_not_frontend_format",
            message="`comfy workflow` requires the frontend-format workflow (with `nodes[]` / `links[]`).",
            hint="in ComfyUI, use `File > Save (As)` to export the editing format. "
            "The `File > Export (API)` output is for `comfy run`, not for editing.",
            details={"path": str(p)},
        )
        raise typer.Exit(code=1)
    return p, data


def _deployment_edit_graph(where, *, input_path, host, port, command):
    """Keep the shared file-only graph loader independent of ambient deployments."""
    from comfy_cli import where as where_module
    from comfy_cli.cql import model_assets

    try:
        decision = where_module.resolve_default(where)
    except ValueError as exc:
        if input_path is not None and where is None and not isinstance(exc, where_module.WhereUnsupportedError):
            return None
        raise where_module.where_error_exit(exc, command=command, supported=("local", "cloud", "deployment")) from exc
    if not decision.is_deployment:
        return None
    where_module.refuse_host_port_for_deployment(
        decision, host=host, port=port, command=command, supported=("local", "cloud", "deployment")
    )
    renderer = get_renderer()
    renderer.where = None
    model_assets.use_where(decision.raw)
    graph, catalog = _load_validate_graph(
        decision, host=host, port=port, input_path=input_path, command=command, renderer=renderer
    )
    where_module.attach_deployment_target_fields(renderer.deployment_receipt, decision=decision, catalog_result=catalog)
    return graph


def _get_graph(input_path: str | None, host: str | None, port: int | None, on_stale=None, where: str | None = None):
    """Build a Graph from the resolved object_info source.

    The live (non-``--input``) fetch goes through ``resilient_load_object_info``,
    which auto-caches successful fetches, retries once after a session refresh,
    and falls back to the last cached dump (with a stderr warning) when the
    server/session is briefly unreachable.

    ``on_stale``, if provided, is fired when a stale-cache fallback occurs:
    ``on_stale(host_key, error_str)``.
    """
    from comfy_cli import where as where_module
    from comfy_cli.cql import model_assets
    from comfy_cli.cql.engine import Graph, LoadError, load_error_envelope_fields

    model_assets.use_where(where)
    renderer = get_renderer()
    try:
        if input_path is not None:
            # Explicit offline dump — Graph.load reads + annotates it.
            return Graph.load(input_path=input_path, host=host, port=port)
        decision = where_module.resolve_for_ignore_command(where)
        mode = "cloud" if decision.target is where_module.WhereTarget.CLOUD else "local"
        renderer.where = mode
        from comfy_cli.cql.loader import resilient_load_object_info

        raw = resilient_load_object_info(
            mode=mode,
            host=host,
            port=port,
            on_stale=on_stale,
        )
        graph = Graph.from_object_info(raw)
        graph._try_default_annotations()
        return graph
    except LoadError as e:
        hint, _ = load_error_envelope_fields(e, "pass --input <path>, or start the server with `comfy launch`")
        renderer.error(
            code="cql_no_graph",
            message=str(e),
            hint=hint,
        )
        raise typer.Exit(code=1) from e


def _atomic_write_text(path: Path, content: str) -> None:
    """Write via tmp + rename so SIGINT mid-write can't leave a half-written file.

    Branch-local helper: main removed the two call sites this served when it
    reworked those paths, which took the definition with it, but the CRDT edit
    commands in ``workflow_edit`` still write drafts through it.
    """
    import os

    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _parse_value(raw: str) -> Any:
    """Parse a CLI-supplied value as JSON; fall back to the literal string."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _split_addr_value(arg: str, renderer) -> tuple[str, Any]:
    """Split ``addr=value`` and parse value as JSON-or-string."""
    if "=" not in arg:
        renderer.error(
            code="workflow_slot_invalid",
            message=f"Expected `ADDR=VALUE`, got {arg!r}",
            hint='example: `6.text="a cat"` — run `comfy workflow slots <file>` first to list real addresses (`<node_id>.<input>`)',
        )
        raise typer.Exit(code=1)
    addr, _, raw = arg.partition("=")
    return addr.strip(), _parse_value(raw)


# ---------------------------------------------------------------------------
# slots
# ---------------------------------------------------------------------------


@app.command("slots", help="List the agent-tweakable slots a workflow exposes.")
@tracking.track_command("workflow")
def slots_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    input_path: Annotated[
        str | None,
        typer.Option("--input", show_default=False, help="Path to a saved object_info JSON (offline)."),
    ] = None,
    host: Annotated[str | None, typer.Option(show_default=False)] = None,
    port: Annotated[int | None, typer.Option(show_default=False)] = None,
    template_id: Annotated[
        str,
        typer.Option("--id", show_default=False, help="Template ID label; cosmetic only — defaults to the filename."),
    ] = "",
    select: Annotated[
        str | None,
        typer.Option(
            "--select",
            show_default=False,
            help="Project the payload: dot path (slots.0.address), wildcard (slots.#.address), comma multi-select.",
        ),
    ] = None,
    node: Annotated[
        str | None,
        typer.Option(
            "--node",
            show_default=False,
            help="Only this node's slots: a node id, a subgraph instance id (with every <id>:<inner> inside it), "
            "or the template id of a node `get_template` inserted (57 for insert:<op>:root:node:57).",
        ),
    ] = None,
):
    renderer = get_renderer()
    p, workflow = _load_workflow_or_fail(renderer, file)
    _stale: dict = {}
    graph = _get_graph(
        input_path, host, port, on_stale=lambda key, err: _stale.update(stale=True, source=key, reason=err)
    )

    template_id = template_id or p.stem
    try:
        schema = graph.get_template_schema(template_id, workflow)
    except (ValueError, KeyError) as e:
        renderer.error(code="workflow_slot_invalid", message=f"Could not extract slots: {e}")
        raise typer.Exit(code=1) from e

    slots = _with_template_node_ids(workflow, schema.get("slots") or [])
    if node is not None:
        slots = _node_slots_or_exit(renderer, workflow, graph, slots, node.strip())
    payload = {
        "workflow": str(p),
        "id": schema.get("id"),
        "count": len(slots),
        "slots": slots,
    }

    warnings: list[dict] = []
    if _stale:
        payload["stale"] = True
        warnings.append(
            {"code": "object_info_stale", "message": f"served from cache ({_stale['source']}): {_stale['reason']}"}
        )
    # A node whose saved widget layout the current catalog cannot reconcile
    # advertises no slots rather than guessed ones. Say which node and why, or
    # its absence from the list reads as "this node has nothing to edit".
    warnings.extend(schema.get("warnings") or [])
    if warnings:
        payload["warnings"] = warnings

    if select is not None:
        from comfy_cli.selector import emit_selected

        return emit_selected(renderer, payload, select, command="workflow slots")

    if renderer.is_pretty():
        from rich.markup import escape
        from rich.table import Table

        slots = payload["slots"]
        if not slots:
            where = "in this workflow" if node is None else f"on node {escape(node)}"
            rprint(f"[dim]No tweakable slots {where}.[/dim]")
        else:
            tbl = Table(show_header=True, header_style="bold")
            tbl.add_column("address", no_wrap=True)
            tbl.add_column("type", style="dim", no_wrap=True)
            tbl.add_column("current", style="dim", overflow="fold")
            for s in slots:
                if not isinstance(s, dict):
                    continue
                addr = s.get("address") or s.get("name") or ""
                t = s.get("type") or ""
                val = s.get("current_value")
                tbl.add_row(str(addr), str(t), "" if val is None else str(val)[:80])
            renderer.console().print(tbl)
            rprint(f"[dim]{len(slots)} slot(s) · run `comfy workflow set-slot {p} <addr>=<value>`[/dim]")
    renderer.emit(payload, command="workflow slots")


def _with_template_node_ids(workflow: dict, slots: list) -> list:
    """Stamp ``template_node_id`` on the slots of a node ``get_template``
    inserted, so ``--select 'slots.#(template_node_id=="57")#'`` finds the node
    by the id the template showed — the row's own ids are the remapped
    ``insert:<op>:root:node:57``, which no bare-id query matches."""
    from comfy_cli.workflow_ops import template_node_id

    by_instance: dict[str, str | None] = {}
    for slot in slots:
        if not isinstance(slot, dict) or not isinstance(slot.get("instance_id"), str):
            continue
        iid = slot["instance_id"]
        if iid not in by_instance:
            by_instance[iid] = template_node_id(workflow, iid)
        if by_instance[iid] is not None:
            slot["template_node_id"] = by_instance[iid]
    return slots


def _node_slots_or_exit(renderer, workflow: dict, graph, slots: list, node: str) -> list:
    """The slots ``--node`` names, with read-side node-address precedence: a
    literal id wins, else the one inserted node it is the template id of, else
    a ``print`` binding name (``workflow_ops._template_id``).

    This deliberately resolves a node before considering its widgets.  It is
    narrower than ``set-widget``'s widget-sensitive fallback: when a literal
    node exists but lacks the requested widget, that writer can still try the
    unique inserted node carrying the same template id.
    """
    from comfy_cli import workflow_ops

    if not node:
        renderer.error(
            code="workflow_slot_invalid",
            message="--node must not be empty",
            hint="pass a node id from `comfy workflow ls-nodes`, or drop --node to list every slot",
            details={"node": node, "candidates": []},
        )
        raise typer.Exit(code=1)
    node_ref = int(node) if node.lstrip("-").isdigit() else node
    try:
        want = node_address.split_node_address(workflow, str(workflow_ops._template_id(workflow, node_ref, graph)))
    except node_address.AmbiguousNodeAddress as e:
        # A read refuses the undecidable address for the same reason an edit
        # does: listing one of the two nodes' slots would teach the caller an
        # address that does not mean what the listing says it means.
        renderer.error(
            code=e.code,
            message=str(e),
            hint="rename one of the two nodes in the ComfyUI editor, or name the interior node's host instead — "
            "`comfy workflow ls-nodes <file>` lists both",
            details={**e.details, "candidates": []},
        )
        raise typer.Exit(code=1) from e
    resolution_error = None
    try:
        workflow_ops._navigate_subgraph_path(workflow, want)
    except ValueError as e:
        resolution_error = e
    else:
        # Compared by path segment: an interior id can itself contain a separator.
        paths: dict[str, list[list[str]]] = {}
        rows = []
        for s in slots:
            iid = s.get("instance_id") if isinstance(s, dict) else None
            if not isinstance(iid, str):
                continue
            if iid not in paths:
                try:
                    paths[iid] = node_address.node_address_interpretations(workflow, iid) or [
                        node_address.fallback_segments(workflow, iid)
                    ]
                except node_address.AmbiguousNodeAddress as e:
                    renderer.error(code=e.code, message=str(e), details=e.details)
                    raise typer.Exit(code=1) from e
            if any(path[: len(want)] == want for path in paths[iid]):
                rows.append(s)
        return rows
    candidates = workflow_ops.inserted_candidates(workflow, node_ref)
    if len(candidates) > 1:
        message = (
            f"node {node} is ambiguous: {len(candidates)} inserted templates carry it — "
            f"pass one of: {', '.join(candidates)}"
        )
    else:
        message = f"{resolution_error}. Nodes in this workflow: {workflow_ops._available_nodes_hint(workflow)}"
    renderer.error(
        code="workflow_slot_invalid",
        message=message,
        hint="pass a node id from `comfy workflow ls-nodes`, or drop --node to list every slot",
        details={"node": node, "candidates": candidates},
    )
    raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# set-slot
# ---------------------------------------------------------------------------


@app.command("set-slot", help="Apply one or more slot overrides to a workflow in place (or --stdout).")
@tracking.track_command("workflow")
def set_slot_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    overrides: Annotated[list[str], typer.Argument(metavar="ADDR=VALUE...", help="One or more ADDR=VALUE pairs.")],
    stdout: Annotated[
        bool,
        typer.Option(
            "--stdout/--in-place",
            show_default=False,
            help="Return the result instead of writing back to <file>: `data.workflow_json` in the "
            "envelope under --json, or the raw workflow on stdout with --no-json. Redirecting "
            "stdout selects JSON mode, so `--stdout > new.json` needs --no-json to get a raw workflow.",
        ),
    ] = False,
    input_path: Annotated[str | None, typer.Option("--input", show_default=False)] = None,
    host: Annotated[str | None, typer.Option(show_default=False)] = None,
    port: Annotated[int | None, typer.Option(show_default=False)] = None,
):
    renderer = get_renderer()
    p, workflow = _load_workflow_or_fail(renderer, file)
    _stale: dict = {}
    graph = _get_graph(
        input_path, host, port, on_stale=lambda key, err: _stale.update(stale=True, source=key, reason=err)
    )

    overrides_dict: dict[str, Any] = {}
    for raw in overrides:
        addr, value = _split_addr_value(raw, renderer)
        overrides_dict[addr] = value

    try:
        new_workflow, warnings = graph.apply_slots(workflow, overrides_dict)
    except node_address.AmbiguousNodeAddress as e:
        # Its own code, like every other verb's: the TARGET is undecidable, so
        # "see valid addresses" is the wrong instruction — both spellings are
        # valid, which is the problem. `apply_slots` works on a copy, so the
        # file is untouched.
        renderer.error(
            code=e.code,
            message=str(e),
            hint="rename one of the two nodes in the ComfyUI editor, or address the interior node from a host "
            "whose id does not collide — `comfy workflow ls-nodes <file>` lists both",
            details=e.details,
        )
        raise typer.Exit(code=1) from e
    except ValueError as e:
        renderer.error(
            code="workflow_slot_invalid",
            message=str(e),
            hint="run `comfy workflow slots <file>` to see valid addresses + types",
        )
        raise typer.Exit(code=1) from e

    # Fold the stale-cache note into `warnings` up front so every exit path —
    # including the `--stdout` early return below — reports it.
    if _stale:
        warnings = list(warnings) + [
            {"code": "object_info_stale", "message": f"served from cache ({_stale['source']}): {_stale['reason']}"}
        ]

    # `--stdout` in human mode is a pipe target: print the raw workflow so
    # `comfy workflow set-slot ... --stdout --no-json > new.json` keeps working.
    # `--no-json` is required there: a redirect makes stdout a non-TTY, which
    # `Renderer.resolve` reads as JSON mode. In JSON mode stdout is reserved
    # for the envelope (see docs/json-output.md), so the modified workflow
    # rides in `data.workflow_json` instead — a bare workflow object is not an
    # `envelope/1` and machine callers reject it.
    if stdout and renderer.is_pretty():
        import sys

        sys.stdout.write(json.dumps(new_workflow, indent=2))
        sys.stdout.write("\n")
        sys.stdout.flush()
        # stdout now holds exactly the workflow; warnings would corrupt it, so
        # they go to stderr rather than being dropped.
        for w in warnings:
            renderer.stderr_console().print(f"[yellow]warning:[/yellow] {w}")
        return

    if not stdout:
        atomic_write_text(p, json.dumps(new_workflow, indent=2))

    payload: dict[str, Any] = {
        "workflow": str(p),
        "applied": list(overrides_dict.keys()),
        "warnings": warnings,
        "wrote": None if stdout else str(p),
    }
    if stdout:
        payload["out"] = "stdout"
        payload["workflow_json"] = new_workflow
    if _stale:
        payload["stale"] = True
    if renderer.is_pretty():
        rprint(f"[bold green]✓[/bold green] applied {len(overrides_dict)} slot(s) → [dim]{p}[/dim]")
        for addr in overrides_dict:
            rprint(f"  [dim]·[/dim] {addr}")
        for w in warnings:
            rprint(f"  [yellow]warning:[/yellow] {w}")
    renderer.emit(payload, command="workflow set-slot", changed=not stdout)


# ---------------------------------------------------------------------------
# vary
# ---------------------------------------------------------------------------


@app.command(
    "vary",
    help="Produce N workflow variants from a per-slot value list. Emits NDJSON (or `data.variants` under --json).",
)
@tracking.track_command("workflow")
def vary_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    slot: Annotated[
        list[str],
        typer.Option(
            "--slot",
            help="ADDR='[v1,v2,...]' — repeat per slot. Lists are zipped, so all --slot args must have the same length.",
        ),
    ],
    input_path: Annotated[str | None, typer.Option("--input", show_default=False)] = None,
    host: Annotated[str | None, typer.Option(show_default=False)] = None,
    port: Annotated[int | None, typer.Option(show_default=False)] = None,
    out_dir: Annotated[
        str | None,
        typer.Option(
            "--out-dir",
            show_default=False,
            help="If set, write each variation to <out-dir>/<stem>_<N>.json. Otherwise return the "
            "variants: `data.variants` in the envelope under --json, or NDJSON on stdout with "
            "--no-json. Redirecting stdout selects JSON mode, so `> out.ndjson` needs --no-json.",
        ),
    ] = None,
):
    renderer = get_renderer()
    p, workflow = _load_workflow_or_fail(renderer, file)
    _stale: dict = {}
    graph = _get_graph(
        input_path, host, port, on_stale=lambda key, err: _stale.update(stale=True, source=key, reason=err)
    )

    # Parse each --slot ADDR='[a,b,c]'. Each value must be a JSON list.
    by_addr: dict[str, list[Any]] = {}
    for raw in slot:
        addr, value = _split_addr_value(raw, renderer)
        if not isinstance(value, list):
            renderer.error(
                code="workflow_slot_invalid",
                message=f"--slot {addr}: value must be a JSON array (got {type(value).__name__}).",
                hint='example: --slot \'6.text=["a cat","a dog"]\' — run `comfy workflow slots <file>` first to list real addresses (`<node_id>.<input>`)',
            )
            raise typer.Exit(code=1)
        by_addr[addr] = value

    if not by_addr:
        renderer.error(code="workflow_slot_invalid", message="vary needs at least one --slot")
        raise typer.Exit(code=1)

    lengths = {addr: len(vals) for addr, vals in by_addr.items()}
    n = next(iter(lengths.values()))
    if any(length != n for length in lengths.values()):
        renderer.error(
            code="workflow_slot_invalid",
            message=f"All --slot lists must have the same length. Got: {lengths}",
        )
        raise typer.Exit(code=1)

    variations = [{addr: vals[i] for addr, vals in by_addr.items()} for i in range(n)]

    try:
        workflows, warnings = graph.expand_variations(workflow, variations)
    except ValueError as e:
        renderer.error(code="workflow_slot_invalid", message=str(e))
        raise typer.Exit(code=1) from e

    if _stale:
        warnings = list(warnings) + [
            {"code": "object_info_stale", "message": f"served from cache ({_stale['source']}): {_stale['reason']}"}
        ]

    written: list[str] = []
    # Same envelope contract as set-slot --stdout: raw NDJSON on stdout is the
    # human/pipe form; in JSON mode stdout belongs to the envelope, so the
    # variants ride in `data.variants` instead.
    variants: list[dict[str, Any]] | None = None
    # True once stdout carries the NDJSON stream — the human summary below must
    # then go to stderr, or `comfy workflow vary ... --no-json > out.ndjson`
    # ends with a non-JSON line and breaks strict line-delimited consumers.
    piped_ndjson = False
    if out_dir:
        out = Path(out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        for i, wf in enumerate(workflows):
            target = out / f"{p.stem}_{i:03d}.json"
            atomic_write_text(target, json.dumps(wf, indent=2))
            written.append(str(target))
    elif renderer.is_pretty():
        import sys

        for wf in workflows:
            sys.stdout.write(json.dumps(wf))
            sys.stdout.write("\n")
        sys.stdout.flush()
        piped_ndjson = True
    else:
        variants = list(workflows)

    payload: dict[str, Any] = {
        "workflow": str(p),
        "count": len(workflows),
        "warnings": warnings,
        "out_dir": str(Path(out_dir).expanduser()) if out_dir else None,
        "written": written,
        "variants": variants,
    }
    if _stale:
        payload["stale"] = True
    if renderer.is_pretty():
        say = renderer.stderr_console().print if piped_ndjson else rprint
        say(f"[bold green]✓[/bold green] produced {len(workflows)} variation(s)")
        if written:
            for path in written[:5]:
                say(f"  [dim]→[/dim] {path}")
            if len(written) > 5:
                say(f"  [dim]… and {len(written) - 5} more[/dim]")
        for w in warnings:
            say(f"  [yellow]warning:[/yellow] {w}")
    renderer.emit(payload, command="workflow vary", changed=bool(written))


# ---------------------------------------------------------------------------
# notes
# ---------------------------------------------------------------------------

# The two documentation-note types the ComfyUI frontend registers
# (``src/extensions/core/noteNode.ts``). Both are UI-only virtual nodes — they
# carry no schema and are stripped by API conversion (see
# ``workflow_to_api._UI_ONLY_NODE_TYPES``), so reading them is pure JSON
# parsing: no object_info, no running server.
_NOTE_NODE_TYPES = frozenset({"Note", "MarkdownNote"})


def _str_or_none(value: Any) -> str | None:
    """Coerce an untrusted workflow value to the schema's ``string | null``.

    ``notes[].title`` and ``notes[].subgraph.name`` are declared ``string|null``
    in ``schemas/workflow.json``, but a hand-edited file can carry any JSON type
    there. Stringify rather than drop, so the value still reaches the caller.
    """
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _extract_notes(workflow: dict) -> list[dict]:
    """Collect Note/MarkdownNote nodes from the top-level graph and subgraph defs.

    Both note types register one widget, the text; :func:`note_text` reads it
    from each form a save can hold it in.

    Every container is type-checked before it is walked: ``_is_frontend_format``
    only vouches for the top-level ``nodes`` list, so ``definitions.subgraphs``,
    a subgraph's own ``nodes``, and each node's ``type`` are all attacker-shaped
    for a malformed-but-parseable file. A wrong type there must degrade to "no
    notes found", never to an uncaught ``TypeError``.
    """
    from comfy_cli.workflow_print import note_text

    out: list[dict] = []

    def _scan(nodes, subgraph):
        if not isinstance(nodes, list):
            return
        for n in nodes:
            if not isinstance(n, dict):
                continue
            # Guard the type before the frozenset membership test: an unhashable
            # value (list/dict) would raise TypeError rather than miss the set.
            node_type = n.get("type")
            if not isinstance(node_type, str) or node_type not in _NOTE_NODE_TYPES:
                continue
            text = note_text(n)
            out.append(
                {
                    "id": n.get("id"),
                    "type": node_type,
                    "title": _str_or_none(n.get("title")),
                    "text": text,
                    "agent_note": isinstance(n.get("properties"), dict) and n["properties"].get("agent_note") is True,
                    "pos": n.get("pos"),
                    "size": n.get("size"),
                    "subgraph": subgraph,
                }
            )

    _scan(workflow.get("nodes"), None)
    definitions = workflow.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    if isinstance(subgraphs, list):
        for sg in subgraphs:
            if isinstance(sg, dict):
                _scan(sg.get("nodes"), {"id": sg.get("id"), "name": _str_or_none(sg.get("name"))})
    return out


def _safe_console_text(value: Any) -> str:
    """Render an untrusted workflow-file value safely for the pretty console.

    Strips terminal control sequences (so note text can't emit ANSI/OSC escapes)
    and then neutralizes rich markup (so a literal ``[/]`` in a note renders as
    itself instead of raising ``MarkupError`` or spoofing styled output).
    """
    from rich.markup import escape

    return escape(_strip_terminal_controls(str(value)))


@app.command("notes", help="List the documentation notes (Note/MarkdownNote nodes) a workflow carries.")
@tracking.track_command("workflow")
def notes_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
):
    """Read the authored notes out of a workflow — offline, read-only.

    Notes are where template authors put the human-facing documentation an
    agent otherwise has to ``grep`` the raw JSON for (LoRA trigger words, model
    download links, usage caveats). API-format files are rejected: the
    conversion drops note nodes entirely, so there is nothing to read there.
    """
    renderer = get_renderer()
    p, workflow = _load_workflow_or_fail(renderer, file)
    notes = _extract_notes(workflow)
    payload = {"workflow": str(p), "count": len(notes), "notes": notes}
    if renderer.is_pretty():
        if not notes:
            rprint("[dim]No notes in this workflow.[/dim]")
        else:
            # Every field interpolated below is untrusted file content, so it
            # goes through _safe_console_text().
            for n in notes:
                sg = n["subgraph"]
                # A note may carry no id, and a subgraph def no name/id — omit the
                # fragment rather than printing a literal "#None" / "(subgraph None)".
                sg_label = (sg.get("name") or sg.get("id")) if sg else None
                where = f" (subgraph {_safe_console_text(sg_label)})" if sg_label is not None else ""
                id_frag = f"#{_safe_console_text(n['id'])}" if n["id"] is not None else ""
                heading = _safe_console_text(n["title"] or n["type"] or "Note")
                meta = f" [dim]{id_frag}{where}[/dim]" if (id_frag or where) else ""
                rprint(f"[bold]{heading}[/bold]{meta}")
                rprint(_safe_console_text(n["text"]))
                rprint()
    renderer.emit(payload, command="workflow notes")


@app.command(
    "print", help="Render a workflow as one line of Python-like source per node, with a binding -> node id map."
)
@tracking.track_command("workflow")
def print_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    fmt: Annotated[
        str,
        typer.Option(
            "--format",
            help="Output form: `py` (source and bindings) or `json` (the same plus `nodes`, one structured record per node).",
        ),
    ] = "py",
    input_path: Annotated[
        str | None,
        typer.Option("--input", show_default=False, help="Offline object_info.json dump for widget names."),
    ] = None,
    host: Annotated[str | None, typer.Option("--host", show_default=False)] = None,
    port: Annotated[int | None, typer.Option("--port", show_default=False)] = None,
    where: Annotated[
        str | None,
        typer.Option("--where", show_default=False, help="Routing for the catalog fetch: local or cloud."),
    ] = None,
    select: Annotated[
        str | None,
        typer.Option("--select", show_default=False, help="Project the payload (see `comfy workflow slots --select`)."),
    ] = None,
):
    """Read-only. Reuses the catalog for widget names; refuses (with every reason) anything it cannot print faithfully."""
    from comfy_cli.workflow_print import PrintUnsupported, render_py

    renderer = get_renderer()
    if fmt not in ("py", "json"):
        renderer.error(
            code="workflow_print_unsupported",
            message=f"unknown --format {fmt!r}; use `py` or `json`",
            details={"reasons": [f"format {fmt!r}"]},
        )
        raise typer.Exit(code=1)
    p, workflow = _load_workflow_or_fail(renderer, file)
    # Mirrors slots_cmd: a stale-cache fallback is a fact about the rendered
    # widget names, so it has to reach the caller. `print`'s `warnings` is a
    # list of plain strings (slots' is a list of objects), so it is reported
    # as one, appended to whatever the printer itself warned about.
    _stale: dict = {}
    graph = _deployment_edit_graph(where, input_path=input_path, host=host, port=port, command="workflow print")
    if graph is None:
        graph = _get_graph(
            input_path,
            host,
            port,
            on_stale=lambda key, err: _stale.update(source=key, reason=err),
            where=where,
        )
    try:
        res = render_py(workflow, graph)
    except PrintUnsupported as e:
        renderer.error(
            code="workflow_print_unsupported",
            message="workflow contains something `print` cannot render faithfully: " + "; ".join(e.reasons),
            details={"reasons": e.reasons, "path": str(p)},
        )
        raise typer.Exit(code=1) from e
    warnings = list(res.warnings)
    if _stale:
        warnings.append(f"object_info_stale: {_stale['source']}: {_stale['reason']}")
    payload = {
        "workflow": str(p),
        "format": fmt,
        "source": res.source,
        "bindings": res.bindings,
        "node_count": res.node_count,
        "skipped": res.skipped,
        "warnings": warnings,
    }
    if fmt == "json":
        payload["nodes"] = res.nodes
    if select is not None:
        from comfy_cli.selector import emit_selected

        select_payload = _sanitize_selected_strings(payload) if renderer.is_pretty() else payload
        return emit_selected(renderer, select_payload, select, command="workflow print")
    if renderer.is_pretty():
        typer.echo(_strip_terminal_controls(res.source), nl=False)
        if fmt == "json":
            # json.dumps escapes control characters, so no stripping is needed.
            typer.echo(json.dumps(res.nodes, indent=2))
        for w in warnings:
            typer.echo(f"warning: {_strip_terminal_controls(w)}", err=True)
    renderer.emit(payload, command="workflow print")


# ---------------------------------------------------------------------------
# Saved workflows — list, get, save, delete.
# ---------------------------------------------------------------------------
#
# These four subcommands route through ``--where``:
#
#   cloud  → Comfy Cloud's ``/api/workflows`` store (UUID-keyed, versioned).
#   local  → the running ComfyUI's ``/userdata`` file store, under the same
#            ``workflows/`` dir the ComfyUI frontend uses. A workflow's id on
#            the local path is its path *relative to* ``workflows/`` (e.g.
#            ``flux.json`` or ``sub/dir/flux.json``) — that same string is what
#            ``get``/``delete`` take and what ``save`` returns.
#
# The two paths share the ``--json`` envelope shape as far as feasible; the
# per-verb docstrings + PR note the deltas (local has no versioning, no
# server-side description, and reports raw file ``size``/``modified``/``created``
# epoch-ms timestamps instead of cloud's ISO ``created_at``/``updated_at``).


# The userdata subdirectory the ComfyUI frontend stores saved workflows in.
_WORKFLOWS_DIR = "workflows"

# Cap on a single ``/userdata`` response we buffer into memory. We read one byte
# past the cap so we can *detect* truncation and fail loudly, rather than
# silently writing a partial workflow and reporting success.
_USERDATA_MAX_BYTES = 64 * 1024 * 1024

# Same cap for a single cloud API response. Kept separate from
# ``_USERDATA_MAX_BYTES`` so the two surfaces can diverge without surprise.
_HTTP_MAX_BYTES = 64 * 1024 * 1024


# Per-operation guidance for an oversize cloud response. ``save``/``delete``
# have already sent their request by the time the response is read, so the
# server-side write may well have landed — say so rather than implying it did not.
_TOO_LARGE_HINTS = {
    "list": "narrow the result set with `--limit` or `--name`",
    "get": "the saved workflow is unexpectedly large; inspect it directly in the cloud UI",
    "save": "the workflow may still have been saved; confirm with `comfy --json workflow list`",
    "delete": "the workflow may still have been deleted; confirm with `comfy --json workflow list`",
}


class _ResponseUnparseable(Exception):
    """A non-empty 200 body could not be decoded as JSON — surface it as a loud
    error instead of a misleading empty/success result (an empty body is still a
    legitimate ``None`` and is *not* this)."""


# What an oversize ``/userdata`` response means depends on the verb, so the hint
# has to as well. ``list`` fetches the whole ``workflows/`` listing, so oversize
# means *too many* workflows — not one big one. ``save``/``delete`` have already
# sent their request by the time the body is read, so the write may well have
# landed: their hints must not imply a clean failure the user should retry.
_LOCAL_TOO_LARGE_HINTS = {
    "list": "too many saved workflows on the server; prune the ComfyUI `workflows/` userdata directory "
    "(`--limit`/`--name` filter client-side, so they cannot shrink the response)",
    "get": "the saved workflow is unexpectedly large; inspect it directly on the server",
    "save": "the workflow may still have been saved; confirm with `comfy --json --where local workflow list{addr}`",
    "delete": "the workflow may still have been deleted; confirm with `comfy --json --where local workflow list{addr}`",
}


def _local_addr_flags(target=None) -> str:
    """The ``--host``/``--port`` flags that point ``workflow list`` at ``target``.

    Recovery hints tell the user to confirm an ambiguous write with ``list``; once
    ``--host``/``--port`` can retarget save and delete, a hint naming the default
    server would check the wrong machine, so it carries the resolved address.
    """
    if target is None or target.host is None:
        return ""
    # Unbracketed: `--host` takes a bare IPv6 literal (2+ colons, port via
    # `--port`), and `[::1]` would need quotes that cmd.exe passes through
    # literally while an unquoted one is a POSIX shell glob. shlex.quote leaves
    # plain hosts and IPv6 literals bare and only quotes something unusual.
    flags = f" --host {shlex.quote(target.host)}"
    if target.port is not None:
        flags += f" --port {target.port}"
    return flags


# Map the cloud ``--sort`` fields onto local FileInfo keys (client-side sort;
# ComfyUI's /userdata listing has no server-side sort/limit/filter).
_LOCAL_SORT_KEYS = {"create_time": "created", "update_time": "modified", "name": "path"}


def _resolve_where_target(
    where: str | None,
    host: str | None = None,
    port: int | None = None,
    *,
    command: str = "workflow",
    fixed_target: bool = False,
):
    """Resolve the routing Target for a saved-workflow verb (cloud or local).

    ``host``/``port`` pick the local ComfyUI server (``--host h[:p]``/``--port``),
    the same flags ``comfy run`` takes. They are parsed and validated only when
    passed, so a bare ``--where local`` resolves exactly as before. Passing either
    with a cloud target is a usage error rather than a silently ignored flag.

    This is the single point where ``workflow list/get/save/delete`` decide
    local-vs-cloud, so it is also where the routed target gets stamped on the
    renderer: every error envelope emitted downstream then carries ``where``
    instead of ``null``. Explicit ``emit(..., where=...)`` arguments still win
    (they resolve as ``where or self.where``), so the success envelopes are
    unchanged.
    """
    from comfy_cli import where as where_module
    from comfy_cli.target import resolve_target

    renderer = get_renderer()
    decision = where_module.resolve_default_or_exit(
        where,
        global_flag=None if fixed_target else where_module._UNSET,
        command=command,
        supported=("local", "cloud"),
    )
    where_module.refuse_host_port_for_deployment(
        decision, host=host, port=port, command=command, supported=("local", "cloud")
    )
    if decision.is_deployment:
        from comfy_cli.command.cloud_http import deployment_workspace

        return deployment_workspace(decision, renderer, command=command)
    if host is None and port is None:
        target = resolve_target(where=decision.raw)
        renderer.where = target.kind
        return target

    from comfy_cli.host_port import parse_host_port_arg, report_usage_error, validate_host, validate_port
    from comfy_cli.target import local_target

    if decision.target is where_module.WhereTarget.CLOUD:
        renderer.where = "cloud"
        renderer.error(
            command=command,
            code="invalid_argument",
            message="--host/--port pick a local ComfyUI server; they do not apply to the cloud store",
            hint="add `--where local`, or drop `--host`/`--port`",
        )
        raise typer.Exit(code=1)

    # `is not None`, not truthiness: `--host ""` must reach the parser and be
    # rejected, and an explicit `--port` wins over a port embedded in `--host`.
    # The half that was not passed resolves exactly as a bare `--where local`
    # does (COMFY_LOCAL_URL, then the default), never from `config.background`,
    # so `--port` alone cannot land on a different machine than `list` reads.
    # Stamp the route before validating, so a rejected address still reports
    # where it was headed.
    renderer.where = "local"
    with report_usage_error(renderer, command=command):
        if host is not None:
            host, parsed_port = parse_host_port_arg(host)
            if port is None and parsed_port is not None:
                port = parsed_port
            host = validate_host(host)
            # urllib encodes the Host header as Latin-1; hand it the IDNA form.
            if not host.isascii():
                # Re-validate the ASCII form: IDNA maps fullwidth `％` to `%`,
                # so `a％0d.test` would otherwise smuggle a CR into the URL.
                host = validate_host(host.encode("idna").decode("ascii"))
        if port is not None:
            port = validate_port(port)
    target = local_target(host, port)
    renderer.where = target.kind
    return target


# Unicode categories that survive the C0/C1 filter but still let untrusted text
# lie about what it says on a terminal. Matching by category rather than by a
# hand-rolled codepoint list keeps this exhaustive as Unicode grows:
#   Cf  format characters — zero-width space/non-joiner/joiner, LRM/RLM/ALM,
#       bidi embeddings + overrides + isolates (Trojan Source reordering), word
#       joiner, BOM, soft hyphen, the invisible math operators, and the
#       U+E0020–U+E007F tag block
#   Zl  U+2028 line separator, and Zp U+2029 paragraph separator — not newlines,
#       but some terminals honour them as line breaks
_SPOOFING_CATEGORIES = frozenset({"Cf", "Zl", "Zp"})


def _strip_terminal_controls(text: str) -> str:
    """Drop everything untrusted workflow content could use to spoof a terminal.

    Removes C0/C1 control chars (keeping only tab and newline) so the text can't
    emit ANSI/OSC escape sequences, and drops every invisible Unicode codepoint
    in ``_SPOOFING_CATEGORIES``.

    Carriage return is dropped too, not kept: a lone ``\\r`` returns the cursor to
    column 0, letting a note overwrite text this command already printed —
    the same output-spoofing the escape stripping exists to prevent. Dropping it
    is lossless for CRLF content, which keeps its ``\\n``.
    """
    # ASCII is settled by range alone — no Cf/Zl/Zp lives below U+00A0 — so the
    # category lookup only runs for non-ASCII, keeping large payloads cheap.
    return "".join(
        ch
        for ch in text
        if (ch in "\t\n" or 0x20 <= ord(ch) < 0x7F)
        or (ord(ch) >= 0xA0 and unicodedata.category(ch) not in _SPOOFING_CATEGORIES)
    )


def _sanitize_selected_strings(value: Any) -> Any:
    """Recursively strip terminal control chars from string leaves of a ``--select`` payload.

    Only needed for pretty mode: ``emit_selected`` there can write a selected
    bare string (or a JSON-pretty-printed slice) straight to the terminal, so
    an escape sequence buried in a node title or widget value would reach the
    terminal unescaped. JSON mode's encoder already escapes control chars, so
    this is a no-op there and is never called for it.
    """
    if isinstance(value, str):
        return _strip_terminal_controls(value)
    if isinstance(value, dict):
        return {k: _sanitize_selected_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_selected_strings(v) for v in value]
    return value


def _reject_unsafe_workflow_key(renderer, key: str) -> str:
    """Validate a local workflow id/name as a safe relative path under ``workflows/``.

    Subdirectories are allowed (``sub/flux.json``), but traversal
    (``..``), absolute paths, home refs, and backslashes are rejected so a
    hostile id can't escape the userdata dir. Returns the cleaned key.

    Components are checked after stripping trailing dots and spaces, because a
    Windows ComfyUI server strips those from filenames — so ``.. `` or ``...``
    would collapse to ``..`` and escape ``workflows/`` if we only matched the
    literal ``..``.
    """
    cleaned = key.strip()
    parts = cleaned.split("/")
    if (
        not cleaned
        or cleaned.startswith("/")
        or cleaned.startswith("~")
        or "\\" in cleaned
        # Catches "" (leading/trailing/double slash), ".", "..", "...", ".. ", etc.
        or any(p.rstrip(" .") in ("", "..") for p in parts)
    ):
        renderer.error(
            code="invalid_argument",
            message=f"workflow id {key!r} is not a valid path under the local workflows/ dir",
            hint="use a relative name like `flux.json` or `sub/flux.json` (no `..`, no leading `/`)",
        )
        raise typer.Exit(code=1)
    return cleaned


def _userdata_request(
    url: str,
    target,
    *,
    method: str = "GET",
    data: bytes | None = None,
    content_type: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes]:
    """Authed HTTP call to a ComfyUI ``/userdata`` endpoint returning (status, raw_bytes).

    Raises urllib errors verbatim so callers can map them to envelope codes.
    Local ComfyUI needs no auth; ``authed_urlopen`` attaches no header when the
    Target carries no credential.
    """
    from comfy_cli.http import authed_urlopen

    with authed_urlopen(
        url, target, method=method, data=data, content_type=content_type, headers=headers, timeout=timeout
    ) as resp:
        status = resp.status
        # Read one byte past the cap so we can tell a full body from a truncated one.
        raw = resp.read(_USERDATA_MAX_BYTES + 1)
    if len(raw) > _USERDATA_MAX_BYTES:
        raise _ResponseTooLarge()
    return status, raw


def _handle_local_http_error(renderer, e, *, operation: str, workflow_id: str | None = None, target=None) -> typer.Exit:
    """Map local ``/userdata`` failures to envelope codes. Returns an Exit to ``raise from``.

    A *reachable* server that answers with an HTTP error or an unparseable body
    gets a distinct code (``server_error`` / ``client_error`` / ``invalid_response``)
    so the user isn't wrongly told to `comfy launch` — that hint is reserved for a
    genuinely unreachable server (URLError / OSError).
    """
    import urllib.error

    if isinstance(e, _ResponseTooLarge):
        renderer.error(
            code="workflow_too_large",
            message=f"local ComfyUI /userdata response during {operation} exceeded the "
            f"{_USERDATA_MAX_BYTES // (1024 * 1024)} MiB cap",
            hint=_LOCAL_TOO_LARGE_HINTS.get(operation, "the local response was unexpectedly large").format(
                addr=_local_addr_flags(target)
            ),
            details={"operation": operation, "limit_bytes": _USERDATA_MAX_BYTES},
        )
    elif isinstance(e, urllib.error.HTTPError) and e.code == 404:
        renderer.error(
            code="workflow_not_found",
            message=f"no saved workflow with id {workflow_id!r}"
            if workflow_id
            else f"workflow not found ({operation})",
            hint=f"list available workflows via `comfy --json --where local workflow list{_local_addr_flags(target)}`",
            details={"workflow_id": workflow_id, "operation": operation},
        )
    elif isinstance(e, urllib.error.HTTPError) and 500 <= e.code < 600:
        renderer.error(
            code="server_error",
            message=f"HTTP {e.code} during {operation} against local ComfyUI /userdata",
            hint="check the ComfyUI server logs",
            details={"status": e.code, "operation": operation},
        )
    elif isinstance(e, urllib.error.HTTPError):
        renderer.error(
            code="client_error",
            message=f"HTTP {e.code} during {operation} against local ComfyUI /userdata",
            hint="the server rejected the request; check the workflow id and the server version",
            details={"status": e.code, "operation": operation},
        )
    elif isinstance(e, json.JSONDecodeError):
        renderer.error(
            code="invalid_response",
            message=f"local ComfyUI returned an unparseable body during {operation}",
            hint="check that the host:port really is a ComfyUI server",
            details={"operation": operation},
        )
    else:
        # `comfy launch` starts a server on THIS machine: right for loopback,
        # wrong for a `--host` or COMFY_LOCAL_URL on another machine.
        from comfy_cli.local_hints import LAUNCH_HINT, local_unreachable_hint

        base_url = getattr(target, "base_url", None)
        where = f" at {base_url}" if base_url else ""
        renderer.error(
            code="server_not_running",
            message=f"could not reach local ComfyUI{where} during {operation}: {e}",
            hint=local_unreachable_hint(e, base_url) if base_url else LAUNCH_HINT,
        )
    return typer.Exit(code=1)


def _userdata_file_url(target, key: str, query: dict | None = None) -> str:
    """Build the ``/userdata/<encoded workflows/key>`` URL. The whole relative
    path is percent-encoded into a single segment (``/`` → ``%2F``), exactly as
    the ComfyUI frontend does, so subdir keys survive aiohttp's ``{file}`` route."""
    import urllib.parse

    encoded = urllib.parse.quote(f"{_WORKFLOWS_DIR}/{key}", safe="")
    url = target.url("userdata", encoded)
    if query:
        url += "?" + urllib.parse.urlencode(query)
    return url


def _http_request(
    url: str,
    target,
    *,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict | list | None]:
    """Authed HTTP call returning (status, parsed_json_or_none). Raises
    urllib errors verbatim so callers can surface the right error code, and
    ``_ResponseTooLarge`` when the body exceeds ``_HTTP_MAX_BYTES`` — an
    oversize body must not masquerade as an unparseable one."""
    from comfy_cli.http import authed_urlopen

    data = json.dumps(body).encode("utf-8") if body is not None else None
    ct = "application/json" if data is not None else None
    with authed_urlopen(
        url, target, method=method, data=data, content_type=ct, headers=headers, timeout=timeout
    ) as resp:
        status = resp.status
        # Read one byte past the cap so we can tell a full body from a truncated one.
        raw = resp.read(_HTTP_MAX_BYTES + 1)
    if len(raw) > _HTTP_MAX_BYTES:
        raise _ResponseTooLarge()
    if not raw:
        return status, None
    try:
        return status, json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as e:
        # A non-empty body that won't decode as JSON is a *malformed* response, not
        # "no data": returning ``None`` here would let callers report an empty list
        # or a null id as success. Raise instead so it surfaces as a loud, mapped
        # error. Decode as UTF-8 *explicitly* first: handed raw bytes, ``json.loads``
        # auto-detects UTF-16/32 (RFC 4627) and would silently accept a non-UTF-8 body
        # the contract treats as malformed. Non-UTF-8 bytes -> ``UnicodeDecodeError``;
        # valid-UTF-8 non-JSON text -> ``JSONDecodeError``; both subclass ``ValueError``.
        # Catch the ``ValueError`` base to also map the parser's *other* rejections that
        # aren't ``JSONDecodeError`` — e.g. a JSON integer past CPython's 4300-digit
        # int/str limit raises a bare ``ValueError`` — plus ``RecursionError`` from
        # pathologically nested input (the 64 MiB cap permits deep nesting). Otherwise
        # those escape the mapping and crash the CLI with a raw traceback.
        raise _ResponseUnparseable() from e


def _handle_cloud_http_error(
    renderer, e, *, operation: str, is_cloud: bool, workflow_id: str | None = None
) -> typer.Exit:
    """Map HTTP failures to envelope codes. Returns an Exit to ``raise from``.

    Thin wrapper over the shared cloud-error mapper that supplies the
    ``workflow``-specific 404 envelope and the oversize/unparseable-response
    checks; everything else is shared with ``jobs``.
    """
    if isinstance(e, _ResponseUnparseable):
        renderer.error(
            code="workflow_unparseable",
            message=f"cloud returned a non-empty but unparseable (non-JSON) response during {operation}",
            hint="the server sent a malformed body; retry, and report it if it persists",
            details={"operation": operation, "workflow_id": workflow_id},
        )
        return typer.Exit(code=1)
    if isinstance(e, _ResponseTooLarge):
        renderer.error(
            code="workflow_too_large",
            message=f"cloud API response during {operation} exceeded the {_HTTP_MAX_BYTES // (1024 * 1024)} MiB cap",
            hint=_TOO_LARGE_HINTS.get(operation, "the cloud response was unexpectedly large"),
            details={"operation": operation, "workflow_id": workflow_id, "limit_bytes": _HTTP_MAX_BYTES},
        )
        return typer.Exit(code=1)

    from comfy_cli.command._cloud_errors import handle_cloud_http_error

    not_found_message = (
        f"no saved workflow with id {workflow_id!r}" if workflow_id else f"workflow not found ({operation})"
    )
    return handle_cloud_http_error(
        renderer,
        e,
        operation=operation,
        not_found_code="workflow_not_found",
        not_found_message=not_found_message,
        not_found_hint="list available workflows via `comfy --json workflow list`",
        id_label="workflow_id",
        resource_id=workflow_id,
        is_cloud=is_cloud,
    )


# ---------------------------------------------------------------------------
# Local ``/userdata`` implementations of the four saved-workflow verbs.
# ---------------------------------------------------------------------------


def _page_fields(
    *, offset: int, emitted: int, total: int | None, has_more: bool | None, offset_honored: bool = True
) -> dict[str, Any]:
    """The paging half of a ``workflow list`` envelope.

    ``count`` is the rows on THIS page, which a reader asked "how many workflows
    do I have?" will otherwise report as the answer — a user with 30 saved
    workflows was told "You have 20" (the default page). ``total`` is every
    match, ``has_more`` says the page stopped short of it, and ``next_offset``
    is what ``--offset`` takes for the next page. A field the source did not
    supply is omitted rather than emitted as ``null``. ``next_offset`` is
    withheld when it would not advance (an empty page) or when the source did
    not page by the offset asked for, so a reader paging on it cannot loop.
    """
    fields: dict[str, Any] = {}
    if total is not None:
        fields["total"] = total
    if has_more is not None:
        fields["has_more"] = has_more
        if has_more and emitted and offset_honored:
            fields["next_offset"] = offset + emitted
    return fields


def _local_list(renderer, target, *, name: str | None, limit: int, sort: str, order: str, offset: int = 0) -> None:
    import urllib.error
    import urllib.parse

    params = {"dir": _WORKFLOWS_DIR, "recurse": "true", "split": "false", "full_info": "true"}
    url = target.url("userdata") + "?" + urllib.parse.urlencode(params)
    try:
        _, raw = _userdata_request(url, target)
        rows = json.loads(raw) if raw else []
    except urllib.error.HTTPError as e:
        if e.code == 404:
            rows = []  # the workflows/ dir doesn't exist yet → no saved workflows
        else:
            raise _handle_local_http_error(renderer, e, operation="list", target=target) from e
    except (urllib.error.URLError, OSError, json.JSONDecodeError, _ResponseTooLarge) as e:
        raise _handle_local_http_error(renderer, e, operation="list", target=target) from e

    rows = [r for r in rows if isinstance(r, dict) and isinstance(r.get("path"), str)]
    if name:
        needle = name.lower()
        rows = [r for r in rows if needle in r["path"].lower()]

    sort_key = _LOCAL_SORT_KEYS.get(sort, "created")
    reverse = order != "asc"
    # `path` breaks ties so `--offset` pages slice the same order every call.
    if sort_key == "path":
        rows.sort(key=lambda r: (r["path"].lower(), r["path"]), reverse=reverse)
    else:
        rows.sort(key=lambda r: (r.get(sort_key) or 0, r["path"]), reverse=reverse)
    total = len(rows)
    rows = rows[offset : offset + min(max(limit, 1), 100)]

    workflows = [
        {
            "id": r["path"],
            "name": r["path"],
            "size": r.get("size"),
            "modified": r.get("modified"),
            "created": r.get("created"),
        }
        for r in rows
    ]
    payload = {
        "count": len(workflows),
        "workflows": workflows,
        **_page_fields(offset=offset, emitted=len(workflows), total=total, has_more=offset + len(workflows) < total),
    }
    if renderer.is_pretty():
        from rich.table import Table

        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("id")
        tbl.add_column("size", justify="right", style="dim")
        for r in workflows[:50]:
            # Both cells are fields of the `/userdata` listing the server
            # returned, and `Table.add_row` parses markup in a `str` cell.
            tbl.add_row(
                sanitize_markup(r["id"]),
                sanitize_markup(r["size"]) if r["size"] is not None else "",
            )
        renderer.console().print(tbl)
        rprint(f"[dim]{len(workflows)} of {total} workflow(s) (local)[/dim]")
    renderer.emit(payload, command="workflow list", where="local")


def _local_get(renderer, target, workflow_id: str, out: str | None) -> None:
    import urllib.error

    key = _reject_unsafe_workflow_key(renderer, workflow_id)
    url = _userdata_file_url(target, key)
    try:
        _, raw = _userdata_request(url, target)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, _ResponseTooLarge) as e:
        raise _handle_local_http_error(renderer, e, operation="get", workflow_id=workflow_id, target=target) from e

    try:
        # ``json.loads`` decodes bytes itself and raises ``UnicodeDecodeError`` (not a
        # ``JSONDecodeError``) on non-UTF-8 input, so catch both.
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        data = None
    if _is_frontend_format(data):
        node_count = len(data["nodes"])
    elif isinstance(data, dict):
        node_count = len(data)
    else:
        node_count = None

    # A valid-UTF-8-but-not-JSON body (e.g. an HTML proxy/error page returned 200) or
    # non-UTF-8 bytes still get written verbatim; warn so a corrupt fetch isn't silent.
    warnings: list[dict[str, str]] = []
    if data is None:
        warnings.append(
            {
                "code": "workflow_content_not_json",
                "message": "fetched content is not parseable JSON; wrote the raw bytes unchanged",
            }
        )

    if out:
        out_path = Path(out).expanduser()
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw)
        except OSError as e:
            renderer.error(
                code="workflow_write_error",
                message=f"could not write workflow to {out_path}: {e}",
                hint="check the --out path is writable and the disk has space",
            )
            raise typer.Exit(code=1) from e
        target_repr = str(out_path)
    else:
        if renderer.is_pretty():
            import sys

            # Strip control chars so untrusted content can't emit ANSI/OSC escapes
            # that spoof or manipulate the terminal.
            sys.stdout.write(_strip_terminal_controls(raw.decode("utf-8", "replace")))
            sys.stdout.write("\n")
        target_repr = "stdout"

    payload: dict[str, Any] = {
        "workflow_id": key,
        "out": target_repr,
        "bytes": len(raw),
        "node_count": node_count,
    }
    if warnings:
        payload["warnings"] = warnings
    if renderer.is_pretty() and out:
        rprint(f"[green]✓[/green] wrote {len(raw):,} bytes to {target_repr}")
    renderer.emit(payload, command="workflow get", where="local")


def _local_save(renderer, target, workflow_file: str, name: str, description: str | None) -> None:
    import urllib.error

    path = Path(workflow_file).expanduser()
    if not path.is_file():
        renderer.error(
            code="workflow_not_found",
            message=f"local workflow file not found: {path}",
            hint="check the path",
        )
        raise typer.Exit(code=1)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        renderer.error(
            code="workflow_read_error",
            message=f"could not read {path}: {e}",
            hint="check file permissions and encoding",
        )
        raise typer.Exit(code=1) from e
    try:
        workflow_json = json.loads(text)
    except json.JSONDecodeError as e:
        renderer.error(
            code="workflow_invalid_json",
            message=f"{path} is not valid JSON: {e}",
            hint="re-export the workflow from ComfyUI",
        )
        raise typer.Exit(code=1) from e
    if not isinstance(workflow_json, dict):
        renderer.error(
            code="workflow_not_api_format",
            message="workflow_json must be a JSON object",
            hint="use ComfyUI's `File > Save` to export",
        )
        raise typer.Exit(code=1)

    key = name if name.lower().endswith(".json") else f"{name}.json"
    key = _reject_unsafe_workflow_key(renderer, key)
    url = _userdata_file_url(target, key, query={"overwrite": "true", "full_info": "true"})
    try:
        _, raw = _userdata_request(
            url, target, method="POST", data=text.encode("utf-8"), content_type="application/json"
        )
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, _ResponseTooLarge) as e:
        raise _handle_local_http_error(renderer, e, operation="save", workflow_id=key, target=target) from e

    info = None
    try:
        info = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass
    # Older servers return the relative path as a JSON string instead of FileInfo.
    # Never attribute another file's metadata to the requested workflow.
    stored = info.get("path") if isinstance(info, dict) else info
    if isinstance(stored, str):
        stored = stored.replace("\\", "/")
    confirmed = stored in (key, f"{_WORKFLOWS_DIR}/{key}")
    details = info if confirmed and isinstance(info, dict) else {}
    payload: dict[str, Any] = {
        "workflow_id": key,
        "name": key,
        "confirmed": confirmed,
        "source": str(path),
        "size": details.get("size"),
        "modified": details.get("modified"),
    }
    warnings: list[dict[str, str]] = []
    if not confirmed:
        warnings.append(
            {
                "code": "workflow_save_unconfirmed",
                "message": (
                    f"ComfyUI at {target.base_url} accepted the request but did not confirm the saved path;"
                    f" check with `comfy --json workflow get --where local{_local_addr_flags(target)} --`"
                    f" and supply this workflow ID as one argument after -- (JSON string): {json.dumps(key)}"
                ),
            }
        )
    if description:
        # Local file-backed userdata has no metadata store for a description.
        warnings.append(
            {"code": "description_ignored", "message": "--description is ignored on the local path (no metadata store)"}
        )
    if warnings:
        payload["warnings"] = warnings
    if renderer.is_pretty():
        status = "[green]✓[/green] saved" if confirmed else "[yellow]?[/yellow] save unconfirmed"
        rprint(f"{status} [dim]{sanitize_markup(key)}[/dim] on {sanitize_markup(target.base_url)}")
        if not confirmed:
            rprint(f"[yellow]warning:[/yellow] {sanitize_markup(warnings[0]['message'])}")
    renderer.emit(payload, command="workflow save", where="local", changed=True if confirmed else None)


def _local_delete(renderer, target, workflow_id: str) -> None:
    import urllib.error

    key = _reject_unsafe_workflow_key(renderer, workflow_id)
    url = _userdata_file_url(target, key)
    try:
        _userdata_request(url, target, method="DELETE")
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, _ResponseTooLarge) as e:
        raise _handle_local_http_error(renderer, e, operation="delete", workflow_id=workflow_id, target=target) from e

    payload = {"workflow_id": key, "deleted": True}
    if renderer.is_pretty():
        rprint(f"[green]✓[/green] deleted [dim]{key}[/dim]")
    renderer.emit(payload, command="workflow delete", where="local", changed=True)


# ---------------------------------------------------------------------------
# Cloud save into a new Workflows-sidebar folder, behind a server flag.
#
# ``POST /api/workflows`` makes a workflow record with no file behind it, and
# the Cloud Workflows sidebar lists ``/userdata`` files, so a record-only save
# never shows there. When Cloud's ``/api/features`` says
# ``cli_cloud_save_enabled`` is true, ``save`` writes the workflow as a
# userdata file in a folder of its own instead (Cloud mirrors that file into
# a workflow record by itself) and prints a link that opens the folder. Any
# other answer, or no answer, keeps the record-only save exactly as before.
# Workflow-id links: docs/adr/SIDEBAR-0013-link-a-cloud-save-to-the-workflow-it-made.md.
# The file is written with ``overwrite=false``, so nothing that exists is
# ever replaced: a name already taken moves on to ``<name> (2)``, ``(3)``, ...
# The one exception is explicit, never automatic: ``--replace <filename>``
# writes over the sidebar file an earlier save returned as ``data.filename``,
# and only when a read shows that file exists. ``--expected-sha256`` (the
# ``data.sha256`` that save returned) refuses the write when the file's bytes
# changed since, so an edit made in the browser is not overwritten. Cloud's
# file POST takes no condition, so an edit that lands between that read and
# the write is still lost; the window is one round trip.
# Only a frontend-format workflow goes into a folder, since the sidebar opens
# files as editor graphs. The CLI never deletes a sidebar file: Cloud's file
# DELETE takes no condition, so it could remove an edit made in the browser
# since the CLI last read the file. With the flag on, ``delete`` removes only
# the record, as before, and warns when a sidebar file shown to be that
# record's stays. The Cloud behavior this rests on, and these rules, are
# recorded in
# docs/adr/SIDEBAR-0009-save-into-a-new-sidebar-folder-and-delete-only-the-record.md.
# ---------------------------------------------------------------------------

_CLI_CLOUD_SAVE_FLAG = "cli_cloud_save_enabled"
_WORKFLOW_LINKS_FLAG = "private_saved_file_links_enabled"

# How long the flag read may take before ``save`` keeps the record-only path.
_FEATURES_TIMEOUT_S = 10.0

# Folder names tried per save: ``<name>``, then ``<name> (2)`` up to this.
_MAX_FOLDER_TRIES = 20

# Longest folder name ``save`` makes, before any `` (n)`` suffix.
_MAX_FOLDER_NAME = 100

# The ``deployment`` link value the Cloud editor reads as Comfy Cloud itself.
_STANDARD_DEPLOYMENT = "standard"

# Workspace and deployment ids that go into the link as they are.
_LINK_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")

# A sha256 hex digest, as ``--expected-sha256`` takes it.
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")

# Pages of ``GET /api/workflows?name=`` read when looking for a record by its
# exact name. The search is a substring match, so a common name can return
# more rows than one page holds.
_MAX_RECORD_PAGES = 10
_RECORD_PAGE_SIZE = 100


def _request_errors() -> tuple[type[BaseException], ...]:
    """Every way one Cloud request can fail before it yields a parsed body.

    ``http.client.HTTPException`` is in the list because urllib does not wrap
    it: a body cut off mid-chunk raises ``IncompleteRead`` straight out of
    ``response.read``.
    """
    import http.client
    import urllib.error

    return (
        urllib.error.HTTPError,
        urllib.error.URLError,
        http.client.HTTPException,
        OSError,
        ValueError,
        _ResponseUnparseable,
        _ResponseTooLarge,
    )


def _cloud_save_features(target) -> dict[str, Any]:
    """Cloud's ``/api/features`` reply, or ``{}`` when it cannot be read.

    A flag counts as on only when its value is a JSON ``true``; a missing
    key, any other value, or a request that fails in any way reads as off, so
    ``save`` keeps its record-only path and ``delete`` its record-only delete.
    ``save`` reads both of its flags from this one reply.
    """
    try:
        _, body = _http_request(target.url("features"), target, timeout=_FEATURES_TIMEOUT_S)
    except _request_errors():
        return {}
    return body if isinstance(body, dict) else {}


def _cli_cloud_save_enabled(target) -> bool:
    """True only when Cloud's ``/api/features`` answers ``cli_cloud_save_enabled: true``."""
    return _cloud_save_features(target).get(_CLI_CLOUD_SAVE_FLAG) is True


def _cloud_folder_name(name: str) -> str:
    """A one-level folder name for ``--name`` that Cloud and its link both accept.

    The editor opens a folder from a link only when its name is one path
    segment with no ``..`` or ``,``; Cloud refuses paths that start with a dot
    and hides any segment that does. So slashes and commas become ``-``, runs
    of dots become one, and edge dots and spaces go: ``team/flux.json`` →
    ``team-flux``.
    """
    stem = _cloud_segment(name, strip_json=True)[:_MAX_FOLDER_NAME].strip(" .")
    return stem or "workflow"


def _cloud_segment(name: str, *, strip_json: bool) -> str:
    """``name`` made one safe path segment, unclipped; empty when nothing is left.

    The rules ``_cloud_folder_name`` documents, without its length cap or its
    ``workflow`` fallback, so a caller can clip or refuse on its own terms.
    """
    stem = name.strip()
    if strip_json and stem.lower().endswith(".json"):
        stem = stem[: -len(".json")]
    stem = _strip_terminal_controls(stem)
    stem = re.sub(r"\s+", " ", stem)
    stem = re.sub(r"[\\/,]", "-", stem)
    stem = re.sub(r"\.{2,}", ".", stem)
    return stem.strip(" .")


def _cloud_shared_folder_name(folder: str) -> str | None:
    """The ``--folder`` value made one safe segment, or None when it cannot be used as given.

    Unlike ``_cloud_folder_name`` this never invents or clips a name: a value
    that sanitizes to nothing (``$'\\t'``, ``..``, ``/``) or runs past
    ``_MAX_FOLDER_NAME`` is refused, so two long names cannot silently share a
    folder and nothing lands in a ``workflow`` folder the caller never named.
    A ``.json`` suffix is kept: it is part of the folder's name.
    """
    segment = _cloud_segment(folder, strip_json=False)
    # Separators become ``-``, so ``" / "`` would otherwise name a folder ``-``.
    if not segment.strip("- ") or len(segment) > _MAX_FOLDER_NAME:
        return None
    return segment


def _cloud_shared_file_stem(name: str) -> str:
    """The file name (no ``.json``) for ``name`` in a shared folder.

    Clipped like ``_cloud_folder_name``, but from the middle: a recovery copy is
    named ``<tab> (before agent edit <timestamp>)``, and clipping the end would
    drop the timestamp that tells one copy from the next.
    """
    stem = _cloud_segment(name, strip_json=True)
    if len(stem) > _MAX_FOLDER_NAME:
        keep = (_MAX_FOLDER_NAME - 1) // 2
        stem = stem[:keep].rstrip(" .") + "\u2026" + stem[-keep:].lstrip(" .")
    return stem or "workflow"


def _cloud_folder_is_empty(target, folder: str) -> bool:
    """True when Cloud lists no file anywhere under ``workflows/<folder>/``. Raises request errors.

    ``recurse`` matters: without it Cloud leaves out files in subfolders and
    answers 404 for a folder that holds only ``nested/old.json``.
    """
    import urllib.error
    import urllib.parse

    query = urllib.parse.urlencode({"dir": f"{_WORKFLOWS_DIR}/{folder}", "recurse": "true"})
    try:
        _, body = _http_request(target.url("userdata") + "?" + query, target)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            from comfy_cli.command._cloud_errors import peek_project_refusal

            refused, readable = peek_project_refusal(e, {}, is_cloud=target.is_cloud)
            if refused is None:
                return True
            raise readable from e
        raise
    return not body


def _cloud_records_named(target, name: str) -> list[dict] | None:
    """Live workflow records of this user whose name is exactly ``name``. Raises request errors.

    Cloud mirrors ``workflows/<name>.json`` into the record named ``<name>``,
    and a file write adds a version to a record of that name that already
    exists, so this is what a new file would land on. None means the search
    ran past ``_MAX_RECORD_PAGES`` pages without an answer, or Cloud said
    more rows follow and sent none.

    The search reads the next page when ``pagination.has_more`` is true or
    the page was full, and stops only on a short or empty page that Cloud
    does not say is followed by more. A short page with ``has_more`` true
    keeps going: Cloud honors ``limit`` up to 100 today, but could send fewer.
    A full page with ``has_more`` false keeps going too: Cloud counts the
    rows before it reads the page, so a record added in between can sit on
    the next page while ``has_more`` says none follow.
    The next offset moves by the rows Cloud sent, not by the limit asked for.
    """
    import urllib.parse

    matches: list[dict] = []
    offset = 0
    for _ in range(_MAX_RECORD_PAGES):
        query = urllib.parse.urlencode(
            {
                "name": name,
                "limit": _RECORD_PAGE_SIZE,
                "offset": offset,
                "sort": "name",
                "order": "asc",
            }
        )
        _, body = _http_request(target.url("workflows") + "?" + query, target)
        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list):
            raise _ResponseUnparseable()
        matches.extend(r for r in rows if isinstance(r, dict) and r.get("name") == name)
        pagination = body.get("pagination")
        has_more = pagination.get("has_more") if isinstance(pagination, dict) else None
        if has_more is not True and len(rows) < _RECORD_PAGE_SIZE:
            return matches
        if not rows:
            return None
        offset += len(rows)
    return None


# The first half of the ``workflow_record_unknown`` message, by the reason
# ``_cloud_saved_record`` gives.
_RECORD_UNKNOWN_CLAUSES = {
    "record_not_found": "Cloud did not show the workflow record it made from it",
    "record_ambiguous": "Cloud shows more than one workflow record of its name",
    "record_lookup_failed": "the search for the workflow record Cloud made from it failed",
}


def _cloud_saved_record(target, name: str) -> tuple[dict | None, str | None]:
    """The record Cloud mirrored a new file into, or None and why it cannot be told.

    The reason is ``record_not_found`` (no live record has the name: Cloud's
    copy into its workflow records is best-effort), ``record_ambiguous``
    (more than one has it) or ``record_lookup_failed`` (the search failed,
    ran past its page cap, or sent a row with no usable id).
    """
    try:
        rows = _cloud_records_named(target, name)
    except _request_errors():
        return None, "record_lookup_failed"
    if rows is None:
        return None, "record_lookup_failed"
    if not rows:
        return None, "record_not_found"
    if len(rows) > 1:
        return None, "record_ambiguous"
    if not isinstance(rows[0].get("id"), str) or not rows[0]["id"]:
        return None, "record_lookup_failed"
    return rows[0], None


def _cloud_link_resolves(target, workflow_id: str, filename: str) -> bool:
    """Whether Cloud resolves the record ``workflow_id`` to the sidebar file ``filename``.

    Cloud answers a file write 200 even when its copy into the record of the
    file's name fails. A ``workflowId`` link opens only what
    ``GET /api/workflows/{id}/sidebar-file`` answers 200 for, and that check
    compares the file's bytes, so asking it is the one test that matches what
    the link will do: a parsed-JSON comparison passes a record that differs
    from the file only in whitespace, key order or escapes, which the resolver
    refuses with 409 ``WORKFLOW_OUT_OF_SYNC``. Any other answer, a path other
    than ``filename``, or a failed read answers False.
    """
    import urllib.parse

    try:
        _, body = _http_request(
            target.url("workflows", urllib.parse.quote(workflow_id, safe=""), "sidebar-file"), target
        )
    except (*_request_errors(), RecursionError):
        return False
    return isinstance(body, dict) and body.get("path") == filename


def _cloud_link_id(value: Any) -> str | None:
    return value if isinstance(value, str) and _LINK_ID_PATTERN.fullmatch(value) else None


def _cloud_workspace_id(target) -> str | None:
    """The id of the workspace the save landed in, or None when Cloud does not say."""
    try:
        _, body = _http_request(target.url("workspaces", "current"), target)
    except _request_errors():
        return None
    return _cloud_link_id(body.get("id")) if isinstance(body, dict) else None


#: ``utm_campaign`` on the Cloud editor link ``workflow save`` prints, and the
#: ``handoff`` recorded on its ``command_finished`` when that link is offered.
SAVE_LINK_CAMPAIGN = "workflow_save"


def _cloud_save_link(
    target, *, workspace_id: str | None, folder: str, deployment: str, workflow_id: str | None = None
) -> str | None:
    """The Cloud editor link for a sidebar save, or None for an unusable base URL.

    With ``workflow_id`` the link opens that one workflow record
    (``workflowId=<id>``); without it, every workflow in ``folder``.
    ``deployment`` is a deployment id, or ``standard`` for Comfy Cloud itself.
    It goes in only with the workspace, since the editor reads it only then.
    """
    import urllib.parse

    origin = urllib.parse.urlsplit(target.base_url)
    if origin.username is not None or origin.password is not None or not origin.hostname:
        return None
    query: dict[str, str] = {}
    if workspace_id:
        query["workspace"] = workspace_id
    if workflow_id:
        query["workflowId"] = workflow_id
    else:
        query[_WORKFLOWS_DIR] = folder
    if workspace_id:
        query["deployment"] = deployment
    if is_run_on_cloud():
        query["utm_source"] = "comfy_local"
        query["utm_medium"] = RUN_ON_CLOUD_SOURCE
    else:
        # Attribute the editor link like the other CLI handoffs, so a landing
        # from a CLI or agent save is not read as direct traffic.
        query["utm_source"] = "comfy_cli"
        query["utm_medium"] = "cli"
        query["utm_campaign"] = SAVE_LINK_CAMPAIGN
    encoded = urllib.parse.urlencode(query, quote_via=urllib.parse.quote)
    return urllib.parse.urlunsplit((origin.scheme, origin.netloc, "/", encoded, ""))


def _cloud_folder_save(
    renderer,
    target,
    *,
    path: Path,
    text: str,
    name: str,
    description: str | None,
    deployment: str | None,
    workflow_links: bool,
    headers: dict[str, str] | None,
    shared_folder: str | None = None,
) -> None:
    """Write the workflow as ``workflows/<new folder>/<name>.json`` and print its link.

    A folder is free only when it holds no file at any depth and no live
    record already has the name the file would mirror into
    (``<folder>/<name>``): Cloud adds a version to a record of that name, so
    writing there would change a workflow that already exists.
    ``workflow_links``: docs/adr/SIDEBAR-0013-link-a-cloud-save-to-the-workflow-it-made.md.

    With ``shared_folder`` (``--folder``) the file goes into that one folder,
    which may already exist and hold other files; a name already taken there
    moves on to ``<name> (2).json`` and so on instead of a new folder.
    """
    if shared_folder is not None:
        return _cloud_shared_folder_save(
            renderer,
            target,
            path=path,
            text=text,
            name=name,
            folder=shared_folder,
            description=description,
            deployment=deployment,
            workflow_links=workflow_links,
            headers=headers,
        )

    import urllib.error

    base = _cloud_folder_name(name)
    file_name = f"{base}.json"
    data = text.encode("utf-8")
    saved = None
    for attempt in range(1, _MAX_FOLDER_TRIES + 1):
        folder = base if attempt == 1 else f"{base} ({attempt})"
        key = f"{folder}/{file_name}"
        try:
            if not _cloud_folder_is_empty(target, folder):
                continue
            if _cloud_records_named(target, key[: -len(".json")]) != []:
                continue
            _, raw = _userdata_request(
                _userdata_file_url(target, key, query={"overwrite": "false"}),
                target,
                method="POST",
                data=data,
                content_type="application/json",
                headers=headers,
            )
        except urllib.error.HTTPError as e:
            if e.code == 409:
                continue
            raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e
        except _request_errors() as e:
            raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e
        saved = (folder, key, raw)
        break
    if saved is None:
        renderer.error(
            code="workflow_folder_unavailable",
            message=f"the Cloud Workflows sidebar already has files or workflows in {base!r} and every "
            f"{base!r} (n) folder up to ({_MAX_FOLDER_TRIES}); nothing was saved",
            hint="pass a different `--name`",
            details={"folder": base, "tries": _MAX_FOLDER_TRIES},
        )
        raise typer.Exit(code=1)

    folder, key, raw = saved
    _emit_cloud_sidebar_save(
        renderer,
        target,
        path=path,
        folder=folder,
        key=key,
        raw=raw,
        data=data,
        replaced=False,
        description=description,
        deployment=deployment,
        workflow_links=workflow_links,
    )


def _cloud_shared_folder_save(
    renderer,
    target,
    *,
    path: Path,
    text: str,
    name: str,
    folder: str,
    description: str | None,
    deployment: str | None,
    workflow_links: bool,
    headers: dict[str, str] | None,
) -> None:
    """Write the workflow as ``workflows/<folder>/<name>.json`` into one shared folder.

    The folder may already exist and hold other files; that is what
    ``--folder`` is for (one folder of agent backups, not one folder per
    backup). Nothing is ever replaced: the write is
    ``overwrite=false`` and a name is used only when no live record is named
    ``<folder>/<name>``, so a taken name moves on to ``<name> (2)``, up to
    ``_MAX_FOLDER_TRIES``.
    """
    import urllib.error

    base = _cloud_shared_file_stem(name)
    data = text.encode("utf-8")
    saved = None
    inconclusive = 0
    for attempt in range(1, _MAX_FOLDER_TRIES + 1):
        stem = base if attempt == 1 else f"{base} ({attempt})"
        key = f"{folder}/{stem}.json"
        try:
            records = _cloud_records_named(target, f"{folder}/{stem}")
            if records is None:
                # Cloud's search gave no answer; skipping is the safe choice.
                inconclusive += 1
                continue
            if records:
                continue
            _, raw = _userdata_request(
                _userdata_file_url(target, key, query={"overwrite": "false"}),
                target,
                method="POST",
                data=data,
                content_type="application/json",
                headers=headers,
            )
        except urllib.error.HTTPError as e:
            if e.code == 409:
                continue
            raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e
        except _request_errors() as e:
            raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e
        saved = (key, raw)
        break
    if saved is None:
        details = {"folder": folder, "name": base, "tries": _MAX_FOLDER_TRIES}
        if inconclusive:
            details["inconclusive_lookups"] = inconclusive
            renderer.error(
                code="workflow_name_unavailable",
                message=f"Cloud's workflow search gave no answer for {inconclusive} of the {_MAX_FOLDER_TRIES} "
                f"names tried for {base!r} in the Cloud Workflows-sidebar folder {folder!r}, and the rest were "
                "taken; nothing was saved",
                hint="retry later: a different `--name` meets the same search",
                details=details,
            )
            raise typer.Exit(code=1)
        renderer.error(
            code="workflow_name_unavailable",
            message=f"the Cloud Workflows-sidebar folder {folder!r} already has files or workflows named {base!r} "
            f"and every {base!r} (n) up to ({_MAX_FOLDER_TRIES}); nothing was saved",
            hint="pass a different `--name`",
            details=details,
        )
        raise typer.Exit(code=1)

    key, raw = saved
    _emit_cloud_sidebar_save(
        renderer,
        target,
        path=path,
        folder=folder,
        key=key,
        raw=raw,
        data=data,
        replaced=False,
        description=description,
        deployment=deployment,
        workflow_links=workflow_links,
    )


def _cloud_replace_key(renderer, filename: str) -> str:
    """The key under ``workflows/`` that ``--replace`` names: ``<folder>/<name>.json``.

    Takes the ``data.filename`` an earlier sidebar save returned, with or
    without its leading ``workflows/``. Refused as
    ``_reject_unsafe_workflow_key`` refuses a local id (traversal, absolute or
    home paths, backslashes, empty or dot-only segments), and also unless it
    is one folder deep and ends in ``.json``: the shape a sidebar save writes.
    """
    stripped = filename.strip()
    # Only `workflows/<folder>/<name>.json` carries the optional prefix; a
    # two-part value is already the key, even when its folder is `workflows`.
    prefixed = stripped.count("/") == 2 and stripped.startswith(f"{_WORKFLOWS_DIR}/")
    key = stripped[len(_WORKFLOWS_DIR) + 1 :] if prefixed else stripped
    parts = key.split("/")
    if (
        not key
        or key.startswith("/")
        or key.startswith("~")
        or "\\" in key
        # Catches "" (leading/trailing/double slash), ".", "..", "...", ".. ", etc.
        or any(p.rstrip(" .") in ("", "..") for p in parts)
        or len(parts) != 2
        or not key.endswith(".json")
        or parts[1] == ".json"
    ):
        renderer.error(
            code="invalid_argument",
            message=f"--replace {filename!r} is not a Cloud Workflows-sidebar file a save returned",
            hint="pass the `data.filename` an earlier `comfy workflow save --where cloud` returned: "
            "`workflows/<folder>/<name>.json` (no `..`, no leading `/`)",
            details={"filename": filename},
        )
        raise typer.Exit(code=1)
    return key


def _cloud_replace_save(
    renderer,
    target,
    *,
    path: Path,
    text: str,
    key: str,
    expected_sha256: str | None,
    name_ignored: bool,
    description: str | None,
    deployment: str | None,
    workflow_links: bool,
    headers: dict[str, str] | None = None,
) -> None:
    """Write the workflow over the sidebar file ``workflows/<key>`` that ``--replace`` names.

    Only a file that exists is written: a 404 on the read stops the save
    before the ``overwrite=true`` write could make a new file. With
    ``expected_sha256`` the file's current bytes must hash to it, so an edit
    made in the browser since the caller's save is not overwritten. Cloud's
    file POST takes no condition, so an edit that lands between the read and
    the write is still lost. Cloud adds a version to the record of the file's
    name, so its ``workflow_id`` normally stays the same.
    """
    import hashlib
    import urllib.error

    filename = f"{_WORKFLOWS_DIR}/{key}"
    try:
        _, current = _userdata_request(_userdata_file_url(target, key), target)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            from comfy_cli.command._cloud_errors import peek_project_refusal

            refused, e = peek_project_refusal(e, {"status": 404, "operation": "save"}, is_cloud=target.is_cloud)
            if refused is not None:
                renderer.error(**refused)
                raise typer.Exit(code=1) from e
        if e.code == 404:
            renderer.error(
                code="workflow_replace_missing",
                message=f"the Cloud Workflows sidebar has no file {filename!r} to replace; nothing was saved",
                hint="save without `--replace` to make a new sidebar folder; nothing was written",
                details={"filename": filename},
            )
            raise typer.Exit(code=1) from e
        raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e
    except _request_errors() as e:
        raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e

    current_sha256 = hashlib.sha256(current).hexdigest()
    if expected_sha256 is not None and current_sha256 != expected_sha256:
        renderer.error(
            code="workflow_replace_changed",
            message=f"the Cloud Workflows sidebar file {filename!r} is not the one --expected-sha256 names: it "
            "was edited on Cloud since it was saved; nothing was saved",
            hint="the file was edited on Cloud since it was saved: ask the person, then retry without "
            "`--expected-sha256` to replace it anyway, or save a new copy without `--replace`",
            details={"filename": filename, "current_sha256": current_sha256, "expected_sha256": expected_sha256},
        )
        raise typer.Exit(code=1)

    data = text.encode("utf-8")
    try:
        _, raw = _userdata_request(
            _userdata_file_url(target, key, query={"overwrite": "true"}),
            target,
            method="POST",
            data=data,
            content_type="application/json",
            headers=headers,
        )
    except _request_errors() as e:
        raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e

    warnings: list[dict[str, str]] = []
    if name_ignored:
        warnings.append(
            {
                "code": "name_ignored",
                "message": f"--name is ignored with --replace: the file keeps its folder and name ({filename})",
            }
        )
    _emit_cloud_sidebar_save(
        renderer,
        target,
        path=path,
        folder=key.split("/", 1)[0],
        key=key,
        raw=raw,
        data=data,
        replaced=True,
        description=description,
        deployment=deployment,
        workflow_links=workflow_links,
        warnings=warnings,
    )


def _emit_cloud_sidebar_save(
    renderer,
    target,
    *,
    path: Path,
    folder: str,
    key: str,
    raw: bytes,
    data: bytes,
    replaced: bool,
    description: str | None,
    deployment: str | None,
    workflow_links: bool,
    warnings: list[dict[str, str]] | None = None,
) -> None:
    """Report a sidebar file a save just wrote: find its record, build its link, emit the envelope.

    Shared by the new-folder save and ``--replace``. ``key`` is the file's
    path under ``workflows/``, ``raw`` Cloud's reply to the write and ``data``
    the bytes written; their sha256 goes out as ``data.sha256`` so a later
    ``--replace --expected-sha256`` can name them. ``warnings`` lead the
    envelope's own.
    """
    import hashlib

    info = None
    try:
        info = json.loads(raw)
    except (ValueError, RecursionError):
        pass
    record_name = key[: -len(".json")]
    record, record_unknown = _cloud_saved_record(target, record_name)
    workflow_id = record["id"] if record else None
    latest_version = record.get("latest_version") if record else None
    workspace_id = _cloud_workspace_id(target)
    link_workflow_id = workflow_id if workflow_links else None
    # A replace adds a version to a record that already exists, and Cloud's copy
    # into it can fail behind a 200: link the record only once Cloud's own link
    # resolver answers it with this file.
    filename = f"{_WORKFLOWS_DIR}/{key}"
    record_stale = bool(replaced and link_workflow_id and not _cloud_link_resolves(target, link_workflow_id, filename))
    if record_stale:
        link_workflow_id = None
    url = _cloud_save_link(
        target,
        workspace_id=workspace_id,
        folder=folder,
        deployment=deployment or _STANDARD_DEPLOYMENT,
        workflow_id=link_workflow_id,
    )
    url_opens = None if url is None else ("workflow" if link_workflow_id else "folder")
    if url is not None and not is_run_on_cloud():
        tracking.note_finished(handoff=SAVE_LINK_CAMPAIGN)
    folder_link_reason = None
    if url_opens == "folder":
        if record_stale:
            folder_link_reason = "record_stale"
        else:
            folder_link_reason = record_unknown if workflow_links else "workflow_links_off"
    # ``workflow_id``, ``name``, ``latest_version`` and ``source`` keep their
    # record-save meaning: the id is the record Cloud mirrored the file into,
    # which `workflow get` and `workflow delete` take.
    payload: dict[str, Any] = {
        "workflow_id": workflow_id,
        "name": record_name,
        "latest_version": latest_version,
        "filename": filename,
        "folder": folder,
        "replaced": replaced,
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": url,
        "url_opens": url_opens,
        "folder_link_reason": folder_link_reason,
        "workspace_id": workspace_id,
        "deployment": deployment or _STANDARD_DEPLOYMENT,
        "source": str(path),
        "size": info.get("size") if isinstance(info, dict) else None,
        "modified": info.get("modified") if isinstance(info, dict) else None,
    }
    warnings = list(warnings or [])
    if description:
        warnings.append(
            {
                "code": "description_ignored",
                "message": "--description is ignored: a workflow file in the Cloud Workflows sidebar has no "
                "description",
            }
        )
    if url is not None and workspace_id is None:
        warnings.append(
            {
                "code": "workspace_unknown",
                "message": f"Cloud did not say which workspace the save went to, so the link opens the {url_opens} "
                "in the browser's current workspace",
            }
        )
    if record_stale:
        warnings.append(
            {
                "code": "workflow_record_stale",
                "message": "the file is replaced, but Cloud does not resolve the workflow record of its name to "
                "this file, so the link opens the folder",
            }
        )
    if workflow_id is None:
        why = _RECORD_UNKNOWN_CLAUSES[record_unknown]
        warnings.append(
            {
                "code": "workflow_record_unknown",
                "message": f"the file is saved, but {why}, so workflow_id is null"
                + (" and the link opens the folder" if url_opens == "folder" and workflow_links else "")
                + "; find it with `comfy --json workflow list --name` and the saved name",
            }
        )
    if warnings:
        payload["warnings"] = warnings
    if renderer.is_pretty():
        rprint(
            (
                "[green]✓[/green] replaced in the Cloud Workflows sidebar: "
                if replaced
                else "[green]✓[/green] saved to the Cloud Workflows sidebar as "
            )
            + f"[bold]{sanitize_markup(payload['filename'])}[/bold]"
            + (f" → [dim]{sanitize_markup(workflow_id)}[/dim]" if workflow_id else "")
        )
        if url is not None:
            renderer.console().print(f"open it: {url}", markup=False, soft_wrap=True, highlight=False)
        for w in warnings:
            rprint(f"[yellow]![/yellow] {sanitize_markup(w['message'])}")
    renderer.emit(payload, command="workflow save", where="cloud", changed=True)


def _cloud_sidebar_file(target, workflow_id: str) -> str | None:
    """The Workflows-sidebar file a Cloud record mirrors, as a key under ``workflows/``, or None.

    Cloud makes the record named ``<name>`` from ``workflows/<name>.json``,
    and deleting the record leaves that file in the sidebar. A name alone does
    not prove the file is this record's: ``POST /api/workflows`` makes a
    record with no file, and several live records can share a name, so a
    record-only workflow ``flux/flux`` can sit beside the file of another
    record named ``flux/flux``. So, as Cloud does before it retires a mirror,
    the file counts only when this record is the one live record of that
    name and the file's JSON equals the record's latest version. A later
    record-only save that moved the latest version on answers None, which
    leaves out a warning rather than name another workflow's file.

    This only reads: the record's name, the file, the records of that name,
    then the record's latest content. It must run before the record DELETE,
    which renames the record. A failed or odd read answers None, so
    ``delete`` then reports no file.
    """
    import urllib.parse

    record_path = urllib.parse.quote(workflow_id, safe="")
    try:
        _, record = _http_request(target.url("workflows", record_path), target)
        name = record.get("name") if isinstance(record, dict) else None
        if not isinstance(name, str) or any(p in ("", ".", "..") for p in name.split("/")) or "\\" in name:
            return None
        key = f"{name}.json"
        _, raw = _userdata_request(_userdata_file_url(target, key), target)
        same_name = _cloud_records_named(target, name)
        if not same_name or len(same_name) != 1 or same_name[0].get("id") != workflow_id:
            return None
        _, content = _http_request(target.url("workflows", record_path, "content"), target)
        if not isinstance(content, dict) or "workflow_json" not in content:
            return None
        if json.loads(raw) != content["workflow_json"]:
            return None
    except (*_request_errors(), RecursionError):
        return None
    return key


@app.command("list", help="List saved workflows (cloud store, or local ComfyUI /userdata with --where local).")
@tracking.track_command("workflow")
def list_cmd(
    name: Annotated[
        str | None,
        typer.Option("--name", show_default=False, help="Case-insensitive substring match on workflow name."),
    ] = None,
    limit: Annotated[int, typer.Option("--limit", help="Cap rows returned (max 100).")] = 20,
    offset: Annotated[
        int,
        typer.Option("--offset", min=0, help="Rows to skip, for the next page (`next_offset` from the previous page)."),
    ] = 0,
    sort: Annotated[
        str,
        typer.Option("--sort", help="Sort field: create_time | update_time | name."),
    ] = "create_time",
    order: Annotated[
        str,
        typer.Option("--order", help="Sort direction: asc | desc."),
    ] = "desc",
    where: Annotated[str | None, typer.Option("--where", show_default=False)] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", show_default=False, help="Local ComfyUI host, or host:port (with --where local)."),
    ] = None,
    port: Annotated[
        int | None, typer.Option("--port", show_default=False, help="Local ComfyUI port (with --where local).")
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    import urllib.error
    import urllib.parse

    renderer = get_renderer()

    # Validate the free-form sort/order options up front (both routes) so a typo like
    # `--order ASC` errors loudly instead of silently sorting the wrong way.
    order_norm = order.lower()
    if order_norm not in ("asc", "desc"):
        renderer.error(
            code="invalid_argument",
            message=f"--order must be 'asc' or 'desc', got {order!r}",
            hint="pass `--order asc` or `--order desc`",
        )
        raise typer.Exit(code=1)
    if sort not in _LOCAL_SORT_KEYS:
        renderer.error(
            code="invalid_argument",
            message=f"--sort must be one of {', '.join(_LOCAL_SORT_KEYS)}, got {sort!r}",
            hint="pass `--sort create_time|update_time|name`",
        )
        raise typer.Exit(code=1)

    target = _resolve_where_target(where, host, port, command="workflow list")
    if not target.is_cloud:
        return _local_list(renderer, target, name=name, limit=limit, offset=offset, sort=sort, order=order_norm)

    params: dict[str, Any] = {"limit": min(max(limit, 1), 100), "sort": sort, "order": order_norm}
    if offset:
        params["offset"] = offset
    if name:
        params["name"] = name
    url = target.url("workflows") + "?" + urllib.parse.urlencode(params)

    try:
        _, body = _http_request(url, target)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        OSError,
        _ResponseUnparseable,
        _ResponseTooLarge,
    ) as e:
        raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="list") from e

    # A non-empty body decodes here only if it was valid JSON; guard the shape the
    # way ``get``/``save`` do. An empty body is a legitimate ``None`` (→ no rows), but
    # a valid-JSON *non-dict* 200 (an array like ``[1, 2, 3]`` or a scalar) is malformed:
    # ``(body).get("data")`` would raise a raw ``AttributeError``, and coercing it to an
    # empty list would masquerade the malformed shape as a genuinely-empty listing.
    if body is not None and not isinstance(body, dict):
        renderer.error(
            code="cloud_http_error",
            message="unexpected response shape from /api/workflows (expected a JSON object)",
            details={"got_type": type(body).__name__},
        )
        raise typer.Exit(code=1)

    # A missing/empty ``data`` is a legitimately-empty listing, but a present non-list
    # ``data`` is malformed the same way a non-dict body is: a scalar (``{"data": 42}``)
    # would raise a raw ``TypeError`` in the comprehension below, and a str/dict would
    # iterate silently and masquerade as an empty listing. Reject it with the same envelope.
    rows = (body or {}).get("data")
    if rows is None:
        rows = []
    elif not isinstance(rows, list):
        renderer.error(
            code="cloud_http_error",
            message="unexpected response shape from /api/workflows (data must be a JSON array)",
            details={"got_type": type(rows).__name__},
        )
        raise typer.Exit(code=1)
    payload = {
        "count": len(rows),
        "workflows": [
            {
                "id": r.get("id"),
                "name": r.get("name"),
                "description": r.get("description"),
                "default_view": r.get("default_view"),
                "latest_version": r.get("latest_version"),
                "created_at": r.get("created_at"),
                "updated_at": r.get("updated_at"),
            }
            for r in rows
            if isinstance(r, dict)
        ],
    }
    # Forward the server's own paging instead of leaving `count` (this page) as
    # the only number. Each field is type-checked on its own because `bool` is
    # an `int` in Python, and `total` is dropped when it cannot be true — the
    # cursor-paged form of PaginationInfo may report 0 — so a wrong total is
    # never emitted where an absent one is honest. An empty page past the end
    # (`--offset` beyond the last row) keeps a positive total, which is the
    # number a reader that overshot needs.
    pagination = (body or {}).get("pagination")
    pagination = pagination if isinstance(pagination, dict) else {}
    total = pagination.get("total")
    if not (
        isinstance(total, int)
        and not isinstance(total, bool)
        and (total >= offset + len(rows) or (not rows and total > 0))
    ):
        total = None
    has_more = pagination.get("has_more")
    if not isinstance(has_more, bool):
        has_more = offset + len(rows) < total if total is not None else None
    # `next_offset` only when the server echoed the offset we sent and gave a
    # usable total: the cursor form may ignore `?offset=`, and following a
    # `next_offset` there would return the same page forever.
    echoed = pagination.get("offset")
    payload.update(
        _page_fields(
            offset=offset,
            emitted=len(rows),
            total=total,
            has_more=has_more,
            offset_honored=total is not None and echoed == offset and not isinstance(echoed, bool),
        )
    )
    if renderer.is_pretty():
        from rich.table import Table

        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("id", style="dim")
        tbl.add_column("name")
        tbl.add_column("ver", justify="right", style="dim")
        tbl.add_column("updated", style="dim")
        for r in payload["workflows"][:50]:
            # The cloud workflow catalog is server-supplied end to end, same as
            # the local `/userdata` listing `_local_list` renders. `str()` before
            # the slices: `sanitize_markup` coerces, but the truncation runs
            # first, and a numeric `id`/`updated_at` in the JSON would raise
            # `TypeError: 'int' object is not subscriptable` before it got there.
            tbl.add_row(
                sanitize_markup(str(r["id"])[:8] + "…" if r["id"] else ""),
                sanitize_markup(r["name"] or "(untitled)"),
                sanitize_markup(r["latest_version"] or ""),
                sanitize_markup(str(r["updated_at"] or "")[:10]),
            )
        renderer.console().print(tbl)
        shown = f"{len(rows)} of {total}" if total is not None else str(len(rows))
        rprint(f"[dim]{shown} workflow(s)[/dim]")
    renderer.emit(payload, command="workflow list", where="cloud")


@app.command(
    "get",
    help="Fetch a saved workflow's content (cloud, or local with --where local); writes JSON to --out or stdout.",
)
@tracking.track_command("workflow")
def get_cmd(
    workflow_id: Annotated[
        str,
        typer.Argument(help="Workflow id: cloud UUID, or local path under workflows/ (e.g. flux.json)."),
    ],
    out: Annotated[
        str | None,
        typer.Option("--out", "-o", show_default=False, help="Write JSON to this file instead of stdout."),
    ] = None,
    where: Annotated[str | None, typer.Option("--where", show_default=False)] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", show_default=False, help="Local ComfyUI host, or host:port (with --where local)."),
    ] = None,
    port: Annotated[
        int | None, typer.Option("--port", show_default=False, help="Local ComfyUI port (with --where local).")
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    import urllib.error

    renderer = get_renderer()
    target = _resolve_where_target(where, host, port, command="workflow get")
    if not target.is_cloud:
        return _local_get(renderer, target, workflow_id, out)

    import urllib.parse as _up

    # Encode the id so a malformed or hostile value can't escape the path
    # segment. Cloud rejects malformed UUIDs upstream too, but encode at
    # the client for defense in depth (e.g. ``../foo`` → ``%2E%2E%2Ffoo``).
    url = target.url("workflows", _up.quote(workflow_id, safe=""), "content")
    try:
        _, body = _http_request(url, target)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        OSError,
        _ResponseUnparseable,
        _ResponseTooLarge,
    ) as e:
        raise _handle_cloud_http_error(
            renderer, e, is_cloud=target.is_cloud, operation="get", workflow_id=workflow_id
        ) from e

    if not isinstance(body, dict) or "workflow_json" not in body:
        renderer.error(
            code="cloud_http_error",
            message=f"unexpected response shape from /api/workflows/{workflow_id}/content",
            details={"workflow_id": workflow_id, "got_keys": list(body.keys()) if isinstance(body, dict) else None},
        )
        raise typer.Exit(code=1)

    workflow_bytes = json.dumps(body["workflow_json"], indent=2).encode("utf-8")
    if out:
        out_path = Path(out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(workflow_bytes)
        target_repr = str(out_path)
    else:
        if renderer.is_pretty():
            import sys

            sys.stdout.write(workflow_bytes.decode("utf-8"))
            sys.stdout.write("\n")
        target_repr = "stdout"

    payload = {
        "workflow_id": workflow_id,
        "version_id": body.get("id"),
        "version": body.get("version"),
        "out": target_repr,
        "bytes": len(workflow_bytes),
        "node_count": len(body["workflow_json"]) if isinstance(body["workflow_json"], dict) else None,
    }
    if renderer.is_pretty() and out:
        rprint(f"[green]✓[/green] wrote {len(workflow_bytes):,} bytes to {target_repr}")
    renderer.emit(payload, command="workflow get", where="cloud")


@app.command(
    "save",
    help="Save a workflow JSON to the saved-workflow store (cloud, or local ComfyUI /userdata with --where local). "
    "On a cloud workspace with `cli_cloud_save_enabled` on, it goes into a new Workflows-sidebar folder and the "
    "command prints a link that opens it; `--replace <data.filename>` updates the file an earlier save made "
    "instead (`--expected-sha256 <data.sha256>` refuses if it was edited on Cloud since).",
)
@tracking.track_command("workflow")
def save_cmd(
    workflow_file: Annotated[str, typer.Argument(help="Path to a workflow JSON file.")],
    name: Annotated[
        str | None,
        typer.Option(
            "--name",
            show_default=False,
            help="Cloud: display name. Local: filename under workflows/ ('.json' appended if absent). "
            "Required unless --replace is given.",
        ),
    ] = None,
    replace: Annotated[
        str | None,
        typer.Option(
            "--replace",
            show_default=False,
            help="Cloud sidebar save only: overwrite the existing Workflows-sidebar file an earlier save returned "
            "as `data.filename` (`workflows/<folder>/<name>.json`; the `workflows/` prefix is optional) instead of "
            "making a new folder. The file keeps its folder and name. Nothing is written if it does not exist.",
        ),
    ] = None,
    expected_sha256: Annotated[
        str | None,
        typer.Option(
            "--expected-sha256",
            show_default=False,
            help="With --replace: the `data.sha256` the earlier save returned. If the file's bytes on Cloud hash "
            "differently (it was edited there since), nothing is written.",
        ),
    ] = None,
    description: Annotated[
        str | None,
        typer.Option("--description", show_default=False, help="Optional description (cloud only; ignored on local)."),
    ] = None,
    deployment: Annotated[
        str | None,
        typer.Option(
            "--deployment",
            show_default=False,
            help="Cloud, when the save goes to a sidebar folder: the deployment id the printed link opens the "
            "workflow or folder on. Default `standard`, Comfy Cloud itself.",
        ),
    ] = None,
    sidebar_folder: Annotated[
        str | None,
        typer.Option(
            "--folder",
            show_default=False,
            help="Cloud sidebar save only: write the file into this Workflows-sidebar folder, which may already "
            "exist and hold other files, instead of making a new folder per save. A name already taken there "
            "becomes `<name> (2)` and so on; nothing is replaced.",
        ),
    ] = None,
    where: Annotated[str | None, typer.Option("--where", show_default=False)] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", show_default=False, help="Local ComfyUI host, or host:port (with --where local)."),
    ] = None,
    port: Annotated[
        int | None, typer.Option("--port", show_default=False, help="Local ComfyUI port (with --where local).")
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    import urllib.error

    renderer = get_renderer()
    if sidebar_folder is not None and replace is not None:
        renderer.error(
            code="invalid_argument",
            message="--folder and --replace cannot be used together",
            hint="drop `--folder`: `--replace` keeps the file's own folder",
        )
        raise typer.Exit(code=1)
    safe_folder = None
    if sidebar_folder is not None:
        safe_folder = _cloud_shared_folder_name(sidebar_folder)
        if safe_folder is None:
            renderer.error(
                code="invalid_argument",
                message=f"--folder {sidebar_folder!r} names no usable folder: it is empty once made one safe "
                f"path segment, or longer than {_MAX_FOLDER_NAME} characters",
                hint='pass a folder name such as `--folder "Agent backups"`',
            )
            raise typer.Exit(code=1)
    if name is None and replace is None:
        renderer.error(
            code="invalid_argument",
            message="--name is required, unless --replace names a Cloud Workflows-sidebar file to update",
            hint="pass `--name <name>`, or on Cloud `--replace <data.filename>` from an earlier sidebar save",
        )
        raise typer.Exit(code=1)
    if expected_sha256 is not None:
        if replace is None:
            renderer.error(
                code="invalid_argument",
                message="--expected-sha256 works only with --replace",
                hint="pass `--replace <data.filename>` too, or drop `--expected-sha256`",
            )
            raise typer.Exit(code=1)
        if not _SHA256_PATTERN.fullmatch(expected_sha256):
            renderer.error(
                code="invalid_argument",
                message=f"--expected-sha256 {expected_sha256!r} is not a sha256 hex digest",
                hint="pass the 64-character `data.sha256` an earlier sidebar save returned",
            )
            raise typer.Exit(code=1)
        expected_sha256 = expected_sha256.lower()
    target = _resolve_where_target(where, host, port, command="workflow save")
    if deployment is None and renderer.deployment_receipt:
        deployment = renderer.deployment_receipt["deployment_id"]
    if not target.is_cloud:
        if replace is not None:
            renderer.error(
                code="invalid_argument",
                message="--replace works only with --where cloud",
                hint="drop `--replace`: a local save with the same `--name` already overwrites that file",
            )
            raise typer.Exit(code=1)
        if sidebar_folder is not None:
            renderer.error(
                code="invalid_argument",
                message="--folder works only with --where cloud",
                hint="drop `--folder`: a local save writes `workflows/<--name>.json`",
            )
            raise typer.Exit(code=1)
        assert name is not None  # neither --name nor --replace was refused above
        return _local_save(renderer, target, workflow_file, name, description)
    if deployment is not None and _cloud_link_id(deployment) is None:
        renderer.error(
            code="invalid_argument",
            message=f"--deployment {deployment!r} is not a deployment id",
            hint="pass the deployment's id (letters, digits, `-` and `_`), or `standard` for Comfy Cloud itself",
        )
        raise typer.Exit(code=1)
    replace_key = _cloud_replace_key(renderer, replace) if replace is not None else None

    path = Path(workflow_file).expanduser()
    if not path.is_file():
        renderer.error(
            code="workflow_not_found",
            message=f"local workflow file not found: {path}",
            hint="check the path",
        )
        raise typer.Exit(code=1)
    text = path.read_text(encoding="utf-8")
    try:
        workflow_json = json.loads(text)
    except json.JSONDecodeError as e:
        renderer.error(
            code="workflow_invalid_json",
            message=f"{path} is not valid JSON: {e}",
            hint="re-export the workflow from ComfyUI",
        )
        raise typer.Exit(code=1) from e
    if not isinstance(workflow_json, dict):
        renderer.error(
            code="workflow_not_api_format",
            message="workflow_json must be a JSON object",
            hint="use ComfyUI's `File > Save` to export",
        )
        raise typer.Exit(code=1)

    headers = workflow_source_headers() or None
    # The sidebar opens a file as an editor graph, which builds nodes only from
    # ``nodes[]``; an API-format file there would open empty. So only a
    # frontend-format workflow goes into a folder, and an API-format one keeps
    # the record-only save with a warning that says why it has no link.
    features = _cloud_save_features(target)
    sidebar = features.get(_CLI_CLOUD_SAVE_FLAG) is True
    frontend = _is_frontend_format(workflow_json)
    workflow_links = features.get(_WORKFLOW_LINKS_FLAG) is True
    if replace_key is not None:
        # ``--replace`` writes a sidebar file, so it needs the sidebar save and
        # an editor-format workflow; it never falls back to a record save.
        filename = f"{_WORKFLOWS_DIR}/{replace_key}"
        if not sidebar:
            renderer.error(
                code="workflow_replace_unsupported",
                message="--replace updates a Cloud Workflows-sidebar file, but this workspace saves workflow "
                "records instead (Cloud's `cli_cloud_save_enabled` is not on, or `/api/features` could not be "
                "read); nothing was saved",
                hint="save without `--replace` to make a new workflow record",
                details={"filename": filename, "reason": "sidebar_save_off"},
            )
            raise typer.Exit(code=1)
        if not frontend:
            renderer.error(
                code="workflow_replace_unsupported",
                message=f"--replace writes a Cloud Workflows-sidebar file, which must be an editor-format workflow, "
                f"and {path} is API format; nothing was saved",
                hint="save the editor format (ComfyUI `File > Save`) and replace with that, or save without "
                "`--replace`",
                details={"filename": filename, "reason": "api_format"},
            )
            raise typer.Exit(code=1)
        return _cloud_replace_save(
            renderer,
            target,
            path=path,
            text=text,
            key=replace_key,
            expected_sha256=expected_sha256,
            name_ignored=name is not None,
            description=description,
            deployment=deployment,
            workflow_links=workflow_links,
            headers=headers,
        )
    assert name is not None  # neither --name nor --replace was refused above
    if sidebar and frontend:
        return _cloud_folder_save(
            renderer,
            target,
            path=path,
            text=text,
            name=name,
            description=description,
            deployment=deployment,
            workflow_links=workflow_links,
            headers=headers,
            shared_folder=safe_folder,
        )

    body: dict[str, Any] = {"name": name, "workflow_json": workflow_json}
    if description:
        body["description"] = description
    url = target.url("workflows")
    try:
        _, resp = _http_request(url, target, method="POST", body=body, headers=headers)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        OSError,
        _ResponseUnparseable,
        _ResponseTooLarge,
    ) as e:
        raise _handle_cloud_http_error(renderer, e, is_cloud=target.is_cloud, operation="save") from e

    workflow_id = (resp or {}).get("id") if isinstance(resp, dict) else None
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        workflow_id = None
    payload = {
        "workflow_id": workflow_id,
        "name": name,
        "latest_version": (resp or {}).get("latest_version") if isinstance(resp, dict) else None,
        "source": str(path),
    }
    warnings: list[dict[str, str]] = []
    if workflow_id is None:
        # Cloud answered 2xx, so the record probably exists, but nothing here
        # says which one. Printing "-> None" read as a clean save, and a retry
        # would add a second record of the same name.
        deployment_id = renderer.deployment_receipt.get("deployment_id")
        route = f"deployment:{deployment_id}" if deployment_id else "cloud"
        check = ["comfy", "--json", "workflow", "list", "--where", route]
        if target.project_id:
            check.extend(["--cloud-project", target.project_id])
        check.extend(["--name", name])
        warnings.append(
            {
                "code": "workflow_id_missing",
                "message": "Cloud accepted the save but returned no workflow id, so this cannot say which record "
                f"it made; check `{shlex.join(check)}` before saving again, or you may "
                "add a second record of the same name",
            }
        )
    if sidebar:
        warnings.append(
            {
                "code": "api_format_saved_as_record",
                "message": "this is an API-format workflow, which the Cloud Workflows sidebar cannot open, so it "
                "was saved as a workflow record with no sidebar folder or link; save the editor format "
                "(`File > Save` in ComfyUI) to get one",
            }
        )
    if sidebar_folder is not None:
        warnings.append(
            {
                "code": "folder_ignored",
                "message": f"--folder {sidebar_folder!r} is ignored: this save made a workflow record, which has no "
                "Workflows-sidebar folder",
            }
        )
    if warnings:
        payload["warnings"] = warnings
    if renderer.is_pretty():
        if workflow_id is None:
            rprint(f"[green]✓[/green] saved {sanitize_markup(repr(name))} [dim](no workflow id returned)[/dim]")
        else:
            rprint(f"[green]✓[/green] saved {sanitize_markup(repr(name))} → [dim]{sanitize_markup(workflow_id)}[/dim]")
        for w in payload.get("warnings", []):
            rprint(f"[yellow]![/yellow] {sanitize_markup(w['message'])}")
    renderer.emit(payload, command="workflow save", where="cloud", changed=True)


@app.command(
    "delete",
    help="Delete a saved workflow (cloud, or local ComfyUI /userdata with --where local). On a cloud workspace "
    "with `cli_cloud_save_enabled` on, a workflow's Workflows-sidebar file is not deleted; a warning names it.",
)
@tracking.track_command("workflow")
def delete_cmd(
    workflow_id: Annotated[
        str,
        typer.Argument(help="Workflow id to delete: cloud UUID, or local path under workflows/ (e.g. flux.json)."),
    ],
    where: Annotated[str | None, typer.Option("--where", show_default=False)] = None,
    host: Annotated[
        str | None,
        typer.Option("--host", show_default=False, help="Local ComfyUI host, or host:port (with --where local)."),
    ] = None,
    port: Annotated[
        int | None, typer.Option("--port", show_default=False, help="Local ComfyUI port (with --where local).")
    ] = None,
    cloud_project: CloudProjectOption = None,
):
    import urllib.error

    renderer = get_renderer()
    target = _resolve_where_target(where, host, port, command="workflow delete")
    if not target.is_cloud:
        return _local_delete(renderer, target, workflow_id)

    import urllib.parse as _up

    # Read the sidebar file's name before the DELETE, which renames the record.
    # The file itself is never deleted here (see the section comment above).
    kept = _cloud_sidebar_file(target, workflow_id) if _cli_cloud_save_enabled(target) else None

    url = target.url("workflows", _up.quote(workflow_id, safe=""))
    try:
        _, _body = _http_request(url, target, method="DELETE")
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        OSError,
        _ResponseUnparseable,
        _ResponseTooLarge,
    ) as e:
        raise _handle_cloud_http_error(
            renderer, e, is_cloud=target.is_cloud, operation="delete", workflow_id=workflow_id
        ) from e

    payload: dict[str, Any] = {"workflow_id": workflow_id, "deleted": True}
    if kept is not None:
        filename = f"{_WORKFLOWS_DIR}/{kept}"
        payload["warnings"] = [
            {
                "code": "sidebar_file_kept",
                "message": f"the workflow record is deleted, but its file {filename} stays in the Cloud "
                "Workflows sidebar; remove it there in Comfy Cloud",
                "filename": filename,
            }
        ]
    if renderer.is_pretty():
        rprint(f"[green]✓[/green] deleted [dim]{workflow_id}[/dim]")
        for w in payload.get("warnings", []):
            rprint(f"[yellow]![/yellow] {sanitize_markup(w['message'])}")
    renderer.emit(payload, command="workflow delete", where="cloud", changed=True)


# ---------------------------------------------------------------------------
# validate — API-format workflow validation
# ---------------------------------------------------------------------------
# The canonical home for API-format workflow validation. The top-level
# `comfy validate` is kept as a hidden deprecated alias that delegates to the
# shared implementation below (see cmdline.py).


# Above this many pruned nodes, `validate` reports them as ONE warning. A canvas
# that keeps finished branches around (an 8-scene film workflow, 76 nodes) got up
# to 66 warnings per call, one per pruned node, and an agent re-reads all of them
# on every later round of its turn. A handful still get one entry each.
_UNREACHABLE_PER_NODE_MAX = 3
_UNREACHABLE_IDS_IN_MESSAGE = 10
_UNREACHABLE_CODE = "node_not_reachable_from_output"


def _collapse_unreachable_warnings(warnings: list[dict], api_workflow: dict) -> list[dict]:
    """Fold more than _UNREACHABLE_PER_NODE_MAX pruned-node warnings into one.

    ``node_ids`` are execution IDs, the one address space every finding and
    every edit command speaks, so they index the lowered workflow directly.
    """
    unreachable = [w for w in warnings if w.get("code") == _UNREACHABLE_CODE]
    if len(unreachable) <= _UNREACHABLE_PER_NODE_MAX:
        return warnings
    node_ids = [str(w.get("node_id")) for w in unreachable]
    by_class: dict[str, int] = {}
    for api_id in node_ids:
        node = api_workflow.get(api_id)
        class_type = node.get("class_type") if isinstance(node, dict) else None
        key = str(class_type) if class_type else "unknown"
        by_class[key] = by_class.get(key, 0) + 1
    classes = ", ".join(f"{name} x{n}" for name, n in sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0])))
    shown = ", ".join(node_ids[:_UNREACHABLE_IDS_IN_MESSAGE])
    if len(node_ids) > _UNREACHABLE_IDS_IN_MESSAGE:
        shown += f" and {len(node_ids) - _UNREACHABLE_IDS_IN_MESSAGE} more"
    merged: dict = {
        "node_id": node_ids[0],
        "node_ids": node_ids,
        "count": len(node_ids),
        "field": None,
        "code": _UNREACHABLE_CODE,
        "message": (
            f"{len(node_ids)} nodes feed no output node — the server prunes them, so they will not run "
            f"and have no effect on the result: {shown} ({classes})"
        ),
        "hint": (
            "wire each one's output into the chain that reaches a save/preview node, or delete the ones "
            "you no longer need; a node that reaches no output is skipped entirely"
        ),
    }
    # The singular class belongs to the representative node_id, even in a mixed group.
    if "class_type" in unreachable[0]:
        merged["class_type"] = unreachable[0]["class_type"]
    template_ids = {str(w.get("node_id")): w["template_node_id"] for w in unreachable if "template_node_id" in w}
    if template_ids:
        merged["template_node_ids"] = template_ids
    out: list[dict] = []
    for w in warnings:
        if w.get("code") != _UNREACHABLE_CODE:
            out.append(w)
        elif w is unreachable[0]:
            out.append(merged)
    return out


_VALIDATE_SUPPORTED = ("local", "cloud", "deployment")


def _early_refuse_validate_where(where: str | None, *, host: str | None, port: int | None, command: str):
    from comfy_cli import where as where_module

    try:
        decision = where_module.resolve_default(flag=where)
    except where_module.WhereUnsupportedError as e:
        raise where_module.where_error_exit(e, command=command, supported=_VALIDATE_SUPPORTED) from e
    except where_module.WhereInvalidError as e:
        if e.deployment_like or where is not None or where_module.get_global_flag() is not None:
            raise where_module.where_error_exit(
                e,
                command=command,
                supported=_VALIDATE_SUPPORTED,
                hint="use `--where local`, `--where cloud`, or `--where deployment:<id>`",
            ) from e
        return None
    except ValueError:
        return None
    if decision.is_deployment:
        where_module.refuse_host_port_for_deployment(
            decision, host=host, port=port, command=command, supported=_VALIDATE_SUPPORTED
        )
    return decision


def _resolve_validate_where(where: str | None, *, host: str | None, port: int | None, command: str):
    from comfy_cli import where as where_module

    try:
        decision = where_module.resolve_default(flag=where)
    except where_module.WhereUnsupportedError as e:
        raise where_module.where_error_exit(e, command=command, supported=_VALIDATE_SUPPORTED) from e
    except ValueError as e:
        deployment_like = isinstance(e, where_module.WhereInvalidError) and e.deployment_like
        if deployment_like or where is not None or where_module.get_global_flag() is not None:
            raise where_module.where_error_exit(
                e,
                command=command,
                supported=_VALIDATE_SUPPORTED,
                hint="use `--where local`, `--where cloud`, or `--where deployment:<id>`",
            ) from e
        return where_module.WhereResolution(target=where_module.WhereTarget.LOCAL, source="default")
    if decision.is_deployment:
        where_module.refuse_host_port_for_deployment(
            decision, host=host, port=port, command=command, supported=_VALIDATE_SUPPORTED
        )
    return decision


def _validate_error_details(
    base: dict[str, Any] | None,
    *,
    decision: Any,
    dep_catalog: Any = None,
) -> dict[str, Any] | None:
    if decision is not None and decision.is_deployment:
        from comfy_cli import where as where_module

        return where_module.deployment_preflight_details(
            decision,
            catalog_result=dep_catalog,
            extra=base,
        )
    return base


def _load_validate_graph(
    decision: Any,
    *,
    host: str | None,
    port: int | None,
    input_path: str | None,
    command: str,
    renderer: Any,
):
    from comfy_cli import where as where_module
    from comfy_cli.cql.engine import Graph, LoadError, load_error_envelope_fields
    from comfy_cli.cql.loader import last_deployment_catalog, resilient_load_object_info
    from comfy_cli.deploy_api_errors import DeployAPIError

    try:
        raw = resilient_load_object_info(mode=decision.raw, host=host, port=port, input_path=input_path)
        graph = Graph.from_object_info(raw)
        graph._try_default_annotations()
        return graph, (last_deployment_catalog() if decision.is_deployment else None)
    except DeployAPIError as e:
        where_module.emit_deployment_preflight_error(
            renderer,
            e,
            decision=decision,
            command=command,
            catalog_result=last_deployment_catalog(),
        )
        raise typer.Exit(code=1) from e
    except LoadError as e:
        hint, details = load_error_envelope_fields(e, "pass --input <object_info.json>, or start the server")
        renderer.error(
            command=command,
            code="cql_no_graph",
            message=str(e),
            hint=hint,
            details=_validate_error_details(
                dict(details) if details is not None else None,
                decision=decision,
                dep_catalog=last_deployment_catalog() if decision.is_deployment else None,
            ),
        )
        raise typer.Exit(code=1) from e


def _validate_own_models(decision: Any, *, input_path: str | None, dep_catalog: Any):
    from comfy_cli import cloud_own_models
    from comfy_cli import where as where_module

    if decision.is_deployment:
        if input_path is not None or dep_catalog is None:
            return None
        return cloud_own_models.for_deployment(
            dep_catalog.deployment,
            deployment_id=decision.deployment_id,
            endpoint_origin=dep_catalog.endpoint_origin,
        )
    if not cloud_own_models.offline_catalog(input_path) and decision.target is where_module.WhereTarget.CLOUD:
        return cloud_own_models.for_cloud()
    return None


def _apply_deployment_coverage_filter(
    graph: Any,
    wf_data: dict,
    result: dict[str, Any],
    dep_catalog: Any,
    *,
    own_models: Any = None,
) -> None:
    """Suppress missing-node (and pending-move model-enum) claims unless catalogue coverage is complete."""
    if dep_catalog is None or dep_catalog.coverage == "complete":
        return
    from comfy_cli import cloud_own_models

    kept: list[dict[str, Any]] = []
    for err in result["errors"]:
        code = err.get("code")
        if code == "unknown_class_type":
            continue
        if dep_catalog.pending_move and code in cloud_own_models.ADMITTABLE_CODES:
            refused = cloud_own_models._refused_value(wf_data, err)
            if (
                refused is not None
                and cloud_own_models.loads_a_model(graph, refused[0], refused[1])
                and (own_models is None or own_models.place(refused[2])[0] != "unknown")
            ):
                continue
        kept.append(err)
    result["errors"] = kept
    result["valid"] = len(kept) == 0
    result["warnings"].append(
        {
            "code": "catalog_incomplete",
            "message": (
                f"Release catalogue coverage is {dep_catalog.coverage}; "
                "missing nodes cannot be proven from preflight evidence."
            ),
            "details": dep_catalog.catalog_evidence,
        }
    )


def _validate_object_info_source(
    decision: Any,
    *,
    input_path: str | None,
    is_local_fetch: bool,
    host: str | None,
    port: int | None,
    dep_catalog: Any,
) -> dict[str, Any]:
    from comfy_cli import where as where_module
    from comfy_cli.env_checker import _unbracket_host

    if input_path is not None:
        return {"mode": "file", "path": str(input_path)}
    if is_local_fetch:
        return {"mode": decision.target.value, "host": _unbracket_host(host), "port": port}
    if decision.is_deployment:
        return {
            "mode": "deployment",
            "deployment_id": where_module.attested_deployment_id(dep_catalog),
            "release_id": dep_catalog.release_id if dep_catalog is not None else None,
            "coverage": dep_catalog.coverage if dep_catalog is not None else "unavailable",
        }
    return {"mode": decision.target.value}


def validate_api_workflow(
    workflow: str,
    *,
    where: str | None = None,
    host: str | None = None,
    port: int | None = None,
    input_path: str | None = None,
    command: str = "workflow validate",
    full_options: bool = False,
) -> None:
    """Validate an API-format workflow without submitting it.

    Shared implementation behind ``comfy workflow validate`` (canonical) and the
    deprecated top-level ``comfy validate`` alias. Checks class_types, input
    shapes, enum values, and edge wiring against object_info loaded from the run
    target. ``command`` labels the emitted envelope so each entry point reports
    its own path.
    """
    from comfy_cli import where as where_module
    from comfy_cli.command.run import is_ui_workflow
    from comfy_cli.command.run.preflight import _detect_partner_nodes
    from comfy_cli.env_checker import _bracket_host
    from comfy_cli.workflow_to_api import WorkflowConversionError, convert_ui_to_api

    renderer = get_renderer()
    early_decision = _early_refuse_validate_where(where, host=host, port=port, command=command)

    # Load workflow
    wf_path = Path(workflow).expanduser()
    if not wf_path.is_file():
        renderer.error(
            command=command,
            code="workflow_not_found",
            message=f"Workflow file not found: {workflow}",
            hint="check the path",
            details=_validate_error_details(None, decision=early_decision),
        )
        raise typer.Exit(code=1)
    try:
        wf_data = json.loads(wf_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        renderer.error(
            command=command,
            code="workflow_invalid_json",
            message=f"Invalid JSON: {e}",
            hint="re-export from ComfyUI",
            details=_validate_error_details(None, decision=early_decision),
        )
        raise typer.Exit(code=1) from e
    except (OSError, UnicodeDecodeError) as e:
        # e.g. a non-UTF-8 file, permission denied, or a TOCTOU race if the file
        # vanished after the is_file() check above. Report structurally instead
        # of crashing with a raw traceback.
        renderer.error(
            command=command,
            code="workflow_read_error",
            message=f"Unable to read workflow file: {e}",
            hint="check file permissions and encoding",
            details=_validate_error_details(None, decision=early_decision),
        )
        raise typer.Exit(code=1) from e
    if not isinstance(wf_data, dict):
        renderer.error(
            command=command,
            code="workflow_not_api_format",
            message="Workflow must be a JSON object",
            hint="use File > Export (API)",
            details=_validate_error_details(None, decision=early_decision),
        )
        raise typer.Exit(code=1)

    # Load graph. Route through the shared resolver rather than trusting the raw
    # `--where` string: it normalizes case/whitespace (`--where LOCAL` is the
    # same target as `local`) and emits a `where_invalid` envelope instead of
    # letting an unknown value escape as a bare ValueError traceback — but only
    # for an *explicit* bad `--where`; a bad env/project/config default has no
    # user to blame, so it drops to the local default instead of breaking the
    # command, matching the pre-existing routing behavior of `nodes`/`jobs`.
    decision = _resolve_validate_where(where, host=host, port=port, command=command)
    target = decision.target
    # The catalog check's Cloud asset lookup follows the same resolved route.
    from comfy_cli.cql import model_assets

    model_assets.use_where(decision.raw)
    # Routing resolved — stamp it so the envelopes below (the object_info load
    # failure and the UI-conversion errors) name the target this validate ran
    # against (`None` for deployments). The file-read errors above stay
    # `where: null`: they precede the decision, as does `where_invalid`.
    renderer.where = decision.envelope_where

    is_local_fetch = input_path is None and target is where_module.WhereTarget.LOCAL
    if is_local_fetch:
        from comfy_cli.host_port import parse_host_port_arg, report_usage_error, resolve_host_port

        with report_usage_error(renderer, command=command):
            if host is not None:
                host, parsed_port = parse_host_port_arg(host)
                if port is None and parsed_port is not None:
                    port = parsed_port
            host, port = resolve_host_port(host, port)

    graph, dep_catalog = _load_validate_graph(
        decision,
        host=host,
        port=port,
        input_path=input_path,
        command=command,
        renderer=renderer,
    )

    # Detect a UI-export (frontend/canvas) workflow and lower it to API format
    # before validating — exactly as `comfy run` does.
    converted_from_ui = False
    link_errors: list[dict] = []
    link_warnings: list[dict] = []
    if is_ui_workflow(wf_data):
        if renderer.is_pretty():
            rprint("[yellow]Detected UI-format workflow, converting to API format...[/yellow]")
        try:
            converted = convert_ui_to_api(wf_data, graph.object_info)
        except WorkflowConversionError as e:
            renderer.error(
                command=command,
                code="workflow_not_api_format",
                message=f"Workflow is a UI export that could not be converted to API format: {e}",
                hint="use ComfyUI's 'File > Export (API)' to save as API format",
                details=_validate_error_details(None, decision=decision, dep_catalog=dep_catalog),
            )
            raise typer.Exit(code=1) from e
        except Exception as e:  # noqa: BLE001 — never leak a raw traceback to the agent flow
            renderer.error(
                command=command,
                code="conversion_crash",
                message=f"Workflow conversion crashed unexpectedly: {type(e).__name__}: {e}",
                hint="report this at https://github.com/Comfy-Org/comfy-cli/issues",
                details=_validate_error_details(
                    {"exception_type": type(e).__name__},
                    decision=decision,
                    dep_catalog=dep_catalog,
                ),
            )
            raise typer.Exit(code=1) from e
        if not converted:
            renderer.error(
                command=command,
                code="workflow_not_api_format",
                message="Workflow is a UI export that converted to no executable nodes",
                hint="use ComfyUI's 'File > Export (API)' to save as API format",
                details=_validate_error_details(None, decision=decision, dep_catalog=dep_catalog),
            )
            raise typer.Exit(code=1)
        from comfy_cli.link_integrity import broken_link_findings

        # The lowering reads each input's own `link` and never a row's slots,
        # so a broken row disappears in it; judge the canvas before it does.
        link_errors, link_warnings = broken_link_findings(wf_data, catalog=graph.object_info)
        ui_workflow = wf_data
        wf_data = converted
        converted_from_ui = True

    from comfy_cli import cloud_own_models
    from comfy_cli.cql.engine import full_enum_options, record_cloud_model_assets

    own_models = _validate_own_models(decision, input_path=input_path, dep_catalog=dep_catalog)
    library_models: list[dict] = []
    with full_enum_options(full_options):
        if own_models is not None:
            with record_cloud_model_assets() as asset_models:
                result = graph.validate_workflow(wf_data)
                if not result["valid"]:
                    library_models = cloud_own_models.admit_refused(graph, wf_data, result["errors"], own_models)
                    if library_models:
                        asset_models.clear()
                        result = graph.validate_workflow(wf_data)
                    cloud_own_models.note_refusals(graph, wf_data, result["errors"], own_models)
            seen = {(row["node_id"], row["field"]) for row in library_models}
            for row in asset_models:
                if (row["node_id"], row["field"]) not in seen:
                    library_models.append(row)
                    seen.add((row["node_id"], row["field"]))
        else:
            result = graph.validate_workflow(wf_data)

    _apply_deployment_coverage_filter(graph, wf_data, result, dep_catalog, own_models=own_models)

    # No re-keying: the id the lowering mints for a subgraph interior (`57:3`)
    # IS the address the edit surface takes, so a validate finding can be acted
    # on as it stands. This used to rewrite every id to a `57/3` slash address
    # and keep the raw one in `api_node_id`, which made the same node carry two
    # spellings and forced every consumer to know which surface wanted which.
    if link_errors or link_warnings:
        result["errors"].extend(link_errors)
        result["warnings"].extend(link_warnings)
        if link_errors:
            result["valid"] = False
    if converted_from_ui:
        # A canvas built by get_template holds `insert:<op>:root:node:94`; the
        # agent saw `94`, which slots --node / set-widget also accept.
        from comfy_cli.workflow_ops import template_node_id

        for issue in (*result["errors"], *result["warnings"]):
            tid = template_node_id(ui_workflow, issue.get("node_id"))
            if tid is not None:
                issue["template_node_id"] = tid

    result["warnings"] = _collapse_unreachable_warnings(result["warnings"], wf_data)

    # Preview credit spend: partner-API (paid) nodes spend Comfy credits when the
    # workflow is run. This is the same detection `comfy run` uses (authoritative
    # `api_node: true`, `partner/...` category fallback), surfaced here read-only
    # so agents can answer "will this spend credits?" without running. `wf_data`
    # is API format at this point (any UI export already converted above), which
    # is the format the detector reads. Purely informational — no exit-code gate.
    partner_nodes = _detect_partner_nodes(
        wf_data,
        graph.object_info,
        catalog_complete=(dep_catalog is None or dep_catalog.coverage == "complete"),
    )

    payload = {
        "workflow": str(wf_path),
        "valid": result["valid"],
        "error_count": len(result["errors"]),
        "warning_count": len(result["warnings"]),
        "errors": result["errors"],
        "warnings": result["warnings"],
        "partner_nodes": partner_nodes,
        "spends_credits": bool(partner_nodes),
        "object_info_source": _validate_object_info_source(
            decision,
            input_path=input_path,
            is_local_fetch=is_local_fetch,
            host=host,
            port=port,
            dep_catalog=dep_catalog,
        ),
    }
    where_module.attach_deployment_target_fields(payload, decision=decision, catalog_result=dep_catalog)
    if converted_from_ui:
        # Signal that validation ran against the converted graph, not the file's
        # literal bytes, and report how many nodes the conversion produced.
        payload["converted_from_ui"] = True
        payload["converted_node_count"] = len(wf_data)
    if library_models:
        payload["library_models"] = library_models

    if renderer.is_pretty():
        # Workflow-supplied strings (node ids, messages, enum/input values echoed
        # in messages) flow into rprint, which parses Rich markup. Escape them so a
        # crafted file can't inject markup to spoof/hide output (e.g. fake a green ✓).
        from rich.markup import escape

        # Name the object_info source in one dim line. A file path (and, in
        # principle, a hostname) can contain Rich-markup metacharacters, so
        # escape it — same reason the partner-node line below does.
        #
        # Branch on the same flags that built the payload, not on its "mode"
        # string: "file" is an offline sentinel that shares a key with the
        # routing targets, so a mode-string branch couples display to a value
        # the routing layer also owns.
        source = payload["object_info_source"]
        if input_path is not None:
            where_oi = escape(source["path"])
        elif is_local_fetch:
            where_oi = escape(f"http://{_bracket_host(source['host'])}:{source['port']}")
        elif decision.is_deployment:
            where_oi = escape(
                f"{decision.raw} (release {source.get('release_id') or 'none'}, {source.get('coverage')})"
            )
        else:
            where_oi = escape(source["mode"])
        rprint(f"[dim]object_info from {where_oi}[/dim]")
        for row in library_models:
            rprint(
                f"[dim]✓ node {escape(str(row['node_id']))}: {escape(str(row['value']))} "
                "is in your Comfy Cloud model library[/dim]"
            )
        if result["valid"]:
            if dep_catalog is not None and dep_catalog.coverage != "complete":
                rprint(
                    f"[yellow]⚠[/yellow] no preflight errors found ({len(wf_data)} nodes; "
                    f"Release catalogue coverage is {escape(str(dep_catalog.coverage))})"
                )
            else:
                rprint(f"[bold green]✓[/bold green] workflow is valid ({len(wf_data)} nodes)")
            for w in result["warnings"]:
                rprint(f"  [yellow]⚠[/yellow] {escape(str(w.get('message', '')))}")
        else:
            rprint(f"[bold red]✗[/bold red] {len(result['errors'])} error(s)")
            for e in result["errors"]:
                msg = str(e.get("message", ""))
                suggestions = e.get("suggestions", [])
                if suggestions:
                    msg += f" (did you mean: {', '.join(str(s) for s in suggestions[:3])}?)"
                rprint(f"  [red]•[/red] node {escape(str(e.get('node_id', '?')))}: {escape(msg)}")
                if e.get("library"):
                    rprint(f"    [dim]{escape(str(e['library']))}[/dim]")
            for w in result["warnings"]:
                rprint(f"  [yellow]⚠[/yellow] {escape(str(w.get('message', '')))}")
        if partner_nodes:
            rprint(
                f"[yellow]⚠ uses partner-API (paid) nodes that spend Comfy credits: "
                f"{', '.join(escape(n) for n in partner_nodes)}[/yellow]"
            )
    renderer.emit(
        payload,
        command=command,
        ok=result["valid"],
        error=_invalid_workflow_error(result, decision=decision, dep_catalog=dep_catalog),
    )

    if not result["valid"]:
        raise typer.Exit(code=1)


def _invalid_workflow_error(
    result: dict[str, Any],
    *,
    decision: Any = None,
    dep_catalog: Any = None,
) -> dict[str, Any] | None:
    """The error block a failed verdict carries, or ``None`` for a valid graph.

    ``data`` already holds every per-node error, but a consumer branches on
    ``error.code``, and this envelope carried ``error: null``.

    The hint is built from the errors themselves, as ``run.preflight`` does: the
    registered hint names the class_type case only, which is wrong advice for a
    shape mismatch.
    """
    if result["valid"]:
        return None
    errors = result["errors"]
    hint_parts = []
    for error in errors[:5]:
        line = f"node {error.get('node_id') or '?'}: {error.get('message', '')}"
        suggestions = error.get("suggestions") or []
        # An enum message already names its closest options ("— closest: …").
        if suggestions and "closest:" not in line:
            line += f" (did you mean: {', '.join(str(s) for s in suggestions)}?)"
        hint_parts.append(line)
    # The code is a registered catch-all raised for every verdict, so it alone
    # cannot tell a cycle from a missing input and a caller reading only
    # `error.code` diagnoses all of them as "unknown nodes". The distinct codes
    # go in the message, which carries no contract, in first-seen order.
    seen_codes = list(dict.fromkeys(str(e.get("code")) for e in errors if e.get("code")))
    summary = f"workflow has {len(errors)} validation error(s)"
    if seen_codes:
        summary += ": " + ", ".join(seen_codes[:5])
    details = _validate_error_details(
        {"errors": errors, "warnings": result["warnings"]},
        decision=decision,
        dep_catalog=dep_catalog,
    )
    return {
        "code": "workflow_unknown_nodes",
        "message": summary,
        "hint": "\n".join(hint_parts),
        "details": details,
    }


@app.command(
    "validate",
    help="Validate an API-format workflow without submitting. Checks class_types, input shapes, enum values, and edge wiring.",
)
@tracking.track_command("workflow")
def validate_cmd(
    workflow: Annotated[
        str,
        typer.Option(help="Path to the API-format workflow JSON file."),
    ],
    where: Annotated[
        str | None,
        typer.Option("--where", show_default=False, help="Routing target for object_info: 'local' or 'cloud'."),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(show_default=False, help="ComfyUI host (default 127.0.0.1)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(show_default=False, help="ComfyUI port (default 8188)."),
    ] = None,
    input_path: Annotated[
        str | None,
        typer.Option("--input", show_default=False, help="Path to a saved object_info JSON (offline mode)."),
    ] = None,
    full_options: Annotated[
        bool,
        typer.Option(
            "--full-options",
            help="List every option of a rejected enum value as `valid_options`. By default an error names the "
            "closest options and `option_count`, and carries the whole list only when it is short.",
        ),
    ] = False,
):
    validate_api_workflow(
        workflow,
        where=where,
        host=host,
        port=port,
        input_path=input_path,
        command="workflow validate",
        full_options=full_options,
    )


# ---------------------------------------------------------------------------
# compose / fragment — fragment-based workflow composition
# ---------------------------------------------------------------------------
# Implemented in workflow_fragments.py; mounted here so the surface stays
# under `comfy workflow`. compose is a single command; fragment is a sub-typer
# of inspectors (ls/show/validate).

from comfy_cli.command import workflow_fragments as _wfrag  # noqa: E402

app.command(
    "compose",
    help="Compose a YAML blueprint of fragments into a single API-format workflow.",
)(_wfrag.compose_cmd)
app.command(
    "decompose",
    help="Project a workflow (template or API JSON) into a reusable fragment — the inverse of compose.",
)(_wfrag.decompose_cmd)
app.add_typer(_wfrag.fragment_app, name="fragment")


# ---------------------------------------------------------------------------
# Structured, CRDT-ready edit primitives (add-node / connect / set-widget /
# delete). Implemented in workflow_edit.py; mounted here so the surface stays
# under `comfy workflow`. Each emits a replayable op in `data.op`.
# ---------------------------------------------------------------------------

from comfy_cli.command import workflow_edit as _wedit  # noqa: E402

app.command("define-subgraph", help="Create a subgraph definition; emits one define_subgraph op.")(
    _wedit.define_subgraph_cmd
)
app.command("insert-workflow", help="Insert a complete workflow; emits one insert_workflow op.")(
    _wedit.insert_workflow_cmd
)
app.command("add-node", help="Add a node to the graph; emits an add_node op.")(_wedit.add_node_cmd)
app.command("connect", help="Wire an output slot to an input slot; emits a connect op.")(_wedit.connect_cmd)
app.command("disconnect", help="Remove the link from an input slot; emits a disconnect op.")(_wedit.disconnect_cmd)
app.command("set-widget", help="Set a widget by name (`<id>.<widget>`); emits a set_widget op.")(_wedit.set_widget_cmd)
app.command(
    "set-node-field",
    help="Set or clear a durable node field (title/mode/flags.collapsed/flags.pinned); "
    "emits a set_node_field op (PROPOSED, op-vocabulary-v1 §1.8).",
)(_wedit.set_node_field_cmd)
app.command("delete-node", help="Delete a node and its links; emits a delete_node op.")(_wedit.delete_cmd)
app.command(
    "delete-nodes",
    help="Delete N nodes in one atomic write; emits one delete_node op per id (all-or-nothing).",
)(_wedit.delete_nodes_cmd)
app.command("clear", help="Remove every node, link, and group; emits one clear op.")(_wedit.clear_cmd)
app.command(
    "reset-doc",
    help="Reset the document to the empty baseline — nodes, ids AND replay history. Requires --confirm.",
)(_wedit.reset_doc_cmd)
app.command("ls-nodes", help="List nodes (id/type/title) in a workflow file.")(_wedit.ls_nodes_cmd)
app.command("apply", help="Apply a recipe / batch of edits in one pass; supports node aliases + --param.")(
    _wedit.apply_cmd
)
app.command("capture", help="Project a workflow into a reusable recipe (the op-batch that rebuilds it).")(
    _wedit.capture_cmd
)
app.command("foreach", help="Instantiate a recipe over N param-sets → N workflows (bulk generation).")(
    _wedit.foreach_cmd
)

# `comfy workflow check --where cloud`: can Comfy Cloud run this workflow as it is?
from comfy_cli.command import workflow_check as _wcheck  # noqa: E402

app.command(
    "check",
    help="Check whether Comfy Cloud runs a workflow as it is, with model remaps, or only with a build.",
)(_wcheck.check_cmd)

# `comfy workflow models`: which of a workflow's model files the local ComfyUI lacks, and where each goes.
from comfy_cli.command import workflow_models as _wmodels  # noqa: E402

app.command(
    "models",
    help="List the model files a workflow needs that the local ComfyUI lacks, with each one's folder and download link.",
)(_wmodels.models_cmd)
