"""``comfy workflow add-node/connect/set-widget/delete`` — structured,
CRDT-ready edit primitives for frontend-format ComfyUI workflows.

Each command mutates the workflow file in place (or ``--stdout``) AND emits a
replayable operation in the envelope's ``data.op``. The op is what a CRDT/merge
consumer (the cloud agent) applies; the file write is the single-writer local
path. Both come from the same ``comfy_cli.workflow_ops`` core, so a local edit
and a server-side merge stay in lock-step.

Node/link identity is leaderless (random ints with bit 40 set, below ``2**52``),
with collisions possible between random draws; widgets are addressed by name,
not array index. See ``workflow_ops``.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import stat
from pathlib import Path
from typing import Annotated, Any

import typer

from comfy_cli import layout_quality, node_address, tracking, workflow_ops
from comfy_cli.command.workflow import (
    _atomic_write_text,
    _get_graph,
    _load_workflow_or_fail,
    _parse_value,
)
from comfy_cli.output import get_renderer, rprint
from comfy_cli.output.sanitize import sanitize_markup

# Shared option aliases — the edit commands (add-node/set-widget/connect/
# delete-node/capture/apply/foreach) all take the same catalog + CRDT-stamping
# options. Declaring each once here means a help string or default can't drift
# between the 7 near-identical signatures.
ActorOpt = Annotated[str, typer.Option("--actor", help="Op author id (for CRDT stamping).")]
BaseVersionOpt = Annotated[int, typer.Option("--base-version", help="Draft version this edit is based on.")]
StdoutOpt = Annotated[
    bool,
    typer.Option(
        "--stdout/--in-place",
        show_default=False,
        help="Return the result instead of writing back to <file>: `data.workflow_json` in the "
        "envelope under --json, or the raw workflow on stdout with --no-json. Redirecting "
        "stdout selects JSON mode, so `--stdout > new.json` needs --no-json to get a raw workflow.",
    ),
]
InputOpt = Annotated[str | None, typer.Option("--input", show_default=False)]
HostOpt = Annotated[str | None, typer.Option(show_default=False)]
PortOpt = Annotated[int | None, typer.Option(show_default=False)]
WhereOpt = Annotated[str | None, typer.Option("--where", show_default=False, help="Catalog target: local | cloud.")]
_MAX_DEFINITION_BYTES = 16 * 1024 * 1024

# Dynamic catalog findings promoted to envelope error codes. The literal-code
# manifest is also what the registry contract test discovers.
TYPED_FINDING_ERROR_MANIFEST = (
    {"code": "unknown_enum_value"},
    {"code": "no_options_available"},
    {"code": "below_min"},
    {"code": "above_max"},
)
TYPED_FINDING_ERROR_CODES = frozenset(item["code"] for item in TYPED_FINDING_ERROR_MANIFEST)


def _json_safe_evidence(value: Any) -> Any:
    """Make finding evidence strict-JSON-safe without losing the operand."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_evidence(item) for item in value]
    return value


def _with_cause(e: Exception, details: dict | None) -> dict | None:
    """``details`` plus ``errors[].code`` when ``e`` carries a refusal cause."""
    cause = getattr(e, "cause", None)
    if isinstance(cause, str) and cause:
        return {**(details or {}), "errors": [{"code": cause}]}
    return details


def _emit_edit_error(
    renderer,
    e: ValueError,
    *,
    hint: str,
    message_prefix: str = "",
    extra_details: dict[str, Any] | None = None,
) -> None:
    """Emit an edit failure, preferring the typed form when one is available.

    A :class:`workflow_ops.FatalFindingError` carries the catalog finding, so
    the envelope can name the offending ``value``, ``field``, ``valid_options``
    and ``did_you_mean`` as DETAILS rather than burying them in prose a caller
    has to regex. Any other ValueError keeps the previous shape.
    """
    if isinstance(e, node_address.AmbiguousNodeAddress):
        # Not a value problem: the TARGET is undecidable, so the remediation is
        # about the address, not about `print`/`slots` output.
        details = dict(e.details)
        if extra_details:
            details.update(_json_safe_evidence(extra_details))
        renderer.error(
            code=e.code,
            message=f"{message_prefix}{e}",
            hint="rename one of the two nodes in the ComfyUI editor, or address the interior node from a host "
            "whose id does not collide — `comfy workflow ls-nodes <file>` lists both",
            details=details,
        )
        return
    if isinstance(e, workflow_ops.FatalFindingError):
        f = e.finding
        code = str(f.get("code") or "workflow_edit_invalid")
        if code not in TYPED_FINDING_ERROR_CODES:
            code = "workflow_edit_invalid"
        if code == "no_options_available":
            finding_hint = "install the required option or select a catalog that provides one"
        elif f.get("best_match") is not None:
            # One option shares the rejected value's leading token (the ratio
            # in '16:9 (Landscape)'): lead with it rather than a flat list.
            finding_hint = f"use {f['best_match']!r} — the only option with the same leading token; {hint}"
        elif f.get("did_you_mean"):
            finding_hint = f"did you mean: {', '.join(str(v) for v in f['did_you_mean'])}? {hint}"
        else:
            finding_hint = hint
        if f.get("library"):
            # What the workspace's Comfy Cloud model library said about a refused model value.
            finding_hint = f"{f['library']}; {finding_hint}"
        details = {k: _json_safe_evidence(v) for k, v in f.items() if k != "message"}
        if extra_details:
            details.update(_json_safe_evidence(extra_details))
        renderer.error(
            code=code,
            message=f"{message_prefix}{f.get('message', str(e))}",
            hint=finding_hint,
            details=details,
        )
        return
    # A refusal with a known cause names it as a per-error record; the
    # umbrella code stays workflow_edit_invalid so repeat detection keyed on
    # it is unchanged.
    details = _with_cause(e, None)
    renderer.error(code="workflow_edit_invalid", message=str(e), hint=hint, details=details)


def _split_addr(addr: str, renderer) -> tuple[Any, str]:
    """Split ``<node_id>.<name>`` → (node_id, name). node_id is int when numeric."""
    if "." not in addr:
        renderer.error(
            code="workflow_edit_invalid",
            message=f"expected `<node_id>.<name>`, got {addr!r}",
            hint="example: `3.steps` — run `comfy workflow print <file>` to see every node, edge and widget "
            "value with its id in one read",
        )
        raise typer.Exit(code=1)
    node_str, _, name = addr.partition(".")
    node_str = node_str.strip()
    node_id: Any = int(node_str) if node_str.lstrip("-").isdigit() else node_str
    return node_id, name.strip()


def _warning_text(w: Any) -> str:
    """Render one warning for a Rich sink — escaped, because the text is untrusted.

    A warning message is composed around values the workflow file chose: a
    canvas group's ``title``, a node's ``type``. Those are free-form text from
    a document a user downloaded, and ``repr()`` does not escape ``[``/``]``, so
    the message reaches Rich with whatever markup the title contained. A group
    titled ``[/yellow]`` raises ``MarkupError`` — the warning that exists to
    report a dropped group would instead crash the command, after ``--out`` has
    already been written. ``[link=...]`` plants a live OSC-8 hyperlink, and a
    workaday title like ``[w/ controlnet]`` is silently swallowed as an unknown
    tag.

    Escaping here rather than at the ``capture_recipe`` call site keeps the
    warning dicts in ``data.warnings`` byte-identical for JSON consumers — per
    ``output.sanitize``, the escape belongs on the pretty path only.
    """
    return sanitize_markup(w.get("message", w) if isinstance(w, dict) else w)


def _finish(renderer, p, workflow: dict, op: dict, base_version: int, stdout: bool, command: str) -> None:
    """Serialize the mutated workflow (file or stdout) and emit the op envelope.

    ``--stdout`` follows the contract ``set-slot`` established (docs/json-output.md):
    in human mode stdout is a pipe target and must hold EXACTLY the workflow —
    the ``✓`` success line would land inside a ``> new.json`` redirect, so it is
    suppressed and warnings go to stderr. In JSON mode stdout is reserved for
    the envelope, so the document rides in ``data.workflow_json`` instead — a
    bare workflow object is not an ``envelope/1`` and machine callers reject it.
    """
    workflow_ops.strip_internal(workflow)
    serialized = json.dumps(workflow, indent=2)
    if stdout and renderer.is_pretty():
        import sys

        sys.stdout.write(serialized)
        sys.stdout.write("\n")
        sys.stdout.flush()
        for w in op.get("warnings") or []:
            renderer.stderr_console().print(f"[yellow]warning:[/yellow] {_warning_text(w)}")
        return
    wrote: str | None = None
    if not stdout:
        _atomic_write_text(p, serialized)
        wrote = str(p)
    payload = {
        "workflow": str(p),
        "op": op,
        "base_version": base_version,
        "version": base_version + 1,
        "wrote": wrote,
    }
    if stdout:
        payload["out"] = "stdout"
        payload["workflow_json"] = workflow
    if op.get("warnings"):
        payload["warnings"] = op["warnings"]
    if renderer.is_pretty():
        rprint(f"[bold green]✓[/bold green] {op['op']} → [dim]{p}[/dim]")
    renderer.emit(payload, command=command, changed=not stdout)


def _emit_op(renderer, p: Path, op: dict, base_version: int, command: str) -> None:
    """Emit an op without applying it or writing the source workflow."""
    payload = {"workflow": str(p), "op": op, "base_version": base_version, "wrote": None}
    if renderer.is_pretty():
        rprint(f"[bold green]✓[/bold green] {op['op']} emitted for [dim]{p}[/dim]")
    renderer.emit(payload, command=command, changed=False)


def _check_edit_where(where: str | None, *, command: str) -> None:
    from comfy_cli import where as where_module

    global_flag = where_module.get_global_flag()
    if where is None and global_flag is None:
        return
    try:
        decision = where_module.resolve(
            flag=where,
            global_flag=global_flag,
            env={},
            project_value=None,
        )
    except ValueError as e:
        raise where_module.where_error_exit(e, command=command, supported=("local", "cloud")) from e
    if decision.is_deployment:
        # Clear and reset discard the document and need no schema lookup.
        where_module.attach_deployment_target_fields(get_renderer().deployment_receipt, decision=decision)


def _graph_or_exit(input_path, host, port, renderer, where=None):
    from comfy_cli.command.workflow import _deployment_edit_graph

    graph = _deployment_edit_graph(where, input_path=input_path, host=host, port=port, command=renderer.command or "")
    if graph is not None:
        return graph
    return _get_graph(input_path, host, port, where=where)


def _cloud_own_models(input_path: str | None, where: str | None):
    """The workspace's Comfy Cloud model library when the edit validates against
    Cloud's live catalog, else ``None``. Cloud's ``object_info`` never lists a
    workspace's uploads, yet Cloud runs them (see :mod:`comfy_cli.cloud_own_models`).
    An offline catalog (``--input`` or ``COMFY_OBJECT_INFO_FILE``) has no
    workspace to ask."""
    from comfy_cli import cloud_own_models

    if cloud_own_models.offline_catalog(input_path):
        return None
    from comfy_cli import where as where_module

    decision = where_module.resolve_default_or_exit(where)
    if decision.is_deployment:
        from comfy_cli.command.workflow import _validate_own_models
        from comfy_cli.cql.loader import last_deployment_catalog

        return _validate_own_models(decision, input_path=input_path, dep_catalog=last_deployment_catalog())
    if decision.target is not where_module.WhereTarget.CLOUD:
        return None
    return cloud_own_models.for_cloud()


def _admitting_own_models(graph, own, edit):
    """Run ``edit()``; when the catalog refuses a model value the workspace's
    Comfy Cloud library holds, admit the value into that input's options and run
    it again. Any other refusal propagates, with what the library said about the
    value added to the finding as ``library``."""
    from comfy_cli.cloud_own_models import ADMITTABLE_CODES, admit, note_for, use_own_models

    admitted: set[tuple[str, str, str]] = set()
    with use_own_models(own):
        while True:
            try:
                return edit()
            except workflow_ops.FatalFindingError as e:
                value = e.finding.get("value")
                key = (str(e.class_type), str(e.input_name), repr(value))
                if (
                    own is None
                    or e.finding.get("code") not in ADMITTABLE_CODES
                    or e.class_type is None
                    or key in admitted
                ):
                    raise
                if not admit(graph, e.class_type, e.input_name, value, own):
                    note = note_for(graph, e.class_type, e.input_name, value, own)
                    if note:
                        e.finding["library"] = note
                    raise
                admitted.add(key)


# ---------------------------------------------------------------------------
# define-subgraph
# ---------------------------------------------------------------------------


def _read_subgraph_definition(path: Path):
    """Read a bounded regular JSON file without blocking on devices or FIFOs."""
    file_stat = path.stat()
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError("subgraph definition must be a regular file")
    if file_stat.st_size > _MAX_DEFINITION_BYTES:
        raise ValueError(f"subgraph definition is too large (maximum {_MAX_DEFINITION_BYTES} bytes)")
    try:
        with path.open("rb") as definition_file:
            raw = definition_file.read(_MAX_DEFINITION_BYTES + 1)
        if len(raw) > _MAX_DEFINITION_BYTES:
            raise ValueError(f"subgraph definition is too large (maximum {_MAX_DEFINITION_BYTES} bytes)")
        return json.loads(raw.decode("utf-8"))
    except (RecursionError, MemoryError) as error:
        raise ValueError("subgraph definition is too deeply nested or too large") from error


@tracking.track_command("workflow")
def define_subgraph_cmd(
    file: Annotated[str, typer.Argument(help="Source frontend-format workflow JSON; emit-only, file is not modified.")],
    definition_file: Annotated[str, typer.Argument(help="Serializable subgraph definition JSON.")],
    subgraph_id: Annotated[str | None, typer.Option("--id", show_default=False)] = None,
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
):
    """Create one subgraph definition and emit one ``define_subgraph`` op."""
    renderer = get_renderer()
    renderer.command = "workflow define-subgraph"
    p, workflow = _load_workflow_or_fail(renderer, file)
    try:
        definition_path = Path(definition_file).expanduser()
        definition = _read_subgraph_definition(definition_path)
        _, op = workflow_ops.define_subgraph(
            workflow,
            definition,
            subgraph_id=subgraph_id,
            actor=actor,
            base_version=base_version,
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError, MemoryError) as e:
        _emit_edit_error(renderer, e, hint="provide a serializable subgraph definition JSON object")
        raise typer.Exit(code=1) from e
    _emit_op(renderer, p, op, base_version, "workflow define-subgraph")


# ---------------------------------------------------------------------------
# add-node
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def insert_workflow_cmd(
    file: Annotated[str, typer.Argument(help="Source frontend-format workflow JSON; emit-only, file is not modified.")],
    template: Annotated[str, typer.Argument(help="Frontend-format workflow JSON to insert, or '-' for stdin.")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
):
    """Insert a workflow template and emit one atomic ``insert_workflow`` op."""
    renderer = get_renderer()
    renderer.command = "workflow insert-workflow"
    p, workflow = _load_workflow_or_fail(renderer, file)
    try:
        if template == "-":
            import sys

            raw = sys.stdin.read()
        else:
            raw = Path(template).expanduser().read_text(encoding="utf-8")
        inserted = json.loads(raw)
        if not isinstance(inserted, dict):
            raise ValueError("template must be a JSON object")
        _, op = workflow_ops.insert_workflow(workflow, inserted, actor=actor, base_version=base_version)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
        _emit_edit_error(renderer, e, hint="provide a frontend-format workflow template JSON file")
        raise typer.Exit(code=1) from e
    _emit_op(renderer, p, op, base_version, "workflow insert-workflow")


@tracking.track_command("workflow")
def add_node_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    class_type: Annotated[str, typer.Argument(help="Node class_type, e.g. KSampler.")],
    at: Annotated[
        str | None,
        typer.Option("--at", show_default=False, help="Canvas position 'x,y' for the new node."),
    ] = None,
    title: Annotated[
        str | None,
        typer.Option("--title", show_default=False, help="Custom display title for the new node."),
    ] = None,
    allow_deprecated: Annotated[
        bool,
        typer.Option(
            "--allow-deprecated", show_default=False, help="Add the node even though the catalog marks it deprecated."
        ),
    ] = False,
    text: Annotated[
        str | None,
        typer.Option(
            "--text",
            show_default=False,
            help="Body text for a Note / MarkdownNote (annotation nodes; no catalog entry). Invalid for other classes.",
        ),
    ] = None,
    path: Annotated[
        str | None,
        typer.Option(
            "--path",
            show_default=False,
            help="Add the node inside this subgraph instance, e.g. 90 (nested: 70:5). Default: top level.",
        ),
    ] = None,
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    renderer = get_renderer()
    renderer.command = "workflow add-node"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    pos = None
    if at:
        parts = [s.strip() for s in at.split(",")]
        if len(parts) != 2:
            renderer.error(code="workflow_edit_invalid", message=f"--at must be 'x,y', got {at!r}")
            raise typer.Exit(code=1)
        try:
            pos = [float(x) for x in parts]
        except ValueError as e:
            renderer.error(code="workflow_edit_invalid", message=f"--at must be 'x,y': {e}")
            raise typer.Exit(code=1) from e
    try:
        workflow, op = workflow_ops.add_node(
            workflow,
            graph,
            class_type,
            pos=pos,
            title=title,
            actor=actor,
            base_version=base_version,
            allow_deprecated=allow_deprecated,
            text=text,
            path=path,
        )
    except workflow_ops.DeprecatedNodeType as e:
        renderer.error(
            code=e.code,
            message=str(e),
            hint=e.hint,
            details={"requested": e.class_type, "replacement": e.replacement},
        )
        raise typer.Exit(code=1) from e
    except workflow_ops.UnknownNodeType as e:
        # Same envelope shape as `nodes show` so a caller can self-correct from
        # the error alone. (The old hint pointed at `comfy nodes types`, which
        # lists connection types — MODEL/LATENT/IMAGE — not class_types.)
        if e.ui_only:
            hint = (
                "use a real node class; to annotate the graph, add a `Note` or `MarkdownNote` with --text "
                "(the only UI-only classes this surface can mint)"
            )
        elif e.subgraph_id:
            hint = (
                "reuse the exact definition id from `comfy workflow ls-nodes <file>` only in the workflow that "
                "already contains that definition and an instance, or pick a node class with `comfy nodes search <text>`"
            )
        elif e.close_matches:
            hint = f"did you mean: {', '.join(e.close_matches)}?"
        else:
            hint = "run `comfy nodes search <text>` to find the class_type"
        renderer.error(
            code="node_not_found",
            message=str(e),
            hint=hint,
            details={
                "requested": e.class_type,
                "close_matches": e.close_matches,
                "ui_only": e.ui_only,
                "subgraph_instance_id": e.subgraph_id,
            },
        )
        raise typer.Exit(code=1) from e
    except ValueError as e:
        _emit_edit_error(
            renderer,
            e,
            hint="run `comfy workflow print <file>` to see every node, edge and widget value with its id in one "
            "read (`comfy workflow slots <file>` for exact widget addresses)",
        )
        raise typer.Exit(code=1) from e
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow add-node")


# ---------------------------------------------------------------------------
# set-widget
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def set_widget_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    addr: Annotated[str, typer.Argument(help="Widget address `<node_id>.<widget_name>`.")],
    value: Annotated[str, typer.Argument(help="New value (parsed as JSON, else literal string).")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    renderer = get_renderer()
    renderer.command = "workflow set-widget"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    node_id, widget = _split_addr(addr, renderer)
    # Subgraph addresses — a promoted input on a subgraph instance (flat
    # ``57.text``, exactly what `slots` advertises) or an interior node (nested
    # ``57:27.text``) — are resolved inside ``workflow_ops.set_widget`` against
    # the same CQL resolver `slots` uses, and emit a replayable op that writes
    # back into the subgraph definition.
    own_models = _cloud_own_models(input_path, where)
    try:
        workflow, op = _admitting_own_models(
            graph,
            own_models,
            lambda: workflow_ops.set_widget(
                workflow, graph, node_id, widget, _parse_value(value), actor=actor, base_version=base_version
            ),
        )
    except workflow_ops.NoteTextNotWritable as e:
        _emit_edit_error(renderer, e, hint=e.hint)
        raise typer.Exit(code=1) from e
    except ValueError as e:
        _emit_edit_error(
            renderer,
            e,
            hint="run `comfy workflow print <file>` to see every node, edge and widget value with its id in one "
            "read (`comfy workflow slots <file>` for exact widget addresses)",
        )
        raise typer.Exit(code=1) from e
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow set-widget")


# ---------------------------------------------------------------------------
# set-node-field (PROPOSED, op-vocabulary-v1 amendment v1.6 — not yet ratified)
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def set_node_field_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    node: Annotated[str, typer.Argument(help="Node id.")],
    field: Annotated[
        str,
        typer.Argument(help="Field: `title`, `mode`, `flags.collapsed` or `flags.pinned`."),
    ],
    value: Annotated[
        str | None,
        typer.Argument(
            show_default=False,
            help="New value (parsed as JSON, else literal string). Omit and pass --clear to clear the field.",
        ),
    ] = None,
    clear: Annotated[
        bool,
        typer.Option("--clear", show_default=False, help="Clear the field back to absent."),
    ] = False,
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
):
    """Set, or clear, one durable node field; emits a ``set_node_field`` op.

    PROPOSED: ``set_node_field`` is not yet part of the ratified
    docs/op-vocabulary-v1.md contract — see that document's §1.8. It
    supersedes the withdrawn, title-only ``set_title`` proposal and mirrors
    comfy-multi-player#235's merged ``set_node_field`` CRDT op.
    """
    renderer = get_renderer()
    renderer.command = "workflow set-node-field"
    if clear == (value is not None):
        renderer.error(
            code="workflow_edit_invalid",
            message="pass exactly one of VALUE or --clear",
            hint='`comfy workflow set-node-field <file> <node_id> <field> "value"` or '
            "`comfy workflow set-node-field <file> <node_id> <field> --clear`",
        )
        raise typer.Exit(code=1)
    p, workflow = _load_workflow_or_fail(renderer, file)
    # No catalog is needed to write these fields (unlike set-widget): none of
    # `title`/`mode`/`flags.collapsed`/`flags.pinned` is a catalogued widget.
    node_id: Any = int(node) if node.lstrip("-").isdigit() else node
    try:
        workflow, op = workflow_ops.set_node_field(
            workflow, node_id, field, None if clear else _parse_value(value), actor=actor, base_version=base_version
        )
    except ValueError as e:
        _emit_edit_error(
            renderer,
            e,
            hint="run `comfy workflow print <file>` to see every node, edge and widget value with its id in one read",
        )
        raise typer.Exit(code=1) from e
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow set-node-field")


# ---------------------------------------------------------------------------
# connect
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def connect_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    source: Annotated[str, typer.Argument(help="Source `<node_id>.<output_slot>` (slot name or index).")],
    target: Annotated[str, typer.Argument(help="Target `<node_id>.<input_slot>` (slot name or index).")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    renderer = get_renderer()
    renderer.command = "workflow connect"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    from_node, from_slot = _split_addr(source, renderer)
    to_node, to_slot = _split_addr(target, renderer)
    try:
        workflow, op = workflow_ops.connect(
            workflow, graph, from_node, from_slot, to_node, to_slot, actor=actor, base_version=base_version
        )
    except ValueError as e:
        _emit_edit_error(
            renderer,
            e,
            hint="run `comfy workflow print <file>` to see every node, edge and widget value with its id in one "
            "read (`comfy workflow slots <file>` for exact widget addresses)",
        )
        raise typer.Exit(code=1) from e
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow connect")


# ---------------------------------------------------------------------------
# disconnect
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def disconnect_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    target: Annotated[str, typer.Argument(help="Target `<node_id>.<input_slot>` (slot name or index).")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    renderer = get_renderer()
    renderer.command = "workflow disconnect"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    to_node, to_slot = _split_addr(target, renderer)
    try:
        workflow, op = workflow_ops.disconnect(
            workflow, graph, to_node, to_slot, actor=actor, base_version=base_version
        )
    except ValueError as e:
        _emit_edit_error(
            renderer,
            e,
            hint="run `comfy workflow print <file>` to inspect current links and input addresses",
        )
        raise typer.Exit(code=1) from e
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow disconnect")


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def delete_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    node: Annotated[str, typer.Argument(help="Node id or interior execution ID to delete (for example 70:22).")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    renderer = get_renderer()
    renderer.command = "workflow delete-node"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    node_id: Any = int(node) if node.lstrip("-").isdigit() else node
    try:
        workflow, op = workflow_ops.delete_node(workflow, graph, node_id, actor=actor, base_version=base_version)
    except ValueError as e:
        _emit_edit_error(
            renderer,
            e,
            hint="run `comfy workflow print <file>` to see every node, edge and widget value with its id in one "
            "read (`comfy workflow slots <file>` for exact widget addresses)",
        )
        raise typer.Exit(code=1) from e
    # `workflow delete-node`, matching renderer.command above and the error path.
    # `workflow delete` is the unrelated cloud/local CRUD verb (workflow.py).
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow delete-node")


# ---------------------------------------------------------------------------
# delete-nodes — batch delete: N ids, ONE atomic write
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def delete_nodes_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    nodes: Annotated[list[str], typer.Argument(help="Node ids or interior execution IDs to delete (one or more).")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    """Delete N nodes in one pass: one file load, one catalog load, ONE atomic
    write, and one frozen ``delete_node`` op per id (via
    ``workflow_ops.delete_node`` — no new op kind). Any invalid id fails the
    whole batch atomically: the file is left byte-identical.
    """
    renderer = get_renderer()
    renderer.command = "workflow delete-nodes"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    # Snapshot the inventory BEFORE any delete mutates the in-memory graph: on
    # failure nothing is written, so a mid-batch "nodes in this workflow" hint
    # must describe the graph as it still stands on disk (the same pre-batch
    # re-hinting `apply` does — advertising already-discarded state is exactly
    # the phantom-id failure mode the batch surfaces were bitten by).
    pre_batch_hint = workflow_ops._available_nodes_hint(workflow)
    ops: list[dict] = []
    try:
        targets = [int(raw) if raw.lstrip("-").isdigit() else raw for raw in map(str.strip, nodes)]
        targets = workflow_ops.preflight_targets(workflow, graph, *targets)
        for node_id in targets:
            workflow, op = workflow_ops.delete_resolved_node(
                workflow, graph, node_id, actor=actor, base_version=base_version
            )
            ops.append(op)
    except node_address.AmbiguousNodeAddress as e:
        _emit_edit_error(renderer, e, hint="", message_prefix="batch failed: ")
        raise typer.Exit(code=1) from e
    except ValueError as e:
        renderer.error(
            code="workflow_edit_invalid",
            message=f"batch failed: {workflow_ops._rehint_discarded_batch(e, pre_batch_hint)}",
            hint="run `comfy workflow print <file>` to see every node, edge and widget value with its id in one "
            "read — the ids you used do not match the live graph; the file was not modified",
        )
        raise typer.Exit(code=1) from e

    workflow_ops.strip_internal(workflow)
    serialized = json.dumps(workflow, indent=2)
    # --stdout: same contract as _finish — human mode gets exactly the raw
    # workflow (success line suppressed); JSON mode keeps stdout for the
    # envelope and the document rides in data.workflow_json.
    if stdout and renderer.is_pretty():
        import sys

        sys.stdout.write(serialized + "\n")
        sys.stdout.flush()
        return
    wrote: str | None = None
    if not stdout:
        _atomic_write_text(p, serialized)
        wrote = str(p)
    payload = {
        "workflow": str(p),
        "count": len(ops),
        "ops": ops,
        "base_version": base_version,
        "version": base_version + len(ops),
        "wrote": wrote,
    }
    if stdout:
        payload["out"] = "stdout"
        payload["workflow_json"] = workflow
    if renderer.is_pretty():
        rprint(f"[bold green]✓[/bold green] deleted {len(ops)} node(s) → [dim]{p}[/dim]")
    renderer.emit(payload, command="workflow delete-nodes", changed=not stdout)


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


def _load_clearable_workflow_or_fail(renderer, path: str) -> tuple[Path, dict[str, Any]]:
    """Load a workflow file for an operation that DISCARDS its content.

    Every edit command reads through ``_load_workflow_or_fail`` and refuses an
    API-format document (``workflow_not_frontend_format``), because slot
    addressing needs ``nodes[]``/``links[]``. ``clear`` and ``reset-doc`` do
    not: the result is the empty frontend document either way. Gating them on
    the format of what is being thrown away could lock a tab — a
    ``generate --emit-workflow`` API-format draft could then be neither edited
    NOR cleared, leaving the caller nothing to do but abandon the tab.

    An API-format file is replaced by the empty frontend baseline (the same
    shape ``foreach`` mints a fresh document from) so the op applies to a
    frontend document and the file is editable afterwards. A JSON value that is
    a workflow in neither format still fails as before.
    """
    from comfy_cli.command.workflow import _is_frontend_format
    from comfy_cli.workflow_to_api import is_api_format

    p = Path(path).expanduser()
    if not p.is_file():
        renderer.error(code="workflow_not_found", message=f"Workflow file not found: {path}", hint="check the path")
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
    if _is_frontend_format(data):
        return p, data
    if is_api_format(data):
        return p, {"nodes": [], "links": [], "groups": [], "last_node_id": 0, "last_link_id": 0}
    renderer.error(
        code="workflow_not_frontend_format",
        message="`comfy workflow` requires a workflow document (frontend `nodes[]`/`links[]`, or API format).",
        hint="in ComfyUI, use `File > Save (As)` to export the editing format",
        details={"path": str(p)},
    )
    raise typer.Exit(code=1)


@tracking.track_command("workflow")
def clear_cmd(
    file: Annotated[str, typer.Argument(help="Workflow JSON (frontend or API format — the content is discarded).")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    where: WhereOpt = None,  # accepted for caller uniformity; clear needs no catalog
):
    renderer = get_renderer()
    renderer.command = "workflow clear"
    _check_edit_where(where, command="workflow clear")
    p, workflow = _load_clearable_workflow_or_fail(renderer, file)
    workflow, op = workflow_ops.clear(workflow, actor=actor, base_version=base_version)
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow clear")


# ---------------------------------------------------------------------------
# reset-doc — the guarded document reset (op-vocabulary-v1 §1.6)
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def reset_doc_cmd(
    file: Annotated[str, typer.Argument(help="Workflow JSON (frontend or API format — the content is discarded).")],
    confirm: Annotated[
        bool,
        typer.Option(
            "--confirm",
            help="REQUIRED. Without it the command fails closed and writes nothing.",
        ),
    ] = False,
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    where: WhereOpt = None,  # accepted for caller uniformity; reset needs no catalog
):
    """Reset the document to the empty baseline — nodes, links, groups, ids AND
    the applied-op history.

    Guarded, unlike every other edit command, because it is the only one whose
    effect no later op can undo: it is a history barrier, so ops minted against
    a pre-reset base_version do not replay across it. The check runs BEFORE the
    file is read, so an unconfirmed call cannot even fail halfway.
    """
    renderer = get_renderer()
    renderer.command = "workflow reset-doc"
    _check_edit_where(where, command="workflow reset-doc")
    if not confirm:
        renderer.error(
            code="workflow_reset_doc_unconfirmed",
            message=(
                "`workflow reset-doc` erases every node AND the document's replay history; "
                "it requires an explicit --confirm. Nothing was written."
            ),
            hint=(
                "re-run with --confirm if that is really what you want — otherwise "
                "`comfy workflow clear <file>` empties the graph while keeping the document's history"
            ),
        )
        raise typer.Exit(code=1)
    p, workflow = _load_clearable_workflow_or_fail(renderer, file)
    workflow, op = workflow_ops.reset_doc(workflow, actor=actor, base_version=base_version)
    _finish(renderer, p, workflow, op, base_version, stdout, "workflow reset-doc")


# ---------------------------------------------------------------------------
# Litegraph node modes worth surfacing on ls-nodes. 0 (always) and 1 (on-event)
# are normal execution and are deliberately unlabeled. Mirrors workflow_to_api's
# _MODE_MUTED / _MODE_BYPASS.
_MODE_LABELS = {2: "mute", 4: "bypass"}

# Ceiling on the interior rows one `ls-nodes` will emit. The depth cap plus the
# per-path `seen_defs` set bound *cycles* and *linear* nesting, but neither
# bounds a BRANCHING acyclic definition graph: 32 distinct definitions that each
# hold two instances of the next never repeat a definition on any path and never
# exceed the depth cap, yet expand a few-KB file into ~2**32 rows (measured: 12
# such levels already yield 8189). Every row is accumulated in memory, then
# serialized to JSON and rendered, so the depth cap alone is not a work bound.
# Real graphs are nowhere near this — the largest subgraph-heavy workflows run
# to low hundreds of interior nodes — but this is an output ceiling, not a
# verdict on the file: a legitimately huge graph reaches it the same way a
# corrupt or hostile one does, and `subgraph_truncated` tells the consumer only
# that the listing is short.
_MAX_SUBGRAPH_INTERIOR_ROWS = 10_000


def _mode_label(node: dict) -> str | None:
    """The ``mute``/``bypass`` label for a node, or None when it executes.

    ``_MODE_LABELS.get`` HASHES its argument, so a node serialized with
    ``"mode": []`` or ``{}`` would raise ``TypeError: unhashable type`` and abort
    the command with a traceback instead of an error envelope. Litegraph modes
    are ints (2 = mute, 4 = bypass), but a JSON file may write them as the
    integral floats ``2.0`` / ``4.0`` — those must still hash to the int keys
    (``4 == 4.0``) the way the previous inline check did. ``bool`` is an int
    subclass but matches neither 2 nor 4, so it falls through to None like any
    other non-mode value.
    """
    mode = node.get("mode")
    if isinstance(mode, bool) or not isinstance(mode, (int, float)):
        return None
    return _MODE_LABELS.get(mode)


def _node_title(node: dict) -> Any:
    """A node's display title, falling back to its S&R name.

    ``properties`` is a dict in every ComfyUI save, but ls-nodes reads an
    ARBITRARY file: a truthy non-dict (``"properties": ["a"]``) survives an
    ``or {}`` guard and then raises ``AttributeError`` on ``.get``. Returned
    verbatim rather than coerced — see the schema note on `title`.
    """
    props = node.get("properties")
    return node.get("title") or (props.get("Node name for S&R") if isinstance(props, dict) else None)


# ls-nodes — recover node ids/types (so an agent can address minted nodes)
# ---------------------------------------------------------------------------


def _subgraph_interior_rows(workflow: dict) -> tuple[list[dict], bool]:
    """Rows for the nodes INSIDE every live subgraph instance, flattened.

    ``workflow["nodes"]`` only carries the top level: a subgraph instance is a
    single opaque node whose ``type`` is its definition's UUID, and the nodes it
    actually executes live under ``definitions.subgraphs[].nodes``. Those
    interiors are the ones ``workflow_to_api`` expands and then drops when they
    are muted/bypassed — so without this a reader sees a graph that silently
    runs without a node, with nothing in ``ls-nodes`` to explain it.

    Addresses match ``comfy workflow slots`` exactly (``<instance>:<interior>``,
    nesting with ``:``), so a path from here is directly usable as a slot
    address prefix. Emitted under the sibling ``subgraph_nodes`` key, never
    appended to ``nodes`` — consumers render ``nodes[]`` verbatim and pin it.

    Returns ``(rows, truncated)``; ``truncated`` is True when the walk stopped at
    ``_MAX_SUBGRAPH_INTERIOR_ROWS`` and the listing is therefore incomplete.

    Every container is shape-checked before use. ls-nodes reads an ARBITRARY
    file — it is the one workflow command with no catalog and no validation gate
    in front of it — so a corrupt document must yield an error envelope or a
    short listing, never a traceback.
    """
    from comfy_cli.cql.engine import _MAX_SUBGRAPH_DEPTH, _SUBGRAPH_PATH_SEP, _subgraph_defs_by_id

    # `_subgraph_defs_by_id` assumes `definitions` is a dict whose `subgraphs` is
    # a list (true of every ComfyUI save). Hand it `"definitions": 5` and it
    # raises AttributeError; `"subgraphs": 5`, TypeError. Screen both here rather
    # than in cql.engine, so this stays a change to ls-nodes' own contract.
    defs = workflow.get("definitions")
    if not isinstance(defs, dict) or not isinstance(defs.get("subgraphs"), list):
        return [], False
    defs_by_id = _subgraph_defs_by_id(workflow)
    if not defs_by_id:
        return [], False
    interior: list[dict] = []
    truncated = False

    def _def_for(node: dict) -> dict | None:
        """The subgraph definition a node instantiates, or None for a plain node.

        Every key in ``defs_by_id`` is a non-empty ``str``, so a node whose
        ``type`` is missing or non-string can never be an instance — and looking
        one up unguarded would either coerce ``None`` into the matchable string
        ``"None"`` or raise ``TypeError`` on an unhashable (list/dict) ``type``.
        """
        node_type = node.get("type")
        return defs_by_id.get(node_type) if isinstance(node_type, str) else None

    def walk(nodes: Any, prefix: str, instance: str, depth: int, seen_defs: frozenset[int]) -> None:
        nonlocal truncated
        # Same depth cap the slot walker uses (cql.engine), for the same reason:
        # a hand-written or corrupt document can nest subgraphs pathologically.
        if depth > _MAX_SUBGRAPH_DEPTH:
            return
        # A definition's `nodes` is a list in every save; `"nodes": 1` survives
        # `or []` (it is truthy) and then raises TypeError on iteration.
        if not isinstance(nodes, list):
            return
        for n in nodes:
            if not isinstance(n, dict):
                continue
            # Checked AFTER the shape filter: `subgraph_truncated` promises a
            # REPORTABLE row was omitted, and a malformed entry would never have
            # produced one. Testing first would flag a listing as short because
            # the tail of the document was junk we drop either way.
            if len(interior) >= _MAX_SUBGRAPH_INTERIOR_ROWS:
                truncated = True
                return
            node_id = n.get("id")
            # Stringified exactly as the slot walker stringifies it, so the two
            # commands' addresses stay byte-identical; ``id`` stays verbatim.
            # Joined the way the slot walker joins, too: prepending the separator
            # unconditionally would turn an instance with no `id` (prefix "")
            # into `/9`, whose leading empty segment resolves as no slot address.
            node_path = str(n.get("id", ""))
            path = f"{prefix}{_SUBGRAPH_PATH_SEP}{node_path}" if prefix else node_path
            row = {
                "path": path,
                "instance": instance,
                "id": node_id,
                "type": n.get("type"),
                "title": _node_title(n),
            }
            # Label-only-when-set, exactly as the top-level rows do.
            if (label := _mode_label(n)) is not None:
                row["mode"] = label
            interior.append(row)
            sg = _def_for(n)
            # The depth cap alone bounds a *linear* cycle at 32 rows, but a
            # definition that reaches itself while ALSO branching would cost
            # branches**32 rows before that cap fires. A definition already open
            # on this path can only be a cycle (ComfyUI cannot author one), so
            # stop there; a def reused on sibling paths is unaffected.
            if sg is not None and id(sg) not in seen_defs:
                walk(sg.get("nodes"), path, instance, depth + 1, seen_defs | {id(sg)})

    top = workflow.get("nodes")
    for n in top if isinstance(top, list) else []:
        if truncated:
            break
        if not isinstance(n, dict):
            continue
        sg = _def_for(n)
        if sg is None:
            continue
        instance = str(n.get("id", ""))
        # Recurse whether or not the instance itself is muted: the consumer keys
        # on the root row's own mode, which `nodes[]` already carries. An
        # interior instance's own row carries ITS mode too, so a caller deciding
        # what actually executes joins the modes along a row's `path` prefixes —
        # see the `subgraph_nodes` schema description.
        walk(sg.get("nodes"), instance, instance, 1, frozenset({id(sg)}))
    return interior, truncated


@tracking.track_command("workflow")
def ls_nodes_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
):
    renderer = get_renderer()
    renderer.command = "workflow ls-nodes"
    p, workflow = _load_workflow_or_fail(renderer, file)
    from comfy_cli.cql.engine import _subgraph_defs_by_id

    nodes = [node for node in workflow.get("nodes") or [] if isinstance(node, dict)]
    node_types = {node.get("type") for node in nodes if isinstance(node.get("type"), str)}
    # Use the editor's exact id/legacy-name resolver. Reimplementing only part
    # of its conflict analysis made listing disagree with path navigation.
    definitions = workflow.get("definitions")
    raw_subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    resolved_subgraphs = _subgraph_defs_by_id(workflow) if isinstance(raw_subgraphs, list) else {}
    subgraph_ids = {node_type for node_type in node_types if node_type in resolved_subgraphs}
    rows = []
    for n in nodes:
        row = {
            "id": n.get("id"),
            "type": n.get("type"),
            "title": _node_title(n),
        }
        # ComfyUI disables a node without deleting it: mode 4 = bypass (input
        # passes through), mode 2 = mute/never (dropped from execution). Both are
        # invisible in id/type/title, so a caller could not tell a disabled node
        # from a live one — and would "repair" a graph that is merely bypassed,
        # or call a workflow runnable while a required node is muted.
        # Emitted only when set, so a normal node stays a single clean row.
        if (label := _mode_label(n)) is not None:
            row["mode"] = label
        # A row's `type` reads like an addable class. Two kinds are not: a
        # frontend-only node (Reroute/Note/PrimitiveNode/...) and a subgraph
        # instance, whose `type` is its definition uuid. Both stay listed (the
        # graph must still be understood); the flag distinguishes them from
        # catalog classes. Only set when true, like `mode`.
        node_type = n.get("type")
        if isinstance(node_type, str):
            if workflow_ops._UUID_RE.match(node_type) or node_type in subgraph_ids:
                row["subgraph"] = True
            elif node_type in workflow_ops.UI_ONLY_NODE_TYPES:
                row["ui_only"] = True
        rows.append(row)
    interior, truncated = _subgraph_interior_rows(workflow)
    # `count`/`nodes` keep their exact pre-existing meaning (top level only) —
    # interiors go under a NEW sibling key, because consumers render every
    # `nodes[]` entry verbatim and pin that listing.
    payload = {
        "workflow": str(p),
        "count": len(rows),
        "nodes": rows,
        "subgraph_nodes": interior,
        "subgraph_count": len(interior),
    }
    if truncated:
        # Only when set, like `mode`: a normal listing carries no such key, and
        # a consumer that must not act on a partial graph checks for it.
        payload["subgraph_truncated"] = True
    if renderer.is_pretty():
        from rich.table import Table

        # Every cell below is copied verbatim out of the workflow file, and
        # `Table.add_row` interprets a `str` as Rich MARKUP: an unbalanced `[/]`
        # in a title raises MarkupError mid-render, `[link=...]` renders a live
        # OSC 8 hyperlink, and raw control bytes reach the terminal.
        # `sanitize_markup` escapes the markup and strips the escapes, and
        # coerces non-strings, so it replaces the bare `str()` calls too.
        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("id", no_wrap=True)
        tbl.add_column("type")
        tbl.add_column("title", style="dim")
        tbl.add_column("state", style="yellow")
        for r in rows:
            state = ", ".join(
                value
                for value in (
                    r.get("mode"),
                    "ui-only" if r.get("ui_only") else None,
                    "subgraph" if r.get("subgraph") else None,
                )
                if value
            )
            tbl.add_row(sanitize_markup(r["id"]), sanitize_markup(r["type"]), sanitize_markup(r["title"] or ""), state)
        renderer.console().print(tbl)
        if interior:
            sub = Table(show_header=True, header_style="bold", title="subgraph interiors")
            sub.add_column("path", no_wrap=True)
            sub.add_column("type")
            sub.add_column("title", style="dim")
            sub.add_column("mode", style="dim")
            for r in interior:
                sub.add_row(
                    sanitize_markup(r["path"]),
                    sanitize_markup(r["type"]),
                    sanitize_markup(r["title"] or ""),
                    r.get("mode", ""),  # ours, from _MODE_LABELS — never file text
                )
            renderer.console().print(sub)
            if truncated:
                rprint(
                    f"[yellow]![/yellow] subgraph interiors truncated at "
                    f"{_MAX_SUBGRAPH_INTERIOR_ROWS} rows; the listing is incomplete"
                )
    renderer.emit(payload, command="workflow ls-nodes")


# ---------------------------------------------------------------------------
# capture — project a graph into a reusable recipe (the decompose analog)
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def capture_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON to capture.")],
    name: Annotated[str | None, typer.Option("--name", show_default=False, help="Recipe name.")] = None,
    param: Annotated[
        list[str] | None,
        typer.Option(
            "--param",
            show_default=False,
            help="Lift a widget to a recipe param: `<node_id>.<widget>=<param_name>` (repeatable).",
        ),
    ] = None,
    out: Annotated[
        str | None,
        typer.Option("--out", "-o", show_default=False, help="Write the recipe JSON here (else stdout)."),
    ] = None,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    """Project a workflow into a reusable recipe — the op-batch that rebuilds it.
    `apply` that recipe onto an empty graph to reproduce the workflow; edit a value
    to a `${param}` to make it parameterized."""
    from pathlib import Path

    renderer = get_renderer()
    renderer.command = "workflow capture"
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    lift: dict[tuple[Any, str], str] = {}
    for spec in param or []:
        if "=" not in spec or "." not in spec.split("=", 1)[0]:
            renderer.error(
                code="workflow_edit_invalid",
                message=f"--param must be `<node_id>.<widget>=<param_name>`, got {spec!r}",
            )
            raise typer.Exit(code=1)
        target, _, pname = spec.partition("=")
        node_str, _, widget = target.partition(".")  # node id has no dot; widget may (model.resolution)
        node_id: Any = int(node_str) if node_str.lstrip("-").isdigit() else node_str
        lift[(node_id, widget)] = pname.strip()
    try:
        recipe, warnings = workflow_ops.capture_recipe(workflow, graph, name=name or p.stem, lift=lift)
    except workflow_ops.RecipeError as e:
        renderer.error(code="workflow_edit_invalid", message=str(e))
        raise typer.Exit(code=1) from e

    serialized = json.dumps(recipe, indent=2)
    wrote: str | None = None
    if out:
        out_path = Path(out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out_path, serialized)
        wrote = str(out_path)
    elif renderer.is_pretty():
        import sys

        sys.stdout.write(serialized + "\n")
    payload = {
        "recipe": recipe["recipe"],
        "op_count": len(recipe["ops"]),
        "out": wrote or "stdout",
        "recipe_doc": recipe,
    }
    if warnings:
        payload["warnings"] = warnings
    if renderer.is_pretty():
        if wrote:
            rprint(f"[bold green]✓[/bold green] captured {len(recipe['ops'])} ops → [dim]{wrote}[/dim]")
            for w in warnings:
                rprint(f"  [yellow]warning:[/yellow] {_warning_text(w)}")
        else:
            # stdout holds exactly the recipe JSON; warnings would corrupt a
            # redirect, so they go to stderr rather than being dropped.
            for w in warnings:
                renderer.stderr_console().print(f"[yellow]warning:[/yellow] {_warning_text(w)}")
    renderer.emit(payload, command="workflow capture")


# ---------------------------------------------------------------------------
# apply — batch: one object_info load, many edits, aliases for just-made nodes
# ---------------------------------------------------------------------------


@tracking.track_command("workflow")
def apply_cmd(
    file: Annotated[str, typer.Argument(help="Frontend-format workflow JSON.")],
    ops_file: Annotated[
        str,
        typer.Option("--ops", help="Recipe file (JSON array of ops, or {params, ops}), or '-' for stdin."),
    ],
    param: Annotated[
        list[str] | None,
        typer.Option("--param", show_default=False, help="Recipe param as key=value; repeatable."),
    ] = None,
    ack: Annotated[
        str,
        typer.Option(
            "--ack",
            help="Envelope acknowledgment detail: 'full' (default) echoes every applied op in "
            "`data.ops`; 'summary' returns a compact receipt (counts, minted/deleted node ids, "
            "aliases) with no ops echo.",
        ),
    ] = "full",
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    stdout: StdoutOpt = False,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    """Apply a batch of edits in one pass — the catalog loads once, and an
    `add_node` spec may set `"as": "<alias>"` so later specs reference the
    minted node by alias instead of a captured id."""
    renderer = get_renderer()
    renderer.command = "workflow apply"
    if ack not in ("full", "summary"):
        renderer.error(code="workflow_edit_invalid", message=f"--ack must be 'summary' or 'full', got {ack!r}")
        raise typer.Exit(code=1)
    p, workflow = _load_workflow_or_fail(renderer, file)
    graph = _graph_or_exit(input_path, host, port, renderer, where)

    if ops_file == "-":
        import sys

        raw = sys.stdin.read()
    else:
        from pathlib import Path

        try:
            raw = Path(ops_file).expanduser().read_text(encoding="utf-8")
        except OSError as e:
            renderer.error(code="workflow_edit_invalid", message=f"cannot read --ops file: {e}")
            raise typer.Exit(code=1) from e
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as e:
        renderer.error(code="workflow_edit_invalid", message=f"--ops is not valid JSON: {e}")
        raise typer.Exit(code=1) from e

    # A recipe is `{params?, ops}` (or a bare op list); `${param}` holes are filled
    # from --param with strict validation (no silent blanks).
    provided: dict[str, str] = {}
    for kv in param or []:
        if "=" not in kv:
            renderer.error(code="workflow_edit_invalid", message=f"--param must be key=value, got {kv!r}")
            raise typer.Exit(code=1)
        k, _, v = kv.partition("=")
        provided[k.strip()] = v
    try:
        specs, params_decl = workflow_ops.parse_recipe(doc)
        params = workflow_ops.resolve_params(params_decl, provided)
        specs = workflow_ops.substitute_params(specs, params)
    except workflow_ops.RecipeError as e:
        renderer.error(code="workflow_edit_invalid", message=str(e))
        raise typer.Exit(code=1) from e

    own_models = _cloud_own_models(input_path, where)
    source = workflow

    def attempt():
        # ``apply_specs`` edits the document in place and leaves a failed batch
        # half-applied for the caller to discard, so a retry after admitting an
        # uploaded model starts again from a fresh copy.
        doc = copy.deepcopy(source) if own_models is not None else source
        return workflow_ops.apply_specs(doc, graph, specs, actor=actor, base_version=base_version)

    try:
        # Batchable-but-deferred kinds (define_subgraph) cannot be persisted by
        # a local apply. Standalone-only deferred kinds (insert_workflow) fall
        # through to apply_specs so they surface their own not-batchable code.
        deferred = [
            spec.get("op")
            for spec in specs
            if isinstance(spec, dict)
            and spec.get("op") in workflow_ops.DEFERRED_OPS
            and spec.get("op") in workflow_ops.BATCHABLE_OPS
        ]
        if deferred:
            raise ValueError(f"local apply cannot persist deferred operation(s): {', '.join(deferred)}")
        workflow, ops, aliases = _admitting_own_models(graph, own_models, attempt)
    except workflow_ops.NotBatchableError as e:
        # A standalone-only op (clear) inside the batch: its own registered code,
        # with the hint naming the standalone command to run instead.
        details = None
        if ack == "summary":
            details = {
                "failed": {"index": e.spec_index, "op": e.spec_op, "code": e.code},
                "applied_count": e.applied_count,
            }
        renderer.error(code=e.code, message=f"batch failed: {e}", hint=e.hint, details=details)
        raise typer.Exit(code=1) from e
    except workflow_ops.DeprecatedNodeType as e:
        renderer.error(
            code=e.code,
            message=f"batch failed: {e}",
            hint=e.hint,
            details={"requested": e.class_type, "replacement": e.replacement},
        )
        raise typer.Exit(code=1) from e
    except node_address.AmbiguousNodeAddress as e:
        details = None
        if ack == "summary":
            details = {
                "failed": {"index": e.spec_index, "op": e.spec_op, "code": e.code},
                "applied_count": e.applied_count,
            }
        _emit_edit_error(renderer, e, hint="", message_prefix="batch failed: ", extra_details=details)
        raise typer.Exit(code=1) from e
    except workflow_ops.FatalFindingError as e:
        # ``apply_specs`` preserves typed catalog refusals while re-hinting
        # them against the pre-batch graph. Emit the same operand evidence as
        # a standalone edit, plus the atomic-batch failure position.
        details = None
        if ack == "summary":
            details = {
                "failed": {
                    "index": e.spec_index,
                    "op": e.spec_op,
                    "code": e.finding.get("code", "workflow_edit_invalid"),
                },
                "applied_count": e.applied_count,
            }
        _emit_edit_error(
            renderer,
            e,
            hint="correct the rejected value and retry the whole batch",
            message_prefix="batch failed: ",
            extra_details=details,
        )
        raise typer.Exit(code=1) from e
    except (ValueError, KeyError) as e:
        # Atomic batch: nothing is written if any spec fails. Same error code
        # and exit in both ack modes — `--ack summary` only ADDS a structured
        # receipt (`failed` position + `applied_count`) to `error.details`;
        # the default envelope stays exactly what it is today.
        details = None
        if ack == "summary":
            details = {
                "failed": {
                    "index": getattr(e, "spec_index", None),
                    "op": getattr(e, "spec_op", None),
                    "code": "workflow_edit_invalid",
                },
                # Specs applied before the abort — all discarded (atomic batch).
                "applied_count": getattr(e, "applied_count", 0),
            }
        renderer.error(code="workflow_edit_invalid", message=f"batch failed: {e}", details=_with_cause(e, details))
        raise typer.Exit(code=1) from e

    workflow_ops.strip_internal(workflow)
    serialized = json.dumps(workflow, indent=2)
    # --stdout: same contract as _finish — human mode gets exactly the raw
    # workflow (success/summary lines suppressed); JSON mode keeps stdout for
    # the envelope and the document rides in data.workflow_json.
    if stdout and renderer.is_pretty():
        import sys

        sys.stdout.write(serialized + "\n")
        sys.stdout.flush()
        return
    wrote: str | None = None
    if not stdout:
        _atomic_write_text(p, serialized)
        wrote = str(p)
    if ack == "summary":
        # PINNED shape — these field names feed the cloud field-contract
        # manifest; add/rename only with a contract bump on that side.
        ops_by_kind: dict[str, int] = {}
        for op in ops:
            ops_by_kind[op["op"]] = ops_by_kind.get(op["op"], 0) + 1
        payload = {
            "count": len(ops),
            "ops_by_kind": ops_by_kind,
            # An interior add is reported by its address; its bare id names
            # nothing at the top level.
            "nodes_added": [
                node_address.format_execution_id([*op["path"], op["node_id"]]) if op.get("path") else op["node_id"]
                for op in ops
                if op["op"] == "add_node"
            ],
            "nodes_deleted": [op["node_id"] for op in ops if op["op"] == "delete_node"],
            "aliases": aliases,
            "base_version": base_version,
            "version": base_version + len(ops),
            "changed": True,
        }
    else:
        payload = {
            "workflow": str(p),
            "count": len(ops),
            "ops": ops,
            "aliases": aliases,
            "base_version": base_version,
            "version": base_version + len(ops),
            "wrote": wrote,
        }
    # Additive and optional, in BOTH ack shapes: present only when the batch added
    # nodes beside an existing graph with geometry. It is the runtime placement
    # signal (how far the new nodes landed from what they belong next to, and
    # whether they cover existing ones). Both shapes carry it because the Cloud
    # agent requests the full shape in CRDT and local mode and rebuilds the
    # summary itself, keeping keys it does not know. The workflow is already
    # written, so a receipt that cannot be scored is dropped, never turned into
    # a failed apply.
    try:
        placement = layout_quality.placement_summary(
            workflow, [op["node_id"] for op in ops if op["op"] == "add_node" and not op.get("path")]
        )
    except Exception:  # noqa: BLE001 — telemetry only; the edit already succeeded
        logging.debug("placement receipt skipped: scoring raised", exc_info=True)
        placement = None
    if placement is not None:
        payload["placement"] = placement
    if stdout:
        # Additive-only against the pinned summary shape: present only under
        # --stdout, where the envelope is the sole place the document can ride.
        payload["out"] = "stdout"
        payload["workflow_json"] = workflow
    if renderer.is_pretty():
        rprint(f"[bold green]✓[/bold green] applied {len(ops)} edit(s) → [dim]{p}[/dim]")
        if ack == "summary":
            kinds = ", ".join(f"{k} ×{n}" for k, n in payload["ops_by_kind"].items())
            if kinds:
                rprint(f"  [dim]{kinds}[/dim]")
            for alias, node_id in aliases.items():
                rprint(f"  [dim]alias {sanitize_markup(alias)} → {sanitize_markup(node_id)}[/dim]")
    renderer.emit(payload, command="workflow apply", changed=not stdout)


# ---------------------------------------------------------------------------
# foreach — instantiate a recipe over N param-sets → N ready-to-run workflows
# ---------------------------------------------------------------------------


def _load_param_sets(raw: str, renderer) -> list[dict]:
    """Param-sets are a JSON array of objects, a single object, or JSONL."""
    raw = raw.strip()
    try:
        doc = json.loads(raw)
        return doc if isinstance(doc, list) else [doc]
    except json.JSONDecodeError:
        pass
    sets: list[dict] = []
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            sets.append(json.loads(ln))
        except json.JSONDecodeError as e:
            renderer.error(code="workflow_edit_invalid", message=f"--params line is not JSON: {e}")
            raise typer.Exit(code=1) from e
    return sets


def _reject_deferred_specs(specs: list) -> None:
    """Refuse to persist a batch locally when any spec is a deferred op kind.

    Only the kinds that are deferred AND batchable (``define_subgraph``) are
    stopped here: ``apply_specs`` would dispatch them, so without this check a
    local ``foreach`` would persist an op whose replay belongs to cmp. A
    standalone-only deferred kind (``insert_workflow``) is left to fall through
    so ``apply_specs`` raises :class:`workflow_ops.NotBatchableError` and the
    caller gets the registered ``workflow_insert_workflow_not_batchable`` code
    and the standalone command, not a generic ``workflow_edit_invalid``. This
    mirrors ``apply_cmd``, which already intersects the two sets.
    """
    deferred = [
        spec.get("op")
        for spec in specs
        if isinstance(spec, dict)
        and spec.get("op") in workflow_ops.DEFERRED_OPS
        and spec.get("op") in workflow_ops.BATCHABLE_OPS
    ]
    if deferred:
        raise ValueError(f"local foreach cannot persist deferred operation(s): {', '.join(deferred)}")


@tracking.track_command("workflow")
def foreach_cmd(
    recipe_file: Annotated[str, typer.Argument(help="Recipe file: {params, ops}.")],
    params_file: Annotated[
        str,
        typer.Option("--params", help="Param-sets: a JSON array of objects, one object, or JSONL; '-' for stdin."),
    ],
    out_dir: Annotated[str, typer.Option("--out-dir", help="Directory to write the N materialized workflows.")],
    actor: ActorOpt = "cli",
    base_version: BaseVersionOpt = 0,
    input_path: InputOpt = None,
    host: HostOpt = None,
    port: PortOpt = None,
    where: WhereOpt = None,
):
    """Instantiate a recipe over N param-sets → N ready-to-run workflows (bulk).
    Run them with `comfy run --workflow <each> --where cloud`."""
    import sys
    from pathlib import Path

    renderer = get_renderer()
    renderer.command = "workflow foreach"
    graph = _graph_or_exit(input_path, host, port, renderer, where)
    try:
        doc = json.loads(Path(recipe_file).expanduser().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        renderer.error(code="workflow_edit_invalid", message=f"cannot read recipe: {e}")
        raise typer.Exit(code=1) from e
    raw = sys.stdin.read() if params_file == "-" else _read_text_or_exit(renderer, params_file)
    param_sets = _load_param_sets(raw, renderer)
    if not param_sets:
        renderer.error(code="workflow_edit_invalid", message="--params yielded no param-sets")
        raise typer.Exit(code=1)

    try:
        specs_template, params_decl = workflow_ops.parse_recipe(doc)
    except workflow_ops.RecipeError as e:
        renderer.error(code="workflow_edit_invalid", message=str(e))
        raise typer.Exit(code=1) from e

    name = (doc.get("recipe") if isinstance(doc, dict) else None) or Path(recipe_file).expanduser().stem
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    own_models = _cloud_own_models(input_path, where)
    try:
        _reject_deferred_specs(specs_template)
        for i, pset in enumerate(param_sets):
            if not isinstance(pset, dict):
                raise workflow_ops.RecipeError(f"param-set #{i} must be a JSON object")
            params = workflow_ops.resolve_params(params_decl, {k: str(v) for k, v in pset.items()})
            specs = workflow_ops.substitute_params(specs_template, params)
            # The op kind itself may be a `${param}`, so the template check above
            # cannot see a kind that only becomes deferred for this param-set.
            _reject_deferred_specs(specs)
            # Every attempt starts from an empty document: a retry after admitting
            # an uploaded model must not see the failed attempt's half-applied ops.
            wf, _ops, _aliases = _admitting_own_models(
                graph,
                own_models,
                lambda specs=specs: workflow_ops.apply_specs(
                    {"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0},
                    graph,
                    specs,
                    actor=actor,
                    base_version=base_version,
                ),
            )
            workflow_ops.strip_internal(wf)
            target = out / f"{name}_{i:03d}.json"
            _atomic_write_text(target, json.dumps(wf, indent=2))
            written.append(str(target))
    except workflow_ops.NotBatchableError as e:
        renderer.error(
            code=e.code,
            message=f"foreach failed: {e}",
            hint=e.hint
            + (
                f" ({len(written)} workflow(s) were already written to {out} — delete them or re-run)"
                if written
                else ""
            ),
            details={"written": written} if written else None,
        )
        raise typer.Exit(code=1) from e
    except workflow_ops.DeprecatedNodeType as e:
        renderer.error(
            code=e.code,
            message=f"foreach failed: {e}",
            hint=e.hint
            + (
                f" ({len(written)} workflow(s) were already written to {out} — delete them or re-run)"
                if written
                else ""
            ),
            details={"requested": e.class_type, "replacement": e.replacement, "written": written},
        )
        raise typer.Exit(code=1) from e
    except node_address.AmbiguousNodeAddress as e:
        _emit_edit_error(
            renderer,
            e,
            hint="",
            message_prefix="foreach failed: ",
            extra_details={"written": written} if written else None,
        )
        raise typer.Exit(code=1) from e
    except (workflow_ops.RecipeError, ValueError, KeyError) as e:
        # foreach writes one file per param-set as it goes, so a mid-batch failure
        # leaves the earlier files on disk. Surface them (in the hint AND machine-
        # readable details) so the caller isn't blind to the partial output.
        hints = []
        library = e.finding.get("library") if isinstance(e, workflow_ops.FatalFindingError) else None
        if library:
            # What the workspace's Comfy Cloud model library said about a refused model value.
            hints.append(library)
        if written:
            hints.append(
                f"{len(written)} workflow(s) were written to {out} before the failure — "
                "delete them or fix the failing param-set and re-run"
            )
        renderer.error(
            code="workflow_edit_invalid",
            message=f"foreach failed: {e}",
            hint="; ".join(hints) or None,
            details=_with_cause(e, {"written": written} if written else None),
        )
        raise typer.Exit(code=1) from e

    payload = {"recipe": name, "count": len(written), "out_dir": str(out), "written": written}
    if renderer.is_pretty():
        rprint(f"[bold green]✓[/bold green] materialized {len(written)} workflow(s) → [dim]{out}[/dim]")
        rprint("[dim]run each: comfy run --workflow <file> --where cloud[/dim]")
    renderer.emit(payload, command="workflow foreach", changed=bool(written))


def _read_text_or_exit(renderer, path: str) -> str:
    from pathlib import Path

    try:
        return Path(path).expanduser().read_text(encoding="utf-8")
    except OSError as e:
        renderer.error(code="workflow_edit_invalid", message=f"cannot read --params file: {e}")
        raise typer.Exit(code=1) from e
