"""``comfy run`` — submit workflows to local or cloud.

This module is the public surface (``execute``, ``execute_cloud``) plus a
re-export hub for the helpers used by tests via
``patch("comfy_cli.command.run.X")``. The implementation lives in the
sibling submodules; nothing else should import from those directly so the
patch surface stays stable.
"""

import http.client
import json
import logging
import shlex
import socket
import sys
import time
import urllib.error
import uuid
from datetime import timedelta
from urllib import request  # noqa: F401 — patch target for tests (run.request.urlopen)

import typer
from rich.markup import escape as _rich_escape
from websocket import (  # noqa: F401 — patch target for tests (run.WebSocket)
    WebSocket,
    WebSocketException,
    WebSocketTimeoutException,
)

from comfy_cli import cancellation, downloaded_models, execution_errors, jobs_state, tracking
from comfy_cli.caller import stream_is_tty
from comfy_cli.command.run.execution import ExecutionProgress as ExecutionProgress
from comfy_cli.command.run.execution import WorkflowExecution as WorkflowExecution
from comfy_cli.command.run.execution import _safe_close as _safe_close
from comfy_cli.command.run.execution import target_subgraph as target_subgraph
from comfy_cli.command.run.execution import workflow_manifest as workflow_manifest
from comfy_cli.command.run.loader import _MAX_BODY_PREVIEW as _MAX_BODY_PREVIEW
from comfy_cli.command.run.loader import WorkflowLoadError as WorkflowLoadError
from comfy_cli.command.run.loader import _classify_api_workflow as _classify_api_workflow
from comfy_cli.command.run.loader import _load_workflow_file as _load_workflow_file
from comfy_cli.command.run.loader import _node_errors_to_list as _node_errors_to_list
from comfy_cli.command.run.loader import is_ui_workflow as is_ui_workflow
from comfy_cli.command.run.loader import pop_compose_meta as pop_compose_meta
from comfy_cli.command.run.loader import ui_workflow_extra_data as ui_workflow_extra_data
from comfy_cli.command.run.preflight import PARTNER_NODE_CATEGORY_PREFIXES as PARTNER_NODE_CATEGORY_PREFIXES
from comfy_cli.command.run.preflight import _detect_partner_nodes as _detect_partner_nodes
from comfy_cli.command.run.preflight import _fetch_object_info as _fetch_object_info
from comfy_cli.command.run.preflight import _preflight_validate as _preflight_validate
from comfy_cli.command.run.preflight import _resolve_default_checkpoint_or_exit as _resolve_default_checkpoint_or_exit
from comfy_cli.command.run.preflight import fetch_object_info as fetch_object_info
from comfy_cli.command.run.watcher import _spawn_watcher as _spawn_watcher
from comfy_cli.command.run.watcher import _tail_state_file as _tail_state_file

# Re-exports — names patched by tests live at this namespace.
from comfy_cli.credentials import resolve_partner_credential as _resolve_partner_credential
from comfy_cli.env_checker import check_comfy_server_running
from comfy_cli.local_address import local_base_url
from comfy_cli.output import get_renderer
from comfy_cli.output import rprint as pprint
from comfy_cli.output.sanitize import sanitize_markup
from comfy_cli.workflow_to_api import WorkflowConversionError, convert_ui_to_api
from comfy_cli.workspace_manager import WorkspaceManager

workspace_manager = WorkspaceManager()

logger = logging.getLogger(__name__)

# Bounds on the `partner_nodes` telemetry property and on the partner-node names
# echoed in the missing-credential error. class_type strings are attacker- (or
# just accident-) controlled workflow JSON, so cap the list length and each name.
_TELEMETRY_NODE_LIST_CAP = 20
_TELEMETRY_NODE_NAME_MAX_LEN = 64


def _bounded_node_names(names: list[str]) -> tuple[list[str], int]:
    """Cap a partner-node name list in BOTH dimensions — element count and each
    name's length. Returns ``(shown, omitted)``.

    Applies to every payload built from these names: the telemetry property,
    the prose message, and the structured ``details`` of both the credential
    error and the spend gate. Capping only the prose would bound nothing —
    ``error_panel`` renders ``details`` as ``key=value`` rows directly beneath
    the message in pretty mode, and JSON mode serialises them. The exact total
    travels alongside as ``partner_node_count``, so nothing is lost: a consumer
    still learns how many nodes are involved, and the remedy is identical
    whichever ones they are.

    De-duplicates AFTER truncation, not before: ``_detect_partner_nodes``
    returns distinct class_types, but two sharing a 64-char prefix collapse to
    the same string once truncated, which would list one name twice.

    Consumes input until the cap is filled with DISTINCT truncated names rather
    than slicing the first 20 up front — otherwise a run of prefix-colliding
    names burns output slots and silently drops later, genuinely distinct ones.

    ``omitted`` counts only what the cap actually left behind, never what
    de-duplication collapsed: a caller appending "and N more" must not claim
    unlisted nodes that don't exist.
    """
    shown: list[str] = []
    consumed = 0
    for name in names:
        if len(shown) >= _TELEMETRY_NODE_LIST_CAP:
            break
        consumed += 1
        truncated = name[:_TELEMETRY_NODE_NAME_MAX_LEN]
        if truncated not in shown:
            shown.append(truncated)
    return shown, len(names) - consumed


def _stdin_is_interactive() -> bool:
    """True only when stdin is a live TTY.

    ``sys.stdin.isatty()`` assumes stdin is a live stream, but in detached /
    ``pythonw`` contexts ``sys.stdin`` can be ``None``, closed, or backed by a
    revoked file descriptor. Treat every such case as non-interactive so the
    spend gate falls through to the fail-closed machine-mode error instead of
    raising an uncontrolled exception. Delegates to the shared
    fail-safe probe so stdin and stdout are guarded identically.
    """
    return stream_is_tty(getattr(sys, "stdin", None))


def _spend_gate(renderer, partner_nodes: list[str], allow_spend: bool, *, details: dict) -> None:
    """Consent interlock for partner-API (paid) nodes.

    Mirrors the ``comfy run-template`` gate: a workflow that embeds
    partner-API nodes (Veo/Kling/BFL/Gemini/…) spends Comfy credits when it
    runs, so require explicit consent before submitting. A no-op when there are
    no partner nodes or ``--allow-spend`` was passed, so partner-free runs are
    byte-identical.

    Fires BEFORE any partner-credential resolution / cloud auth so a refusal
    never triggers a network OAuth refresh. Raises ``typer.Exit(1)`` when
    consent is withheld; returns normally when the run may proceed.
    """
    if not partner_nodes or allow_spend:
        return
    # Bound the names here rather than at each call site, so both `execute` and
    # `execute_cloud` are covered: this gate runs on the same untrusted
    # class_type strings and is the MORE commonly hit branch (it fires before
    # any credential resolution), so leaving it unbounded would let a
    # pathological graph flood the terminal and the JSON envelope anyway.
    shown, omitted = _bounded_node_names(partner_nodes)
    details = {**details, "partner_nodes": shown, "partner_node_count": len(partner_nodes)}
    if renderer.is_pretty() and _stdin_is_interactive():
        # Escape class_type names before interpolating into Rich markup: a name
        # containing markup like ``[bold]`` would otherwise be parsed as a tag
        # (MarkupError/StyleSyntaxError, or injected formatting).
        names = ", ".join(_rich_escape(n) for n in shown) + (f", and {omitted} more" if omitted > 0 else "")
        pprint(f"[yellow]⚠ This workflow uses partner-API nodes that spend Comfy credits: {names}.[/yellow]")
        if not typer.confirm("Run anyway and spend credits?", default=False):
            renderer.error(
                code="spend_consent_required",
                message="declined — workflow not submitted, no credits spent",
                details=details,
            )
            raise typer.Exit(code=1)
    else:
        renderer.error(
            code="spend_consent_required",
            message=(
                "workflow uses partner-API (paid) nodes; re-run with --allow-spend to consent to spending Comfy credits"
            ),
            hint="paid nodes only run with explicit consent; free (non-partner) workflows run without this flag",
            details=details,
        )
        raise typer.Exit(code=1)


def _consent_partner_nodes(
    workflow: dict, object_info: dict, run_partner_nodes: list[str], output_node_ids
) -> list[str]:
    """Partner nodes the spend gate must ask about.

    A targeted run still submits the whole graph, and
    ``partial_execution_targets`` is advisory: a server that ignores it runs
    every branch, paid ones included, with whatever credential was sent. So
    consent covers the full submitted workflow, not just the targets'
    subgraph. ``run_partner_nodes`` (the subgraph's) is reused when there are
    no targets, since the two graphs are then the same.
    """
    if not output_node_ids:
        return run_partner_nodes
    return _detect_partner_nodes(workflow, object_info)


# Mapping from the deleted legacy `comfy run --json` dialect (JsonEmitter,
# `{"event": …, "error": {"kind": …}}`) to the renderer dialect
# (`{"schema": "event/1", "type": …}` events + final `type: "envelope"` line).
#
#   legacy event       → renderer event (type)
#   ------------------   ------------------------------------------------------
#   converted          → converted        {node_count}
#   prompt_preview     → prompt_preview   {prompt}
#   queued             → queued           {prompt_id, client_id,
#                                          validation_warnings, nodes}
#   node_executing     → executing        {node, class_type, title, prompt_id}
#   node_cached        → execution_cached {node, class_type, title, prompt_id}
#   node_progress      → progress         {node, completed, total, prompt_id}
#   node_executed      → executed         {node, class_type, title, outputs,
#                                          prompt_id} (+ one `output` {url}
#                                          event per file output)
#   completed          → envelope ok=true {data.prompt_id, data.outputs,
#                                          data.cached_node_ids,
#                                          data.executed_node_ids, …}
#   failed             → envelope ok=false {error.code, error.message,
#                                           error.hint, error.details}
#
#   legacy error.kind            → registered error.code      exit
#   ---------------------------   -------------------------   ----
#   workflow_not_found           → workflow_not_found          1
#   workflow_invalid_json        → workflow_invalid_json       1
#   workflow_read_error          → workflow_read_error         1
#   workflow_format_invalid      → workflow_not_api_format     1
#   workflow_empty               → workflow_empty              1
#   conversion_error             → conversion_error            1
#   conversion_crash             → conversion_crash            1
#   connection_error (probe)     → server_not_running          1
#   connection_error (network)   → connection_error            1
#   object_info_unavailable      → object_info_unavailable     1
#   validation_error             → prompt_rejected             1
#   client_error                 → client_error                1
#   server_error                 → server_error                1
#   invalid_response             → invalid_response            1
#   timeout                      → ws_timeout                  1
#   connection_lost              → ws_disconnected             1
#   execution_interrupted        → cancelled                   130
#   execution_error              → execution_error             1
def execute(
    workflow: str,
    host,
    port,
    *,
    wait: bool = False,
    verbose: bool = False,
    local_paths: bool = False,
    timeout: int = 30,
    notify: bool = False,
    api_key: str | None = None,
    print_prompt: bool = False,
    preloaded: tuple[dict, str, bool, bool] | None = None,
    allow_spend: bool = False,
    output_node_ids: list[str] | None = None,
    client_id: str | None = None,
):
    # `0.0.0.0` is a wildcard bind, not a connect address. macOS / Windows
    # clients can't reach it; on Linux it happens to resolve to a loopback.
    # Substitute the canonical loopback so every downstream use (server
    # probe, /prompt POST, emitted /view URLs) is portable.
    if host == "0.0.0.0":
        host = "127.0.0.1"

    # Reject hosts with URL-special chars that could cause injection in
    # f"http://{host}:{port}/..." URL construction.
    _unsafe = frozenset("/@?#")
    if any(c in host for c in _unsafe):
        raise typer.BadParameter(f"invalid host: {host!r}")

    renderer = get_renderer()

    # `preloaded` short-circuits file loading: an in-memory API-format graph
    # (e.g. the `comfy run --prompt` injected default) is handed straight in as a
    # workflow_dict / display_name / is_ui / checkpoint_user_set tuple. Everything
    # downstream is unchanged; `checkpoint_user_set` gates runtime checkpoint
    # resolution for the bundled default (skip it when the user pinned one).
    raw_workflow, workflow_name, is_ui, checkpoint_user_set = _load_workflow_or_exit(renderer, workflow, preloaded)

    if not print_prompt and not check_comfy_server_running(port, host, timeout=timeout):
        renderer.error(
            code="server_not_running",
            message=f"ComfyUI not running on specified address ({host}:{port})",
            hint="run: comfy launch",
            details={"host": host, "port": port},
        )
        raise typer.Exit(code=1)

    compose_meta: dict | None = None
    if is_ui:
        if renderer.is_pretty():
            pprint("[yellow]Detected UI-format workflow, converting to API format...[/yellow]")
        object_info = fetch_object_info(host, port, timeout)
        try:
            workflow = convert_ui_to_api(raw_workflow, object_info)
        except WorkflowConversionError as e:
            renderer.error(
                code="conversion_error",
                message=f"Workflow conversion failed: {e}",
                hint="use ComfyUI's 'File > Export (API)' to save as API format",
            )
            raise typer.Exit(code=1) from e
        except Exception as e:
            renderer.error(
                code="conversion_crash",
                message=f"Workflow conversion crashed unexpectedly: {type(e).__name__}: {e}",
                hint="report this at https://github.com/Comfy-Org/comfy-cli/issues",
                details={"exception_type": type(e).__name__},
            )
            raise typer.Exit(code=1) from e
        if not workflow:
            renderer.error(
                code="workflow_empty",
                message="Workflow conversion produced no executable nodes",
            )
            raise typer.Exit(code=1)
        renderer.event("converted", node_count=len(workflow))
    else:
        kind, validated = _classify_api_workflow(raw_workflow)
        if kind == "empty":
            renderer.error(
                code="workflow_empty",
                message="API workflow contains no nodes",
            )
            raise typer.Exit(code=1)
        if kind == "invalid":
            renderer.error(
                code="workflow_not_api_format",
                message="Specified workflow does not appear to be an API workflow json file",
                hint="use 'File > Export (API)' in the ComfyUI frontend",
            )
            raise typer.Exit(code=1)
        workflow = validated
        # Strip the compose/1 provenance block before preflight + submit; the
        # server would reject (or warn on) a top-level non-node key. Keep its
        # foreach item map to stash on the job state at submit time.
        compose_meta = pop_compose_meta(workflow)

    # Partner-API node preflight (below) and runtime checkpoint resolution both
    # need the server's object_info. `--print-prompt` is a documented
    # no-server-hit dry-run, so skip the fetch + resolution there and print the
    # graph as-is; the real submit flow resolves BEFORE the prompt_preview event
    # so the streamed audit trail advertises the graph we actually submit.
    object_info: dict = {}
    if not print_prompt:
        object_info = _fetch_object_info(host, port)

        # Runtime checkpoint resolution for the bundled `--prompt` default: swap
        # the pinned checkpoint for one the local server actually has (or
        # hard-error if it has none). Guarded to the bundled default graph and
        # skipped when the user pinned the checkpoint explicitly (honor it; let
        # preflight reject it).
        if preloaded is not None and workflow_name == "default_text2img" and not checkpoint_user_set:
            _resolve_default_checkpoint_or_exit(renderer, workflow, object_info, where="local")

    # Stream mode: emit the workflow graph so agents have a complete audit
    # trail of what the CLI is about to submit (no-op otherwise).
    renderer.event("prompt_preview", prompt=workflow, **_targets_field(output_node_ids))

    # Before the dry-run return so `--print-prompt` checks the ids too
    # (existence only there: it fetches no object_info).
    if output_node_ids:
        _validate_output_node_ids_or_exit(renderer, workflow, object_info, output_node_ids)

    # --print-prompt: emit/print the workflow and exit without submitting. No
    # server hit (documented) — the graph is shown as-is, before any
    # server-dependent checkpoint resolution.
    if print_prompt:
        _print_preview(renderer, workflow, workflow_name, output_node_ids, where="local")
        return

    # What actually runs: a targeted run executes only the targets' subgraph,
    # so a broken node in a skipped branch must not fail it.
    run_graph = target_subgraph(workflow, output_node_ids) if output_node_ids else workflow
    from comfy_cli.cql._net import is_loopback_host

    loopback = is_loopback_host(host.strip("[]"))
    # Match the graph that runs, and only when its server can read this machine's files.
    if loopback:
        downloaded_models.note_run(run_graph)

    partner_nodes = _detect_partner_nodes(run_graph, object_info)
    # Spend gate: partner-API nodes spend Comfy credits. Require
    # explicit consent before resolving a credential or submitting. Fires
    # BEFORE _resolve_partner_credential() below so a refusal never triggers a
    # network OAuth refresh. With object_info == {} detection uses the bundled
    # partner-node list, so a known paid node still asks first.
    consent_nodes = _consent_partner_nodes(workflow, object_info, partner_nodes, output_node_ids)
    _spend_gate(
        renderer,
        consent_nodes,
        allow_spend,
        details={"partner_nodes": consent_nodes, "host": host, "port": port},
    )
    extra_data: dict | None = None
    if api_key:
        extra_data = {"api_key_comfy_org": api_key}
    # With no catalog, detections come only from the bundled list of names an
    # untrusted workflow can spell. Gate spend on them (above), but never use
    # them to send the user's stored credential to a non-loopback host over
    # plain http -- that host never got one before the bundled fallback existed.
    credential_nodes = partner_nodes if (object_info or loopback) else []
    if credential_nodes:
        # Only resolve an injected credential when an explicit --api-key hasn't
        # already satisfied the partner node: the resolver may perform a network
        # OAuth refresh, so skipping it here keeps an explicit-key run network-free.
        # Resolved once — the result feeds both the telemetry prop below and the
        # credential gate that follows.
        cred = _resolve_partner_credential(partner_node_token=loopback) if not extra_data else None
        # Fired BEFORE the reject-for-missing-credential branch so runs that are
        # turned away are still counted: that funnel is exactly what the metric
        # is for, and `credential_present: False` marks them. class_types are
        # node names, not PII — the same data `workflow_unknown_nodes` reports.
        # It does sit AFTER the spend gate, so a run refused for lack of
        # `--allow-spend` emits no event: the gate deliberately precedes any
        # credential resolution (a refusal must not trigger a network OAuth
        # refresh), and `credential_present` needs that resolution. The
        # spend-declined funnel wants its own event rather than an early
        # resolve here.
        # class_type strings come verbatim from untrusted workflow JSON, so the
        # names are bounded before they ship. The count stays exact, so the cap
        # never distorts the metric.
        bounded_nodes, omitted_nodes = _bounded_node_names(partner_nodes)
        tracking.track_event(
            "partner_nodes_detected",
            {
                "partner_nodes": bounded_nodes,
                "partner_node_count": len(partner_nodes),
                "where": "local",
                "credential_present": bool(api_key) or cred is not None,
            },
        )
        if not extra_data:
            if cred is None:
                # Same bounded list in the prose and in `details` — a graph with
                # hundreds of partner nodes would otherwise render an unreadable
                # wall of text, and `details` is rendered right below the message
                # in pretty mode, so capping only one of them bounds nothing.
                # `partner_node_count` carries the exact total for consumers.
                # The suffix counts only what the CAP omitted — names collapsed
                # by de-duplication are still listed, so counting them would
                # promise unlisted nodes that don't exist.
                listed = ", ".join(bounded_nodes) + (f", and {omitted_nodes} more" if omitted_nodes > 0 else "")
                msg = (
                    "Workflow uses partner-API node(s) that need an `api_key_comfy_org` "
                    "credential the local server doesn't have: " + listed + "."
                )
                renderer.error(
                    code="partner_node_requires_credential",
                    message=msg,
                    hint=(
                        "run: comfy cloud login   (or set COMFY_API_KEY in the environment, "
                        "or persist a key with `comfy cloud set-key --key …`; "
                        "cloud runs auto-inject via --where cloud)"
                    ),
                    details={
                        "partner_nodes": bounded_nodes,
                        "partner_node_count": len(partner_nodes),
                        "host": host,
                        "port": port,
                    },
                )
                raise typer.Exit(code=1)
            extra_data = {cred[0]: cred[1]}

    # Send the canvas graph with the run, as the editor's Queue button does, so
    # save nodes write `workflow` into the file and it drags back as a workflow.
    # Merged only after the credential gate above, which reads an
    # empty `extra_data` as "no explicit key".
    pnginfo = ui_workflow_extra_data(raw_workflow) if is_ui else None
    if pnginfo:
        extra_data = {**(extra_data or {}), **pnginfo}

    # Pre-submit validation via pure-Python CQL engine (checks class_types + input shapes).
    _preflight_validate(
        renderer, run_graph, object_info, target_label="server", where="local", submitted_workflow=workflow
    )

    progress = None
    start = time.time()
    if wait and renderer.is_pretty():
        pprint(f"[dim]▸[/dim] Executing [cyan]{workflow_name}[/cyan]")
        progress = ExecutionProgress()
        progress.start()

    execution = WorkflowExecution(
        workflow,
        host,
        port,
        verbose,
        progress,
        local_paths,
        timeout,
        extra_data=extra_data,
        output_node_ids=output_node_ids,
        client_id=client_id,
        run_graph=run_graph,
    )
    # Wire SIGINT → close the WebSocket so the loop exits promptly.
    token = cancellation.get_token()
    token.on_cancel(lambda: _safe_close(execution))

    # --wait only: the state written right after a successful submit, kept in
    # scope so the exception handlers below can record what happened to a
    # prompt that was already in flight (e.g. the server dying mid-run). Stays
    # None on the async path — that branch writes and owns its own state — and
    # before ``queue()`` has returned a prompt_id.
    wait_state: jobs_state.JobState | None = None
    # --wait success payload, rendered/emitted AFTER the try below rather than
    # inside it. Writing to a closed stdout (`comfy run --wait … | head`)
    # raises BrokenPipeError — a ConnectionError/OSError subclass the
    # disconnect handler would otherwise catch, rewriting the just-persisted
    # `completed` record to `error` and flipping a successful run's exit to 1.
    completed_payload: dict | None = None

    _reject_borrowed_wait(renderer, execution, wait)

    try:
        if wait:
            execution.connect()
        # Pretty + async: a brief spinner while the submit POST is in flight.
        # Falls through cleanly in machine modes (no rendering at all).
        if not wait and renderer.is_pretty():
            with renderer.console().status("[cyan]Submitting workflow…", spinner="dots"):
                execution.queue()
        else:
            execution.queue()
        _journal_run(workflow_name, execution.prompt_id, "local")
        if wait:
            # Write the state file at SUBMIT time, exactly like the async
            # branch below — if the server dies mid-run the on-disk record is
            # the only place the in-flight prompt_id survives. Status is
            # "running" rather than "queued": this foreground process is
            # actively watching it, not leaving it detached in the queue.
            #
            # `--wait` spawns no background watcher, by design; this process
            # *is* the watcher, and it stamps its own pid + create_time on the
            # submit-time record below to say so. Every ordinary outcome is
            # recorded by the handlers below: a node failure and a cancel via
            # `_mark_watch_exit`/`_mark_cancelled`, and a server that dies
            # mid-run via the `server_died` write in the
            # WebSocketException/OSError handler. This process being killed
            # from OUTSIDE (a caller-imposed timeout SIGKILLing the process
            # group, the terminal going away) runs no handler, but the stamp
            # covers it: the record is left non-terminal with a recorded,
            # now-dead pid, which is exactly what `jobs ls`'s stale-watcher
            # reap finalizes as `watcher_crashed`. Spawning a real watcher
            # here too was considered and rejected: it would put a second,
            # independent writer on the state file this branch already
            # finalizes, add a second server connection per foreground run,
            # and leave a background process behind after a synchronous
            # command returns. See docs/json-output.md, "Known limit:
            # `--wait` has no background watcher".
            wait_state = jobs_state.new(
                prompt_id=execution.prompt_id,
                client_id=execution.client_id,
                workflow=workflow_name,
                where="local",
                host=host,
                port=port,
                base_url=local_base_url(host, port),
                client_id_borrowed=execution.borrowed_client_id,
            )
            wait_state.item_map = (compose_meta or {}).get("items")
            wait_state.status = "running"
            jobs_state.stamp_watcher_identity(wait_state)
            _write_state(wait_state)

            # Only now, with the durable record on disk, announce the queue.
            # The event-order contract (docs/json-output.md) is
            # `prompt_preview → queued → node events`, so this must also
            # precede `watch_execution`'s WebSocket stream.
            _emit_queued_event(renderer, execution)

            # `watch_execution` reports a terminal server event by rendering
            # the error and raising `typer.Exit` (1 for `execution_error`, 130
            # for `execution_interrupted`) — the ordinary failure path, not an
            # exception the handlers below see. Finalize the submit-time
            # record here: the stale-watcher reap would eventually flip a
            # `running` record with our now-dead pid to a generic
            # `watcher_crashed`, but this process knows the real verdict and
            # must record it while it still can.
            try:
                execution.watch_execution()
            except typer.Exit as exit_exc:
                _mark_watch_exit(wait_state, exit_exc.exit_code, execution)
                raise
            end = time.time()
            if progress is not None:
                progress.stop()
                progress = None

            if token.is_set():
                _mark_cancelled(wait_state)
                renderer.error(
                    code="cancelled",
                    message="Cancelled by user",
                    exit_code=130,
                )
                raise typer.Exit(code=130)

            # Completion updates the record written at submit — same file,
            # same final shape (``jobs_state.write`` stamps the timestamps).
            state = wait_state
            state.status = "completed"
            state.outputs = list(execution.outputs)
            # No fallback to the submit-time path: if the terminal write
            # failed, that file still says `running`, so handing it back as
            # the `completed` record's `state_file` would point the caller at
            # contents contradicting what we just reported.
            state_file = _write_state(state)

            # Grouped views of the same artifacts — local parity with the
            # cloud --wait envelope: by producing node always, and by
            # blueprint foreach item when compose embedded an item map.
            from comfy_cli.comfy_client import _group_outputs

            outputs_by_node, outputs_by_item = _group_outputs(list(execution.output_entries), state.item_map)

            completed_payload = {
                "workflow": workflow_name,
                "status": "completed",
                "prompt_id": execution.prompt_id,
                "client_id": execution.client_id,
                "outputs": list(execution.outputs),
                "outputs_by_node": outputs_by_node,
                "outputs_by_item": outputs_by_item,
                "cached_node_ids": list(execution.cached_node_ids),
                "executed_node_ids": list(execution.executed_node_ids),
                "elapsed_seconds": end - start,
                "host": host,
                "port": port,
                "state_file": str(state_file) if state_file else None,
            }
        else:
            # Async path (the default). Write the initial state file and
            # spawn a detached watcher to keep it updated; the foreground
            # caller returns immediately with the prompt_id.
            _, state_file = _init_queued_state(
                execution.prompt_id,
                execution.client_id,
                workflow_name,
                where="local",
                compose_meta=compose_meta,
                host=host,
                port=port,
                base_url=local_base_url(host, port),
                client_id_borrowed=execution.borrowed_client_id,
            )
            # No record means nothing for a watcher to update: `_watch-job`
            # opens with `jobs_state.read` and exits immediately (or dies on
            # the same error). Spawning it anyway would also report
            # `watcher_spawned: true`, which tells a consumer something is
            # keeping the file fresh when nothing is.
            watcher_spawned = state_file is not None and _spawn_watcher(
                execution.prompt_id, where="local", host=host, port=port, notify=notify
            )
            # Emitted after the state file and the watcher spawn attempt, so a
            # consumer reading this line can already `comfy jobs status` it.
            _emit_queued_event(renderer, execution)
            _announce_async_queued(
                execution.prompt_id,
                execution.client_id,
                workflow_name,
                where="local",
                watch_command=f"comfy jobs watch {execution.prompt_id}",
                state_file=state_file,
                watcher_spawned=watcher_spawned,
                locator_fields={"host": host, "port": port},
            )
    except KeyboardInterrupt:
        if progress is not None:
            progress.stop()
            progress = None
        _mark_cancelled(wait_state)
        if renderer.is_pretty():
            pprint("[yellow]Workflow execution was interrupted[/yellow]")
        renderer.error(
            code="cancelled",
            message="Workflow execution was interrupted",
            exit_code=130,
        )
        raise typer.Exit(code=130)
    except WebSocketTimeoutException:
        # The job may genuinely still be running server-side, so the
        # submit-time "running" record is left non-terminal — but the watcher
        # stamp MUST be cleared: this process is about to exit, and a
        # recorded-but-dead pid on a non-terminal record is precisely what the
        # stale-watcher reap finalizes, so the next `jobs ls` after a
        # `--wait --timeout 60` on a long-running job would flip a healthy
        # job's record to `error`/`watcher_crashed` — a regression worse than
        # the external-kill gap the stamp closes. `clear_watcher_identity`
        # re-reads under the record's lock and leaves an already-terminal
        # record alone, so a `comfy jobs cancel` that landed while we were
        # blocked here isn't walked back to `running`. The None guard is
        # required: `execution.connect()` raises this same exception, and it
        # runs before `wait_state` exists.
        #
        # Done BEFORE the pretty-mode render below: that render is blocking
        # (and can itself die on a closed stdout), and every millisecond
        # between "we know we're leaving" and "the stamp is gone" is a window
        # in which an external SIGKILL strands the stale pid.
        #
        # Consequence of the no-watcher limit documented at the submit-time
        # write above: nothing is left watching the prompt after this returns,
        # so if the server dies later no `server_died` is ever written. The
        # record stays `running` until the caller asks
        # `comfy jobs status <prompt_id>`, which infers the death from a
        # server that is down (or came back with no record of the prompt).
        if wait_state is not None:
            jobs_state.clear_watcher_identity(wait_state)
        prompt_id = _submitted_prompt_id(execution)
        hint, slept_line = _ws_timeout_guidance(prompt_id)
        if renderer.is_pretty():
            pprint(
                f"[bold red]Error: WebSocket timed out after {timeout}s waiting for server response.[/bold red]\n"
                "[yellow]For long-running workflows, increase the timeout: comfy run --workflow <file> --timeout 300[/yellow]"
                + slept_line
            )
        details = {"timeout": timeout}
        if prompt_id is not None:
            details["prompt_id"] = prompt_id
        renderer.error(
            code="ws_timeout",
            message=f"WebSocket timed out after {timeout}s waiting for server response.",
            hint=hint,
            details=details,
        )
        raise typer.Exit(code=1)
    except (WebSocketException, ConnectionError, OSError) as e:
        if isinstance(e, BrokenPipeError):
            # A closed stdout is the consumer leaving, not the server dying —
            # let click/__main__ turn it into the documented silent exit 0 and
            # leave the just-written state record untouched. Same principle as
            # `completed_payload` being emitted outside this try.
            raise
        # If we closed the WebSocket ourselves in response to Ctrl-C, the recv
        # loop exits with a WebSocketException that *looks* like the server
        # vanished. Check the cancellation token first so we emit the right
        # error code (`cancelled`) instead of misleading users with
        # "check the server is still running".
        if token.is_set():
            if progress is not None:
                progress.stop()
            _mark_cancelled(wait_state)
            renderer.error(
                code="cancelled",
                message="Cancelled by user",
                exit_code=130,
            )
            raise typer.Exit(code=130) from e
        if renderer.is_pretty():
            pprint(f"[bold red]Error: Lost connection to ComfyUI server: {sanitize_markup(e)}[/bold red]")
        # The server died with a prompt of ours in flight: record that on the
        # submit-time state file and name the prompt in the emitted error, so
        # `comfy jobs status <id>` has something to consult afterwards.
        prompt_id = _submitted_prompt_id(execution)
        if prompt_id is not None and wait_state is not None:
            wait_state.status = "error"
            wait_state.error = {
                "code": "server_died",
                "message": f"Lost connection to ComfyUI while job {prompt_id} was running: {e}",
                "details": {},
            }
            # Same rule as the success path: report a state_file only when
            # this terminal write actually landed.
            path = _write_state(wait_state)
            renderer.error(
                code="ws_disconnected",
                message=f"Lost connection to ComfyUI server while job {prompt_id} was running: {e}",
                hint="check the server is still running; re-run the command",
                details={"prompt_id": prompt_id, "state_file": str(path) if path else None},
            )
            raise typer.Exit(code=1)
        renderer.error(
            code="ws_disconnected",
            message=f"Lost connection to ComfyUI server: {e}",
            hint="check the server is still running; re-run the command",
        )
        raise typer.Exit(code=1)
    finally:
        if progress is not None:
            progress.stop()
        # Best-effort close of the run WebSocket on every exit path. On the
        # async (no --wait) path connect() never ran so ws is None and this is
        # a no-op; it is idempotent with the SIGINT-token close wired above.
        _safe_close(execution)

    # Deliberately outside the try: the job is done and persisted, so a
    # BrokenPipeError from a closed stdout must surface as itself rather than
    # be mistaken for the server disconnecting (see `completed_payload`).
    if completed_payload is not None:
        if renderer.is_pretty():
            if completed_payload["outputs"]:
                pprint("[bold green]\nOutputs:[/bold green]")
                for f in completed_payload["outputs"]:
                    # Output paths are built from server-chosen filenames.
                    pprint(sanitize_markup(f))
            elapsed = timedelta(seconds=completed_payload["elapsed_seconds"])
            pprint(f"[bold green]\nWorkflow execution completed ({elapsed})[/bold green]")
        renderer.emit(completed_payload, command="run", where="local")


def _emit_queued_event(renderer, execution) -> None:
    """Emit the contractual local `queued` NDJSON stream event
    (docs/json-output.md#queued).

    Distinct from :func:`_announce_async_queued` below, which owns the pretty-printed
    status panel, the final `queued` envelope, and the live state tail — this
    is the per-line machine event a `--json-stream` consumer sees as soon as
    the server has accepted the prompt, on both the `--wait` and async paths.

    Lives in the caller rather than ``WorkflowExecution.queue()`` so it can be
    emitted *after* the job's state file is persisted — a consumer that sees
    this line can immediately `comfy jobs status <prompt_id>` / see the job in
    `jobs ls`, and a `BrokenPipeError` here can no longer abort setup before
    the durable record exists. The field set is unchanged.
    """
    renderer.event(
        "queued",
        prompt_id=execution.prompt_id,
        client_id=execution.client_id,
        validation_warnings=execution.validation_warnings,
        nodes=execution.workflow_manifest(),
    )


def _write_state(state):
    """Best-effort ``jobs_state.write``. Returns the path, or None if the
    write was skipped, the state dir was unwritable, or the prompt_id was
    unusable as a filename.

    A state-file failure must never fail an otherwise-successful run — same
    tolerance the async path gives a watcher that won't spawn. Swallowing
    ``ValueError`` matters now that ``--wait`` writes at SUBMIT: a server
    returning an id ``state_path()`` rejects must not stop us from watching
    the run it just accepted.
    """
    try:
        return jobs_state.write(state)
    except (OSError, ValueError) as e:
        # The caller gets a null `state_file` and no error, so this log line is
        # the only trail a swallowed failure leaves — and the one that names
        # the resolved path when the config root is unwritable. `LOG_LEVEL`
        # (comfy_cli.logging) surfaces it.
        logger.debug("job state write failed for %r, continuing: %s", getattr(state, "prompt_id", None), e)
        return None


def _reject_borrowed_wait(renderer, execution, wait: bool) -> None:
    """Refuse --wait on a borrowed client_id before execute() ever tries to
    connect, so the condition doesn't add a branch to that function's already
    at-ceiling cyclomatic complexity (see the mccabe ratchet note in
    pyproject.toml). Without this, execution.connect() would raise
    RuntimeError instead -- it refuses to open a websocket as a borrowed
    clientId, since that would evict the client this run submits on behalf
    of. cmdline.py already rejects --wait combined with --client-id before
    dispatch, so this is unreachable through the CLI; it exists for a
    programmatic caller that constructs WorkflowExecution directly with
    wait=True and a borrowed client_id, bypassing that validation.
    """
    if not (wait and execution.borrowed_client_id):
        return
    renderer.error(
        code="client_id_rejected",
        message=(
            f"refusing to open a websocket as borrowed clientId {execution.client_id!r}: "
            "it would evict the client this run submits on behalf of"
        ),
        hint="drop --client-id, or call without wait=True",
        details={"reason": "borrowed"},
    )
    raise typer.Exit(code=1)


def _mark_cancelled(state):
    """Record a user cancellation on the job state file (best effort).

    Returns the path written, or None when there is nothing to write — a
    Ctrl-C before ``queue()`` returned leaves ``state`` None, so there is no
    prompt_id to file it under, and a record that is ALREADY terminal is left
    alone. That last guard matters because the Ctrl-C handler is shared by the
    whole run: a Ctrl-C after the completion write has landed must not walk a
    ``completed`` job backwards to ``cancelled``.
    """
    if state is None or state.is_terminal:
        return None
    state.status = "cancelled"
    state.error = {"code": "cancelled", "message": "Cancelled by user", "details": {}}
    return _write_state(state)


def _mark_watch_exit(state, exit_code, execution):
    """Finalize the submit-time record when ``watch_execution`` ends the run by
    raising ``typer.Exit``: 130 is a server-side interrupt (``cancelled``),
    anything else is a node failure (``error``).

    The error envelope has already been rendered by the watcher, so this only
    moves the on-disk record off ``running``. Prefers the classified verdict
    ``on_error`` stashed on the execution; falls back to a generic
    ``execution_error`` when there isn't one (or it isn't a real dict — mocked
    executions hand back attribute stubs).
    """
    if state is None:
        return None
    if exit_code == 130:
        return _mark_cancelled(state)
    verdict = getattr(execution, "last_error", None)
    if not isinstance(verdict, dict):
        verdict = {
            "code": "execution_error",
            "message": "Workflow execution failed on the server",
            "details": {},
        }
    state.status = "error"
    state.error = verdict
    return _write_state(state)


def _ws_timeout_guidance(prompt_id: str | None) -> tuple[str, str]:
    """``(hint, pretty_line)`` for a ``ws_timeout``.

    `execution.connect()` raises the same timeout before anything is queued, so
    the `comfy jobs status` pointer is only offered when a job actually exists.
    """
    hint = "re-run with a larger --timeout (e.g. --timeout 300)"
    if prompt_id is None:
        return hint, ""
    hint += f"; if the machine slept, check `comfy jobs status {prompt_id}`"
    pretty_line = (
        "\n[yellow]If the machine slept mid-run, the job may still be running — check "
        f"`comfy jobs status {prompt_id}`. Keep long local batches awake with `caffeinate` (macOS).[/yellow]"
    )
    return hint, pretty_line


def _submitted_prompt_id(execution) -> str | None:
    """The prompt id if the server really returned one, else None.

    Mirrors ``jobs_state.write``'s defensiveness about mocked executions: a
    non-string id means no usable submit happened, so callers fall back to
    their pre-prompt_id behavior.
    """
    prompt_id = getattr(execution, "prompt_id", None)
    if isinstance(prompt_id, str) and prompt_id.strip():
        return prompt_id
    return None


def _journal_run(workflow: str, prompt_id, where: str) -> None:
    """Append the run-submit event to the governing project's run journal
    (anchored at cwd). Wrapped end-to-end: a journaling failure can never
    fail the run."""
    try:
        from comfy_cli import project as project_module

        p = project_module.find_project()
        if p is not None:
            project_module.journal(p, cmd="run", workflow=str(workflow), prompt_id=prompt_id, where=where)
    except Exception:  # noqa: BLE001 — best-effort by contract
        pass


def _load_workflow_or_exit(renderer, workflow, preloaded):
    """Resolve the ``(raw_workflow, workflow_name, is_ui, checkpoint_user_set)``
    quadruple that opens both :func:`execute` and :func:`execute_cloud`: honor
    an in-memory ``preloaded`` graph when present, else load from disk —
    mapping a load failure to a rendered error + ``typer.Exit(1)``.
    ``checkpoint_user_set`` is always False for a disk load; it only carries
    meaning for the bundled ``--prompt`` default's preloaded graph."""
    if preloaded is not None:
        return preloaded
    try:
        raw_workflow, workflow_name, is_ui = _load_workflow_file(workflow)
        return raw_workflow, workflow_name, is_ui, False
    except WorkflowLoadError as e:
        renderer.error(code=e.code, message=str(e), hint=e.hint)
        raise typer.Exit(code=1) from e


def _init_queued_state(prompt_id, client_id, workflow_name, *, where, compose_meta, targets=None, **where_fields):
    """Create + persist the initial ``queued`` job state. Shared by the local
    async path and the cloud non-wait path — the ``--wait`` paths (local and
    cloud) build the state inline instead, since they also stamp their own
    watcher pid + create_time before the first write.

    ``where_fields`` carries the target-specific locators (``host``/``port`` for
    local, ``base_url`` for cloud). Returns the ``(state, state_file)`` pair,
    whose second element is None when the write could not land.

    ``targets`` is the ``(output_node_ids, run_graph, ids_checked,
    graph_output_node_ids)`` tuple of
    a cloud ``--output-node-ids`` run, recorded so ``comfy jobs watch`` can
    judge the finished job; see :func:`_record_targets`.

    The write goes through ``_write_state``, not ``jobs_state.write`` directly,
    and that is load-bearing: both callers run *after* the server accepted the
    prompt, and the local one runs inside the ``except (WebSocketException,
    ConnectionError, OSError)`` block's try. A raw call let a purely local
    filesystem error — a config root resolved outside the sandbox, a read-only
    or missing directory — surface to the caller as ``ws_disconnected`` with a
    "re-run the command" hint, which an agent caller obeys, submitting another
    GPU job for a prompt that was already queued. On the cloud side, where
    there is no handler at all, the same raw call turned an accepted billable
    job into an uncaught traceback. A state-file failure costs the caller the
    durable record (``state_file`` comes back null) and nothing else."""
    state = jobs_state.new(
        prompt_id=prompt_id,
        client_id=client_id,
        workflow=workflow_name,
        where=where,
        **where_fields,
    )
    state.item_map = (compose_meta or {}).get("items")
    if targets is not None:
        _record_targets(state, *targets)
    state_file = _write_state(state)
    return state, state_file


def _record_targets(
    state, output_node_ids, run_graph: dict, ids_checked: bool, graph_output_node_ids: list[str] | None = None
) -> None:
    """Stamp a ``--output-node-ids`` run's targets on its job record. A no-op
    for an untargeted run, so its record keeps the null defaults.
    ``graph_output_node_ids`` (output-class nodes of the whole graph) is kept
    because ``comfy jobs watch`` has no node catalog to tell them apart."""
    if not output_node_ids:
        return
    state.output_node_ids = list(output_node_ids)
    state.run_graph_node_ids = [str(nid) for nid in run_graph]
    state.output_node_ids_checked = bool(ids_checked)
    state.graph_output_node_ids = list(graph_output_node_ids) if graph_output_node_ids is not None else None


def _announce_async_queued(
    prompt_id,
    client_id,
    workflow_name,
    *,
    where,
    watch_command,
    state_file,
    watcher_spawned,
    locator_fields,
    note=None,
):
    """Async-submit ``queued`` tail shared by the local async path and the
    cloud non-wait path: the pretty status panel (+ watcher-failure warning),
    the machine-readable ``queued`` envelope, and the brief live state tail.

    The divergent bits stay at the call sites and arrive via parameters:
    ``watch_command`` (the ``comfy jobs watch …`` hint, with ``--where cloud``
    for cloud) and ``locator_fields`` (``host``/``port`` for local,
    ``base_url`` for cloud). The envelope keys shared by both targets —
    ``state_file`` and ``watcher_spawned`` (docs/json-output.md: "the same on
    both targets, ``watcher_spawned`` included") — are stamped here, after the
    locator, so the field order of the public agent-mode JSON contract stays
    verbatim per target and the two call sites cannot drift apart on them."""
    renderer = get_renderer()
    if renderer.is_pretty():
        from comfy_cli.output.glyphs import status_glyph

        # `state_file` is None when the record could not be written. Printing
        # the bare value gives a human "state    None" with no explanation, on
        # a run that otherwise succeeded.
        state_line = state_file if state_file else "[dim]not written — track by prompt_id[/dim]"
        pprint(
            # `prompt_id` is server-chosen, and it appears TWICE here: on its
            # own line, and again inside `watch_command`, which both callers
            # build as `comfy jobs watch <prompt_id>`. A value carrying Rich
            # markup raises MarkupError at either sink — aborting pretty output
            # for a job that was already accepted — or injects into the
            # terminal, so both are escaped.
            f"{status_glyph('queued')} [dim]{sanitize_markup(prompt_id)}[/dim]\n"
            f"  [dim]workflow [/dim]{workflow_name}\n"
            f"  [dim]watch    [/dim][cyan]{sanitize_markup(watch_command)}[/cyan]\n"
            f"  [dim]state    [/dim]{state_line}"
        )
        if not watcher_spawned:
            pprint("[yellow]⚠ Background watcher could not start; poll manually with `comfy jobs status`[/yellow]")
        if note:
            pprint(f"  [dim]{sanitize_markup(note)}[/dim]")
    renderer.emit(
        {
            "workflow": workflow_name,
            "status": "queued",
            "prompt_id": prompt_id,
            "client_id": client_id,
            "outputs": [],
            "elapsed_seconds": None,
            **locator_fields,
            "state_file": str(state_file) if state_file else None,
            # Lets a consumer know whether something is keeping the state file
            # fresh, or whether it must poll `comfy jobs status` itself.
            "watcher_spawned": watcher_spawned,
            **({"note": note} if note else {}),
        },
        command="run",
        where=where,
    )
    # Pretty mode: brief live tail so the user sees the job move through
    # "allocated → executing → completed" before the foreground exits. The
    # background watcher keeps writing the state file after we return.
    _tail_state_file(prompt_id)


def _count_output_nodes(workflow: dict, object_info: dict) -> int | None:
    """Count nodes in ``workflow`` whose class is an output node, per
    ``object_info``. Returns None when object_info is empty/unknown so callers
    can skip the diff rather than reporting a bogus 0."""
    if not object_info:
        return None
    count = 0
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        ct = node.get("class_type")
        spec = object_info.get(ct) if isinstance(ct, str) else None
        if isinstance(spec, dict) and spec.get("output_node") is True:
            count += 1
    return count


def _output_class_node_ids(workflow: dict, object_info: dict) -> list[str] | None:
    """Ids of the nodes in ``workflow`` whose class is an output node, per
    ``object_info``. None when object_info is empty/unknown, so callers can
    tell "no output nodes" from "could not check"."""
    if not object_info:
        return None
    ids = []
    for nid, node in workflow.items():
        ct = node.get("class_type") if isinstance(node, dict) else None
        spec = object_info.get(ct) if isinstance(ct, str) else None
        if isinstance(spec, dict) and spec.get("output_node") is True:
            ids.append(str(nid))
    return ids


def parse_output_node_ids(raw: str | list[str]) -> list[str]:
    """Split ``--output-node-ids`` value(s) (``"9,12"``, or one string per
    repeated flag) into node ids, in order, without blanks or repeats."""
    values = [raw] if isinstance(raw, str) else raw
    parts = (part.strip() for value in values for part in value.split(","))
    return list(dict.fromkeys(part for part in parts if part))


def _targets_field(output_node_ids: list[str] | None) -> dict:
    """``{"partial_execution_targets": [...]}`` for a targeted run, else ``{}``
    — merged into the preview so it shows what the submit would send."""
    return {"partial_execution_targets": list(output_node_ids)} if output_node_ids else {}


def _print_preview(renderer, workflow: dict, workflow_name: str, output_node_ids, *, where: str) -> None:
    """The ``--print-prompt`` output. Pretty mode keeps stdout the bare graph
    (pipeable JSON) and names the targets on stderr."""
    if renderer.is_pretty():
        print(json.dumps(workflow, indent=2, ensure_ascii=False))
        if output_node_ids:
            print(f"partial_execution_targets: {', '.join(output_node_ids)}", file=sys.stderr)
    else:
        renderer.emit(
            {"workflow": workflow_name, "status": "preview", "prompt": workflow, **_targets_field(output_node_ids)},
            command="run",
            where=where,
        )


def _validate_output_node_ids_or_exit(renderer, workflow: dict, object_info: dict, node_ids: list[str]) -> None:
    """Reject ``--output-node-ids`` that name no node in the submitted graph, or
    a node whose class is not an output node. ComfyUI quietly drops a target
    that is not an output node, so without this a typo runs nothing (or the
    wrong thing) instead of failing. The output-node check needs object_info;
    with none (`--print-prompt`, or a catalog that failed to load) only
    existence is checked, and a class object_info does not know is left to the
    preflight's unknown-node error."""
    unknown = [nid for nid in node_ids if not isinstance(workflow.get(nid), dict)]
    if unknown:
        renderer.error(
            code="invalid_output_node_ids",
            message=f"--output-node-ids names node(s) not in the workflow: {', '.join(unknown)}",
            hint="pass ids of output nodes (e.g. SaveImage) from the submitted API-format graph; "
            "`comfy run --print-prompt` shows it",
            details={"unknown_node_ids": unknown, "non_output_node_ids": []},
        )
        raise typer.Exit(code=1)
    if not object_info:
        return
    non_output = []
    for nid in node_ids:
        ct = workflow[nid].get("class_type")
        spec = object_info.get(ct) if isinstance(ct, str) else None
        if isinstance(spec, dict) and spec.get("output_node") is not True:
            non_output.append(nid)
    if non_output:
        renderer.error(
            code="invalid_output_node_ids",
            message=f"--output-node-ids names node(s) that are not output nodes: {', '.join(non_output)}",
            hint="target output nodes (e.g. SaveImage, PreviewImage); ComfyUI runs whatever they depend on",
            details={"unknown_node_ids": [], "non_output_node_ids": non_output},
        )
        raise typer.Exit(code=1)


def _returned_output_node_count(record: dict) -> int:
    """How many distinct nodes actually produced outputs in the cloud history
    record. The record's ``outputs`` map is keyed by node id."""
    outputs = record.get("outputs") or {}
    if not isinstance(outputs, dict):
        return 0
    return sum(1 for v in outputs.values() if isinstance(v, dict) and v)


def _nodes_with_outputs(record: dict) -> list[str]:
    """Ids of the nodes that actually produced something in the cloud history
    record: an entry with at least one non-empty output list. ``{"images": []}``
    is a node that ran and produced nothing, and ``animated`` is a flag core
    emits alongside images, not an output (same skip as
    ``extract_output_entries``). Non-file lists such as ``text`` count."""
    outputs = record.get("outputs") or {}
    if not isinstance(outputs, dict):
        return []
    return [
        str(nid)
        for nid, entry in outputs.items()
        if isinstance(entry, dict)
        and any(key != "animated" and isinstance(value, list) and value for key, value in entry.items())
    ]


def _targeted_run_warnings(
    record: dict,
    output_node_ids: list[str],
    run_graph: dict,
    ids_checked: bool,
    graph_output_node_ids: list[str] | None = None,
) -> list[dict]:
    """Warnings for a ``--output-node-ids`` cloud run, judged on its targets.

    ``partial_execution`` when a target produced nothing: the rest of the graph
    was never meant to run, so neither an untargeted output node that stayed
    empty nor outputs from one standing in for a target count. Emitted even
    when ``ids_checked`` is false (no object_info, so the ids were only checked
    to exist), with wording that allows a target may not be an output node.

    ``partial_execution_targets_ignored`` when a node outside the targets'
    subgraph produced outputs: the server ran more than was asked for (one
    that predates ``partial_execution_targets`` drops it and runs the whole
    graph, including any branch the user meant to skip). Only output-class
    nodes count when ``graph_output_node_ids`` is known: at the end of a run
    ComfyUI replays the cached previews of intermediate-output nodes (Crop
    Image, Painter, ...) outside the targets too, and those alone do not mean
    the whole graph ran. Without the node catalog every producing node counts."""
    produced = _nodes_with_outputs(record)
    missing = [nid for nid in output_node_ids if nid not in produced]
    warnings: list[dict] = []
    if missing:
        message = (
            f"targeted {len(output_node_ids)} output node(s) but the cloud returned outputs for only "
            f"{len(output_node_ids) - len(missing)}; no outputs from node(s) {', '.join(missing)}"
        )
        message += (
            " (pruned server-side, likely failed validation)"
            if ids_checked
            else " (pruned server-side, or not output nodes: their class could not be checked)"
        )
        warnings.append(
            {
                "code": "partial_execution",
                "message": message,
                "submitted_output_nodes": len(output_node_ids),
                "returned_output_nodes": len(output_node_ids) - len(missing),
                "missing_output_node_ids": missing,
            }
        )
    untargeted = [nid for nid in produced if nid not in run_graph]
    if graph_output_node_ids is not None:
        output_class = set(graph_output_node_ids)
        untargeted = [nid for nid in untargeted if nid in output_class]
    if untargeted:
        warnings.append(
            {
                "code": "partial_execution_targets_ignored",
                "message": (
                    f"ran with --output-node-ids but node(s) outside the targets also produced outputs: "
                    f"{', '.join(untargeted)}; the server likely ignored partial_execution_targets and ran "
                    "the whole graph"
                ),
                "untargeted_output_node_ids": untargeted,
            }
        )
    return warnings


def _cloud_ended_record(job_status: dict) -> dict | None:
    """Final record for a cloud job its /jobs/<id> status shows failed or cancelled, else None.

    A job that fails before it executes (a missing input image, say) may never
    get a done history record, so the history poll alone waits it out to the
    silence timeout. Failed and cancelled jobs get a record built from the
    jobs-endpoint body, carrying its error, in the shape the terminal-status
    code in ``execute_cloud`` reads.

    A completed job deliberately returns None: its outputs are in the history
    record, and the jobs endpoint can report ``completed`` while the history
    fetched in the same poll is still a running one, so success is left to the
    history poll's own done check.
    """
    raw = str(job_status.get("status") or "").lower()
    state = jobs_state.CLOUD_STATUS_ALIASES.get(raw)
    if state in ("error", "cancelled"):
        return {
            "status": {"status_str": state},
            "execution_error": job_status.get("execution_error"),
            "error_message": job_status.get("error_message"),
            "outputs": {},
        }
    return None


def _refuse_catalog(renderer, e, *, preview: bool = False) -> None:
    """End the run with ``cloud_project_refused`` for a refused ``/object_info`` fetch; a preview carries on."""
    from comfy_cli.command._cloud_errors import cloud_project_refused_error

    if preview:
        return
    renderer.error(
        **cloud_project_refused_error(
            e.project_id, e.reason, e.server_message, {"status": e.status, "operation": "object_info"}
        )
    )
    raise typer.Exit(code=1) from e


def execute_cloud(
    workflow: str,
    *,
    wait: bool = False,
    verbose: bool = False,
    timeout: int = 600,
    notify: bool = False,
    print_prompt: bool = False,
    workflow_id: str | None = None,
    preloaded: tuple[dict, str, bool, bool] | None = None,
    allow_spend: bool = False,
    output_node_ids: list[str] | None = None,
):
    """Run a workflow against Comfy Cloud via the stored OAuth session.

    Uses the unified :class:`comfy_cli.comfy_client.Client` — same surface as
    local, just a different :class:`comfy_cli.target.Target`.

    ``preloaded`` short-circuits file loading with an in-memory API-format graph
    (the ``comfy run --prompt`` injected default), mirroring :func:`execute`.
    """
    from comfy_cli.comfy_client import Client, CloudProjectRefused, HTTPError, Unauthenticated, _group_outputs
    from comfy_cli.command._cloud_errors import (
        cloud_project_refused_error,
        cloud_unauthorized_error,
        emit_status_error,
        free_tier_refusal,
        insufficient_scope_error,
        poll_payment_required_error,
    )
    from comfy_cli.target import resolve_target

    renderer = get_renderer()
    raw_workflow, workflow_name, is_ui, checkpoint_user_set = _load_workflow_or_exit(renderer, workflow, preloaded)

    # The cloud object_info snapshot is used twice below (UI→API conversion and
    # checkpoint resolution/preflight). `_load_from_target` is a live, uncached
    # HTTPS fetch, so load it at most once and share it across both. `None`
    # means "not fetched yet" — distinct from a fetched-but-empty snapshot,
    # which must NOT trigger a second round-trip.
    cloud_object_info: dict | None = None

    # Captured before the conversion below replaces `raw_workflow` with the API
    # graph: the canvas graph rides the submit as extra_pnginfo.
    submit_extra_data = ui_workflow_extra_data(raw_workflow) if is_ui else None

    if is_ui:
        # Frontend-format workflows (the `nodes`+`links` shape from the canvas
        # exporter and `comfy templates fetch`) have to be lowered to the API
        # shape before submit. We do it client-side using the cloud snapshot
        # of object_info — the cloud server has no /workflow/convert endpoint.
        # Routed through resilient_load_object_info so COMFY_OBJECT_INFO_FILE
        # (a pre-warmed/baked catalog, e.g. from an agent host) is honored
        # before falling back to a live multi-MB /object_info fetch.
        from comfy_cli.cql.loader import resilient_load_object_info

        if renderer.is_pretty():
            pprint("[yellow]Detected UI-format workflow, converting to API format…[/yellow]")
        try:
            object_info = cloud_object_info = resilient_load_object_info(mode="cloud")
        except CloudProjectRefused as e:
            _refuse_catalog(renderer, e)
        except Exception as e:  # noqa: BLE001
            renderer.error(
                code="cql_no_graph",
                message=f"could not load cloud object_info for conversion: {e}",
                hint="object_info is fetched live — check your cloud sign-in and connection then retry, or run against a local server",
            )
            raise typer.Exit(code=1) from e
        try:
            raw_workflow = convert_ui_to_api(raw_workflow, object_info)
        except WorkflowConversionError as e:
            renderer.error(
                code="conversion_error",
                message=f"Workflow conversion failed: {e}",
                hint="use ComfyUI's 'File > Export (API)' to save as API format and retry",
            )
            raise typer.Exit(code=1) from e
        except Exception as e:  # noqa: BLE001
            renderer.error(
                code="conversion_crash",
                message=f"Workflow conversion crashed unexpectedly: {type(e).__name__}: {e}",
                hint="report this at https://github.com/Comfy-Org/comfy-cli/issues",
            )
            raise typer.Exit(code=1) from e
        if not raw_workflow:
            renderer.error(
                code="workflow_empty",
                message="Workflow conversion produced no executable nodes",
            )
            raise typer.Exit(code=1)
        # Same signal the local path emits at this point (docs/json-output.md
        # "converted"): the input was a UI export and was lowered client-side.
        renderer.event("converted", node_count=len(raw_workflow))

    kind, parsed_workflow = _classify_api_workflow(raw_workflow)
    if kind != "ok":
        renderer.error(
            code="workflow_not_api_format",
            message="Specified workflow does not appear to be an API workflow json file",
            hint="use 'File > Export (API)' in the ComfyUI frontend",
        )
        raise typer.Exit(code=1)

    # Strip the compose/1 provenance block before preflight + submit, keeping
    # its foreach item map to stash on the job state at submit time.
    compose_meta = pop_compose_meta(parsed_workflow)

    # Cloud path uses cached/bundled object_info (no live server needed). Load
    # it up front so checkpoint resolution can run BEFORE the preview/print
    # below — the audit trail must advertise the graph we actually submit.
    # Already fetched above when the workflow arrived in UI format.
    if cloud_object_info is None:
        try:
            # Deliberately `_load_from_target`, not `resilient_load_object_info`:
            # the resilient loader resolves a Target to build its cache key, and
            # the spend gate below must fire before ANY cloud credential is
            # resolved — `test_cloud_partner_node_machine_mode_fails_closed`
            # pins that. Trade-off: COMFY_OBJECT_INFO_FILE is honored on the
            # UI-conversion path above but not on this API-format fallback.
            from comfy_cli.cql.engine import _load_from_target

            cloud_object_info = _load_from_target(mode="cloud")
        except CloudProjectRefused as e:
            # The preview submits nothing, so it degrades like any other catalog failure.
            _refuse_catalog(renderer, e, preview=print_prompt)
            cloud_object_info = {}
        except Exception:  # noqa: BLE001
            cloud_object_info = {}

    # Runtime checkpoint resolution for the bundled `--prompt` default (mirrors
    # the local path): swap the pinned checkpoint for one Comfy Cloud actually
    # has. Guarded to the bundled default and skipped when the user pinned the
    # checkpoint explicitly. Cloud fails open on an empty enum (per-job models).
    if preloaded is not None and workflow_name == "default_text2img" and not checkpoint_user_set:
        _resolve_default_checkpoint_or_exit(renderer, parsed_workflow, cloud_object_info, where="cloud")

    # Stream mode: emit the workflow graph so agents have a complete audit
    # trail of what the CLI is about to submit (no-op otherwise). Emitted
    # unconditionally, like the local path — docs/json-output.md documents
    # `prompt_preview` in every stream except the pre-flight-failure archetype,
    # so gating it behind --print-prompt made the cloud stream undocumented.
    renderer.event("prompt_preview", prompt=parsed_workflow, **_targets_field(output_node_ids))

    if output_node_ids:
        _validate_output_node_ids_or_exit(renderer, parsed_workflow, cloud_object_info, output_node_ids)

    if print_prompt:
        # Documented dry-run: show the API-format graph that WOULD be sent and
        # exit WITHOUT POSTing. Mirrors local execute()'s print_prompt branch,
        # including returning (rather than raising `typer.Exit(0)`) so both
        # targets end this stream the same way.
        _print_preview(renderer, parsed_workflow, workflow_name, output_node_ids, where="cloud")
        return

    # Only the targets' subgraph runs on a targeted submit (see `execute`).
    run_graph = target_subgraph(parsed_workflow, output_node_ids) if output_node_ids else parsed_workflow

    # Spend gate: the cloud also bills partner-API nodes, so apply the
    # same consent interlock as the local path before authenticating/submitting.
    # Fail-open on detection (empty cloud object_info → no gate), and fire before
    # preflight's library lookup and Client(), so a refusal never resolves a
    # cloud credential.
    partner_nodes = _consent_partner_nodes(
        parsed_workflow, cloud_object_info, _detect_partner_nodes(run_graph, cloud_object_info), output_node_ids
    )
    _spend_gate(
        renderer,
        partner_nodes,
        allow_spend,
        details={"partner_nodes": partner_nodes, "where": "cloud"},
    )

    # Pre-submit validation via pure-Python CQL engine. Cloud's object_info never
    # lists the workspace's uploaded models, so a model value it refuses is first
    # looked up in the workspace's library; credentials are resolved only then,
    # after the spend gate above.
    from comfy_cli import cloud_own_models

    _preflight_validate(
        renderer,
        run_graph,
        cloud_object_info,
        target_label="cloud",
        where="cloud",
        submitted_workflow=parsed_workflow,
        own_models=cloud_own_models.for_cloud(),
    )

    target = resolve_target(where="cloud")
    try:
        client = Client(target, timeout=float(timeout))
    except Unauthenticated as e:
        renderer.error(code="cloud_unauthorized", message=str(e), hint="run: comfy cloud login")
        raise typer.Exit(code=1) from e

    client_id = str(uuid.uuid4())
    start = time.time()

    if wait and renderer.is_pretty():
        pprint(f"[dim]▸[/dim] Executing [cyan]{workflow_name}[/cyan] on Comfy Cloud")
        pprint(f"[dim]  base_url: {target.base_url}[/dim]")

    # NOTE: no machine event is emitted here. This used to announce the submit
    # with `queued` (async) / `executing` (--wait) carrying {workflow, base_url}
    # — both wrong per docs/json-output.md: `queued` means "the server accepted
    # the prompt" (so it cannot precede the POST), and `executing` is a per-node
    # event. The contractual `queued` is emitted after submit *and* after the
    # job state file is written, below.

    submit = _submit_cloud_prompt(
        renderer,
        client,
        target,
        parsed_workflow,
        client_id,
        wait=wait,
        workflow_id=workflow_id,
        output_node_ids=output_node_ids,
        submit_extra_data=submit_extra_data,
    )

    if submit.node_errors:
        # Parse per-node errors into readable hint lines. Every field here is
        # server-supplied and only documented by convention, so each level is
        # shape-checked rather than duck-typed: an AttributeError escaping this
        # loop would abort the process with a traceback and no envelope at all,
        # breaking the "exactly one terminal envelope" guarantee this contract
        # rests on. A record that isn't the documented dict still gets a line,
        # since it is preserved in `details.node_errors` too.
        hint_lines = []
        for nid, record in submit.node_errors.items():
            if not isinstance(record, dict):
                hint_lines.append(f"node {nid}: {record}")
                continue
            ct = record.get("class_type", "unknown")
            errors = record.get("errors") or []
            if not isinstance(errors, list):
                errors = [errors]
            for err in errors:
                if isinstance(err, dict):
                    detail = err.get("details", "") or err.get("message", "")
                else:
                    detail = err
                hint_lines.append(f"node {nid} ({ct}): {detail}")
        renderer.error(
            code="prompt_rejected",
            message=f"Cloud server rejected {len(submit.node_errors)} node(s)",
            hint="\n".join(hint_lines) if hint_lines else "inspect node_errors in details",
            # Documented shape (docs/json-output.md#node_errors-shape): an array
            # of self-contained records carrying `node_id`, not the server's
            # id-keyed dict. Same transform the local path applies.
            details={"node_errors": _node_errors_to_list(submit.node_errors)},
        )
        raise typer.Exit(code=1)

    # The contractual `queued`: the server has the prompt. Same shape the local
    # path emits (docs/json-output.md#queued), plus `base_url` so a cloud
    # consumer still learns the target. `validation_warnings` is always empty
    # here — unlike local, the cloud treats any `node_errors` on an accepted
    # submit as a hard `prompt_rejected` above, so a partially-valid graph
    # never reaches this line.
    #
    # Deliberately NOT emitted at this point: both branches below emit it only
    # once the job's state file (and, on the async branch, the watcher) exist.
    # A `BrokenPipeError` here — `comfy run --where cloud --json-stream … |
    # head -n1`, where the NDJSON renderer flushes every line — used to abort
    # setup before `jobs_state.write` ran while `__main__` still exited 0,
    # leaving a billable cloud job with no journal entry, state file or watcher.
    def _emit_queued_cloud() -> None:
        renderer.event(
            "queued",
            prompt_id=submit.prompt_id,
            client_id=client_id,
            validation_warnings=[],
            nodes=workflow_manifest(parsed_workflow),
            base_url=target.base_url,
        )

    # The CLI's own follow-up commands must ask the project the job went to.
    watch_command = f"comfy jobs watch {submit.prompt_id} --where cloud" + (
        f" --cloud-project {shlex.quote(target.project_id)}" if target.project_id else ""
    )

    if not wait:
        _, state_file = _init_queued_state(
            submit.prompt_id,
            client_id,
            workflow_name,
            where="cloud",
            compose_meta=compose_meta,
            targets=(
                output_node_ids,
                run_graph,
                bool(cloud_object_info),
                _output_class_node_ids(parsed_workflow, cloud_object_info),
            ),
            base_url=target.base_url,
        )
        _journal_run(workflow_name, submit.prompt_id, "cloud")
        # Same rule as the local async branch, and it matters more here: the
        # watcher inherits COMFY_CLOUD_AUTH_TOKEN / COMFY_CLOUD_API_KEY and
        # outlives us, so launching one that can read no record is a
        # credential-holding orphan for nothing.
        watcher_spawned = state_file is not None and _spawn_watcher(
            submit.prompt_id, where="cloud", notify=notify, project_id=target.project_id
        )
        # Durable record + watcher exist: safe to announce.
        _emit_queued_cloud()
        _announce_async_queued(
            submit.prompt_id,
            client_id,
            workflow_name,
            where="cloud",
            watch_command=watch_command,
            state_file=state_file,
            watcher_spawned=watcher_spawned,
            locator_fields={"base_url": target.base_url},
            # Nothing judges the returned outputs at submit time, so say
            # where the --output-node-ids check happens instead.
            # Only when the targets reached the state file: without it the
            # watch has nothing to judge against.
            note=(
                f"--output-node-ids is checked when the job finishes: run `{watch_command}` "
                "to see whether the server ran only the targets"
                if output_node_ids and state_file is not None
                else None
            ),
        )
        return

    # --wait: poll the cloud API directly from the foreground process. No
    # watcher subprocess is spawned — this process is the watcher, so it
    # stamps its own pid + create_time on the submit-time record. Every
    # in-process exit below (timeout, auth failure, HTTP error, Ctrl-C,
    # failure, success) writes a terminal state the reap ignores; only an
    # external kill leaves the record non-terminal, and its now-dead pid is
    # what lets `jobs ls`'s stale-watcher reap finalize it as
    # `watcher_crashed` instead of stranding it `running` forever.
    state = jobs_state.new(
        prompt_id=submit.prompt_id,
        client_id=client_id,
        workflow=workflow_name,
        where="cloud",
        base_url=target.base_url,
    )
    state.item_map = (compose_meta or {}).get("items")
    _record_targets(
        state,
        output_node_ids,
        run_graph,
        bool(cloud_object_info),
        _output_class_node_ids(parsed_workflow, cloud_object_info),
    )
    jobs_state.stamp_watcher_identity(state)
    state_file = jobs_state.write(state)
    _journal_run(workflow_name, submit.prompt_id, "cloud")

    # Announced once the record is durable, and *outside* the polling try below
    # — none of its handlers should ever see (and rewrite state for) a
    # BrokenPipeError raised by this emit. It propagates to click/`__main__`,
    # which exits 0 silently, with the job already recorded.
    _emit_queued_cloud()

    # Guard every exit from here on. `Client._request` only converts
    # `urllib.error.HTTPError`, so a DNS failure, a connection reset, a TLS
    # error or a non-JSON body from `wait_for_completion` escapes as a bare
    # `URLError`/`OSError`/`ValueError` and matches none of the handlers
    # below; `extract_outputs` and the rendering after them are likewise
    # unguarded. Such an escape kills this process with the record still
    # non-terminal AND stamped, which is exactly what the next `jobs ls`
    # reaps to `error`/`watcher_crashed` — asserting a crash verdict about a
    # CLOUD job that is very likely still running server-side and that
    # `comfy jobs status <id> --where cloud` could otherwise reconcile
    # against the API. Dropping the stamp on the way out leaves what an
    # un-stamped `--wait` left before: a non-terminal record nobody is
    # watching. Every handled exit below writes a terminal record first, and
    # `clear_watcher_identity` re-reads under the lock and no-ops on those.
    try:
        try:
            # The latest /jobs/<id> body, kept so `_ended` can read the status
            # `_probe` fetched without a second request per poll. A probe that
            # raises (swallowed by the wait loop) leaves the previous body in
            # place for one poll; that body is a non-terminal status or the same
            # terminal one, so acting on it is harmless.
            last_job: dict = {}

            def _probe():
                st = client.get_job_status(submit.prompt_id)
                last_job.clear()
                if not st:
                    return None
                last_job.update(st)
                return (st.get("status"), st.get("progress"), st.get("queue_position"))

            def _ended(_history):
                return _cloud_ended_record(last_job)

            record = client.wait_for_completion(
                submit.prompt_id, timeout=float(timeout), progress_probe=_probe, ended_probe=_ended
            )
        except TimeoutError as e:
            state.status = "error"
            state.error = {"code": "cloud_timeout", "message": str(e)}
            jobs_state.write(state)
            renderer.error(
                code="cloud_timeout",
                message=str(e),
                hint=f"the cloud job went silent for {timeout}s; raise --timeout or watch via `{watch_command}`",
                details={"prompt_id": submit.prompt_id},
            )
            raise typer.Exit(code=1) from e
        except Unauthenticated as e:
            state.status = "error"
            state.error = {"code": "cloud_unauthorized", "message": str(e)}
            jobs_state.write(state)
            renderer.error(code="cloud_unauthorized", message=str(e), hint="run: comfy cloud login")
            raise typer.Exit(code=1) from e
        except HTTPError as e:
            follow_up = (
                f"follow the job already submitted with `{watch_command}`;"
                " do not re-run, that would submit a second job"
            )
            if isinstance(e, CloudProjectRefused):
                # Like a 429 below: the job was accepted and its outcome is
                # unknown, so the record stays non-terminal for a later poll.
                state.error = cloud_project_refused_error(
                    e.project_id,
                    e.reason,
                    e.server_message,
                    {"status": e.status, "prompt_id": submit.prompt_id},
                    submitted_prompt_id=submit.prompt_id,
                )
            elif e.status == 401 and target.is_cloud:
                # The server accepted the job. Keep it pollable after the user fixes the credential.
                state.error = cloud_unauthorized_error(
                    {"status": 401, "prompt_id": submit.prompt_id}, next_step=follow_up
                )
            elif e.status == 429:
                # Throttled polling says nothing about the job, which was
                # accepted and may still be running. Leave the record
                # non-terminal, like the detached watcher does, so the next
                # successful status poll finishes it and clears this error.
                # The outer handler drops our watcher stamp on the way out, so
                # the stale-watcher reap won't call it crashed.
                from comfy_cli.command._cloud_errors import rate_limited_error

                state.error = rate_limited_error(
                    "poll", e.retry_after, {"prompt_id": submit.prompt_id}, next_step=follow_up
                )
            else:
                state.status = "error"
                # Record the same verdict ``emit_status_error`` renders below
                # (re-login, or the free-tier API-key refusal), so a later
                # `comfy jobs status` / `comfy jobs ls` keeps the reason.
                state.error = (
                    insufficient_scope_error(
                        e.status,
                        e.body,
                        getattr(e, "www_authenticate", None),
                        details={"status": e.status, "prompt_id": submit.prompt_id},
                    )
                    or free_tier_refusal("poll", e.status, e.body, {"status": e.status, "prompt_id": submit.prompt_id})
                    or (
                        poll_payment_required_error(
                            submit.prompt_id,
                            e.status,
                            e.body,
                            {"status": e.status},
                            cloud_project=target.project_id,
                        )
                        if e.status == 402
                        else None
                    )
                    or {"code": "cloud_http_error", "message": str(e)}
                )
            jobs_state.write(state)
            if isinstance(e, CloudProjectRefused):
                renderer.error(**state.error)
                raise typer.Exit(code=1) from e
            emit_status_error(
                renderer,
                status=e.status,
                retry_after=e.retry_after,
                operation="poll",
                message=f"Cloud server error while polling (HTTP {e.status}): {e.message}",
                hint=None,
                details={"status": e.status, "prompt_id": submit.prompt_id},
                rate_limited_next_step=follow_up,
                unauthorized_next_step=follow_up,
                scope_body=e.body,
                www_authenticate=getattr(e, "www_authenticate", None),
                is_cloud=target.is_cloud,
                submitted_prompt_id=submit.prompt_id,
                cloud_project=target.project_id,
            )
            raise typer.Exit(code=1) from e
        except KeyboardInterrupt:
            state.status = "cancelled"
            jobs_state.write(state)
            renderer.error(code="cancelled", message="Cancelled by user", exit_code=130)
            raise typer.Exit(code=130)

        # Determine the terminal status from the record.
        node_outputs = client.extract_outputs(record)
        output_urls = [o["url"] for o in node_outputs]
        exec_status = record.get("status") or record.get("execution_status") or {}
        if isinstance(exec_status, dict):
            status_str = exec_status.get("status_str", "")
        else:
            status_str = str(exec_status).lower()

        if status_str == "cancelled":
            state.status = "cancelled"
            state_file = jobs_state.write(state)
            renderer.error(
                code="cancelled",
                message="Workflow execution was cancelled",
                details={"prompt_id": submit.prompt_id, "status": status_str},
                exit_code=130,
            )
            raise typer.Exit(code=130)

        if status_str in ("error", "failed"):
            verdict = execution_errors.classify(
                record.get("execution_error") or record.get("error_message") or status_str
            )
            state.status = "error"
            state.error = {
                "code": verdict["code"],
                "message": verdict["message"],
                "details": verdict["details"],
            }
            state_file = jobs_state.write(state)
            renderer.error(
                code=verdict["code"],
                message=verdict["message"],
                hint=verdict["hint"],
                details={"prompt_id": submit.prompt_id, "status": status_str, **verdict["details"]},
            )
            raise typer.Exit(code=1)

        # Success path.
        state.status = "completed"
        state.outputs = output_urls
        # Stash the full node-keyed history record for downstream consumers
        # (grouped outputs, item-named downloads).
        state.record = record
        state_file = jobs_state.write(state)

        end = time.time()

        # Silent-partial-execution guard: the cloud prunes branches that fail
        # server-side validation and still reports `completed`. Diff the output
        # nodes we submitted against the ones that actually returned outputs so a
        # vanished branch surfaces instead of passing as a clean success.
        warnings: list[dict] = []
        if output_node_ids:
            warnings.extend(
                _targeted_run_warnings(
                    record,
                    output_node_ids,
                    run_graph,
                    bool(cloud_object_info),
                    _output_class_node_ids(parsed_workflow, cloud_object_info),
                )
            )
        else:
            submitted_outputs = _count_output_nodes(parsed_workflow, cloud_object_info)
            returned_outputs = _returned_output_node_count(record)
            if submitted_outputs is not None and returned_outputs < submitted_outputs:
                warnings.append(
                    {
                        "code": "partial_execution",
                        "message": (
                            f"submitted {submitted_outputs} output node(s) but the cloud returned outputs "
                            f"for only {returned_outputs}; {submitted_outputs - returned_outputs} branch(es) "
                            "were pruned server-side (likely failed validation) and produced nothing"
                        ),
                        "submitted_output_nodes": submitted_outputs,
                        "returned_output_nodes": returned_outputs,
                    }
                )

        if renderer.is_pretty():
            if output_urls:
                pprint("[bold green]\nOutputs:[/bold green]")
                for u in output_urls:
                    pprint(sanitize_markup(u))
            for w in warnings:
                pprint(f"[yellow]⚠ {sanitize_markup(w['message'])}[/yellow]")
            pprint(f"[bold green]\nCloud workflow completed ({timedelta(seconds=end - start)})[/bold green]")

        # Grouped views of the same artifacts: by producing node always, and by
        # blueprint foreach item when compose stashed an item_map at submit.
        outputs_by_node, outputs_by_item = _group_outputs(node_outputs, state.item_map)

        renderer.emit(
            {
                "workflow": workflow_name,
                "status": state.status,
                "prompt_id": submit.prompt_id,
                "client_id": client_id,
                "outputs": output_urls,
                "outputs_by_node": outputs_by_node,
                "outputs_by_item": outputs_by_item,
                "warnings": warnings,
                "elapsed_seconds": end - start,
                "base_url": target.base_url,
                "state_file": str(state_file) if state_file else None,
            },
            command="run",
            where="cloud",
        )
    except BaseException:
        jobs_state.clear_watcher_identity(state)
        raise


def execute_deployment(
    workflow: str | None,
    *,
    decision,
    context=None,
    output_dir: str = "outputs",
    wait: bool = False,
    verbose: bool = False,
    timeout: int = 120,
    notify: bool = False,
    print_prompt: bool = False,
    preloaded: tuple[dict, str, bool, bool] | None = None,
    allow_spend: bool = False,
    output_node_ids: list[str] | None = None,
    allow_upload: list[str] | None = None,
    api_key: str | None = None,
) -> None:
    """``comfy run --where deployment:<id>``: preflight against the Release
    catalogue, resolve input files through the deployment's asset probe, and
    submit to the deployment's ``endpointUrl``.

    Without ``--wait`` the gateway job ID is returned at once. With
    ``--wait`` the deployment host is watched through ``deploy run``'s watch
    (``deploy_events.watch_job``). A submit whose response is lost is reported
    as an unknown outcome and is never resubmitted.
    """
    import urllib.error
    import uuid
    from pathlib import Path

    from comfy_cli import deployment_target
    from comfy_cli.credentials import keyed_partner_credential, resolve_partner_credential
    from comfy_cli.deploy_api_errors import DeployAPIError
    from comfy_cli.deploy_assets import DeployAssetClient
    from comfy_cli.deploy_jobs import DeployJobClient, JobSubmitRequest

    renderer = get_renderer()
    renderer.where = None
    context = context or deployment_target.load_context(decision, renderer=renderer, command="run")
    catalog = context.catalog
    object_info: dict = catalog.object_info or {}

    raw_workflow, workflow_name, is_ui, _checkpoint_user_set = _load_workflow_or_exit(renderer, workflow, preloaded)

    if is_ui:
        try:
            parsed_workflow = convert_ui_to_api(raw_workflow, object_info)
        except WorkflowConversionError as e:
            renderer.error(
                code="conversion_error",
                message=f"Workflow conversion failed: {e}",
                hint="use ComfyUI's 'File > Export (API)' to save as API format",
            )
            raise typer.Exit(code=1) from e
        if not parsed_workflow:
            renderer.error(code="workflow_empty", message="Workflow conversion produced no executable nodes")
            raise typer.Exit(code=1)
        renderer.event("converted", node_count=len(parsed_workflow))
    else:
        kind, validated = _classify_api_workflow(raw_workflow)
        if kind == "empty":
            renderer.error(code="workflow_empty", message="API workflow contains no nodes")
            raise typer.Exit(code=1)
        if kind != "ok":
            renderer.error(
                code="workflow_not_api_format",
                message="Specified workflow does not appear to be an API workflow json file",
                hint="use 'File > Export (API)' in the ComfyUI frontend",
            )
            raise typer.Exit(code=1)
        parsed_workflow = validated
        pop_compose_meta(parsed_workflow)

    renderer.event("prompt_preview", prompt=parsed_workflow, **_targets_field(output_node_ids))
    if output_node_ids:
        _validate_output_node_ids_or_exit(renderer, parsed_workflow, object_info, output_node_ids)
    if print_prompt:
        _print_preview(renderer, parsed_workflow, workflow_name, output_node_ids, where="local")
        return

    run_graph = target_subgraph(parsed_workflow, output_node_ids) if output_node_ids else parsed_workflow
    catalog_complete = catalog.coverage == "complete"

    # Preflight against the deployment's own catalogue. Only complete
    # evidence can prove a node missing; partial/unavailable evidence lets
    # admission and runtime validation decide (catalogue-evidence rules).
    if catalog_complete:
        _preflight_validate(
            renderer,
            run_graph,
            object_info,
            target_label="deployment",
            where=None,
            submitted_workflow=parsed_workflow,
        )
    elif object_info:
        from comfy_cli.cql.engine import Graph

        validation = Graph.from_object_info(object_info).validate_workflow(run_graph)
        errors = [
            e for e in validation.get("errors", []) if e.get("code") not in ("unknown_class_type", "missing_class_type")
        ]
        if errors:
            renderer.error(
                code="workflow_unknown_nodes",
                message=f"Workflow has {len(errors)} validation error(s) against deployment",
                hint="\n".join(f"node {e.get('node_id') or '?'}: {e.get('message', '')}" for e in errors[:5]),
                details={"errors": errors, "warnings": validation.get("warnings", [])},
            )
            raise typer.Exit(code=1)

    partner_nodes = _detect_partner_nodes(run_graph, object_info, catalog_complete=catalog_complete)
    # Consent covers the whole submitted graph (a targeted gateway run has no
    # partial-execution guarantee), with the same coverage-aware detection:
    # a partner node missing from a partial catalogue still counts via the
    # bundled list, so spend is never consented blind.
    consent_nodes = (
        _detect_partner_nodes(parsed_workflow, object_info, catalog_complete=catalog_complete)
        if output_node_ids
        else partner_nodes
    )
    _spend_gate(renderer, consent_nodes, allow_spend, details={"partner_nodes": consent_nodes, "where": None})

    # Input files go through deploy run's asset resolution: a probe by
    # content hash, and an upload only for hashes named by --allow-upload.
    submit_workflow = parsed_workflow
    if workflow is not None or preloaded is not None:
        from comfy_cli.command.deploy_run_assets import AssetResolveContext, resolve_assets
        from comfy_cli.command.deploy_workflow import resolve_asset_roots, scan_workflow_inputs

        try:
            plan = scan_workflow_inputs(parsed_workflow, asset_roots=resolve_asset_roots(None))
            assets = resolve_assets(
                plan,
                AssetResolveContext(
                    DeployAssetClient(context.endpoint_origin, context.token),
                    renderer,
                    True,
                    frozenset(allow_upload or ()),
                ),
            )
            submit_workflow = assets.workflow
        except DeployAPIError as e:
            _emit_deployment_error(renderer, e, decision=decision, catalog=catalog)
            raise typer.Exit(code=1) from e

    # The submitted graph is the one preflight validated: strip the compose
    # provenance block the gateway would reject, and narrow to the targets'
    # subgraph when --output-node-ids selected outputs (the gateway has no
    # partial-execution field, so an unselected branch must never be sent).
    pop_compose_meta(submit_workflow)
    if output_node_ids:
        submit_workflow = target_subgraph(submit_workflow, output_node_ids)

    control_api_key = context.deploy_client.target.api_key
    if api_key:
        partner_credential = ("api_key_comfy_org", api_key)
    elif control_api_key:
        partner_credential = keyed_partner_credential(control_api_key)
    else:
        partner_credential = resolve_partner_credential()
    try:
        submitted = DeployJobClient(context.endpoint_origin, context.token.current()).submit_job(
            JobSubmitRequest(submit_workflow, str(uuid.uuid4()), context.deployment_id, partner_credential),
            context.deploy_client,
        )
    except DeployAPIError as e:
        if e.code == "deploy_job_submit_unknown":
            details = {
                **deployment_target.receipt_fields(decision, catalog, None),
                "job_created": "unknown",
                "deployment_id": context.deployment_id,
            }
            renderer.error(
                code=e.code,
                message=(f"{e} Check the deployment's job list before submitting again; this run was not resubmitted."),
                details=details,
            )
            raise typer.Exit(code=1) from e
        _emit_deployment_error(renderer, e, decision=decision, catalog=catalog)
        raise typer.Exit(code=1) from e

    receipt = deployment_target.receipt_fields(decision, catalog, submitted)
    prompt_id = receipt["prompt_id"]

    if not wait:
        if renderer.is_pretty():
            pprint(f"[bold green]Submitted to deployment {context.deployment_id}[/bold green] job {prompt_id}")
        renderer.emit(
            {"workflow": workflow_name, "status": submitted.get("status"), "prompt_id": prompt_id, **receipt},
            command="run",
            where=None,
        )
        return

    # --wait: watch on the deployment host, reusing deploy run's watch.
    from comfy_cli.deploy_download import OutputDownloadRequest, download_job_outputs
    from comfy_cli.deploy_events import JobEventCallbacks, JobWatchRequest, watch_job

    urls = submitted.get("urls") if isinstance(submitted.get("urls"), dict) else {}
    self_link = urls.get("self") or f"/api/v2/jobs/{prompt_id}"
    events_link = urls.get("events") or f"/api/v2/jobs/{prompt_id}/events"
    from comfy_cli.deploy_download import resolve_endpoint_link

    watch_request = JobWatchRequest(
        deployment_target.data_target(context),
        resolve_endpoint_link(context.endpoint_origin, str(self_link)),
        resolve_endpoint_link(context.endpoint_origin, str(events_link)),
        context.token,
    )
    from comfy_cli.command.deploy_run_watch import DeployRunTimeoutError, watch_with_timeout

    try:
        watched = (
            watch_with_timeout(watch_request, float(timeout), time.sleep)
            if timeout
            else watch_job(watch_request, JobEventCallbacks(), time.sleep)
        )
    except DeployRunTimeoutError as e:
        renderer.error(
            code="deploy_server_error",
            message=str(e),
            details={**receipt, "timeout": e.seconds, "prompt_id": prompt_id},
        )
        raise typer.Exit(code=1) from e
    except DeployAPIError as e:
        _emit_deployment_error(renderer, e, decision=decision, catalog=catalog)
        raise typer.Exit(code=1) from e
    except urllib.error.HTTPError as e:
        # The watch re-raises a refused job read (a 401 it could not refresh
        # past, a 404) as the raw HTTPError: map it as `jobs wait` maps it.
        mapped = deployment_target.job_http_error(context, str(prompt_id), e)
        _emit_watch_lost(renderer, mapped, decision=decision, catalog=catalog, receipt=receipt)
        raise typer.Exit(code=1) from e
    except (TimeoutError, urllib.error.URLError) as e:
        mapped = deployment_target.job_transport_error(context, str(prompt_id), e)
        _emit_watch_lost(renderer, mapped, decision=decision, catalog=catalog, receipt=receipt)
        raise typer.Exit(code=1) from e
    final_receipt = deployment_target.receipt_fields(decision, catalog, watched.job)
    status, _raw = deployment_target.gateway_status(watched.job)
    if status != "completed":
        renderer.error(
            code="execution_error" if status == "error" else "cancelled",
            message=f"Deployment job {prompt_id} ended as {watched.job.get('status')}",
            details={**final_receipt, "status": status},
            exit_code=130 if status == "cancelled" else 1,
        )
        raise typer.Exit(code=130 if status == "cancelled" else 1)
    outputs = download_job_outputs(
        OutputDownloadRequest(tuple(watched.outputs), context.endpoint_origin, context.token, Path(output_dir)),
        renderer,
    )
    renderer.emit(
        {
            "workflow": workflow_name,
            "status": "completed",
            "prompt_id": prompt_id,
            "outputs": outputs,
            **final_receipt,
        },
        command="run",
        where=None,
    )


def _submit_cloud_prompt(
    renderer,
    client,
    target,
    parsed_workflow,
    client_id,
    *,
    wait,
    workflow_id,
    output_node_ids,
    submit_extra_data,
):
    """POST the prompt to Cloud, or emit the one terminal envelope and exit."""
    from comfy_cli.comfy_client import HTTPError, Unauthenticated
    from comfy_cli.command._cloud_errors import emit_status_error

    try:
        if not wait and renderer.is_pretty():
            with renderer.console().status("[cyan]Submitting to Comfy Cloud…", spinner="dots"):
                submit = client.submit_prompt(
                    parsed_workflow,
                    client_id,
                    workflow_id=workflow_id,
                    output_node_ids=output_node_ids,
                    extra_data=submit_extra_data,
                )
        else:
            submit = client.submit_prompt(
                parsed_workflow,
                client_id,
                workflow_id=workflow_id,
                output_node_ids=output_node_ids,
                extra_data=submit_extra_data,
            )
    except Unauthenticated as e:
        renderer.error(code="cloud_unauthorized", message=str(e), hint="run: comfy cloud login")
        raise typer.Exit(code=1) from e
    except HTTPError as e:
        emit_status_error(
            renderer,
            status=e.status,
            retry_after=e.retry_after,
            operation="submit",
            message=(
                f"Comfy Cloud could not take the submit (HTTP {e.status}): {e.message}"
                if e.status >= 500
                else f"Cloud server rejected the workflow (HTTP {e.status}): {e.message}"
            ),
            # A 5xx is Cloud, not the workflow: editing it cannot help.
            hint=(
                "wait and re-run; check `comfy jobs ls --where cloud` first, in case the submit went through"
                if e.status >= 500
                else "check the workflow is valid and the cloud server has the required nodes"
            ),
            details={"status": e.status, "body": e.body[:2000]},
            # Detection reads the whole body; only the rendered detail is capped.
            scope_body=e.body,
            www_authenticate=getattr(e, "www_authenticate", None),
            is_cloud=target.is_cloud,
            # A 429 alone does not prove the submit had no effect, and the
            # client never repeats a submit on its own. Look for the job before
            # re-running so one that did get through is not queued twice.
            rate_limited_next_step=(
                "check `comfy jobs ls --where cloud` for this job before re-running, "
                "so a submit that did go through is not queued twice"
            ),
        )
        raise typer.Exit(code=1) from e
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
        # `Client._request` converts only HTTP errors, so a refused connection,
        # a DNS failure or a timeout used to escape as `internal_error` ("report
        # this as a comfy-cli bug"). It is a network state, not a bug. Whether
        # the submit could have reached Cloud decides the next step: a refused
        # connection or an unresolvable host sent nothing, so re-running is
        # safe; a timeout, a reset or a truncated response (`IncompleteRead`,
        # an `HTTPException`, not an `OSError`) may have queued a paid job.
        _emit_cloud_submit_unreachable(renderer, e, base_url=target.base_url, project_id=target.project_id)
        raise typer.Exit(code=1) from e
    return submit


def _cloud_submit_never_sent(exc: BaseException) -> bool:
    """True when the submit failed before any byte of the request left.

    Only a refused connection and a host that does not resolve prove that.
    Anything else (a timeout, a reset, a TLS error mid-stream) may have
    happened after Cloud read the request.
    """
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, (ConnectionRefusedError, socket.gaierror))


def _emit_cloud_submit_unreachable(
    renderer, exc: BaseException, *, base_url: str, project_id: str | None = None
) -> None:
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    never_sent = _cloud_submit_never_sent(exc)
    if never_sent:
        hint = "nothing was sent; check your network and `comfy cloud status`, then re-run"
    else:
        # Ask the project the submit went to, not the default one, or an
        # accepted job is missed and queued again.
        ls_command = "comfy jobs ls --where cloud" + (
            f" --cloud-project {shlex.quote(project_id)}" if project_id else ""
        )
        hint = (
            f"the submit may have reached Comfy Cloud; check `{ls_command}` "
            "for this job before re-running, so it is not queued twice"
        )
    renderer.error(
        code="connection_error",
        message=f"Could not reach Comfy Cloud to submit the workflow: {reason}",
        hint=hint,
        details={"operation": "submit", "base_url": base_url, "may_have_queued": not never_sent},
    )


def _emit_watch_lost(renderer, error, *, decision, catalog, receipt) -> None:
    """Report a job read lost after the deployment accepted the job.

    The job exists and may still run (and be charged), so the error carries its
    locator and points to the same job, never to a sign-in and resubmit.
    """
    from comfy_cli import where as where_module

    renderer.where = None
    details = where_module.deployment_preflight_details(
        decision,
        catalog_result=catalog,
        phase="runtime",
        extra={**(getattr(error, "details", None) or {}), **receipt, "job_created": True},
    )
    renderer.error(
        code=error.code,
        message=f"{error}. The deployment accepted job {receipt['prompt_id']}; it may still be running.",
        hint=(
            f"check the job with `comfy jobs wait {receipt['prompt_id']} --where {decision.raw}` "
            "before submitting again"
        ),
        details=details,
        command="run",
    )


def _emit_deployment_error(renderer, error, *, decision, catalog) -> None:
    """Emit a DeployAPIError for a deployment run with receipt-phase details."""
    from comfy_cli import where as where_module

    renderer.where = None
    details = where_module.deployment_preflight_details(
        decision,
        catalog_result=catalog,
        phase="preflight",
        extra=getattr(error, "details", None),
    )
    renderer.error(
        code=error.code,
        message=str(error),
        hint=getattr(error, "hint", None),
        details=details,
        command="run",
    )
