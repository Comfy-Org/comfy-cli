"""Self-discovery for agents.

``comfy discover --json`` emits a single document describing the entire CLI
surface plus the JSON Schemas the CLI's structured outputs adhere to.

Why this exists: a fresh agent should be able to ``comfy discover`` once and
have everything it needs — command tree, schemas, error codes, capability
flags — without scraping ``--help`` text or reading source.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

from comfy_cli.help_json import build_help_json
from comfy_cli.output.renderer import ENVELOPE_SCHEMA, EVENT_SCHEMA

# Maps fully-qualified command paths to the schema name (without .json) that
# the command's envelope ``data`` field validates against. Phase 2 covers the
# commands that already emit structured output. New commands should register
# here as they migrate.
COMMAND_SCHEMAS: dict[str, str] = {
    "comfy env": "env",
    "comfy which": "which",
    "comfy run": "run",
    "comfy discover": "discover",
    "comfy auth list": "auth",
    "comfy auth set": "auth",
    "comfy auth remove": "auth",
    "comfy cloud login": "auth",
    "comfy cloud logout": "auth",
    "comfy cloud whoami": "auth",
    "comfy cloud status": "cloud_status",
    "comfy cloud project use": "cloud_project",
    "comfy cloud project clear": "cloud_project",
    "comfy cloud project list": "cloud_project_list",
    "comfy cloud project create": "cloud_project_create",
    "comfy cloud project members": "cloud_project_members",
    "comfy cloud project set-role": "cloud_project_member",
    "comfy cloud project remove-member": "cloud_project_member",
    "comfy build init": "build_init",
    "comfy build push": "build_push",
    "comfy build pull": "build_pull",
    "comfy build status": "build_status",
    "comfy build ls": "build_ls",
    "comfy build show": "build_show",
    "comfy build quota": "build_quota",
    "comfy build release create": "build_release_create",
    "comfy build release ls": "build_release_ls",
    "comfy build release show": "build_release_show",
    "comfy build release logs": "build_release_logs",
    "comfy build release manifest": "build_release_manifest",
    "comfy build release catalog": "build_release_catalog",
    "comfy build release delete": "build_release_delete",
    "comfy build validate": "build_validate",
    "comfy build delete": "build_delete",
    "comfy build update": "build_update",
    "comfy build refs resolve": "build_refs_resolve",
    "comfy build refs base-images": "build_refs_base_images",
    "comfy build refs build-targets": "build_refs_build_targets",
    "comfy build refs model-dirs": "build_refs_model_dirs",
    "comfy build blob ls": "build_blob_ls",
    "comfy deploy up": "deploy_up",
    "comfy deploy promote": "deploy_promote",
    "comfy deploy rollback": "deploy_rollback",
    "comfy deploy rename": "deploy_rename",
    "comfy deploy cancel": "deploy_cancel",
    "comfy deploy history": "deploy_history",
    "comfy deploy status": "deploy_status",
    "comfy deploy ls": "deploy_ls",
    "comfy deploy show": "deploy_show",
    "comfy deploy logs": "deploy_logs",
    "comfy deploy events": "deploy_events",
    "comfy deploy scale": "deploy_scale",
    "comfy deploy stop": "deploy_stop",
    "comfy deploy start": "deploy_start",
    "comfy deploy delete": "deploy_delete",
    "comfy deploy run": "deploy_run",
    "comfy deploy refs compute": "deploy_refs_compute",
    "comfy deploy models add": "deploy_models",
    "comfy deploy models ls": "deploy_models",
    "comfy deploy models rm": "deploy_models",
    "comfy storage daemon-credential issue": "storage_daemon_credential_issue",
    "comfy storage daemon-credential ls": "storage_daemon_credential_ls",
    "comfy storage daemon-credential revoke": "storage_daemon_credential_revoke",
    "comfy storage location ls": "storage_location_ls",
    "comfy storage location show": "storage_location_show",
    "comfy storage location test": "storage_location_test",
    "comfy storage location register": "storage_location_register",
    "comfy storage location remove": "storage_location_remove",
    "comfy storage grant offer": "storage_grant_offer",
    "comfy storage grant accept": "storage_grant_accept",
    "comfy storage grant show": "storage_grant_show",
    "comfy storage grant revoke": "storage_grant_revoke",
    "comfy jobs ls": "jobs",
    "comfy jobs status": "jobs",
    "comfy jobs watch": "jobs",
    "comfy jobs wait": "jobs_wait",
    # workspace lifecycle
    "comfy update": "update",
    # help / validation
    "comfy help": "help",
    # `comfy workflow validate` is the canonical home; `comfy validate` is the
    # hidden deprecated alias — both emit the same workflow-validation payload.
    "comfy workflow validate": "workflow",
    "comfy validate": "workflow",
    # nodes introspection
    "comfy nodes ls": "nodes",
    "comfy nodes show": "nodes",
    "comfy nodes search": "nodes",
    "comfy nodes upstream": "nodes",
    "comfy nodes downstream": "nodes",
    "comfy nodes path": "nodes",
    "comfy nodes types": "nodes",
    "comfy nodes categories": "nodes",
    "comfy nodes refresh": "nodes",
    # The widget catalog gets its OWN schema, not `nodes`: `nodes.json` declares
    # `types` as an array of connection-type names (`nodes types`), and the
    # catalog's `types` is a class_type→entry map. Same key, different contract.
    "comfy nodes widget-catalog": "widget_catalog",
    # workflow editing
    "comfy workflow slots": "workflow",
    "comfy workflow set-slot": "workflow",
    "comfy workflow vary": "workflow",
    "comfy workflow notes": "workflow",
    "comfy workflow print": "workflow",
    # structured edit primitives + recipes (CRDT op-based authoring)
    "comfy workflow insert-workflow": "workflow",
    "comfy workflow add-node": "workflow",
    "comfy workflow connect": "workflow",
    "comfy workflow disconnect": "workflow",
    "comfy workflow set-widget": "workflow",
    "comfy workflow set-node-field": "workflow",
    "comfy workflow delete-node": "workflow",
    "comfy workflow delete-nodes": "workflow",
    "comfy workflow ls-nodes": "workflow",
    "comfy workflow define-subgraph": "workflow",
    # Whole-document edits: same `_finish` op envelope as the primitives above.
    "comfy workflow clear": "workflow",
    "comfy workflow reset-doc": "workflow",
    "comfy workflow apply": "workflow",
    "comfy workflow capture": "workflow",
    "comfy workflow foreach": "workflow",
    # workflow cloud CRUD + fragment composition
    "comfy workflow list": "workflow",
    "comfy workflow get": "workflow",
    "comfy workflow save": "workflow",
    "comfy preview": "preview",
    "comfy workflow delete": "workflow",
    "comfy workflow compose": "workflow",
    "comfy workflow decompose": "workflow",
    "comfy workflow fragment ls": "workflow",
    "comfy workflow fragment show": "workflow",
    "comfy workflow fragment validate": "workflow",
    # Comfy Cloud coverage: its own payload (verdict, blocking[], models[]).
    "comfy workflow check": "workflow_check",
    # Local model coverage: missing[] with each file's folder and download link.
    "comfy workflow models": "workflow_models",
    # the local comfy agent's approvals
    "comfy agent permissions": "agent",
    "comfy agent allow": "agent",
    "comfy agent deny": "agent",
    # skill management
    "comfy skills install": "skill",
    "comfy skills uninstall": "skill",
    "comfy skills show": "skill",
    "comfy skills status": "skill",
    "comfy skills validate": "skill",
    # `comfy skill` is the hidden singular alias; envelopes from the skills
    # group carry the singular form in `command`, so both spellings register.
    "comfy skill install": "skill",
    "comfy skill uninstall": "skill",
    "comfy skill list": "skill",
    "comfy skill show": "skill",
    "comfy skill status": "skill",
    # model discovery (all asset types: checkpoints, loras, controlnets, vae, ...)
    # Canonical spelling under the `model` noun.
    "comfy model search": "models",
    "comfy model show": "models",
    "comfy model list-folders": "models",
    "comfy model list-folder": "models",
    # `comfy models` is the hidden, deprecated plural alias; the discovery
    # envelopes still carry the `models …` form in `command`, so both spellings
    # register (mirrors the `skill`/`skills` alias above).
    "comfy models search": "models",
    "comfy models show": "models",
    "comfy models list-folders": "models",
    "comfy models list-folder": "models",
    # background model downloads (`comfy model download --background`)
    "comfy model download": "download",
    "comfy model download-status": "download_status",
    "comfy model download-cancel": "download_status",
    "comfy model downloads": "downloads",
    # local model files on this machine
    "comfy model list": "model_list",
    "comfy model remove": "model_remove",
    # one local model file into the Comfy Cloud model library
    "comfy model upload": "model_upload",
    # partner-model discovery (`comfy generate`'s two read-only sub-actions —
    # they are argv-tail actions, not Typer subcommands, so they have no node in
    # the help tree; agents resolve them through `command_schemas`).
    "comfy generate list": "generate_list",
    "comfy generate schema": "generate_schema",
    # Terminal result of `comfy generate <model>` / `generate resume` /
    # sync-mode creates: the partner payload wrapped as
    # ``data.result`` (+ ``data.saved`` under --download). These are
    # argv-tail paths too, so they have no help-tree node.
    "comfy generate": "generate_result",
    # curated model-knowledge bundle
    "comfy knowledge status": "knowledge",
    "comfy knowledge resolve": "knowledge",
    "comfy knowledge pick": "knowledge",
    "comfy knowledge authoring": "knowledge",
    "comfy knowledge playbook": "knowledge",
    # template gallery
    "comfy templates ls": "templates",
    "comfy templates show": "templates",
    "comfy templates fetch": "templates",
    "comfy templates get": "templates",
    "comfy templates refresh": "templates",
    "comfy templates check": "templates",
    # lifecycle
    "comfy launch": "launch",
    "comfy stop": "stop",
    # file transfer
    "comfy upload": "transfer",
    "comfy download": "transfer",
    # project convention
    "comfy project init": "project",
    "comfy project status": "project",
    "comfy assets push": "assets",
    "comfy assets library ls": "assets_library",
    "comfy assets library ensure": "assets_library",
    "comfy assets library upload": "assets_library",
    # config
    "comfy set-default": "set_default",
    # Not a subcommand: the root `--version` flag emits `command="version"`,
    # and this map is keyed by "comfy <emit name>". Verified by
    # tests/comfy_cli/output/test_discovery.py.
    "comfy version": "version",
    # installed-vs-latest report
    "comfy outdated": "outdated",
    # per-pack declared-vs-installed Python dependency report
    "comfy node deps": "node_deps",
    # independent Local validation and advisory Cloud route verdicts for a staged pack
    "comfy node check-compatibility": "node_check_compatibility",
    # background server logs
    "comfy logs": "logs",
    # resource management (ComfyUI /system_stats + /free passthrough)
    "comfy system-stats": "system_stats",
    "comfy free": "free",
    # frontend code of custom node folders (Comfy.Extension.DisabledPacks)
    "comfy extension list": "extension_list",
    "comfy extension disable": "extension_toggle",
    "comfy extension enable": "extension_toggle",
}


# Streaming event schemas for commands that emit NDJSON
# (e.g. `comfy --json-stream jobs watch <id>`).


# Streaming commands additionally emit per-line events that validate against a
# different schema. Keyed by command path.
STREAM_EVENT_SCHEMAS: dict[str, str] = {
    "comfy run": "run_event",
    "comfy jobs watch": "run_event",
    # upload progress; under plain --json the same lines go to stderr
    "comfy build push": "build_push_event",
    "comfy assets library upload": "build_push_event",
    "comfy model upload": "build_push_event",
    "comfy deploy models add": "build_push_event",
    # the deployment coming up; same rule about stderr
    "comfy deploy up": "deploy_progress_event",
    "comfy deploy status": "deploy_progress_event",
    "comfy deploy promote": "deploy_progress_event",
    "comfy deploy rollback": "deploy_progress_event",
}


def _read_schema(name: str) -> dict[str, Any]:
    pkg = resources.files("comfy_cli.schemas")
    text = (pkg / f"{name}.json").read_text(encoding="utf-8")
    return json.loads(text)


def list_schema_names() -> list[str]:
    pkg = resources.files("comfy_cli.schemas")
    out: list[str] = []
    for child in pkg.iterdir():
        n = child.name
        if n.endswith(".json"):
            out.append(n[:-5])
    return sorted(out)


def load_all_schemas() -> dict[str, dict[str, Any]]:
    """Return ``{schema_name: {name, title, schema}}`` for every shipped schema."""
    bundle: dict[str, dict[str, Any]] = {}
    for name in list_schema_names():
        schema = _read_schema(name)
        bundle[name] = {
            "name": f"{name}.json",
            "title": schema.get("title", name),
            "schema": schema,
        }
    return bundle


def load_error_codes() -> list[dict[str, Any]]:
    """Return the error-code list for the discovery envelope.

    Sourced from the typed registry in :mod:`comfy_cli.error_codes`, which is
    the contract agents branch on.
    """
    from comfy_cli import error_codes

    return [dict(row) for row in error_codes.as_discover_rows()]


def build_discovery(app: Any, *, prog_name: str = "comfy", version: str = "") -> dict[str, Any]:
    """Build the discovery document.

    ``app`` is the root Typer app. Kept untyped to avoid importing typer at
    module import; the call site already has it.
    """
    help_doc = build_help_json(app, prog_name=prog_name)

    schemas = load_all_schemas()

    # Annotate each leaf command with its schema (when known) so agents don't
    # have to cross-reference the schemas map.
    _annotate_schemas(help_doc["commands"], path=[prog_name])

    capabilities = {
        "json_envelope": True,
        "json_stream": True,
        "cancellation": True,
        "cql": True,
        "where_routing": True,
        "where_targets": ["local", "cloud"],
        # Comfy Cloud uses OAuth (Authorization Code + PKCE); third-party
        # services that don't speak OAuth keep the API-key path.
        "cloud_oauth": True,
        "auth_providers": {
            "oauth": ["comfy-cloud"],
            "api_key": ["civitai", "huggingface"],
        },
    }

    return {
        "prog": prog_name,
        "version": version,
        # Versioned machine-output contract (see comfy_cli/output/renderer.py
        # for the constants and the bump rule). Agents negotiate shape on
        # these, not on the CLI `version` above.
        "output_contract": {"envelope": ENVELOPE_SCHEMA, "event": EVENT_SCHEMA},
        "commands": help_doc["commands"],
        "root": help_doc["root"],
        "schemas": schemas,
        "command_schemas": dict(COMMAND_SCHEMAS),
        "stream_event_schemas": dict(STREAM_EVENT_SCHEMAS),
        "error_codes": load_error_codes(),
        "capabilities": capabilities,
    }


def _annotate_schemas(commands: dict[str, Any], *, path: list[str]) -> None:
    for name, entry in commands.items():
        fqp = " ".join(path + [name])
        schema_name = COMMAND_SCHEMAS.get(fqp)
        if schema_name:
            entry["output_schema"] = f"{schema_name}.json"
        stream_schema = STREAM_EVENT_SCHEMAS.get(fqp)
        if stream_schema:
            entry["stream_event_schema"] = f"{stream_schema}.json"
        subs = entry.get("subcommands")
        if subs:
            _annotate_schemas(subs, path=path + [name])
