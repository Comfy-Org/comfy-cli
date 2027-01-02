"""Source of truth for the JSON envelope's ``error.code`` values.

Every code raised by ``renderer.error(code=…)`` must appear here. Two tests
enforce this both ways:

  - ``tests/comfy_cli/output/test_error_code_registry.py``:
      every raised code is registered
      every registered code is raised somewhere or explicitly retired

That makes this module the canonical contract for agents. Agents fetch the
list via ``comfy discover`` and branch on the codes. Retired codes stay
registered for compatibility; never rename, repurpose or remove one.

Codes are snake_case and match ``^[a-z][a-z0-9_]*$``.

Registered codes are failure categories (ADR-AUTOMATION-0003). A code a
command only emits inside ``data.warnings[]`` of a successful result is not
registered here; the warning object carries its own ``code`` string. The
warning-only codes registered before this rule stay (the registry is
append-only) and are listed in the registry test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CLOUD_401_HINT = (
    "Comfy Cloud rejected the credential: if COMFY_CLOUD_AUTH_TOKEN or COMFY_CLOUD_API_KEY is set, replace or "
    "unset it (either outranks a stored sign-in, so `comfy cloud login` cannot fix it); otherwise replace a "
    "stored API key with `comfy cloud set-key --key <KEY>` or run `comfy cloud login`"
)


CODE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class ErrorCode:
    code: str
    meaning: str
    hint: str | None = None


# ---------------------------------------------------------------------------
# The registry.
#
# Ordered roughly by subsystem so a reader can scan a logical neighborhood.
# Appendable; do not repurpose an existing code.
# ---------------------------------------------------------------------------

REGISTRY: tuple[ErrorCode, ...] = (
    # --- output / cancellation / lifecycle -----------------------------------
    ErrorCode(
        "cancelled",
        "User pressed Ctrl-C; in-flight work was torn down.",
    ),
    ErrorCode(
        "usage_error",
        "The invocation itself was wrong -- an unknown option, a missing option value, a bad argument count "
        "or an unknown subcommand. Raised during argv parsing, so NOTHING ran and nothing changed; the exit "
        "code is 2, not 1. `details.command` is the command path whose surface was violated and "
        "`details.did_you_mean` carries click's suggestions for a near-miss option. Never retry this: it is "
        "deterministic.",
        "fix the invocation; `details.command` plus `--help`, or `comfy --json discover`, gives the exact surface",
    ),
    ErrorCode(
        "internal_error",
        "The command crashed on an exception it did not handle (a comfy-cli bug, not a bad input the command "
        "recognised). `details.exception` names the exception type and the message carries its text; the full "
        "traceback is on stderr. Whether anything was written depends on where it crashed, so re-read state "
        "before retrying.",
        "re-read the file/state before retrying; if the same call crashes again, try another route and report "
        "the message as a comfy-cli bug",
    ),
    ErrorCode(
        "not_in_workspace",
        "Resolved no workspace where one was required (e.g. `comfy which`).",
        "run `comfy install`, or pass `--workspace`",
    ),
    # --- launch / stop lifecycle ---------------------------------------------
    ErrorCode(
        "server_already_running",
        "`comfy launch --background` found a background ComfyUI already running.",
        "run `comfy stop` before launching another background service",
    ),
    ErrorCode(
        "port_invalid",
        "`comfy launch --background` got a non-integer `--port`. `details.port` carries the offending value.",
        "pass an integer `--port` (e.g. `--port 8188`)",
    ),
    ErrorCode(
        "port_in_use",
        "`comfy launch --background` found the target port already in use. `details.port` carries the port.",
        "stop the process on that port or pass a different `--port`",
    ),
    ErrorCode(
        "launch_failed",
        "ComfyUI failed to launch (background monitor saw no success line) or a "
        "foreground launch exited non-zero. `details` carries the log / returncode.",
        "check the error log for the underlying failure",
    ),
    ErrorCode(
        "no_background_server",
        "`comfy stop` found no background ComfyUI recorded as running.",
        "run `comfy launch --background` first",
    ),
    ErrorCode(
        "stop_failed",
        "`comfy stop` could not kill the recorded background ComfyUI process. `details.pid` carries the process id.",
        "kill the process manually if it is still running",
    ),
    ErrorCode(
        "port_not_listening",
        "`comfy stop --port <p>` found no process LISTENing on that port. `details.port` carries the port.",
        "check the port, or run `comfy stop` to stop the server this CLI started",
    ),
    ErrorCode(
        "unverified_process",
        "`comfy stop --port <p>` found a listener it could not positively identify as ComfyUI, so it "
        "refused to stop it. `details` carries the pid, whatever cmdline was readable, and the reason.",
        "confirm what is on that port and stop it yourself if it really is ComfyUI",
    ),
    # --- workflow loading ----------------------------------------------------
    ErrorCode(
        "workflow_not_found",
        "The `--workflow` path doesn't exist or isn't readable.",
        "check the path",
    ),
    ErrorCode(
        "workflow_invalid_json",
        "The file at `--workflow` failed JSON parsing.",
        "re-export the workflow from ComfyUI (File > Export (API))",
    ),
    ErrorCode(
        "workflow_not_api_format",
        "Loaded JSON isn't API-format and no converter is available.",
        "use ComfyUI's `File > Export (API)`",
    ),
    ErrorCode(
        "workflow_folder_unavailable",
        "`comfy workflow save` on Comfy Cloud makes a new Workflows-sidebar folder per save, named after "
        "`--name`, then `<name> (2)` and so on. Every candidate already held files (at any depth) or matched "
        "the name of an existing workflow record the file would have been merged into, so nothing was saved "
        "and nothing was replaced. `details.folder` is the base name and `details.tries` how many were tried.",
        "pass a different `--name`",
    ),
    ErrorCode(
        "workflow_name_unavailable",
        "`comfy workflow save --folder <folder>` on Comfy Cloud writes `<name>.json` into that one "
        "Workflows-sidebar folder, then `<name> (2).json` and so on. Every candidate was already a file there or "
        "matched the name of an existing workflow record the file would have been merged into, so nothing was "
        "saved and nothing was replaced. `details` carries `folder`, `name` and `tries`; "
        "`details.inconclusive_lookups`, when present, counts names skipped because Cloud's workflow search gave no "
        "answer, and then a retry is the fix rather than a new name.",
        "pass a different `--name`",
    ),
    ErrorCode(
        "workflow_replace_missing",
        "`comfy workflow save --replace <filename>` on Comfy Cloud read the Workflows-sidebar file it names "
        "and Cloud has no such file, so nothing was written (`--replace` only overwrites a file that exists; "
        "it never makes one). `details.filename` is the file asked for.",
        "save without `--replace` to make a new sidebar folder; nothing was written",
    ),
    ErrorCode(
        "workflow_replace_changed",
        "`comfy workflow save --replace <filename> --expected-sha256 <hex>` on Comfy Cloud found the "
        "Workflows-sidebar file's current bytes hash differently from `--expected-sha256`: it was edited on "
        "Cloud since the caller saved it. Nothing was written. `details` carries `filename`, "
        "`current_sha256` and `expected_sha256`.",
        "ask the person, then retry without `--expected-sha256` to replace the file anyway, or save a new copy "
        "without `--replace`",
    ),
    ErrorCode(
        "workflow_replace_unsupported",
        "`comfy workflow save --replace` writes a Comfy Cloud Workflows-sidebar file, and this save could not "
        "go there: the workspace saves workflow records instead (`cli_cloud_save_enabled` is not on, or "
        "`/api/features` could not be read; `details.reason` is `sidebar_save_off`), or the workflow is API "
        "format, which the sidebar cannot open (`details.reason` is `api_format`). Nothing was written. "
        "`details.filename` is the file asked for.",
        "save without `--replace`; for an API-format workflow, save the editor format (ComfyUI `File > Save`) first",
    ),
    ErrorCode(
        "invalid_output_node_ids",
        "`comfy run --output-node-ids` named no ids, a node id that is not in the submitted "
        "API-format workflow (`details.unknown_node_ids`), or a node that is not an output node "
        "(`details.non_output_node_ids`; checked only when the node catalog is available). "
        "Nothing was submitted.",
        "pass ids of output nodes (e.g. SaveImage) from `comfy run --print-prompt`'s graph",
    ),
    ErrorCode(
        "workflow_read_error",
        "Workflow file exists but isn't readable as UTF-8 text (OSError / UnicodeDecodeError).",
        "check file permissions and encoding",
    ),
    ErrorCode(
        "workflow_write_error",
        "`workflow get --out` could not write the fetched workflow to disk, or `workflow check --apply-remaps "
        "--out` could not write the remapped copy (OSError: permissions, missing parent dir, full disk, "
        "invalid path).",
        "check the --out path is writable and the disk has space",
    ),
    ErrorCode(
        "workflow_format_unknown",
        "`workflow check` read valid JSON that is neither a ComfyUI save (an object with `nodes[]`) nor an "
        "API export (an object of nodes, each with a `class_type`). `details.path` carries the file.",
        "pass a workflow saved from ComfyUI or its API export",
    ),
    ErrorCode(
        "workflow_out_is_input",
        "`workflow check --apply-remaps --out` named the workflow being checked; the check never changes "
        "its input, so nothing was written. `details.path` carries the file.",
        "pass a new file name to --out",
    ),
    ErrorCode(
        "workflow_too_large",
        "A local ComfyUI `/userdata` response exceeded the in-memory read cap, so the CLI refused to "
        "truncate it into a corrupt/partial file. `details.limit_bytes` carries the cap.",
        "the saved workflow is unexpectedly large; inspect it directly on the server",
    ),
    ErrorCode(
        "workflow_unparseable",
        "A cloud `/api/workflows` call returned a non-empty 200 body that couldn't be decoded as JSON "
        "(non-UTF-8 bytes or a non-JSON body such as an HTML proxy/error page). Distinct from an empty "
        "body (legitimately no data): the malformed body is surfaced as a hard error rather than a "
        "misleading empty list / null id. `details.operation` carries the verb.",
        "the server sent a malformed body; retry, and report it if it persists",
    ),
    ErrorCode(
        "workflow_content_not_json",
        "`workflow get` fetched content that isn't parseable JSON (non-UTF-8 bytes or a non-JSON body such "
        "as an HTML error page); the raw bytes were still written. Surfaced in `data.warnings[]`, not as an "
        "error envelope, so the command still succeeds.",
        "verify the id points at a real saved workflow, not a stray file, on the local server",
    ),
    # --- local server / WebSocket --------------------------------------------
    ErrorCode(
        "server_not_running",
        "Local ComfyUI server isn't reachable on host:port.",
        "run `comfy launch`",
    ),
    ErrorCode(
        "connection_error",
        "Could not connect to the ComfyUI server.",
        "check the server is running and the host:port is correct",
    ),
    ErrorCode(
        "ws_disconnected",
        "WebSocket dropped and reconnect failed mid-execution.",
        "check the server is still running; re-run the command",
    ),
    ErrorCode(
        "ws_timeout",
        "WebSocket idle past `--timeout` (wall-clock) while waiting for the server.",
        "re-run with a larger `--timeout` (e.g. `--timeout 300`); if the machine slept mid-run, "
        "the job may still be running — check `comfy jobs status <id>`, and use `caffeinate` (macOS) for long local batches",
    ),
    ErrorCode(
        "prompt_rejected",
        "Server returned 400. `details.node_errors` carries the per-node errors.",
        "inspect `details.node_errors` and fix the workflow",
    ),
    ErrorCode(
        "client_error",
        "Server rejected the request with an HTTP 4xx that isn't a validation failure "
        "(401/403/429/…). `details.status` and `details.body` carry the response.",
        "check `details.body` for the server's message",
    ),
    ErrorCode(
        "server_error",
        "Server returned an HTTP 5xx while submitting the workflow. "
        "`details.status` and `details.body` carry the response.",
        "check the ComfyUI server logs",
    ),
    ErrorCode(
        "invalid_response",
        "Server returned HTTP 2xx but the body was unparseable or lacked a `prompt_id`.",
        "check that the host:port really is a ComfyUI server",
    ),
    ErrorCode(
        "object_info_unavailable",
        "`/object_info` returned an HTTP error, or an HTTP 200 with an unparseable body. "
        "`details.status` and `details.body` carry the response.",
        "check the ComfyUI server logs; restart the server",
    ),
    ErrorCode(
        "prompt_not_found",
        "Asked about a prompt_id the server doesn't know. `comfy jobs status` only reports this once the "
        "local state file has been checked too — and only a file that names this same prompt on this same "
        "target counts, so a cloud job or another local instance's job is never the answer here (when it "
        "is a cloud one, `hint` redirects to `--where cloud`). If that file holds a terminal verdict (e.g. "
        "the job died with an earlier server) AND the live server confirmed it has no record, the verdict "
        "is returned as a normal result instead. When a matching file exists but that pair does not hold — "
        "the record is non-terminal, or `/queue` and `/history` did not answer — `details` carries "
        "`last_known_status`, `submitted_at`, `updated_at`, `workflow`, and `server_confirmed_no_record` "
        "(false means the absence is unverified, so it is not the job's outcome). `comfy jobs wait` raises it "
        "when an id is disowned (local: /queue and /history answered without it twice at least one second apart and no state file "
        "tracks it; cloud: 404 for 60s with no Cloud receipt); `details` is the wait summary, whose rows say `not_found`.",
        "`comfy jobs ls` to find a valid prompt_id",
    ),
    ErrorCode(
        "partner_node_requires_credential",
        "Workflow uses a partner-API node (category `partner/*` — Veo, Kling, BFL, Gemini, etc.) "
        "but no `api_key_comfy_org` credential is available. Local submit would succeed at /prompt "
        "and then fail opaquely at execute time with `Unauthorized: Please login first`.",
        "run: comfy cloud login (or set COMFY_API_KEY in the environment, or persist a key with "
        "`comfy cloud set-key --key …` so the local submit path can inject it too; cloud runs "
        "auto-inject via --where cloud)",
    ),
    ErrorCode(
        "workflow_empty",
        "Workflow JSON is an empty object (no nodes).",
        "add at least one node to the workflow",
    ),
    ErrorCode(
        "default_workflow_unavailable",
        "`comfy run --prompt`/`--set` could not load the bundled default text2img graph "
        "(missing or corrupt package data). A packaging fault, not user input.",
        "reinstall comfy-cli",
    ),
    ErrorCode(
        "no_checkpoint_available",
        "`comfy run --prompt`/`--set` (bundled default text2img) needs a checkpoint, but the "
        "target positively enumerated ZERO installed checkpoints. Only raised when object_info "
        "was fetched and its checkpoint list is empty — never when object_info couldn't be fetched "
        "(that path fails open and submits).",
        "install a checkpoint (local: `comfy model download --url <checkpoint-url>`; cloud: run a "
        "published gallery template, which provisions models), then re-run — or `--set "
        "checkpoint=<name>` once one is available",
    ),
    ErrorCode(
        "conversion_error",
        "UI-format workflow could not be converted to API format.",
        "export your workflow from ComfyUI via 'File > Export (API)' and retry",
    ),
    ErrorCode(
        "conversion_crash",
        "UI-format workflow conversion crashed unexpectedly.",
        "export your workflow from ComfyUI via 'File > Export (API)' and retry",
    ),
    ErrorCode(
        "template_not_found",
        "The requested workflow template was not found.",
        "check the template name and try again",
    ),
    ErrorCode(
        "gallery_load_failed",
        "Failed to load the workflow gallery.",
        "check your network connection and try again",
    ),
    ErrorCode(
        "gallery_fetch_failed",
        "Failed to fetch gallery data from the remote server.",
        "check your network connection and try again",
    ),
    ErrorCode(
        "gallery_cache_write_failed",
        "The gallery index was fetched but could not be written to the local cache. "
        "Only `comfy templates refresh` raises this — for `templates ls/show/fetch` "
        "a cache-write failure is non-fatal, since the data is already in hand.",
        "check permissions and free space on the cache directory",
    ),
    ErrorCode(
        "workflow_unknown_nodes",
        "The workflow failed validation against the target's object_info. Named for its commonest cause -- a "
        "class_type the target does not have -- but raised for every verdict the validator returns, input "
        "shape and enum mismatches included, so read `details.errors` rather than assuming a naming problem. "
        "`details.errors` is one record per failure, each with `node_id`, `message` and any `suggestions`; "
        "`details.warnings` carries the non-fatal remainder. The `hint` is built from those same records, so "
        "it describes the actual failures rather than the code's name.",
        "read `details.errors`: fix the class_type names and install missing custom nodes for an unknown "
        "class, or correct the input for a shape mismatch",
    ),
    # --- routing / cloud / auth ---------------------------------------------
    ErrorCode(
        "where_invalid",
        "`--where` value was malformed (not `local`, `cloud`, or `deployment:<id>`), was a bare deployment ID "
        "without `deployment:`, or gave two different targets in one call.",
        "use `--where local`, `--where cloud`, or `--where deployment:<id>`",
    ),
    ErrorCode(
        "where_unsupported",
        "The `--where` target uses a reserved form (`details.reason` is `reserved` and `details.form` names it), "
        "or names a target this command cannot serve (`details.command`, `details.source`, "
        "and `details.supported`). Nothing ran and no network request was made.",
        "use one of `details.supported` (such as `--where local` or `--where cloud`), or use `comfy deploy` for "
        "deployment management",
    ),
    ErrorCode(
        "host_port_invalid",
        "`--host`/`--port` (or a combined `--host host:port`) failed validation before any server "
        "contact; the process exits 2 (usage error). The rejected value is usually a flag, but the "
        "same check also covers the host recorded in `config.background`, so a corrupted background "
        "record trips it with no bad flag passed. Click also writes its usual usage message to "
        "stderr — this envelope exists so JSON/NDJSON consumers still get a parseable final line.",
        "pass `--host <hostname-or-ip>` and `--port 1-65535`; if you passed neither, the saved "
        "background server is bad — clear it with `comfy stop`",
    ),
    ErrorCode(
        "client_id_rejected",
        "`--client-id` was combined with something it cannot serve. The flag names an "
        "ALREADY-CONNECTED client (normally a browser tab) so ComfyUI addresses a run's execution "
        "events to that client rather than to the invocation that submitted it. ComfyUI's `/ws` "
        "handler evicts any socket already registered under an incoming clientId, so nothing may "
        "attach as a borrowed id without silencing the very client the flag exists to feed. "
        "Raised by two commands, and `details.reason` says which case. Both raise `empty` (the flag "
        "was passed with a blank value). `comfy run` adds `cloud` (local-only — cloud fans execution "
        "events out per user/workspace regardless of submitter) and `wait` (`--wait` would watch a "
        "socket this run's events are deliberately not sent to). `comfy jobs watch` adds `borrowed` "
        "(the prompt is marked as having borrowed a live client's id, so it is poll-only and no "
        "override is honoured) and `indeterminate` (nothing vouched for the run — no readable job "
        "state file, and the prompt's own server record could not be read, whether because the fetch "
        "failed, the body was the wrong shape, or neither `/queue` nor `/history` mentions it, so the "
        "marker was never ruled out). An override is honoured only once the state file or the "
        "prompt's server record has positively cleared it. Refused before anything is submitted or "
        "any socket is opened. `borrowed` covers the id as well as the prompt: naming a borrowed "
        "client's id while watching a different, ordinary prompt is refused too, since attaching "
        "evicts that client either way. Those ids come from `/queue`, and an override is refused "
        "as `indeterminate` when that read did not come back whole, since an empty list of them "
        "means 'nobody is borrowing' only once the queue was walked. Bounded by what a READ "
        "`/queue` still shows — an id fed by a run that has already left the queue cannot be "
        "recognised — and limited to runs comfy-cli submitted, since a browser tab submitting its "
        "own prompt stamps no marker. A prompt that "
        "is already terminal short-circuits earlier, where a NON-EMPTY flag is ignored rather than "
        "refused because no socket is opened at all (`empty` is still raised there).",
        "pass a non-empty id, or drop the conflicting flag: `--client-id` cannot be combined with "
        "`--wait` or a cloud target, and `comfy jobs watch` on a borrowed run takes no `--client-id` "
        "at all — poll it with `comfy jobs status`; on `indeterminate`, retry once the server answers "
        "again, or drop `--client-id` to poll safely now — but if the prompt_id is a typo or already "
        "pruned it stays unreadable and no id will work",
    ),
    ErrorCode(
        "host_flag_cloud",
        "`--host`/`--port` were combined with an effective `cloud` target. They address a local "
        "ComfyUI only; the cloud address comes from the signed-in account. `details` carries the "
        "offending host/port, the resolved `where`, and the `where_source` that produced it "
        "(`flag`, `env`, `project`, `config`, or `auto`) — the target may never have been "
        "explicitly requested.",
        "pass `--where local` to aim at a local server; to reach a different cloud address set "
        "`COMFY_CLOUD_BASE_URL` or run `comfy cloud set-base-url`",
    ),
    ErrorCode(
        "cloud_not_configured",
        "`--where cloud` requested without a stored session.",
        "run `comfy cloud login`",
    ),
    ErrorCode(
        "cloud_unauthorized",
        "Cloud rejected the bearer token or API key (missing / expired / invalid / revoked). A rejected "
        "`COMFY_CLOUD_API_KEY` or stored key gets it too, not `cloud_http_error`. On `comfy cloud status` a 403 "
        "also uses it: the credential was accepted but refused for this workspace, and `details.reason` carries "
        "Cloud's refusal code.",
        CLOUD_401_HINT,
    ),
    ErrorCode(
        "cloud_http_error",
        "Cloud returned a non-2xx HTTP error, or a 2xx whose body could not confirm the operation (unparseable, "
        "not an object, or missing a required field). `details.status` carries the code.",
        "check `details.body` for the server's message",
    ),
    ErrorCode(
        "cloud_project_refused",
        "Comfy Cloud refused the cloud project the request named (`--cloud-project`, "
        "`COMFY_CLOUD_PROJECT_ID` or `comfy cloud project use`). `details.cloud_project` is the id sent and "
        "`details.reason` the server's code: `not_found` (no such project, or you cannot see it), "
        "`permission_denied` (your project role does not allow this), `project_frozen` (the project takes no "
        "changes), `project_id_invalid` (malformed id) or `projects_not_available` (Projects is off for the "
        "workspace, on routes that require Projects; elsewhere Cloud ignores the selection). The refused request "
        "had no effect, but a refusal while following a submitted job leaves that job's outcome unknown: restore "
        "access to the project, then check the job with `comfy jobs status <prompt_id> --where cloud "
        "--cloud-project <id>` instead of submitting again.",
        "check the project id and your access. If a job was already submitted, keep the project: restore access, "
        "then check it with `comfy jobs status <prompt_id> --where cloud --cloud-project <id>`. Otherwise, to use "
        "the workspace's default project, drop `--cloud-project`, unset `COMFY_CLOUD_PROJECT_ID` or run "
        "`comfy cloud project clear`",
    ),
    ErrorCode(
        "cloud_project_management_refused",
        "Comfy Cloud refused a `comfy cloud project` list, create or member request. `details.reason` is the "
        "server's code: `projects_not_available` (Projects is off for the workspace), `permission_denied` "
        "(`details.permission` names the missing permission when sent), `project_frozen`, `not_found`, "
        "`project_name_taken`, `project_limit_reached`, `not_workspace_member` (`details.user_ids`) or "
        "`invalid_request` (`details.fields` names the fields). Nothing changed.",
        "follow the hint for `details.reason`; `comfy cloud project list` shows the projects and quota",
    ),
    ErrorCode(
        "cloud_rate_limited",
        "Comfy Cloud only: the cloud API throttled the request (HTTP 429). Throttling is not a verdict "
        "on the request, so do not edit it; `details.retry_after` carries the server's Retry-After seconds "
        "when it sent one. A 429 does not by itself prove the request had no effect. A local server's 429 "
        "is reported as `client_error` with `details.status` 429.",
        "wait `details.retry_after` seconds (or a few seconds), then retry; before re-running a submit, "
        "check `comfy jobs ls --where cloud` so a job that did go through is not queued twice",
    ),
    ErrorCode(
        "cloud_payment_required",
        "Comfy Cloud only: the cloud refused the request because the account's plan does not allow it "
        "(HTTP 402, or a legacy HTTP 429 with a plan-refusal type: free generations used up, subscription "
        "required, a partner node or model that needs a paid plan). Not throttling and not a problem with "
        "the workflow; nothing was queued. `details.status` is the HTTP status, `details.reason` the "
        "server's refusal type when it sent one, and `details.body` its message. `details.cause` is the body's "
        "`error.reason` when it sent one: `google_sign_in_required` means the free allowance needs a Google sign-in "
        "and this sign-in is not recorded as Google, though the server's message says only that a subscription is required. "
        "`budget_exceeded` means a workspace budget cap, which credits and plan changes do not lift; `details.resets_at` (UTC) is when it resets, when the server sent it.",
        "do not retry or edit the workflow: tell the user the server's message; running it needs a plan that allows it, "
        "or, when `details.cause` is `google_sign_in_required`, `comfy cloud login` with Google "
        "(with `COMFY_CLOUD_AUTH_TOKEN` and `COMFY_CLOUD_API_KEY` unset: either outranks a sign-in); "
        "when it is `budget_exceeded`, adding credits will not help: wait for `details.resets_at` or ask a "
        "workspace owner to raise the budget",
    ),
    ErrorCode(
        "cloud_poll_payment_required",
        "Comfy Cloud only: the cloud refused a poll of an already-submitted job because the account's plan "
        "does not allow it (HTTP 402). Unlike `cloud_payment_required`, the job was queued: `details.prompt_id` "
        "names it, and this refusal does not establish its outcome. `details.status` is 402, `details.reason` "
        "the server's refusal type and `details.cause` its `error.reason` when it sent them, and "
        "`details.cloud_project` the project the job was submitted to when one was selected; the server's message "
        "is in `message`.",
        "do not re-run the workflow, which would queue a second job: tell the user the server's message (or, when "
        "`details.cause` is `google_sign_in_required`, to run `comfy cloud login` with Google), and once the plan "
        "allows it check the job with `comfy jobs status <prompt_id> --where cloud`, adding "
        "`--cloud-project <details.cloud_project>` when it is set",
    ),
    ErrorCode(
        "cloud_api_key_not_allowed",
        "Comfy Cloud only: the cloud refused an API-key request because the account is on the free tier "
        "(HTTP 403 `FREE_TIER_NOT_ALLOWED`). The workflow is not the problem and a signed-in session on the same "
        "account can still use the free allowance. On submit nothing was queued; while polling the job was "
        "already submitted and this refusal does not establish its outcome. `details.status` is 403, "
        "`details.reason` is `FREE_TIER_NOT_ALLOWED`; on submit `details.body` is the server's message, "
        "while polling read it from `message`.",
        "do not retry or edit the workflow: sign in with Google through `comfy cloud login` instead of the API key (unset "
        "COMFY_CLOUD_API_KEY if it is set, since it outranks a sign-in), or move the workspace to a paid plan",
    ),
    ErrorCode(
        "cloud_billing_unavailable",
        "`comfy cloud status` could not read `/api/billing/status`, so there is no tier or "
        "subscription state to report. Distinct from `cloud_unauthorized` (a rejected "
        "credential) and from the command's own degraded rows: the workspace, features and "
        "plans calls each drop a single row when they fail, and only this one is fatal.",
        "retry shortly; if it persists, contact Comfy support",
    ),
    ErrorCode(
        "cloud_timeout",
        "Cloud wait_for_completion exceeded `--timeout`.",
        "raise `--timeout`, or `comfy jobs watch <id> --where cloud`",
    ),
    ErrorCode(
        "partial_execution",
        "The cloud reported `completed` but returned outputs for fewer output "
        "nodes than were submitted — branch(es) were pruned server-side (likely "
        "failed validation). Surfaced as a non-fatal warning in `data.warnings`.",
        "inspect the pruned branch's inputs; validate with `comfy --json validate` "
        "against `--where cloud` before re-running",
    ),
    ErrorCode(
        "partial_execution_targets_ignored",
        "A `comfy run --output-node-ids` cloud run returned outputs from node(s) outside the "
        "targets and their dependencies — the server likely ignored `partial_execution_targets` "
        "and ran the whole graph. Surfaced as a non-fatal warning in `data.warnings`.",
        "check whether the skipped branches had side effects; run against a server that supports "
        "partial execution, or remove the branches from the workflow",
    ),
    # --- models / templates introspection ------------------------------------
    ErrorCode(
        "invalid_argument",
        "An argument intended for a URL path or for a filesystem path component failed "
        "safe-path validation — e.g. a `comfy model download` filename (from `--filename` or "
        "from the CivitAI API response) that carries a path separator, a drive letter or `..` "
        "and would write outside the workspace.",
        "a path-segment argument must be a single segment: non-empty, not `.` or `..`, and free "
        "of `/` and `\\`; for `model download`, choose the destination directory with "
        "`--relative-path` instead",
    ),
    ErrorCode(
        "model_listing_too_large",
        "A local model folder listing was over the response size cap, so `templates check` or "
        "`knowledge pick --check-local` could not check which model files are installed.",
        "check that the server on this host:port is ComfyUI",
    ),
    ErrorCode(
        "folder_not_found",
        "Cloud or local server returned 404 for the requested model folder.",
        "list available folders via `comfy models list-folders`",
    ),
    ErrorCode(
        "external_search_failed",
        "`comfy models search --source civitai|hf|external` reached none of the requested public sources; "
        "`message` names each source's error.",
        "check network access to civitai.com / huggingface.co, or retry with one --source",
    ),
    ErrorCode(
        "model_not_found",
        "No asset matched the requested model name exactly. `details.close_matches` lists substring hits.",
        "use `comfy models search --text <substring>` to find candidates",
    ),
    ErrorCode(
        "models_show_local_unsupported",
        "`comfy models show` needs the cloud asset catalog; local servers don't have one.",
        "for local filename listing use `comfy models list-folder <folder>`",
    ),
    ErrorCode(
        "cloud_only_command",
        "The command requires Comfy Cloud (e.g. `comfy assets library`); there is no local equivalent.",
        "sign in with `comfy cloud login` and re-run with `--where cloud`",
    ),
    ErrorCode(
        "asset_not_found",
        "Comfy Cloud has no asset with the content hash passed to `assets library ensure` "
        "(`details.hash`). A file NAME is not a hash: the library is keyed by the sha256 the "
        "upload computed, which `assets library ls` reports per asset.",
        "pass the `hash` from `comfy --json assets library ls --name <file>`, or upload the file "
        "first with `comfy upload <file> --where cloud`",
    ),
    ErrorCode(
        "asset_upload_invalid",
        "`model upload` or `assets library upload` refused the file or `--type` before uploading anything: "
        "`details.reason` is unsupported_file_type (not .safetensors), bad_filename, file_not_found, "
        "file_unreadable (it could not be opened or its size read), empty_file, "
        "unsupported_model_type (`details.valid_types` lists the folders the workspace takes), "
        "bad_expected_sha256 (`--expected-sha256` is not 64 hex), file_changed (the file's sha256, "
        "`details.sha256`, is not `details.expected_sha256`: it changed since the dry run that was approved), "
        "name_in_use (`model upload` only: the folder of the workspace's model library, every member's models, "
        "already holds a model of this name with other bytes, `details.existing`; a second one would change "
        "what the name loads for every workflow in the workspace) or "
        "name_unverified (`model upload` only: too many models with similar names to check that none holds other bytes).",
        "fix the file or `--type` named in the message; for file_changed run the dry run again and get the "
        "new sha256 approved; for name_in_use or name_unverified rename the file; nothing was sent",
    ),
    ErrorCode(
        "asset_upload_wrong_workspace",
        "`model upload --workspace` named a workspace this sign-in does not upload into "
        "(`details.reason` workspace_mismatch; `details.current_workspace` is the one it does), or Comfy "
        "Cloud did not say which workspace that is (`details.reason` workspace_unknown). Nothing was sent.",
        "check `comfy cloud status`; sign in to the approved workspace with `comfy cloud login`, or get the "
        "upload approved for the current one",
    ),
    ErrorCode(
        "model_upload_needs_confirm",
        "`model upload` was run without `--yes` where nothing can answer a prompt. Nothing was sent. "
        "`details.file`, `details.type`, `details.sha256` and `details.workspace_id` name what would be "
        "uploaded; `details.question` is the confirmation nothing could answer.",
        "ask the person to approve uploading the file named, then pass `--yes --expected-sha256 <sha256>`",
    ),
    ErrorCode(
        "model_remove_needs_names",
        "`model remove` was run under `--json` without `--model-names`, where nothing can answer its "
        "selection prompt. Nothing was deleted. `details.model_dir` is the directory it would have listed.",
        "list the files with `comfy --json model list`, then pass --model-names <path> --confirm",
    ),
    ErrorCode(
        "model_remove_not_found",
        "`model remove` under `--json` found none of the names in `--model-names` as a file under the model "
        "directory, so nothing was deleted. `details.not_found` lists names that are not files there and "
        "`details.invalid` names that resolve outside it.",
        "list the files with `comfy --json model list` and pass their `path` values",
    ),
    ErrorCode(
        "model_remove_needs_confirm",
        "`model remove` was run under `--json` without `--confirm`, where nothing can answer its confirmation "
        "prompt. Nothing was deleted. `details.would_delete` lists the files it would have deleted; "
        "`details.not_found` and `details.invalid` the names it would have skipped.",
        "ask the person to approve deleting the files named, then pass --confirm",
    ),
    ErrorCode(
        "asset_upload_refused",
        "Comfy Cloud refused a model upload; the message is the server's. `details.server_code` is its "
        "code, e.g. FEATURE_DISABLED (uploads are off for this workspace), MODEL_STORAGE_LIMIT_REACHED "
        "(the message names the cap), UNSUPPORTED_FILE_TYPE, UNSUPPORTED_MODEL_TYPE or FILE_TOO_LARGE. "
        "Cloud decides the size limit. Retrying the same upload gets the same answer.",
        "act on the server's message; do not retry unchanged",
    ),
    ErrorCode(
        "asset_upload_failed",
        "A model upload did not end in a stored asset: sending the bytes to storage failed after a fresh "
        "retry (`details.status`, null when no answer came), a resumable transfer paused after thirty minutes "
        "without acknowledged progress (`details.reason` upload_paused; `details.bytes_held` counts the bytes "
        "storage holds; `details.session_saved` says whether the session was saved for a later run), "
        "the local file could not be read while it "
        "was being sent (`details.reason` file_unreadable; not retried), this machine's TLS settings stopped "
        "the PUT before it connected (`details.reason` tls_setup, e.g. REQUESTS_CA_BUNDLE naming a missing "
        "file; not retried), a block of the file read for sending was not the block hashed before it "
        "(`details.reason` file_changed: something wrote the file meanwhile; the blocks before it were sent, "
        "none of the changed bytes were, and the upload was not completed, so no asset was added), or "
        "Comfy Cloud's storing task failed or was cancelled (the message carries the task's error, e.g. not a "
        "valid .safetensors file).",
        "retry for a storage failure; for upload_paused run the same command again to continue only when "
        "session_saved is true and the session remains valid; otherwise start a new upload; "
        "for an unreadable file or a task failure fix the file the message names; "
        "for tls_setup fix the certificate setting the message names; for file_changed wait until nothing "
        "writes the file, then run the dry run again",
    ),
    ErrorCode(
        "asset_upload_timeout",
        "Retired: current versions wait until storing ends. Older versions raised this when "
        "the model file was uploaded, but Comfy Cloud had not finished storing it when "
        "`model upload` or `assets library upload` stopped waiting. `details.task_id` is the storing task, "
        "which goes on.",
        "check `comfy assets library ls --tags models` later instead of uploading again",
    ),
    ErrorCode(
        "asset_upload_unverified",
        "Comfy Cloud stored the uploaded file as an asset (`details.asset_id`), but its hash of the stored "
        "bytes is not the local file's (`details.reason` hash_mismatch; `details.stored_hash` against "
        "`details.hash`), or it could not be read to check (`details.reason` hash_unavailable). The asset "
        "exists; do not run a workflow that loads it until it is checked.",
        "for hash_mismatch delete the asset and upload again; for hash_unavailable compare the asset's hash "
        "in `comfy assets library ls --name <file> --tags models` with `details.hash`",
    ),
    ErrorCode(
        "template_fetch_failed",
        "Fetching the per-template workflow JSON from `Comfy-Org/workflow_templates` failed.",
        "check network; if 404, the gallery and templates dir are out of sync — report upstream",
    ),
    ErrorCode(
        "template_workflow_invalid_json",
        "Upstream `templates/<name>.json` was not parseable JSON.",
        "report at https://github.com/Comfy-Org/workflow_templates/issues",
    ),
    ErrorCode(
        "template_ambiguous",
        "`comfy templates get --where …` matched more than one template; `get` resolves exactly one. "
        "`details.candidates` carries up to 10 matches (name + title/type/tags/models) and "
        "`details.matched` the full count.",
        "add another --where filter (e.g. name=<substring>) to narrow to a single template",
    ),
    ErrorCode(
        "template_filter_invalid",
        "A `comfy templates get --where` filter was malformed (not key=value), used an unknown key, "
        "or no filter was given at all. Valid keys: type, category, tag, model, provider, name — "
        "identical semantics to the `templates ls` flags.",
        "pass repeatable `--where key=value` pairs, e.g. `--where type=video --where tag=API`",
    ),
    ErrorCode(
        "cancel_failed",
        "`comfy jobs cancel` could not reach the local server to cancel the prompt.",
        "check the server is still running on the host/port",
    ),
    # --- auth (provider keys + cloud session intertwined) --------------------
    ErrorCode(
        "auth_invalid_key",
        "Missing or empty `--key` on `comfy auth set`.",
        "pass `--key <KEY>`",
    ),
    ErrorCode(
        "auth_not_found",
        "Tried to remove a provider with no stored key.",
        "`comfy auth list` to see what's stored",
    ),
    ErrorCode(
        "auth_not_signed_in",
        "Action requires a Comfy Cloud session.",
        "run `comfy cloud login`",
    ),
    ErrorCode(
        "auth_use_login_for_cloud",
        "`comfy auth set comfy-cloud` is no longer the cloud auth path.",
        "use `comfy cloud login`",
    ),
    ErrorCode(
        "auth_use_logout_for_cloud",
        "`comfy auth remove comfy-cloud` is no longer the cloud signout path.",
        "use `comfy cloud logout`",
    ),
    # --- oauth ---------------------------------------------------------------
    ErrorCode(
        "oauth_register_failed",
        "Dynamic client registration (RFC 7591) failed.",
        "check that the cloud server is reachable",
    ),
    ErrorCode(
        "oauth_authorize_failed",
        "OAuth authorization step failed (user denied, state mismatch, etc.).",
        "re-run `comfy cloud login`",
    ),
    ErrorCode(
        "oauth_token_failed",
        "OAuth token exchange failed.",
        "re-run `comfy cloud login` to start a fresh authorization",
    ),
    ErrorCode(
        "oauth_refresh_failed",
        "OAuth token refresh failed.",
        "run `comfy cloud login` to sign in again",
    ),
    ErrorCode(
        "oauth_timeout",
        "Timed out waiting for browser callback during OAuth login.",
        "re-run `comfy cloud login` and complete the sign-in in your browser",
    ),
    # --- watcher / background jobs -------------------------------------------
    ErrorCode(
        "watcher_crashed",
        "Background watcher process is no longer running; job state is stale.",
        "re-submit the workflow, or check `comfy jobs status <id>` against the server",
    ),
    ErrorCode(
        "watcher_timeout",
        "Background watcher gave up after max runtime without a terminal status.",
        "the job may still be running — check `comfy jobs status <id>`, or re-watch with a longer `--timeout`",
    ),
    ErrorCode(
        "watcher_poll_error",
        "Background watcher encountered a transient error polling the server.",
        "transient — the job is likely still running; re-run `comfy jobs watch <id>`",
    ),
    ErrorCode(
        "server_died",
        "The local ComfyUI server became unreachable (or restarted without the job) while it "
        "was in flight — the server likely crashed or was killed (e.g. an out-of-memory allocation). "
        "Raised by the background watcher and by a foreground (`--wait`) run; recorded on the job state file.",
        "check the ComfyUI server log (it may have been OOM-killed), then `comfy launch` and re-submit; "
        "the prompt_id is in `comfy jobs status <id>`",
    ),
    ErrorCode(
        "unknown_status_stall",
        "Cloud reported a status the CLI does not recognize and it did not change within the stall window.",
        "check `comfy jobs status <id> --where cloud`; report the status so it can be mapped",
    ),
    ErrorCode(
        "no_prompt_ids",
        "`jobs wait` was given no prompt_ids to wait on.",
        "pass one or more prompt_ids, or `--all` to wait on every locally-tracked job",
    ),
    ErrorCode(
        "wait_timeout",
        "`jobs wait` gave up before every job reached a terminal state.",
        "the jobs may still be running — raise `--timeout`, or check `comfy jobs status <id>`",
    ),
    ErrorCode(
        "execution_error",
        "ComfyUI reported an execution error for the workflow.",
        "inspect the error details or re-run with `--wait --verbose`",
    ),
    ErrorCode(
        "transient_auth",
        "An API node's server-side session token expired mid-execution "
        '("Unauthorized: Please login first to use this node"). Transient — not a local credential problem.',
        "resubmit the same workflow — it succeeds on retry; `comfy cloud login` will not help",
    ),
    # --- background server logs ----------------------------------------------
    ErrorCode(
        "no_log_file",
        "`comfy logs` found no captured ComfyUI log — the server was never launched "
        "via `comfy launch --background`, or it was launched externally.",
        "start ComfyUI with `comfy launch` so its output is captured",
    ),
    ErrorCode(
        "log_read_failed",
        "`comfy logs` located the logfile but could not read it — it was removed or its "
        "permissions changed between the existence check and the read (TOCTOU window).",
        "check the file still exists and is readable, then retry",
    ),
    # --- general argument / mode errors --------------------------------------
    ErrorCode(
        "missing_argument",
        "Required argument(s) not provided.",
        "run the command with `--help` to see its required arguments",
    ),
    ErrorCode(
        "json_incompatible",
        "Requested feature is not available in JSON output mode.",
        "drop `--json` (or pass `--no-json`) for this command",
    ),
    ErrorCode(
        "select_no_match",
        "A `--select <expr>` projection was malformed or matched nothing in the payload. The command "
        "fails open — `ok` stays true and exit code stays 0 — and `data` carries a bounded key "
        "inventory of the full payload (`data.inventory`: top-level keys, value types, sizes, one "
        "nested level of keys) plus this advisory in `data.warnings[]`.",
        "read `data.inventory` for the payload's real keys, then re-run with a corrected --select; "
        "grammar: dot path `a.b.c`, array index `a.0.b`, wildcard `items.#.name`, comma multi-select "
        "`name,inputs`",
    ),
    # --- agent ---------------------------------------------------------------
    ErrorCode(
        "agent_state_unreadable",
        "A file in the local agent's data dir (agent.json, permissions.json, "
        "egress-allow.json) could not be read, or is not the shape the agent writes.",
        "fix or remove the file named in the message and try again",
    ),
    ErrorCode(
        "agent_state_unwritable",
        "The local agent's data dir could not be written (permissions, a read-only location, a full disk).",
        "check the data dir's permissions, or pass --data-dir for the dir the agent uses",
    ),
    ErrorCode(
        "agent_bad_args",
        "The command was given nothing to act on, or --approve together with --path/--host (comfy agent allow "
        "needs --approve <id> on its own, or --path and/or --host).",
        "pass --approve <id> for a pending request, or --path <folder> and/or --host <host>",
    ),
    ErrorCode(
        "agent_refused",
        "The folder or host cannot be allowed: relative or missing folder, the whole disk, a credential "
        "store or a folder containing one (the home folder), a .env name, the agent's own data dir; "
        "a wildcard, bare or multi-host value, a loopback/link-local address, or a host the agent never opens. "
        "For --approve, the pending request named such a target: nothing was approved and it stays pending.",
        "allow a narrower folder that holds only what is needed, or give the full host name; "
        "credential stores, the home folder, the whole disk and telemetry endpoints never are; "
        "`comfy agent deny <id>` clears a refused request",
    ),
    ErrorCode(
        "agent_unknown_request",
        "No pending request in the agent's permissions.json carries the id given to `comfy agent allow --approve` "
        "or `comfy agent deny`: it was already approved or denied, the agent never recorded it, or the data dir "
        "is not the one the agent uses.",
        "run `comfy agent permissions` to see the requests waiting and their ids; pass --data-dir if the agent "
        "uses another data dir",
    ),
    ErrorCode(
        "agent_running",
        "`comfy agent allow` or `comfy agent deny` refused to write: an agent is answering on its port from "
        "the same data dir. A running agent is the only writer of its permission files, so a write made here "
        "would be ignored and then overwritten by the agent's next save.",
        "answer a waiting request in the agent panel or on the card in chat, which call the running agent's "
        "own API; to write these files from here instead, stop the agent first",
    ),
    ErrorCode(
        "agent_unconfirmed",
        "`comfy agent allow` or `comfy agent deny` refused to write: the data dir's agent.json names a port, "
        "and something answered on it that did not answer as this agent — a probe that timed out, a body that "
        "was not the agent's. Whether an agent is running is then unsettled, and a write made while one is "
        "would be overwritten by its next save with nothing to show it was lost, so none was made.",
        "if an agent is running, answer the request in the agent panel or on the card in chat; if none is, "
        "delete the stale agent.json in that data dir and run the command again",
    ),
    # --- skills --------------------------------------------------------------
    ErrorCode(
        "unknown_skill",
        "Requested skill is not in the bundled set.",
        "run `comfy skills list` to see available skills",
    ),
    ErrorCode(
        "skill_invalid",
        "A skill path failed format validation (missing SKILL.md, frontmatter name/description, or name/dir mismatch), "
        "or its frontmatter name is a skill the CLI ships.",
        "a skill dir must contain SKILL.md with `name:`/`description:` frontmatter and a name of its own; "
        "run `comfy skills validate <path>`",
    ),
    # --- workflow editor -----------------------------------------------------
    ErrorCode(
        "link_slot_out_of_range",
        "A `workflow validate` finding: a link row of a canvas workflow reads an output slot its source node "
        "does not have, or targets an input slot its node does not have while an input that could take the "
        "value sits empty. The UI→API lowering drops such a row, so the value it was drawn to carry reaches "
        "nothing. `node_id` addresses the target (`70:2011` inside a subgraph).",
        "re-wire it with the `connect` the hint names (it works between two nodes inside one subgraph too) — "
        "don't retype the value the link was meant to carry",
    ),
    ErrorCode(
        "link_source_missing",
        "A `workflow validate` finding: an input is wired from a node that does not exist, so it receives nothing.",
        "wire the input from a real node with `comfy workflow connect`",
    ),
    ErrorCode(
        "workflow_not_frontend_format",
        "Workflow editing requires the UI export (with `nodes[]` / `links[]`); "
        "got API-format. Auto-convert isn't wired yet.",
        "in ComfyUI, use the regular save (File > Save Workflow) — the API export is for `comfy run`, not for editing",
    ),
    ErrorCode(
        "workflow_print_unsupported",
        "`comfy workflow print` refused: the workflow contains something it cannot render faithfully "
        "(legacy group node, duplicate node id, link cycle, unknown `--format`). `details.reasons` lists every "
        "reason. A broken link (missing source node, missing output or input slot, non-integer slot) is not a "
        "refusal: the graph prints with that input as `None`, the line marked `BROKEN`, and a warning naming the "
        "`connect` that repairs it. A link whose target node is missing feeds nothing: it is ignored with a "
        "warning.",
        "fix the listed reasons, or read the graph with `comfy workflow slots` / `comfy workflow ls-nodes`",
    ),
    ErrorCode(
        "workflow_slot_invalid",
        "A slot override failed validation (bad shape, unknown address, etc.).",
        "see `details` — addresses follow `<instance_id>.<input_name>`; "
        "`comfy workflow print <file>` shows every node with its id and widget names",
    ),
    ErrorCode(
        "workflow_edit_invalid",
        "A structured edit (add-node/connect/set-widget/delete-node) failed: "
        "unknown class_type, missing node, bad slot/widget name, or malformed address.",
        "run `comfy workflow print <file>` to see every node, edge and widget value with its id in one read "
        "(`comfy workflow slots <file>` for exact `<node_id>.<input>` addresses, `comfy nodes search` for class names)",
    ),
    ErrorCode(
        "workflow_node_address_ambiguous",
        "A node address reads more than one way in this workflow: the text spells both a root node's own id and "
        "an interior node under a host (`70:1` is root node `70:1` and interior `1` of instance `70`). "
        "Nothing was changed. `details.paths` carries the competing readings as segment arrays.",
        "rename one of the two nodes in the ComfyUI editor, or address the interior node from a host whose id "
        "does not collide — `comfy workflow ls-nodes <file>` lists both",
    ),
    ErrorCode(
        "unknown_enum_value",
        "A workflow edit supplied a value outside the live catalog's allowed options. Details carry the value, "
        "field, valid options and any close match.",
        "use `details.best_match`, `details.did_you_mean`, or an exact value from `details.valid_options`",
    ),
    ErrorCode(
        "no_options_available",
        "A workflow edit targeted a catalog field whose live option list is empty.",
        "install the required option or select a catalog that provides one",
    ),
    ErrorCode(
        "below_min",
        "A workflow edit supplied a numeric value below the live catalog minimum. Details carry the field and bound.",
        "raise the value to the minimum reported in details and retry",
    ),
    ErrorCode(
        "above_max",
        "A workflow edit supplied a numeric value above the live catalog maximum. Details carry the field and bound.",
        "lower the value to the maximum reported in details and retry",
    ),
    ErrorCode(
        "workflow_clear_not_batchable",
        "A batch (`workflow apply` / `workflow foreach`) contained a `clear` op. `clear` wipes the whole "
        "graph and is standalone-only (docs/op-vocabulary-v1.md: batchable = no), so the batch was "
        "rejected atomically — nothing was applied.",
        "run the standalone `comfy workflow clear <file>` first, then apply the remaining ops as a batch",
    ),
    ErrorCode(
        "workflow_reset_doc_not_batchable",
        "A batch (`workflow apply` / `workflow foreach`) contained a `reset_doc` op. `reset_doc` resets the "
        "whole document to the empty baseline and erases its replay history, so it is standalone-only "
        "(docs/op-vocabulary-v1.md: batchable = no) and the batch was rejected atomically — nothing was applied.",
        "run the standalone `comfy workflow reset-doc <file> --confirm` first, then apply the remaining ops as a batch",
    ),
    ErrorCode(
        "workflow_insert_workflow_not_batchable",
        "A batch contained an `insert_workflow` op. A complete workflow insertion is one standalone atomic op, "
        "so nesting it in the spec batch protocol is rejected and nothing is applied.",
        "run `comfy workflow insert-workflow <file> <template>` instead",
    ),
    ErrorCode(
        "workflow_reset_doc_unconfirmed",
        "`comfy workflow reset-doc` was called without `--confirm`. The command fails closed: it erases every "
        "node AND the document's replay history, which no later op can undo.",
        "re-run with `--confirm` if that is really what you want — otherwise `comfy workflow clear <file>` "
        "empties the graph while keeping the document's history",
    ),
    ErrorCode(
        "normalized_value",
        "Warning (not fatal): a set-widget value was rewritten to the value it clearly means: the "
        "nearest matching COMBO option, a digit string on an INT widget as the number, or JSON text "
        "or four numbers on a BOUNDING_BOX widget as the {x, y, width, height} object. Surfaced in "
        "the op's `warnings`.",
        "see the warning's `from`/`to`; pass the exact value to avoid the rewrite",
    ),
    ErrorCode(
        "model_unavailable",
        "Warning (not fatal): `templates fetch` checked the template against an offline catalog and a model "
        "file it names is not installed, with no single same-model file in another precision to use instead. "
        "Listed under `data.unavailable_models` with the closest installed options.",
        "pick another template, or tell the user which model is missing; a `did_you_mean` option is a "
        "different model, not a drop-in",
    ),
    ErrorCode(
        "ui_only_node_skipped",
        "Warning (not fatal): `workflow capture` skipped a UI-only node (Note/MarkdownNote/"
        "Reroute/GetNode/SetNode/PrimitiveNode) — those never reach the API, so capture "
        "omits them by design even though `apply` can mint Note/MarkdownNote. Data flow "
        "through the node was spliced to the real source.",
        "expected for annotated workflows; the recipe rebuilds the executable graph, not canvas decoration",
    ),
    ErrorCode(
        "ui_only_link_dropped",
        "Warning (not fatal): a captured link traced back through UI-only nodes to no real "
        "source (e.g. a dangling Reroute), so `workflow capture` dropped it.",
        "check the named node/input; wire it to a real source before capturing if the link matters",
    ),
    ErrorCode(
        "primitive_feed_unrepresentable",
        "Warning (not fatal): a PrimitiveNode feeds an input that is not a widget on the "
        "target node, so `workflow capture` could not express its value as a set_widget.",
        "set the target input from a real node or widget before capturing",
    ),
    # --- workflow fragments / compose ---------------------------------------
    ErrorCode(
        "fragment_invalid",
        "A workflow fragment file failed schema validation "
        "(bad `_fragment` header, missing fields, dangling `binds`, malformed interior node).",
        "see `details.path` and the message — run `comfy workflow fragment validate <path>` to re-check",
    ),
    ErrorCode(
        "fragment_lib_not_found",
        "The fragment library directory doesn't exist.",
        "create `./fragments/` (default) or pass `--lib <dir>`",
    ),
    ErrorCode(
        "blueprint_not_found",
        "The compose blueprint YAML file doesn't exist.",
        "check the path",
    ),
    ErrorCode(
        "blueprint_invalid_yaml",
        "The blueprint file isn't valid YAML.",
        "lint with `yamllint` or fix the syntax",
    ),
    ErrorCode(
        "blueprint_invalid",
        "The blueprint semantically fails to compose: missing required input/param, "
        "unknown input/param key, duplicate alias, or unresolvable cross-step reference.",
        "see `details.step_alias` and the message",
    ),
    ErrorCode(
        "blueprint_yaml_unavailable",
        "PyYAML is not installed — `comfy workflow compose` needs it to read blueprints.",
        "pip install pyyaml",
    ),
    ErrorCode(
        "compose_io_error",
        "Reading the blueprint or writing the composed workflow failed with an OSError "
        "(permissions, missing parent dir, disk full, unreadable encoding).",
        "check the path is readable/writable and the disk has space",
    ),
    ErrorCode(
        "workflow_conversion_failed",
        "`comfy workflow decompose` or `comfy workflow check` could not flatten a frontend-format workflow "
        "to API format (malformed graph, or object_info that doesn't match the nodes).",
        "re-export from ComfyUI, or pass a matching --input object_info.json",
    ),
    ErrorCode(
        "decompose_io_error",
        "Writing the projected fragment file failed with an OSError (permissions, missing parent dir, disk full).",
        "check the --out/--lib path is writable and the disk has space",
    ),
    # --- preview -------------------------------------------------------------
    ErrorCode(
        "preview_input_not_found",
        "The file passed to `comfy preview` doesn't exist or isn't readable.",
        "check the path",
    ),
    ErrorCode(
        "ffmpeg_unavailable",
        "`comfy preview` needs ffmpeg + ffprobe on PATH and they weren't found.",
        "install ffmpeg (e.g. `brew install ffmpeg` / `apt install ffmpeg`)",
    ),
    ErrorCode(
        "ffmpeg_untrusted",
        "ffmpeg/ffprobe were found, but only inside the directory you ran from, "
        "so they were refused rather than executed — the shape of a planted binary.",
        "run `comfy preview` from a directory that does not contain an ffmpeg/ffprobe binary",
    ),
    ErrorCode(
        "preview_unsupported_media",
        "The file has no image/video/audio stream to preview.",
        "pass an image, video, or audio file",
    ),
    ErrorCode(
        "preview_failed",
        "ffprobe/ffmpeg failed to probe the file or render the preview image.",
        "check the file isn't corrupt; try a different --grid/--width",
    ),
    # --- CQL / object_info ---------------------------------------------------
    ErrorCode(
        "cql_no_graph",
        "No object_info source available (no local server, no `--input`).",
        "pass `--input <path>`, or start the server with `comfy launch`",
    ),
    ErrorCode(
        "object_info_stale",
        "Live object_info fetch failed; the response was served from a cached copy that may be out of date. "
        "`details.source` has the host key; `details.reason` has the fetch error. "
        "Surfaced in `data.warnings[]` (not as an error envelope) so the command still succeeds.",
        "re-run once the server/session is reachable to get a fresh schema",
    ),
    ErrorCode(
        "dynamic_group_unsupported",
        "A node class has a DynamicGroup schema this CLI does not support, so `comfy nodes widget-catalog` "
        "left it out of `types`. Consumers store that class's values opaquely and refuse widget writes to it. "
        "Surfaced in `data.warnings[]` (not as an error envelope) so every other class is still published.",
        "update comfy-cli, or leave the class's widgets unedited",
    ),
    ErrorCode(
        "description_ignored",
        "`comfy workflow save --description` was given a description, but the save went to a "
        "file-backed `/userdata` store with nowhere to keep it: local ComfyUI, or a Comfy Cloud "
        "Workflows-sidebar folder. Surfaced in `data.warnings[]` (not as an error envelope) so the save "
        "still succeeds.",
        "drop `--description`; a sidebar file carries only its name and contents",
    ),
    ErrorCode(
        "workspace_unknown",
        "`comfy workflow save` wrote to a Comfy Cloud Workflows-sidebar folder, but Cloud did not say which "
        "workspace it went to, so `data.url` leaves out the workspace and deployment and opens the workflow or "
        "folder (`data.url_opens`) in whatever workspace the browser is on. Surfaced in `data.warnings[]` (not "
        "as an error envelope) because the save itself succeeded.",
        "switch the browser to the workspace `comfy cloud whoami` shows before opening the link",
    ),
    ErrorCode(
        "workflow_record_unknown",
        "`comfy workflow save` wrote to a Comfy Cloud Workflows-sidebar folder, but Cloud did not show the "
        "workflow record it makes from that file, so `data.workflow_id` and `data.latest_version` are null. "
        "`data.folder_link_reason` says why when workflow links are on: `record_not_found` (Cloud's copy "
        "into its workflow records is best-effort and made none), `record_ambiguous` (more than one record "
        "has the name) or `record_lookup_failed` (the search failed). The link then opens the folder instead "
        "of the workflow. Surfaced in `data.warnings[]` (not as an error envelope) because the file itself "
        "was saved.",
        "find the record with `comfy --json workflow list --name <data.name>`",
    ),
    ErrorCode(
        "api_format_saved_as_record",
        "`comfy workflow save` on a Comfy Cloud workspace that saves into Workflows-sidebar folders was given "
        "an API-format workflow. The sidebar opens files as editor graphs and would show it empty, so it was "
        "saved the record-only way, with no folder and no `data.url`. Surfaced in `data.warnings[]` (not as an "
        "error envelope) because the record save succeeded.",
        "save the editor format (ComfyUI `File > Save`) to get a sidebar folder and a link",
    ),
    ErrorCode(
        "sidebar_file_kept",
        "`comfy workflow delete` on a Comfy Cloud workspace with `cli_cloud_save_enabled` on deleted the "
        "workflow record, but the Workflows-sidebar file the record was made from (`filename` in the "
        "warning) still exists. The file counts as the record's only when the record is the one live "
        "workflow of its name and the file matches the record's latest version; a file that only shares the "
        "name may be another workflow's, and gets no warning. The CLI never deletes sidebar files, so it "
        "stays in the sidebar. Surfaced in `data.warnings[]` (not as an error envelope) because the record "
        "delete succeeded.",
        "remove the file from the Workflows sidebar in Comfy Cloud",
    ),
    ErrorCode(
        "cql_query_invalid",
        "Grammar query failed to parse or evaluate.",
        "check the grammar; `comfy nodes ls --help` has examples",
    ),
    ErrorCode(
        "node_not_found",
        "Requested node class isn't in the loaded environment.",
        "see `details.close_matches` or run `comfy nodes search`",
    ),
    ErrorCode(
        "node_deprecated",
        "`workflow add-node` (or an `add_node` op in a batch) named a class the catalog marks deprecated. "
        "Nothing was added. `details.replacement` names the live class with the same display name when "
        "one exists. `generate --emit-workflow --emit-ops` raises it too, when the node a model maps to "
        "has gone stale; there `details.model` names the model alias and nothing is written.",
        "add `details.replacement` instead, or pass --allow-deprecated "
        '(`"allow_deprecated": true` on the op) when the user asked for that exact node',
    ),
    ErrorCode(
        "path_bounds_invalid",
        "`comfy nodes path` was given `--max-depth` or `--max-paths` below 1. Such a bound admits no "
        "path at all, so the search is refused rather than returning an empty result that would read "
        "as a proof that no route exists.",
        "use `--max-depth 6 --max-paths 10` (or any bound >= 1)",
    ),
    ErrorCode(
        "expand_miss",
        "`comfy nodes search --expand-top N` matched a node class but could not resolve its full schema "
        "from the catalog. Surfaced as a per-hit error entry inside `data.expanded[]` (not as an error "
        "envelope) — the search itself still succeeds and the other hits still expand.",
        "the hit itself is still valid; inspect it directly with `comfy nodes show <class_type>`",
    ),
    # --- code search ----------------------------------------------------------
    ErrorCode(
        "bad_args",
        "`comfy code-search-context` was given a line range it cannot serve: `--start-line` below 1, "
        "`--end-line` before `--start-line`, a span over 200 lines, a `--commit` that is not a full "
        "40-character SHA, a `--repo` that is not an `owner/name` pair, or a `--file` that is absolute "
        "or contains `..`. Nothing was fetched, so no third-party bytes entered the caller. Pinning is "
        "the point of the command: a branch name or a URL is refused rather than resolved, because the "
        "range a caller copied off a search result only means anything at the commit it came from.",
        "copy `repository`, `commit`, `file` verbatim from the search result and request at most 200 lines",
    ),
    ErrorCode(
        "context_unavailable",
        "`comfy code-search-context` could not return a pinned range that was itself well-formed: the "
        "file is missing at that commit, the fetch failed or was redirected, the file exceeds the 1 MiB "
        "cap, the range exceeds the 16 KiB snippet cap, or the content is not UTF-8 text. The search hit "
        "it came from is still valid -- only the expansion failed, and the bounded window already on the "
        "match is usually enough.",
        "continue from the source window already on the match, or request a smaller range at the same commit",
    ),
    ErrorCode(
        "search_unavailable",
        "`comfy code-search --json` got a search response it could not turn into pinned results: a "
        "result entry, file path, line match, stats block, or commit id (indexed or default-branch) was "
        "malformed. No partial result is returned, because a match without a valid pinned commit cannot "
        "be expanded or cited. The human diagnostic goes to stderr.",
        "retry the search later; if it persists, narrow the query with --repo or a more specific pattern",
    ),
    # --- file transfer (upload / download) -----------------------------------
    ErrorCode(
        "upload_failed",
        "HTTP error during file upload to the server's input directory.",
        "check the file exists and the server is reachable",
    ),
    ErrorCode(
        "download_failed",
        "A download failed. Either an HTTP error while fetching a job's output file, or "
        "`comfy model download` failing to fetch the model (transfer error, Hugging Face "
        "download error, or an unresolvable CivitAI model/version). `details.url` carries the "
        "source URL; `details.stage` is `resolve` when the failure was metadata lookup, not transfer.",
        "check that the source URL is reachable and the job completed successfully",
    ),
    ErrorCode(
        "model_file_exists",
        "`comfy model download` refused to overwrite an existing file at the target path "
        "(`details.path`). The download was NOT performed — the command fails rather than "
        "exiting 0, so a caller can't mistake the skip for a completed download.",
        "pass `--filename` to save under a different name, or remove the existing file",
    ),
    ErrorCode(
        "model_download_in_flight",
        "`comfy model download` refused to start because a live download is already writing to "
        "the same destination (`details.path`). `details.download_id` names that download, "
        "`details.status` is its current status, and `details.kind` is `background` (a detached "
        "worker) or `foreground` (a `comfy model download` running in another terminal). The httpx "
        "downloader streams into a `.part` sibling, so the destination stays absent until the "
        "transfer completes — without this check two submissions would both run and the later one "
        "would silently overwrite the earlier; under `--downloader aria2`, which writes straight to "
        "the destination, they would interleave into the same file.",
        "track it with `comfy model download-status <id>`; a background download can be stopped "
        "with `comfy model download-cancel <id>`, a foreground one with Ctrl-C in its own terminal",
    ),
    ErrorCode(
        "model_download_claim_contested",
        "`comfy model download` (foreground or `--background`) found the destination's claim lock "
        "held by another process, and that holder does not resolve to a readable download record. Holding the lock "
        "is what proves the destination is taken, so the refusal stands regardless — but there is "
        "no record to quote, which is why this is a distinct code rather than a "
        "`model_download_in_flight` missing its `status`/`kind` fields. `details.path` is the "
        "destination, `details.claim_file` the claim the lock is held on, and "
        "`details.download_id` the holder's recorded id when the claim payload was readable "
        "(null otherwise — it may be a rewrite in progress, or locked against reading on Windows).",
        "check `comfy model downloads`, then retry",
    ),
    ErrorCode(
        "model_download_foreground_cancel",
        "`comfy model download-cancel` refused to cancel a download that is running in the "
        "foreground of another terminal (`details.id`, `details.pid`). A background download runs in "
        "its own session, so cancelling it signals only the worker's process group; a foreground "
        "download's recorded pid is the user's own CLI process, which shares the terminal's "
        "foreground process group — signalling that group would kill the surrounding shell job "
        "rather than just the transfer. Once the foreground process is gone its record reconciles "
        "to `failed` and `download-cancel` will sweep the partial file as usual.",
        "interrupt it with Ctrl-C in the terminal running it",
    ),
    ErrorCode(
        "hf_not_a_file",
        "The `--url` is a Hugging Face page (a bare repo, a `tree` browser, a dataset or space) "
        "rather than one model file. Hugging Face serves those as `200 text/html`, so without this "
        "refusal the download would succeed and write the page's HTML to the model destination.",
        "use the file's own download link, `https://huggingface.co/<org>/<repo>/resolve/<branch>/<file>`",
    ),
    ErrorCode(
        "hf_unauthorized",
        "Hugging Face returned 401 for the model URL and no Hugging Face API token is configured "
        "(gated or private repo).",
        "set the token via `comfy model download --set-hf-api-token <token>` or the `HF_API_TOKEN` "
        "environment variable",
    ),
    ErrorCode(
        "model_download_option_conflict",
        "`comfy model download` was given an option that does not apply to its `--where`: a local-only option "
        "(`--relative-path`, `--filename`, `--downloader`, `--background`, `--set-civitai-api-token`, "
        "`--set-hf-api-token`) with `--where cloud`, or `--type` without it. `details.options` names them. "
        "Nothing was downloaded or imported.",
        "drop the options named, or pick the other `--where`",
    ),
    ErrorCode(
        "model_import_invalid",
        "`comfy model download --where cloud` refused the import before asking Comfy Cloud to start it: "
        "`details.reason` is missing_type (no `--type`), unsupported_model_type (`details.valid_types` lists "
        "the folders), insecure_url (not https) or unsupported_source (not huggingface.co, civitai.com or "
        "civitai.red). Nothing was imported.",
        "fix the url or `--type` named in the message",
    ),
    ErrorCode(
        "model_import_refused",
        "Comfy Cloud refused to import the model; nothing was imported. `details.server_code` is its code: "
        "PRIVATE_MODELS_DISABLED (the workspace is not eligible: model imports need an active Creator, Pro, Team or "
        "Enterprise plan on the workspace, and an operator can also disable them), "
        "MODEL_STORAGE_LIMIT_REACHED (the workspace's model storage is full; every plan has the same cap), or "
        "a 400 for a url Comfy Cloud cannot download (the message is the server's).",
        "for PRIVATE_MODELS_DISABLED ask whoever manages the workspace's plan (Settings > Plan & Credits); "
        "for MODEL_STORAGE_LIMIT_REACHED "
        "delete unused models in the Model Library; otherwise act on the message, do not retry unchanged",
    ),
    ErrorCode(
        "model_import_failed",
        "Comfy Cloud accepted the import but its download task failed or was cancelled (`details.task_id`, "
        "`details.status`); the message carries the task's error. Nothing was added to the library.",
        "check that the url points at the model file, or try another copy of the model",
    ),
    ErrorCode(
        "model_import_interrupted",
        "Ctrl-C or SIGTERM stopped `model download --where cloud` while it waited on the import task "
        "(`details.task_id`, `details.signal`). Only the wait stopped: Comfy Cloud goes on importing. "
        "Exits 130 (SIGINT) or 143 (SIGTERM).",
        "run the same command again: Comfy Cloud keys the import on the source url, so it re-attaches "
        "to the running task instead of downloading twice",
    ),
    ErrorCode(
        "download_no_outputs",
        "The job has no output files: still running, failed, text output only, or nothing new saved (details.job_status says which when known).",
        "running: wait for the job to complete; completed or failed: check `comfy jobs status <prompt_id>` — waiting will not help",
    ),
    ErrorCode(
        "download_no_prompt",
        "No prompt_id was provided to the download command.",
        "pass a prompt_id argument, or pipe from `comfy --json run --wait`",
    ),
    ErrorCode(
        "download_job_not_found",
        "The prompt_id wasn't found in state files or the server API.",
        "check the prompt_id and ensure the job has completed",
    ),
    # --- background model downloads (`model download --background`) ----------
    ErrorCode(
        "download_not_found",
        "No download state file matches the given download id. Both `--background` submissions and plain "
        "foreground `comfy model download` runs write one, so an id that resolves to neither was never "
        "written, or its record has already been pruned.",
        "list the known downloads with `comfy model downloads`",
    ),
    ErrorCode(
        "download_state_unwritable",
        "The `.comfy-downloads` state directory (in the workspace, or under `COMFY_DOWNLOAD_STATE_DIR`) could not be written.",
        "check the workspace is writable, set COMFY_DOWNLOAD_STATE_DIR to a writable absolute directory, "
        "or run without --background",
    ),
    ErrorCode(
        "download_worker_spawn_failed",
        "The detached background download worker could not be started.",
        "run without --background to download in the foreground",
    ),
    ErrorCode(
        "setup_missing_where",
        "--non-interactive requires --where (local or cloud).",
        "comfy setup --non-interactive --where cloud --api-key sk-...",
    ),
    ErrorCode(
        "setup_no_auth",
        "Cloud requires authentication in non-interactive mode.",
        "pass --api-key sk-... or run `comfy cloud login` first",
    ),
    # --- project (project/1 convention) ---------------------------------------
    ErrorCode(
        "project_already_exists",
        "`comfy project init` ran in a directory already governed by a comfy.yaml project (`details.root`).",
        "use the existing project, or init outside it",
    ),
    ErrorCode(
        "project_not_found",
        "No comfy.yaml (schema project/1) governs the current directory.",
        "run: comfy project init",
    ),
    ErrorCode(
        "asset_not_pushed",
        "A blueprint references `$asset.<name>` with no matching entry in .comfy/assets.lock.json "
        "(or the file is missing under assets/).",
        "run: comfy assets push",
    ),
    ErrorCode(
        "asset_stale",
        "A referenced asset changed on disk after its last push — its sha256 no longer matches the lock.",
        "run: comfy assets push",
    ),
    ErrorCode(
        "var_not_defined",
        "A blueprint references `$var.<name>` with no matching entry under `vars:` in the project's comfy.yaml.",
        "add the name under `vars:` in <root>/comfy.yaml, then re-compose",
    ),
    # --- generate / emit -----------------------------------------------------
    ErrorCode(
        "generate_target_required",
        "`comfy generate` was invoked with a flag token where its first positional argument (the "
        "partner model alias) belongs — e.g. `comfy generate --prompt=x`. `generate` is a "
        "cloud/partner verb that spends credits; it always needs a model alias first.",
        'name a model alias first (`comfy generate flux-pro --prompt "…"`, `comfy generate list` to '
        "browse them), or use `comfy run-template` for local text-to-image",
    ),
    ErrorCode(
        "generate_unknown_model",
        "The model alias/id passed to `comfy generate` (or `generate schema` / `generate resume`) is "
        "not in the partner-endpoint catalog.",
        "run `comfy generate list` to see available models; `comfy generate refresh` re-fetches the catalog",
    ),
    ErrorCode(
        "generate_bad_args",
        "`comfy generate` could not parse its arguments: a missing/malformed flag value, a missing "
        "required model parameter, a bad subcommand usage, or a resume of a non-polling model.",
        "run `comfy generate schema <model>` for the parameter list, or `comfy generate --help` for usage",
    ),
    ErrorCode(
        "generate_timeout_invalid",
        "`comfy generate --timeout` was given a value that isn't a number.",
        "pass seconds as a number, e.g. `--timeout 300`",
    ),
    ErrorCode(
        "generate_api_error",
        "The partner-proxy API rejected the call or returned an unusable response (auth failure, "
        "non-2xx status, non-JSON body). `details.status` / `details.body` carry the response when "
        "the failure was an HTTP status.",
        "check `comfy cloud login` / COMFY_API_KEY and the reported status; retry if it was a 5xx",
    ),
    ErrorCode(
        "generate_network_error",
        "A transport-level failure (DNS, TLS, connect, read timeout) while talking to the partner "
        "proxy — the request may never have reached it.",
        "check network connectivity and retry; raise `--timeout` if the model is slow",
    ),
    ErrorCode(
        "generate_job_failed",
        "The partner job reached a terminal non-succeeded state (failed/cancelled). "
        "`details.response` carries the raw partner response.",
        "check `details.response` for the partner's reason; fix the inputs and re-run, or "
        "`comfy generate resume <model> <job_id>` if the job may still settle",
    ),
    ErrorCode(
        "generate_spec_invalid",
        "`comfy generate refresh` fetched an OpenAPI document that failed validation, so it was "
        "refused rather than cached over the working catalog.",
        "check COMFY_API_BASE_URL points at the Comfy API; the existing cached catalog is still usable",
    ),
    ErrorCode(
        "emit_workflow_unsupported_model",
        "`generate --emit-workflow` has no ComfyUI partner-node mapping for the requested model "
        "(`details.model`); most of the proxy catalog is proxy-only. `details.supported` lists the "
        "aliases that can be emitted — the same set `generate list` flags with `emit_supported: true`; "
        "`details.suggested` is the subset producing the same media as the requested model whose required "
        "inputs the request already carries, same partner first (empty when none fits as given).",
        "retry with the first alias in `details.suggested`, or pick any with `emit_supported: true`, or drop "
        "--emit-workflow and call the model through the proxy",
    ),
    ErrorCode(
        "emit_workflow_failed",
        "`generate --emit-workflow` could not build the partner-node workflow for a supported model "
        "(missing/invalid inputs, or the destination path could not be written).",
        "check that all required inputs are provided and the destination path is writable",
    ),
    # --- custom node registry ------------------------------------------------
    ErrorCode(
        "node_publish_failed",
        "Publishing a custom-node version to the registry failed: either a "
        "client-side validation gap (missing publisher id / project name in "
        "pyproject.toml) or a non-2xx from the registry. `details.status` and "
        "`details.body` carry the response when it was an HTTP failure.",
        "check `details.body`; ensure `[tool.comfy] publisher_id` and `[project] name` are set, and the token is valid",
    ),
    ErrorCode(
        "registry_install_failed",
        "`comfy node registry-install` fetching a custom node from the registry failed with a non-2xx. "
        "`details.status` and `details.body` carry the response.",
        "check the node id and version exist in the registry (`comfy node registry-list`); check `details.body`",
    ),
    ErrorCode(
        "spend_consent_required",
        "A credit-spending command hit its spend gate with no consent, so it failed closed — "
        "nothing was submitted and no credits were spent. `comfy run-template` raises this when a "
        "template uses partner-API (paid) nodes and `--allow-spend` is absent or the interactive "
        "confirmation was declined (`details.partner_nodes` / `details.gallery_signals` carry the "
        "evidence); `comfy generate` raises it when a credit-spending call runs non-interactively "
        "(`--json` / no TTY) with no consent.",
        "consent to the spend and re-run — `comfy run-template --allow-spend`, or "
        "`comfy generate --yes` (persist with `comfy generate consent always`)",
    ),
    # --- update / version switch --------------------------------------------
    ErrorCode(
        "update_version_target_invalid",
        "`comfy update --version` was combined with a target other than `comfy`.",
        "run `comfy update comfy --version <version>`",
    ),
    ErrorCode(
        "update_custom_nodes_failed",
        "`comfy update all --exit-on-fail` ran `cm-cli update all` and it exited non-zero. "
        "The update is not atomic, so some packs may have updated before the failure; "
        "`details.cm_cli_returncode` carries cm-cli's raw status (the process exit code is "
        "normalized — signals become 128+N, and 2 becomes 1 so it can't be confused with a "
        "CLI usage error).",
        "read the cm-cli output above for the failing pack, then re-run `comfy update all`",
    ),
    # --- ComfyUI install (`comfy install`) ------------------------------------
    ErrorCode(
        "install_target_not_git_repo",
        "`comfy install` found the target workspace directory already present but it is not a git "
        "repository (e.g. a leftover or unrelated folder), so nothing was cloned or installed. "
        "`details.path` is the directory.",
        "choose another --workspace, or remove/rename the existing folder and re-run `comfy install`",
    ),
    ErrorCode(
        "install_target_not_comfyui",
        "A nightly `comfy install` (no `--version`) found that the target workspace directory is a git "
        "repository but not a recognized ComfyUI checkout, so it stopped before installing anything into "
        "it. `details.path` is the directory and `details.remotes` its git remote URLs. "
        "`details.cloned_by_this_run` tells the two cases apart: false means the directory was already "
        "there and is untouched; true means this run cloned it from an unrecognized `--url` and left the "
        "clone in place. A versioned install does not raise this code: it accepts any git repository as "
        "the target and checks the requested tag out in it.",
        "choose another --workspace, or remove/rename the existing folder and re-run `comfy install`",
    ),
    ErrorCode(
        "update_cli_failed",
        "`comfy update cli` could not upgrade comfy-cli: either no usable installer was found "
        "(a `uv tool` env without `uv` on PATH, or an env without pip), the uv receipt is unreadable "
        "or pins the CLI to an exact version, or the installer could not start or exited non-zero. "
        "`details.returncode` carries a non-zero exit status.",
        "follow the error's hint; for a `uv tool` install, ensure `uv` is on PATH and use the stated "
        "UV_TOOL_DIR; change an exact version pin only through an explicit reinstall",
    ),
    ErrorCode(
        "version_switch_unknown_version",
        "`comfy update comfy --version X` could not resolve X to a ComfyUI tag; the workspace was left untouched.",
        "run `git tag --list 'v*'` in your ComfyUI workspace to see every available version",
    ),
    ErrorCode(
        "version_switch_git_unavailable",
        "`comfy update comfy --version X` could not use git at all — it is absent from PATH, or the "
        "only match resolved into the directory you ran from and was refused. Reported separately so "
        "it isn't misread as the requested version not existing.",
        "a version switch needs a usable git — install it, or run from a directory that has no git binary in it",
    ),
    ErrorCode(
        "version_switch_dirty_tree",
        "`comfy update comfy --version X --no-stash` found uncommitted changes and refused to switch.",
        "commit or stash your changes, or re-run without --no-stash to stash them automatically",
    ),
    ErrorCode(
        "version_switch_failed",
        "A git operation during `comfy update comfy --version X` failed; any stash that was created is preserved.",
        "resolve the git error in your ComfyUI workspace, then re-run",
    ),
    ErrorCode(
        "version_switch_deps_failed",
        "The version switch checked out successfully but reinstalling requirements.txt failed.",
        "re-run the same command once the cause is fixed; it is idempotent and safe to repeat",
    ),
    # --- feedback ------------------------------------------------------------
    ErrorCode(
        "feedback_message_required",
        "`comfy feedback` was run in JSON/non-interactive mode without an inline message.",
        'comfy feedback "your feedback here"',
    ),
    # --- custom node install (`comfy node install`) ---------------------------
    ErrorCode(
        "node_install_failed",
        "`comfy node install --exit-on-fail` failed: `cm-cli install` exited non-zero "
        '(`details.failed_stage` == "cm-cli", raw status in `details.cm_cli_returncode`) or, '
        "with --fast-deps, the follow-up dependency install failed after the packs installed "
        '(`details.failed_stage` == "dependency-install", raw status in `details.returncode`). '
        "The process exit code is normalized — signals become 128+N, and any status whose low "
        "byte is 0 or 2 becomes 1 so it can't read as success or a CLI usage error.",
        "read the output above for the failing pack or dependency, then re-run `comfy node install --exit-on-fail`",
    ),
    # --- custom node dependency report (`comfy node deps`) --------------------
    ErrorCode(
        "installed_versions_unavailable",
        "`comfy node deps` could not read the workspace venv's raw installed-package metadata "
        "(the guarded `importlib.metadata` probe timed out, returned unparseable output, or failed), "
        "so every parseable requirement is reported with "
        '`status: "unknown"`. Surfaced in `data.warnings[]` (not as an error envelope) so the declared '
        "requirements are still reported.",
        "check the workspace interpreter runs (`comfy env`), then re-run",
    ),
    ErrorCode(
        "pack_read_error",
        "A pack's `requirements.txt` existed but could not be read (permissions, I/O). That pack's row omits "
        "the unreadable file's requirements. Surfaced in `data.warnings[]` (not as an error envelope) so the "
        "rest of the report still succeeds.",
        "check the file's permissions under `custom_nodes/<pack>/`",
    ),
    ErrorCode(
        "registry_unavailable",
        "`comfy node deps --registry <node-id>` could not reach the Comfy registry (network failure, timeout, "
        "or a non-200 response), so that candidate's row carries `declared: null` plus a per-entry `warning`. "
        "Surfaced in `data.warnings[]` (not as an error envelope): every other pack still reports normally.",
        "check network access to api.comfy.org, then re-run (add `--refresh` to bypass the 1h cache)",
    ),
    ErrorCode(
        "registry_invalid_node_id",
        "A `comfy node deps --registry <node-id>` value was blank or contained characters outside "
        "`[A-Za-z0-9._-]`, so it was rejected without a network call. Registry ids never contain `/`, `?` "
        "or `#`; interpolated into the lookup URL those would retarget the request at a different path "
        "(including the side-effecting install endpoint) or inject a query string. "
        "Surfaced in `data.warnings[]`: the other `--registry` ids still report normally.",
        "pass the pack's registry id as shown by `comfy node registry-list` (e.g. `comfyui-example`), "
        "not a URL, an `owner/repo` path, or a local directory name",
    ),
    ErrorCode(
        "registry_node_not_found",
        "`comfy node deps --registry <node-id>` reached the Comfy registry, which reported no such node "
        "(HTTP 404) — a misspelled id, or a pack that was never published to the registry. Distinct from "
        "`registry_unavailable`: retrying or `--refresh` will never resolve it. Surfaced in `data.warnings[]`.",
        "check the id with `comfy node registry-list`; an unpublished pack has no registry metadata, so "
        "install it and re-run `comfy node deps` to read its requirements from disk instead",
    ),
    ErrorCode(
        "registry_partial_dependency_metadata",
        "`comfy node deps --registry <node-id>` got a dependency list from the registry containing "
        "non-string entries (e.g. `null`), which were dropped. The row's `declared` list is therefore "
        "incomplete — a dropped entry that would have conflicted is not reported. Surfaced in `data.warnings[]`.",
        "treat that row as partial; read the pack's own `requirements.txt` upstream to confirm the full set",
    ),
    ErrorCode(
        "registry_no_dependency_metadata",
        "`comfy node deps --registry <node-id>` reached the registry, but it published no dependency metadata "
        "for that pack's latest version, so the row carries `declared: null` rather than an empty list — the "
        'API cannot distinguish "declares nothing" from "field absent". Surfaced in `data.warnings[]`.',
        "the pack publisher must publish a version declaring its dependencies; nothing to fix locally",
    ),
    # --- build (the serverless builder) --------------------------------------
    ErrorCode(
        "build_models_dir_missing",
        "`comfy build init` could not find a models/ directory to scan. `details.path` carries the "
        "resolved path. Either no workspace is selected or the given `--models-dir` doesn't exist.",
        "run from a ComfyUI workspace, or pass `--models-dir <path>` pointing at your models/ folder",
    ),
    ErrorCode(
        "build_spec_write_error",
        "`comfy build` could not write the build spec or legacy scan definition. `details` carries the "
        "path and the underlying OS error.",
        "check the directory exists and is writable",
    ),
    ErrorCode(
        "build_spec_exists",
        "`comfy build init` found an existing build spec at the output path and refused to replace it. "
        "`details.path` carries the exact path left untouched.",
        "pass `--force` to overwrite the local spec intentionally, or choose another `--output` path",
    ),
    ErrorCode(
        "build_missing_input",
        "A build command cannot act on the options it was given. `details.missing` lists every option the "
        "caller must provide (interactive callers are prompted instead); `details.conflict` instead lists "
        "mutually exclusive options that were supplied together, one of which must be dropped; "
        "`details.invalid` lists supplied values that do not match their option's required form.",
        "pass every option named in `details.missing`, drop one of `details.conflict`, or respell every "
        "value in `details.invalid`, and retry",
    ),
    ErrorCode(
        "build_release_not_found",
        "A `comfy build release show`, `logs`, or `manifest` command was asked for a Build's newest release "
        "(RELEASE omitted, or given as a build path such as `.`), but that Build has no release to select. "
        "`details.buildId` names the Build whose exhaustive release list was empty.",
        "run `comfy build release create --target <os>/<gpu>` first, or pass an existing RELEASE id",
    ),
    ErrorCode(
        "build_spec_invalid",
        "A build spec or legacy scan definition could not be read, has an unsupported schema, or is invalid. "
        "`details.path` carries the path when one is available. When `validate` or `push` found model "
        "entries the builder would refuse (a type that is not a model directory, an unsafe filename, a link "
        "with no file extension and no filename, a malformed sha256), the message lists every one and "
        "`details.invalid` carries each as `{field, reason, model}`, `model` naming the entry. `push` checks "
        "the link a local model keeps after it hashes the model's file, so a bad kept link is reported once "
        "the other problems are fixed. A model or node `localPath` that does not resolve is read under the "
        "spec's folder unless `--models-dir` and `--custom-nodes-dir` name the install, so a spec written apart "
        "from its install (`init -o`) needs the folder for each kind of entry it lists; that error's own hint "
        "leads with this code's hint, then says so.",
        "fix the named field, or regenerate the file with `comfy build init`",
    ),
    ErrorCode(
        "build_comfy_version_missing",
        "`comfy build release create` refused to cut from a spec that sets no ComfyUI version "
        "(`definition.baseComfyVersion`), which a release needs; no cut was requested. `details.path` "
        "names the spec. Only a Build read from the spec is checked; with `--id` the builder decides. `init`, "
        "`update` and `validate` report the same gap as a warning in `data.warnings[]` under this code.",
        "run `comfy build update --comfy-version <ref>`, then `comfy build push`, then cut again",
    ),
    ErrorCode(
        "build_workflow_invalid",
        "`comfy build init --from-workflow <path>` or `comfy build update --from-workflow <path>` could not "
        "read the workflow file, or it is not a JSON object. `details.path` carries the path.",
        "pass a workflow saved from ComfyUI (either the editing format or the API export)",
    ),
    ErrorCode(
        "build_not_signed_in",
        "A Builder-backed `comfy build` command found no workspace API key and no usable Cloud JWT, or the "
        "builder refused the one it sent with HTTP 401.",
        "run `comfy cloud login`, or set COMFY_CLOUD_API_KEY to a workspace API key",
    ),
    ErrorCode(
        "build_builder_error",
        "A `comfy build` builder call got an error from the builder API (HTTP error, network failure, or "
        "an unexpected response shape), or the builder refused the upload of `comfy deploy models add` with a 4xx "
        "(an empty file, a size over the limit, a failed join). `details`/message carry the underlying error.",
        "check the builder URL and your access; retry, and inspect the message for the specific failure",
    ),
    ErrorCode(
        "build_stopped",
        "A watched release ended with status stopped (exit 1), even when sibling targets are ready or failed. "
        "`details` carries releaseId, status and the received artifactCounts. A successful log read still exits 0.",
        "inspect the release with `comfy build release show <releaseId>` and read its target logs",
    ),
    ErrorCode(
        "build_not_enabled",
        "The builder returned 403 FEATURE_NOT_ENABLED: the developer platform is in limited beta and the "
        "signed-in account is not enabled for it yet.",
        "the developer platform is in limited beta; request access, then sign in with an enabled account",
    ),
    ErrorCode(
        "tls_verify_failed",
        "The server's TLS certificate could not be verified against this machine's CA trust store. A local "
        "trust problem, not an auth, URL or availability one: `curl` to the same host typically succeeds. "
        "Raised on two surfaces only -- the `comfy build` builder calls and the `comfy deploy` control/data "
        "planes. Other paths still map a verify failure to their own transport code, so its ABSENCE does not "
        "rule a trust problem out. `hint` names the store actually in use.",
        "install `certifi`, or point SSL_CERT_FILE **and** REQUESTS_CA_BUNDLE at a PEM bundle containing "
        "the server's CA (e.g. /etc/ssl/certs/ca-certificates.crt) -- SSL_CERT_FILE covers the urllib call "
        "sites and REQUESTS_CA_BUNDLE the `requests` ones (blob upload, model download)",
    ),
    ErrorCode(
        "build_registry_pin_missing",
        "`comfy build push` sent its identity-keyed public-node subset to the builder's snapshot importer, "
        "which could not vouch for one or more pins. Pushing anyway would save a definition that cannot "
        "reconstruct every requested public node. `push --dry-run` makes the same read-only check and "
        "refuses the same way, uploading and saving nothing. A version the registry has Flagged "
        "is refused here too, though the message does not say so. A pack the registry never answered for "
        "(the importer's `report.unverifiedPins`) is refused with this code as well: unchecked is not placed, "
        "and a retry once the registry answers can pass.",
        "edit the spec to name a published registry version or normalized repository, or remove the node",
    ),
    ErrorCode(
        "build_definition_invalid",
        "The builder refused the build's definition, most often at `push --release` or `release create`. "
        "When the builder lists its reasons, the message lists each problem as `<field>: <reason>`, and "
        "`details.invalid` carries each as `{field, reason}`; otherwise the message is the builder's own "
        "and `details.invalid` is absent. `models[<n>]` counts the models as the spec file lists them after a push, and "
        "under `push --release` each such line and entry also names its model (`model`: its filename, "
        "else its link without query, fragment or userinfo, else its local path). "
        "The cut refuses two things under this code that are not the definition, and the message then "
        "says the builder refused the release: a `targets[<n>]` field (a repeated os/gpu pair, one the "
        "builder cannot build) is the n-th `--target` value, and the hint points at "
        "`comfy build refs build-targets`; a `blob:<id>` field (`not uploaded`, `unknown blob`, an uploaded "
        "size or content that does not match) is a model's file or a node's zip that never reached the "
        "builder whole, and the hint says to delete that `blobId` from its entry and push again, which "
        "uploads the file; an entry with no `source: local` first needs one, with a `localPath`, or "
        "another source it can take (a model's `sourceUri`, a node's `registryVersion` or `repository`). "
        "A refusal of several kinds names each fix.",
        "fix each named field in the spec, then push again; a retry of the same definition is refused the same way",
    ),
    ErrorCode(
        "build_release_held",
        "`comfy build push --release` saved the build, but the save warned about a model link a deployment "
        "could not download, so no release was cut. `details` carries the saved `id`, `syncedRevision` and "
        "every `warnings` entry; a warning at `models[<n>].sourceUri` is the one that holds a release.",
        "fix the model links and push again, or push with --release --release-despite-warnings to cut anyway",
    ),
    ErrorCode(
        "build_release_limit",
        "The builder refused the release cut because the workspace already holds as many releases as its "
        "limit allows, counting every status. `message` is the builder's own wording. `comfy build release "
        "create` and `comfy build push --release` both post to this route and both answer this code, and "
        "each attaches `details.buildId` naming the Build the cut was for. No release was cut and retrying "
        "unchanged is refused again -- but only the cut was refused: under `comfy build push --release` the "
        "push already landed, so the build was created or updated, its blobs were stored, and its id was "
        "written into the spec on disk before the refusal. Under `--json` `details.builds` lists each Build "
        "the caller can see (`id`, `name`, `releases`, `newestReleaseAt`, and, when the deployments could be "
        "read within the 10 seconds, from the builder's host and with the credential the Builds were read with, "
        "`deployments` and `inUse`: how many undeleted deployments, stopped ones included, reference "
        "its releases), and `details.buildsTruncated` is true when the list stopped short of the visible Builds: "
        "past the first 100, or when those reads reached their 10-second deadline, past which no page request "
        "starts. A member "
        "outside the enterprise plan sees only their own Builds while the limit counts every member's, so "
        "the list can hold fewer releases than the limit. When those reads fail, `details` is as before.",
        "see which Builds hold releases in `details.builds`, or list one Build's with `comfy build release ls "
        "--id <build>`; `comfy build quota` shows how many releases are used against the limit. Delete a release "
        "with `comfy build release delete`, or delete a whole build to give up every release it holds, then cut "
        "again",
    ),
    ErrorCode(
        "build_limit",
        "The builder refused to create a build because the workspace already holds as many builds as its "
        "limit allows. The limit counts every member's builds, while `comfy build ls` lists only your own "
        "outside the enterprise plan, so a full workspace can show a short or empty list. `message` is the "
        "builder's own wording, read as text and never parsed. `comfy build push` reaches this code when "
        "neither the spec nor `--id` names a build, so it creates one; `details` carries the status and the "
        "raw body. The spec's files were uploaded "
        "and their ids written into the spec on disk before the refusal, so a retry once there is room "
        "uploads nothing twice.",
        "teammates' builds count but `comfy build ls` lists only yours outside the enterprise plan: delete "
        "one with `comfy build delete --id <build>`, which takes its releases too, or ask a teammate to "
        "delete one, then push again",
    ),
    ErrorCode(
        "build_release_in_use",
        "The builder refused `comfy build release delete` because a deployment still references the "
        "release. `message` is the builder's own wording and names the blocking deployments, though on a "
        "long list it may name only the first several and say so. `comfy build release delete` is the "
        "route that answers this code, and it attaches `details.releaseId` naming the release. A "
        "deployment blocks whatever its state -- serving, stopped or failed -- and stops blocking only "
        "once it has been deleted and its teardown has released its compute.",
        "delete each deployment the message names (stopping one is not enough), wait for its teardown, then retry",
    ),
    ErrorCode(
        "build_in_use",
        "The builder refused `comfy build delete` because a deployment still references one of the "
        "build's releases. `message` is the builder's own wording and names the blocking deployments, "
        "though on a long list it may name only the first several and say so. `comfy build delete` is "
        "the route that answers this code, and it attaches `details.buildId` naming the build. A "
        "deployment blocks whatever its state -- serving, stopped or failed -- and stops blocking only "
        "once it has been deleted and its teardown has released its compute.",
        "delete each deployment the message names (stopping one is not enough), wait for its teardown, then retry",
    ),
    ErrorCode(
        "build_release_delete_needs_confirm",
        "`comfy build release delete` was run without `--yes` in a non-interactive context (JSON output, "
        "an agent, or a pipe) where nothing can answer a confirmation. Delete is refused rather than "
        "blocking on a prompt. `details.releaseId` names the release, and `details.question` carries the "
        "confirmation.",
        "pass `--yes` to confirm the delete when running non-interactively",
    ),
    ErrorCode(
        "build_delete_needs_confirm",
        "`comfy build delete` was run without `--yes` in a non-interactive context (JSON output, an agent, "
        "or a pipe) where nothing can answer a confirmation. Delete is refused rather than blocking on a "
        "prompt. `details.buildId` names the Build, and `details.question` carries the confirmation.",
        "pass `--yes` to confirm the delete when running non-interactively",
    ),
    ErrorCode(
        "build_update_needs_confirm",
        "`comfy build update` was run without `--yes` in a non-interactive context (JSON output, an agent, "
        "or a pipe) where nothing can answer a confirmation. The rescan would replace the spec's `definition` "
        "with what the installation holds now, so the rewrite is refused rather than blocking on a prompt. "
        "`details.question` carries the confirmation nothing could answer.",
        "pass `--yes` to accept the rescan, or `--dry-run` to read the diff without writing anything",
    ),
    ErrorCode(
        "build_id_unknown",
        "`comfy build pull` could not resolve a Build id from `--id` or the local spec, and no interactive "
        "picker could supply one. `details.missing` names `--id`.",
        "pass `--id <build-id>`, or push the spec once so it records its Build id",
    ),
    ErrorCode(
        "build_pull_needs_confirm",
        "`comfy build pull` was run without `--yes` in a non-interactive context. Pull discards local "
        "definition edits in favor of the fetched Build, so the rewrite is refused without explicit consent.",
        "pass `--yes` to overwrite the local spec with the fetched Build, or `--dry-run` to read the diff "
        "without writing anything",
    ),
    ErrorCode(
        "build_pull_unsynced_definition",
        "`comfy build pull` refused a merge that would silently delete definition fields the local spec "
        "sets to a non-empty value and the fetched Build omits. `details.fields` names them. A Build that "
        "carries the field as an empty value is an intentional clear and is applied normally; so is an "
        "absent field whose local value is already empty, because the builder's server-side create paths drop "
        "empty fields on store and their absence is therefore not evidence of a missed round trip. "
        "`definition.schema` and `definition.environment` are exempt: the builder has no typed field for "
        "either, so no builder-owned write path can produce one. The check covers definition fields other "
        "than `models` and `customNodes`, which are reconciled entry by entry -- a Build that omits a "
        "collection still empties it locally.",
        "run `comfy build push` so the Build carries these fields, or delete them from the spec if the Build is authoritative",
    ),
    ErrorCode(
        "build_spec_stale",
        "`comfy build push` refused to overwrite a Build whose remote revision differs from the spec's "
        "`syncedRevision`, or exhausted the bounded `--force` overwrite retries.",
        "run `comfy build pull` to review the remote changes, then retry; use `--force` to overwrite them",
    ),
    ErrorCode(
        "build_spec_not_found",
        "A `comfy build` command found no spec at the path `PATH` resolved to — `<dir>/comfy-build.yaml` for "
        "a directory, or the file itself for a `.yaml`/`.json` `PATH`. `details.path` carries the exact "
        "absolute path probed. `init` is the only build command that proceeds without a spec.",
        "run `comfy build init --name <name> [PATH]` to create one, or pass the PATH that holds the spec",
    ),
    # --- deploy control plane ------------------------------------------------
    ErrorCode(
        "deploy_build_not_pushed",
        "A deploy command needed the local Build, but the spec has no `id`, so it has not been pushed to the "
        "Builder yet.",
        "run `comfy build push`",
    ),
    ErrorCode(
        "deploy_no_deployable_release",
        "Release resolution exhausted the Build's releases without finding one whose Builder summary has "
        "`deployable: true`. The error distinguishes an empty release list from releases that lack a "
        "`linux/nvidia` artifact.",
        "run `comfy build release create --target linux/nvidia` to cut a release with a `linux/nvidia` artifact",
    ),
    ErrorCode(
        "deploy_ambiguous_deployment",
        "Deployment resolution found multiple rows tied at the highest status rank and newest creation time, "
        "or `comfy deploy up`, with deployment updates on, `rollback`, `rename` or `cancel`, given no "
        "`--deployment`, found more than one deployment of the Build to act on. `details.candidateIds` lists every "
        "candidate deployment id, and on `up`, `rollback`, `rename` and `cancel` `details.candidates` lists each "
        "one's id, name, release and status.",
        "pass `--deployment <name|id>` to select one deployment explicitly",
    ),
    ErrorCode(
        "deploy_unrelated_deployment",
        "`--deployment` named an id that is not in the set the command searched. That set differs by verb -- "
        "`details.scope` names it, since `status` searches every live deployment of the Build while `up` searches "
        "only those on the release it is reconciling, so an id can be refused by one and accepted by the other. "
        "`details.candidateIds` lists the ids that are in scope, and `details.deploymentId` echoes the one asked for.",
        "pick one of `details.candidateIds`, which lists every deployment this command can act on -- or when that list is empty, drop `--deployment` to let the command pick or create one",
    ),
    ErrorCode(
        "deploy_name_not_found",
        "`--deployment`, or an argument of `comfy deploy promote`, named a deployment by a name no live deployment "
        "of the Build holds. `details.names` lists the names the Build's live deployments hold, and "
        "`details.buildId` says which Build was searched. An empty list means none of them has a name, because "
        "they predate names or comfy-deploy does not serve names yet, or the Build has no live deployment.",
        "pick one of `details.names`, or pass the deployment's id",
    ),
    ErrorCode(
        "deploy_build_not_found",
        "comfy-cli could not tell which Build a deployment name belongs to: `<build>/<name>` named a Build no "
        "Build in the workspace has as its name or id, or a bare name was given outside any Build's folder.",
        "run the command from the Build's folder, or name the Build as `<build>/<name>`; `comfy build ls` lists "
        "each Build's name and id",
    ),
    ErrorCode(
        "deploy_ambiguous_build",
        "`<build>/<name>` named a Build by a name two or more Builds share, since a Build's name is not unique in "
        "a workspace. `details.buildIds` lists each Build with that name.",
        "name the Build by its id, as `<build id>/<name>`",
    ),
    ErrorCode(
        "deploy_invalid_name",
        "`comfy deploy up --name` or `comfy deploy rename` was given a name comfy-deploy would refuse. A name is 1 "
        "to 40 lowercase letters, digits and hyphens, starting and ending with a letter or digit, and never "
        "starting with `dep-`. "
        "comfy-cli refuses it before calling comfy-deploy, so nothing was created or renamed.",
        "pick a name such as `staging` or `canary-2`",
    ),
    ErrorCode(
        "deploy_name_taken",
        "comfy-deploy refused a name another live deployment of the same Build holds, on `up --name` or `rename`. "
        "`details.name` echoes it.",
        "pick another name, or rename that deployment first with `comfy deploy rename`",
    ),
    ErrorCode(
        "deploy_names_unavailable",
        "`comfy deploy rename` reached a comfy-deploy that does not serve deployment names yet: it refused the "
        "rename as a request it does not know, or answered without the name. Nothing was renamed.",
        "wait until comfy-deploy serves names; until then a deployment is reached by its id",
    ),
    ErrorCode(
        "deploy_missing_input",
        "A deploy command is missing a required option. `comfy deploy up` uses this for immutable compute choices, "
        "`comfy deploy run` for `--workflow`, and `up`/`scale` for one worker bound named without the other: "
        "`--min` and `--max` are set as a pair, so a floor is never sent against a ceiling the caller did not "
        "choose. `details.missing` lists every required option.",
        "pass every option named in `details.missing`, then retry",
    ),
    ErrorCode(
        "deploy_bad_request",
        "The deploy control plane rejected structurally invalid input. The message names the invalid field or query parameter.",
        "fix the field or parameter named in the message, then retry",
    ),
    ErrorCode(
        "deploy_server_error",
        "A deploy control-plane request failed in transport or returned an HTTP 5xx. Mutating requests are not retried because their outcome may be unknown; a watch's reads are retried first (see `deploy_watch_lost`).",
        "check network access and COMFY_DEPLOY_URL; retry only after confirming the deployment state",
    ),
    ErrorCode(
        "deploy_not_signed_in",
        "A deploy control-plane request found no workspace API key and no usable Cloud JWT, or the server "
        "rejected the one it sent with HTTP 401.",
        "run `comfy cloud login`, or set COMFY_CLOUD_API_KEY to a workspace API key, then retry",
    ),
    ErrorCode(
        "deploy_not_found",
        "The deployment id does not exist or is outside the signed-in workspace.",
        "check the deployment id with `comfy deploy ls --workspace`",
    ),
    ErrorCode(
        "deploy_forbidden",
        "The signed-in workspace is not allowed to perform the requested deployment operation.",
        "verify the deployment belongs to this workspace and that the account has deploy access",
    ),
    ErrorCode(
        "deploy_conflict",
        "The deployment's current state conflicts with the requested operation; the server message names the state or conflict.",
        "wait for the named state to settle, inspect `comfy deploy status`, then retry",
    ),
    ErrorCode(
        "deploy_payment_required",
        "The deployment operation requires an active subscription or available credit.",
        "restore billing eligibility or credits, then retry",
    ),
    ErrorCode(
        "deploy_quota_exceeded",
        "The workspace reached its active-deployment limit, or the request asked one deployment for more "
        "workers than the workspace's per-deployment worker limit allows. When `comfy deploy up` was refused "
        "at the active-deployment limit, creating, restarting or moving a deployment, `details.activeDeployments` lists the deployments the deploy list shows "
        "holding a slot (`id`, `name`, `releaseId`, `buildId` where the builder names it, `status`, `createdAt`): "
        "every undeleted deployment not failed, stopped or stop_failed. A stopped deployment moving to another "
        "release can also hold one through its queued replacement, so the list can be shorter than the limit.",
        "at the active-deployment limit, `comfy deploy stop` one deployment to free a slot (`comfy build quota` "
        "shows the limit); at the worker limit, lower `--max`; then retry",
    ),
    ErrorCode(
        "deploy_compute_unavailable",
        "The requested GPU and region cannot currently provision the deployment.",
        "choose another pair from `comfy deploy refs compute`, or retry when capacity changes",
    ),
    ErrorCode(
        "deploy_immutable_compute",
        "A ready deployment cannot change its GPU class or region in place.",
        "run `comfy deploy stop`, then `comfy deploy scale --gpu <class> --region <region>`, then `comfy deploy start`",
    ),
    ErrorCode(
        "deploy_deleted",
        "A deleted deployment is an audit record and cannot be started again.",
        "create a new deployment with `comfy deploy up`",
    ),
    ErrorCode(
        "deploy_status_terminal",
        "The deployment was read successfully and is in a state the reading command treats as terminal. The "
        "read itself did not fail, so `data` carries the full payload alongside this block and "
        "`details.status` names the state. The two commands differ, deliberately: `comfy deploy status` "
        "reports only `failed` and `stop_failed`, since a `stopped` deployment is a normal thing to be "
        "asked about; `comfy deploy up` adds `stopped` (with or without `--watch`), because a deployment it was "
        "asked to bring up and that is stopped did not come up, and `unhealthy`, because one that came up and "
        "then degraded is billing without serving and `up` does not change it. `comfy deploy promote` and "
        "`comfy deploy rollback` judge a deployment they moved as `up` does, and report one they left unchanged "
        "without judging it.",
        "for `failed`, inspect `comfy deploy logs` and redeploy with `comfy deploy up`; for `stop_failed`, "
        "re-run `comfy deploy stop` -- it may still be billing; for `stopped`, `comfy deploy start`; for "
        "`unhealthy`, inspect `comfy deploy logs`, or `comfy deploy stop` to stop billing",
    ),
    ErrorCode(
        "deploy_editor_unchanged",
        "`comfy deploy up --editor` or `--no-editor` reached a deployment whose editor server was not read as asked: "
        "the latest answer that showed one had the other value, or none did, or the read to confirm it failed "
        "(`details.read_error` says why). Whatever else `up` did stands (a create, a move, a start, a bounds edit), "
        "so `data` carries the full payload and `changed` says whether it changed anything; `details.requested` is "
        "the value asked for.",
        "run the same `comfy deploy up` again; until it is confirmed the editor server may still be on, and billing",
    ),
    ErrorCode(
        "deploy_watch_lost",
        "The deploy control plane left the reads of a watch (`comfy deploy up`, `promote`, `rollback`, "
        "`comfy deploy status --watch`) unanswered, with an HTTP 5xx or no response, for the whole retry window "
        "of about a minute, or `up`, `promote` or `rollback` followed a move onto another release for an hour "
        "without it landing, or `comfy deploy cancel` followed the update it stopped for ten minutes without it "
        "ending. Only the watch "
        "ended: the deployment's outcome is unknown and it may still be coming up. The exit code is 75, not 1, so a "
        "script can tell this from a deployment that failed. `details.deployment_id` names the deployment.",
        "re-attach with `comfy deploy status --deployment <id> --watch` once the deploy service answers again; "
        "after a move, read `comfy deploy show --deployment <id>` instead: the move has landed once it shows no "
        "pendingUpdate and its releaseId is the release asked for",
    ),
    ErrorCode(
        "watch_auth_lost",
        "A watch over work the server had already accepted (`comfy build release create --watch`, `comfy deploy "
        "up`, `promote` and `rollback`, `comfy deploy status --watch`) was refused with HTTP 401 despite "
        "serialized session recovery and at most one retry, while a refreshable sign-in remains stored. "
        "Only the watch ended: the release may still be building and the deployment may still be coming up. "
        "The exit code is 75, not 1. `details.releaseId` (build) or "
        "`details.deployment_id` (deploy) names what is still running. A 401 before anything was accepted, on a "
        "workspace API key, or with no refreshable sign-in remaining stays `build_not_signed_in` or "
        "`deploy_not_signed_in`.",
        "the stored sign-in was preserved: re-read the work with `comfy build "
        "release show <releaseId>` or `comfy deploy status --deployment <deployment_id> --watch`",
    ),
    ErrorCode(
        "deploy_update_failed",
        "`comfy deploy up`, `promote` or `rollback` moved a deployment onto another release, and the watch saw "
        "the move fail: the new release's copy failed to come up, or the update ended before it landed, which "
        "a `comfy deploy cancel`, a move back to the release it served, or the service dropping it does. The "
        "deployment keeps its id and URL and still serves the release it served before. "
        "`details.serving_release_id` names that release and `details.release_id` the one that failed.",
        "inspect `comfy deploy events --deployment <id>`, which covers the new release's copy; `logs` shows the "
        "release still serving",
    ),
    ErrorCode(
        "deploy_update_replaced",
        "`comfy deploy up`, `promote` or `rollback` moved a deployment onto another release, and before the "
        "move landed a newer update replaced it: someone ran another `up`, `promote` or `rollback` on the same "
        "deployment, and the service cancelled this one. The deployment keeps its id and URL. "
        "`details.release_id` names the release this move asked for and `details.replacing_release_id` the one "
        "the newer update moves to.",
        "run `comfy deploy status --deployment <id>` to see the newer update, and, while it still waits, "
        "`comfy deploy cancel --deployment <id>` to end it",
    ),
    ErrorCode(
        "deploy_updates_unavailable",
        "The command needs deployment updates, which are not on for this workspace yet: the deployment "
        "carries no `revision`. `comfy deploy promote` and `rollback` need it to move a deployment in place, "
        "`history` needs it to list the releases a deployment ran, and `comfy deploy events --release` needs it, "
        "since only there does each event say which release made it. "
        "`details.deployment_id` names the deployment that was read.",
        "for `events --release`, run it without `--release`; for `history`, read `comfy deploy events`; for "
        "`promote` or `rollback`, run the hint's `comfy deploy up --create --release <id>` to start a separate "
        "deployment on that release",
    ),
    ErrorCode(
        "deploy_delete_needs_confirm",
        "`comfy deploy delete` was run without `--yes` in a non-interactive context. The irreversible "
        "teardown and soft-delete are refused without explicit consent; `details.deploymentId` names the "
        "deployment and `details.question` carries the confirmation nothing could answer.",
        "pass `--yes` to confirm the deployment teardown and soft-delete",
    ),
    ErrorCode(
        "deploy_insecure_url",
        "A deploy endpoint resolved to a non-https, non-loopback URL, so the request was refused before any "
        "credential was attached. `details.url` is the offending origin and `details.source` names what "
        "configured it — `COMFY_DEPLOY_URL`, the deployment's own `endpointUrl`, or a job link derived from it.",
        "point COMFY_DEPLOY_URL at an https:// endpoint, or use a loopback address for local development",
    ),
    ErrorCode(
        "deploy_endpoint_unknown",
        "The control plane returned a null or untrusted deployment `endpointUrl`, or a data-plane follow-up/output "
        "link named an origin outside the configured exact-origin allowlists. No data-plane credential is attached.",
        "check COMFY_CLOUD_BASE_URL, COMFY_DEPLOY_HOST_SUFFIXES, or COMFY_DEPLOY_STORAGE_ORIGINS, then retry with a trusted platform origin",
    ),
    # --- deploy data plane ---------------------------------------------------
    ErrorCode(
        "deploy_not_ready",
        "The deployment data plane cannot accept a job yet. `details.status` comes from a fresh control-plane read.",
        "wait if the status is transitional; inspect or repair the deployment if it is terminal",
    ),
    ErrorCode(
        "deploy_workflow_invalid",
        "The data plane rejected the API-format workflow, and `message` is the server's own explanation of "
        "why -- read it first. It usually names the offending node, though some rejections are about the "
        "document rather than a node (a UI-format export, or a count over a per-workflow limit). "
        "`details.node_errors` carries structured per-node failures only when the server sent them, which "
        "this route usually does not.",
        "fix the workflow as `message` describes, then submit again with a new idempotency key",
    ),
    ErrorCode(
        "deploy_workflow_too_large",
        "The job submission is larger than a deployment accepts, 10,000,000 bytes (10 MB), so no job was "
        "created. Usually raised locally before the job request is sent, with `details.request_bytes` and "
        "`details.limit_bytes`; an HTTP 413 from the deployment, which refuses the request before creating a "
        "job, maps here too. Files the workflow names may already have been uploaded as assets by then; a "
        "resubmit finds them by hash and does not upload them again. The size is almost always data held inline in the workflow, such as an embedded "
        "base64 image or a long text value. Files the workflow names by path are uploaded separately and do "
        "not count.",
        "make the workflow smaller: move large inline data into a file under the install's input/ directory "
        "and name that file in the node's input where the node accepts one, then submit again",
    ),
    ErrorCode(
        "deploy_workflow_empty",
        "The `--workflow` file is a JSON object but holds no nodes, so there is nothing to submit. Raised locally, "
        "before any deployment is contacted.",
        "export a workflow that contains at least one node",
    ),
    ErrorCode(
        "deploy_workflow_not_api_format",
        "The `--workflow` file parsed as JSON but is not an API-format workflow -- its root is not an object whose "
        "values carry `class_type`. Raised locally, before any deployment is contacted; distinct from "
        "`deploy_workflow_invalid`, which is the data plane rejecting a workflow that was submitted.",
        "pass a ComfyUI API-format workflow: a JSON object whose values carry `class_type`",
    ),
    ErrorCode(
        "deploy_workflow_format_ui",
        "`comfy deploy run` received a UI-format workflow carrying `nodes` and `links`. Deployment releases expose "
        "no node-schema endpoint, so the CLI cannot convert that graph safely and refuses it before any request.",
        "use ComfyUI's 'File > Export (API)' to save as API format, or convert locally with `comfy run` against a "
        "running ComfyUI instance",
    ),
    ErrorCode(
        "deploy_workflow_asset_outside_root",
        "A `comfy deploy run` workflow input named a real local file that no allowed ComfyUI asset directory "
        "holds. `details.path` is the file the string resolved to and `details.asset_roots` lists every directory "
        "that was allowed. A workflow is third-party data, so the scanner reads only from the install's "
        "`models/`, `input/` and `output/` directories rather than from anywhere under the working directory.",
        "move the file under the install's models/, input/ or output/ directory, or pass `--asset-root <dir>`",
    ),
    ErrorCode(
        "deploy_workflow_asset_marker_reserved",
        "A `comfy deploy run` workflow arrived carrying a `core/ASSET` block whose `info.id` already uses the "
        "CLI's reserved `local-asset:` prefix, which `details.id` carries. No legitimate producer emits that id, "
        "and honouring it would repoint the reference at a file this run uploaded from the caller's machine.",
        "remove the `local-asset:` asset id from the workflow and reference the local file by its path instead",
    ),
    ErrorCode(
        "deploy_rate_limited",
        "The deployment job queue is full or the data plane refused the request rate.",
        "wait for queue capacity before submitting again",
    ),
    ErrorCode(
        "deploy_idempotency_reuse",
        "The v2 data plane rejected a previously used single-use idempotency key and did not execute the duplicate request.",
        "do not retry the duplicate invocation automatically",
    ),
    ErrorCode(
        "deploy_endpoint_unreachable",
        "A job submission failed before reaching the deployment's data plane (connection refused, DNS failure, or a proxy refused the tunnel), so no job was created.",
        "check the network path to the endpoint host in details.host (a proxy or firewall must allow it), then submit again",
    ),
    ErrorCode(
        "deploy_job_submit_unknown",
        "A job submission timed out, lost its connection, or returned HTTP 5xx, so the job may exist. No job id "
        "came back, and the CLI has no command that finds a job by its idempotency key, so it cannot say whether "
        "the job was created. `details.idempotency_key` is the key sent with the submission.",
        "do not resubmit automatically: every `comfy deploy run` uses a new idempotency key, so a resubmit is a "
        "second billed job if the first one was created",
    ),
    ErrorCode(
        "deploy_job_failed",
        "The final authoritative GET for a v2 data-plane job reported `status: failed`. "
        "`details.job` carries that complete terminal snapshot, including its server error and metrics.",
        "inspect `details.job.error`, fix the workflow or inputs it names, then submit a new job",
    ),
    ErrorCode(
        "deploy_job_canceled",
        "The final authoritative GET for a v2 data-plane job reported `status: canceled`. `details.job` carries "
        "the complete terminal snapshot.",
        "submit a new `comfy deploy run` invocation if the workflow should execute again",
    ),
    ErrorCode(
        "deploy_asset_missing",
        "An input the run needs is not an asset this account can reach. Either a v2 asset hash probe found "
        "no blob the caller may mint from while uploads were disabled by `--no-upload` or not allowed by "
        "`--allow-upload` (`details.missing[]` names every such file with its absolute `local_path`, `bytes` "
        "and `hash`; `details.file_path` and `details.hash` repeat the first), or the submitted workflow "
        "referenced an asset id the account cannot mint, which the server reports as `missing_asset` in "
        "`details.server_code`.",
        "approve the files in `details.missing[]` and rerun with `--allow-upload <hash>` for each, remove "
        "`--no-upload` to permit any upload, or upload the input before retrying",
    ),
    ErrorCode(
        "deploy_asset_upload_failed",
        "A v2 multipart asset upload failed or the server rejected its `expected_hash`. A hash mismatch "
        "mints no asset and reports `hash_mismatch` in `details.server_code`. With `--allow-upload`, it also "
        "covers a private temporary copy of the file that could not be made (a full disk, say): "
        "`details.local_path` names the file and `details.temp_dir` the folder. That file was not uploaded; "
        "approved files before it may already be, and a retry reuses them. `comfy deploy models add` uses it for "
        "a model file removed or made unreadable after it was checked, while hashing or sending it: "
        "`details.local_path` names the file and `details.reason` is `file_not_found` or `file_unreadable`.",
        "verify the local file is stable and readable, then retry the upload",
    ),
    ErrorCode(
        "deploy_model_not_ready",
        "`comfy deploy run`: the workflow names a model file still being added to the deployment "
        "(`comfy deploy models add`), so the gateway refused the job before creating it; `message` is its sentence. "
        "Not retried.",
        "wait until `comfy deploy models ls <deployment>` shows the file ready, then run the job again",
    ),
    ErrorCode(
        "deploy_model_failed",
        "A model file added straight to a deployment was not added: `comfy deploy run` was refused because the "
        "workflow names it (`message` is the gateway's sentence), or `comfy deploy models add` saw it fail while "
        "waiting. Why it failed is in comfy-deploy's log, never in the output.",
        "remove it with `comfy deploy models rm <deployment> <file>`, wait until `comfy deploy models ls "
        "<deployment>` no longer lists it, then add it again",
    ),
    ErrorCode(
        "deploy_model_removed",
        "`comfy deploy models add` was waiting on a model file whose removal from the deployment was started while "
        "it was being added. Either it left the listing and is no longer on the deployment, or it still reads "
        "`removing` and comfy-deploy refuses to add the same name until the removal finishes. `details.model` is "
        "the entry as last read; `details.model.status` is `removing` for the second.",
        "wait until `comfy deploy models ls <deployment>` no longer lists it, then add it again with "
        "`comfy deploy models add <deployment> <file> --type <folder>`; there is nothing to remove",
    ),
    ErrorCode(
        "deploy_model_wait_timeout",
        "`comfy deploy models add` waited 30 minutes and the model file still read `adding`, or the deploy control "
        "plane left its reads unanswered, with an HTTP 5xx or no response, for the whole retry window of about a "
        "minute, as with `deploy_watch_lost`. Only the wait ended: "
        "the file may still be adding. The exit code is 75, not 1, as with `deploy_watch_lost`, so a script can "
        "tell this from a file that failed. `details.waitedSeconds` is how long it waited and `details.model` the "
        "entry as last read.",
        "run `comfy deploy models ls <deployment>` to see when it is ready",
    ),
    ErrorCode(
        "deploy_models_unavailable",
        "`comfy deploy models add` reached a comfy-deploy where adding models to a deployment is not on for "
        "the workspace: it answered 404 with no error code. Nothing was added. Sent in pieces, no byte was sent; "
        "a builder that answers one upload link instead has the whole file sent before the refusal is known. "
        "`details.deploymentId` names the deployment.",
        "upload the file to the workspace library instead with `comfy assets library upload <file> --type <folder>`",
    ),
    ErrorCode(
        "deploy_model_not_found",
        "`comfy deploy models rm` matched no model file added to the deployment, or more than one (the same "
        "name in two folders). `details.name` is what was asked for and `details.matches` the entries it matched.",
        "run `comfy deploy models ls <deployment>`, then name the file as <folder>/<file> or by its id",
    ),
    ErrorCode(
        "deploy_model_remove_needs_confirm",
        "`comfy deploy models rm` was run without `--yes` in a non-interactive context. Removing deletes the file "
        "from the deployment's disk, or, where the deployment uses its workspace's model storage, takes it off the "
        "deployment and leaves it there, so it is refused without consent; `details.deploymentId` and "
        "`details.modelId` name what it would remove and `details.question` carries the question.",
        "pass `--yes` to remove the file",
    ),
    # --- knowledge -----------------------------------------------------------
    ErrorCode(
        "knowledge_unavailable",
        "No knowledge bundle could be loaded (no COMFY_KNOWLEDGE_FILE, no cache, no reachable COMFY_KNOWLEDGE_URL).",
        "set COMFY_KNOWLEDGE_FILE to a knowledge.json or COMFY_KNOWLEDGE_URL to fetch one; run `comfy knowledge status`",
    ),
    ErrorCode(
        "knowledge_unknown_model",
        "`comfy knowledge resolve` found no row for the alias or id. `details.close_matches` lists near names. "
        "When catalog ids or aliases share the query's family word and numeric components, in order, "
        "`details.candidate_ids` lists up to five sorted canonical ids; these are suggestions only.",
        "try one of `details.close_matches`, or ask which of `details.candidate_ids` is intended and retry "
        "`comfy knowledge resolve <exact-id>`",
    ),
    ErrorCode(
        "knowledge_unknown_playbook",
        "`comfy knowledge playbook` found no sliced playbook with that name. `details.playbooks` lists the names "
        "that have slices.",
        "use one of `details.playbooks`",
    ),
    ErrorCode(
        "knowledge_unknown_slice",
        "`comfy knowledge playbook --slice` named a slice the playbook does not have. `details.slices` lists its "
        "slice ids.",
        "use one of `details.slices`",
    ),
    # --- storage daemon credentials (`comfy storage daemon-credential`) -------
    ErrorCode(
        "storage_not_signed_in",
        "No Cloud token was found (COMFY_CLOUD_AUTH_TOKEN, else the `comfy cloud login` sign-in), or Asset "
        "Manager refused the one sent with HTTP 401 `invalid_token`, after one refresh of a stored sign-in. A "
        "workspace API key is never sent. Nothing changed.",
        "if COMFY_CLOUD_AUTH_TOKEN is set, replace or unset it, since it is sent first; otherwise run "
        "`comfy cloud login` against the environment COMFY_ASSET_MANAGER_URL names, then retry",
    ),
    ErrorCode(
        "storage_not_permitted",
        "Asset Manager answered HTTP 403 `not_permitted`: the token's person is not on the environment's list of "
        "Comfy's admins, is not signed in to Comfy's workspace, or the token is not from `comfy cloud login` "
        "(another client's token is refused). On a grant route only the last applies. Nothing changed.",
        "if COMFY_CLOUD_AUTH_TOKEN is set, replace or unset it, since it is sent first; otherwise sign in with "
        "`comfy cloud login` as one of Comfy's admins, in Comfy's workspace",
    ),
    ErrorCode(
        "storage_credential_not_found",
        "Asset Manager answered HTTP 404 `missing`: Comfy holds no storage daemon credential with that id.",
        "check the id with `comfy storage daemon-credential ls`",
    ),
    ErrorCode(
        "storage_endpoint_not_found",
        "The URL answered HTTP 404 naming no credential, storage location or grant, so Asset Manager's admin API is "
        "not served there. "
        "Production's platform API, the default, does not serve it yet.",
        "for dev, set COMFY_ASSET_MANAGER_URL=https://testplatformapi.comfy.org/asset-manager",
    ),
    ErrorCode(
        "storage_invalid_credential_id",
        "`comfy storage daemon-credential revoke` was given an empty id or one holding a dot, which Asset Manager "
        "never issues; a dot usually means a secret was pasted. Nothing was sent, and the id is not echoed.",
        "pass the credential id `comfy storage daemon-credential ls` shows",
    ),
    ErrorCode(
        "storage_unavailable",
        "Asset Manager answered HTTP 503 `unavailable`: it could not check the token yet and nothing changed, or, "
        "for a revoke, the credential is revoked but claims begun before it were still running 10 seconds later; "
        "or, for a location test, the replica already waited on 8 tests and queued nothing, or it stopped while "
        "the test ran; or, for a registration, no principal could be made, so the location stays pending with no "
        "principal until the same registration succeeds.",
        "run the same command again",
    ),
    ErrorCode(
        "storage_bad_request",
        "Asset Manager answered HTTP 400 `invalid_request` to a request this CLI built.",
        "report the message as a comfy-cli bug",
    ),
    ErrorCode(
        "storage_server_error",
        "An Asset Manager admin request failed in transport, answered another HTTP 5xx or status, or answered in "
        "a shape this CLI cannot read. An issue is never sent again, so one that failed this way may have issued "
        "a credential nobody holds.",
        "check network access and COMFY_ASSET_MANAGER_URL; after a failed issue, run "
        "`comfy storage daemon-credential ls`: a credential issued at the failed attempt's time with no last "
        "poll may be the lost one; the list is shared, so confirm no other admin issued it before revoking it, "
        "then issue again",
    ),
    ErrorCode(
        "storage_insecure_url",
        "COMFY_ASSET_MANAGER_URL is neither https nor loopback, so no token was sent to it.",
        "set COMFY_ASSET_MANAGER_URL to an https:// URL, or unset it for production's",
    ),
    ErrorCode(
        "storage_secret_file_exists",
        "`comfy storage daemon-credential issue --secret-file` named a path that already exists, so nothing was "
        "issued; an existing file could hold a running storage daemon's secret.",
        "name a new file",
    ),
    ErrorCode(
        "storage_secret_file_unwritable",
        "The --secret-file could not be created, so nothing was issued; or the credential was issued and its "
        "secret could not be written, in which case `details.credential_id` names it and no copy of the secret "
        "is left.",
        "fix the path; where `details.credential_id` is set, revoke that credential and issue another",
    ),
    ErrorCode(
        "storage_revoke_needs_confirm",
        "`comfy storage daemon-credential revoke` needs confirmation, and nothing could answer the prompt. "
        "Nothing was revoked.",
        "pass --yes to revoke without prompting",
    ),
    # --- storage locations (`comfy storage location`) -----------------------
    ErrorCode(
        "storage_location_not_found",
        "Asset Manager answered HTTP 404 `missing`: Comfy holds no storage location with that id. Nothing was queued.",
        "check the id with `comfy storage location ls`",
    ),
    ErrorCode(
        "storage_location_removed",
        "Asset Manager answered HTTP 404 `storage_location_removed` to a test: the location is removed, which is "
        "final, so it takes no test. Nothing was queued.",
        "test a location `comfy storage location ls` shows in another state",
    ),
    ErrorCode(
        "storage_location_unavailable",
        "Asset Manager answered HTTP 503 `storage_location_unavailable` to a test: no storage daemon's result came "
        "within 30 seconds of queueing it, so the outcome is unknown and the location's state is unchanged. A test "
        "no daemon took within 30 seconds expires; a result reported later is still recorded.",
        "check that Comfy's storage daemons are polling (`comfy storage daemon-credential ls` shows each "
        "credential's last poll), then run the test again",
    ),
    ErrorCode(
        "storage_location_test_failed",
        "A storage location's test ran and its outcome was not `succeeded`. `details.result` holds Asset Manager's "
        "whole answer: the outcome, the failed step (write, read or delete) where one failed, the error the "
        "storage answered, any warnings and the location's state after it.",
        "fix what `details.result.error` names: at `details.result.failed_step` where one is named, most often the "
        "IAM binding the bucket's owner adds for the location's principal; where none is, the test ran no step, as "
        "for a location with no principal; where neither is, check `comfy storage location show`. Then run "
        "`comfy storage location test` again",
    ),
    # --- storage location grants (`comfy storage grant`) --------------------
    ErrorCode(
        "storage_grant_not_found",
        "Asset Manager answered HTTP 404 `missing` on a grant route: no grant has that id, or you administer neither "
        "side of it, which Asset Manager answers the same way. Comfy's admins administer Comfy's side and the "
        "person a grant is to the other; only that person may accept it. Nothing changed.",
        "check the id `comfy storage grant offer` printed, and that you signed in as one of Comfy's admins or as the "
        "person the grant is to, in the workspace its scope names; a person administering neither side of this "
        "grant gets this answer for it",
    ),
    ErrorCode(
        "storage_invalid_scope",
        "Asset Manager answered HTTP 400 `invalid_scope` to an offer: the scope is neither workspace:<id> nor "
        "user:<id>@workspace:<id>. Nothing was offered.",
        "pass --scope workspace:<id> or --scope user:<id>@workspace:<id>",
    ),
    ErrorCode(
        "storage_implicit_grant",
        "Asset Manager answered HTTP 409 `implicit_grant` to an offer: the location is Comfy's own bucket, which a "
        "workspace holding no grant of it already uploads to, and an offer would end that use until the workspace "
        "accepted it. Nothing was offered.",
        "the workspace needs no grant to upload to Comfy's bucket; to offer it to one person there, pass "
        "--scope user:<id>@workspace:<id>",
    ),
    ErrorCode(
        "storage_grant_revoked",
        "Asset Manager answered HTTP 409 `revoked` to an accept: the grant is revoked, and only a new offer restores "
        "it. Nothing changed.",
        "ask one of Comfy's admins to offer the location to the scope again, then accept the grant that offer prints",
    ),
    ErrorCode(
        "storage_grant_revoke_needs_confirm",
        "`comfy storage grant revoke` needs confirmation, and nothing could answer the prompt. The grant was read "
        "but not revoked.",
        "pass --yes to revoke without prompting",
    ),
    # --- registering and removing storage locations -------------------------
    ErrorCode(
        "storage_invalid_location",
        "Asset Manager answered HTTP 400 `invalid_request` to a registration: the id or the bucket is not one it "
        "registers, as its message says. Nothing changed.",
        "fix the id or bucket the message names, then register again",
    ),
    ErrorCode(
        "storage_location_id_taken",
        "Asset Manager answered HTTP 409 `id_taken` to a registration: another location holds the id or held it and "
        "was removed, the location at the id names another bucket, or the id is one of Comfy's own stores. An id "
        "is never given again. Nothing changed.",
        "register under a new id; `comfy storage location show <id>` reads a location that holds the id",
    ),
    ErrorCode(
        "storage_location_in_use",
        "Asset Manager answered HTTP 409 `in_use` to a removal: something still uses the location. Details hold the "
        "counts of its asset rows, deleted ones included, its waiting or leased upload commands, the workspaces "
        "whose default it is and its accepted grants, each stopping at 1000, and whether it is Comfy's bucket's "
        "location. Nothing changed.",
        "no comfy-cli command lowers the assets or defaults count, and Comfy's bucket's location, comfy_bucket "
        "true, is never removed, so revoke nothing for those; where only grants or commands are counted, revoke its "
        "accepted grants with `comfy storage grant revoke`, wait for its upload commands to end, then run the remove "
        "again",
    ),
    ErrorCode(
        "storage_remove_needs_confirm",
        "`comfy storage location remove` needs confirmation, and nothing could answer the prompt. Nothing was sent.",
        "pass --yes to remove without prompting",
    ),
)


_BY_CODE: dict[str, ErrorCode] = {ec.code: ec for ec in REGISTRY}


def is_registered(code: str) -> bool:
    return code in _BY_CODE


def get(code: str) -> ErrorCode | None:
    return _BY_CODE.get(code)


def all_codes() -> list[str]:
    return [ec.code for ec in REGISTRY]


def as_discover_rows() -> list[dict[str, str | None]]:
    """The shape ``comfy discover`` emits under ``data.error_codes``."""
    return [{"code": ec.code, "meaning": ec.meaning, "hint": ec.hint} for ec in REGISTRY]
