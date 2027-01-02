# `comfy run --json`: Machine-Readable Output (NDJSON)

The accepted architecture for machine-readable output is recorded in
[ADR-AUTOMATION-0003](adr/AUTOMATION-0003-one-versioned-machine-output-dialect.md).

> **Dialect change (breaking).** The legacy `{"event": …, "schema_version": 1,
> "error": {"kind": …}}` dialect was removed; `comfy run --json` now emits the
> CLI-wide renderer stream. Every event line carries `schema: "event/1"` and a
> `type` discriminator, and the stream is terminated by a single envelope line
> (`schema: "envelope/1"`, `type: "envelope"`) carrying `ok`/`data`/`error`.
> Consumers discriminate the final line by `type: "envelope"`. Error
> categorisation moved from `error.kind` to the registered `error.code` values
> (`comfy --json discover` lists them all). The full legacy→current mapping is
> at the [bottom of this document](#legacy-dialect-mapping).

This document specifies the output contract of `comfy run --json`. The intent
is to give agents and automation a stable, parseable view of a workflow
execution — independent of the human-readable Rich-formatted output that
`comfy run` emits by default.

`comfy run --json` is exactly `comfy --json-stream run`: the command-local
flag switches the process-wide renderer into NDJSON streaming mode. The same
event names are used by `comfy jobs watch` in stream mode, so the run stream
and the watch stream speak one dialect.

## `jobs watch` attaches as the submitting session

A local ComfyUI server does **not** broadcast execution events: it addresses
`executing` / `executed` / `progress_state` / `execution_cached` /
`execution_success` to the websocket session that submitted the prompt. So
`comfy jobs watch <prompt_id>` resolves that prompt's `client_id` — from the job
state file `comfy run` wrote, else `/queue`, else `/history` — and reconnects
under it; the terminal envelope reports which id it used (`data.client_id`) and
whether it was the real submitter (`data.attached`). Use `--client-id` to force a
specific one — except on a run submitted by `comfy run --client-id`, where the
id belongs to a live client being fed on purpose. Resolution withholds it
deliberately (`attached: false`) and the watch polls status instead; passing
`--client-id` on such a run is refused with `client_id_rejected`
(`reason: "borrowed"`) before any socket opens. That marker is read from the job
state file *and* from the `extra_data` the server echoes back, and an override is
honoured only once one of them has actually vouched for the run. If there is no
local state file and the prompt's own server record cannot be read — the fetch
failed, the body came back the wrong shape, or neither `/queue` nor `/history`
mentions the prompt — then nothing has ruled the marker out, so the run is not
assumed unmarked: the watch polls (`attached: false`) and an explicit
`--client-id` is refused with `reason: "indeterminate"`. A retry clears that once
the server answers again; a `prompt_id` that is a typo or already pruned stays
unreadable, and no id works for it.

The check is on the id as well as on the prompt: naming a borrowed client's id
as `--client-id` while watching some *other*, perfectly ordinary prompt is
refused the same way, because attaching evicts that client either way. Those
ids are read from `/queue`, and if that read does not come back whole the
override is refused as `indeterminate` rather than waved through — an empty
list of borrowed ids counts as "nobody is borrowing" only when the queue was
actually walked. What it cannot see is a run that has already *left* the queue:
an id that run was feeding is honoured again. Watch by `prompt_id` and let
resolution do its job; `--client-id` is a last resort. One more gap: a prompt that is
*already terminal* short-circuits before any of this runs, so a non-empty
`--client-id` is ignored rather than refused there — harmless, because that path
opens no socket at all. Separately, and by design, this protects only runs
*comfy-cli* submitted with `--client-id`: a browser tab that submits its own
prompt stamps no marker, so watching that prompt re-attaches as the tab, exactly
as the last paragraph of this section describes for any re-attach. Both
`data.client_id` and `data.attached` are present on every *local* `jobs watch`
terminal envelope (cloud watch emits neither): a
watch of an already-finished prompt short-circuits without opening a socket, and
reports `client_id: null` / `attached: false`. Reconnecting under an existing id
is ComfyUI's own session-resume path, so a submitter that is *still* holding that
socket (an open browser tab, a blocking `comfy run`) stops receiving events until
it reconnects.

`data.completed_nodes` on the terminal envelope does not depend on the stream: it
is the union of what the watch observed and what `/history` records for the
prompt, so it is populated even for a watch that attached after the job ended.

`data.poll_reason` says why a watch polled instead of opening a socket, and is
`null` when it attached (and on a prompt that was already terminal, which opens
no socket either). `"borrowed"` means the run was submitted for another client
that is receiving its events — drop `--client-id` and keep polling.
`"indeterminate"` means nothing could vouch for the run — retry once the server
answers. `data.attached` alone cannot separate those two, and they want opposite
responses, which is why the reason is published rather than only printed.

**`data.execution_error` on a failed watch.** Any `jobs watch` that ends in
`status: "error"` — not just a borrowed or poll-only one — carries the node's
structured failure under `data.execution_error`, never under
`data.details.error`. Both of the command's exits do this: the live/poll path
and the short-circuit for a prompt that had already failed before the watch
started. `data.details` keeps the rest of the record on the paths that have one.
The key is what the shared error classifier reads to produce
`error.code` / `error.message` / `error.hint` — the same path `comfy run` uses —
so a failure left anywhere else reaches the envelope unclassified, and also
unredacted: `current_inputs` is scrubbed and `traceback` capped to its last two
frames only for the value under this key. Earlier builds of this branch put it
at `data.details.error` (live path) and `data.error` (terminal path); neither is
published any more.

The per-node events `jobs watch` streams carry the **same shape** as the `comfy
run` ones — one event per node, keyed by `node`. ComfyUI's websocket delivers
`execution_cached` as a single message listing every cached node, and `jobs
watch` fans that out into one `execution_cached` event per node, exactly as
`comfy run` does, so a consumer written against the run dialect counts cached
nodes correctly on either stream. `jobs watch` has no workflow graph in hand,
so it omits the optional `title` / `class_type` fields that `comfy run`
attaches to `executing`, `execution_cached` and `executed`; it also does not
carry the `outputs` array on `executed`, reporting each artifact as its own
`output` event instead. *(Changed since 1.16.0, whose `jobs watch` emitted one
`execution_cached` carrying a `nodes` array — a run-dialect consumer counting
cached nodes per event undercounted every cached node beyond the first. The
`nodes` array form is still accepted by the published event schema so a stream
captured from 1.16.0 keeps validating, but nothing emits it.)*

## Overview

When `--json` is passed, `comfy run` switches into a strict
machine-readable mode:

- **stdout** carries exclusively **NDJSON** (newline-delimited JSON): one
  JSON object per line, each terminated by `\n`. No ANSI, no progress bar,
  no headings. Each line is written and flushed to stdout as soon as the
  underlying event is produced; agents may rely on read-as-emitted timing —
  there is no batching (the `progress` event is throttled to ~10 Hz per node).
- The stream is UTF-8. Non-ASCII characters in string fields are emitted
  as-is (`json.dumps(..., ensure_ascii=False)`).
- **stderr** carries human-readable side messages plus anything the CLI
  cannot route through the JSON contract: framework-level Python errors,
  uncaught exceptions, library warnings. Agents should not parse stderr;
  they may discard it or capture it for diagnostics.
- **Exit code** is `0` when the final envelope has `ok: true`, `130` when
  the run was cancelled (`error.code: "cancelled"` — Ctrl-C or a
  server-side interrupt), and `1` for every other failure. Fine-grained
  error categorisation is carried in `error.code`, not in the exit code.

In `--json` mode, `--verbose` has no effect: agents receive the full event
stream regardless.

**Workflow input format.** `--workflow` accepts both the ComfyUI **API
format** (the canonical `{node_id: {class_type, inputs, ...}}` graph
produced by "Save (API Format)") and the **exported UI format** (the
`{nodes: [...], links: [...]}` shape produced by "Save"). UI workflows
are converted to API format client-side via `/object_info` before
queuing; conversion is signalled by a [`converted`](#converted) event
emitted before [`queued`](#queued). API-format input does not produce a
`converted` event.

All duration fields in this contract are floats representing seconds.
Numeric count fields (e.g., `progress.completed` / `total`) are JSON
`number` and may be int or float depending on the underlying node.

## Stream shape

Every line on stdout is a JSON object with two universal fields:

| Field    | Type | Description                                                       |
| -------- | ---- | ----------------------------------------------------------------- |
| `schema` | str  | Contract version: `"event/1"` on events, `"envelope/1"` on the final line |
| `type`   | str  | Discriminator. Agents must dispatch on this field.                |

The stream always ends with exactly one line of `type: "envelope"`:

```json
{"schema": "envelope/1", "type": "envelope", "ok": true, "command": "run", "version": "1.6.1", "where": "local", "data": {...}, "error": null}
```

| Field     | Type         | Description                                                     |
| --------- | ------------ | --------------------------------------------------------------- |
| `ok`      | bool         | `true` on success, `false` on failure                           |
| `command` | str          | The subcommand (`"run"`)                                        |
| `version` | str          | comfy-cli version                                               |
| `where`   | str \| null  | Target this invocation was routed to: `"local"` or `"cloud"`. Set as soon as routing resolves, so client-side failures that never reach that backend still carry it (e.g. `workflow_not_found`). `null` for commands that don't route, for errors raised *before* routing resolves (e.g. `where_invalid`), and for every deployment-targeted invocation (`--where deployment:<id>`), which names its target in the receipt fields instead. |
| `data`    | dict \| null | Result payload on success (see [Success envelope](#success-envelope)) |
| `error`   | dict \| null | Error object on failure (see [Error object](#error-object))     |

### Stream archetypes

| Outcome                   | Stream                                                                       |
| ------------------------- | ---------------------------------------------------------------------------- |
| Success (`--wait`)        | `[converted]? + prompt_preview + queued + [node events]* + envelope(ok)`     |
| `--no-wait` queued (default) | `[converted]? + prompt_preview + queued + envelope(ok, data.status="queued")` |
| `--print-prompt`          | `[converted]? + prompt_preview + envelope(ok, data.status="preview")`        |
| Failure mid-execution     | `[converted]? + prompt_preview + queued + [node events]* + envelope(error)`  |
| Failure at validation, consent, or submission | `[converted]? + prompt_preview + envelope(error)`         |
| Failure before the graph is parsed | `[converted]? + envelope(error)`                                    |

Where `[node events]*` is zero or more interleaved `execution_cached`,
`executing`, `progress`, `executed`, and `output` events. `[X]?` means X
may or may not appear. An error envelope can replace any non-terminal
line, ending the stream early.

The last two rows split on **whether the CLI has a parsed graph in hand
yet**, because `prompt_preview` is emitted as soon as it does — before any
check that could still refuse the run:

- **Before the graph is parsed** — the workflow file is missing, unreadable,
  or not JSON; a UI→API conversion failed (`conversion_error`,
  `conversion_crash`, `cql_no_graph`); the graph is empty
  (`workflow_empty`) or not in API format (`workflow_not_api_format`); no
  local server is running (`server_not_running`). These emit a bare error
  envelope. `converted` can precede it in exactly one case: conversion
  succeeded but its output still failed API-format classification.
- **After it is parsed** — the CQL pre-flight (`workflow_unknown_nodes` and
  friends), the `spend_consent_required` consent gate, cloud authentication
  (`cloud_unauthorized`), and the submit call itself all run *after*
  `prompt_preview`. A run refused by any of them therefore emits
  `prompt_preview` first and *then* the error envelope — the previewed graph
  is what the CLI *would* have submitted, not a promise that it did.

This ordering is identical on both targets. Note that `prompt_preview`
carries the full workflow graph, so `--json-stream` output should be treated
as sensitive if custom nodes embed local paths or credential-like widget
values in it. Events are emitted in `--json-stream` mode only — neither
pretty nor plain `--json` mode ever writes a `prompt_preview` line.

These archetypes hold for **both** `--where local` and `--where cloud`, with
one exception: `comfy run --where cloud` produces no `[node events]*` — use
`comfy jobs watch --where cloud` for in-flight cloud progress (see
[Per-target differences](#per-target-differences)). Everything else — the
`converted` / `prompt_preview` / `queued` prefix, the single terminal
envelope, and the exit-code mapping — is identical on both targets.

## Per-target differences

`comfy run` has three execution targets — `--where local` (the default: an HTTP
submit plus a WebSocket session against a ComfyUI server you run),
`--where cloud` (an HTTPS submit plus polling against Comfy Cloud), and
`--where deployment:<id>` (a submit to a managed deployment's endpoint,
preflighted against that deployment's Release catalogue). A deployment is
not a routing alias: the envelope stays `envelope/1` with `where: null`,
and the result carries the receipt fields `requested_target`,
`selection_mode` (`explicit`), `job_backend` (`gateway`), `deployment_id`,
`release_id`, `prompt_id`, and `catalog` (`{release_id, coverage}`). The
IDs are read from the service's records, never copied from the requested
string. A submit whose response is lost fails once with
`deploy_job_submit_unknown` and `job_created: "unknown"`; it is never
resubmitted. Jobs, transfers, node readers, schema-based edits, validation,
templates, model folders and captured logs accept deployment targets.
Library and saved workflow results also include `workspace_id` and
`account_id`. Save a target with `set-default`, `setup` or `project init`.
`free` and `system-stats` refuse it with `where_unsupported`. Target-independent
commands ignore it. Omit `--host` and `--port` when targeting deployments.
The local/cloud targets emit
the **same event dialect** and the same envelope framing, but the targets are
not the same machine and a few things genuinely cannot match. The complete
list of differences:

| Aspect | `--where local` | `--where cloud` |
| ------ | --------------- | --------------- |
| Per-node events (`executing`, `execution_cached`, `progress`, `executed`, `output`, `execution_error`) | Emitted, streamed live from the server WebSocket | Not emitted by `comfy run`. The cloud API is polled for a terminal record, so a `--wait` run goes straight from `queued` to the final envelope. For in-flight cloud progress, watch the job instead: `comfy --json-stream jobs watch <prompt_id> --where cloud` emits a coarse `state` event per status transition plus an `output` event per artifact |
| `queued.validation_warnings` | May be non-empty: the server can accept a prompt (HTTP 200) while reporting per-node issues | Always `[]` — the cloud rejects any submit carrying `node_errors` outright, as a `prompt_rejected` error envelope |
| `queued.base_url` | Absent | Present — the cloud endpoint the prompt was submitted to |
| Envelope `where` | `"local"` | `"cloud"` |
| Envelope target fields | `data.host` (str), `data.port` (int) | `data.base_url` (str) |
| Envelope `data.cached_node_ids` / `data.executed_node_ids` | Present on `--wait` | Absent — they are derived from the per-node event stream, which the cloud has none of |
| Envelope `data.warnings` | Absent | Present on `--wait` success: an array of non-fatal warning objects (`partial_execution`, and `partial_execution_targets_ignored` under `--output-node-ids`; see below). `[]` when there are none |
| `prompt_rejected` `details` | `status` (400) and `node_errors` | `node_errors` only — the cloud reports rejected nodes on an otherwise-2xx submit, so there is no 4xx status to report. The `node_errors` value has the same [array-of-records shape](#node_errors-shape) on both targets |
| Error codes | The local set below | The workflow/pre-flight codes and the node-failure codes (`execution_error`, `transient_auth`, `prompt_rejected`, `cancelled`, `spend_consent_required`) plus the cloud-only codes below. The local-server- and WebSocket-specific codes cannot occur: `server_not_running`, `object_info_unavailable`, `connection_error`, `ws_timeout`, `ws_disconnected`, `invalid_response`, `client_error`, `server_error`, `partner_node_requires_credential` (the cloud injects the caller's credential itself) |

Everything not in that table is the same on both targets, including
`converted`, `prompt_preview`, the `queued` field set, `data.status`,
`data.prompt_id` / `client_id` / `outputs` / `outputs_by_node` /
`outputs_by_item` / `state_file` / `watcher_spawned` / `elapsed_seconds`, and
the `--print-prompt` and `--no-wait` stream shapes.

### Cloud-only error codes

| `code`               | Triggered when                                                     | `details`                       | Exit |
| -------------------- | ------------------------------------------------------------------ | -------------------------------- | ---- |
| `cloud_unauthorized` | No usable cloud session, or the session was rejected — run `comfy cloud login`. A `403` with `details.reason: "insufficient_scope"` means the login predates a permission Comfy Cloud added; refreshing cannot widen it, so run `comfy cloud login` again to re-authorize. On `comfy cloud status`, any other `403` is a refusal of an accepted credential: `details.reason` carries Cloud's code (for example `sso_required`, `personal_workspace_disabled`), and the hint names the repair for that code | `reason`, `required_scope` (when the server named it) on an insufficient-scope 403; `status`, `reason`, `body` on a `cloud status` refusal; otherwise varies | 1 |
| `cloud_http_error`   | The cloud API returned a non-2xx response on submit or while polling | `status` (int), `body` (str) on submit; `status`, `prompt_id` while polling | 1 |
| `cloud_rate_limited` | The cloud API throttled the request (HTTP 429) on submit or while polling. Throttling is not a verdict on the workflow, but it does not by itself prove the submit had no effect, and the CLI never repeats a submit on its own. On submit, wait, then check `comfy jobs ls --where cloud` for the job before re-running; while polling, the job was already submitted, so follow it with `comfy jobs watch <prompt_id> --where cloud` instead of re-running (the job record is left non-terminal). Cloud only: a local server's 429 is `client_error` | same as `cloud_http_error`, plus `retry_after` (seconds) when the server sent `Retry-After` | 1 |
| `cloud_payment_required` | The cloud refused the request because the account's plan does not allow it (HTTP 402, or a legacy HTTP 429 whose body type is a plan refusal: free generations used up, subscription required, a partner node or model that needs a paid plan). Not throttling and not a workflow problem; nothing was queued, so do not retry or edit the workflow. A full queue stays `cloud_rate_limited` | `status` (402 or 429), `body` (str), `reason` (the server's refusal type, when it sent one), `cause` (its `error.reason`: `budget_exceeded` is a workspace budget cap that credits do not lift), `resets_at` (UTC, when a budget cap resets and the server sent it) | 1 |
| `cloud_poll_payment_required` | The cloud refused a poll of an already-submitted job because the account's plan does not allow it (HTTP 402). Unlike `cloud_payment_required`, the job was queued and this refusal does not establish its outcome: do not re-run (that queues a second job); tell the user the server's message (or, when `cause` is `google_sign_in_required`, to run `comfy cloud login` with Google), and once the plan allows it check `comfy jobs status <prompt_id> --where cloud`, adding `--cloud-project <cloud_project>` when that is set | `status` (402), `prompt_id`, `reason` (the server's refusal type, when it sent one), `cause` (its `error.reason`, when it sent one), `cloud_project` (the project the job was submitted to, when one was selected); the server message is in `message` | 1 |
| `cloud_api_key_not_allowed` | The cloud refused an API-key request because the account is on the free tier (HTTP 403 `FREE_TIER_NOT_ALLOWED`). Not a workflow problem: sign in with `comfy cloud login` instead of the key (unset `COMFY_CLOUD_API_KEY` if it is set, since it outranks a sign-in) to use the free allowance, or move to a paid plan. On submit nothing was queued; while polling the job was already submitted and the refusal does not establish its outcome, so check `comfy jobs status <prompt_id> --where cloud` after signing in | `status` (403), `reason` (`FREE_TIER_NOT_ALLOWED`); `body` (str) on submit only (while polling the server message is in `message`); `prompt_id` while polling | 1 |
| `cloud_project_refused` | Comfy Cloud refused the cloud project the request named (`--cloud-project`, `COMFY_CLOUD_PROJECT_ID` or `comfy cloud project use`): unknown or not visible to you, not allowed for your project role, frozen, malformed, or Projects is off for the workspace (only on routes that require Projects; elsewhere Cloud ignores the selection). A refusal while following a submitted job leaves that job's outcome unknown: restore access to the project, then check the job with `comfy jobs status <prompt_id> --where cloud --cloud-project <id>` instead of submitting again. Fix the id or drop the selection to use the default project | `cloud_project` (the id sent), `reason` (the server's code), `status` | 1 |
| `cloud_project_management_refused` | Comfy Cloud refused a `comfy cloud project` list, create or member request (preview: available to workspaces with Projects enabled). `reason` is the server's code: `projects_not_available`, `permission_denied`, `project_frozen`, `not_found`, `project_name_taken`, `project_limit_reached`, `not_workspace_member` or `invalid_request`. Nothing changed | `status`, `reason`, `operation`; `permission` for `permission_denied`, `user_ids` for `not_workspace_member` and `fields` for `invalid_request` when the server sends them | 1 |
| `cloud_timeout`      | The cloud job produced no progress for `--timeout` seconds          | `prompt_id` (str)               | 1 |
| `cql_no_graph`       | A UI-format workflow needs the cloud `object_info` snapshot to be lowered to API format, and it could not be loaded — run `comfy nodes refresh --where cloud` | — | 1 |

All of these are registered in `comfy_cli/error_codes.py` and listed by
`comfy --json discover`, exactly like the local codes.

### `partial_execution` warning

The cloud prunes workflow branches that fail server-side validation and still
reports the job as completed. On a `--wait` success the CLI diffs the output
nodes it submitted against the ones that returned outputs and, when some are
missing, appends a warning object to `data.warnings` rather than passing the
run off as a clean success:

```json
{"code": "partial_execution", "message": "submitted 2 output node(s) but the cloud returned outputs for only 1; 1 branch(es) were pruned server-side (likely failed validation) and produced nothing", "submitted_output_nodes": 2, "returned_output_nodes": 1}
```

The envelope is still `ok: true` (exit `0`) — the job did run. Agents that
need all-or-nothing semantics should check `data.warnings` is empty.

With `--output-node-ids`, only the targeted output nodes are counted: an
untargeted output node that produced nothing is not a warning, and outputs
from untargeted nodes do not count toward a target that produced nothing. A
target whose entry is only empty lists (`{"images": []}`) produced nothing.
The warning then also carries `missing_output_node_ids`, the targeted ids that
returned no outputs. It is emitted even when the cloud node catalog could not
be loaded; the ids were then only checked to exist, so the message allows
that a missing target may not be an output node:

```json
{"code": "partial_execution", "message": "targeted 1 output node(s) but the cloud returned outputs for only 0; no outputs from node(s) 12 (pruned server-side, likely failed validation)", "submitted_output_nodes": 1, "returned_output_nodes": 0, "missing_output_node_ids": ["12"]}
```

### `partial_execution_targets_ignored` warning

On a `--output-node-ids` cloud `--wait` run, an **output node** outside the
targets and the nodes they depend on that still produced outputs means the
server ran more than was asked for, most likely because it does not support
`partial_execution_targets` and ran the whole graph:

```json
{"code": "partial_execution_targets_ignored", "message": "ran with --output-node-ids but node(s) outside the targets also produced outputs: 9; the server likely ignored partial_execution_targets and ran the whole graph", "untargeted_output_node_ids": ["9"]}
```

Only output-class nodes count. At the end of a run ComfyUI can replay the
cached previews of intermediate-output nodes (Crop Image, Painter, ...), so a
run that did exactly what was asked can show outputs outside the targets
without the targets having been ignored. The submitted graph's output-node ids
are needed to tell the two apart, and they come from the node catalog: when it
was not available, the warning falls back to counting every producing node
outside the targets.

A local run has no `data.warnings`; compare `data.executed_node_ids` with the
targets to check the same thing.

A cloud `--output-node-ids` run without `--wait` cannot check anything at
submit time. Its `queued` envelope carries a `data.note` naming the
`comfy jobs watch <prompt_id> --where cloud` command, and the job's state file
records the targets (`output_node_ids`, `run_graph_node_ids`,
`output_node_ids_checked`) and the submitted graph's output nodes
(`graph_output_node_ids`, null when the catalog was unavailable). Once the job
completes, `comfy jobs watch --where cloud` and `comfy jobs status --where
cloud` run the same check and carry the same entries in `data.warnings`;
`comfy jobs wait` copies them onto the job's row. That key is present only for
a targeted job. If the cloud has not returned the job's outputs yet, the one
entry is `output_node_ids_unchecked`:
run `comfy jobs status <prompt_id> --where cloud` again.

A failed `comfy jobs wait` row also carries the structured node exception that
the status snapshot returned: local rows use `error`, matching local
`jobs status`, and cloud rows use `execution_error`, matching cloud
`jobs status`. Both are diagnostic subsets: they retain the node and exception
fields and at most two trailing traceback frames. A persisted local error
envelope also retains its outer code, message and hint. A cloud
`execution_error` remains a flat node-diagnostic subset even when the upstream
record contains a scalar field named `code`; that field is not a CLI error
envelope discriminator. Both row forms omit `current_inputs`, saved workflow
text and inputs, and arbitrary nested metadata. Building the row does not
mutate the status snapshot it received.

For an untracked local ID, `comfy jobs wait` requires two consecutive checks
at least one second apart. Each `/queue` response must contain valid
`queue_running` and `queue_pending` lists without the ID, and `/history/<id>`
must return an empty object (`{}`). A failed or malformed response resets
the count. When the state file is unreadable, `jobs wait` cannot confirm
`not_found`. It still returns a terminal result from the local server. Without
such a result, the job stays pending until timeout. A confirmed miss
produces a row with status `unknown` and `reason: "not_found"`. An untracked
Cloud ID gets the same result after 60 seconds of continuous 404 responses
to allow for replication after submission. The row `status` vocabulary is
unchanged (envelope/1 stays closed); consumers that ignore `reason` read these
rows as `unknown`. The summary counts them in `not_found` and the command fails
with `prompt_not_found`, but only when no row failed or was cancelled: a failed
row makes the envelope `execution_error`, else a cancelled row makes it
`cancelled`, else `prompt_not_found`, else `wait_timeout`. With local
ComfyUI down, a request whose ids no state file tracks fails at once with
`server_not_running` and `details.untracked_prompt_ids`, as `jobs status` does;
in a mixed request the tracked ids still report from their state files and the
unconfirmed ids stay pending until they have a result or time out.

`jobs status` is the broader place to inspect backend diagnostics, not a
lossless archive of the upstream error record. Cloud status removes
`current_inputs` before publication, and local state-file errors remove it
before persistence. The Cloud watcher persists a classified
`code`/`message`/`hint`/`details` envelope containing normalized diagnostic
fields, selected job metadata and at most two trailing traceback frames. A
later status read cannot recover fields removed at those publication or
persistence boundaries.

The diagnostic objects in `jobs_wait.json` are closed so the schema shipped by
a CLI version can check that version's producer does not leak unbounded fields.
That producer check does not change the dialect's forward-compatibility rule:
consumers ignore unknown optional fields, and strict validators use the schema
shipped by the CLI version whose output they read rather than pinning an older
copy.

## Event reference

| `type`             | When                                                 |
| ------------------ | ---------------------------------------------------- |
| `converted`        | UI-format workflow was client-side converted         |
| `prompt_preview`   | The API-format workflow graph about to be submitted  |
| `queued`           | Server accepted the prompt (HTTP 200 on `/prompt`)   |
| `execution_cached` | Node hit the execution cache and was skipped         |
| `executing`        | Node started execution                               |
| `progress`         | In-flight progress update for the running node       |
| `executed`         | Node finished and reported its outputs               |
| `output`           | One file-like output became available (`url`)        |
| `execution_error`  | Server reported a node exception (error envelope follows) |
| `login_url`        | `comfy cloud login`: OAuth authorize URL, before the browser-callback wait |

Agents must ignore events whose `type` they do not recognise — new event
kinds may be added in a backward-compatible manner. Agents must ignore
unknown fields on known events for the same reason.

A handful of fields carry values from a server-defined open set rather
than a fixed enumeration: `class_type`, `category`, `type` (output folder),
and `exception_type`. Agents must accept and pass through unknown values
without keying behaviour on specific strings.

Every per-node event also carries a `title` field — the human-readable
label to show in a per-node UI: **`_meta.title` if present, else
`class_type`, else the node id**.

### `converted`

Emitted once if the input workflow was in UI format and was converted to
API format client-side.

```json
{"schema": "event/1", "type": "converted", "node_count": 2}
```

### `prompt_preview`

Emitted once the workflow has been successfully loaded, parsed, and (if
UI-format) converted — i.e., in every stream except the **Failure
pre-flight** archetype. Carries the API-format workflow graph the CLI is
about to POST to `/prompt` — the same dict that would land in the
request's `prompt` field. It does **not** include `client_id` or
`extra_data` (so any `--api-key` value never appears here).

Under `--print-prompt` this is the only event: the CLI emits it plus the
final envelope and exits 0 without queuing.

With `--output-node-ids` the event (and the `--print-prompt` envelope's
`data`) also carries `partial_execution_targets`, the ids the submit sends in
the request's top-level field of that name.

```json
{"schema": "event/1", "type": "prompt_preview", "prompt": {"1": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}}}}
```

### `queued`

Emitted after the submit request returns success — `POST /prompt` returning
200 locally, the equivalent cloud submit under `--where cloud` — **and** after
the job's state file has been persisted.

```json
{
  "schema": "event/1",
  "type": "queued",
  "prompt_id": "9b1c…",
  "client_id": "fe2a…",
  "validation_warnings": [],
  "nodes": [
    {"node_id": "1", "class_type": "GeminiNanoBanana2", "title": "Nano Banana 2"},
    {"node_id": "2", "class_type": "SaveImage", "title": "Save Image"}
  ]
}
```

| Field                 | Type          | Description                                            |
| --------------------- | ------------- | ------------------------------------------------------ |
| `prompt_id`           | str           | Server-assigned prompt UUID                            |
| `client_id`           | str           | Client-generated UUID (sent with `/prompt`)            |
| `validation_warnings` | array of dict | Per-node validation issues ComfyUI reported alongside a successful queue (some output chains validated, others didn't). Same record shape as `prompt_rejected`'s `details.node_errors` (see [shape](#node_errors-shape)). Empty (`[]`) in the common case. |
| `nodes`               | array of dict | Manifest of every node in the submitted (post-conversion) workflow: `node_id` (str), `class_type` (str), `title` (str). Lets piped consumers render a per-node UI without the workflow file. |
| `base_url`            | str           | **Cloud only.** The cloud endpoint the prompt was submitted to. Absent on `--where local`. |

`queued` is emitted **after** the submit call returns successfully **and after
the job's state file has been persisted** — on the async (`--no-wait`) paths,
after the background watcher spawn attempt too. On both targets it therefore
means more than "the server has the prompt": the durable record exists, so a
consumer may run `comfy jobs status <prompt_id>` — or expect the job in
`comfy jobs ls` — the moment it reads this line. A run whose submit fails emits
its error envelope with no `queued` line at all.

### `executing`

Emitted when a node starts execution. Two consecutive `executing` events
with different `node` values are normal (intermediate compute nodes whose
outputs aren't published to the client never fire `executed`); agents that
track a "current node" should treat a new `executing` as implicitly
closing the previous one.

```json
{"schema": "event/1", "type": "executing", "node": "2", "title": "Save Image", "class_type": "SaveImage", "prompt_id": "9b1c…"}
```

### `execution_cached`

One event per node whose outputs were retrieved from the execution cache
(from ComfyUI's `execution_cached` websocket message, which lists every
cached node in one frame and is fanned out here). Same fields as
`executing`. A cached output-bearing node (e.g., a cached `SaveImage`)
may emit both `execution_cached` AND `executed`.

```json
{"schema": "event/1", "type": "execution_cached", "node": "1", "title": "Latent", "class_type": "EmptyLatentImage", "prompt_id": "9b1c…"}
```

`comfy jobs watch` emits the same per-node event without `title` /
`class_type` (see [`jobs watch` attaches as the submitting
session](#jobs-watch-attaches-as-the-submitting-session)). It never emits a
list-shaped `nodes` field on this event.

### `progress`

Per-step progress for samplers, video encoders, and any node that calls
`ProgressBar.update_absolute(...)`. Throttled to ~10 events/second per
node. Same field names as the `comfy jobs watch` stream.

```json
{"schema": "event/1", "type": "progress", "node": "1", "completed": 14, "total": 30, "prompt_id": "9b1c…"}
```

Some custom nodes may emit `completed > total` near the end of execution;
agents rendering a progress bar should clamp.

### `executed`

Emitted when the server reports node completion via its `executed`
websocket message. **Not guaranteed for every executed node** —
intermediate compute nodes that don't surface output to the client may
finish without it.

```json
{
  "schema": "event/1",
  "type": "executed",
  "node": "2",
  "title": "Save Image",
  "class_type": "SaveImage",
  "outputs": [
    {
      "category": "images",
      "node_id": "2",
      "class_type": "SaveImage",
      "title": "Save Image",
      "filename": "banana_test_00001_.png",
      "subfolder": "",
      "type": "output",
      "url": "http://127.0.0.1:8188/view?filename=banana_test_00001_.png&subfolder=&type=output"
    }
  ],
  "prompt_id": "9b1c…"
}
```

`outputs` is populated by iterating each key in ComfyUI's
`executed.output` dict and emitting any item that matches the
file-record shape (a dict containing a `filename` key). Items that are
not file-record-shaped (strings, booleans, mixed lists from nodes that
publish non-file data like text predictions or animation flags) are
silently skipped. See [Output object](#output-object).

### `output`

One event per newly seen file-like output, emitted right after the
`executed` event that produced it. `url` is the contractual way to fetch
the bytes (it points at ComfyUI's `/view` endpoint); on a local loopback
run with a resolvable workspace it may instead be an absolute local file
path — treat any non-`http(s)` value as a filesystem path.

```json
{"schema": "event/1", "type": "output", "url": "http://127.0.0.1:8188/view?filename=banana_test_00001_.png&subfolder=&type=output", "prompt_id": "9b1c…"}
```

### `execution_error`

Diagnostic event carrying the raw server payload when a node raises
during execution. The terminal error envelope (`error.code:
"execution_error"`) follows immediately; agents can dispatch on the
envelope alone.

```json
{"schema": "event/1", "type": "execution_error", "prompt_id": "9b1c…", "details": {"node_id": "1", "exception_message": "API key invalid", "...": "..."}}
```

### `login_url`

Emitted by `comfy cloud login` under `--json`/`--json-stream` — this event is
part of the sign-in stream, not the `run` stream. It carries the OAuth
authorize URL as soon as it is built, and is flushed **before** the command
blocks (up to `timeout_s` seconds) waiting for the loopback browser callback,
so a parent process driving login headlessly can open (or forward) `url` in
time. If the callback never arrives, the terminal envelope is an
`oauth_timeout` error; on success it is the login envelope (`data.action:
"login"`, `data.session` with tokens redacted).

```json
{"schema": "event/1", "type": "login_url", "url": "https://api.comfy.org/oauth/authorize?...", "timeout_s": 300}
```

### `upload_plan`, `upload_progress`, `upload_complete`, `upload_storing`

Emitted by `comfy build push` while it uploads model files and packaged custom
nodes, by `comfy model upload` and `comfy assets library upload` while they
upload one model file, and by `comfy deploy models add` while it sends one.
They are part of the upload, not the `run` stream, and validate against
`build_push_event.json`.

Where they go depends on the mode. Under `--json-stream` they are on stdout,
ahead of the envelope, like every other event. Under plain `--json` (which is
what a caller with a piped stdout resolves to, so every agent) they are on
**stderr**, because stdout in that mode is exactly one envelope. Read stderr line
by line and keep the lines that parse as JSON with `schema: "event/1"`.

A push opens with one `upload_plan`, sent before the first byte and sent even
when there is nothing to upload. Each file that transfers gets an
`upload_progress` as it starts and about every two seconds after, then one
`upload_complete`. A file the builder already held gets only an
`upload_complete` with `deduplicated: true`. A file whose upload fails gets no
`upload_complete`; the error envelope is the next line.

```json
{"schema": "event/1", "type": "upload_plan", "files": 3, "bytes_total": 56908316672, "already_held": 2}
{"schema": "event/1", "type": "upload_progress", "file": "model.safetensors", "kind": "model", "index": 1, "of": 3, "bytes_done": 1288490188, "bytes_total": 23761671782, "bytes_per_second": 47500000, "eta_seconds": 473, "overall_bytes_done": 1288490188, "overall_bytes_total": 56908316672, "overall_eta_seconds": 1171}
{"schema": "event/1", "type": "upload_complete", "file": "model.safetensors", "kind": "model", "index": 1, "of": 3, "bytes_total": 23761671782, "seconds": 498.2, "bytes_per_second": 47695045, "deduplicated": false, "overall_bytes_done": 23761671782, "overall_bytes_total": 56908316672}
```

After transferring the bytes, `comfy model upload` and `comfy assets library
upload` emit `upload_storing` as soon as Cloud returns a storage task id. It
arrives before task polling and follows the same stdout/stderr rules above.
If the wait is interrupted, look up that id at Cloud's
`GET /api/tasks/<task_id>` endpoint.
The final success envelope still requires a completed task and a matching
stored hash. A closed progress pipe mutes progress reporting; task polling and
the stored-hash check still run.

```json
{"schema": "event/1", "type": "upload_storing", "task_id": "task-1"}
```

`bytes_per_second` on a progress event is measured over the last ten seconds
and is sampled on a timer, not on bytes moving, so a stalled connection keeps
reporting and its rate falls to `0` with `eta_seconds: null`. That is how to
tell a slow upload from a dead one. `bytes_done` counts bytes handed to the
connection, which runs slightly ahead of bytes the server has acknowledged.

At a terminal the same numbers render as one redrawn progress line; with output
piped under `--no-json` they are plain lines every five seconds, with no
carriage returns.
### `deploy_progress`

Emitted by `comfy deploy up --watch`, `comfy deploy promote --watch`,
`comfy deploy rollback --watch` and `comfy deploy status --watch` while the deployment's status is `provisioning`
or `starting`. It is part of those
commands, not the `run` stream, and validates against
`deploy_progress_event.json`.

Where it goes depends on the mode, the same way upload progress does. Under
`--json-stream` it is on stdout, ahead of the envelope. Under plain `--json`
(what a caller with a piped stdout resolves to, so every agent) it is on
**stderr**, because stdout in that mode is exactly one envelope.

```json
{"schema": "event/1", "type": "deploy_progress", "deployment_id": "dep-7edc1262", "status": "provisioning", "stale": false, "progress": {"step": "staging_models", "modelsDone": 0, "modelsTotal": 2, "bytesDone": 3536540667, "bytesTotal": 7272719498, "currentModel": "models/checkpoints/sd_xl_base_1.0.safetensors", "bytesPerSecond": 44205525, "etaSeconds": 85, "attempt": 1, "startedAt": "2026-09-20T01:59:55Z", "updatedAt": "2026-09-20T02:01:15Z"}}
{"schema": "event/1", "type": "deploy_progress", "deployment_id": "dep-7edc1262", "status": "starting", "stale": false, "progress": {"step": "waiting_for_worker", "attempt": 1, "startedAt": "2026-09-20T02:02:46Z", "updatedAt": "2026-09-20T02:02:46Z"}}
```

The event's own fields are snake_case like every other event. `progress` is the
deploy service's object, passed through unchanged, so its fields are the API's
camelCase, the same as `computeConfig` and `endpointUrl` in the envelopes. The
service computes `bytesPerSecond` and `etaSeconds`; the CLI computes nothing, so
the portal and the CLI show the same numbers.

One event per new sample: the CLI polls every two seconds and the service writes
about every three, and a sample is keyed on its `updatedAt` (on its whole content
where a sample carries no `updatedAt`). If a sample then goes
a minute without being rewritten, one more event carries it with `stale: true`.
The service's writes are best-effort, so a stale sample is not evidence that the
deploy stopped; `status` remains the verdict. A service that sends no `progress`
object produces no events, and the command behaves as it did before.

`comfy deploy status --json` (with or without `--watch`) and `comfy deploy up
--json` carry the same object as `data.progress` while the deployment is coming
up, and omit the key otherwise.

At a terminal the numbers render as one redrawn progress line; with output piped
under `--no-json` they are plain lines, one per new sample, with no carriage
returns. Ctrl-C during `--watch` exits 130 after printing that the deployment
keeps coming up and the command that re-attaches, and in the JSON modes still
writes the envelope for the last state it read.

A watch rides out a deploy API that stops answering, as it does for a few
seconds while a new version rolls out: a 5xx or a failed connection on its read
is retried, backing off (2, 4, 8, then 15 seconds), for about a minute from the
first failure, and the watch says once that it is retrying. A 4xx still ends the
watch at once. If the API is still not answering when the window closes, the
watch ends with the error code `deploy_watch_lost` and exit code **75**, never 1:
only the watch ended, and the deployment may still be coming up. Its `hint`
carries the command that re-attaches and `details.deployment_id` the deployment.

A 401 on a watch's read triggers serialized session recovery: the client adopts
a peer's newer token or refreshes the rejected one, then retries at most once.
If recovery fails while a refreshable sign-in for the same environment remains
stored, the watch ends with `watch_auth_lost`, again with exit code **75** and
the same `details`. Its `hint` reattaches the watch without a re-login prompt.
The remote work may continue. A 401 with no refreshable sign-in remaining, or
on a workspace API key, stays `deploy_not_signed_in`.

## Success envelope

On `--wait` success, `data` carries:

| Field               | Type            | Description                                            |
| ------------------- | --------------- | ------------------------------------------------------ |
| `workflow`          | str             | Absolute path of the submitted workflow file           |
| `status`            | str             | `"completed"` (`"queued"` without `--wait`; `"preview"` under `--print-prompt`) |
| `prompt_id`         | str             | Server-assigned prompt UUID                            |
| `client_id`         | str             | Client-generated UUID                                  |
| `outputs`           | array of str    | URL (or local path) per file-like output, deduplicated |
| `outputs_by_node`   | dict            | The same outputs grouped by the node id that produced them |
| `outputs_by_item`   | dict            | The same outputs grouped by `compose` foreach item; `{}` when the workflow carried no item map |
| `cached_node_ids`   | array of str    | **Local only.** Node IDs the server reported as cached  |
| `executed_node_ids` | array of str    | **Local only.** Node IDs the executor *ran* — the union of every node that appeared in an `executing` or `executed` event, including intermediate compute nodes |
| `warnings`          | array of dict   | **Cloud only.** Non-fatal warnings about the completed run — see [`partial_execution`](#partial_execution-warning) and [`partial_execution_targets_ignored`](#partial_execution_targets_ignored-warning). `[]` when there are none |
| `elapsed_seconds`   | float \| null   | Wall-clock duration (null when not waiting)            |
| `host` / `port`     | str / int       | **Local only.** Target server                          |
| `base_url`          | str             | **Cloud only.** Target cloud endpoint                  |
| `state_file`        | str \| null     | Path of the job state file (poll with `comfy jobs status`); null when no record could be written — see [below](#known-limit-a-state-file-failure-is-never-a-run-failure) |

`cached_node_ids` and `executed_node_ids` may overlap: a cached
output-bearing node emits both `execution_cached` and `executed`. Agents
wanting "ran fresh, not from cache" should compute
`set(executed_node_ids) - set(cached_node_ids)`. Both are derived from the
per-node event stream and so are local-only — see
[Per-target differences](#per-target-differences).

Without `--wait` (the default), the stream ends at the `queued` envelope
(`data.status: "queued"`, `data.watcher_spawned: bool`) and a detached
watcher keeps the state file updated; follow up with
`comfy jobs watch <prompt_id>` or `comfy jobs status <prompt_id>`. This is
the same on both targets, `watcher_spawned` included (add `--where cloud` to
the follow-up commands for a cloud job). The async envelope carries no
`outputs_by_node` / `outputs_by_item` / `warnings` — nothing has run yet.

### Known limit: a state-file failure is never a run failure

Writing the job's state file is best-effort on an **async submit** (the default,
no `--wait`, local or cloud) and on **local `--wait`**. If the state directory
can't be written — a config root that resolved somewhere unreachable, a
read-only or sandboxed home, a full disk — the run still reports `ok: true`,
because by then the server has already accepted the prompt. What the envelope
says depends on the path, and `data.state_file` is `null` on both:

- **async submit** — `data.status: "queued"`, exactly as it would be with the
  record written.
- **local `--wait`** — the run goes on to completion in the foreground and
  finishes `data.status: "completed"` with its outputs, so a failed state write
  costs you only the on-disk record, not the result.

**`state_file: null` is not a failed run**, and in particular it is not a
transport error: there is nothing to retry, and re-submitting queues a second
job for a prompt that is already running. Follow an async job by `prompt_id`
(`comfy jobs status <prompt_id>`) and treat a missing record as "unknown", not
"did not run".

With no record there is also nothing for a background watcher to update, so the
spawn is skipped and `data.watcher_spawned` is `false` — poll
`comfy jobs status` yourself, as that field already instructs.

Run with `LOG_LEVEL=DEBUG` to see the swallowed cause.

**Cloud `--wait` is not yet covered.** That path still writes its state record
directly, including inside its own error handlers, so an unwritable state
directory there can surface as a traceback after the job was accepted rather
than as a clean envelope. Treat the guarantee above as scoped to the paths
named in the first paragraph.

### Known limit: `--wait` has no background watcher

`--wait` writes the job's state file at submit and finalizes it in the
foreground — it does **not** spawn the detached watcher the async path does
(`data.watcher_spawned` is an async-path field only). Every ordinary outcome is
still recorded: a node failure, a cancel, and a lost connection to a dying
server all run through the foreground handlers, which write `error.code`
(the classified execution verdict or `execution_error`; `cancelled`;
`server_died`) before exiting.

A `--wait` process that is **killed from outside** — a caller-imposed timeout
(`SIGKILL`/`SIGTERM` on the process group), a terminal going away, the OS
reaping the CLI alongside the server — runs no handler, so the state file is
left at its submit-time `running`. To cover that, `--wait` (local and cloud)
stamps its own `watcher_pid` (+ start time) on the submit-time record: the next
`jobs ls` finds a non-terminal record whose recorded pid is dead, and its
stale-watcher reap finalizes the job as `error` with `error_code:
"watcher_crashed"` — the same treatment a crashed background watcher gets — and
`jobs ls --orphaned` lists it. The stamp is dropped again on the exits where
the job may genuinely still be alive on the server, so the reap can't claim a
crash the CLI hasn't established: when local `--wait` gives up on its *own*
`--timeout` (`ws_timeout`), and when cloud `--wait` dies on a network error
that escapes its handlers (a DNS failure or connection reset while polling, as
opposed to the handled `cloud_timeout` / `cloud_unauthorized` /
`cloud_http_error` exits, which record a terminal verdict of their own), or
when cloud `--wait` gives up on a throttled status poll (`cloud_rate_limited`,
recorded as the record's `error` until the next successful status poll). In
both cases the record is left non-terminal with no pid, the reap never touches
it, and `comfy jobs status <prompt_id>` can still consult the server for the
real outcome.

The reap itself never overwrites a verdict that landed first: it re-reads each
record under that record's lock before rewriting it, so a `--wait` run
finishing normally in the same instant keeps its `completed` status and its
outputs.

What the reap cannot tell you is *why* the process died, or what happened to the
job afterwards — `watcher_crashed` records the watcher's death, not the job's
outcome. **For runs that may outlive the caller's patience, submit without
`--wait`** — the async path spawns a watcher that survives the parent (its own
session/process group), and it is the watcher that writes `server_died` when the
server disappears mid-job. `comfy jobs ls` then reports both the status and the
`error_code`.

A watcher is deliberately *not* spawned on `--wait`: it would put a second,
independent writer on the state file the foreground already finalizes, add a
second server connection per foreground run, and leave a background process
behind after a synchronous command returns — a real regression on the common
path in exchange for a case the async path already covers.

## `comfy validate --json` envelope

`comfy validate --workflow <file> --json` checks a workflow without submitting
it and emits a single envelope (no event stream). On a valid workflow `ok` is
`true` and `data` carries:

| Field                  | Type          | Description                                                                                     |
| ---------------------- | ------------- | ----------------------------------------------------------------------------------------------- |
| `workflow`             | str           | Absolute path of the validated workflow file                                                    |
| `valid`                | bool          | Whether the graph passed validation (also the envelope `ok`)                                     |
| `error_count`          | number        | Number of entries in `errors`                                                                    |
| `warning_count`        | number        | Number of entries in `warnings`                                                                  |
| `errors`               | array of dict | Per-node validation errors (empty when `valid`)                                                  |
| `warnings`             | array of dict | Non-fatal validation warnings                                                                    |
| `partner_nodes`        | array of str  | Sorted class_types in the workflow that are partner-API (paid) nodes. **Always present**; `[]` when none |
| `spends_credits`       | bool          | `true` iff `partner_nodes` is non-empty — a convenience flag for "will this workflow spend Comfy credits?" |
| `converted_from_ui`    | bool          | Present and `true` only when the input was a UI export that was lowered to API format before validating |
| `converted_node_count` | number        | Present only alongside `converted_from_ui`: node count of the converted graph                    |
| `library_models`       | array of dict | Present only on `--where cloud` (no `--input`) when the workspace's Comfy Cloud model library holds a model value Cloud's dropdown lacks: one `{node_id, class_type, field, value}` per input, accepted rather than reported as `unknown_enum_value`. Cloud's dropdowns never list a workspace's uploads, yet Cloud runs them |

`partner_nodes` / `spends_credits` are **informational only** — they never
change validate's exit code (validate stays advisory; the credit-spend gate
lives in `comfy run`). Detection is the same authoritative `api_node: true`
flag (with a `partner/...` category fallback) that `comfy run` uses, run over
the loaded `object_info`; in offline `--input` mode where the `object_info`
lacks `api_node` flags the list is simply empty (fail-open). When
`spends_credits` is `true`, pretty (non-`--json`) mode also prints a yellow
`⚠ uses partner-API (paid) nodes …` line after the verdict.

On a canvas whose ids `get_template` remapped (`insert:<op>:root:node:94`), an
issue on such a node also carries `template_node_id` (`"94"`), the id the
template showed; `workflow slots --node`, `set-widget` and the other edit
commands accept it. It is absent when a literal node `94` exists or two
inserts carry that id.

A literal of the wrong JSON type is an error (`shape_mismatch`) unless the
server converts it the way ComfyUI does (a lossless subset of its conversions) —
an integer string on an INT input, a numeric string on a FLOAT input, a number
on a STRING input. That one is a `coercible_type` warning: `value` is the stored
literal, `coerced_value` the typed value the server runs with, and `hint` the
`set-widget` command for non-link inputs when no catalog error or fatal finding
refuses the converted value. Range checks judge `coerced_value`.

Invalid workflows emit `ok: false` with the same `data` fields (`valid: false`,
a populated `errors` array, `partner_nodes`/`spends_credits` still present) and
exit code `1`. Structural failures (missing file, non-object JSON, an
unconvertible UI export) emit an [error object](#error-object) instead.

## `comfy workflow check --json` envelope

`comfy --json workflow check <file> --where cloud` answers one question: can Comfy
Cloud run this workflow with no custom build? It needs a sign-in, reads Cloud's
node list and, for a model Cloud's dropdowns do not list, your uploaded models.
The file is a ComfyUI save (with `nodes[]`, subgraphs included) or an API
export. Muted and bypassed nodes load nothing and are listed in `skipped`. A save is read the way ComfyUI submits it,
through the same converter as `comfy workflow decompose`: each subgraph instance's own value for a promoted widget is
the one checked. Whether an input holds a model file comes from its input spec in Cloud's node list: a dropdown does, a
text input does not, so a prompt that ends in `.safetensors` is not a model.

| Field            | Type          | Description                                                                                         |
| ---------------- | ------------- | --------------------------------------------------------------------------------------------------- |
| `workflow`       | str           | Absolute path of the checked file. The check never changes it                                       |
| `format`         | str           | `ui` (a ComfyUI save) or `api` (an API export)                                                      |
| `verdict`        | str           | `covered`, `covered_with_remaps`, `covered_needs_check` or `needs_build` (below)                     |
| `stale`          | bool          | `true` when Cloud's node list could not be refreshed and a cached copy answered (see `warnings`)     |
| `blocking`       | array of dict | What stops the workflow running on Cloud; empty unless `needs_build`                                 |
| `models`         | array of dict | Every model file the active nodes load, one row each                                                 |
| `nodes`          | array of dict | `{class_type, node_ids, on_cloud}` for each node type used                                           |
| `skipped`        | array of dict | `{node_id, class_type, why}` for each muted or bypassed node; `why` is `muted` or `bypassed`         |
| `out`            | str or null   | Where `--apply-remaps --out` wrote the remapped copy                                                 |
| `remaps_applied` | number        | Values changed in that copy; `0` without `--out`                                                     |
| `warnings`       | array of dict | `{code, message, details?}`: `object_info_stale` (`details` has `source` and `reason`), `models_dir_not_found`, `local_model_unreadable`, `cloud_model_lookup_failed`, `remap_not_applied` (`details` has `node_id`, `class_type`, `widget`, `value` and `cloud_value`) |

`verdict`, checked in this order:

- `needs_build`: a node type or model is not on Cloud, or a model is proven a different file. `blocking[]` lists each.
- `covered_with_remaps`: everything is on Cloud, but a model sits in another folder there, so the saved value must
  change. Each such row has `status: "remap"` and the value Cloud runs in `cloud_value`; `--apply-remaps --out
  <file>` writes a copy with those values changed. Each is changed only where that input's value is saved (the
  node's own widget, or the subgraph instance slot that holds a promoted value), so the same file name in another
  loader or in a text input stays as it is. A remap the copy does not carry (the place its value is saved is
  unknown, or an input that needs another value reads the same place) adds a `remap_not_applied` warning.
- `covered_needs_check`: nothing is missing, but a model is not proven the same file as Cloud's copy (`identity` is
  not `same`).
- `covered`: every node type and model is on Cloud, and each model is proven the same file.

A model is proven the same file only when a local copy under `--models-dir` has the blake3 hash Cloud reports for
its copy. The same name is not the same bytes. Without `--models-dir`, a model Cloud has is `unverified`. A local
copy that cannot be read stays `unverified` and adds a `local_model_unreadable` warning.

Your uploads are matched the way Cloud matches them when it runs the workflow: the upload named exactly the saved
value, else the one upload whose name ends in `/<saved value>` (such as `Wan22_FunReward/model.safetensors` for a
saved `model.safetensors`). Both run the saved value unchanged, so both are `present`. Several uploads ending that
way are `missing` with `candidates` (blocking, `ambiguous`). Every page of your model list is read.

Only your own uploads carry a content hash. Cloud's library models (`source: "cloud"`) report their folder and file
name where the hash would be, so for them a local copy is compared by size alone: a different size is
`different` (blocking, `different_file`), the same size stays `unverified`, and the local file is not hashed. A
workflow that uses a library model is therefore at best `covered_needs_check`; running one real job on Cloud is the
proof.

Each `models[]` row:

| Field         | Type          | Description                                                                                       |
| ------------- | ------------- | ------------------------------------------------------------------------------------------------- |
| `node_id`     | str           | Node id; inside a subgraph, `<instance id>:<inner id>`, one row per instance                      |
| `class_type`  | str           | The node type                                                                                     |
| `widget`      | str or null   | The input name; null only for a node type Cloud does not have                                     |
| `value`       | str           | The value saved in the workflow                                                                   |
| `status`      | str           | `present`, `remap`, `missing`, or `not_checked` when the node type itself is not on Cloud           |
| `source`      | str or null   | `cloud` for Cloud's own models, `yours` for your uploads                                          |
| `cloud_value` | str or null   | The value Cloud runs; differs from `value` on a remap                                             |
| `identity`    | str or null   | `same`, `different` or `unverified` for a model Cloud has; null otherwise                         |
| `candidates`  | array of str  | Present when several Cloud files or uploads fit the name, so none is picked                       |
| `filename`    | str           | The file name, without folders                                                                    |
| `folder`      | str or null   | The ComfyUI models folder it belongs in (`checkpoints`, `loras`, ...), from the workflow's own download notes or the stock loader; null when unknown |
| `url`         | str or null   | The download link from the workflow's own download notes, if it has one                           |
| `local_paths` | array of str  | Files of this name under `--models-dir`; empty without it                                         |

Each `blocking[]` item has a `kind`:

- `node`: `{kind, class_type, node_ids, reason: "not_on_cloud"}`.
- `model`: `{kind, value, node_id, class_type, reason, filename, folder, url, local_paths}`, where `reason` is
  `not_on_cloud`, `ambiguous` (several Cloud files share the name; see `candidates` in `models[]`) or
  `different_file`. `folder` and `local_paths` say where the file goes and where a copy is on this machine.

Every verdict exits `0`: the check is a report. `changed` is `true` only when `--out` wrote a file.
Refusals emit an [error object](#error-object): `missing_argument` (`--apply-remaps` without `--out`, or the
reverse), `workflow_out_is_input`, `workflow_not_found`, `workflow_read_error`, `workflow_invalid_json`,
`workflow_format_unknown`, `workflow_conversion_failed` (the save could not be converted the way ComfyUI submits
it), `cloud_only_command`, `auth_not_signed_in`, `cql_no_graph` (Cloud's node list could not be read),
`cloud_unauthorized` / `cloud_http_error` (the model list could not be read) and `workflow_write_error`.

## Error object

Every failure envelope carries:

| Field     | Type         | Description                                                                |
| --------- | ------------ | -------------------------------------------------------------------------- |
| `code`    | str          | Registered discriminator — see [Error codes](#error-codes); the full registry is in `comfy --json discover` under `data.error_codes` |
| `message` | str          | Human-readable summary. For display only — dispatch on `code`              |
| `hint`    | str \| null  | Suggested next action                                                      |
| `details` | dict \| null | Per-code structured extras (documented below)                              |

## Error codes

Codes raised by `comfy run` against a local server, with their `details`
payloads. All of them are registered in `comfy_cli/error_codes.py` (the
registry test enforces this) and surfaced by `comfy discover`. For
`--where cloud`, see [Cloud-only error codes](#cloud-only-error-codes) — it
lists what the cloud adds and which of the codes below cannot occur there.

| `code`                    | Triggered when                                                                  | `details`                                          | Exit |
| ------------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------- | ---- |
| `workflow_not_found`      | `--workflow` path does not exist                                                | —                                                  | 1 |
| `workflow_invalid_json`   | Workflow file is not valid JSON                                                 | —                                                  | 1 |
| `workflow_read_error`     | Workflow file exists but isn't readable as text (`OSError`, `UnicodeDecodeError`) | —                                                | 1 |
| `workflow_not_api_format` | File parses but is neither UI nor API format                                    | —                                                  | 1 |
| `invalid_output_node_ids` | `--output-node-ids` named no ids, an id not in the submitted API-format workflow, or a node that is not an output node (checked only when the node catalog is available, so not under `--print-prompt` or when it failed to load); nothing was submitted | `unknown_node_ids` (array of str), `non_output_node_ids` (array of str) | 1 |
| `workflow_empty`          | Workflow has no executable nodes (UI conversion produced `{}`, or API workflow is `{}`) | —                                          | 1 |
| `conversion_error`        | UI→API converter raised `WorkflowConversionError`                               | —                                                  | 1 |
| `conversion_crash`        | UI→API converter raised an unexpected exception                                 | `exception_type` (str)                             | 1 |
| `server_not_running`      | Pre-flight probe found no ComfyUI on host:port                                  | `host` (str), `port` (int)                         | 1 |
| `object_info_unavailable` | `/object_info` returned an HTTP error, or HTTP 200 with an unparseable body     | `status` (int), `body` (str)                       | 1 |
| `connection_error`        | Server unreachable mid-flow: `URLError`, `TimeoutError`, or other `OSError` (including on `/object_info`) | —                       | 1 |
| `workflow_unknown_nodes`  | Pre-submit validation found unknown class_types / shape mismatches              | `errors` (array), `warnings` (array)               | 1 |
| `partner_node_requires_credential` | Workflow uses a partner-API node and no `api_key_comfy_org` credential is available | `partner_nodes` (array of str, capped at 20 entries × 64 chars each), `partner_node_count` (int, the exact total — read this, not `len(partner_nodes)`), `host`, `port` | 1 |
| `spend_consent_required`  | Workflow embeds partner-API (paid) nodes and `--allow-spend` was not passed (machine mode) or interactive consent was declined; re-run with `--allow-spend`. Free (non-partner) workflows are unaffected. | `partner_nodes` (array of str, capped at 20 entries × 64 chars each), `partner_node_count` (int, the exact total — read this, not `len(partner_nodes)`); local path also carries `host`, `port`, the cloud path carries `where: "cloud"` | 1 |
| `client_id_rejected`      | `--client-id` was combined with something it cannot serve. On `comfy run`: the flag was blank (`empty`), the effective target is cloud (`cloud` — the flag addresses a local ComfyUI socket, and cloud fans execution events out per user/workspace anyway), or `--wait` was passed (`wait` — the run's events go to the named client, so this invocation would watch a silent socket). Also raised by `comfy jobs watch` when the prompt is marked as having borrowed a live client's id (`borrowed`): that run is poll-only and no `--client-id` override is honoured. `comfy jobs watch` raises it with `indeterminate` when no job state file was readable and the prompt's own server record could not be read either (the `/queue` + `/history` fetch failed, returned the wrong shape, or simply never mentioned the prompt): nothing has ruled the marker out, so the override is refused rather than risking the eviction — retry once the server answers. `comfy jobs watch` also raises `empty` for a blank `--client-id`, as `comfy run` does. Refused before anything is submitted and before any socket is opened | `reason` (str, `"empty"`, `"cloud"`, `"wait"`, `"borrowed"` or `"indeterminate"`) | 1 |
| `prompt_rejected`         | Server returned HTTP 400 with `node_errors`                                     | `status` (400), `node_errors` (array — [shape](#node_errors-shape)) | 1 |
| `client_error`            | Server returned another HTTP 4xx response (including 429; `cloud_rate_limited` is Cloud only) | `status` (int, 4xx), `body` (str)                  | 1 |
| `server_error`            | Server returned an HTTP 5xx response                                            | `status` (int, 5xx), `body` (str)                  | 1 |
| `invalid_response`        | Server returned HTTP 2xx but body was unparseable or lacked `prompt_id`         | `status` (int, 2xx)                                | 1 |
| `ws_timeout`              | WebSocket `recv` idle past `--timeout`                                          | `timeout` (int, seconds)                           | 1 |
| `ws_disconnected`         | WebSocket connection dropped mid-execution                                      | —                                                  | 1 |
| `cancelled`               | Run was interrupted — client `SIGINT` (Ctrl-C) or the server's `execution_interrupted` (e.g. `/interrupt`) | —                       | 130 |
| `execution_error`         | A node raised during execution (server emitted `execution_error`)               | `node_id` (str), `class_type` (str), `title` (str), `exception_type` (str), `traceback` (str) | 1 |
| `transient_auth`          | The `execution_error` cause was an API node's server-side session token expiring mid-execution — transient, so resubmitting the same workflow succeeds. Local credentials are fine; `comfy cloud login` does not help | Same fields as `execution_error` | 1 |

### CLI-wide codes

Two codes can end any command's `--json` stream, not only `comfy run`:

| `code`           | Triggered when                                                                 | `details`                                                                                  | Exit |
| ---------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ | ---- |
| `usage_error`    | argv did not parse (unknown option or command, missing value); nothing ran     | `command` (str), `exit_code` (int); `option` and `did_you_mean` for a near-miss option     | 2 |
| `internal_error` | The command crashed on an exception it did not handle (a comfy-cli bug)        | `exception` (str, the exception type), `command` (str), `traceback` (array of up to 3 `file:line:func` strings, innermost last) | 1 |

`internal_error`'s `message` is `"<Type>: <text>"`, capped at 500 characters.
URL query strings, bearer tokens, `key=value` token pairs and `user:pass@`
userinfo are replaced with `***`. The full traceback still goes to stderr.
Whether anything was written depends on where the command crashed, so re-read
state before retrying.

### Warning codes

A warning is an object in `data.warnings[]` of a successful envelope
(`ok: true`, exit `0`), with its own `code` and `message`. Registered error
codes are failure categories, so a code a command only emits as a warning is
not registered and is not listed in `comfy --json discover` under
`data.error_codes`. `comfy which` and `comfy env` emit two such codes, and
`comfy build init` and `update` one more:

| `code`                      | Emitted when                                                                                                   |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `workspace_not_found`       | The selected workspace does not exist on disk (`exists: false`); the message names the missing directory      |
| `desktop_config_unreadable` | A Comfy Desktop record, settings file or path could not be read or checked; Desktop discovery may be incomplete |
| `build_snapshot_empty`      | A `--from-snapshot` import carries no custom nodes or models; the message says whether the snapshot lists none (likely older than the install) or counts the listed packs left out by cause: disabled, or the importer's own advisory line for each cause, which is not warned again on its own; none is guessed where the report gives none |

`build_comfy_version_missing` (the spec sets no `baseComfyVersion`) appears in
`data.warnings[]` of `comfy build init`, `update` and `validate`. It is also
the error code `comfy build release create` refuses that spec with, so it is
registered.

Some warning codes registered before this rule, such as `partial_execution`,
are still listed under `data.error_codes`, because registered codes are never
removed. Read a code inside `data.warnings[]` as a warning either way.

### Workflow-edit refusal fields

`workflow set-widget` / `set-slot` / `ls-nodes` add these fields for agents:

| Where | Field | Meaning |
| ----- | ----- | ------- |
| `unknown_enum_value` finding (the `set-widget` error's `details`, `validate` findings) | `best_match` (str, optional) | The ONE option sharing the rejected value's leading token (`'16:9 (Landscape)'` → `'16:9 (Widescreen)'`). It is also first in `did_you_mean`. It is never auto-applied, and is absent for filenames and ambiguous tokens |
| `unknown_enum_value` / `no_options_available` (the `set-widget` / `apply` error's `details` on `--where cloud`) | `library` (str, optional) | What the workspace's Comfy Cloud model library said about a refused model file value: no upload by that name, the upload's name when it sits under another folder, several uploads that fit, or that the library could not be read. Also leads the hint (`foreach` puts it in its `workflow_edit_invalid` hint). A value the library holds is not refused at all, since Cloud's dropdowns never list a workspace's uploads |
| `unknown_dynamic_sub_input` warning (`set-slot`) | `revealed_by` (array of str, optional) | The options of the dynamic combo that reveal the requested sub-widget (`model.prompt_expansion_mode` → `["MiniMax H3 Max", "MiniMax H3 Max Turbo"]`). Set the selector to one of them first |
| `workflow_node_address_ambiguous` error (`set-widget` / `set-node-field` / `connect` / `disconnect` / `delete-node` / `delete-nodes` / `apply` / `foreach`, and `slots --node`) | `node` (str), `paths` (array of arrays of str), `interpretations` (array of str) | The address text reads more than one way in this workflow — a root node whose id is literally `70:1` alongside interior node `1` of instance `70`. `paths` carries each reading as the node ids it walks through, `interpretations` the same readings in prose. No delimiter or precedence rule can separate them, so nothing was changed (in an atomic batch either); rename one of the two nodes. An id that merely CONTAINS `:` or `/` resolves as one segment and is not affected |
| `workflow ls-nodes` rows | `ui_only` (true, optional) | A frontend-only node (Reroute, Note, MarkdownNote, PrimitiveNode, GetNode, SetNode). It is readable on the canvas but cannot be added with `add-node` or shown with `nodes show` |
| `workflow ls-nodes` rows | `subgraph` (true, optional) | A subgraph instance: its `type` is the definition uuid, not a node class |

### `exception_type` field

Provided for diagnostic and observability purposes (e.g., metrics
bucketing). **Open set** — the format is whatever ComfyUI sends,
typically the bare class name for builtins (`RuntimeError`,
`ValueError`) and a dotted module path for non-builtins. May be `""`
when the server omits it. Don't key retry or routing logic on it; use
`error.code` for coarse dispatch.

### `traceback` field

A single multi-line string carrying the formatted stack frames as
reported by ComfyUI (joined from the server's `traceback.format_tb()`
output). It does NOT include the `"Traceback (most recent call last):"`
header or the final `"ExceptionType: message"` summary line. May be
empty (`""`).

### `node_errors` shape

Used for `prompt_rejected`'s `details.node_errors` and for
`queued.validation_warnings`. The value is an array of self-contained
records, one per affected node. Each record carries `node_id` (str —
same identifier as in the per-node events) plus the per-node fields
ComfyUI emits:

```json
"node_errors": [
  {
    "node_id": "1",
    "errors": [
      {
        "type": "value_not_in_list",
        "message": "Value not in list",
        "details": "resolution: '5K' not in ['1K','2K','4K']",
        "extra_info": {"input_name": "resolution", "received_value": "5K"}
      }
    ],
    "dependent_outputs": ["2"],
    "class_type": "GeminiNanoBanana2"
  }
]
```

The inner per-node fields are defined by ComfyUI's `validate_prompt()`
and may evolve with ComfyUI versions — agents should ignore unknown
fields. The CLI guarantees only that the outer value is an array of
dicts, each carrying a `node_id` (str).

If a server reports a bare value instead of the per-node dict above (e.g.
`{"1": "missing input"}`), the CLI does not drop the record — it wraps the
value as `{"node_id": "1", "errors": ["missing input"]}` so the count in the
message always matches the array and the diagnostic survives. `errors` items
are objects in the normal case; treat a non-object item as an opaque message.
`node_id` is always taken from the payload's own map key, so a server-supplied
`node_id` field inside a record cannot override it.

### Incomplete model names

`comfy knowledge resolve` resolves declared model ids and aliases. An incomplete
family/version name such as `Qwen 2.1` still returns `knowledge_unknown_model`
with exit code 1. When catalog ids or aliases contain the same family word and
numeric components, in order, `error.details.candidate_ids` lists up to five
sorted, distinct canonical ids. Omitted words are allowed for suggestions;
substituted family words and different versions are not.
Suggestions conservatively skip queries and catalog aliases containing
non-ASCII letters, numbers, combining marks, or controls rather than discard or
normalize those qualifiers. Unicode punctuation, symbols, and separators remain
valid token boundaries. Exact canonical ids resolve before case-folded aliases.
If two canonical ids differ only by case, each remains reachable by its exact
spelling and other casing variants remain ambiguous. The ambiguous folded key
has no single owner, so it is absent from alias-based `close_matches` and from
the alias count reported by `comfy knowledge status`.

These are suggestions, even when there is only one. Ask which model is intended,
then retry `comfy knowledge resolve <exact-id>`. They grant no permission to
download or run a model. Successful full-name resolution and unknown-name errors
without candidates retain their existing behavior; `close_matches` remains a
separate spelling hint.

## Output object

Entries of `executed.outputs`:

| Field        | Type | Description                                                                       |
| ------------ | ---- | ---------------------------------------------------------------------------------- |
| `category`   | str  | Output category as keyed by ComfyUI's `executed.output` dict. **Open set** (`images`, `audio`, `3d`, `latents`, …) |
| `node_id`    | str  | Node that produced the output                                                      |
| `class_type` | str  | Node class name                                                                    |
| `title`      | str  | Display label                                                                      |
| `filename`   | str  | Raw filename as reported by the server                                             |
| `subfolder`  | str  | Subfolder within the output root. Defaults to `""`                                 |
| `type`       | str  | ComfyUI output folder discriminator. **Open set** (`output`, `temp`, `input`). Defaults to `"output"` |
| `url`        | str  | `http(s)://<host>:<port>/view?...` URL — fetch this to get the bytes               |

## Process-level termination

The CLI may be terminated by the operating system or a parent process
(SIGKILL, SIGTERM, OOM-kill, segmentation fault). In these cases the
envelope may never be emitted and the stream may be truncated. Agents
should treat the run as failed when **both**:
- the process exit code is non-zero, and
- the last line on stdout is not a `type: "envelope"` line, or stdout is
  empty.

Stderr may contain a Python traceback in these cases.

An exception inside the CLI itself is not one of these. It ends the stream
with an [`internal_error`](#cli-wide-codes) envelope.

## Examples

### Successful run (UI-format input, `--wait`)

```json
{"schema":"event/1","type":"converted","node_count":2}
{"schema":"event/1","type":"prompt_preview","prompt":{"1":{"class_type":"GeminiNanoBanana2","inputs":{"prompt":"a banana"},"_meta":{"title":"Nano Banana 2"}},"2":{"class_type":"SaveImage","inputs":{"filename_prefix":"banana_test","images":["1",0]},"_meta":{"title":"Save Image"}}}}
{"schema":"event/1","type":"queued","prompt_id":"9b1c…","client_id":"fe2a…","validation_warnings":[],"nodes":[{"node_id":"1","class_type":"GeminiNanoBanana2","title":"Nano Banana 2"},{"node_id":"2","class_type":"SaveImage","title":"Save Image"}]}
{"schema":"event/1","type":"executing","node":"1","title":"Nano Banana 2","class_type":"GeminiNanoBanana2","prompt_id":"9b1c…"}
{"schema":"event/1","type":"progress","node":"1","completed":4,"total":4,"prompt_id":"9b1c…"}
{"schema":"event/1","type":"executing","node":"2","title":"Save Image","class_type":"SaveImage","prompt_id":"9b1c…"}
{"schema":"event/1","type":"executed","node":"2","title":"Save Image","class_type":"SaveImage","outputs":[{"category":"images","node_id":"2","class_type":"SaveImage","title":"Save Image","filename":"banana_test_00001_.png","subfolder":"","type":"output","url":"http://127.0.0.1:8188/view?filename=banana_test_00001_.png&subfolder=&type=output"}],"prompt_id":"9b1c…"}
{"schema":"event/1","type":"output","url":"http://127.0.0.1:8188/view?filename=banana_test_00001_.png&subfolder=&type=output","prompt_id":"9b1c…"}
{"schema":"envelope/1","type":"envelope","ok":true,"command":"run","version":"1.6.1","where":"local","data":{"workflow":"/path/wf.json","status":"completed","prompt_id":"9b1c…","client_id":"fe2a…","outputs":["http://127.0.0.1:8188/view?filename=banana_test_00001_.png&subfolder=&type=output"],"cached_node_ids":[],"executed_node_ids":["1","2"],"elapsed_seconds":8.342,"host":"127.0.0.1","port":8188,"state_file":"…"},"error":null}
```

Exit code: `0`.

### Successful cloud run (`--where cloud --wait`)

Same prefix as the local stream; no per-node events, because the cloud path
polls for a terminal record instead of streaming a WebSocket session.

```json
{"schema":"event/1","type":"prompt_preview","prompt":{"1":{"class_type":"GeminiNanoBanana2","inputs":{"prompt":"a banana"}},"2":{"class_type":"SaveImage","inputs":{"filename_prefix":"banana_test","images":["1",0]}}}}
{"schema":"event/1","type":"queued","prompt_id":"9b1c…","client_id":"fe2a…","validation_warnings":[],"nodes":[{"node_id":"1","class_type":"GeminiNanoBanana2","title":"GeminiNanoBanana2"},{"node_id":"2","class_type":"SaveImage","title":"SaveImage"}],"base_url":"https://api.comfy.org"}
{"schema":"envelope/1","type":"envelope","ok":true,"command":"run","version":"1.6.1","where":"cloud","data":{"workflow":"/path/wf.json","status":"completed","prompt_id":"9b1c…","client_id":"fe2a…","outputs":["https://…/banana_test_00001_.png"],"outputs_by_node":{"2":["https://…/banana_test_00001_.png"]},"outputs_by_item":{},"warnings":[],"elapsed_seconds":21.7,"base_url":"https://api.comfy.org","state_file":"…"},"error":null}
```

Exit code: `0`.

### Failure: workflow file missing

```json
{"schema":"envelope/1","type":"envelope","ok":false,"command":"run","version":"1.6.1","where":"local","data":null,"error":{"code":"workflow_not_found","message":"Specified workflow file not found: /tmp/missing.json","hint":"check the path; pass the API-format JSON exported from ComfyUI","details":null}}
```

Exit code: `1`.

### Failure: server returned validation errors

```json
{"schema":"event/1","type":"prompt_preview","prompt":{"…":"…"}}
{"schema":"envelope/1","type":"envelope","ok":false,"command":"run","version":"1.6.1","where":"local","data":null,"error":{"code":"prompt_rejected","message":"Workflow has 1 validation error(s)","hint":"inspect `details.node_errors` and fix the workflow","details":{"status":400,"node_errors":[{"node_id":"1","errors":[{"type":"value_not_in_list","message":"Value not in list","details":"resolution: '5K' not in ['1K','2K','4K']"}],"dependent_outputs":["2"],"class_type":"GeminiNanoBanana2"}]}}}
```

Exit code: `1`.

### Failure: node raised during execution

```json
{"schema":"event/1","type":"prompt_preview","prompt":{"…":"…"}}
{"schema":"event/1","type":"queued","prompt_id":"9b1c…","client_id":"fe2a…","validation_warnings":[],"nodes":[{"…":"…"}]}
{"schema":"event/1","type":"executing","node":"1","title":"Nano Banana 2","class_type":"GeminiNanoBanana2","prompt_id":"9b1c…"}
{"schema":"event/1","type":"execution_error","prompt_id":"9b1c…","details":{"node_id":"1","exception_message":"API key invalid","…":"…"}}
{"schema":"envelope/1","type":"envelope","ok":false,"command":"run","version":"1.6.1","where":"local","data":null,"error":{"code":"execution_error","message":"API key invalid","hint":"inspect the per-node fields in details; re-run with `--wait --verbose`","details":{"node_id":"1","class_type":"GeminiNanoBanana2","title":"Nano Banana 2","exception_type":"RuntimeError","traceback":"  File \"/path/to/node.py\", line 42, in execute\n    raise RuntimeError(\"API key invalid\")\n"}}}
```

Exit code: `1`.

### Cancellation (Ctrl-C or server interrupt)

```json
{"schema":"envelope/1","type":"envelope","ok":false,"command":"run","version":"1.6.1","where":"local","data":null,"error":{"code":"cancelled","message":"Cancelled by user","hint":null,"details":null}}
```

Exit code: `130`.

## Validating `data` against the shipped schemas

The per-command schemas live in `comfy_cli/schemas/`. Most are self-contained,
but the five discovery schemas — `templates.json`, `nodes.json`, `models.json`,
`generate_list.json`, `generate_schema.json` — reference a shared one:

```json
"knowledge": { "$ref": "knowledge_block.json" }
```

Each schema carries an `$id` under `https://comfy.org/schemas/`. That namespace
is an identifier, not a location; nothing is served there. A validator built on
one schema file alone therefore cannot resolve the reference, and validating a
`templates ls` payload that carries a `knowledge` block fails with
`Unresolvable: knowledge_block.json` rather than a validation error.

Build a registry from the whole directory first:

```python
import json
from pathlib import Path

import jsonschema
from referencing import Registry, Resource

SCHEMAS = Path("comfy_cli/schemas")  # or wherever you vendored them
registry = Registry().with_resources(
    (s["$id"], Resource.from_contents(s))
    for s in (json.loads(p.read_text()) for p in SCHEMAS.glob("*.json"))
    if "$id" in s
)

schema = json.loads((SCHEMAS / "templates.json").read_text())
jsonschema.Draft202012Validator(schema, registry=registry).validate(envelope["data"])
```

Any validator works the same way: load every `*.json` in the directory into
whatever the library calls its store, keyed by `$id`. Ship the directory as a
unit — a single schema file copied out on its own is not self-sufficient.

## Stability

### What is stable

- The two-schema framing: `event/1` lines + a final `envelope/1` /
  `type: "envelope"` line. Bump rule: additive optional fields = no bump;
  rename/remove/retype a field or changed exit semantics = bump.
- The set of event `type`s listed above and the field names within them.
- The set of `error.code` values listed above, their registration in the
  error-code registry, and the per-code `details` documented for each.
- The exit code mapping: `0` on `ok: true`, `130` on `cancelled`, `1` on
  every other failure.
- The stdout/stderr separation: stdout carries only NDJSON.

### What may change in a non-breaking way

- New event types being added (ignore unknown `type` values).
- New `error.code` values being added (default-handle unknown codes).
- New optional fields being added to existing events or to `data`
  (ignore unknown fields).

## Legacy dialect mapping

For consumers migrating from the pre-`event/1` `comfy run --json` dialect
(removed; was `{"event": …, "schema_version": 1}` with `error.kind`):

| Legacy event     | Current                                                      |
| ---------------- | ------------------------------------------------------------ |
| `converted`      | `type: "converted"`                                          |
| `prompt_preview` | `type: "prompt_preview"`                                     |
| `queued`         | `type: "queued"`                                             |
| `node_executing` | `type: "executing"` (`node_id` → `node`)                     |
| `node_cached`    | `type: "execution_cached"` (`node_id` → `node`)              |
| `node_progress`  | `type: "progress"` (`value`/`max` → `completed`/`total`; `class_type`/`title` dropped — read them from the `executing` event) |
| `node_executed`  | `type: "executed"` (+ one `output` event per file)           |
| `completed`      | envelope `ok: true` (`outputs` → `data.outputs` as URLs; `cached_node_ids` / `executed_node_ids` preserved in `data`) |
| `failed`         | envelope `ok: false` with `error.code`                       |

| Legacy `error.kind`        | Current `error.code`        | Exit |
| -------------------------- | --------------------------- | ---- |
| `workflow_not_found`       | `workflow_not_found`        | 1 |
| `workflow_invalid_json`    | `workflow_invalid_json`     | 1 |
| `workflow_read_error`      | `workflow_read_error`       | 1 |
| `workflow_format_invalid`  | `workflow_not_api_format`   | 1 |
| `workflow_empty`           | `workflow_empty`            | 1 |
| `conversion_error`         | `conversion_error`          | 1 |
| `conversion_crash`         | `conversion_crash`          | 1 |
| `connection_error` (probe) | `server_not_running`        | 1 |
| `connection_error` (network) | `connection_error`        | 1 |
| `object_info_unavailable`  | `object_info_unavailable`   | 1 |
| `validation_error`         | `prompt_rejected`           | 1 |
| `client_error`             | `client_error`              | 1 |
| `server_error`             | `server_error`              | 1 |
| `invalid_response`         | `invalid_response`          | 1 |
| `timeout`                  | `ws_timeout`                | 1 |
| `connection_lost`          | `ws_disconnected`           | 1 |
| `execution_interrupted`    | `cancelled`                 | 130 (was 1) |
| `execution_error`          | `execution_error`           | 1 |

Other framing changes: `schema_version: 1` → `schema: "event/1"`;
per-kind error extras moved under `error.details`; stdout is now UTF-8
(was ASCII-escaped); `--print-prompt` and `--no-wait` streams now end
with an explicit `ok: true` envelope instead of ending at
`prompt_preview` / `queued`.

## Stopped release watches

`comfy build release create --watch` polls through `stopping`. On `stopped`, it
exits 1 with one terminal error envelope whose code is `build_stopped`, including
when sibling targets are ready or failed. The error details preserve `releaseId`,
`status: "stopped"` and the received `artifactCounts`. JSON emits only the terminal
envelope on stdout; NDJSON may emit events before that envelope. Pretty mode
prints one stopped error instead of a machine envelope.

`comfy build release logs --follow` reads the final log after either `stopped` or
`complete` and retains its successful log payload and exit 0. If the final
request returns an unreadable log body, it returns the last whole log instead
and warns on stderr in machine modes. That payload can omit final lines even
when its `truncated` field is false; exit 0 does not guarantee the log is final.
Transport errors still retry and exit 1 when the retry limit is reached.

Release list and show pass through the received states. Older responses without
a stopped count keep their existing behavior. Authentication loss, transport
recovery and unknown-status errors retain their existing results.

## Discovery commands

These read commands find a Build, a release or a deployment by name and return
the id a run takes. They need no Build folder, each returns `envelope/1`, and
each row carries namespaced ids beside the raw ones: `build: "build:<id>"`,
`release: "release:<id>"`, `deployment: "deployment:<id>"`, and on deployments
`target`, the value `--where` takes. Commands that take an id also accept its
namespaced form (`--id build:<id>`, `release:<id>`, `--deployment deployment:<id>`).

| Command | Adds |
|---|---|
| `build ls` | `--name` (exact, case kept; every Build holding it), `--limit`, `--cursor` |
| `build release ls` | `--limit`, `--cursor`; `--id` takes a Build id with no folder |
| `build release show <release>` | `release` and `build` fields |
| `build release logs <release>` | `--target` is optional (the builder picks one); `--tail N` returns only the last N lines, at most 64 KiB, with `tail: {lines, omittedLines}` |
| `build release catalog <release>` | New. Node classes in the release's catalogue whose class or display name contains `--query` (any case), in the catalogue's order, `--limit`/`--cursor` bounded, with `total` and `coverage` |
| `deploy ls` | `--build` (an exact Build name or an id), `--name` (exact), `--cursor` |
| `deploy show` | `name`, `build`/`buildName`, `release`, `pendingMove` (the `pendingUpdate` it waits on, or `null`) and `target`, beside the raw record |

**Paging.** With `--limit` or `--cursor` (and always on `deploy ls` and
`build release catalog`), the payload carries `nextCursor` and `complete`.
Pass `nextCursor` back as `--cursor`, with the same flags, to read on; it
resumes exactly where the last call stopped, mid-page included. Without
those flags, `build ls` and `build release ls` still read every page and
carry neither field.

**Name searches.** A name search returns every exact match and never picks
one. The service's own name filter is used where it has one (the builder's
on `/v1/builds`; comfy-deploy's within a Build), and every returned name is
checked again, so a service that ignores the filter still yields only exact
matches. A search reads at most 10 pages of 100 rows; when it stops before
the listing ends, `complete` is `false` and `nextCursor` continues it. Without
`--build` or a Build folder, `deploy ls --name` searches the workspace's
deployments, and each row's `build` comes from the builder's release labels
(`null` where the builder cannot say). `deploy ls --build <name>` lists one
Build; when several Builds hold that name it refuses with
`deploy_ambiguous_build` (`details.buildIds`), unless `--name` is given, when
it searches all of them (`scope: "builds"`, no `nextCursor`).

**Catalogue coverage.** `build release catalog` reads
`GET /v1/releases/{id}/catalog` through the same loader as deployment
targets, cached by release id. `coverage` is `complete` when the builder
served the whole catalogue (a class it lacks is missing from the release),
`partial` when it served a partial one (`X-Catalog-Complete: false`; a class
it lists is present, nothing is proven missing), and `unavailable` when none
could be read (the release has none, or the builder failed after one retry):
`nodes` is then empty and proves nothing.
