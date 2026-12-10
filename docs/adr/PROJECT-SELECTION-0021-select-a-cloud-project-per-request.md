# ADR-PROJECT-SELECTION-0021: Select a Comfy Cloud Project per Request

Date: 2026-12-03

## Status

Proposed

## Context

Comfy Cloud workspaces can hold several projects. A request to Cloud's `/api/*`
routes acts in the project its `X-Comfy-Project-ID` header names; with no
header it acts in the workspace's default project, exactly as before projects
existed. Cloud answers a project it will not serve with a JSON body whose
`code` names the reason: `not_found` (HTTP 404, also for a project the caller
cannot see), `permission_denied` or `project_frozen` (403),
`project_id_invalid` (400), and `projects_not_available` (403) on project
routes where the workspace has Projects off.

The CLI already uses "project" for a local directory with `comfy.yaml`
(`comfy project`, the `project/1` root). A second, unrelated meaning under the
same word would make flags, config keys and errors ambiguous.

## Decision

- Everything Cloud-side is named **cloud project**: the `--cloud-project`
  option, the `COMFY_CLOUD_PROJECT_ID` environment variable, the
  `cloud_project_id` config key, the `comfy cloud project use|clear` commands
  and the `cloud_project_refused` error code.
- The project a command acts in resolves in this order: `--cloud-project`,
  then `COMFY_CLOUD_PROJECT_ID`, then `cloud_project_id`, then none (the
  default project). Empty values count as unset at each level. The environment
  variable and the saved default apply to every Comfy Cloud command; the flag
  exists only on the commands that run, list or move project content (`run`,
  `download`, `jobs`, `workflow` list/get/save/delete/check and `assets
  library`). A value is 1-128 visible ASCII characters without `%`; a
  malformed environment or saved value is a usage error naming its source,
  never a silent fall back to the default project; its hint says how to
  recover (`comfy cloud project clear`, or unset `COMFY_CLOUD_PROJECT_ID`).
  `cloud status` reads workspace billing and does not resolve the project.
  `comfy_cli/cloud_project.py` owns the resolution; the flag is cleared when
  its command's context or the root context closes (so also after a parse
  failure), and the root command clears it before each invocation.
- The header is sent only to the Comfy Cloud origin (scheme, host and port of
  the base URL), like the credential: `comfy download` attaches neither to an
  output link on another origin, including links piped in on stdin.
  `cloud_http.http_request` keeps both on a redirect only while it stays on
  the same origin; a download redirect never keeps them. `resolve_target` puts the
  project on the cloud `Target`, and `target_auth_headers` adds the header
  behind the same `is_cloud` gate as the credential. Local targets, `Target`s built by hand
  (deploy and build APIs) and the Router path (`comfy generate`, which uses
  `comfy-sdk`) never carry it.
- A refusal is reported as `cloud_project_refused`, with `details.cloud_project`
  and the server's code in `details.reason`, never as a traceback. The shared
  cloud error handlers map it, so do the paths that read a 404 as their own
  answer (an empty folder, a lost upload session), and a refusal raised by the
  `Client` that no command handles is mapped where the CLI catches uncaught
  errors. The `/object_info` catalog fetch raises it rather than a load error,
  and the catalog cache is keyed by base URL and project, so no cached
  catalog answers for a refused project; `run` maps it before submitting. A local target's errors
  are never read as project refusals: the shared handlers take `is_cloud` as a
  required argument. The reasons are `not_found`, `permission_denied`,
  `project_frozen`, `project_id_invalid` and `projects_not_available`. A
  refusal after a job was submitted tells the user to follow that job with the
  same `--cloud-project`, not to drop it.
  `permission_denied` can come from the caller's role in the project or in
  the workspace.
- A detached `comfy run` watcher is started with the run's project, so it polls
  the project the job was submitted to; a run that named none starts it with
  the hidden `--cloud-project-none`, so a later env or saved value cannot
  redirect it. A refusal raised while `run --wait` probes progress ends the
  wait instead of being absorbed into a silence timeout.

## Alternatives considered

- Reuse `--project` and `project_id`. Rejected: it collides with the local
  `comfy project` meaning.
- Thread the project through every call site as an argument. Rejected for this
  change: the selection is per invocation, and every Cloud request a command
  makes must use the same project, which one resolution point guarantees.
- Validate the id format client-side. Rejected: the format is the server's to
  change. The CLI refuses only values that cannot be one header token.

## What we reject

- Sending `X-Comfy-Project-ID` from any path that does not go through the
  `is_cloud` gate, or to the Router path.
- Reusing the bare word "project" for anything Cloud-side.
- A Cloud request inside one command that ignores the resolved project.

## Consequences

### Positive

- One selection reaches every Cloud call a command makes, including retries,
  polling and output downloads.
- Without a selection, every request is byte-identical to before.

### Negative

- The flag is module state set by the option callback and cleared when the
  command's or the root context closes. A single-command Typer app invoked
  in-process whose own parse fails has no outer context to close.
- A saved default applies to every cloud command, so a stale id fails every
  call until it is cleared; the error hint says how.

### Known limits

- Where Projects is off for a workspace, Cloud ignores the header and serves
  the default project, so the CLI cannot report that case on job, workflow or
  asset routes.
- A few callers with their own error handling do not map a refusal yet:
  `system` reports it as a generic HTTP error and `jobs ls --watch` keeps
  rendering after a failed list.
- A 404 `not_found` from the project check is told apart from a missing job or
  workflow only by the server's lowercase code; resource lookups answer
  `NOT_FOUND`.
- A job submitted with `--cloud-project` is not recorded with its project, so
  later `comfy jobs` calls need the same selection.
- Listing and creating projects and managing their members
  (`comfy cloud project list|create|members|set-role|remove-member`) call
  `/api/projects` on the Cloud base URL with the usual credential, and send no
  project header; those that address a project name it in the URL path. Their refusals
  are `cloud_project_management_refused`, since they are not about the
  selection. Archiving, renaming and deleting projects are not covered.

## Validation

`tests/comfy_cli/test_cloud_project.py` pins the precedence, the header on cloud
targets and its absence for local targets and the Router client, the watcher
argument, and the refusal mapping. The error-code registry and discovery tests
cover the new code, commands and schema.

## Revisit triggers

- Cloud starts refusing the header where Projects is off, or renames a refusal
  code.
- Job state starts recording the project, which would let later commands find
  a job without the selection.
