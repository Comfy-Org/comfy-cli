# ADR-ROUTING-0025: Target Deployments Through `--where deployment:<id>`

Date: 2026-12-23

## Status

Accepted

Relation: Builds on ADR-AUTOMATION-0003, ADR-AUTHENTICATION-0007, and
ADR-RUN-CONSENT-0022; relates to ADR-COVERAGE-0010 (Proposed, non-binding) for
name-based model matching and coverage classification. The `envelope/1` output
dialect, append-only error-code registry, session-refresh recovery, and
spend-approval gates remain unchanged.

## Context

`comfy-cli` historically accepted only `local` and `cloud` for `--where`, while
serverless deployment execution lived on a separate `comfy deploy run` surface.
Agents and users need one target identifier, `deployment:<id>`, across `--where`,
`COMFY_WHERE`, and routed workflow, node, job, and download commands without
altering untargeted calls or silently falling back to Standard Cloud or a local
ComfyUI instance when a deployment cannot serve a call.

## Decision

- `comfy_cli.where` adds `WhereTarget.DEPLOYMENT` for `deployment:<id>`, where
  `<id>` is a `dep-` or legacy `dep_` deployment identifier.
- Precedence is command `--where`, global `comfy --where`, `COMFY_WHERE`,
  `defaults.where` in `comfy.yaml`, saved `where_default`, and auto-detect. Two
  different `--where` targets in one invocation are refused before any network
  request.
- Reserved target forms (`cloud:standard`, `workspace-default`,
  `deployment:<build>/<name>`, `host:port`, URLs, `deployment://...`) return
  `where_unsupported` with `details.reason = "reserved"` so they never acquire a
  conflicting meaning. Malformed values and bare deployment IDs return
  `where_invalid`.
- Machine output stays `envelope/1` with `where: null` for every deployment
  target; deployment and Release identity travel in receipt fields read from the
  gateway job record (`requested_target`, `selection_mode`, `job_backend`,
  `deployment_id`, `release_id`, `prompt_id`, `catalog`).
- Commands that address a single machine (`system-stats`, `free`) refuse
  `deployment:<id>` with `where_unsupported` and point to `comfy deploy status`.
  Ignore commands (`workflow
  compose`, `decompose`, `define-subgraph`, `fragment ls/show/validate`,
  `insert-workflow`, `ls-nodes`, `notes`, `set-node-field`, `set-slot`, `slots`,
  `vary`, `preview`, `cloud *`, `auth *`, `build *`, `deploy *`, `templates
  ls/show/fetch/refresh`, `knowledge *`, `nodes refresh`, `skills *`, `env`,
  `discover`, `project status`, and local install/process management commands)
  ignore ambient deployment targets without error, falling through to remaining
  non-deployment defaults before auto-detect.
- Commands that act on the ComfyUI installed on this machine (`install`,
  `update`, `launch`, `stop`, `standalone`, `outdated`, `manager *`,
  `extension *`, `model list`, `model remove`, and the `node` leaves that read
  or change installed packs) refuse an explicit global
  `--where cloud` or `--where deployment:<id>` with `where_unsupported`
  (`supported: [local]`) instead of running locally. An ambient target is still
  ignored, as above.
- `model downloads`, `model download-status` and `model download-cancel` read or
  stop this machine's download records, so they refuse an explicit remote
  `--where` the same way. A Comfy Cloud import keeps no record here: its task is
  keyed in Comfy Cloud on the user and the source url, so the refusal's hint
  sends the caller back to the same `model download --where cloud`, which
  re-attaches. Routing `download-status <task id> --where cloud` to the cloud
  task was rejected: it would be a second resume path with a different id
  space, and the hosted MCP's `import_model` already resumes by url.
- `--host` and `--port` together with a deployment target are refused before any
  network call.
- Deployment host origin validation derives its default trusted DNS suffix from
  the active Cloud/deploy environment authorities (`https://cloud.comfy.org` /
  `https://platformapi.comfy.org` trust only `<id>.run.comfy.app`;
  `https://stagingcloud.comfy.org` / `https://stagingplatformapi.comfy.org`
  trust only `<id>.stg.run.comfy.app`), refusing conflicting cross-environment
  authority configurations, cross-environment endpoints, non-published
  authorities (unless `COMFY_DEPLOY_HOST_SUFFIXES` is explicitly set), or legacy
  `dep_` endpoints before any data-plane request with `deploy_endpoint_unknown`
  naming the deployment.
- Deployment catalogue reads go through `resilient_load_object_info` using the
  Release catalogue (`GET /v1/releases/{id}/catalog`), preserving raw bytes and
  key order (with `cql/engine.py` `_ordered_names` preserving insertion order
  when `input_order` is absent so positional inputs match `workflow_to_api`
  across all targets), caching complete catalogues by Builder authority and
  Release ID, never by deployment ID (see `release_catalog_cache_paths` in
  `comfy_cli/cql/loader.py`, scoping by Builder authority so staging and
  production Release namespaces cannot collide on disk), and claiming missing
  nodes only when catalogue coverage is `complete`. With `partial` or
  `unavailable` coverage, preflight validation emits a `catalog_incomplete`
  warning, drops `unknown_class_type` findings (plus pending-move
  `unknown_enum_value` and `no_options_available` model-input errors, since live
  traffic during a move may reach the incoming Release's model set), checks
  omitted classes against the bundled static partner-node list for credit-spend
  screening, and keeps `valid: true` (`ok: true`, exit `0`) when no observed
  node fails so targeted submissions continue to gateway admission and runtime
  validation rather than failing on unproven missing-node claims.
- Deployment model presence combines ready `addedModels` entries on the
  deployment record with the environment-bound workspace `/api/assets` model
  store when `readsWorkspaceModelStore` is `true`, matching by model filename
  (consistent with Cloud's `/api/assets` model library), preserving confirmed
  exact `addedModels` filename matches if the optional store lookup fails, and
  failing closed when a model's availability depends on a failed store lookup.

## Alternatives considered

- Bump the envelope schema or set `envelope.where` to `"deployment:<id>"`.
  Rejected because existing `envelope/1` consumers branch on `"local"`,
  `"cloud"`, or `null`, and `ADR-AUTOMATION-0003` keeps additive fields inside
  `data` without breaking schema consumers.
- Trust both `.run.comfy.app` and `.stg.run.comfy.app` by default regardless of
  Cloud authority. Rejected because a production credential must never be sent to
  a staging deployment host, or vice versa.
- Synthesize `<deployment-id>.run.comfy.app` on the client instead of reading
  and validating the deployment record's `endpointUrl`. Rejected because
  readiness, serving Release, pending moves, and legacy `dep_` refusal come from
  the control-plane record.

## What we reject

- Silent fallback from a `deployment:<id>` target to `cloud` or `local` on any
  Support or Refuse command or error path.
- Auto-starting a stopped or non-ready deployment from a targeted read or run.
- Automatic resubmission after a lost job-submission response.
- Caching a Release catalogue by deployment ID instead of immutable Release ID.

## Consequences

### Positive

- Every command has an explicit, deterministic contract for `deployment:<id>`:
  honour it, refuse it with structured details (`command`, `source`,
  `supported`, `phase`, `requested_target`, `catalog`), or ignore it when
  target-independent.
- Credentials stay confined to the selected Cloud environment's deployment host
  suffix.

### Negative

- Routed commands must handle `WhereTarget.DEPLOYMENT` explicitly rather than
  treating non-`cloud` targets as `local`.

### Known limits

- Legacy `dep_` deployments without a published DNS hostname remain unroutable
  over hostname-mode gateway endpoints and are refused at origin validation.
- `set-default`, `setup` and `project init` store the full `deployment:<id>`
  value. Both `defaults.where` and `where_default` use normal target precedence.
  Job commands and uploads use the deployment host. Schema-based edits,
  validation, templates and model listings use the Release catalogue. Listings
  also include ready added models and available workspace models. Library
  operations and saved workflows use the authenticated Cloud workspace,
  returning the account and workspace IDs. Logs use the deployment capture.
  Target-independent calls (`workflow clear` and `workflow reset-doc` without
  an explicit `--where` flag, `set-default` calls that do not persist
  `--where`, and interactive `setup` without `--where`) ignore ambient
  `COMFY_WHERE` and saved defaults without error.

## Validation

`tests/comfy_cli/auth/test_where.py`,
`tests/comfy_cli/command/test_where_deployment_refusals.py`,
`tests/comfy_cli/command/test_deploy_download.py`,
`tests/comfy_cli/cql/test_release_catalog_loader.py`,
`tests/comfy_cli/command/test_deployment_catalog_commands.py`, and
`tests/comfy_cli/output/test_error_code_registry.py` pin target parsing,
precedence, refusal details, Ignore-command behaviour, environment-keyed
origin validation, Release catalogue loading and caching, and deployment-targeted
`nodes` and workflow-validation commands.

## Revisit triggers

- A third published Cloud environment with managed deployment hosts is added.
- Named deployment targets (`deployment:<build>/<name>`) or `workspace-default`
  are promoted from reserved forms to active target syntax.
- Deployment runtime model loading restricts `addedModels` resolution to a
  single per-entry model subfolder rather than matching across ready filenames,
  or Builder guarantees synchronous `complete` catalogues for every `ready`
  Release.
