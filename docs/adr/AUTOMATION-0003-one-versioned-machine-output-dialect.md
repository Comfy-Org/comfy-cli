# ADR-AUTOMATION-0003: Use One Versioned Machine-Output Dialect

Date: 2026-05-19

## Status

Accepted

## Context

Agents and automation need stable output that does not depend on Rich
presentation, terminal behavior, or command-specific error shapes. Streaming
commands additionally need progress events without losing one unambiguous
terminal result.

The contract first shipped in commit `dffa5c17` through PR #455 and is
maintained in [`json-output.md`](../json-output.md). The repository now uses
the same renderer and schemas beyond the original `run` surface.

## Decision

Machine-readable commands use the CLI-wide versioned renderer dialect:

- JSON mode writes one terminal `envelope/1` object to stdout.
- NDJSON mode writes versioned `event/1` objects followed by exactly one
  terminal `envelope/1` object.
- `type` is the discriminator, and registered `error.code` values carry
  machine-readable failure categories.
- Registered error codes are append-only and are never repurposed.
- Human diagnostics and output that cannot satisfy the contract stay off the
  machine-readable stdout channel.
- Consumers tolerate unknown fields and event or error variants within the
  documented compatibility rules.

### Bounded `jobs wait` failure rows

`jobs wait` is a summary boundary, not another full stored-state view. Failed
rows project their source record without mutating it:

- The snapshot key supplies provenance. A cloud `execution_error` is always a
  flat node-diagnostic record, even when the upstream record contains a scalar
  field named `code`. A local `error` may be either a flat live diagnostic or
  a persisted CLI envelope with `code`, `message`, `hint` and `details`.
- Node diagnostics allow only scalar `node_id`, `node_type`, `exception_type`
  and `exception_message` values, plus the last two stringified frames in
  `traceback` or `traceback_tail`. Persisted local envelope details may carry
  those fields directly or under the legacy `details.error` key.
- `current_inputs`, saved workflow content and arbitrary metadata do not cross
  this boundary. The full, unchanged record remains in stored state and in
  `jobs status`; wait aggregation, row order, statuses and exit semantics are
  unaffected by projection.

The diagnostic `$defs` in `jobs_wait.json` are closed producer-conformance and
disclosure checks for the schema shipped with a particular CLI version. They
do not make unknown fields fatal to a tolerant dialect consumer. Additive
optional fields still need no `envelope/1` bump: the producer, documentation
and its current schema move together, while cross-version consumers ignore
fields they do not know. A consumer that performs strict whole-document
validation must load the schema from the CLI version that emitted the document
rather than pinning an older schema. Removing or retyping a field, or changing
status or exit semantics, remains a breaking dialect change.

## Alternatives considered

- Maintain a separate `run --json` dialect. Rejected because every consumer
  would need command-specific parsing and error handling.
- Communicate fine-grained failures through exit codes. Rejected because exit
  codes cannot carry structured evidence and are constrained by process
  conventions.
- Stream events without a final envelope. Rejected because interruption and
  terminal failure would be ambiguous to consumers.

## Consequences

### Positive

- Agents can use one parser and one terminal-result model across commands.
- Streaming progress and final success or failure remain distinguishable.
- Schema and error registries provide discoverable compatibility boundaries.

### Negative

- Commands must route incidental human output away from stdout in machine
  modes.
- Breaking dialect changes require explicit versioning and migration guidance.

## Validation

`comfy_cli/output/renderer.py` owns JSON and NDJSON emission,
`comfy_cli/schemas/envelope.json` defines the terminal envelope, and
`comfy_cli/schemas/error_codes.md` documents the error-code contract.
`tests/comfy_cli/command/test_run_json.py` pins the run-stream contract, while
error-code registry tests prove that emitters and registrations stay aligned.
`comfy_cli/schemas/jobs_wait.json` and the mixed cloud success/failure tests in
`tests/comfy_cli/jobs/test_jobs.py` pin the bounded wait projection, whole
Draft 2020-12 summary validity, non-mutation, two-frame limit and failure exit.

## Known limits and revisit triggers

The wait projection deliberately cannot reproduce every field a local server
or Cloud may add to an execution-error record; callers needing the complete
record use `jobs status`. Revisit the allowlist and schema together when an
upstream diagnostic becomes necessary for automated recovery, when the
two-frame tail is insufficient for a demonstrated workflow, or when stored
state and status stop being the durable full-record views.
