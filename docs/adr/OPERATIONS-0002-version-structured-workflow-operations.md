# ADR-OPERATIONS-0002: Version Structured Workflow Operations as a Frozen Contract

Date: 2026-08-20

## Status

Accepted

## Context

Workflow edits are produced and replayed by multiple processes, including the
CLI, agents, test harnesses, and merge consumers. Convergence depends on shared
operation shapes, identity, idempotency, conflict rules, and batch semantics.
An informal Python API is not a sufficient compatibility boundary.

The established contract was introduced in commit `3ff9f55a` through PR #511
and is maintained in [`op-vocabulary-v1.md`](../op-vocabulary-v1.md).

## Decision

Structured workflow edits use an explicit, versioned operation vocabulary.
The detailed vocabulary document is normative for operation fields and replay
semantics and is cited by immutable commit SHA when consumers coordinate a
specific version.

The implementation publishes machine-readable operation sets, and contract
tests keep the document, those sets, and dispatch tables aligned. Unsupported
operation kinds are rejected rather than silently ignored. Proposed additions
remain clearly marked until ratified into the frozen vocabulary.

Amendment v1.10 in the normative vocabulary extends `add_node` minting to an
existing subgraph definition with an exact reused-host schema contract and
explicit conflict metadata. It does not add an operation kind or weaken this
ADR's versioning and fail-closed requirements.

Amendment v1.16, recorded in
[ADR-OPERATIONS-0018](OPERATIONS-0018-flush-legacy-proxy-migration-before-the-lww-gate-for-promoted-writes.md),
changes WHEN the deterministic legacy-proxy repair runs relative to the LWW
gate for a promoted `set_widget` host write, and the `promoted.repair`
payload's conditions. It does not add, remove, or re-scope an operation kind.

Amendment v1.18 extends the `set_widget` mint-time rewrites (§1.3): a string of
ASCII digits on an INT widget is minted and replayed as the integer, with a
`normalized_value` warning. It only turns a refusal into a write, so every op
that applied before still applies the same way, and every other string on an
INT widget is still rejected.

Amendment v1.20 extends the same rewrites to a `BOUNDING_BOX` widget: JSON text
of a box and a list of four numbers are minted and replayed as the
`{x, y, width, height}` object, with a `normalized_value` warning. Every other
non-object is rejected at mint and at replay, so an older op carrying one no
longer applies; the node fails on such a value whenever it runs. A promoted
host write replays its value as minted, as it does for every widget type.

## Alternatives considered

- Treat Python functions as the contract. Rejected because remote producers
  and consumers cannot depend on one process's call graph.
- Accept unknown operations as no-ops. Rejected because silent acceptance
  makes divergent graphs appear successful.
- Document operation behavior without executable checks. Rejected because the
  implementation and prose had no mechanical drift signal.

## Consequences

### Positive

- Producers and replay consumers share explicit convergence semantics.
- Contract drift fails tests instead of surfacing only in distributed use.
- Commit-addressed versions let downstream consumers coordinate upgrades.

### Negative

- Vocabulary changes require coordinated documentation, implementation, and
  test updates.
- Proposed operations need an explicit ratification step before becoming part
  of the frozen contract.

## Validation

`tests/comfy_cli/test_op_vocabulary_contract.py` compares the documented table
with `FROZEN_OPS`, `DEFERRED_OPS`, `BATCHABLE_OPS`, and the operation dispatch
surfaces in `comfy_cli/workflow_ops.py`.
