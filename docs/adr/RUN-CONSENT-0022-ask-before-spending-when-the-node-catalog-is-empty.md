# ADR-RUN-CONSENT-0022: Ask Before Spending When the Node Catalog Is Empty

Date: 2026-12-04

## Status

Proposed

Relation: Builds on [ADR-RUN-CONSENT-0017](RUN-CONSENT-0017-paid-test-jobs-need-explicit-approval.md)
and amends [ADR-AUTHENTICATION-0018](AUTHENTICATION-0018-give-local-runs-a-renewable-partner-node-token.md).
0017's consent rules are unchanged. 0018 is unchanged except for one sentence
in its non-loopback bullet, replaced below. Both are Proposed, so neither
binds this one until it is Accepted.

## Context

`comfy run` decides whether a workflow spends Comfy credits by reading the
target's `/object_info` catalog (`api_node: true`, or a `partner/` category).
When the catalog cannot be loaded, or the host is not a loopback so it is never
fetched, the catalog is `{}` and detection found nothing. The run then skipped
the spend prompt and submitted, so a paid node ran without consent (BE-4370).

## Decision

- With an empty catalog, every class type in the workflow is checked against a
  bundled list, `comfy_cli/cql/data/partner_node_class_types.json`. A match
  runs the spend gate exactly as a catalog match would.
- The list is data, not code. `scripts/generate_partner_node_list.py` builds
  it from the union of Comfy Cloud's catalog and core's `comfy_api_nodes/`
  source. A rewrite needs both sources; `--check` reports drift.
- A non-empty catalog is never overridden. A listed class missing from it is
  one that server cannot run, and preflight reports `workflow_unknown_nodes`.
- A match from the bundled list alone never sends a credential to a
  non-loopback host. It gates spend only. This replaces 0018's sentence
  "comfy-cli does not read object_info from such a host, so it sees no partner
  node": comfy-cli now sees bundled-list matches there, asks before spending,
  and still sends no partner-node or sign-in credential. An explicit
  `--api-key` is sent as before.
- `run-template` forwards consent to `execute()` only when the user actually
  gave it (`--allow-spend` or an interactive yes). Otherwise `execute()` gates
  on its own catalog read, so the bundled list applies there too.

Invariant: no submit reaches a workflow whose class types match the bundled
list, with an empty catalog, unless consent was given.

## Alternatives considered

- Refuse every run with an empty catalog. Breaks free workflows against remote
  hosts that never had a catalog read.
- Fetch `/object_info` from non-loopback hosts. Changes what comfy-cli sends to
  hosts it does not trust, and still fails when that host is down.
- Hand-maintained list in code. Drifts silently; the generator and `--check`
  make drift visible.

## What we reject

- Using bundled-list matches to resolve or send a stored credential to a
  non-loopback host. A workflow can spell any class name.
- Letting the bundled list override a non-empty catalog.

## Consequences

### Positive

- A known paid node asks first even when the catalog is unavailable.

### Negative

- A free workflow that uses a listed name on a host with no catalog is asked
  for consent it did not need.

### Known limits

- A paid class added after the last list rewrite is not detected with an empty
  catalog until the list is regenerated.
- A remote host running a paid node gets no stored credential, so that run
  still fails its partner call unless `--api-key` is given.

## Validation

`tests/comfy_cli/command/test_partner_node_fallback.py` covers the fallback
and the non-empty-catalog rule; `tests/comfy_cli/command/test_run.py`
(`test_bundled_list_detection_sends_credential_only_to_loopback`) covers the
non-loopback credential rule; `tests/comfy_cli/command/test_run_template.py`
covers consent forwarding.
`python scripts/generate_partner_node_list.py --check` proves the list is
current against given sources.

## Revisit triggers

- ComfyUI serves a catalog to non-loopback clients comfy-cli chooses to trust.
- A false prompt from the bundled list is reported on a free workflow.
- `--check` finds drift on two consecutive comfy-cli releases.
