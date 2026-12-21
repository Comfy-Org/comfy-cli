# ADR-NODE-VALIDATION-0020: Ask the local agent whether a pack moves installed inputs

Date: 2026-12-01

## Status

Proposed

## Context

Workflows store widget values by position. A pack that redefines a node class
the running ComfyUI already has (an update of the pack, or a second pack using
the same class name) and removes, renames or reorders its widgets makes saved
workflows load values into the wrong inputs. The local agent writes packs and
should see that before it installs one and restarts ComfyUI.

The rule that decides whether a widget-order change is safe already exists: the
document host's `orderVerdict` (cloud `services/agent/dochost/src/catalogpins.ts`),
which guards every agent edit and the catalog CI gate. It carries per-class
migrations that change over time. The local agent serves it to other programs on
the machine as `POST /agent/catalog-changes` (cloud PR 20424).

## Decision

`comfy node validate` builds the widget catalog of the classes the pack shares
with the running ComfyUI twice (as ComfyUI serves them, and as the pack defines
them) and asks the running local agent for the verdicts. It never applies a rule
of its own.

- The pack's classes come from importing the pack in a subprocess with the
  workspace's Python, mirroring ComfyUI's `load_custom_node` and `node_info`.
  The import runs only when a local agent is running to judge the result, and
  only for agent packs or with `--agent-pack` (the hygiene check's gate).
- Only the overlapping classes are sent. New classes cannot break saved
  workflows.
- Every failure (no agent, no doc host, ComfyUI down, import error, timeout) is a
  printed note. The check is advice and never changes the exit code.
- The printed removed/added/reordered listing is display only; the verdict
  (`compatible`, `migrates`, `breaking`) is the agent's.

## Alternatives considered

- Copy `orderVerdict` into comfy-cli: works offline, but a second copy of a rule
  with per-class migrations drifts silently, and a drift is a wrong verdict.
- Compare against the running ComfyUI alone: it cannot see the pack's new
  inputs until the pack is installed and ComfyUI restarted, which is too late.
- Parse the pack's source for `INPUT_TYPES`: misses computed inputs and V3
  schemas; importing is what ComfyUI itself does.

## What we reject

- A widget-order compatibility rule implemented in comfy-cli.
- Failing validation on this advisory.
- Importing a pack when no agent can use the result.

## Consequences

### Positive

- One rule for the agent's edits, the catalog gate and pre-install advice.

### Negative

- Without a running local agent there is no advice.
- Importing the pack runs its module code, as ComfyUI's startup would.

### Known limits

- A pack that only loads inside a fully started ComfyUI (it needs server state at
  import) gives a note instead of a verdict.

## Validation

`tests/comfy_cli/command/nodes/test_catalog_advisory.py`: discovery file
parsing, V1 and V3 class loading in a real subprocess, import errors and
timeouts as notes, the request shape and session header against a stub agent,
HTTP failure notes, only overlapping classes sent, and the CLI exit code staying
0.

## Revisit triggers

- Users need the advice with no agent running (then ship the rule as shared
  data both sides load).
- The agent's route changes its request or response shape.
