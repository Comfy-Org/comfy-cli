# ADR-ADDRESSING-0025: Execution IDs are the node address comfy-cli accepts and emits

Date: 2026-12-23

## Status

Accepted

Relation: Refines
[ADR-OPERATIONS-0002](OPERATIONS-0002-version-structured-workflow-operations.md).
No operation kind is added, removed or re-scoped, and a structured operation
still carries its target as a segment array. This record fixes the one TEXT
spelling of that target and makes resolving the text a parse against the
document rather than a string split.

## Context

An agent reads a node address out of `print`, `slots`, `ls-nodes` or `validate`
and pastes it into `set-widget`, `connect`, `disconnect` or `delete-node`. Until
now those surfaces disagreed about how to spell an interior node:

- the edit surface and the read surfaces spelled it `57/3`;
- the UI→API lowering, server `node_errors` and anything downstream of them
  spelled the same node `57:3`;
- `validate` bridged the two by rewriting every lowered id back to a slash
  address and keeping the raw one in a second field, `api_node_id`, plus a
  rewritten `set-widget` hint.

So one node carried two spellings, each consumer had to know which surface
wanted which, and the bridge had to be maintained in `validate` alone. The
ComfyUI frontend already renders one of them — `57:3`, the execution ID — on the
node chip, and a downstream consumer of this CLI needs it to speak that same
identity.

Both spellings have the same hazard, and it is not cosmetic: a node id can
itself contain the separator. The doc host mints inserted nodes as
`insert:<op>:root:node:27`, and one inserted inside a definition as
`insert:<op>:root/definition:%22<uuid>%22:node:27`. Splitting such an address on
its separator shreds a real id into segments that address nothing. Some edit
operations already accepted a colon alias and did exactly that.

A second hazard follows from accepting a separator that ids may contain: the
encoding is not injective. A root node whose id is literally the string `70:1`
and interior node `1` under host `70` are the same text. No delimiter choice
removes this — swapping to `/` only moves the collision onto ids containing `/`
— and a precedence rule ("a literal node wins") silently edits a node the caller
did not name.

## Decision

One identity, one resolver, one formatter.

1. **The execution ID is the node address**: root `5`, interior `70:1`, nested
   `70:3:7`. Every surface that emits a node address emits this spelling, and
   every operation that takes a node target accepts it. A subgraph definition's
   UUID is not a node address: it identifies a definition, not an instance.
2. **`comfy_cli.node_address` owns the grammar.** `split_node_address` resolves
   text to segments by matching each hop against the nodes that actually exist
   at that level, so a raw id containing a separator stays one segment. Host
   segments are preserved during construction via `qualify`/
   `format_execution_id`; a widget suffix (`.text`) is never part of node
   identity and is split off before the address is resolved. The five formatters
   that independently joined path segments (`cql.engine`, `workflow_print`,
   `link_integrity`, `command/workflow_edit`, and `validate`'s own map) now route
   through it.
3. **An address the document reads more than one way is refused, not guessed.**
   `AmbiguousNodeAddress` carries every competing reading as a segment array and
   surfaces as the registered code `workflow_node_address_ambiguous`. The check
   runs before any mutation and before the "a literal node really has this id"
   shortcut, on every node-targeting verb, so a collision leaves the document
   byte-identical — in an atomic batch too.
4. **`validate` stops converting.** The id it reports IS the id an edit takes, so
   the `api_node_id` field, the companion `api_node_ids`, the field rewrite and
   the `set-widget` hint rewrite are gone rather than re-pointed.
5. **Precise addressing grants no new edit capability.** Structured operation
   paths stay segment arrays, raw target ids stay verbatim, a mutation of a
   definition shared by more than one instance is still refused, and
   cross-instance edits are still out of reach.

`tests/data/execution_id_conformance.json` specifies the grammar as a
language-neutral corpus — ordinary roots, nested hosts, two instances sharing a
definition, colon- and slash-bearing raw ids, missing targets and collision
refusals — so the frontend and the Go doc host replay the same cases.

## Alternatives considered

- **Keep both spellings and keep converting.** Rejected: the conversion existed
  in exactly one command, so every other consumer still had to guess, and the
  second field (`api_node_id`) taught consumers that a node has two identities.
- **Pick a delimiter no id can contain.** There is no such character: ids are
  opaque strings minted elsewhere (the doc host already uses `:` and `/` inside
  one id), so any delimiter is a guess about a namespace comfy-cli does not own.
- **Resolve collisions by precedence (literal id wins, or deepest path wins).**
  Rejected explicitly. Either rule edits a node the caller did not name, and the
  caller cannot tell from the output which one it got.
- **Percent-encode the separator inside segments.** This would make the encoding
  injective, but only for addresses comfy-cli itself emits — a pasted frontend
  chip id or a server `node_errors` key is not encoded, so the resolver would
  still need the graph-aware parse, and callers would face two spellings again.
- **Structured addressing on the command line** (a repeated `--segment`, or
  JSON). Correct and collision-free, but it abandons the copy-paste property
  that is the whole point: an id from tool output must work as an argument.

## What we reject

- `str.split(":")` / `str.split("/")` on a node address anywhere. Parse against
  the document with `node_address`.
- A second node-id field on any output (`api_node_id` and friends), or any new
  per-surface rewriting of an address.
- A precedence rule or a delimiter swap presented as a fix for a collision.
- Emitting an address that the resolver would not accept back.

## Consequences

### Positive

- An id copied from any read surface addresses the same instance in any edit.
- One grammar to change, one corpus to replay, one error code for an
  undecidable target.
- `validate` output is directly actionable, with no bridging fields.

### Negative

- Output changes shape for subgraph interiors: a consumer pinned to `57/3`, to
  `api_node_id` or to `api_node_ids` must update. The legacy `/` spelling is
  still accepted on input, so stored addresses keep resolving, but it is no
  longer emitted.
- The resolver enumerates readings instead of taking the first match, so
  resolution costs more than a split (bounded by the parse-step budget and by
  each hop having to match a real id).

### Known limits

- A document that already holds a collision has no safe address for the
  colliding node at all: the fix is to rename one of the two nodes. comfy-cli
  reports the competing readings and refuses; it does not repair the document.
- `link_integrity` still addresses a shared definition's interior through the
  definition's FIRST instance, while the lowering mints an id per instance. That
  asymmetry predates this record and is unchanged by it.

## Validation

- `tests/comfy_cli/test_execution_id_conformance.py` replays the shared corpus.
- `tests/comfy_cli/command/test_execution_id_addresses.py` drives the two
  properties a split cannot have, through the CLI commands themselves: a
  colon-bearing raw interior id resolves and writes, and a colliding spelling is
  refused with the document byte-identical, standalone and in an atomic batch.
- `tests/comfy_cli/output/test_error_code_registry.py` keeps
  `workflow_node_address_ambiguous` registered and raised.

## Revisit triggers

- A consumer needs to address a node inside a definition shared by more than
  one instance, in a way the first-instance address cannot express.
- Node ids stop being opaque strings — if an id grammar is ever specified that
  excludes `:` and `/`, the enumeration can collapse back to a split.
- Collision refusals appear in real workflows rather than only in constructed
  ones, which would mean the frontend is minting colliding ids and the fix
  belongs upstream.

## Notes

- The downstream consumer that needs this identity owns its own CLI pin and
  rollout; this record covers only what comfy-cli emits and accepts. The
  ComfyUI frontend's node chip already renders the same execution ID.
- The shared corpus lives at `tests/data/execution_id_conformance.json`.
