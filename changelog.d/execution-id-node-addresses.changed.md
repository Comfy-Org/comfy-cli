- **Breaking:** CLI node addresses are now execution IDs — root `5`,
  subgraph interior `70:1`, nested `70:3:7` — the same identity the ComfyUI
  frontend shows on a node chip and the UI→API lowering mints. `print`, `slots`,
  `ls-nodes`, `validate` and the broken-link findings emit this spelling, and
  `set-widget`, `set-node-field`, `connect`, `disconnect`, `delete-node` and
  `delete-nodes` accept it, so an id copied out of any read addresses the same
  node in any edit. The previous `70/1` spelling is still accepted as input but
  is no longer emitted as a CLI address. The structured `set_widget` operation
  for a nested promoted widget retains the slash-joined host path in `node_id`
  so the document applier accepts the write. `validate` no longer rewrites
  lowered ids to slash addresses. Its `api_node_id` field and the `api_node_ids`
  companion on a collapsed unreachable-node warning are gone, since the id it
  reports is now the id an edit takes.
- A node address that this workflow reads two ways — a root node whose id is
  literally `70:1` alongside interior node `1` of instance `70` — is refused
  with the new `workflow_node_address_ambiguous` code instead of silently
  editing one of them. `details.paths` carries both readings. The workflow is
  left byte-identical, in an atomic batch too. An id that merely contains `:`
  or `/` (a doc-host `insert:<op>:root:node:27`) resolves as one segment and is
  unaffected.
