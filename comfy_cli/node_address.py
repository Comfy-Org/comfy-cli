"""The one graph-aware resolver and formatter for node addresses.

A node address in comfy-cli is an **execution ID** — the same identity the
ComfyUI frontend renders on a node chip and the same one the UI→API lowering
mints:

* ``5``        a root node
* ``70:1``     interior node ``1`` of the subgraph instance ``70``
* ``70:3:7``   nested: instance ``70`` → interior instance ``3`` → node ``7``

A subgraph *definition*'s UUID does not appear here: it identifies a
definition, not one of the instances that expand from it, so it can never
address a node to edit.

Two properties make this a parser rather than a ``str.split``:

**A raw id can contain the separator.** The doc host mints inserted nodes with
ids like ``insert:<op>:root:node:27`` — and
``insert:<op>:root/definition:%22<uuid>%22:node:27`` for one inserted inside a
definition. Under a host, that whole id is ONE segment
(``70:insert:<op>:root:node:27``). Splitting on ``:`` shreds it into six
nonexistent segments. So each hop takes the longest run of parts that is a real
node id at that level, matched against the document.

**The encoding is not injective.** A root node whose id is literally the string
``70:1`` and interior node ``1`` under host ``70`` are the same text. No
delimiter swap and no precedence rule fixes that — picking either silently
edits a node the caller did not name. When the graph admits more than one
reading, :func:`split_node_address` raises :class:`AmbiguousNodeAddress` and the
caller refuses the operation, leaving the document untouched.

The historical ``/`` spelling (``70/1``) is still accepted so addresses already
copied out of older output keep resolving; ``:`` is what we emit.
"""

from __future__ import annotations

from typing import Any

#: What an address is joined with when comfy-cli emits one.
EXECUTION_ID_SEP = ":"

#: The pre-execution-ID spelling, still accepted on input.
LEGACY_PATH_SEP = "/"

SEPARATORS = (EXECUTION_ID_SEP, LEGACY_PATH_SEP)

# Bounds the parse of a hostile address: a document can nest subgraphs deeply
# and an address can carry many separators. Each hop must match a real node id
# that instantiates a real definition, so branching is already heavily pruned;
# this is the backstop, not the main defence.
_MAX_PARSE_STEPS = 50_000


class AmbiguousNodeAddress(ValueError):
    """One address text, more than one node in this document.

    Carries the competing readings as segment arrays so a caller can report
    them structurally instead of asking the reader to parse prose.
    """

    code = "workflow_node_address_ambiguous"
    hint = "Rename one of the nodes in the ComfyUI editor or address the interior from a distinct host."

    def __init__(self, address: str, interpretations: list[list[str]]) -> None:
        self.address = address
        self.interpretations = interpretations
        self.descriptions = [describe_segments(segments) for segments in interpretations]
        super().__init__(
            f"node address {address!r} is ambiguous in this workflow: it names "
            f"{' and '.join(self.descriptions)}. Both spell {address!r}, so no delimiter or precedence rule can "
            "tell them apart — nothing was changed. Rename one of the nodes in the ComfyUI editor, or address the "
            "interior node from a host whose id does not collide."
        )

    @property
    def details(self) -> dict[str, Any]:
        """Envelope ``details`` for this refusal."""
        return {
            "node": self.address,
            "paths": self.interpretations,
            "interpretations": self.descriptions,
        }


class NodeAddressLimit(AmbiguousNodeAddress):
    """Incomplete search. Preserve partial paths without claiming a collision."""

    code = "workflow_node_address_limit"
    hint = "Use a shorter address or simplify nested or overlapping node IDs."

    def __init__(self, address: str, paths: list[list[str]], limit: str) -> None:
        self.address = address
        self.interpretations = paths
        self.descriptions = [describe_segments(path) for path in paths]
        ValueError.__init__(self, f"Cannot verify {address!r} within the {limit}. Nothing was changed.")


def format_execution_id(segments: Any) -> str:
    """Join resolved path ``segments`` into the address comfy-cli emits.

    ``["70", "1"]`` → ``"70:1"``. A single segment is returned verbatim, so a
    root node's own id — colons and all — comes back unchanged.
    """
    if isinstance(segments, str):
        return segments
    return EXECUTION_ID_SEP.join(str(segment) for segment in segments)


def qualify(prefix: str, node_id: Any) -> str:
    """Grow an address by one hop: ``qualify("70", 1) == "70:1"``.

    An empty ``prefix`` returns the id alone, so a root node never acquires a
    leading separator (``":9"`` addresses nothing).
    """
    nid = str(node_id)
    return f"{prefix}{EXECUTION_ID_SEP}{nid}" if prefix else nid


def describe_segments(segments: list[str]) -> str:
    """Prose for one reading of an address, for a refusal message."""
    if len(segments) == 1:
        return f"root node {segments[0]!r}"
    host = format_execution_id(segments[:-1])
    return f"interior node {segments[-1]!r} inside subgraph {host!r}"


def contains_separator(text: str) -> bool:
    """True when ``text`` could address something below the root level."""
    return any(sep in text for sep in SEPARATORS)


def _parts(text: str) -> list[str]:
    """Split ``text`` at every separator occurrence, keeping the separators.

    Returned as alternating ``[part, sep, part, sep, part]`` so a candidate
    segment can be rebuilt with the exact separator characters it was written
    with — ``70:insert/a`` must rejoin as ``insert/a``, not ``insert:a``.
    """
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch in SEPARATORS:
            out.append("".join(buf))
            out.append(ch)
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return out


def _join(tokens: list[str], start: int, end: int) -> str:
    """Rebuild the candidate segment spanning ``tokens[start:end]``."""
    return "".join(tokens[start:end])


def node_address_interpretations(workflow: dict, text: str) -> list[list[str]]:
    """Every reading of ``text`` this document actually supports.

    Each reading is the list of node ids the address walks through, top level
    first. The list is empty when no reading reaches a real node — the caller
    then falls back to :func:`fallback_segments` so its own "not found" error
    stays the one the user sees.
    """
    from comfy_cli.cql.engine import _MAX_SUBGRAPH_DEPTH, _subgraph_defs_by_id

    if not contains_separator(text):
        # Nothing to split: the only reading is a top-level node of that exact
        # id. Answered without indexing the definitions, because every
        # node-targeting call comes through here, most with a plain id.
        for node in workflow.get("nodes") or []:
            if isinstance(node, dict) and str(node.get("id", "")) == text:
                return [[text]]
        return []

    defs_by_id = _subgraph_defs_by_id(workflow)
    tokens = _parts(text)
    # Token indexes of the part boundaries: 0, 2, 4, ... (odd indexes are the
    # separator characters themselves).
    found: list[list[str]] = []
    budget = _MAX_PARSE_STEPS

    def refuse_incomplete(limit: str) -> None:
        if len(found) > 1:
            raise AmbiguousNodeAddress(text, sorted(found, key=lambda path: (len(path), path), reverse=True))
        raise NodeAddressLimit(text, found, limit)

    def walk(nodes: Any, start: int, acc: list[str], depth: int) -> None:
        nonlocal budget
        if depth > _MAX_SUBGRAPH_DEPTH:
            refuse_incomplete("subgraph depth limit")
        ids: dict[str, dict] = {}
        for node in nodes if isinstance(nodes, list) else []:
            if isinstance(node, dict):
                ids.setdefault(str(node.get("id", "")), node)
        # Longest candidate first: the deepest-nesting reading and the
        # longest-id reading are both reported, order only affects the message.
        for end in range(len(tokens), start, -2):
            if budget == 0:
                # Partial readings cannot establish uniqueness, even a literal match.
                refuse_incomplete("parse budget")
            budget -= 1
            candidate = _join(tokens, start, end)
            node = ids.get(candidate)
            if node is None:
                continue
            if end == len(tokens):
                found.append([*acc, candidate])
                continue
            definition = defs_by_id.get(str(node.get("type", "")))
            if definition is None:
                continue  # not a subgraph: nothing below it to address
            walk(definition.get("nodes") or [], end + 1, [*acc, candidate], depth + 1)

    walk(workflow.get("nodes") or [], 0, [], 0)
    unique: list[list[str]] = []
    for segments in found:
        if segments not in unique:
            unique.append(segments)
    unique.sort(key=lambda segments: (len(segments), segments), reverse=True)
    return unique


def fallback_segments(workflow: dict, text: str) -> list[str]:
    """Best-effort segments for an address no reading reaches.

    Walks as far as the document allows, then splits the rest plainly. This is
    deliberately the pre-execution-ID behavior: the resolvers downstream own
    the "no node 27 inside subgraph 70" message, and it reads better than
    anything this function could say about a path it cannot follow.
    """
    from comfy_cli.cql.engine import _MAX_SUBGRAPH_DEPTH, _subgraph_defs_by_id

    defs_by_id = _subgraph_defs_by_id(workflow)
    tokens = _parts(text)
    nodes: Any = workflow.get("nodes") or []
    segments: list[str] = []
    start = 0
    depth = 0
    while start < len(tokens) and depth <= _MAX_SUBGRAPH_DEPTH:
        ids = {str(n.get("id", "")) for n in nodes if isinstance(n, dict)}
        end = next((j for j in range(len(tokens), start, -2) if _join(tokens, start, j) in ids), None)
        if end is None:
            break
        candidate = _join(tokens, start, end)
        segments.append(candidate)
        node = next((n for n in nodes if isinstance(n, dict) and str(n.get("id", "")) == candidate), None)
        definition = defs_by_id.get(str((node or {}).get("type", "")))
        nodes = (definition or {}).get("nodes") or []
        start = end + 1
        depth += 1
    rest = [tokens[i] for i in range(start, len(tokens), 2)]
    return segments + rest


def split_node_address(workflow: dict, text: Any) -> list[str]:
    """Resolve a node address to the ids it walks through.

    :raises AmbiguousNodeAddress: the document supports more than one reading.
    """
    text = str(text)
    readings = node_address_interpretations(workflow, text)
    if len(readings) > 1:
        raise AmbiguousNodeAddress(text, readings)
    if readings:
        return readings[0]
    return fallback_segments(workflow, text)
