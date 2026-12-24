"""CRDT-ready structured edit operations over frontend-format ComfyUI graphs.

This is the op-model the agent (and a human via the CLI) uses to mutate a
workflow. Every primitive returns ``(workflow, op)`` where ``op`` is a
self-describing, replayable operation. The same op stream feeds both a
single-writer file edit (locally) and a merge consumer (cloud) — the CLI never
merges; it emits ops that *converge under replay* and, for the residual cases a
leaderless writer cannot decide alone, flags a conflict rather than silently
diverging.

Design (settled by the identity spike):

* **Identity is leaderless.** New node/link ids are random integers with bit 40
  set (``mint_id``), all below ``2**52``: no shared counter or coordination, and
  still ``int``-typed so the API converter (which gates link ids on
  ``isinstance(int)``) and an int-keyed frontend keep working. Agent-bound
  frontend ids clear bit 40, separating frontend and structured-edit ranges;
  bit 41 alone is not the discriminator. Structured-edit writers share one
  random range regardless of their ``actor``, so collisions remain possible.
  This module maintains ``last_node_id``/``last_link_id`` as advisory high-water
  marks but never allocates from them; legacy frontend code may still do so.
* **Widgets are name-addressed, never index-addressed.** ``set_widget`` carries
  the widget *name*; ``apply_op`` resolves name → ``widgets_values`` index against
  the live schema at apply time, so an op survives widget-layout drift.

Convergence guarantees ``apply_op`` upholds, so any replay order reaches the same
``canonical`` graph (proved by the P8..P11 order-independence tests):

* **Idempotent** — an op whose ``op_id`` was already applied is a no-op.
* **Total** — a write (``set_widget``/``connect``) to a node that was
  concurrently deleted is a no-op: delete wins. Apply never raises on a
  since-removed target, so a merge consumer can replay a delete and an edge/edit
  in either order.
* **Last-writer-wins on widgets** — two concurrent writes to the same widget
  converge on the value with the higher causal ``stamp`` ``[base_version, actor]``
  (``op_id`` breaks exact ties into a total order), independent of apply order.
  Ops share one stamp within an ``apply_specs`` batch, and ``op_id`` is minted
  in increasing order, so the later write in a batch wins unless a batch guard
  refuses the batch; amendment v1.14 also names a rebuild shape that still
  depends on apply order (#1101).
  The winning stamp per target is tracked in ``_widget_stamps`` (apply-only
  bookkeeping, stripped before serialization).
* **Deterministic structure** — forking a shared subgraph definition mints an id
  derived from ``(definition, instance)`` (not a random UUID), so two replicas
  replaying the same ops produce byte-identical graphs.
* **Non-clobbering autogrow** — a ``COMFY_AUTOGROW_V3`` connect never overwrites a
  slot already wired to another link; it grows a fresh slot keyed by ``grow_id``
  (the link id). Two concurrent autogrow connects both survive and ``canonical``
  compares grown slots by ``grow_id``, not by list position.

The one thing a leaderless writer genuinely *cannot* converge is a *sequence
decision*: the human-visible ordering/numbering of concurrently-grown autogrow
slots (a batch's element order) and of concurrent interior writes to the same
shared subgraph definition. Those are surfaced by :func:`detect_conflict` for the
merge consumer / ask-to-merge to resolve — the ops still never lose data, and
``canonical`` treats the order as immaterial, so the semantic graph converges even
while the display order does not.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import secrets
import threading
import time
import uuid
from decimal import Decimal
from typing import Any

from comfy_cli import layout
from comfy_cli.cql.engine import (
    SOCKETED_WIDGET_TYPES,
    DynamicGroupBindingError,
    SavedWidgetLayoutError,
    _dynamic_group_widgets,
    _update_named_widget_value,
    _validate_dynamic_group_layout,
    _widgets_as_positional,
    frontend_injected_widget_error,
    is_wildcard_type,
    saved_widget_order,
)

# New ids have bit 40 set and are below 2**52. Agent-bound frontend ids clear
# bit 40 (and set bit 41), so bit 40 is the cross-actor discriminator. Agent ids
# may also have bit 41 set. Random draws within this actor range can still collide.
_ID_FLOOR = 1 << 40
_SUBGRAPH_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.I)

# Mirrored EXACTLY from comfy-multi-player's `src/limits.ts` at
# 221b2b2e470c79afaface24b1edcb53cdafc8922 (`MAX_PAYLOAD_DEPTH` 64,
# `MAX_COLLECTION_ENTRIES` 4096, `MAX_OP_COST` 262_144) — cited by SHA, not by
# branch, because the whole point is that the two implementations agree.
#
# These are not a local policy choice. CMP's A8 canonicalizer applies the same
# budget to the whole envelope on EVERY apply, before its dedupe gate
# (`applier.ts`: `applyOps` -> `opDigest` -> `canonicalJson` -> `opBoundsRefusal`),
# so "the digest is computed on every apply" is equally true there and a looser
# bound HERE rescues nothing — it only moves where an oversized op fails, from a
# local `malformed_op` to a `malformed_op` from the shared package after
# comfy-cli already accepted the payload. Re-deriving a second, looser budget is
# exactly the validation drift the one shared op package exists to prevent. If a
# real edit ever needs more room, widen it in comfy-multi-player and move this
# pin; never widen it here alone.
_MAX_OP_PAYLOAD_DEPTH = 64
_MAX_OP_COLLECTION_ENTRIES = 4096
_MAX_OP_COST = 262_144

# The fourth bound in that same `src/limits.ts` block (`MAX_OPS_PER_BATCH`, also
# 1024 at 221b2b2e470c79afaface24b1edcb53cdafc8922), and the only one that is
# about the BATCH rather than about one op's payload. CMP checks it in `applyOps`
# before any op is processed (`applier.ts`, `batch of N ops exceeds the 1024-op
# limit; rejected before any op was processed`) and again in `inspectOps`, so a
# longer batch is refused WHOLE — not truncated, and not partially applied.
#
# Without a counterpart here, comfy-cli happily builds and hands out a batch of
# any length, and the refusal lands on the shared package after comfy-cli has
# already written the document (`apply_specs`) or already told a caller the batch
# is the legal translation of its graph (`replace_ops`). That is the same
# mint-then-refuse shape the three payload bounds above exist to close, one level
# up. Mirror it, never widen it here alone.
_MAX_OPS_PER_BATCH = 1024

#: Any surrogate code point in a Python ``str`` is a LONE surrogate — astral
#: characters are single code points there — so matching the whole block is
#: enough to find the ones that cannot be UTF-8 encoded.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _es_number(value: float) -> str:
    """Render a float exactly as ECMAScript ``Number::toString`` does.

    The canonical form has to be byte-identical on both sides of the wire, and
    the counterpart implementation (comfy-multi-player schema Amendment A8)
    builds it with ``JSON.stringify``. Python's own float repr disagrees with
    that on three shapes a FLOAT widget produces constantly — an integral float
    (``20.0`` vs ``20``), negative zero (``-0.0`` vs ``0``) and an exponent
    (``1e-07`` vs ``1e-7``) — so digesting Python's spelling would reject an
    identical op that had merely been relayed through JS as ``op_id_reuse``, and
    no float payload would ever digest the same on the two sides.

    ``repr`` is still the input: it is the shortest round-tripping decimal, the
    same digit string ECMAScript's algorithm starts from. Only the rendering of
    that digit string differs, and this reimplements it: the ECMAScript
    ``Number::toString`` algorithm, including its ``k``/``n``/``s`` case
    analysis for when to use fixed versus exponential notation.
    """
    if value == 0:  # also folds -0.0, which ECMAScript renders as "0"
        return "0"
    if value < 0:
        return "-" + _es_number(-value)
    _, raw_digits, exponent = Decimal(repr(value)).as_tuple()
    digits = list(raw_digits)
    # ECMAScript picks the `s` that is NOT divisible by 10, so trailing zeros
    # move into the exponent instead of into the digit string.
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    s = "".join(str(d) for d in digits)
    k = len(s)
    n = exponent + k
    if k <= n <= 21:
        return s + "0" * (n - k)
    if 0 < n <= 21:
        return f"{s[:n]}.{s[n:]}"
    if -6 < n <= 0:
        return "0." + "0" * -n + s
    e = n - 1
    mantissa = s if k == 1 else f"{s[0]}.{s[1:]}"
    return f"{mantissa}e{'+' if e >= 0 else '-'}{abs(e)}"


#: ECMAScript holds an integer exactly only up to here. JSON has no integer type
#: on the other side of the wire — `JSON.parse` reads every numeric literal as an
#: IEEE-754 double, and comfy-multi-player's canonicalizer refuses a `BigInt`
#: payload outright (`applier.ts`: `rejectBigIntPayload`) — so past this bound the
#: value ARRIVES there rounded and `Number::toString` spells the rounded number.
_ES_EXACT_INT = 2**53


def _es_int(value: int) -> str:
    """Render one ``int`` as ECMAScript renders the number ``JSON.parse`` makes
    of the same literal.

    Inside ``_ES_EXACT_INT`` the two spellings already agree, so the exact digits
    are kept. Outside it they do not, and the disagreement is not cosmetic: a
    seed at a FLOAT/INT widget's ``0xffffffffffffffff`` maximum renders
    ``18446744073709551615`` here and ``18446744073709552000`` after a relay
    through JS, and ``10**21`` renders as ``1e+21`` there — so an IDENTICAL op
    echoed back through the shared package digests differently and is refused as
    ``op_id_reuse``. That is the failure :func:`_es_number` exists to prevent,
    one type over, which is why the rendering goes through the same double path.
    """
    if -_ES_EXACT_INT <= value <= _ES_EXACT_INT:
        return str(value)
    try:
        as_double = float(value)
    except OverflowError:
        # Past the double range `JSON.parse` yields Infinity, which
        # `JSON.stringify` renders as `null` — the same spelling the non-finite
        # float branch below uses.
        return "null"
    return _es_number(as_double)


def _canonical_string(value: str) -> str:
    """One JSON string literal, escaped the way ``JSON.stringify`` escapes it.

    ``json.dumps`` already escapes exactly the code points ``JSON.stringify``
    does, so the two agree on every well-formed string. They disagree on a lone
    surrogate — which ``json.loads('"\\ud800"')`` happily produces: ES2019
    well-formed stringify emits it as a ``\\udXXX`` escape, Python emits it raw.
    A raw surrogate cannot be UTF-8 encoded at all, so leaving it would make the
    digest die with a bare ``UnicodeEncodeError`` outside the ``malformed_op:``
    contract callers classify errors by. Escaping it both matches ECMAScript and
    keeps the encode in :func:`_op_digest` total.
    """
    literal = json.dumps(value, ensure_ascii=False)
    if _LONE_SURROGATE.search(literal):
        literal = _LONE_SURROGATE.sub(lambda m: f"\\u{ord(m.group()):04x}", literal)
    return literal


def _canonical_key(key: Any) -> str:
    """An object key as its string form, matching ECMAScript property coercion."""
    if isinstance(key, str):
        return key
    if isinstance(key, bool):  # before int: bool is an int subclass
        return "true" if key else "false"
    if isinstance(key, int):
        if -_ES_EXACT_INT <= key <= _ES_EXACT_INT:
            return str(key)
        # Past the exact range the property name is coerced from the DOUBLE
        # `JSON.parse` produced, so fall through to the float path below rather
        # than spelling out digits no JS object key would ever carry. Note the
        # Infinity spelling there, not `_es_int`'s `null`: a KEY is coerced with
        # `String()`, not rendered by `JSON.stringify`.
        try:
            key = float(key)
        except OverflowError:
            key = math.inf if key > 0 else -math.inf
    if isinstance(key, float):
        if math.isnan(key):
            return "NaN"
        if math.isinf(key):
            return "Infinity" if key > 0 else "-Infinity"
        return _es_number(key)
    if key is None:
        return "null"
    raise ValueError(f"malformed_op: object key of type {type(key).__name__} is not canonical JSON")


def _charge(budget: list[int], units: int) -> None:
    """Charge ``units`` against the cost budget and refuse AT the charge.

    Checking only at the end of :func:`_canonical_value` left the bound not
    actually bounding the work: a string is charged by length and then handed to
    ``_canonical_string``, which runs ``json.dumps`` plus a surrogate scan over
    the whole thing and allocates up to ~6x its size for control-heavy input, so
    an oversized payload was fully rendered before being refused. The shared
    package has the same property for the same reason — ``opBoundsRefusal`` walks
    and charges the payload BEFORE ``normalize`` renders anything — and the
    refusal is unchanged either way, because the budget only ever grows.
    """
    budget[0] += units
    if budget[0] > _MAX_OP_COST:
        raise ValueError(f"malformed_op: payload exceeds the {_MAX_OP_COST}-unit cost budget")


def _canonical_value(value: Any, depth: int, budget: list[int]) -> str:
    if depth > _MAX_OP_PAYLOAD_DEPTH:
        raise ValueError(f"payload_too_deep: op payload nests deeper than {_MAX_OP_PAYLOAD_DEPTH} levels")
    _charge(budget, 1)
    if value is None:
        _charge(budget, 8)
        rendered = "null"
    elif isinstance(value, bool):  # before int: bool is an int subclass
        _charge(budget, 8)
        rendered = "true" if value else "false"
    elif isinstance(value, int):
        # Still a flat 8, deliberately: the cost model is mirrored from the
        # shared package ("8 per numeric/leaf", `src/limits.ts`), so charging a
        # huge int by its digit count would refuse a payload CMP accepts.
        _charge(budget, 8)
        rendered = _es_int(value)
    elif isinstance(value, float):
        _charge(budget, 8)
        # ``JSON.stringify`` renders every non-finite number as ``null``, so
        # doing the same is what makes the two canonical forms agree. It also
        # un-breaks overwriting a widget whose CURRENT value is NaN/Infinity
        # (Python's ``json.load`` accepts both, and the op captures it in
        # ``old``), which the previous ``allow_nan=False`` rejected outright.
        rendered = _es_number(value) if math.isfinite(value) else "null"
    elif isinstance(value, str):
        _charge(budget, len(value))
        rendered = _canonical_string(value)
    elif isinstance(value, dict):
        if len(value) > _MAX_OP_COLLECTION_ENTRIES:
            raise ValueError(f"malformed_op: object exceeds {_MAX_OP_COLLECTION_ENTRIES} entries")
        _charge(budget, 4)
        members = []
        # Coercion is not injective: `1` and `"1"`, `True` and `"true"`, `None`
        # and `"null"` are distinct Python keys that name the same JS property.
        # Emitting both produces an object literal no JS object can hold, and
        # because `members.sort` is stable the digest of such a dict then depends
        # on INSERTION order — so the canonical form would not be canonical.
        # Only a programmatically built op can reach it (parsed JSON always has
        # `str` keys), which is why it is refused rather than silently merged:
        # there is no payload here whose intent a merge would preserve.
        coerced: dict[str, Any] = {}
        for key in value:
            name = _canonical_key(key)
            _charge(budget, len(name))
            if name in coerced:
                raise ValueError(
                    f"malformed_op: object keys {coerced[name]!r} and {key!r} both canonicalize to {name!r}"
                )
            coerced[name] = key
            members.append((name, value[key]))
        # Unicode code point order at every depth: Python sorts `str` that way.
        members.sort(key=lambda member: member[0])
        rendered = (
            "{" + ",".join(f"{_canonical_string(n)}:{_canonical_value(v, depth + 1, budget)}" for n, v in members) + "}"
        )
    elif isinstance(value, list | tuple):
        if len(value) > _MAX_OP_COLLECTION_ENTRIES:
            raise ValueError(f"malformed_op: array exceeds {_MAX_OP_COLLECTION_ENTRIES} entries")
        _charge(budget, 4)
        rendered = "[" + ",".join(_canonical_value(child, depth + 1, budget) for child in value) + "]"
    else:
        raise ValueError(f"malformed_op: op payload is not canonical JSON: {type(value).__name__} is not serializable")
    return rendered


def _canonical_op(op: dict) -> str:
    """Compact JSON over the whole envelope: keys sorted by Unicode code point
    at every depth, array order preserved, numbers rendered as ECMAScript
    renders them so the digest matches the CMP A8 counterpart's."""
    return _canonical_value(op, 0, [0])


def _op_digest(op: dict) -> str:
    return hashlib.sha256(_canonical_op(op).encode("utf-8")).hexdigest()


def _applied_digest(op: dict) -> str | None:
    """The digest :func:`apply_op` would have recorded for ``op``, or ``None``
    when the payload is not canonical, so nothing recorded one."""
    try:
        return _op_digest(op)
    except ValueError:
        return None


def _rebind_op_digest(workflow: dict, op: dict, applied: str | None) -> None:
    """Re-bind ``op_id`` to the digest of the *enriched* envelope.

    ``_set_widget_impl`` finishes a promoted / legacy-primitive op AFTER
    :func:`apply_op` returns — the host's materialized ``host_widgets_values``
    can only be read back out of the document the write produced — so the ledger
    otherwise holds the pre-enrichment digest while the caller broadcasts the
    enriched payload, and a redelivery of what was actually sent is rejected as
    ``op_id_reuse``.

    Nothing happens in the two cases where correcting it would be wrong:

    * the op was DEFERRED, or was a duplicate, so the ledger entry either does
      not exist or belongs to a different payload. Detected by comparing against
      the digest ``apply_op`` actually wrote for *this* call rather than by
      trusting the key's presence.
    * the enriched envelope is not canonical. ``host_widgets_values`` comes out
      of the document, so it can carry a NaN/Infinity, a lone surrogate or a
      volume the op payload never did. The document is ALREADY written here, so
      raising would report failure for an op that was applied: the caller never
      gets it back to broadcast and ``set_widget``'s ``ValueError`` fallback can
      attempt a second write. The pre-enrichment digest stays instead, and a
      redelivery of the uncanonical envelope is refused in :func:`apply_op`'s
      duplicate branch — before it can mutate anything.
    """
    if applied is None:
        return
    digests = workflow.get("_applied_op_digests")
    if not isinstance(digests, dict) or digests.get(op["op_id"]) != applied:
        return
    enriched = _applied_digest(op)
    if enriched is not None:
        digests[op["op_id"]] = enriched


def mint_id() -> int:
    """A leaderless, random, int-typed identity for a node or link."""
    return _ID_FLOOR | random.getrandbits(52)


_last_op_clock = 0
_op_clock_lock = threading.Lock()


def _new_op_id() -> str:
    """32 lowercase hex chars (§8.2): a nanosecond clock that never repeats or
    goes backwards in this process, then 64 random bits for uniqueness. Every op
    in an ``apply_specs`` batch shares one stamp, so ``op_id`` is what breaks the
    tie; minting it in increasing order makes the later spec win."""
    global _last_op_clock
    with _op_clock_lock:
        clock = _last_op_clock = max(time.time_ns(), _last_op_clock + 1)
    return f"{clock:016x}{secrets.token_hex(8)}"


def _new_op(kind: str, actor: str, base_version: int, **fields: Any) -> dict[str, Any]:
    return {
        "op": kind,
        "op_id": _new_op_id(),
        "actor": actor,
        "base_version": base_version,
        "stamp": [base_version, actor],
        **fields,
    }


# ---------------------------------------------------------------------------
# The frozen op vocabulary — the normative contract is docs/op-vocabulary-v1.md;
# these constants are its machine-readable projection, and
# tests/comfy_cli/test_op_vocabulary_contract.py pins doc == constants == the
# dispatch tables in apply_op / apply_specs. Amend the doc (versioned amendment
# section) before touching any of the three.
# ---------------------------------------------------------------------------

#: Every op kind in the v1 vocabulary, including defined-but-deferred kinds.
#: ``set_node_field`` (amendment v1.6) is PROPOSED, not yet ratified — see
#: docs/op-vocabulary-v1.md §1.8 for its status.
FROZEN_OPS: tuple[str, ...] = (
    "add_node",
    "connect",
    "disconnect",
    "set_widget",
    "set_node_field",
    "delete_node",
    "clear",
    "reset_doc",
    "define_subgraph",
    "insert_workflow",
)

#: The node fields ``set_node_field`` may write, as a CLOSED set (§1.8).
#: Everything outside it either has an op of its own (``widgets_values`` is
#: ``set_widget``'s; ``inputs``/``outputs`` belong to ``connect``) or is node
#: identity (``id``, ``type``) that only ``add_node``/``delete_node`` may move.
#: ``flags`` as a whole is excluded too: a whole-object write would reintroduce
#: the clobber this op exists to avoid, so each flag is its own register.
WRITABLE_NODE_FIELDS: tuple[str, ...] = ("title", "mode", "flags.collapsed", "flags.pinned")

#: Kinds frozen in the contract whose replay is not implemented in the CLI.
#: ``define_subgraph`` and ``insert_workflow`` are emitted for cmp to validate
#: and apply; the CLI must keep rejecting local replay to preserve that
#: ownership boundary.
DEFERRED_OPS: tuple[str, ...] = ("define_subgraph", "insert_workflow")

#: Kinds a batch (``apply_specs``) dispatches. ``clear`` and ``reset_doc`` are
#: standalone-only: they rewrite the whole document, so they never ride inside
#: an atomic batch.
BATCHABLE_OPS: tuple[str, ...] = (
    "add_node",
    "connect",
    "disconnect",
    "set_widget",
    "set_node_field",
    "delete_node",
    "define_subgraph",
)

#: Per-kind rendering for :class:`NotBatchableError` — the registered error code
#: and the standalone command that DOES do the job. One entry per frozen kind
#: outside ``BATCHABLE_OPS``; the contract test pins that correspondence.
_NOT_BATCHABLE: dict[str, dict[str, str]] = {
    "clear": {
        "code": "workflow_clear_not_batchable",
        "command": "comfy workflow clear <file>",
        "does": "wipes the whole graph",
    },
    "reset_doc": {
        "code": "workflow_reset_doc_not_batchable",
        "command": "comfy workflow reset-doc <file> --confirm",
        "does": "resets the whole document to the empty baseline and erases its replay history",
    },
    "insert_workflow": {
        "code": "workflow_insert_workflow_not_batchable",
        "command": "comfy workflow insert-workflow <file> <template>",
        "does": "inserts a complete workflow in one transaction",
    },
}


class NotBatchableError(ValueError):
    """A frozen op kind that is standalone-only was submitted inside a batch.

    The command layer renders this with the registered ``code``/``hint`` below
    (see ``comfy_cli/error_codes.py``) instead of the generic
    ``workflow_edit_invalid``, so a caller learns the exact standalone command
    to run rather than re-trying the batch.

    ``code``/``hint`` are per-kind INSTANCE attributes; the class attributes are
    the ``clear`` values, kept so existing callers that read
    ``NotBatchableError.code`` off the class still resolve.
    """

    code = "workflow_clear_not_batchable"
    hint = "run the standalone `comfy workflow clear <file>` first, then apply the remaining ops as a batch"

    def __init__(self, index: int, kind: str = "clear"):
        entry = _NOT_BATCHABLE.get(kind, _NOT_BATCHABLE["clear"])
        command = entry["command"]
        self.code = entry["code"]
        self.kind = kind
        self.spec_index = index
        self.spec_op = kind
        self.applied_count = 0
        self.hint = f"run the standalone `{command}` first, then apply the remaining ops as a batch"
        super().__init__(
            f"spec #{index}: `{kind}` {entry['does']} and is standalone-only (op-vocabulary-v1: "
            "batchable = no) — it never rides inside a batch. No changes were applied — the batch was "
            f"discarded. Run `{command}` as its own command, then apply the remaining ops."
        )


# Node types that live only in the UI graph and never reach the API — the
# frontend's isVirtualNode set. Duplicated rather than imported to keep
# workflow_ops import-free of the converter; keep both sources in sync.
UI_ONLY_NODE_TYPES = frozenset({"Note", "MarkdownNote", "PrimitiveNode", "GetNode", "SetNode", "Reroute"})

# The annotation subset of UI_ONLY_NODE_TYPES. The catalog has no schema for
# them, so set-widget cannot address their text by name. The doc host
# round-trips their positional widgets_values opaquely.
NOTE_NODE_TYPES = frozenset({"Note", "MarkdownNote"})


def note_insert_hint(class_type: str) -> str:
    """How to put a ``Note``/``MarkdownNote`` with text on the canvas: the one
    route that works, with a payload `workflow insert-workflow` accepts."""
    example = json.dumps(
        {"nodes": [{"id": 1, "type": class_type, "pos": [0, 0], "size": [300, 120], "widgets_values": ["<text>"]}]}
    )
    return (
        f"a {class_type} is added with an insert_workflow op, not add-node: "
        f"echo '{example}' | comfy workflow insert-workflow <workflow.json> - "
        "(the template is a file path or `-` for stdin), then apply the emitted op to the source workflow — "
        "insert-workflow only emits it. Every node needs an `id`; the note's text is widgets_values[0]"
    )


class NoteTextNotWritable(ValueError):
    """set_widget addressed a Note/MarkdownNote. Its text has no catalog schema
    and the doc host stores it opaquely, so no name-addressed write can land;
    ``hint`` names the route that does (delete + insert a replacement)."""

    def __init__(self, node_id: Any, class_type: str, widget: str, *, interior: bool = False):
        super().__init__(
            f"{node_id} is a {class_type}: it has no named widgets; its text is not a widget set-widget can write "
            f"(a note has no catalog schema, so {widget!r} has no widget position to address)"
        )
        #: The note's resolved address — for a top-level note, the exact id
        #: delete_node accepts (not the spelling the caller typed).
        self.node_id = node_id
        if interior:
            # insert_workflow only adds at the root, so even where delete_node
            # can remove an interior note there is no command route to replace it.
            self.hint = (
                f"{node_id} is a note inside a subgraph definition: no command can insert a replacement inside "
                "a subgraph, so its text can only be changed in the ComfyUI editor"
            )
        else:
            self.hint = (
                f"to change a note's text, delete node {node_id} and insert a replacement — "
                + note_insert_hint(class_type)
            )


# The subset of UI_ONLY_NODE_TYPES that add_node CAN mint (op-vocabulary-v1 §18,
# Amendment v1.9). Note/MarkdownNote are pure annotation: no sockets, one
# positional multiline `text` widget, no backend class. Every downstream replica
# (multi-player applier, frontend follower) already round-trips them; the
# catalog check here was the only thing refusing an agent's "add a note". The
# remaining four carry data flow the API converter resolves specially, so they
# stay refused. Sourced from layout so the batch planner sizes them identically.
AUTHORABLE_VIRTUAL_NODE_TYPES = layout.AUTHORABLE_VIRTUAL_NODE_TYPES
if not AUTHORABLE_VIRTUAL_NODE_TYPES <= UI_ONLY_NODE_TYPES:
    # Not `assert`: this must hold under `python -O` too, because an authorable
    # type outside the UI-only set would be minted AND lowered into the API prompt.
    raise RuntimeError(
        f"AUTHORABLE_VIRTUAL_NODE_TYPES must be a subset of UI_ONLY_NODE_TYPES; "
        f"extra: {sorted(AUTHORABLE_VIRTUAL_NODE_TYPES - UI_ONLY_NODE_TYPES)}"
    )

# A subgraph INSTANCE's node `type` is the UUID id of its definition, and
# `ls-nodes` prints that verbatim. ``add_node`` can reuse that id only when the
# current workflow contains both the definition and an instance to copy.
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


class UnknownNodeType(ValueError):
    """add_node was given a class_type the catalog does not have.

    Carries the machine-readable detail the command layer needs to emit the same
    envelope `nodes show` does (code=node_not_found + details.close_matches), so
    a caller can self-correct in one retry. Before this, add-node emitted a bare
    workflow_edit_invalid with a hint pointing at `comfy nodes types` — which
    lists CONNECTION types, not class_types.
    """

    def __init__(
        self,
        class_type: str,
        *,
        close_matches: list[str] | None = None,
        ui_only: bool = False,
        subgraph_id: bool = False,
    ):
        self.class_type = class_type
        self.close_matches = close_matches or []
        self.ui_only = ui_only
        self.subgraph_id = subgraph_id
        if ui_only:
            msg = (
                f"{class_type!r} is a UI-only node (it exists in the editor graph but never reaches the API), "
                "so it cannot be added through this surface"
            )
        elif subgraph_id:
            msg = (
                f"{class_type!r} looks like a subgraph definition id, not a node class, but this workflow "
                "does not contain a matching definition and reusable instance"
            )
        else:
            msg = f"unknown node type {class_type!r}"
        super().__init__(msg)


class DeprecatedNodeType(ValueError):
    """add_node was given a class the catalog marks ``deprecated``.

    ``replacement`` is the live class with the same display name, when one
    exists (ComfyUI retires a node by suffixing its display name with
    "(DEPRECATED)" or "(Legacy)" and registering the successor under the
    bare name).
    """

    code = "node_deprecated"

    def __init__(self, class_type: str, *, replacement: str | None):
        self.class_type = class_type
        self.replacement = replacement
        use = f"use {replacement!r} instead" if replacement else "run `comfy nodes search <text>` for a live class"
        self.hint = (
            f'{use}; to add {class_type!r} anyway set "allow_deprecated": true on the add_node op '
            "(or pass --allow-deprecated to `comfy workflow add-node`)"
        )
        super().__init__(f"{class_type!r} is deprecated")


_DEPRECATED_DISPLAY_SUFFIX = re.compile(r"\s*\((?:deprecated|legacy)\)\s*$", re.I)
# A trailing "(…)" qualifier, e.g. the format in "Save Audio (FLAC)". Requires
# something before it, so a wholly parenthesised name is left alone.
_TRAILING_PARENTHETICAL = re.compile(r"(?<=\S)\s*\([^()]*\)\s*$")


def _display_base(name: str) -> str:
    """Display name with its trailing parenthetical qualifier removed.

    "Save Audio (FLAC)" -> "save audio". Only the LAST group goes, and only
    when something precedes it, so a wholly parenthesised name keeps its shape.
    """
    return _TRAILING_PARENTHETICAL.sub("", name).strip().lower()


def _deprecated_replacement(graph, m) -> str | None:
    want = _DEPRECATED_DISPLAY_SUFFIX.sub("", m.display_name).strip().lower()
    # A free node and a paid partner node can share a display name; never
    # answer a free class with one that bills credits (or vice versa).
    same_class = [n for n in graph.all_nodes() if not n.deprecated and n.is_api_node == m.is_api_node]
    for n in same_class:
        if n.display_name.strip().lower() == want:
            return n.id
    # THE BARE-NAME RULE DOES NOT HOLD FOR A FAMILY SPLIT BY A QUALIFIER.
    #
    # Retiring a node usually suffixes its display name and registers the
    # successor under the bare one (ImageBatch -> BatchImagesNode), which the
    # exact match above covers. Core's audio writers do not work that way:
    # they are "Save Audio (FLAC) (DEPRECATED)", "(MP3)" and "(Opus)", and the
    # successor is "Save Audio (Advanced)". Stripping "(DEPRECATED)" leaves
    # "save audio (flac)", which matches nothing, so the caller is told the
    # class is retired and not what to use instead. Measured in production
    # 2026-11-23: an agent was refused SaveAudio with `"replacement": null`.
    #
    # So fall back to the name before the qualifier — under four conditions,
    # because "the only live class sharing a base display name" is not by itself
    # a successor and a wrong `replacement` is worse than none. Callers
    # substitute this id directly.
    #
    # 1. The retirement marker was actually REMOVED from this class's name. A
    #    class flagged `deprecated: true` but merely NAMED `Foo (Variant A)`
    #    leaves `want` untouched, so there is no retirement rename to follow and
    #    `Foo (Variant B)` must not be offered.
    # 2. A qualifier remains after it, so there is a family to fall back within.
    # 3. The candidate is in the same pack and category — a same-base name in
    #    another pack, or another part of the tree, is a coincidence.
    # 4. The candidate is not itself marked retired BY NAME. `same_class`
    #    filters on the `deprecated` FLAG, so a live-flagged `Save Audio
    #    (Legacy)` would otherwise either be offered as the successor or tie
    #    with `Save Audio (Advanced)` and hide it behind the uniqueness check.
    #
    # Then it answers only when exactly one candidate qualifies. A tie stays
    # None rather than becoming a guess.
    if want == m.display_name.strip().lower():
        return None
    base = _display_base(want)
    if not base or base == want:
        return None
    matches = {
        n.id
        for n in same_class
        if n.pack == m.pack
        and n.category == m.category
        and not _DEPRECATED_DISPLAY_SUFFIX.search(n.display_name)
        and _display_base(n.display_name) == base
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _find(workflow: dict, node_id: Any) -> dict | None:
    for n in workflow.get("nodes") or []:
        if isinstance(n, dict) and n.get("id") == node_id:
            return n
    return None


def _require(workflow: dict, node_id: Any) -> dict:
    n = _find(workflow, node_id)
    if n is None:
        raise ValueError(f"node {node_id} not found in workflow")
    return n


def _available_nodes_hint(workflow: dict, *, limit: int = 12) -> str:
    """Compact ``id (type)`` list of nodes that DO exist — to correct a
    mistargeted node id."""
    out: list[str] = []
    for n in workflow.get("nodes") or []:
        if isinstance(n, dict) and n.get("id") is not None:
            out.append(f"{n.get('id')} ({n.get('type', '?')})")
            if len(out) >= limit:
                out.append("…")
                break
    return ", ".join(out)


def _slot_types(t: Any) -> set[str]:
    """Split a slot type into the set of types it accepts.

    ComfyUI expresses a multi-type input as a COMMA-SEPARATED UNION, e.g.
    ``MESH,FILE_3D_GLB,FILE_3D_GLTF,...`` on a 3D importer's ``mesh`` input.
    """
    return {p.strip() for p in str(t or "").split(",") if p.strip()}


_COMBO_SOCKET_SOURCE_TYPES = frozenset({"STRING", "INT", "FLOAT"})


def _input_accepts(link_type: Any, input_entry: dict) -> bool:
    """Whether an output of ``link_type`` may drive ``input_entry``.

    A COMBO widget socket also takes a scalar: that is how a computed file name
    or option reaches a combo, and a combo's options can be numbers.
    """
    dst_type = input_entry.get("type")
    if dst_type == "COMBO" and input_entry.get("widget") and link_type in _COMBO_SOCKET_SOURCE_TYPES:
        return True
    return _types_compatible(link_type, dst_type)


def _types_compatible(link_type: Any, dst_type: Any) -> bool:
    """Whether an output of ``link_type`` may drive an input of ``dst_type``.

    Compatible when the two type sets INTERSECT, not when their raw strings are
    equal: comparing whole strings refused a ``FILE_3D_GLB`` output from an input
    declaring ``MESH,FILE_3D_GLB,...`` even though it explicitly accepts it.
    Each such connect/apply_ops refusal was a correct edit being rejected — and
    the error names the source type inside the accepted list, so a caller saw
    its own type listed and retried the identical call.

    Intersection (not substring) matters: ``FILE_3D_GL`` must NOT satisfy an input
    accepting only ``FILE_3D_GLTF``/``FILE_3D_GLB``. An unknown type on either
    side, or a ``*`` wildcard, stays permissive as before.
    """
    src, dst = _slot_types(link_type), _slot_types(dst_type)
    if not src or not dst:
        return True
    # A V3 match-type port takes the type of whatever is wired to it, so it is
    # a wildcard on either end — the validator has always read it that way.
    # This gate knew only "*", so no node with a match-type socket could be
    # wired in either direction (ResizeImageMaskNode, ComfySwitchNode).
    if any(is_wildcard_type(t) for t in src | dst):
        return True
    return bool(src & dst)


def _enrich_resolution_error(e: ValueError, workflow: dict, graph, *, widget: Any = None) -> ValueError:
    """Turn a *not-found* edit error into an actionable one.

    An LLM editing a graph tends to rebuild an identifier from memory instead of
    copying it from ``comfy workflow slots`` — and a wrong id often lands on a
    real *sibling* (e.g. ``285/288.vae_name`` hits a CLIPLoader when the VAELoader
    is ``285/29``), so the edit fails or, worse, silently mis-targets. When the
    widget name is known we scan the workflow for the address that actually
    carries it; otherwise we list the node ids that exist. Shape/enum/type
    errors (the target resolved fine) pass through unchanged.
    """
    msg = str(e)
    if "not found" not in msg:
        return e
    if widget:
        from comfy_cli.cql.engine import _suggest_slots_for_input

        addrs = _suggest_slots_for_input(workflow, str(widget), graph)
        if addrs:
            return ValueError(
                f"{msg}. Did you mean: {'; '.join(addrs)}? "
                "Copy the address verbatim from `comfy workflow slots` — never rebuild it."
            )
    nodes_hint = _available_nodes_hint(workflow)
    if nodes_hint:
        return ValueError(
            f"{msg}. Nodes in this workflow: {nodes_hint}. "
            "Use an id from `comfy workflow slots` / `ls-nodes` — never rebuild it."
        )
    return e


# Both enrichment forms above append their hint at the END of the message, so
# truncating from the first marker strips the whole (now-stale) clause.
_MIDBATCH_HINT_RE = re.compile(r"\.\s*(?:Nodes in this workflow:|Did you mean:).*\Z", re.S)


def _rehint_discarded_batch(e: Exception, pre_batch_hint: str) -> ValueError:
    """Re-render a batch failure's identifier hint against the PRE-batch graph.

    ``apply_specs`` threads an accumulating ``workflow`` through the batch, so by
    the time spec #N fails that dict already holds the nodes added by specs
    #0..N-1, and :func:`_enrich_resolution_error` renders its "Nodes in this
    workflow" / "Did you mean" inventory from it. Every caller then discards that
    graph — ``apply`` is atomic, ``foreach`` drops the failing param-set — so the
    ids in the hint are fictional the moment the command returns.

    The hint is phrased as an instruction ("Use an id from ... never rebuild
    it"), so a model reasonably treats those ids as authoritative and addresses
    them next. A "node <id> not found in workflow" edit failure then follows,
    on an id that only an earlier FAILED batch ever advertised; a caller could
    spend several consecutive connects on ids that never existed.

    So: strip the mid-batch inventory, restate it from the graph as it actually
    stands, and say plainly that nothing was applied.
    """
    # The regex eats the separator before the stripped clause, so re-punctuate
    # rather than emit "inputs: ['images'] No changes were applied".
    msg = _MIDBATCH_HINT_RE.sub("", str(e)).rstrip().rstrip(".")
    suffix = ". No changes were applied — the batch was discarded."
    if pre_batch_hint:
        suffix += (
            f" The workflow still contains: {pre_batch_hint}. "
            "Any node id minted by this batch is gone; re-read ids with "
            "`comfy workflow slots` / `ls-nodes` before addressing nodes."
        )
    rendered = msg + suffix
    if isinstance(e, FatalFindingError):
        # Preserve the catalog finding across the atomic-batch re-hint. The
        # command layer can then emit its stable code and operand evidence
        # instead of flattening an actionable refusal into
        # ``workflow_edit_invalid``. Keep the re-hinted message because any
        # ids created earlier in this failed batch no longer exist.
        finding = dict(e.finding)
        finding["message"] = rendered
        return FatalFindingError(finding, class_type=e.class_type, input_name=e.input_name)
    return ValueError(rendered)


def _find_by_str(workflow: dict, node_id: Any) -> dict | None:
    """Locate a node comparing ids as strings — subgraph op paths carry string
    ids while top-level node ids are ints."""
    s = str(node_id)
    for n in workflow.get("nodes") or []:
        if isinstance(n, dict) and str(n.get("id", "")) == s:
            return n
    return None


def _stamp_key(op: dict) -> list:
    """A total causal order for last-writer-wins: higher ``base_version`` wins,
    ties broken by ``actor`` then the unique ``op_id`` (so no two distinct ops
    ever compare equal)."""
    stamp = op.get("stamp") or [op.get("base_version", 0), op.get("actor", "")]
    return [stamp[0], stamp[1], op["op_id"]]


def _lww_gate(workflow: dict, op: dict) -> bool:
    """True iff this op's write should apply under last-writer-wins. A write to a
    target already claimed by a higher-or-equal stamp is dropped, making the
    surviving value independent of apply order.

    Gated targets (``_write_target``): ``set_widget``'s ``("widget", …)``, the
    connect-embedded ``inputcount`` bump that shares a connect's stamp (§8.4),
    and — since amendment v1.2 — a concrete connect's ``("input", to_node,
    to_slot)``. The register store is still spelled ``_widget_stamps`` for
    on-the-wire compatibility with documents written before v1.2; it holds every
    gated target, not just widgets."""
    prior = workflow.get("_widget_stamps", {}).get(json.dumps(_write_target(op), default=str))
    return prior is None or _stamp_key(op) > list(prior)


def _lww_commit(workflow: dict, op: dict) -> None:
    """Record this op's stamp as the winner for its target."""
    workflow.setdefault("_widget_stamps", {})[json.dumps(_write_target(op), default=str)] = _stamp_key(op)


def _autogrow_group_port(graph, node: dict, base: str):
    """The schema :class:`~comfy_cli.cql.engine.Port` for autogrow group
    ``base`` on ``node`` — a top-level group (``BatchImagesNode.images``) or
    one nested under the option ``node`` currently selects at a dynamic combo
    (``MinimaxHailuo03ReferenceNode`` → ``model.reference_images``). The
    selection is read from the node's own ``widgets_values`` the same way
    ``set-widget`` indexes them, so a node switched to an option without the
    group stops resolving it. None when ``graph`` is unavailable, the class
    isn't in the catalog (offline edit), or no such group exists."""
    if graph is None:
        return None
    from comfy_cli.cql import engine as _engine

    node_type = node.get("type", "")
    values = _engine._widgets_as_positional(node.get("widgets_values"), graph, node_type)
    for port in graph.autogrow_groups(node_type, values):
        if port.name == base:
            return port
    return None


def _autogrow_template(graph, node: dict, base: str) -> dict | None:
    """The schema-declared element-naming template for the ``base`` autogrow
    group on ``node`` (see :func:`_autogrow_group_port` and
    ``cql.engine.Port.autogrow_template``). None when the schema is
    unavailable or carries no template — callers then fall back to the
    historical pluralization heuristic in :func:`_autogrow_elem_name`."""
    port = _autogrow_group_port(graph, node, base)
    return None if port is None else port.autogrow_template


def _autogrow_elem_name(base: str, n: int, template: dict | None) -> str:
    """The 0-based Nth autogrow element name for ``base``. Comes from the node
    schema when known — ``template["names"][N]`` verbatim (overflow past the
    list keeps growing as ``f"{names[-1]}{n}"``), else ``f"{prefix}{n}"`` —
    falling back to the historical ``{base[:-1]}{n}`` pluralization guess only
    when ``template`` is None (schema unavailable: offline edit, catalog miss)."""
    if template:
        names = template.get("names")
        if names:
            return names[n] if n < len(names) else f"{names[-1]}{n}"
        prefix = template.get("prefix")
        if prefix:
            return f"{prefix}{n}"
    stem = base[:-1] if base.endswith("s") else base
    return f"{stem}{n}"


def _first_free_autogrow_index(taken: set, base: str, template: dict | None) -> int:
    """The lowest N whose ``{base}.{elem(N)}`` name is not already present.

    Both autogrow namers used to seed N from ``len(inputs starting with base.)``,
    which is only correct when the existing slots are a complete, gapless,
    schema-conforming run. Legacy workflows routinely aren't:

    * a gap (``images.image0`` + ``images.image2``) counts 2 and mints a SECOND
      ``images.image2``, clobbering a wired slot;
    * a non-conforming sibling (``images.foo``) counts 1 and skips
      ``images.image0`` entirely.

    Counting names we'd actually mint — rather than inputs that merely share the
    prefix — is immune to both, and keeps the server's sequential convention by
    filling the lowest free slot.
    """
    n = 0
    while f"{base}.{_autogrow_elem_name(base, n, template)}" in taken:
        n += 1
    return n


def _next_autogrow_name(ins: list, requested: str, template: dict | None = None) -> str:
    """A free autogrow slot name. Prefer the op's requested name; if a concurrent
    connect already took it, grow the next sequential schema-derived slot (see
    :func:`_autogrow_elem_name`) so no slot is ever clobbered (the server
    convention stays sequential)."""
    taken = {i.get("name") for i in ins}
    if requested not in taken:
        return requested
    base = _autogrow_base(requested)
    n = _first_free_autogrow_index(taken, base, template)
    return f"{base}.{_autogrow_elem_name(base, n, template)}"


def _autogrow_base(slot_name: str) -> str:
    """The group a grown slot name belongs to: everything before the LAST
    dot. Element names never contain a dot, but a group nested under a
    dynamic combo does (``model.images.image_1`` → ``model.images``), so
    splitting on the first dot would name the combo, not the group."""
    return slot_name.rsplit(".", 1)[0]


def _next_inputcount_name(ins: list, requested: str) -> str:
    """A free ``inputcount``-family slot name (bare ``{elem}_N``, NOT the
    dotted ``base.elemN`` autogrow shape). Prefers the op's requested
    (mint-time-planned) name; if a concurrent connect already claimed it,
    grows the next free bare key instead. Bare keys are this family's actual
    wire address (see :func:`_inputcount_family_match`), so collision
    resolution must stay bare too — reusing :func:`_next_autogrow_name` here
    would mint a dotted name (``image_3.image_30``) the server can't map."""
    taken = {i.get("name") for i in ins}
    if requested not in taken:
        return requested
    elem, _, n_str = requested.rpartition("_")
    n = int(n_str) if n_str.isdigit() else 1
    name = f"{elem}_{n}"
    while name in taken:
        n += 1
        name = f"{elem}_{n}"
    return name


# ---------------------------------------------------------------------------
# primitives — each returns (workflow, op); the op is applied via apply_op so
# apply(base, op) == primitive(base) holds by construction (P1 fidelity).
# ---------------------------------------------------------------------------


# Litegraph node modes: 0 always, 1 on-event, 2 never (mute), 3 on-trigger,
# 4 bypass. Mirrors workflow_to_api._MODE_MUTED/_MODE_BYPASS and the
# _MODE_LABELS table in workflow_edit's ls-nodes.
_VALID_NODE_MODES = frozenset({0, 1, 2, 3, 4})


_POS_STRING_RE = re.compile(r"\s*\[?\s*([^,\[\]]+?)\s*,\s*([^,\[\]]+?)\s*\]?\s*")


def _coerce_pos(pos: Any) -> Any:
    """Parse an ``"x,y"`` / ``"[x, y]"`` string position into two numbers.

    Agents send ``"at": "40,90"`` as often as ``[40, 90]``; refusing the string
    only made them re-send the batch verbatim with an array. The string has one
    reading, so it is parsed here — ints stay ints so the frozen op matches the
    array spelling. Anything else (other types, wrong arity, non-numbers)
    passes through untouched for the caller's "two finite numbers" check to
    reject.
    """
    if not isinstance(pos, str):
        return pos
    m = _POS_STRING_RE.fullmatch(pos)
    if m is None:
        return pos
    out: list[int | float] = []
    for part in m.groups():
        try:
            out.append(int(part))
        except ValueError:
            try:
                out.append(float(part))
            except ValueError:
                return pos
    return out


def _subgraph_definition_and_template(workflow: dict, definition_id: str) -> tuple[dict | None, dict | None]:
    """Resolve an exact definition id and its first top-level host instance.

    Older workflows may serialize a host's ``type`` as the definition name.
    The engine's definition index already owns that compatibility rule, so use
    object identity from the same resolver instead of duplicating an id-only
    comparison here.  The CLI input remains the exact definition id.
    """
    definitions = workflow.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    definition = next(
        (
            candidate
            for candidate in subgraphs or []
            if isinstance(candidate, dict) and candidate.get("id") == definition_id
        ),
        None,
    )
    if definition is None:
        return None, None
    from comfy_cli.cql import engine as _engine

    definitions_by_key = _engine._subgraph_defs_by_id(workflow)
    for node in workflow.get("nodes") or []:
        if isinstance(node, dict) and definitions_by_key.get(str(node.get("type", ""))) is definition:
            return definition, node
    return definition, None


def _reusable_subgraph_instance(workflow: dict, definition_id: str) -> dict | None:
    definition, template = _subgraph_definition_and_template(workflow, definition_id)
    if definition is None:
        return None
    if template is None:
        raise UnknownNodeType(definition_id, subgraph_id=True)
    return template


def _subgraph_instance_paths(workflow: dict, target: dict) -> list[list[str]]:
    """Every live path whose host resolves to ``target``, in document order.

    The paths ride in a reused-subgraph ``add_node`` op so conflict detection
    can identify a concurrent interior mutation without consulting mutable
    workflow state. Cyclic definitions are malformed but possible; record the
    cycle edge itself, then stop descending it.
    """
    from comfy_cli.cql import engine as _engine

    definitions_by_key = _engine._subgraph_defs_by_id(workflow)
    paths: list[list[str]] = []

    def walk(nodes: Any, prefix: list[str], ancestors: frozenset[int]) -> None:
        for node in nodes if isinstance(nodes, list) else []:
            if not isinstance(node, dict):
                continue
            definition = definitions_by_key.get(str(node.get("type", "")))
            if definition is None:
                continue
            path = [*prefix, str(node.get("id"))]
            if definition is target:
                paths.append(path)
            identity = id(definition)
            if identity not in ancestors:
                walk(definition.get("nodes"), path, ancestors | {identity})

    walk(workflow.get("nodes"), [], frozenset())
    return paths


def _copy_host_field(template: dict, name: str, expected: type | tuple[type, ...], default: Any) -> Any:
    value = template.get(name)
    if value is None:
        return copy.deepcopy(default)
    if not isinstance(value, expected):
        expected_names = (
            "/".join(item.__name__ for item in expected) if isinstance(expected, tuple) else expected.__name__
        )
        raise ValueError(f"reusable subgraph host field {name!r} must be {expected_names}, got {type(value).__name__}")
    return copy.deepcopy(value)


def _build_subgraph_instance(
    node_id: int,
    definition_id: str,
    template: dict,
    pos: list,
    size: list,
    *,
    title: str | None,
) -> dict:
    inputs = _copy_host_field(template, "inputs", list, [])
    outputs = _copy_host_field(template, "outputs", list, [])
    if any(not isinstance(item, dict) for item in inputs):
        raise ValueError("reusable subgraph host field 'inputs' must contain only objects")
    if any(not isinstance(item, dict) for item in outputs):
        raise ValueError("reusable subgraph host field 'outputs' must contain only objects")
    node = {
        "id": node_id,
        "type": definition_id,
        "pos": list(pos),
        "size": list(size),
        "flags": {},
        "order": 0,
        "mode": 0,
        "inputs": inputs,
        "outputs": outputs,
        "properties": _copy_host_field(template, "properties", dict, {}),
        "widgets_values": _copy_host_field(template, "widgets_values", (list, dict), []),
    }
    for item in node["inputs"]:
        if isinstance(item, dict):
            item["link"] = None
    for item in node["outputs"]:
        if isinstance(item, dict):
            item["links"] = []
    if "widgets_values_form" in template:
        node["widgets_values_form"] = _copy_host_field(template, "widgets_values_form", dict, {})
    if title is not None:
        node["title"] = title
    return node


def add_node(
    workflow: dict,
    graph,
    class_type: str,
    *,
    pos: list | None = None,
    mode: int = 0,
    title: str | None = None,
    actor: str = "cli",
    base_version: int = 0,
    allow_deprecated: bool = False,
    text: str | None = None,
    agent_note: bool = False,
) -> tuple[dict, dict]:
    """Mint one node and apply it.

    ``agent_note`` marks an annotation node as written by an agent
    (``properties.agent_note``), so a later turn can tell its own notes from a
    person's. It is refused on a catalog class.

    ``text`` is only meaningful for the authorable annotation nodes
    (:data:`AUTHORABLE_VIRTUAL_NODE_TYPES`): it becomes the single positional
    ``widgets_values`` entry. Passing it for a catalog class is an error rather
    than a silently dropped field — catalog widgets are addressed by name through
    ``set_widget``.
    """
    if not isinstance(class_type, str) or not class_type:
        raise ValueError(f"node class_type must be a non-empty string, got {class_type!r}")
    if agent_note and class_type not in AUTHORABLE_VIRTUAL_NODE_TYPES:
        raise ValueError(f"agent_note is only valid for annotation nodes, not {class_type!r}")
    # Annotation classes are decided by NAME, before the catalog is consulted:
    # the frontend treats "Note"/"MarkdownNote" as editor-only regardless of
    # what a backend registers, so a custom pack that happens to register a
    # backend class with that name must not turn an agent's note into an
    # executable node.
    is_note = class_type in AUTHORABLE_VIRTUAL_NODE_TYPES
    m = None if is_note else graph.node(class_type)
    subgraph_template = None
    if is_note:
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError(f"`text` for a {class_type} node must be a string, got {type(text).__name__}")
        size = layout.note_size(class_type)
    elif m is None:
        if class_type in UI_ONLY_NODE_TYPES:
            raise UnknownNodeType(class_type, ui_only=True)
        subgraph_template = _reusable_subgraph_instance(workflow, class_type)
        if subgraph_template is not None:
            if text is not None:
                raise ValueError("`text` is not valid for a subgraph instance; edit its promoted widgets by name")
            size = layout.normalized_size(subgraph_template.get("size"))
        elif _UUID_RE.match(class_type.strip()):
            raise UnknownNodeType(class_type, subgraph_id=True)
        else:
            import difflib

            names = [n.id for n in graph.all_nodes()]
            raise UnknownNodeType(
                class_type, close_matches=difflib.get_close_matches(class_type, names, n=5, cutoff=0.6)
            )
    else:
        if text is not None:
            raise ValueError(
                f"`text` is only valid for annotation nodes ({', '.join(sorted(AUTHORABLE_VIRTUAL_NODE_TYPES))}); "
                f"{class_type!r} is a catalog class — add it, then set its widgets by name with set-widget"
            )
        if m.deprecated and not allow_deprecated:
            raise DeprecatedNodeType(class_type, replacement=_deprecated_replacement(graph, m))
        _widget_names = tuple(graph.widget_order_default(class_type))
        size = layout.estimate_size(
            len([p for p in m.inputs if p.is_link]),
            len(m.outputs),
            len(_widget_names),
            # This is the size PERSISTED onto the node, and every later collision check reads
            # it. Omitting the multiline term here left the planner correct and the saved state
            # wrong, so a second call would place the next node on top of a node it had itself
            # under-measured.
            n_multiline=layout.count_multiline(m, _widget_names),
            n_image_previews=layout.count_image_previews(m, _widget_names),
            title=(getattr(m, "display_name", "") or class_type),
            input_labels=tuple(p.name for p in m.inputs if p.is_link),
            output_labels=tuple(p.name for p in m.outputs),
            widget_labels=_widget_names,
        )
    if pos is None:
        # Layout-aware default: right of the current graph, collision-free.
        # Decided at mint time so the position freezes into the op and replay
        # stays convergent (P1). Existing nodes are never moved.
        pos = layout.cascade_pos(workflow, size)
    pos = _coerce_pos(pos)
    if (
        not isinstance(pos, (list, tuple))
        or len(pos) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in pos
        )
    ):
        raise ValueError(f"node position must be two finite numbers, got {pos!r}")
    if title is not None and not isinstance(title, str):
        raise ValueError(f"node title must be a string, got {title!r}")
    if subgraph_template is not None:
        node = _build_subgraph_instance(mint_id(), class_type, subgraph_template, pos, size, title=title)
    elif m is None:
        node = _build_note_node(mint_id(), class_type, pos, size, text or "", title=title)
        if agent_note:
            node["properties"]["agent_note"] = True
    else:
        node = _build_node(mint_id(), class_type, m, graph, pos, size, title=title)
    if mode:
        # Node mode (mute/bypass) is graph-semantic state — a bypassed node
        # executes differently — so it must survive capture→apply. op.node is
        # authoritative for replay (§8.5), so stamping the node covers it; the
        # explicit op field keeps the receipt inspectable.
        if not isinstance(mode, int) or isinstance(mode, bool) or mode not in _VALID_NODE_MODES:
            raise ValueError(
                f"invalid node mode {mode!r}; valid: 0 (always), 1 (on-event), 2 (mute), 3 (on-trigger), 4 (bypass)"
            )
        node["mode"] = mode
    subgraph_reuse = None
    if subgraph_template is not None:
        definition, _template = _subgraph_definition_and_template(workflow, class_type)
        if definition is None:  # guarded by the successful template lookup above
            raise UnknownNodeType(class_type, subgraph_id=True)
        subgraph_reuse = {
            "definition_id": class_type,
            "existing_instance_paths": _subgraph_instance_paths(workflow, definition),
        }
    op = _new_op(
        "add_node",
        actor,
        base_version,
        node_id=node["id"],
        class_type=class_type,
        pos=node["pos"],
        node=node,
        **({"subgraph_reuse": subgraph_reuse} if subgraph_reuse is not None else {}),
        **({"mode": mode} if mode else {}),
        **({"title": title} if title is not None else {}),
    )
    return apply_op(workflow, op, graph), op


def set_widget(
    workflow: dict,
    graph,
    node_id: Any,
    widget: str,
    value: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Set a widget, enriching a not-found node/widget error with the real
    address that carries ``widget`` so a mistargeted edit self-corrects in one
    step (see :func:`_enrich_resolution_error`)."""
    try:
        return _set_widget_impl(workflow, graph, node_id, widget, value, actor=actor, base_version=base_version)
    except NoteTextNotWritable:
        raise
    except ValueError as e:
        bound = _binding_address(workflow, graph, node_id)
        if bound is not None:
            try:
                return _set_widget_impl(workflow, graph, bound, widget, value, actor=actor, base_version=base_version)
            except NoteTextNotWritable:
                raise
            except ValueError:
                pass
        inserted = _inserted_node_id(workflow, node_id)
        if inserted is not None:
            # Unambiguous, so a failure past resolution (bad value, unknown
            # widget) is the error to report, not "node 57 not found".
            try:
                return _set_widget_impl(
                    workflow, graph, inserted, widget, value, actor=actor, base_version=base_version
                )
            except NoteTextNotWritable:
                raise
            except ValueError as e2:
                raise _enrich_resolution_error(e2, workflow, graph, widget=widget) from e2
        raise _enrich_resolution_error(e, workflow, graph, widget=widget) from e


def set_dynamic_group_rows(
    workflow: dict,
    graph,
    node_id: Any,
    group: str,
    rows: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, list[dict]]:
    """Replace a DynamicGroup's rows with ``rows``, expressed as ordinary
    ``set_widget`` ops: the row count first, then every widget of each written
    row, including a field's ``<field>.0`` control mode. Omitted widgets take
    the template default.

    A row with a connected or promoted field keeps its index and values and
    is left out of ``rows``, which fill the other positions in order. Links
    are never moved, so ``rows`` must cover every free position before the
    last pinned row.

    The writes run on a copy, so ``workflow`` is unchanged when any is refused.
    The ops share one stamp, so an earlier write to the group at the same
    stamp is refused rather than left to the ``op_id`` tiebreak (kept by
    op-vocabulary amendment v1.14). ``apply_op`` must replay them
    in order, because this workflow model materializes rows from the count.
    """
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    workflow = copy.deepcopy(workflow)
    node_id = _template_id(workflow, node_id, graph)
    target = _resolve_widget_write(workflow, graph, node_id, group)
    if target.kind == "top" and target.redirected_from is None:
        node = target.node
        segments = [str(node.get("id"))]
    elif target.kind == "interior" and target.redirected_from is None:
        node = _promoted._navigate(workflow, target.segments, _promoted.defs_by_id(workflow))
        segments = target.segments
    else:
        raise ValueError(
            f"{group}: replace rows on the node that owns the DynamicGroup, not a promoted or linked address"
        )
    m = graph.node(node.get("type", ""))
    port = next((p for p in m.inputs if p.name == group and p.is_dynamic_group), None) if m else None
    if port is None:
        raise ValueError(f"{group!r} is not a DynamicGroup on node {node_id}")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{group}: rows must be a list of objects keyed by row field")
    widgets = _engine._dynamic_group_widgets(port)
    names = [widget.name for widget in widgets]
    for i, row in enumerate(rows):
        unknown = [key for key in row if key not in names]
        if unknown:
            raise ValueError(f"{group}: rows[{i}] has unknown field(s) {unknown}; row fields: {', '.join(names)}")
        for widget in widgets:
            if widget.name not in row and _engine._widget_default(widget) is None:
                raise ValueError(f"{group}: field {widget.name!r} has no default; supply it in rows[{i}]")

    entries = _engine._validate_dynamic_group_layout(node, m) or []
    current = sum(1 for e in entries if e.owner == group) // len(widgets)
    linked = set()
    for inp in node.get("inputs") or []:
        if isinstance(inp, dict) and inp.get("link") is not None:
            widget = inp.get("widget")
            linked.update(
                name
                for name in (inp.get("name"), widget.get("name") if isinstance(widget, dict) else None)
                if isinstance(name, str)
            )
    fields = [field.name for field in _engine._dynamic_group_fields(port)]

    def pin_reason(row: int) -> str | None:
        # A link, or a promotion whose write lands on the host (a subgraph
        # input or a legacy proxyWidgets entry), owns the row's value.
        for name in fields:
            address = f"{group}.{row}.{name}"
            try:
                target = _promoted.resolve_write(workflow, graph, segments, address)
            except ValueError:  # fed by another interior node: a plain link
                target = None
            if target is not None and (target.redirected_from or target.kind not in ("top", "interior")):
                return "is promoted to the parent subgraph; unpromote it first"
            if address in linked:
                return "is connected; disconnect it first"
        return None

    pinned = {r: reason for r in range(current) if (reason := pin_reason(r))}
    last = max(pinned, default=None)
    free_before_last = last + 1 - len(pinned) if pinned else 0
    if len(rows) < free_before_last:
        raise ValueError(
            f"{group}.{last} keeps its position and is left out of rows; supply at least "
            f"{free_before_last} row(s), or {group}.{last} {pinned[last]}"
        )
    maximum = port.options.max if port.options.max is not None else 20
    if len(rows) + len(pinned) > maximum:
        raise ValueError(
            f"{group}: {len(rows)} row(s) plus {len(pinned)} connected or promoted row(s) exceed the maximum of {maximum}"
        )
    supplied = iter(rows)
    plan = [None if index in pinned else next(supplied) for index in range(len(rows) + len(pinned))]
    for index in range(current, len(plan)):
        # A shrink can leave a link on an input it did not match by name.
        if any(f"{group}.{index}.{name}" in linked for name in fields):
            raise ValueError(f"{group}.{index} still has a link from an earlier row; disconnect it first")
    address = "/".join(segments) if len(segments) > 1 else node_id
    where = segments if len(segments) > 1 else str(node_id)
    stamps = workflow.get("_widget_stamps") or {}
    claimed = [group] + [
        f"{group}.{i}.{w.name}"
        for i in range(max(len(plan), current))
        if i >= len(plan) or plan[i] is not None
        for w in widgets
    ]
    for written in claimed:
        prior = stamps.get(json.dumps(["widget", where, written]))
        if prior is not None and list(prior[:2]) >= [base_version, actor]:
            raise ValueError(
                f"{group}: {written} is already written at stamp [{prior[0]}, {prior[1]}]; write the group once "
                f"per batch (a stamp left by an earlier apply needs a higher base_version)"
            )

    # The address is resolved, so skip set_widget's retry on another node.
    workflow, op = _set_widget_impl(workflow, graph, address, group, len(plan), actor=actor, base_version=base_version)
    ops = [op]
    for index, row in enumerate(plan):
        if row is None:
            continue
        for widget in widgets:
            value = row[widget.name] if widget.name in row else _engine._widget_default(widget)
            workflow, op = _set_widget_impl(
                workflow,
                graph,
                address,
                f"{group}.{index}.{widget.name}",
                value,
                actor=actor,
                base_version=base_version,
            )
            ops.append(op)
    return workflow, ops


def _inserted_node_id(workflow: dict, node_id: Any) -> str | None:
    """The top-level ``insert:<op>:root:node:<id>`` node a bare template id means.

    The doc host's ``insert_workflow`` remaps every template id, so a canvas
    built by ``get_template`` has node ``insert:<op>:root:node:57`` and no node
    ``57``. Agents still address ``57`` (the id the template showed); a refusal
    only made them re-send the suggested ``insert:`` address. Returns the
    remapped id only when EXACTLY ONE top-level node is the remap of
    ``node_id``. With none, or with two inserts of the same template, it
    returns ``None`` and the caller's not-found error (which lists every
    candidate) stands. Consulted only after the literal id failed to resolve,
    so a real node ``57`` always wins.
    """
    matches = inserted_candidates(workflow, node_id)
    return matches[0] if len(matches) == 1 else None


_INSERTED_TOP_ID_RE = re.compile(r"insert:[^:/]+:root:node:(-?\d+)")


def inserted_candidates(workflow: dict, node_id: Any) -> list[str]:
    """Every top-level ``insert:<op>:root:node:<id>`` node whose template id is
    ``node_id`` — one per insert of the template that carried it."""
    s = str(node_id)
    if not s.lstrip("-").isdigit():
        return []
    out = []
    for n in workflow.get("nodes") or []:
        nid = n.get("id") if isinstance(n, dict) else None
        m = _INSERTED_TOP_ID_RE.fullmatch(nid) if isinstance(nid, str) else None
        if m is not None and m.group(1) == s:
            out.append(nid)
    return out


def template_node_id(workflow: dict, node_id: Any) -> str | None:
    """The bare template id that addresses the inserted node ``node_id``, or ``None``.

    The inverse of :func:`_template_ids` for an ``insert:<op>:root:node:94``
    node: ``"94"`` when the edit commands resolve ``94`` to exactly this node,
    ``None`` when a literal node ``94`` exists or a second insert carries it.
    """
    m = _INSERTED_TOP_ID_RE.fullmatch(str(node_id))
    if m is None or _template_id(workflow, m.group(1)) != node_id:
        return None
    return m.group(1)


# A numeric node id or interior path (``57``, ``57/27``) is never a
# print_workflow binding name, so it skips the render a binding lookup costs.
_NUMERIC_ADDRESS_RE = re.compile(r"-?\d+(?:/-?\d+)*")


def _template_ids(workflow: dict, graph, *node_ids: Any) -> tuple:
    """Each of ``node_ids`` as given when a node carries it, else the one
    inserted node it is the template id of (:func:`_inserted_node_id`), else
    the node its print_workflow binding name stands for
    (:func:`_binding_address`), else as given.

    set_widget already falls back to both; connect, delete_node and
    set_node_field did not, so ``24.IMAGE`` failed "node 24 not found" on a
    canvas whose node list showed ``insert:…:root:node:24``, and a binding
    name worked for set_widget but not for the other three. The literal ids
    are checked with ONE pass over the node list for every endpoint."""
    present: dict[str, Any] = {}
    for n in workflow.get("nodes") or []:
        if isinstance(n, dict) and isinstance(n.get("id"), (int, str)) and not isinstance(n.get("id"), bool):
            present.setdefault(str(n["id"]), n["id"])
    out = []
    for node_id in node_ids:
        # Compared as strings, the way _find_by_str resolves them, so 24 and
        # "24" both name a real node "24" before any template id is tried.
        # The node's own id is returned so the strict lookups downstream match.
        if isinstance(node_id, (int, str)) and not isinstance(node_id, bool) and str(node_id) in present:
            out.append(present[str(node_id)])
            continue
        resolved = _inserted_node_id(workflow, node_id)
        if resolved is None and isinstance(node_id, str):
            s = node_id.strip()
            if s and not _NUMERIC_ADDRESS_RE.fullmatch(s) and not s.startswith("insert:"):
                resolved = _binding_address(workflow, graph, node_id)
        out.append(node_id if resolved is None else resolved)
    return tuple(out)


def _template_id(workflow: dict, node_id: Any, graph=None) -> Any:
    """:func:`_template_ids` for one node."""
    return _template_ids(workflow, graph, node_id)[0]


def _binding_address(workflow: dict, graph, node_id: Any) -> Any:
    """The node address a ``print_workflow`` binding key stands for, or ``None``.

    ``print_workflow`` names every node (``57/clip_text_encode`` → ``57/27``) and
    callers copy those names back as the node part of an address. Consulted
    only after the literal address failed to resolve, so a real node id always
    wins over a binding that happens to spell it.
    """
    from comfy_cli.workflow_print import render_py

    try:
        bindings = render_py(workflow, graph).bindings
    except Exception:  # noqa: BLE001 — a render failure just means "no alias"
        return None
    bound = bindings.get(str(node_id))
    if bound is None or bound == str(node_id):
        return None
    return int(bound) if bound.lstrip("-").isdigit() else bound


def _widget_schema_port(graph, class_type: str, widget: str):
    m = graph.node(class_type)
    if m is None:
        return None
    port = next((p for p in m.inputs if p.name == widget), None)
    if port is None:
        group = next((p for p in m.inputs if p.is_dynamic_group and widget.startswith(f"{p.name}.")), None)
        if group is not None:
            row, separator, _field = widget[len(group.name) + 1 :].partition(".")
            if separator and row.isascii() and row.isdecimal() and (len(row) == 1 or not row.startswith("0")):
                port = next((p for p in _dynamic_group_widgets(group, f"{group.name}.{row}") if p.name == widget), None)
    return port


def _normalize_combo(
    graph,
    class_type: str,
    widget: str,
    value: Any,
    widgets_values: list[Any] | None = None,
    *,
    node: dict | None = None,
) -> tuple[Any, dict | None]:
    """Rewrite a mangled model/COMBO value to the real option it means so the
    model actually loads (e.g. ``checkpoints/wai-illustrious-sdxl.safetensors`` →
    ``wai-illustrious-sdxl.safetensors``). Returns ``(value, note)`` — ``note`` is
    an informational warning when a rewrite happened, else ``None``. Only an
    UNAMBIGUOUS match is rewritten; anything else is left untouched so validate's
    ``unknown_enum_value`` (with ``did_you_mean``) still fires.
    """
    port = _widget_schema_port(graph, class_type, widget)
    if port is None and widgets_values is not None:
        from comfy_cli.cql import engine as _engine

        m = graph.node(class_type)
        if m is None:
            return value, None
        saved_names = _engine.saved_widget_order(node, graph, class_type)
        port = next(
            (
                entry.port
                for entry in _engine._expand_widget_entries(
                    m,
                    widgets_values,
                    saved_widget_names=saved_names,
                )
                if entry.name == widget
            ),
            None,
        )
    if port is None:
        return value, None
    # "424242" on an INT widget is written as the number (amendment v1.18); the
    # op records the int, so every applier writes the same JSON number.
    number, note = port.coerce_with_note(value, widget)
    if note is not None:
        return number, note
    text = _string_widget_text(port, value)
    if text is not None:
        return text, {
            "code": "normalized_value",
            "field": widget,
            "message": f"{widget} is a STRING widget; wrote {value!r} as the text {text!r}",
            "from": value,
            "to": text,
        }
    canon = _bool_combo_option(port, value)
    what = "option"
    if canon is None:
        canon = port.canonical_combo(value)
        if canon is not None:
            from comfy_cli.cloud_own_models import admit, current_own_models

            own = current_own_models()
            if own is not None and admit(graph, class_type, port.name, value, own):
                canon = None
        what = "model"
    if canon is None:
        # '16:9 (Landscape)' / '16:9' → the only option with ratio 16:9.
        canon = port.ratio_combo_match(value)
        what = "option with the same ratio"
    if canon is None or canon == value:
        return value, None
    return canon, {
        "code": "normalized_value",
        "field": widget,
        "message": f"{value!r} is not an exact option; using the matching {what} {canon!r}",
        "from": str(value),
        "to": canon,
    }


def _string_widget_text(port, value: Any) -> str | None:
    """The text a non-string value means on a STRING widget, else ``None``.

    A set-widget value is parsed as JSON, so ``800`` (a ComfyMathExpression
    ``expression``) arrives as an int and ``{"positive": [...]}`` (a points
    editor's ``points_store``) as a dict, and the write was refused as a type
    mismatch. A STRING widget can only hold text, so the caller meant the text.
    Booleans stay refused: ``true`` for a text field is a wrong field, not a
    spelling."""
    if port.type != "STRING" or port.is_link or isinstance(value, str | bool) or value is None:
        return None
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False)
    return None


def _bool_combo_option(port, value: Any) -> str | None:
    """The ``'true'``/``'false'`` option a JSON boolean means, or ``None``.

    Some combos spell a toggle as the STRINGS ``'true'``/``'false'`` (e.g.
    MeshyTextToModelNode's ``should_remesh`` dynamic combo), and agents write
    ``true`` for them; refusing the batch only made the caller re-send it as
    ``"true"``. The value is mapped ONLY when the options are exactly that
    pair, case-insensitively. Any other option set keeps the bool and its
    error.
    """
    if not isinstance(value, bool):
        return None
    opts = list(port.enum_values or [])
    if len(opts) != 2 or not all(isinstance(o, str) for o in opts):
        return None
    if sorted(o.lower() for o in opts) != ["false", "true"]:
        return None
    want = "true" if value else "false"
    return next(o for o in opts if o.lower() == want)


def _set_widget_impl(
    workflow: dict,
    graph,
    node_id: Any,
    widget: str,
    value: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    # Subgraph-aware. A promoted widget's value lives on the HOST instance
    # (ADR-SUBGRAPH-PROMOTION-0009: the host value wins over the interior default at run time),
    # and when an outside node feeds the promoted input, on THAT node — never
    # on the interior node the legacy ``proxyWidgets`` route pointed at. So a
    # flat ``57.width``, the interior ``57/13.width`` it backs, and a primitive
    # wired into ``57.width`` all resolve to the one place the frontend runs.
    # Unpromoted interior widgets (``57/3.cfg``) still write the definition.
    target = _resolve_widget_write(workflow, graph, node_id, widget)
    extra: dict[str, Any] = {}
    if target.redirected_from is not None:
        extra["redirected_from"] = target.redirected_from
    if target.kind == "host":
        instance = target.node
        widget = str(target.widget)
        defs = _engine._subgraph_defs_by_id(workflow)
        sg = defs[str(instance.get("type", ""))]
        promoted_meta: dict[str, Any] = {"instance_path": list(target.segments)}
        if target.repair is not None:
            # A legacy ``proxyWidgets`` promotion (see ``cql.promoted``
            # "forward migration"): apply repairs the instance's definition
            # first — with ids DERIVED from the instance path and the entry,
            # carried here so any replica mints the same input and links —
            # and only then writes the host value. The schema/old value come
            # from the interior widget the repair will link.
            entry = target.repair
            plan = _promoted.plan_proxy_migration(workflow, instance, graph, defs)
            promoted_meta["repair"] = {
                "entry": list(entry.original),
                "ids": _promoted.plan_repair_ids(list(target.segments), plan),
            }
            pi = entry.as_promoted_input(sg)
            old = _promoted.entry_effective_value(workflow, sg, entry, graph, defs)
        else:
            pi = _promoted.find_promoted(sg, defs, widget)
            promoted_meta["value_index"] = pi.value_index
            # Materializing declared-order values while legacy tuples remain
            # makes a later migration reinterpret them in proxy order.
            plan = _promoted.plan_proxy_migration(workflow, instance, graph, defs)
            # While this widget's own legacy tuple is still pending (an
            # ``alreadyLinked`` entry: the definition already declares the
            # input, but the instance's ``widgets_values`` is still laid out
            # in proxyWidgets order because nothing has flushed it yet), a
            # declaration-order read (``effective_value`` -> ``host_value``
            # indexing by ``pi.value_index``) can land on a different widget's
            # slot than the legacy array actually holds. Read the previous
            # value from the plan's own record of that legacy slot instead —
            # it was read positionally by the ORIGINAL proxyWidgets order —
            # falling back to the interior source when that slot is a hole.
            # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4623941919
            pending_link = next((e for e in plan if e.plan == _promoted.PLAN_ALREADY_LINKED and e.name == widget), None)
            if pending_link is not None:
                old = pending_link.host_value
                if old is _promoted.UNSET:
                    old = _promoted.source_value(workflow, sg, pi, graph, defs)
            else:
                old = _promoted.effective_value(workflow, instance, widget, graph)
            # Fork + flush only when something would actually CHANGE: a plan
            # of only ``alreadyLinked``/``quarantine`` entries leaves the
            # definition exactly as ``flush_proxy_migration`` found it, so
            # forcing ``_isolate_shared_subgraph`` to fork the (possibly
            # shared) definition for it forks it for nothing — the instance
            # permanently stops sharing definition edits with its siblings
            # over an op that would not have written anything structural.
            # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4623941911
            if any(e.repairable for e in plan):
                promoted_meta["repair"] = {
                    "ids": _promoted.plan_repair_ids(list(target.segments), plan),
                }
        inner_type, port = _engine.promoted_source_port(sg, pi, defs, graph)
        value, norm_note = _normalize_combo(graph, inner_type, port.name if port else widget, value)
        warnings: list[dict] = []
        if port is not None:
            # A no-op when _normalize_combo already resolved this port.
            value, int_note = port.coerce_with_note(value, widget)
            norm_note = norm_note or int_note
            err = port.validate_shape(value)
            if err:
                raise ValueError(err)
            warnings = [dict(w, field=f"{'/'.join(target.segments)}.{widget}") for w in port.validate_catalog(value)]
            _refuse_fatal(warnings, class_type=inner_type, input_name=port.name)
        if norm_note:
            warnings = [norm_note, *warnings]
        op = _new_op(
            "set_widget",
            actor,
            base_version,
            node_id=instance.get("id") if len(target.segments) == 1 else "/".join(target.segments),
            widget=widget,
            value=value,
            old=None if old is _promoted.UNSET else old,
            promoted=promoted_meta,
            **extra,
        )
        if warnings:
            op["warnings"] = warnings
        workflow = apply_op(workflow, op, graph)
        # Captured before the enrichment below mutates ``op``: it is how
        # ``_rebind_op_digest`` recognizes the ledger entry as this call's own.
        applied_digest = _applied_digest(op)
        if target.repair is not None:
            # The slot only exists after the repair (and the instance may sit
            # on a freshly forked definition): read it back from the document.
            repaired = _engine._subgraph_defs_by_id(workflow)
            sg = repaired[str(instance.get("type", ""))]
            op["promoted"]["value_index"] = _promoted.find_promoted(sg, repaired, widget).value_index
        # The materialized host array, for an applier that stores the instance
        # opaquely (no catalog entry for a subgraph type): it can replace the
        # positional array wholesale instead of decomposing it by name. Read
        # from the instance apply WROTE — a nested host inside a shared
        # definition was forked on the way down, so the dict captured during
        # resolution is the pre-fork sibling, not the written one.
        written = _engine._resolve_node_path(workflow, list(target.segments), _engine._subgraph_defs_by_id(workflow))
        op["promoted"]["host_widgets_values"] = _promoted.host_widgets_values(written)
        _rebind_op_digest(workflow, op, applied_digest)
        return workflow, op
    if target.kind == "legacy_primitive":
        # A frontend-only PrimitiveNode has no catalog entry, so every
        # replica stores it opaquely (positional): carry the same positional
        # payload a host write carries, and apply it the same way.
        src = target.node
        values = src.get("widgets_values")
        old = values[0] if isinstance(values, list) and values else None
        op = _new_op(
            "set_widget",
            actor,
            base_version,
            node_id=src.get("id"),
            widget=target.widget,
            value=value,
            old=old,
            legacy_primitive=True,
            promoted={"value_index": 0, "instance_path": [str(src.get("id"))]},
            **extra,
        )
        workflow = apply_op(workflow, op, graph)
        applied_digest = _applied_digest(op)
        op["promoted"]["host_widgets_values"] = list(src.get("widgets_values") or [])
        _rebind_op_digest(workflow, op, applied_digest)
        return workflow, op
    if target.kind == "top" and target.redirected_from is not None:
        node_id = target.node.get("id")
        widget = target.widget
    if target.kind == "interior":
        segments, inner_widget = target.segments, target.widget
        target = _navigate_subgraph_path(workflow, segments)  # read-only: current value + schema
        inner_type = target.get("type", "")
        cur = _engine._widgets_as_positional(target.get("widgets_values"), graph, inner_type)
        value, norm_note = _normalize_combo(graph, inner_type, inner_widget, value, cur, node=target)
        old = None
        if graph.node(inner_type) is not None:
            # Same resolution as a top-level node, so a sub-widget the current
            # dynamic-combo option hides is refused here too instead of
            # recording an op that writes nothing.
            i = _widget_index(
                graph,
                inner_type,
                inner_widget,
                cur,
                node_id="/".join(str(s) for s in segments),
                node=target,
            )
            old = cur[i] if i < len(cur) else None
        warnings = _validate_widget(
            graph,
            inner_type,
            inner_widget,
            value,
            cur,
            node=target,
        )  # raises on shape/catalog mismatch
        if norm_note:
            warnings = [norm_note, *warnings]
        op = _new_op(
            "set_widget",
            actor,
            base_version,
            node_id=node_id,
            widget=widget,
            value=value,
            old=old,
            path=[str(s) for s in segments],
            inner_widget=inner_widget,
            **extra,
        )
        if warnings:
            op["warnings"] = warnings
        return apply_op(workflow, op, graph), op

    node = _require(workflow, node_id)
    class_type = node.get("type", "")
    if class_type in AUTHORABLE_VIRTUAL_NODE_TYPES:
        # No catalog entry, so `_widget_index` would report "(none — all inputs
        # are links)", which is wrong: a note has exactly one positional body.
        # Editing it after mint is not supported yet (see op-vocabulary §18.4).
        raise ValueError(
            f"node {node_id} is a {class_type}: it has no named widgets. Its body is `text`, set at add time "
            f"(`add-node {class_type} --text ...`); editing an existing note is not supported yet — "
            f"delete it and add a new one"
        )
    widgets = _engine._widgets_as_positional(node.get("widgets_values"), graph, class_type)
    idx = _widget_index(graph, class_type, widget, widgets, node_id=node.get("id"), node=node)  # raises on unknown name
    value, norm_note = _normalize_combo(graph, class_type, widget, value, widgets, node=node)
    old = widgets[idx] if idx < len(widgets) else None
    warnings = _validate_widget(
        graph,
        class_type,
        widget,
        value,
        widgets,
        node=node,
    )  # raises on shape/catalog mismatch
    morphism = graph.node(class_type)
    port = next((p for p in morphism.inputs if p.name == widget), None) if morphism is not None else None
    if port is not None and port.dynamic_options:
        # Preview through the same value-aware writer apply/replay uses. A
        # selector change owns a variable-width positional span, so its roster
        # rebuild warning cannot be derived by scalar validation alone.
        for warning in _engine._write_widget(copy.deepcopy(node), widget, value, graph, extend=True):
            if warning not in warnings:
                warnings.append(warning)
    if norm_note:
        warnings = [norm_note, *warnings]
    op = _new_op(
        "set_widget",
        actor,
        base_version,
        node_id=node_id,
        widget=widget,
        value=value,
        old=old,
        **extra,
    )
    if warnings:
        op["warnings"] = warnings
    return apply_op(workflow, op, graph), op


def _refuse_fatal(warnings: list[dict], *, class_type: str | None = None, input_name: str | None = None) -> None:
    from comfy_cli.cql.engine import FATAL_FINDING_CODES

    for w in warnings:
        if w.get("code") in FATAL_FINDING_CODES:
            raise FatalFindingError(w, class_type=class_type, input_name=input_name)


def _resolve_widget_write(workflow: dict, graph, node_id: Any, widget: str):
    """Where a set-widget address lands — see ``cql.promoted.resolve_write``.
    The ``<outer>:<inner>`` alias UI→API lowering mints is accepted like the
    editable ``<outer>/<inner>`` path."""
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    node_str = str(node_id)
    if _engine._SUBGRAPH_PATH_SEP in node_str:
        segments = _engine.split_node_path(workflow, node_str)
    elif ":" in node_str and _find_by_str(workflow, node_str) is None:
        segments = node_str.split(":")
    else:
        if _find(workflow, node_id) is None and _find_by_str(workflow, node_str) is None:
            _require(workflow, node_id)  # canonical not-found error
        segments = [node_str]
    # A note (Note/MarkdownNote) has no catalog schema, so no widget address on
    # it can be written — refuse on the RESOLVED node, whatever spelling (string
    # id, subgraph path, retried alias) reached it, before widget validation.
    try:
        if len(segments) > 1:
            target = _promoted._navigate(workflow, segments, _promoted.defs_by_id(workflow))
        else:
            target = _find(workflow, node_id) or _find_by_str(workflow, node_str)
    except ValueError:
        target = None
    if isinstance(target, dict) and target.get("type") in NOTE_NODE_TYPES:
        if len(segments) > 1:
            raise NoteTextNotWritable("/".join(segments), target["type"], widget, interior=True)
        raise NoteTextNotWritable(target.get("id"), target["type"], widget)
    return _promoted.resolve_write(workflow, graph, segments, widget)


def _subgraph_write_target(workflow: dict, node_id: Any, widget: str) -> tuple[list[str], str] | None:
    """Resolve a subgraph promoted/interior widget address to ``(node_path, inner_widget)``.

    Returns ``None`` when ``node_id`` is an ordinary top-level node (the caller
    uses the direct widget path). Two address forms resolve here — the SAME ones
    ``comfy workflow slots`` advertises for a subgraph instance:

      * FLAT promoted input (``57.text``): ``node_id`` is a subgraph *instance*
        and ``widget`` names one of its promoted proxy inputs; we follow the
        instance's ``proxyWidgets`` to the interior node that backs it.
      * NESTED interior (``57/27.text``): ``node_id`` already carries the
        ``<instance>/<inner>`` path; its segments pass straight through.

    Raises ``ValueError`` (with a slots-consistent hint) when the node is a
    subgraph instance but ``widget`` is not one of its promoted inputs.
    """
    from comfy_cli.cql import engine as _engine

    node_str = str(node_id)
    # Nested interior form: the interior path is explicit.
    if _engine._SUBGRAPH_PATH_SEP in node_str:
        return _engine.split_node_path(workflow, node_str), widget
    # Flattened composite form ("57:27"): the id namespace UI→API lowering mints
    # (workflow_to_api composes inner ids as `<outer>:<inner>`), which is what
    # `validate` output and server node_errors carry. Callers copy those ids
    # back into edit commands, so accept them as an alias for the editable
    # `<outer>/<inner>` path — unless a literal node really has that id.
    if ":" in node_str and _find_by_str(workflow, node_str) is None:
        return node_str.split(":"), widget

    defs_by_id = _engine._subgraph_defs_by_id(workflow)
    if not defs_by_id:
        return None
    instance = _find(workflow, node_id)
    if instance is None:
        return None  # let the direct path raise the canonical "node not found"
    if defs_by_id.get(instance.get("type", "")) is None:
        return None  # ordinary top-level node
    # Subgraph instance: map the promoted input name → interior node via proxyWidgets.
    proxy = (instance.get("properties") or {}).get("proxyWidgets") or []
    proxied: list[str] = []
    for entry in proxy:
        if not (isinstance(entry, list) and len(entry) >= 2):
            continue
        name = entry[1] if isinstance(entry[1], str) else str(entry[1])
        proxied.append(name)
        if name == widget:
            return [node_str, str(entry[0])], widget
    raise ValueError(
        f"promoted input {widget!r} not found on subgraph node {node_id}; "
        f"available: {', '.join(proxied) if proxied else '(none)'} "
        f"(or address an interior widget directly, e.g. {node_str}/<innerId>.<input>)"
    )


def _navigate_subgraph_path(workflow: dict, segments: list[str]) -> dict:
    """Read-only walk of a ``/``-separated node path into subgraph definitions.

    Unlike the engine's apply-time resolver this does NOT fork shared definitions
    (a read must not mutate); the forking happens at apply time. Raises
    ``ValueError`` describing the first hop that couldn't be found.
    """
    from comfy_cli.cql import engine as _engine

    defs_by_id = _engine._subgraph_defs_by_id(workflow)
    node = next(
        (n for n in workflow.get("nodes") or [] if isinstance(n, dict) and str(n.get("id", "")) == str(segments[0])),
        None,
    )
    if node is None:
        raise ValueError(f"node {segments[0]} not found in workflow")
    for seg in segments[1:]:
        sg = defs_by_id.get(node.get("type", ""))
        if sg is None:
            raise ValueError(f"node {node.get('id')} is not a subgraph; cannot descend to {seg!r}")
        node = next(
            (n for n in (sg.get("nodes") or []) if isinstance(n, dict) and str(n.get("id", "")) == str(seg)),
            None,
        )
        if node is None:
            raise ValueError(f"interior node {seg} not found in subgraph {sg.get('id')}")
    return node


def _interior_path_deleted(workflow: dict, segments: list[str]) -> bool:
    """True when ``segments`` stops at an interior node that is absent from an
    existing definition — the shape an interior ``delete_node`` leaves behind,
    as opposed to a path that was never valid."""
    from comfy_cli.cql import engine as _engine

    defs_by_id = _engine._subgraph_defs_by_id(workflow)
    node = _find_by_str(workflow, segments[0])
    for seg in segments[1:]:
        sg = defs_by_id.get(str((node or {}).get("type", ""))) if isinstance(node, dict) else None
        if sg is None:
            return False
        node = next(
            (n for n in sg.get("nodes") or [] if isinstance(n, dict) and str(n.get("id", "")) == str(seg)),
            None,
        )
        if node is None:
            return True
    return False


def _subgraph_boundary_error(workflow: dict, node_id: Any) -> ValueError | None:
    """Explain a connect endpoint that addresses a subgraph interior.

    ``comfy workflow slots`` deliberately advertises interior addresses
    (``57/27.text``) so agents can slot-edit inside opaque template subgraphs,
    and set-widget accepts them — but a LINK cannot cross a subgraph boundary,
    so connect never can. Before this guard, such an endpoint fell through to
    the generic "node 57/27 not found in workflow" + the top-level node
    inventory + "use an id from `comfy workflow slots`" — an instruction to
    consult the exact tool that advertised the address, so a caller could
    repeat the identical connect on an address like ``129/93.text`` until it
    gave up. Say what the boundary means and which verb works instead.

    Returns ``None`` when the endpoint is not an interior address (including
    when its head segment doesn't exist — the canonical not-found error is
    right for that).
    """
    from comfy_cli.cql import engine as _engine

    node_str = str(node_id)
    if _find_by_str(workflow, node_str) is not None:
        return None  # a literal node really has this id
    if _engine._SUBGRAPH_PATH_SEP in node_str:
        segments = _engine.split_node_path(workflow, node_str)
    elif ":" in node_str:
        # The flattened namespace UI→API lowering mints (`<outer>:<inner>`),
        # accepted everywhere set-widget accepts the `/` form.
        segments = node_str.split(":")
    else:
        return None
    head = _find_by_str(workflow, segments[0])
    if head is None:
        return None
    sg = _engine._subgraph_defs_by_id(workflow).get(str(head.get("type", "")))
    if sg is None:
        return ValueError(
            f"node {segments[0]} is not a subgraph, so {node_str} does not address a node — "
            f"connect to node {segments[0]}'s own slots instead (see `comfy workflow slots`)"
        )
    canonical = "/".join(segments)
    try:
        _navigate_subgraph_path(workflow, segments)
    except ValueError:
        interior = ", ".join(
            f"{n.get('id')} ({n.get('type', '?')})" for n in sg.get("nodes") or [] if isinstance(n, dict)
        )
        return ValueError(
            f"no node {segments[-1]} inside subgraph {segments[0]} — its interior nodes: {interior or '(none)'}"
        )
    return ValueError(
        f"node {canonical} is inside subgraph {segments[0]} ({str(sg.get('name') or '?')!r}) — a link cannot cross "
        f"the subgraph boundary, so connect cannot reach it from outside. Two nodes inside the same subgraph CAN be "
        f"wired (`connect {segments[0]}/<a>.<output> {segments[0]}/<b>.<input>`). Interior widgets ARE settable: "
        f"`comfy workflow set-widget <file> {canonical}.<widget> <value>`. To wire a live link, connect to one of "
        f"the instance's own slots (see `comfy workflow slots`), or promote the input in the ComfyUI editor first."
    )


def _promoted_widget_error(workflow: dict, node: dict, slot: Any) -> ValueError | None:
    """Explain a connect target that names a subgraph instance's promoted widget.

    ``slots`` advertises a curated instance's promoted inputs flat
    (``57.text``), and set-widget accepts exactly that address — but a promoted
    WIDGET is a value routed through ``proxyWidgets``, not a link input on the
    instance. The old error ("input 'text' not found on node 57; inputs: []"
    plus the node inventory) reads as *wrong id, try another*, when the truth
    is *right id, wrong verb*. Returns ``None`` unless the node is a subgraph
    instance and ``slot`` is one of its promoted widgets.
    """
    from comfy_cli.cql import engine as _engine

    if not isinstance(slot, str):
        return None
    defs = _engine._subgraph_defs_by_id(workflow)
    sg = defs.get(str(node.get("type", "")))
    if sg is None:
        return None
    from comfy_cli.cql import promoted as _promoted

    pi = _promoted.find_promoted(sg, defs, slot)
    if pi is not None and (
        pi.is_widget or pi.source_node is not None or _promoted.legacy_proxy_interior(node, slot) is None
    ):
        return None  # a declared input: connect handles it (materialize + wire)
    try:
        target = _subgraph_write_target(workflow, node.get("id"), slot)
    except ValueError:
        return None  # not a promoted widget either — the input-not-found error stands
    if target is None:
        return None
    nid = node.get("id")
    return ValueError(
        f"input {slot!r} on subgraph instance {nid} is a promoted widget (a value), not a link input — set it with "
        f"`comfy workflow set-widget <file> {nid}.{slot} <value>`. Wiring a live link into the subgraph requires "
        f"promoting a link input in the ComfyUI editor."
    )


#: Per-field value type for ``set_node_field`` (§1.8). ``None`` always means
#: "clear the field", regardless of type — checked separately below.
_NODE_FIELD_TYPES: dict[str, type] = {
    "title": str,
    "mode": int,
    "flags.collapsed": bool,
    "flags.pinned": bool,
}


def set_node_field(
    workflow: dict,
    node_id: Any,
    field: str,
    value: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Write one durable, per-node scalar field — ``title``, ``mode``,
    ``flags.collapsed`` or ``flags.pinned`` (§1.8, PROPOSED amendment v1.6,
    superseding the withdrawn ``set_title`` proposal).

    An ``add_node`` upsert could carry the same change, but only by replacing
    the *whole* node: it rewrites the node's widget values and resets its
    widget stamps, so a field change concurrent with a ``set_widget`` write on
    that node discards the write. ``set_node_field`` instead claims one LWW
    register per ``(node_id, field)`` (``_write_target``'s ``"node_field"``
    namespace) — a title write and a flag write on the same node, or two
    writers of two different flags, never contend.

    ``field`` must be one of :data:`WRITABLE_NODE_FIELDS`. ``value`` must
    match that field's type (``str`` for ``title``, ``int`` for ``mode``,
    ``bool`` for the two ``flags.*`` fields — ``bool`` is checked before
    ``int`` since ``bool`` is an ``int`` subclass in Python), or be ``None``
    to clear the field, so it returns to absent the way workflow JSON
    round-trips an unset flag. ``mode`` is additionally range-checked against
    :data:`_VALID_NODE_MODES` (the same litegraph 0-4 enum ``add_node``
    enforces), so an out-of-range value like ``-1`` is rejected here instead
    of failing downstream at the applier.

    Unlike ``set_widget``, no catalog is involved: none of these fields is a
    catalogued widget name, so this never touches ``widgets_values``.

    This mirrors comfy-multi-player#235's merged ``set_node_field`` CRDT op
    (superseding that repo's earlier, single-field ``set_title``/ADR-032
    prototype), with one deliberate difference: comfy-multi-player's register
    is scoped by an optional ``node_incarnation`` because its Y.Doc can, in
    principle, see a node id reused after a tombstoned delete. comfy-cli has
    no equivalent field and does not need one — node ids here are minted by
    ``mint_id()`` as leaderless random 53-bit integers and are never reused
    (§6, §1.5's resurrection-hazard note), so a bare ``("node_field", node_id,
    field)`` register is already collision-free.

    There is no interior/subgraph-promoted variant in this amendment: the
    write is top-level only, mirroring comfy-multi-player's own scope.
    """
    if field not in WRITABLE_NODE_FIELDS:
        raise ValueError(f"field must be one of {', '.join(WRITABLE_NODE_FIELDS)}, got {field!r}")
    expected = _NODE_FIELD_TYPES[field]
    # `bool` is an `int` subclass in Python, so `mode` (int) must explicitly
    # reject a bool value rather than accept it via isinstance(value, int).
    type_ok = (
        isinstance(value, bool) if expected is bool else isinstance(value, expected) and not isinstance(value, bool)
    )
    if value is not None and not type_ok:
        raise ValueError(f"{field} must be a {expected.__name__} or null, got {value!r}")
    if field == "mode" and value is not None and value not in _VALID_NODE_MODES:
        raise ValueError(
            f"invalid node mode {value!r}; valid: 0 (always), 1 (on-event), 2 (mute), 3 (on-trigger), 4 (bypass)"
        )
    node_id = _template_id(workflow, node_id)
    _require(workflow, node_id)
    op = _new_op("set_node_field", actor, base_version, node_id=node_id, field=field, value=value)
    return apply_op(workflow, op, None), op


def connect(
    workflow: dict,
    graph,
    from_node: Any,
    from_slot: Any,
    to_node: Any,
    to_slot: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Wire two nodes, enriching a not-found endpoint error with the list of
    node ids that exist (see :func:`_enrich_resolution_error`)."""
    from_node, to_node = _template_ids(workflow, graph, from_node, to_node)
    try:
        return _connect_impl(
            workflow, graph, from_node, from_slot, to_node, to_slot, actor=actor, base_version=base_version
        )
    except ValueError as e:
        raise _enrich_resolution_error(e, workflow, graph) from e


def disconnect(
    workflow: dict,
    graph,
    to_node: Any,
    to_slot: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Remove the link occupying one concrete input slot."""
    to_node = _template_id(workflow, to_node, graph)
    try:
        interior = _interior_disconnect_scope(workflow, to_node)
        if interior is not None:
            return _disconnect_interior(workflow, graph, interior, to_slot, actor=actor, base_version=base_version)
        boundary = _subgraph_boundary_error(workflow, to_node)
        if boundary is not None:
            raise boundary
        dst = _require(workflow, to_node)
        in_idx = _resolve_input_slot(dst, graph, to_slot)
        inp = (dst.get("inputs") or [])[in_idx]
        if not isinstance(inp, dict):
            raise ValueError(f"input {to_slot!r} on node {to_node} is malformed")
        link_id = inp.get("link")
        if link_id is None:
            raise ValueError(f"input {to_slot!r} on node {to_node} is not connected")
        op = _new_op(
            "disconnect",
            actor,
            base_version,
            link_id=link_id,
            to_node=to_node,
            to_slot=in_idx,
        )
        promoted = _resolve_promoted_target(workflow, dst, to_slot, None)
        if promoted is not None:
            op["grow"] = promoted
        else:
            # Dynamic-combo link inputs use the same name-keyed promoted
            # register as connect, even after the socket has materialized.
            # Falling through to grow_id/to_slot gives the two operations
            # different registers and makes their winner arrival-ordered.
            dynamic = None
            name = inp.get("name")
            if graph is not None and isinstance(name, str) and "." in name:
                try:
                    dynamic = _resolve_dynamic_link_input(dst, graph, name, None)
                except ValueError:
                    # A stale socket for a no-longer-selected option is an
                    # ordinary saved input, matching connect's fallback.
                    dynamic = None
            if dynamic is not None:
                _unused_idx, dynamic_grow = dynamic
                if dynamic_grow is not None:
                    op["grow"] = dynamic_grow
        if "grow" not in op and inp.get("grow_id") is not None:
            # Dynamic inputs do not have a stable numeric index until their
            # creating connect materializes them. Preserve their convergence
            # identity so a disconnect replayed first can tombstone that link.
            op["grow_id"] = inp["grow_id"]
        elif "grow" not in op:
            # Stable input identity for replay (see _input_slot_by_name).
            to_name = _concrete_input_name(dst.get("inputs"), in_idx)
            if to_name is not None:
                op["to_name"] = to_name
        return apply_op(workflow, op, graph), op
    except ValueError as e:
        raise _enrich_resolution_error(e, workflow, graph) from e


def _input_slot_by_name(ins: Any, name: Any) -> int | None:
    """The live slot of the input a concrete connect/disconnect addresses.

    A demotion (``delete_node`` over a promoted-widget source) removes host
    inputs and compacts the survivors, so the mint-time ``to_slot`` of an
    independently minted op afterwards addresses whatever input took the
    removed one's place: a connect to the demoted input rewires a surviving
    sibling, and a disconnect unlinks the wrong one. The input NAME is the
    stable identity (names are unique per node), so the op carries it next
    to the slot and replay resolves the live slot from it. A name that no
    longer exists means the demotion won: the op is a no-op, the same
    totality rule a vanished destination node gets - delete wins, in either
    order. Ops minted before this field existed replay by their slot, which
    the demotion's own link remap keeps aimed at the surviving input.
    """
    if not isinstance(ins, list):
        return None
    return next(
        (index for index, inp in enumerate(ins) if isinstance(inp, dict) and inp.get("name") == name),
        None,
    )


def _concrete_input_name(ins: Any, idx: Any) -> str | None:
    """The name of a resolved concrete input slot, when it has one."""
    if isinstance(idx, int) and isinstance(ins, list) and 0 <= idx < len(ins) and isinstance(ins[idx], dict):
        name = ins[idx].get("name")
        if isinstance(name, str):
            return name
    return None


def _connect_impl(
    workflow: dict,
    graph,
    from_node: Any,
    from_slot: Any,
    to_node: Any,
    to_slot: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    interior = _interior_link_scope(workflow, from_node, to_node)
    if interior is not None:
        return _connect_interior(workflow, graph, interior, from_slot, to_slot, actor=actor, base_version=base_version)
    for endpoint in (from_node, to_node):
        boundary = _subgraph_boundary_error(workflow, endpoint)
        if boundary is not None:
            raise boundary
    src = _require(workflow, from_node)
    dst = _require(workflow, to_node)
    out_idx, link_type = _resolve_output_slot(src, graph, from_slot)
    try:
        in_idx, grow = _resolve_input_target(dst, graph, to_slot, link_type, workflow=workflow)
    except ValueError as e:
        promoted = _promoted_widget_error(workflow, dst, to_slot)
        if promoted is not None:
            raise promoted from e
        raise
    # Type-check concrete slots: an output only connects to an input that accepts
    # its type (or a wildcard "*"). Autogrow slots are minted with the source
    # type, so they need no check. Without this, a mis-wire silently clobbers a
    # link.
    if in_idx is not None:
        dst_type = (dst.get("inputs") or [])[in_idx].get("type")
        if not _input_accepts(link_type, (dst.get("inputs") or [])[in_idx]):
            raise ValueError(
                f"type mismatch: {link_type} output of node {from_node} cannot connect to "
                f"{dst_type} input {(dst.get('inputs') or [])[in_idx].get('name')!r} of node {to_node}"
            )
    op = _new_op(
        "connect",
        actor,
        base_version,
        link_id=mint_id(),
        from_node=from_node,
        from_slot=out_idx,
        to_node=to_node,
        to_slot=in_idx,
        link_type=link_type,
    )
    if grow is not None:
        op["grow"] = grow  # autogrow: apply appends this input slot, then wires it
    elif in_idx is not None:
        grow_id = (dst.get("inputs") or [])[in_idx].get("grow_id")
        if grow_id is not None:
            # Reconnecting an existing grown input writes the same identity
            # register as the connect that created it and a later disconnect.
            op["grow_id"] = grow_id
        else:
            # Stable input identity for replay (see _input_slot_by_name):
            # the register stays slot-keyed for cross-replica compatibility
            # with the shared package, but the op resolves its own slot live.
            to_name = _concrete_input_name(dst.get("inputs"), in_idx)
            if to_name is not None:
                op["to_name"] = to_name
    return apply_op(workflow, op, graph), op


def _interior_link_scope(workflow: dict, from_node: Any, to_node: Any) -> dict | None:
    """The definition both endpoints of a connect live in, when they are two
    interior nodes of ONE subgraph instance (``70/2005`` -> ``70/2011``).

    Returns ``{"path", "definition", "src", "dst"}`` — ``path`` is the
    instance path (``["70"]``, or ``["70", "5"]`` nested) — or ``None`` when
    the endpoints are not both interior to the same instance, so the caller's
    top-level and boundary handling applies unchanged. Such a link crosses no
    boundary: it lives in the definition's own ``links``.

    Raises when the definition is shared by more than one instance: a link
    written into a shared definition rewires every instance at once, which the
    doc host refuses (``rejectSharedInteriorDefinition``), so the CLI refuses
    it the same way rather than minting an op no replica will apply.
    """
    from comfy_cli.cql import engine as _engine

    ends = []
    for endpoint in (from_node, to_node):
        text = str(endpoint)
        if _find_by_str(workflow, text) is not None:
            return None  # a literal top-level node id
        if _engine._SUBGRAPH_PATH_SEP in text:
            segments = _engine.split_node_path(workflow, text)
        elif ":" in text:
            segments = text.split(":")
        else:
            return None
        if len(segments) < 2:
            return None
        ends.append(segments)
    (src_path, dst_path) = ends
    if src_path[:-1] != dst_path[:-1]:
        return None
    path = src_path[:-1]
    try:
        host = _navigate_subgraph_path(workflow, path)
    except ValueError:
        return None
    defs_by_id = _engine._subgraph_defs_by_id(workflow)
    definition = defs_by_id.get(str(host.get("type", "")))
    if definition is None:
        return None
    nodes = {str(n.get("id")): n for n in definition.get("nodes") or [] if isinstance(n, dict)}
    src, dst = nodes.get(str(src_path[-1])), nodes.get(str(dst_path[-1]))
    if src is None or dst is None:
        return None  # the boundary error names what the definition holds
    instances = _definition_instance_count(workflow, str(host.get("type", "")))
    if instances > 1:
        raise ValueError(
            f"subgraph {'/'.join(path)} shares its definition {definition.get('id')} with "
            f"{instances} instances, so a link inside it would rewire all {instances} at once — "
            "connect refuses that; edit a single-instance copy (unpack or duplicate the subgraph in the editor)"
        )
    return {"path": [str(seg) for seg in path], "definition": definition, "src": src, "dst": dst}


def _interior_disconnect_scope(workflow: dict, to_node: Any) -> dict | None:
    """Resolve one interior disconnect destination without crossing its boundary.

    Invalid paths return ``None`` so the existing boundary error can explain
    them. A shared definition is refused for the same reason as an interior
    connect: mutating it would rewire every live instance.
    """
    from comfy_cli.cql import engine as _engine

    text = str(to_node)
    if _find_by_str(workflow, text) is not None:
        return None
    if _engine._SUBGRAPH_PATH_SEP in text:
        segments = _engine.split_node_path(workflow, text)
    elif ":" in text:
        segments = text.split(":")
    else:
        return None
    if len(segments) < 2:
        return None
    path = segments[:-1]
    try:
        host = _navigate_subgraph_path(workflow, path)
    except ValueError:
        return None
    definition = _engine._subgraph_defs_by_id(workflow).get(str(host.get("type", "")))
    if definition is None:
        return None
    dst = next(
        (
            node
            for node in definition.get("nodes") or []
            if isinstance(node, dict) and str(node.get("id")) == str(segments[-1])
        ),
        None,
    )
    if dst is None:
        return None
    instances = _definition_instance_count(workflow, str(host.get("type", "")))
    if instances > 1:
        raise ValueError(
            f"subgraph {'/'.join(path)} shares its definition {definition.get('id')} with "
            f"{instances} instances, so disconnecting a link inside it would rewire all {instances} at once — "
            "disconnect refuses that; edit a single-instance copy (unpack or duplicate the subgraph in the editor)"
        )
    return {"path": [str(seg) for seg in path], "definition": definition, "dst": dst}


def _demote_promotions_backing_target(workflow, host, definition, target, graph, path):
    """Plan the removal of every promotion backed by `target`, without mutating.

    The plan carries stable identities, not values: the removed input names
    and, for every surviving widget-backed input, its name. The applier
    derives the surviving slots from the live document, so a concurrent
    survivor write survives the demotion instead of being overwritten by a
    creation-time snapshot, and two demotions of sibling inputs compose.

    A legacy survivor is only addressable once the proxy migration has run,
    so the plan additionally carries the flushed replica's surviving names;
    the applier replays the migration with its planned repair ids and then
    filters by identity. Returns `None` when the target backs nothing.
    """
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    target_id = str(target.get("id"))
    defs = _engine._subgraph_defs_by_id(workflow)
    backed_declared = [
        p
        for p in _promoted.promoted_inputs(definition, defs)
        if p.is_widget and (p.source_node is not None and str(p.source_node) == target_id)
    ]
    proxy = (host.get("properties") or {}).get("proxyWidgets") or []
    backed_proxy = [
        str(entry[1]) for entry in proxy if isinstance(entry, list) and len(entry) >= 2 and str(entry[0]) == target_id
    ]
    if not backed_declared and not backed_proxy:
        return None

    removed = {p.name for p in backed_declared} | set(backed_proxy)
    surviving = [p.name for p in _promoted.promoted_inputs(definition, defs) if p.is_widget and p.name not in removed]

    # The flush needs the catalog and derives the minted ids from the
    # instance path; plan both here so the applier replays verbatim. The
    # surviving names are the ones that exist after the flush (a declared
    # survivor may be a minted input the current map does not know yet).
    repair_ids = None
    if _promoted._proxy_tuples(host):
        if graph is None:
            raise ValueError(
                f"node {'/'.join([*path, target_id])} backs the promoted widget(s) {sorted(removed)} of subgraph "
                f"{'/'.join(path)} behind legacy proxyWidgets entries; removing them needs the node "
                "catalog — pass a catalog so the legacy layout can be migrated first"
            )
        migration_entries = _promoted.plan_proxy_migration(workflow, host, graph, defs)
        repair_ids = _promoted.plan_repair_ids([str(seg) for seg in path], migration_entries)
        work = copy.deepcopy(workflow)
        replica_host = _navigate_subgraph_path(work, [str(seg) for seg in path])
        replica_defs = _engine._subgraph_defs_by_id(work)
        replica_definition = replica_defs.get(str(replica_host.get("type", "")))
        _promoted.flush_proxy_migration(
            work,
            replica_host,
            graph,
            ids=repair_ids,
            instance_path=[str(seg) for seg in path],
        )
        # The migration renames the target's own entries: a widget name the
        # definition already declares (another node's promotion, say) gets a
        # collision suffix, so the raw proxy names no longer address them.
        # The demoted inputs are the ones the deleted node still backs IN
        # THE REPLICA - by whatever name the migration gave them - or the
        # applier would remove the wrong node's promotion and keep the
        # deleted one's value (a legacy layout with two nodes exposing the
        # same widget name had exactly that inversion).
        removed = {
            p.name
            for p in _promoted.promoted_inputs(replica_definition, replica_defs)
            if p.is_widget and p.source_node is not None and str(p.source_node) == target_id
        }
        # A legacy PrimitiveNode promotion is not backed by its own node in
        # the migrated layout: the migration bypasses the primitive and wires
        # its consumers, so the promoted input's source_node names a
        # CONSUMER and the replica read above finds nothing. The migration
        # entry still knows the original (primitive) node, and its resolved
        # name is the declaration the demotion must remove - otherwise the
        # primitive is deleted while its proxy tuple and positional value
        # stay behind.
        removed |= {
            str(e.name)
            for e in migration_entries
            if getattr(e, "name", None) and str(getattr(e, "source_node", "")) == target_id
        }
        surviving = [
            p.name
            for p in _promoted.promoted_inputs(replica_definition, replica_defs)
            if p.is_widget and p.name not in removed
        ]

    # An ancestor whose values still sit in proxyWidgets order is a layout
    # this plan cannot read: the indices below are declaration-ordered while
    # that ancestor's array is proxy-ordered, so the realignment would read
    # the wrong slot (review finding). Reconciling an ancestor means flushing
    # its legacy tuples, which needs the catalog and per-ancestor repair ids
    # this plan does not carry yet - so refuse BEFORE anything mutates,
    # instead of demoting into a misalignment no later flush can repair.
    for depth in range(1, len(path)):
        ancestor = _navigate_subgraph_path(workflow, [str(seg) for seg in path[:depth]])
        if _promoted._proxy_tuples(ancestor):
            raise ValueError(
                f"node {'/'.join([*path, target_id])} backs a promoted widget of subgraph {'/'.join(path)} "
                f"whose ancestor at {'/'.join([*path[:depth]])} still holds legacy proxyWidgets entries; "
                "removing them needs that ancestor's value layout reconciled first (a catalog flush of "
                "its own tuples), which this operation does not carry yet"
            )

    # Ancestor hosts: for each depth, the pre-demote slot index of every
    # widget-backed ancestor input, aligned by depth (an unreachable
    # ancestor contributes an empty dict, never a skip, so the applier's
    # ``depth-1`` subscript keeps meaning "this ancestor"). The applier
    # uses these only while the live array still has the creation-time
    # length - which is exactly the case the LIVE ordinal cannot answer:
    # an unrelated op may have unbound a promoted input without realigning
    # the array, and the live ordinal then re-indexes the survivors onto
    # the head of the stale array (reading the WRONG value for every slot
    # after the gap). Once any demotion has realigned that ancestor, the
    # count no longer matches the plan and the live ordinal - read off the
    # document the concurrent writes resolved against - is the honest read.
    _promoted._invalidate_promotion_caches(defs, definition)
    ancestor_pre_indices: list[dict[str, int]] = []
    for depth in range(1, len(path)):
        ancestor = _navigate_subgraph_path(workflow, [str(seg) for seg in path[:depth]])
        ancestor_def = defs.get(str(ancestor.get("type", "")))
        if ancestor_def is None:
            ancestor_pre_indices.append({})
            continue
        ancestor_pre_indices.append(
            {pi.name: pi.value_index for pi in _promoted.promoted_inputs(ancestor_def, defs) if pi.is_widget}
        )

    return {
        "removed": sorted(removed),
        "surviving": surviving,
        "repair_ids": repair_ids,
        "ancestor_pre_indices": ancestor_pre_indices,
    }


def _interior_delete_scope(workflow: dict, node_id: Any, graph=None) -> dict | None:
    """Resolve an interior node delete to its owning single-instance definition."""
    from comfy_cli.cql import engine as _engine

    text = str(node_id)
    if _find_by_str(workflow, text) is not None:
        return None
    if _engine._SUBGRAPH_PATH_SEP in text:
        segments = _engine.split_node_path(workflow, text)
    elif ":" in text:
        segments = text.split(":")
    else:
        return None
    if len(segments) < 2:
        return None
    path = segments[:-1]
    try:
        host = _navigate_subgraph_path(workflow, path)
    except ValueError:
        return None
    definition = _engine._subgraph_defs_by_id(workflow).get(str(host.get("type", "")))
    if definition is None:
        return None
    target = next(
        (
            node
            for node in definition.get("nodes") or []
            if isinstance(node, dict) and str(node.get("id")) == str(segments[-1])
        ),
        None,
    )
    if target is None:
        return None
    instances = _definition_instance_count(workflow, str(host.get("type", "")))
    if instances > 1:
        raise ValueError(
            f"subgraph {'/'.join(path)} shares its definition {definition.get('id')} with "
            f"{instances} instances, so deleting a node inside it would mutate all {instances} at once — "
            "delete-node refuses that; edit a single-instance copy (unpack or duplicate the subgraph in the editor)"
        )
    # A promoted widget's value lives positionally in the host's
    # widgets_values (or, for a legacy promotion, in proxyWidgets order).
    # Deleting its source would shift every later value onto the wrong input,
    # so the promotion is removed first and the remaining values realigned,
    # leaving the delete to proceed (issue #1316).
    demote = _demote_promotions_backing_target(workflow, host, definition, target, graph, path)
    return {
        "path": [str(seg) for seg in path],
        "definition": definition,
        "target": target,
        "demote": demote,
    }


def _definition_instance_count(workflow: dict, def_id: str) -> int:
    """How many live instances of definition ``def_id`` the workflow holds.

    An instance inside another definition's body is live once per live
    instance of that enclosing definition, so a body's occurrences are
    multiplied by the enclosing definition's own count (two top-level ``O``
    whose body holds one ``I`` is two live ``I``). Each definition is counted
    once even though the index also keys it by name. A definition that
    instantiates itself, directly or through others, cannot be expanded; it
    counts as shared (2) so callers refuse to rewrite it.
    """
    from comfy_cli.cql import engine as _engine

    by_key = _engine._subgraph_defs_by_id(workflow)
    defs = list({id(sg): sg for sg in by_key.values()}.values())

    def occurrences(nodes: Any, target: dict) -> int:
        return sum(1 for n in nodes or [] if isinstance(n, dict) and by_key.get(str(n.get("type", ""))) is target)

    memo: dict[int, int] = {}
    in_progress: set[int] = set()

    def count(target: dict) -> int:
        key = id(target)
        if key in memo:
            return memo[key]
        if key in in_progress:
            raise _CyclicDefinition
        in_progress.add(key)
        try:
            total = occurrences(workflow.get("nodes"), target)
            for sg in defs:
                n = occurrences(sg.get("nodes"), target)
                if n:
                    total += n * count(sg)
        finally:
            in_progress.discard(key)
        memo[key] = total
        return total

    target = by_key.get(str(def_id))
    if target is None:
        return 0
    try:
        return count(target)
    except _CyclicDefinition:
        return 2


class _CyclicDefinition(Exception):
    """A subgraph definition instantiates itself, so its instances cannot be counted."""


def _connect_interior(
    workflow: dict, graph, scope: dict, from_slot: Any, to_slot: Any, *, actor: str, base_version: int
) -> tuple[dict, dict]:
    """Wire two interior nodes of one single-instance definition. Concrete
    slots only: the doc host's interior connect has no grow form, so a widget
    that is not already listed as an input is refused with the reason."""
    src, dst = scope["src"], scope["dst"]
    out_idx, link_type = _resolve_output_slot(src, graph, from_slot)
    in_idx, grow = _resolve_input_target(dst, graph, to_slot, link_type)
    if grow is not None or in_idx is None:
        raise ValueError(
            f"input {to_slot!r} of interior node {'/'.join(scope['path'])}/{dst.get('id')} is not an input slot "
            "the node lists; inside a subgraph connect can only wire an existing input"
        )
    dst_type = (dst.get("inputs") or [])[in_idx].get("type")
    if not _input_accepts(link_type, (dst.get("inputs") or [])[in_idx]):
        raise ValueError(
            f"type mismatch: {link_type} output of node {'/'.join(scope['path'])}/{src.get('id')} cannot connect "
            f"to {dst_type} input {(dst.get('inputs') or [])[in_idx].get('name')!r} of node "
            f"{'/'.join(scope['path'])}/{dst.get('id')}"
        )
    op = _new_op(
        "connect",
        actor,
        base_version,
        path=list(scope["path"]),
        link_id=mint_id(),
        from_node=src.get("id"),
        from_slot=out_idx,
        to_node=dst.get("id"),
        to_slot=in_idx,
        link_type=link_type,
    )
    grow_id = (dst.get("inputs") or [])[in_idx].get("grow_id")
    if grow_id is not None:
        op["grow_id"] = grow_id
    else:
        # Stable input identity for replay (see _input_slot_by_name).
        to_name = _concrete_input_name(dst.get("inputs"), in_idx)
        if to_name is not None:
            op["to_name"] = to_name
    return apply_op(workflow, op, graph), op


def _disconnect_interior(
    workflow: dict, graph, scope: dict, to_slot: Any, *, actor: str, base_version: int
) -> tuple[dict, dict]:
    """Disconnect one concrete input whose source is in the same definition."""
    dst = scope["dst"]
    in_idx = _resolve_input_slot(dst, graph, to_slot)
    inp = (dst.get("inputs") or [])[in_idx]
    link_id = inp.get("link")
    address = f"{'/'.join(scope['path'])}/{dst.get('id')}"
    if link_id is None:
        raise ValueError(f"input {to_slot!r} on interior node {address} is not connected")

    link = next(
        (row for row in scope["definition"].get("links") or [] if _interior_link_id(row) == link_id),
        None,
    )
    if isinstance(link, dict):
        origin_id = link.get("origin_id")
        target_id = link.get("target_id")
        target_slot = link.get("target_slot")
    elif isinstance(link, list) and len(link) >= 5:
        origin_id, target_id, target_slot = link[1], link[3], link[4]
    else:
        origin_id = target_id = target_slot = None
    node_ids = {str(node.get("id")) for node in scope["definition"].get("nodes") or [] if isinstance(node, dict)}
    if str(origin_id) not in node_ids or str(target_id) != str(dst.get("id")) or target_slot != in_idx:
        raise ValueError(
            f"link {link_id} on interior node {address} crosses the subgraph boundary or has no interior source — "
            "disconnect it through the subgraph instance's promoted input instead"
        )

    op = _new_op(
        "disconnect",
        actor,
        base_version,
        path=list(scope["path"]),
        link_id=link_id,
        to_node=dst.get("id"),
        to_slot=in_idx,
    )
    if inp.get("grow_id") is not None:
        op["grow_id"] = inp["grow_id"]
    elif "grow" not in op:
        # Stable input identity for replay (see _input_slot_by_name).
        to_name = _concrete_input_name(dst.get("inputs"), in_idx)
        if to_name is not None:
            op["to_name"] = to_name
    return apply_op(workflow, op, graph), op


def _apply_interior_connect(workflow: dict, op: dict) -> None:
    """Apply a ``connect`` carrying an instance ``path``: the link lives in the
    instance's definition. Same totality and LWW register as the top-level
    concrete branch, scoped to the definition (comfy-multi-player
    ``applyInteriorConnect``)."""
    from comfy_cli.cql import engine as _engine

    try:
        host = _navigate_subgraph_path(workflow, [str(seg) for seg in op["path"]])
    except ValueError:
        return  # instance concurrently deleted => delete wins
    definition = _engine._subgraph_defs_by_id(workflow).get(str(host.get("type", "")))
    if definition is None:
        return
    nodes = {str(n.get("id")): n for n in definition.get("nodes") or [] if isinstance(n, dict)}
    dst = nodes.get(str(op["to_node"]))
    if dst is None:
        return
    ins = dst.get("inputs")
    grow_id = op.get("grow_id")
    if grow_id is not None and isinstance(ins, list):
        to_idx = next(
            (index for index, inp in enumerate(ins) if isinstance(inp, dict) and inp.get("grow_id") == grow_id),
            None,
        )
    elif grow_id is None and op.get("to_name") is not None:
        # Identity replay: a demotion that removed this input compacted the
        # survivors, so the mint-time slot now addresses a different input
        # (or none), and the name is the stable identity. Two refusals:
        # a name that no longer exists lost to the demotion (delete wins),
        # and a name that resolved to a DIFFERENT slot than this op minted
        # is refused too - the LWW register is slot-keyed on both sides of
        # the wire, so an op minted before the compaction cannot claim the
        # register a post-compaction op minted against the same name holds;
        # letting it through would make the winner arrival-ordered, which
        # is the order dependence the register exists to remove. The shared
        # package no-ops this op (its minted slot does not exist there),
        # so refusing keeps the two implementations convergent, and the
        # single-writer path is unaffected: the demotion re-maps the
        # surviving link onto its shifted slot itself.
        to_idx = _input_slot_by_name(ins, op["to_name"])
        if to_idx is None or to_idx != op.get("to_slot"):
            return
    else:
        to_idx = op["to_slot"]
    if (
        not isinstance(ins, list)
        or not isinstance(to_idx, int)
        or isinstance(to_idx, bool)
        or not 0 <= to_idx < len(ins)
        or not isinstance(ins[to_idx], dict)
    ):
        return
    if not _lww_gate(workflow, op):
        return
    _lww_commit(workflow, op)
    if not isinstance(definition.get("links"), list):
        definition["links"] = []
    prev = ins[to_idx].get("link")
    if prev is not None and prev != op["link_id"]:
        _remove_interior_link(definition, prev)
    links = definition["links"]  # read after the removal, which rebuilds the list
    src = nodes.get(str(op["from_node"]))
    outs = (src or {}).get("outputs")
    from_slot = op["from_slot"]
    if (
        src is None
        or not isinstance(outs, list)
        or not isinstance(from_slot, int)
        or isinstance(from_slot, bool)
        or not 0 <= from_slot < len(outs)
        or not isinstance(outs[from_slot], dict)
    ):
        return
    if not any(_interior_link_id(lk) == op["link_id"] for lk in links):
        links.append(
            {
                "id": op["link_id"],
                "origin_id": op["from_node"],
                "origin_slot": from_slot,
                "target_id": op["to_node"],
                "target_slot": to_idx,
                "type": op["link_type"],
            }
        )
    ins[to_idx]["link"] = op["link_id"]
    if outs[from_slot].get("links") is None:
        outs[from_slot]["links"] = []
    if op["link_id"] not in outs[from_slot]["links"]:
        outs[from_slot]["links"].append(op["link_id"])


def _interior_link_id(link: Any) -> Any:
    """A definition link's id, whichever shape it is stored in (object or the
    top-level array form some exports use)."""
    if isinstance(link, dict):
        return link.get("id")
    if isinstance(link, list) and link:
        return link[0]
    return None


def _interior_link_endpoints(link: Any) -> tuple[Any, Any, Any]:
    """Return (origin node, target node, target slot) for either link shape."""
    if isinstance(link, dict):
        return link.get("origin_id"), link.get("target_id"), link.get("target_slot")
    if isinstance(link, list) and len(link) >= 5:
        return link[1], link[3], link[4]
    return None, None, None


def _remove_interior_link(definition: dict, link_id: Any) -> None:
    definition["links"] = [lk for lk in definition.get("links") or [] if _interior_link_id(lk) != link_id]
    # A replaced link from the input proxy is also listed on its boundary input.
    for boundary in definition.get("inputs") or []:
        if isinstance(boundary, dict) and isinstance(boundary.get("linkIds"), list):
            boundary["linkIds"] = [lid for lid in boundary["linkIds"] if lid != link_id]
    for n in definition.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("link") == link_id:
                inp["link"] = None
        for out in n.get("outputs") or []:
            if isinstance(out, dict) and link_id in (out.get("links") or []):
                out["links"] = [lid for lid in out["links"] if lid != link_id]


def clear(workflow: dict, *, actor: str = "cli", base_version: int = 0) -> tuple[dict, dict]:
    """Remove every node, link, and group in one op. last_node_id/last_link_id
    are preserved so ids minted after a clear stay monotonic (id reuse would
    let a merge resurrect a deleted node's identity)."""
    removed = [n.get("id") for n in workflow.get("nodes") or [] if isinstance(n, dict)]
    op = _new_op("clear", actor, base_version, removed_nodes=removed)
    return apply_op(workflow, op, None), op


def reset_doc(workflow: dict, *, actor: str = "cli", base_version: int = 0) -> tuple[dict, dict]:
    """Reset the whole document to the empty baseline (op-vocabulary-v1 §1.6).

    Not ``clear``. ``clear`` empties the graph but PRESERVES the id high-water
    marks and the applied-op bookkeeping, so it is an ordinary edit that merges
    with concurrent ops. ``reset_doc`` drops those too: it is a **history
    barrier**, and ops minted against a pre-reset ``base_version`` do not replay
    across it.

    That is why the CLI surface guards it behind an explicit ``--confirm`` and
    why it is standalone-only — there is no safe way to fold "forget everything
    that ever applied" into the middle of a batch.
    """
    removed = [n.get("id") for n in workflow.get("nodes") or [] if isinstance(n, dict)]
    op = _new_op("reset_doc", actor, base_version, removed_nodes=removed)
    return apply_op(workflow, op, None), op


# ---------------------------------------------------------------------------
# Bulk writers — expressing a whole-file replacement as ops (V1-038)
# ---------------------------------------------------------------------------


class NotExpressibleError(ValueError):
    """A graph the frozen v1 vocabulary cannot express as one op batch.

    Raised by :func:`replace_ops` INSTEAD of returning a partial batch. A
    partial batch is the dangerous answer: it applies cleanly and leaves a
    document that is not the graph the caller asked for. The caller is expected
    to fall back to whatever whole-document path it had before (the cloud
    agent re-mints), and to say why.

    Two reasons reach it. The graph may use STRUCTURE no frozen op kind can
    create (a subgraph definition, a canvas group, a reroute point). Or the
    translation may simply be too LONG — more than ``_MAX_OPS_PER_BATCH`` ops,
    which the shared applier refuses whole. Both are "there is no legal batch
    for this graph", and both want the same caller behaviour, so they share the
    type rather than making every caller learn a second one.
    """


def _inexpressible_reason(workflow: dict) -> str | None:
    """Why ``workflow`` cannot be rebuilt from add_node/connect ops, or None.

    The frozen vocabulary cannot create a canvas group or a reroute point, so a
    graph that carries either is not reconstructible from ops. Enumerated
    positively (a closed list of things we know we CAN'T do) rather than by
    trying and checking, so an unexpressible template fails before it has
    written anything.
    """
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        return "not a frontend-format workflow (no `nodes` list) — only the save/UI format can be op-ified"
    if workflow.get("groups"):
        return "the workflow contains canvas groups, which no frozen op kind can create"
    definitions = workflow.get("definitions")
    if definitions is not None and not isinstance(definitions, dict):
        return "the workflow's `definitions` is not an object, so it is not a frontend-format workflow"
    if definitions and definitions.get("subgraphs"):
        return "the workflow contains subgraph definitions, which only cmp can project into ops"
    extra = workflow.get("extra")
    if isinstance(extra, dict) and (extra.get("reroutes") or extra.get("linkExtensions")):
        return "the workflow contains reroute points, which no frozen op kind can create"
    for node in workflow["nodes"]:
        # `type` must be a non-empty STRING, not merely truthy: a malformed
        # `["Note"]` would otherwise reach the authorable-set membership test
        # below and surface as TypeError instead of this contract's reason.
        if (
            not isinstance(node, dict)
            or node.get("id") is None
            or not isinstance(node.get("type"), str)
            or not node["type"]
        ):
            return "the workflow contains a node with no id or no type"
    for link in workflow.get("links") or []:
        if not isinstance(link, list) or len(link) < 5:
            return "the workflow contains a link that is not a [id, from, from_slot, to, to_slot, type] tuple"
    return None


def _slot_ref(node: dict, slots_key: str, index: Any, alias: str) -> str:
    """`$alias.<slot>` for a spec-form connect, preferring the slot NAME.

    Names are the canonical reference form and survive slot reordering; the
    index is the fallback for a node whose slot list the template omits.
    A dotted autogrow name (``images.image0``) is emitted verbatim: an alias
    never contains a dot, and ``_split_ref_slot`` partitions on the FIRST one,
    so the whole remainder — dots and all — is handed back as the slot. Falling
    back to the index for those instead broke the §8.8 one-artifact/two-consumers
    contract, because ``apply_specs`` re-mints each node from the catalog and a
    fresh node has no grown slot at that index (Comfy-Org/comfy-cli#1034).
    """
    slots = node.get(slots_key)
    if isinstance(slots, list) and isinstance(index, int) and 0 <= index < len(slots):
        name = (slots[index] or {}).get("name") if isinstance(slots[index], dict) else None
        if isinstance(name, str) and name:
            return f"${alias}.{name}"
    return f"${alias}.{index}"


def _alias_for(class_type: str, used: dict[str, int]) -> str:
    """A deterministic, batch-unique alias for a node — `ksampler`, `ksampler_2`."""
    base = re.sub(r"[^a-z0-9_]", "", str(class_type).lower()) or "node"
    used[base] = used.get(base, 0) + 1
    return base if used[base] == 1 else f"{base}_{used[base]}"


def replace_ops(old: dict, new: dict, *, actor: str = "cli", base_version: int = 0) -> list[dict]:
    """The stamped op batch that turns ``old`` into ``new``.

    This is what makes a BULK WRITER (a template fetch, a saved-workflow open)
    an attributed, incremental edit instead of a whole-document replacement.
    Without it the only way to land a replaced canvas in a shared document is to
    re-seed it — and §8.6 is explicit that independently re-seeding a base is
    the one thing a replica must never do, because the duplicate identities
    only show up on the first merge.

    Shape: ``delete_node`` for everything currently in ``old`` (in order), then
    ``add_node`` for every node in ``new``, then ``connect`` for every link.
    Widget values need no ``set_widget`` ops — they ride inside the ``add_node``
    payload, which §8.5 makes authoritative at replay.

    **Identity is re-minted, never inherited.** Template graphs are numbered
    from small frontend counters (1, 2, 3…); replaying those ids into a live
    document would reuse identities a concurrent replica may still hold, which
    §1.5 calls out as letting a merge resurrect a deleted node. Every node and
    link gets a fresh ``mint_id`` and every interior reference is remapped onto
    it.

    **Dual-shape on purpose.** Each returned dict is a fully minted op (``op_id``
    / ``actor`` / ``stamp`` + the kind's minted fields) AND carries that kind's
    SPEC keys (``class_type``/``at``/``as``, ``from``/``to``, ``node``). So the
    same array replays through :func:`apply_op` losslessly *and* is accepted
    verbatim by :func:`apply_specs` — one artifact, both consumers. The two are
    not equivalent: ``apply_specs`` re-mints each node from the live catalog, so
    it reproduces the STRUCTURE (classes + wiring) while the op path reproduces
    the graph exactly, widget values included.

    :raises NotExpressibleError: ``new`` uses structure no frozen op can create,
        or its translation needs more than ``_MAX_OPS_PER_BATCH`` ops.
    """
    reason = _inexpressible_reason(new)
    if reason:
        raise NotExpressibleError(reason)

    ops: list[dict] = []
    old_links = [link for link in (old.get("links") or []) if isinstance(link, list) and len(link) >= 5]
    for node in old.get("nodes") or []:
        if not isinstance(node, dict) or node.get("id") is None:
            continue
        nid = node["id"]
        ops.append(
            _new_op(
                "delete_node",
                actor,
                base_version,
                node_id=nid,
                removed_links=[link[0] for link in old_links if link[1] == nid or link[3] == nid],
                # spec key, so apply_specs dispatches the same entry
                node=nid,
            )
        )

    node_ids: dict[Any, int] = {n["id"]: mint_id() for n in new["nodes"]}
    link_ids: dict[Any, int] = {link[0]: mint_id() for link in (new.get("links") or [])}
    aliases: dict[Any, str] = {}
    used: dict[str, int] = {}

    for original in new["nodes"]:
        node = copy.deepcopy(original)
        node["id"] = node_ids[original["id"]]
        for slot in node.get("inputs") or []:
            if isinstance(slot, dict) and slot.get("link") is not None:
                slot["link"] = link_ids.get(slot["link"])
        for slot in node.get("outputs") or []:
            if isinstance(slot, dict) and isinstance(slot.get("links"), list):
                slot["links"] = [link_ids[x] for x in slot["links"] if x in link_ids]
        alias = _alias_for(original.get("type"), used)
        aliases[original["id"]] = alias
        pos = original.get("pos")
        spec_keys: dict[str, Any] = {"at": pos, "as": alias, "allow_deprecated": True}
        if original.get("type") in AUTHORABLE_VIRTUAL_NODE_TYPES:
            # The op half carries the full node, but the SPEC half is what
            # `apply_specs` replays (`templates fetch --emit-ops` → `apply`), and
            # a note's only content is its positional body — without `text` here
            # the replay remints every note as "".
            spec_keys["text"] = _note_text(original)
        ops.append(
            _new_op(
                "add_node",
                actor,
                base_version,
                node_id=node["id"],
                class_type=original.get("type"),
                pos=pos,
                node=node,
                # spec keys; the node already existed, so a deprecated class replays
                **spec_keys,
            )
        )

    by_original_id = {n["id"]: n for n in new["nodes"]}
    for link in new.get("links") or []:
        lid, from_node, from_slot, to_node, to_slot = link[0], link[1], link[2], link[3], link[4]
        if from_node not in node_ids or to_node not in node_ids:
            # A link to a node the graph does not contain is already broken in
            # the source; dropping it is the faithful translation of a graph the
            # canvas would render with a dangling edge.
            continue
        ops.append(
            _new_op(
                "connect",
                actor,
                base_version,
                link_id=link_ids[lid],
                from_node=node_ids[from_node],
                from_slot=from_slot,
                to_node=node_ids[to_node],
                to_slot=to_slot,
                link_type=link[5] if len(link) > 5 else None,
                # spec keys
                **{
                    "from": _slot_ref(by_original_id[from_node], "outputs", from_slot, aliases[from_node]),
                    "to": _slot_ref(by_original_id[to_node], "inputs", to_slot, aliases[to_node]),
                },
            )
        )
    # The batch is counted at the end rather than predicted up front because the
    # exact length is only known here (a link to a node `new` does not contain is
    # dropped above, so it costs no op), and nothing has left the function yet —
    # the ops exist only in this local list. Returning a longer batch would hand
    # the caller an artifact the shared applier rejects whole as `malformed_op`,
    # which is the same "it applies cleanly nowhere" answer a partial batch is.
    if len(ops) > _MAX_OPS_PER_BATCH:
        raise NotExpressibleError(
            f"the workflow needs {len(ops)} ops, more than the {_MAX_OPS_PER_BATCH}-op batch limit "
            "(delete_node per existing node, add_node per node, connect per link)"
        )
    # The batch length is only the outer bound. These ops are built here and
    # handed straight to a caller — unlike `apply_specs`', every one of which
    # goes through `apply_op` and is canonicalized there — so nothing had
    # checked the PER-OP payload bounds (§20.3: depth 64, 4,096 entries, 262,144
    # cost). A node with an outsized `widgets_values`, or a `delete_node` whose
    # `removed_links` runs past the entry cap, produced a batch this function
    # presented as the legal translation of the graph and the shared applier
    # then refused as `malformed_op`: the same mint-then-refuse shape one level
    # down. Canonicalized rather than digested, since the refusal is the whole
    # point and the hash is not needed.
    for i, minted in enumerate(ops):
        try:
            _canonical_op(minted)
        except ValueError as e:
            raise NotExpressibleError(f"op #{i} ({minted['op']}) is not a legal op payload: {e}") from e
    return ops


def insert_workflow(
    workflow: dict,
    template: dict,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Structurally validate and emit an insert op without applying it.

    The CLI deliberately preserves all source IDs. Per the vetoable contract
    decision recorded in the TDD, cmp owns deterministic ID remapping from the
    op envelope ID when it applies this payload.
    """
    if not isinstance(template, dict):
        raise ValueError("insert_workflow workflow must be a JSON object")
    if "nodes" not in template:
        raise ValueError("insert_workflow missing required field: nodes")
    for field in ("nodes", "links", "groups"):
        if field in template and not isinstance(template[field], list):
            raise ValueError(f"insert_workflow field {field} must be an array")
    if "definitions" in template and not isinstance(template["definitions"], dict):
        raise ValueError("insert_workflow field definitions must be an object")
    inserted = copy.deepcopy(template)
    # The template arrives with whatever absolute `pos` values it was
    # authored/exported with, which can sit thousands of pixels from this
    # graph's own nodes. Rebase the whole block beside the existing graph
    # (see layout.rebase_template) so it doesn't land as a disconnected
    # cluster on canvas; IDs and internal relative layout are untouched.
    layout.rebase_template(workflow.get("nodes") or [], inserted)
    return workflow, _new_op("insert_workflow", actor, base_version, workflow=inserted)


def delete_node(
    workflow: dict,
    graph,
    node_id: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Delete a node, enriching a not-found error with the list of node ids that
    exist (see :func:`_enrich_resolution_error`)."""
    node_id = _template_id(workflow, node_id, graph)
    try:
        return _delete_node_impl(workflow, graph, node_id, actor=actor, base_version=base_version)
    except ValueError as e:
        raise _enrich_resolution_error(e, workflow, graph) from e


def _delete_node_impl(
    workflow: dict,
    graph,
    node_id: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    interior = _interior_delete_scope(workflow, node_id, graph)
    if interior is not None:
        target_id = interior["target"]["id"]
        removed = [
            _interior_link_id(link)
            for link in interior["definition"].get("links") or []
            if str(_interior_link_endpoints(link)[0]) == str(target_id)
            or str(_interior_link_endpoints(link)[1]) == str(target_id)
        ]
        op = _new_op(
            "delete_node",
            actor,
            base_version,
            path=interior["path"],
            node_id=target_id,
            removed_links=removed,
            demote_promotions=interior.get("demote"),
        )
        return apply_op(workflow, op, graph), op
    _require(workflow, node_id)
    removed = [ln[0] for ln in workflow.get("links") or [] if ln[1] == node_id or ln[3] == node_id]
    op = _new_op("delete_node", actor, base_version, node_id=node_id, removed_links=removed)
    return apply_op(workflow, op, graph), op


# ---------------------------------------------------------------------------
# recipes — a parameterized op-batch. A recipe is `{params?, ops:[...]}`; a bare
# list is a param-less batch. `${name}` placeholders in op values are filled from
# `--param`. Validation is strict: a required param with no value, an unknown
# param, or a `${name}` the recipe didn't declare all fail — never a silent blank.
# ---------------------------------------------------------------------------

_PARAM_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class RecipeError(ValueError):
    """A recipe or its parameters are malformed."""


def parse_recipe(doc: Any) -> tuple[list, dict]:
    """Split a recipe document into (ops, params_decl). Accepts a bare op list."""
    if isinstance(doc, list):
        return doc, {}
    if isinstance(doc, dict) and isinstance(doc.get("ops"), list):
        return doc["ops"], (doc.get("params") or {})
    raise RecipeError("recipe must be a JSON array of ops, or an object with an `ops` array")


def resolve_params(params_decl: dict, provided: dict[str, str]) -> dict[str, Any]:
    """Type-coerce provided values against the declared params. Errors on an
    unknown param, or a declared param with neither a value nor a default."""
    unknown = sorted(set(provided) - set(params_decl))
    if unknown:
        raise RecipeError(f"unknown --param {unknown}; recipe declares {sorted(params_decl)}")
    out: dict[str, Any] = {}
    for name, decl in params_decl.items():
        decl = decl if isinstance(decl, dict) else {}
        if name in provided:
            out[name] = _coerce_param(provided[name], decl.get("type", "string"), name)
        elif "default" in decl:
            out[name] = decl["default"]
        else:
            raise RecipeError(f"missing required --param {name!r}")
    return out


def _coerce_param(raw: str, type_name: str, name: str) -> Any:
    if type_name == "int":
        try:
            return int(raw)
        except ValueError as e:
            raise RecipeError(f"--param {name}: expected int, got {raw!r}") from e
    if type_name in ("float", "number"):
        try:
            return float(raw)
        except ValueError as e:
            raise RecipeError(f"--param {name}: expected number, got {raw!r}") from e
    if type_name in ("bool", "boolean"):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise RecipeError(f"--param {name}: expected bool, got {raw!r}")
    return raw  # string (the default)


def substitute_params(ops: list, params: dict[str, Any]) -> list:
    """Replace `${name}` in op values. A value that is exactly `${name}` takes the
    param's real (typed) value; embedded refs interpolate as text. An undeclared
    `${name}` is an error, not a blank."""

    def sub(value: Any) -> Any:
        if isinstance(value, str):
            whole = _PARAM_REF.fullmatch(value)
            if whole:
                return _param(whole.group(1), params)
            return _PARAM_REF.sub(lambda m: str(_param(m.group(1), params)), value)
        if isinstance(value, list):
            return [sub(v) for v in value]
        if isinstance(value, dict):
            return {k: sub(v) for k, v in value.items()}
        return value

    def sub_op(op: Any) -> Any:
        # A note's `text` is free-form prose for a human reader, not an op
        # value: a recipe note saying "seed is ${seed}" must not blow up (or
        # get rewritten) because of a literal dollar sign. Everything else on
        # the add_node entry still interpolates.
        if isinstance(op, dict) and op.get("op") == "add_node" and isinstance(op.get("text"), str):
            return {k: (v if k == "text" else sub(v)) for k, v in op.items()}
        return sub(op)

    return [sub_op(op) for op in ops]


def _param(name: str, params: dict[str, Any]) -> Any:
    if name not in params:
        raise RecipeError(f"recipe references undeclared param ${{{name}}}")
    return params[name]


def _capture_saved_widget_order(node: dict, graph, node_type: str) -> list[str] | None:
    try:
        return saved_widget_order(node, graph, node_type)
    except SavedWidgetLayoutError as exc:
        raise RecipeError(f"node {node.get('id')}: {exc}") from exc


def _dropped_decoration_warnings(workflow: dict) -> list[dict]:
    """Report the canvas decoration ``capture`` cannot carry into a recipe.

    ``_inexpressible_reason`` enumerates exactly three structures no frozen op
    kind can create: a subgraph definition, a canvas group, and a native reroute
    point. ``capture_recipe`` refuses the first outright (``RecipeError``) and
    rebuilds nothing of the other two — so without this the caller got a clean
    recipe and found out by looking at the canvas. That is the "build one copy of
    a repeated branch, capture it, re-apply per copy" path, where every copy
    comes back unframed and unrouted.

    Neither loss is an error. The recipe is built from ``nodes``/``links`` and is
    byte-identical with or without this function, so a graph that captured before
    these warnings existed must still capture — including a malformed one. Hence
    ``group_field_malformed`` instead of a raise: ``_load_workflow_or_fail``
    validates ``nodes``/``links`` only, so ``{"groups": 1}`` reaches here and
    used to raise an uncaught ``TypeError`` out of a ``capture_cmd`` that catches
    only ``RecipeError``, while a string or dict iterated into nothing and
    reported nothing at all.

    Every message is composed around text the document chose (a group ``title``),
    so a Rich sink owes it ``sanitize_markup`` — see ``_warning_text`` in
    ``command.workflow_edit``. The dicts here stay unescaped for JSON consumers.
    """
    warnings: list[dict] = []

    # Presence and type, NOT truthiness: `{"groups": false}` / `0` / `""` / `{}`
    # are each a present field of the wrong shape, and a truthiness test would
    # fold them in with an absent one and report nothing — the same silent loss
    # this function exists to end. An absent field and `[]` stay warning-free,
    # because both honestly mean "no groups here".
    groups_field = workflow.get("groups")
    if "groups" in workflow and not isinstance(groups_field, list):
        found = type(groups_field).__name__
        warnings.append(
            {
                "code": "group_field_malformed",
                "found_type": found,
                "message": (
                    f"workflow field `groups` is {found}, not an array — capture cannot tell whether any "
                    "canvas group was dropped; the recipe itself is unaffected"
                ),
            }
        )
        groups_field = None
    captured_groups = [g for g in (groups_field or []) if isinstance(g, dict)]
    if captured_groups:
        titles = [g.get("title") for g in captured_groups if isinstance(g.get("title"), str)]
        shown = titles[:3]
        named = ", ".join(repr(t) for t in shown)
        # The ellipsis counts `captured_groups`, not `titles`: an untitled group
        # is still a dropped group, so 5 groups of which 3 are titled must not
        # print three names and read as the complete list.
        more = ", …" if len(captured_groups) > len(shown) else ""
        warnings.append(
            {
                "code": "group_dropped",
                "count": len(captured_groups),
                "titles": titles,
                "message": (
                    f"capture dropped {len(captured_groups)} canvas group(s)"
                    + (f" ({named}{more})" if named else "")
                    + " — no op kind creates a group, so a recipe cannot rebuild one and every copy "
                    "`apply` lays down will be unframed; insert a whole workflow carrying `groups` "
                    "instead if the frames matter"
                ),
            }
        )

    # A native reroute is NOT the `Reroute` node capture splices through: it is a
    # waypoint in `extra.reroutes` bound to a link by `extra.linkExtensions`, and
    # capture never reads `extra`. Because the link keeps its real source and
    # target, the rebuilt graph already executes identically — only the routing a
    # user laid out disappears. `extra` is as unvalidated as `groups`, so count
    # what is countable and report the loss either way.
    extra = workflow.get("extra")
    reroutes = extra.get("reroutes") if isinstance(extra, dict) else None
    link_extensions = extra.get("linkExtensions") if isinstance(extra, dict) else None
    if reroutes or link_extensions:
        count = len(reroutes) if isinstance(reroutes, list) else None
        headline = (
            f"capture dropped {count} native reroute point(s)"
            if count is not None
            else "capture dropped the workflow's native reroute points"
        )
        warnings.append(
            {
                "code": "reroute_dropped",
                "count": count,
                "message": (
                    headline + " — no op kind creates one, so the links a recipe rebuilds run straight from "
                    "source to target and every copy `apply` lays down will be unrouted; the executable "
                    "graph is unchanged, only the waypoints are gone"
                ),
            }
        )
    return warnings


def capture_recipe(workflow: dict, graph, name: str = "captured", lift: dict | None = None) -> tuple[dict, list[dict]]:
    """Project a UI-format graph into a recipe — the op-batch that rebuilds it
    (add_node + non-default set_widget + connect). The inverse of `apply`:
    `apply(empty, capture(wf))` reproduces `wf`. Top-level nodes only.
    Returns ``(recipe, warnings)``.

    UI-only node types (:data:`UI_ONLY_NODE_TYPES`) never reach the API and
    ``add_node`` refuses to mint them, so capturing them verbatim produced
    recipes ``apply`` could not run — one MarkdownNote in the source discarded
    the whole atomic batch. capture therefore SKIPS them, preserving the data
    flow they carried so the rebuilt graph's API prompt is unchanged:

      * links THROUGH ``Reroute`` and ``GetNode``→``SetNode`` chains are
        spliced to the real upstream source;
      * a ``PrimitiveNode``'s value lands as the fed widget's captured value;
      * pure annotations (``Note``/``MarkdownNote``) simply drop.

    Each skipped node (and any link that could not be spliced) is reported in
    ``warnings`` — the recipe rebuilds the executable graph, not the canvas
    decoration. Canvas groups and native reroute points are dropped for the same
    reason and reported as ``group_dropped`` / ``reroute_dropped``: no frozen op
    kind creates either, so the copies a recipe lays down are unframed and
    unrouted. A ``groups`` field that is not an array is reported as
    ``group_field_malformed`` rather than raising — the recipe comes from
    ``nodes``/``links`` and is unaffected by it.

    `lift` maps `(node_id, widget_name) -> param_name`: those widgets become
    `${param_name}` holes (with a `params` header entry defaulting to the current
    value) even if the value equals the node default — so the fields you want to
    vary are actually parameterizable. No auto-parameterization otherwise."""
    definitions = workflow.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    if isinstance(subgraphs, list) and subgraphs:
        raise RecipeError("capture does not support subgraphs yet — edit/flatten top-level nodes first")
    lift = lift or {}
    all_nodes = [n for n in (workflow.get("nodes") or []) if isinstance(n, dict) and "id" in n]
    by_id = {n["id"]: n for n in all_nodes}
    nodes = [n for n in all_nodes if n.get("type") not in UI_ONLY_NODE_TYPES]
    ui_nodes = [n for n in all_nodes if n.get("type") in UI_ONLY_NODE_TYPES]
    group_entries = {}

    for node in nodes:
        m = graph.node(node.get("type", ""))
        if m is None:
            continue
        try:
            entries = _validate_dynamic_group_layout(node, m)
        except DynamicGroupBindingError as e:
            raise RecipeError(f"node {node['id']}: {e}") from e
        if entries is not None:
            group_names = {p.name for p in m.inputs if p.is_dynamic_group}
            group_entries[node["id"]] = [e for e in entries if e.owner in group_names]
        values = node.get("widgets_values")
        if entries is not None and isinstance(values, dict):
            missing = [
                e.name
                for e in group_entries[node["id"]]
                if e.port is not None and e.port.raw_spec is not None and e.name not in values
            ]
            if missing:
                # add_node and resize materialize defaults; recipe ops cannot remove a saved field.
                raise RecipeError(f"node {node['id']}: capture cannot preserve omitted DynamicGroup fields {missing}")

    # Validate lift targets up front — no silently-ignored typos.
    for (node_id, widget), _pname in lift.items():
        node = by_id.get(node_id)
        if node is None:
            raise RecipeError(f"--param target node {node_id!r} not in workflow")
        if node.get("type") in UI_ONLY_NODE_TYPES:
            raise RecipeError(
                f"--param target node {node_id} is a UI-only {node.get('type')} — capture skips it (it never reaches the API)"
            )
        # Editable names only: an injected slot (``upload``) owns a position
        # but no value, and apply would refuse it anyway — say so up front.
        node_type = node.get("type", "")
        values = _widgets_as_positional(node.get("widgets_values"), graph, node_type)
        saved_names = _capture_saved_widget_order(node, graph, node_type)
        if widget not in graph.editable_widget_names(node_type, values, saved_names):
            raise RecipeError(f"--param target {node_id}.{widget!r}: not an editable widget on {node.get('type')}")
        saved_values = node.get("widgets_values")
        if isinstance(saved_values, dict) and widget not in saved_values:
            if any(e.name == widget for e in group_entries.get(node_id, [])):
                raise RecipeError(f"--param target {node_id}.{widget!r}: no saved DynamicGroup value to lift")

    warnings: list[dict] = _dropped_decoration_warnings(workflow)
    for n in ui_nodes:
        warnings.append(
            {
                "code": "ui_only_node_skipped",
                "node_id": n["id"],
                "class_type": n.get("type"),
                "message": (
                    f"{n.get('type')} (id {n['id']}) is UI-only and never reaches the API — capture skips it "
                    "by design (the recipe rebuilds the executable graph, not canvas decoration); "
                    "data flow through it (if any) is spliced to the real source"
                ),
            }
        )

    links = [ln for ln in (workflow.get("links") or []) if isinstance(ln, list) and len(ln) >= 5]
    # link_id -> (source_id, source_slot). Node identity is compared as a STRING
    # (amendment v1.2) — ids are legitimately either JSON type.
    # Link ids are ints, or strings once the doc host's insert_workflow remapped them.
    link_map = {ln[0]: (ln[1], ln[2]) for ln in links if isinstance(ln[0], (int, str))}
    node_by_sid = {str(n["id"]): n for n in all_nodes}

    def _first_input_source(n: dict) -> tuple[Any, Any] | None:
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict):
                lid = inp.get("link")
                if isinstance(lid, (int, str)) and lid in link_map:
                    return link_map[lid]
        return None

    # Same upstream-resolution model as workflow_to_api's tracers: hop through
    # Reroute chains and GetNode -> SetNode pairs; a seen-set guards cycles.
    reroute_src: dict[str, tuple[Any, Any]] = {}
    set_src: dict[str, tuple[Any, Any]] = {}
    get_var: dict[str, str] = {}
    prim_val: dict[str, Any] = {}
    for n in ui_nodes:
        t = n.get("type")
        if t == "Reroute":
            src = _first_input_source(n)
            if src is not None:
                reroute_src[str(n["id"])] = src
        elif t in ("SetNode", "GetNode"):
            w = n.get("widgets_values")
            var = w[0] if isinstance(w, list) and w else None
            if not isinstance(var, str) or not var:
                continue
            if t == "GetNode":
                get_var[str(n["id"])] = var
            else:
                src = _first_input_source(n)
                if src is not None:
                    set_src[var] = src
        elif t == "PrimitiveNode":
            w = n.get("widgets_values")
            if isinstance(w, list) and w:
                prim_val[str(n["id"])] = w[0]

    def _trace(src_id: Any, src_slot: Any) -> tuple[Any, Any]:
        seen: set[str] = set()
        while str(src_id) not in seen:
            key = str(src_id)
            seen.add(key)
            if key in reroute_src:
                src_id, src_slot = reroute_src[key]
            elif key in get_var and get_var[key] in set_src:
                src_id, src_slot = set_src[get_var[key]]
            else:
                break
        return src_id, src_slot

    alias_by_sid: dict[str, str] = {}
    counts: dict[str, int] = {}
    for n in nodes:
        slug = re.sub(r"[^a-z0-9]+", "_", str(n.get("type", "node")).lower()).strip("_") or "node"
        counts[slug] = counts.get(slug, 0) + 1
        alias_by_sid[str(n["id"])] = slug if counts[slug] == 1 else f"{slug}_{counts[slug]}"

    # First pass over links: real-target links become connect specs (spliced
    # through UI-only chains); a PrimitiveNode source becomes a widget value on
    # the target (`prim_feeds`) rather than a wire.
    connect_specs: list[dict] = []
    prim_feeds: dict[tuple[str, str], Any] = {}  # (target_sid, widget_name) -> value
    for ln in links:
        _lid, from_id, from_slot, to_id, to_slot = ln[0], ln[1], ln[2], ln[3], ln[4]
        to_node = node_by_sid.get(str(to_id))
        if to_node is None or to_node.get("type") in UI_ONLY_NODE_TYPES:
            # Feeds a UI-only node — its flow is captured when tracing the
            # downstream real consumer, so nothing is lost by skipping here.
            continue
        in_name = _slot_name(to_node.get("inputs"), to_slot)
        src_id, src_slot = _trace(from_id, from_slot)
        if str(src_id) in prim_val:
            prim_feeds[(str(to_id), str(in_name))] = prim_val[str(src_id)]
            continue
        src_node = node_by_sid.get(str(src_id))
        if src_node is None or src_node.get("type") in UI_ONLY_NODE_TYPES:
            warnings.append(
                {
                    "code": "ui_only_link_dropped",
                    "node_id": to_node["id"],
                    "input": str(in_name),
                    "message": (
                        f"link into {to_node.get('type')} (id {to_node['id']}).{in_name} traces back to a UI-only "
                        "node with no real source — dropped"
                    ),
                }
            )
            continue
        out_name = _slot_name(src_node.get("outputs"), src_slot)
        connect_specs.append(
            {
                "op": "connect",
                "from": f"{alias_by_sid[str(src_id)]}.{out_name}",
                "to": f"{alias_by_sid[str(to_id)]}.{in_name}",
            }
        )

    ops: list[dict] = []
    params_header: dict[str, Any] = {}
    for n in nodes:
        alias = alias_by_sid[str(n["id"])]
        class_type = n.get("type")
        add: dict[str, Any] = {"op": "add_node", "class_type": class_type, "as": alias}
        m = graph.node(class_type)
        if m is not None and m.deprecated:
            add["allow_deprecated"] = True
        if n.get("pos"):
            add["at"] = n["pos"]
        if n.get("mode"):
            # mute (2) / bypass (4) change what executes — a recipe that
            # silently revived a bypassed node produced a different API prompt.
            add["mode"] = n["mode"]
        ops.append(add)
        from comfy_cli.cql import engine as _engine

        saved_values = n.get("widgets_values")
        widgets = _engine._widgets_as_positional(saved_values, graph, class_type)
        saved_names = _capture_saved_widget_order(n, graph, class_type)
        order = graph.widget_order_for_node(class_type, widgets, saved_names)
        group_widgets = {e.name for e in group_entries.get(n["id"], [])}
        defaults = graph.widget_defaults(class_type)
        for i, wname in enumerate(order):
            if (
                wname in group_widgets
                and isinstance(saved_values, dict)
                and wname not in saved_values
                and (str(n["id"]), wname) not in prim_feeds
            ):
                continue
            if i >= len(widgets) and (str(n["id"]), wname) not in prim_feeds:
                continue
            pname = lift.get((n["id"], wname))
            # A PrimitiveNode feeding this widget-input is authoritative over the
            # (possibly stale) serialized widgets_values slot — same precedence
            # the UI→API converter applies.
            value = prim_feeds.pop((str(n["id"]), wname), widgets[i] if i < len(widgets) else None)
            if pname is not None:
                # Explicitly lifted → a ${param} hole, current value as its default.
                ops.append({"op": "set_widget", "node": alias, "widget": wname, "value": f"${{{pname}}}"})
                params_header[pname] = {"type": _widget_param_type(graph, class_type, wname), "default": value}
            elif value != defaults.get(wname):
                # Only widgets that differ from the fresh-node default — add_node fills the rest.
                ops.append({"op": "set_widget", "node": alias, "widget": wname, "value": value})

    for (to_sid, in_name), value in prim_feeds.items():
        target = node_by_sid.get(to_sid, {})
        warnings.append(
            {
                "code": "primitive_feed_unrepresentable",
                "node_id": target.get("id"),
                "input": in_name,
                "message": (
                    f"PrimitiveNode value {value!r} feeds {target.get('type')} (id {target.get('id')}).{in_name}, "
                    "which is not a widget on that node — dropped"
                ),
            }
        )

    ops.extend(connect_specs)
    return {"recipe": name, "params": params_header, "ops": ops}, warnings


def _widget_param_type(graph, class_type: str, widget: str) -> str:
    """Recipe param type for a widget, from its schema port type."""
    port = _widget_schema_port(graph, class_type, widget)
    t = (port.type if port else "").upper()
    if t == "INT":
        return "int"
    if t in ("FLOAT", "NUMBER"):
        return "float"
    if t == "BOOLEAN":
        return "bool"
    return "string"


def _slot_name(slots: Any, idx: Any) -> Any:
    """A link's slot addressed by name where the node declares one, else by index
    (both are valid connect targets)."""
    if isinstance(slots, list) and isinstance(idx, int) and 0 <= idx < len(slots):
        nm = slots[idx].get("name") if isinstance(slots[idx], dict) else None
        if nm:
            return nm
    return idx


# ---------------------------------------------------------------------------
# apply_specs — run a batch of edit specs (add_node/connect/set_widget/delete_node)
# with `as` aliases so later specs reference just-minted nodes. Shared by the
# `apply` and `foreach` commands. Raises on a malformed spec so the caller can keep
# the batch atomic (write nothing on failure).
# ---------------------------------------------------------------------------


def resolve_ref(ref: Any, aliases: dict[str, Any]) -> Any:
    """Map an alias (bare or ``$``-prefixed) to its minted id; pass ints and
    unknown strings through.

    ``$up`` and ``up`` address the same alias — exactly one leading ``$`` is
    stripped before lookup (``$``-prefixed is the canonical documented form; see
    docs/op-vocabulary-v1.md). ``${name}`` is NOT an alias: that shape is
    reserved for recipe parameters (filled by :func:`substitute_params`), so an
    unsubstituted one is rejected loudly here instead of falling through to a
    misleading "node not found"."""
    if isinstance(ref, str):
        if ref.startswith("${"):
            raise ValueError(
                f"{ref!r} looks like an unsubstituted recipe parameter — `${{name}}` is reserved for recipe "
                "params (declare it under `params` and fill it with --param); an alias reference is `$name` "
                "(or bare `name`)"
            )
        if ref.startswith("$"):
            ref = ref[1:]
        if ref in aliases:
            return aliases[ref]
        if ref.lstrip("-").isdigit():
            return int(ref)
        head, dot, rest = ref.partition(".")
        if dot and head in aliases:
            # `$kling.prompt` as a `node` (alias plus input name) — say what
            # the field takes instead of "node kling.prompt not found".
            raise ValueError(
                f"node {'$' + ref!r} is an alias plus an input name; `node` takes the alias alone "
                f"({'$' + head!r}) — put the input name ({rest!r}) in `widget`"
            )
    return ref


def _split_ref_slot(spec_val: str, aliases: dict[str, Any]) -> tuple[Any, Any]:
    """Split `<node_or_alias>.<slot>` and resolve the node part."""
    node_part, _, slot = str(spec_val).partition(".")
    return resolve_ref(node_part, aliases), slot


def apply_specs(
    workflow: dict, graph, specs: list, *, actor: str = "cli", base_version: int = 0
) -> tuple[dict, list, dict]:
    """Apply edit specs to ``workflow`` in order. Returns (workflow, ops, aliases).

    :raises ValueError: the batch mints more than ``_MAX_OPS_PER_BATCH`` ops.
    """
    # The bound is on the OPS, and one spec is not one op — `set_dynamic_group_rows`
    # expands into a row-count write plus one `set_widget` per row field. So this
    # entry check is the cheap half: a spec list already longer than the bound
    # cannot mint a batch within it (every spec mints at least one op), and
    # catching it here refuses before the `at` coercion and before
    # `layout.assign_positions`, both of which are per-spec work. The half that
    # actually binds is the `len(ops)` check after the loop below; a batch of
    # 1,000 specs that expands past 1,024 ops passes this one and is caught there.
    #
    # Either way the refusal is whole-batch, because `applyOps` refuses an
    # over-long batch WHOLE: accepting it here applies the edit locally and has
    # every op in it rejected downstream. §4's abort-remainder contract has
    # nothing to say about that case — it describes which ops in a batch apply,
    # and here none do.
    if len(specs) > _MAX_OPS_PER_BATCH:
        raise ValueError(
            f"malformed_op: batch of {len(specs)} specs exceeds the {_MAX_OPS_PER_BATCH}-op limit; "
            "rejected before any op was processed"
        )
    # Parse a string `at` up front: layout treats a pinned `at` as an obstacle
    # and reads it as coordinates.
    specs = [
        {**spec, "at": _coerce_pos(spec["at"])}
        if isinstance(spec, dict) and spec.get("op") == "add_node" and isinstance(spec.get("at"), str)
        else spec
        for spec in specs
    ]

    def unknown_size(class_type: Any) -> list[float] | None:
        if not isinstance(class_type, str):
            return None
        _definition, template = _subgraph_definition_and_template(workflow, class_type)
        return layout.normalized_size(template.get("size")) if template is not None else None

    specs = layout.assign_positions(workflow, graph, specs, unknown_size_resolver=unknown_size)
    # Snapshot the inventory BEFORE any op mutates the graph — on failure the
    # caller discards everything below, so this is what actually survives.
    pre_batch_hint = _available_nodes_hint(workflow)
    aliases: dict[str, Any] = {}
    ops: list[dict] = []
    replaced: dict[tuple, bool] = {}
    input_targets: set[str] = set()
    try:
        for i, spec in enumerate(specs):
            if not isinstance(spec, dict) or "op" not in spec:
                raise ValueError(f"spec #{i} must be an object with an 'op' field")
            kind = spec["op"]
            # A missing required field surfaces as a bare KeyError (just the key name);
            # wrap it so the batch/recipe caller learns WHICH spec and op are malformed.
            try:
                if kind == "add_node":
                    if "path" in spec:
                        raise ValueError(
                            f"spec #{i} (add_node): `path` is unsupported. The CLI can only add nodes at the top level. "
                            "To add a node inside a subgraph, use the ComfyUI editor."
                        )
                    # `add_node(text=None)` means "omitted" (empty note). A recipe that
                    # spells out `"text": null` is malformed, not shorthand for "" — the
                    # documented rule is that non-string text raises. Catch it here
                    # because only the spec layer can tell absent from explicit null.
                    if "text" in spec and spec["text"] is None:
                        ct = spec.get("class_type")
                        if isinstance(ct, str) and ct in AUTHORABLE_VIRTUAL_NODE_TYPES:
                            hint = "omit the key for an empty note"
                        else:
                            hint = (
                                f"`text` is only valid for annotation nodes "
                                f"({', '.join(sorted(AUTHORABLE_VIRTUAL_NODE_TYPES))}) — "
                                f"set a catalog node's widgets by name with set_widget"
                            )
                        raise ValueError(f"spec #{i} (add_node): `text` must be a string, got null; {hint}")
                    workflow, op = add_node(
                        workflow,
                        graph,
                        spec["class_type"],
                        pos=spec.get("at"),
                        mode=spec.get("mode") or 0,
                        title=spec.get("title"),
                        actor=actor,
                        base_version=base_version,
                        allow_deprecated=bool(spec.get("allow_deprecated")),
                        text=spec.get("text"),
                        agent_note=_agent_note_flag(spec, i),
                    )
                    alias = spec.get("as")
                    if alias:
                        # A duplicate alias would silently clobber the earlier node, so a
                        # later `${alias}` reference resolves to the wrong node. Recipes
                        # are generated/templated, so an accidental repeat is plausible —
                        # fail loudly instead.
                        if alias in aliases:
                            raise ValueError(f"spec #{i}: alias {alias!r} is already defined by an earlier spec")
                        aliases[alias] = op["node_id"]
                elif kind == "connect":
                    fn, fs = _split_ref_slot(spec["from"], aliases)
                    tn, ts = _split_ref_slot(spec["to"], aliases)
                    workflow, op = connect(workflow, graph, fn, fs, tn, ts, actor=actor, base_version=base_version)
                elif kind == "disconnect":
                    tn, ts = _split_ref_slot(spec["to"], aliases)
                    workflow, op = disconnect(workflow, graph, tn, ts, actor=actor, base_version=base_version)
                elif kind == "set_widget":
                    workflow, op = set_widget(
                        workflow,
                        graph,
                        resolve_ref(spec["node"], aliases),
                        spec["widget"],
                        spec["value"],
                        actor=actor,
                        base_version=base_version,
                    )
                elif kind == "set_dynamic_group_rows":
                    workflow, row_ops = set_dynamic_group_rows(
                        workflow,
                        graph,
                        resolve_ref(spec["node"], aliases),
                        spec["group"],
                        spec["rows"],
                        actor=actor,
                        base_version=base_version,
                    )
                    ops.extend(row_ops)
                    replaced.update({_write_target(row_op): row_op is row_ops[0] for row_op in row_ops})
                    continue
                elif kind == "set_node_field":
                    workflow, op = set_node_field(
                        workflow,
                        resolve_ref(spec.get("node", spec.get("node_id")), aliases),
                        spec["field"],
                        spec["value"],
                        actor=actor,
                        base_version=base_version,
                    )
                elif kind == "delete_node":
                    workflow, op = delete_node(
                        workflow, graph, resolve_ref(spec["node"], aliases), actor=actor, base_version=base_version
                    )
                elif kind == "define_subgraph":
                    workflow, op = define_subgraph(
                        workflow,
                        spec["subgraph_definition"],
                        subgraph_id=spec.get("subgraph_id"),
                        actor=actor,
                        base_version=base_version,
                    )
                elif kind in _NOT_BATCHABLE:
                    # In the frozen vocabulary but standalone-only — surfaced with
                    # its own registered code so the caller learns the standalone
                    # command instead of a generic "unknown op".
                    raise NotBatchableError(i, kind)
                else:
                    raise ValueError(f"spec #{i}: unknown op {kind!r}")
            except KeyError as e:
                raise ValueError(f"spec #{i} ({kind}) is missing required field {e}") from e
            # A later write at the batch's stamp would tie with the replacement
            # on the op_id tiebreak. Amendment v1.14 keeps this refusal.
            target = _write_target(op) if op.get("op") == "set_widget" else None
            if target in replaced:
                raise ValueError(
                    f"spec #{i}: {target[2]} was replaced earlier in this batch by set_dynamic_group_rows; "
                    + (
                        "change the number of rows in that spec instead"
                        if replaced[target]
                        else "put the value in its rows instead"
                    )
                )
            if kind in {"connect", "disconnect"}:
                grow = op.get("grow")
                if grow is not None and not grow.get("promoted"):
                    # An ordinary grow creates its own register. A later
                    # reconnect/disconnect in this batch addresses that same
                    # register by the creator's link id.
                    target = ("input", str(op["to_node"]), "grow_id", op["link_id"])
                else:
                    target = _write_target(op)
                encoded_target = json.dumps(target, default=str)
                if encoded_target in input_targets:
                    raise ValueError(
                        f"spec #{i} ({kind}) writes an input already written earlier in this batch; "
                        "split same-input connect/disconnect edits into separate batches so their versions order them"
                    )
                input_targets.add(encoded_target)
            ops.append(op)
        # The entry check above counted specs. This one counts what they
        # actually minted, which is what `applyOps` bounds: a batch of 1,000
        # specs carrying a few `set_dynamic_group_rows` clears the entry check
        # and still returns more than 1,024 ops, and the shared applier then
        # refuses every one of them as `malformed_op` after comfy-cli has
        # already written the document. Inside the `try` so the discard rehint
        # below records `spec_index`/`applied_count` like every other refusal
        # in this batch, and `applied_count` is 0 — the caller discards the
        # whole batch, so nothing this loop wrote survives.
        if len(ops) > _MAX_OPS_PER_BATCH:
            raise ValueError(f"malformed_op: batch mints {len(ops)} ops, more than the {_MAX_OPS_PER_BATCH}-op limit")
    except (NotBatchableError, DeprecatedNodeType):
        # Already carries a registered code and a hint that says what to do
        # instead — don't wrap it into a generic hint.
        raise
    except (ValueError, KeyError) as e:
        err = _rehint_discarded_batch(e, pre_batch_hint)
        # Structured failure position for callers that report a summary
        # receipt (`apply --ack summary`): which spec aborted the batch, its
        # op kind, and how many specs had applied before the abort (all of
        # them then discarded — the batch is atomic). `i`/`spec` are the loop
        # variables at raise time; guard for a non-dict spec.
        err.spec_index = i  # type: ignore[attr-defined]
        err.spec_op = spec.get("op") if isinstance(spec, dict) else None  # type: ignore[attr-defined]
        # The whole batch was discarded — nothing persisted. Reporting the
        # specs that applied-then-were-discarded taught a merge consumer that
        # k-1 ops survived (docs/op-vocabulary-v1.md: "``applied_count`` is
        # always 0 on failure — nothing is written").
        err.applied_count = 0  # type: ignore[attr-defined]
        raise err from e
    return workflow, ops, aliases


# ---------------------------------------------------------------------------
# apply — the deterministic, idempotent replay used by every consumer
# ---------------------------------------------------------------------------


def apply_op(workflow: dict, op: dict, graph) -> dict:
    """Replay one op onto ``workflow`` in place and return it. Idempotent: an
    op whose ``op_id`` was already applied is a no-op only for one payload."""
    # Validate the replay bookkeeping BEFORE anything mutates. All three values
    # arrive from untrusted JSON — ``_applied_op_digests`` and ``_applied_ops``
    # are stripped on write but never checked on load, and ``op_id`` is whatever
    # the envelope carried — and all three are indexed by the tail below. Left
    # unchecked, a null/list/string ledger or a list-valued ``op_id`` raises
    # ``TypeError``/``AttributeError`` AFTER the handler has written the
    # document and appended to ``_applied_ops``, outside the rollback: a
    # half-committed op whose deferred cleanup never ran.
    op_id = op["op_id"]
    if not isinstance(op_id, str):
        raise ValueError(f"malformed_op: op_id must be a string, got {type(op_id).__name__}")
    # Membership, not truthiness: an explicit ``null`` is PRESENT, and the
    # ``setdefault`` in the tail below would hand back that ``None`` rather than
    # a fresh dict.
    if "_applied_op_digests" in workflow and not isinstance(workflow["_applied_op_digests"], dict):
        raise ValueError("malformed_op: _applied_op_digests must be an object keyed by op_id")
    if "_applied_ops" in workflow and not isinstance(workflow["_applied_ops"], list):
        raise ValueError("malformed_op: _applied_ops must be an array of op_ids")
    recorded_digests = workflow.get("_applied_op_digests")
    recorded_ops = workflow.get("_applied_ops")
    if op_id in (recorded_ops or ()):
        ledger = recorded_digests if isinstance(recorded_digests, dict) else {}
        # MEMBERSHIP, not ``.get(...) is None``: a document carrying
        # ``{<op_id>: null}`` has a digest entry, it just has a malformed one.
        # Reading its absence as "legacy list-only ledger" made a
        # changed-payload redelivery a silent no-op on exactly the shape the
        # up-front check does not cover — every other non-string value failed
        # closed on the ``!=`` below, so null was the one that failed open.
        if op_id not in ledger:
            # A legacy list-only ledger keeps its historical duplicate
            # behaviour, and deliberately WITHOUT digesting the payload first:
            # a replay whose envelope is not canonical must still be the
            # documented no-op rather than a ``malformed_op``.
            return workflow
        recorded = ledger[op_id]
        # The up-front check validates the ledger's TYPE, not its values, and
        # both arrive from the same untrusted JSON. Refused on read rather than
        # by walking every entry on every apply.
        if not isinstance(recorded, str):
            raise ValueError(
                f"malformed_op: _applied_op_digests[{op_id!r}] must be a string digest, got {type(recorded).__name__}"
            )
        if recorded != _op_digest(op):
            raise ValueError(f"op_id_reuse: op_id {op_id!r} was already applied with a different payload")
        return workflow
    # Digest BEFORE the ``setdefault`` below, so a first-seen op that
    # canonicalization rejects leaves a document that had no ledger exactly as
    # it found it — which is what the amendment's "rejects before mutation"
    # wording promises.
    digest = _op_digest(op)
    # A deferred ``set_widget`` never reached ``_applied_ops`` — it waits in
    # ``_deferred_widget_ops`` until a selector reveals its target — so gating
    # on the applied list alone lets a SECOND op carrying the same ``op_id`` and
    # a different payload straight through: it overwrites the pending entry (or
    # applies at once), and the tail's ``deferred.pop`` then drops the original.
    # No ``op_id_reuse`` is raised, so two replicas that received the pair in
    # different orders diverge silently.
    queued = workflow.get("_deferred_widget_ops")
    waiting = queued.get(op_id) if isinstance(queued, dict) else None
    # ``_applied_digest``, not ``_op_digest``: ``_deferred_widget_ops`` comes off
    # the DOCUMENT and is never validated on load, so an oversized or deeply
    # nested queued entry raised its own ``malformed_op:``/``payload_too_deep:``
    # here — against the incoming op, blocking it (even as an identical
    # redelivery) with an error naming a payload that is not the one being
    # applied. ``None`` is a mismatch, and correctly so: the op above was just
    # digested, so it IS canonical, and an uncanonical queued entry therefore
    # cannot be the same payload. ``_retry_deferred_widget_ops`` already treats
    # an uncanonical queued entry as unusable for the same reason.
    if isinstance(waiting, dict) and _applied_digest(waiting) != digest:
        raise ValueError(f"op_id_reuse: op_id {op_id!r} is already deferred with a different payload")
    # BEFORE the ``setdefault`` below, because both of these raise OUTSIDE the
    # rollback: a first-seen op with no ``op`` key, or a non-insert op carrying
    # ``definitions``, is rejected and used to leave an empty ``_applied_ops``
    # on a document that arrived without one — contradicting §20.2's "a document
    # that arrived without a ledger is never left carrying an empty one by a
    # rejected op".
    kind = op["op"]
    if kind != "define_subgraph" and any(key in op for key in ("subgraph_id", "subgraph_definition")):
        raise ValueError(f"malformed_op: {kind} cannot carry a subgraph definition")
    if kind not in ("define_subgraph", "insert_workflow") and "definitions" in op:
        raise ValueError(f"malformed_op: {kind} does not accept definitions")
    had_applied_ops = "_applied_ops" in workflow
    workflow.setdefault("_applied_ops", [])
    # Snapshot the LWW bookkeeping so an exception escaping a handler cannot
    # leave a stamp committed WITHOUT its op_id recorded below. That pairing is
    # the poison state: a retry of the identical op loses to the failed
    # attempt's own stamp and is silently dropped forever.
    had_widget_stamps = "_widget_stamps" in workflow
    stamps_before = dict(workflow.get("_widget_stamps") or {})
    pending_was_present = "_pending_dynamic_connects" in workflow
    pending_before = copy.deepcopy(workflow.get("_pending_dynamic_connects"))
    had_deferred_ops = "_deferred_widget_ops" in workflow
    deferred_before = copy.deepcopy(workflow.get("_deferred_widget_ops") or {})
    try:
        if kind == "add_node":
            _apply_add_node(workflow, op)
        elif kind == "set_widget":
            if _apply_set_widget(workflow, op, graph) is False:
                workflow.setdefault("_deferred_widget_ops", {})[op["op_id"]] = copy.deepcopy(op)
                if not had_applied_ops and not workflow.get("_applied_ops"):
                    workflow.pop("_applied_ops", None)
                return workflow
        elif kind == "set_node_field":
            _apply_set_node_field(workflow, op)
        elif kind == "connect":
            _apply_connect(workflow, op, graph)
        elif kind == "disconnect":
            _apply_disconnect(workflow, op)
        elif kind == "delete_node":
            _apply_delete_node(workflow, op, graph)
        elif kind == "clear":
            _apply_clear(workflow, op)
        elif kind == "reset_doc":
            _apply_reset_doc(workflow, op)
        else:
            raise ValueError(f"unknown op {kind!r}")
    except BaseException:
        if had_widget_stamps:
            workflow["_widget_stamps"] = stamps_before
        else:
            workflow.pop("_widget_stamps", None)
        if pending_was_present:
            workflow["_pending_dynamic_connects"] = pending_before
        else:
            workflow.pop("_pending_dynamic_connects", None)
        if had_deferred_ops:
            workflow["_deferred_widget_ops"] = deferred_before
        else:
            workflow.pop("_deferred_widget_ops", None)
        if not had_applied_ops and not workflow.get("_applied_ops"):
            workflow.pop("_applied_ops", None)
        raise
    # NOT ``applied.append`` — ``_apply_reset_doc`` REPLACES ``_applied_ops``
    # with a fresh list (that is what makes it a history barrier), so the local
    # binding above is stale for that kind and the reset's own op_id would be
    # written into a discarded list. Re-read, so a re-delivered reset_doc is a
    # no-op rather than a second wipe.
    workflow.setdefault("_applied_ops", []).append(op_id)
    workflow.setdefault("_applied_op_digests", {})[op_id] = digest
    deferred = workflow.get("_deferred_widget_ops")
    if isinstance(deferred, dict):
        deferred.pop(op_id, None)
        if not deferred:
            workflow.pop("_deferred_widget_ops", None)
    if kind == "set_widget":
        _retry_deferred_widget_ops(workflow, graph)
    return workflow


def define_subgraph(
    workflow: dict,
    definition: dict,
    *,
    subgraph_id: str | None = None,
    actor: str = "cli",
    base_version: int = 0,
) -> tuple[dict, dict]:
    """Emit a definition op; cmp owns semantic validation and application."""
    if not isinstance(definition, dict):
        raise ValueError("subgraph definition must be a JSON object")
    definition = copy.deepcopy(definition)
    if subgraph_id is not None:
        definition_id = subgraph_id
    elif "id" in definition:
        definition_id = definition["id"]
    else:
        definition_id = str(uuid.uuid4())
    if not isinstance(definition_id, str) or not definition_id:
        raise ValueError("subgraph definition requires a non-empty string id")
    if not _SUBGRAPH_UUID_RE.fullmatch(definition_id):
        raise ValueError("subgraph definition id must be a valid UUID")
    if "id" in definition and definition["id"] != definition_id:
        raise ValueError("subgraph definition id must match --id")
    definition["id"] = definition_id
    try:
        json.dumps(definition, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError("subgraph definition must be JSON-serializable") from error
    op = _new_op(
        "define_subgraph",
        actor,
        base_version,
        subgraph_id=definition_id,
        subgraph_definition=definition,
    )
    return workflow, op


def _retry_deferred_widget_ops(workflow: dict, graph) -> None:
    """Apply queued hidden-widget writes after a selector reveals their targets."""
    while isinstance(pending := workflow.get("_deferred_widget_ops"), dict) and pending:
        progressed = False
        for op_id in sorted(list(pending), key=str):
            op = pending.get(op_id)
            if not isinstance(op, dict):
                pending.pop(op_id, None)
                progressed = True
                continue
            if op_id in (workflow.get("_applied_ops") or []):
                pending.pop(op_id, None)
                progressed = True
                continue
            # Bind the id to its canonical payload here too: a deferred write
            # reaches ``_applied_ops`` through this loop and never through
            # ``apply_op``'s tail, so without this the reuse gate would read it
            # as a legacy list-only entry and silently no-op a changed retry.
            # Digested BEFORE the write, so an uncanonical queued payload — only
            # reachable from a hand-edited document, since ``apply_op``
            # canonicalizes on the way in — is dropped like the non-dict entry
            # above instead of raising half-way through its own apply.
            digest = _applied_digest(op)
            if digest is None:
                pending.pop(op_id, None)
                progressed = True
                continue
            if _apply_set_widget(workflow, op, graph) is False:
                continue
            workflow.setdefault("_applied_ops", []).append(op_id)
            workflow.setdefault("_applied_op_digests", {})[op_id] = digest
            pending.pop(op_id, None)
            progressed = True
        if not progressed:
            break
    if not workflow.get("_deferred_widget_ops"):
        workflow.pop("_deferred_widget_ops", None)


def _apply_add_node(workflow: dict, op: dict) -> None:
    # Node identity is compared as a STRING everywhere in the apply path
    # (amendment v1.2): ids are legitimately either JSON type, and an exact
    # ``==`` made ``7`` and ``"7"`` two different nodes.
    nodes = workflow.setdefault("nodes", [])
    if any(str(n.get("id")) == str(op["node_id"]) for n in nodes):
        return
    nodes.append(copy.deepcopy(op["node"]))
    # last_node_id is a max-register over INT ids only; a string id (subgraph
    # address, historical workflow) is not comparable and never bumps it.
    if isinstance(op["node_id"], int) and not isinstance(op["node_id"], bool):
        workflow["last_node_id"] = max(workflow.get("last_node_id") or 0, op["node_id"])


def _apply_set_widget(workflow: dict, op: dict, graph) -> bool | None:
    promoted_write = op.get("promoted")
    if promoted_write:
        # Host-owned value of a promoted subgraph input (cql.promoted). The
        # instance path is one segment for a top-level instance; a nested host
        # descends (forking shared definitions en route, like interior writes).
        from comfy_cli.cql import engine as _engine
        from comfy_cli.cql import promoted as _promoted

        instance_path = [str(s) for s in promoted_write.get("instance_path") or [str(op["node_id"])]]
        if _find_by_str(workflow, instance_path[0]) is None:
            return  # instance concurrently deleted => no-op (delete wins)
        # Validate the WHOLE path against the current definition before the
        # mutating resolver below forks shared ancestors along it. A nested
        # host (``instance_path`` longer than one segment) is reached by
        # forking every non-terminal hop en route — unconditionally, before
        # the final segment is even looked up — so a concurrently-deleted
        # interior host made ``_resolve_node_path`` raise ValueError only
        # AFTER it had already forked every ancestor's shared definition,
        # and ``apply_op``'s rollback does not undo a definition fork: the
        # fork leaked on every concurrent-delete race. Only the top-level
        # segment had this guard; extend it the same way the plain interior
        # write branch below already guards its own path.
        # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4670514882
        if len(instance_path) > 1:
            try:
                _navigate_subgraph_path(workflow, instance_path)
            except ValueError:
                if _interior_path_deleted(workflow, instance_path):
                    return  # interior host concurrently deleted => no-op (delete wins)
                raise
        defs_by_id = _engine._subgraph_defs_by_id(workflow)
        instance = _engine._resolve_node_path(workflow, instance_path, defs_by_id)
        # Legacy ``proxyWidgets`` promotion: repair the instance's definition
        # (the frontend's forward migration) before the host write, the same
        # way the op's own creation decided to. Recomputed from the CURRENT
        # document rather than trusting ``promoted_write.get("repair")`` —
        # only the first write that ever observed the pending migration on
        # its originating replica carries that payload; a later write to the
        # same widget on that replica no longer does, because by then the
        # migration had already run locally. If that later (higher-stamped)
        # op is the one a peer replica meets FIRST, gating the flush on the
        # op's own ``repair`` field would skip it there, and the earlier,
        # repair-carrying op can then lose the LWW gate below and never run
        # it either — leaving that replica permanently unmigrated while
        # others converge. The repair itself is deterministic and idempotent
        # (derived ids, a no-op once already flushed), so running it from
        # live document state on every apply — independent of this op's own
        # LWW outcome for the VALUE — converges regardless of delivery order.
        # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4623941925
        plan = _promoted.plan_proxy_migration(workflow, instance, graph, defs_by_id)
        # Without a catalog ``flush_proxy_migration`` cannot resolve any
        # interior widget, so it raises rather than quarantine everything
        # (see its own docstring) -- correct when something actually asked
        # it to run the repair, but the flush below now also runs for an
        # ORDINARY declared-widget write whenever any legacy entry merely
        # sits pending. Before this file started flushing on any pending
        # plan (not just a repairable one), only a write to the legacy
        # widget itself reached this far offline. Every other offline-
        # degradation site in this module (``_apply_inputcount_bump``,
        # ``_autogrow_group_port``) no-ops instead of raising when ``graph``
        # is unavailable; match that instead of crashing an offline merge
        # over a write that would have applied fine before this change.
        # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4623941930
        if plan and graph is not None:
            # Flush whenever ANY entry is pending — including a plan of only
            # ``alreadyLinked``/``quarantine`` entries, which still needs
            # consuming: ``set_host_value`` below writes by DECLARED-order
            # ``value_index`` into ``widgets_values``, which stays in legacy
            # PROXY order until a flush runs at least once. Gating the flush
            # itself on ``e.repairable`` (instead of just the fork below)
            # left an alreadyLinked-only instance's array in proxy order
            # forever, so a later write landed in the wrong widget's slot.
            # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4670514870
            if any(e.repairable for e in plan):
                # The definition is MUTATED, so a shared one is forked first
                # (deterministic fork id), and the input/link ids come from the
                # op when carried — replay anywhere yields the same document.
                # Re-resolved against the current graph: an entry another
                # replica already repaired is consumed as already linked.
                _engine._isolate_shared_subgraph(
                    workflow, instance, _engine._subgraph_defs_by_id(workflow), prefer_retainer=True
                )
            _promoted.flush_proxy_migration(
                workflow,
                instance,
                graph,
                ids=(promoted_write.get("repair") or {}).get("ids") or None,
                instance_path=instance_path,
            )
        # Last-writer-wins: a lower-stamped concurrent write to this target is
        # dropped, so the surviving value is the same in any apply order. The
        # migration above already ran unconditionally — only the VALUE write
        # is gated.
        if not _lww_gate(workflow, op):
            return
        if _engine._subgraph_defs_by_id(workflow).get(str(instance.get("type", ""))) is not None:
            _promoted.set_host_value(workflow, instance, op["widget"], op["value"], graph)
        else:
            # Not a subgraph instance (a frontend-only PrimitiveNode): a plain
            # positional write, aligned from the op's materialized array.
            _apply_positional_write(instance, promoted_write, op["value"])
        _lww_commit(workflow, op)
        return
    # Last-writer-wins: a lower-stamped concurrent write to this target is
    # dropped, so the surviving value is the same in any apply order.
    if not _lww_gate(workflow, op):
        return
    if op.get("legacy_primitive"):
        # Pre-payload shape (no ``promoted`` block): widgets_values[0].
        node = _find_by_str(workflow, op["node_id"])
        if node is None:
            return
        _apply_positional_write(node, {"value_index": 0}, op["value"])
        _lww_commit(workflow, op)
        return
    path = op.get("path")
    if path:
        # Subgraph interior write. A concurrently-deleted instance => no-op
        # (delete wins). Otherwise descend the resolved node path (forking any
        # shared definition en route so a sibling instance can't alias this
        # write) and set the interior widget — the reference resolver the
        # ``slots``/``set-slot`` surface uses, so the two agree by construction.
        if _find_by_str(workflow, path[0]) is None:
            return
        from comfy_cli.cql import engine as _engine

        # Validate against the current definition before the mutating resolver
        # forks shared ancestors. Imported/replayed malformed ops must be
        # atomic: a rejected widget cannot leave an unreachable fork behind.
        try:
            preflight = _navigate_subgraph_path(workflow, [str(s) for s in path])
        except ValueError:
            if _interior_path_deleted(workflow, [str(s) for s in path]):
                return  # interior node concurrently deleted => no-op (delete wins)
            raise
        preflight_warnings = _engine._write_widget(
            copy.deepcopy(preflight), op["inner_widget"], op["value"], graph, extend=False
        )
        refusal = next((item for item in preflight_warnings if item.get("code") == "unknown_dynamic_sub_input"), None)
        if refusal is not None:
            # Do not mark the write applied: a concurrent selector can reveal
            # the target later, after which redelivery must still take effect.
            return False
        defs_by_id = _engine._subgraph_defs_by_id(workflow)
        target = _engine._resolve_node_path(workflow, [str(s) for s in path], defs_by_id)
        _engine._write_widget(target, op["inner_widget"], op["value"], graph, extend=False)
        _lww_commit(workflow, op)
        return
    node = _find_by_str(workflow, op["node_id"])
    if node is None:
        return  # target concurrently deleted => no-op (delete wins).
    from comfy_cli.cql import engine as _engine

    # The CQL writer is the schema-aware positional owner. In particular, a
    # dynamic-combo selector change must replace the old option's variable-width
    # sub-widget span before preserving trailing values such as seed/watermark.
    warnings = _engine._write_widget(node, op["widget"], op["value"], graph, extend=True)
    refusal = next((item for item in warnings if item.get("code") == "unknown_dynamic_sub_input"), None)
    if refusal is not None:
        return False
    _lww_commit(workflow, op)


def _apply_set_node_field(workflow: dict, op: dict) -> None:
    """§1.8 (PROPOSED, amendment v1.6). Same LWW/delete-wins shape as
    ``_apply_set_widget``'s top-level branch, but no catalog is involved and
    the target is the ``("node_field", node_id, field)`` namespace, never the
    widget one — one register per ``(node, field)`` so two fields of one node
    never contend."""
    field = op["field"]
    if field not in WRITABLE_NODE_FIELDS:
        raise ValueError(f"malformed_op: {field!r} is not a writable node field")
    if not _lww_gate(workflow, op):
        return
    node = _find_by_str(workflow, op["node_id"])
    if node is None:
        return  # target concurrently deleted => no-op (delete wins).
    head, _, leaf = field.partition(".")
    target = node.setdefault(head, {}) if leaf else node
    key = leaf or head
    if op["value"] is None:
        target.pop(key, None)
    else:
        target[key] = op["value"]
    _lww_commit(workflow, op)


def _apply_positional_write(node: dict, positional: dict, value: Any) -> None:
    """Write ``value`` at ``positional["value_index"]`` of an opaquely stored
    node's ``widgets_values``, extending a shorter array from the op's own
    ``host_widgets_values`` so alignment is preserved (the same rule the
    doc-host applier follows for a node without a catalog entry)."""
    idx = positional.get("value_index")
    if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
        return
    values = node.get("widgets_values")
    values = list(values) if isinstance(values, list) else []
    seed = positional.get("host_widgets_values")
    # A receiver holding a truncated array takes the payload's tail whether or
    # not the written index is inside it — otherwise replicas keep different
    # opaque state for the same node.
    if isinstance(seed, list) and len(seed) > len(values):
        values.extend(seed[len(values) :])
    while len(values) <= idx:
        values.append(None)
    values[idx] = value
    node["widgets_values"] = values
    # A23: both callers of this function write a legacy PrimitiveNode's single
    # widget — a frontend-only node with no catalog entry, so its layout is
    # the frontend's own fixed order (cql.promoted._PRIMITIVE_WIDGET_ORDER:
    # ``value``, then an optional ``control_after_generate``), not something
    # `_write_widget`'s catalog-driven order resolves. Mirror a present
    # register under that fixed name through the same gates every other
    # writer uses (foreign/non-dict register, name never carried, duplicated
    # name) so a replayed op leaves it correct or untouched, never stale.
    from comfy_cli.cql.promoted import _PRIMITIVE_WIDGET_ORDER

    if idx < len(_PRIMITIVE_WIDGET_ORDER):
        _update_named_widget_value(node, list(_PRIMITIVE_WIDGET_ORDER), _PRIMITIVE_WIDGET_ORDER[idx], value)


def _apply_inputcount_bump(workflow: dict, dst: dict, op: dict, graph, widget: str, value: Any) -> None:
    """Bump a kijai ``inputcount``-family widget as part of applying a connect
    that grew a numbered slot (see ``_inputcount_family_match`` /
    ``_resolve_input_target``). Goes through the SAME last-writer-wins gate
    ``_apply_set_widget`` uses (``_lww_gate``/``_lww_commit``), stamped with
    the connect op's own stamp/op_id — so this widget write shares the
    connect's causal position, and a concurrent explicit
    ``set_widget(..., "inputcount", ...)`` resolves deterministically
    regardless of apply order. A no-op when ``graph`` is unavailable (offline
    edit/merge replay without a catalog) — the slot still grows, just without
    the count bump, which callers with a real catalog never hit."""
    if graph is None:
        return
    widget_op = {
        "op": "set_widget",
        "node_id": op["to_node"],
        "widget": widget,
        "op_id": op["op_id"],
        "stamp": op.get("stamp"),
        "base_version": op.get("base_version"),
    }
    if not _lww_gate(workflow, widget_op):
        return
    from comfy_cli.cql import engine as _engine

    # A VHS-style dict form must be projected, not indexed into: setdefault
    # returned the dict itself, and the positional write below installed an
    # integer key into it — leaving ``inputcount`` stale next to a garbage key.
    widgets = _engine._widgets_as_positional(dst.get("widgets_values"), graph, dst.get("type", ""))
    dst["widgets_values"] = widgets
    idx = _widget_index(graph, dst.get("type", ""), widget, widgets, node=dst)
    if idx >= len(widgets):
        widgets.extend([None] * (idx + 1 - len(widgets)))
    widgets[idx] = value
    # Mirror the name register, the same A23 write ``_apply_set_widget`` does.
    # This is a widget write like any other, and it was the one left publishing
    # positionally only: a frontend-saved node carries
    # ``widgets_values_named``, conversion prefers it, so a connect that grew a
    # numbered slot bumped the array to 3 and converted with the register's
    # stale 2 — the grown input dropped from the prompt, by the edit that was
    # meant to add it.
    saved_names = _engine.saved_widget_order(dst, graph, dst.get("type", ""))
    order = graph.widget_order_for_node(dst.get("type", ""), widgets, saved_names)
    _update_named_widget_value(dst, order, widget, value)
    _lww_commit(workflow, widget_op)


def _apply_connect(workflow: dict, op: dict, graph) -> None:
    # Totality: an endpoint concurrently deleted => no crash and no dangling
    # link, so a merge consumer can replay a connect and a delete in either
    # order. Resolve the destination before mutating anything; if it is gone the
    # target slot does not exist and never will (ids are never reused), so there
    # is no register to claim and delete simply wins.
    if op.get("path"):
        _apply_interior_connect(workflow, op)
        return
    dst = _find_by_str(workflow, op["to_node"])
    if dst is None:
        return
    grow = op.get("grow")
    dynamic_wins = True
    if grow is not None:
        # Autogrow is NOT a shared register: every grow mints its own slot keyed
        # by ``grow_id``, so two concurrent grows onto one base both survive and
        # there is nothing to gate (§1.2 / amendment v1.2's carve-out) — a
        # deleted source simply means nothing to wire. A PROMOTED grow IS a
        # register (§14.2), so it must reach the gate below even when its
        # source is gone: bailing here would make the incumbent depend on
        # whether the concurrent delete of this op's source had arrived yet.
        # Delete wins over the LINK, not over the claim — the entry is left
        # empty at the ``src is None`` check further down.
        # Autogrow: grow a concrete slot and wire it. Keyed by ``grow_id`` (the
        # link id) so replay is idempotent AND non-clobbering — a concurrent
        # autogrow that minted the same requested name gets its own fresh slot
        # instead of overwriting this one, so neither connection is lost. The
        # slot's convergence identity is ``grow_id``; its display name stays
        # sequential per the server's ``images.imageN`` convention (or the
        # schema's own element names, when the catalog carries a template).
        ins = dst.setdefault("inputs", [])
        to_idx = next((k for k, i in enumerate(ins) if i.get("grow_id") == op["link_id"]), None)
        if grow.get("promoted"):
            # A promoted subgraph input is ONE register named by the definition
            # (``("input", to_node, "grow", name)``), not a fresh slot per
            # connect: gate it exactly like a concrete input so the occupant is
            # decided by stamp, not arrival order, and the doc-host applier
            # (comfy-multi-player) converges with this replica. The claim is
            # unconditional once the gate passes (see the concrete branch).
            #
            # A concurrent interior delete may have demoted this input first:
            # the definition no longer declares it, so the connect must not
            # resurrect the host marker (delete wins, in either order - the
            # same totality rule the destination-gone check above applies).
            if _promoted_host_input_demoted(workflow, dst, grow["name"]):
                return
            if not _lww_gate(workflow, op):
                return
            _lww_commit(workflow, op)
            if to_idx is None:
                to_idx = next((k for k, i in enumerate(ins) if i.get("name") == grow["name"]), None)
            if to_idx is not None:
                prev = ins[to_idx].get("link")
                if prev is not None and prev != op["link_id"]:
                    _remove_link(workflow, prev)
                ins[to_idx]["grow_id"] = op["link_id"]  # the register follows the winner
        else:
            # Each ordinary grow has its own identity, so this does not gate
            # concurrent siblings. It only pairs the creating connect with a
            # later disconnect of THAT grown input. If the disconnect arrived
            # first, still materialize the same empty slot for convergence,
            # but do not restore its link.
            identity_op = {
                "op": "disconnect",
                "op_id": op["op_id"],
                "actor": op.get("actor"),
                "base_version": op.get("base_version"),
                "stamp": op.get("stamp"),
                "to_node": op["to_node"],
                "grow_id": op["link_id"],
            }
            dynamic_wins = _lww_gate(workflow, identity_op)
            if dynamic_wins:
                _lww_commit(workflow, identity_op)
        if to_idx is None:
            inputcount = grow.get("inputcount")
            if grow.get("promoted"):
                name = grow["name"]
            elif inputcount is not None:
                # Bare-key family (see _next_inputcount_name): a collision must
                # still grow the next free BARE key, never autogrow's dotted
                # base.elemN fallback — that name is meaningless for this family.
                name = _next_inputcount_name(ins, grow["name"])
            else:
                base = _autogrow_base(str(grow["name"]))
                port = None if grow.get("widget") else _autogrow_group_port(graph, dst, base)
                template = None if port is None else port.autogrow_template
                name = _next_autogrow_name(ins, grow["name"], template)
                if port is not None and name != grow["name"]:
                    # A replay collision renamed the slot: never mint one past
                    # the schema's max. The group is full, so this op is dropped
                    # (no-op) — which slot the concurrent race keeps is
                    # arrival-ordered, the same accepted limitation the
                    # inputcount family documents below; the schema bound is not.
                    _lo, hi = port.autogrow_limits
                    occupied = sum(1 for i in ins if str(i.get("name", "")).startswith(base + "."))
                    if hi is not None and occupied >= hi:
                        return
            entry = {
                "name": name,
                "type": grow["type"],
                "link": None,
                "grow_id": op["link_id"],
            }
            if grow.get("widget"):
                # Mark as a converted widget (ComfyUI's widget→input); value stays
                # in widgets_values for positional alignment, converter uses the link.
                entry["widget"] = {"name": grow["widget"]}
            ins.append(entry)
            to_idx = len(ins) - 1
            if inputcount is not None:
                # Bump using the op's mint-time-planned value (NOT re-derived
                # from a post-collision-renamed slot number): every op's
                # contribution to this LWW register must be a static property
                # of the op, independent of what else has applied first, or
                # the two apply orders' winning stamp would carry DIFFERENT
                # values and the graph would fail to converge (P9). Two
                # concurrent connects that both minted against the same next
                # slot (a genuine same-instant race) both plan the same
                # value, so this still converges for that case; a slot that
                # loses the bare-key naming race to a higher number is a
                # known, accepted LWW-register limitation (not a monotonic
                # counter) — the widget may undercount until the next
                # explicit set_widget or connect on this node corrects it.
                _apply_inputcount_bump(workflow, dst, op, graph, inputcount["widget"], inputcount["value"])
        if not grow.get("promoted"):
            if dynamic_wins:
                _pop_pending_dynamic_connect(workflow, identity_op)
            else:
                pending = _pop_pending_dynamic_connect(workflow, identity_op)
                if pending is None:
                    return
                # The reconnect already won this grow-id register before the
                # creating connect materialized its slot. Finish that deferred
                # write now that the destination identity exists.
                op = pending
    else:
        ins = dst.get("inputs")
        grow_id = op.get("grow_id")
        if grow_id is None and op.get("to_name") is not None and isinstance(ins, list):
            # Identity replay: a demotion that removed this input compacted
            # the survivors, so the mint-time slot now addresses a different
            # input (or none). The name is the stable identity: a name that
            # no longer exists lost to the demotion (delete wins), and a name
            # that resolved to a different slot than this op minted is refused
            # on the same register-identity grounds the interior branch
            # documents - the register is slot-keyed on both sides of the
            # wire, and the shared package no-ops a minted slot that no
            # longer exists there.
            to_idx = _input_slot_by_name(ins, op["to_name"])
            if to_idx is None or to_idx != op.get("to_slot"):
                return
        elif grow_id is not None and isinstance(ins, list):
            to_idx = next(
                (index for index, inp in enumerate(ins) if isinstance(inp, dict) and inp.get("grow_id") == grow_id),
                None,
            )
        else:
            to_idx = op["to_slot"]
        if grow_id is not None and isinstance(ins, list) and to_idx is None:
            # A reconnect may arrive before the connect that creates its grown
            # input. Claim the identity register now and retain the winning
            # write until that creator materializes the slot. Recording only
            # op_id here would otherwise make the reconnect unreplayable.
            if not _lww_gate(workflow, op):
                return
            _lww_commit(workflow, op)
            src = _find_by_str(workflow, op["from_node"])
            outs = (src or {}).get("outputs")
            from_slot = op["from_slot"]
            if (
                src is not None
                and isinstance(outs, list)
                and isinstance(from_slot, int)
                and not isinstance(from_slot, bool)
                and 0 <= from_slot < len(outs)
                and isinstance(outs[from_slot], dict)
            ):
                workflow.setdefault("_pending_dynamic_connects", {})[json.dumps(_write_target(op), default=str)] = (
                    copy.deepcopy(op)
                )
            else:
                _pop_pending_dynamic_connect(workflow, op)
            return
        # Slot drift: a replay against a document whose destination SLOT no
        # longer exists (or never did — a node minted from a different catalog
        # generation) must be as total as a vanished node. There is no register
        # to claim: claiming it here would poison the target — the failed op's
        # own stamp would outrank a retry of the identical op, silently losing
        # the connect forever even after the document is repaired.
        if (
            not isinstance(ins, list)
            or not isinstance(to_idx, int)
            or isinstance(to_idx, bool)
            or to_idx < 0
            or to_idx >= len(ins)
            or not isinstance(ins[to_idx], dict)
        ):
            return
        # --- The concrete-input LWW register (op-vocabulary-v1.md amendment v1.2)
        #
        # A concrete input holds at most one link, so "who occupies this slot" is
        # a SCALAR target — ``("input", to_node, to_slot)`` — resolved by exactly
        # the ``_lww_gate``/``_lww_commit`` pair ``set_widget`` uses. Without the
        # gate the occupant was decided by ARRIVAL ORDER, and composed with
        # delete-wins that produced graphs where a link exists in one
        # interleaving and not in another (found adversarially against the
        # TypeScript port: cloud PR #6722, FINDING 1).
        if not _lww_gate(workflow, op):
            return
        # Claiming the register is UNCONDITIONAL once the gate passes: the prior
        # occupant is retired even if this op then turns out to be a delete-wins
        # no-op below. Deferring the retirement until the link is known to be
        # installable would reintroduce order dependence — whether the incumbent
        # survives would depend on whether the concurrent delete of THIS op's
        # source had arrived yet.
        _lww_commit(workflow, op)
        _pop_pending_dynamic_connect(workflow, op)
        prev = dst["inputs"][to_idx].get("link")
        if prev is not None and prev != op["link_id"]:
            _remove_link(workflow, prev)
    # Source concurrently deleted => the winning connect leaves the input EMPTY
    # (delete wins over the link, not over the register claim).
    src = _find_by_str(workflow, op["from_node"])
    if src is None:
        return
    # Source SLOT drift gets the same treatment as a deleted source: delete
    # wins over the LINK, not over the register claim — no crash, the input
    # stays empty, and the claim above (concrete branch) stands.
    outs = src.get("outputs")
    from_slot = op["from_slot"]
    if (
        not isinstance(outs, list)
        or not isinstance(from_slot, int)
        or isinstance(from_slot, bool)
        or from_slot < 0
        or from_slot >= len(outs)
        or not isinstance(outs[from_slot], dict)
    ):
        return
    link = [op["link_id"], op["from_node"], op["from_slot"], op["to_node"], to_idx, op["link_type"]]
    links = workflow.setdefault("links", [])
    if not any(ln[0] == op["link_id"] for ln in links):
        links.append(link)
    dst["inputs"][to_idx]["link"] = op["link_id"]
    out_port = outs[from_slot]
    # A real ComfyUI-serialized never-wired output carries `"links": null` — the
    # key EXISTS, so `setdefault` returns the existing `None` instead of
    # installing a fresh list, and the membership check below would raise
    # `TypeError: argument of type 'NoneType' is not iterable`. Check for None
    # explicitly rather than relying on setdefault's "key missing" semantics.
    if out_port.get("links") is None:
        out_port["links"] = []
    out_links = out_port["links"]
    if op["link_id"] not in out_links:
        out_links.append(op["link_id"])


def _pop_pending_dynamic_connect(workflow: dict, identity_op: dict) -> dict | None:
    """Remove and return a deferred grown-input reconnect for one register."""
    pending = workflow.get("_pending_dynamic_connects")
    if not isinstance(pending, dict):
        return None
    result = pending.pop(json.dumps(_write_target(identity_op), default=str), None)
    if not pending:
        workflow.pop("_pending_dynamic_connects", None)
    return result


def _remove_link(workflow: dict, link_id: Any) -> None:
    """Drop a link tuple and scrub every input/output reference to it."""
    workflow["links"] = [ln for ln in workflow.get("links") or [] if ln[0] != link_id]
    for n in workflow.get("nodes") or []:
        for inp in n.get("inputs") or []:
            if inp.get("link") == link_id:
                inp["link"] = None
        for out in n.get("outputs") or []:
            if link_id in (out.get("links") or []):
                out["links"] = [lid for lid in out["links"] if lid != link_id]


def _apply_disconnect(workflow: dict, op: dict) -> None:
    """Apply a scalar write that leaves a concrete input unoccupied."""
    if op.get("path"):
        _apply_interior_disconnect(workflow, op)
        return
    dst = _find_by_str(workflow, op["to_node"])
    if dst is None:
        return
    ins = dst.get("inputs")
    grow = op.get("grow")
    grow_id = op.get("grow_id")
    if grow_id is None and grow is None and op.get("to_name") is not None and isinstance(ins, list):
        # Identity replay: a demotion that removed this input compacted the
        # survivors, so the mint-time slot now addresses a different input
        # (or none). The name is the stable identity; a name that no longer
        # exists lost to the demotion - delete wins, in either order.
        to_idx = _input_slot_by_name(ins, op["to_name"])
        if to_idx is None:
            return
    else:
        to_idx = None
    if grow_id is not None or (grow is not None and grow.get("promoted")):
        if not _lww_gate(workflow, op):
            return
        _lww_commit(workflow, op)
        _pop_pending_dynamic_connect(workflow, op)
        if not isinstance(ins, list):
            if grow is None or not grow.get("promoted"):
                return
            ins = []
            dst["inputs"] = ins
        if grow_id is not None:
            to_idx = next(
                (i for i, inp in enumerate(ins) if isinstance(inp, dict) and inp.get("grow_id") == grow_id), None
            )
        else:
            to_idx = next(
                (i for i, inp in enumerate(ins) if isinstance(inp, dict) and inp.get("name") == grow["name"]), None
            )
            if to_idx is None:
                entry = {
                    "name": grow["name"],
                    "type": grow["type"],
                    "link": None,
                    "grow_id": op["link_id"],
                }
                if grow.get("widget"):
                    entry["widget"] = {"name": grow["widget"]}
                ins.append(entry)
                to_idx = len(ins) - 1
        if to_idx is not None:
            current = ins[to_idx].get("link")
            if current is not None:
                _remove_link(workflow, current)
            if grow is not None and grow.get("promoted"):
                # A promoted input is one materialized register. Its logical
                # identity follows whichever connect/disconnect wins so both
                # replay orders produce the same saved slot.
                ins[to_idx]["grow_id"] = op["link_id"]
        return
    if to_idx is None:
        to_idx = op["to_slot"]
    if (
        not isinstance(ins, list)
        or not isinstance(to_idx, int)
        or isinstance(to_idx, bool)
        or to_idx < 0
        or to_idx >= len(ins)
        or not isinstance(ins[to_idx], dict)
    ):
        return
    if not _lww_gate(workflow, op):
        return
    _lww_commit(workflow, op)
    current = ins[to_idx].get("link")
    if current is not None:
        _remove_link(workflow, current)


def _apply_interior_disconnect(workflow: dict, op: dict) -> None:
    """Apply a path-scoped disconnect inside one subgraph definition."""
    from comfy_cli.cql import engine as _engine

    try:
        host = _navigate_subgraph_path(workflow, [str(seg) for seg in op["path"]])
    except ValueError:
        return
    definition = _engine._subgraph_defs_by_id(workflow).get(str(host.get("type", "")))
    if definition is None:
        return
    if _definition_instance_count(workflow, str(host.get("type", ""))) > 1:
        return
    dst = next(
        (
            node
            for node in definition.get("nodes") or []
            if isinstance(node, dict) and str(node.get("id")) == str(op["to_node"])
        ),
        None,
    )
    if dst is None:
        return
    ins = dst.get("inputs")
    grow_id = op.get("grow_id")
    if grow_id is not None:
        if not isinstance(ins, list):
            return
        to_idx = next(
            (index for index, inp in enumerate(ins) if isinstance(inp, dict) and inp.get("grow_id") == grow_id),
            None,
        )
        if to_idx is None:
            return
    elif op.get("to_name") is not None:
        # Identity replay: a demotion that removed this input compacted the
        # survivors, so the mint-time slot now addresses a different input
        # (or none). The name is the stable identity; a name that no longer
        # exists lost to the demotion - delete wins, in either order.
        to_idx = _input_slot_by_name(ins, op["to_name"])
        if to_idx is None:
            return
    else:
        to_idx = op["to_slot"]
    if (
        not isinstance(ins, list)
        or not isinstance(to_idx, int)
        or isinstance(to_idx, bool)
        or not 0 <= to_idx < len(ins)
        or not isinstance(ins[to_idx], dict)
    ):
        return
    current = ins[to_idx].get("link")
    if current is not None:
        link = next((row for row in definition.get("links") or [] if _interior_link_id(row) == current), None)
        origin_id, target_id, target_slot = _interior_link_endpoints(link)
        node_ids = {str(node.get("id")) for node in definition.get("nodes") or [] if isinstance(node, dict)}
        if str(origin_id) not in node_ids or str(target_id) != str(dst.get("id")) or target_slot != to_idx:
            return
    if not _lww_gate(workflow, op):
        return
    _lww_commit(workflow, op)
    if current is not None:
        _remove_interior_link(definition, current)


def _apply_delete_node(workflow: dict, op: dict, graph=None) -> None:
    if op.get("path"):
        _apply_interior_delete_node(workflow, op, graph)
        return
    node_id = str(op["node_id"])  # node identity is compared as a string (amendment v1.2)
    workflow["nodes"] = [n for n in workflow.get("nodes") or [] if str(n.get("id")) != node_id]
    removed = set(op.get("removed_links") or [])
    kept = [
        ln
        for ln in workflow.get("links") or []
        if ln[0] not in removed and str(ln[1]) != node_id and str(ln[3]) != node_id
    ]
    workflow["links"] = kept
    kept_ids = {ln[0] for ln in kept}
    # Scrub dangling references so no input/output points at a gone link.
    for n in workflow.get("nodes") or []:
        for inp in n.get("inputs") or []:
            if inp.get("link") is not None and inp["link"] not in kept_ids:
                inp["link"] = None
        for out in n.get("outputs") or []:
            out["links"] = [lid for lid in (out.get("links") or []) if lid in kept_ids]
    pending = workflow.get("_pending_dynamic_connects")
    if isinstance(pending, dict):
        for key, deferred in list(pending.items()):
            if not isinstance(deferred, dict) or str(deferred.get("to_node")) == node_id:
                pending.pop(key, None)
        if not pending:
            workflow.pop("_pending_dynamic_connects", None)


def _apply_delete_node_demotion(workflow: dict, op: dict, host: dict, definition: dict, graph) -> None:
    """Apply the demotion plan a delete op carries, before the node goes.

    Replay is identity-based: the plan names the removed inputs and the
    surviving ones, and the values are re-derived from the LIVE document, so
    a concurrent write to a survivor is preserved instead of overwritten by
    a creation-time snapshot. A legacy survivor only exists once the proxy
    migration has run, so the plan's repair ids drive that flush first —
    with them the flush is byte-for-byte the creation-time one; without a
    catalog there is nothing to flush into and the survivor is read from
    its interior source.
    """
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    plan = op.get("demote_promotions")
    if not plan:
        return
    removed = set(plan.get("removed") or [])
    if not removed:
        return
    # An offline replay cannot flush a legacy promotion into its declared
    # slot, so the surviving values could not be realigned to the array the
    # applier would write; refuse BEFORE anything mutates (the same refusal
    # the creator makes), rather than half-demoting into a mismatch a later
    # catalog flush cannot repair.
    if graph is None and _promoted._proxy_tuples(host):
        raise ValueError(
            "replaying this delete needs the node catalog: the demoted promotion is a legacy "
            "proxyWidgets entry whose surviving widgets only acquire declared slots through "
            "the proxy migration"
        )
    # The same guard for an ANCESTOR that still holds legacy tuples: its value
    # layout is proxy-ordered, the realignment below would read the wrong
    # slot, and the plan carries no repair ids for the ancestor's own
    # flush - so refuse here too, before anything mutates.
    for depth in range(1, len(op["path"])):
        ancestor = _navigate_subgraph_path(workflow, [str(seg) for seg in op["path"][:depth]])
        if _promoted._proxy_tuples(ancestor):
            raise ValueError(
                "replaying this delete needs the ancestor's legacy layout reconciled first: the "
                f"host at {'/'.join([str(s) for s in op['path'][:depth]])} still holds proxyWidgets "
                "entries, so its value order is not the declaration order this demotion aligns by"
            )
    defs = _engine._subgraph_defs_by_id(workflow)

    # Each ancestor's LIVE pre-demotion layout: the widget-backed input names
    # and their slot in the ancestor's current array. Captured before anything
    # mutates, because the realignment below must read the survivors' values
    # out of the array CONCURRENT WRITES resolved against (name -> live slot),
    # and because a planned count or mint-time index cannot know that an
    # earlier op in this same replay already realigned the array. A concurrent
    # autogrow that lengthened the array shows up as a name this map lacks.
    pre_ancestor_maps: dict[int, dict[str, int]] = {}
    ancestor_path = [str(seg) for seg in op["path"]]
    for depth in range(1, len(ancestor_path)):
        try:
            ancestor_host = _navigate_subgraph_path(workflow, ancestor_path[:depth])
        except ValueError:
            continue
        ancestor_def = defs.get(str(ancestor_host.get("type", "")))
        if ancestor_def is None:
            continue
        _promoted._invalidate_promotion_caches(defs, ancestor_def)
        pre_ancestor_maps[depth] = {
            pi.name: pi.value_index for pi in _promoted.promoted_inputs(ancestor_def, defs) if pi.is_widget
        }

    # Boundary links owned exclusively by a demoted input leave with it -
    # including links feeding a SURVIVING node (the input proxy fans out) -
    # so collect every linkId the demoted declarations hold BEFORE they go.
    demoted_link_ids = {
        str(link_id)
        for inp in definition.get("inputs") or []
        if isinstance(inp, dict) and inp.get("name") in removed
        for link_id in (inp.get("linkIds") or [])
    }

    if graph is not None and _promoted._proxy_tuples(host):
        _promoted.flush_proxy_migration(
            workflow,
            host,
            graph,
            ids=plan.get("repair_ids") or None,
            instance_path=[str(seg) for seg in op["path"]],
        )

    # Surviving values, read from the live document: its own slot first,
    # then the interior source. A survivor the flush quarantined (still in
    # proxyWidgets, no declared slot yet) reads through its legacy entry.
    values: list[Any] = []
    surviving = set(plan.get("surviving") or [])
    for p in _promoted.promoted_inputs(definition, defs):
        if not p.is_widget or p.name not in surviving:
            continue
        value = _promoted.host_value(host, p)
        if value is _promoted.UNSET:
            value = _promoted.source_value(workflow, definition, p, graph, defs)
        values.append(None if value is _promoted.UNSET else value)
    if not surviving and values:
        return

    # The definition loses the demoted inputs; their boundary links are
    # dropped with them, and the slot indices of every later input shift.
    definition["inputs"] = [
        inp for inp in definition.get("inputs") or [] if not (isinstance(inp, dict) and inp.get("name") in removed)
    ]
    for link in definition.get("links") or []:
        if str(_interior_link_id(link)) in demoted_link_ids:
            pass  # collected below, with the boundary scrub
    kept_def_links = [
        link for link in definition.get("links") or [] if str(_interior_link_id(link)) not in demoted_link_ids
    ]
    if len(kept_def_links) != len(definition.get("links") or []):
        definition["links"] = kept_def_links
        kept_ids = {str(_interior_link_id(link)) for link in kept_def_links}
        for boundary in [*(definition.get("inputs") or []), *(definition.get("outputs") or [])]:
            if isinstance(boundary, dict) and isinstance(boundary.get("linkIds"), list):
                boundary["linkIds"] = [lid for lid in boundary["linkIds"] if str(lid) in kept_ids]
        for node in definition.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            for inp in node.get("inputs") or []:
                if isinstance(inp, dict) and inp.get("link") is not None and str(inp["link"]) not in kept_ids:
                    inp["link"] = None
            for out in node.get("outputs") or []:
                if isinstance(out, dict) and isinstance(out.get("links"), list):
                    out["links"] = [lid for lid in out["links"] if str(lid) in kept_ids]
    # The host loses the demoted markers, and its parent scope loses the
    # links that fed them (and re-targets the surviving ones onto their
    # shifted slots): a link into a demoted input would otherwise dangle
    # onto whatever input took its place.
    _demote_host_inputs_and_links(workflow, op, host, removed)
    # Realigned host values: the survivors, declaration order, live values.
    host["widgets_values"] = values
    _promoted._invalidate_promotion_caches(defs, definition)
    _realign_ancestor_hosts(workflow, op, host, graph, pre_ancestor_maps)


def _promoted_host_input_demoted(workflow: dict, dst: dict, name: str) -> bool:
    """Whether a promoted `connect` target no longer exists in its definition.

    A demote removes the declaration outright, so after one the name is
    simply not declared any more and a replayed connect must not resurrect
    the host marker for it — delete wins in either order, exactly like a
    connect whose destination node is gone. A name the definition still
    declares is unaffected (the connect materializes its first marker), and
    a host that is not a subgraph instance is none of this function's
    business.
    """
    from comfy_cli.cql import engine as _engine

    definition = _engine._subgraph_defs_by_id(workflow).get(str(dst.get("type", "")))
    if definition is None:
        return False
    return name not in {str(inp.get("name", "")) for inp in definition.get("inputs") or [] if isinstance(inp, dict)}


def _demote_host_inputs_and_links(workflow: dict, op: dict, host: dict, removed: set[str]) -> None:
    """Scrub demoted host inputs - and the parent links that fed them - from `host`.

    The host's parent scope is the container that holds `host` (the workflow
    itself for a top-level instance, the enclosing definition for a nested
    one). Links into a demoted input are removed, the source outputs that
    fed only them lose the reference, and the target slot of every surviving
    link into this host is re-indexed onto its input's new position.
    """
    parent = workflow
    path = [str(seg) for seg in op["path"]]
    if len(path) > 1:
        from comfy_cli.cql import engine as _engine

        parent_host = _navigate_subgraph_path(workflow, path[:-1])
        parent_defs = _engine._subgraph_defs_by_id(workflow)
        parent = parent_defs.get(str(parent_host.get("type", "")))
        if parent is None:
            return
    host_inputs = host.get("inputs") or []
    removed_slots = {idx for idx, inp in enumerate(host_inputs) if isinstance(inp, dict) and inp.get("name") in removed}
    if not removed_slots:
        return
    remap = {}
    slot = 0
    for idx, inp in enumerate(host_inputs):
        if idx in removed_slots:
            continue
        remap[idx] = slot
        slot += 1
    host_id = str(host.get("id"))
    removed_link_ids: set[str] = set()
    kept_links = []
    for link in parent.get("links") or []:
        if isinstance(link, dict):
            link_id = link.get("id")
            target_id, target_slot = link.get("target_id"), link.get("target_slot")
        else:
            link_id = link[0]
            target_id, target_slot = link[3], link[4]
        if str(target_id) == host_id and target_slot in removed_slots:
            removed_link_ids.add(str(link_id))
            continue
        if str(target_id) == host_id and target_slot in remap:
            if isinstance(link, dict):
                link["target_slot"] = remap[target_slot]
            else:
                link[4] = remap[target_slot]
        kept_links.append(link)
    parent["links"] = kept_links
    # A boundary input of the parent definition that kept a removed link in
    # its linkIds would resolve through a dead link, and a demotion applied
    # after an interior connect (which already scrubbed it) would otherwise
    # leave the two replay orders disagreeing about the projection.
    for boundary in parent.get("inputs") or []:
        if isinstance(boundary, dict) and isinstance(boundary.get("linkIds"), list):
            boundary["linkIds"] = [lid for lid in boundary["linkIds"] if str(lid) not in removed_link_ids]
    # Scrub the source outputs that only fed a demoted input.
    for node in parent.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        for out in node.get("outputs") or []:
            if isinstance(out, dict) and isinstance(out.get("links"), list):
                out["links"] = [lid for lid in out["links"] if str(lid) not in removed_link_ids]
    host["inputs"] = [inp for idx, inp in enumerate(host_inputs) if idx not in removed_slots]


def _realign_ancestor_hosts(workflow: dict, op: dict, host: dict, graph, pre_ancestor_maps: dict | None = None) -> None:
    """Realign every ancestor host whose promoted widgets changed underneath it.

    A widget-backed input of an ancestor that resolves (through a nested
    instance) to a demoted input stops being widget-backed, and the
    ancestor's remaining widget slots shift.

    Everything here is read off the LIVE document, because no creation-time
    number survives compounding replays: the planned survivor COUNT matches
    a misaligned array in the two-independent-demotions case (the second
    demote sees a length equal to its plan and skips, leaving a value on the
    wrong input). The one reading the live document cannot answer is where a
    survivor's value currently SITS - post-demote ``promoted_inputs``
    re-indexes survivors onto the head of the (still stale-length) array -
    and two sources supply it, in this order:

    * the plan's pre-demote indices, valid exactly while the live array
      still has the creation-time widget count (a demotion strictly shrinks
      it, so a match means no earlier demotion touched this ancestor);
    * otherwise the live pre-demotion ordinal (``pre_ancestor_maps``,
      snapshotted before this op mutated anything) - the layout concurrent
      writes resolved their name->index against.

    A layout that is stale WITHOUT a demotion (an unrelated op unbound a
    promoted input and never realigned the array) only the planned indices
    can read. The value itself is always read live, so a concurrent write
    to a survivor is preserved exactly like a same-level one.

    Rewrite happens only when the desired array differs from the current one
    (identity AND values), which keeps replay idempotent: an already
    realigned document - or a concurrent write that landed afterwards - is
    left untouched unless its layout really disagrees.
    """
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    plan = op.get("demote_promotions") or {}
    planned_indices = plan.get("ancestor_pre_indices") or []
    path = [str(seg) for seg in op["path"]]
    defs = _engine._subgraph_defs_by_id(workflow)
    for depth in range(1, len(path)):
        ancestor = _navigate_subgraph_path(workflow, path[:depth])
        ancestor_def = defs.get(str(ancestor.get("type", "")))
        if ancestor_def is None:
            continue
        _promoted._invalidate_promotion_caches(defs, ancestor_def)
        # The live POST-demote widget-backed inputs are the only honest
        # survivor set: an earlier op in this same replay may have demoted
        # more of them than this plan ever saw, and only the live document
        # can say which are left.
        now = [p for p in _promoted.promoted_inputs(ancestor_def, defs) if p.is_widget]
        pre_map = (pre_ancestor_maps or {}).get(depth) or {}
        creation_indices = planned_indices[depth - 1] if depth - 1 < len(planned_indices) else {}
        current = ancestor.get("widgets_values")
        if not isinstance(current, list):
            continue
        # While the array still has its creation-time layout (no earlier
        # demotion realigned it) the planned indices are the honest read;
        # past that only the live ordinal knows where a survivor sits.
        planned_layout = len(current) == len(creation_indices)
        values: list[Any] = []
        for p in now:
            idx = creation_indices.get(p.name) if planned_layout else None
            if idx is None or not 0 <= idx < len(current):
                idx = pre_map.get(p.name)
            value = _promoted.UNSET
            if isinstance(idx, int) and 0 <= idx < len(current):
                value = current[idx]
            if value is _promoted.UNSET:
                value = _promoted.source_value(workflow, ancestor_def, p, graph, defs)
            values.append(None if value is _promoted.UNSET else value)
        if values != current:
            ancestor["widgets_values"] = values


def _apply_interior_delete_node(workflow: dict, op: dict, graph=None) -> None:
    """Apply a path-scoped delete inside one single-instance definition."""
    from comfy_cli.cql import engine as _engine

    try:
        host = _navigate_subgraph_path(workflow, [str(seg) for seg in op["path"]])
    except ValueError:
        return
    definition = _engine._subgraph_defs_by_id(workflow).get(str(host.get("type", "")))
    if definition is None or _definition_instance_count(workflow, str(host.get("type", ""))) > 1:
        return
    _apply_delete_node_demotion(workflow, op, host, definition, graph)
    node_id = str(op["node_id"])
    definition["nodes"] = [
        node
        for node in definition.get("nodes") or []
        if not (isinstance(node, dict) and str(node.get("id")) == node_id)
    ]
    removed = {str(link_id) for link_id in op.get("removed_links") or []}
    kept = []
    for link in definition.get("links") or []:
        origin_id, target_id, _ = _interior_link_endpoints(link)
        if str(_interior_link_id(link)) in removed or str(origin_id) == node_id or str(target_id) == node_id:
            removed.add(str(_interior_link_id(link)))
            continue
        kept.append(link)
    definition["links"] = kept
    kept_ids = {str(_interior_link_id(link)) for link in kept}
    # Links from the input proxy / into the output proxy are also listed on the
    # definition's boundary slots; a stale id there leaves the slot "connected"
    # to a link that no longer exists.
    for boundary in [*(definition.get("inputs") or []), *(definition.get("outputs") or [])]:
        if isinstance(boundary, dict) and isinstance(boundary.get("linkIds"), list):
            boundary["linkIds"] = [link_id for link_id in boundary["linkIds"] if str(link_id) not in removed]
    for node in definition.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        for inp in node.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("link") is not None and str(inp["link"]) not in kept_ids:
                inp["link"] = None
        for out in node.get("outputs") or []:
            if isinstance(out, dict) and isinstance(out.get("links"), list):
                out["links"] = [link_id for link_id in out["links"] if str(link_id) in kept_ids]
    if isinstance(definition.get("node_order"), list):
        definition["node_order"] = [value for value in definition["node_order"] if str(value) != node_id]
    if isinstance(definition.get("link_order"), list):
        definition["link_order"] = [value for value in definition["link_order"] if str(value) in kept_ids]


def _apply_clear(workflow: dict, op: dict) -> None:
    workflow["nodes"] = []
    workflow["links"] = []
    if "groups" in workflow:
        workflow["groups"] = []
    workflow.pop("_pending_dynamic_connects", None)


#: Document-identity keys a ``reset_doc`` keeps. Everything else is discarded:
#: the point of the op is that nothing from the old document survives it. The
#: id stays so the reset document is still THIS workflow, not a new one.
_RESET_DOC_KEEP = ("id",)


def _apply_reset_doc(workflow: dict, op: dict) -> None:
    """Replace the whole document with the empty baseline, bookkeeping included.

    Unlike ``_apply_clear`` this drops ``last_node_id``/``last_link_id``,
    ``_applied_ops``, ``_widget_stamps`` and deferred writes
    (``_pending_dynamic_connects``, ``_deferred_widget_ops``) — the history
    barrier of §1.6. Structured-edit ids are random and independent of the
    high-water marks; resetting the marks also deliberately resets any legacy
    frontend allocator because no pre-reset identity or replay history survives
    this operation.
    """
    kept = {k: workflow[k] for k in _RESET_DOC_KEEP if k in workflow}
    workflow.clear()
    workflow.update(kept)
    workflow["nodes"] = []
    workflow["links"] = []
    workflow["groups"] = []
    workflow["last_node_id"] = 0
    workflow["last_link_id"] = 0
    workflow["_applied_ops"] = []
    workflow["_applied_op_digests"] = {}
    workflow["_widget_stamps"] = {}


# ---------------------------------------------------------------------------
# conflict detection + canonicalization (for ask-to-merge / convergence checks)
# ---------------------------------------------------------------------------


def _write_target(op: dict) -> tuple:
    """The conflict/write target of an op — the LWW register it claims.

    NODE IDS ARE NORMALIZED WITH ``str()`` (amendment v1.2). Node ids are
    legitimately either JSON type — historical workflows carry string ids and
    subgraph addresses are strings like ``"57:3"`` — while every lookup path
    resolves them as strings (``_find_by_str``). Building the target from the
    raw value gave ``7`` and ``"7"`` two different registers for one node, so
    ``_lww_gate`` never compared them and the pair converged by apply order
    (adversarial finding, comfy-multi-player PR #6725). Interior writes already
    normalized their path; every case now matches.
    """
    kind = op["op"]
    if kind == "set_widget":
        # Subgraph writes target the resolved interior path so the flat promoted
        # form (``57.text``) and the nested form (``57/27.text``) that land on the
        # same interior widget share one write target (converge, not clobber).
        if op.get("path"):
            return ("widget", tuple(str(s) for s in op["path"]), op["inner_widget"])
        return ("widget", str(op["node_id"]), op["widget"])
    if kind == "set_node_field":
        # One register per (node, field) — never the widget one (§1.8): a
        # title write and a flag write on one node never contend, and
        # neither collides with a same-named widget's register.
        return ("node_field", str(op["node_id"]), op["field"])
    if kind in ("add_node", "delete_node"):
        if op.get("path"):
            return ("node", tuple(str(s) for s in op["path"]), str(op["node_id"]))
        return ("node", str(op["node_id"]))
    if kind in ("connect", "disconnect"):
        grow = op.get("grow")
        if grow is not None:
            # Two autogrow connects onto the same base share a target (their
            # relative order in the batch is the sequence decision the merge
            # consumer must make); distinct bases don't collide.
            if grow.get("promoted"):
                # A promoted subgraph input is one register per declared NAME
                # (names may contain dots: ``images.image0``), never per base.
                return ("input", str(op["to_node"]), "grow", str(grow["name"]))
            # The group is everything before the LAST dot: a group nested
            # under a dynamic combo (``model.reference_images.image_1``) must
            # not share a target with its sibling (``model.reference_videos``).
            return ("input", str(op["to_node"]), "grow", _autogrow_base(str(grow["name"])))
        if op.get("grow_id") is not None:
            # A reconnect or disconnect of an existing grown input claims the
            # same identity register as its creating connect.
            if op.get("path"):
                return (
                    "input",
                    tuple(str(seg) for seg in op["path"]),
                    str(op["to_node"]),
                    "grow_id",
                    op["grow_id"],
                )
            return ("input", str(op["to_node"]), "grow_id", op["grow_id"])
        if op.get("path"):
            # An interior input is its own register, scoped by the instance path
            # (comfy-multi-player ``writeTarget``): ``2011`` inside 70 is not a
            # top-level node 2011.
            return ("input", tuple(str(seg) for seg in op["path"]), str(op["to_node"]), op["to_slot"])
        return ("input", str(op["to_node"]), op["to_slot"])
    if kind == "define_subgraph":
        return ("subgraph", str(op["subgraph_id"]))
    return (kind,)


def detect_conflict(a: dict, b: dict) -> bool:
    """True iff two ops write the same target incompatibly — the signal V0's
    ask-to-merge raises instead of silently clobbering. Two autogrow connects to
    the same base conflict here (their batch order is undecidable leaderlessly)
    even though :func:`apply_op` keeps both connections and ``canonical`` treats
    their order as immaterial."""

    def mutated_definition_path(op: dict) -> list[str] | None:
        path = op.get("path")
        if isinstance(path, list) and path:
            # set_widget's path includes the interior target node; the other
            # path-scoped ops carry the owning host path directly.
            return [str(item) for item in (path[:-1] if op.get("op") == "set_widget" else path)]
        promoted = op.get("promoted")
        if op.get("op") == "set_widget" and isinstance(promoted, dict) and promoted.get("repair"):
            instance_path = promoted.get("instance_path")
            if isinstance(instance_path, list) and instance_path:
                return [str(item) for item in instance_path]
        return None

    def reuse_conflicts_with_mutation(reuse_op: dict, mutation_op: dict) -> bool:
        metadata = reuse_op.get("subgraph_reuse")
        mutation_path = mutated_definition_path(mutation_op)
        if not isinstance(metadata, dict) or mutation_path is None:
            return False
        for raw_path in metadata.get("existing_instance_paths") or []:
            if not isinstance(raw_path, list) or not raw_path:
                continue
            instance_path = [str(item) for item in raw_path]
            if mutation_path[: len(instance_path)] == instance_path:
                return True
        return False

    if reuse_conflicts_with_mutation(a, b) or reuse_conflicts_with_mutation(b, a):
        return True

    target_a = _write_target(a)
    target_b = _write_target(b)
    if a["op"] == "set_widget" and b["op"] == "set_widget" and target_a[:-1] == target_b[:-1]:
        widget_a, widget_b = str(target_a[-1]), str(target_b[-1])
        # A dynamic-combo selector owns the dotted sub-widget roster below it.
        # A concurrent selector/sub-widget pair can therefore be order-dependent
        # even though their leaf names differ; route it through ask-to-merge.
        if widget_a.startswith(f"{widget_b}.") or widget_b.startswith(f"{widget_a}."):
            return True
    if target_a != target_b:
        return False
    if a["op"] == "set_widget" and b["op"] == "set_widget":
        return a.get("value") != b.get("value")
    return True


def _slot_identity(inp: dict) -> tuple:
    """A position-independent identity for an input slot: an autogrown slot is
    keyed by its ``grow_id`` (stable across apply order), a fixed slot by name."""
    if isinstance(inp, dict) and inp.get("grow_id") is not None:
        return ("grow", inp["grow_id"])
    return ("name", inp.get("name") if isinstance(inp, dict) else None)


def canonical(workflow: dict) -> dict:
    """A comparison-stable view: strip apply bookkeeping and normalize every
    order-dependent-but-semantically-immaterial detail away. Two graphs that
    converged are ``canonical``-equal regardless of the order ops were applied in.

    Normalizations: nodes ordered by id; links ordered by id AND their target
    slot resolved from a raw list index to a position-independent identity (so a
    concurrently-grown slot landing at a different index still matches);
    autogrown input slots ordered by ``grow_id`` with their order-dependent
    display name folded out; subgraph definitions ordered by id.
    """
    w = copy.deepcopy(workflow)
    w.pop("_applied_ops", None)
    w.pop("_applied_op_digests", None)
    w.pop("_widget_stamps", None)
    w.pop("_pending_dynamic_connects", None)
    w.pop("_deferred_widget_ops", None)
    nodes = w.get("nodes")
    # Capture each node's original index -> slot identity BEFORE reordering
    # inputs, so links (which reference the raw index) can be rewritten.
    # Node/link ids are legitimately either JSON type (amendment v1.2) — every
    # key and sort below normalizes with ``str()``: the oracle must be able to
    # COMPARE any legal document, and a raw-typed sort key raised ``TypeError``
    # on the very int/string mix the vocabulary declares legal, while a
    # raw-typed identity key made ``7`` and ``"7"`` miss each other.
    slot_identity: dict[str, dict[int, tuple]] = {}
    if isinstance(nodes, list):
        for n in nodes:
            if not isinstance(n, dict):
                continue
            slot_identity[str(n.get("id"))] = {i: _slot_identity(inp) for i, inp in enumerate(n.get("inputs") or [])}
        # Reorder each node's grown slots deterministically (by grow_id) and drop
        # their display name, which is order-dependent (image0 vs image1).
        for n in nodes:
            if not isinstance(n, dict) or not isinstance(n.get("inputs"), list):
                continue
            fixed = [i for i in n["inputs"] if not (isinstance(i, dict) and i.get("grow_id") is not None)]
            grown = sorted(
                (i for i in n["inputs"] if isinstance(i, dict) and i.get("grow_id") is not None),
                key=lambda i: str(i["grow_id"]),
            )
            for i in grown:
                i["name"] = "\x00grow"
            n["inputs"] = fixed + grown
        w["nodes"] = sorted(nodes, key=lambda n: str(n.get("id")))
    links = w.get("links")
    if isinstance(links, list):
        canon = []
        for ln in links:
            ln = list(ln)
            if len(ln) >= 5:
                ident = slot_identity.get(str(ln[3]), {}).get(ln[4]) if isinstance(ln[4], int) else None
                if ident is not None:
                    ln[4] = ident
            canon.append(ln)
        w["links"] = sorted(canon, key=lambda ln: str(ln[0]))
    definitions = w.get("definitions")
    defs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    if isinstance(defs, list):
        w["definitions"]["subgraphs"] = sorted(defs, key=lambda sg: str(sg.get("id", "")))
    return w


#: Save-format version this module emits — array-style `links`, matching what
#: `apply_op` builds and what the frontend's zod schema expects.
SAVE_FORMAT_VERSION = 0.4


def _max_id(values) -> int:
    """Largest non-negative int in ``values``; 0 when there is none."""
    best = 0
    for v in values:
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if n > best:
            best = n
    return best


def complete_save_format(workflow: dict) -> dict:
    """Fill the save-format keys a consumer is entitled to assume.

    We emitted ``{nodes, links, last_node_id}`` and omitted ``version`` and
    ``last_link_id``. The frontend's ``validateComfyWorkflow`` zod schema
    requires them, so every consumer had to patch the document before it could
    be used — a downstream consumer had to carry its own normalization step
    doing exactly this. Completing it at the source deletes that for every
    current and future caller.

    Only ABSENT keys are filled: a document that already declares a version or
    carries its own counters keeps them, so this never rewrites a producer's
    intent. Counters are derived from content, so they cannot under-report an
    id that is actually in use.
    """
    workflow.setdefault("version", SAVE_FORMAT_VERSION)

    if "last_node_id" not in workflow:
        nodes = workflow.get("nodes")
        workflow["last_node_id"] = (
            _max_id(n.get("id") for n in nodes if isinstance(n, dict)) if isinstance(nodes, list) else 0
        )

    if "last_link_id" not in workflow:
        links = workflow.get("links")
        # A link row is [link_id, src, src_slot, tgt, tgt_slot, type].
        workflow["last_link_id"] = (
            _max_id(ln[0] for ln in links if isinstance(ln, list | tuple) and ln) if isinstance(links, list) else 0
        )
    return workflow


def strip_internal(workflow: dict) -> dict:
    """Remove apply-only bookkeeping and complete the save format before serializing.

    Called at every point the document leaves this process, so the two
    guarantees — no internal bookkeeping, no missing save-format keys — hold for
    file writes, ``--stdout`` and batch output alike.
    """
    workflow.pop("_applied_ops", None)
    workflow.pop("_applied_op_digests", None)
    workflow.pop("_widget_stamps", None)
    workflow.pop("_pending_dynamic_connects", None)
    workflow.pop("_deferred_widget_ops", None)
    return complete_save_format(workflow)


# ---------------------------------------------------------------------------
# schema helpers
# ---------------------------------------------------------------------------


# Widget input types a fresh node gets a socket entry for. The frontend gives
# every non-socketless widget input a socket and serializes it as
# ``{"name", "type", "widget": {"name"}}``; without the entry the shared document
# has no slot for a link a human draws into that socket, so the link never
# reaches the document.
_SOCKETED_WIDGET_TYPES = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})


def _widget_input_entries(m, order: list[str]) -> list[dict]:
    """Socket entries for every widget in ``order``, or none.

    Without object_info the converter names saved values from these entries by
    position, so sockets for only some widgets would misname the rest. A node
    with a widget that has no entry of its own (a dynamic combo, a union type, a
    socketless widget) keeps the convert-on-connect path instead.
    """
    entries = [
        {"name": p.name, "type": p.type, "widget": {"name": p.name}, "link": None}
        for p in m.inputs
        if not p.is_link and not p.is_socketless and p.type in _SOCKETED_WIDGET_TYPES
    ]
    if [e["name"] for e in entries] != [name for name in order if name != "control_after_generate"]:
        return []
    return entries


def _build_node(node_id: int, class_type: str, m, graph, pos: list, size: list, title: str | None = None) -> dict:
    # Link inputs first, so their indices are unchanged; widget sockets after.
    inputs = [{"name": p.name, "type": p.type, "link": None} for p in m.inputs if p.is_link]
    outputs = [{"name": p.name, "type": p.type, "links": []} for p in m.outputs]
    # Widget values in positional order, including dynamic-combo selectors and
    # their sub-widgets — sourced from the engine so add-node matches the converter.
    defaults = graph.widget_defaults(class_type)
    order = graph.widget_order_default(class_type)
    # A trailing name with no default is a frontend-injected ``serialize:
    # false`` slot (``upload``, ``audioUI``): the frontend writes nothing for
    # it, so neither does a fresh node — no phantom trailing ``null``.
    while order and order[-1] not in defaults:
        order = order[:-1]
    inputs += _widget_input_entries(m, order)
    widgets = [defaults.get(name) for name in order]
    node = {
        "id": node_id,
        "type": class_type,
        "pos": list(pos),
        "size": list(size),
        "flags": {},
        "order": 0,
        "mode": 0,
        "inputs": inputs,
        "outputs": outputs,
    }
    if title is not None:
        # Omitted (never an empty/None key) unless requested: the frontend
        # falls back to the class's own display name whenever a node carries
        # no `title`, and writing one unconditionally would defeat that
        # fallback for every node minted without an explicit title.
        node["title"] = title
    node["properties"] = {}
    node["widgets_values"] = widgets
    return node


def _agent_note_flag(spec: dict, index: int) -> bool:
    """The add_node spec's ``agent_note``: a bool, and only on an annotation class."""
    value = spec.get("agent_note", False)
    if not isinstance(value, bool):
        raise ValueError(f"spec #{index} (add_node): `agent_note` must be true or false, got {value!r}")
    class_type = spec.get("class_type")
    # A list or dict class_type is unhashable: check the type before the set.
    if value and not (isinstance(class_type, str) and class_type in AUTHORABLE_VIRTUAL_NODE_TYPES):
        raise ValueError(
            f"spec #{index} (add_node): `agent_note` is only valid for annotation nodes "
            f"({', '.join(sorted(AUTHORABLE_VIRTUAL_NODE_TYPES))})"
        )
    return value


def _build_note_node(node_id: int, class_type: str, pos: list, size: list, text: str, title: str | None = None) -> dict:
    """Frontend shape of a `Note` / `MarkdownNote`: no sockets, one positional
    widget carrying the text. Mirrors what the frontend serialises for a note
    it created itself (noteNode.ts), so the multi-player applier stores the
    value opaquely and the follower renders the text box."""
    node = {
        "id": node_id,
        "type": class_type,
        "pos": list(pos),
        "size": list(size),
        "flags": {},
        "order": 0,
        "mode": 0,
        "inputs": [],
        "outputs": [],
        "properties": {},
        "widgets_values": [text],
    }
    if title is not None:
        node["title"] = title
    return node


def _note_text(node: dict) -> str:
    """The body of a serialised ``Note``/``MarkdownNote``: ``widgets_values[0]``
    when it is a string, else ``""`` — a hand-edited or foreign document may
    carry a missing/non-list/non-string slot, and the spec contract is "text is
    a string"."""
    values = node.get("widgets_values")
    if isinstance(values, list) and values and isinstance(values[0], str):
        return values[0]
    return ""


def _other_option_widget_error(
    graph, class_type: str, widget: str, order: list[str], widgets_values, node_id: Any = None
) -> ValueError | None:
    """The refusal for a dynamic-combo sub-widget the node's CURRENT option
    lacks but another option reveals, or ``None`` when that isn't the case.

    E.g. ``model.prompt_expansion_mode`` on MinimaxHailuo03* nodes, which
    only the "MiniMax H3 Max"/"Max Turbo" options reveal. The plain "not found;
    available: …" listed the current option's widgets and never named the
    option to switch to, so a caller could only re-send the same write. Worded without
    "not found" on purpose: the name is real, so the sibling-address
    enrichment must not fire.
    """
    found = graph.dynamic_sub_widget_options(class_type, widget, widgets_values)
    if found is None:
        return None
    selector, keys = found
    if selector not in order:
        # A nested selector the node's current outer option hides (`model.mode`
        # under a `model` option without it). "Set model.mode first" would
        # send the caller on a write that fails too, so keep the plain refusal.
        return None
    absent = object()
    current: Any = absent
    if widgets_values is not None:
        idx = order.index(selector)
        if idx < len(widgets_values):
            current = widgets_values[idx]
    if current is absent:
        current = graph.widget_default_for_node(class_type, selector, widgets_values)
    options = " or ".join(repr(k) for k in keys)
    addr = f"{node_id}.{selector}" if node_id is not None else selector
    return ValueError(
        f"widget {widget!r} on {class_type} exists only when {selector} is {options}; "
        f"this node has {selector}={current!r}. Set `{addr}` to one of those options first "
        f"(that rebuilds the {selector}.* widgets from their defaults), then set {widget!r}"
    )


def _widget_index(
    graph,
    class_type: str,
    widget: str,
    widgets_values=None,
    *,
    node_id: Any = None,
    node: dict | None = None,
) -> int:
    # Node-aware twice over. The dynamic combo's sub-widgets expand by this
    # node's actual selected key (from ``widgets_values``) rather than the
    # schema's first key, AND in the order the node was SAVED with when it
    # records one (``inputs[].widget`` markers). The second part matters because
    # ``widgets_values`` is positional against the save's layout: an option that
    # has since gained a sub-input shifts every later slot, and the write then
    # lands on a neighbour. On a pre-``auto_upscale`` Seedance save that meant
    # ``set-widget seed`` overwrote the seed's ``control_after_generate`` marker
    # and left the seed itself alone.
    from comfy_cli.cql import engine as _eng  # lazy: engine imports this module at load time

    saved_names = _eng.saved_widget_order(node, graph, class_type)
    order = graph.widget_order_for_node(class_type, widgets_values, saved_names)
    # A frontend-injected slot (``upload``/``audioUI``/``PREVIEW_3D`` ``image``)
    # sits in ``order`` — it owns a position — but has no schema port to
    # validate against and ``slots`` never advertises it; refuse it by name so
    # it can't become a ghost target. ``control_after_generate`` is also
    # unadvertised but stays writable (it carries a real user value).
    if widget in graph.frontend_injected_widget_names(class_type):
        raise frontend_injected_widget_error(
            class_type, widget, graph.editable_widget_names(class_type, widgets_values, saved_names)
        )
    if widget not in order:
        if saved_names is not None and widget in graph.widget_order_for_node(class_type, widgets_values):
            raise ValueError(
                f"widget {widget!r} exists in the current catalog but not in this saved workflow's layout; "
                "the save predates that widget, so no positional slot was guessed or written"
            )
        other = _other_option_widget_error(graph, class_type, widget, order, widgets_values, node_id)
        if other is not None:
            raise other
        avail = graph.editable_widget_names(class_type, widgets_values, saved_names)
        socket = _link_input_note(graph, class_type, widget)
        raise ValueError(
            f"widget {widget!r} not found on {class_type}; "
            f"available widgets: {', '.join(avail) if avail else '(none — all inputs are links)'}{socket}"
        )
    return order.index(widget)


#: A node that outputs a constant of the type, for a value a socket needs.
_PRIMITIVE_SOURCE = {
    "BOOLEAN": "PrimitiveBoolean",
    "INT": "PrimitiveInt",
    "FLOAT": "PrimitiveFloat",
    "STRING": "PrimitiveString",
}


def _link_input_note(graph, class_type: str, widget: str) -> str:
    """Why a value write to a LINK input fails and what to do instead, or ``""``.

    ``Image Input Switch.boolean`` is declared ``forceInput``: the frontend
    shows a socket, never a widget, so the value has to come from a node."""
    m = graph.node(class_type)
    port = next((p for p in m.inputs if p.name == widget and p.is_link), None) if m is not None else None
    if port is None:
        return ""
    source = _PRIMITIVE_SOURCE.get(port.type)
    via = f" (add_node {source}, set its value, connect it)" if source and graph.node(source) is not None else ""
    return f". {widget!r} is an input socket ({port.type}), not a widget: connect a {port.type} output to it{via}"


class FatalFindingError(ValueError):
    """A catalog finding the server will reject — the edit is refused.

    Carries the finding verbatim so the command layer can emit ``code``,
    ``value``, ``field`` and ``did_you_mean`` as ENVELOPE FIELDS. Previously
    these shipped as a soft warning on an ``ok:true`` envelope and every
    consumer had to re-derive fatality by parsing the message text; the agent
    grew ~750 lines of Go doing exactly that.

    Subclasses ValueError so existing ``except ValueError`` handlers still
    catch it — they just lose the structure.
    """

    def __init__(self, finding: dict, *, class_type: str | None = None, input_name: str | None = None):
        self.finding = finding
        # The node type and input whose catalog refused the value, when known:
        # where a caller that can vouch for the value (a model the workspace
        # uploaded to Comfy Cloud) admits it before retrying the edit.
        self.class_type = class_type
        self.input_name = input_name
        super().__init__(finding.get("message", finding.get("code", "invalid value")))


def _validate_widget(
    graph,
    class_type: str,
    widget: str,
    value: Any,
    widgets_values: list[Any] | None = None,
    *,
    node: dict | None = None,
) -> list[dict]:
    """Shape-validate a widget value (hard error) and collect catalog warnings
    (soft — e.g. unknown COMBO option, out-of-range number)."""
    from comfy_cli.cql.engine import SEVERITY_ERROR

    port = _widget_schema_port(graph, class_type, widget)
    if port is None and widgets_values is not None:
        from comfy_cli.cql import engine as _engine

        # Dynamic-combo sub-widgets live only in the active flattened layout,
        # not in ``m.inputs``. Validate the concrete selected port before the
        # writer materializes it.
        m = graph.node(class_type)
        if m is None:
            return []
        saved_names = _engine.saved_widget_order(node, graph, class_type)
        entries = _engine._expand_widget_entries(m, widgets_values, saved_widget_names=saved_names)
        port = next((entry.port for entry in entries if entry.name == widget), None)
    if port is None:
        return []
    err = port.validate_shape(value)
    if err:
        raise ValueError(err)
    findings = port.validate_catalog(value)
    # A value the server will reject must not reach the document. `validate`
    # already refused these (`Graph._validate_catalog_value` puts them in
    # `errors`); the edit path was the last surface still writing them and
    # returning ok:true.
    fatal = next((f for f in findings if f.get("severity") == SEVERITY_ERROR), None)
    if fatal is not None:
        raise FatalFindingError(fatal, class_type=class_type, input_name=port.name)
    return findings


def _normalize_slot_name(name: Any) -> str:
    """Case/separator-insensitive key for a slot name.

    Lowercased with every run of non-alphanumerics collapsed to a single "_", so
    `IMAGE`/`image`, `model task_id`/`MODEL_TASK_ID` and `Florence2_Model`/
    `florence2_model` all agree. Used only as a FALLBACK after exact matching, and
    only when it identifies exactly one slot.
    """
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _resolve_output_slot(node: dict, graph, slot: Any) -> tuple[int, str]:
    outs = node.get("outputs") or []
    if isinstance(slot, int) or (isinstance(slot, str) and slot.lstrip("-").isdigit()):
        i = int(slot)
        if not (0 <= i < len(outs)):
            raise ValueError(f"output slot {i} out of range for node {node.get('id')}")
        return i, outs[i].get("type", "*")
    for i, o in enumerate(outs):
        if o.get("name") == slot:
            return i, o.get("type", "*")
    # Exact match failed. Accept an unambiguous case/separator variant: an output
    # named `image` addressed as `IMAGE`, or `model task_id` as `MODEL_TASK_ID`.
    # Callers reach for the TYPE string when they were never shown the name, and
    # for these the intent is unambiguous. Guarded to EXACTLY ONE match so a node
    # carrying both `mask` and `MASK` (the only such collision class in the 3573
    # -node catalog) keeps failing rather than being silently guessed.
    want = _normalize_slot_name(slot)
    if want:
        hits = [i for i, o in enumerate(outs) if _normalize_slot_name(o.get("name")) == want]
        if len(hits) == 1:
            i = hits[0]
            return i, outs[i].get("type", "*")
    # Still unmatched. When the node has exactly ONE output there is no
    # ambiguity to guess through — it's the only thing the caller could have
    # meant, even when the requested name is an outright rename rather than a
    # case/separator variant (e.g. LUMA_RAY32_KEYFRAME -> 'keyframes',
    # ELEVENLABS_VOICE -> 'voice', IMAGE -> 'images'). Multi-output nodes keep
    # today's behavior: an unmatched name stays ambiguous and errors below.
    if len(outs) == 1:
        return 0, outs[0].get("type", "*")
    names = [o.get("name") for o in outs]
    raise ValueError(f"output {slot!r} not found on node {node.get('id')}; outputs: {names}")


def _resolve_input_slot(node: dict, graph, slot: Any) -> int:
    ins = node.get("inputs") or []
    if isinstance(slot, int) or (isinstance(slot, str) and slot.lstrip("-").isdigit()):
        i = int(slot)
        if not (0 <= i < len(ins)):
            raise ValueError(f"input slot {i} out of range for node {node.get('id')}")
        return i
    for i, inp in enumerate(ins):
        if inp.get("name") == slot:
            return i
    names = [inp.get("name") for inp in ins]
    raise ValueError(f"input {slot!r} not found on node {node.get('id')}; inputs: {names}")


_INPUTCOUNT_KEY_RE = re.compile(r"^(.+)_(\d+)$")

INPUTCOUNT_WIDGET = "inputcount"


def inputcount_family_elements(graph, node_type: str) -> list[str]:
    """The element bases of ``node_type``'s kijai ``inputcount`` family, sorted
    — ``["image"]`` for ImageBatchMulti, ``[]`` for anything that isn't one.

    Both detection signals must be present (see
    :func:`_inputcount_family_match`, which is defined in terms of this): a
    required INT widget named exactly ``inputcount``, PLUS at least one
    ``{elem}_1`` sibling input. Exposed (not private) because the family is a
    *class-level* property of the schema, and exporters — ``nodes
    widget-catalog``, which ships this to the CRDT applier — need to ask about
    a class without first inventing a slot name to probe with.

    Returns ``[]`` when ``graph`` is unavailable (offline edit) or the class
    isn't in the catalog."""
    if graph is None:
        return []
    schema = graph.node(node_type)
    if schema is None:
        return []
    if not any(p.name == INPUTCOUNT_WIDGET and p.type == "INT" and not p.is_link for p in schema.inputs):
        return []
    return sorted({p.name[: -len("_1")] for p in schema.inputs if p.name.endswith("_1")})


def _inputcount_family_match(graph, node_type: str, slot: str) -> tuple[str, int] | None:
    """Detect a kijai ``inputcount``-family numbered key (e.g. ``image_3`` on
    ImageBatchMulti) and split it into ``(elem, n)``. This family is NOT
    autogrow-typed (no ``COMFY_AUTOGROW`` marker) — the schema declares fixed
    inputs plus an ``inputcount`` widget the node reads at runtime, and bare
    1-based keys ARE the correct wire address (unlike autogrow's dotted
    ``base.elemN``).

    Detection signal — pinned against ImageBatchMulti's production
    object_info entry (``services/ingest/data/object_info.json``): the
    schema declares a required INT widget named exactly ``inputcount`` PLUS
    a ``{elem}_1`` sibling input for the requested element (``image_1``,
    ``mask_1``, ``conditioning_1``, ``string_1``, … across the KJNodes
    ``*Multi`` family — ImageBatchMulti, MaskBatchMulti,
    ConditioningMultiCombine, ImageConcatMulti, JoinStringMulti, …). Both
    signals must be present so a coincidentally-named ``foo_3`` input on an
    unrelated node type is never misclassified.

    Returns ``None`` when ``graph`` is unavailable (offline edit), ``slot``
    isn't shaped ``{elem}_<N>``, or the node's schema doesn't carry both
    signals."""
    m = _INPUTCOUNT_KEY_RE.fullmatch(slot)
    if not m:
        return None
    elem, n_str = m.group(1), m.group(2)
    n = int(n_str)
    if n < 1:
        return None
    if elem not in inputcount_family_elements(graph, node_type):
        return None
    return elem, n


def _resolve_input_target(
    node: dict, graph, slot: Any, elem_type: str | None, workflow: dict | None = None
) -> tuple[int | None, dict | None]:
    """Resolve a connect target. Returns ``(index, None)`` for a concrete input,
    or ``(None, grow)`` where ``grow`` is the input slot to append (autogrow slot,
    or a widget converted to an input).

    - **Autogrow** (``COMFY_AUTOGROW_V3``, e.g. ``BatchImagesNode.images``) declares
      one base input but the server wants one slot key per connection
      (``images.image0``, …). Addressing the base or a dotted ``images.imageN`` key
      grows a concrete slot minted with the source type.
    - **Widget → input** (e.g. ``CreateVideo.fps``): a widget-backed input isn't a
      link slot, so it's converted — a linked input carrying a ``widget`` marker is
      appended. Its value stays in ``widgets_values`` (positional alignment holds);
      the API converter reads the link and skips the widget by name.
    """
    ins = node.get("inputs") or []
    if graph is not None:
        m = graph.node(node.get("type", ""))
        if m is not None:
            _validate_dynamic_group_layout(node, m)
    # Promoted subgraph input (``57.width``): the definition declares it, so it
    # is a link input on the instance even before the instance carries an
    # ``inputs[]`` entry for it — the frontend rebuilds those from the
    # definition on load. ALWAYS addressed as a promoted grow, even once the
    # entry exists: the register is the declared name, so a replica that
    # receives a later connect before the materializing one still lands it
    # (a concrete ``to_slot`` op would find no slot, be dropped, and never
    # replay). Apply reuses the entry by name; type-checked against the
    # declared input type.
    if workflow is not None and isinstance(slot, (str, int)) and not isinstance(slot, bool):
        promoted_grow = _resolve_promoted_target(workflow, node, slot, elem_type)
        if promoted_grow is not None:
            return None, promoted_grow
    # Concrete slot (index or exact name) that is NOT an autogrow base.
    try:
        idx = _resolve_input_slot(node, None, slot)
        if str(ins[idx].get("type", "")).startswith("COMFY_AUTOGROW"):
            base = ins[idx].get("name")
            # The CLI's own add-node writes this base entry; the schema-aware
            # resolver applies the declared element type and ``max`` exactly
            # as it does for a UI-built node (which carries no base entry).
            resolved = _resolve_schema_autogrow(node, graph, str(base), elem_type) if graph is not None else None
            if resolved is not None:
                return resolved
            template = _autogrow_template(graph, node, base)
            return None, _plan_autogrow(ins, base, elem_type, template)
        name = ins[idx].get("name")
        if graph is not None and isinstance(name, str) and "." in name:
            # An existing dynamic-combo link sub-input (by name or index) is
            # the same name-keyed register its first connect's grow claimed;
            # a concrete ``to_slot`` would claim a different one. A stale
            # entry whose option is no longer selected stays concrete.
            try:
                resolved = _resolve_dynamic_link_input(node, graph, name, elem_type)
            except _DynamicLinkTypeMismatch:
                raise
            except ValueError:
                resolved = None
            if resolved is not None:
                return resolved
        return idx, None
    except _DynamicLinkTypeMismatch:
        raise
    except ValueError:
        pass
    # Dotted autogrow key (images.image0) or a base that has no concrete slot yet.
    if isinstance(slot, str):
        base = slot.split(".", 1)[0]
        ag = next(
            (i for i in ins if i.get("name") == base and str(i.get("type", "")).startswith("COMFY_AUTOGROW")), None
        )
        if ag is not None:
            resolved = _resolve_schema_autogrow(node, graph, slot, elem_type) if graph is not None else None
            if resolved is not None:
                return resolved
            template = _autogrow_template(graph, node, base)
            grow = _plan_autogrow(ins, base, elem_type, template)  # canonical next sequential slot
            # Addressing the bare base auto-appends. A dotted key is accepted ONLY if
            # it names that exact next slot; an index gap (images.image4), a doubled
            # prefix (images.images.image0), or a stray element (images.foo) would mint
            # a key the server can't map — reject it with the fix instead of growing it.
            if "." in slot and slot != grow["name"]:
                grown = [i.get("name") for i in ins if str(i.get("name", "")).startswith(base + ".")]
                raise ValueError(
                    f"input {slot!r} is not a valid autogrow slot on node {node.get('id')}; "
                    f"autogrow input {base!r} appends one sequential slot per connection "
                    f"(existing: {grown}) — connect to the base {base!r} to auto-append, "
                    f"or use the next free key {grow['name']!r}"
                )
            return None, grow
    # Schema-declared autogrow group — the slot exists in object_info even
    # when the node's ``inputs`` carry no trace of it: a group nested under a
    # dynamic combo (``model.images``), or a top-level group on a UI-built node
    # (the frontend writes the grown ``images.imageN`` slots, never the base).
    # Widget-backed input: convert the widget to a linked input. Checked before
    # the schema group resolution so a real widget name always outranks the
    # bare-element guess (``image0``) a group's vocabulary might also match.
    node_type = node.get("type", "")
    if graph is not None and isinstance(slot, str) and slot in _linkable_widget_names(node, graph):
        declared = _socketed_widget_type(graph, node_type, slot)
        if declared is not None:
            if not _types_compatible(elem_type, declared):
                raise ValueError(
                    f"type mismatch: {elem_type} output cannot connect to {declared} input {slot!r} "
                    f"of node {node.get('id')}"
                )
            return None, {"name": slot, "type": declared, "widget": slot}
        return None, {"name": slot, "type": elem_type or "*", "widget": slot}
    if graph is not None and isinstance(slot, str):
        resolved = _resolve_schema_autogrow(node, graph, slot, elem_type)
        if resolved is not None:
            return resolved
        resolved = _resolve_dynamic_link_input(node, graph, slot, elem_type)
        if resolved is not None:
            return resolved
    # Bare autogrow ELEMENT name (`image1` for base `images`) — the guess agents
    # make on classic batch nodes, and the top workflow-edit failure in alpha
    # traffic. Map it onto the dotted key it implies and hold it to the same
    # next-sequential rule as an explicit dotted target: the canonical next slot
    # grows; anything else is rejected with the base and the exact next free key,
    # instead of the generic not-found that never mentions autogrow at all.
    if isinstance(slot, str):
        for ag in ins:
            base = ag.get("name")
            if not base or not str(ag.get("type", "")).startswith("COMFY_AUTOGROW"):
                continue
            template = _autogrow_template(graph, node, base)
            if not _autogrow_bare_slot_pattern(base, template).fullmatch(slot):
                continue
            grow = _plan_autogrow(ins, base, elem_type, template)
            if f"{base}.{slot}" == grow["name"]:
                return None, grow
            grown = [i.get("name") for i in ins if str(i.get("name", "")).startswith(base + ".")]
            raise ValueError(
                f"input {slot!r} addresses autogrow input {base!r} on node {node.get('id')} "
                f"but is not the next sequential slot (existing: {grown}) — connect to the "
                f"base {base!r} to auto-append, or use the next free key {grow['name']!r}"
            )
    # kijai `inputcount` family (ImageBatchMulti, MaskBatchMulti, …) — see
    # _inputcount_family_match. Bare 1-based keys are the correct address;
    # growing one must also bump the `inputcount` widget (carried on `grow`
    # and applied through the same LWW-stamped path set_widget uses, see
    # _apply_connect) or the node never reads the new slot.
    if isinstance(slot, str):
        fam = _inputcount_family_match(graph, node_type, slot)
        if fam is not None:
            elem, n = fam
            existing = [i for i in ins if re.fullmatch(rf"{re.escape(elem)}_\d+", str(i.get("name", "")))]
            next_n = len(existing) + 1
            if n == next_n:
                return None, {
                    "name": slot,
                    "type": elem_type or "*",
                    "inputcount": {"widget": "inputcount", "value": n},
                }
            grown = [i.get("name") for i in existing]
            next_key = f"{elem}_{next_n}"
            raise ValueError(
                f"input {slot!r} addresses inputcount input {elem!r} on node {node.get('id')} "
                f"but is not the next sequential slot (existing: {grown}) — inputcount nodes "
                f"grow sequentially; use the next free key {next_key!r}"
            )
    names = [i.get("name") for i in ins]
    raise ValueError(f"input {slot!r} not found on node {node.get('id')}; inputs: {names}")


class _DynamicLinkTypeMismatch(ValueError):
    """The selected option declares a sub-input whose type the source does not
    match. Unlike a stale (unselected) sub-input, this must not fall back to
    the saved concrete slot, whose type may have drifted."""


def _resolve_dynamic_link_input(
    node: dict, graph, slot: str, elem_type: str | None
) -> tuple[int | None, dict | None] | None:
    """A LINK sub-input of a dynamic combo's selected option (``speech.audio``
    once ``HeyGenTalkingPhotoNode.speech`` is ``audio``), or ``None``.

    The frontend shows such a socket only while its option is selected, and
    the API carries it as the flat dotted key. It is never in the node's saved
    ``inputs`` until something connects to it, so a connect grows it. An
    option that is not selected gets the selector value to set instead of
    "input not found".
    """
    from comfy_cli.cql import engine as _engine

    selector, dot, _sub = slot.partition(".")
    node_type = str(node.get("type", ""))
    m = graph.node(node_type)
    port = next((p for p in m.inputs if p.name == selector), None) if m is not None and dot else None
    if port is None or not port.dynamic_options or not _engine._is_dynamic_combo_type(port.type):
        return None
    values = _engine._widgets_as_positional(node.get("widgets_values"), graph, node_type)
    saved_names = _engine.saved_widget_order(node, graph, node_type)
    order = graph.widget_order_for_node(node_type, values, saved_names)
    current = values[order.index(selector)] if selector in order and order.index(selector) < len(values) else None

    def link_sub(key: Any):
        subs = _engine._dynamic_combo_sub_ports(port.dynamic_options, key, selector)
        return next((p for p in subs if p.name == slot and p.is_link), None)

    hit = link_sub(current)
    if hit is None:
        keys = [o.get("key") for o in port.dynamic_options if link_sub(o.get("key")) is not None]
        if not keys:
            return None
        raise ValueError(
            f"input {slot!r} on node {node.get('id')} exists only while {selector!r} is one of {keys} "
            f"(it is {current!r}) — set_widget {selector}={keys[0]!r} first, then connect"
        )
    if elem_type and not _types_compatible(elem_type, hit.type):
        raise _DynamicLinkTypeMismatch(
            f"type mismatch: {elem_type} output cannot connect to {hit.type} input {slot!r} of node {node.get('id')}"
        )
    # ONE register keyed by the sub-input's full name, not an autogrow family:
    # the socket either exists under exactly this name or not at all, so two
    # concurrent connects that both grow it must contend for it (LWW) rather
    # than collision-rename the loser into a phantom ``speech.speech0``. The
    # ``promoted`` marker is the wire shape both appliers already key that way
    # (comfy-cli ``_write_target``; comfy-multi-player ``writeTarget`` /
    # ``claimPromotedInput``), so the replicas converge with no doc-host change.
    # Emitted EVEN WHEN the socket already exists: a reconnect addressed by
    # concrete index would claim ``("input", node, idx)`` instead, a different
    # register from a concurrent first connect's grow, and the occupant would
    # depend on apply order. Both appliers reuse the existing entry by name.
    return None, {"name": slot, "type": hit.type, "promoted": True}


def _socketed_widget_type(graph, node_type: str, name: str) -> str | None:
    """The declared socket type of widget ``name`` when it is one of the
    :data:`SOCKETED_WIDGET_TYPES` (``CreateBoundingBoxes.editor_state``), else
    ``None``."""
    m = graph.node(node_type) if node_type else None
    for p in getattr(m, "inputs", None) or []:
        if p.name == name and p.type in SOCKETED_WIDGET_TYPES:
            return p.type
    return None


def _linkable_widget_names(node: dict, graph) -> list[str]:
    """Widget names a connect may convert into a linked input on ``node``.

    The value-independent :meth:`Graph.widget_order` lists only a dynamic
    combo's selector. The sub-widgets of the CURRENT selection (``model.prompt``
    on ByteDance2ReferenceNodeV2 / MinimaxHailuo03FirstLastFrameNode) are real
    widget-backed inputs in the frontend and can take a link. Before this,
    every connect to one failed "input 'model.prompt' not found … inputs: []".
    An option that is not selected contributes nothing, as in the frontend.
    """
    from comfy_cli.cql import engine as _engine

    node_type = node.get("type", "")
    names = list(graph.widget_order(node_type))
    positional = _engine._widgets_as_positional(node.get("widgets_values"), graph, node_type)
    names += [n for n in graph.editable_widget_names(node_type, positional) if n not in names]
    return names


def _resolve_promoted_target(workflow: dict, node: dict, slot: Any, elem_type: str | None) -> dict | None:
    """The input to materialize on subgraph instance ``node`` for a connect to
    its declared input ``slot`` (see ``cql.promoted``). ``None`` when ``node``
    is not an instance or ``slot`` is not one of its definition's inputs.

    An INDEX (``57.1``) that lands on an already-materialized entry for a
    declared input is the same input as its name (``57.width``): it maps onto
    the name so both addresses share one register (§14.2)."""
    from comfy_cli.cql import engine as _engine
    from comfy_cli.cql import promoted as _promoted

    defs = _engine._subgraph_defs_by_id(workflow)
    sg = defs.get(str(node.get("type", "")))
    if sg is None:
        return None
    if isinstance(slot, int) or (isinstance(slot, str) and slot.lstrip("-").isdigit()):
        ins = node.get("inputs") or []
        idx = int(slot)
        entry = ins[idx] if 0 <= idx < len(ins) and isinstance(ins[idx], dict) else None
        if entry is None or not entry.get("name"):
            return None
        slot = str(entry["name"])
    pi = _promoted.find_promoted(sg, defs, slot)
    if pi is None:
        return None
    if not pi.is_widget and pi.source_node is None and _promoted.legacy_proxy_interior(node, slot) is not None:
        # Declared but unbacked, and a legacy proxy routes the name to an
        # interior widget: still a value, not a link (the frontend repairs it
        # into a linked input on load). set-widget owns it.
        return None
    # A declared input with no usable type (missing or non-string in the
    # save) is reachable, not a mismatch: skip the check and stamp the slot
    # with the source type, as the frontend would infer it.
    if elem_type and pi.type and not _types_compatible(elem_type, pi.type):
        raise ValueError(
            f"type mismatch: {elem_type} output cannot connect to {pi.type} input {slot!r} "
            f"of subgraph node {node.get('id')}"
        )
    grow: dict[str, Any] = {"name": slot, "type": pi.type or elem_type or "*", "promoted": True}
    if pi.is_widget:
        grow["widget"] = slot
    return grow


def _resolve_schema_autogrow(
    node: dict, graph, slot: str, elem_type: str | None
) -> tuple[int | None, dict | None] | None:
    """Resolve ``slot`` against the autogrow groups the node's SCHEMA declares
    for its current selection (:func:`_autogrow_group_port`), mirroring what
    the frontend does when a noodle is dropped on the group:

    * the group base (``model.reference_images``) wires the lowest free slot
      the node already carries (the frontend pre-creates one), else appends
      the next schema-named slot;
    * a dotted key (``model.reference_images.image_3``) or a bare element
      name (``image_3``) must name that exact next slot — an index gap would
      mint a key the server can't map, so it is rejected with the next free
      key instead;
    * the source type must match the group's declared element type, and the
      group never grows past the schema's ``max`` (``names`` length).

    Returns ``None`` when ``slot`` addresses no schema group, so the caller
    keeps falling through its other resolutions.
    """
    from comfy_cli.cql import engine as _engine

    ins = node.get("inputs") or []
    node_type = node.get("type", "")
    values = _engine._widgets_as_positional(node.get("widgets_values"), graph, node_type)
    for port in graph.autogrow_groups(node_type, values):
        base = port.name
        template = port.autogrow_element_template
        if slot == base:
            target = None
        elif slot.startswith(base + "."):
            target = slot
        elif _autogrow_bare_slot_pattern(base, template).fullmatch(slot):
            target = f"{base}.{slot}"
        else:
            continue
        declared = port.autogrow_element_type
        if elem_type and declared and not _types_compatible(elem_type, declared):
            raise ValueError(
                f"type mismatch: {elem_type} output cannot connect to autogrow input {base!r} of node "
                f"{node.get('id')} — its slots take {declared}"
            )
        _lo, hi = port.autogrow_limits
        n = 0
        while True:
            name = f"{base}.{_autogrow_elem_name(base, n, template)}"
            idx = next((k for k, i in enumerate(ins) if i.get("name") == name), None)
            if idx is None:
                break
            if target == name or (target is None and ins[idx].get("link") is None):
                return idx, None
            n += 1
        grown = [i.get("name") for i in ins if str(i.get("name", "")).startswith(base + ".")]
        # A full group is reported as full FIRST: a gapped key on a full group
        # must not be handed a "next free key" the next call would refuse.
        if hi is not None and n >= hi:
            raise ValueError(
                f"autogrow input {base!r} on node {node.get('id')} is full: the schema allows at most "
                f"{hi} slots (existing: {grown})"
            )
        if target is not None and target != name:
            raise ValueError(
                f"input {slot!r} is not a valid autogrow slot on node {node.get('id')}; "
                f"autogrow input {base!r} appends one sequential slot per connection "
                f"(existing: {grown}) — connect to the base {base!r} to auto-append, "
                f"or use the next free key {name!r}"
            )
        return None, {"name": name, "type": declared or elem_type or "*"}
    return None


def _autogrow_bare_slot_pattern(base: str, template: dict | None) -> re.Pattern:
    """A regex recognizing a bare element name (no ``base.`` prefix, e.g.
    ``image1`` for base ``images``) as plausibly addressing this autogrow
    input, so a guessed bare name resolves to the actionable fix rather than a
    generic not-found. Matches the schema's element vocabulary when known —
    any literal ``names`` entry, or its ``{names[-1]}N`` overflow form, or
    ``{prefix}N`` — else the historical ``{stem}N`` pluralization guess when
    ``template`` is None."""
    if template:
        names = template.get("names")
        if names:
            alts = "|".join(re.escape(n) for n in names)
            return re.compile(rf"(?:{alts})|{re.escape(names[-1])}\d+")
        prefix = template.get("prefix")
        if prefix:
            return re.compile(re.escape(prefix) + r"\d+")
    stem = base[:-1] if base.endswith("s") else base
    return re.compile(re.escape(stem) + r"\d+")


def _plan_autogrow(ins: list, base: str, elem_type: str | None, template: dict | None = None) -> dict:
    """The canonical next autogrow slot for ``base``. Element name comes from
    the node schema when known — ``template["names"][N]`` verbatim, else
    ``f"{prefix}{N}"`` (0-based) — falling back to the historical
    ``{base}.{base[:-1]}{N}`` heuristic only when ``template`` is unavailable
    (schema unavailable: offline edit, catalog miss). Callers validate any
    explicitly requested key against this name before growing."""
    taken = {str(i.get("name", "")) for i in ins}
    elem = _autogrow_elem_name(base, _first_free_autogrow_index(taken, base, template), template)
    return {"name": f"{base}.{elem}", "type": elem_type or "*"}
