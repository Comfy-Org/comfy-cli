"""Enforce docs/op-vocabulary-v1.md against the code it freezes.

The doc is the normative contract for the structured-edit op vocabulary; these
tests pin it two ways so neither the doc nor the code can drift silently:

  * the doc's frozen-kinds table == ``workflow_ops.FROZEN_OPS`` == the kinds
    ``apply_op`` actually replays (minus the explicitly deferred ones);
  * the doc's ``Batchable`` column == the kinds ``apply_specs`` actually
    dispatches;
  * the ``$``-alias sugar and the batch-``clear`` rejection behave exactly as
    the doc rules.
"""

from __future__ import annotations

import copy
import re
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from comfy_cli import error_codes, workflow_ops
from comfy_cli.cql.engine import Graph

DOC = Path(__file__).resolve().parents[2] / "docs" / "op-vocabulary-v1.md"


# ---------------------------------------------------------------------------
# doc parsing — the frozen-kinds table is the machine-readable surface
# ---------------------------------------------------------------------------


def _parse_frozen_table() -> dict[str, bool]:
    """Parse the doc's frozen-kinds markdown table into {kind: batchable}.

    The table is identified by a header row containing both ``Kind`` and
    ``Batchable``; the ``Batchable`` cell must be exactly ``yes`` or ``no``.
    """
    assert DOC.is_file(), f"contract doc missing: {DOC}"
    lines = DOC.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not (stripped.startswith("|") and "Kind" in stripped and "Batchable" in stripped):
            continue
        header = [c.strip() for c in stripped.strip("|").split("|")]
        kind_col = header.index("Kind")
        batch_col = header.index("Batchable")
        table: dict[str, bool] = {}
        for row in lines[i + 2 :]:  # skip the |---| separator
            row = row.strip()
            if not row.startswith("|"):
                break
            cells = [c.strip() for c in row.strip("|").split("|")]
            kind = cells[kind_col].strip("`")
            batchable = cells[batch_col]
            assert batchable in ("yes", "no"), f"Batchable cell for {kind!r} must be exactly yes/no, got {batchable!r}"
            table[kind] = batchable == "yes"
        assert table, "frozen-kinds table has a header but no rows"
        return table
    raise AssertionError("no markdown table with `Kind` and `Batchable` columns found in the doc")


# ---------------------------------------------------------------------------
# probes — what the code actually accepts, discovered behaviorally
# ---------------------------------------------------------------------------


def _apply_op_accepts(kind: str) -> bool:
    """True iff ``apply_op`` dispatches ``kind`` (vs rejecting it as unknown).

    A malformed-but-dispatched probe op fails with KeyError etc. — that still
    counts as accepted; only the explicit ``unknown op`` rejection counts as no.
    """
    wf: dict[str, Any] = {"nodes": [], "links": []}
    op = {"op": kind, "op_id": uuid.uuid4().hex, "actor": "probe", "base_version": 0, "stamp": [0, "probe"]}
    try:
        workflow_ops.apply_op(wf, op, None)
    except ValueError as e:
        if "unknown op" in str(e):
            return False
    except Exception:
        pass  # dispatched into a handler, probe op just lacks that kind's fields
    return True


def _apply_specs_accepts(kind: str) -> bool:
    """True iff ``apply_specs`` dispatches ``kind`` inside a batch."""
    try:
        workflow_ops.apply_specs({"nodes": [], "links": []}, _graph(), [{"op": kind}])
    except workflow_ops.NotBatchableError:
        return False
    except (ValueError, KeyError) as e:
        return "unknown op" not in str(e)
    return True


# ---------------------------------------------------------------------------
# a two-node catalog: one MODEL producer, one MODEL consumer
# ---------------------------------------------------------------------------


def _object_info() -> dict[str, Any]:
    return {
        "TinyLoader": {
            "input": {"required": {"ckpt_name": [["a.safetensors", "b.safetensors"]]}},
            "input_order": {"required": ["ckpt_name"]},
            "output": ["MODEL"],
            "output_name": ["MODEL"],
            "category": "loaders",
            "display_name": "Tiny Loader",
            "python_module": "nodes",
        },
        "TinySink": {
            "input": {"required": {"model": "MODEL"}},
            "input_order": {"required": ["model"]},
            "output": [],
            "output_name": [],
            "category": "test",
            "display_name": "Tiny Sink",
            "python_module": "nodes",
        },
        "TinyNoise": {
            "input": {"required": {"noise_seed": ["INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}]}},
            "input_order": {"required": ["noise_seed"]},
            "output": ["NOISE"],
            "output_name": ["NOISE"],
            "category": "sampling",
            "display_name": "Tiny Noise",
            "python_module": "nodes",
        },
    }


def _graph() -> Graph:
    return Graph.from_object_info(_object_info())


def _connect_specs(from_ref: str, to_ref: str) -> list[dict]:
    return [
        {"op": "add_node", "class_type": "TinyLoader", "as": "up"},
        {"op": "add_node", "class_type": "TinySink", "as": "sink"},
        {"op": "connect", "from": from_ref, "to": to_ref},
    ]


# ---------------------------------------------------------------------------
# 1. the doc's frozen kinds == FROZEN_OPS == apply_op's dispatch table
# ---------------------------------------------------------------------------


def test_doc_lists_exactly_the_apply_op_kinds():
    table = _parse_frozen_table()
    assert set(table) == set(workflow_ops.FROZEN_OPS), (
        f"doc table {sorted(table)} != FROZEN_OPS {sorted(workflow_ops.FROZEN_OPS)}"
    )
    # The probe must be able to tell acceptance from rejection at all.
    assert not _apply_op_accepts("definitely_not_an_op")
    accepted = {k for k in workflow_ops.FROZEN_OPS if _apply_op_accepts(k)}
    expected = set(workflow_ops.FROZEN_OPS) - set(workflow_ops.DEFERRED_OPS)
    assert accepted == expected, (
        f"apply_op accepts {sorted(accepted)} but the frozen vocabulary (minus deferred "
        f"{sorted(workflow_ops.DEFERRED_OPS)}) is {sorted(expected)}"
    )
    # Deferred kinds are frozen in the doc but must NOT be replayable yet.
    for kind in workflow_ops.DEFERRED_OPS:
        assert kind in workflow_ops.FROZEN_OPS
        assert not _apply_op_accepts(kind), f"deferred op {kind!r} is implemented; un-defer it in the contract"


# ---------------------------------------------------------------------------
# 2. the doc's Batchable column == apply_specs' dispatch table
# ---------------------------------------------------------------------------


def test_batchability_matches_apply_specs():
    table = _parse_frozen_table()
    doc_batchable = {k for k, batchable in table.items() if batchable}
    assert doc_batchable == set(workflow_ops.BATCHABLE_OPS)
    probed = {k for k in workflow_ops.FROZEN_OPS if _apply_specs_accepts(k)}
    assert probed == doc_batchable, (
        f"apply_specs dispatches {sorted(probed)} but the doc marks {sorted(doc_batchable)} batchable"
    )


# ---------------------------------------------------------------------------
# 3./4./5. alias rules: bare and $-prefixed resolve identically; ${ rejects
# ---------------------------------------------------------------------------


def test_dollar_prefixed_alias_resolves():
    specs = _connect_specs("$up.MODEL", "$sink.model")
    specs.append({"op": "set_widget", "node": "$up", "widget": "ckpt_name", "value": "b.safetensors"})
    wf, ops, aliases = workflow_ops.apply_specs({"nodes": [], "links": []}, _graph(), specs)
    links = wf["links"]
    assert len(links) == 1
    assert links[0][1] == aliases["up"] and links[0][3] == aliases["sink"]
    set_op = next(op for op in ops if op["op"] == "set_widget")
    assert set_op["node_id"] == aliases["up"]
    assert set_op["value"] == "b.safetensors"


def test_bare_alias_still_resolves():
    wf, _ops, aliases = workflow_ops.apply_specs(
        {"nodes": [], "links": []}, _graph(), _connect_specs("up.MODEL", "sink.model")
    )
    links = wf["links"]
    assert len(links) == 1
    assert links[0][1] == aliases["up"] and links[0][3] == aliases["sink"]


def test_dollar_brace_rejected():
    with pytest.raises(ValueError, match="recipe param"):
        workflow_ops.apply_specs({"nodes": [], "links": []}, _graph(), _connect_specs("${up}.MODEL", "$sink.model"))


# ---------------------------------------------------------------------------
# 6. op_id format (doc section 8.2): LWW-load-bearing, so its shape is contract
# ---------------------------------------------------------------------------


def test_op_id_format_is_frozen():
    """op_id is the final LWW tiebreaker (doc sections 8.1/8.2): exactly 32
    lowercase hex chars, no dashes, on every minted op kind — its lexicographic
    comparison decides conflict outcomes, not just deduplication."""
    op_id_re = re.compile(r"^[0-9a-f]{32}$")
    g = _graph()
    wf: dict[str, Any] = {"nodes": [], "links": []}
    wf, add_op = workflow_ops.add_node(wf, g, "TinyLoader")
    wf, add2_op = workflow_ops.add_node(wf, g, "TinySink")
    wf, conn_op = workflow_ops.connect(wf, g, add_op["node_id"], "MODEL", add2_op["node_id"], "model")
    wf, set_op = workflow_ops.set_widget(wf, g, add_op["node_id"], "ckpt_name", "a.safetensors")
    wf, del_op = workflow_ops.delete_node(wf, g, add2_op["node_id"])
    wf, clear_op = workflow_ops.clear(wf)
    for op in (add_op, add2_op, conn_op, set_op, del_op, clear_op):
        assert op_id_re.match(op["op_id"]), f"{op['op']} minted op_id {op['op_id']!r}, not 32 lowercase hex chars"
        assert op["stamp"] == [op["base_version"], op["actor"]]


# ---------------------------------------------------------------------------
# 7. clear in a batch: registered code, hint names the standalone command
# ---------------------------------------------------------------------------


def test_clear_rejected_in_batch_with_registered_hint():
    with pytest.raises(workflow_ops.NotBatchableError) as ei:
        workflow_ops.apply_specs(
            {"nodes": [], "links": []},
            _graph(),
            [{"op": "add_node", "class_type": "TinyLoader"}, {"op": "clear"}],
        )
    err = ei.value
    assert error_codes.is_registered(err.code), f"{err.code!r} is not in error_codes.REGISTRY"
    registered = error_codes.get(err.code)
    assert registered is not None and "comfy workflow clear" in (registered.hint or "")
    assert "comfy workflow clear" in err.hint
    # Atomicity is part of the message contract: the caller must learn nothing landed.
    assert "no changes were applied" in str(err).lower()


def test_load_image_output_is_not_treated_as_a_ui_only_node():
    assert "LoadImageOutput" not in workflow_ops.UI_ONLY_NODE_TYPES


# ---------------------------------------------------------------------------
# 8. amendment v1.18: a digit string on an INT widget is minted as the number
# ---------------------------------------------------------------------------


def test_int_digit_string_is_minted_as_the_number_with_a_recorded_rewrite():
    """Doc section 24: the minted ``value`` is the int, the rewrite is a
    ``normalized_value`` warning with the same keys as the §1.3 rewrites, and
    replaying an op that still carries the string writes the same int."""
    g = _graph()
    wf: dict[str, Any] = {"nodes": [], "links": []}
    wf, add_op = workflow_ops.add_node(wf, g, "TinyNoise")
    node_id = add_op["node_id"]
    base = copy.deepcopy(wf)

    wf, op = workflow_ops.set_widget(wf, g, node_id, "noise_seed", "424242")
    assert op["value"] == 424242 and type(op["value"]) is int
    assert op["warnings"] == [
        {
            "code": "normalized_value",
            "field": "noise_seed",
            "message": "noise_seed is an INT widget; wrote '424242' as the number 424242",
            "from": "424242",
            "to": 424242,
        }
    ]

    replayed = workflow_ops.apply_op(copy.deepcopy(base), dict(op, value="424242"), g)
    for doc in (wf, replayed):
        node = next(n for n in doc["nodes"] if n["id"] == node_id)
        # A seed-named INT gets its implicit control companion (section 12.4).
        assert node["widgets_values"][0] == 424242 and type(node["widgets_values"][0]) is int


@pytest.mark.parametrize("value", ["high", "1.5", "+5"])
def test_int_non_digit_string_is_still_rejected_at_mint_and_replay(value):
    g = _graph()
    wf, add_op = workflow_ops.add_node({"nodes": [], "links": []}, g, "TinyNoise")
    with pytest.raises(ValueError, match=r"noise_seed: expected INT, got str"):
        workflow_ops.set_widget(copy.deepcopy(wf), g, add_op["node_id"], "noise_seed", value)
    _, good = workflow_ops.set_widget(copy.deepcopy(wf), g, add_op["node_id"], "noise_seed", 1)
    with pytest.raises(ValueError, match=r"noise_seed: expected INT, got str"):
        workflow_ops.apply_op(copy.deepcopy(wf), dict(good, value=value), g)


# --- Amendment numbering (section 9) ----------------------------------------
#
# Section 9 asks every post-freeze change for a numbered amendment appended to
# this one shared file, and the next number is picked by hand. Two branches
# in flight therefore both claim the same `## N. Amendment v1.M`, and git
# merges them without a conflict whenever the sections land at different
# offsets. Main has carried that collision once already and three open PRs
# carried it at the same time. These tests make the duplicate fail CI instead
# of shipping a document with two section 24s.

_TOP_SECTION = re.compile(r"^##\s+(\d+)\.\s+(.*)$")
# Any level-2 ATX heading (up to 3 leading spaces), numbered or not.
_LEVEL2 = re.compile(r"^ {0,3}##(?:\s|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_AMENDMENT = re.compile(r"^Amendment v1\.(\d+) — (\d{4}-\d{2}-\d{2}) \(.+\)$")
# Section 10 is amendment v1.1; the offset is fixed by the frozen sections 1-9.
_AMENDMENT_OFFSET = 9


def _level2_headings() -> list[tuple[int, str]]:
    """Every level-2 heading outside fenced code blocks, as (lineno, line)."""
    out = []
    fence = None
    for lineno, line in enumerate(DOC.read_text(encoding="utf-8").splitlines(), 1):
        m = _FENCE.match(line)
        if m:
            if fence is None:
                if m[1][0] != "`" or "`" not in m[2]:
                    fence = m[1]
            elif m[1][0] == fence[0] and len(m[1]) >= len(fence) and not m[2].strip():
                fence = None
            continue
        if fence is None and _LEVEL2.match(line):
            out.append((lineno, line))
    return out


def _top_sections() -> list[tuple[int, int, str]]:
    out = []
    for lineno, line in _level2_headings():
        m = _TOP_SECTION.match(line.lstrip(" "))
        if m:
            out.append((lineno, int(m.group(1)), m.group(2)))
    return out


def _renumber_hint(slot: int) -> str:
    return (
        f"Renumber the newer amendment to the free slot: "
        f"`## {slot}. Amendment v1.{slot - _AMENDMENT_OFFSET} — <date> (...)`. "
        f"The amendment that reached main first keeps its number."
    )


def test_every_level2_heading_is_a_numbered_section():
    # An unnumbered `## Amendment v1.19 — ...` or a typo like `## 28 Amendment`
    # would be invisible to the numbering checks below, so two branches adding
    # one each would collide silently.
    bad = [(ln, line) for ln, line in _level2_headings() if not _TOP_SECTION.match(line.lstrip(" "))]
    assert not bad, (
        "every level-2 heading must read `## <n>. <title>` (amendments: "
        "`## <n>. Amendment v1.<n-9> — YYYY-MM-DD (<what>)`); got "
        + "; ".join(f"line {ln}: {line!r}" for ln, line in bad)
    )


def test_top_level_sections_are_numbered_once_and_in_order():
    sections = _top_sections()
    numbers = [n for _, n, _ in sections]
    expected = list(range(1, len(numbers) + 1))
    dupes = sorted({n for n in numbers if numbers.count(n) > 1})
    assert not dupes, (
        "section number claimed more than once: "
        + ", ".join(f"§{n} at lines {[ln for ln, m, _ in sections if m == n]}" for n in dupes)
        + ". "
        + _renumber_hint(next(slot for slot in expected if slot not in numbers))
    )
    mismatch = next((i for i, (got, want) in enumerate(zip(numbers, expected)) if got != want), None)
    if mismatch is not None:
        slot = expected[mismatch]
        hint = "Move the existing section into file order." if slot in numbers else _renumber_hint(slot)
        raise AssertionError(
            f"sections must run 1..{len(numbers)} in file order with no gap; got {numbers}. "
            f"Line {sections[mismatch][0]} is §{numbers[mismatch]} where §{slot} belongs. {hint}"
        )


def test_every_amendment_section_carries_its_matching_version():
    for lineno, number, title in _top_sections():
        if number <= _AMENDMENT_OFFSET:
            assert not title.startswith("Amendment v"), (
                f"line {lineno}: §{number} is a frozen section, not an amendment"
            )
            continue
        m = _AMENDMENT.match(title)
        assert m, f"line {lineno}: §{number} must read `Amendment v1.<n> — YYYY-MM-DD (<what>)`; got {title!r}"
        version = int(m.group(1))
        try:
            date.fromisoformat(m.group(2))
        except ValueError:
            pytest.fail(f"line {lineno}: §{number} carries an impossible date {m.group(2)!r}")
        assert version == number - _AMENDMENT_OFFSET, (
            f"line {lineno}: §{number} is Amendment v1.{number - _AMENDMENT_OFFSET}, "
            f"not v1.{version}. Section and version move together when an amendment is renumbered."
        )


def test_numbering_check_catches_a_duplicated_amendment(tmp_path, monkeypatch):
    # The check above must be able to fail: replay the real collision shape.
    text = DOC.read_text(encoding="utf-8")
    last = _top_sections()[-1]
    dup = f"\n## {last[1]}. Amendment v1.{last[1] - _AMENDMENT_OFFSET} — 2026-12-05 (a second branch)\n\nbody\n"
    fake = tmp_path / "op-vocabulary-v1.md"
    fake.write_text(text + dup, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "DOC", fake)
    with pytest.raises(AssertionError, match=rf"§{last[1]} at lines .*Renumber the newer amendment"):
        test_top_level_sections_are_numbered_once_and_in_order()


def _check_fails_on(tmp_path, monkeypatch, extra: str, check, match: str):
    fake = tmp_path / "op-vocabulary-v1.md"
    fake.write_text(DOC.read_text(encoding="utf-8") + extra, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "DOC", fake)
    with pytest.raises(AssertionError, match=match):
        check()


def test_numbering_check_catches_a_gap_and_names_the_free_slot(tmp_path, monkeypatch):
    n = _top_sections()[-1][1]
    extra = f"\n## {n + 2}. Amendment v1.{n + 2 - _AMENDMENT_OFFSET} — 2026-12-05 (skips one)\n\nbody\n"
    _check_fails_on(
        tmp_path,
        monkeypatch,
        extra,
        test_top_level_sections_are_numbered_once_and_in_order,
        rf"§{n + 2} where §{n + 1} belongs.*`## {n + 1}\. Amendment",
    )


def test_duplicate_after_a_gap_names_the_first_free_slot(tmp_path, monkeypatch):
    slot = _top_sections()[-1][1] + 1
    duplicate = f"\n## {slot + 1}. Amendment v1.{slot + 1 - _AMENDMENT_OFFSET} — 2026-12-05 (duplicate)\n"
    _check_fails_on(
        tmp_path,
        monkeypatch,
        duplicate * 2,
        test_top_level_sections_are_numbered_once_and_in_order,
        rf"§{slot + 1} at lines .*free slot: `## {slot}\. Amendment",
    )


def test_out_of_order_sections_ask_to_move_the_existing_section(tmp_path, monkeypatch):
    slot = _top_sections()[-1][1] + 1
    extra = f"\n## {slot + 1}. Later section\n\n## {slot}. Earlier section\n"
    _check_fails_on(
        tmp_path,
        monkeypatch,
        extra,
        test_top_level_sections_are_numbered_once_and_in_order,
        rf"where §{slot} belongs\. Move the existing section into file order",
    )


@pytest.mark.parametrize(
    "heading",
    ["## Amendment v1.99 — 2026-12-05 (unnumbered)", "## 99 Amendment v1.90 — 2026-12-05 (no dot)", "  ## 99. x"],
)
def test_heading_check_catches_an_uncounted_level2_heading(tmp_path, monkeypatch, heading):
    if heading.startswith("  "):
        # Indented but numbered: counted, so the numbering check must see it.
        _check_fails_on(
            tmp_path, monkeypatch, f"\n{heading}\n", test_top_level_sections_are_numbered_once_and_in_order, "§99"
        )
    else:
        _check_fails_on(
            tmp_path, monkeypatch, f"\n{heading}\n", test_every_level2_heading_is_a_numbered_section, "line "
        )


@pytest.mark.parametrize(
    ("opening", "interior", "closing"),
    [
        ("```", "", "```"),
        ("````markdown", "```", "`````"),
        ("~~~~markdown", "~~~~ still inside", "~~~~"),
    ],
)
def test_headings_inside_code_fences_are_ignored(tmp_path, monkeypatch, opening, interior, closing):
    n = _top_sections()[-1][1]
    fake = tmp_path / "op-vocabulary-v1.md"
    fake.write_text(
        DOC.read_text(encoding="utf-8")
        + f"\n{opening}\n{interior}\n## {n}. Amendment v1.{n - _AMENDMENT_OFFSET} — 2026-12-05 (quoted)\n{closing}\n"
        + "## visible after the fence\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "DOC", fake)
    assert [line for _, line in _level2_headings() if line == "## visible after the fence"]
    test_top_level_sections_are_numbered_once_and_in_order()


def test_invalid_backtick_fence_cannot_hide_a_duplicate_amendment(tmp_path, monkeypatch):
    n = _top_sections()[-1][1]
    extra = f"\n```invalid`info\n\n## {n}. Amendment v1.{n - _AMENDMENT_OFFSET} — 2026-12-05 (duplicate)\n"
    _check_fails_on(
        tmp_path, monkeypatch, extra, test_top_level_sections_are_numbered_once_and_in_order, rf"§{n} at lines"
    )
