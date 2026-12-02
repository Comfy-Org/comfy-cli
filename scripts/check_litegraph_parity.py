#!/usr/bin/env python3
"""Check that layout.py's geometry constants still match LiteGraph's.

comfy_cli/layout.py places nodes from a *model* of how ComfyUI_frontend's LiteGraph
renders them. The model lives here, the renderer lives in another repository on
another release cadence in another language, and nothing currently fails when the
renderer moves. That is the n8n#38093 failure mode: their SDK sized a node 96x96
while the editor drew a 320x128 card, and nothing noticed.

This fetches the upstream sources and compares the values by NAME. It deliberately
does not compare line numbers -- the citations in layout.py's comments have already
drifted (they say LiteGraphGlobal.ts:61/64/65/71; the declarations are at 48/51/52/58),
which is the smaller version of exactly the problem this guard exists to catch.

Four more constants require tracing an expression or a widget option. The widget row
gap is now `LiteGraph.NODE_WIDGET_GAP` in `computeSize`; older refs use a literal
in that expression. These checks cover much of the height model, where a small error
per row can make the placer overlap widget-heavy nodes.

What it does NOT catch: a change to the *algorithm* computeSize uses, or to how the
canvas measures text. Only a rendered-geometry comparison catches
that, which needs a browser and therefore lives in the frontend's Playwright harness.

Two constants are genuinely browser-fitted and cannot be read from source at all; they
are listed in BROWSER_FITTED and reported on every run -- every exit code, not just 0 --
with the date they were fitted, so "this guard passed" never reads as "the whole model is
verified". `coverage()` classifies every numeric constant in layout.py into exactly one of
the four buckets and `tests/comfy_cli/test_litegraph_parity.py` fails on an unclassified
one, so a new fitted constant cannot join the unguarded set silently -- which is how these
four did.

Usage:
    python scripts/check_litegraph_parity.py            # fetch from upstream main
    python scripts/check_litegraph_parity.py --ref v1.2 # pin a ref
    python scripts/check_litegraph_parity.py --source-dir /path/to/ComfyUI_frontend

Exit 0 when every constant matches, 1 on a mismatch, 2 when a source could not be read
(network, moved file). A fetch failure is deliberately distinct from a mismatch so CI can
treat "could not check" differently from "constants have drifted" -- and an unread file
disables only the checks that depend on it, so a volatile derived source going missing
cannot hide drift in a stable one.
"""

from __future__ import annotations

import ast
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from comfy_cli import layout

RAW = "https://raw.githubusercontent.com/Comfy-Org/ComfyUI_frontend/{ref}/{path}"

GLOBALS_PATH = "src/lib/litegraph/src/LiteGraphGlobal.ts"
WIDGET_PATH = "src/lib/litegraph/src/widgets/BaseWidget.ts"
NODE_PATH = "src/lib/litegraph/src/LGraphNode.ts"
IMAGE_PREVIEW_PATH = "src/scripts/ui/imagePreview.ts"
STRING_WIDGET_PATH = "src/renderer/extensions/vueNodes/widgets/composables/useStringWidget.ts"

LAYOUT_SOURCE = Path(layout.__file__)

# A COMPLETE numeric literal, and nothing that could extend or combine with it.
#
# The naive `(-?[\d.]+)` reads the leading digits of whatever follows and reports the old
# number: `widgets_height += 8 * scale`, `widget_height + 4 + extraGap`, `+ 4e1`, `4_0`
# (TypeScript numeric separators are legal) and `elH = 190 * dpr` all parsed as unchanged
# parity after the value had in fact been reshaped. `4.5.6` was worse -- it reached
# `float()` and raised, which exits 1 and reads as drift.
#
# So the literal must be followed by something that cannot continue an expression: a
# statement or list terminator, or end of input. `[^\S\n]*` is horizontal whitespace
# only, so a trailing comment (already blanked by `active_typescript`) still terminates at
# its newline, while ` * scale` does not. A reshape therefore returns None and the caller
# reports "could not check", which is the whole contract this guard rests on.
_EXPRESSION_END = r"(?=[^\S\n]*(?:[;,)\]}\n]|$))"
_NUMERIC_LITERAL = r"(-?\d+(?:\.\d+)?)"
_NUMBER = _NUMERIC_LITERAL + _EXPRESSION_END

# `\b` is not enough to keep an identifier off a longer one here: in `total_widgets_height`
# the position before `widgets` sits between two word characters, so `\b` does not match --
# but in `node.widgets_height` it does, and that is a different variable. Exclude the dot
# as well. Omit it for a property name that is always reached through one.
_NOT_IDENT = r"(?<![\w$.])"
_NOT_IDENT_KEEP_DOT = r"(?<![\w$])"

console = Console(highlight=False)
error_console = Console(stderr=True, highlight=False)

# (upstream file, upstream symbol, layout.py constant, current local value)
CHECKS = [
    (GLOBALS_PATH, "NODE_TITLE_HEIGHT", "TITLE_H", layout.TITLE_H),
    (GLOBALS_PATH, "NODE_SLOT_HEIGHT", "SLOT_H", layout.SLOT_H),
    (GLOBALS_PATH, "NODE_WIDGET_HEIGHT", "WIDGET_H", layout.WIDGET_H),
    (GLOBALS_PATH, "NODE_WIDTH", "LG_NODE_WIDTH", layout.LG_NODE_WIDTH),
    (GLOBALS_PATH, "NODE_TEXT_SIZE", "NODE_TEXT_SIZE", layout.NODE_TEXT_SIZE),
    (WIDGET_PATH, "margin", "_WIDGET_MARGIN", layout._WIDGET_MARGIN),
    (WIDGET_PATH, "arrowMargin", "_WIDGET_ARROW_MARGIN", layout._WIDGET_ARROW_MARGIN),
    (WIDGET_PATH, "arrowWidth", "_WIDGET_ARROW_WIDTH", layout._WIDGET_ARROW_WIDTH),
    (
        WIDGET_PATH,
        "minValueWidth",
        "_WIDGET_MIN_VALUE_WIDTH",
        layout._WIDGET_MIN_VALUE_WIDTH,
    ),
]


_WIDGET_GAP_REFERENCE = "LiteGraph.NODE_WIDGET_GAP"
# ASI permits a bare line break only when the next token cannot extend the term.
_STATEMENT_NEWLINE = r"\n(?!\s*(?:[*/%&|^<>=?.:,(!\[`+-]|\b(?:as|satisfies|in|instanceof)\b))"
_ROW_GAP_END = rf"(?=[^\S\n]*(?:[;}}]|$|{_STATEMENT_NEWLINE}))"
_ASSIGNMENT_END = rf"(?=[^\S\n]*(?:[;,)\]}}]|$|{_STATEMENT_NEWLINE}))"


def find_widget_row_gap(text: str) -> float | str | None:
    """Read the single supported row-gap term inside the computeSize method."""
    active = active_typescript(text, mark_literals=True)
    headers = list(re.finditer(r"^\s*computeSize\s*\([^()]*\)\s*(?::\s*\w+\s*)?{", active, re.M))
    if len(headers) != 1:
        return None

    start = headers[0].end()
    depth = 1
    for brace in re.finditer(r"[{}]", active[start:]):
        depth += 1 if brace[0] == "{" else -1
        if depth == 0:
            body = active[start : start + brace.start()]
            break
    else:
        return None

    prefix = _NOT_IDENT + r"widgets_height\s*\+=\s*widget_height\s*\+\s*"
    if len(re.findall(prefix, body)) != 1:
        return None
    term = re.search(prefix + rf"({re.escape(_WIDGET_GAP_REFERENCE)}|-?\d+(?:\.\d+)?)" + _ROW_GAP_END, body)
    if term is None:
        return None
    return _WIDGET_GAP_REFERENCE if term[1] == _WIDGET_GAP_REFERENCE else float(term[1])


def find_widget_block_pad(text: str) -> float | None:
    """The once-per-block pad added after computeSize's widget loop: `widgets_height += 8`.

    Requiring a number straight after `+=` is what separates this from the row gap,
    whose right-hand side starts with an identifier. `_NUMBER` is what stops the
    separation working only one way round: `widgets_height += 4 + widget_height` would
    otherwise be read here as a block pad of 4 and reported as drift.
    """
    m = re.search(
        _NOT_IDENT + r"widgets_height\s*\+=\s*" + _NUMBER,
        active_typescript(text),
    )
    return float(m.group(1)) if m else None


def find_image_host_min_height(text: str) -> float | None:
    """`createImageHost`'s first-render floor: `if (elH < 190) { elH = 190 }`.

    Scoped to the whole guarded block rather than to a bare `elH = <number>`. The file is
    full of height assignments and `re.search` takes the first match anywhere in it, so an
    unscoped pattern would read `labelH = 20`, `maxElH = 300` or the earlier
    `let elH = el.clientHeight` reset as the floor -- false drift, or false parity when
    the numbers happen to coincide.

    The comparison's own number is matched but deliberately not captured: upstream is free
    to grow below a different threshold than it grows to, and it is the assigned value that
    layout.py models.
    """
    m = re.search(
        r"if\s*\(\s*" + _NOT_IDENT + r"elH\s*<\s*-?\d+(?:\.\d+)?\s*\)\s*\{?\s*" + _NOT_IDENT + r"elH\s*=\s*" + _NUMBER,
        active_typescript(text),
    )
    return float(m.group(1)) if m else None


def find_multiline_min_node_width(text: str) -> float | None:
    """A multiline string widget's `minNodeSize = [400, 200]` -- the width term.

    This is the floor a node carrying a textarea is widened to, which is why
    layout.py charges multiline nodes a different minimum width from ordinary ones.

    Today `addMultilineWidget` is the only thing in `useStringWidget.ts` that sets
    `minNodeSize`, and that uniqueness is what ties the number to the multiline path.
    Rather than anchor on the enclosing function name -- which is renamed far more often
    than the option is -- require the match to be the only one in the file: a second
    `minNodeSize` means this guard can no longer tell which widget's floor it read, so it
    reports "could not check" instead of comparing against the wrong one.

    Only the WIDTH term has to be a number. The height beside it is a different constant
    that layout.py does not model, so `[400, MIN_TEXTAREA_H]` must still check the width
    rather than read as a reshape.
    """
    matches = re.findall(
        _NOT_IDENT_KEEP_DOT + r"minNodeSize\s*[:=]\s*\[\s*" + _NUMBER,
        active_typescript(text),
    )
    if len(matches) != 1:
        return None
    return float(matches[0])


# Constants upstream states but not as a `NAME = value` declaration, so `find_assignment`
# cannot reach them. (upstream file, finder, upstream description, layout.py name, ours)
DERIVED_CHECKS: list[tuple[str, Callable[[str], float | None], str, str, float]] = [
    (
        NODE_PATH,
        find_widget_block_pad,
        "computeSize widget block pad",
        "_WIDGET_BLOCK_PAD",
        layout._WIDGET_BLOCK_PAD,
    ),
    (
        IMAGE_PREVIEW_PATH,
        find_image_host_min_height,
        "createImageHost first-render floor",
        "IMAGE_PREVIEW_MIN_H",
        layout.IMAGE_PREVIEW_MIN_H,
    ),
    (
        STRING_WIDGET_PATH,
        find_multiline_min_node_width,
        "multiline widget minNodeSize width",
        "MULTILINE_MIN_WIDTH",
        layout.MULTILINE_MIN_WIDTH,
    ),
]

# Renderer facts with no readable source: these came out of measuring real rendered
# nodes in a browser, so only a rendered-geometry test can re-verify them. Recorded
# here with the value they were fitted at, so editing the constant without re-fitting
# it fails the test suite, and so every run of this guard says out loud which part of
# the model it did not check. (layout.py name, value when fitted, when, how)
BROWSER_FITTED: list[tuple[str, float, str, str]] = [
    (
        "MULTILINE_WIDGET_H",
        166.0,
        "2026-09-17",
        "twelve-class rendered-height fit (comfy-cli #887); a textarea is a text AREA, "
        "not a widget row, and its height is DOM/CSS-driven under Nodes 2.0",
    ),
    (
        "WIDGET_MIN_WIDTH",
        270.0,
        "2026-09-18",
        "observed floor for widget-bearing nodes (comfy-cli #882); the renderer's own "
        "MIN_NODE_WIDTH is 225, so this is a widget-driven composite, not that constant",
    ),
]

# Not renderer facts at all -- the placer's own spacing policy and loop bounds. Upstream
# has no opinion on these, so there is nothing to be in parity with.
PLACER_POLICY = frozenset(
    {
        "COL_GAP",
        "ROW_GAP",
        "NODE_W",
        "HEADER_H",
        "PAD_H",
        "MIN_H",
        # Where the placer starts on an empty canvas, and the footprint it falls back to
        # when a node's own geometry is absent or unreadable. Neither is a claim about
        # what the renderer draws -- DEFAULT_SIZE is a last resort chosen so a collision
        # check still has a finite rectangle to test.
        "ORIGIN",
        "DEFAULT_SIZE",
        "_MARGIN",
        "_GUARD",
        "_ORDER_SWEEPS",
        # Row wrap for blocks not wired to the graph (free_spot): placement policy, not
        # a renderer measurement.
        "_WRAP_MIN_W",
        "_WRAP_ASPECT",
    }
)

# Module-level names in layout.py whose value is an EXPRESSION over other constants rather
# than a literal. The walker deliberately does not reduce these -- a derived value is
# already covered by whatever its terms are covered by -- but it must not lose them
# either, or a shape it cannot read becomes invisible instead of noisy.
DERIVED_EXPRESSIONS = frozenset({"_WIDGET_PADDING"})

GeometryValue = float | tuple[float, ...]


# One module-level binding, reduced to the name being bound: (target, the value that
# target receives, whether the walker could follow the value to it).
Binding = tuple[ast.expr, ast.expr, bool]


def _unpack(target: ast.expr, value: ast.expr, *, followed: bool = True) -> list[Binding]:
    """Reduce one binding to the individual names it binds.

    `ORIGIN, DEFAULT_SIZE = (40.0, 60.0), (210.0, 100.0)` binds two geometry constants,
    and a tuple target is neither a `Name` the by-name buckets can key on nor an
    expression -- so an unpacking assignment was invisible to `constants_in` AND to
    `expressions_in`, which is the silence the coverage gate exists to prevent.

    Element-wise when the shapes line up. When they do not (`A, B = SIZES`) the walker
    cannot say which number each name received, so the pair is marked unfollowed and
    `expressions_in` claims it on that basis alone -- the same "declare it or the gate
    fails" treatment a derived expression gets, rather than a guess or a silent skip.
    """
    if not isinstance(target, (ast.Tuple, ast.List)):
        return [(target, value, followed)]
    aligned: list[ast.expr] | None = None
    if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
        aligned = value.elts
    pairs: list[Binding] = []
    for index, element in enumerate(target.elts):
        pairs.extend(
            _unpack(
                element,
                aligned[index] if aligned else value,
                followed=followed and aligned is not None,
            )
        )
    return pairs


def _module_assignments(tree: ast.Module) -> list[Binding]:
    """Every module-level binding, reduced to the names it binds.

    `AnnAssign` is included because `X: float = 1.0` is the same declaration as `X = 1.0`
    to every reader and a different AST node to this walker; a constant written that way
    used to be invisible to the coverage gate.
    """
    out: list[Binding] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                out.extend(_unpack(target, node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            out.extend(_unpack(node.target, node.value))
    return out


def _mentions_a_number(node: ast.expr) -> bool:
    return any(_numeric_literal(inner) is not None for inner in ast.walk(node))


def _numeric_literal(node: ast.expr) -> float | None:
    """A numeric literal, signed or not. None for anything else.

    `-5.0` parses as `UnaryOp(USub, Constant)`, not as a negative constant, so a plain
    `isinstance(value, ast.Constant)` test silently skips every negative number.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return None
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _numeric_literal(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _geometry_literal(node: ast.expr) -> GeometryValue | None:
    """A number, or a tuple/list of numbers. None if it is neither.

    Geometry is not always scalar here: `ORIGIN` and `DEFAULT_SIZE` are numeric pairs and
    were invisible to the coverage gate for exactly that reason.
    """
    scalar = _numeric_literal(node)
    if scalar is not None:
        return scalar
    if isinstance(node, (ast.Tuple, ast.List)):
        terms = [_numeric_literal(element) for element in node.elts]
        if terms and all(term is not None for term in terms):
            return tuple(term for term in terms if term is not None)
    return None


def constants_in(source: str) -> dict[str, GeometryValue]:
    """Every module-level numeric constant in `source`, by name.

    Read from the AST rather than from `dir(layout)` so an imported number is not demanded
    to be classified. Handles the shapes a reader would call a constant and an earlier
    version of this walker skipped: annotated (`X: float = 1.0`), negative (`-5.0`),
    chained (`X = Y = 1.0`), unpacked (`X, Y = 1.0, 2.0`) and tuple-valued (`ORIGIN`).
    Expression-valued names are reported separately by `expressions_in`, and a target
    this walker cannot name at all by `unreadable_bindings`.
    """
    found: dict[str, GeometryValue] = {}
    for target, value, followed in _module_assignments(ast.parse(source)):
        geometry = _geometry_literal(value)
        if geometry is None or not followed or not isinstance(target, ast.Name):
            continue
        found[target.id] = geometry
    return found


def expressions_in(source: str) -> set[str]:
    """Module-level names in `source` whose value is an expression carrying a number.

    The counterpart to `constants_in`: between them every module-level binding that
    mentions a number is accounted for, so a shape neither of them understands shows up as
    an unexpected name in one of them rather than as silence.
    """
    names: set[str] = set()
    for target, value, followed in _module_assignments(ast.parse(source)):
        if not isinstance(target, ast.Name):
            continue
        if followed and _geometry_literal(value) is not None:
            continue
        if followed and not _mentions_a_number(value):
            continue
        names.add(target.id)
    return names


def unreadable_bindings(source: str) -> set[str]:
    """Module-level bindings that carry a number and that this walker cannot name.

    Both buckets above are keyed by a plain name, so a binding whose target is anything
    else -- `SIZES["gap"] = 4.0`, `layout.GAP = 4.0` -- holds a geometry number neither of
    them can report. The coverage gate's whole value is that a number cannot join
    layout.py unnoticed, so an unnameable shape has to be loud rather than skipped: this
    returns the unparsed target for the test to fail on.
    """
    unreadable: set[str] = set()
    for target, value, _followed in _module_assignments(ast.parse(source)):
        if isinstance(target, ast.Name) or not _mentions_a_number(value):
            continue
        unreadable.add(ast.unparse(target))
    return unreadable


def layout_constants() -> dict[str, GeometryValue]:
    return constants_in(LAYOUT_SOURCE.read_text(encoding="utf-8"))


def numeric_expressions() -> set[str]:
    return expressions_in(LAYOUT_SOURCE.read_text(encoding="utf-8"))


def unnameable_bindings() -> set[str]:
    return unreadable_bindings(LAYOUT_SOURCE.read_text(encoding="utf-8"))


def coverage() -> dict[str, set[str]]:
    """Which bucket each geometry constant falls in, and what falls in none."""
    checked = {name for _, _, name, _ in CHECKS} | {"_CHAR_W"}
    derived = {name for _, _, _, name, _ in DERIVED_CHECKS} | {"_WIDGET_ROW_GAP"}
    fitted = {name for name, _, _, _ in BROWSER_FITTED}
    classified = checked | derived | fitted | PLACER_POLICY
    return {
        "checked": checked,
        "derived": derived,
        "fitted": fitted,
        "policy": set(PLACER_POLICY),
        "expressions": numeric_expressions(),
        "unclassified": set(layout_constants()) - classified,
        "unreadable": unnameable_bindings(),
    }


def fetch(path: str, ref: str, source_dir: str | None) -> str:
    if source_dir:
        return (Path(source_dir) / path).read_text(encoding="utf-8")
    with urllib.request.urlopen(RAW.format(ref=ref, path=path), timeout=30) as r:
        return r.read().decode("utf-8")


def active_typescript(text: str, *, mark_literals: bool = False) -> str:
    """Mask comments and literals while preserving source positions and newlines."""
    chars = list(text)
    i = 0
    state = "code"
    quote = ""
    while i < len(chars):
        char = chars[i]
        following = chars[i + 1] if i + 1 < len(chars) else ""

        if state == "code":
            if char == "/" and following == "/":
                chars[i] = chars[i + 1] = " "
                state = "line_comment"
                i += 2
                continue
            if char == "/" and following == "*":
                chars[i] = chars[i + 1] = " "
                state = "block_comment"
                i += 2
                continue
            if char in {"'", '"', "`"}:
                quote = char
                if not mark_literals:
                    chars[i] = " "
                state = "literal"
                i += 1
                continue
        elif state == "line_comment":
            if char == "\n":
                state = "code"
            else:
                chars[i] = " "
        elif state == "block_comment":
            if char == "*" and following == "/":
                chars[i] = chars[i + 1] = " "
                state = "code"
                i += 2
                continue
            if char != "\n":
                chars[i] = " "
        else:
            if char == "\\":
                chars[i] = " "
                if i + 1 < len(chars):
                    if chars[i + 1] != "\n":
                        chars[i + 1] = " "
                    i += 2
                    continue
            if char == quote:
                state = "code"
            if char != "\n":
                chars[i] = " "
        i += 1
    return "".join(chars)


def find_assignment(text: str, symbol: str) -> float | None:
    """Find `[static] NAME = <number>` for an exact symbol name.

    Anchored on a word boundary so NODE_WIDTH does not match NODE_WIDGET_HEIGHT and
    margin does not match arrowMargin.
    """
    m = re.search(
        rf"(?:^|\s)(?:static\s+)?{re.escape(symbol)}\s*=\s*{_NUMERIC_LITERAL}{_ASSIGNMENT_END}",
        active_typescript(text, mark_literals=True),
    )
    return float(m.group(1)) if m else None


def find_char_fallback(text: str) -> float | None:
    """LiteGraph's no-canvas glyph width in compute_text_size: font_size * <len> * 0.6.

    The middle term is whatever expression upstream currently uses for the string
    length, and it moves. It has been `(text?.length ?? 0)` and is now `value.length`
    after a 2026 refactor that also introduced the `LGraphCanvas._measureText?.()`
    branch. Matching the two multiplications and taking the trailing number survives
    that; matching a specific length expression did not -- the first version of this
    guard exited 2 on upstream main for exactly that reason.

    It is deliberately still a match rather than a wildcard: if upstream inserts a
    third factor, or stops multiplying by a constant at all, this returns None and the
    caller reports "could not check" instead of inventing parity.
    """
    m = re.search(r"font_size\s*\*\s*[^*;\n]+?\*\s*" + _NUMBER, active_typescript(text))
    return float(m.group(1)) if m else None


def read_sources(ref: str, source_dir: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """Read every upstream file, per path, reporting failures instead of aborting.

    A single fail-fast loop made the stable LiteGraph constants hostage to the two
    volatile ones: `imagePreview.ts` and the Vue-nodes `useStringWidget.ts` live outside
    `lib/litegraph`, so a move, a rename, or an older `--ref` that predates either file
    returned 2 before a single comparison ran. Real drift in NODE_TITLE_HEIGHT would then
    go unreported, because exit 2 means "could not check".

    So an unread file disables only the checks that depend on it. The exit code still
    distinguishes the two outcomes, and a mismatch still outranks a missing source.
    """
    sources: dict[str, str] = {}
    unread: dict[str, str] = {}
    needed = {GLOBALS_PATH, WIDGET_PATH, NODE_PATH} | {path for path, *_ in DERIVED_CHECKS}
    for path in sorted(needed):
        try:
            sources[path] = fetch(path, ref, source_dir)
        except Exception as exc:  # noqa: BLE001 - any read failure is the same outcome here
            unread[path] = str(exc)
    return sources, unread


def report_browser_fitted() -> None:
    """Say which part of the model this run did not check.

    Printed on EVERY exit path, not only on success. Behind the early returns it appeared
    only on exit 0, which is the one run where a reader is least likely to need telling --
    and it made the module docstring's "reported on every run" false.
    """
    console.print("\nNOT CHECKED HERE -- browser-fitted, re-verify with a rendered-geometry test:")
    for name, fitted_at, when, how in BROWSER_FITTED:
        console.print(f"  {name:20} {fitted_at}   fitted {when}: {how}")


def main(ref: str = "main", source_dir: str | None = None) -> int:
    sources, unread = read_sources(ref, source_dir)

    mismatches: list[str] = []
    missing: list[str] = []

    for path, reason in unread.items():
        error_console.print(f"could not read {path}: {reason}")
        missing.append(f"{path} could not be read -- moved, renamed, or absent on this ref")

    for path, symbol, ours_name, ours in CHECKS:
        if path in unread:
            continue
        theirs = find_assignment(sources[path], symbol)
        if theirs is None:
            missing.append(f"{symbol} not found in {path} -- renamed or moved upstream")
        elif theirs != ours:
            mismatches.append(f"{symbol}: upstream {theirs}, layout.py {ours_name} = {ours}")
        else:
            console.print(f"ok  {symbol:20} {theirs}")

    for path, finder, description, ours_name, ours in DERIVED_CHECKS:
        if path in unread:
            continue
        theirs = finder(sources[path])
        if theirs is None:
            missing.append(f"{description} not found in {path} -- reshaped upstream")
        elif theirs != ours:
            mismatches.append(f"{description}: upstream {theirs}, layout.py {ours_name} = {ours}")
        else:
            console.print(f"ok  {ours_name:20} {theirs}   ({description})")

    if NODE_PATH not in unread:
        term = find_widget_row_gap(sources[NODE_PATH])
        description = "computeSize widget row gap"
        if term != _WIDGET_GAP_REFERENCE or GLOBALS_PATH not in unread:
            if term == _WIDGET_GAP_REFERENCE:
                description += f" (NODE_WIDGET_GAP in {GLOBALS_PATH})"
                row_gap = find_assignment(sources[GLOBALS_PATH], "NODE_WIDGET_GAP")
            else:
                row_gap = term

            if row_gap is None:
                missing.append(f"{description} could not be resolved -- reshaped upstream")
            elif row_gap != layout._WIDGET_ROW_GAP:
                mismatches.append(
                    f"{description}: upstream {row_gap}, layout.py _WIDGET_ROW_GAP = {layout._WIDGET_ROW_GAP}"
                )
            else:
                console.print(f"ok  {'_WIDGET_ROW_GAP':20} {row_gap}   ({description})")

        char_w = find_char_fallback(sources[NODE_PATH])
        if char_w is None:
            missing.append(f"compute_text_size glyph fallback not found in {NODE_PATH}")
        elif char_w != layout._CHAR_W:
            mismatches.append(f"glyph width fallback: upstream {char_w}, layout.py _CHAR_W = {layout._CHAR_W}")
        else:
            console.print(f"ok  {'_CHAR_W':20} {char_w}")

    if missing:
        error_console.print("\nSYMBOLS NOT FOUND (the check could not run, not a proven mismatch):")
        for m in missing:
            error_console.print(f"  {m}")
    if mismatches:
        error_console.print("\nCONSTANTS HAVE DRIFTED:")
        for m in mismatches:
            error_console.print(f"  {m}")
        error_console.print(
            "\ncomfy_cli/layout.py models LiteGraph's geometry. When these diverge the CLI\n"
            "places nodes against a picture the browser no longer draws, and the symptom is\n"
            "overlapping nodes on an agent-built canvas. Update layout.py to match, and\n"
            "re-baseline the quality metrics in tests/comfy_cli/test_layout.py.",
        )
    if not mismatches and not missing:
        console.print("\nall upstream-readable geometry constants match")
    report_browser_fitted()

    if mismatches:
        return 1
    if missing:
        return 2
    return 0


def cli(
    ref: Annotated[
        str,
        typer.Option(help="ComfyUI_frontend git ref."),
    ] = "main",
    source_dir: Annotated[
        Path | None,
        typer.Option(help="Local ComfyUI_frontend checkout instead of fetching."),
    ] = None,
) -> None:
    """Compare local layout constants with ComfyUI_frontend's LiteGraph values."""
    raise typer.Exit(main(ref=ref, source_dir=str(source_dir) if source_dir else None))


if __name__ == "__main__":
    typer.run(cli)
