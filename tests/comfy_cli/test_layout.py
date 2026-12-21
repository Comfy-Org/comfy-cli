import pytest

from comfy_cli import layout
from comfy_cli import layout_quality as quality


def _node(nid, pos, size=(210, 100)):
    return {"id": nid, "type": "X", "pos": list(pos), "size": list(size)}


def test_estimate_size_grows_with_slots_and_widgets():
    small = layout.estimate_size(1, 1, 0)
    big = layout.estimate_size(4, 2, 5)
    assert big[1] > small[1]
    assert small[1] >= 60  # never below a renderable minimum
    assert small[0] == big[0] == layout.NODE_W


def test_cascade_pos_empty_graph_is_origin():
    wf = {"nodes": [], "links": []}
    assert layout.cascade_pos(wf, [210, 100]) == list(layout.ORIGIN)


def test_cascade_pos_places_right_of_bbox_without_overlap():
    wf = {"nodes": [_node(1, (0, 0)), _node(2, (300, 200))], "links": []}
    x, y = layout.cascade_pos(wf, [210, 100])
    assert x >= 300 + 210  # strictly right of the rightmost node's right edge
    new_rect = (x, y, 210, 100)
    for n in wf["nodes"]:
        assert not layout._overlaps(new_rect, layout._rect(n))


def test_cascade_pos_is_deterministic():
    wf = {"nodes": [_node(1, (50, 80))], "links": []}
    assert layout.cascade_pos(wf, [240, 120]) == layout.cascade_pos(wf, [240, 120])


class _FakeMeta:
    def __init__(self, n_in, n_out):
        self.inputs = [type("P", (), {"is_link": True, "name": f"i{k}", "type": "X"})() for k in range(n_in)]
        self.outputs = [type("P", (), {"name": f"o{k}", "type": "X"})() for k in range(n_out)]


class _FakeGraph:
    def node(self, class_type):
        return _FakeMeta(2, 1)

    def widget_order(self, class_type):
        return ["a", "b"]


def test_assign_positions_layers_by_dataflow():
    wf = {"nodes": [], "links": []}
    specs = [
        {"op": "add_node", "class_type": "Loader", "as": "l"},
        {"op": "add_node", "class_type": "Sampler", "as": "s"},
        {"op": "add_node", "class_type": "Save", "as": "v"},
        {"op": "connect", "from": "l.0", "to": "s.model"},
        {"op": "connect", "from": "s.0", "to": "v.images"},
    ]
    out = layout.assign_positions(wf, _FakeGraph(), specs)
    xl, xs, xv = (out[i]["at"][0] for i in range(3))
    assert xl < xs < xv  # left-to-right by dataflow depth


def test_assign_positions_anchors_right_of_existing_source():
    wf = {"nodes": [_node(7, (100, 100), (200, 120))], "links": []}
    specs = [
        {"op": "add_node", "class_type": "Upscale", "as": "u"},
        {"op": "connect", "from": "7.0", "to": "u.image"},
    ]
    out = layout.assign_positions(wf, _FakeGraph(), specs)
    assert out[0]["at"][0] >= 100 + 200  # right of the anchor's right edge
    # and it must not overlap the anchor
    assert not layout._overlaps((*out[0]["at"], layout.NODE_W, 100), layout._rect(wf["nodes"][0]))


def test_assign_positions_respects_explicit_at_and_is_deterministic():
    wf = {"nodes": [], "links": []}
    specs = [
        {"op": "add_node", "class_type": "A", "as": "a", "at": [999, 999]},
        {"op": "add_node", "class_type": "B", "as": "b"},
    ]
    out1 = layout.assign_positions(wf, _FakeGraph(), specs)
    out2 = layout.assign_positions(wf, _FakeGraph(), specs)
    assert out1[0]["at"] == [999, 999]
    assert out1 == out2


def test_assign_positions_new_source_into_existing_target_goes_left():
    wf = {"nodes": [_node(7, (500, 100), (200, 120))], "links": []}
    specs = [
        {"op": "add_node", "class_type": "Upscale", "as": "u"},
        {"op": "connect", "from": "u.0", "to": "7.image"},
    ]
    out = layout.assign_positions(wf, _FakeGraph(), specs)
    assert out[0]["at"][0] + layout.NODE_W <= 500  # fully left of the anchor
    assert not layout._overlaps((*out[0]["at"], layout.NODE_W, 100), layout._rect(wf["nodes"][0]))


def test_assign_positions_reverse_order_connects_full_depth():
    wf = {"nodes": [], "links": []}
    specs = [
        {"op": "add_node", "class_type": "A", "as": "a"},
        {"op": "add_node", "class_type": "B", "as": "b"},
        {"op": "add_node", "class_type": "C", "as": "c"},
        {"op": "add_node", "class_type": "D", "as": "d"},
        {"op": "connect", "from": "c.0", "to": "d.in"},
        {"op": "connect", "from": "b.0", "to": "c.in"},
        {"op": "connect", "from": "a.0", "to": "b.in"},
    ]
    out = layout.assign_positions(wf, _FakeGraph(), specs)
    xa, xb, xc, xd = (out[i]["at"][0] for i in range(4))
    assert xa < xb < xc < xd


# --- title-band regression ------------------------------------------------
# A node's `pos` is its BODY top-left; LiteGraph draws the title bar ABOVE it at
# `pos[1] - NODE_TITLE_HEIGHT`. layout.py used to treat `pos` as the top of the whole
# box, so its collision check was blind to the top 30px of every node and, against a
# 10px margin, let nodes it called clear sit 20px inside each other on screen.


def test_assign_positions_sizes_a_note_by_name_not_catalog():
    """`Note`/`MarkdownNote` have no catalog entry; the planner must still give
    them a real footprint (the one `workflow_ops.add_node` stamps) rather than
    the anonymous DEFAULT_SIZE, or the next node is placed inside the note."""

    class _NoCatalog:
        def node(self, _ct):
            return None

        def widget_order(self, _ct):
            return []

    # One existing feeder wired to both puts them in the same layer, so they stack in a
    # column. (An unwired batch is laid out as a row since #1225.)
    feeder = {"nodes": [{"id": 1, "pos": [0, 0], "size": [200, 100]}], "links": []}
    wires = [{"op": "connect", "from": "1.0", "to": "n.0"}, {"op": "connect", "from": "1.0", "to": "s.0"}]
    specs = [
        {"op": "add_node", "class_type": "Note", "as": "n"},
        {"op": "add_node", "class_type": "Sampler", "as": "s"},
    ]
    out = layout.assign_positions(feeder, _NoCatalog(), specs + wires)
    note_h = layout.note_size("Note")[1]
    assert note_h > layout.DEFAULT_SIZE[1], "precondition: a note is taller than the anonymous fallback"
    # Same layer -> stacked in a column below the note. The gap must
    # clear the NOTE's body; sized as DEFAULT_SIZE the sampler would land inside it.
    gap = out[1]["at"][1] - out[0]["at"][1]
    assert gap >= note_h + layout.TITLE_H
    # And the unknown-type fallback really is smaller, so this test can fail.
    fallback = layout.assign_positions(feeder, _NoCatalog(), [{**specs[0], "class_type": "Zote"}, specs[1]] + wires)
    assert fallback[1]["at"][1] - fallback[0]["at"][1] < gap


def test_assign_positions_tolerates_a_malformed_class_type():
    """A recipe with `class_type: ["Note"]` (a list, not a string) is a spec error
    apply_specs reports with its index. The planner runs first and must not
    raise TypeError (unhashable list) on the way — before the by-name check
    was guarded with isinstance, `["Note"] in frozenset(...)` did exactly that."""

    class _LikeRealGraph:
        # comfy_cli.cql.engine.Graph.node screens non-str keys and returns None.
        def node(self, ct):
            return None if not isinstance(ct, str) else _FakeMeta(0, 0)

        def widget_order(self, _ct):
            return []

    specs = [{"op": "add_node", "class_type": ["Note"], "as": "bad"}]
    (out,) = layout.assign_positions({"nodes": [], "links": []}, _LikeRealGraph(), specs)
    assert out["class_type"] == ["Note"], "the planner reports nothing; apply_specs owns the error"
    assert isinstance(out["at"], list) and len(out["at"]) == 2


def test_occupied_includes_the_title_band_above_pos():
    x, y, w, h = layout.occupied((100.0, 200.0), (240.0, 120.0))
    assert (x, w) == (100.0, 240.0)
    assert y == 200.0 - layout.TITLE_H, "occupied rect must start at the title bar, not the body"
    assert h == 120.0 + layout.TITLE_H


def test_widget_height_matches_litegraph():
    """Each extra widget row costs its height PLUS LiteGraph's 4px inter-row gap.

    This test previously asserted a delta of exactly 20 and so encoded the bug it was
    named after: `LGraphNode.computeSize` accumulates `widget_height + 4` per row, and
    modelling only the 20 under-measures every node with more than one widget. The
    browser harness caught the consequence -- two agent-added CLIPTextEncode nodes
    rendered 20 graph px taller than this module predicted and overlapped by 6px.
    """
    assert layout.WIDGET_H == 20.0  # LiteGraph NODE_WIDGET_HEIGHT; this was 24
    one, two = layout.estimate_size(1, 1, 1), layout.estimate_size(1, 1, 2)
    assert two[1] - one[1] == layout.WIDGET_H + layout._WIDGET_ROW_GAP == 24.0


def test_widgetless_node_pays_no_widget_block_padding():
    """Upstream's block padding lives inside `if (widgets?.length)`.

    A node with no widgets must not be charged the 8px, or every Reroute and every
    pure-routing node is modelled 8px taller than it draws -- harmless for overlap,
    but it would make the estimate wrong in the direction that wastes canvas.
    """
    none_, one = layout.estimate_size(1, 1, 0), layout.estimate_size(1, 1, 1)
    assert one[1] - none_[1] == 32.0


def test_widget_block_grows_the_way_litegraph_accumulates():
    """Three widgets cost 3*(20+4)+8, not 3*20 -- a 20px difference at three rows."""
    base = layout.estimate_size(1, 1, 0)[1]
    three = layout.estimate_size(1, 1, 3)[1]
    assert three - base == 3 * (20.0 + 4.0) + 8.0
    assert three - base > 3 * 20.0, "the old flat model under-measured a three-widget node"


def test_cascade_leaves_room_for_the_next_node_title():
    """Regression: stacking must clear the title bar, not just the bodies.

    Pre-fix, a node forced to slide down could land with its title bar overlapping the
    body of the node above it, because neither rectangle modelled the band.
    """
    wf = {"nodes": [{"id": 1, "pos": [0.0, 0.0], "size": [240.0, 100.0]}]}
    # Same column: force a vertical slide by asking for a spot the cascade must move.
    size = [240.0, 100.0]
    pos = layout.cascade_pos(wf, size)
    placed = layout.occupied(pos, size)
    existing = layout._rect(wf["nodes"][0])
    assert not layout._overlaps(placed, existing)
    # And the occupied rects genuinely do not intersect, margin aside.
    px, py, pw, ph = placed
    ex, ey, ew, eh = existing
    assert px >= ex + ew or ex >= px + pw or py >= ey + eh or ey >= py + ph


def test_stacked_column_bodies_clear_by_at_least_the_title_band():
    """Two new nodes in one column must not have the lower one's title in the upper's body."""

    class _Port:
        is_link = True
        name = "samples"

    class _Meta:
        inputs = [_Port()]
        outputs = [_Port()]

    class _Graph:
        def node(self, _ct):
            return _Meta()

        def widget_order(self, _ct):
            return []

    specs = [
        {"op": "add_node", "class_type": "A", "as": "a"},
        {"op": "add_node", "class_type": "B", "as": "b"},
    ]
    out = layout.assign_positions({"nodes": []}, _Graph(), specs)
    ats = [s["at"] for s in out]
    assert len(ats) == 2
    if ats[0][0] == ats[1][0]:  # same column -> stacked
        upper, lower = sorted(ats, key=lambda p: p[1])
        size = layout.estimate_size(1, 1, 0)
        upper_bottom = upper[1] + size[1]
        lower_title_top = lower[1] - layout.TITLE_H
        # Require the FULL row gap, not merely non-overlap: the pre-fix stride (which
        # omitted TITLE_H) still left the lower title 10px below the upper body, so a
        # bare non-overlap assertion passes on the broken code and protects nothing.
        assert lower_title_top - upper_bottom >= layout.ROW_GAP, (
            f"stacked column must clear ROW_GAP between bodies and the next title; got {lower_title_top - upper_bottom}"
        )


# --- content-derived width ------------------------------------------------
# Width used to be a flat NODE_W=240 for every node while LiteGraph derives it from label
# text. COL_GAP absorbs 80px of error and then fails, which is the n8n#38093 failure mode.


def test_width_tracks_content_instead_of_being_constant():
    narrow = layout.estimate_width("Reroute", ("in",), ("out",), ())
    wide = layout.estimate_width(
        "CheckpointLoaderSimple",
        (),
        ("MODEL", "CLIP", "VAE"),
        ("ckpt_name",),
    )
    assert wide > narrow, "a long-titled, widget-bearing node must estimate wider than a Reroute"


def test_width_respects_litegraph_minimums():
    # No widgets -> NODE_WIDTH floor; widgets -> NODE_WIDTH * 1.5.
    assert layout.estimate_width("x", (), (), ()) >= layout.LG_NODE_WIDTH
    assert layout.estimate_width("x", (), (), ("w",)) >= layout.LG_NODE_WIDTH * 1.5


def test_long_title_widens_the_node():
    short = layout.estimate_width("A", (), (), ())
    long = layout.estimate_width("A" * 60, (), (), ())
    assert long > short + 200, "title text must drive width like LiteGraph's title_width does"


def test_estimate_size_without_labels_keeps_the_old_constant_width():
    # Additive: existing callers that pass only counts are unchanged.
    assert layout.estimate_size(1, 1, 0)[0] == layout.NODE_W


def test_wide_node_does_not_get_a_neighbour_placed_inside_it():
    """Regression: the pre-fix flat 240 put the next node inside a wide one.

    A node whose real width is 360 covers x=[0,360]; the old model thought 240, so the
    cascade placed the next at 240+80=320 — 40px inside it.
    """
    wide = layout.estimate_width("CheckpointLoaderSimpleWithNoiseSelect", (), ("MODEL", "CLIP", "VAE"), ("ckpt_name",))
    wf = {"nodes": [{"id": 1, "pos": [0.0, 0.0], "size": [wide, 100.0]}]}
    nxt = layout.cascade_pos(wf, [240.0, 100.0])
    assert nxt[0] >= wide + layout.COL_GAP, "next node must clear the wide node's real extent"


# --- review findings on PR #882 -------------------------------------------------------


def test_mapping_shaped_geometry_is_read_not_discarded():
    """litegraph serialises pos/size as both [x, y] and {"0": x, "1": y}.

    schemas/workflow.json documents both shapes. Integer-indexing the object form raises
    KeyError; falling back to a default would silently mis-place a node whose real
    geometry was right there.
    """
    node = {"pos": {"0": 100.0, "1": 200.0}, "size": {"0": 240.0, "1": 120.0}}
    x, y, w, h = layout._rect(node)
    assert (x, w) == (100.0, 240.0)
    assert y == 200.0 - layout.TITLE_H
    assert h == 120.0 + layout.TITLE_H


def test_unreadable_geometry_fallback_still_includes_the_title_band():
    x, y, w, h = layout.occupied(None, None)
    assert y == -layout.TITLE_H
    assert h == layout.DEFAULT_SIZE[1] + layout.TITLE_H, "fallback must not under-report the body"


def test_batch_columns_use_the_widest_node_not_a_fixed_stride():
    """A wide depth-0 node must not reach into depth 1.

    collides() only compares new nodes against EXISTING workflow nodes, never against
    each other, so a fixed NODE_W + COL_GAP stride hides this overlap entirely.
    """

    class _P:
        is_link = True
        name = "a_very_long_input_slot_name_to_force_width"

    class _Wide:
        display_name = "A Node With A Deliberately Very Long Display Name"
        inputs = [_P()]
        outputs = [_P()]

    class _Graph:
        def node(self, _ct):
            return _Wide()

        def widget_order(self, _ct):
            return ["a_long_widget_name"]

    specs = [
        {"op": "add_node", "class_type": "Wide", "as": "a"},
        {"op": "add_node", "class_type": "Wide", "as": "b"},
        {"op": "connect", "from": "a.out", "to": "b.in"},
    ]
    out = layout.assign_positions({"nodes": []}, _Graph(), specs)
    at = {s["as"]: s["at"] for s in out if s.get("op") == "add_node"}
    width = layout.estimate_size(
        1,
        1,
        1,
        title="A Node With A Deliberately Very Long Display Name",
        input_labels=("a_very_long_input_slot_name_to_force_width",),
        output_labels=("a_very_long_input_slot_name_to_force_width",),
        widget_labels=("a_long_widget_name",),
    )[0]
    assert width > layout.NODE_W + layout.COL_GAP, "fixture must be wide enough to expose a fixed stride"
    assert at["b"][0] - at["a"][0] >= width + layout.COL_GAP, "depth-1 column must clear the widest depth-0 node"


# --- batch layout quality (crossing reduction + coordinate assignment) ----------------
# `assign_positions` implemented only Sugiyama's step 1 (layer assignment). Nodes stacked
# within a column in ops-array order, and y ignored what a node connected to. These
# helpers score a placement so the improvement is measured rather than asserted by eye.


def _score(nodes, edges):
    """(crossings, mean input-alignment deviation).

    Delegates to comfy_cli.layout_quality rather than keeping a second copy. The two
    used to be separate implementations of the same metric, which is the shape of bug
    where the tests and the telemetry quietly disagree about whether a layout improved.
    """
    s = quality.score(nodes, edges)
    return s.crossings, s.align_deviation


class _QPort:
    def __init__(self, n):
        self.name, self.is_link = n, True


class _QMeta:
    display_name = "N"
    inputs = [_QPort("in")]
    outputs = [_QPort("out")]


class _QGraph:
    def node(self, _ct):
        return _QMeta()

    def widget_order(self, _ct):
        return []


def _place(specs):
    out = layout.assign_positions({"nodes": []}, _QGraph(), [dict(s) for s in specs])
    size = layout.estimate_size(1, 1, 0, title="N", input_labels=("in",), output_labels=("out",))
    return {s["as"]: {"pos": s["at"], "size": size} for s in out if s.get("op") == "add_node"}


def test_crossing_reduction_orders_columns_by_barycentre():
    """Three parallel chains authored in an order that crosses every wire.

    Pre-fix this produced 3 crossings, because a column stacked in ops-array order.
    """
    specs = [{"op": "add_node", "class_type": "N", "as": n} for n in ("a1", "b1", "c1", "a2", "b2", "c2")]
    specs += [
        {"op": "connect", "from": "a1.out", "to": "c2.in"},
        {"op": "connect", "from": "b1.out", "to": "b2.in"},
        {"op": "connect", "from": "c1.out", "to": "a2.in"},
    ]
    edges = [(s["from"].split(".")[0], s["to"].split(".")[0]) for s in specs if s["op"] == "connect"]
    crossings, _ = _score(_place(specs), edges)
    assert crossings == 0, f"barycentre ordering should remove all crossings, got {crossings}"


def test_coordinate_assignment_centres_a_node_on_its_inputs():
    """A node should sit level with what feeds it, not flush with the column top."""
    specs = [{"op": "add_node", "class_type": "N", "as": n} for n in ("a1", "b1", "c1", "a2", "b2", "c2")]
    specs += [
        {"op": "connect", "from": "a1.out", "to": "c2.in"},
        {"op": "connect", "from": "b1.out", "to": "b2.in"},
        {"op": "connect", "from": "c1.out", "to": "a2.in"},
    ]
    edges = [(s["from"].split(".")[0], s["to"].split(".")[0]) for s in specs if s["op"] == "connect"]
    _, align_dev = _score(_place(specs), edges)
    assert align_dev == 0.0, f"each target should be centred on its source; mean deviation {align_dev}px"


def test_pinned_siblings_are_obstacles_for_movable_nodes():
    """A new node pinned to an explicit `at` is as real as an existing one.

    collides() only ever compared movable nodes against EXISTING workflow nodes, so a
    movable node could be placed straight on top of a pinned sibling.
    """
    size = layout.estimate_size(1, 1, 0, title="N", input_labels=("in",), output_labels=("out",))
    specs = [
        {"op": "add_node", "class_type": "N", "as": "pinned", "at": [40.0, 60.0]},
        {"op": "add_node", "class_type": "N", "as": "free"},
    ]
    out = layout.assign_positions({"nodes": []}, _QGraph(), specs)
    at = {s["as"]: s["at"] for s in out}
    assert not layout._overlaps(layout.occupied(at["free"], size), layout.occupied(at["pinned"], size)), (
        "movable node was placed on top of a pinned sibling"
    )


# --- multiline widget height, solved from rendered geometry ---------------------------
#
# These numbers are not read off the frontend source, they are fitted to what a real
# browser drew for twelve core node classes. The fixture below is that measurement,
# recorded so the fit can be re-checked without a browser.

# (class, rendered height, link inputs, outputs, ordinary widgets, multiline widgets)
_RENDERED = [
    ("CLIPTextEncode", 200, 1, 1, 0, 1),
    ("KSampler", 262, 4, 1, 7, 0),
    ("EmptyLatentImage", 106, 0, 1, 3, 0),
    ("CheckpointLoaderSimple", 98, 0, 3, 1, 0),
    ("SaveImage", 58, 1, 1, 1, 0),
    ("LoadImage", 102, 0, 2, 2, 0),
    ("VAEDecode", 46, 2, 1, 0, 0),
    ("PreviewImage", 26, 1, 1, 0, 0),
    ("ConditioningCombine", 46, 2, 1, 0, 0),
    ("LatentUpscale", 130, 1, 1, 4, 0),
    ("CLIPSetLastLayer", 58, 1, 1, 1, 0),
    ("ImageScale", 130, 1, 1, 4, 0),
]

# The renderer's own base: 6px plus one 20px slot row per max(link_inputs, outputs).
# estimate_size deliberately runs taller (HEADER_H + PAD_H = 42 instead of 6) because
# over-spacing is invisible and under-spacing is the overlap users report. So the
# assertions below check the WIDGET term, which is the part that was wrong.
_RENDER_BASE = 6.0


@pytest.mark.parametrize("name,height,links,outputs,ordinary,multiline", _RENDERED)
def test_widget_block_matches_rendered_geometry(name, height, links, outputs, ordinary, multiline):
    """The widget term reproduces what the browser drew, for every measured class."""
    rendered_widget_block = height - _RENDER_BASE - layout.SLOT_H * max(links, outputs)
    assert layout._widgets_height(ordinary + multiline, multiline) == rendered_widget_block, name


def test_multiline_widget_is_not_charged_as_an_ordinary_row():
    """The bug this fixes.

    A multiline text box is a text AREA, not a widget ROW. Charging it the ordinary
    24px under-measures a CLIPTextEncode by 142px, which is the dominant term in the
    overlap the browser harness reproduces on the batched recording.
    """
    ordinary = layout.estimate_size(1, 1, 1)[1]
    multiline = layout.estimate_size(1, 1, 1, n_multiline=1)[1]
    assert multiline - ordinary == layout.MULTILINE_WIDGET_H - (layout.WIDGET_H + layout._WIDGET_ROW_GAP)
    assert multiline - ordinary == 142.0


def test_multiline_count_is_clamped_to_the_widget_count():
    """A node cannot have more multiline widgets than widgets.

    This previously asserted that `_widgets_height(1, 5)` charged FIVE multiline areas to a
    one-widget node, codifying a 700px over-measure as intended behaviour. It only arises
    from a bad catalog or a caller bug, and silently over-measuring hides both. Clamped.
    """
    assert layout._widgets_height(1, 5) == layout._widgets_height(1, 1)
    assert layout._widgets_height(3, -2) == layout._widgets_height(3, 0)


def test_count_multiline_matches_by_name_not_position():
    """Widget order is the render order, not the declaration order."""

    class _P:
        def __init__(self, name, multiline=False):
            self.name = name
            self.options = type("O", (), {"multiline": multiline})()

    class _M:
        inputs = [_P("clip"), _P("text", True), _P("seed")]

    assert layout.count_multiline(_M(), ("text", "seed")) == 1
    assert layout.count_multiline(_M(), ("seed",)) == 0


def test_count_multiline_tolerates_a_port_without_options():
    """Every test double here is such a port, and so is a catalog entry whose object_info
    omitted the options block."""

    class _Bare:
        def __init__(self, name):
            self.name = name

    class _M:
        inputs = [_Bare("text")]

    assert layout.count_multiline(_M(), ("text",)) == 0


def test_estimate_size_default_is_unchanged_without_multiline():
    """Additive: every existing caller keeps its old result."""
    assert layout.estimate_size(2, 1, 3) == layout.estimate_size(2, 1, 3, n_multiline=0)


# --- minimum rendered width, measured across 27 classes --------------------------------
#
# LiteGraph's own formula is NODE_WIDTH * (1.5 if widgets else 1.0) = 210, which no
# widget-bearing node actually renders at. Measured in a real browser: every node with a
# widget renders at 270 or wider, every node with a MULTILINE widget at 400 or wider.
# Fourteen of fourteen non-multiline widget classes sit at exactly 270 when their content
# is narrower, and seven of seven multiline classes at exactly 400 -- a floor, not a fixed
# width. Classes that exceed it on content (KSamplerAdvanced 312, ControlNetApply 317.9,
# CheckpointLoader 396.9) confirm the shape.

# (class, rendered width, has widgets, multiline count)
_RENDERED_WIDTHS = [
    ("CLIPTextEncode", 400, True, 1),
    ("CLIPTextEncodeSDXL", 400, True, 2),
    ("CLIPTextEncodeFlux", 400, True, 2),
    ("PrimitiveStringMultiline", 400, True, 1),
    ("KSampler", 270, True, 0),
    ("EmptyLatentImage", 270, True, 0),
    ("CheckpointLoaderSimple", 270, True, 0),
    ("SaveImage", 270, True, 0),
    ("LatentUpscale", 270, True, 0),
    ("PrimitiveString", 270, True, 0),
    ("UNETLoader", 270, True, 0),
    ("KSamplerAdvanced", 312, True, 0),
    ("ControlNetApply", 317.9, True, 0),
    ("CheckpointLoader", 396.9, True, 0),
    ("VAEDecode", 140, False, 0),
    ("VAEEncode", 140, False, 0),
    ("ConditioningCombine", 215, False, 0),
]


@pytest.mark.parametrize("name,width,has_widgets,multiline", _RENDERED_WIDTHS)
def test_min_width_never_exceeds_what_the_class_renders(name, width, has_widgets, multiline):
    """The floor must be a floor: never above the narrowest real node of its kind.

    A floor above the rendered width would over-space every node of that shape, which is
    the harmless direction but still wrong.
    """
    assert layout._min_width(has_widgets, multiline) <= width, name


def test_widget_nodes_floor_at_the_measured_270():
    assert layout._min_width(True, 0) == layout.WIDGET_MIN_WIDTH == 270.0


def test_multiline_nodes_floor_at_the_measured_400():
    assert layout._min_width(True, 1) == layout.MULTILINE_MIN_WIDTH == 400.0


def test_widgetless_nodes_keep_litegraphs_own_floor():
    """Only widget-bearing nodes get the raised floor; a Reroute must stay narrow."""
    assert layout._min_width(False, 0) == layout.LG_NODE_WIDTH == 140.0


def test_under_estimating_width_is_what_causes_overlap():
    """Direction check, and the reason this fix exists.

    Before the floors, a CLIPTextEncode was estimated at 250 against a rendered 400, so the
    placer put the next column 330px away and the real node reached 400 -- a 70px overlap
    that the model believed was a 80px gap. Over-estimating only wastes canvas.
    """
    w = layout.estimate_width("CLIP Text Encode (Prompt)", ("clip",), ("CONDITIONING",), ("text",), 1)
    assert w >= 400.0


# --- blocks not wired to the graph ("new nodes go farther and farther away") ---
# They used to go right of the WHOLE graph's box, top row, so a run of unrelated agent
# additions became one ever-longer ribbon and each new piece landed farther from the
# user's work. They now go beside the last piece and wrap into rows.


def _unwired_pair_turns(seed, turns):
    wf = {"nodes": [dict(n) for n in seed], "links": []}
    next_id = max(n["id"] for n in seed)
    scores = []
    for _ in range(turns):
        specs = [
            {"op": "add_node", "class_type": "A", "as": "a"},
            {"op": "add_node", "class_type": "B", "as": "b"},
            {"op": "connect", "from": "a.0", "to": "b.i0"},
        ]
        out = layout.assign_positions(wf, _FakeGraph(), specs)
        size = layout.estimate_size(2, 1, 2, input_labels=("i0", "i1"), output_labels=("o0",), widget_labels=("a", "b"))
        new = []
        for s in out:
            if s.get("op") == "add_node":
                next_id += 1
                new.append(_node(next_id, s["at"], size))
        wf["nodes"] += new
        scores.append(
            quality.score_placement(
                {str(n["id"]): n for n in wf["nodes"]},
                [(str(new[0]["id"]), str(new[1]["id"]))],
                {str(n["id"]) for n in new},
            )
        )
    return wf, scores


_ROW_SEED = [_node(i + 1, (i * 380, 0), (300, 260)) for i in range(5)]


def test_unwired_additions_wrap_into_rows_instead_of_one_ribbon():
    wf, scores = _unwired_pair_turns(_ROW_SEED, 6)
    box = layout._bbox(wf["nodes"])
    # The old rule made this 6,020 x 290 (aspect ~21). Rows keep it near the seed's width.
    assert box[2] - box[0] <= layout._WRAP_W
    assert scores[-1].aspect < 4
    assert all(s.overlap_area == 0 for s in scores)
    assert all(s.gap <= layout.COL_GAP + layout._MARGIN for s in scores)


def test_unwired_addition_goes_beside_the_last_piece_not_past_the_graph():
    # A far-off user note used to drag every unrelated addition 8,000px to the right.
    seed = [_node(1, (0, 0)), _node(2, (8000, 0)), _node(3, (300, 0))]
    out = layout.assign_positions({"nodes": seed}, _FakeGraph(), [{"op": "add_node", "class_type": "A"}])
    x, _ = out[0]["at"]
    assert x < 1000
    assert x >= 300 + 210  # right of the last piece (id 3), clear of it


def test_cascade_pos_follows_the_last_piece_and_wraps():
    seed = [_node(i + 1, (i * 290, 0)) for i in range(8)]
    x, y = layout.cascade_pos({"nodes": seed}, [210, 100])
    assert (x, y) == (0, layout._bbox(seed)[3] + layout.ROW_GAP + layout.TITLE_H)


def test_free_spot_follows_array_order_with_string_ids():
    seed = [_node(4, (0, 0)), _node("sub:1", (0, 300))]
    assert layout.free_spot(seed, 210) == (210 + layout.COL_GAP, 300)


def test_cascade_pos_never_lands_inside_a_very_tall_neighbour():
    seed = [_node(1, (290, 0), (210, 50000)), _node(2, (0, 0))]
    x, y = layout.cascade_pos({"nodes": seed}, [210, 100])
    rect = layout.occupied((x, y), [210, 100])
    assert not any(layout._overlaps(rect, layout._rect(n)) for n in seed)


# PR #1220 review findings: free_spot must read the anchor's row, not one array entry
# and not the whole graph's box.


def test_free_spot_reverse_order_batch_goes_right_of_the_row_not_on_the_loader():
    # `add encoder; add loader`: the loader (column 0) is last in the array.
    seed = [_node(1, (300, 0)), _node(2, (0, 0))]
    x, y = layout.free_spot(seed, 210)
    assert (x, y) == (300 + 210 + layout.COL_GAP, 0)


def test_free_spot_skips_a_last_node_with_unreadable_geometry():
    seed = [_node(1, (5000, 5000)), {"id": 2, "type": "A", "pos": None, "size": None}]
    x, y = layout.free_spot(seed, 210)
    assert (x, y) == (5000 + 210 + layout.COL_GAP, 5000)


def test_free_spot_far_left_outlier_at_another_height_does_not_force_a_wrap():
    seed = [_node(1, (-8000, 3000)), _node(2, (0, 0))]
    x, y = layout.free_spot(seed, 210)
    assert (x, y) == (210 + layout.COL_GAP, 0)


def test_cascade_pos_accepts_mapping_form_size():
    seed = [_node(1, (0, 0))]
    assert layout.cascade_pos({"nodes": seed}, {"0": 210, "1": 100}) == layout.cascade_pos({"nodes": seed}, [210, 100])


def test_large_unwired_batch_wraps_inside_wrap_width():
    # One row had no width bound: 20 default-size nodes became one ~5,800px ribbon.
    # The batch now wraps into a grid whose width stays inside _WRAP_W, without overlap.
    seed = [_node(1, (0, 0))]
    specs = [{"op": "add_node", "class_type": "A", "as": f"n{i}"} for i in range(20)]
    out = layout.assign_positions({"nodes": seed}, _FakeGraph(), specs)
    size = layout.estimate_size(2, 1, 2, input_labels=("i0", "i1"), output_labels=("o0",), widget_labels=("a", "b"))
    rects = [layout.occupied(s["at"], size) for s in out if s.get("op") == "add_node"]
    assert len(rects) == 20
    left = min(r[0] for r in rects)
    right = max(r[0] + r[2] for r in rects)
    assert right - left <= layout._WRAP_W
    assert len({r[1] for r in rects}) > 1  # more than one row
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]


def test_loose_nodes_in_a_wired_batch_sit_beside_the_flow_not_under_it():
    # #1225's row layout only covered fully unwired batches. In a wired batch, nodes with
    # no connect fell into depth 0 under the dataflow block; coming last, they became the
    # next turn's anchor at the column bottom and the down-and-right drift came back.
    seed = [_node(1, (0, 0))]
    specs = [
        {"op": "add_node", "class_type": "A", "as": "a"},
        {"op": "add_node", "class_type": "A", "as": "b"},
        {"op": "add_node", "class_type": "A", "as": "c"},
        {"op": "add_node", "class_type": "A", "as": "d"},
        {"op": "connect", "from": "a.o0", "to": "b.i0"},
    ]
    out = layout.assign_positions({"nodes": seed}, _FakeGraph(), specs)
    at = {s["as"]: s["at"] for s in out if s.get("op") == "add_node"}
    size = layout.estimate_size(2, 1, 2, input_labels=("i0", "i1"), output_labels=("o0",), widget_labels=("a", "b"))
    flow_right = max(at[k][0] + size[0] for k in "ab")
    assert at["c"][0] >= flow_right + layout.COL_GAP
    assert at["d"][0] > at["c"][0]
    assert at["c"][1] == at["d"][1] == at["a"][1]  # top aligned with the flow, not stacked below it


def test_loose_columns_budget_an_empty_middle_depth():
    # a -> pinned p -> b puts b at depth 2 and leaves depth 1 with no movable node. The
    # column-stride pass still reserves NODE_W for that depth, so the loose grid's width
    # budget must count it too, or the block runs past _WRAP_W.
    specs = [
        {"op": "add_node", "class_type": "A", "as": "a"},
        {"op": "add_node", "class_type": "A", "as": "p", "at": [0, 5000]},
        {"op": "add_node", "class_type": "A", "as": "b"},
    ]
    specs += [{"op": "add_node", "class_type": "A", "as": f"l{i}"} for i in range(12)]
    specs += [{"op": "connect", "from": "a.o0", "to": "p.i0"}, {"op": "connect", "from": "p.o0", "to": "b.i0"}]
    out = layout.assign_positions({"nodes": []}, _FakeGraph(), specs)
    size = layout.estimate_size(2, 1, 2, input_labels=("i0", "i1"), output_labels=("o0",), widget_labels=("a", "b"))
    xs = [s["at"][0] for s in out if s.get("op") == "add_node" and s["as"] != "p"]
    assert max(xs) + size[0] - min(xs) <= layout._WRAP_W


@pytest.mark.parametrize("loose", [1, 12])
def test_loose_nodes_wrap_below_a_flow_too_deep_to_sit_beside(loose):
    # An 8-deep chain leaves no usable room inside _WRAP_W: loose nodes used to stack in
    # one column to its right (the #1225 drift) and push the block past the wrap width.
    specs = [{"op": "add_node", "class_type": "A", "as": f"c{i}"} for i in range(8)]
    specs += [{"op": "add_node", "class_type": "A", "as": f"l{i}"} for i in range(loose)]
    specs += [{"op": "connect", "from": f"c{i}.o0", "to": f"c{i + 1}.i0"} for i in range(7)]
    out = layout.assign_positions({"nodes": []}, _FakeGraph(), specs)
    at = {s["as"]: s["at"] for s in out if s.get("op") == "add_node"}
    size = layout.estimate_size(2, 1, 2, input_labels=("i0", "i1"), output_labels=("o0",), widget_labels=("a", "b"))
    flow = [at[f"c{i}"] for i in range(8)]
    rest = [at[f"l{i}"] for i in range(loose)]
    assert min(y for _, y in rest) > max(y for _, y in flow) + size[1]  # below the flow
    assert min(x for x, _ in rest) == min(x for x, _ in flow)
    assert max(x for x, _ in rest) - min(x for x, _ in rest) + size[0] <= layout._WRAP_W
    if loose > 1:
        assert rest[1][1] == rest[0][1]  # rows, not a column
    rects = [layout.occupied(p, size) for p in at.values()]
    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            assert not layout._overlaps(a, b, margin=0)


def test_batch_wired_only_through_pinned_nodes_grids_its_movable_nodes():
    # A batch whose only connect joins two pinned nodes has no movable flow block. Its
    # movable nodes must still wrap into rows, not stack in depth 0 (the #1225 drift).
    specs = [
        {"op": "add_node", "class_type": "A", "as": "p", "at": [0, 0]},
        {"op": "add_node", "class_type": "A", "as": "q", "at": [400, 0]},
        {"op": "add_node", "class_type": "A", "as": "x"},
        {"op": "add_node", "class_type": "A", "as": "y"},
        {"op": "add_node", "class_type": "A", "as": "z"},
        {"op": "connect", "from": "p.o0", "to": "q.i0"},
    ]
    out = layout.assign_positions({"nodes": []}, _FakeGraph(), specs)
    at = {s["as"]: s["at"] for s in out if s.get("op") == "add_node"}
    assert at["x"][1] == at["y"][1] == at["z"][1]
    assert at["x"][0] < at["y"][0] < at["z"][0]


def test_pinned_only_wiring_keeps_mixed_height_grid_rows_level():
    # #1227 review: with only pinned nodes wired, grid columns stacked by their own
    # heights, so a tall first node pushed the second row's tops out of line.
    sizes = {"Tall": [270, 598], "Short": [270, 138]}

    class _NoCatalog:
        def node(self, _ct):
            return None

        def widget_order(self, _ct):
            return []

    specs = [
        {"op": "add_node", "class_type": "Short", "as": "p", "at": [0, -2000]},
        {"op": "add_node", "class_type": "Short", "as": "q", "at": [400, -2000]},
    ]
    specs += [{"op": "add_node", "class_type": "Tall" if i == 0 else "Short", "as": f"n{i}"} for i in range(9)]
    specs.append({"op": "connect", "from": "p.o0", "to": "q.i0"})
    out = layout.assign_positions({"nodes": []}, _NoCatalog(), specs, unknown_size_resolver=sizes.get)
    ys = [s["at"][1] for s in out if s.get("op") == "add_node" and s["as"].startswith("n")]
    assert len(set(ys)) == 2


def test_mixed_height_unwired_batches_keep_rows_and_wrap():
    # #1226 review: a tall node stacked its grid column independently, so the batch's last
    # node sat alone below the rest. The next batch anchored on it and started mid-grid,
    # spanning 3,280px against a 2,400px wrap width. Grid rows now share a top y.
    sizes = {"Tall": [400, 1046], "Short": [400, 216]}
    kinds = ["Short", "Short", "Tall"] + ["Short"] * 5

    class _NoCatalog:
        def node(self, _ct):
            return None

        def widget_order(self, _ct):
            return []

    wf: dict = {"nodes": [], "links": []}
    batches = []
    for tag in ("a", "b"):
        specs = [{"op": "add_node", "class_type": k, "as": f"{tag}{i}"} for i, k in enumerate(kinds)]
        out = layout.assign_positions(wf, _NoCatalog(), specs, unknown_size_resolver=sizes.get)
        for s in out:
            wf["nodes"].append({"id": len(wf["nodes"]) + 1, "pos": s["at"], "size": sizes[s["class_type"]]})
        batches.append(out)
    for out in batches:
        assert len({s["at"][1] for s in out}) == 2  # 8 nodes of width 400 -> two grid rows
        assert out[5]["at"][1] == out[7]["at"][1]  # the row under the tall node stays level
    assert batches[1][0]["at"][0] == batches[0][0]["at"][0]  # the next batch wraps to the left edge
    left = min(n["pos"][0] for n in wf["nodes"])
    right = max(n["pos"][0] + n["size"][0] for n in wf["nodes"])
    assert right - left <= layout._WRAP_W
    rects = [layout.occupied(n["pos"], n["size"]) for n in wf["nodes"]]
    assert not any(layout._overlaps(a, b, 0) for i, a in enumerate(rects) for b in rects[i + 1 :])


@pytest.mark.parametrize("flow", [2, 8], ids=["beside-flow", "below-flow"])
def test_mixed_height_loose_nodes_in_a_wired_batch_keep_rows_level(flow):
    # #1227 review: loose columns stacked by their own heights, so a tall node pushed
    # its column's next node out of line with the rest of that row.
    sizes = {"Tall": [270, 598], "Short": [270, 138]}

    class _NoCatalog:
        def node(self, _ct):
            return None

        def widget_order(self, _ct):
            return []

    specs = [{"op": "add_node", "class_type": "Short", "as": f"c{i}"} for i in range(flow)]
    specs += [{"op": "add_node", "class_type": "Tall" if i == 1 else "Short", "as": f"l{i}"} for i in range(9)]
    specs += [{"op": "connect", "from": f"c{i}.o0", "to": f"c{i + 1}.i0"} for i in range(flow - 1)]
    out = layout.assign_positions({"nodes": []}, _NoCatalog(), specs, unknown_size_resolver=sizes.get)
    ys = [s["at"][1] for s in out if s.get("op") == "add_node" and s["as"].startswith("l")]
    assert len(set(ys)) == 2


# --- dynamic-combo nodes: planner footprint == persisted footprint ------------------
# Most partner nodes pick their model with a dynamic combo. add_node sizes and persists
# such a node with the default option's sub-widgets expanded; the planner used to count
# only the selector, so it reserved 48-72px too little height and stacked the next node
# over the lower rows.


def _seedream_graph():
    import json
    from pathlib import Path

    from comfy_cli.cql.engine import Graph

    fixture = Path(__file__).parent / "fixtures" / "object_info_bytedance_seedream_v2.json"
    object_info = json.loads(fixture.read_text(encoding="utf-8"))
    object_info["ImageSink"] = {
        "input": {"required": {"images": ["IMAGE"], "more": ["IMAGE"]}},
        "output": [],
        "output_name": [],
        "name": "ImageSink",
        "display_name": "ImageSink",
        "category": "test",
        "output_node": True,
    }
    return Graph.from_object_info(object_info)


def test_planner_sizes_a_dynamic_combo_node_like_add_node_persists_it():
    from comfy_cli import workflow_ops

    graph = _seedream_graph()
    cls = "ByteDanceSeedreamNodeV2"
    assert len(graph.widget_order_default(cls)) > len(graph.widget_order(cls)), (
        "precondition: the fixture's dynamic combo expands sub-widgets on a fresh node"
    )
    _, op = workflow_ops.add_node({"nodes": [], "links": [], "last_node_id": 0, "last_link_id": 0}, graph, cls)
    persisted = op["node"]["size"]

    # Two Seedream nodes feeding one sink share depth 0, so they stack in one column.
    specs = [
        {"op": "add_node", "class_type": cls, "as": "a"},
        {"op": "add_node", "class_type": cls, "as": "b"},
        {"op": "add_node", "class_type": "ImageSink", "as": "s"},
        {"op": "connect", "from": "a.0", "to": "s.images"},
        {"op": "connect", "from": "b.0", "to": "s.more"},
    ]
    out = layout.assign_positions({"nodes": []}, graph, specs)
    a, b = out[0]["at"], out[1]["at"]
    assert a[0] == b[0], f"precondition: same-depth nodes share a column, got {a} and {b}"
    upper, lower = sorted((a, b), key=lambda p: p[1])
    gap = (lower[1] - layout.TITLE_H) - (upper[1] + persisted[1])
    assert gap >= layout.ROW_GAP, f"stacked partner nodes must clear ROW_GAP at their saved size; got {gap}px"


@pytest.mark.parametrize("flow,loose", [(3, 6), (3, 9), (4, 4), (4, 16)])
def test_wide_block_after_loose_rows_beside_a_flow_stays_inside_wrap_width(flow, loose):
    # #1244: loose columns beside a flow wrap into rows that start right of the flow. The
    # last loose row was the whole anchor row, so its left edge sat mid-graph and a wide
    # next block went beside it (or wrapped to it) and ended past _WRAP_W, even with
    # uniform heights. The wrap now measures from the leftmost row stacked above.
    sizes = {"S": [270, 138], "W": [2020, 138]}

    class _NoCatalog:
        def node(self, _ct):
            return None

        def widget_order(self, _ct):
            return []

    specs = [{"op": "add_node", "class_type": "S", "as": f"c{i}"} for i in range(flow)]
    specs += [{"op": "add_node", "class_type": "S", "as": f"l{i}"} for i in range(loose)]
    specs += [{"op": "connect", "from": f"c{i}.o0", "to": f"c{i + 1}.i0"} for i in range(flow - 1)]
    wf: dict = {"nodes": []}
    for batch in (specs, [{"op": "add_node", "class_type": "W", "as": "w"}]):
        out = layout.assign_positions(wf, _NoCatalog(), batch, unknown_size_resolver=sizes.get)
        for s in out:
            if s.get("op") == "add_node":
                wf["nodes"].append({"id": len(wf["nodes"]) + 1, "pos": s["at"], "size": sizes[s["class_type"]]})
    left = min(n["pos"][0] for n in wf["nodes"])
    right = max(n["pos"][0] + n["size"][0] for n in wf["nodes"])
    assert right - left <= layout._WRAP_W
    assert wf["nodes"][-1]["pos"][0] == left  # the wide block starts a new row at the left edge
    rects = [layout.occupied(n["pos"], n["size"]) for n in wf["nodes"]]
    assert not any(layout._overlaps(a, b, 0) for i, a in enumerate(rects) for b in rects[i + 1 :])


def test_free_spot_wraps_to_the_left_edge_of_the_rows_stacked_above():
    # Row 1: a flow node at x=0 and a loose node one column gap right of it. Row 2: one
    # loose node under the loose one. A 2020px block cannot fit beside it, so it wraps to
    # x=0, not to the loose column at x=350.
    seed = [_node(1, (0, 0), (270, 138)), _node(2, (350, 0), (270, 138)), _node(3, (350, 208), (270, 138))]
    x, _ = layout.free_spot(seed, 2020)
    assert x == 0
    # A small block still goes beside the last node.
    assert layout.free_spot(seed, 210)[0] == 350 + 270 + layout.COL_GAP


def test_free_spot_walks_up_past_a_short_node_in_a_level_row():
    # #1261 review: row 1 is a 300px-tall flow node, a 58px node and a 300px node, tops
    # level. The anchor sits under the short node, 282px below its bottom but one row gap
    # below the row's tallest node, so row 1 still counts and the wrap starts at x=0.
    seed = [
        _node(1, (0, 0), (270, 300)),
        _node(2, (350, 0), (270, 58)),
        _node(3, (700, 0), (270, 300)),
        _node(4, (350, 370), (270, 58)),
    ]
    assert layout.free_spot(seed, 2020)[0] == 0


def test_free_spot_counts_a_row_above_that_ends_just_left_of_the_anchor_row():
    # #1261 review: the row above ends one column gap left of the anchor row; it is
    # still the row above, so a 2020px block wraps to its left edge.
    seed = [_node(1, (0, 0), (270, 138)), _node(2, (350, 208), (270, 138))]
    assert layout.free_spot(seed, 2020)[0] == 0


def test_free_spot_keeps_the_anchor_row_edge_under_a_stack_already_past_the_wrap():
    # #1261 review: a hand-built stack wider than _WRAP_W must not pull a small node off
    # the anchor's row toward its far-left edge.
    seed = [
        _node(1, (-3000, 0), (270, 138)),
        *[_node(i + 2, (-3000 + 350 * (i + 1), 0), (270, 138)) for i in range(9)],
        _node(20, (500, 208), (270, 138)),
    ]
    assert layout.free_spot(seed, 210) == (500 + 270 + layout.COL_GAP, 208)


def test_free_spot_accounts_for_rows_beyond_the_first_32():
    seed = [
        _node(1, (0, 0), (270, 138)),
        *[_node(i + 2, (350, 208 * i), (270, 138)) for i in range(34)],
    ]
    assert layout.free_spot(seed, 2020) == (0, 208 * 34)


def test_free_spot_keeps_anchor_row_when_upper_row_extends_past_both_edges():
    seed = [_node(1, (-1000, 0), (4000, 138)), _node(2, (1000, 208), (270, 138))]
    assert layout.free_spot(seed, 210) == (1000 + 270 + layout.COL_GAP, 208)
