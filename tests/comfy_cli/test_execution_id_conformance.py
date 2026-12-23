"""Replays tests/data/execution_id_conformance.json through ``node_address``.

The corpus is language-neutral on purpose: the frontend and the Go doc host
address the same nodes with the same execution IDs, so each replays a verbatim
copy of this file and a grammar change here that a port does not make fails
there too. It pins the two properties a ``str.split`` cannot have — a raw id
that contains the separator stays one segment, and a spelling the document
reads two ways is refused rather than guessed.

See ``docs/adr/ADDRESSING-0025-execution-ids-are-the-node-address.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from comfy_cli import node_address

CORPUS = json.loads(
    (Path(__file__).parent.parent / "data" / "execution_id_conformance.json").read_text(encoding="utf-8")
)


def _workflow(case: dict) -> dict:
    return CORPUS["workflows"][case["workflow"]]


@pytest.mark.parametrize("case", CORPUS["cases"], ids=[c["name"] for c in CORPUS["cases"]])
def test_execution_id_conformance(case):
    workflow = _workflow(case)
    expect = case["expect"]
    if expect.get("ambiguous"):
        with pytest.raises(node_address.AmbiguousNodeAddress) as exc:
            node_address.split_node_address(workflow, case["address"])
        assert exc.value.interpretations == [list(p) for p in expect["paths"]]
        return
    if expect.get("resolves") is False:
        # No reading reaches a real node. The resolver still returns segments —
        # the downstream "no node 404 inside subgraph 70" error is the one the
        # caller should see — but nothing in the document matches them.
        segments = node_address.split_node_address(workflow, case["address"])
        assert node_address.node_address_interpretations(workflow, case["address"]) == []
        assert segments  # best-effort, never empty
        return
    segments = node_address.split_node_address(workflow, case["address"])
    assert segments == expect["segments"]
    assert node_address.format_execution_id(segments) == expect["format"]


def test_every_resolvable_case_round_trips():
    """The formatter's output is accepted by the resolver as the same path."""
    for case in CORPUS["cases"]:
        expect = case["expect"]
        if expect.get("ambiguous") or expect.get("resolves") is False:
            continue
        if case.get("round_trip") is False:
            # A workflow that holds a collision has no safe address for the
            # colliding node; the case carries its own ``note``.
            continue
        workflow = _workflow(case)
        emitted = node_address.format_execution_id(expect["segments"])
        assert node_address.split_node_address(workflow, emitted) == expect["segments"], case["name"]


def test_corpus_covers_the_required_shapes():
    """Guards the corpus itself against silently losing a required case class."""
    workflows = {case["workflow"] for case in CORPUS["cases"]}
    assert {"roots", "one_host", "nested_host", "shared_definition", "collision"} <= workflows
    assert any(case["expect"].get("ambiguous") for case in CORPUS["cases"])
    assert any(case["expect"].get("resolves") is False for case in CORPUS["cases"])
    assert any(":" in str(case["expect"].get("segments", [""])[-1]) for case in CORPUS["cases"])
