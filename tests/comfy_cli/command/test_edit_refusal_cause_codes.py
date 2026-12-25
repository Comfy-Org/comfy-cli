"""A refused connect/disconnect names its cause as a per-error record.

Agent telemetry reads ``error.details.errors[].code`` against a closed
vocabulary (``edge_type_mismatch``, ``unknown_input``, ...). A type-mismatched
connect used to raise a plain ValueError, so the envelope carried only the
umbrella ``workflow_edit_invalid`` and the trace could not say WHY a run of
refused connects failed. The umbrella code must stay ``workflow_edit_invalid``:
the agent's repeat-refusal stop keys on it.
"""

from __future__ import annotations

from test_workflow_edit import (  # type: ignore[import-not-found]
    _base_workflow,
    _convergence_base,
    _graph_with_autogrow_template,
    _run,
    _write,
    patched_graph,  # noqa: F401  (fixture)
    reset_singleton,  # noqa: F401  (autouse fixture)
)


def _causes(env: dict) -> list:
    return [row.get("code") for row in (env["error"].get("details") or {}).get("errors") or []]


def test_type_mismatched_connect_names_edge_type_mismatch(patched_graph, tmp_path, capsys):  # noqa: F811
    path = _write(tmp_path, _base_workflow())
    # LATENT output into KSampler's MODEL input.
    env = _run(["connect", str(path), "7.LATENT", "3.model"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert "type mismatch" in env["error"]["message"]
    assert _causes(env) == ["edge_type_mismatch"]


def test_connect_to_missing_input_names_unknown_input(patched_graph, tmp_path, capsys):  # noqa: F811
    path = _write(tmp_path, _base_workflow())
    env = _run(["connect", str(path), "7.LATENT", "3.no_such_input"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert _causes(env) == ["unknown_input"]


def test_disconnect_missing_input_names_unknown_input(patched_graph, tmp_path, capsys):  # noqa: F811
    path = _write(tmp_path, _base_workflow())
    env = _run(["disconnect", str(path), "3.no_such_input"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert _causes(env) == ["unknown_input"]


def test_missing_node_carries_no_cause(patched_graph, tmp_path, capsys):  # noqa: F811
    path = _write(tmp_path, _base_workflow())
    env = _run(["connect", str(path), "99.LATENT", "3.latent_image"], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert _causes(env) == []


def test_disconnect_out_of_range_index_names_unknown_input(patched_graph, tmp_path, capsys):  # noqa: F811
    path = _write(tmp_path, _base_workflow())
    env = _run(["disconnect", str(path), "3.99"], capsys)
    assert env["ok"] is False
    assert "out of range" in env["error"]["message"]
    assert _causes(env) == ["unknown_input"]


def test_apply_batch_keeps_refusal_cause(patched_graph, tmp_path, capsys):  # noqa: F811
    import json

    path = _write(tmp_path, _base_workflow())
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps([{"op": "connect", "from": "7.LATENT", "to": "3.model"}]), encoding="utf-8")
    env = _run(["apply", str(path), "--ops", str(ops)], capsys)
    assert env["ok"] is False
    assert env["error"]["code"] == "workflow_edit_invalid"
    assert _causes(env) == ["edge_type_mismatch"]


def test_index_addressed_autogrow_mismatch_names_edge_type_mismatch(monkeypatch, tmp_path, capsys):  # noqa: F811
    """Regression for the re-raise in ``_resolve_connect_target`` (workflow_ops.py,
    ``if e.cause == "edge_type_mismatch": raise``): dropping it reports unknown_input."""
    from comfy_cli.command import workflow_edit

    g = _graph_with_autogrow_template({"input": {"required": {"image0": ["IMAGE", {}]}}, "prefix": "image"})
    monkeypatch.setattr(workflow_edit, "_get_graph", lambda *a, **kw: g)
    for target in ("10.0", "10.images"):
        path = _write(tmp_path, _convergence_base())
        env = _run(["connect", str(path), "7.LATENT", target], capsys)
        assert env["ok"] is False, target
        assert _causes(env) == ["edge_type_mismatch"], target
