"""Tests for ``comfy templates`` — gallery introspection.

Uses a small in-repo fixture index.json (mirroring the real schema) so
the tests don't hit GitHub. Covers filter precedence, the JSON envelope
shape, and the not-found error code.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

import comfy_cli.http as http_mod
from comfy_cli import file_utils
from comfy_cli.caller import Caller
from comfy_cli.command import templates as templates_cmd
from comfy_cli.http import ResponseTooLarge
from comfy_cli.output.renderer import (
    OutputMode,
    Renderer,
    reset_renderer_for_testing,
    set_renderer,
)

# The genuine spawn helper, captured before the autouse stub replaces it, so the
# spawn-seam tests can exercise the real (Popen-calling) implementation.
_REAL_SPAWN_BACKGROUND_REFRESH = templates_cmd._spawn_background_refresh

FIXTURE = [
    {
        "moduleName": "default",
        "category": "GENERATION TYPE",
        "title": "Image",
        "type": "image",
        "templates": [
            {
                "name": "image_flux2",
                "title": "Flux 2 Image",
                "description": "Text-to-image using Flux 2 via the BFL API.",
                "mediaType": "image",
                "mediaSubtype": "webp",
                "tags": ["API", "Text to Image"],
                "models": ["Flux 2"],
                "logos": [{"provider": ["Black Forest Labs"]}],
                "openSource": False,
                "usage": 100,
            },
            {
                "name": "image_z_image",
                "title": "Z Image",
                "description": "Local SDXL-style text-to-image.",
                "mediaType": "image",
                "mediaSubtype": "webp",
                "tags": ["Local", "Text to Image"],
                "models": ["Z Image"],
                "logos": [{"provider": "Z"}],
                "openSource": True,
                "usage": 50,
            },
        ],
    },
    {
        "moduleName": "default",
        "category": "GENERATION TYPE",
        "title": "Video",
        "type": "video",
        "templates": [
            {
                "name": "gsc_starter_1",
                "title": "Genesis Starter",
                "description": "Image-to-video starter using Kling.",
                "mediaType": "video",
                "mediaSubtype": "mp4",
                "tags": ["API", "Image to Video"],
                "models": ["Kling 2.5"],
                "logos": [{"provider": ["Kling"]}],
                "openSource": False,
                "usage": 75,
            }
        ],
    },
]


@pytest.fixture
def gallery_file(tmp_path: Path) -> str:
    path = tmp_path / "index.json"
    path.write_text(json.dumps(FIXTURE))
    return str(path)


@pytest.fixture(autouse=True)
def reset_singleton():
    reset_renderer_for_testing()
    yield
    reset_renderer_for_testing()


@pytest.fixture(autouse=True)
def no_real_background_refresh(monkeypatch):
    """Never spawn a real detached refresher during tests (stale-while-revalidate).

    ``_spawn_background_refresh`` would otherwise fork ``python -m comfy_cli``
    on every stale-cache serve. Replace it with a counter so tests can assert it
    fired without paying a subprocess/network round-trip.
    """
    calls = {"count": 0}

    def _record():
        calls["count"] += 1
        # The real helper returns True when a refresh is running; mirror that so
        # callers exercise the "refreshing in the background" path.
        return True

    monkeypatch.setattr(templates_cmd, "_spawn_background_refresh", _record)
    return calls


def _force_json_renderer():
    """Pin the renderer to JSON so tests can read envelopes off stdout."""
    r = Renderer.resolve(
        is_stdout_tty=False,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
        json_flag=True,
    )
    r.mode = OutputMode.JSON
    set_renderer(r)
    return r


def _envelope(stdout: str) -> dict:
    """Parse the last JSON line of stdout as the envelope."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise AssertionError(f"no JSON envelope in stdout:\n{stdout}")


def test_ls_default_returns_all_three(gallery_file):
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--gallery", gallery_file])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["ok"] is True
    assert env["data"]["total_in_gallery"] == 3
    assert env["data"]["matched"] == 3


def test_ls_type_filter(gallery_file):
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--gallery", gallery_file, "--type", "video"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    names = [r["name"] for r in env["data"]["rows"]]
    assert names == ["gsc_starter_1"]


def test_ls_provider_filter_handles_both_scalar_and_array_logos(gallery_file):
    _force_json_renderer()
    runner = CliRunner()
    # 'Z' provider was set as a scalar string in the fixture
    result = runner.invoke(templates_cmd.app, ["ls", "--gallery", gallery_file, "--provider", "Z"])
    assert result.exit_code == 0
    env = _envelope(result.output)
    names = [r["name"] for r in env["data"]["rows"]]
    assert "image_z_image" in names


def test_ls_limit_applies_after_filter(gallery_file):
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(
        templates_cmd.app,
        ["ls", "--gallery", gallery_file, "--tag", "API", "--limit", "1"],
    )
    assert result.exit_code == 0
    env = _envelope(result.output)
    assert env["data"]["matched"] == 2  # API tag in both image_flux2 and gsc_starter_1
    assert env["data"]["shown"] == 1


# The gallery spells model versions without a space ("Wan2.2") while users and
# agents write them with one ("Wan 2.2").
_SEPARATOR_FIXTURE = [
    {
        "title": "Video",
        "type": "video",
        "templates": [
            {"name": "video_wan2_2_14B_t2v", "title": "Wan 2.2 Text to Video", "tags": [], "models": ["Wan2.2"]},
            {"name": "video_wan2_1_vace", "title": "Wan 2.1 VACE", "tags": [], "models": ["Wan2.1 VACE"]},
            {"name": "image_z_image_turbo", "title": "Z Image Turbo", "tags": [], "models": ["Z-Image-Turbo"]},
        ],
    }
]


def _ls_names(tmp_path: Path, *args: str) -> list[str]:
    path = tmp_path / "index.json"
    path.write_text(json.dumps(_SEPARATOR_FIXTURE))
    _force_json_renderer()
    result = CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", str(path), *args])
    assert result.exit_code == 0, result.output
    return [r["name"] for r in _envelope(result.output)["data"]["rows"]]


@pytest.mark.parametrize("query", ["Wan 2.2", "wan2.2", "WAN-2.2", "wan_2_2"])
def test_ls_model_filter_ignores_separators(tmp_path, query):
    assert _ls_names(tmp_path, "--model", query) == ["video_wan2_2_14B_t2v"]


def test_ls_model_filter_still_matches_a_plain_prefix(tmp_path):
    assert _ls_names(tmp_path, "--model", "Wan") == ["video_wan2_2_14B_t2v", "video_wan2_1_vace"]


def test_ls_name_filter_ignores_separators(tmp_path):
    """`z image` finds `image_z_image_turbo`; the name uses underscores."""
    assert _ls_names(tmp_path, "--name", "z image turbo") == ["image_z_image_turbo"]


def test_get_where_model_ignores_separators(tmp_path, monkeypatch):
    """`templates get` resolves through the same predicate, so it must agree with `ls`."""
    path = tmp_path / "index.json"
    path.write_text(json.dumps(_SEPARATOR_FIXTURE))
    monkeypatch.setattr(templates_cmd, "_fetch_template_workflow", lambda name, timeout=15.0: b'{"nodes": []}')
    _force_json_renderer()
    result = CliRunner().invoke(templates_cmd.app, ["get", "--gallery", str(path), "--where", "model=Wan 2.2"])
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"]["name"] == "video_wan2_2_14B_t2v"


# The gallery names the base model in `models` and the variant ("Lite",
# "Turbo", "ControlNet") only in the title, tags or template name. Entries are
# copied from the live gallery's shape.
_VARIANT_FIXTURE = [
    {
        "title": "Image",
        "type": "image",
        "templates": [
            {
                "name": "api_bytedance_seedream_5_0_lite_image_edit",
                "title": "Seedream 5.0 Lite: Image Edit",
                "tags": ["API", "Image Edit"],
                "models": ["Seedream 5.0"],
            },
            {
                "name": "api_bytedance_seedream_5_0_flash_t2i",
                "title": "Seedream 5.0 Flash: Text to Image",
                "tags": ["API", "Text to Image"],
                "models": ["Seedream 5.0"],
            },
            {"name": "image_krea2_turbo_t2i", "title": "Krea-2: Text to Image", "tags": [], "models": ["Krea 2"]},
            {"name": "api_krea3_t2i", "title": "Krea 3: Text to Image", "tags": ["API"], "models": ["Krea 3"]},
            {
                "name": "image_qwen_image_instantx_controlnet",
                "title": "Qwen-Image InstantX Union ControlNet",
                "tags": ["Image", "ControlNet"],
                "models": ["Qwen-Image"],
            },
            {
                "name": "image_qwen_image_2_1_t2i",
                "title": "Qwen Image 2.1: Text to Image",
                "tags": ["Text to Image"],
                "models": ["Qwen Image 2.1"],
            },
            {
                "name": "api_nano_banana_pro_t2i",
                "title": "Nano Banana Pro: Text to Image",
                "tags": ["API"],
                "models": ["Nano Banana Pro"],
            },
            {
                "name": "api_nano_banana_2_t2i",
                "title": "Nano Banana 2: Text to Image",
                "tags": ["API"],
                "models": ["Nano Banana 2"],
            },
        ],
    }
]


def _ls_variant(tmp_path: Path, model: str) -> list[str]:
    """Names `templates ls --model <model>` returns over `_VARIANT_FIXTURE`."""
    path = tmp_path / "index.json"
    path.write_text(json.dumps(_VARIANT_FIXTURE))
    _force_json_renderer()
    result = CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", str(path), "--model", model])
    assert result.exit_code == 0, result.output
    return [r["name"] for r in _envelope(result.output)["data"]["rows"]]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Seedream 5.0 Lite", ["api_bytedance_seedream_5_0_lite_image_edit"]),
        ("krea 2 turbo", ["image_krea2_turbo_t2i"]),
        ("Qwen Image ControlNet", ["image_qwen_image_instantx_controlnet"]),
    ],
)
def test_ls_model_finds_a_variant_named_outside_the_model_list(tmp_path, query, expected):
    """The base model is in `models`; the variant word is only in the title, tags or name."""
    assert _ls_variant(tmp_path, query) == expected


def test_ls_model_variant_words_must_be_whole_words(tmp_path):
    """`Nano Banana 2` must not match `nano_banana_pro_t2i` through the `2` in `t2i`."""
    assert _ls_variant(tmp_path, "Nano Banana 2") == ["api_nano_banana_2_t2i"]


def _ls_rows(tmp_path: Path, templates: list[dict], model: str) -> list[str]:
    """Names `templates ls --model <model>` returns over a one-category gallery of ``templates``."""
    path = tmp_path / "index.json"
    path.write_text(json.dumps([{"title": "Image", "type": "image", "templates": templates}]))
    _force_json_renderer()
    result = CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", str(path), "--model", model])
    assert result.exit_code == 0, result.output
    return [r["name"] for r in _envelope(result.output)["data"]["rows"]]


def test_ls_model_variant_words_come_from_one_model(tmp_path):
    """`Nano Banana Pro` must not pool "Nano Banana 2" and "Gemini-3.1-Pro" from one template."""
    templates = [
        {
            "name": "template_product_placement",
            "title": "Product Placement",
            "tags": [],
            "models": ["Gemini-3.1-Pro", "Nano Banana 2"],
        },
    ]
    assert _ls_rows(tmp_path, templates, "Nano Banana Pro") == []


def test_ls_model_a_number_in_the_template_name_is_not_a_version(tmp_path):
    """`Nano Banana 2` must not match a Nano Banana Pro template through the `2` in `photo_2`."""
    templates = [
        {
            "name": "api_from_photo_2_miniature",
            "title": "Photo to Blueprint",
            "tags": [],
            "models": ["Nano Banana Pro"],
        },
    ]
    assert _ls_rows(tmp_path, templates, "Nano Banana 2") == []


def test_ls_model_a_version_in_the_title_counts(tmp_path):
    """`2511` is not in the model name "Qwen-Image-Edit", but the title states it."""
    templates = [
        {
            "name": "image_qwen_image_edit_2511",
            "title": "Qwen Image Edit 2511 - Material Replacement",
            "tags": [],
            "models": ["Qwen-Image-Edit"],
        },
    ]
    assert _ls_rows(tmp_path, templates, "Qwen Image Edit 2511") == ["image_qwen_image_edit_2511"]


def test_ls_model_still_needs_a_word_from_the_model_list(tmp_path):
    """Words found only in titles are not a model filter: `Text Image` names no model."""
    assert _ls_variant(tmp_path, "Text Image") == []


def test_ls_model_with_a_word_no_template_has_finds_nothing(tmp_path):
    """Every word must be found: no template says `Ultra`."""
    assert _ls_variant(tmp_path, "Seedream 5.0 Ultra") == []


def test_ls_model_whole_query_inside_a_model_name_is_unchanged(tmp_path):
    """A query one model name contains still takes the plain substring path."""
    assert _ls_variant(tmp_path, "Seedream 5.0") == [
        "api_bytedance_seedream_5_0_lite_image_edit",
        "api_bytedance_seedream_5_0_flash_t2i",
    ]


def test_show_returns_full_template(gallery_file):
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["show", "--gallery", gallery_file, "image_flux2"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    tpl = env["data"]["template"]
    assert tpl["name"] == "image_flux2"
    assert tpl["title"] == "Flux 2 Image"
    assert "Black Forest Labs" in tpl["providers"]
    assert tpl["output_type"] == "image"


def test_show_unknown_template_returns_error_code(gallery_file):
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["show", "--gallery", gallery_file, "no_such_template"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["ok"] is False
    assert env["error"]["code"] == "template_not_found"


# ---------------------------------------------------------------------------
# templates fetch
# ---------------------------------------------------------------------------


def _stub_template_workflow_fetch(monkeypatch, body_or_exc):
    """Patch the GitHub workflow-JSON fetch to return a canned body (or raise)."""

    def _impl(name, timeout=15.0):
        if isinstance(body_or_exc, Exception):
            raise body_or_exc
        return body_or_exc

    monkeypatch.setattr(templates_cmd, "_fetch_template_workflow", _impl)


def test_fetch_writes_to_stdout_in_pretty_mode(gallery_file, monkeypatch, capsys):
    # Pretty mode (default); workflow JSON streams to stdout.
    reset_renderer_for_testing()
    workflow_body = json.dumps({"1": {"class_type": "KSampler", "inputs": {}}}).encode()
    _stub_template_workflow_fetch(monkeypatch, workflow_body)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2"])
    assert result.exit_code == 0, result.output
    # The workflow JSON itself was written to stdout (the user can pipe it).
    assert '"class_type": "KSampler"' in result.output


def test_fetch_with_out_writes_to_file(gallery_file, tmp_path: Path, monkeypatch, capsys):
    _force_json_renderer()
    workflow_body = json.dumps({"1": {"class_type": "KSampler", "inputs": {}}}).encode()
    _stub_template_workflow_fetch(monkeypatch, workflow_body)

    out_path = tmp_path / "out" / "wf.json"  # nested to verify parent mkdir
    runner = CliRunner()
    result = runner.invoke(
        templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2", "--out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["ok"] is True
    assert env["data"]["name"] == "image_flux2"
    assert env["data"]["node_count"] == 1
    assert out_path.exists()
    assert out_path.read_bytes() == workflow_body


def test_fetch_unknown_template_surfaces_template_not_found(gallery_file, monkeypatch, capsys):
    _force_json_renderer()
    # The fetch helper should never be called because the gallery check fails first.
    sentinel_called = {"fired": False}

    def _should_not_fire(name, timeout=15.0):
        sentinel_called["fired"] = True
        raise AssertionError("fetch was called for an unknown template")

    monkeypatch.setattr(templates_cmd, "_fetch_template_workflow", _should_not_fire)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "--gallery", gallery_file, "no_such_template"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["ok"] is False
    assert env["error"]["code"] == "template_not_found"
    assert sentinel_called["fired"] is False


def test_fetch_upstream_404_surfaces_template_fetch_failed(gallery_file, monkeypatch, capsys):
    import urllib.error

    _force_json_renderer()
    err = urllib.error.HTTPError("https://github/templates/x.json", 404, "Not Found", {}, None)
    _stub_template_workflow_fetch(monkeypatch, err)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "template_fetch_failed"


def test_fetch_non_json_upstream_surfaces_workflow_invalid(gallery_file, monkeypatch, capsys):
    _force_json_renderer()
    _stub_template_workflow_fetch(monkeypatch, b"<html>not json</html>")

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "template_workflow_invalid_json"


# ---------------------------------------------------------------------------
# templates fetch — node_count across both workflow serializations, and the
# envelope ride-along when no file was written.
# ---------------------------------------------------------------------------


UI_WORKFLOW = {
    "id": "abc-123",
    "revision": 0,
    "last_node_id": 6,
    "last_link_id": 5,
    "nodes": [{"id": i, "type": "KSampler"} for i in range(6)],
    "links": [],
    "groups": [],
    "config": {},
    "extra": {},
    "version": 0.4,
}


def test_fetch_node_count_counts_nodes_not_top_level_keys(gallery_file, tmp_path: Path, monkeypatch):
    """UI-format templates are ``{id, revision, nodes, links, …}`` — ``len(wf)``
    counted those wrapper keys and reported ~10 for every template."""
    _force_json_renderer()
    _stub_template_workflow_fetch(monkeypatch, json.dumps(UI_WORKFLOW).encode())

    out_path = tmp_path / "wf.json"
    runner = CliRunner()
    result = runner.invoke(
        templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2", "--out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert len(UI_WORKFLOW) == 10  # the number the old `len(wf)` would have reported
    assert env["data"]["node_count"] == 6


def test_fetch_node_count_still_correct_for_api_format(gallery_file, tmp_path: Path, monkeypatch):
    """API format is a bare node map, where the key count *is* the node count."""
    _force_json_renderer()
    api_workflow = {str(i): {"class_type": "KSampler", "inputs": {}} for i in range(3)}
    _stub_template_workflow_fetch(monkeypatch, json.dumps(api_workflow).encode())

    out_path = tmp_path / "wf.json"
    runner = CliRunner()
    result = runner.invoke(
        templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2", "--out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"]["node_count"] == 3


def test_fetch_rides_the_workflow_in_the_envelope_when_no_out(gallery_file, monkeypatch):
    """In JSON mode emit() owns stdout, so without the ride-along a `fetch`
    with no --out returns metadata and loses the workflow entirely."""
    _force_json_renderer()
    _stub_template_workflow_fetch(monkeypatch, json.dumps(UI_WORKFLOW).encode())

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["out"] == "stdout"
    assert env["data"]["workflow"] == UI_WORKFLOW


def test_fetch_with_out_omits_the_workflow_ride_along(gallery_file, tmp_path: Path, monkeypatch):
    """The file is the artifact; duplicating it into every envelope is bloat."""
    _force_json_renderer()
    _stub_template_workflow_fetch(monkeypatch, json.dumps(UI_WORKFLOW).encode())

    out_path = tmp_path / "wf.json"
    runner = CliRunner()
    result = runner.invoke(
        templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2", "--out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    assert "workflow" not in _envelope(result.output)["data"]


def test_fetch_empty_out_falls_back_to_stdout_not_a_black_hole(gallery_file, monkeypatch):
    """``--out ""`` writes no file; the workflow must still reach the caller.

    The two guards used to disagree — ``if out:`` (falsy → no file) versus
    ``out is None`` (False → no ride-along) — so the workflow landed nowhere.
    """
    _force_json_renderer()
    _stub_template_workflow_fetch(monkeypatch, json.dumps(UI_WORKFLOW).encode())

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "--gallery", gallery_file, "image_flux2", "--out", ""])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["out"] == "stdout"
    assert env["data"]["workflow"] == UI_WORKFLOW


# templates check — workflow-walker unit tests
# ---------------------------------------------------------------------------

# `default`-shape workflow: a top-level CheckpointLoaderSimple carries its model
# in `properties.models`.
_TOP_LEVEL_WF = {
    "nodes": [
        {
            "id": 4,
            "type": "CheckpointLoaderSimple",
            "properties": {
                "models": [
                    {
                        "name": "v1-5-pruned-emaonly.safetensors",
                        "directory": "checkpoints",
                        "url": "https://example.test/ckpt",
                    }
                ]
            },
        },
        {"id": 3, "type": "KSampler", "properties": {}},
    ]
}

# `image_z_image_turbo`-shape workflow: the ONLY model reference lives inside a
# subgraph definition, so a top-level-only walk would find nothing.
_SUBGRAPH_WF = {
    "nodes": [
        {"id": 10, "type": "sg-uuid-1", "properties": {}},
    ],
    "definitions": {
        "subgraphs": [
            {
                "id": "sg-uuid-1",
                "nodes": [
                    {
                        "id": 5,
                        "type": "UNETLoader",
                        "properties": {
                            "models": [
                                {
                                    "name": "z_image_turbo.safetensors",
                                    "directory": "diffusion_models",
                                    "url": "https://example.test/z",
                                }
                            ]
                        },
                    }
                ],
            }
        ]
    },
}


def test_collect_models_top_level():
    reqs = templates_cmd._collect_model_requirements(_TOP_LEVEL_WF)
    assert reqs == [
        {
            "name": "v1-5-pruned-emaonly.safetensors",
            "directory": "checkpoints",
            "url": "https://example.test/ckpt",
        }
    ]


def test_collect_models_subgraph_only():
    # The mandatory subgraph walk is what surfaces this — a top-level walk sees none.
    reqs = templates_cmd._collect_model_requirements(_SUBGRAPH_WF)
    assert reqs == [
        {
            "name": "z_image_turbo.safetensors",
            "directory": "diffusion_models",
            "url": "https://example.test/z",
        }
    ]


def test_collect_models_dedupes_by_directory_and_name():
    wf = {
        "nodes": [
            {"id": 1, "type": "A", "properties": {"models": [{"name": "m.ckpt", "directory": "checkpoints"}]}},
            {"id": 2, "type": "B", "properties": {"models": [{"name": "m.ckpt", "directory": "checkpoints"}]}},
            {"id": 3, "type": "C", "properties": {"models": [{"name": "m.ckpt", "directory": "loras"}]}},
        ]
    }
    reqs = templates_cmd._collect_model_requirements(wf)
    # Same (directory, name) collapses; a different directory stays distinct.
    assert len(reqs) == 2
    assert {(r["directory"], r["name"]) for r in reqs} == {("checkpoints", "m.ckpt"), ("loras", "m.ckpt")}


def test_basename_handles_subfoldered_listings():
    assert templates_cmd._basename("sdxl/model.safetensors") == "model.safetensors"
    assert templates_cmd._basename("model.safetensors") == "model.safetensors"
    assert templates_cmd._basename("a/b/c/model.safetensors") == "model.safetensors"


def test_collect_node_class_types_includes_subgraph_interior():
    types = templates_cmd._collect_node_class_types(_SUBGRAPH_WF)
    # Top-level instance UUID + the interior loader class.
    assert "UNETLoader" in types
    assert "sg-uuid-1" in types


# ---------------------------------------------------------------------------
# templates check — verdict matrix (mocked folder listings + object_info)
# ---------------------------------------------------------------------------


def _stub_folder_listing(monkeypatch, mapping_or_exc):
    """Patch the local folder listing. Pass a {folder: [names] | None} mapping
    (absent folder → None, i.e. 404) or an Exception to raise (server down)."""

    def _impl(target, folder):
        if isinstance(mapping_or_exc, Exception):
            raise mapping_or_exc
        return mapping_or_exc.get(folder)

    monkeypatch.setattr(templates_cmd, "_list_local_folder", _impl)


def _stub_object_info(monkeypatch, graph_or_exc):
    """Patch Graph.load to return a prebuilt graph, or raise (no server)."""
    from comfy_cli.cql import engine

    def _load(cls, *args, **kwargs):
        if isinstance(graph_or_exc, Exception):
            raise graph_or_exc
        return graph_or_exc

    monkeypatch.setattr(engine.Graph, "load", classmethod(_load))


def _no_local_server(monkeypatch):
    from comfy_cli.cql import engine

    _stub_object_info(monkeypatch, engine.LoadError("no local server"))


def _run_check(gallery_file, name, tmp_path, monkeypatch, extra=None):
    # Isolate the on-disk workflow cache so tests never read a stale body.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    runner = CliRunner()
    return runner.invoke(templates_cmd.app, ["check", "--gallery", gallery_file, name, *(extra or [])])


def test_check_all_models_present_is_runnable(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, json.dumps(_TOP_LEVEL_WF).encode())
    _stub_folder_listing(monkeypatch, {"checkpoints": ["v1-5-pruned-emaonly.safetensors"]})

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "runnable"
    assert env["data"]["models"]["present"] == ["v1-5-pruned-emaonly.safetensors"]
    assert env["data"]["models"]["missing"] == []
    assert env["data"]["models"]["required"] == 1


def test_check_one_missing_is_missing_models(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, json.dumps(_TOP_LEVEL_WF).encode())
    _stub_folder_listing(monkeypatch, {"checkpoints": ["something-else.safetensors"]})

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "missing-models"
    missing = env["data"]["models"]["missing"]
    assert len(missing) == 1
    # Missing entries carry the download URL so an agent can fetch them.
    assert missing[0]["url"] == "https://example.test/ckpt"
    assert missing[0]["directory"] == "checkpoints"


def test_check_404_folder_marks_missing_with_warning(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, json.dumps(_SUBGRAPH_WF).encode())
    # diffusion_models absent from the mapping → _list_local_folder returns None (404).
    _stub_folder_listing(monkeypatch, {})

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "missing-models"
    assert env["data"]["models"]["missing"][0]["name"] == "z_image_turbo.safetensors"
    assert any("diffusion_models" in w for w in env["data"]["warnings"])


def test_check_api_required_via_index_beats_present_models(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    # image_flux2 carries the "API" tag in the gallery fixture; a zero-model
    # workflow means we don't even need the server.
    _stub_template_workflow_fetch(monkeypatch, json.dumps({"nodes": []}).encode())

    result = _run_check(gallery_file, "image_flux2", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "api-required"
    assert env["data"]["api"]["dependent"] is True
    assert env["data"]["api"]["source"] == "index"


def test_check_api_required_via_object_info(gallery_file, tmp_path, monkeypatch):
    from comfy_cli.cql import engine

    _force_json_renderer()
    # A non-API-by-index template (image_z_image) whose workflow node IS an api_node
    # per object_info → the object_info tier is what flags it.
    graph = engine.Graph.from_object_info(
        {"SomeApiNode": {"input": {}, "output": [], "output_name": [], "api_node": True}}
    )
    _stub_object_info(monkeypatch, graph)
    _stub_template_workflow_fetch(monkeypatch, json.dumps({"nodes": [{"id": 1, "type": "SomeApiNode"}]}).encode())

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "api-required"
    assert env["data"]["api"]["source"] == "object_info"
    assert env["data"]["api"]["api_nodes"] == ["SomeApiNode"]


def test_check_zero_models_no_loaders_is_runnable(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    wf = {"nodes": [{"id": 1, "type": "KSampler"}, {"id": 2, "type": "SaveImage"}]}
    _stub_template_workflow_fetch(monkeypatch, json.dumps(wf).encode())

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "runnable"
    assert env["data"]["models"]["required"] == 0


def test_check_zero_models_with_loader_is_unknown(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    # A loader-ish node but no declared properties.models → we can't tell.
    wf = {"nodes": [{"id": 1, "type": "CheckpointLoaderSimple"}]}
    _stub_template_workflow_fetch(monkeypatch, json.dumps(wf).encode())

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "unknown"


def test_check_basename_match_against_subfoldered_listing(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, json.dumps(_TOP_LEVEL_WF).encode())
    # The listing returns a folder-relative path with a subdirectory; basename matching
    # must still count it as present.
    _stub_folder_listing(monkeypatch, {"checkpoints": ["subdir/v1-5-pruned-emaonly.safetensors"]})

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "runnable"
    assert env["data"]["models"]["present"] == ["v1-5-pruned-emaonly.safetensors"]


@pytest.mark.parametrize(
    "exc, code", [("url_error", "server_not_running"), (ResponseTooLarge("too big"), "model_listing_too_large")]
)
def test_check_listing_failure_surfaces_its_error_code(gallery_file, tmp_path, monkeypatch, exc, code):
    import urllib.error

    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, json.dumps(_TOP_LEVEL_WF).encode())
    _stub_folder_listing(monkeypatch, urllib.error.URLError("connection refused") if exc == "url_error" else exc)

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["ok"] is False
    assert env["error"]["code"] == code


def test_check_unknown_template_surfaces_template_not_found(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()

    def _should_not_fire(name, timeout=15.0):
        raise AssertionError("workflow fetch must not run for an unknown template")

    monkeypatch.setattr(templates_cmd, "_fetch_template_workflow", _should_not_fire)
    result = _run_check(gallery_file, "no_such_template", tmp_path, monkeypatch)
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "template_not_found"
    assert env["error"]["details"]["close_matches"] == []


def test_check_custom_nodes_surfaced_verbatim(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, json.dumps({"nodes": []}).encode())

    # Inject a requiresCustomNodes entry into the fixture on disk for this test.
    import json as _json

    cats = _json.loads(Path(gallery_file).read_text())
    cats[0]["templates"][1]["requiresCustomNodes"] = ["ComfyUI-SEEDVR2"]  # image_z_image
    Path(gallery_file).write_text(_json.dumps(cats))

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["custom_nodes_required"] == ["ComfyUI-SEEDVR2"]


# ---------------------------------------------------------------------------
# Hardening — malformed gallery / workflow inputs must not crash
# ---------------------------------------------------------------------------


def test_cache_path_never_escapes_templates_dir(monkeypatch, tmp_path):
    # A gallery entry name carrying path separators / traversal must be encoded so
    # the cache file stays strictly under gallery/templates (path-traversal guard).
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    base = tmp_path / "comfy-cli" / "gallery" / "templates"
    for evil in ["../../etc/passwd", "a/b/c", "..", "sub/dir/name"]:
        p = templates_cmd._template_workflow_cache_path(evil).resolve()
        assert base.resolve() in p.parents, f"{evil!r} escaped to {p}"


def test_iter_workflow_nodes_tolerates_non_dict_definitions():
    # A truthy non-dict `definitions` (valid JSON, e.g. a list) must not raise.
    wf = {"nodes": [{"id": 1, "type": "A"}], "definitions": ["not", "a", "dict"]}
    types = templates_cmd._collect_node_class_types(wf)
    assert types == ["A"]


def test_iter_workflow_nodes_tolerates_non_list_nodes():
    # Truthy non-list `nodes` / subgraph `nodes` must not raise TypeError.
    wf = {"nodes": "oops", "definitions": {"subgraphs": [{"nodes": 5}]}}
    assert templates_cmd._collect_model_requirements(wf) == []
    assert templates_cmd._collect_node_class_types(wf) == []


def test_collect_models_skips_empty_name_requirement():
    # A model ref with a directory but no name is unmatchable; keeping it would
    # produce a phantom empty-name "missing" model.
    wf = {"nodes": [{"id": 1, "type": "A", "properties": {"models": [{"name": "", "directory": "checkpoints"}]}}]}
    assert templates_cmd._collect_model_requirements(wf) == []


def test_as_str_list_coerces_scalar_and_junk():
    assert templates_cmd._as_str_list(["a", "b"]) == ["a", "b"]
    assert templates_cmd._as_str_list("solo") == ["solo"]  # NOT split into chars
    assert templates_cmd._as_str_list(None) == []
    assert templates_cmd._as_str_list(42) == []


def test_check_present_when_required_name_carries_subfolder(gallery_file, tmp_path, monkeypatch):
    # A model ref whose OWN name carries a subfolder (SDXL/model.safetensors) must
    # still match a basename folder listing — both sides get normalized.
    _force_json_renderer()
    _no_local_server(monkeypatch)
    wf = {
        "nodes": [
            {
                "id": 1,
                "type": "CheckpointLoaderSimple",
                "properties": {"models": [{"name": "SDXL/model.safetensors", "directory": "checkpoints"}]},
            }
        ]
    }
    _stub_template_workflow_fetch(monkeypatch, json.dumps(wf).encode())
    _stub_folder_listing(monkeypatch, {"checkpoints": ["model.safetensors"]})

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "runnable"


def test_check_api_source_stays_index_when_object_info_finds_nothing(gallery_file, tmp_path, monkeypatch):
    # image_flux2 is API-by-index. A reachable object_info scan that finds no api_node
    # must NOT overwrite the source to object_info (it wasn't the signal's origin).
    from comfy_cli.cql import engine

    _force_json_renderer()
    graph = engine.Graph.from_object_info(
        {"KSampler": {"input": {}, "output": [], "output_name": [], "api_node": False}}
    )
    _stub_object_info(monkeypatch, graph)
    _stub_template_workflow_fetch(monkeypatch, json.dumps({"nodes": [{"id": 1, "type": "KSampler"}]}).encode())

    result = _run_check(gallery_file, "image_flux2", tmp_path, monkeypatch)
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["verdict"] == "api-required"
    assert env["data"]["api"]["source"] == "index"
    assert env["data"]["api"]["api_nodes"] == []


@pytest.mark.parametrize("body", [b"\xff\xfe not valid utf-8", b"[" * 100_000], ids=["non_utf8", "deep_nesting"])
def test_check_invalid_utf8_workflow_surfaces_invalid_json(gallery_file, tmp_path, monkeypatch, body):
    # Invalid UTF-8 raises UnicodeDecodeError and deep nesting raises RecursionError,
    # neither a JSONDecodeError — both must be caught as a clean error, not crash.
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, body)

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "template_workflow_invalid_json"


@pytest.mark.parametrize("exc", [RuntimeError("template workflow fetch failed: HTTP 204"), ResponseTooLarge("big")])
def test_check_non_200_or_over_cap_workflow_surfaces_fetch_failed(gallery_file, tmp_path, monkeypatch, exc):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _stub_template_workflow_fetch(monkeypatch, exc)

    result = _run_check(gallery_file, "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "template_fetch_failed"


def test_check_wrong_shape_gallery_surfaces_gallery_load_failed(tmp_path, monkeypatch):
    _force_json_renderer()
    bad = tmp_path / "bad.json"
    bad.write_text('{"error": "rate limited"}')

    result = _run_check(str(bad), "image_z_image", tmp_path, monkeypatch)
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_load_failed"


def test_local_folder_listing_encodes_the_folder_as_one_segment(monkeypatch):
    from comfy_cli.command.models import search
    from comfy_cli.target import Target

    urls = []
    monkeypatch.setattr(search, "_http_get_json", lambda url, target: urls.append(url) or [])
    target = Target(kind="local", base_url="http://127.0.0.1:8188")
    templates_cmd._list_local_folder(target, "checkpoints#x")
    assert urls == ["http://127.0.0.1:8188/models/checkpoints%23x"]


def test_match_local_models_lists_a_folder_with_dots_inside_its_name(monkeypatch):
    _stub_folder_listing(monkeypatch, {"model..v2": ["a.safetensors"]})
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **_kw: None)
    present, missing, warnings = templates_cmd._match_local_models(
        [{"name": "a.safetensors", "directory": "model..v2", "url": ""}], {}
    )
    assert (present, missing, warnings) == (["a.safetensors"], [], [])


# ---------------------------------------------------------------------------
# Gallery cache TTL: fresh-within-TTL serves the cache, expired
# re-fetches, and a fetch failure on an expired cache falls back to stale.
# ---------------------------------------------------------------------------


@pytest.fixture
def cache_file(tmp_path: Path, monkeypatch) -> Path:
    """Point ``_cache_path`` at a tmp file seeded with the fixture index."""
    path = tmp_path / "cache" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(FIXTURE))
    monkeypatch.setattr(templates_cmd, "_cache_path", lambda: path)
    return path


def _set_mtime(path: Path, seconds_ago: float) -> None:
    """Backdate a file's mtime so the cache reads as ``seconds_ago`` old."""
    when = time.time() - seconds_ago
    os.utime(path, (when, when))


def _fetch_boom(*args, **kwargs):
    raise AssertionError("_fetch_gallery must not be called")


def test_fresh_cache_within_ttl_serves_cache_without_fetching(cache_file, monkeypatch):
    # mtime is "now" (fixture just written) → well within the 24h TTL.
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _fetch_boom)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["total_in_gallery"] == 3


def test_expired_cache_serves_stale_immediately_and_spawns_background_refresh(
    cache_file, monkeypatch, no_real_background_refresh
):
    # Backdate the cache past the TTL so a refresh is due.
    _set_mtime(cache_file, templates_cmd.GALLERY_TTL_SECONDS + 3600)

    # Stale-while-revalidate: the foreground command must NOT block on
    # a network fetch when a stale cache is present — it serves the stale copy
    # immediately and revalidates in a detached background process.
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _fetch_boom)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls"])
    assert result.exit_code == 0, result.output

    env = _envelope(result.output)
    # Served the stale 3-row fixture right away (no inline fetch — _fetch_boom
    # would have raised if it were called).
    assert env["data"]["total_in_gallery"] == 3
    # A background refresh was kicked off for the next invocation.
    assert no_real_background_refresh["count"] == 1
    # The foreground command leaves the cache untouched (the bg process rewrites
    # it), so a failed/slow revalidation can never clobber the last-good copy.
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_refresh_cache_entrypoint_keeps_cache_on_fetch_failure(cache_file, monkeypatch):
    # The detached background refresher (`templates _refresh-cache`) is spawned
    # after the foreground served stale. If its fetch fails (offline), it must
    # exit cleanly and leave the last-known-good cache untouched.
    import urllib.error

    def _boom(*args, **kwargs):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _boom)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["_refresh-cache"])
    assert result.exit_code == 0, result.output
    # The stale cache is untouched (not overwritten by a failed fetch).
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_expired_cache_fetch_failure_with_no_cache_is_fatal(tmp_path, monkeypatch):
    import urllib.error

    # No cache on disk at all → a fetch failure has nothing to fall back to.
    missing = tmp_path / "cache" / "index.json"
    monkeypatch.setattr(templates_cmd, "_cache_path", lambda: missing)

    def _boom(*args, **kwargs):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _boom)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["ok"] is False
    assert env["error"]["code"] == "gallery_load_failed"


def test_explicit_refresh_fetch_failure_is_fatal_not_stale_fallback(cache_file, monkeypatch):
    import urllib.error

    # Even with a warm cache, `--refresh` is an explicit request: a fetch
    # failure surfaces the error rather than silently serving stale.
    def _boom(*args, **kwargs):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _boom)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["ok"] is False
    assert env["error"]["code"] == "gallery_load_failed"


def test_refresh_cache_entrypoint_ignores_garbage_200(cache_file, monkeypatch):
    # A 200 with a non-JSON body (rate-limit HTML / captive portal) must NOT
    # overwrite the last-known-good cache — the background refresher validates
    # before persisting and leaves the stale cache intact on garbage.
    def _garbage(*args, **kwargs):
        return b"<html>rate limited</html>"

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _garbage)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["_refresh-cache"])
    assert result.exit_code == 0, result.output
    # The good cache was left untouched, not clobbered with the HTML garbage.
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_explicit_refresh_garbage_200_is_fatal(cache_file, monkeypatch):
    # A 200-with-garbage body under an explicit `--refresh` surfaces the decode
    # error as gallery_load_failed rather than silently serving stale.
    def _garbage(*args, **kwargs):
        return b"<html>rate limited</html>"

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _garbage)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_load_failed"
    # Good cache left intact.
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_refresh_cache_entrypoint_swallows_non_200(cache_file, monkeypatch):
    # `_fetch_gallery` raises RuntimeError on a non-200 status; the background
    # refresher must swallow it (never escape as an uncaught traceback) and keep
    # the stale cache intact.
    def _non_200(*args, **kwargs):
        raise RuntimeError("gallery fetch failed: HTTP 429")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _non_200)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["_refresh-cache"])
    assert result.exit_code == 0, result.output
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_non_200_status_under_refresh_is_fatal_not_uncaught(cache_file, monkeypatch):
    # Same RuntimeError under an explicit `--refresh` surfaces cleanly as
    # gallery_load_failed instead of crashing.
    def _non_200(*args, **kwargs):
        raise RuntimeError("gallery fetch failed: HTTP 500")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _non_200)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["ok"] is False
    assert env["error"]["code"] == "gallery_load_failed"


def test_future_mtime_clock_skew_serves_stale_and_revalidates(cache_file, monkeypatch, no_real_background_refresh):
    # A future mtime (clock skew / restored file) yields a negative age; it must
    # read as stale so the cache can't be pinned "fresh" forever. Under SWR that
    # means: served immediately (no inline fetch) and revalidated in the
    # background, rather than the future-dated cache being trusted.
    _set_mtime(cache_file, -2 * 3600)  # mtime 2h in the future

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _fetch_boom)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["total_in_gallery"] == 3
    # A background refresh was kicked off rather than the future-dated cache
    # being trusted forever.
    assert no_real_background_refresh["count"] == 1


def test_refresh_cache_entrypoint_still_persists_when_atomic_rename_used(cache_file, monkeypatch):
    # The background refresher persists a freshly fetched index via the atomic
    # `_persist_cache` path, rewriting the cache for the next invocation.
    refreshed = [
        {
            "moduleName": "default",
            "category": "GENERATION TYPE",
            "title": "Image",
            "type": "image",
            "templates": [{"name": "brand_new_template", "title": "Brand New", "tags": [], "models": [], "logos": []}],
        }
    ]

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(refreshed).encode())

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["_refresh-cache"])
    assert result.exit_code == 0, result.output
    # Cache was rewritten with the refreshed payload for the next `ls`/`show`.
    assert json.loads(cache_file.read_bytes()) == refreshed


def test_readonly_cache_dir_still_serves_fetched_data_on_refresh(cache_file, monkeypatch):
    # `--refresh` fetches synchronously; if persisting the freshly fetched index
    # fails (read-only dir / disk full), the command must still succeed on the
    # in-hand data rather than error out.
    refreshed = [
        {
            "moduleName": "default",
            "category": "GENERATION TYPE",
            "title": "Image",
            "type": "image",
            "templates": [{"name": "brand_new_template", "title": "Brand New", "tags": [], "models": [], "logos": []}],
        }
    ]

    def _boom_mkstemp(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(refreshed).encode())
    # Make the real _persist_cache's write fail (read-only dir / disk full);
    # it must swallow the error and let the command proceed on in-hand data.
    # Patched at the shared helper's own tmp-file seam so the real
    # `_persist_cache` -> `atomic_write_bytes` path is still exercised.
    monkeypatch.setattr(file_utils.tempfile, "mkstemp", _boom_mkstemp)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    names = [r["name"] for r in env["data"]["rows"]]
    assert names == ["brand_new_template"]


# ---------------------------------------------------------------------------
# Stale-while-revalidate spawn seam: the foreground serves stale and
# fires a *detached* background refresher; here we assert the spawn shape.
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch) -> Path:
    """Point ``_cache_path`` at a clean tmp dir so the debounce marker and safe
    cwd never touch (or read a stale marker from) the real user cache."""
    path = tmp_path / "gallery" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(templates_cmd, "_cache_path", lambda: path)
    return path


def test_spawn_background_refresh_is_fully_detached(monkeypatch, isolated_cache):
    # `_spawn_background_refresh` must launch a detached `comfy templates
    # _refresh-cache` — new session (POSIX) / native detach flags (Windows), stdio
    # → /dev/null — so it can outlive the parent without ever blocking it (offline:
    # the parent must not wait on the 15s fetch timeout).
    # Restore the real helper (the autouse fixture stubs it out for other tests).
    monkeypatch.setattr(templates_cmd, "_spawn_background_refresh", _REAL_SPAWN_BACKGROUND_REFRESH)
    captured = {}

    def _fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(templates_cmd.subprocess, "Popen", _fake_popen)
    assert templates_cmd._spawn_background_refresh() is True

    assert captured["argv"][-2:] == ["templates", "_refresh-cache"]
    assert captured["argv"][0] == sys.executable
    kwargs = captured["kwargs"]
    if sys.platform == "win32":
        flags = kwargs["creationflags"]
        assert flags & templates_cmd.subprocess.CREATE_NEW_PROCESS_GROUP
        assert flags & templates_cmd.subprocess.CREATE_NO_WINDOW
        assert not flags & templates_cmd.subprocess.DETACHED_PROCESS
    else:
        assert kwargs["start_new_session"] is True
    assert kwargs["stdout"] is templates_cmd.subprocess.DEVNULL
    assert kwargs["stderr"] is templates_cmd.subprocess.DEVNULL
    assert kwargs["stdin"] is templates_cmd.subprocess.DEVNULL
    # The child is anchored in our own cache dir (not the parent's cwd) and opted
    # out of telemetry so it can't race-write config.ini or import a planted
    # comfy_cli.py from an untrusted directory.
    assert kwargs["cwd"] == str(isolated_cache.parent)
    assert kwargs["env"]["COMFY_NO_TELEMETRY"] == "1"
    assert kwargs["env"]["DO_NOT_TRACK"] == "1"


def test_spawn_background_refresh_pins_child_to_a_resolved_cache_dir(monkeypatch, isolated_cache):
    """The child's cwd is already inside the cache dir (see ``_refresh_cwd``),
    so it must inherit an absolute ``COMFY_CACHE_DIR`` rather than re-resolving
    a relative one against that cwd and nesting a second tree under it."""
    monkeypatch.setattr(templates_cmd, "_spawn_background_refresh", _REAL_SPAWN_BACKGROUND_REFRESH)
    monkeypatch.setenv("COMFY_CACHE_DIR", "relative-cache-dir")
    captured = {}

    def _fake_popen(argv, **kwargs):
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(templates_cmd.subprocess, "Popen", _fake_popen)
    assert templates_cmd._spawn_background_refresh() is True

    child_cache_dir = captured["kwargs"]["env"]["COMFY_CACHE_DIR"]
    assert os.path.isabs(child_cache_dir)
    assert child_cache_dir == str(templates_cmd.cache_dir())


def test_spawn_background_refresh_swallows_spawn_failure(monkeypatch, isolated_cache):
    # If the OS can't spawn the refresher (no fork, exec denied), the foreground
    # command has already served stale — the failure must be swallowed and
    # reported as False (no refresh running), not raised.
    monkeypatch.setattr(templates_cmd, "_spawn_background_refresh", _REAL_SPAWN_BACKGROUND_REFRESH)

    def _boom_popen(*args, **kwargs):
        raise OSError("cannot fork")

    monkeypatch.setattr(templates_cmd.subprocess, "Popen", _boom_popen)
    # Must not raise, and reports failure so the caller doesn't claim a refresh started.
    assert templates_cmd._spawn_background_refresh() is False


# ---------------------------------------------------------------------------
# Wrong-shape / non-UTF-8 payload hardening: a valid-JSON-but-wrong-shape or
# non-UTF-8 200 must never poison the cache or crash the command.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("body", [b'{"error": "rate limited"}', b"null", b"1"])
def test_refresh_cache_entrypoint_ignores_wrong_shape_200(cache_file, monkeypatch, body):
    # A 200 whose body is valid JSON but not the expected array (captive-portal
    # error object, bare null/number) must NOT overwrite the last-known-good cache.
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: body)

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["_refresh-cache"])
    assert result.exit_code == 0, result.output
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_explicit_refresh_wrong_shape_200_is_fatal(cache_file, monkeypatch):
    # Under an explicit `--refresh`, a valid-JSON-but-wrong-shape body surfaces as
    # gallery_load_failed rather than silently poisoning or serving stale.
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: b'{"error": "nope"}')
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_load_failed"
    assert json.loads(cache_file.read_bytes()) == FIXTURE  # good cache intact


def test_ls_wrong_shape_stale_cache_falls_through_to_fetch(cache_file, monkeypatch, no_real_background_refresh):
    # A stale cache whose *content* is valid JSON but the wrong shape can't be
    # served — SWR must fall through to a synchronous fetch instead of handing a
    # non-list to _flatten_templates (which would raise / silently drop rows).
    cache_file.write_text(json.dumps({"error": "poisoned"}))
    _set_mtime(cache_file, templates_cmd.GALLERY_TTL_SECONDS + 3600)
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(FIXTURE).encode())
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["total_in_gallery"] == 3
    # It fetched synchronously rather than serving the poisoned cache in the background.
    assert no_real_background_refresh["count"] == 0


def test_explicit_refresh_non_utf8_body_is_fatal_not_uncaught(cache_file, monkeypatch):
    # A non-UTF-8 200 body makes json.loads raise UnicodeDecodeError — a
    # ValueError subclass that is NOT a JSONDecodeError. It must still route
    # through _GALLERY_LOAD_ERRORS as gallery_load_failed, never an uncaught crash.
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: b"\xff\xfe\x00garbage")
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_load_failed"


# ---------------------------------------------------------------------------
# Exact-name lookups (show/fetch) opt out of stale-while-revalidate so a
# freshly-added template resolves on the same call.
# ---------------------------------------------------------------------------


def test_show_stale_cache_fetches_synchronously_for_exact_name(cache_file, monkeypatch, no_real_background_refresh):
    # The stale cache lacks `brand_new_template`; `show` must fetch synchronously
    # (not serve stale + background-refresh) so a template added upstream after
    # the TTL expired resolves immediately instead of reporting not-found.
    refreshed = [
        {
            "moduleName": "default",
            "category": "GENERATION TYPE",
            "title": "Image",
            "type": "image",
            "templates": [{"name": "brand_new_template", "title": "Brand New", "tags": [], "models": [], "logos": []}],
        }
    ]
    _set_mtime(cache_file, templates_cmd.GALLERY_TTL_SECONDS + 3600)
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(refreshed).encode())
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["show", "brand_new_template"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["template"]["name"] == "brand_new_template"
    # Synchronous fetch — no detached background refresher was spawned.
    assert no_real_background_refresh["count"] == 0


def test_show_stale_cache_falls_back_to_stale_when_offline(cache_file, monkeypatch, no_real_background_refresh):
    # background_ok=False still preserves the offline safety net: when the
    # synchronous fetch fails, `show` falls back to the stale cache rather than
    # erroring, so a known template still resolves offline.
    import urllib.error

    _set_mtime(cache_file, templates_cmd.GALLERY_TTL_SECONDS + 3600)

    def _boom(*args, **kwargs):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(templates_cmd, "_fetch_gallery", _boom)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["show", "image_flux2"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert env["data"]["template"]["name"] == "image_flux2"
    assert no_real_background_refresh["count"] == 0


def test_spawn_background_refresh_debounces_rapid_calls(monkeypatch, isolated_cache):
    # Stale-while-revalidate serves the cache on *every* call past the TTL. Without
    # a debounce, an offline host would spawn a fresh detached refresher each time
    # — unbounded PID fan-out / a local DoS. The second call within the window must
    # NOT spawn again (but still reports True: a refresh is in flight).
    monkeypatch.setattr(templates_cmd, "_spawn_background_refresh", _REAL_SPAWN_BACKGROUND_REFRESH)
    spawns = {"count": 0}

    def _counting_popen(argv, **kwargs):
        spawns["count"] += 1
        return object()

    monkeypatch.setattr(templates_cmd.subprocess, "Popen", _counting_popen)

    assert templates_cmd._spawn_background_refresh() is True
    assert templates_cmd._spawn_background_refresh() is True
    assert spawns["count"] == 1  # second call debounced, no extra process

    # Once the marker ages past the debounce window, a fresh launch is due again.
    marker = templates_cmd._refresh_marker_path()
    _set_mtime(marker, templates_cmd._REFRESH_DEBOUNCE_SECONDS + 5)
    assert templates_cmd._spawn_background_refresh() is True
    assert spawns["count"] == 2


# ---------------------------------------------------------------------------
# Bounded gallery reads — a remote host must not decide how much memory we use
# ---------------------------------------------------------------------------


class _RecordingResponse:
    """Stands in for a urlopen response, recording how the body was read.

    ``read(None)`` — the unbounded form — is an outright failure here: that is
    the bug being guarded against, and a fake that quietly tolerated it would
    let the regression back in.
    """

    def __init__(self, body: bytes = b"[]", status: int = 200):
        self._body = body
        self.status = status
        self.requested: list[int] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=None):
        if n is None:
            raise AssertionError("unbounded read() — the body must be read with a cap")
        self.requested.append(n)
        return self._body[:n]


def _small_cap(monkeypatch, cap: int = 8) -> None:
    """Run the real ``read_capped`` at a tiny cap so a few bytes trip it.

    Patches the name the module under test resolves, not the primitive itself,
    so the production call path (including which exception it raises and where
    that lands) is exercised end to end without allocating 64 MiB.
    """
    monkeypatch.setattr(
        templates_cmd,
        "read_capped",
        lambda resp, url, max_bytes=cap: http_mod.read_capped(resp, url, max_bytes=max_bytes),
    )


def test_fetch_gallery_reads_with_a_cap_not_unbounded(monkeypatch):
    resp = _RecordingResponse(json.dumps(FIXTURE).encode())
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: resp)

    assert json.loads(templates_cmd._fetch_gallery()) == FIXTURE
    # One byte past the cap, so a body that exactly fills it is still complete.
    assert resp.requested == [http_mod.MAX_RESPONSE_BYTES + 1]


def test_fetch_template_workflow_reads_with_a_cap_not_unbounded(monkeypatch):
    resp = _RecordingResponse(b'{"nodes": []}')
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: resp)

    assert templates_cmd._fetch_template_workflow("image_flux2") == b'{"nodes": []}'
    assert resp.requested == [http_mod.MAX_RESPONSE_BYTES + 1]


def test_oversize_gallery_raises_rather_than_truncating(monkeypatch):
    # Refuse, don't truncate: a short body would be cached and parsed as if it
    # were the whole index.
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: _RecordingResponse(b"x" * 4096))
    _small_cap(monkeypatch)

    with pytest.raises(ResponseTooLarge):
        templates_cmd._fetch_gallery()


def test_oversize_gallery_under_refresh_is_a_clean_envelope(cache_file, monkeypatch):
    # An over-cap body is upstream misbehaviour like any other — it must land in
    # gallery_load_failed, not as an uncaught traceback.
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: _RecordingResponse(b"x" * 4096))
    _small_cap(monkeypatch)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls", "--refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_load_failed"
    # The good cache is left intact — an oversize response must not clobber it.
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_oversize_gallery_during_ttl_refresh_falls_back_to_stale(cache_file, monkeypatch):
    # Same failure on an automatic (TTL-expired) refresh degrades to the stale
    # cache, matching every other fetch failure.
    _set_mtime(cache_file, templates_cmd.GALLERY_TTL_SECONDS + 3600)
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: _RecordingResponse(b"x" * 4096))
    _small_cap(monkeypatch)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["ls"])
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"]["total_in_gallery"] == 3


def test_oversize_gallery_under_templates_refresh_is_a_clean_envelope(cache_file, monkeypatch):
    # `templates refresh` calls `_fetch_gallery` directly, so it needs the same
    # error family as `_load_gallery` — this is the call site that used to catch
    # only URLError/OSError.
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: _RecordingResponse(b"x" * 4096))
    _small_cap(monkeypatch)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_fetch_failed"
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_oversize_template_workflow_is_a_clean_envelope(gallery_file, monkeypatch):
    # The workflow fetch happens after the gallery lookup, so point the opener
    # at an oversize body and resolve the name from the local fixture index.
    monkeypatch.setattr(templates_cmd, "plain_urlopen", lambda req, timeout=None: _RecordingResponse(b"x" * 4096))
    _small_cap(monkeypatch)
    _force_json_renderer()

    runner = CliRunner()
    result = runner.invoke(templates_cmd.app, ["fetch", "image_flux2", "--gallery", gallery_file])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "template_fetch_failed"


# ---------------------------------------------------------------------------
# `templates refresh` — the standalone command persists like `_load_gallery`
# does, not with a bare write_bytes.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "body"),
    [
        ("non-JSON body", b"<html>429 Too Many Requests</html>"),
        ("valid JSON, wrong shape", b'{"error": "not a category list"}'),
        ("JSON scalar", b"7"),
    ],
)
def test_refresh_command_never_caches_an_unusable_body(cache_file, monkeypatch, label, body):
    """A 200 carrying garbage must not clobber a good cache.

    `refresh` used to `write_bytes` whatever came back, report success, and then
    break every later `templates ls` for the whole TTL — with the stale-cache
    fallback unable to help, because the cache *was* the garbage.
    """
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: body)
    _force_json_renderer()

    result = CliRunner().invoke(templates_cmd.app, ["refresh"])
    assert result.exit_code != 0, f"{label} was accepted"
    assert _envelope(result.output)["error"]["code"] == "gallery_fetch_failed"
    assert json.loads(cache_file.read_bytes()) == FIXTURE  # untouched


def test_refresh_command_reports_a_cache_write_failure(cache_file, monkeypatch):
    """Caching is the whole job of `refresh`, so a failed write is a failed run.

    (`templates ls` takes the opposite view: it already holds valid data, so a
    write failure there is deliberately non-fatal.)
    """
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(FIXTURE).encode())
    monkeypatch.setattr(templates_cmd, "_persist_cache", lambda cache, data: "Read-only file system")
    _force_json_renderer()

    result = CliRunner().invoke(templates_cmd.app, ["refresh"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "gallery_cache_write_failed"
    assert "Read-only file system" in env["error"]["message"]


def test_refresh_command_success_reports_category_count(cache_file, monkeypatch):
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(FIXTURE).encode())
    _force_json_renderer()

    result = CliRunner().invoke(templates_cmd.app, ["refresh"])
    assert result.exit_code == 0, result.output
    data = _envelope(result.output)["data"]
    assert data["categories"] == len(FIXTURE)
    assert json.loads(cache_file.read_bytes()) == FIXTURE


def test_ls_self_heals_from_a_cache_poisoned_by_an_older_build(cache_file, monkeypatch):
    """A fresh-but-unparseable cache is re-fetched, not raised on for the TTL.

    Older builds wrote before validating, so an upgraded CLI can inherit a
    poisoned index whose mtime still reads fresh.
    """
    cache_file.write_bytes(b"<html>left over from an older build</html>")
    monkeypatch.setattr(templates_cmd, "_fetch_gallery", lambda *a, **k: json.dumps(FIXTURE).encode())
    _force_json_renderer()

    result = CliRunner().invoke(templates_cmd.app, ["ls"])
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"]["total_in_gallery"] > 0
    assert json.loads(cache_file.read_bytes()) == FIXTURE  # healed on disk too


# ---------------------------------------------------------------------------
# _workflow_node_types — corrupt definitions containers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "definitions",
    [5, "definitions", ["x"], {"subgraphs": 5}, {"subgraphs": "abc"}],
    ids=["int", "str", "list", "non-list-subgraphs", "str-subgraphs"],
)
def test_workflow_node_types_tolerates_corrupt_definitions(definitions):
    """A wrong-typed ``definitions``/``subgraphs`` reads as "no definitions".

    ``or`` only replaced falsy values, so a truthy wrong-typed one reached
    ``.get``/the loop and raised. Top-level nodes are still collected.
    """
    wf = {"nodes": [{"id": 1, "type": "KSampler"}], "definitions": definitions}
    assert templates_cmd._workflow_node_types(wf) == {"KSampler"}


def test_workflow_node_types_still_reads_well_formed_subgraph_nodes():
    """Positive control: the shape checks must not cost the happy path."""
    wf = {
        "nodes": [{"id": 1, "type": "KSampler"}],
        "definitions": {"subgraphs": [{"id": "u1", "nodes": [{"id": 9, "type": "CLIPTextEncode"}]}]},
    }
    assert templates_cmd._workflow_node_types(wf) == {"KSampler", "CLIPTextEncode"}


@pytest.mark.parametrize("nodes", [5, True, "abc"], ids=["int", "bool", "str"])
def test_workflow_node_types_skips_a_subgraph_with_non_list_nodes(nodes):
    """A truthy non-list per-subgraph ``nodes`` is skipped, not iterated."""
    wf = {
        "nodes": [{"id": 1, "type": "KSampler"}],
        "definitions": {
            "subgraphs": [{"id": "bad", "nodes": nodes}, {"id": "u1", "nodes": [{"id": 9, "type": "VAEDecode"}]}]
        },
    }
    assert templates_cmd._workflow_node_types(wf) == {"KSampler", "VAEDecode"}


# ---------------------------------------------------------------------------
# templates ls --local-only / --runnable
# ---------------------------------------------------------------------------


def _count_workflow_fetches(monkeypatch, body_by_name=None, fail_names=None):
    """Stub `_fetch_template_workflow` with a call counter.

    `body_by_name` maps name -> bytes (default: a trivial zero-node workflow);
    `fail_names` are names whose fetch raises an upstream 404.
    """
    import urllib.error

    calls = {"count": 0, "names": []}
    fail_names = set(fail_names or [])

    def _impl(name, *args, **kwargs):
        calls["count"] += 1
        calls["names"].append(name)
        if name in fail_names:
            raise urllib.error.HTTPError(url="x", code=404, msg="Not Found", hdrs=None, fp=None)
        if body_by_name and name in body_by_name:
            return body_by_name[name]
        return json.dumps({"nodes": []}).encode()

    monkeypatch.setattr(templates_cmd, "_fetch_template_workflow", _impl)
    return calls


def _count_folder_listings(monkeypatch, mapping):
    """Stub `_list_local_folder` with a per-folder call counter."""
    calls = {"count": 0, "folders": []}

    def _impl(target, folder):
        calls["count"] += 1
        calls["folders"].append(folder)
        return mapping.get(folder)

    monkeypatch.setattr(templates_cmd, "_list_local_folder", _impl)
    return calls


def _run_ls(gallery_file, tmp_path, monkeypatch, extra):
    # Isolate the on-disk per-template workflow cache so tests never read/write real cache.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", gallery_file, *extra])


def test_ls_local_only_drops_api_rows_without_any_fetch(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    fetches = _count_workflow_fetches(monkeypatch)

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--local-only"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    names = [r["name"] for r in env["data"]["rows"]]
    # image_flux2 + gsc_starter_1 both carry the API tag → dropped; image_z_image stays.
    assert names == ["image_z_image"]
    # `matched` counts the flag-filter survivors, unchanged by the pre-filter.
    assert env["data"]["matched"] == 3
    assert env["data"]["shown"] == 1
    assert env["data"]["local_only"] is True
    # The two API rows removed by the pre-filter are counted separately from truncation.
    assert env["data"]["local_only_dropped"] == 2
    # Index-only pre-filter: zero network beyond the index.
    assert fetches["count"] == 0


def test_ls_runnable_implies_local_only_prefilter(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)  # object_info unavailable → index-only API tier
    fetches = _count_workflow_fetches(monkeypatch)
    _count_folder_listings(monkeypatch, {})

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert [r["name"] for r in env["data"]["rows"]] == ["image_z_image"]
    # Only the non-API survivor's workflow was fetched (API rows never reach the check).
    assert fetches["names"] == ["image_z_image"]
    row = env["data"]["rows"][0]
    assert row["verdict"] == "runnable"  # zero models, no loader node → runnable
    assert row["missing_count"] == 0
    assert env["data"]["runnable"] is True


def test_ls_runnable_cache_hit_skips_fetch(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    # Pre-seed the phase-1 per-template cache for the surviving template.
    cache_path = templates_cmd._template_workflow_cache_path("image_z_image")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(json.dumps({"nodes": []}).encode())
    fetches = _count_workflow_fetches(monkeypatch)
    _count_folder_listings(monkeypatch, {})

    result = CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", gallery_file, "--runnable"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert [r["name"] for r in env["data"]["rows"]] == ["image_z_image"]
    assert env["data"]["rows"][0]["verdict"] == "runnable"
    # Cache hit → no network fetch at all.
    assert fetches["count"] == 0


def test_ls_runnable_single_fetch_failure_degrades_to_unknown(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch, fail_names={"image_z_image"})
    _count_folder_listings(monkeypatch, {})

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    # A single template's fetch failure must NOT abort the listing.
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    row = env["data"]["rows"][0]
    assert row["name"] == "image_z_image"
    assert row["verdict"] == "unknown"
    assert row["missing_count"] == 0
    assert any("image_z_image" in w for w in env["data"]["warnings"])


def test_ls_runnable_lists_each_directory_once(tmp_path, monkeypatch):
    # Two surviving templates that BOTH reference the `checkpoints` folder: it must
    # be listed exactly once for the whole run, not once per template.
    fixture = [
        {
            "moduleName": "default",
            "category": "GEN",
            "title": "Image",
            "type": "image",
            "templates": [
                {"name": "local_a", "title": "A", "tags": ["Local"], "models": []},
                {"name": "local_b", "title": "B", "tags": ["Local"], "models": []},
            ],
        }
    ]
    gf = tmp_path / "idx.json"
    gf.write_text(json.dumps(fixture))
    _force_json_renderer()
    _no_local_server(monkeypatch)
    wf = json.dumps(_TOP_LEVEL_WF).encode()  # references checkpoints/v1-5-pruned-emaonly
    _count_workflow_fetches(monkeypatch, body_by_name={"local_a": wf, "local_b": wf})
    listings = _count_folder_listings(monkeypatch, {"checkpoints": ["v1-5-pruned-emaonly.safetensors"]})

    result = _run_ls(str(gf), tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 0, result.output
    # checkpoints listed exactly ONCE despite two templates needing it.
    assert listings["folders"] == ["checkpoints"]
    env = _envelope(result.output)
    verdicts = {r["name"]: r["verdict"] for r in env["data"]["rows"]}
    assert verdicts == {"local_a": "runnable", "local_b": "runnable"}


def test_ls_limit_applied_after_prefilter_not_before(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    fetches = _count_workflow_fetches(monkeypatch)
    # image_flux2 (API) is FIRST in the fixture. A naive pre-filter `rows[:1]` would
    # grab it and the pre-filter would then drop it → zero rows. Correct ordering
    # filters first, so the single local template survives the limit.
    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--local-only", "--limit", "1"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    assert [r["name"] for r in env["data"]["rows"]] == ["image_z_image"]
    assert fetches["count"] == 0


def test_ls_runnable_server_unreachable_is_fatal_when_models_required(gallery_file, tmp_path, monkeypatch):
    import urllib.error

    _force_json_renderer()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch, body_by_name={"image_z_image": json.dumps(_TOP_LEVEL_WF).encode()})
    # Folder listing raises (server down) — fatal, because --runnable means
    # "runnable on THIS install" and the install can't be inspected.
    _stub_folder_listing(monkeypatch, urllib.error.URLError("connection refused"))

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code != 0
    env = _envelope(result.output)
    assert env["error"]["code"] == "server_not_running"


def test_check_template_helper_is_pure_over_shared_listings():
    # _check_template intersects against a caller-provided listings map with no
    # network of its own — the batching contract ls --runnable relies on.
    row = {"name": "image_z_image", "title": "Z", "tags": ["Local"], "requires_custom_nodes": []}
    listings = {"checkpoints": ["v1-5-pruned-emaonly.safetensors"]}
    res = templates_cmd._check_template(row, _TOP_LEVEL_WF, listings)
    assert res["verdict"] == "runnable"
    assert res["models"]["present"] == ["v1-5-pruned-emaonly.safetensors"]

    # A 404/absent folder (None in the map) → missing, with a warning, no raise.
    res_missing = templates_cmd._check_template(row, _TOP_LEVEL_WF, {"checkpoints": None})
    assert res_missing["verdict"] == "missing-models"
    assert res_missing["models"]["missing"][0]["name"] == "v1-5-pruned-emaonly.safetensors"
    assert any("checkpoints" in w for w in res_missing["warnings"])


def test_ls_local_only_dropped_distinguishes_prefilter_from_limit(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _count_workflow_fetches(monkeypatch)
    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--local-only", "--limit", "0"])
    assert result.exit_code == 0, result.output
    data = _envelope(result.output)["data"]
    assert (data["matched"], data["local_only_dropped"], data["shown"]) == (3, 2, 0)


def test_ls_without_new_flags_omits_local_only_dropped(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    result = _run_ls(gallery_file, tmp_path, monkeypatch, [])
    assert result.exit_code == 0, result.output
    assert "local_only_dropped" not in _envelope(result.output)["data"]


def test_ls_runnable_deeply_nested_cached_workflow_does_not_abort(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cache_path = templates_cmd._template_workflow_cache_path("image_z_image")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    depth = 100_000
    cache_path.write_bytes(b'{"a":' + b"[" * depth + b"]" * depth + b"}")
    # Re-fetch also returns over-deep JSON, so the row must degrade to `unknown`.
    deep = b'{"a":' + b"[" * depth + b"]" * depth + b"}"
    fetches = _count_workflow_fetches(monkeypatch, body_by_name={"image_z_image": deep})
    _count_folder_listings(monkeypatch, {})

    result = CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", gallery_file, "--runnable"])
    assert result.exit_code == 0, result.output
    env = _envelope(result.output)
    # The RecursionError cache entry is a miss (re-fetched), never a listing abort.
    assert fetches["names"] == ["image_z_image"]
    assert env["data"]["rows"][0]["verdict"] == "unknown"
    assert any("image_z_image" in w for w in env["data"]["warnings"])


def test_ls_runnable_oversized_folder_listing_is_structured_error(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch, body_by_name={"image_z_image": json.dumps(_TOP_LEVEL_WF).encode()})
    _stub_folder_listing(monkeypatch, ResponseTooLarge("too big"))

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 1
    assert _envelope(result.output)["error"]["code"] == "model_listing_too_large"


@pytest.mark.parametrize(
    "directory, listed, valid",
    [("model..v2", True, True), (".", False, False), ("..", False, False), ("a/b", False, False)],
)
def test_batch_folder_checks_use_shared_validator(monkeypatch, directory, listed, valid):
    calls = _count_folder_listings(monkeypatch, {directory: ["m.safetensors"]})
    listings = templates_cmd._list_model_folders(None, [directory])
    assert (directory in listings) is listed
    assert calls["folders"] == ([directory] if listed else [])

    row = {"name": "x", "title": "X", "tags": ["Local"], "requires_custom_nodes": []}
    wf = {"nodes": [], "models": [{"name": "m.safetensors", "directory": directory}]}
    monkeypatch.setattr(
        templates_cmd, "_collect_model_requirements", lambda _wf: [{"name": "m.safetensors", "directory": directory}]
    )
    res = templates_cmd._check_template(row, wf, listings)
    assert (res["models"]["present"] == ["m.safetensors"]) is valid
    assert any("isn't a valid model folder" in w for w in res["warnings"]) is (not valid)


def test_ls_runnable_unparseable_cache_entry_is_refetched(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cache_path = templates_cmd._template_workflow_cache_path("image_z_image")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(b"{truncated")
    fetches = _count_workflow_fetches(monkeypatch)
    _count_folder_listings(monkeypatch, {})

    result = CliRunner().invoke(templates_cmd.app, ["ls", "--gallery", gallery_file, "--runnable"])
    assert result.exit_code == 0, result.output
    assert fetches["names"] == ["image_z_image"]
    assert _envelope(result.output)["data"]["rows"][0]["verdict"] == "runnable"
    assert json.loads(cache_path.read_bytes()) == {"nodes": []}


def test_ls_runnable_unparseable_fetched_body_is_not_cached(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch, body_by_name={"image_z_image": b"<html>oops</html>"})
    _count_folder_listings(monkeypatch, {})

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"]["rows"][0]["verdict"] == "unknown"
    assert not templates_cmd._template_workflow_cache_path("image_z_image").exists()


@pytest.mark.parametrize("body", [b"{}", b'{"error": "rate limited"}', b'{"nodes": [], "n": ' + b"9" * 5000 + b"}"])
def test_ls_runnable_non_workflow_body_is_unknown_not_runnable(gallery_file, tmp_path, monkeypatch, body):
    # An error payload / nodes-less object must not check as a zero-node `runnable`,
    # and an over-long int literal (a plain ValueError) must not escape as a traceback.
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch, body_by_name={"image_z_image": body})
    _count_folder_listings(monkeypatch, {})

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 0, result.output
    assert _envelope(result.output)["data"]["rows"][0]["verdict"] == "unknown"
    assert not templates_cmd._template_workflow_cache_path("image_z_image").exists()


def test_ls_runnable_warns_when_object_info_unavailable(gallery_file, tmp_path, monkeypatch):
    _force_json_renderer()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch)
    _count_folder_listings(monkeypatch, {})

    result = _run_ls(gallery_file, tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 0, result.output
    data = _envelope(result.output)["data"]
    assert any("object_info unavailable" in w for w in data["warnings"])
    assert data["rows"][0]["verdict"] == "runnable"


def test_ls_runnable_folder_http_error_degrades_that_folder_and_dedupes_warning(tmp_path, monkeypatch):
    import urllib.error

    fixture = [
        {
            "moduleName": "default",
            "category": "GEN",
            "title": "Image",
            "type": "image",
            "templates": [
                {"name": "local_a", "title": "A", "tags": ["Local"], "models": []},
                {"name": "local_b", "title": "B", "tags": ["Local"], "models": []},
            ],
        }
    ]
    gf = tmp_path / "idx.json"
    gf.write_text(json.dumps(fixture))
    _force_json_renderer()
    _no_local_server(monkeypatch)
    wf = json.dumps(_TOP_LEVEL_WF).encode()
    _count_workflow_fetches(monkeypatch, body_by_name={"local_a": wf, "local_b": wf})
    _stub_folder_listing(monkeypatch, urllib.error.HTTPError("http://x", 500, "boom", {}, None))

    result = _run_ls(str(gf), tmp_path, monkeypatch, ["--runnable"])
    # A non-404 HTTP error means the server answered: one folder degrades, the run continues.
    assert result.exit_code == 0, result.output
    data = _envelope(result.output)["data"]
    assert {r["name"]: r["verdict"] for r in data["rows"]} == {"local_a": "missing-models", "local_b": "missing-models"}
    assert sum("HTTP 500" in w for w in data["warnings"]) == 1
    # Both templates share the folder; its per-template warning is reported once.
    assert sum("not found on the local server" in w for w in data["warnings"]) == 1


def test_ls_runnable_pretty_table_escapes_gallery_markup(tmp_path, monkeypatch):
    fixture = [
        {
            "moduleName": "default",
            "category": "GEN",
            "title": "Image",
            "type": "image",
            "templates": [{"name": "local_a", "title": "Bad [/bold] title", "tags": ["Local"], "models": []}],
        }
    ]
    gf = tmp_path / "idx.json"
    gf.write_text(json.dumps(fixture))
    reset_renderer_for_testing()
    _no_local_server(monkeypatch)
    _count_workflow_fetches(monkeypatch)
    _count_folder_listings(monkeypatch, {})

    result = _run_ls(str(gf), tmp_path, monkeypatch, ["--runnable"])
    assert result.exit_code == 0, result.output
    assert "Bad [/bold] title" in result.output
