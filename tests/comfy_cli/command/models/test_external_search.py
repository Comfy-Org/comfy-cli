"""``comfy models search --source civitai|hf|external``: public models to download.

HTTP is mocked at ``external_search._fetch_json``; payload shapes follow the live
Civitai v1 and Hugging Face responses read on 2026-12-29.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from typer.testing import CliRunner

from comfy_cli.caller import Caller
from comfy_cli.command.models import external_search
from comfy_cli.command.models import search as search_cmd
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

_CIVITAI = {
    "items": [
        {
            "id": 101,
            "name": "Pixel Art XL",
            "type": "LORA",
            "nsfw": False,
            "allowCommercialUse": ["Image"],
            "stats": {"downloadCount": 5000},
            "modelVersions": [
                {
                    "baseModel": "SDXL 1.0",
                    "downloadUrl": "https://civitai.com/api/download/models/9001",
                    "trainedWords": ["pixel art"],
                    "files": [
                        {"name": "extra.safetensors", "primary": False},
                        {
                            "name": "pixel-art-xl.safetensors",
                            "primary": True,
                            "sizeKB": 1.5,
                            "hashes": {"SHA256": "AB"},
                        },
                    ],
                }
            ],
        },
        {
            "id": 102,
            "name": "Flux pixel",
            "type": "LORA",
            "nsfw": False,
            "modelVersions": [{"baseModel": "Flux.1 D", "downloadUrl": "https://civitai.com/api/download/models/9002"}],
        },
        {
            "id": 103,
            "name": "Spicy",
            "type": "LORA",
            "nsfw": True,
            "modelVersions": [{"baseModel": "SDXL 1.0", "downloadUrl": "https://civitai.com/api/download/models/9003"}],
        },
    ]
}
_HF = [
    {
        "id": "nerijs/pixel-art-xl",
        "downloads": 7000,
        "tags": ["lora", "base_model:stabilityai/stable-diffusion-xl-base-1.0", "base_model:adapter:x/y"],
        "siblings": [{"rfilename": "README.md"}, {"rfilename": "pixel art xl.safetensors"}],
    },
    {"id": "someone/nsfw-lora", "tags": ["lora", "not-for-all-audiences"], "siblings": []},
]


@pytest.fixture(autouse=True)
def _renderer():
    reset_renderer_for_testing()
    r = Renderer.resolve(
        is_stdout_tty=False, env={}, caller=Caller(kind="user", agentic=False, source_env=None), json_flag=True
    )
    r.mode = OutputMode.JSON
    set_renderer(r)
    yield
    reset_renderer_for_testing()


@pytest.fixture
def fetched(monkeypatch):
    urls: list[str] = []
    routes: dict[str, Any] = {"civitai.com": _CIVITAI, "huggingface.co": _HF}

    def _fake(url, timeout=30.0):
        urls.append(url)
        for needle, payload in routes.items():
            if needle in url:
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise AssertionError(url)

    monkeypatch.setattr(external_search, "_fetch_json", _fake)
    return urls, routes


def _run(args, capsys):
    result = CliRunner().invoke(search_cmd.app, ["search", *args], standalone_mode=False)
    out = capsys.readouterr().out or result.stdout
    return result, json.loads(out.strip().splitlines()[-1])


def test_external_returns_both_providers_and_drops_nsfw(fetched, capsys):
    urls, _ = fetched
    _, env = _run(["--source", "external", "--text", "pixel art", "--type", "lora"], capsys)
    rows = env["data"]["rows"] if "data" in env else env["rows"]
    assert [(r["source"], r["name"]) for r in rows] == [
        ("civitai", "Pixel Art XL"),
        ("civitai", "Flux pixel"),
        ("hf", "nerijs/pixel-art-xl"),
    ]
    civ = rows[0]
    assert civ["filename"] == "pixel-art-xl.safetensors"  # primary file, not the first
    assert civ["download_url"] == "https://civitai.com/api/download/models/9001"
    assert civ["base_family"] == "sdxl" and civ["needs_token"] is None
    assert (
        rows[2]["download_url"]
        == "https://huggingface.co/nerijs/pixel-art-xl/resolve/main/pixel%20art%20xl.safetensors"
    )
    assert any("types=LORA" in u and "nsfw=false" in u for u in urls)
    assert any("filter=lora" in u for u in urls)


def test_base_family_filters_across_providers(fetched, capsys):
    _, env = _run(["--source", "external", "--text", "pixel", "--base", "sdxl"], capsys)
    rows = env["data"]["rows"] if "data" in env else env["rows"]
    assert {r["base_family"] for r in rows} == {"sdxl"}
    assert {r["source"] for r in rows} == {"civitai", "hf"}


def test_one_provider_down_keeps_the_other(fetched, capsys):
    import urllib.error

    _, routes = fetched
    routes["civitai.com"] = urllib.error.URLError("down")
    _, env = _run(["--source", "external", "--text", "pixel"], capsys)
    body = env["data"] if "data" in env else env
    assert {r["source"] for r in body["rows"]} == {"hf"}
    assert "civitai" in body["source_errors"]


def test_needs_text(fetched, capsys):
    _, env = _run(["--source", "civitai"], capsys)
    assert env.get("ok") is False or "error" in env
    assert "needs --text" in json.dumps(env)


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (["--source", "dropbox", "--text", "x"], "unknown --source"),
        (["--source", "hf", "--text", "x", "--base", "sdxl1"], "unknown --base"),
    ],
)
def test_unknown_source_and_base_rejected(fetched, capsys, args, msg):
    urls, _ = fetched
    _, env = _run(args, capsys)
    assert msg in json.dumps(env)
    assert urls == []


def test_check_access_marks_gated_rows(fetched, monkeypatch, capsys):
    monkeypatch.setattr(external_search, "_head_status", lambda url, timeout=10.0: 401 if "9001" in url else 302)
    _, env = _run(["--source", "civitai", "--text", "pixel", "--check-access"], capsys)
    rows = env["data"]["rows"] if "data" in env else env["rows"]
    assert [r["needs_token"] for r in rows] == [True, False]


@pytest.mark.parametrize(
    ("raw", "family"),
    [
        ("SDXL 1.0", "sdxl"),
        ("stabilityai/stable-diffusion-xl-base-1.0", "sdxl"),
        ("Pony", "sdxl"),
        ("Flux.1 D", "flux1"),
        ("black-forest-labs/FLUX.1-dev", "flux1"),
        ("SD 1.5", "sd15"),
        ("runwayml/stable-diffusion-v1-5", "sd15"),
        ("Wan Video 2.2 T2V-A14B", "wan"),
        ("Something new", None),
        (None, None),
    ],
)
def test_base_family(raw, family):
    assert external_search.base_family(raw) == family
