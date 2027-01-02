"""``comfy models search --source civitai|hf|external``: public models to download.

HTTP is mocked at ``external_search._fetch_json``; payload shapes follow the live
Civitai v1 and Hugging Face responses read on 2026-12-29.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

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
    {
        "id": "someone/nsfw-lora",
        "tags": ["lora", "not-for-all-audiences"],
        "siblings": [{"rfilename": "nsfw.safetensors"}],
    },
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
            if urlsplit(url).hostname == needle:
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
        ("hf", "nerijs/pixel-art-xl"),  # interleaved across sources
        ("civitai", "Flux pixel"),
    ]
    civ = rows[0]
    assert civ["filename"] == "pixel-art-xl.safetensors"  # primary file, not the first
    assert civ["download_url"] == "https://civitai.com/api/download/models/9001"
    assert civ["base_family"] == "sdxl" and civ["needs_token"] is None
    assert (
        rows[1]["download_url"]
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


def test_external_source_refuses_a_named_where(fetched, capsys):
    urls, _ = fetched
    result, env = _run(["--source", "external", "--text", "x", "--where", "cloud"], capsys)
    # standalone_mode=False hands typer.Exit back as the return value.
    assert result.return_value == 2
    assert env["error"]["code"] == "invalid_argument"
    assert "drop --where" in json.dumps(env)
    assert urls == []


def test_external_source_ignores_forwarded_host_and_port(fetched, capsys):
    # comfy-mcp appends --host/--port to every target-aware subcommand when a
    # remote ComfyUI is configured; external search must still run.
    urls, _ = fetched
    _, env = _run(["--source", "civitai", "--text", "x", "--host", "10.0.0.2", "--port", "8190"], capsys)
    assert env["data"]["mode"] == "external"
    assert urls and all(urlsplit(u).hostname == "civitai.com" for u in urls)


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


def _rows(env):
    return env["data"]["rows"] if "data" in env else env["rows"]


def test_malformed_items_are_skipped_not_fatal(fetched, capsys):
    _, routes = fetched
    routes["civitai.com"] = {
        "items": [
            {"id": 1, "name": "bad", "type": ["LORA"], "modelVersions": {"x": 1}, "stats": [1], "baseModel": 3},
            {"id": 2, "name": "worse", "modelVersions": [{"baseModel": 7, "files": {"a": 1}}], "stats": "x"},
            *_CIVITAI["items"][:1],
        ]
    }
    _, env = _run(["--source", "civitai", "--text", "pixel"], capsys)
    assert [r["id"] for r in _rows(env)] == ["1", "2", "101"]


def test_non_network_provider_error_becomes_source_error(fetched, capsys):
    _, routes = fetched
    routes["civitai.com"] = RuntimeError("boom")
    _, env = _run(["--source", "external", "--text", "pixel"], capsys)
    data = env.get("data", env)
    assert "civitai" in data["source_errors"] and [r["source"] for r in data["rows"]] == ["hf"]


def test_wrong_shaped_civitai_page_is_a_provider_failure(fetched, capsys):
    _, routes = fetched
    routes["civitai.com"] = [1, 2]
    _, env = _run(["--source", "civitai", "--text", "pixel"], capsys)
    assert env["error"]["code"] == "external_search_failed"
    assert env["command"] == "models search"  # stamped although no target resolves


def test_wrong_shaped_hf_page_becomes_source_error(fetched, capsys):
    _, routes = fetched
    routes["huggingface.co"] = {"error": "x"}
    _, env = _run(["--source", "external", "--text", "pixel"], capsys)
    data = env.get("data", env)
    assert "hf" in data["source_errors"] and {r["source"] for r in data["rows"]} == {"civitai"}


def test_validation_error_carries_search_command(fetched, capsys):
    _, env = _run(["--source", "external"], capsys)
    assert env["command"] == "models search"


@pytest.mark.parametrize(
    "repo,names,want",
    [
        # FLUX.1-dev lists its VAE first.
        (
            "black-forest-labs/FLUX.1-dev",
            ["ae.safetensors", "flux1-dev.safetensors", "vae/x.safetensors"],
            "flux1-dev.safetensors",
        ),
        # Qwen-Image is diffusers-only: every weight is nested or sharded.
        ("Qwen/Qwen-Image", ["text_encoder/model-00001-of-00004.safetensors", "transformer/a.safetensors"], None),
        ("x/ckpt", ["README.md", "model-00001-of-00002.safetensors", "my-ckpt.safetensors"], "my-ckpt.safetensors"),
        ("x/only-vae", ["vae.safetensors", "sdxl_vae.safetensors"], None),
        # ``clip``/``t5`` companions need a separator; ``clipart`` is a model.
        ("x/clipart-lora", ["clipart.safetensors"], "clipart.safetensors"),
        ("x/t5-style", ["t5style.safetensors", "clip_l.safetensors", "t5xxl_fp16.safetensors"], "t5style.safetensors"),
        ("x/enc", ["clip.safetensors", "clip_g.safetensors", "t5.safetensors", "t5-base.safetensors"], None),
        # Prefixed encoders are companions too, whatever the repo name says.
        ("x/sd3", ["sd3_clip_l.safetensors", "transformer/a.safetensors"], None),
        ("org/Foo", ["model.safetensors", "foo_clip_l.safetensors"], "model.safetensors"),
        (
            "org/foo",
            ["foo_t5xxl_fp16.safetensors", "foo.text_encoder.safetensors", "foo.safetensors"],
            "foo.safetensors",
        ),
        # ...but a prefixed name that only starts like an encoder is a model.
        ("x/pixel-clipart", ["pixel_clipart.safetensors", "my-t5style.safetensors"], "pixel_clipart.safetensors"),
    ],
)
def test_hf_pick_skips_companions_and_shards(repo, names, want):
    assert external_search._pick_hf_file(names, repo) == want


def test_check_access_deadline_does_not_wait_for_a_hung_probe(monkeypatch):
    import threading
    import time

    release = threading.Event()
    monkeypatch.setattr(external_search, "_head_status", lambda url, timeout=10.0: release.wait(5) and 200)
    hits = [external_search.ExternalModelHit("civitai", "1", "a", "lora", None, None, "https://civitai.com/x", "p")]
    t0 = time.monotonic()
    external_search.check_access(hits, deadline_s=0.05)
    assert time.monotonic() - t0 < 1 and hits[0].needs_token is None
    workers = [t for t in threading.enumerate() if t is not threading.current_thread() and t.is_alive()]
    assert all(t.daemon for t in workers if t.name.startswith("Thread-"))  # cannot hold interpreter exit
    release.set()


def test_check_access_stops_queued_probes_after_deadline(monkeypatch):
    import threading
    import time

    release = threading.Event()
    calls: list[str] = []

    def head(url, timeout=10.0):
        calls.append(url)
        release.wait(5)
        return 200

    monkeypatch.setattr(external_search, "_head_status", head)
    hits = [
        external_search.ExternalModelHit("civitai", str(i), "a", "lora", None, None, f"https://civitai.com/{i}", "p")
        for i in range(external_search._PROBE_WORKERS * 3)
    ]
    external_search.check_access(hits, deadline_s=0.05)
    release.set()
    time.sleep(0.2)
    # Only the probes already in flight at the deadline ran; the queue was not drained.
    assert len(calls) <= external_search._PROBE_WORKERS


@pytest.mark.parametrize("given", ["loras", "LoRA"])
def test_type_aliases_normalize(fetched, capsys, given):
    urls, _ = fetched
    _run(["--source", "civitai", "--text", "pixel", "--type", given], capsys)
    assert "types=LORA" in urls[0]


def test_type_without_provider_filter_is_rejected(fetched, capsys):
    urls, _ = fetched
    _, env = _run(["--source", "external", "--text", "pixel", "--type", "vae"], capsys)
    assert "cannot filter on --type" in json.dumps(env) and urls == []


@pytest.mark.parametrize("given", ["checkpoint", "checkpoints"])
def test_hf_rejects_unsupported_checkpoint_filter_before_fetch(fetched, capsys, given):
    urls, _ = fetched
    _, env = _run(["--source", "hf", "--text", "pixel", "--type", given], capsys)
    assert "invalid_argument" in json.dumps(env)
    assert "--source civitai" in json.dumps(env)
    assert urls == []


def test_checkpoint_type_filters_rows_after_fetch(fetched, capsys):
    _, env = _run(["--source", "external", "--text", "pixel", "--type", "checkpoint"], capsys)
    assert _rows(env) == []


def test_limit_caps_merged_list_and_interleaves(fetched, capsys):
    _, env = _run(["--source", "external", "--text", "pixel", "--limit", "2"], capsys)
    assert [r["source"] for r in _rows(env)] == ["civitai", "hf"]


def test_negative_limit_rejected(fetched, capsys):
    urls, _ = fetched
    _, env = _run(["--source", "external", "--text", "pixel", "--limit", "-1"], capsys)
    assert "--limit must be >= 1" in json.dumps(env) and urls == []


def test_hf_picks_root_unsharded_file_and_pins_revision(fetched, capsys):
    _, routes = fetched
    routes["huggingface.co"] = [
        {
            "id": "a/diffusers",
            "sha": "abc123",
            "tags": ["lora"],
            "siblings": [{"rfilename": "text_encoder/model.safetensors"}, {"rfilename": "lora.safetensors"}],
        },
        {"id": "b/sharded", "tags": [], "siblings": [{"rfilename": "model-00001-of-00002.safetensors"}]},
        {"id": "c/nofile", "tags": ["lora"], "siblings": [{"rfilename": "README.md"}]},
    ]
    _, env = _run(["--source", "hf", "--text", "x"], capsys)
    rows = _rows(env)
    assert [r["id"] for r in rows] == ["a/diffusers"]
    assert rows[0]["download_url"] == "https://huggingface.co/a/diffusers/resolve/abc123/lora.safetensors"


@pytest.mark.parametrize(
    ("status", "want"), [(401, True), (403, True), (200, False), (302, False), (404, None), (429, None), (503, None)]
)
def test_needs_token_only_on_clear_status(status, want):
    assert external_search._needs_token(status) is want


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://civitai.com/api/download/models/1", True),
        ("https://cdn.huggingface.co/x", True),
        ("http://civitai.com/x", False),
        ("https://127.0.0.1/x", False),
        ("https://169.254.169.254/latest", False),
        ("file:///etc/passwd", False),
        ("https://evilcivitai.com/x", False),
    ],
)
def test_probe_only_provider_https_hosts(url, ok):
    assert external_search._probe_allowed(url) is ok


def test_check_access_skips_disallowed_and_survives_bad_probe(monkeypatch):
    seen = []

    def _status(url, timeout=10.0):
        seen.append(url)
        raise ValueError("bad url")

    monkeypatch.setattr(external_search, "_head_status", _status)
    hits = [
        external_search.ExternalModelHit("civitai", "1", "a", "lora", None, None, "http://127.0.0.1/x", "p"),
        external_search.ExternalModelHit("civitai", "2", "b", "lora", None, None, "https://civitai.com/x", "p"),
    ]
    external_search.check_access(hits)
    assert seen == ["https://civitai.com/x"] and [h.needs_token for h in hits] == [None, None]


def test_external_search_failed_is_registered():
    from comfy_cli import error_codes

    assert "external_search_failed" in {c.code for c in error_codes.REGISTRY}


def test_external_checkpoint_keeps_civitai_and_explains_missing_hf(fetched, capsys):
    urls, routes = fetched
    routes["civitai.com"] = {"items": [dict(_CIVITAI["items"][0], type="Checkpoint")]}
    _, env = _run(["--source", "external", "--text", "pixel", "--type", "checkpoint"], capsys)
    assert [row["source"] for row in _rows(env)] == ["civitai"]
    assert "checkpoint" in env.get("data", env)["source_errors"]["hf"]
    assert [urlsplit(url).hostname for url in urls] == ["civitai.com"]
