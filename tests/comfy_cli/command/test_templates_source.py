"""Where `comfy templates` reads the gallery from.

With an explicit target (``--where`` / ``COMFY_WHERE``) the gallery and the
per-template workflows come from that ComfyUI's own ``/templates/`` route, so a
template is never newer than the server that runs it; otherwise GitHub main.
"""

from __future__ import annotations

import pytest

from comfy_cli import where as where_module
from comfy_cli.command import templates as templates_cmd


class _Resp:
    status = 200

    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=None):
        return self._body


@pytest.fixture
def opened(monkeypatch):
    urls: list[str] = []

    def _open(req, timeout=None):
        urls.append(req.full_url)
        return _Resp(b"[]")

    monkeypatch.setattr(templates_cmd, "plain_urlopen", _open)
    return urls


@pytest.fixture(autouse=True)
def clean_routing(monkeypatch, tmp_path):
    for var in ("COMFY_WHERE", "COMFY_TEMPLATES_BASE_URL", "COMFY_CLOUD_BASE_URL", "COMFY_LOCAL_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    where_module.set_global_flag(None)
    yield
    where_module.set_global_flag(None)


def test_no_target_reads_github_main(opened):
    templates_cmd._fetch_gallery()
    templates_cmd._fetch_template_workflow("image_flux2")
    assert opened == [
        templates_cmd.GALLERY_URL,
        "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/image_flux2.json",
    ]


def test_where_cloud_reads_cloud_served_templates(opened, monkeypatch):
    monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://cloud.comfy.org")
    where_module.set_global_flag("cloud")
    templates_cmd._fetch_gallery()
    templates_cmd._fetch_template_workflow("utility_kandinsky_imagesr_2_0_upscale_image")
    assert opened == [
        "https://cloud.comfy.org/templates/index.json",
        "https://cloud.comfy.org/templates/utility_kandinsky_imagesr_2_0_upscale_image.json",
    ]


def test_comfy_where_local_reads_the_local_comfyui(opened, monkeypatch):
    monkeypatch.setenv("COMFY_WHERE", "local")
    monkeypatch.setenv("COMFY_LOCAL_URL", "127.0.0.1:8190")
    templates_cmd._fetch_gallery()
    assert opened == ["http://127.0.0.1:8190/templates/index.json"]


def test_base_url_override_wins(opened, monkeypatch):
    where_module.set_global_flag("cloud")
    monkeypatch.setenv("COMFY_TEMPLATES_BASE_URL", "https://example.test/t/")
    templates_cmd._fetch_template_workflow("a b")
    assert opened == ["https://example.test/t/a%20b.json"]


def test_deployment_target_keeps_github_main(opened):
    where_module.set_global_flag("deployment:dep-abc")
    templates_cmd._fetch_gallery()
    assert opened == [templates_cmd.GALLERY_URL]


def test_each_source_has_its_own_cache(monkeypatch):
    main_index = templates_cmd._cache_path()
    main_wf = templates_cmd._template_workflow_cache_path("x")
    where_module.set_global_flag("cloud")
    cloud_index = templates_cmd._cache_path()
    assert cloud_index != main_index
    assert templates_cmd._template_workflow_cache_path("x") != main_wf
    assert main_index.parent.name == "gallery"  # pre-existing location unchanged


def test_background_refresh_child_inherits_the_source(monkeypatch):
    seen = {}

    def _spawn(argv, **kwargs):
        seen.update(kwargs["env"])

    monkeypatch.setattr(templates_cmd, "popen_detached", _spawn)
    monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://cloud.comfy.org")
    where_module.set_global_flag("cloud")
    parent = templates_cmd._templates_source()
    assert templates_cmd._spawn_background_refresh() is True
    assert seen["COMFY_WHERE"] == "cloud"
    assert "COMFY_TEMPLATES_BASE_URL" not in seen

    # Replay the child's resolution: no global flag, only its env. It must land
    # on the same base, and its requests must carry Comfy-Usage-Source.
    from comfy_cli.http import USAGE_SOURCE_HEADERS

    where_module.set_global_flag(None)
    monkeypatch.setenv("COMFY_WHERE", seen["COMFY_WHERE"])
    monkeypatch.delenv("COMFY_TEMPLATES_BASE_URL", raising=False)
    assert templates_cmd._templates_source() == parent == ("https://cloud.comfy.org/templates", False)
    req = templates_cmd._templates_request(f"{parent[0]}/index.json", *parent)
    for name, value in USAGE_SOURCE_HEADERS.items():
        assert req.get_header(name.capitalize()) == value


def test_background_refresh_child_keeps_a_user_override(monkeypatch):
    seen = {}
    monkeypatch.setattr(templates_cmd, "popen_detached", lambda argv, **kw: seen.update(kw["env"]))
    monkeypatch.setenv("COMFY_TEMPLATES_BASE_URL", "https://mirror.example/templates/")
    where_module.set_global_flag("cloud")
    assert templates_cmd._spawn_background_refresh() is True
    assert seen["COMFY_TEMPLATES_BASE_URL"] == "https://mirror.example/templates"


def test_a_slash_only_override_is_no_override_for_the_header_gate(monkeypatch):
    """`_templates_source` and the header gate read the override the same way."""
    monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://cloud.comfy.org")
    monkeypatch.setenv("COMFY_TEMPLATES_BASE_URL", "///")
    where_module.set_global_flag("cloud")
    base, is_local = templates_cmd._templates_source()
    assert base == "https://cloud.comfy.org/templates"
    req = templates_cmd._templates_request(f"{base}/index.json", base, is_local)
    assert req.get_header("Comfy-usage-source")


def test_background_refresh_child_of_a_local_source_stays_local(monkeypatch):
    """The child must re-resolve to the local target, not to a pinned URL: a
    ``COMFY_TEMPLATES_BASE_URL`` override never gets ``COMFY_LOCAL_HEADERS``."""
    import comfy_cli.host_port as host_port

    monkeypatch.setattr(host_port, "resolve_host_port", lambda h, p: ("127.0.0.1", 8190))
    seen = {}
    monkeypatch.setattr(templates_cmd, "popen_detached", lambda argv, **kw: seen.update(kw["env"]))
    monkeypatch.setenv("COMFY_TEMPLATES_BASE_URL", "")
    where_module.set_global_flag("local")
    parent = templates_cmd._templates_source()
    assert templates_cmd._spawn_background_refresh() is True
    assert seen["COMFY_WHERE"] == "local"
    assert "COMFY_TEMPLATES_BASE_URL" not in seen

    # Replay the child's resolution: no global flag, only its env.
    where_module.set_global_flag(None)
    monkeypatch.setenv("COMFY_WHERE", seen["COMFY_WHERE"])
    monkeypatch.delenv("COMFY_TEMPLATES_BASE_URL", raising=False)
    assert templates_cmd._templates_source() == parent == ("http://127.0.0.1:8190/templates", True)


def test_where_local_honors_the_saved_background_server(opened, monkeypatch):
    import comfy_cli.host_port as host_port

    monkeypatch.setattr(host_port, "resolve_host_port", lambda h, p: ("127.0.0.1", 8190))
    where_module.set_global_flag("local")
    templates_cmd._fetch_gallery()
    assert opened == ["http://127.0.0.1:8190/templates/index.json"]


def test_background_refresh_child_keeps_github_main(monkeypatch):
    seen = {}
    monkeypatch.setattr(templates_cmd, "popen_detached", lambda argv, **kw: seen.update(kw["env"]))
    monkeypatch.setenv("COMFY_WHERE", "cloud")
    where_module.set_global_flag("deployment:dep-abc")
    assert templates_cmd._spawn_background_refresh() is True
    assert "COMFY_WHERE" not in seen and "COMFY_TEMPLATES_BASE_URL" not in seen


def test_workflow_cached_before_an_index_refresh_is_refetched(monkeypatch):
    """Rollback: the target served a newer graph, then rolled back. Once the index
    is refreshed, `check`/`ls --runnable` must evaluate what the target serves now."""
    import os
    import time

    monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://cloud.comfy.org")
    where_module.set_global_flag("cloud")
    index = templates_cmd._cache_path()
    wf = templates_cmd._template_workflow_cache_path("kandinsky")
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_bytes(b'{"nodes": [{"widgets_values": ["hann"]}]}')
    old = time.time() - 3600
    os.utime(wf, (old, old))
    index.write_bytes(b"[]")  # index refreshed after the workflow was cached
    fetched = []
    monkeypatch.setattr(
        templates_cmd,
        "_fetch_template_workflow",
        lambda name, **kw: fetched.append(name) or b'{"nodes": []}',
    )
    rows = [{"name": "kandinsky"}]
    _row, workflow = templates_cmd._template_workflow("kandinsky", rows, refresh=False)
    assert fetched == ["kandinsky"] and workflow == {"nodes": []}
    batch = templates_cmd._batch_load_workflows(["kandinsky"], refresh=False)
    assert batch["kandinsky"][0] == {"nodes": []}
