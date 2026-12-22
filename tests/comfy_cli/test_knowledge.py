"""Tests for the comfy-knowledge bundle loader and the ``comfy knowledge`` verbs.

Contract under test:
  * load order: ``COMFY_KNOWLEDGE_FILE`` (authoritative, never cached) >
    fresh cache > fetch (``COMFY_KNOWLEDGE_URL``, else the cloud default) >
    stale cache > nothing.
  * a broken or missing bundle returns ``None``; nothing here raises.
  * manifest ``schema_version`` and ``sha256`` reject a mismatched bundle.
  * the index is a tolerant reader: unknown keys/fields are ignored.
  * the three verbs emit one ``envelope/1`` line whose ``data`` validates
    against ``comfy_cli/schemas/knowledge.json``.

Network is never touched: an autouse fixture replaces ``knowledge._http_get``
with a guard that fails the test if reached.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli import knowledge
from comfy_cli.caller import Caller
from comfy_cli.command import knowledge as knowledge_cmd
from comfy_cli.http import ResponseTooLarge
from comfy_cli.output.renderer import OutputMode, Renderer, set_renderer

FIXTURES = Path(__file__).parent / "fixtures" / "knowledge"
FIXTURE_KNOWLEDGE = FIXTURES / "knowledge.json"
FIXTURE_MANIFEST = FIXTURES / "manifest.json"
SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "comfy_cli" / "schemas" / "knowledge.json").read_text())

_REAL_HTTP_GET = knowledge._http_get


def _network_guard(url: str) -> bytes:
    raise AssertionError(f"network touched: {url}")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    for var in (knowledge.ENV_FILE, knowledge.ENV_URL, knowledge.ENV_TTL):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(knowledge, "_http_get", _network_guard)
    knowledge._reset_for_testing()
    yield
    knowledge._reset_for_testing()


def _env_bundle(tmp_path: Path, monkeypatch, *, manifest: dict | None | str = "fixture") -> Path:
    """Copy the fixture to a tmp dir and point COMFY_KNOWLEDGE_FILE at it.

    ``manifest``: ``"fixture"`` copies the real one, ``None`` writes none,
    a dict writes that dict as the sibling manifest.
    """
    d = tmp_path / "env"
    d.mkdir()
    shutil.copy(FIXTURE_KNOWLEDGE, d / "knowledge.json")
    if manifest == "fixture":
        shutil.copy(FIXTURE_MANIFEST, d / "manifest.json")
    elif manifest is not None:
        (d / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv(knowledge.ENV_FILE, str(d / "knowledge.json"))
    return d / "knowledge.json"


def _seed_cache(age_seconds: float = 0.0) -> tuple[Path, Path]:
    k_path, m_path = knowledge.cache_paths()
    k_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURE_KNOWLEDGE, k_path)
    shutil.copy(FIXTURE_MANIFEST, m_path)
    if age_seconds:
        stamp = time.time() - age_seconds
        os.utime(k_path, (stamp, stamp))
    return k_path, m_path


def _fake_http(monkeypatch, *, knowledge_bytes: bytes | None = None, manifest_bytes: bytes | None = None):
    """Install a fake ``_http_get``; records calls. ``None`` for either body means raise."""
    calls: list[str] = []

    def fake(url: str) -> bytes:
        calls.append(url)
        body = manifest_bytes if url.endswith("manifest.json") else knowledge_bytes
        if body is None:
            raise RuntimeError(f"fake fetch failure: {url}")
        return body

    monkeypatch.setattr(knowledge, "_http_get", fake)
    return calls


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------


class TestLoadOrder:
    def test_env_file_loads_and_never_fetches(self, tmp_path, monkeypatch):
        path = _env_bundle(tmp_path, monkeypatch)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        b = knowledge.load_bundle()
        assert b is not None
        assert b.source == "env"
        assert b.stale is False
        assert b.path == str(path)
        assert b.version == "0.1.0-fixture"
        assert knowledge.last_reason() is None
        assert not knowledge.cache_paths()[0].exists()

    def test_env_file_missing_returns_none_without_fallthrough(self, tmp_path, monkeypatch):
        _seed_cache()
        monkeypatch.setenv(knowledge.ENV_FILE, str(tmp_path / "nope.json"))
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        assert knowledge.load_bundle() is None
        assert knowledge.last_reason() == knowledge.REASON_ENV_FILE

    def test_env_file_rejected_by_manifest_schema_version(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch, manifest={"schema_version": 2, "version": "9"})
        assert knowledge.load_bundle() is None
        assert knowledge.last_reason() == knowledge.REASON_ENV_FILE

    def test_env_file_rejected_by_manifest_sha(self, tmp_path, monkeypatch):
        bad = {"schema_version": 1, "version": "x", "files": {"knowledge.json": {"sha256": "00" * 32}}}
        _env_bundle(tmp_path, monkeypatch, manifest=bad)
        assert knowledge.load_bundle() is None

    def test_env_file_without_manifest_loads_as_unknown_version(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch, manifest=None)
        b = knowledge.load_bundle()
        assert b is not None
        assert b.version == "unknown"

    def test_manifest_without_sha_is_tolerated(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch, manifest={"schema_version": 1, "version": "1.2.3", "files": {}})
        b = knowledge.load_bundle()
        assert b is not None
        assert b.version == "1.2.3"

    def test_unparseable_manifest_is_treated_as_absent(self, tmp_path, monkeypatch):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        (path.parent / "manifest.json").write_text("not json {")
        b = knowledge.load_bundle()
        assert b is not None
        assert b.version == "unknown"

    def test_bundle_with_a_non_finite_constant_is_rejected(self, tmp_path, monkeypatch):
        p = tmp_path / "k.json"
        p.write_text('{"models": {"a": {"id": "a", "score": NaN}}}')
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        assert knowledge.load_bundle() is None
        knowledge._reset_for_testing()
        p.write_text('{"models": {"a": {"id": "a", "score": 1e400}}}')
        assert knowledge.load_bundle() is None

    def test_env_file_not_a_bundle_returns_none(self, tmp_path, monkeypatch):
        p = tmp_path / "k.json"
        p.write_text(json.dumps({"hello": "world"}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        assert knowledge.load_bundle() is None
        p.write_text("[1, 2]")
        knowledge._reset_for_testing()
        assert knowledge.load_bundle() is None

    def test_fresh_cache_serves_without_fetch(self, monkeypatch):
        _seed_cache()
        assert knowledge.load_bundle().source == "cache"
        knowledge._reset_for_testing()
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        b = knowledge.load_bundle()
        assert b.source == "cache"
        assert b.stale is False

    def test_expired_cache_fetches_and_rewrites_cache(self, monkeypatch):
        k_path, m_path = _seed_cache(age_seconds=2 * 24 * 3600)
        m_path.unlink()
        manifest_bytes = FIXTURE_MANIFEST.read_bytes()
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=manifest_bytes)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/k/knowledge.json")
        b = knowledge.load_bundle()
        assert b.source == "fetch"
        assert b.stale is False
        assert calls == ["https://example.com/k/knowledge.json", "https://example.com/k/manifest.json"]
        assert time.time() - k_path.stat().st_mtime < 60
        assert m_path.read_bytes() == manifest_bytes

    def test_fetch_without_manifest_drops_stale_cached_manifest(self, monkeypatch):
        _k_path, m_path = _seed_cache(age_seconds=2 * 24 * 3600)
        _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        b = knowledge.load_bundle()
        assert b.source == "fetch"
        assert b.version == "unknown"
        assert not m_path.exists()

    def test_expired_cache_with_failed_fetch_serves_stale(self, monkeypatch):
        _seed_cache(age_seconds=2 * 24 * 3600)
        _fake_http(monkeypatch, knowledge_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        b = knowledge.load_bundle()
        assert b.source == "stale-cache"
        assert b.stale is True

    def test_fetch_rejecting_validation_falls_back_to_stale(self, monkeypatch):
        _seed_cache(age_seconds=2 * 24 * 3600)
        _fake_http(monkeypatch, knowledge_bytes=b'{"models": []}', manifest_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        assert knowledge.load_bundle().source == "stale-cache"

    def test_no_cache_and_no_url_fetches_the_default_and_reports_signed_out(self, monkeypatch):
        calls = _fake_http(monkeypatch, knowledge_bytes=None)
        assert knowledge.load_bundle() is None
        assert knowledge.last_reason() == knowledge.REASON_SIGNED_OUT
        assert calls == [knowledge.default_url()]

    def test_no_cache_failed_fetch_is_none(self, monkeypatch):
        _fake_http(monkeypatch, knowledge_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        assert knowledge.load_bundle() is None
        assert knowledge.last_reason() == knowledge.REASON_FETCH_FAILED

    def test_default_url_follows_the_cloud_base_url(self, monkeypatch):
        monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://staging.example/")
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=None)
        assert knowledge.load_bundle().source == "fetch"
        assert calls == [
            "https://staging.example/api/knowledge/knowledge.json",
            "https://staging.example/api/knowledge/manifest.json",
        ]

    def test_explicit_url_overrides_the_default(self, monkeypatch):
        monkeypatch.setenv("COMFY_CLOUD_BASE_URL", "https://staging.example")
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/k/knowledge.json")
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=None)
        assert knowledge.load_bundle().source == "fetch"
        assert calls == ["https://example.com/k/knowledge.json", "https://example.com/k/manifest.json"]

    def test_env_file_skips_the_default_fetch(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch)
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes())
        assert knowledge.load_bundle().source == "env"
        assert calls == []

    def test_unsafe_url_is_a_fetch_failure(self, monkeypatch):
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes())
        monkeypatch.setenv(knowledge.ENV_URL, "http://example.com/knowledge.json")
        assert knowledge.load_bundle() is None
        assert calls == []

    def test_ttl_zero_always_fetches(self, monkeypatch):
        _seed_cache()
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        monkeypatch.setenv(knowledge.ENV_TTL, "0")
        assert knowledge.load_bundle().source == "fetch"
        assert len(calls) == 2

    def test_ttl_env_parsing(self, monkeypatch):
        assert knowledge.ttl_seconds() == knowledge.DEFAULT_TTL_SECONDS
        monkeypatch.setenv(knowledge.ENV_TTL, "  ")
        assert knowledge.ttl_seconds() == knowledge.DEFAULT_TTL_SECONDS
        monkeypatch.setenv(knowledge.ENV_TTL, "abc")
        assert knowledge.ttl_seconds() == knowledge.DEFAULT_TTL_SECONDS
        monkeypatch.setenv(knowledge.ENV_TTL, "-5")
        assert knowledge.ttl_seconds() == 0.0
        monkeypatch.setenv(knowledge.ENV_TTL, "90")
        assert knowledge.ttl_seconds() == 90.0
        for raw in ("nan", "inf", "-inf", "1e400"):
            monkeypatch.setenv(knowledge.ENV_TTL, raw)
            assert knowledge.ttl_seconds() == knowledge.DEFAULT_TTL_SECONDS

    def test_force_fetch_without_a_fetch_keeps_fresh_cache_unstale(self, monkeypatch):
        _seed_cache()
        b = knowledge.load_bundle(force_fetch=True)
        assert b.source == "cache"
        assert b.stale is False
        knowledge._reset_for_testing()
        _fake_http(monkeypatch, knowledge_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        b = knowledge.load_bundle(force_fetch=True)
        assert b.source == "cache"
        assert b.stale is False

    def test_cache_survives_failed_manifest_write(self, monkeypatch):
        _k_path, m_path = _seed_cache(age_seconds=2 * 24 * 3600)
        new_raw = FIXTURE_KNOWLEDGE.read_bytes() + b"\n"
        manifest = json.loads(FIXTURE_MANIFEST.read_text())
        manifest["files"]["knowledge.json"]["sha256"] = hashlib.sha256(new_raw).hexdigest()
        _fake_http(monkeypatch, knowledge_bytes=new_raw, manifest_bytes=json.dumps(manifest).encode())
        real_write = knowledge.atomic_write_bytes

        def flaky_write(path, data, **kw):
            if path.name == "manifest.json":
                raise OSError("disk full")
            real_write(path, data, **kw)

        monkeypatch.setattr(knowledge, "atomic_write_bytes", flaky_write)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        assert knowledge.load_bundle().source == "fetch"
        assert not m_path.exists()
        knowledge._reset_for_testing()
        monkeypatch.delenv(knowledge.ENV_URL)
        b = knowledge.load_bundle()
        assert b is not None
        assert b.source == "cache"
        assert b.version == "unknown"

    def test_memo_and_force_fetch(self, monkeypatch):
        _seed_cache()
        first = knowledge.load_bundle()
        assert knowledge.load_bundle() is first
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        assert knowledge.load_bundle() is first
        assert calls == []
        forced = knowledge.load_bundle(force_fetch=True)
        assert forced is not first
        assert forced.source == "fetch"
        assert knowledge.load_bundle() is forced


class TestAuthRouting:
    @staticmethod
    def _fake_resp(body: bytes, final_url: str = "https://example.com/knowledge.json"):
        class _Resp:
            status = 200
            url = final_url

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n: int = -1) -> bytes:
                return body

        return _Resp()

    def test_cloud_url_uses_authed_opener(self, monkeypatch):
        import comfy_cli.target
        from comfy_cli.cloud import get_base_url

        monkeypatch.setattr(knowledge, "_http_get", _REAL_HTTP_GET)
        # The real resolve_target can refresh an OAuth token; keep credential code out of the test.
        monkeypatch.setattr(comfy_cli.target, "resolve_target", lambda **kw: SimpleNamespace(kind="cloud", **kw))
        seen: dict[str, Any] = {}

        def fake_authed(url, target, **kw):
            seen["url"] = url
            seen["target_kind"] = target.kind
            # A failed token refresh during this background fetch must not wipe the stored session.
            seen["allow_clear"] = target.allow_clear
            return self._fake_resp(b'{"models": {}}')

        monkeypatch.setattr(knowledge, "authed_urlopen", fake_authed)
        monkeypatch.setattr(knowledge, "plain_urlopen", lambda *a, **kw: pytest.fail("plain opener used"))
        url = f"{get_base_url()}/api/knowledge/knowledge.json"
        assert knowledge._http_get(url) == b'{"models": {}}'
        assert seen == {"url": url, "target_kind": "cloud", "allow_clear": False}

    def test_signed_out_401_on_the_default_url_degrades_quietly(self, monkeypatch):
        import comfy_cli.target

        monkeypatch.setattr(knowledge, "_http_get", _REAL_HTTP_GET)
        monkeypatch.setattr(comfy_cli.target, "resolve_target", lambda **kw: SimpleNamespace(kind="cloud", **kw))
        seen: list[str] = []

        def unauthorized(url, target, **kw):
            seen.append(url)
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

        monkeypatch.setattr(knowledge, "authed_urlopen", unauthorized)
        monkeypatch.setattr(knowledge, "plain_urlopen", lambda *a, **kw: pytest.fail("plain opener used"))
        assert knowledge.load_bundle() is None
        assert knowledge.last_reason() == knowledge.REASON_SIGNED_OUT
        assert seen == [knowledge.default_url()]

    def test_lookalike_host_does_not_get_credentials(self, monkeypatch):
        from comfy_cli.cloud import get_base_url

        monkeypatch.setattr(knowledge, "_http_get", _REAL_HTTP_GET)
        monkeypatch.setattr(knowledge, "authed_urlopen", lambda *a, **kw: pytest.fail("authed opener used"))
        monkeypatch.setattr(knowledge, "plain_urlopen", lambda req, **kw: self._fake_resp(b"{}"))
        assert knowledge._http_get(get_base_url() + ".evil.example/knowledge.json") == b"{}"

    def test_other_url_uses_plain_opener(self, monkeypatch):
        monkeypatch.setattr(knowledge, "_http_get", _REAL_HTTP_GET)
        seen: dict[str, Any] = {}

        def fake_plain(req, **kw):
            seen["url"] = req.full_url
            seen["ua"] = req.get_header("User-agent")
            return self._fake_resp(b'{"models": {}}')

        monkeypatch.setattr(knowledge, "plain_urlopen", fake_plain)
        monkeypatch.setattr(knowledge, "authed_urlopen", lambda *a, **kw: pytest.fail("authed opener used"))
        assert knowledge._http_get("https://example.com/knowledge.json") == b'{"models": {}}'
        assert seen == {"url": "https://example.com/knowledge.json", "ua": "comfy-cli"}

    def test_non_200_and_oversize_raise(self, monkeypatch):
        monkeypatch.setattr(knowledge, "_http_get", _REAL_HTTP_GET)
        resp = self._fake_resp(b"{}")
        resp.status = 404
        monkeypatch.setattr(knowledge, "plain_urlopen", lambda req, **kw: resp)
        with pytest.raises(RuntimeError):
            knowledge._http_get("https://example.com/knowledge.json")
        monkeypatch.setattr(knowledge, "MAX_BUNDLE_BYTES", 4)
        monkeypatch.setattr(knowledge, "plain_urlopen", lambda req, **kw: self._fake_resp(b"x" * 10))
        with pytest.raises(ResponseTooLarge):
            knowledge._http_get("https://example.com/knowledge.json")

    def test_plain_fetch_rejects_redirect_to_http(self, monkeypatch):
        monkeypatch.setattr(knowledge, "_http_get", _REAL_HTTP_GET)
        resp = self._fake_resp(b"{}", final_url="http://mirror.example/knowledge.json")
        monkeypatch.setattr(knowledge, "plain_urlopen", lambda req, **kw: resp)
        with pytest.raises(ValueError):
            knowledge._http_get("https://example.com/knowledge.json")


class TestRefreshIfStale:
    """The warm-path refresh. `attach` never calls it: a discovery turn must not
    wait on the network, which left the TTL decorative on a local install."""

    def test_stale_cache_is_refetched(self, tmp_path, monkeypatch):
        _seed_cache(age_seconds=10 * 24 * 60 * 60)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        calls = _fake_http(
            monkeypatch,
            knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(),
            manifest_bytes=FIXTURE_MANIFEST.read_bytes(),
        )
        knowledge.refresh_if_stale()
        assert "https://example.com/knowledge.json" in calls

    def test_fresh_cache_is_left_alone(self, monkeypatch):
        _seed_cache()
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes())
        knowledge.refresh_if_stale()
        assert calls == []

    def test_env_file_is_authoritative_and_never_refetched(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes())
        knowledge.refresh_if_stale()
        assert calls == []

    def test_a_failed_refresh_is_silent(self, monkeypatch, capsys):
        _seed_cache(age_seconds=10 * 24 * 60 * 60)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        _fake_http(monkeypatch)  # every body None: the fetch raises
        knowledge.refresh_if_stale()
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""


class TestIndex:
    @pytest.fixture
    def bundle(self, tmp_path, monkeypatch) -> knowledge.Bundle:
        _env_bundle(tmp_path, monkeypatch)
        b = knowledge.load_bundle()
        assert b is not None
        return b

    def test_tolerant_reader(self, bundle, tmp_path, monkeypatch):
        assert "future_field" in bundle.models["testvid"]
        assert len(bundle.models) == 5
        knowledge._reset_for_testing()
        p = tmp_path / "min.json"
        p.write_text(json.dumps({"models": {"a": {"id": "a"}}, "aliases": {"A1": "a"}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        b = knowledge.load_bundle()
        assert b.capabilities == {}
        assert b.deprecations == {}
        assert b.aliases == {"a1": "a", "a": "a"}

    def test_malformed_rows_are_skipped(self, tmp_path, monkeypatch):
        data = {
            "models": {
                "good": {"id": "good", "aliases": ["G", 7], "resolves": "nope", "routing": [{"use": 3}]},
                "bad": "not a row",
            },
            "aliases": {"x": 1, "G2": "good"},
            "capabilities": {"c": {"picks": "nope"}, "d": 5},
            "deprecations": [{"id": "good"}, "junk", {"no_id": 1}],
        }
        p = tmp_path / "k.json"
        p.write_text(json.dumps(data))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        b = knowledge.load_bundle()
        assert set(b.models) == {"good"}
        assert b.aliases == {"g2": "good", "good": "good", "g": "good"}
        assert set(b.capabilities) == {"c"}
        assert set(b.deprecations) == {"good"}
        assert b.templates == {} and b.nodes == {}

    def test_alias_index(self, bundle):
        assert bundle.aliases["halo 03"] == "acme-h3"
        assert bundle.aliases["acme h3"] == "acme-h3"
        assert bundle.aliases["acme-h3"] == "acme-h3"
        assert bundle.aliases["testvid"] == "testvid"
        assert bundle.aliases["h3"] == "acme-h3"

    def test_template_and_node_index(self, bundle):
        assert bundle.templates["video_acme_h3_t2v"] == ["acme-h3"]
        assert bundle.templates["api_lipco_lip_sync_video"] == ["lipco-3"]
        # Capability pick template for a model outside the trimmed set still maps.
        assert bundle.templates["video_testlx_ia2v"] == ["testlx"]
        assert bundle.nodes["TestvidLipSyncAudioToVideoNode"] == ["testvid"]
        assert all(len(v) == len(set(v)) for v in bundle.templates.values())

    def test_deprecations_keyed_by_id(self, bundle):
        assert bundle.deprecations["testvid-avatar-2"]["superseded_by"] == "lipco-3"
        assert set(bundle.deprecations) == {"testvid-avatar-2", "retired-model-2"}

    def test_resolve(self, bundle):
        assert knowledge.resolve(bundle, "  HALO 03 ")["id"] == "acme-h3"
        assert knowledge.resolve(bundle, "Testvid-Avatar-2")["id"] == "testvid-avatar-2"
        assert knowledge.resolve(bundle, "nope-xyz") is None

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("Halo 3", "acme-h3"),
            ("halo3", "acme-h3"),
            ("HALO-03", "acme-h3"),
            ("Ac Me H3", "acme-h3"),
            ("lipco.3", "lipco-3"),
            ("testvidg", None),
        ],
    )
    def test_resolve_accepts_spelling_variants(self, bundle, query, expected):
        row = knowledge.resolve(bundle, query)
        assert (row["id"] if row else None) == expected
        assert knowledge.resolve_id(bundle, query) == expected

    def test_two_ids_sharing_a_normalized_key_cancel(self):
        """`model-1` and `model01` both normalize to `model1`. Letting the last one
        win would answer a spelling neither id owns; the exact spellings still work."""
        data = {"models": {"model-1": {"id": "model-1"}, "model01": {"id": "model01"}}}
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        assert knowledge.resolve_id(b, "model 1") is None
        assert knowledge.resolve_id(b, "model-1") == "model-1"
        assert knowledge.resolve_id(b, "model01") == "model01"

    def test_capability_id_beats_a_colliding_alias(self):
        """One capability's alias spelled like another capability's id used to
        delete both normalized keys, so `pick` stopped resolving either."""
        data = {
            "models": {},
            "capabilities": {
                "text-to-video": {"id": "text-to-video", "picks": []},
                "lipsync": {"id": "lipsync", "aliases": ["Text to Video"], "picks": []},
            },
        }
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        for spelling in ("text-to-video", "text to video", "Text To Video"):
            assert knowledge.pick(b, spelling)["id"] == "text-to-video", spelling
        assert knowledge.pick(b, "lipsync")["id"] == "lipsync"

    def test_manifest_version_is_bounded(self):
        b = knowledge._index(
            {"models": {}},
            {"schema_version": 1, "version": "v" * 5000},
            source="env",
            stale=False,
            path="p",
            mtime=0.0,
        )
        assert len(b.version) == knowledge.MAX_VERSION_CHARS

    def test_model_id_beats_colliding_alias(self):
        data = {
            "models": {"testvid": {"id": "testvid"}, "testvid-3": {"id": "testvid-3"}},
            "aliases": {"Testvid": "testvid-3"},
        }
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        assert b.aliases["testvid"] == "testvid"
        assert knowledge.resolve(b, "TESTVID")["id"] == "testvid"

    def test_resolve_id_requires_a_row(self):
        data = {"models": {"a": {"id": "a"}}, "aliases": {"ghost": "missing"}}
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        assert knowledge.resolve_id(b, "ghost") is None
        assert knowledge.resolve(b, "ghost") is None
        assert knowledge.resolve_id(b, " A ") == "a"

    def test_normalize(self):
        assert knowledge._normalize("Halo 03") == "halo3"
        assert knowledge._normalize("image to video") == "imagetovideo"
        assert knowledge._normalize("Flux 1.10") == "flux110"
        assert knowledge._normalize("v2.0") == "v20"

    def test_normalized_collision_falls_back_to_exact_only(self):
        data = {
            "models": {"a": {"id": "a", "aliases": ["Model 01"]}, "b": {"id": "b", "aliases": ["model-1"]}},
        }
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        assert "model1" not in b.normalized_aliases
        assert knowledge.resolve(b, "model 1") is None
        assert knowledge.resolve(b, "Model 01")["id"] == "a"
        assert knowledge.resolve(b, "model-1")["id"] == "b"
        assert knowledge.resolve(b, "A")["id"] == "a"

    def test_pick(self, bundle):
        cap = knowledge.pick(bundle, " LIPSYNC ")
        assert cap is not None
        assert [p["rank"] for p in cap["picks"]] == [1, 2, 3, 4, 5, 6, 7]
        assert cap is not bundle.capabilities["lipsync"]
        assert knowledge.pick(bundle, "nope") is None
        assert knowledge.pick(bundle, "Lip Sync")["id"] == "lipsync"
        assert knowledge.pick(bundle, "audio generation")["id"] == "audio-generation"

    def test_pick_keeps_the_resolved_id_when_the_row_omits_it(self, bundle):
        # The reader is tolerant, so a row need not repeat its own key. The id
        # the caller reports must still be what spelling and wording resolved to,
        # never the raw phrase.
        bundle.capabilities["lipsync"].pop("id", None)
        assert knowledge.pick(bundle, "Lip Sync")["id"] == "lipsync"
        assert knowledge.pick(bundle, "make me a talking head clip")["id"] == "lipsync"

    def test_pick_sorts_missing_rank_last(self):
        b = knowledge._index(
            {
                "models": {},
                "capabilities": {
                    "c": {"picks": [{"model": "x"}, {"model": "y", "rank": 2}, {"model": "z", "rank": 1}]}
                },
            },
            None,
            source="env",
            stale=False,
            path="p",
            mtime=0.0,
        )
        assert [p["model"] for p in knowledge.pick(b, "c")["picks"]] == ["z", "y", "x"]
        assert b.as_of == "1970-01-01T00:00:00Z"

    def test_compiled_at_comes_from_the_manifest_not_the_file(self, tmp_path, monkeypatch):
        manifest = json.loads(FIXTURE_MANIFEST.read_text())
        manifest["compiled_at"] = "2026-08-28T02:44:27Z"
        _env_bundle(tmp_path, monkeypatch, manifest=manifest)

        b = knowledge.load_bundle()

        assert b.compiled_at == "2026-08-28T02:44:27Z"
        # as_of is when this machine got the file, so the two must not agree
        # just because one was copied from the other.
        assert b.as_of != b.compiled_at

    def test_compiled_at_is_none_for_a_bundle_predating_the_key(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch)

        assert knowledge.load_bundle().compiled_at is None

    def test_an_over_long_compiled_at_is_dropped_not_truncated(self, tmp_path, monkeypatch):
        manifest = json.loads(FIXTURE_MANIFEST.read_text())
        manifest["compiled_at"] = "2026-08-31T12:00:00" + "0" * knowledge.MAX_VERSION_CHARS + "+00:00"
        _env_bundle(tmp_path, monkeypatch, manifest=manifest)

        # Cutting a timestamp to length yields a date that parses to the wrong
        # instant, which is worse than reporting none.
        assert knowledge.load_bundle().compiled_at is None

    def test_pick_attaches_the_model_fits(self):
        fits = {"vram_gb": {"fp8": 12, "bf16": 24}, "credits_per_image": 0.5, "max_refs": 3, "source": "measured"}
        data = {
            "models": {"a": {"id": "a", "fits": fits}, "b": {"id": "b"}, "c": {"id": "c", "fits": "12 GB"}},
            "capabilities": {
                "cap": {
                    "picks": [
                        {"model": "a", "rank": 1, "caveat": "fits"},
                        {"model": "b", "rank": 2},
                        {"model": "c", "rank": 3},
                        {"model": "ghost", "rank": 4},
                    ]
                }
            },
        }
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        picks = knowledge.pick(b, "cap")["picks"]
        assert [p["model"] for p in picks] == ["a", "b", "c", "ghost"]
        assert picks[0] == {"model": "a", "rank": 1, "caveat": "fits", "fits": fits}
        # No fits on the row, a non-dict fits, and a model the bundle lacks all pass through untouched.
        assert picks[1:] == data["capabilities"]["cap"]["picks"][1:]
        assert all("fits" not in p for p in picks[1:])

    def test_pick_copies_fits_instead_of_touching_the_bundle(self):
        data = {
            "models": {"a": {"id": "a", "fits": {"vram_gb": {"fp8": 12}}}},
            "capabilities": {"cap": {"picks": [{"model": "a", "rank": 1}]}},
        }
        snapshot = copy.deepcopy(data)
        b = knowledge._index(data, None, source="env", stale=False, path="p", mtime=0.0)
        top = knowledge.pick(b, "cap")["picks"][0]
        top["fits"]["vram_gb"]["fp8"] = 0
        top["fits"]["extra"] = True
        assert data == snapshot
        assert "fits" not in b.capabilities["cap"]["picks"][0]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _force_json_renderer():
    r = Renderer.resolve(
        is_stdout_tty=False,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
        json_flag=True,
    )
    r.mode = OutputMode.JSON
    set_renderer(r)
    return r


def _run(args: list[str], capsys) -> tuple[int, dict[str, Any]]:
    _force_json_renderer()
    result = CliRunner().invoke(knowledge_cmd.app, args, standalone_mode=False)
    captured = capsys.readouterr().out
    if not captured.strip():
        captured = result.stdout or ""
    # With standalone_mode=False click hands back a typer.Exit code as the return value.
    exit_code = result.return_value if isinstance(result.return_value, int) else result.exit_code
    for line in reversed(captured.strip().splitlines()):
        try:
            return exit_code, json.loads(line)
        except json.JSONDecodeError:
            continue
    raise AssertionError(f"no JSON envelope (rc={result.exit_code}, exc={result.exception}, out={captured[:600]})")


def _validate(data: dict) -> None:
    jsonschema.Draft202012Validator(SCHEMA).validate(data)


class TestCompiledAtReachesEveryPayload:
    """One test per emit site, so removing any single one fails."""

    STAMPED = "2026-08-28T02:44:27Z"

    @pytest.fixture(autouse=True)
    def _stamped_bundle(self, tmp_path, monkeypatch):
        manifest = json.loads(FIXTURE_MANIFEST.read_text())
        manifest["compiled_at"] = self.STAMPED
        _env_bundle(tmp_path, monkeypatch, manifest=manifest)

    @pytest.mark.parametrize(
        "args",
        [
            ["status"],
            ["resolve", "acme-h3"],
            ["pick", "lipsync"],
            ["pick", "no-such-capability"],
        ],
        ids=["status", "resolve", "pick", "pick-miss"],
    )
    def test_command_payload_dates_its_bundle(self, args, capsys):
        _, envelope = _run(args, capsys)

        assert envelope["data"]["compiled_at"] == self.STAMPED

    def test_the_attach_block_dates_its_bundle(self):
        payload: dict = {}
        knowledge.attach(payload, command="generate list", queries=["acme-h3"])

        assert payload["knowledge"]["compiled_at"] == self.STAMPED


class TestCli:
    def test_status_with_env_file(self, tmp_path, monkeypatch, capsys):
        path = _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["status"], capsys)
        assert rc == 0
        assert env["ok"] is True
        assert env["schema"] == "envelope/1"
        assert env["command"] == "knowledge status"
        data = env["data"]
        assert data["loaded"] is True
        assert data["source"] == "env"
        assert data["version"] == "0.1.0-fixture"
        assert data["schema_version"] == 1
        assert data["env_file"] == str(path)
        assert data["url"] == knowledge.default_url()
        assert data["ttl_seconds"] == knowledge.DEFAULT_TTL_SECONDS
        assert data["counts"] == {
            "models": 5,
            "capabilities": 2,
            "aliases": 23,
            "deprecations": 2,
            "custom_node_authoring": 0,
        }
        _validate(data)

    @pytest.mark.parametrize(
        ("args", "rc", "expected"),
        [
            (["run-errors"], 0, {"slices": [{"id": "oom", "heading": "Out of memory"}]}),
            (["run-errors", "--slice", "oom"], 0, {"slice_id": "oom", "content": "## Out of memory\n\nOOM TEXT\n"}),
            (["run-errors", "--slice", "nope"], 1, {"code": "knowledge_unknown_slice"}),
            (["unsliced"], 1, {"code": "knowledge_unknown_playbook"}),
            ([" run-errors ", "--slice", "oom "], 0, {"slice_id": "oom"}),
        ],
        ids=["list", "slice", "unknown-slice", "unknown-playbook", "padded-args"],
    )
    def test_playbook_serves_any_sliced_playbook(self, tmp_path, monkeypatch, capsys, args, rc, expected):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "run-errors": {
                "content": "# Guide\n\n## Out of memory\n\nOOM TEXT\n\n## Billing\n\nOTHER\n",
                "slices": [{"id": "oom", "heading": "Out of memory"}, {"id": "gone", "heading": "No such heading"}],
            },
            "unsliced": {"content": "# Guide\n"},
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()

        code, env = _run(["playbook", *args], capsys)

        assert code == rc
        payload = env["data"] if rc == 0 else env["error"]
        assert {key: payload[key] for key in expected} == expected
        if rc == 0:
            _validate(payload)

    def test_authoring_uses_only_requested_canonical_slice(self, tmp_path, monkeypatch, capsys):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "custom-node-authoring": {
                "content": "# Guide\n\n## API only\n\nAPI ONLY\n\n## Validation\n\nVALIDATION MUST NOT LEAK\n",
                "slices": [
                    {
                        "id": "api-only",
                        "heading": "API only",
                        "retrieval_classes": ["api-schema"],
                        "api_generations": ["v3"],
                    },
                    {
                        "id": "validation",
                        "heading": "Validation",
                        "retrieval_classes": ["validation"],
                        "api_generations": ["v1", "v3"],
                    },
                ],
            }
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()

        rc, env = _run(["authoring", "api-schema", "--api-generation", "v3"], capsys)

        assert rc == 0
        payload = env["data"]
        assert "API ONLY" in payload["content"]
        assert "VALIDATION MUST NOT LEAK" not in json.dumps(payload)
        assert payload["source"] == "comfy-knowledge"
        assert payload["degraded"] is False
        assert payload["provenance"] == {"playbook": "custom-node-authoring", "slice_ids": ["api-only"]}
        assert payload["applies_to"] == {"api_generations": ["v3"]}
        _validate(payload)

    def test_authoring_serves_every_producer_retrieval_class(self, tmp_path, monkeypatch, capsys):
        """A producer class absent from AUTHORING_CLASSES silently drops its slice.

        The slice metadata below is the `custom-node-authoring` frontmatter published by
        comfy-knowledge `7a3574e3deeae860f46901c39e3606f7a3acfc96`. `_index_custom_node_authoring`
        skips any slice declaring an unknown class, so a class the producer ships and this consumer
        has not adopted degrades to the packaged fallback with canonical content sitting unread in
        the bundle. Red before packaging-publishing, frontend-extension, v1-to-v3-migration and
        execution-caching were adopted; green after.
        """
        producer_slices = (
            ("invocation-and-evidence", ["invocation", "ecosystem-reference"], ["v1", "v3"]),
            ("v3-registration-and-schema", ["api-schema"], ["v3"]),
            ("v1-registration-and-schema", ["api-schema"], ["v1"]),
            ("values-and-tensors", ["api-schema"], ["v1", "v3"]),
            ("caching-and-recomputation", ["execution-caching"], ["v1", "v3"]),
            ("dependencies-and-capabilities", ["dependencies-capabilities"], ["v1", "v3"]),
            ("validation-and-repair", ["validation", "troubleshooting"], ["v1", "v3"]),
            ("packaging-and-publishing", ["packaging-publishing"], ["v1", "v3"]),
            ("frontend-extension-assets", ["frontend-extension"], ["v1", "v3"]),
            ("agent-authored-packs", ["frontend-extension"], ["v1", "v3"]),
            ("v1-to-v3-migration", ["v1-to-v3-migration"], ["v1", "v3"]),
        )
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "custom-node-authoring": {
                "content": "# Guide\n\n"
                + "".join(f"## {slice_id}\n\nBODY {slice_id}\n\n" for slice_id, _, _ in producer_slices),
                "slices": [
                    {
                        "id": slice_id,
                        "heading": slice_id,
                        "retrieval_classes": classes,
                        "api_generations": generations,
                    }
                    for slice_id, classes, generations in producer_slices
                ],
            }
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()

        declared = {name for _, classes, _ in producer_slices for name in classes}
        assert declared <= set(knowledge.AUTHORING_CLASSES)

        for knowledge_class in sorted(declared):
            rc, env = _run(["authoring", knowledge_class], capsys)
            payload = env["data"]
            assert rc == 0, knowledge_class
            assert payload["degraded"] is False, knowledge_class
            assert payload["source"] == "comfy-knowledge", knowledge_class
            assert payload["provenance"]["slice_ids"], knowledge_class
            _validate(payload)

    def test_authoring_ignores_heading_lines_inside_fenced_code(self, tmp_path, monkeypatch, capsys):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "custom-node-authoring": {
                "content": (
                    "```markdown\n## API only\nDECOY REQUESTED HEADING\n```\n\n"
                    "## API only\n\nCANONICAL START\n\n"
                    "~~~python\n# Not a boundary\n## Validation\n~~~\n\n"
                    "AFTER FENCED HEADING\n\n# Next section\n\nMUST NOT LEAK\n"
                ),
                "slices": [
                    {
                        "id": "api-only",
                        "heading": "API only",
                        "retrieval_classes": ["api-schema"],
                        "api_generations": ["v3"],
                    }
                ],
            }
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()

        rc, env = _run(["authoring", "api-schema", "--api-generation", "v3"], capsys)

        assert rc == 0
        content = env["data"]["content"]
        assert "CANONICAL START" in content
        assert "AFTER FENCED HEADING" in content
        assert "DECOY REQUESTED HEADING" not in content
        assert "MUST NOT LEAK" not in content

    def test_authoring_unavailable_uses_visible_bounded_fallback(self, capsys):
        rc, env = _run(["authoring", "validation"], capsys)
        assert rc == 0
        payload = env["data"]
        assert payload["source"] == "packaged-fallback"
        assert payload["degraded"] is True
        assert payload["degraded_reason"] == f"knowledge bundle unavailable ({knowledge.REASON_SIGNED_OUT})"
        assert "filesystem presence is never proof" in payload["content"]
        assert len(payload["content"].encode()) < 2500
        _validate(payload)

    def test_authoring_stale_bundle_uses_fallback(self, monkeypatch, capsys):
        _seed_cache(age_seconds=knowledge.DEFAULT_TTL_SECONDS + 1)
        monkeypatch.setattr(knowledge, "_http_get", lambda _url: (_ for _ in ()).throw(RuntimeError("offline")))
        rc, env = _run(["authoring", "api-schema"], capsys)
        assert rc == 0
        assert env["data"]["degraded_reason"] == "knowledge bundle is stale"
        assert env["data"]["source"] == "packaged-fallback"

    def test_authoring_oversized_slice_is_rejected_to_fallback(self, tmp_path, monkeypatch, capsys):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "custom-node-authoring": {
                "content": "## Huge\n\n" + "x" * 9000,
                "slices": [
                    {
                        "id": "huge",
                        "heading": "Huge",
                        "retrieval_classes": ["validation"],
                        "api_generations": ["v1", "v3"],
                    }
                ],
            }
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()
        rc, env = _run(["authoring", "validation"], capsys)
        assert rc == 0
        assert env["data"]["degraded"] is True
        assert "has no usable 'validation' authoring slice" in env["data"]["degraded_reason"]

    def test_authoring_schema_boundary_rejects_unbounded_metadata(self, tmp_path, monkeypatch, capsys):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "custom-node-authoring": {
                "content": "## Safe\n\nSHOULD NOT LOAD\n",
                "slices": [
                    {
                        "id": "safe",
                        "heading": "Safe",
                        "retrieval_classes": ["validation"],
                        "api_generations": ["v1", "v3"],
                        "unexpected": "x",
                    }
                ],
            }
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()
        _rc, env = _run(["authoring", "validation"], capsys)
        assert env["data"]["source"] == "packaged-fallback"
        assert "SHOULD NOT LOAD" not in env["data"]["content"]

    def test_authoring_lone_surrogate_degrades_instead_of_crashing_loader(self, tmp_path, monkeypatch, capsys):
        path = _env_bundle(tmp_path, monkeypatch, manifest=None)
        data = json.loads(path.read_text())
        data["playbooks"] = {
            "custom-node-authoring": {
                "content": "## Unsafe\n\n\ud800\n",
                "slices": [
                    {
                        "id": "unsafe",
                        "heading": "Unsafe",
                        "retrieval_classes": ["validation"],
                        "api_generations": ["v3"],
                    }
                ],
            }
        }
        path.write_text(json.dumps(data))
        knowledge._reset_for_testing()
        _rc, env = _run(["authoring", "validation", "--api-generation", "v3"], capsys)
        assert env["data"]["source"] == "packaged-fallback"

    def test_status_with_nothing(self, capsys):
        rc, env = _run(["status"], capsys)
        assert rc == 0
        assert env["ok"] is True
        data = env["data"]
        assert data["loaded"] is False
        assert data["reason"] == knowledge.REASON_SIGNED_OUT
        assert data["url"] == knowledge.default_url()
        assert data["cache_path"].endswith(os.path.join("knowledge", "knowledge.json"))
        _validate(data)

    def test_status_redacts_url_credentials(self, monkeypatch, capsys):
        monkeypatch.setenv(knowledge.ENV_URL, "https://user:secret@cdn.example/k/knowledge.json?token=abc#frag")
        _rc, env = _run(["status"], capsys)
        assert env["data"]["url"] == "https://cdn.example/k/knowledge.json"
        _validate(env["data"])

    def test_status_refresh_forces_fetch(self, monkeypatch, capsys):
        _seed_cache()
        calls = _fake_http(monkeypatch, knowledge_bytes=FIXTURE_KNOWLEDGE.read_bytes(), manifest_bytes=None)
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        _rc, env = _run(["status", "--refresh"], capsys)
        assert env["data"]["source"] == "fetch"
        assert calls
        _validate(env["data"])

    def test_resolve_hit(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["resolve", "Halo 03"], capsys)
        assert rc == 0
        assert env["command"] == "knowledge resolve"
        data = env["data"]
        assert data["query"] == "Halo 03"
        assert data["id"] == "acme-h3"
        assert data["model"]["id"] == "acme-h3"
        assert data["deprecation"] is None
        assert data["bundle_version"] == "0.1.0-fixture"
        assert data["stale"] is False
        _validate(data)

    def test_resolve_deprecated(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        _rc, env = _run(["resolve", "testvid-avatar-2"], capsys)
        data = env["data"]
        assert data["deprecation"]["superseded_by"] == "lipco-3"
        _validate(data)

    def test_resolve_miss(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["resolve", "nope-xyz"], capsys)
        assert rc == 1
        assert env["ok"] is False
        assert env["error"]["code"] == "knowledge_unknown_model"
        assert isinstance(env["error"]["details"]["close_matches"], list)
        assert env["error"]["details"]["query"] == "nope-xyz"

    def test_resolve_spelling_variant_is_a_hit(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["resolve", "Halo 3"], capsys)
        assert rc == 0
        assert env["data"]["id"] == "acme-h3"
        assert env["data"]["query"] == "Halo 3"
        _validate(env["data"])

    def test_resolve_close_matches(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        _rc, env = _run(["resolve", "testvidg"], capsys)
        assert env["error"]["code"] == "knowledge_unknown_model"
        assert "testvid" in env["error"]["details"]["close_matches"]

    def test_resolve_without_bundle(self, capsys):
        rc, env = _run(["resolve", "x"], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unavailable"
        assert "comfy cloud login" in env["error"]["hint"]

    def test_resolve_after_explicit_url_failure_points_at_the_url(self, monkeypatch, capsys):
        monkeypatch.setenv(knowledge.ENV_URL, "https://example.com/knowledge.json")
        rc, env = _run(["resolve", "x"], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unavailable"
        assert knowledge.REASON_FETCH_FAILED in env["error"]["message"]
        assert "COMFY_KNOWLEDGE_URL" in env["error"]["hint"]
        assert "comfy cloud login" not in env["error"]["hint"]

    def test_pick_hit(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "lipsync"], capsys)
        assert rc == 0
        assert env["command"] == "knowledge pick"
        data = env["data"]
        assert data["capability"] == "lipsync"
        ranks = [p["rank"] for p in data["picks"]]
        assert ranks == sorted(ranks) and len(ranks) == 7
        assert all("status" in p and "superseded_by" in p for p in data["picks"])
        by_model = {p["model"]: p for p in data["picks"]}
        assert by_model["testvid"]["status"] == "available"
        assert by_model["testlx"]["status"] is None
        assert by_model["testlx"]["template"] == "video_testlx_ia2v"
        assert by_model["testvid"]["template"] is None
        _validate(data)

    def test_pick_exposes_discovery_routes_as_unranked(self, tmp_path, monkeypatch, capsys):
        routes = [
            {
                "route": "Seamless texture node",
                "description": "Turn an image into a tile.",
                "nodes": [{"id": "Image Seamless Texture", "description": "Makes a seamless tile."}],
            }
        ]
        failure_policy = "Name the route and actual failed step."
        p = tmp_path / "k.json"
        p.write_text(
            json.dumps(
                {
                    "models": {},
                    "capabilities": {
                        "tileable-texture": {
                            "id": "tileable-texture",
                            "picks": [],
                            "discovery": routes,
                            "failure_policy": failure_policy,
                        }
                    },
                }
            )
        )
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))

        rc, env = _run(["pick", "tileable-texture"], capsys)

        assert rc == 0
        data = env["data"]
        assert data["picks"] == []
        assert data["discovery"] == [{**routes[0], "ranking": "unranked"}]
        assert data["failure_policy"] == failure_policy
        _validate(data)

    def test_pick_preserves_ranked_projection_and_discovery_source_order(self, tmp_path, monkeypatch, capsys):
        picks = [{"model": "x", "rank": 1, "route": "oss"}]
        discovery = [
            {"route": "first", "templates": ["template-a"]},
            {"route": "second", "templates": ["template-b"]},
        ]
        p = tmp_path / "k.json"
        p.write_text(
            json.dumps(
                {
                    "models": {"x": {"id": "x", "status": "available"}},
                    "capabilities": {"mixed": {"id": "mixed", "picks": picks, "discovery": discovery}},
                }
            )
        )
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))

        rc, env = _run(["pick", "mixed"], capsys)

        assert rc == 0
        data = env["data"]
        assert [(row["model"], row["rank"], row["route"]) for row in data["picks"]] == [("x", 1, "oss")]
        assert [row["route"] for row in data["discovery"]] == ["first", "second"]
        assert all(row["ranking"] == "unranked" for row in data["discovery"])
        _validate(data)

    def test_pick_exposes_all_virtual_try_on_paths_without_ranking_them(self, tmp_path, monkeypatch, capsys):
        discovery = [
            {
                "route": "Nano Banana flat-lay / lookbook templates",
                "templates": ["templates-fashion_shoot_vton", "templates_rob_fashion_shoot_vton-4in1.app"],
            },
            {"route": "Flux Virtual Try-On", "templates": ["api_flux_vto"]},
        ]
        p = tmp_path / "k.json"
        p.write_text(
            json.dumps(
                {
                    "models": {},
                    "capabilities": {"virtual-try-on": {"id": "virtual-try-on", "picks": [], "discovery": discovery}},
                }
            )
        )
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))

        rc, env = _run(["pick", "virtual-try-on"], capsys)

        assert rc == 0
        data = env["data"]
        assert data["picks"] == []
        assert [row["route"] for row in data["discovery"]] == [row["route"] for row in discovery]
        assert [template for row in data["discovery"] for template in row["templates"]] == [
            "templates-fashion_shoot_vton",
            "templates_rob_fashion_shoot_vton-4in1.app",
            "api_flux_vto",
        ]
        assert all(row["ranking"] == "unranked" for row in data["discovery"])
        _validate(data)

    def test_pick_projects_and_bounds_discovery_fields(self, tmp_path, monkeypatch, capsys):
        routes = [
            {
                "route": f"route-{i}",
                "description": "d" * (knowledge.MAX_DISCOVERY_TEXT_CHARS + 20),
                "templates": ["template", 7],
                "nodes": [{"id": "Node", "description": None}, "bad"],
                "requires": {"comfyui": "1.2.3", "distributions": ["local", 7], "unknown": "drop"},
                "rank": 1,
                "available_locally": True,
            }
            for i in range(knowledge.MAX_DISCOVERY_ROUTES + 2)
        ]
        routes.insert(0, {"route": 5, "description": None})
        p = tmp_path / "k.json"
        p.write_text(json.dumps({"models": {}, "capabilities": {"c": {"id": "c", "picks": [], "discovery": routes}}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))

        rc, env = _run(["pick", "c"], capsys)

        assert rc == 0
        discovery = env["data"]["discovery"]
        assert len(json.dumps(discovery, ensure_ascii=False).encode()) <= knowledge.MAX_DISCOVERY_BYTES
        assert [row["route"] for row in discovery] == [f"route-{i}" for i in range(len(discovery))]
        assert all(len(row["description"]) == knowledge.MAX_DISCOVERY_TEXT_CHARS for row in discovery)
        assert all(row["templates"] == ["template"] for row in discovery)
        assert all(row["nodes"] == [{"id": "Node"}] for row in discovery)
        assert all(row["requires"] == {"comfyui": "1.2.3", "distributions": ["local"]} for row in discovery)
        assert all("rank" not in row and "available_locally" not in row for row in discovery)
        _validate(env["data"])

    def test_pick_pretty_prints_discovery_and_failure_policy(self, tmp_path, monkeypatch, capsys, pretty_no_stdout):
        p = tmp_path / "k.json"
        p.write_text(
            json.dumps(
                {
                    "models": {},
                    "capabilities": {
                        "c": {
                            "id": "c",
                            "picks": [],
                            "discovery": [{"route": "Visible route", "templates": ["visible_template"]}],
                            "failure_policy": "Report the failed step.",
                        }
                    },
                }
            )
        )
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        renderer = Renderer.resolve(
            is_stdout_tty=True,
            env={},
            caller=Caller(kind="user", agentic=False, source_env=None),
            json_flag=False,
        )
        renderer.mode = OutputMode.PRETTY
        set_renderer(renderer)

        result = CliRunner().invoke(knowledge_cmd.app, ["pick", "c"], standalone_mode=False)

        assert result.exception is None, result.exception
        rendered = result.stdout + result.stderr
        assert "Unranked discovery routes" in rendered
        assert "Visible route" in rendered
        assert "visible_template" in rendered
        assert "Authored failure policy" in rendered
        assert "Report the failed step" in rendered

    def test_pick_check_local_does_not_claim_discovery_was_checked(self, tmp_path, monkeypatch, capsys):
        p = tmp_path / "k.json"
        p.write_text(
            json.dumps(
                {
                    "models": {},
                    "capabilities": {
                        "c": {
                            "id": "c",
                            "picks": [],
                            "discovery": [{"route": "Local route", "templates": ["local_template"]}],
                        }
                    },
                }
            )
        )
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))

        rc, env = _run(["pick", "c", "--check-local"], capsys)

        assert rc == 0
        assert env["data"]["local_check"] == "discovery_not_checked"
        _validate(env["data"])

    def test_pick_spelling_variant(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "Audio Generation"], capsys)
        assert rc == 0
        assert env["data"]["capability"] == "audio-generation"
        _validate(env["data"])

    def test_pick_miss_is_a_zero_hit_answer_not_an_error(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "nope"], capsys)
        assert rc == 0
        assert env["ok"] is True
        data = env["data"]
        assert data["zero_hit"] is True
        assert data["query"] == "nope"
        assert "nope" in data["nudge"]
        assert [c["id"] for c in data["capabilities"]] == ["audio-generation", "lipsync"]
        _validate(data)

    def test_pick_miss_lists_ids_without_descriptions(self, tmp_path, monkeypatch, capsys):
        """A miss is not a request for the catalog.

        Measured on a production agent turn: one unresolved capability string
        returned about 43 KB, almost all of it capability descriptions the
        caller never read. The ids stay so the caller can still choose one; the
        descriptions go.
        """
        _env_bundle(tmp_path, monkeypatch)
        _, env = _run(["pick", "nope"], capsys)
        caps = env["data"]["capabilities"]
        assert [c["id"] for c in caps] == ["audio-generation", "lipsync"]
        assert all("description" not in c for c in caps)
        _validate(env["data"])

    def test_the_bare_listing_keeps_its_descriptions(self, tmp_path, monkeypatch, capsys):
        """The other half of the trade: asking for the catalog still gets one."""
        _env_bundle(tmp_path, monkeypatch)
        _, env = _run(["pick"], capsys)
        caps = env["data"]["capabilities"]
        assert [c["id"] for c in caps] == ["audio-generation", "lipsync"]
        assert all(c["description"] for c in caps)
        assert "candidates" not in env["data"]
        _validate(env["data"])

    def test_pick_miss_with_nothing_close_still_answers(self, tmp_path, monkeypatch, capsys):
        """No candidate is a valid answer; the nudge falls back to the id list."""
        _env_bundle(tmp_path, monkeypatch)
        _, env = _run(["pick", "nope"], capsys)
        data = env["data"]
        assert data["candidates"] == []
        assert "query one of the listed capability ids" in data["nudge"]
        _validate(data)

    def test_pick_miss_payload_is_far_smaller_than_the_listing(self, tmp_path, monkeypatch, capsys):
        """The point of the change, asserted as a size rather than a shape.

        The fixture bundle has two capabilities, so the absolute saving here is
        small; production has sixty-odd. Pinning the inequality is what stops a
        later edit quietly putting the descriptions back.
        """
        _env_bundle(tmp_path, monkeypatch)
        _, miss = _run(["pick", "nope"], capsys)
        _, listing = _run(["pick"], capsys)
        assert len(json.dumps(miss["data"]["capabilities"])) < len(json.dumps(listing["data"]["capabilities"]))

    @pytest.mark.parametrize("query", ["generate", "???", "生成视频"])
    def test_pick_miss_answers_a_query_with_no_scoring_tokens(self, tmp_path, monkeypatch, capsys, query):
        """The CLI-level half of the scorer's empty-mapping contract.

        `nope` has tokens, so the existing miss test never reached the branch
        that crashed. These do.
        """
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", query], capsys)
        assert rc == 0
        assert env["ok"] is True
        data = env["data"]
        assert data["zero_hit"] is True
        assert data["candidates"] == []
        _validate(data)

    def test_pick_miss_scores_candidates_on_the_unclipped_query(self, tmp_path, monkeypatch, capsys):
        """Suggestions must be scored on the text the resolver actually missed.

        The echoed ``query`` is clipped to ``MAX_QUERY_CHARS`` and a clip can cut
        a word in half, so scoring the clip would let the suggestion disagree
        with the routing that just ran on the full string.

        Asserted on the wiring rather than on an output, because the two strings
        only diverge past the clip and a long query that still misses is not
        constructible against this fixture: anything that scores here also wins
        outright, so it is a hit and never reaches the miss path at all.
        """
        _env_bundle(tmp_path, monkeypatch)
        seen: dict[str, str | None] = {}
        real = knowledge_cmd._emit_capabilities

        def _spy(renderer, bundle, *, query=None, score_query=None):
            seen["query"] = query
            seen["score_query"] = score_query
            return real(renderer, bundle, query=query, score_query=score_query)

        monkeypatch.setattr(knowledge_cmd, "_emit_capabilities", _spy)
        # Long enough to be clipped, and matching nothing, so it reaches the
        # miss path instead of resolving outright.
        long_query = "zzzz " * 120 + "qqqq"
        assert len(long_query) > knowledge.MAX_QUERY_CHARS
        _run(["pick", long_query], capsys)
        assert seen["query"] == long_query[: knowledge.MAX_QUERY_CHARS]
        assert seen["score_query"] == long_query
        assert len(seen["score_query"]) > len(seen["query"])

    def test_pick_miss_clips_a_long_query(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "x" * 500], capsys)
        assert rc == 0
        assert len(env["data"]["query"]) == knowledge.MAX_QUERY_CHARS

    def test_pick_hit_reports_zero_hit_false(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "lipsync"], capsys)
        assert rc == 0
        assert env["data"]["zero_hit"] is False

    def test_pick_resolves_a_phrased_request(self, tmp_path, monkeypatch, capsys):
        # Rule 1 sends the user's own words here, so a sentence must reach the
        # capability its alias is worded inside.
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "make me a talking head clip"], capsys)
        assert rc == 0
        assert env["data"]["capability"] == "lipsync"
        assert env["data"]["zero_hit"] is False

    def test_pick_with_a_blank_capability_lists_them(self, tmp_path, monkeypatch, capsys):
        # A blank argument means "no capability given", not a curation gap.
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick", "   "], capsys)
        assert rc == 0
        assert env["data"]["zero_hit"] is False
        assert "query" not in env["data"]

    def test_pick_without_a_capability_lists_them(self, tmp_path, monkeypatch, capsys):
        _env_bundle(tmp_path, monkeypatch)
        rc, env = _run(["pick"], capsys)
        assert rc == 0
        assert env["command"] == "knowledge pick"
        data = env["data"]
        assert [c["id"] for c in data["capabilities"]] == ["audio-generation", "lipsync"]
        assert all("description" in c for c in data["capabilities"])
        assert data["zero_hit"] is False
        _validate(data)

    def test_pick_without_a_capability_needs_a_bundle(self, capsys):
        rc, env = _run(["pick"], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unavailable"

    def test_pick_carries_the_row_best_for_capped(self, tmp_path, monkeypatch, capsys):
        # A routing opinion written only in the model row must reach the caller
        # of `knowledge pick`, since the pick's caveat is per capability.
        picks = [{"model": "x", "rank": 1}, {"model": "y", "rank": 2}, {"model": "z", "rank": 3}]
        models = {
            "x": {"id": "x", "best_for": ["multi-ref identity", "product shots", 7, "brand consistency"]},
            "y": {"id": "y", "status": "available"},
            "z": {"id": "z", "best_for": "not a list"},
        }
        p = tmp_path / "k.json"
        p.write_text(json.dumps({"models": models, "capabilities": {"c": {"id": "c", "picks": picks}}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        rc, env = _run(["pick", "c"], capsys)
        assert rc == 0
        by_model = {q["model"]: q for q in env["data"]["picks"]}
        assert by_model["x"]["best_for"] == ["multi-ref identity"]
        assert "best_for" not in by_model["y"]
        assert "best_for" not in by_model["z"]
        _validate(env["data"])

    def test_pick_superseded_by_reads_the_deprecations_list(self, tmp_path, monkeypatch, capsys):
        data = {
            "models": {},
            "deprecations": [{"id": "x", "superseded_by": "y"}],
            "capabilities": {"c": {"id": "c", "picks": [{"model": "x", "rank": 1}]}},
        }
        p = tmp_path / "k.json"
        p.write_text(json.dumps(data))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        _rc, env = _run(["pick", "c"], capsys)
        assert env["data"]["picks"][0]["superseded_by"] == "y"
        _validate(env["data"])

    def test_pick_payload_normalizes_rank_and_model(self, tmp_path, monkeypatch, capsys):
        picks = [
            {"model": "x", "rank": "1"},
            {"model": 7, "rank": 2},
            {"model": "y", "rank": 1.5, "route": 7, "template": [], "caveat": {}},
        ]
        cap = {"id": "c", "description": ["not", "text"], "as_of": 7, "picks": picks}
        models = {"y": {"id": "y", "status": 1, "superseded_by": ["z"]}}
        p = tmp_path / "k.json"
        p.write_text(json.dumps({"models": models, "capabilities": {"c": cap}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        rc, env = _run(["pick", "c"], capsys)
        assert rc == 0
        got = [(q["model"], q["rank"]) for q in env["data"]["picks"]]
        assert got == [("y", 1.5), (None, 2), ("x", None)]
        assert env["data"]["description"] is None and env["data"]["as_of"] is None
        top = env["data"]["picks"][0]
        assert [top[k] for k in ("route", "template", "caveat", "status", "superseded_by")] == [None] * 5
        _validate(env["data"])

    def test_pick_payload_carries_fits_verbatim(self, tmp_path, monkeypatch, capsys):
        fits = {"vram_gb": {"fp8": 12}, "credits_per_sec": 0.02, "max_refs": 1, "source": "measured"}
        models = {"x": {"id": "x", "fits": fits}, "y": {"id": "y"}}
        cap = {"id": "c", "picks": [{"model": "x", "rank": 1}, {"model": "y", "rank": 2}]}
        p = tmp_path / "k.json"
        p.write_text(json.dumps({"models": models, "capabilities": {"c": cap}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        rc, env = _run(["pick", "c"], capsys)
        assert rc == 0
        x, y = env["data"]["picks"]
        assert x["fits"] == fits
        assert "fits" not in y
        _validate(env["data"])

    def test_empty_fits_match_between_pick_cli_and_attached_model_rows(self, tmp_path, monkeypatch, capsys):
        models = {
            "empty": {"id": "empty", "aliases": ["Empty Fits Model"], "fits": {}},
            "absent": {"id": "absent", "aliases": ["Absent Fits Model"]},
        }
        cap = {"id": "c", "picks": [{"model": "empty", "rank": 1}, {"model": "absent", "rank": 2}]}
        path = tmp_path / "k.json"
        path.write_text(json.dumps({"models": models, "capabilities": {"c": cap}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(path))

        rc, env = _run(["pick", "c"], capsys)
        assert rc == 0
        picks = {entry["model"]: entry for entry in env["data"]["picks"]}
        assert picks["empty"]["fits"] == {}
        assert "fits" not in picks["absent"]
        _validate(env["data"])

        payload: dict = {}
        knowledge.attach(payload, queries=["Empty Fits Model", "Absent Fits Model"])
        attached = {entry["id"]: entry for entry in payload["knowledge"]["models"]}
        assert attached["empty"]["fits"] == {}
        assert "fits" not in attached["absent"]

    def test_resolve_pretty_tolerates_malformed_row_fields(self, tmp_path, monkeypatch, pretty_no_stdout):
        p = tmp_path / "k.json"
        p.write_text(json.dumps({"models": {"m": {"id": "m", "best_for": 5, "pitfalls": "ouch"}}}))
        monkeypatch.setenv(knowledge.ENV_FILE, str(p))
        result = CliRunner().invoke(knowledge_cmd.app, ["resolve", "m"], standalone_mode=False)
        assert result.exception is None, result.exception

    def test_pick_without_bundle(self, capsys):
        rc, env = _run(["pick", "lipsync"], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unavailable"

    def test_pretty_mode_writes_nothing_to_stdout(self, tmp_path, monkeypatch, pretty_no_stdout):
        _env_bundle(tmp_path, monkeypatch)
        for args in (["status"], ["resolve", "testvid"], ["pick", "lipsync"]):
            result = CliRunner().invoke(knowledge_cmd.app, args, standalone_mode=False)
            assert result.exception is None, result.exception

    def test_error_codes_registered(self):
        from comfy_cli import error_codes

        for code in ("knowledge_unavailable", "knowledge_unknown_model"):
            assert error_codes.is_registered(code)

    def test_fixture_manifest_matches_fixture(self):
        manifest = json.loads(FIXTURE_MANIFEST.read_text())
        raw = FIXTURE_KNOWLEDGE.read_bytes()
        assert manifest["files"]["knowledge.json"]["sha256"] == hashlib.sha256(raw).hexdigest()
        assert manifest["files"]["knowledge.json"]["bytes"] == len(raw)


class TestCapabilityCandidates:
    """Ranking behind the miss payload's suggestions.

    `_resolve_tokens` answers only when one capability wins outright, which is
    right for routing: a tie must not silently become a guess. The cost is that
    a tie used to produce nothing for the caller to act on. These are the rows
    that scored at all, so a tie turns into two suggestions.
    """

    def test_a_scoring_query_is_offered_as_a_candidate(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch)
        bundle = knowledge.load_bundle()
        assert knowledge.capability_candidates(bundle, "talking head video") == ["lipsync"]

    def test_a_query_touching_both_rows_offers_both_most_likely_first(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch)
        bundle = knowledge.load_bundle()
        assert knowledge.capability_candidates(bundle, "audio generation talking head") == [
            "audio-generation",
            "lipsync",
        ]

    def test_a_query_touching_nothing_offers_nothing(self, tmp_path, monkeypatch):
        """A guess is worse than an empty list; the caller still has the id list."""
        _env_bundle(tmp_path, monkeypatch)
        bundle = knowledge.load_bundle()
        assert knowledge.capability_candidates(bundle, "nope") == []

    @pytest.mark.parametrize("query", ["generate", "create a", "???", "!!!", "生成视频", " "])
    def test_a_query_with_no_scoring_tokens_returns_empty_not_none(self, tmp_path, monkeypatch, query):
        """The scorer's empty-count branch must stay a mapping.

        It used to be `_resolve_tokens`'s own early `return None`, absorbed by
        that function's `if not scored` guard. Sharing the scorer gave it a
        second caller with no such guard, so a query made only of filler or
        punctuation raised `AttributeError` on `.items()` instead of answering.
        """
        _env_bundle(tmp_path, monkeypatch)
        bundle = knowledge.load_bundle()
        assert knowledge.capability_candidates(bundle, query) == []
        assert knowledge._resolve_tokens(bundle, query) is None

    def test_the_list_is_bounded(self, tmp_path, monkeypatch):
        _env_bundle(tmp_path, monkeypatch)
        bundle = knowledge.load_bundle()
        assert knowledge.capability_candidates(bundle, "audio generation talking head", limit=1) == ["audio-generation"]
        assert knowledge.capability_candidates(bundle, "audio generation talking head", limit=0) == []

    def test_ranking_shares_one_implementation_with_the_resolver(self, tmp_path, monkeypatch):
        """The winner, when there is one, must be the candidate list's head.

        Two scoring loops would be free to disagree, and a disagreement here
        means the suggestion contradicts the routing. One function, asserted.
        """
        _env_bundle(tmp_path, monkeypatch)
        bundle = knowledge.load_bundle()
        for query in ("talking head video", "lip sync a photo", "audio generation talking head"):
            winner = knowledge._resolve_tokens(bundle, query)
            if winner is not None:
                assert knowledge.capability_candidates(bundle, query)[0] == winner


class TestPickCheckLocal:
    """`pick --check-local` against the fixture's lipsync table: oss picks testlx,
    testwan1-talk, testwan2 and testvoice carry templates; lipco-3, testface and
    testvid are partner picks and must never be checked."""

    OSS_TEMPLATES = ("video_testlx_ia2v", "video_testwan1_talk", "video_testwan2_s2v", "audio-testvoice_tts")

    @pytest.fixture(autouse=True)
    def _stubs(self, tmp_path, monkeypatch):
        from comfy_cli.command import templates as templates_cmd

        monkeypatch.delenv("COMFY_CACHE_DIR", raising=False)
        _env_bundle(tmp_path, monkeypatch)
        self.monkeypatch = monkeypatch
        self.templates_cmd = templates_cmd
        self.fetched: list[str] = []
        self.listed: list[str] = []
        self.undeclared_models = False
        self.set_gallery(self.OSS_TEMPLATES)
        self.set_installed({"checkpoints": []})
        monkeypatch.setattr(templates_cmd, "_cache_is_stale", lambda _path: False)

        def _fetch(name, **_kw):
            self.fetched.append(name)
            if name == "video_testwan1_talk" and self.undeclared_models:
                return json.dumps({"nodes": [{"id": 1, "type": "CheckpointLoaderSimple"}]}).encode()
            models = [{"name": f"{name}.safetensors", "directory": "checkpoints", "url": "https://example.test/m"}]
            if name == "video_testwan2_s2v":
                models.append({"name": "testwan2_vae.safetensors", "directory": "vae", "url": "https://example.test/v"})
            return json.dumps(
                {"nodes": [{"id": 1, "type": "CheckpointLoaderSimple", "properties": {"models": models}}]}
            ).encode()

        monkeypatch.setattr(templates_cmd, "_fetch_template_workflow", _fetch)

    def set_gallery(self, names, exc=None):
        def _load(_path, **kw):
            self.gallery_kwargs = kw
            if exc is not None:
                raise exc
            return [{"type": "video", "templates": [{"name": n} for n in names]}]

        self.monkeypatch.setattr(self.templates_cmd, "_load_gallery", _load)

    def set_installed(self, mapping_or_exc):
        def _list(_target, folder):
            self.listed.append(folder)
            if isinstance(mapping_or_exc, Exception):
                raise mapping_or_exc
            return mapping_or_exc.get(folder)

        self.monkeypatch.setattr(self.templates_cmd, "_list_local_folder", _list)

    def _picks(self, capsys, *extra):
        rc, env = _run(["pick", "lipsync", *extra], capsys)
        assert rc == 0
        _validate(env["data"])
        return env["data"], {p["model"]: p for p in env["data"]["picks"]}

    def test_flags_oss_picks_missing_model_files(self, capsys):
        self.set_installed({"checkpoints": ["video_testwan1_talk.safetensors"]})
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "ok"
        for model, count in (("testlx", 1), ("testwan2", 2), ("testvoice", 1)):
            assert by_model[model]["available_locally"] is False
            assert by_model[model]["unavailable_reason"] == knowledge.UNAVAILABLE_MISSING_MODELS
            assert by_model[model]["missing_models"] == count
        assert "available_locally" not in by_model["testwan1-talk"]
        for partner in ("lipco-3", "testface", "testvid"):
            assert "available_locally" not in by_model[partner]
        assert sorted(self.fetched) == sorted(self.OSS_TEMPLATES)
        assert self.listed == ["checkpoints", "vae"]
        assert self.gallery_kwargs == {"refresh": False, "background_ok": False}

    def test_template_missing_from_the_gallery_is_flagged_without_a_count(self, capsys):
        self.set_gallery([t for t in self.OSS_TEMPLATES if t != "video_testwan2_s2v"])
        self.set_installed({"checkpoints": [f"{t}.safetensors" for t in self.OSS_TEMPLATES]})
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "ok"
        assert by_model["testwan2"]["unavailable_reason"] == knowledge.UNAVAILABLE_TEMPLATE_NOT_FOUND
        assert "missing_models" not in by_model["testwan2"]
        assert [m for m, p in by_model.items() if "available_locally" in p] == ["testwan2"]

    def test_a_stale_gallery_index_leaves_a_template_it_lacks_unchecked(self, capsys, monkeypatch):
        monkeypatch.setattr(self.templates_cmd, "_cache_is_stale", lambda _path: True)
        self.set_gallery([t for t in self.OSS_TEMPLATES if t != "video_testwan2_s2v"])
        self.set_installed({"checkpoints": [f"{t}.safetensors" for t in self.OSS_TEMPLATES]})
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "ok"
        assert by_model["testwan2"]["local_check"] == "template_not_found"
        assert not any("available_locally" in p for p in by_model.values())

    def test_a_folder_the_server_does_not_have_gets_its_own_reason(self, capsys):
        self.set_installed({"checkpoints": [f"{t}.safetensors" for t in self.OSS_TEMPLATES]})
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "ok"
        assert by_model["testwan2"]["unavailable_reason"] == knowledge.UNAVAILABLE_MODEL_FOLDER_NOT_FOUND
        assert by_model["testwan2"]["missing_models"] == 1
        assert [m for m, p in by_model.items() if "available_locally" in p] == ["testwan2"]

    def test_a_loader_with_no_declared_models_is_unknown(self, capsys):
        self.undeclared_models = True
        self.set_installed({"checkpoints": [f"{t}.safetensors" for t in self.OSS_TEMPLATES], "vae": []})
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "ok"
        assert by_model["testwan1-talk"]["local_check"] == "unknown"
        assert "available_locally" not in by_model["testwan1-talk"]

    @pytest.mark.parametrize(
        "exc", [urllib.error.URLError("offline"), RuntimeError("HTTP 204"), ResponseTooLarge("too big")]
    )
    def test_a_failed_workflow_fetch_marks_only_that_pick_unchecked(self, capsys, monkeypatch, exc):
        real_fetch = self.templates_cmd._fetch_template_workflow

        def _fetch(name, **kw):
            if name == "video_testlx_ia2v":
                raise exc
            return real_fetch(name, **kw)

        monkeypatch.setattr(self.templates_cmd, "_fetch_template_workflow", _fetch)
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "ok"
        assert by_model["testlx"]["local_check"] == "template_fetch_failed"
        assert "available_locally" not in by_model["testlx"]
        assert "local_check" not in by_model["testwan2"]
        assert by_model["testwan2"]["missing_models"] == 2

    @pytest.mark.parametrize(
        "server_exc, code",
        [
            (urllib.error.URLError("connection refused"), "server_not_running"),
            (ResponseTooLarge("too big"), "model_listing_too_large"),
        ],
    )
    def test_a_server_failure_drops_flags_already_made(self, capsys, server_exc, code):
        # testlx is rank 1 and absent from the gallery, so it is flagged before the
        # first folder listing fails.
        self.set_gallery([t for t in self.OSS_TEMPLATES if t != "video_testlx_ia2v"])
        self.set_installed(server_exc)
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == code
        assert not any("available_locally" in p for p in by_model.values())

    @pytest.mark.parametrize(
        "gallery_exc", [urllib.error.URLError("offline"), RuntimeError("wrong-shape index"), ResponseTooLarge("big")]
    )
    def test_a_gallery_that_cannot_load_flags_nothing(self, capsys, gallery_exc):
        self.set_gallery((), exc=gallery_exc)
        data, by_model = self._picks(capsys, "--check-local")
        assert data["local_check"] == "gallery_load_failed"
        assert not any("available_locally" in p for p in by_model.values())

    def test_without_the_flag_nothing_is_checked(self, capsys):
        self.set_gallery((), exc=AssertionError("gallery touched without --check-local"))
        data, by_model = self._picks(capsys)
        assert "local_check" not in data
        assert self.fetched == []
        assert not any("available_locally" in p for p in by_model.values())

    def test_pretty_mode_with_the_flag(self, pretty_no_stdout):
        result = CliRunner().invoke(knowledge_cmd.app, ["pick", "lipsync", "--check-local"], standalone_mode=False)
        assert result.exception is None, result.exception


class TestVerbQueryLog:
    """SKILL.md rule 1 tells the agent a miss records the gap. The verbs are
    what it runs, so they have to feed the same log enrichment feeds."""

    @pytest.fixture
    def queries(self, monkeypatch):
        """Only the miss log. `track_command` fires its own event either way."""
        from comfy_cli import tracking

        seen: list[dict] = []
        monkeypatch.setattr(
            tracking,
            "track_event",
            lambda name, props=None, **kw: seen.append(props) if name == "knowledge_query" else None,
        )
        return seen

    def test_pick_logs_a_hit_as_a_namespaced_capability(self, tmp_path, monkeypatch, capsys, queries):
        _env_bundle(tmp_path, monkeypatch)
        _run(["pick", "lipsync"], capsys)
        assert len(queries) == 1
        assert queries[0]["command"] == "knowledge pick"
        assert queries[0]["queries"] == ["lipsync"]
        assert queries[0]["hit_ids"] == ["cap:lipsync"]
        assert queries[0]["zero_hit"] is False

    def test_pick_logs_a_phrase_under_the_capability_it_resolved_to(self, tmp_path, monkeypatch, capsys, queries):
        # The curation feed wants the phrase verbatim, filed under the id it
        # reached. Filing it under the phrase would make every wording its own row.
        _env_bundle(tmp_path, monkeypatch)
        _, env = _run(["pick", "make me a talking head clip"], capsys)
        assert env["data"]["capability"] == "lipsync"
        assert queries[0]["queries"] == ["make me a talking head clip"]
        assert queries[0]["hit_ids"] == ["cap:lipsync"]
        assert queries[0]["zero_hit"] is False

    def test_pick_logs_a_miss_with_the_clipped_query(self, tmp_path, monkeypatch, capsys, queries):
        _env_bundle(tmp_path, monkeypatch)
        _run(["pick", "z" * 500], capsys)
        assert queries[0]["hit_ids"] == []
        assert queries[0]["zero_hit"] is True
        assert queries[0]["queries"] == ["z" * knowledge.MAX_QUERY_CHARS]

    def test_resolve_logs_both_a_hit_and_a_miss(self, tmp_path, monkeypatch, capsys, queries):
        _env_bundle(tmp_path, monkeypatch)
        _run(["resolve", "testvid"], capsys)
        _run(["resolve", "zzzz"], capsys)
        assert len(queries) == 2
        assert queries[0]["command"] == "knowledge resolve"
        assert queries[0]["hit_ids"] == ["testvid"]
        assert queries[0]["zero_hit"] is False
        assert queries[1]["hit_ids"] == []
        assert queries[1]["zero_hit"] is True

    def test_the_bare_listing_asks_nothing_so_logs_nothing(self, tmp_path, monkeypatch, capsys, queries):
        _env_bundle(tmp_path, monkeypatch)
        _run(["pick"], capsys)
        assert queries == []


class TestNamedModelDisambiguation:
    """Missing family words warrant a choice, never an inferred model."""

    @pytest.fixture
    def named_bundle(self, monkeypatch):
        # Identity/aliases from comfy-knowledge v0.2.2 (7ee63b21a59b),
        # canon/models/image/qwen-image-2-1.yaml. Cloud's compiled bundle is
        # sha256 53a70dd644dbca30ad7c20b7f8bd8c00d154609ae1edf22e63aa834954f11d48.
        data = {
            "models": {
                "qwen-image-2-1": {
                    "id": "qwen-image-2-1",
                    "aliases": [
                        "Qwen Image 2.1",
                        "Qwen-Image-2.1",
                        "Qwen Image 2.1 T2I",
                        "Qwen Image 2.1 Edit",
                        "Qwen Image 2.1 Remove Background",
                        "Qwen Image 2.1 Turbo",
                        "Qwen-Image-2.1-Turbo",
                    ],
                },
                "qwen-image-2512": {"id": "qwen-image-2512"},
                "qwen-image-edit": {"id": "qwen-image-edit"},
            }
        }
        bundle = knowledge._index(data, None, source="env", stale=False, path="fixture", mtime=0.0)
        monkeypatch.setattr(knowledge, "load_bundle", lambda **kw: bundle)
        return bundle

    @pytest.mark.parametrize("query", ["Qwen 2.1", "QWEN-2-1", "qwen2.1"])
    def test_short_name_offers_canonical_id_without_resolving(self, named_bundle, query, capsys):
        assert knowledge.resolve_id(named_bundle, query) is None
        rc, env = _run(["resolve", query], capsys)
        assert rc == 1
        assert env["ok"] is False
        assert env["data"] is None
        assert env["error"]["code"] == "knowledge_unknown_model"
        assert env["error"]["details"]["candidate_ids"] == ["qwen-image-2-1"]
        assert "ask which model" in env["error"]["hint"]
        assert "qwen-image-2-1" in env["error"]["hint"]

    @pytest.mark.parametrize("query", ["Qwen Image 2.1", "qwen-image-2-1", "QWEN IMAGE 2.1 TURBO"])
    def test_full_name_still_resolves(self, named_bundle, query, capsys):
        rc, env = _run(["resolve", query], capsys)
        assert rc == 0
        assert env["data"]["id"] == "qwen-image-2-1"
        _validate(env["data"])

    @pytest.mark.parametrize(
        "query",
        [
            "Qwen VL 2.1",
            "Qwen text 2.1",
            "Qwen 2.10",
            "Qwen 21",
            "Qwen 1.2",
            "Qwen 2",
            "Qwen",
            "other 2.1",
            "unknown-pm2214",
            "",
            "Qwen" + " " * knowledge.MAX_QUERY_CHARS + "2.1",
            "Qwen 文本 2.1",
            "Qwen 2.1β",
            "Qwen 2.1２",
            "Qwen 2.1K",
            "Qwen 2.1İ",
            "Qwen\u0301 2.1",
            "Qw\u200den 2.1",
            "Qwеn 2.1",  # Cyrillic e
        ],
    )
    def test_unknown_or_different_family_version_stays_unknown(self, named_bundle, query, capsys):
        rc, env = _run(["resolve", query], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unknown_model"
        assert env["error"]["details"].get("candidate_ids", []) == []
        assert "ask which model" not in env["error"]["hint"]

    @pytest.mark.parametrize(
        "alias",
        [
            "Qwen Image 文本 2.1",
            "Qwen Image 2.1β",
            "Qwen Image 2.1２",
            "Qwen Image 2.1²",
            "Qwen Image 2.1K",
            "Qwen Image 2.1İ",
            "Qwen\u0301 Image 2.1",
            "Qw\u200den Image 2.1",
            "Qwеn Image 2.1",
        ],
    )
    @pytest.mark.parametrize("top_level", [False, True])
    def test_unicode_aliases_cannot_offer_ascii_candidates(self, monkeypatch, capsys, alias, top_level):
        data = {"models": {"opaque-model": {"aliases": [] if top_level else [alias]}}}
        if top_level:
            data["aliases"] = {alias: "opaque-model"}
        bundle = knowledge._index(data, None, source="env", stale=False, path="fixture", mtime=0.0)
        monkeypatch.setattr(knowledge, "load_bundle", lambda **kw: bundle)
        rc, env = _run(["resolve", "Qwen 2.1"], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unknown_model"
        assert env["error"]["details"].get("candidate_ids", []) == []
        assert "ask which model" not in env["error"]["hint"]
        # Suggestion eligibility must not change declared alias resolution.
        for spelling in (alias, alias.lower(), alias.upper()):
            assert knowledge.resolve_id(bundle, spelling) == "opaque-model"
            rc, env = _run(["resolve", spelling], capsys)
            assert rc == 0
            assert env["data"]["id"] == "opaque-model"

    @pytest.mark.parametrize("top_level", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_candidate_alias_collisions_preserve_resolution_precedence(self, top_level, reverse):
        pairs = [("Qwen Image 2.1K", "opaque-unicode"), ("Qwen Image 2.1k", "opaque-ascii")]
        if reverse:
            pairs.reverse()
        data = {"models": {mid: {"aliases": [] if top_level else [alias]} for alias, mid in pairs}}
        if top_level:
            data["aliases"] = dict(pairs)
        b = knowledge._index(data, None, source="env", stale=False, path="fixture", mtime=0)
        assert knowledge.resolve_id(b, "Qwen Image 2.1k") == pairs[0][1]
        assert knowledge.model_candidates(b, "Qwen 2.1") == (["opaque-ascii"] if reverse else [])

    @pytest.mark.parametrize("reverse", [False, True])
    def test_eligible_spelling_for_same_target_still_offers_candidate(self, reverse):
        aliases = ["Qwen Image 2.1K", "Qwen Image 2.1k"]
        if reverse:
            aliases.reverse()
        b = knowledge._index(
            {"models": {"opaque-model": {"aliases": aliases}}},
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0,
        )
        assert knowledge.model_candidates(b, "Qwen 2.1") == ["opaque-model"]
        assert knowledge.resolve_id(b, aliases[0]) == "opaque-model"

    def test_canonical_and_top_level_aliases_keep_precedence(self):
        b = knowledge._index(
            {
                "models": {
                    "qwen-image-2-1": {},
                    "opaque-model": {"aliases": ["qwen-image-2-1", "Qwen Text 2.1"]},
                },
                "aliases": {"qwen-image-2-1": "opaque-model", "Qwen Text 2.1": "qwen-image-2-1"},
            },
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0,
        )
        assert knowledge.resolve_id(b, "qwen-image-2-1") == "qwen-image-2-1"
        assert knowledge.resolve_id(b, "Qwen Text 2.1") == "qwen-image-2-1"
        assert knowledge.model_candidates(b, "Qwen 2.1") == ["qwen-image-2-1"]

    def test_case_distinct_canonical_candidates_resolve_to_their_own_rows(self, monkeypatch, capsys):
        """A suggestion is actionable only when its exact id returns that id's row."""
        ids = ["QWEN-IMAGE-2-1", "qwen-image-2-1"]
        b = knowledge._index(
            {
                "models": {
                    ids[0]: {"owner": "upper"},
                    ids[1]: {"owner": "lower", "aliases": ["Qwen Photo 2.1"]},
                }
            },
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0,
        )
        monkeypatch.setattr(knowledge, "load_bundle", lambda **kw: b)

        rc, env = _run(["resolve", "Qwen 2.1"], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unknown_model"
        assert env["error"]["details"]["candidate_ids"] == sorted(ids)
        for model_id in env["error"]["details"]["candidate_ids"]:
            assert knowledge.resolve_id(b, model_id) == model_id
            rc, resolved = _run(["resolve", model_id], capsys)
            assert rc == 0
            assert resolved["data"]["id"] == model_id
            assert resolved["data"]["model"]["owner"] == ("upper" if model_id == ids[0] else "lower")

        # Case folding cannot choose between distinct canonical ids. This is
        # still an unknown-model error, not a fuzzy or single-candidate resolve.
        ambiguous = "QwEn-ImAgE-2-1"
        assert ambiguous not in b.models
        assert knowledge.resolve_id(b, ambiguous) is None
        rc, env = _run(["resolve", ambiguous], capsys)
        assert rc == 1
        assert env["error"]["code"] == "knowledge_unknown_model"

    def test_raw_unicode_model_id_cannot_offer_ascii_candidates(self):
        mid = "Qwen Image 2.1K"
        b = knowledge._index({"models": {mid: {}}}, None, source="env", stale=False, path="fixture", mtime=0)
        assert knowledge.resolve_id(b, mid) == mid
        assert knowledge.model_candidates(b, "Qwen 2.1") == []

    @pytest.mark.parametrize("separator", ["\u00a0", "–", "—", "“", "™", "®"])
    def test_unicode_separators_and_symbols_remain_suggestible(self, separator):
        b = knowledge._index(
            {"models": {"qwen-image-2-1": {"aliases": [f"Qwen Image 2.1 {separator} Master"]}}},
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0,
        )
        assert knowledge.model_candidates(b, f"Qwen{separator} 2.1") == ["qwen-image-2-1"]

    def test_future_image_vl_and_text_models_remain_an_explicit_choice(self, monkeypatch, capsys):
        # Synthetic future catalog: no preference for Image, VL, or text.
        ids = ["qwen-image-2-1", "qwen-vl-2-1", "qwen-text-2-1"]
        b = knowledge._index(
            {"models": {mid: {"id": mid} for mid in ids}},
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0.0,
        )
        monkeypatch.setattr(knowledge, "load_bundle", lambda **kw: b)
        rc, env = _run(["resolve", "Qwen 2.1"], capsys)
        assert rc == 1
        assert env["error"]["details"]["candidate_ids"] == sorted(ids)
        assert "ask which model" in env["error"]["hint"]
        assert knowledge.resolve_id(b, "Qwen 2.1") is None
        assert knowledge.model_candidates(b, "Qwen VL 2.1") == ["qwen-vl-2-1"]

    def test_candidate_aliases_follow_trimmed_final_resolution(self):
        b = knowledge._index(
            {
                "models": {
                    "acme-pro-2-1": {},
                    "acme-lite-2-1": {"aliases": [" acme-pro-2-1"]},
                }
            },
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0.0,
        )
        assert knowledge.resolve_id(b, " acme-pro-2-1") == "acme-pro-2-1"
        assert knowledge.model_candidates(b, "Acme Pro 2.1") == ["acme-pro-2-1"]

    @pytest.mark.parametrize("padded_id", [" acme-pro-2-1", "acme-pro-2-1 "])
    @pytest.mark.parametrize("with_trimmed_twin", [False, True])
    def test_loaded_candidates_resolve_back_to_their_own_rows(
        self, tmp_path, monkeypatch, capsys, padded_id, with_trimmed_twin
    ):
        canonical_id = "acme-pro-2-1"
        case_ids = ["ACME-CASE-2-1", "acme-case-2-1"]
        models = {
            padded_id: {"owner": "padded", "aliases": ["Acme Special 2.1"]},
            case_ids[0]: {"owner": "upper"},
            case_ids[1]: {"owner": "lower", "aliases": ["Acme Normal 2.1", "Acme—Symbol 2.1"]},
        }
        if with_trimmed_twin:
            models[canonical_id] = {"owner": "canonical"}
        data = {
            "models": models,
            "aliases": {
                "Acme Featured 2.1": padded_id,
                "Acme Missing 2.1": "missing-row",
                "CJK 文本 9.9": canonical_id,
            },
        }
        path = tmp_path / "candidate-knowledge.json"
        path.write_text(json.dumps(data))
        monkeypatch.setenv(knowledge.ENV_FILE, str(path))

        bundle = knowledge.load_bundle()
        assert bundle is not None
        expected_ids = {padded_id, *case_ids}
        expected_candidates = sorted(case_ids)
        if with_trimmed_twin:
            expected_ids.add(canonical_id)
            expected_candidates.append(canonical_id)
            expected_candidates.sort()
        assert set(bundle.models) == expected_ids
        resolved_padded_id = canonical_id if with_trimmed_twin else padded_id
        assert knowledge.resolve_id(bundle, padded_id) == resolved_padded_id
        assert knowledge.resolve(bundle, padded_id) is bundle.models[resolved_padded_id]
        assert knowledge.resolve_id(bundle, "  Acme Normal 2.1 ") == case_ids[1]
        assert knowledge.resolve_id(bundle, "Acme Missing 2.1") is None
        assert knowledge.resolve_id(bundle, "AcMe-CaSe-2-1") is None
        assert knowledge.model_candidates(bundle, "CJK 文本 9.9") == []

        candidates = knowledge.model_candidates(bundle, "Acme 2.1")
        assert knowledge.model_candidates(bundle, "Acme—2.1") == candidates
        assert candidates == expected_candidates

        rc, unknown = _run(["resolve", "Acme 2.1"], capsys)
        assert rc == 1
        assert unknown["error"]["details"]["candidate_ids"] == expected_candidates
        for model_id in candidates:
            assert knowledge.resolve_id(bundle, model_id) == model_id
            assert knowledge.resolve(bundle, model_id) is bundle.models[model_id]
            rc, resolved = _run(["resolve", model_id], capsys)
            assert rc == 0
            assert resolved["data"]["id"] == model_id

    @pytest.mark.parametrize("control", ["\x00", "\t", "\n", "\x7f"])
    def test_ascii_controls_cannot_influence_query_or_alias_suggestions(self, tmp_path, monkeypatch, capsys, control):
        safe_id = "acme-safe-2-1"
        control_id = "opaque-control-target"
        control_alias = f"Acme{control}Control 2.1"
        path = tmp_path / "control-candidate-knowledge.json"
        path.write_text(
            json.dumps(
                {
                    "models": {
                        safe_id: {"aliases": ["Acme Safe 2.1"]},
                        control_id: {"aliases": [control_alias]},
                    }
                }
            )
        )
        monkeypatch.setenv(knowledge.ENV_FILE, str(path))

        bundle = knowledge.load_bundle()
        assert bundle is not None
        assert set(bundle.models) == {safe_id, control_id}
        assert knowledge.resolve_id(bundle, control_alias) == control_id
        assert knowledge.model_candidates(bundle, "Acme 2.1") == [safe_id]
        assert knowledge.model_candidates(bundle, f"Acme{control} 2.1") == []

        rc, unknown = _run(["resolve", "Acme 2.1"], capsys)
        assert rc == 1
        assert unknown["error"]["details"]["candidate_ids"] == [safe_id]
        rc, control_unknown = _run(["resolve", f"Acme{control} 2.1"], capsys)
        assert rc == 1
        assert control_unknown["error"]["details"].get("candidate_ids", []) == []
        rc, resolved = _run(["resolve", control_alias], capsys)
        assert rc == 0
        assert resolved["data"]["id"] == control_id

    def test_candidates_skip_aliases_that_target_a_missing_row(self):
        b = knowledge._index(
            {
                "models": {"acme-2-1": {"id": "acme-2-1"}},
                "aliases": {"Acme Missing 2.1": "missing-row"},
            },
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0.0,
        )
        assert knowledge.model_candidates(b, "Acme 2.1") == ["acme-2-1"]

    def test_candidates_are_general_sorted_bounded_and_deduplicated(self):
        ids = [f"acme-variant{letter}-2-1" for letter in "hgfedcba"]
        missing_id = "aaa-missing-row"
        b = knowledge._index(
            {
                "models": {mid: {"id": mid, "aliases": [mid.upper(), mid.replace("-", " ") + " turbo"]} for mid in ids},
                "aliases": {"Acme Missing 2.1": missing_id},
            },
            None,
            source="env",
            stale=False,
            path="fixture",
            mtime=0.0,
        )
        # If the missing-row guard regresses, this id sorts into (not beyond)
        # the returned window, making the equality below fail decisively.
        assert missing_id < sorted(ids)[4]
        assert knowledge.model_candidates(b, "Acme 2.1") == sorted(ids)[:5]
        boundary_query = "Acme 2.1".ljust(knowledge.MAX_QUERY_CHARS)
        assert len(boundary_query) == 200
        assert knowledge.model_candidates(b, boundary_query) == sorted(ids)[:5]
        assert knowledge.model_candidates(b, boundary_query + " ") == []


@pytest.mark.parametrize(
    ("query", "expected", "inverse"),
    [
        ("convert video to an image", None, "image-to-video"),
        ("convert videos to an image", None, "image-to-video"),
        ("image from video", None, "image-to-video"),
        ("turn a video into an image", None, "image-to-video"),
        ("audio to video", None, "text-to-audio"),
        ("image to text", None, "text-to-image"),
        # text-in-image is a legitimate nondirectional alternative for these
        # word pairs, so neither generation capability should win outright.
        ("create an image from text", None, None),
        ("text into an image", None, None),
        ("put text in image", "text-in-image", None),
        ("add text to this image", None, None),
        ("put text into an image", None, None),
        ("add audio to a video", "text-to-audio", None),
        ("text into speech", "text-to-speech", "speech-to-text"),
        ("text from speech", "speech-to-text", "text-to-speech"),
        ("turn an image into a video", "image-to-video", None),
        ("make a video from this image", "image-to-video", None),
        ("video to audio", "text-to-audio", None),
    ],
)
def test_pick_respects_conversion_direction(tmp_path, monkeypatch, capsys, query, expected, inverse):
    path = _env_bundle(tmp_path, monkeypatch, manifest=None)
    data = json.loads(path.read_text())
    data["capabilities"] = {
        cid: {"id": cid, "description": cid, "picks": []}
        for cid in (
            "image-to-video",
            "text-to-speech",
            "speech-to-text",
            "text-to-audio",
            "text-to-image",
            "text-in-image",
        )
    }
    data["capabilities"]["text-to-audio"]["aliases"] = ["Video to Audio"]
    path.write_text(json.dumps(data))
    rc, envelope = _run(["pick", query], capsys)
    assert rc == 0
    result = envelope["data"]
    _validate(result)
    assert result["zero_hit"] is (expected is None)
    assert result.get("capability") == expected
    bundle = knowledge.load_bundle()
    assert knowledge._lookup(bundle, [query])[1] == ([expected] if expected else [])
    if inverse:
        assert inverse not in {row["id"] for row in result.get("candidates", [])}
        assert inverse not in knowledge.capability_candidates(bundle, query)


@pytest.mark.parametrize(
    "query",
    [
        "do not add a watermark, convert video to image",
        "do not add a watermark; convert video to image",
        "do not add a watermark. convert video to image",
        "do not add a watermark, then convert video to image",
    ],
)
def test_unrelated_placement_clause_does_not_disable_conversion_direction(tmp_path, monkeypatch, capsys, query):
    path = _env_bundle(tmp_path, monkeypatch, manifest=None)
    data = json.loads(path.read_text())
    data["capabilities"] = {
        "image-to-video": {
            "id": "image-to-video",
            "description": "image-to-video",
            "picks": [],
        }
    }
    path.write_text(json.dumps(data))

    rc, envelope = _run(["pick", query], capsys)
    bundle = knowledge.load_bundle()
    assert bundle is not None
    assert (
        rc,
        envelope["data"]["zero_hit"],
        envelope["data"].get("capability"),
        [row["id"] for row in envelope["data"].get("candidates", [])],
        knowledge._lookup(bundle, [query])[1],
        knowledge.capability_candidates(bundle, query),
    ) == (0, True, None, [], [], [])


def test_directional_aliases_preserve_direction_and_nondirectional_alternatives(tmp_path, monkeypatch, capsys):
    path = _env_bundle(tmp_path, monkeypatch, manifest=None)
    data = json.loads(path.read_text())
    data["capabilities"] = {
        "illustration": {
            "id": "illustration",
            "aliases": ["Image from Text", "Text into Image"],
            "description": "illustration",
            "picks": [],
        },
        "image-to-text": {"id": "image-to-text", "description": "image-to-text", "picks": []},
        "text-to-image": {"id": "text-to-image", "description": "text-to-image", "picks": []},
        "text-in-image": {"id": "text-in-image", "description": "text-in-image", "picks": []},
        "text-image-pair": {
            "id": "text-image-pair",
            "aliases": ["Text Image"],
            "description": "text-image-pair",
            "picks": [],
        },
        "poster-layout": {
            "id": "poster-layout",
            "aliases": ["Image Layout"],
            "description": "poster-layout",
            "picks": [],
        },
    }
    path.write_text(json.dumps(data))

    bundle = knowledge.load_bundle()
    assert bundle is not None

    for query in ("please make image from text", "please turn text into image"):
        rc, envelope = _run(["pick", query], capsys)
        assert rc == 0
        result = envelope["data"]
        _validate(result)
        assert result["zero_hit"] is False
        assert result["capability"] == "illustration"
        assert knowledge._lookup(bundle, [query])[1] == ["illustration"]
        candidates = knowledge.capability_candidates(bundle, query)
        assert candidates[0] == "illustration"
        assert "image-to-text" not in candidates
        assert "poster-layout" not in candidates

    exact_alias = " IMAGE---FROM___TEXT "
    rc, envelope = _run(["pick", exact_alias], capsys)
    assert rc == 0
    assert envelope["data"]["capability"] == "illustration"
    assert knowledge._lookup(bundle, [exact_alias])[1] == ["illustration"]

    inverse_query = "please make text from image"
    assert knowledge._lookup(bundle, [inverse_query])[1] == []
    inverse_candidates = knowledge.capability_candidates(bundle, inverse_query)
    assert "image-to-text" in inverse_candidates
    assert "illustration" not in inverse_candidates

    query = "text into an image"
    rc, envelope = _run(["pick", query], capsys)
    assert rc == 0
    assert envelope["data"]["zero_hit"] is True
    assert knowledge._lookup(bundle, [query])[1] == []
    candidates = set(knowledge.capability_candidates(bundle, query))
    assert {"text-to-image", "text-in-image", "text-image-pair"} <= candidates
    assert "image-to-text" not in candidates
    assert "poster-layout" not in candidates
    assert {row["id"] for row in envelope["data"]["candidates"]} == candidates

    for query in (
        "add text to this image",
        "put text into an image",
        "insert text into an image",
        "overlay text into an image",
        "place text into an image",
        "attach text to an image",
        "do not add text to this image",
    ):
        rc, envelope = _run(["pick", query], capsys)
        assert rc == 0
        assert envelope["data"]["zero_hit"] is True
        assert knowledge._lookup(bundle, [query])[1] == []
        candidates = set(knowledge.capability_candidates(bundle, query))
        assert {"text-to-image", "text-in-image", "text-image-pair"} <= candidates
        assert "poster-layout" not in candidates
        assert {row["id"] for row in envelope["data"]["candidates"]} == candidates


def test_directional_alias_with_descriptive_words_filters_inverse_everywhere(tmp_path, monkeypatch, capsys):
    """Direction belongs to the conversion pair, not the alias's full word multiset."""
    path = _env_bundle(tmp_path, monkeypatch, manifest=None)
    data = json.loads(path.read_text())
    data["models"] = {"video-model": {"id": "video-model"}}
    data["capabilities"] = {
        "image-to-video": {
            "id": "image-to-video",
            # The aliases include a repeated media word and another conversion
            # pair. Neither may hide the inverse image/video direction inside a
            # larger alias word multiset.
            "aliases": ["Convert Image to Video", "Convert Image to Video with Video", "Convert Audio to Video"],
            "description": "convert an image into a video",
            "picks": [{"model": "video-model", "rank": 1}],
        }
    }
    path.write_text(json.dumps(data))
    query = "convert video to image"

    rc, envelope = _run(["pick", query], capsys)
    bundle = knowledge.load_bundle()
    payload: dict = {}
    knowledge.attach(payload, command="models search", queries=[query], thin=True)

    assert bundle is not None
    assert (
        rc,
        envelope["data"]["zero_hit"],
        envelope["data"].get("capability"),
        [row["id"] for row in envelope["data"].get("candidates", [])],
        knowledge._lookup(bundle, [query])[1],
        knowledge.capability_candidates(bundle, query),
        payload["knowledge"]["hit_ids"],
        payload["knowledge"]["uncurated_queries"],
    ) == (0, True, None, [], [], [], [], [query])


def test_unused_nondirectional_alias_does_not_veto_unrelated_winning_spelling(tmp_path, monkeypatch, capsys):
    """Only the spelling that earned the winning score can trigger the pair-only veto."""
    path = _env_bundle(tmp_path, monkeypatch, manifest=None)
    data = json.loads(path.read_text())
    data["models"] = {"poster-model": {"id": "poster-model"}}
    data["capabilities"] = {
        "text-to-image": {"id": "text-to-image", "description": "text-to-image", "picks": []},
        "poster-layout": {
            "id": "poster-layout",
            "aliases": ["Text Image"],
            "description": "poster-layout",
            "picks": [{"model": "poster-model", "rank": 1}],
        },
    }
    path.write_text(json.dumps(data))
    query = "convert text to image for poster layout"

    rc, envelope = _run(["pick", query], capsys)
    bundle = knowledge.load_bundle()
    payload: dict = {}
    knowledge.attach(payload, command="models search", queries=[query], thin=True)

    assert bundle is not None
    assert (
        rc,
        envelope["data"]["zero_hit"],
        envelope["data"].get("capability"),
        [row["id"] for row in envelope["data"].get("candidates", [])],
        knowledge._lookup(bundle, [query])[1],
        knowledge.capability_candidates(bundle, query)[0],
        payload["knowledge"]["hit_ids"],
        "uncurated_queries" in payload["knowledge"],
    ) == (0, False, "poster-layout", [], ["poster-layout"], "poster-layout", ["cap:poster-layout"], False)


def test_alias_with_multiple_conversion_pairs_rejects_any_reversed_pair():
    bundle = knowledge._index(
        {
            "models": {},
            "capabilities": {
                "studio-converter": {
                    "aliases": ["Convert Image to Video and Audio to Speech"],
                    "description": "studio converter",
                    "picks": [],
                }
            },
        },
        None,
        source="env",
        stale=False,
        path="fixture",
        mtime=0,
    )
    query = "convert video to image and audio to speech"

    assert knowledge._resolve_tokens(bundle, query) is None
    assert knowledge.capability_candidates(bundle, query) == []
