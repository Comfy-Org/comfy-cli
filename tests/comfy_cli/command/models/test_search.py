"""Tests for ``comfy models`` — live discovery against /api/assets + /api/experiment/models.

All HTTP is mocked: tests own a small set of fixture payloads modeled on real
cloud responses. The asset fixtures intentionally exercise both metadata bags
(``user_metadata`` and ``metadata``), the tag conventions (``models`` +
type-tag), and the sparse-field pattern (``base_model`` populated on only some
entries).
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from typing import Any

import pytest
from typer.testing import CliRunner

from comfy_cli.caller import Caller
from comfy_cli.command.models import search as search_cmd
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer

# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_singleton():
    reset_renderer_for_testing()
    yield
    reset_renderer_for_testing()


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


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    _force_json_renderer()
    runner = CliRunner()
    result = runner.invoke(search_cmd.app, args, standalone_mode=False)
    captured = capsys.readouterr().out
    if not captured.strip():
        captured = result.stdout or ""
    assert captured.strip(), f"no envelope on stdout (rc={result.exit_code}, exc={result.exception})"
    return json.loads(captured.strip().splitlines()[-1])


def _fake_resp(body: bytes, status: int = 200):
    """Build a minimal urlopen-compatible response object."""

    class _Resp:
        def __init__(self):
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n: int | None = None):
            return body if n is None else body[:n]

    return _Resp()


# Cloud /api/experiment/models — list-of-dicts shape.
_CLOUD_FOLDERS = [
    {"name": "checkpoints", "folders": ["checkpoints"]},
    {"name": "loras", "folders": ["loras"]},
    {"name": "vae", "folders": ["vae"]},
]

# Local /models — flat-string-list shape (older ComfyUI servers also serve dicts;
# both shapes are accepted by the normalizer).
_LOCAL_FOLDERS = ["checkpoints", "loras", "vae"]


_CLOUD_FILES_LORAS = [
    {"name": "wan2.2_t2v_lightx2v.safetensors", "pathIndex": 0},
    {"name": "flux1-redux-dev.safetensors", "pathIndex": 0},
    {"name": "z-image-turbo-rank64.safetensors", "pathIndex": 0},
]


# A local install as the bug report found it: the interesting models (flux, ltx) live
# OUTSIDE `checkpoints`, spread across diffusion_models / loras / vae.
_LOCAL_SEARCH_FOLDERS = ["checkpoints", "diffusion_models", "loras", "vae"]

_LOCAL_FILES_BY_FOLDER: dict[str, list[dict[str, Any]]] = {
    # Real checkpoint filenames — the separators (`_`, `-`, `.`) and the
    # word order are what a whole-string substring match cannot cope with.
    "checkpoints": [
        {"name": "sd_xl_base_1.0.safetensors", "pathIndex": 0},
        {"name": "sd_xl_refiner_1.0.safetensors", "pathIndex": 0},
        {"name": "v1-5-pruned.ckpt", "pathIndex": 0},
    ],
    "diffusion_models": [
        {"name": "flux1-dev.safetensors", "pathIndex": 0},
        {"name": "ltx-video-2b-v0.9.safetensors", "pathIndex": 0},
        {"name": "ltxv-13b-0.9.7-dev.safetensors", "pathIndex": 0},
    ],
    "loras": [{"name": "ltx-lora-detail.safetensors", "pathIndex": 0}],
    "vae": [{"name": "ltx-vae.safetensors", "pathIndex": 0}],
}


def _local_routes() -> dict[str, Any]:
    """Routes for a local `models search`: the per-folder listings, then `/models`.

    Order matters — `_patch_urlopen` matches URL substrings first-wins, and the
    bare `/models` needle would otherwise swallow every `/models/<folder>` hit.
    """
    routes: dict[str, Any] = {f"127.0.0.1:8188/api/models/{f}": files for f, files in _LOCAL_FILES_BY_FOLDER.items()}
    routes["127.0.0.1:8188/api/models"] = _LOCAL_SEARCH_FOLDERS
    return routes


_ASSETS_RESPONSE = {
    "assets": [
        {
            "id": "11111111-1111-1111-1111-111111111111",
            "name": "wan2.2_t2v_lightx2v.safetensors",
            "display_name": "Wan 2.2 LightX2V",
            "size": 295_146_208,
            "tags": ["models", "loras"],
            "user_metadata": {"filename": "wan2.2_t2v_lightx2v.safetensors"},
            "metadata": {
                "repo_url": "https://huggingface.co/example/wan",
                "preview_url": "https://example.com/preview.webp",
                # base_model deliberately omitted — exercises the sparse path.
            },
            "preview_url": "https://example.com/preview.webp",
            "is_immutable": True,
            "created_at": "2026-05-10T00:00:00Z",
            "updated_at": "2026-05-10T00:00:00Z",
        },
        {
            "id": "22222222-2222-2222-2222-222222222222",
            "name": "flux1-redux-dev.safetensors",
            "display_name": "Flux Redux",
            "size": 800_000_000,
            "tags": ["models", "style_models"],
            "user_metadata": {},
            "metadata": {
                "base_model": "Flux.1 D",
                "repo_url": "https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev",
                "trained_words": ["redux", "blend"],
            },
            "preview_url": None,
            "is_immutable": False,
            "created_at": "2026-05-11T00:00:00Z",
            "updated_at": "2026-05-11T00:00:00Z",
        },
    ],
    "total": 2,
    "has_more": False,
}


@pytest.fixture
def cloud_target(monkeypatch: pytest.MonkeyPatch):
    """Pin ``resolve_target(where='cloud')`` to a known cloud target with an API key."""
    from comfy_cli.target import Target

    fake = Target(
        kind="cloud",
        base_url="https://cloud.example.com",
        path_prefix="/api",
        history_path="history_v2",
        jobs_path="jobs",
        api_key="test-api-key",
    )
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: fake)
    monkeypatch.setattr("comfy_cli.command.models.search.resolve_target", lambda **kw: fake, raising=False)
    return fake


@pytest.fixture
def local_target(monkeypatch: pytest.MonkeyPatch):
    from comfy_cli.target import Target

    fake = Target(
        kind="local",
        base_url="http://127.0.0.1:8188",
        path_prefix="/api",
        history_path="history",
        host="127.0.0.1",
        port=8188,
    )
    monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: fake)
    monkeypatch.setattr("comfy_cli.command.models.search.resolve_target", lambda **kw: fake, raising=False)
    return fake


def _patch_urlopen(monkeypatch: pytest.MonkeyPatch, routes: dict[str, Any]):
    """Wire urlopen to a URL→body lookup. Body is JSON-encoded.

    Substring matching: the first registered URL substring that matches wins.
    Unknown URLs raise so we never silently pass on a typo'd path. A ``bytes``
    payload is served verbatim, so a test can hand back a body that is not
    valid JSON (or not valid UTF-8) at all.
    """
    calls = []

    def _fake(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append({"url": url, "headers": dict(req.headers) if hasattr(req, "headers") else {}})
        for needle, payload in routes.items():
            if needle in url:
                if isinstance(payload, Exception):
                    raise payload
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                return _fake_resp(body)
        raise AssertionError(f"unexpected URL hit by mock: {url}")

    # ``_http_get_json`` routes every request through the shared
    # ``comfy_cli.http.request_json``, which opens via the module's
    # ``_AUTHED_OPENER`` (built with NoRedirectHandler); the fake still
    # receives a ``Request`` object, so the route-matching above is unchanged.
    import comfy_cli.http as http_mod

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", _fake)
    return calls


# ---------------------------------------------------------------------------
# list-folders
# ---------------------------------------------------------------------------


class TestListFolders:
    def test_cloud_happy_path(self, cloud_target, monkeypatch, capsys):
        calls = _patch_urlopen(monkeypatch, {"/api/experiment/models": _CLOUD_FOLDERS})
        env = _run(["list-folders", "--where", "cloud"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["mode"] == "cloud"
        assert env["data"]["count"] == 3
        names = [f["name"] for f in env["data"]["folders"]]
        assert names == ["checkpoints", "loras", "vae"]
        # Auth header is set on cloud.
        assert any(h.get("X-api-key") or h.get("X-Api-Key") for h in [c["headers"] for c in calls])

    def test_local_happy_path(self, local_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local"], capsys)
        assert env["ok"] is True
        assert env["data"]["mode"] == "local"
        # The string-list shape normalizes to [{name, subfolders=[]}].
        assert env["data"]["folders"][0] == {"name": "checkpoints", "subfolders": []}

    def test_cloud_http_error_decodes_body(self, cloud_target, monkeypatch, capsys):
        # Shared `_emit_http_error` path: cloud code + truncated/decoded body in details.
        err = urllib.error.HTTPError("https://x", 502, "Bad Gateway", {}, io.BytesIO(b'{"error": "upstream"}'))
        _patch_urlopen(monkeypatch, {"/api/experiment/models": err})
        env = _run(["list-folders", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"
        assert env["error"]["details"]["status"] == 502
        assert env["error"]["details"]["body"] == '{"error": "upstream"}'

    def test_local_http_error_uses_server_not_running(self, local_target, monkeypatch, capsys):
        # Same shared path, local branch: code flips to server_not_running.
        err = urllib.error.HTTPError("http://x", 500, "Server Error", {}, io.BytesIO(b"boom"))
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188/api/models": err})
        env = _run(["list-folders", "--where", "local"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "server_not_running"
        assert env["error"]["details"]["status"] == 500
        assert env["error"]["details"]["body"] == "boom"


class TestSearchUnreachableLocalHint:
    """A refused local connection is a stopped server, not an auth problem."""

    def test_local_refused_points_at_launch_or_cloud(self, local_target, monkeypatch, capsys):
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188": err})
        env = _run(["search", "--text", "flux", "--where", "local"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "server_not_running"
        assert "comfy launch" in env["error"]["hint"]
        assert "--where cloud" in env["error"]["hint"]
        assert "auth" not in env["error"]["hint"]

    def test_comfy_mcp_caller_omits_the_cloud_clause(self, local_target, monkeypatch, capsys):
        # comfy-mcp declares COMFY_USER_AGENT=comfy-mcp and its tools cannot pass --where.
        monkeypatch.setenv("COMFY_WHERE", "local")
        monkeypatch.setenv("COMFY_USER_AGENT", "comfy-mcp")
        err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188": err})
        env = _run(["search", "--text", "flux"], capsys)
        assert env["error"]["code"] == "server_not_running"
        assert "comfy launch" in env["error"]["hint"]
        assert "--where cloud" not in env["error"]["hint"]

    def test_shell_user_pinning_local_keeps_the_cloud_clause(self, local_target, monkeypatch, capsys):
        # A person who sets COMFY_WHERE=local can still run --where cloud.
        monkeypatch.setenv("COMFY_WHERE", "local")
        for var in ("COMFY_USER_AGENT", "AI_AGENT", "CLAUDECODE"):
            monkeypatch.delenv(var, raising=False)
        err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188": err})
        env = _run(["search", "--text", "flux"], capsys)
        assert env["error"]["code"] == "server_not_running"
        assert "--where cloud" in env["error"]["hint"]

    def test_global_where_flag_keeps_the_cloud_clause(self, local_target, monkeypatch):
        from comfy_cli.cmdline import app

        # The root callback writes os.environ directly, so register the key for teardown.
        monkeypatch.setenv("COMFY_WHERE", "local")
        err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188": err})

        result = CliRunner().invoke(app, ["--json", "--where", "local", "models", "search", "--text", "flux"])

        assert result.exit_code == 1, result.output
        env = json.loads(result.stdout.strip().splitlines()[-1])
        assert env["error"]["code"] == "server_not_running"
        assert "--where cloud" in env["error"]["hint"]

    def test_local_timeout_is_not_a_stopped_server(self, local_target, monkeypatch, capsys):
        err = urllib.error.URLError(TimeoutError("timed out"))
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188": err})
        env = _run(["search", "--text", "flux", "--where", "local"], capsys)
        hint = env["error"]["hint"]
        assert "comfy launch" not in hint
        assert "auth" not in hint
        assert "did not respond" in hint

    def test_remote_local_host_refused_does_not_say_launch(self, monkeypatch, capsys):
        from comfy_cli.target import Target

        lan = Target(
            kind="local",
            base_url="http://192.168.1.50:8188",
            path_prefix="",
            history_path="history",
            host="192.168.1.50",
            port=8188,
        )
        monkeypatch.setattr("comfy_cli.target.resolve_target", lambda **kw: lan)
        monkeypatch.setattr("comfy_cli.command.models.search.resolve_target", lambda **kw: lan, raising=False)
        err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        _patch_urlopen(monkeypatch, {"192.168.1.50:8188": err})
        env = _run(["search", "--text", "flux", "--where", "local"], capsys)
        hint = env["error"]["hint"]
        assert "comfy launch" not in hint
        assert "192.168.1.50" in hint
        assert "auth" not in hint

    def test_local_http_error_hint_has_no_auth(self, local_target, monkeypatch, capsys):
        err = urllib.error.HTTPError("http://127.0.0.1:8188/api/models/nope", 404, "Not Found", {}, None)
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188": err})
        env = _run(["search", "--text", "flux", "--type", "nope", "--where", "local"], capsys)
        assert env["ok"] is False
        assert "auth" not in env["error"]["hint"]
        assert "list-folders" in env["error"]["hint"]

    def test_cloud_unreachable_keeps_auth_hint(self, cloud_target, monkeypatch, capsys):
        err = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        _patch_urlopen(monkeypatch, {"/api/": err})
        env = _run(["search", "--text", "flux", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"
        assert "comfy launch" not in env["error"]["hint"]


class TestMalformedResponseEnvelopes:
    """Regression: an oversize or undecodable body must be an envelope, not a traceback.

    Before the shared ``request_json`` migration, ``_http_get_json`` raised a
    bare ``ValueError`` past the cap and let ``UnicodeDecodeError`` escape from
    ``json.loads`` — neither is in the callers' ``(URLError, OSError,
    JSONDecodeError)`` tuple, so both crashed the CLI with a traceback and no
    ``--json`` envelope at all.
    """

    def test_oversize_response_yields_envelope_not_traceback(self, cloud_target, monkeypatch, capsys):
        monkeypatch.setattr(search_cmd, "_MAX_RESPONSE_BYTES", 4)
        _patch_urlopen(monkeypatch, {"/api/experiment/models": _CLOUD_FOLDERS})
        env = _run(["list-folders", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"
        # The helper's message is interpolated into the envelope, so it stays informative.
        assert "byte cap" in env["error"]["message"]

    def test_oversize_response_local_uses_server_not_running(self, local_target, monkeypatch, capsys):
        monkeypatch.setattr(search_cmd, "_MAX_RESPONSE_BYTES", 4)
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "server_not_running"

    def test_non_utf8_response_yields_envelope_not_traceback(self, cloud_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"/api/experiment/models": b"\xff\xfe\x00not json"})
        env = _run(["list-folders", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"

    def test_unparseable_response_yields_envelope_not_traceback(self, cloud_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"/api/experiment/models": b"<html>not json</html>"})
        env = _run(["list-folders", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"

    def test_literal_null_body_yields_envelope(self, cloud_target, monkeypatch, capsys):
        # The one intentional behavior change of the shared-helper migration:
        # ``request_json`` cannot distinguish a literal JSON ``null`` from an
        # unparseable body, so both become None and _http_get_json raises. Before,
        # `list-folders` reported ok:true with count 0 for a `null` body — which
        # silently presented a malformed response as "this backend has no folders".
        _patch_urlopen(monkeypatch, {"/api/experiment/models": b"null"})
        env = _run(["list-folders", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"

    def test_empty_response_yields_envelope_not_attribute_error(self, cloud_target, monkeypatch, capsys):
        # `models show` calls body.get() on the parsed result; an empty body used
        # to reach that as None. It now surfaces as a decode-family envelope.
        _patch_urlopen(monkeypatch, {"/api/assets": b""})
        env = _run(["show", "flux1-dev", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"

    @pytest.mark.parametrize(
        ("args", "route"),
        [
            (["list-folders", "--where", "cloud"], "/api/experiment/models"),
            (["list-folder", "loras", "--where", "cloud"], "/api/experiment/models/loras"),
            (["search", "--where", "cloud"], "/api/assets"),
            (["show", "flux1-dev", "--where", "cloud"], "/api/assets"),
        ],
    )
    def test_every_call_site_routes_oversize_to_envelope(self, args, route, cloud_target, monkeypatch, capsys):
        # Each of the four handlers wrapping _http_get_json must catch
        # ResponseTooLarge; an uncaught one would be a traceback, not an envelope.
        monkeypatch.setattr(search_cmd, "_MAX_RESPONSE_BYTES", 4)
        _patch_urlopen(monkeypatch, {route: {"assets": [], "total": 0}})
        env = _run(args, capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "cloud_http_error"


# ---------------------------------------------------------------------------
# list-folder
# ---------------------------------------------------------------------------


class TestListFolder:
    def test_cloud_lists_files(self, cloud_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"/api/experiment/models/loras": _CLOUD_FILES_LORAS})
        env = _run(["list-folder", "loras", "--where", "cloud"], capsys)
        assert env["ok"] is True
        assert env["data"]["folder"] == "loras"
        assert env["data"]["total"] == 3
        names = [f["name"] for f in env["data"]["files"]]
        assert "wan2.2_t2v_lightx2v.safetensors" in names

    def test_limit_caps_results(self, cloud_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"/api/experiment/models/loras": _CLOUD_FILES_LORAS})
        env = _run(["list-folder", "loras", "--where", "cloud", "--limit", "1"], capsys)
        assert env["data"]["total"] == 3
        assert env["data"]["shown"] == 1
        assert len(env["data"]["files"]) == 1

    def test_404_surfaces_folder_not_found(self, cloud_target, monkeypatch, capsys):
        err = urllib.error.HTTPError("https://x/folder", 404, "Not Found", {}, io.BytesIO(b'{"error": "nope"}'))
        _patch_urlopen(monkeypatch, {"/api/experiment/models/ghost": err})
        env = _run(["list-folder", "ghost", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "folder_not_found"

    def test_folder_name_with_space_is_accepted_and_encoded(self, local_target, monkeypatch, capsys):
        """A user-configured folder like `my loras` lists, matching what `search --where local` finds."""
        routes = {"127.0.0.1:8188/api/models/my%20loras": [{"name": "ltx-custom.safetensors", "pathIndex": 0}]}
        calls = _patch_urlopen(monkeypatch, routes)
        env = _run(["list-folder", "my loras", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [c["url"] for c in calls] == ["http://127.0.0.1:8188/api/models/my%20loras"]
        # The payload echoes the decoded name the user typed, not the wire form.
        assert env["data"]["folder"] == "my loras"
        assert [f["name"] for f in env["data"]["files"]] == ["ltx-custom.safetensors"]

    @pytest.mark.parametrize(
        "folder",
        [
            "SDXL (base)",  # parentheses
            "モデル",  # non-ASCII
            "_hidden",  # leading underscore — rejected by the old strict regex
            "a?b#c",  # URL-significant characters, neutralized by percent-encoding
        ],
    )
    def test_non_traversal_folder_names_are_accepted(self, local_target, monkeypatch, capsys, folder):
        segment = urllib.parse.quote(folder, safe="")
        calls = _patch_urlopen(monkeypatch, {f"127.0.0.1:8188/api/models/{segment}": []})
        env = _run(["list-folder", folder, "--where", "local"], capsys)
        assert env["ok"] is True, env
        # Every character that could re-shape the request is encoded away.
        assert [c["url"] for c in calls] == [f"http://127.0.0.1:8188/api/models/{segment}"]
        assert env["data"]["folder"] == folder

    @pytest.mark.parametrize("folder", ["../../etc", "..", "a/b", "a\\b", ""])
    def test_traversal_shapes_still_rejected(self, local_target, monkeypatch, capsys, folder):
        """Relaxing the charset must not relax the traversal guard — and no request is issued."""
        calls = _patch_urlopen(monkeypatch, {})
        env = _run(["list-folder", folder, "--where", "local"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "invalid_argument"
        assert calls == []

    @pytest.mark.parametrize("folder", ["%2e%2e%2fetc", "%2E%2E%2Fetc", "a%00b", "a\r\nX-Evil: 1"])
    def test_encoded_traversal_and_injection_shapes_are_neutralized(self, local_target, monkeypatch, capsys, folder):
        """`%` and control characters are no longer charset-rejected, so encoding must defuse them.

        These are the shapes the old strict regex blocked incidentally. The
        traversal guard alone lets them through — `..` and `/` are not
        *literally* present — so the percent-encoding in `list_folder_cmd` is
        what keeps them inside one path segment: `%` becomes `%25`, so an
        encoded `../` can never be decoded back into one by the server.
        """
        segment = urllib.parse.quote(folder, safe="")
        calls = _patch_urlopen(monkeypatch, {f"127.0.0.1:8188/api/models/{segment}": []})
        env = _run(["list-folder", folder, "--where", "local"], capsys)
        assert env["ok"] is True, env
        url = calls[0]["url"]
        assert url == f"http://127.0.0.1:8188/api/models/{segment}"
        # Exactly one layer of encoding: the server decodes back to the literal
        # folder name the user asked for, never to a traversal or a new header.
        assert urllib.parse.unquote(segment) == folder
        # And nothing escaped the segment on the wire.
        assert url.count("/") == 5  # http:// + /127.0.0.1:8188 + /api + /models + /<segment>
        assert not any(c in url for c in "\r\n\x00")

    @pytest.mark.parametrize("folder", ["model..v2", "my..folder", "..hidden", "trailing.."])
    def test_dots_inside_a_name_are_not_traversal(self, local_target, monkeypatch, capsys, folder):
        """Only the exact segments `.`/`..` are dot-segments; `..` mid-name is an ordinary name.

        A substring `".." not in value` guard silently skipped these on the
        `search --where local` walk and rejected them outright here, even though
        `/models/model..v2` resolves to exactly that folder — no resolver rewrites it.
        """
        segment = urllib.parse.quote(folder, safe="")
        calls = _patch_urlopen(monkeypatch, {f"127.0.0.1:8188/api/models/{segment}": []})
        env = _run(["list-folder", folder, "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [c["url"] for c in calls] == [f"http://127.0.0.1:8188/api/models/{segment}"]
        assert env["data"]["folder"] == folder

    @pytest.mark.parametrize("folder", [".", ".."])
    def test_bare_dot_segments_are_rejected(self, local_target, monkeypatch, capsys, folder):
        """`.` and `..` are rewritten by a URL resolver, so they can't stay one segment.

        `quote(..., safe="")` leaves `.` untouched, so a bare `.` would reach the
        server as `/models/.` and normalize back to the `/models` *collection* —
        rendering the folder list as if it were a file listing.
        """
        calls = _patch_urlopen(monkeypatch, {})
        env = _run(["list-folder", folder, "--where", "local"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "invalid_argument"
        assert calls == []

    def test_undecodable_argv_bytes_error_cleanly(self, local_target, monkeypatch, capsys):
        """A non-UTF-8 filename from argv must be `invalid_argument`, not a traceback.

        Python decodes undecodable argv bytes into lone surrogates (PEP 383
        `surrogateescape`). `quote(..., safe="")` raises `UnicodeEncodeError` on
        those, and it runs *before* `list_folder_cmd`'s try block — so without a
        guard the CLI dies with an uncaught stack trace.
        """
        calls = _patch_urlopen(monkeypatch, {})
        env = _run(["list-folder", "a\udcffb", "--where", "local"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "invalid_argument"
        assert calls == []


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


class TestSearch:
    def test_cloud_returns_enriched_rows(self, cloud_target, monkeypatch, capsys):
        calls = _patch_urlopen(monkeypatch, {"/api/assets": _ASSETS_RESPONSE})
        env = _run(["search", "--text", "flux", "--limit", "5", "--where", "cloud"], capsys)
        assert env["ok"] is True
        assert env["data"]["mode"] == "cloud"
        assert env["data"]["total"] == 2
        rows = env["data"]["rows"]
        # The `metadata.base_model` field was populated for flux, sparse for wan.
        flux = next(r for r in rows if r["name"] == "flux1-redux-dev.safetensors")
        wan = next(r for r in rows if r["name"] == "wan2.2_t2v_lightx2v.safetensors")
        assert flux["base_model"] == "Flux.1 D"
        assert wan["base_model"] is None  # sparse — mirrors real cloud data
        # Source URL falls back from repo_url
        assert flux["source_url"].startswith("https://huggingface.co/")
        # The type is derived from the first non-"models" tag.
        assert wan["type"] == "loras"
        assert flux["type"] == "style_models"
        # The query string carried name_contains + include_tags=models.
        url = calls[0]["url"]
        assert "name_contains=flux" in url
        # include_tags is comma-separated (URL-encoded) per the cloud OpenAPI
        # spec — exploded form is rejected by /api/assets with HTTP 400.
        assert "include_tags=models" in url

    def test_cloud_type_filter_appends_tag(self, cloud_target, monkeypatch, capsys):
        calls = _patch_urlopen(monkeypatch, {"/api/assets": _ASSETS_RESPONSE})
        _run(["search", "--type", "lora", "--where", "cloud"], capsys)
        url = calls[0]["url"]
        # Comma-separated form: include_tags=models,loras (URL-encoded as %2C).
        assert "include_tags=models%2Cloras" in url

    def test_local_falls_back_to_folder_listing(self, local_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "sd_xl", "--where", "local"], capsys)
        assert env["ok"] is True
        assert env["data"]["mode"] == "local"
        rows = env["data"]["rows"]
        assert [r["name"] for r in rows] == ["sd_xl_base_1.0.safetensors", "sd_xl_refiner_1.0.safetensors"]
        assert rows[0]["type"] == "checkpoints"
        # Local has no enrichment.
        assert rows[0]["base_model"] is None
        assert rows[0]["source_url"] is None

    def test_local_text_filter_is_client_side(self, local_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "flux", "--where", "local"], capsys)
        names = [r["name"] for r in env["data"]["rows"]]
        # Flux lives in diffusion_models, not checkpoints — it must still be found.
        assert names == ["flux1-dev.safetensors"]
        assert env["data"]["rows"][0]["type"] == "diffusion_models"

    def test_local_text_matches_across_folders(self, local_target, monkeypatch, capsys):
        """Every on-disk ltx* file is returned, whatever folder it lives in."""
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        rows = env["data"]["rows"]
        by_name = {r["name"]: r["type"] for r in rows}
        assert by_name == {
            "ltx-video-2b-v0.9.safetensors": "diffusion_models",
            "ltxv-13b-0.9.7-dev.safetensors": "diffusion_models",
            "ltx-lora-detail.safetensors": "loras",
            "ltx-vae.safetensors": "vae",
        }
        # `tags` mirrors the source folder, and `total` counts every cross-folder match.
        assert all(r["tags"] == [r["type"]] for r in rows)
        assert env["data"]["total"] == 4
        assert env["data"]["shown"] == 4

    @pytest.mark.parametrize(
        "query",
        [
            pytest.param("sdxl base", id="squashed-then-raw"),
            pytest.param("base sdxl", id="reversed-order"),
            pytest.param("xl base", id="partial-word"),
            pytest.param("SDXL Base", id="uppercase"),
            pytest.param("sd-xl base", id="wrong-separator"),
        ],
    )
    def test_local_text_is_token_and_separator_insensitive(self, local_target, monkeypatch, capsys, query):
        """Multi-word queries match `sd_xl_base_1.0.safetensors`.

        None of these exist as a contiguous substring of the filename — the old
        whole-string test returned nothing for every one of them.
        """
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", query, "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [r["name"] for r in env["data"]["rows"]] == ["sd_xl_base_1.0.safetensors"]
        assert env["data"]["total"] == 1

    def test_local_single_token_still_matches_every_file(self, local_target, monkeypatch, capsys):
        """A one-word query keeps its old substring reach — `xl` finds both sd_xl files."""
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "xl", "--type", "checkpoint", "--where", "local"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == [
            "sd_xl_base_1.0.safetensors",
            "sd_xl_refiner_1.0.safetensors",
        ]
        assert env["data"]["total"] == 2

    def test_local_squashing_can_match_across_a_separator(self, local_target, monkeypatch, capsys):
        """Documented widening: squashing the name joins words, so `xl` also hits `ltx-lora`.

        `ltx-lora-detail` squashes to `ltxloradetail`, which contains `xl` across
        the `x`/`l` seam. Deliberate: the squashed pass is what makes `sdxl` find
        `sd_xl_...`, and the same collapse cannot distinguish a seam from a real
        word boundary. Over-returning on a short token is the acceptable side of
        this trade — under-returning is the reported bug.
        """
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "xl", "--where", "local"], capsys)
        assert "ltx-lora-detail.safetensors" in [r["name"] for r in env["data"]["rows"]]

    def test_local_single_token_regression_across_separators(self, local_target, monkeypatch, capsys):
        """`pruned` still finds `v1-5-pruned.ckpt` — the `-`-separated name is untouched."""
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "pruned", "--where", "local"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["v1-5-pruned.ckpt"]
        assert env["data"]["total"] == 1

    def test_local_all_tokens_must_match(self, local_target, monkeypatch, capsys):
        """Token-AND, not token-OR: `base` alone hits, `base nonexistent` must not."""
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "base nonexistent", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["rows"] == []
        assert env["data"]["total"] == 0

    def test_local_no_match_returns_zero(self, local_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "nonexistent", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["rows"] == []
        assert env["data"]["total"] == 0

    @pytest.mark.parametrize(
        "query",
        [
            pytest.param("---", id="hyphens"),
            # `.` and `-` are the dangerous ones: they are substrings of nearly
            # every real filename, so testing them raw made them wildcards.
            pytest.param(".", id="single-dot"),
            pytest.param("-", id="single-hyphen"),
            pytest.param("_", id="underscore"),
            pytest.param("   ", id="whitespace-only"),
        ],
    )
    def test_local_unmatchable_text_returns_zero(self, local_target, monkeypatch, capsys, query):
        """`--text` that holds no matchable token filters everything out.

        A separator-only token squashes to `""`, a substring of every name, and
        matching it raw is no better — `.` hits every file with an extension.
        Such a query is a filter nothing satisfies, *not* the absence of one, so
        it must not degrade into a whole-catalog dump.
        """
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", query, "--limit", "100", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["rows"] == []
        assert env["data"]["total"] == 0

    def test_local_stray_separator_token_does_not_zero_the_query(self, local_target, monkeypatch, capsys):
        """`sd - xl` must not AND in a literal `-` that `sd_xl_base...` fails.

        The separator-only token is dropped, so this reads as `sd` AND `xl` —
        the same result as `sd xl`.
        """
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "sd - xl", "--type", "checkpoint", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [r["name"] for r in env["data"]["rows"]] == [
            "sd_xl_base_1.0.safetensors",
            "sd_xl_refiner_1.0.safetensors",
        ]

    def test_local_empty_text_lists_everything(self, local_target, monkeypatch, capsys):
        """`--text ""` is falsy, so it is "no filter" — as on cloud, which sends no
        `name_contains` for it. Whitespace-only is the separate case above."""
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "", "--limit", "100", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["total"] == sum(len(f) for f in _LOCAL_FILES_BY_FOLDER.values())

    def test_local_token_and_still_walks_every_folder(self, local_target, monkeypatch, capsys):
        """PR #603's multi-folder walk is unchanged: no `--type` still fetches every folder."""
        calls = _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "ltx 0.9", "--where", "local"], capsys)
        # `0.9` squashes to `09`, so it matches `v0.9` and `0.9.7` in either form.
        assert [r["name"] for r in env["data"]["rows"]] == [
            "ltx-video-2b-v0.9.safetensors",
            "ltxv-13b-0.9.7-dev.safetensors",
        ]
        # One folder-list call plus one listing per advertised folder.
        assert [c["url"] for c in calls] == [
            "http://127.0.0.1:8188/api/models",
            *[f"http://127.0.0.1:8188/api/models/{f}" for f in _LOCAL_SEARCH_FOLDERS],
        ]

    def test_local_type_still_scopes_to_one_folder(self, local_target, monkeypatch, capsys):
        calls = _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "ltx", "--type", "lora", "--where", "local"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["ltx-lora-detail.safetensors"]
        # Exactly one fetch, of /models/loras — no folder-list walk.
        assert [c["url"] for c in calls] == ["http://127.0.0.1:8188/api/models/loras"]

    def test_local_folder_fetch_error_is_skipped(self, local_target, monkeypatch, capsys):
        routes = _local_routes()
        routes["127.0.0.1:8188/api/models/vae"] = urllib.error.HTTPError(
            "http://127.0.0.1:8188/api/models/vae", 404, "Not Found", {}, io.BytesIO(b"nope")
        )
        _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is True
        # The vae hit is gone; the other folders' matches still come back.
        assert [r["name"] for r in env["data"]["rows"]] == [
            "ltx-video-2b-v0.9.safetensors",
            "ltxv-13b-0.9.7-dev.safetensors",
            "ltx-lora-detail.safetensors",
        ]
        assert env["data"]["total"] == 3

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(urllib.error.URLError("connection refused"), id="urlerror"),
            pytest.param(OSError("socket hung up"), id="oserror"),
            pytest.param(json.JSONDecodeError("Expecting value", "<html>", 0), id="html-proxy-page"),
            pytest.param(ValueError("response exceeds 67108864 byte cap"), id="oversize-cap"),
        ],
    )
    def test_local_folder_transport_errors_are_skipped(self, local_target, monkeypatch, capsys, failure):
        """Every way `_http_get_json` can fail on ONE folder is tolerated, not fatal.

        The walk used to catch only `HTTPError`, so a hung folder or a proxy
        serving an HTML error page aborted the entire multi-folder search.
        """
        routes = _local_routes()
        routes["127.0.0.1:8188/api/models/vae"] = failure
        _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [r["name"] for r in env["data"]["rows"]] == [
            "ltx-video-2b-v0.9.safetensors",
            "ltxv-13b-0.9.7-dev.safetensors",
            "ltx-lora-detail.safetensors",
        ]
        assert env["data"]["total"] == 3

    def test_local_folder_name_with_space_is_walked_and_encoded(self, local_target, monkeypatch, capsys):
        """A user-configured folder like `my loras` is searched, not silently skipped."""
        # Built explicitly (not via `_local_routes`) so the per-folder needle is
        # registered before the bare `/models` one — first-wins substring match.
        routes = {
            "127.0.0.1:8188/api/models/my%20loras": [{"name": "ltx-custom.safetensors", "pathIndex": 0}],
            "127.0.0.1:8188/api/models": ["my loras"],
        }
        calls = _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [r["name"] for r in env["data"]["rows"]] == ["ltx-custom.safetensors"]
        # The segment is percent-encoded on the wire but decoded in the payload.
        assert [c["url"] for c in calls[1:]] == ["http://127.0.0.1:8188/api/models/my%20loras"]
        assert env["data"]["rows"][0]["type"] == "my loras"
        assert env["data"]["rows"][0]["tags"] == ["my loras"]

    def test_local_type_with_space_scopes_to_that_folder(self, local_target, monkeypatch, capsys):
        """`--type "my loras"` is an unmapped passthrough — it must scope, not error."""
        routes = {"127.0.0.1:8188/api/models/my%20loras": [{"name": "ltx-custom.safetensors", "pathIndex": 0}]}
        calls = _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--type", "my loras", "--where", "local"], capsys)
        assert env["ok"] is True, env
        # Scoped: the bare `/models` folder listing is never fetched.
        assert [c["url"] for c in calls] == ["http://127.0.0.1:8188/api/models/my%20loras"]
        assert [r["name"] for r in env["data"]["rows"]] == ["ltx-custom.safetensors"]
        assert env["data"]["rows"][0]["type"] == "my loras"

    def test_local_type_traversal_still_rejected(self, local_target, monkeypatch, capsys):
        calls = _patch_urlopen(monkeypatch, {})
        env = _run(["search", "--text", "ltx", "--type", "../../etc", "--where", "local"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "invalid_argument"
        assert calls == []

    def test_local_type_undecodable_argv_bytes_error_cleanly(self, local_target, monkeypatch, capsys):
        """`--type` reaches `quote` via `_local_folder_matches`, whose handler misses this.

        `search`'s except clause catches `json.JSONDecodeError` but not bare
        `ValueError`, so the `UnicodeEncodeError` a surrogate raises would escape
        uncaught. The guard rejects it up front instead.
        """
        calls = _patch_urlopen(monkeypatch, {})
        env = _run(["search", "--text", "ltx", "--type", "a\udcffb", "--where", "local"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "invalid_argument"
        assert calls == []

    def test_local_walk_skips_undecodable_server_folder_name(self, local_target, monkeypatch, capsys):
        """A server-advertised name carrying a lone surrogate is skipped, not fatal.

        `json.loads('"\\udcff"')` yields a lone surrogate, so this shape is
        reachable from a malicious or buggy backend. The walk must drop just that
        folder and still return every other folder's models.
        """
        routes = {
            "127.0.0.1:8188/api/models/loras": [{"name": "ltx-lora-detail.safetensors", "pathIndex": 0}],
            "127.0.0.1:8188/api/models": ["loras", "bad\udcffname"],
        }
        calls = _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert [r["name"] for r in env["data"]["rows"]] == ["ltx-lora-detail.safetensors"]
        # The undecodable folder is never fetched at all.
        assert [c["url"] for c in calls] == [
            "http://127.0.0.1:8188/api/models",
            "http://127.0.0.1:8188/api/models/loras",
        ]

    def test_local_non_string_entry_name_is_skipped(self, local_target, monkeypatch, capsys):
        """A server sending a non-string `name` must not crash the walk or the sort."""
        routes = _local_routes()
        routes["127.0.0.1:8188/api/models/vae"] = [{"name": 1234, "pathIndex": 0}, {"name": "ltx-vae.safetensors"}]
        _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert "ltx-vae.safetensors" in [r["name"] for r in env["data"]["rows"]]
        assert all(isinstance(r["name"], str) for r in env["data"]["rows"])

    def test_local_limit_caps_rows_but_not_total(self, local_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "ltx", "--limit", "2", "--where", "local"], capsys)
        assert env["data"]["shown"] == 2
        assert len(env["data"]["rows"]) == 2
        assert env["data"]["total"] == 4

    @pytest.mark.parametrize("extra", [[], ["--type", "lora"]])
    def test_local_negative_limit_yields_no_rows_not_a_negative_slice(self, local_target, monkeypatch, capsys, extra):
        """`--limit -1` must not silently drop the *last* row via a negative slice."""
        _patch_urlopen(monkeypatch, _local_routes())
        env = _run(["search", "--text", "ltx", "--limit", "-1", "--where", "local", *extra], capsys)
        assert env["ok"] is True, env
        assert env["data"]["rows"] == []
        assert env["data"]["shown"] == 0
        # `total` still reports every match behind the cap.
        assert env["data"]["total"] == (1 if extra else 4)

    def test_local_unsafe_folder_name_is_skipped(self, local_target, monkeypatch, capsys):
        """A server-advertised folder that can't be a URL path segment is skipped, not fatal."""
        routes = _local_routes()
        routes["127.0.0.1:8188/api/models"] = ["../../etc", "loras"]
        calls = _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is True
        assert [r["name"] for r in env["data"]["rows"]] == ["ltx-lora-detail.safetensors"]
        assert not any("etc" in c["url"] for c in calls)

    def test_local_duplicate_folder_is_fetched_once(self, local_target, monkeypatch, capsys):
        """A folder listed twice by the server must not double-count its files."""
        routes = _local_routes()
        routes["127.0.0.1:8188/api/models"] = ["loras", "loras", "vae"]
        calls = _patch_urlopen(monkeypatch, routes)
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["ltx-lora-detail.safetensors", "ltx-vae.safetensors"]
        assert env["data"]["total"] == 2
        assert sum(1 for c in calls if c["url"].endswith("/models/loras")) == 1

    def test_local_folder_list_error_surfaces_server_not_running(self, local_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188/api/models": urllib.error.URLError("connection refused")})
        env = _run(["search", "--text", "ltx", "--where", "local"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "server_not_running"

    def test_cloud_http_error_decodes_body(self, cloud_target, monkeypatch, capsys):
        # Shared `_emit_http_error` path via the search handler.
        err = urllib.error.HTTPError("https://x", 400, "Bad Request", {}, io.BytesIO(b'{"detail": "bad tag"}'))
        _patch_urlopen(monkeypatch, {"/api/assets": err})
        env = _run(["search", "--text", "flux", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "cloud_http_error"
        assert env["error"]["details"]["status"] == 400
        assert env["error"]["details"]["body"] == '{"detail": "bad tag"}'


# Cloud asset names as the catalog actually spells them: separators sit wherever
# the uploader put them, and the display name a user types ("MiniMax H3") never
# appears verbatim in the filename.
_CLOUD_CATALOG = [
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "minimax_music3_dit_fp16.safetensors",
    "sd_xl_base_1.0.safetensors",
    "wan2.2_t2v_lightx2v.safetensors",
    "flux1-dev.safetensors",
]


def _patch_asset_server(monkeypatch: pytest.MonkeyPatch, names: list[str]):
    """Serve /api/assets the way the real server filters it.

    ``name_contains`` is ONE case-insensitive substring over the whole name
    (ingest's ``NameContainsFold``), paged by ``limit``/``offset`` with
    ``has_more``. Returns the parsed query of every request made.
    """
    queries: list[dict[str, list[str]]] = []

    def _fake(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        queries.append(query)
        needle = (query.get("name_contains") or [""])[0].lower()
        limit = int((query.get("limit") or ["20"])[0])
        offset = int((query.get("offset") or ["0"])[0])
        hits = [n for n in names if needle in n.lower()]
        page = hits[offset : offset + limit]
        body = {
            "assets": [{"name": n, "tags": ["models", "diffusion_models"]} for n in page],
            "total": len(hits),
            "has_more": offset + len(page) < len(hits),
        }
        return _fake_resp(json.dumps(body).encode())

    import comfy_cli.http as http_mod

    monkeypatch.setattr(http_mod._AUTHED_OPENER, "open", _fake)
    return queries


class TestCloudSearchTokens:
    """Cloud `--text` matches the way local does: every word, separators ignored."""

    def test_display_name_with_a_space_finds_the_underscored_file(self, cloud_target, monkeypatch, capsys):
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "MiniMax H3", "--where", "cloud"], capsys)
        assert env["ok"] is True, env
        assert sorted(r["name"] for r in env["data"]["rows"]) == [
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        ]
        assert env["data"]["total"] == 2

    def test_version_written_with_a_space_matches_the_joined_spelling(self, cloud_target, monkeypatch, capsys):
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "wan 2.2", "--where", "cloud"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["wan2.2_t2v_lightx2v.safetensors"]

    def test_every_word_must_match(self, cloud_target, monkeypatch, capsys):
        """`minimax h3` must not return `minimax_music3` just because it shares the first word."""
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "minimax h3", "--where", "cloud"], capsys)
        assert "minimax_music3_dit_fp16.safetensors" not in [r["name"] for r in env["data"]["rows"]]

    def test_pages_past_rows_the_words_reject_to_fill_the_limit(self, cloud_target, monkeypatch, capsys):
        """The server filters on one word, so its first page can be all rejects."""
        names = [f"minimax_music3_variant{i}.safetensors" for i in range(30)] + [
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        ]
        _patch_asset_server(monkeypatch, names)
        env = _run(["search", "--text", "minimax h3", "--limit", "5", "--where", "cloud"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["minimax_h3_ref2va_pruned_int8_convrot.safetensors"]

    def test_single_word_query_is_sent_to_the_server_unchanged(self, cloud_target, monkeypatch, capsys):
        queries = _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "flux", "--where", "cloud"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["flux1-dev.safetensors"]
        assert queries[0]["name_contains"] == ["flux"]
        assert len(queries) == 1

    def test_one_page_answers_ask_for_the_exact_total(self, cloud_target, monkeypatch, capsys):
        """A one-page answer reports the server's `total` as exact, so it asks for the uncapped count."""
        queries = _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        _run(["search", "--where", "cloud"], capsys)
        _run(["search", "--text", "flux", "--where", "cloud"], capsys)
        assert [q["capped_total"] for q in queries] == [["false"], ["false"]]

    def test_a_scan_does_not_ask_for_the_exact_total(self, cloud_target, monkeypatch, capsys):
        """A scan counts its own matches, so it leaves the server's total capped."""
        queries = _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        _run(["search", "--text", "sdxl base", "--where", "cloud"], capsys)
        assert queries and all("capped_total" not in q for q in queries)

    def test_a_word_the_filename_splits_still_finds_it(self, cloud_target, monkeypatch, capsys):
        """`sdxl base` must find `sd_xl_base_1.0`, as local search does, though the server only knows `sd_xl`."""
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "sdxl base", "--where", "cloud"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["sd_xl_base_1.0.safetensors"]
        assert env["data"]["total"] == 1

    def test_a_single_word_the_filename_splits_still_finds_it(self, cloud_target, monkeypatch, capsys):
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "sdxl", "--where", "cloud"], capsys)
        assert [r["name"] for r in env["data"]["rows"]] == ["sd_xl_base_1.0.safetensors"]

    def test_a_query_nothing_matches_is_still_empty(self, cloud_target, monkeypatch, capsys):
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "hunyuan 3d", "--where", "cloud"], capsys)
        assert env["data"]["rows"] == []
        assert env["data"]["total"] == 0
        assert env["data"]["total_is_lower_bound"] is False

    def test_a_scan_stopped_by_the_page_cap_says_its_total_is_a_lower_bound(self, cloud_target, monkeypatch, capsys):
        import comfy_cli.command.models.search as search_mod

        monkeypatch.setattr(search_mod, "_CLOUD_TOKEN_SCAN_PAGE", 2)
        monkeypatch.setattr(search_mod, "_CLOUD_TOKEN_SCAN_MAX_PAGES", 2)
        names = [f"minimax_h3_v{i}.safetensors" for i in range(10)]
        _patch_asset_server(monkeypatch, names)
        env = _run(["search", "--text", "minimax h3", "--where", "cloud"], capsys)
        assert env["data"]["total"] == 4
        assert env["data"]["total_is_lower_bound"] is True

    def test_a_scan_that_reaches_the_end_has_an_exact_total(self, cloud_target, monkeypatch, capsys):
        _patch_asset_server(monkeypatch, _CLOUD_CATALOG)
        env = _run(["search", "--text", "MiniMax H3", "--where", "cloud"], capsys)
        assert env["data"]["total_is_lower_bound"] is False


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


class TestShow:
    def test_exact_match_returns_full_asset(self, cloud_target, monkeypatch, capsys):
        _patch_urlopen(monkeypatch, {"/api/assets": _ASSETS_RESPONSE})
        env = _run(["show", "flux1-redux-dev.safetensors", "--where", "cloud"], capsys)
        assert env["ok"] is True
        # Both the projected row and the raw asset ride along.
        assert env["data"]["row"]["name"] == "flux1-redux-dev.safetensors"
        assert env["data"]["asset"]["id"] == "22222222-2222-2222-2222-222222222222"
        assert env["data"]["row"]["base_model"] == "Flux.1 D"
        assert env["data"]["row"]["trained_words"] == ["redux", "blend"]

    def test_asks_for_public_models(self, cloud_target, monkeypatch, capsys):
        # `show` looks a name up in the whole catalog, public models included.
        # It says so on every page, rather than depending on the server's
        # default, which is planned to change to own assets only.
        wan, flux = _ASSETS_RESPONSE["assets"][0], _ASSETS_RESPONSE["assets"][1]
        assert flux["name"] == "flux1-redux-dev.safetensors"
        calls = _patch_urlopen(
            monkeypatch,
            {
                "offset=1": {"assets": [flux], "has_more": False},
                "offset=0": {"assets": [wan], "has_more": True},
            },
        )
        env = _run(["show", "flux1-redux-dev.safetensors", "--where", "cloud"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["asset"]["id"] == flux["id"]
        assert len(calls) == 2
        for call in calls:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(call["url"]).query)
            assert query["include_public"] == ["true"]

    def test_no_exact_match_returns_close_matches(self, cloud_target, monkeypatch, capsys):
        # Substring hits but no exact name match.
        _patch_urlopen(monkeypatch, {"/api/assets": _ASSETS_RESPONSE})
        env = _run(["show", "flux-DOES-NOT-EXIST.safetensors", "--where", "cloud"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "model_not_found"
        # The 5-or-fewer close_matches affordance helps the agent self-correct.
        assert "close_matches" in env["error"]["details"]

    def test_local_is_explicitly_unsupported(self, local_target, monkeypatch, capsys):
        # urlopen should never be called for `show --where local`.
        _patch_urlopen(monkeypatch, {})
        env = _run(["show", "anything.safetensors", "--where", "local"], capsys)
        assert env["ok"] is False
        assert env["error"]["code"] == "models_show_local_unsupported"


# ---------------------------------------------------------------------------
# --host/--port routing — mirrors `comfy upload`
# ---------------------------------------------------------------------------


class TestHostPortRouting:
    """``comfy models <verb> --host/--port`` aims a LOCAL query at a specific
    ComfyUI, closing the gap where these four verbs could only reach the
    process-wide ``COMFY_LOCAL_URL`` (or the 127.0.0.1:8188 default). The URL
    the request actually hits is asserted end-to-end through the *real*
    ``resolve_target`` — no fixture pins it — so the precedence (explicit flag >
    ``COMFY_LOCAL_URL`` > default), resolved independently for host and port, is
    exercised, not mocked.
    """

    def test_host_and_port_reach_the_resolved_url(self, monkeypatch, capsys):
        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        _patch_urlopen(monkeypatch, {"10.0.0.5:9999/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local", "--host", "10.0.0.5", "--port", "9999"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://10.0.0.5:9999/api/models"

    def test_no_flags_keeps_the_loopback_default(self, monkeypatch, capsys):
        # Acceptance: no flags -> behavior identical to today.
        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://127.0.0.1:8188/api/models"

    def test_no_flags_still_honors_comfy_local_url(self, monkeypatch, capsys):
        monkeypatch.setenv("COMFY_LOCAL_URL", "http://192.168.1.50:7777")
        _patch_urlopen(monkeypatch, {"192.168.1.50:7777/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://192.168.1.50:7777/api/models"

    def test_flags_beat_comfy_local_url(self, monkeypatch, capsys):
        monkeypatch.setenv("COMFY_LOCAL_URL", "http://192.168.1.50:7777")
        _patch_urlopen(monkeypatch, {"10.0.0.5:9999/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local", "--host", "10.0.0.5", "--port", "9999"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://10.0.0.5:9999/api/models"

    def test_host_only_flag_keeps_the_env_port(self, monkeypatch, capsys):
        # host and port resolve independently, so --host alone must not drop the
        # env var's port back to the 8188 default.
        monkeypatch.setenv("COMFY_LOCAL_URL", "http://192.168.1.50:7777")
        _patch_urlopen(monkeypatch, {"10.0.0.5:7777/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local", "--host", "10.0.0.5"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://10.0.0.5:7777/api/models"

    def test_ipv6_host_is_bracketed_in_the_url(self, monkeypatch, capsys):
        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        _patch_urlopen(monkeypatch, {"[::1]:8189/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local", "--host", "::1", "--port", "8189"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://[::1]:8189/api/models"

    def test_unicode_host_is_forwarded_as_idna_ascii(self, monkeypatch, capsys):
        # urllib copies the authority into the Host header, which http.client
        # encodes as Latin-1 — a raw Unicode host would raise UnicodeEncodeError
        # before connecting. The request reaching the opener must carry the
        # punycode form, and its Host header must encode the way http.client does.
        import urllib.request

        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        ascii_host = "例え.test".encode("idna").decode("ascii")
        calls = _patch_urlopen(monkeypatch, {f"{ascii_host}:8188/api/models/loras": _LOCAL_FILES_BY_FOLDER["loras"]})
        env = _run(["search", "--where", "local", "--host", "例え.test", "--type", "lora"], capsys)
        assert env["ok"] is True, env
        url = calls[0]["url"]
        assert url == f"http://{ascii_host}:8188/api/models/loras"
        urllib.request.Request(url).host.encode("latin-1")

    def test_host_whose_idna_form_is_unsafe_is_a_usage_error(self, monkeypatch, capsys):
        # Fullwidth ``％`` NFKC-folds to ``%`` during IDNA conversion, so the
        # ASCII form carries a percent-encoded CRLF the Unicode input did not.
        # It must surface as the host_port_invalid usage envelope, not escape
        # from the request layer as a traceback.
        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        calls = _patch_urlopen(monkeypatch, {})
        _force_json_renderer()
        result = CliRunner().invoke(
            search_cmd.app, ["search", "--where", "local", "--host", "localhost％0d％0a", "--type", "lora"]
        )
        assert result.exit_code == 2, result.output
        out = capsys.readouterr().out or result.stdout
        env = json.loads(out.strip().splitlines()[-1])
        assert env["ok"] is False
        assert env["error"]["code"] == "host_port_invalid"
        assert calls == []

    def test_search_threads_host_port_to_resolve_target(self, monkeypatch, capsys):
        # The other verbs route through the same helper; assert `search` in
        # particular hands the pair to `resolve_target`.
        from comfy_cli.target import Target

        seen: dict[str, Any] = {}

        def fake_resolve_target(**kwargs):
            seen.update(kwargs)
            return Target(
                kind="local",
                base_url="http://10.0.0.5:9999",
                path_prefix="/api",
                history_path="history",
                host="10.0.0.5",
                port=9999,
            )

        monkeypatch.setattr("comfy_cli.target.resolve_target", fake_resolve_target)
        _patch_urlopen(monkeypatch, {"10.0.0.5:9999/api/models/loras": _LOCAL_FILES_BY_FOLDER["loras"]})
        env = _run(
            ["search", "--text", "ltx", "--type", "lora", "--where", "local", "--host", "10.0.0.5", "--port", "9999"],
            capsys,
        )
        assert env["ok"] is True, env
        assert seen["host"] == "10.0.0.5"
        assert seen["port"] == 9999
        assert seen["where"] == "local"


class TestHostPortCloudRejection:
    """``--host``/``--port`` name a LOCAL server, so pairing them with an
    effective cloud target is a structured usage error rather than a silently
    ignored flag — the comfy-mcp root cause this ticket fixes."""

    @pytest.mark.parametrize(
        "args",
        [
            ["list-folders", "--where", "cloud", "--host", "10.0.0.5"],
            ["list-folders", "--where", "cloud", "--port", "9999"],
            ["list-folder", "loras", "--where", "cloud", "--host", "10.0.0.5"],
            ["search", "--where", "cloud", "--host", "10.0.0.5", "--port", "9999"],
            ["show", "flux1-dev.safetensors", "--where", "cloud", "--port", "9999"],
        ],
    )
    def test_host_or_port_with_cloud_where_flag_is_rejected(self, args, monkeypatch, capsys):
        # urlopen must never be reached: the rejection fires before routing.
        _patch_urlopen(monkeypatch, {})
        env = _run(args, capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "host_flag_cloud"

    def test_cloud_where_env_is_rejected_and_names_the_source(self, monkeypatch, capsys):
        # COMFY_WHERE is how a top-level `comfy --where cloud` arrives, so the
        # guard keys off the RESOLVED target, not the flag.
        monkeypatch.setenv("COMFY_WHERE", "cloud")
        _patch_urlopen(monkeypatch, {})
        env = _run(["search", "--host", "10.0.0.5"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "host_flag_cloud"
        assert "COMFY_WHERE" in env["error"]["message"]
        assert env["error"]["details"]["where_source"] == "env"

    def test_rejection_envelope_names_the_subcommand(self, monkeypatch, capsys):
        # The shared helper stamps the verb, so the failure line carries the
        # same ``command`` a consumer sees on that verb's success envelope.
        _patch_urlopen(monkeypatch, {})
        env = _run(["list-folder", "loras", "--where", "cloud", "--host", "10.0.0.5"], capsys)
        assert env["error"]["code"] == "host_flag_cloud"
        assert env["command"] == "models list-folder"


class TestRoutingResolutionFallbacks:
    """Routing resolution in ``_resolve_and_stamp`` keeps the defensive config
    read ``resolve_target`` had before the --host/--port flags existed."""

    def test_unreadable_config_falls_through_to_next_source(self, monkeypatch, capsys):
        import configparser

        def broken_config(*_a, **_kw):
            raise configparser.MissingSectionHeaderError("config.ini", 1, "garbage")

        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        monkeypatch.delenv("COMFY_WHERE", raising=False)
        monkeypatch.setattr("comfy_cli.config_manager.ConfigManager", broken_config)
        _patch_urlopen(monkeypatch, {"127.0.0.1:8188/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local"], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == "http://127.0.0.1:8188/api/models"

    def test_invalid_where_env_is_a_where_invalid_envelope(self, monkeypatch, capsys):
        monkeypatch.setenv("COMFY_WHERE", "moon")
        _patch_urlopen(monkeypatch, {})
        env = _run(["search", "--text", "x"], capsys)
        assert env["ok"] is False, env
        assert env["error"]["code"] == "where_invalid"
        # The hint names every source a bad value can come from, not just --where.
        assert "COMFY_WHERE" in env["error"]["hint"]
        assert env["command"] == "models search"


class TestHostPortUsageErrors:
    """A bad ``--host``/``--port`` is a usage error (exit 2), validated the same
    way ``comfy upload`` validates its flags, before any request is made."""

    @pytest.fixture
    def runner(self):
        return CliRunner()

    @pytest.mark.parametrize(
        "bad",
        [
            "evil/host",
            "user@evil",
            "host?x",
            "host#x",
            "host\rname",
            "host\nname",
            "",
            "   ",
            "a%0d%0aX-Injected:%201",
            "host%2fpath",
            "127.0.0.1:8188",
            "localhost:8188",
            # Colon-free brackets used to slip past validation and crash
            # urlsplit with "Invalid IPv6 URL"; an un-IDNA-encodable host used
            # to escape as a raw UnicodeError.
            "[localhost]",
            "a]b",
            "a" * 64 + ".example",
            "a..b",
        ],
    )
    def test_invalid_host_is_a_usage_error(self, runner, bad):
        # typer.BadParameter -> click UsageError -> exit code 2.
        result = runner.invoke(search_cmd.app, ["list-folders", "--where", "local", "--host", bad])
        assert result.exit_code == 2, result.output

    @pytest.mark.parametrize("bad", ["0", "65536", "-1"])
    def test_out_of_range_port_is_a_usage_error(self, runner, bad):
        result = runner.invoke(search_cmd.app, ["list-folders", "--where", "local", "--port", bad])
        assert result.exit_code == 2, result.output

    @pytest.mark.parametrize("good", ["::1", "[::1]", "fe80::1"])
    def test_ipv6_literal_host_is_accepted(self, good, monkeypatch, capsys):
        monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
        bracketed = good if good.startswith("[") else f"[{good}]"
        _patch_urlopen(monkeypatch, {f"{bracketed}:8188/api/models": _LOCAL_FOLDERS})
        env = _run(["list-folders", "--where", "local", "--host", good], capsys)
        assert env["ok"] is True, env
        assert env["data"]["url"] == f"http://{bracketed}:8188/api/models"
