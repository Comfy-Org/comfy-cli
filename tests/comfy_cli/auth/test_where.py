"""Phase 4: --where resolution and the local-only cloud preflight."""

from __future__ import annotations

import pytest

from comfy_cli import where as where_module
from comfy_cli.auth import store as auth_store


@pytest.fixture
def isolated_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_store, "secrets_path", lambda: tmp_path / "secrets.json")
    yield tmp_path / "secrets.json"


def test_resolve_flag_wins():
    r = where_module.resolve(flag="cloud", env={"COMFY_WHERE": "local"}, config_value="local")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "flag"


def test_resolve_env_wins_over_config():
    r = where_module.resolve(flag=None, env={"COMFY_WHERE": "cloud"}, config_value="local")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "env"


def test_resolve_config_used_when_no_flag_or_env():
    r = where_module.resolve(flag=None, env={}, config_value="cloud")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "config"


def test_resolve_defaults_to_local():
    r = where_module.resolve(flag=None, env={}, config_value=None)
    assert r.target is where_module.WhereTarget.LOCAL
    assert r.source == "default"


def test_resolve_invalid_raises():
    with pytest.raises(ValueError) as exc_info:
        where_module.resolve(flag="hybrid")
    assert "hybrid" in str(exc_info.value)


# ---------------------------------------------------------------------------
# resolve_default: reads the persisted where_default config key for the caller
# ---------------------------------------------------------------------------


class _FakeConfigManager:
    """Stand-in for ConfigManager whose ``get`` behaviour is programmable."""

    _value: str | None = None
    _raise: bool = False

    def get(self, key):
        assert key == where_module.CONFIG_KEY_WHERE_DEFAULT
        if self._raise:
            raise RuntimeError("corrupt config")
        return self._value


@pytest.fixture
def fake_config(monkeypatch):
    import comfy_cli.config_manager as cm

    monkeypatch.setattr(cm, "ConfigManager", _FakeConfigManager)
    return _FakeConfigManager


def test_resolve_default_uses_config_value(fake_config, monkeypatch):
    monkeypatch.setattr(fake_config, "_value", "cloud")
    r = where_module.resolve_default(env={}, project_value=None)
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "config"


def test_resolve_default_flag_beats_config(fake_config, monkeypatch):
    monkeypatch.setattr(fake_config, "_value", "cloud")
    r = where_module.resolve_default(flag="local", env={}, project_value=None)
    assert r.target is where_module.WhereTarget.LOCAL
    assert r.source == "flag"


def test_resolve_default_broken_config_falls_through(fake_config, monkeypatch):
    """A config read that raises never breaks routing — it drops to None."""
    monkeypatch.setattr(fake_config, "_raise", True)
    r = where_module.resolve_default(env={}, project_value=None)
    assert r.target is where_module.WhereTarget.LOCAL
    assert r.source == "default"


def test_resolve_default_forwards_project_value(fake_config, monkeypatch):
    monkeypatch.setattr(fake_config, "_value", "local")
    r = where_module.resolve_default(env={}, project_value="cloud")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "project"


# ---------------------------------------------------------------------------
# resolve_default_or_exit: the emit-and-exit wrapper for call sites with no
# per-command --where flag to fall back to
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_renderer(monkeypatch):
    """Replace the process renderer so ``error()`` calls are inspectable."""
    captured: dict = {}

    class _Renderer:
        def error(self, **kw):
            captured.update(kw)

    monkeypatch.setattr("comfy_cli.output.get_renderer", lambda: _Renderer())
    return captured


def test_resolve_default_or_exit_returns_resolution(fake_config, captured_renderer, monkeypatch):
    monkeypatch.setattr(fake_config, "_value", "cloud")
    r = where_module.resolve_default_or_exit(env={}, project_value=None)
    assert r.target is where_module.WhereTarget.CLOUD
    assert captured_renderer == {}, "valid routing must not emit an error"


def test_resolve_default_or_exit_emits_envelope_for_typoed_env(fake_config, captured_renderer):
    """A typo'd COMFY_WHERE is a `where_invalid` envelope, never a traceback."""
    import typer

    with pytest.raises(typer.Exit) as excinfo:
        where_module.resolve_default_or_exit(env={"COMFY_WHERE": "clod"}, project_value=None)
    assert excinfo.value.exit_code == 1
    assert captured_renderer["code"] == "where_invalid"
    assert "clod" in captured_renderer["message"]
    assert captured_renderer["hint"]


def test_resolve_default_or_exit_emits_envelope_for_bad_persisted_config(fake_config, captured_renderer, monkeypatch):
    """Same for a bad persisted ``where_default`` — the value parses, not the read."""
    import typer

    monkeypatch.setattr(fake_config, "_value", "clould")
    with pytest.raises(typer.Exit) as excinfo:
        where_module.resolve_default_or_exit(env={}, project_value=None)
    assert excinfo.value.exit_code == 1
    assert captured_renderer["code"] == "where_invalid"
    assert "clould" in captured_renderer["message"]


def test_resolve_default_or_exit_forwards_flag(fake_config, captured_renderer, monkeypatch):
    """The wrapper mirrors ``resolve_default``'s signature — a valid flag wins."""
    monkeypatch.setattr(fake_config, "_value", "clould")
    r = where_module.resolve_default_or_exit(flag="local", env={}, project_value=None)
    assert r.target is where_module.WhereTarget.LOCAL
    assert r.source == "flag"
    assert captured_renderer == {}


# ---------------------------------------------------------------------------
# project/1 precedence: flag → env → project → config → auto
# ---------------------------------------------------------------------------


def test_resolve_flag_beats_project():
    r = where_module.resolve(flag="local", env={}, project_value="cloud")
    assert r.target is where_module.WhereTarget.LOCAL
    assert r.source == "flag"


def test_resolve_env_beats_project():
    r = where_module.resolve(flag=None, env={"COMFY_WHERE": "local"}, project_value="cloud")
    assert r.target is where_module.WhereTarget.LOCAL
    assert r.source == "env"


def test_resolve_project_beats_config():
    r = where_module.resolve(flag=None, env={}, project_value="cloud", config_value="local")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "project"


def test_resolve_explicit_none_project_value_disables_lookup(monkeypatch):
    """``project_value=None`` opts out entirely — no filesystem discovery."""
    import comfy_cli.project as project_mod

    def _boom(*a, **kw):  # pragma: no cover — must not be called
        raise AssertionError("find_project must not be called when project_value=None")

    monkeypatch.setattr(project_mod, "find_project", _boom)
    r = where_module.resolve(flag=None, env={}, project_value=None, config_value="cloud")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "config"


def test_resolve_default_sentinel_discovers_project(tmp_path, monkeypatch):
    """Left unset, resolve() looks up the governing project's defaults.where —
    the ~10 existing call sites get project routing without changes."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "comfy.yaml").write_text("schema: project/1\ndefaults:\n  where: cloud\n")
    monkeypatch.chdir(proj)

    r = where_module.resolve(flag=None, env={}, config_value="local")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "project"


def test_resolve_no_project_falls_through_to_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no comfy.yaml anywhere up a tmp tree
    r = where_module.resolve(flag=None, env={}, config_value="cloud")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "config"


def test_resolve_project_without_where_default_falls_through(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "comfy.yaml").write_text("schema: project/1\n")
    monkeypatch.chdir(proj)
    r = where_module.resolve(flag=None, env={}, config_value="cloud")
    assert r.target is where_module.WhereTarget.CLOUD
    assert r.source == "config"


def test_cloud_preflight_without_session_returns_not_configured(isolated_secrets):
    err = where_module.cloud_preflight()
    assert err is not None
    assert err.code == "cloud_not_configured"
    assert "comfy cloud login" in err.hint


def test_cloud_preflight_with_valid_session_allows_proceeding(isolated_secrets):
    """A live session is enough to clear preflight — the cloud client takes over."""
    auth_store.save_cloud_session(
        base_url="https://testcloud.comfy.org",
        resource="https://testcloud.comfy.org/mcp",
        client_id="mcp-dyn-test-id",
        scope="mcp:tools:read mcp:tools:call",
        access_token="fake-access-token",
        refresh_token="fake-refresh-token",
        token_type="Bearer",
        expires_at=9999999999,
    )
    assert where_module.cloud_preflight() is None


def test_cloud_preflight_with_expired_unrefreshable_session_returns_unauthorized(isolated_secrets, monkeypatch):
    # Expired session whose refresh fails (dead refresh token) → unauthorized.
    from comfy_cli.cloud import oauth

    def _refresh_fails(**kw):
        raise oauth.OAuthRefreshError("dead", hint="re-login", details={})

    monkeypatch.setattr(oauth, "refresh_tokens", _refresh_fails)
    auth_store.save_cloud_session(
        base_url="https://testcloud.comfy.org",
        resource="https://testcloud.comfy.org/mcp",
        client_id="mcp-dyn-test-id",
        scope="mcp:tools:read mcp:tools:call",
        access_token="fake-access-token",
        refresh_token="fake-refresh-token",
        token_type="Bearer",
        expires_at=1,  # epoch second 1 → long expired
    )
    err = where_module.cloud_preflight()
    assert err is not None
    assert err.code == "cloud_unauthorized"
    assert "comfy cloud login" in err.hint


def test_cloud_preflight_refreshes_expired_session(isolated_secrets, monkeypatch):
    # Expired session + working refresh token → preflight refreshes and passes.
    import time

    from comfy_cli.cloud import oauth

    monkeypatch.setattr(
        oauth,
        "refresh_tokens",
        lambda **kw: oauth.TokenSet(
            access_token="fresh-access-token",
            refresh_token="fresh-refresh-token",
            token_type="Bearer",
            expires_in=3600,
            expires_at=int(time.time()) + 3600,
            scope="s",
        ),
    )
    auth_store.save_cloud_session(
        base_url="https://testcloud.comfy.org",
        resource="https://testcloud.comfy.org/mcp",
        client_id="mcp-dyn-test-id",
        scope="mcp:tools:read mcp:tools:call",
        access_token="stale-access-token",
        refresh_token="good-refresh-token",
        token_type="Bearer",
        expires_at=1,  # expired
    )
    assert where_module.cloud_preflight() is None
    # The refreshed token was persisted, so subsequent commands use it.
    assert auth_store.get_cloud_session().access_token == "fresh-access-token"


def test_cloud_preflight_or_exit_passes_when_configured(isolated_secrets):
    """The emit-and-exit wrapper returns quietly when preflight clears."""
    auth_store.save_cloud_session(
        base_url="https://testcloud.comfy.org",
        resource="https://testcloud.comfy.org/mcp",
        client_id="mcp-dyn-test-id",
        scope="mcp:tools:read mcp:tools:call",
        access_token="fake-access-token",
        refresh_token="fake-refresh-token",
        token_type="Bearer",
        expires_at=9999999999,
    )
    assert where_module.cloud_preflight_or_exit() is None


def test_cloud_preflight_or_exit_emits_and_exits_when_not_configured(isolated_secrets, monkeypatch):
    """No session → the wrapper emits the error envelope and raises Exit(1)."""
    import typer

    captured = {}

    class _Renderer:
        def error(self, **kw):
            captured.update(kw)

    monkeypatch.setattr("comfy_cli.output.get_renderer", lambda: _Renderer())
    with pytest.raises(typer.Exit) as excinfo:
        where_module.cloud_preflight_or_exit()
    assert excinfo.value.exit_code == 1
    assert captured["code"] == "cloud_not_configured"


# ---------------------------------------------------------------------------
# deployment:<id> target parsing, precedence, reserved forms, and saved defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_target", "expected_id"),
    [
        ("deployment:dep-7f3a", "dep-7f3a"),
        ("  deployment:dep-eb15ba25-af81-4776-8898-581bfb52bb8d  ", "dep-eb15ba25-af81-4776-8898-581bfb52bb8d"),
        ("deployment:dep_0f3c9a7e", "dep_0f3c9a7e"),
    ],
)
def test_resolve_accepts_deployment_targets_from_flag_global_flag_and_env(raw_target: str, expected_id: str) -> None:
    from_flag = where_module.resolve(flag=raw_target, env={}, project_value=None)
    assert from_flag.target is where_module.WhereTarget.DEPLOYMENT
    assert from_flag.deployment_id == expected_id
    assert from_flag.raw == f"deployment:{expected_id}"
    assert from_flag.source == "flag"
    assert from_flag.envelope_where is None

    from_global = where_module.resolve(flag=None, global_flag=raw_target, env={}, project_value=None)
    assert from_global.target is where_module.WhereTarget.DEPLOYMENT
    assert from_global.deployment_id == expected_id
    assert from_global.source == "global_flag"

    from_env = where_module.resolve(flag=None, env={"COMFY_WHERE": raw_target}, project_value=None)
    assert from_env.target is where_module.WhereTarget.DEPLOYMENT
    assert from_env.deployment_id == expected_id
    assert from_env.source == "env"


def test_resolve_global_flag_beats_env_and_matching_flags_are_allowed() -> None:
    r = where_module.resolve(
        flag=None,
        global_flag="deployment:dep-1",
        env={"COMFY_WHERE": "local"},
        project_value=None,
    )
    assert r.target is where_module.WhereTarget.DEPLOYMENT
    assert r.deployment_id == "dep-1"
    assert r.source == "global_flag"

    same = where_module.resolve(
        flag="deployment:dep-1",
        global_flag="deployment:dep-1",
        env={},
        project_value=None,
    )
    assert same.deployment_id == "dep-1"
    assert same.source == "flag"


@pytest.mark.parametrize(
    ("global_val", "flag_val"),
    [
        ("deployment:dep-1", "deployment:dep-2"),
        ("local", "deployment:dep-1"),
        ("deployment:dep-1", "cloud"),
        ("local", "cloud"),
    ],
)
def test_resolve_refuses_two_different_targets_in_one_call(global_val: str, flag_val: str) -> None:
    with pytest.raises(where_module.WhereInvalidError) as exc_info:
        where_module.resolve(flag=flag_val, global_flag=global_val, env={}, project_value=None)
    assert exc_info.value.code == "where_invalid"


@pytest.mark.parametrize(
    ("kwargs", "expected_source"),
    [
        ({"project_value": "deployment:dep-7f3a"}, "project"),
        ({"project_value": None, "config_value": "deployment:dep-7f3a"}, "config"),
    ],
)
def test_resolve_refuses_deployment_in_saved_defaults_with_not_yet_supported(
    kwargs: dict, expected_source: str
) -> None:
    with pytest.raises(where_module.WhereUnsupportedError) as exc_info:
        where_module.resolve(flag=None, env={}, **kwargs)
    assert exc_info.value.code == "where_unsupported"
    assert exc_info.value.source == expected_source
    assert exc_info.value.details["reason"] == "not_yet_supported"


@pytest.mark.parametrize(
    ("reserved_value", "expected_form"),
    [
        ("cloud:standard", "cloud:standard"),
        ("workspace-default", "workspace-default"),
        ("deployment:studio/render", "deployment:<build>/<name>"),
        ("127.0.0.1:8188", "host:port"),
        ("localhost:8188", "host:port"),
        ("[::1]:8188", "host:port"),
        ("https://dep-7f3a.run.comfy.app", "url"),
        ("http://127.0.0.1:8188", "url"),
        ("deployment://dep-7f3a", "deployment://"),
    ],
)
def test_resolve_refuses_reserved_forms_with_where_unsupported(reserved_value: str, expected_form: str) -> None:
    with pytest.raises(where_module.WhereUnsupportedError) as exc_info:
        where_module.resolve(flag=reserved_value, env={}, project_value=None)
    assert exc_info.value.code == "where_unsupported"
    assert exc_info.value.details["reason"] == "reserved"
    assert exc_info.value.details["form"] == expected_form


@pytest.mark.parametrize(
    "bad_value",
    [
        "",
        "   ",
        "deployment:",
        "deployment:   ",
        "deployment:dep-",
        "deployment:dep_",
        "deployment:7f3a",
        "deployment:dep-1_2",
        "deployment:dep-1-",
        "deployment:studio/",
        "deployment:/render",
        "deployment:studio/../render",
        "dep-7f3a",
        "dep_7f3a",
        "bogus",
    ],
)
def test_resolve_refuses_malformed_and_bare_ids_with_where_invalid(bad_value: str) -> None:
    with pytest.raises(where_module.WhereInvalidError) as exc_info:
        where_module.resolve(flag=bad_value, env={}, project_value=None)
    assert exc_info.value.code == "where_invalid"
