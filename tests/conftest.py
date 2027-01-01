import pytest

_COLOR_FORCING_ENV_VARS = ("FORCE_COLOR", "NO_COLOR", "CLICOLOR", "CLICOLOR_FORCE")


@pytest.fixture(autouse=True)
def _neutralize_forced_color(monkeypatch):
    """Strip color-forcing env vars so rich/click fall back to real tty
    detection (no tty under pytest's capture -> no color), matching CI.

    A shell that exports ``FORCE_COLOR`` for nicer everyday output otherwise
    makes every pretty-mode assertion in the suite fail non-deterministically,
    since output that should be plain comes back wrapped in ANSI codes (or
    vice versa for ``NO_COLOR``).
    """
    for var in _COLOR_FORCING_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _no_cloud_model_asset_lookup():
    """Keep the suite offline and deterministic: a model value the catalog
    lacks is NOT looked up in a Cloud asset library unless a test installs a
    lookup itself (``comfy_cli.cql.model_assets.set_lookup``)."""
    from comfy_cli.cql import model_assets

    model_assets.set_lookup(None)
    yield
    model_assets.reset()


#: Env vars ``comfy_cli.caller.detect_caller`` reads to decide the caller is an
#: agent rather than a person (``caller.py`` branches 1-3).
_AGENT_ATTRIBUTION_ENV_VARS = ("COMFY_USER_AGENT", "AI_AGENT", "CLAUDECODE")


@pytest.fixture(autouse=True)
def _neutralize_agent_attribution(monkeypatch):
    """Strip agent-attribution env vars so a ``detect_caller()`` call made
    DURING a test sees a plain caller, as it does in CI.

    Same hazard as the color vars above, from the other direction: an AI coding
    tool exports these into every shell it spawns, so running the suite from
    inside one flips code paths that branch on ``caller.agentic``. `comfy
    code-search` adds an ``X-Comfy-Code-Search-Origin: agent`` header and
    passes ``agent_origin=True`` (``command/code_search.py:685``, ``:748``),
    and five ``TestCodeSearchCLI`` cases then fail on the extra kwarg while
    passing in CI, where no such var is set.

    Scope, stated precisely because this fixture cannot deliver more: it is
    function-scoped, so it does NOT affect attribution captured at import or
    collection time. ``tracking.py`` reads ``_caller.source_env`` at module
    scope, and by the time this runs that value already reflects the ambient
    environment. Clearing the vars in ``pytest_configure`` instead would change
    what those import-time readers see, which is a wider behavioural change
    than this fixture should make and one no test currently pins either way.

    Only the three env-var branches are neutralized. Branch 4 (non-tty) still
    reports an agentic caller under pytest's capture, which is what CI sees
    too, so tests that depend on it keep working.
    """
    for var in _AGENT_ATTRIBUTION_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


#: Env vars ``comfy_cli.tracking._telemetry_disabled_by_env`` reads as an opt-out.
_TELEMETRY_OPT_OUT_ENV_VARS = ("DO_NOT_TRACK", "COMFY_NO_TELEMETRY")


@pytest.fixture(autouse=True)
def _neutralize_telemetry_opt_out(monkeypatch):
    """Strip the telemetry opt-out vars so tracking tests see consent decide, as in CI.

    ``DO_NOT_TRACK`` is a cross-tool convention people export in their shell
    profile. With it set, ``track_event`` and ``track_command`` short-circuit
    before any provider call, and 105 of the 211 cases in
    ``test_tracking.py`` fail locally while passing in CI. The opt-out is read
    per call, so a function-scoped delenv is enough; tests that exercise the
    opt-out set it themselves with ``monkeypatch.setenv``.
    """
    for var in _TELEMETRY_OPT_OUT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _neutralize_posthog_key(monkeypatch):
    """Strip ``$POSTHOG_API_KEY`` so the tracking provider resolves the
    committed default, as in CI.

    PostHog's own tooling exports that name for a personal ``phx_`` key, and
    ``tracking._resolve_posthog_token`` logs an ERROR when it sees one. Run
    from such a shell, every test that asserts a clean stderr fails (for
    example ``test_json_mode_leaves_stderr_clean``) while passing in CI. The
    token is resolved lazily when the provider is built, so a function-scoped
    delenv is enough; tests that exercise the override set it themselves.
    """
    monkeypatch.delenv("POSTHOG_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _isolate_download_claims(tmp_path, monkeypatch):
    """Point the host-global download claims directory at this test's tmp_path.

    Claims are shared by every workspace on a host (comfy-cli#1095), so without
    this every case would lock files in the developer's real config directory,
    and two cases aimed at one destination would share a claim. Set through the
    environment, not a monkeypatched function, so a helper process or a spawned
    worker the test starts resolves the same directory.
    """
    monkeypatch.setenv("COMFY_DOWNLOAD_CLAIMS_DIR", str(tmp_path / "download-claims"))
