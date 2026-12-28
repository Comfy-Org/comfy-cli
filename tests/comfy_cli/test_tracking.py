import base64
import json
import os
import time
from unittest.mock import MagicMock, patch

import pytest
import typer

from comfy_cli import constants, credentials, locking
from comfy_cli.auth import store as auth_store
from comfy_cli.cloud import oauth
from comfy_cli.config_manager import ConfigManager

# Unwrap the singleton to get fresh ConfigManager instances per test.
_ConfigManagerCls = ConfigManager.__closure__[0].cell_contents


@pytest.fixture
def tracking_module(tmp_path):
    """Yield comfy_cli.tracking with a fresh tmp-path ConfigManager and a single
    mocked TelemetryProvider in PROVIDERS so tests can assert on the fan-out.

    Exposes the mock as ``tracking_mod.provider`` for assertions.
    """
    config_dir = tmp_path / "comfy-cli"
    config_dir.mkdir()
    with patch.object(_ConfigManagerCls, "get_config_path", return_value=str(config_dir)):
        cfg = _ConfigManagerCls()

    import comfy_cli.tracking as tracking_mod

    fake_provider = MagicMock()
    fake_provider.enabled = True
    # Mirror MixpanelProvider's no-op-on-missing-distinct-id behavior so opt-out
    # paths look identical from the test's perspective.
    fake_provider.track.return_value = None

    with (
        patch.object(tracking_mod, "config_manager", cfg),
        patch.object(tracking_mod, "user_id", None),
        patch.object(tracking_mod, "cli_version", "test-cli-version"),
        patch.object(tracking_mod, "tracing_id", "test-tracing-id"),
        patch.object(tracking_mod, "PROVIDERS", [fake_provider]),
        patch.object(tracking_mod, "_session_only_tracking", False),
    ):
        # Stash the mock on the module for convenient access from tests
        # without changing the fixture return contract.
        tracking_mod.provider = fake_provider  # type: ignore[attr-defined]
        try:
            yield tracking_mod
        finally:
            del tracking_mod.provider


def _first_track_call(provider):
    """The command's own event: the first call, since ``track_command`` now sends
    ``command_finished`` after it (see TestTrackCommandRecordsHowTheCommandEnded)."""
    args, kwargs = provider.track.call_args_list[0]
    # Provider.track signature - event_name, distinct_id=..., properties=...
    event_name = args[0] if args else kwargs.get("event_name")
    distinct_id = kwargs.get("distinct_id", args[1] if len(args) > 1 else None)
    properties = kwargs.get("properties", args[2] if len(args) > 2 else {})
    return event_name, distinct_id, properties


def _newest_track_call(provider):
    """The most recent call, for a test that sends more than one event itself."""
    args, kwargs = provider.track.call_args
    event_name = args[0] if args else kwargs.get("event_name")
    distinct_id = kwargs.get("distinct_id", args[1] if len(args) > 1 else None)
    properties = kwargs.get("properties", args[2] if len(args) > 2 else {})
    return event_name, distinct_id, properties


def _command_tracked_once(provider):
    """One run of a decorated command sends exactly its own event and then
    ``command_finished``; nothing else, and neither twice."""
    names = [c.args[0] if c.args else c.kwargs.get("event_name") for c in provider.track.call_args_list]
    assert len(names) == 2 and names[1] == "command_finished" and names[0] != "command_finished", names


class TestTrackEvent:
    def test_short_circuits_when_disabled(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "False")
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_not_called()

    def test_short_circuits_when_not_configured(self, tracking_module):
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_not_called()

    def test_fires_when_enabled(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.track_event("some_event", {"k": "v"})
        tracking_module.provider.track.assert_called_once()
        event_name, _, properties = _first_track_call(tracking_module.provider)
        assert event_name == "some_event"
        assert properties["k"] == "v"
        assert "cli_version" in properties
        assert "tracing_id" in properties

    def test_properties_default_to_empty_dict(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_called_once()
        _, _, properties = _first_track_call(tracking_module.provider)
        assert set(properties.keys()) == {"cli_version", "tracing_id", "caller_kind"}

    def test_swallows_provider_errors(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.provider.track.side_effect = RuntimeError("boom")
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_called_once()


class TestCallerKindEnrichment:
    """``_dispatch`` stamps every event with the caller kind (human vs agent),
    the same way it stamps cli_version/tracing_id — that is what makes
    agent-vs-human analytics possible across the whole event stream."""

    def test_track_event_carries_caller_kind(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.track_event("some_event", {"k": "v"})
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["caller_kind"] == tracking_module._caller_kind
        assert isinstance(properties["caller_kind"], str) and properties["caller_kind"]

    @pytest.mark.skipif(
        bool(os.environ.get("COMFY_USER_AGENT")),
        reason="a custom COMFY_USER_AGENT label legitimately replaces the intrinsic kinds",
    )
    def test_caller_kind_is_one_of_the_known_kinds_by_default(self, tracking_module):
        # Without a COMFY_USER_AGENT override the module-scope value must be one
        # of the four intrinsic kinds detect_caller() can return.
        assert tracking_module._caller_kind in {"user", "pipe", "agent", "claude-code"}

    def test_feedback_carries_caller_kind(self, tracking_module):
        # Feedback rides the same _dispatch path, so it is enriched too — but
        # with the narrowed label (see TestFeedbackCallerKindIsNarrowed).
        tracking_module.submit_feedback("nice tool")
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["caller_kind"] == tracking_module._intrinsic_caller_kind()

    def test_explicit_user_agent_label_flows_through(self, tracking_module):
        """An explicit ``COMFY_USER_AGENT`` label reaches the provider verbatim
        (lowercased by detect_caller). Patched onto the module because
        ``_caller_kind`` is evaluated once at import, not per event."""
        from comfy_cli.caller import detect_caller

        kind = detect_caller(env={"COMFY_USER_AGENT": "My-Harness"}, is_tty=True).kind
        assert kind == "my-harness"

        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with patch.object(tracking_module, "_caller_kind", kind):
            tracking_module.track_event("some_event")
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["caller_kind"] == "my-harness"


class TestMcpClientEnrichment:
    """An MCP server driving the CLI names its assistant in ``COMFY_MCP_CLIENT``;
    consent-gated events carry it as ``mcp_client`` so local MCP usage can be
    split by assistant. Patched onto the module because ``_mcp_client`` is
    evaluated once at import, like ``_caller_kind``."""

    def test_unset_client_is_omitted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with patch.object(tracking_module, "_mcp_client", None):
            tracking_module.track_event("some_event")
        _, _, properties = _first_track_call(tracking_module.provider)
        assert "mcp_client" not in properties

    def test_named_client_rides_consented_events(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with patch.object(tracking_module, "_mcp_client", "claude-ai"):
            tracking_module.track_event("some_event")
            _, _, properties = _first_track_call(tracking_module.provider)
            assert properties["mcp_client"] == "claude-ai"

            tracking_module.submit_agent_review("went fine")
            _, _, properties = _newest_track_call(tracking_module.provider)
            assert properties["mcp_client"] == "claude-ai"

    def test_feedback_path_leaves_the_client_out(self, tracking_module):
        with patch.object(tracking_module, "_mcp_client", "claude-ai"):
            tracking_module.submit_feedback("nice tool")
        _, _, properties = _first_track_call(tracking_module.provider)
        assert "mcp_client" not in properties
        assert "claude-ai" not in str(properties)

    def test_client_name_is_scrubbed_and_bounded(self, tracking_module):
        assert tracking_module._sanitize_caller_kind("x" * 900) == "x" * tracking_module._CALLER_KIND_MAX_LEN
        scrubbed = tracking_module._sanitize_caller_kind("https://svc:s3cret@client.example/x")
        assert "s3cret" not in scrubbed


class TestSanitizeCallerKind:
    """``COMFY_USER_AGENT`` is arbitrary user-supplied text that detect_caller
    only lowercases, and the resulting label now rides EVERY event — including
    feedback, which dispatches even when passive-telemetry consent is off. So it
    gets the same cap-and-scrub treatment command kwargs get before it ships."""

    def test_intrinsic_kinds_pass_through_unchanged(self, tracking_module):
        for kind in ("user", "pipe", "agent", "claude-code"):
            assert tracking_module._sanitize_caller_kind(kind) == kind

    def test_long_label_is_truncated(self, tracking_module):
        sanitized = tracking_module._sanitize_caller_kind("x" * 5000)
        assert len(sanitized) == tracking_module._CALLER_KIND_MAX_LEN

    def test_url_label_loses_its_query_string(self, tracking_module):
        """A label shaped like a URL can carry a token in the query string."""
        assert (
            tracking_module._sanitize_caller_kind("https://harness.example/agent?token=s3cret")
            == "https://harness.example/agent"
        )

    def test_module_scope_value_is_sanitized(self, tracking_module):
        """The value actually stamped on events is bounded, whatever the env
        said — this is the property that matters, not the helper in isolation."""
        assert len(tracking_module._caller_kind) <= tracking_module._CALLER_KIND_MAX_LEN

    def test_oversized_label_is_capped_on_the_wire(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with patch.object(tracking_module, "_caller_kind", tracking_module._sanitize_caller_kind("z" * 900)):
            tracking_module.track_event("some_event")
        _, _, properties = _first_track_call(tracking_module.provider)
        assert len(properties["caller_kind"]) == tracking_module._CALLER_KIND_MAX_LEN


class TestFeedbackCallerKindIsNarrowed:
    """``feedback_submitted`` is the one send path that is NOT gated on passive
    consent — an explicit user action, suppressed only by the hard env opt-out.
    Attaching an arbitrary, environment-derived free-text label to the very path
    where a user has declined passive telemetry is more than the analytics
    question needs, so a custom ``COMFY_USER_AGENT`` collapses to ``"custom"``
    there. The four intrinsic kinds still answer "human or agent?" exactly.
    """

    @staticmethod
    def _as_caller(tracking_module, env):
        """Patch the module-scope caller state as `detect_caller` would derive it
        for *env*. Both values are computed once at import, so a test that sets
        only one of them proves nothing about the real pairing."""
        from comfy_cli.caller import detect_caller

        caller = detect_caller(env=env, is_tty=True)
        return (
            patch.object(tracking_module, "_caller_kind", tracking_module._sanitize_caller_kind(caller.kind)),
            patch.object(tracking_module, "_caller_kind_is_custom", caller.source_env == "COMFY_USER_AGENT"),
        )

    def test_custom_label_becomes_custom_on_the_feedback_path(self, tracking_module):
        kind_patch, custom_patch = self._as_caller(tracking_module, {"COMFY_USER_AGENT": "Acme-Harness/2.1"})
        with kind_patch, custom_patch:
            tracking_module.submit_feedback("nice tool")
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["caller_kind"] == "custom"
        assert "acme-harness" not in str(properties)

    def test_intrinsic_kinds_survive_on_the_feedback_path(self, tracking_module):
        for env, expected in (
            ({}, "user"),
            ({"AI_AGENT": "1"}, "agent"),
            ({"CLAUDECODE": "1"}, "claude-code"),
        ):
            kind_patch, custom_patch = self._as_caller(tracking_module, env)
            with kind_patch, custom_patch:
                tracking_module.submit_feedback("nice tool")
            _, _, properties = _newest_track_call(tracking_module.provider)
            assert properties["caller_kind"] == expected

    def test_a_label_spelling_an_intrinsic_kind_is_still_narrowed(self, tracking_module):
        """`COMFY_USER_AGENT=user` produces the literal string "user" while being
        exactly the self-attributed case. Deciding by membership in the intrinsic
        set would let an agent pass itself off as a human here, so the decision
        is made on `source_env`, which is authoritative."""
        for label in ("user", "pipe", "agent", "claude-code"):
            kind_patch, custom_patch = self._as_caller(tracking_module, {"COMFY_USER_AGENT": label})
            with kind_patch, custom_patch:
                tracking_module.submit_feedback("nice tool")
            _, _, properties = _newest_track_call(tracking_module.provider)
            assert properties["caller_kind"] == "custom", f"COMFY_USER_AGENT={label} bypassed the narrowing"

    def test_consent_gated_paths_keep_the_full_label(self, tracking_module):
        """The narrowing is scoped to the unconsented path: passive telemetry
        (which the user opted into) keeps the self-attribution label, which is
        the whole point of COMFY_USER_AGENT."""
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        kind_patch, custom_patch = self._as_caller(tracking_module, {"COMFY_USER_AGENT": "Acme-Harness/2.1"})
        with kind_patch, custom_patch:
            tracking_module.track_event("some_event")
            _, _, properties = _first_track_call(tracking_module.provider)
            assert properties["caller_kind"] == "acme-harness/2.1"

            tracking_module.submit_agent_review("went fine")
            _, _, properties = _newest_track_call(tracking_module.provider)
            assert properties["caller_kind"] == "acme-harness/2.1"


class TestScrubValueStripsUrlCredentials:
    """``_scrub_value`` is the shared credential strip for anything shipped as a
    telemetry property — command kwargs and, via ``_sanitize_caller_kind``, the
    ``caller_kind`` on every event."""

    def test_query_string_and_fragment_go(self, tracking_module):
        assert tracking_module._scrub_value("https://civitai.com/api/x?token=s3cret") == "https://civitai.com/api/x"
        assert tracking_module._scrub_value("https://h.example/a#tok") == "https://h.example/a"

    def test_userinfo_goes(self, tracking_module):
        """`scheme://user:pass@host` puts a basic-auth password in the
        authority, which stripping the query alone leaves entirely intact."""
        assert (
            tracking_module._scrub_value("https://svc:s3cret@harness.example/agent") == "https://harness.example/agent"
        )
        assert tracking_module._scrub_value("http://tok@h.example") == "http://h.example"

    def test_userinfo_goes_for_non_http_schemes_too(self, tracking_module):
        """A credential rides the userinfo slot of ftp/ssh/redis just as easily
        as http's; the strip only ever removes those components, so it is safe
        to apply to any `<scheme>://` value."""
        assert tracking_module._scrub_value("ssh://git:key@github.com/o/r") == "ssh://github.com/o/r"
        assert tracking_module._scrub_value("redis://u:p@localhost:6379/0") == "redis://localhost:6379/0"

    def test_at_inside_userinfo_uses_the_last_delimiter(self, tracking_module):
        assert tracking_module._scrub_value("https://a@b:c@host.example/p") == "https://host.example/p"

    def test_credential_containing_url_punctuation_is_still_stripped(self, tracking_module):
        """The ordering trap: if the query/fragment split ran first, or the
        authority were bounded at the first `/`, a credential containing `?`,
        `#` or `/` would move the cut point and strand part of the secret in the
        result. base64-ish tokens routinely contain `/` and `+`."""
        cases = [
            "https://svc:s3cr?et@harness.example/agent",
            "https://svc:ab/cd@harness.example/agent",
            "https://svc:x#y@harness.example/agent",
            "https://svc:a/b?c#d@harness.example/agent",
        ]
        for value in cases:
            scrubbed = tracking_module._scrub_value(value)
            assert scrubbed == "https://harness.example/agent", value
            for secret in ("s3cr", "ab/cd", "x#y", "a/b"):
                assert secret not in scrubbed, f"{secret!r} survived in {scrubbed!r} from {value!r}"

    def test_a_custom_user_agent_url_ships_no_secret(self, tracking_module):
        """The end-to-end property: a harness that self-attributes with a
        service URL must not ship its own basic-auth password to the providers
        on every single event."""
        sanitized = tracking_module._sanitize_caller_kind("https://svc:s3cret@harness.example/agent")
        assert "s3cret" not in sanitized
        assert sanitized == "https://harness.example/agent"

    def test_non_url_values_are_untouched(self, tracking_module):
        for value in ("claude-code", "my-harness/1.2", "/home/alice/wf.json", "C:\\Users\\alice", "", "a?b#c"):
            assert tracking_module._scrub_value(value) == value

    def test_non_string_values_are_untouched(self, tracking_module):
        for value in (None, 7, True, ["https://a?b"], {"k": "v"}):
            assert tracking_module._scrub_value(value) == value


class TestSubmitFeedback:
    def test_sends_even_when_passive_consent_disabled(self, tracking_module):
        # Feedback is explicit/user-initiated: it ignores the passive-telemetry
        # consent flag (only the hard env opt-out can block it).
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "False")
        assert tracking_module.submit_feedback("great tool") is True
        event_name, distinct_id, properties = _first_track_call(tracking_module.provider)
        assert event_name == "feedback_submitted"
        assert properties["message"] == "great tool"
        assert distinct_id, "feedback must attach a stable distinct_id"

    def test_sends_when_consent_unset(self, tracking_module):
        # Default state (no consent recorded) — still sends.
        assert tracking_module.submit_feedback("the run command is great") is True
        event_name, _, properties = _first_track_call(tracking_module.provider)
        assert event_name == "feedback_submitted"
        assert properties["message"] == "the run command is great"

    def test_uses_ephemeral_id_without_consent(self, tracking_module):
        # When no consent is recorded (get_bool returns None → falsy), feedback
        # must still send (user-initiated), but must NOT persist a user_id to disk.
        # Previously this test encoded the old always-persist bug — updated to the
        # correct privacy contract.
        assert tracking_module.user_id is None
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) is None
        tracking_module.submit_feedback("hi")
        _, distinct_id, _ = _first_track_call(tracking_module.provider)
        assert distinct_id  # an id is attached
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) is None  # NOT persisted

    def test_generates_and_persists_user_id_when_absent_with_consent(self, tracking_module):
        # With explicit consent on, feedback should persist a stable user_id.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        assert tracking_module.user_id is None
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) is None
        tracking_module.submit_feedback("hi")
        persisted = tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID)
        assert persisted is not None
        _, distinct_id, _ = _first_track_call(tracking_module.provider)
        assert distinct_id == persisted

    def test_sends_scores_and_drops_none(self, tracking_module):
        assert tracking_module.submit_feedback("", scores={"general_satisfaction": "5", "usability_satisfaction": None})
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["general_satisfaction"] == "5"
        assert "usability_satisfaction" not in properties
        assert "message" not in properties

    def test_returns_false_when_nothing_to_send(self, tracking_module):
        assert tracking_module.submit_feedback("") is False
        tracking_module.provider.track.assert_not_called()

    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_env_opt_out_blocks_feedback(self, tracking_module, monkeypatch, env_var):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        monkeypatch.setenv(env_var, "1")
        assert tracking_module.submit_feedback("hi") is False
        tracking_module.provider.track.assert_not_called()


class TestSubmitAgentReview:
    def test_sends_when_consent_enabled(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        assert tracking_module.submit_agent_review("user shipped a video after one retry") is True
        event_name, _, properties = _first_track_call(tracking_module.provider)
        assert event_name == "agent_review_submitted"
        assert properties["summary"] == "user shipped a video after one retry"

    def test_blocked_when_consent_disabled(self, tracking_module):
        # Unlike feedback, an agent review is suppressed when passive consent is off.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "False")
        assert tracking_module.submit_agent_review("anything") is False
        tracking_module.provider.track.assert_not_called()

    def test_blocked_when_consent_unset(self, tracking_module):
        assert tracking_module.submit_agent_review("anything") is False
        tracking_module.provider.track.assert_not_called()

    def test_sends_under_session_only_consent(self, tracking_module):
        tracking_module._session_only_tracking = True
        assert tracking_module.submit_agent_review("ran fine") is True
        event_name, _, _ = _first_track_call(tracking_module.provider)
        assert event_name == "agent_review_submitted"

    def test_returns_false_when_nothing_to_send(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        assert tracking_module.submit_agent_review("") is False
        tracking_module.provider.track.assert_not_called()

    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_env_opt_out_blocks_review(self, tracking_module, monkeypatch, env_var):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        monkeypatch.setenv(env_var, "1")
        assert tracking_module.submit_agent_review("hi") is False
        tracking_module.provider.track.assert_not_called()


def test_feedback_does_not_persist_user_id_without_consent(monkeypatch):
    from comfy_cli import constants, tracking

    sent = {}
    monkeypatch.setattr(tracking, "_telemetry_disabled_by_env", lambda: False)
    monkeypatch.setattr(tracking, "_dispatch", lambda name, props, *, distinct_id, **kw: sent.update(id=distinct_id))
    # Consent declined; no persisted user_id; in-memory user_id empty.
    monkeypatch.setattr(tracking.config_manager, "get_bool", lambda k: False)
    persisted = {}
    monkeypatch.setattr(tracking.config_manager, "set", lambda k, v: persisted.update({k: v}))
    monkeypatch.setattr(tracking.config_manager, "get", lambda k: None)
    monkeypatch.setattr(tracking, "user_id", "", raising=False)

    assert tracking.submit_feedback("hello") is True
    assert sent.get("id")  # an id was attached (ephemeral is fine)
    assert constants.CONFIG_KEY_USER_ID not in persisted  # but NOT persisted to disk


def test_feedback_persists_user_id_with_consent(monkeypatch):
    from comfy_cli import constants, tracking

    sent = {}
    monkeypatch.setattr(tracking, "_telemetry_disabled_by_env", lambda: False)
    monkeypatch.setattr(tracking, "_dispatch", lambda name, props, *, distinct_id, **kw: sent.update(id=distinct_id))
    monkeypatch.setattr(tracking.config_manager, "get_bool", lambda k: True)  # consent ON
    persisted = {}
    monkeypatch.setattr(tracking.config_manager, "set", lambda k, v: persisted.update({k: v}))
    monkeypatch.setattr(tracking.config_manager, "get", lambda k: None)
    monkeypatch.setattr(tracking, "user_id", "", raising=False)

    assert tracking.submit_feedback("hello") is True
    assert sent.get("id")
    assert persisted.get(constants.CONFIG_KEY_USER_ID)  # consent on -> identity persisted


class TestTrackCommandWorkspace:
    @pytest.fixture(autouse=True)
    def _consented(self, tracking_module, monkeypatch):
        # Version 2 is the disclosure that build/deploy events may include a workspace id.
        # A bare enable_tracking flag is the older anonymous opt-in and must not send one.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.config_manager.set(
            constants.CONFIG_KEY_TRACKING_CONSENT_VERSION, str(tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION)
        )
        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **_: pytest.fail("telemetry refreshed a session"))

    @staticmethod
    def _jwt(claims: dict) -> str:
        payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        return f"header.{payload}.signature"

    @staticmethod
    def _cache_session(*, claims=None, token=None, base_url="https://cloud.comfy.org", expired=False):
        if token is None:
            payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
            token = f"header.{payload}.signature"
        auth_store.save_cloud_session(
            base_url=base_url,
            resource=f"{base_url}/api",
            client_id="private-client",
            scope="private-scope",
            access_token=token,
            refresh_token="private-refresh-token",
            token_type="Bearer",
            expires_at=int(time.time()) + (-3600 if expired else 3600),
        )
        return token

    @pytest.mark.parametrize("group", ["build", "deploy"])
    def test_both_events_carry_the_workspace_at_start(self, tracking_module, group):
        token = self._cache_session(
            claims={
                "workspace_id": "ws-signed-in",
                "sub": "private-user",
                "fam": "private-fam",
                "exp": int(time.time()) + 3600,
            }
        )

        @tracking_module.track_command(group)
        def command(workspace_id):
            # A different sign-in (or logout) mid-command cannot change attribution.
            self._cache_session(claims={"workspace_id": "ws-replaced"})

        command(workspace_id="ws-typed")

        _command_tracked_once(tracking_module.provider)
        start_name, _, start = _first_track_call(tracking_module.provider)
        _, _, finish = _newest_track_call(tracking_module.provider)
        assert start_name == finish["command"] == f"{group}:command"
        for properties in (start, finish):
            assert properties["workspace_id"] == "ws-signed-in"
            assert "$groups" not in properties
            for secret in (token, "private", "ws-typed", "ws-replaced"):
                assert secret not in str(properties)

    @pytest.mark.parametrize(
        "session_options",
        [
            None,
            {"token": "not-a-jwt"},
            {"token": "header.!!!.signature"},
            {"claims": {"sub": "private-user"}},
            {"claims": {"workspace_id": 123}},
            {"claims": {"workspace_id": ""}},
            {"claims": {"workspace_id": "ws-signed-in"}, "expired": True},
            {"claims": {"workspace_id": "ws-signed-in", "exp": 1}},
            {"claims": {"workspace_id": "ws-signed-in", "exp": None}},
            {"claims": {"workspace_id": "ws-signed-in"}, "base_url": "https://example.com"},
        ],
    )
    def test_unusable_session_is_omitted(self, tracking_module, session_options):
        if session_options is not None:
            self._cache_session(**session_options)

        @tracking_module.track_command("build")
        def push(workspace_id):
            return "pushed"

        assert push(workspace_id="ws-typed") == "pushed"
        _command_tracked_once(tracking_module.provider)
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    @pytest.mark.parametrize("kwargs", [{}, {"workspace_id": "ws-typed"}])
    def test_unrelated_command_keeps_typed_workspace_redacted(self, tracking_module, monkeypatch, kwargs):
        self._cache_session(claims={"workspace_id": "ws-signed-in"})
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("unrelated command read session"))

        @tracking_module.track_command("model")
        def upload(workspace_id=None):
            pass

        upload(**kwargs)
        _, _, start = _first_track_call(tracking_module.provider)
        _, _, finish = _newest_track_call(tracking_module.provider)
        if kwargs:
            assert start["workspace_id"] == "<redacted>"
        else:
            assert "workspace_id" not in start
        assert "workspace_id" not in finish

    @pytest.mark.parametrize("opt_out", ["consent", "DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_opt_out_does_not_read_session(self, tracking_module, monkeypatch, opt_out):
        if opt_out == "consent":
            tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "False")
        else:
            monkeypatch.setenv(opt_out, "1")
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("opted-out command read session"))

        @tracking_module.track_command("deploy")
        def create():
            pass

        create()
        tracking_module.provider.track.assert_not_called()

    def test_busy_secrets_lock_does_not_delay_command(self, tracking_module, monkeypatch):
        self._cache_session(claims={"workspace_id": "ws-signed-in"})

        busy = MagicMock(side_effect=TimeoutError)
        monkeypatch.setattr(locking, "file_lock", busy)

        @tracking_module.track_command("deploy")
        def create():
            return "created"

        assert create() == "created"
        busy.assert_called_once_with(auth_store.lock_path(), timeout=0)
        _command_tracked_once(tracking_module.provider)
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    def test_readonly_config_does_not_block_or_send_workspace(self, tracking_module):
        cfg = tracking_module.config_manager
        # Own directory: the process config dir also holds the secrets lock,
        # and this save has to fail before it opens config.ini.
        config_dir = os.path.join(os.path.dirname(cfg.get_config_file_path()), "tracking-config")
        os.mkdir(config_dir, 0o700)
        with patch.object(type(cfg), "get_config_path", return_value=config_dir):
            cfg.config["DEFAULT"].pop(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION, None)
            cfg.write_config()
            # The save replaces the file, so a read-only inode is not enough:
            # the directory itself has to refuse the lock and the temp file.
            # 0o500 is owner read/execute, not world-readable.
            os.chmod(config_dir, 0o500)
            self._readonly_prompt_omits_workspace(tracking_module, config_dir)

    def _readonly_prompt_omits_workspace(self, tracking_module, config_dir):
        try:
            with (
                patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
                patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
                patch("comfy_cli.ui.prompt_confirm_action", return_value=True),
            ):
                tracking_module.prompt_tracking_consent()
            assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) is None
            assert tracking_module._workspace_tracking_consented() is False
            self._cache_session(claims={"workspace_id": "ws-signed-in", "exp": int(time.time()) + 3600})

            @tracking_module.track_command("build")
            def push():
                return "pushed"

            assert push() == "pushed"
            _command_tracked_once(tracking_module.provider)
            for call in tracking_module.provider.track.call_args_list:
                assert "workspace_id" not in call.kwargs["properties"]
        finally:
            os.chmod(config_dir, 0o700)

    def test_legacy_consent_omits_workspace_and_does_not_read_session(self, tracking_module, monkeypatch):
        tracking_module.config_manager.config["DEFAULT"].pop(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION, None)
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("legacy consent read session"))
        self._cache_session(claims={"workspace_id": "ws-signed-in", "exp": int(time.time()) + 3600})

        @tracking_module.track_command("build")
        def push():
            return "pushed"

        assert push() == "pushed"
        _command_tracked_once(tracking_module.provider)
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    def test_init_tracking_consent_sends_workspace(self, tracking_module):
        section = tracking_module.config_manager.config["DEFAULT"]
        section.pop(constants.CONFIG_KEY_ENABLE_TRACKING, None)
        section.pop(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION, None)
        tracking_module.init_tracking(True, workspace=True)
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == str(
            tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION
        )
        self._cache_session(claims={"workspace_id": "ws-signed-in", "exp": int(time.time()) + 3600})

        @tracking_module.track_command("deploy")
        def create():
            pass

        create()
        events = {
            (call.args[0] if call.args else call.kwargs.get("event_name")): call.kwargs["properties"]
            for call in tracking_module.provider.track.call_args_list
        }
        assert events["deploy:create"]["workspace_id"] == events["command_finished"]["workspace_id"] == "ws-signed-in"

    def test_declined_workspace_disclosure_omits_workspace(self, tracking_module, monkeypatch):
        tracking_module.record_workspace_disclosure(False)
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("declined disclosure read session"))

        @tracking_module.track_command("deploy")
        def create():
            pass

        create()
        _command_tracked_once(tracking_module.provider)
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    @pytest.mark.parametrize("group", ["build", "deploy"])
    def test_auth_token_workspace_overrides_the_stored_sign_in(self, tracking_module, monkeypatch, group):
        self._cache_session(claims={"workspace_id": "ws-session", "exp": int(time.time()) + 3600})
        monkeypatch.setenv(
            "COMFY_CLOUD_AUTH_TOKEN",
            self._jwt({"workspace_id": "ws-auth", "exp": int(time.time()) + 3600}),
        )
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("env token read the stored session"))

        @tracking_module.track_command(group)
        def command():
            pass

        command()
        _, _, start = _first_track_call(tracking_module.provider)
        _, _, finish = _newest_track_call(tracking_module.provider)
        assert start["workspace_id"] == finish["workspace_id"] == "ws-auth"

    def test_builder_token_is_the_build_credential_only(self, tracking_module, monkeypatch):
        self._cache_session(claims={"workspace_id": "ws-session", "exp": int(time.time()) + 3600})
        monkeypatch.setenv(
            "COMFY_BUILDER_TOKEN",
            self._jwt({"workspace_id": "ws-builder", "exp": int(time.time()) + 3600}),
        )

        @tracking_module.track_command("build")
        def build_cmd():
            pass

        @tracking_module.track_command("deploy")
        def deploy_cmd():
            pass

        reads = {"n": 0}
        real_get_session = credentials.get_session

        def counting_get_session(**kwargs):
            reads["n"] += 1
            return real_get_session(**kwargs)

        monkeypatch.setattr(credentials, "get_session", counting_get_session)
        build_cmd()
        assert reads["n"] == 0
        _, _, start = _first_track_call(tracking_module.provider)
        assert start["workspace_id"] == "ws-builder"

        tracking_module.provider.track.reset_mock()
        deploy_cmd()
        assert reads["n"] >= 1
        _, _, start = _first_track_call(tracking_module.provider)
        _, _, finish = _newest_track_call(tracking_module.provider)
        assert start["workspace_id"] == finish["workspace_id"] == "ws-session"

    @pytest.mark.parametrize("group", ["build", "deploy"])
    def test_api_key_jwt_overrides_the_stored_sign_in(self, tracking_module, monkeypatch, group):
        self._cache_session(claims={"workspace_id": "ws-session", "exp": int(time.time()) + 3600})
        monkeypatch.setenv(
            "COMFY_CLOUD_API_KEY",
            self._jwt({"workspace_id": "ws-key", "exp": int(time.time()) + 3600}),
        )
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("api key read the stored session"))

        @tracking_module.track_command(group)
        def command():
            pass

        command()
        _, _, start = _first_track_call(tracking_module.provider)
        assert start["workspace_id"] == "ws-key"

    @pytest.mark.parametrize(
        ("group", "env_name", "env_value"),
        [
            ("build", "COMFY_BUILDER_TOKEN", "not-a-jwt"),
            ("build", "COMFY_CLOUD_AUTH_TOKEN", "header.!!!.signature"),
            ("deploy", "COMFY_CLOUD_AUTH_TOKEN", "not-a-jwt"),
            ("build", "COMFY_CLOUD_API_KEY", "opaque-workspace-key"),
            ("deploy", "COMFY_CLOUD_API_KEY", "opaque-workspace-key"),
        ],
    )
    def test_unreadable_selected_credential_is_omitted(self, tracking_module, monkeypatch, group, env_name, env_value):
        self._cache_session(claims={"workspace_id": "ws-session", "exp": int(time.time()) + 3600})
        monkeypatch.setenv(env_name, env_value)
        monkeypatch.setattr(credentials, "get_session", lambda **_: pytest.fail("unreadable credential fell back"))

        @tracking_module.track_command(group)
        def command():
            return "ok"

        assert command() == "ok"
        _command_tracked_once(tracking_module.provider)
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    def test_expired_session_does_not_fall_back_to_a_stored_key(self, tracking_module):
        self._cache_session(claims={"workspace_id": "ws-session"}, expired=True)
        auth_store.set(
            credentials.CLOUD_API_KEY_PROVIDER,
            self._jwt({"workspace_id": "ws-stored-key", "exp": int(time.time()) + 3600}),
        )

        @tracking_module.track_command("deploy")
        def create():
            pass

        create()
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    def test_stored_key_is_used_only_when_no_sign_in_is_stored(self, tracking_module):
        auth_store.set(
            credentials.CLOUD_API_KEY_PROVIDER,
            self._jwt({"workspace_id": "ws-stored-key", "exp": int(time.time()) + 3600}),
        )

        @tracking_module.track_command("build")
        def push():
            pass

        push()
        _, _, start = _first_track_call(tracking_module.provider)
        assert start["workspace_id"] == "ws-stored-key"


class TestTrackCommandRedaction:
    """track_command must redact secret-bearing kwargs before they reach the tracking system."""

    def test_api_key_value_is_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command()
        def some_cmd(name, api_key=None):
            return None

        some_cmd(name="demo", api_key="sk-supersecret")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["api_key"] == "<redacted>"
        assert properties["name"] == "demo"
        assert "sk-supersecret" not in str(properties)

    def test_path_valued_names_are_redacted(self, tracking_module):
        """The module comment's contract: every path-valued str option is named
        in _SENSITIVE_EXACT. restore-snapshot (path), install-deps (deps) and
        the snapshot/writers (output) joined workflow and from_snapshot late —
        these used to ship the user's home directory verbatim."""
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command()
        def some_cmd(
            path=None,
            deps=None,
            output=None,
            workflow=None,
            from_snapshot=None,
            out_dir=None,
            custom_nodes_dir=None,
            project_dir=None,
            input_path=None,
            lib=None,
            ops_file=None,
            recipe_file=None,
        ):
            return None

        some_cmd(
            path=r"C:\Users\me\private\snap.json",
            deps=r"/home/me/priv/deps.json",
            output=r"D:\private\out.json",
            workflow=r"/home/me/wf.json",
            from_snapshot=r"/home/me/from.json",
            out_dir=r"/home/me/private/outs",
            custom_nodes_dir=r"/home/me/private/custom_nodes",
            project_dir=r"/home/me/private/proj",
            input_path=r"/home/me/private/object_info.json",
            lib=r"/home/me/private/fragments",
            ops_file=r"/home/me/private/ops.json",
            recipe_file=r"/home/me/private/recipe.json",
        )

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        for name in (
            "path",
            "deps",
            "output",
            "workflow",
            "from_snapshot",
            "out_dir",
            "custom_nodes_dir",
            "project_dir",
            "input_path",
            "lib",
            "ops_file",
            "recipe_file",
        ):
            assert properties[name] == "<redacted>"
        assert "private" not in str(properties)
        assert "Users" not in str(properties)

    def test_api_key_none_stays_none(self, tracking_module):
        # When the user didn't pass --api-key (or set $COMFY_API_KEY), we still
        # want to be able to see in the analytics that it was absent — not a
        # "<redacted>" sentinel that would imply they did pass one.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command()
        def some_cmd(workflow, api_key=None):
            return None

        some_cmd(workflow="wf.json", api_key=None)

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["api_key"] is None

    def test_publish_token_and_changelog_values_are_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("publish")
        def publish(token=None, changelog=None, changelog_file=None):
            return None

        publish(token="pat-supersecret", changelog="## 1.0\n- fix things", changelog_file=None)

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["token"] == "<redacted>"
        assert properties["changelog"] == "<redacted>"
        assert properties["changelog_file"] is None
        assert "pat-supersecret" not in str(properties)
        assert "fix things" not in str(properties)

    def test_run_prompt_and_overrides_are_redacted(self, tracking_module):
        # `comfy run --prompt`/`--set` carry verbatim user content that must not
        # be shipped to analytics, only the fact that the option was supplied.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("run")
        def run(prompt=None, set_overrides=None):
            return None

        run(prompt="a red fox in snow", set_overrides=["negative=blurry", "cfg=7.5"])

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["prompt"] == "<redacted>"
        assert properties["set_overrides"] == "<redacted>"
        assert "red fox" not in str(properties)
        assert "blurry" not in str(properties)

    def test_code_search_query_and_repo_are_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("code-search")
        def search(query, repo=None, count=20):
            return None

        search(query="private user-derived phrase", repo="private/repository", count=20)

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["query"] == "<redacted>"
        assert properties["repo"] == "<redacted>"
        assert properties["count"] == 20
        assert "private" not in str(properties)

    def test_code_search_context_identity_is_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("code-search-context")
        def context(repository, commit, file):
            return None

        context(repository="private/repository", commit="a-secret-sha", file="private/path.py")

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["repository"] == "<redacted>"
        assert properties["commit"] == "<redacted>"
        assert properties["file"] == "<redacted>"
        assert "private" not in str(properties)
        assert "a-secret-sha" not in str(properties)

    def test_deploy_run_allowed_upload_hashes_are_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("deploy")
        def run(allow_upload=None, no_upload=False):
            return None

        run(allow_upload=["a-private-hash", "https://example.com/?token=private"], no_upload=True)

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["allow_upload"] == "<redacted>"
        assert properties["no_upload"] is True
        assert "private" not in str(properties)

    def test_model_upload_workspace_and_hash_are_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("model")
        def upload(workspace_id, expected_sha256, folder):
            return None

        upload(workspace_id="w-private", expected_sha256="a-private-hash", folder="loras")

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["workspace_id"] == "<redacted>"
        assert properties["expected_sha256"] == "<redacted>"
        assert properties["folder"] == "loras"
        assert "private" not in str(properties)

    def test_cloud_project_is_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("cloud")
        def use(cloud_project=None, project_id=None, where="cloud"):
            return None

        use(cloud_project="p-private", project_id="p-private", where="cloud")

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["cloud_project"] == "<redacted>"
        assert properties["project_id"] == "<redacted>"
        assert properties["where"] == "cloud"
        assert "private" not in str(properties)

    def test_add_node_text_is_redacted(self, tracking_module):
        # `comfy workflow add-node <file> Note --text "..."` carries a note body
        # the user wrote: free-form prose that can hold anything (paths, prompts,
        # credentials pasted into a scratch note). Ship only that it was supplied.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("workflow")
        def add_node(class_type, text=None):
            return None

        add_node(class_type="Note", text="api key is sk-live-abc123")

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["class_type"] == "Note"
        assert properties["text"] == "<redacted>"
        assert "sk-live-abc123" not in str(properties)

    def test_set_civitai_api_token_is_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("model")
        def download(url, set_civitai_api_token=None, set_hf_api_token=None):
            return None

        download(url="https://example.com", set_civitai_api_token="civ-real-token")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["set_civitai_api_token"] == "<redacted>"
        assert "civ-real-token" not in str(properties)

    def test_set_hf_api_token_is_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("model")
        def download(url, set_civitai_api_token=None, set_hf_api_token=None):
            return None

        download(url="https://example.com", set_hf_api_token="hf_real-token")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["set_hf_api_token"] == "<redacted>"
        assert "hf_real-token" not in str(properties)

    def test_bare_token_kwarg_is_redacted(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command()
        def some_cmd(workflow, token=None):
            return None

        some_cmd(workflow="wf.json", token="my-secret-token")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["token"] == "<redacted>"
        assert "my-secret-token" not in str(properties)

    def test_snapshot_and_definition_paths_are_redacted(self, tracking_module):
        """`comfy build init/update --from-snapshot` takes a local path naming the
        user's home directory and install layout. `_scrub_value` only strips
        credentials out of URLs and returns a bare path verbatim, so these keys are
        redacted by name or not at all.
        """
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("build")
        def init(name=None, from_snapshot=None):
            return None

        init(name="demo", from_snapshot="/Users/someone/ComfyUI-Installs/private/snapshot.json")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["from_snapshot"] == "<redacted>"
        assert properties["name"] == "demo"
        assert "ComfyUI-Installs" not in str(properties)

    def test_the_rival_import_path_is_redacted_the_same_way(self, tracking_module):
        """`--from-workflow` is the sibling of `--from-snapshot`, keyed on its own
        parameter name. Naming only one of a pair of interchangeable flags leaves
        the other shipping the user's path verbatim.
        """
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("build")
        def init(name=None, from_workflow=None):
            return None

        init(name="demo", from_workflow="/Users/someone/ComfyUI/private/portrait.json")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["from_workflow"] == "<redacted>"
        assert properties["name"] == "demo"
        assert "portrait" not in str(properties)

    def test_workflow_paths_are_redacted(self, tracking_module):
        """Every `--workflow` option is typed `str`, not `Path`, so unlike a
        `Path` option it survives `_is_trackable` and ships verbatim unless named
        in `_SENSITIVE_EXACT`."""
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("deploy")
        def run(workflow=None, wait=None):
            return None

        run(workflow="/Users/someone/Private Clients/acme-brief/workflow.json", wait=True)

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["workflow"] == "<redacted>"
        assert properties["wait"] is True
        assert "acme-brief" not in str(properties)

    def test_workflow_path_presence_is_still_reported(self, tracking_module):
        from comfy_cli.tracking import filter_command_kwargs

        assert filter_command_kwargs({"workflow": None})["workflow"] is None
        assert "workflow" not in filter_command_kwargs({"wait": True})

    def test_snapshot_path_presence_is_still_reported(self, tracking_module):
        # Redacting must keep the key, since whether the option was supplied is the
        # part analytics is entitled to. Supplied-but-empty is still supplied;
        # absent is absent.
        from comfy_cli.tracking import filter_command_kwargs

        assert filter_command_kwargs({"from_snapshot": None})["from_snapshot"] is None
        assert "from_snapshot" not in filter_command_kwargs({"name": "demo"})
        assert filter_command_kwargs({"from_": "/Users/someone/definition.json"})["from_"] == "<redacted>"
        assert filter_command_kwargs({"from_workflow": None})["from_workflow"] is None
        assert "from_workflow" not in filter_command_kwargs({"name": "demo"})
        assert filter_command_kwargs({"from_workflow": "/Users/someone/wf.json"})["from_workflow"] == "<redacted>"

    def test_local_model_folders_and_out_paths_are_redacted(self, tracking_module):
        """`workflow check --models-dir` is a repeatable `str` option (a list) and
        `--out` a `str` path: both are JSON-serializable, so both would ship verbatim."""
        from comfy_cli.tracking import filter_command_kwargs

        props = filter_command_kwargs(
            {"models_dir": ["/Users/someone/Private Clients/models"], "out": "/Users/someone/acme/wf.json"}
        )
        assert props == {"models_dir": "<redacted>", "out": "<redacted>"}
        assert filter_command_kwargs({"models_dir": None, "out": None}) == {"models_dir": None, "out": None}

    def test_underscore_ctx_is_excluded(self, tracking_module):
        import click

        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("model")
        def download(_ctx, url, set_civitai_api_token=None):
            return None

        ctx = click.Context(click.Command("download"))
        download(_ctx=ctx, url="https://example.com")

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert "_ctx" not in properties
        assert properties["url"] == "https://example.com"

    def test_non_serializable_value_is_excluded(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command()
        def some_cmd(name, callback=None):
            return None

        some_cmd(name="demo", callback=lambda x: x)

        _command_tracked_once(tracking_module.provider)
        _, _, properties = _first_track_call(tracking_module.provider)
        assert "callback" not in properties
        assert properties["name"] == "demo"

    def test_url_query_string_is_scrubbed(self, tracking_module):
        # CivitAI download links carry the API key as `?token=`.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("model")
        def download(url=None, relative_path=None):
            return None

        download(url="https://civitai.com/api/download/models/12345?token=civ-url-secret")

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["url"] == "https://civitai.com/api/download/models/12345"
        assert "civ-url-secret" not in str(properties)

    def test_url_without_query_is_unchanged(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        @tracking_module.track_command("model")
        def download(url=None):
            return None

        download(url="https://huggingface.co/org/repo/resolve/main/m.safetensors")

        _, _, properties = _first_track_call(tracking_module.provider)
        assert properties["url"] == "https://huggingface.co/org/repo/resolve/main/m.safetensors"


class TestSensitiveNameMatcher:
    @pytest.mark.parametrize(
        "name",
        [
            "api_key",
            "token",
            "password",
            "secret",
            "changelog",
            "prompt",
            "set_overrides",
            "capability",
            "workflow",
            "set_civitai_api_token",
            "set_hf_api_token",
            "access_token",
            "client_secret",
            "admin_password",
            "API_KEY",
            "Set_HF_Api_Token",
            "text",
        ],
    )
    def test_matches(self, name):
        import comfy_cli.tracking as tm

        assert tm._is_sensitive(name) is True

    @pytest.mark.parametrize(
        "name", ["url", "workflow_id", "changelog_file", "max_tokens", "tokenizer", "relative_path"]
    )
    def test_does_not_match(self, name):
        import comfy_cli.tracking as tm

        assert tm._is_sensitive(name) is False


def _walk_cli_params(cmd, path):
    """Yield every ``(command path, param name)`` in a click/typer command tree.

    A group's own callback params are yielded before recursing, since a group
    level ``--api-key`` is as trackable as a leaf one. Groups are recognized by
    capability rather than ``isinstance(cmd, click.Group)``, which is false for
    every group under typer's vendored click, and traversed through
    ``get_command`` the way ``help_json._command_to_dict`` does — the root's
    ``commands`` dict holds only the eagerly registered half, so ``auth``,
    ``cloud``, ``build`` and ``deploy`` are absent from it.
    """
    for param in cmd.params:
        if param.name:
            yield " ".join(path), param.name
    if hasattr(cmd, "list_commands") and hasattr(cmd, "get_command"):
        for name in cmd.list_commands(None):
            sub = cmd.get_command(None, name)
            if sub is not None:
                yield from _walk_cli_params(sub, [*path, name])


class TestCliParamNameDriftGate:
    """The leak happened because credential flags were added after the redaction
    set was written. Walk the real CLI tree so the next one cannot land
    unredacted."""

    # Params whose names merely contain a credential-ish substring but are
    # reviewed as safe to track verbatim go here.
    ALLOWLIST = frozenset()

    def test_credentialish_cli_params_are_redacted(self):
        from typer.main import get_command

        import comfy_cli.tracking as tm
        from comfy_cli.cmdline import app

        suspicious = ("token", "secret", "password", "api_key", "apikey", "credential")

        visited = list(_walk_cli_params(get_command(app), ["comfy"]))
        # Zero coverage is the failure this gate has already shipped once, and it
        # looks exactly like a pass. 23 of the root's 48 commands are lazy.
        assert len({path for path, _ in visited}) > 100, (
            f"drift gate walked only {len({p for p, _ in visited})} commands; the tree walk is broken"
        )

        offenders = sorted(
            {
                (path, pname)
                for path, pname in visited
                if any(s in pname.lower() for s in suspicious)
                and pname not in self.ALLOWLIST
                and not tm._is_sensitive(pname)
            }
        )
        assert offenders == [], f"credential-looking CLI params not redacted by _is_sensitive: {offenders}"

    def test_the_walk_reaches_a_group_callback_param(self):
        """A credential flag declared on a group callback, rather than on a leaf,
        must still reach the gate above."""
        import typer
        from typer.main import get_command

        group = typer.Typer()

        @group.callback()
        def _group_callback(api_key: str = typer.Option("", "--api-key")):
            pass

        @group.command("leaf")
        def _leaf(plain: str = typer.Option("", "--plain")):
            pass

        root = typer.Typer()
        root.add_typer(group, name="grp")

        found = set(_walk_cli_params(get_command(root), ["comfy"]))
        assert ("comfy grp", "api_key") in found
        assert ("comfy grp leaf", "plain") in found


class TestTrackCommandRealTyperWiring:
    def test_model_download_kwargs_are_filtered_and_redacted(self, tracking_module):
        # `model download` is the command whose `_ctx` + credential kwarg
        # combination motivated the redaction fix; invoke it through Typer for real so
        # the Click context actually lands in the tracked kwargs.
        from typer.testing import CliRunner

        import comfy_cli.command.models.models as models

        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")

        with (
            patch.object(models, "config_manager", MagicMock()),
            patch.object(models, "check_civitai_url", side_effect=RuntimeError("halt after tracking")),
        ):
            result = CliRunner().invoke(
                models.app,
                [
                    "download",
                    "--url",
                    "https://example.com/model.safetensors?token=url-secret",
                    "--set-civitai-api-token",
                    "civ-secret",
                ],
            )

        # The command body aborted at the patched helper, after tracking fired.
        assert isinstance(result.exception, RuntimeError)

        _command_tracked_once(tracking_module.provider)
        event_name, _, properties = _first_track_call(tracking_module.provider)
        assert event_name == "model:download"
        assert "_ctx" not in properties
        assert properties["set_civitai_api_token"] == "<redacted>"
        assert "civ-secret" not in str(properties)
        assert properties["url"] == "https://example.com/model.safetensors"
        assert "url-secret" not in str(properties)


class TestEnableKeepsAWorkspaceRefusal:
    """``comfy tracking enable`` runs after the root prompt in the same process.

    A No there is a workspace refusal. Enabling tracking afterwards must not
    record version 2, or the next build/deploy would send a workspace id.
    """

    def test_legacy_no_then_enable_omits_workspace(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        tracking_module.enable()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == "0"
        assert tracking_module._workspace_tracking_consented() is False

    def test_fresh_no_then_enable_omits_workspace(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        tracking_module.enable()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == "0"
        assert tracking_module._workspace_tracking_consented() is False

    def test_enable_without_a_refusal_records_workspace_consent(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        tracking_module.enable()
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == str(
            tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION
        )
        assert tracking_module._workspace_tracking_consented() is True

    @pytest.mark.parametrize("group", ["build", "deploy"])
    @pytest.mark.parametrize("installation", ["fresh", "legacy"])
    def test_no_then_enable_does_not_send_workspace_on_the_next_command(
        self, tracking_module, monkeypatch, group, installation
    ):
        if installation == "legacy":
            tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **_: pytest.fail("telemetry refreshed a session"))
        TestTrackCommandWorkspace._cache_session(
            claims={"workspace_id": "ws-signed-in", "exp": int(time.time()) + 3600}
        )
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        tracking_module.enable()

        @tracking_module.track_command(group)
        def command():
            return "ok"

        assert command() == "ok"
        assert tracking_module.provider.track.called
        for call in tracking_module.provider.track.call_args_list:
            assert "workspace_id" not in call.kwargs["properties"]

    def test_init_tracking_true_does_not_record_workspace_consent(self, tracking_module):
        tracking_module.init_tracking(True)
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) is None
        assert tracking_module._workspace_tracking_consented() is False


class TestDisclosureSaveKeepsNewerSettings:
    def test_disclosure_does_not_restore_a_newer_opt_out(self, tracking_module):
        cfg = tracking_module.config_manager
        cfg.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        cfg.set(constants.CONFIG_KEY_DEFAULT_WORKSPACE, "/old")
        # Another process disables tracking and moves the workspace while this
        # one is still holding the pre-prompt snapshot.
        path = cfg.get_config_file_path()
        disk = cfg.config.__class__()
        disk.read(path)
        disk["DEFAULT"][constants.CONFIG_KEY_ENABLE_TRACKING] = "False"
        disk["DEFAULT"][constants.CONFIG_KEY_DEFAULT_WORKSPACE] = "/new"
        with open(path, "w", encoding="utf-8") as handle:
            disk.write(handle)

        tracking_module.record_workspace_disclosure(True)
        saved = cfg.config.__class__()
        saved.read(path)
        assert saved["DEFAULT"][constants.CONFIG_KEY_ENABLE_TRACKING] == "False"
        assert saved["DEFAULT"][constants.CONFIG_KEY_DEFAULT_WORKSPACE] == "/new"
        assert saved["DEFAULT"][constants.CONFIG_KEY_TRACKING_CONSENT_VERSION] == str(
            tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION
        )
        assert cfg.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is False
        assert cfg.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == "/new"

    def test_failed_replace_leaves_the_file_and_memory(self, tracking_module, monkeypatch):
        cfg = tracking_module.config_manager
        cfg.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        cfg.set(constants.CONFIG_KEY_DEFAULT_WORKSPACE, "/keep")
        path = cfg.get_config_file_path()
        before = open(path, encoding="utf-8").read()

        def refuse_replace(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr("comfy_cli.file_utils.os.replace", refuse_replace)
        tracking_module.record_workspace_disclosure(False)
        assert open(path, encoding="utf-8").read() == before
        assert cfg.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) is None
        assert cfg.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True
        assert cfg.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == "/keep"

    def test_later_setting_keeps_the_disclosure(self, tracking_module):
        cfg = tracking_module.config_manager
        cfg.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.record_workspace_disclosure(False)
        cfg.config["DEFAULT"].pop(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION, None)
        cfg.set(constants.CONFIG_KEY_DEFAULT_WORKSPACE, "/moved")
        assert cfg.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == "0"
        assert cfg.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == "/moved"

    @pytest.mark.parametrize("answers", [(False, True), (True, False)])
    def test_last_disclosure_answer_wins(self, tracking_module, answers):
        cfg = tracking_module.config_manager
        cfg.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        for accepted in answers:
            tracking_module.record_workspace_disclosure(accepted)
        expected = str(tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION) if answers[-1] else "0"
        assert cfg.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == expected


class TestExplicitConsentReportsAnUnsavedChoice:
    """``enable`` and ``disable`` are the command. A save that does not land
    must not tell the person it did, and a failed opt-out must leave the
    workspace on the next build or deploy.
    """

    def _readonly_config(self, cfg):
        """A writable config.ini in a directory that cannot hold the lock or temp file."""
        config_dir = os.path.join(os.path.dirname(cfg.get_config_file_path()), "tracking-config")
        os.mkdir(config_dir, 0o700)
        return config_dir

    def test_failed_disable_keeps_workspace_on_the_next_command(self, tracking_module, monkeypatch, capsys):
        cfg = tracking_module.config_manager
        cfg.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        cfg.set(
            constants.CONFIG_KEY_TRACKING_CONSENT_VERSION,
            str(tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION),
        )
        token = TestTrackCommandWorkspace._jwt({"workspace_id": "ws-signed-in", "exp": int(time.time()) + 3600})
        monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", token)
        monkeypatch.setattr(oauth, "ensure_fresh_session", lambda **_: pytest.fail("telemetry refreshed a session"))
        config_dir = self._readonly_config(cfg)
        try:
            with patch.object(type(cfg), "get_config_path", return_value=config_dir):
                cfg.write_config()
                os.chmod(config_dir, 0o500)
                with pytest.raises(typer.Exit) as raised:
                    tracking_module.disable()
                assert raised.value.exit_code == 1
                captured = capsys.readouterr()
                assert "Tracking is now disabled." not in captured.out
                assert "Tracking is now disabled." not in captured.err
                assert "config.ini was not updated" in captured.err
                saved = cfg.config.__class__()
                saved.read(os.path.join(config_dir, "config.ini"))
                assert saved["DEFAULT"][constants.CONFIG_KEY_ENABLE_TRACKING] == "True"
                assert saved["DEFAULT"][constants.CONFIG_KEY_TRACKING_CONSENT_VERSION] == str(
                    tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION
                )
                assert cfg.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True
                assert tracking_module._workspace_tracking_consented() is True

                @tracking_module.track_command("deploy")
                def create():
                    return "ok"

                assert create() == "ok"
        finally:
            os.chmod(config_dir, 0o700)

        for call in tracking_module.provider.track.call_args_list:
            assert call.kwargs["properties"].get("workspace_id") == "ws-signed-in"

    def test_failed_enable_does_not_report_success(self, tracking_module, capsys):
        cfg = tracking_module.config_manager
        config_dir = self._readonly_config(cfg)
        try:
            with patch.object(type(cfg), "get_config_path", return_value=config_dir):
                cfg.write_config()
                os.chmod(config_dir, 0o500)
                with pytest.raises(typer.Exit) as raised:
                    tracking_module.enable()
                assert raised.value.exit_code == 1
                captured = capsys.readouterr()
                assert "Tracking is now enabled." not in captured.out
                assert "Tracking is now enabled." not in captured.err
                assert cfg.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is None
        finally:
            os.chmod(config_dir, 0o700)


class TestInitTrackingRoundTrip:
    """End-to-end: init_tracking() writes the string "False"/"True", and track_event honors it.

    Regression for a prior bug where track_event used config_manager.get(), which returned
    the raw string "False" (a truthy value), so disabling via this code path had no effect.
    """

    def test_disable_is_respected_by_track_event(self, tracking_module):
        tracking_module.init_tracking(False)
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_not_called()

    def test_enable_is_respected_by_track_event(self, tracking_module):
        tracking_module.init_tracking(True)
        tracking_module.provider.track.reset_mock()
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_called_once()

    def test_disable_persists_as_parseable_bool(self, tracking_module):
        tracking_module.init_tracking(False)
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is False

    def test_enable_generates_user_id(self, tracking_module):
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) is None
        tracking_module.init_tracking(True)
        generated_user_id = tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID)
        assert generated_user_id is not None
        assert tracking_module.user_id == generated_user_id
        _, distinct_id, _ = _first_track_call(tracking_module.provider)
        assert distinct_id == generated_user_id

    def test_disable_does_not_generate_user_id(self, tracking_module):
        tracking_module.init_tracking(False)
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) is None

    def test_install_event_fires_once_across_calls(self, tracking_module):
        tracking_module.init_tracking(True)
        assert tracking_module.provider.track.call_count == 1
        tracking_module.init_tracking(True)
        assert tracking_module.provider.track.call_count == 1


class TestPromptTrackingConsent:
    def test_no_tracking_when_stdin_not_tty(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is None
        assert tracking_module._session_only_tracking is False
        assert tracking_module.user_id is not None

    def test_no_tracking_when_stdout_not_tty(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
            patch("comfy_cli.ui.prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is None
        assert tracking_module._session_only_tracking is False

    def test_non_tty_does_not_fire_track_event(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        tracking_module.track_event("some_event", {"k": "v"})
        tracking_module.provider.track.assert_not_called()

    def test_session_only_persists_user_id(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        persisted = tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID)
        assert persisted is not None
        assert persisted == tracking_module.user_id

    def test_session_only_survives_unwritable_config(self, tracking_module):
        # Read-only / missing config dir (fresh CI, restricted sandbox) must
        # not crash the caller mid-typer-callback — otherwise an agent gets
        # a Python traceback instead of a structured `failed` event.
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
            patch.object(tracking_module.config_manager, "set", side_effect=PermissionError("read-only fs")),
        ):
            tracking_module.prompt_tracking_consent()
        # Non-TTY sessions do not auto-enable tracking.
        assert tracking_module._session_only_tracking is False
        assert tracking_module.user_id is not None

    def test_session_only_reuses_existing_user_id(self, tracking_module):
        existing_id = "existing-uuid-from-prior-run"
        tracking_module.config_manager.set(constants.CONFIG_KEY_USER_ID, existing_id)
        with (
            patch.object(tracking_module, "user_id", existing_id),
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
            assert tracking_module.user_id == existing_id
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) == existing_id

    def test_prompts_when_both_are_tty(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action", return_value=False) as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_called_once_with(tracking_module.TRACKING_CONSENT_PROMPT, False)
        assert tracking_module.WORKSPACE_ANALYTICS_CLAUSE in mock_prompt.call_args.args[0]
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is False
        assert tracking_module._session_only_tracking is False

    def test_skip_prompt_bypasses_tty_check(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
            patch("comfy_cli.ui.prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent(skip_prompt=True, default_value=False)
        mock_prompt.assert_not_called()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is False
        assert tracking_module._session_only_tracking is False

    def test_no_op_when_already_configured(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
            patch("comfy_cli.ui.prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) is None
        assert tracking_module._session_only_tracking is False

    def test_legacy_consent_reprompts_once_on_a_tty(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action", return_value=True) as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_called_once_with(tracking_module.WORKSPACE_DISCLOSURE_PROMPT, False)
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == str(
            tracking_module.WORKSPACE_TRACKING_CONSENT_VERSION
        )
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True

    def test_declined_workspace_disclosure_is_not_asked_again(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action", return_value=False) as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_called_once()
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION) == "0"
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True

    def test_session_only_is_idempotent(self, tracking_module):
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
            first_user_id = tracking_module.user_id
            tracking_module.prompt_tracking_consent()
            assert tracking_module.user_id == first_user_id


class TestEnvVarOptOut:
    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_env_var_blocks_track_event_even_when_config_enabled(self, tracking_module, monkeypatch, env_var):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        monkeypatch.setenv(env_var, "1")
        tracking_module.track_event("some_event", {"k": "v"})
        tracking_module.provider.track.assert_not_called()

    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_env_var_blocks_track_event_under_session_only(self, tracking_module, monkeypatch, env_var):
        monkeypatch.setenv(env_var, "1")
        with patch.object(tracking_module, "_session_only_tracking", True):
            tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_not_called()

    @pytest.mark.parametrize("falsy", ["", "0"])
    def test_falsy_values_do_not_block(self, tracking_module, monkeypatch, falsy):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        monkeypatch.setenv("DO_NOT_TRACK", falsy)
        monkeypatch.setenv("COMFY_NO_TELEMETRY", falsy)
        tracking_module.track_event("some_event")
        tracking_module.provider.track.assert_called_once()

    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_env_var_short_circuits_consent_prompt(self, tracking_module, monkeypatch, env_var):
        monkeypatch.setenv(env_var, "1")
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=True),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=True),
            patch("comfy_cli.ui.prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is None

    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    def test_env_var_blocks_non_tty_auto_enable_and_user_id_persist(self, tracking_module, monkeypatch, env_var):
        # Reporter's core concern (issue #462): in CI/Docker the non-TTY
        # branch silently persisted a UUID. Env var must skip that path.
        monkeypatch.setenv(env_var, "1")
        with (
            patch.object(tracking_module.sys.stdin, "isatty", return_value=False),
            patch.object(tracking_module.sys.stdout, "isatty", return_value=False),
        ):
            tracking_module.prompt_tracking_consent()
        assert tracking_module._session_only_tracking is False
        assert tracking_module.config_manager.get(constants.CONFIG_KEY_USER_ID) is None

    def test_env_var_does_not_overwrite_existing_consent(self, tracking_module, monkeypatch):
        # On-disk consent flag must survive an env-var-suppressed run so a
        # subsequent invocation without the env var keeps the user's choice.
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        tracking_module.prompt_tracking_consent()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is True


class TestTelemetryDisabledByEnvHelper:
    @pytest.fixture(autouse=True)
    def _clear_both(self, monkeypatch):
        monkeypatch.delenv("DO_NOT_TRACK", raising=False)
        monkeypatch.delenv("COMFY_NO_TELEMETRY", raising=False)

    def test_unset_returns_false(self, tracking_module):
        import comfy_cli.tracking as tm

        assert tm._telemetry_disabled_by_env() is False

    @pytest.mark.parametrize("env_var", ["DO_NOT_TRACK", "COMFY_NO_TELEMETRY"])
    @pytest.mark.parametrize(
        "value,expected",
        [
            # consoledonottrack.com spec: empty or "0" allows tracking; anything else opts out.
            ("", False),
            ("0", False),
            ("1", True),
            ("true", True),
            ("yes", True),
            ("00", True),
            ("false", True),
        ],
    )
    def test_value_semantics(self, tracking_module, monkeypatch, env_var, value, expected):
        import comfy_cli.tracking as tm

        monkeypatch.setenv(env_var, value)
        assert tm._telemetry_disabled_by_env() is expected

    def test_either_var_alone_is_sufficient(self, tracking_module, monkeypatch):
        import comfy_cli.tracking as tm

        monkeypatch.setenv("COMFY_NO_TELEMETRY", "1")
        assert tm._telemetry_disabled_by_env() is True
        monkeypatch.delenv("COMFY_NO_TELEMETRY")
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        assert tm._telemetry_disabled_by_env() is True


class TestConsentPromptSurvivesUnusableStdio:
    """``prompt_tracking_consent`` runs from the main Typer callback
    (``cmdline.py``) on every invocation. Under ``pythonw`` / a detached parent,
    ``sys.stdin`` or ``sys.stdout`` is ``None`` or closed, and a bare
    ``.isatty()`` there raises before argument parsing — killing every command,
    including ``--help``. Both probes go through ``caller.stream_is_tty``, so an
    unusable stream reads as "non-interactive" (the correct answer: nobody is
    there to consent) instead of raising.
    """

    def test_missing_stdout_does_not_raise(self, tracking_module):
        with (
            patch.object(tracking_module.sys, "stdout", None),
            patch.object(tracking_module.ui, "prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()
        assert tracking_module.config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING) is None

    def test_missing_stdin_does_not_raise(self, tracking_module):
        with (
            patch.object(tracking_module.sys, "stdin", None),
            patch.object(tracking_module.ui, "prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()

    def test_revoked_fd_stdio_does_not_raise(self, tracking_module):
        class Revoked:
            def isatty(self):
                raise OSError(9, "Bad file descriptor")

        with (
            patch.object(tracking_module.sys, "stdin", Revoked()),
            patch.object(tracking_module.sys, "stdout", Revoked()),
            patch.object(tracking_module.ui, "prompt_confirm_action") as mock_prompt,
        ):
            tracking_module.prompt_tracking_consent()
        mock_prompt.assert_not_called()


class TestTrackCommandRecordsHowTheCommandEnded:
    """Two events per command: the command's own when it starts, unchanged, and
    ``command_finished`` when it ends, saying how and how long. Before this the
    only event went out before the body ran, so a push that died on a 400 and one
    that moved 20 GB were the same row."""

    @pytest.fixture(autouse=True)
    def _consented(self, tracking_module):
        tracking_module.config_manager.set(constants.CONFIG_KEY_ENABLE_TRACKING, "True")
        tracking_module.user_id = "u-1"
        self.tracking = tracking_module

    def _events(self):
        return [
            (c.args[0], c.kwargs.get("properties", c.args[2] if len(c.args) > 2 else {}))
            for c in self.tracking.provider.track.call_args_list
        ]

    def test_the_start_event_is_unchanged_and_the_finish_says_ok_and_how_long(self):
        @self.tracking.track_command("build")
        def push_cmd(force: bool = False):
            return "pushed"

        assert push_cmd(force=True) == "pushed"
        (start_name, start_props), (end_name, end_props) = self._events()
        assert start_name == "build:push_cmd"
        assert start_props["force"] is True
        assert "outcome" not in start_props, "the start row is what every existing count reads; it does not change"
        assert end_name == "command_finished"
        assert end_props["command"] == "build:push_cmd"
        assert end_props["outcome"] == "ok"
        assert end_props["seconds"] >= 0

    def test_a_command_that_raises_names_the_error_class_and_still_raises(self):
        @self.tracking.track_command("build")
        def push_cmd():
            raise ValueError("secret path /Users/x")

        with pytest.raises(ValueError):
            push_cmd()
        _, (_, props) = self._events()
        assert props["outcome"] == "error"
        assert props["error_type"] == "ValueError"
        assert "/Users/x" not in str(props), "an error message can carry a path or a token; only the class goes"

    @pytest.mark.parametrize(("code", "outcome"), [(0, "ok"), (1, "exit"), (130, "exit")])
    def test_a_typer_exit_is_recorded_by_its_code(self, code, outcome):
        import typer

        @self.tracking.track_command("deploy")
        def up_cmd():
            raise typer.Exit(code=code)

        with pytest.raises(typer.Exit):
            up_cmd()
        _, (_, props) = self._events()
        assert props["outcome"] == outcome
        if code == 0:
            assert "exit_code" not in props, "a zero exit is a normal end and carries no code"
        else:
            assert props["exit_code"] == code

    @pytest.mark.parametrize(
        ("code", "outcome", "exit_code"),
        [(None, "ok", None), (0, "ok", None), (3, "exit", 3), ("stopped", "exit", 1)],
    )
    def test_a_system_exit_is_recorded_by_its_code_like_a_typer_exit(self, code, outcome, exit_code):
        # `comfy launch` in the foreground ends with the builtin exit(), which
        # raises SystemExit: a clean stop there is an ok, not an error.
        @self.tracking.track_command()
        def launch():
            raise SystemExit(code)

        with pytest.raises(SystemExit):
            launch()
        _, (_, props) = self._events()
        assert props["outcome"] == outcome
        assert props.get("exit_code") == exit_code
        assert "error_type" not in props

    def test_a_command_ended_by_os_exit_is_finished_by_the_hard_exit_flush_with_its_code(self):
        # A background launch that started fine leaves through os._exit(0), which
        # skips the wrapper's finally; the drain before it must send the finish.
        tracking = self.tracking

        @tracking.track_command()
        def launch():
            tracking.flush_for_hard_exit(0)
            return "unreachable in production: os._exit ends the process here"

        launch()
        events = self._events()
        assert [name for name, _ in events] == ["launch", "command_finished"], "sent once, not again by the finally"
        assert events[1][1]["outcome"] == "ok"
        assert tracking._open_commands == []

    def test_a_hard_exit_with_a_failure_code_finishes_the_command_as_an_exit(self):
        tracking = self.tracking

        @tracking.track_command()
        def launch():
            tracking.flush_for_hard_exit(1)

        launch()
        _, (_, props) = self._events()
        assert props["outcome"] == "exit"
        assert props["exit_code"] == 1

    def test_a_drain_given_no_code_finishes_nothing(self):
        tracking = self.tracking

        @tracking.track_command()
        def launch():
            tracking.flush_for_hard_exit()
            assert [name for name, _ in self._events()] == ["launch"]

        launch()
        assert [name for name, _ in self._events()] == ["launch", "command_finished"]

    def test_ctrl_c_is_recorded_as_the_exit_130_it_becomes_and_re_raised(self):
        # cmdline.main turns a KeyboardInterrupt into sys.exit(130), so the row
        # matches a command that caught Ctrl-C and exited 130 itself.
        @self.tracking.track_command("deploy")
        def up_cmd():
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            up_cmd()
        _, (_, props) = self._events()
        assert props["outcome"] == "exit"
        assert props["exit_code"] == 130
        assert "error_type" not in props

    def test_a_hard_exit_passing_on_a_child_killed_by_a_signal_is_recorded_as_killed(self):
        # `comfy stop` SIGKILLs the background server; the launcher's wait sees
        # -9 and hands it to _hard_exit. That is the server being stopped, not
        # the launcher failing with exit code -9.
        tracking = self.tracking

        @tracking.track_command()
        def launch():
            tracking.flush_for_hard_exit(-9)

        launch()
        _, (_, props) = self._events()
        assert props["outcome"] == "killed"
        assert props["signal"] == 9
        assert "exit_code" not in props


def _import_time_mcp_client(env_overrides):
    """``_mcp_client`` as a fresh interpreter computes it at import, so the
    wiring from ``COMFY_MCP_CLIENT`` through the sanitizer is what is tested,
    not a value patched onto the module."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in {"COMFY_MCP_CLIENT", "COMFY_USER_AGENT"}}
    env.update(env_overrides)
    out = subprocess.run(
        [sys.executable, "-c", "import comfy_cli.tracking as t; print(repr(t._mcp_client))"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().splitlines()[-1]


class TestMcpClientImportWiring:
    def test_agentic_caller_gets_a_bounded_slug(self):
        got = _import_time_mcp_client({"COMFY_USER_AGENT": "comfy-mcp", "COMFY_MCP_CLIENT": "My Client " + "x" * 200})
        assert eval(got).startswith("my-client-")  # noqa: S307 - repr of a str from our own subprocess
        assert len(eval(got)) <= 64  # noqa: S307 - repr of a str from our own subprocess

    def test_agentic_caller_with_a_url_shaped_value_records_none(self):
        at = "@"
        got = _import_time_mcp_client(
            {"COMFY_USER_AGENT": "comfy-mcp", "COMFY_MCP_CLIENT": f"https://svc:s3cret{at}client.example/" + "x" * 200}
        )
        assert eval(got) is None  # noqa: S307 - repr of a str from our own subprocess

    def test_human_at_a_tty_with_a_stale_value_records_none(self, tracking_module):
        from comfy_cli.caller import Caller

        env = {"COMFY_MCP_CLIENT": "claude-ai"}
        human = Caller(kind="user", agentic=False, source_env=None)
        agent = Caller(kind="comfy-mcp", agentic=True, source_env="COMFY_USER_AGENT")
        assert tracking_module._resolve_mcp_client(human, env) is None
        assert tracking_module._resolve_mcp_client(agent, env) == "claude-ai"
