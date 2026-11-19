from __future__ import annotations

import atexit
import copy
import functools
import json
import logging as logginglib
import os
import queue
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import typer

from comfy_cli import constants, logging, ui
from comfy_cli.caller import detect_caller, detect_mcp_client, stream_is_tty
from comfy_cli.config_manager import ConfigManager
from comfy_cli.workspace_manager import WorkspaceManager

if TYPE_CHECKING:
    from posthog import Posthog

# Ignore logs from urllib3 that Mixpanel/PostHog use.
logginglib.getLogger("urllib3").setLevel(logginglib.ERROR)

# posthog-python reports every failed upload at ERROR on the "posthog" logger
# (it never logs above ERROR). Telemetry is best-effort by contract — a failed
# upload must not look like a product failure on the user's stderr — so silence
# it entirely unless the user is explicitly debugging (LOG_LEVEL=DEBUG).
if os.environ.get("LOG_LEVEL", "").upper() != "DEBUG":
    logginglib.getLogger("posthog").setLevel(logginglib.CRITICAL)

MIXPANEL_TOKEN = "93aeab8962b622d431ac19800ccc9f67"

# phc_* are public client-side write keys designed for embedding — safe to commit, same as MIXPANEL_TOKEN above.
# Override with $POSTHOG_API_KEY (see _resolve_posthog_token for the accepted shapes).
_POSTHOG_DEFAULT_TOKEN = "phc_iKfK86id4xVYws9LybMje0h44eGtfwFgRPIBehmy8rO"
POSTHOG_HOST = "https://t.comfy.org"


def _resolve_posthog_token() -> str:
    """Resolve the PostHog project write key, guarding against the
    $POSTHOG_API_KEY name collision: PostHog's own tooling uses that name for a
    personal (phx_) API key, which the ingestion endpoint rejects with a 401.
    Only a phc_* project write key is accepted as an override; an empty string
    still disables the provider (existing escape hatch); anything else is
    ignored in favor of the committed default.
    """
    raw = os.environ.get("POSTHOG_API_KEY")
    if raw is None:
        return _POSTHOG_DEFAULT_TOKEN
    if raw == "" or raw.startswith("phc_"):
        return raw
    # ERROR, not WARNING: the CLI's default LOG_LEVEL is ERROR (see
    # logging.setup_logging), so a WARNING here would be silently dropped and
    # the user would never learn their override was ignored.
    logging.error(
        "Ignoring $POSTHOG_API_KEY: not a phc_* project write key "
        "(personal phx_ keys cannot ingest events); using the built-in key."
    )
    return _POSTHOG_DEFAULT_TOKEN


# Only these events get the tracing_id --> workflow_run_id alias on PostHog.
EXECUTION_EVENTS = frozenset({"execution_start", "execution_success", "execution_error"})

# Namespace applied to event names on PostHog only, matching the
# app:/hub:/registry: surface-prefix convention in the shared project. Mixpanel
# keeps the bare legacy names (see ``mixpanel_name`` in track_event) so its
# historical streams stay continuous.
POSTHOG_EVENT_PREFIX = "cli:"

# Sanitize command kwargs before sending them as telemetry: _is_sensitive()
# masks credential-bearing names, _is_trackable() drops ctx/private/unserializable
# values, and _scrub_value() strips query strings off URL values.

_SENSITIVE_SUFFIXES = ("_token", "_api_key", "_secret", "_password")
# `token` is the publish PAT; `changelog` is bulky free text with no analytics
# value beyond its presence. `key` is the bare `--key` option carrying the Comfy
# Cloud API key (e.g. `cloud set-key`, auth store). `prompt` (the `comfy run
# --prompt` positive prompt), `set_overrides` (the `--set` field=value list) and
# `capability` (`knowledge pick` takes the user's own phrasing) are verbatim user
# content — like `changelog`, we keep the presence but never ship the text.
# Search terms have one channel and it is not this one: `knowledge.log_query`
# ships them clipped, under `knowledge_query`, where curation reads them.
# Sensitive values become "<redacted>" (the key is kept so we can still tell the
# option was supplied).
# `from_` (the retired `--from`), `from_snapshot` (`comfy build init/update
# --from-snapshot`) and `workflow` (every `--workflow` option, on every command
# that takes one) are local filesystem paths naming the user's home directory
# and their install layout, with no analytics value beyond having been supplied.
# `_scrub_value` cannot help here: it only strips credentials out of URLs and
# returns a bare path verbatim by design, so a path is only ever redacted by
# being named here. Any future path-valued option typed `str` (rather than
# `Path`, which `_is_trackable` drops wholesale) must be added here too.
_SENSITIVE_EXACT = frozenset(
    {
        "api_key",
        "key",
        "token",
        "password",
        "secret",
        "changelog",
        "prompt",
        "set_overrides",
        "from_",
        "from_snapshot",
        "from_workflow",
        "workflow",
        "capability",
        # `knowledge playbook` arguments: typed text, reported only via log_query.
        "playbook",
        "slice_id",
        # A ComfyUI clientId is capability-bearing: anyone who can reach the
        # server and knows it both receives that client's execution events and
        # evicts its socket by connecting as it. Redacted rather than dropped,
        # so "was --client-id used" stays measurable.
        "client_id",
        "query",
        "repo",
        "repository",
        "commit",
        "file",
        "path",
        "deps",
        "output",
        # path-valued options the sweep of every track_command callback found
        # (out_dir is the high-traffic one: comfy-mcp's fetch_outputs shells
        # out to `comfy download <prompt_id> -o <out_dir>` on the MCP path):
        "out_dir",
        "custom_nodes_dir",
        "project_dir",
        # `comfy launch --log-file` and COMFY_CLI_BACKGROUND_LOG name where a
        # local log is written; the path stays on the machine.
        "log_file",
        "input_path",
        "lib",
        "ops_file",
        "recipe_file",
        # `workflow add-node --text`: a note body is verbatim user content, like
        # `--prompt` — analytics only learns that the option was supplied.
        "text",
        # `deploy run --allow-upload` names the hashes of a person's own files.
        "allow_upload",
        # `model upload --workspace` names a Comfy Cloud workspace, which can
        # identify a customer; `--expected-sha256` names one of their files.
        # The kwarg is `workspace_id`, not `workspace`, so `deploy --workspace`
        # (a bool) stays measurable.
        "workspace_id",
        # `--cloud-project` names a Comfy Cloud project, which can identify a
        # customer, like `workspace_id`.
        "cloud_project",
        "project_id",
        # `comfy cloud project create|set-role|...`: user-written project
        # text, the id of a person and their role.
        "project_name",
        "project_description",
        "user_id",
        "role",
        "expected_sha256",
        # `--models-dir` (repeatable, so a list: the whole list is redacted) and
        # `--out` are local paths, typed `str` like `--workflow`.
        "models_dir",
        "out",
        # `workflow save --folder` names a Workflows-sidebar folder in the
        # user's own words, which can name a customer or project. The kwarg is
        # `sidebar_folder` so the model-folder IDs under `folder` stay measurable.
        "sidebar_folder",
        # `storage daemon-credential`: `--secret-file` is a local path to a
        # credential (a `Path`, which `_is_trackable` drops anyway) and
        # `credential_id` names one of Comfy's storage daemon credentials.
        "secret_file",
        "credential_id",
        # `storage location`: `location_id` names one of Comfy's storage
        # locations, which can name a bucket or a customer.
        "location_id",
        # `storage grant`: `grant_id` names a grant, and `--scope`, kept as
        # `grant_scope` so `skills --scope` stays measurable, names the
        # workspace or person it is to.
        "grant_id",
        "grant_scope",
        # `storage location register --bucket` names a bucket, which can name a
        # customer, like `location_id`.
        "bucket",
    }
)


def _is_sensitive(name: str) -> bool:
    """True if *name* looks like a credential. Case-insensitive; matches the
    snake_case suffixes only (Typer kwargs are always snake_case)."""
    lower = name.lower()
    return lower in _SENSITIVE_EXACT or lower.endswith(_SENSITIVE_SUFFIXES)


def _is_trackable(name: str, value: object) -> bool:
    """True if the (name, value) kwarg is safe to send. Drops ctx/context,
    underscore-prefixed names, and values json can't serialize -- posthog-python
    coerces unserializable values and ships them (e.g. a Click Context) rather
    than raising the way Mixpanel does, so we must reject them ourselves."""
    if name in ("ctx", "context"):
        return False
    if name.startswith("_"):
        return False
    try:
        json.dumps(value)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return True


# Any `<scheme>://` prefix, not just http(s): a credential can ride the userinfo
# slot of ftp/ssh/redis/etc. just as easily, and the scrub below is safe for all
# of them (it only ever removes the query, fragment, and userinfo components).
_URL_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)


def _scrub_value(value: object) -> object:
    """Strip the credential-bearing components out of a top-level URL string.

    Two of them, both observed in the wild:

    - **query string and fragment** — CivitAI download links carry the API
      token as ``?token=``.
    - **userinfo** — ``scheme://user:secret@host/path`` puts a basic-auth
      password in the authority. Reachable through ``COMFY_USER_AGENT``, whose
      value becomes the ``caller_kind`` stamped on every event, so a harness
      that self-attributes with a service URL would otherwise ship its own
      credential to both providers on every command.

    Non-URL strings are returned verbatim. That leaves a bare filesystem path
    (or a ``file://`` one) carrying a username untouched — deliberately: there
    is no general way to tell a private path segment from a public one, and
    such a value is not a credential. Redacting the whole value is the job of
    ``_is_sensitive``, keyed on the property name.
    """
    if not isinstance(value, str) or not _URL_SCHEME_RE.match(value):
        return value
    scheme, sep, rest = value.partition("://")
    # ORDER MATTERS: userinfo comes off FIRST, and on the last `@` in the whole
    # remainder — before any path/query/fragment split.
    #
    # Splitting the query off first (or bounding the authority at the first
    # `/`) assumes a well-formed URL, and the values that worry us are exactly
    # the malformed ones. `https://svc:s3cr?et@host/agent` would strand the
    # first half of the password in the result, and `https://svc:ab/cd@host/p`
    # would return verbatim with the password intact — base64-ish tokens
    # routinely contain `/` and `?`. Cutting at the last `@` first makes the
    # credential's own contents irrelevant to where the cut lands.
    #
    # This errs toward removing too much: a legal-but-unusual path containing
    # an unencoded `@` loses its leading segments. That is the correct bias for
    # a scrub — the cost is analytics detail, the alternative is a leak.
    rest = rest.rpartition("@")[2]
    rest = rest.partition("?")[0].partition("#")[0]
    return f"{scheme}{sep}{rest}"


# The four intrinsic caller kinds are short and fixed, but COMFY_USER_AGENT lets
# a caller name itself anything and detect_caller only lowercases it. 64 chars is
# ample for a self-attribution label ("claude-code", "my-harness/1.2").
_CALLER_KIND_MAX_LEN = 64


def _sanitize_caller_kind(kind: str) -> str:
    """Make the caller label safe to ship as a telemetry property.

    ``caller_kind`` rides EVERY event — including ``feedback_submitted``, which
    is dispatched even when passive-telemetry consent is off — and a custom
    ``COMFY_USER_AGENT`` is arbitrary user-supplied text that could hold a path,
    a URL, or unbounded junk. Give it the same treatment command kwargs get:
    strip credentials embedded in a URL value, then cap the length so a
    pathological label can't ship an unbounded string to both providers.
    """
    scrubbed = _scrub_value(kind)
    text = scrubbed if isinstance(scrubbed, str) else str(scrubbed)
    return text[:_CALLER_KIND_MAX_LEN]


# Generate a unique tracing ID per command.
config_manager = ConfigManager()
cli_version = config_manager.get_cli_version()

# tracking all events for a single user
user_id = config_manager.get(constants.CONFIG_KEY_USER_ID)
# tracking all events for a single command
tracing_id = str(uuid.uuid4())
# Who is driving this process: "user" | "pipe" | "agent" | "claude-code" | a
# lowercased custom COMFY_USER_AGENT label. Computed once at import, matching
# the cli_version/tracing_id pattern above, so we don't re-run isatty per event.
_caller = detect_caller()
_caller_kind = _sanitize_caller_kind(_caller.kind)
# Whether that label is self-attributed free text rather than a kind the CLI
# derived itself. Taken from `source_env`, which is authoritative, NOT from
# membership in _INTRINSIC_CALLER_KINDS: `COMFY_USER_AGENT=user` produces the
# string "user" while being exactly the self-attributed case, so a set-membership
# test would let an agentic caller pass itself off as a human.
_caller_kind_is_custom = _caller.source_env == "COMFY_USER_AGENT"
# The assistant behind an MCP server driving this CLI (``COMFY_MCP_CLIENT``),
# sanitized like a custom caller label, or None when no server named one. Sent
# as ``mcp_client`` on consent-gated events only; see ``_dispatch``. Only for an
# agentic caller: a stale value inherited by a human at a TTY would otherwise
# credit their usage to an assistant beside ``caller_kind="user"``.


def _resolve_mcp_client(caller, env=None) -> str | None:
    raw = detect_mcp_client(env) if caller.agentic else None
    return _sanitize_caller_kind(raw) if raw else None


_mcp_client = _resolve_mcp_client(_caller)


def _intrinsic_caller_kind() -> str:
    """``_caller_kind``, or ``"custom"`` when it is a self-attributed label.

    For the one send path the user has NOT consented to passively — feedback,
    which ships on an explicit user action and is suppressed only by the hard
    env opt-out — a free-text, environment-derived label is more than the
    analytics question needs. "Was this a human or an agent?" is answered just
    as well by the closed set, so a custom ``COMFY_USER_AGENT`` collapses to
    the literal ``"custom"`` there rather than riding along verbatim.
    """
    return "custom" if _caller_kind_is_custom else _caller_kind


workspace_manager = WorkspaceManager()

# Process-scoped opt-in used when running non-interactively before the
# user has ever recorded a consent choice. Captures agentic usage without
# persisting the consent flag, so a later interactive run can still
# prompt the human. The anonymous user_id is persisted separately for
# stable agent identity in analytics.
_session_only_tracking = False


def _telemetry_disabled_by_env() -> bool:
    """Return True if telemetry is suppressed via environment variable.

    Honors the cross-tool ``DO_NOT_TRACK`` convention
    (https://consoledonottrack.com/) and the project-specific
    ``COMFY_NO_TELEMETRY``. Per the spec, any value other than empty or
    ``"0"`` opts out.
    """
    for name in ("DO_NOT_TRACK", "COMFY_NO_TELEMETRY"):
        val = os.environ.get(name, "")
        if val and val != "0":
            return True
    return False


# Click/Typer completion instruction tokens. The ``_*_COMPLETE`` var carries an
# ``instruction_shell`` pair whose instruction is ``complete`` (resolve args) or
# ``source`` (emit the completion script) — neither runs a command.
_COMPLETION_INSTRUCTIONS = frozenset({"complete", "source"})


def _in_shell_completion() -> bool:
    """Return True when the process is resolving shell tab-completion rather
    than running a real command.

    Click/Typer trigger completion by re-invoking the CLI with a
    ``_<PROG_NAME>_COMPLETE`` environment variable set (e.g. ``_COMFY_COMPLETE``
    under fish, bash, and zsh). No command actually runs on that path, so there
    is no telemetry to send — detecting it lets us skip standing up the PostHog
    client (a background thread + network setup), which is wasted work on an
    inert path (GitHub #506). The prog name varies with the invoking entrypoint
    (``comfy`` / ``comfy-cli`` / ``comfycli``) and any user alias, so match the
    ``_..._COMPLETE`` pattern rather than a fixed name.

    The var's value is Click/Typer's completion *instruction* — ``complete_bash``
    / ``source_zsh`` (Typer 8.x style) or ``bash_complete`` (Click 7.x style),
    i.e. an ``instruction_shell`` / ``shell_instruction`` pair. Require a
    recognized instruction token so a stray or empty user-exported
    ``_FOO_COMPLETE`` can't silently suppress telemetry on a real command run.
    Snapshot the keys with ``list(...)`` so a concurrent env mutation on another
    thread can't raise ``RuntimeError: dictionary changed size during iteration``.
    """
    for name in list(os.environ):
        if not (name.startswith("_") and name.endswith("_COMPLETE")):
            continue
        if _COMPLETION_INSTRUCTIONS & set(os.environ.get(name, "").split("_")):
            return True
    return False


def _consent_enabled() -> bool:
    """Whether passive telemetry may be sent right now: no env opt-out AND the
    user has consented (persisted flag) or a session-only opt-in is active.

    This is the full gate. Agent-authored data (e.g. session reviews) rides it,
    so opting out of tracking by any means means nothing is sent."""
    if _telemetry_disabled_by_env():
        return False
    return bool(config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING)) or _session_only_tracking


class TelemetryProvider(Protocol):
    enabled: bool

    def track(self, event_name: str, distinct_id: str | None, properties: dict[str, Any]) -> None: ...

    def flush(self) -> None: ...


def _log_telemetry_debug(message: str) -> None:
    """Best-effort debug log that can never propagate out of telemetry code.

    Used on the Mixpanel worker's failure paths. The worker is a daemon thread
    that can outlive `_flush_all_providers`' deadline and so log *after* the
    stdlib's own `logging.shutdown` atexit hook has closed the handlers; on top
    of that, a raise from inside an `except` handler would kill the worker for
    the rest of the process. Neither is worth a user-visible traceback.
    """
    try:
        logging.debug(message)
    except BaseException:  # noqa: BLE001  # pragma: no cover - defensive
        pass


class MixpanelProvider:
    # A CLI invocation emits ~1-3 events, so this cap is effectively unreachable
    # outside pathological cases. It exists so a wedged worker (blackholed
    # endpoint) can't let an unbounded backlog accumulate — dropping is the
    # correct trade for best-effort telemetry.
    _QUEUE_MAX = 256

    def __init__(self, token: str):
        self.client = None
        if token:
            # Imported here, not at module scope: see `_get_providers`.
            from mixpanel import Consumer as MixpanelConsumer
            from mixpanel import Mixpanel

            # mixpanel-python's default Consumer uses request_timeout=None → an
            # unbounded, synchronous requests.post, so a blackholed telemetry
            # endpoint (accepts TCP, never responds) hangs whichever thread sends.
            # Sends now happen on the worker below rather than
            # the caller's thread, so this bound caps how long ONE send can occupy
            # the queue — and with it, how much of the atexit drain's shared 5s
            # deadline a single in-flight event can consume. retry_limit=1
            # (default is 4 with backoff) keeps a blackholed send to a single ~10s
            # attempt instead of ~40s+ across retries.
            self.client = Mixpanel(token, consumer=MixpanelConsumer(request_timeout=10, retry_limit=1))
            # Dispatch is queue-and-drain so track() never blocks the caller:
            # @track_command fires its event *before* running the
            # wrapped command body, and `run` fires execution_start before
            # submitting the workflow, so an inline send put a synchronous HTTP
            # round-trip on the hot path of every consented invocation.
            self._queue: queue.Queue = queue.Queue(maxsize=self._QUEUE_MAX)
            # flush() waits on this counter rather than `queue.join()`:
            # `join()` is unconditional and unbounded, so a worker that never
            # comes back would block every later flush() forever — including
            # direct callers of the public method, who have no deadline of their
            # own. A counter plus a condition lets flush() wake the moment the
            # queue drains, and give up on a deadline or a dead worker.
            self._pending = 0
            self._drained = threading.Condition()
            # daemon=True with NO atexit hook of our own, and no shutdown
            # sentinel: `_flush_all_providers` is the single bounded shutdown
            # drain path, and the worker just dies with the process.
            # Constructed lazily on the first dispatched event (`_get_providers`
            # is only reached from `_dispatch`), so a run that sends nothing —
            # `comfy --help`, shell completion, no consent — never starts it.
            self._worker = threading.Thread(target=self._run, daemon=True, name="mixpanel-telemetry")
            try:
                self._worker.start()
            except RuntimeError as e:
                # "can't start new thread" under thread/FD/memory pressure. A
                # telemetry-side resource problem must not become a user-visible
                # provider-construction failure (`_get_providers` reports those
                # with logging.warning, i.e. on the user's stderr), so degrade to
                # an inert provider instead of letting it escape.
                _log_telemetry_debug(f"could not start the mixpanel worker; disabling mixpanel telemetry: {e}")
                self.client = None
        self.enabled = self.client is not None

    def _mark_done(self) -> None:
        """Retire one dequeued event and wake `flush()` once nothing is left."""
        try:
            with self._drained:
                self._pending -= 1
                if self._pending <= 0:
                    self._drained.notify_all()
        except BaseException:  # noqa: BLE001  # pragma: no cover - defensive
            pass

    def _run(self) -> None:
        """Drain the queue forever, one send at a time.

        A single worker over a single FIFO preserves per-process event ordering.
        Accepted semantic shift: mixpanel-python stamps an event's `time` when
        `client.track()` runs, which moves from call time to dequeue time —
        sub-second skew in practice, no dashboard impact.
        """
        while True:
            # The WHOLE body is guarded, not just the send: nothing detects or
            # restarts this thread, so anything that escapes wedges telemetry for
            # the rest of the process — every later event silently dropped and
            # every flush() burning its full deadline. BaseException rather than
            # Exception because a MemoryError or SystemExit out of the SDK would
            # do exactly that.
            item = None
            event_name = "<unknown>"
            try:
                item = self._queue.get()
                event_name, distinct_id, properties = item
                self.client.track(distinct_id=distinct_id, event_name=event_name, properties=properties)
            except BaseException as e:  # noqa: BLE001
                # debug, not warning: a telemetry failure must never surface on
                # the user's stderr (cf. the urllib3/posthog silencing above).
                _log_telemetry_debug(f"Failed to send mixpanel event {event_name}: {e}")
            finally:
                # In `finally`, and keyed on having actually dequeued something,
                # so a raising send can't leave flush() waiting on an event that
                # is never retired — nor retire one that was never taken.
                if item is not None:
                    self._mark_done()

    def track(self, event_name: str, distinct_id: str | None, properties: dict[str, Any]) -> None:
        if self.client is None or distinct_id is None:
            return
        # deepcopy, not dict(): `@track_command` fires its event *before* running
        # the wrapped body, and serialization now happens on the worker instead of
        # inline, so a shallow copy leaves nested values (Typer multi-value
        # options, feedback score dicts) aliased to objects the body can still
        # mutate — shipping post-mutation contents, or racing mixpanel's
        # json.dumps into "dictionary changed size during iteration" and dropping
        # the event. Copying here restores the old snapshot-at-call-time
        # semantics; a value deepcopy can't handle falls back to the shallow copy.
        try:
            payload = copy.deepcopy(properties)
        except Exception:  # noqa: BLE001
            payload = dict(properties)
        with self._drained:
            try:
                self._queue.put_nowait((event_name, distinct_id, payload))
            except queue.Full:
                _log_telemetry_debug(f"mixpanel queue full; dropping event {event_name}")
                return
            # Counted under the same lock the worker takes to retire an event, so
            # a send that completes before we return here can't decrement first.
            self._pending += 1

    def flush(self) -> None:
        if self.client is None:
            return
        # Waits for the queue to drain completely, including the send already in
        # flight — but bounded, and abandoned outright if the worker is gone.
        # `_flush_all_providers` supplies its own deadline at exit; this one is
        # for every other caller of what is, after all, a public method.
        deadline = time.monotonic() + _FLUSH_DEADLINE_SECONDS
        with self._drained:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._worker.is_alive():
                    _log_telemetry_debug(f"mixpanel flush gave up with {self._pending} event(s) still queued")
                    return
                # Short waits so a worker that dies mid-drain is noticed promptly
                # rather than at the deadline.
                self._drained.wait(timeout=min(remaining, 0.1))


# Every name posthog has used for its event-delivery atexit hook. Both are
# unregistered unconditionally: `atexit.unregister` is a no-op for a callable that
# was never registered, so covering a name the installed version lacks is free,
# while covering only the name it has is version-dependent and silently wrong.
_POSTHOG_ATEXIT_HOOKS = ("join", "_atexit")

# Posthog's OTHER atexit hooks, deliberately left registered. They drain the spans
# and metrics-autocapture features, which this provider does not use and which
# `PostHogProvider.flush` would therefore not drain either — so unregistering them
# would lose whatever they carry rather than bound it. Listed rather than ignored so
# a NEW hook name shows up as unhandled in
# `test_every_posthog_atexit_hook_is_either_unregistered_or_explicitly_kept`
# instead of being silently treated as one of these.
#
# NEITHER NAME EXISTS IN THE RANGE THIS PROJECT PINS. `posthog>=6,<8` registers
# exactly one atexit hook from `posthog/client.py` — `self.join` up to 7.38.0,
# `self._atexit` from 7.38.1 — and greps clean for both names below. They appear
# first in posthog 8.x (8.2.5: `_atexit_metrics_autocapture` in the constructor,
# `_atexit_spans` registered lazily when tracing is used), so this tuple is
# forward-looking at the next major bump and cannot affect shutdown today. That
# also answers the live question about them: an installed version in range enables
# neither feature by default, because neither hook is there to enable.
_POSTHOG_ATEXIT_HOOKS_KEPT = ("_atexit_spans", "_atexit_metrics_autocapture")


class PostHogProvider:
    _STANDARD_PROPERTIES = {
        "environment": "cli",
        "surface": "cli",
        "source": "cli",
        "trigger_source": "cli",
    }

    def __init__(self, token: str, host: str):
        self.client: Posthog | None = None
        self.enabled = False
        if not token:
            return
        # Imported here, not at module scope: see `_get_providers`.
        from posthog import Posthog

        # disable_geoip=False lets PostHog enrich events with IP-derived location.
        # max_retries/timeout tighten the consumer drain budget from the posthog
        # 7.x defaults (3 × 15s ≈ 50s worst case) to ~21s, so the atexit flush
        # can't linger on a blackholed endpoint after the terminal envelope is
        # already on stdout.
        self.client = Posthog(project_api_key=token, host=host, disable_geoip=False, max_retries=1, timeout=10)
        # Posthog's constructor registers its own atexit hook, which runs
        # synchronously on the main thread at shutdown — independently of
        # _flush_all_providers and NOT bounded by its daemon deadline. Against a
        # blackholed endpoint it can block after the terminal envelope is already
        # on stdout, defeating this change. Drop it so our bounded flush is the
        # only shutdown drain path.
        #
        # The hook's NAME IS NOT STABLE across the versions this project's pin
        # permits, and `atexit.unregister` against a callable that was never
        # registered silently does nothing. posthog 6.0.0 through 7.38.0 register
        # `self.join`; 7.38.1 (2026-08-12) renamed it to `self._atexit`, which
        # closes every delivery lane against a 1.0s process-global deadline
        # (`_ATEXIT_FLUSH_TIMEOUT_SECONDS`). Both are inside `posthog>=6,<8`, so
        # a fresh install resolving to 7.38.1+ gets the new name while uv.lock
        # pins 7.18.1 and gets the old one — which is why this held in CI and not
        # on PyPI. The boundary is read off the wheels: 7.38.0's `client.py` has
        # `atexit.register(self.join)`, 7.38.1's has
        # `atexit.register(self._atexit)`.
        #
        # Order makes it matter rather than merely waste a call: atexit runs LIFO,
        # this module registers `_flush_all_providers` at import, and the client
        # is built lazily on the first send, so posthog's hook is always the LATER
        # registration and therefore runs FIRST. With the unregister dead, its 1s
        # bound closes the consumers and our 5s drain then flushes a stopped
        # client — the queued `command_finished` event is the one that goes.
        #
        # So read the names off the client with getattr rather than naming one.
        # Unregistering a name the installed version does not have costs nothing;
        # naming only the one it does have is the bug this replaces.
        #
        # THERE IS NO RUNTIME CHECK THAT THIS REMOVED ANYTHING, and the obvious one
        # does not work: `atexit._ncallbacks()` counts registered SLOTS, and
        # `atexit.unregister` NULLs a slot without decrementing. Measured on
        # CPython 3.12.3 with two lines — register one bound method, unregister the
        # same bound method, count goes 0 -> 1 -> 1 — while the hook provably stops
        # running. So a before/after count cannot distinguish a removal from a
        # no-op, in any version, and there is no public API that enumerates the
        # callbacks. The guard is therefore a test, not an assertion here:
        # `test_posthog_provider_unregisters_every_hook_a_real_client_actually_registers`
        # records what the INSTALLED client registers and requires each one to be
        # unregistered or deliberately kept. That test only ever sees the pinned
        # version, so a fresh install resolving past the pin is covered instead by
        # `_POSTHOG_ATEXIT_HOOKS` carrying every name posthog has used.
        for hook_name in _POSTHOG_ATEXIT_HOOKS:
            hook = getattr(self.client, hook_name, None)
            if hook is not None:
                atexit.unregister(hook)
        self.enabled = True

    def track(self, event_name: str, distinct_id: str | None, properties: dict[str, Any]) -> None:
        if not self.enabled or self.client is None or distinct_id is None:
            return
        merged = {**self._STANDARD_PROPERTIES, **properties}
        # Membership check uses the canonical (unprefixed) name; the prefix is
        # cosmetic to the PostHog taxonomy and applied only at capture time.
        if event_name in EXECUTION_EVENTS and "tracing_id" in merged:
            merged.setdefault("workflow_run_id", merged["tracing_id"])
        self.client.capture(event=f"{POSTHOG_EVENT_PREFIX}{event_name}", distinct_id=distinct_id, properties=merged)

    def flush(self) -> None:
        if self.client is None:
            return
        # posthog-python ships asynchronously; without flush, short-lived CLI invocations silently drop in-flight events
        self.client.flush()


# Built on the first send, not at import. `mixpanel` pulls in pydantic (and thus
# the compiled pydantic_core extension) for its feature-flags module, and importing
# it here meant every `comfy` process held that .pyd open for its whole lifetime.
# On Windows a loaded DLL cannot be replaced, so `comfy install` — which shells out
# to `uv pip install` against its own interpreter's environment — could not upgrade
# pydantic_core and died with "Access is denied (os error 5)", leaving the package
# half-removed and every later `comfy` invocation unable to import it.
# Deferring the import means a run that never sends telemetry (no consent, or
# DO_NOT_TRACK) never loads the extension at all. See tests/comfy_cli/test_tracking_lazy_import.py.
PROVIDERS: list[TelemetryProvider] | None = None

# Building at import used to be single-shot courtesy of the import lock; keep that
# guarantee now that it happens on demand. Racing builds would strand a PostHog
# client — and its unflushed queue — in the list that lost.
_PROVIDERS_LOCK = threading.Lock()


def _get_providers() -> list[TelemetryProvider]:
    global PROVIDERS
    # Shell tab-completion (fish/bash/zsh) resolves the command tree without ever
    # running a command, so nothing is sent — don't stand up (or even import) the
    # telemetry SDKs on that inert path (GitHub #506). Today's lazy construction
    # already keeps completion inert because _dispatch never runs there; this makes
    # that guarantee explicit and independent of *when* providers get built.
    # Returned uncached so a real invocation is never affected.
    if _in_shell_completion():
        return []
    if PROVIDERS is None:
        with _PROVIDERS_LOCK:
            if PROVIDERS is None:
                # Construction runs the deferred SDK imports, so it can fail on exactly
                # the broken dependency tree this deferral exists to avoid (a half-removed
                # pydantic_core raises ImportError). Telemetry is best-effort: degrade to a
                # no-op rather than take the user's command down with us. Each provider is
                # built independently so one unusable SDK doesn't silence the other, and the
                # result is cached either way — including [] — so a doomed import isn't
                # retried on every later event.
                built = []
                for name, factory in (
                    ("MixpanelProvider", lambda: MixpanelProvider(MIXPANEL_TOKEN)),
                    ("PostHogProvider", lambda: PostHogProvider(_resolve_posthog_token(), POSTHOG_HOST)),
                ):
                    try:
                        built.append(factory())
                    except Exception as e:  # noqa: BLE001
                        logging.warning(f"Failed to initialize telemetry provider {name}, skipping it: {e}")
                PROVIDERS = built
    return PROVIDERS


app = typer.Typer()

# Disclosure added with consent version 2. Version is absent on installs that
# opted into "anonymous usage analytics" before workspace ids were sent; that
# older consent does not cover this property. "0" means the new disclosure was
# shown and declined. Only version 2 (or newer) may attach a workspace id.
WORKSPACE_TRACKING_CONSENT_VERSION = 2
WORKSPACE_ANALYTICS_CLAUSE = "Build and deploy events may include the workspace id of the credential the command uses."
TRACKING_OPT_IN_HELP = f"Opt in to usage analytics. {WORKSPACE_ANALYTICS_CLAUSE}"
TRACKING_OPT_OUT_HELP = "Opt out of usage analytics."
TRACKING_CONSENT_PROMPT = f"Do you agree to enable tracking to improve the application? {WORKSPACE_ANALYTICS_CLAUSE}"
WORKSPACE_DISCLOSURE_PROMPT = f"{WORKSPACE_ANALYTICS_CLAUSE} Include it?"


def _tracking_consent_version(store: ConfigManager | None = None) -> int | None:
    """Recorded disclosure version, or ``None`` when this install has not answered it."""
    raw = (config_manager if store is None else store).get(constants.CONFIG_KEY_TRACKING_CONSENT_VERSION)
    if raw is None or not str(raw).strip():
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


@dataclass(frozen=True)
class ConsentResult:
    """Tracking and workspace choices for one command invocation.

    ``tracking`` is anonymous analytics. ``workspace`` is the workspace-id
    disclosure: ``True`` accepted, ``False`` refused, ``None`` not answered.
    ``comfy tracking enable`` keeps a refusal already recorded this invocation.
    A later explicit disclosure answer still replaces it. ``init_tracking(True)``
    does not imply workspace acceptance; callers pass ``workspace`` themselves.
    """

    tracking: bool | None = None
    workspace: bool | None = None


# The root prompt, setup, and ``comfy tracking enable`` share this. A later
# handler must not treat "turn tracking on" as a yes to a disclosure this
# invocation already refused.
_invocation_consent: ConsentResult | None = None


def _persist_consent(result: ConsentResult, store: ConfigManager | None = None) -> bool:
    """Write only the choices in ``result``. An ``OSError`` leaves the file alone.

    The save reloads the current file under a lock and replaces it atomically,
    so a newer opt-out or another setting is not overwritten by this process's
    old snapshot, and a failed write does not empty ``config.ini``. An unsaved
    answer does not count as workspace consent. Returns False when the file
    could not be updated. The root callback ignores that and continues, so a
    config directory the process cannot write does not stop the command the
    person actually ran. ``comfy tracking enable`` and ``disable`` do not.
    """
    if result.tracking is None and result.workspace is None:
        return True
    cfg = config_manager if store is None else store
    fire_install = False

    def mutate(parser) -> None:
        nonlocal fire_install
        section = parser["DEFAULT"]
        if result.tracking is not None:
            section[constants.CONFIG_KEY_ENABLE_TRACKING] = str(result.tracking)
        if result.workspace is True:
            section[constants.CONFIG_KEY_TRACKING_CONSENT_VERSION] = str(WORKSPACE_TRACKING_CONSENT_VERSION)
        elif result.workspace is False:
            section[constants.CONFIG_KEY_TRACKING_CONSENT_VERSION] = "0"
        if not result.tracking:
            return
        if not section.get(constants.CONFIG_KEY_USER_ID):
            section[constants.CONFIG_KEY_USER_ID] = str(uuid.uuid4())
        install_flag = section.get(constants.CONFIG_KEY_INSTALL_EVENT_TRIGGERED)
        if install_flag is None or install_flag.strip().lower() not in {"1", "true", "yes", "on"}:
            section[constants.CONFIG_KEY_INSTALL_EVENT_TRIGGERED] = "True"
            fire_install = True

    try:
        cfg.rewrite(mutate)
    except OSError:
        return False

    if result.tracking:
        global user_id
        user_id = cfg.get(constants.CONFIG_KEY_USER_ID)
        if fire_install:
            logging.debug("Tracking install event.")
            track_event("install")
    return True


def apply_consent(result: ConsentResult, store: ConfigManager | None = None) -> bool:
    """Remember ``result`` for this invocation and persist the choices it sets.

    Only the fields ``result`` sets are written. A later explicit answer
    replaces an earlier one. ``comfy tracking enable`` reads the remembered
    refusal and passes ``workspace=False`` so it does not treat "tracking on"
    as acceptance. Returns False when those choices could not be saved. The
    remembered refusal still stands: a failed save is not a yes.
    """
    global _invocation_consent
    prior = _invocation_consent
    workspace = result.workspace if result.workspace is not None else (None if prior is None else prior.workspace)
    tracking_choice = result.tracking if result.tracking is not None else (None if prior is None else prior.tracking)
    _invocation_consent = ConsentResult(tracking=tracking_choice, workspace=workspace)
    return _persist_consent(result, store)


def _require_saved_consent(saved: bool, verb: str) -> None:
    """``enable`` and ``disable`` must not claim a choice the file does not hold."""
    if saved:
        return
    typer.echo(f"Could not {verb} tracking: config.ini was not updated.", err=True)
    raise typer.Exit(code=1)


def workspace_disclosure_pending(store: ConfigManager | None = None) -> bool:
    """True when anonymous tracking is on but the workspace disclosure is unanswered.

    Opted-out installs are not pending: they send nothing. A recorded ``0``
    (declined) or ``2`` (accepted) is an answer, so the prompt is not repeated.
    ``store`` is the config ``comfy setup`` already consulted; the tracking
    module's own manager is the default everywhere else.
    """
    cfg = config_manager if store is None else store
    if not cfg.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING):
        return False
    return _tracking_consent_version(cfg) is None


def record_workspace_disclosure(accepted: bool, store: ConfigManager | None = None) -> None:
    """Remember the workspace-id disclosure without changing the anonymous opt-in.

    Persistence is best-effort, like the non-interactive user-id write. If
    ``config.ini`` cannot be updated, the call returns and the unsaved answer
    does not cover ``workspace_id``. The anonymous opt-in flag is not rewritten.
    """
    apply_consent(ConsentResult(workspace=accepted), store)


def _workspace_tracking_consented() -> bool:
    """True only when persisted consent explicitly covers workspace-linked analytics.

    Session-only tracking and a pre-disclosure ``enable_tracking`` flag do not.
    An env opt-out blocks it even if the version was recorded.
    """
    if _telemetry_disabled_by_env():
        return False
    if not config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING):
        return False
    version = _tracking_consent_version()
    return version is not None and version >= WORKSPACE_TRACKING_CONSENT_VERSION


def _maybe_reprompt_workspace_disclosure(*, skip_prompt: bool) -> None:
    """Ask an already-opted-in install about workspace ids, once, on a TTY.

    Declining keeps anonymous tracking and records the answer so later commands
    do not ask again. Non-interactive runs leave the version unset.
    """
    if skip_prompt or not workspace_disclosure_pending():
        return
    if not stream_is_tty(getattr(sys, "stdin", None)) or not stream_is_tty(getattr(sys, "stdout", None)):
        return
    record_workspace_disclosure(ui.prompt_confirm_action(WORKSPACE_DISCLOSURE_PROMPT, False))


@app.command(help=TRACKING_OPT_IN_HELP)
def enable():
    """Opt in to usage analytics.

    Build and deploy events may include the workspace id of the credential
    the command uses. Other events stay anonymous. A workspace refusal already
    given to the root prompt in this invocation is kept.
    """
    refused = _invocation_consent is not None and _invocation_consent.workspace is False
    _require_saved_consent(
        apply_consent(ConsentResult(tracking=True, workspace=not refused)),
        "enable",
    )
    typer.echo("Tracking is now enabled.")


@app.command(help=TRACKING_OPT_OUT_HELP)
def disable():
    """Opt out of usage analytics."""
    _require_saved_consent(apply_consent(ConsentResult(tracking=False)), "disable")
    typer.echo("Tracking is now disabled.")


def _dispatch(
    event_name: str,
    properties: dict[str, Any],
    *,
    distinct_id: str | None,
    mixpanel_name: str | None = None,
    caller_kind: str | None = None,
    include_mcp_client: bool = False,
):
    """Fan an event out to every provider. Enriches with cli_version/tracing_id/caller_kind.

    This is the shared send path; callers above own the gating (consent for
    passive telemetry, env-only for feedback).

    ``caller_kind`` lands on EVERY event (execution_*, partner_nodes_detected,
    feedback, …) — that is the point: it makes agent-vs-human analytics possible
    across the whole stream. Purely additive, so no existing dashboard breaks.
    Defaults to the full label; a caller that ships on a weaker consent basis
    passes the narrowed one (see ``_intrinsic_caller_kind``).

    ``mcp_client`` is added only when an MCP server named its client, and only
    when the caller opts in with ``include_mcp_client``. Like a custom
    ``COMFY_USER_AGENT`` label it is free text from the environment, so it is
    off by default and only the consent-gated paths turn it on.
    """
    properties = {
        **properties,
        "cli_version": cli_version,
        "tracing_id": tracing_id,
        "caller_kind": caller_kind if caller_kind is not None else _caller_kind,
    }
    if include_mcp_client and _mcp_client:
        properties["mcp_client"] = _mcp_client
    for provider in _get_providers():
        provider_event_name = (
            mixpanel_name if (mixpanel_name is not None and isinstance(provider, MixpanelProvider)) else event_name
        )
        try:
            provider.track(provider_event_name, distinct_id=distinct_id, properties=dict(properties))
        except Exception as e:
            logging.warning(f"Failed to track event via {type(provider).__name__}: {e}")


def track_event(event_name: str, properties: Any = None, *, mixpanel_name: str | None = None):
    """Fire ``event_name`` to every enabled telemetry provider.

    ``mixpanel_name``, if supplied, overrides the event name on the Mixpanel pipe only — used to keep
    legacy Mixpanel event names while PostHog receives the canonical name.
    """
    if _telemetry_disabled_by_env():
        return
    if properties is None:
        properties = {}
    logging.debug(f"tracking event called with event_name: {event_name} and properties: {properties}")
    enable_tracking = config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING)
    if not enable_tracking and not _session_only_tracking:
        return

    _dispatch(event_name, properties, distinct_id=user_id, mixpanel_name=mixpanel_name, include_mcp_client=True)


def _ensure_user_id(*, persist: bool = True) -> str:
    """Return a distinct_id. Persists a generated anonymous id only when
    ``persist`` is True (consent on). For an opted-out, user-initiated action
    we still attach an ephemeral id but never write durable identity to disk.
    """
    global user_id
    if user_id:
        return user_id
    existing = config_manager.get(constants.CONFIG_KEY_USER_ID)
    if existing:
        user_id = existing
        return user_id
    new_id = str(uuid.uuid4())
    if persist:
        user_id = new_id
        try:
            config_manager.set(constants.CONFIG_KEY_USER_ID, new_id)
        except OSError:
            pass
    return new_id


def submit_feedback(message: str = "", *, scores: dict[str, str | None] | None = None) -> bool:
    """Send user feedback to telemetry (PostHog + Mixpanel) as ``feedback_submitted``.

    Unlike passive command telemetry, feedback is an explicit, user-initiated
    action — so it is NOT gated on the consent flag. Only the hard env opt-out
    (``DO_NOT_TRACK`` / ``COMFY_NO_TELEMETRY``) suppresses it. Returns False
    without sending when opted out or when there's nothing to send, so the
    caller can tell the user rather than silently drop their words. Fail-fast:
    no on-disk queue, no retry — best-effort delivery.
    """
    if _telemetry_disabled_by_env():
        return False
    properties: dict[str, Any] = {}
    if message:
        properties["message"] = message
    if scores:
        properties.update({k: v for k, v in scores.items() if v is not None})
    if not properties:
        return False
    consented = config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING)
    # Narrowed caller_kind: this is the one path that sends without passive
    # consent, so it carries the closed set of intrinsic kinds rather than a
    # free-text COMFY_USER_AGENT label, and no free-text MCP client name.
    _dispatch(
        "feedback_submitted",
        properties,
        distinct_id=_ensure_user_id(persist=bool(consented)),
        caller_kind=_intrinsic_caller_kind(),
    )
    return True


def submit_agent_review(summary: str = "", *, properties: dict[str, Any] | None = None) -> bool:
    """Send an agent-authored summary of how the session went as ``agent_review_submitted``.

    Distinct from :func:`submit_feedback`: this is the agent's assessment, not
    the user's words, so it is treated like passive telemetry — fully
    consent-gated. If the user opted out by ANY means (env opt-out, or no
    consent), nothing is sent and this returns False. No queue, no retry.
    """
    if not _consent_enabled():
        return False
    payload: dict[str, Any] = {}
    if summary:
        payload["summary"] = summary
    if properties:
        payload.update({k: v for k, v in properties.items() if v is not None})
    if not payload:
        return False
    _dispatch("agent_review_submitted", payload, distinct_id=user_id, include_mcp_client=True)
    return True


def filter_command_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop untrackable kwargs (see ``_is_trackable``), redact sensitive values
    (see ``_is_sensitive``), and strip credentials embedded in URL values
    (see ``_scrub_value``)."""
    return {
        k: ("<redacted>" if v is not None else None) if _is_sensitive(k) else _scrub_value(v)
        for k, v in kwargs.items()
        if _is_trackable(k, v)
    }


# Runs of a ``track_command`` command that have started and not yet sent
# ``command_finished``, innermost last. ``flush_for_hard_exit`` finishes them,
# because ``os._exit`` skips the wrapper's ``finally``.
_OpenCommand = tuple[dict[str, Any], float]
_open_commands: list[_OpenCommand] = []


def _exit_code_of(exit_: typer.Exit | SystemExit) -> int:
    if isinstance(exit_, typer.Exit):
        return exit_.exit_code
    # SystemExit(None) ends with 0 and SystemExit("message") with 1, as Python does.
    if exit_.code is None:
        return 0
    return exit_.code if isinstance(exit_.code, int) else 1


# What `cmdline.main` exits with once a KeyboardInterrupt reaches it.
_CTRL_C_EXIT_CODE = 130


def _record_exit(finished: dict[str, Any], code: int) -> None:
    # A zero exit is a normal end and carries no code; only a non-zero one names it.
    if code == 0:
        finished["outcome"] = "ok"
    else:
        finished.update(outcome="exit", exit_code=code)


def _finish(run: _OpenCommand) -> None:
    """Send ``command_finished`` for ``run`` once, whichever of the wrapper's
    ``finally`` and ``flush_for_hard_exit`` gets there first."""
    for index in range(len(_open_commands) - 1, -1, -1):
        if _open_commands[index] is run:
            del _open_commands[index]
            break
    else:
        return
    finished, started = run
    finished["seconds"] = round(time.monotonic() - started, 3)
    track_event("command_finished", properties=finished)


def note_finished(**props: Any) -> None:
    """Add ``props`` to the innermost open command's ``command_finished``.

    For results only known once the command has run (how many rows a search
    found). A no-op outside a ``track_command`` command. Callers pass counts and
    fixed labels, never a path, URL or message.
    """
    if _open_commands:
        _open_commands[-1][0].update(props)


def track_command(sub_command: str | None = None):
    """
    A decorator factory that records a command run as two events: the command's
    own event when it starts, as before, and ``command_finished`` when it ends.

    The start event is unchanged, so every count that reads it stays a count of
    commands, and a long-running command (``launch``, ``run``) is still counted the
    moment it starts rather than when, or whether, it exits. ``command_finished``
    carries ``command``, ``seconds`` and ``outcome``: ``ok`` for a normal return or
    a zero exit, ``exit`` for a non-zero ``typer.Exit`` or ``SystemExit`` (with
    ``exit_code``), and ``error`` for an exception (with ``error_type``, the class
    name only: a message can carry a path or a credential). Ctrl-C is an ``exit``
    with ``exit_code`` 130 whether the command catches it or lets
    ``KeyboardInterrupt`` through, since the entry point turns the latter into 130
    too. The exception or exit then propagates as before. A command that ends in
    ``os._exit`` finishes through ``flush_for_hard_exit``, which must be given the
    code; a negative code there is a child the command waited on being killed by
    that signal, recorded as ``killed`` with ``signal``. A command that never
    ends has a start row and no finish row, which is itself the answer.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            command_name = f"{sub_command}:{func.__name__}" if sub_command is not None else func.__name__
            filtered_kwargs = filter_command_kwargs(kwargs)
            finished = {"command": command_name}
            if sub_command in {"build", "deploy"} and _workspace_tracking_consented():
                from comfy_cli.credentials import command_workspace_id

                workspace_id = command_workspace_id(sub_command)
                # Only the credential's workspace bypasses kwarg redaction; a
                # user-typed workspace_id must never become a funnel identifier.
                filtered_kwargs.pop("workspace_id", None)
                if workspace_id is not None:
                    filtered_kwargs["workspace_id"] = finished["workspace_id"] = workspace_id
            logging.debug(f"Tracking command: {command_name} with arguments: {filtered_kwargs}")
            track_event(command_name, properties=filtered_kwargs)

            run: _OpenCommand = (finished, time.monotonic())
            _open_commands.append(run)
            try:
                result = func(*args, **kwargs)
            except (typer.Exit, SystemExit) as exit_:
                _record_exit(run[0], _exit_code_of(exit_))
                raise
            except KeyboardInterrupt:
                # The entry point (`cmdline.main`) turns it into exit 130, so the
                # run ends the way a command that caught Ctrl-C itself ends.
                _record_exit(run[0], _CTRL_C_EXIT_CODE)
                raise
            except BaseException as error:
                run[0].update(outcome="error", error_type=type(error).__name__)
                raise
            else:
                run[0]["outcome"] = "ok"
                return result
            finally:
                _finish(run)

        return wrapper

    return decorator


def prompt_tracking_consent(skip_prompt: bool = False, default_value: bool = False):
    global _session_only_tracking, user_id

    # Env-var opt-out short-circuits everything below: no prompt, no
    # auto-enable in non-TTY, no user_id persistence. Per-process only —
    # the on-disk consent flag is left untouched so a later run without
    # the env var still gets the normal prompt path.
    if _telemetry_disabled_by_env():
        return

    if _session_only_tracking:
        return

    tracking_enabled = config_manager.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING)
    if tracking_enabled is not None:
        if tracking_enabled:
            _maybe_reprompt_workspace_disclosure(skip_prompt=skip_prompt)
        return

    if skip_prompt:
        # ``--enable-telemetry`` is an explicit opt-in and its help discloses
        # the workspace id. ``--skip-prompt`` alone is not a workspace answer.
        apply_consent(ConsentResult(tracking=default_value, workspace=True if default_value else None))
        return

    # Non-interactive sessions (pipes, CI, agents) default to no tracking
    # until the user explicitly consents via an interactive terminal.
    # Persist a stable anonymous user_id so a later interactive consent
    # prompt can reuse it, but do NOT auto-enable telemetry — that would
    # violate the DO_NOT_TRACK convention spirit for OSS tooling.
    # Guarded probes: this runs from the main Typer callback, so a detached /
    # `pythonw` stdio pair must degrade to "non-interactive" rather than raise
    # and take the command down. See `caller.stream_is_tty`.
    if not stream_is_tty(getattr(sys, "stdin", None)) or not stream_is_tty(getattr(sys, "stdout", None)):
        if user_id is None:
            user_id = str(uuid.uuid4())
            try:
                config_manager.set(constants.CONFIG_KEY_USER_ID, user_id)
            except OSError:
                pass
        return

    # The prompt states the workspace clause, so the answer is both choices.
    answered = bool(ui.prompt_confirm_action(TRACKING_CONSENT_PROMPT, False))
    apply_consent(ConsentResult(tracking=answered, workspace=answered))


def init_tracking(enable_tracking: bool, *, workspace: bool | None = None):
    """
    Initialize the tracking system by setting the user identifier and tracking enabled status.

    ``workspace`` is a separate choice. ``True`` records the workspace
    disclosure, ``False`` records a refusal, and ``None`` leaves the recorded
    version unchanged. Enabling tracking does not accept the disclosure.
    """
    logging.debug(f"Initializing tracking with enable_tracking: {enable_tracking}")
    apply_consent(ConsentResult(tracking=enable_tracking, workspace=workspace))


def _flush_one(provider: TelemetryProvider) -> None:
    try:
        provider.flush()
    except Exception as e:  # noqa: BLE001
        logging.warning(f"Failed to flush telemetry provider {type(provider).__name__}: {e}")


_FLUSH_DEADLINE_SECONDS = 5.0


def _flush_all_providers() -> None:
    # Deliberately reads PROVIDERS rather than calling _get_providers(): a run that
    # never sent anything has nothing to drain, and constructing providers from an
    # atexit hook would import the SDKs we just went to the trouble of deferring.
    # Taking the lock (without building) makes an in-flight build resolve first —
    # otherwise we could read None mid-construction and exit without draining the
    # racing thread's PostHog queue. Released before flushing so a slow network
    # drain doesn't block a concurrent send.
    with _PROVIDERS_LOCK:
        providers = PROVIDERS
    if providers is None:
        return
    # Telemetry is best-effort by contract: a blackholed endpoint (accepts TCP,
    # never responds) must never let this atexit hook wedge every consumer of the
    # CLI's stdout after the terminal envelope is already emitted.
    # Start every provider's flush in a daemon thread, then join them all against
    # a SINGLE shared deadline so total exit delay stays ~5s regardless of how
    # many providers there are (a per-provider join would make it 5s × N).
    # Dropping in-flight events beats hanging the process. t.start()/t.join() are
    # wrapped defensively so nothing this hook does can raise and print a
    # traceback to stderr after the terminal envelope.
    deadline = time.monotonic() + _FLUSH_DEADLINE_SECONDS
    threads: list[tuple[threading.Thread, TelemetryProvider]] = []
    for provider in providers:
        t = threading.Thread(target=_flush_one, args=(provider,), daemon=True)
        try:
            t.start()
        except RuntimeError as e:  # e.g. a thread-creation race during shutdown
            logging.warning(f"could not start telemetry flush for {type(provider).__name__}: {e}")
            continue
        threads.append((t, provider))
    for t, provider in threads:
        try:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        except RuntimeError as e:  # pragma: no cover - defensive
            logging.warning(f"telemetry flush join failed for {type(provider).__name__}: {e}")
            continue
        if t.is_alive():
            # debug, not warning: this fires purely because a telemetry endpoint
            # is slow or blackholed, and it fires at exit — i.e. it would print
            # to the user's stderr *after* the terminal envelope. That is the one
            # thing this module refuses to do for a telemetry failure. It was
            # unreachable for Mixpanel while flush() was a no-op; it isn't now
            # that flush() actually drains a queue.
            logging.debug(f"telemetry flush timed out for {type(provider).__name__}; dropping in-flight events")


def flush_for_hard_exit(exit_code: int | None = None) -> None:
    """Drain telemetry before an `os._exit`, which skips atexit handlers.

    ``os._exit`` also skips ``track_command``'s ``finally``, so given the code
    the process is about to exit with, every command still running is finished
    with it first; without it, a background ``comfy launch`` that started fine
    would have a start row and no finish, the same as one that was killed.

    `comfy launch` terminates through `os._exit` on both its background-success
    and failure paths, so `_flush_all_providers` never runs there. That was
    harmless while MixpanelProvider sent inline from `track()` — the `launch`
    event was already delivered before the command body ran. Now that dispatch is
    queue-and-drain the event is still sitting in the queue at that
    point, so those paths have to drain explicitly or drop it every time.

    Bounded by the same `_FLUSH_DEADLINE_SECONDS` budget as the atexit hook, and
    best-effort: nothing it does may keep the caller from exiting.
    """
    try:
        if exit_code is not None:
            for run in reversed(list(_open_commands)):
                if exit_code < 0:
                    # A subprocess return code: the child `comfy launch` waited on
                    # was killed by signal -code (`comfy stop` sends SIGKILL), which
                    # is how the server ended, not a failure of the launcher.
                    run[0].update(outcome="killed", signal=-exit_code)
                else:
                    _record_exit(run[0], exit_code)
                _finish(run)
        _flush_all_providers()
    except BaseException:  # noqa: BLE001  # pragma: no cover - defensive
        pass


atexit.register(_flush_all_providers)
