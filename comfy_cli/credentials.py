"""The ONE credential resolver for Comfy Cloud / partner-API auth.

Historically four call sites each hand-rolled an OAuth-first credential
chain (cloud target resolution, local partner-node injection, the generate
partner-API proxy, and ``cloud whoami``) and they drifted. They all share a
single precedence order — only small per-site knobs differ — so the chain
lives here exactly once:

    explicit flag → credential handed in by env → live OAuth session → stored key

A credential in the environment is one the caller handed in for this run, so it
outranks a ``comfy cloud login`` left on the machine (possibly for another
account or workspace), and that sign-in is then neither refreshed nor
rewritten. Empty or whitespace-only env values count as unset, so with nothing
in the environment the stored sign-in is used exactly as before.
:func:`env_credential` is the one reader of those env vars.

``comfy build`` and ``comfy deploy`` are the one exception, key-first, because
comfy-builder and comfy-deploy swap a key at ingest on every request: see
:func:`platform_api_key`.

Two *purposes* exist and their credentials are NOT interchangeable:

- ``"cloud"``   — the Comfy Cloud platform API (Bearer / ``X-API-Key`` on
  cloud.comfy.org). Env var: ``COMFY_CLOUD_API_KEY``. Env values are
  stripped; a stored key is passed verbatim, as it always was.
- ``"partner"`` — partner-API nodes / the partner proxy
  (``api_key_comfy_org``). Env var: ``COMFY_API_KEY``. Ambient values are
  whitespace-stripped and whitespace-only values are treated as absent,
  matching the historical ``comfy generate`` chain.

Both purposes fall back to the same stored key (provider
``comfy-cloud-api-key``, persisted via ``comfy cloud set-key``).

This module is also the only sanctioned *read* gateway to the OAuth session
(:func:`get_session`) and the ambient API key (:func:`find_api_key`) — a
ratchet test (``tests/comfy_cli/test_credentials.py``) rejects any new
direct ``os.environ``/``get_cloud_session``/``ensure_fresh_session`` reads
elsewhere in the package.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

    from comfy_cli.auth.store import CloudSession

# Provider name under which a Comfy Cloud API key is persisted in the auth
# store. Testing-only path; the canonical sign-in is OAuth.
# (Re-exported by ``comfy_cli.target`` for back-compat.)
CLOUD_API_KEY_PROVIDER = "comfy-cloud-api-key"

_log = logging.getLogger(__name__)

# Env var carrying a pre-obtained Comfy Cloud Bearer token (a Firebase/Cloud
# JWT). Unlike ``COMFY_CLOUD_API_KEY`` (sent as ``X-API-Key``), this is sent as
# ``Authorization: Bearer``. It exists so a trusted caller that already holds
# the user's validated token — e.g. the cloud agent forwarding the request's
# ``X-Comfy-Token`` — can authenticate as that user without an interactive
# ``comfy cloud login`` session. It is NOT refreshed client-side; the server
# validates it at request time (and a 401 surfaces normally).
CLOUD_BEARER_ENV_VAR = "COMFY_CLOUD_AUTH_TOKEN"

# Env var carrying a renewable partner-node token the caller already holds (a
# local agent passes the one Comfy Desktop mints for its own queue). Sent only
# for runs on a loopback ComfyUI, ahead of every other credential, while it has
# more than a minute left. comfy-cli never renews, caches or revokes it.
PARTNER_NODE_TOKEN_ENV_VAR = "COMFY_PARTNER_NODE_TOKEN"

Purpose = Literal["cloud", "partner"]

_PARTNER_NODE_LOCK_TIMEOUT_S = 90.0
_FULL_SIGN_IN_LEEWAY_S = 14 * 60

# purpose → (env var, stored-key provider, strip the stored key?)
_PURPOSES: dict[str, tuple[str, str, bool]] = {
    "cloud": ("COMFY_CLOUD_API_KEY", CLOUD_API_KEY_PROVIDER, False),
    "partner": ("COMFY_API_KEY", CLOUD_API_KEY_PROVIDER, True),
}


@dataclass(frozen=True)
class Credential:
    kind: Literal["oauth", "api_key"]
    value: str
    source: str  # "flag" | "session" | "env:<VAR>" | "stored:<provider>"

    # Never leak the secret into logs / pytest failure dumps.
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Credential(kind={self.kind!r}, value=***, source={self.source!r})"


def get_session(
    *,
    refresh: bool = True,
    force: bool = False,
    allow_clear: bool = True,
    expect: Callable[[CloudSession], bool] | None = None,
    rejected_access_token: str | None = None,
    leeway_s: int | None = None,
) -> CloudSession | None:
    """Read the stored Comfy Cloud OAuth session.

    ``refresh=True`` goes through ``ensure_fresh_session`` (spends the
    refresh token when the access token is expired / near expiry);
    ``refresh=False`` reads the store as-is, possibly returning an expired
    session — callers that only display state, or that must never touch the
    network, want this.

    ``force=True`` (implies the refresh path) refreshes unconditionally,
    ignoring the local expiry check. Reserved for the *reactive* path: after a
    server 401, the token is known-rejected even if our clock disagrees.
    ``rejected_access_token`` lets that path adopt a peer's newer access token
    instead of rotating it again; the comparison happens under the refresh lock.

    ``allow_clear=False`` forwards to ``ensure_fresh_session`` so a fatal
    refresh failure does NOT clear the stored session. Background watchers pass
    this — they are read-mostly and must never log the user off the shared
    session; only foreground, user-driven commands own that lifecycle.

    ``expect`` (refresh path only) forwards to ``ensure_fresh_session``: the
    stored session is checked with it under the refresh lock, and
    ``oauth.SessionReplaced`` is raised, with the store untouched, when it fails.

    ``leeway_s`` (refresh path only) refreshes a token with less than that left,
    in place of ``ensure_fresh_session``'s default minute.
    """
    if refresh or force:
        from comfy_cli.cloud import oauth

        options = {}
        if expect is not None:
            options["expect"] = expect
        if rejected_access_token is not None:
            options["rejected_access_token"] = rejected_access_token
        if leeway_s is not None:
            options["leeway_s"] = leeway_s
        return oauth.ensure_fresh_session(force=force, allow_clear=allow_clear, **options)
    from comfy_cli.auth import store as auth_store

    return auth_store.get_cloud_session()


# Hosts whose stored sign-in may be attributed. An env credential has no base
# URL of its own; the command sends it to the builder or deploy host.
_CLOUD_TELEMETRY_BASE_URLS = frozenset(
    {
        "https://cloud.comfy.org",
        "https://stagingcloud.comfy.org",
        "https://testcloud.comfy.org",
    }
)


def _jwt_workspace(token: str | None) -> str | None:
    """Workspace claim of a locally decoded JWT, or ``None`` when it cannot be read.

    Does not verify the signature and does not refresh. A present ``exp`` must
    be a finite instant still in the future; a token that omits ``exp`` is
    accepted because a handed-in credential is sent as-is.
    """
    import time

    claims = _token_claims(token)
    if not claims:
        return None
    if "exp" in claims:
        exp = claims.get("exp")
        if not (isinstance(exp, (int, float)) and not isinstance(exp, bool) and time.time() < exp < float("inf")):
            return None
    workspace = claims.get("workspace_id")
    if isinstance(workspace, str) and workspace.strip():
        return workspace
    return None


def _stored_sign_in_workspace() -> str | None:
    """Workspace of the stored credential build/deploy use when no env credential is set.

    The sign-in wins over the saved API key, matching :func:`platform_api_key`.
    An unreadable sign-in is omitted rather than replaced by that key. The
    lock is non-blocking: contention skips attribution instead of delaying the
    command. Never refreshes.
    """
    from comfy_cli import locking
    from comfy_cli.auth import store as auth_store

    with locking.file_lock(auth_store.lock_path(), timeout=0):
        session = get_session(refresh=False)
        stored_key = None
        if session is None:
            record = auth_store.get(CLOUD_API_KEY_PROVIDER)
            stored = getattr(record, "key", None) if record is not None else None
            if isinstance(stored, str) and stored.strip():
                stored_key = stored.strip()
    if session is not None:
        if session.base_url not in _CLOUD_TELEMETRY_BASE_URLS or session.is_expired(leeway_s=0):
            return None
        return _jwt_workspace(session.access_token)
    return _jwt_workspace(stored_key)


def command_workspace_id(group: str) -> str | None:
    """Workspace of the credential a ``build`` or ``deploy`` command will send.

    Precedence matches that command's client and stops at the first credential
    it would use. ``build`` checks ``COMFY_BUILDER_TOKEN`` first
    (:func:`comfy_cli.command.build._builder_client`); ``deploy`` does not.
    Both then use ``COMFY_CLOUD_AUTH_TOKEN``, then ``COMFY_CLOUD_API_KEY``, then
    the stored sign-in (and the saved key only when no sign-in is stored).
    When that credential's workspace cannot be read locally, the result is
    ``None`` — no later credential is consulted. Any error is swallowed.
    """
    try:
        if group == "build":
            builder_token = _env_value("COMFY_BUILDER_TOKEN")
            if builder_token is not None:
                return _jwt_workspace(builder_token)
        auth_token = _env_value(CLOUD_BEARER_ENV_VAR)
        if auth_token is not None:
            return _jwt_workspace(auth_token)
        api_key = _env_value(_PURPOSES["cloud"][0])
        if api_key is not None:
            return _jwt_workspace(api_key)
        return _stored_sign_in_workspace()
    except Exception:  # noqa: BLE001 — telemetry must never interfere with a command
        return None


def refreshed_access_token(
    rejected: str | None,
    *,
    allow_clear: bool = True,
    expect: Callable[[CloudSession], bool] | None = None,
) -> str | None:
    """Force the shared refresh after a server 401, and return the new access token.

    Returns ``None`` when the refresh produced no token or the same one the
    server just refused, so the caller surfaces the 401 rather than retrying a
    token already known to fail. A fatal refresh clears the stored session, and
    the 401 then carries the usual sign-in guidance. ``expect`` is passed to
    :func:`get_session`.
    """
    if expect is not None:
        session = get_session(
            refresh=True, force=True, allow_clear=allow_clear, expect=expect, rejected_access_token=rejected
        )
    else:
        session = get_session(refresh=True, force=True, allow_clear=allow_clear, rejected_access_token=rejected)
    if session is None or not session.access_token or session.access_token == rejected:
        return None
    return session.access_token


def sign_in_still_stored(base_url: str | None) -> bool:
    """Whether a refreshable sign-in for the refused client's environment remains.

    A 401 that outlives :func:`refreshed_access_token` and one retry does not show
    that nobody is signed in: a peer process can hold the refresh lock past this
    one's timeout, a refresh that fails on the network keeps the old token, and
    the server can refuse a token it minted a moment ago. A sign-in without a
    refresh token cannot recover this way and retains the sign-in guidance.
    ``base_url`` is the environment the client's sign-in came from; ``None``,
    for a key or a handed token, never matches.
    """
    if base_url is None:
        return False
    from comfy_cli import locking
    from comfy_cli.auth import store as auth_store

    try:
        # Do not spend another lock budget after session recovery timed out.
        # The store's nested read reuses this thread's lock reentrantly.
        with locking.file_lock(auth_store.lock_path(), timeout=0):
            session = get_session(refresh=False)
    except TimeoutError:
        # Contention cannot prove the held sign-in disappeared. End only the
        # watch, rather than hanging or prescribing another login.
        return True
    except OSError as error:
        _log.warning("could not re-read the stored sign-in after a 401: %s", error)
        return False
    return (
        session is not None
        and bool(session.access_token)
        and bool(session.refresh_token)
        and session.base_url == base_url
    )


class DataPlaneToken:
    """The bearer one long command sends to a deployment endpoint, kept fresh.

    The sign-in's access token lasts fifteen minutes. A command that read it once
    and sent it for a whole job (`comfy deploy run --wait`) was refused by the
    deployment as soon as the token it started with expired, though the job
    itself ran on: whichever run was in flight at each expiry lost its result.

    ``current`` re-reads the stored sign-in before each request, refreshing it
    when it is within a minute of expiring; ``after_rejection`` forces the shared
    refresh after a 401. A workspace API key, or a token handed to the client
    directly, does not expire here and is sent unchanged (``refreshes=False``).

    ``same_account=True`` is for a command whose work the server ties to one
    user and workspace (an upload completed and read back as its uploader): a
    token is taken from the store only while the store holds that same sign-in,
    and the refresh checks that under its lock, so a sign-in another shell
    stores meanwhile is never refreshed or cleared on this command's behalf.
    """

    def __init__(
        self,
        value: str,
        *,
        refreshes: bool,
        base_url: str | None = None,
        allow_clear: bool = True,
        same_account: bool = False,
    ) -> None:
        self._value = value
        self._refreshes = refreshes
        # A sign-in to another environment, made while this command runs, is
        # never picked up in its place.
        self._base_url = base_url
        self._allow_clear = allow_clear
        # With ``same_account``, a sign-in to another account (or workspace) on
        # the same environment, made while this command runs, is not picked up
        # either: the token already held is kept, and ``account_replaced``
        # records why a 401 could not be retried.
        self._same_account = same_account
        self._account = _token_account(value) if same_account else None
        self.account_replaced = False

    @classmethod
    def for_target_token(
        cls, value: str, *, base_url: str, allow_clear: bool, same_account: bool = False
    ) -> DataPlaneToken:
        """Refresh ``value`` only if it is the stored sign-in's token.

        A Target does not say where its token came from, and a token injected
        through :data:`CLOUD_BEARER_ENV_VAR` must be sent unchanged even with a
        sign-in stored beside it.
        """
        if env_credential("cloud") is not None:
            # The target was built from the handed-in credential, even if its
            # value happens to equal the stored sign-in's token.
            return cls(value, refreshes=False, base_url=base_url, allow_clear=allow_clear)
        stored = get_session(refresh=False)
        is_sign_in = stored is not None and stored.access_token == value and stored.base_url == base_url
        return cls(value, refreshes=is_sign_in, base_url=base_url, allow_clear=allow_clear, same_account=same_account)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"DataPlaneToken(value=***, refreshes={self._refreshes!r})"

    def _same_environment(self, session: CloudSession | None) -> bool:
        return session is not None and (self._base_url is None or session.base_url == self._base_url)

    def _same_login(self, session: CloudSession | None) -> bool:
        """``session`` is one this command may take its token from."""
        if not self._same_environment(session):
            return False
        return not self._same_account or _token_account(session.access_token) == self._account

    def _refresh_guard(self) -> dict:
        """The ``expect`` an account-bound holder hands the refresh; nothing for any other holder.

        The check before refreshing reads the store once and the refresh reads it
        again, so a login stored between the two would otherwise be refreshed (or,
        on a fatal answer, cleared) by this command. ``expect`` repeats the check
        on the refresh's own reads, the last one under its lock.
        """
        return {"expect": self._same_login} if self._same_account else {}

    @property
    def held(self) -> str:
        """The token last sent, from memory: never reads the store, waits on its lock or refreshes."""
        return self._value

    def current(self) -> str:
        """The token to send now; the one already held when the store cannot be read or written."""
        if not self._refreshes:
            return self._value
        from comfy_cli.cloud.oauth import SessionReplaced

        try:
            # The environment is checked before refreshing, so a sign-in another
            # shell stored elsewhere is never spent (or cleared) on this command's behalf.
            if self._same_login(get_session(refresh=False)):
                session = get_session(refresh=True, allow_clear=self._allow_clear, **self._refresh_guard())
                if session is not None and session.access_token and self._same_login(session):
                    self._value = session.access_token
        except SessionReplaced:
            # Another sign-in landed before the refresh took the lock: keep the token held.
            pass
        except OSError as error:
            # A job already running must not be abandoned over the sign-in store:
            # the token held may still be accepted, and a 401 reports itself.
            _log.warning("could not re-read the stored sign-in; keeping the current token: %s", error)
        return self._value

    def after_rejection(self) -> bool:
        """Swap in a refreshed token after a 401; ``False`` when there is none to retry with."""
        if not self._refreshes:
            return False
        from comfy_cli.cloud.oauth import SessionReplaced

        try:
            stored = get_session(refresh=False)
            if not self._same_environment(stored):
                return False
            if not self._same_login(stored):
                # Another account signed in here meanwhile: its refresh token is
                # not this command's to spend, and its token would act as it.
                self.account_replaced = True
                return False
            token = refreshed_access_token(self._value, allow_clear=self._allow_clear, **self._refresh_guard())
        except SessionReplaced as replaced:
            # Another sign-in landed before the refresh took the lock; it was left as stored.
            self.account_replaced = self._same_environment(replaced.session)
            return False
        except OSError as error:
            _log.warning("could not refresh the stored sign-in after a 401: %s", error)
            return False
        if token is None:
            return False
        if self._same_account and _token_account(token) != self._account:
            # The refresh checked the account under its lock, so only a token
            # endpoint answering for another account reaches here.
            self.account_replaced = True
            return False
        self._value = token
        return True


def _token_claims(token: str | None) -> dict | None:
    """Decode local JWT metadata without verifying the signature (not for authorization)."""
    import base64
    import json

    parts = token.split(".") if isinstance(token, str) else []
    if len(parts) != 3:
        return None
    try:
        claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
    except (ValueError, RecursionError):  # binascii.Error and UnicodeDecodeError are ValueErrors
        return None
    return claims if isinstance(claims, dict) else None


def _token_account(token: str | None) -> tuple[str | None, str | None] | None:
    """The user and workspace a Comfy Cloud access token acts as, or ``None`` when it does not say.

    Read from the JWT's ``sub`` and ``workspace_id`` claims WITHOUT verifying the
    signature: it only tells two locally stored tokens apart, and the server
    still decides what either may do. A refresh keeps both claims, so two tokens
    of one sign-in compare equal; a sign-in to another account or workspace does not.
    """
    claims = _token_claims(token) or {}
    user, workspace = claims.get("sub"), claims.get("workspace_id")
    account = (user if isinstance(user, str) else None, workspace if isinstance(workspace, str) else None)
    return account if any(account) else None


def _env_value(env_var: str) -> str | None:
    """``env_var``'s value, or ``None`` when it is unset, empty or whitespace-only."""
    import os

    value = os.environ.get(env_var)
    if value is None or not value.strip():
        return None
    return value.strip()


def env_credential(purpose: Purpose) -> Credential | None:
    """The credential handed in through the environment for ``purpose``, or ``None``.

    - ``"cloud"``: ``COMFY_CLOUD_AUTH_TOKEN`` (a Cloud JWT, sent as Bearer), then
      ``COMFY_CLOUD_API_KEY`` (a workspace key, sent as ``X-API-Key``). A caller
      sets one or the other; if both are set the token wins.
    - ``"partner"``: ``COMFY_API_KEY``.

    Whatever this returns outranks a stored sign-in in every resolver here, and
    while it is set the stored sign-in is never refreshed. Empty or
    whitespace-only values count as unset.
    """
    if purpose == "cloud":
        token = cloud_bearer_env_token()
        if token:
            return Credential(kind="oauth", value=token, source=f"env:{CLOUD_BEARER_ENV_VAR}")
    # Stripped for both purposes: the value goes into a header, where padding
    # or a trailing newline would be refused or change the key sent.
    env_var = _PURPOSES[purpose][0]
    value = _env_value(env_var)
    if value:
        return Credential(kind="api_key", value=value, source=f"env:{env_var}")
    return None


def find_api_key(*, purpose: Purpose) -> Credential | None:
    """Locate an ambient API key for ``purpose``: env var → stored key.

    Ignores any OAuth session — use this for presence checks (e.g. whoami's
    "API key present but unused" note).
    """
    env_var, provider, strip = _PURPOSES[purpose]

    env_value = _env_value(env_var)
    if env_value:
        return Credential(kind="api_key", value=env_value, source=f"env:{env_var}")

    return _stored_api_key(provider, strip=strip)


def _stored_api_key(provider: str, *, strip: bool) -> Credential | None:
    """The key ``comfy cloud set-key`` saved, or ``None``."""
    from comfy_cli.auth import store as auth_store

    record = auth_store.get(provider)
    stored = getattr(record, "key", None) if record is not None else None
    if stored:
        candidate = stored.strip() if strip else stored
        if candidate:
            return Credential(kind="api_key", value=candidate, source=f"stored:{provider}")

    return None


def platform_api_key() -> Credential | None:
    """The workspace API key ``comfy build`` and ``comfy deploy`` send in place of a sign-in, or ``None``.

    comfy-builder and comfy-deploy take the key in ``X-API-Key`` and swap it at
    ingest, so a CI job holding only a key needs no sign-in. In precedence order:

    1. ``COMFY_CLOUD_API_KEY``, whatever sign-in is stored, since a caller sets it
       for the run in hand;
    2. the stored ``comfy cloud set-key`` key, only when no sign-in is stored,
       because set-key saved it as a fallback and it must not move a signed-in
       person into the key's workspace.

    ``COMFY_CLOUD_AUTH_TOKEN`` is not a key; :func:`platform_env_token` covers it
    and the clients check it first. Values are stripped, since they go into a
    header. Never refreshes the sign-in.
    """
    env_var = _PURPOSES["cloud"][0]
    env_value = _env_value(env_var)
    if env_value:
        return Credential(kind="api_key", value=env_value, source=f"env:{env_var}")
    if get_session(refresh=False) is not None:
        return None

    return _stored_api_key(CLOUD_API_KEY_PROVIDER, strip=True)


def platform_env_token() -> str | None:
    """The Cloud JWT handed in through ``COMFY_CLOUD_AUTH_TOKEN`` for ``comfy build`` / ``comfy deploy``.

    Checked before :func:`platform_api_key` and the stored sign-in, the same
    order :func:`env_credential` gives every other cloud call. Sent unchanged:
    it is never refreshed here, and a 401 surfaces to the caller.
    """
    return cloud_bearer_env_token()


def refused_key_hint(key: Credential) -> str:
    """What to do once a server refuses a :func:`platform_api_key`, naming where the key came from."""
    if key.source.startswith("env:"):
        where = f"the workspace API key in {key.source.removeprefix('env:')}"
    else:
        where = "the workspace API key saved by `comfy cloud set-key`"
    return f"{where} was refused; replace it with a valid key"


def cloud_bearer_env_token() -> str | None:
    """Return a forwarded Comfy Cloud Bearer token from the environment, or None.

    Reads ``COMFY_CLOUD_AUTH_TOKEN`` (see :data:`CLOUD_BEARER_ENV_VAR`). Cloud-only
    — it authenticates as the token's user via ``Authorization: Bearer``.
    """
    return _env_value(CLOUD_BEARER_ENV_VAR)


def resolve_cloud_credential(
    *,
    purpose: Purpose,
    explicit: str | None = None,
    base_url: str | None = None,
    refresh: bool = True,
    allow_clear: bool = True,
) -> Credential | None:
    """Resolve the active credential for ``purpose``, or ``None``.

    Precedence:

    1. ``explicit`` flag value (whitespace-stripped; blank → ignored).
    2. The credential handed in through the environment (:func:`env_credential`):
       for ``"cloud"`` a Bearer token in ``COMFY_CLOUD_AUTH_TOKEN``, then
       ``COMFY_CLOUD_API_KEY``; for ``"partner"`` ``COMFY_API_KEY``. When one is
       set the stored session is not read, so it is never refreshed or rewritten.
    3. Live (non-expired) OAuth session. Refreshed first when
       ``refresh=True``; read as-is when ``refresh=False``. When
       ``base_url`` is given, a session minted for a *different* base URL is
       skipped (replay-guard: never send a token to a host the user didn't
       authenticate against).
    4. The stored ``comfy-cloud-api-key`` key (``comfy cloud set-key``).

    Empty or whitespace-only env values count as unset, so without one the
    order is the flag, the session, then the stored key, as it always was.

    ``allow_clear=False`` is forwarded into :func:`get_session` (and on to
    ``ensure_fresh_session``) so a fatal refresh error on THIS call does not
    wipe the shared stored session. Best-effort, read-mostly callers that must
    never log the user off the shared session (e.g. the local partner-node
    injector) pass this; a failed refresh then just falls through to the
    env/stored-key tail instead of destroying the login.
    """
    explicit_key = explicit.strip() if isinstance(explicit, str) else ""
    if explicit_key:
        return Credential(kind="api_key", value=explicit_key, source="flag")

    handed_in = env_credential(purpose)
    if handed_in is not None:
        return handed_in

    session = get_session(refresh=refresh, allow_clear=allow_clear)
    if (
        session is not None
        and not session.is_expired()
        and session.access_token
        and (base_url is None or session.base_url == base_url)
    ):
        return Credential(kind="oauth", value=session.access_token, source="session")

    _env_var, provider, strip = _PURPOSES[purpose]
    return _stored_api_key(provider, strip=strip)


def resolve_partner_credential(*, partner_node_token: bool = False) -> tuple[str, str] | None:
    """The ``extra_data`` credential partner-API nodes authenticate with.

    Returns ``(field, value)`` — ``auth_token_comfy_org`` for a session,
    ``api_key_comfy_org`` for a key — or ``None`` when nothing is configured.
    Shared by the local exec and ``deploy run`` submit paths, so it consults
    every source either one already read. In precedence order:

    0. ``COMFY_PARTNER_NODE_TOKEN`` (:data:`PARTNER_NODE_TOKEN_ENV_VAR`), only with
       ``partner_node_token=True``: see :func:`_handed_in_partner_node_token`;
    1. ``COMFY_CLOUD_AUTH_TOKEN`` (:data:`CLOUD_BEARER_ENV_VAR`), handed in by the
       caller for this run;
    2. ``COMFY_API_KEY``, then ``COMFY_CLOUD_API_KEY``;
    3. a live OAuth session;
    4. the stored ``comfy cloud set-key`` key.

    When 1 or 2 is set the session is not read, refreshed or rewritten, except
    the same-account case of 1 with ``partner_node_token=True`` described below.
    Empty or whitespace-only env values count as unset.

    ``partner_node_token=True`` (a run on a loopback ComfyUI) sends the session's
    renewable partner-node token in place of its access token at 3
    (:mod:`comfy_cli.cloud.partner_token`). When there is none to send, the
    access token is refreshed unless it is under a minute old, so the run starts
    with its full fifteen minutes.

    With ``partner_node_token=True`` that token also outranks 1 when the handed-in
    token names the same user and workspace as the stored sign-in. A local agent
    hands in a fifteen minute token that a long run outlives, while the
    partner-node token lasts about ninety minutes and ComfyUI renews it. The
    handed-in token is still sent when it names another account, when its
    account cannot be read, or when no partner-node token can be had; the
    sign-in's own access token never replaces it.

    Best-effort: the session is refreshed when possible, but ``allow_clear=False``
    keeps a fatal refresh error from logging the user out from under a foreground
    command, and any unexpected error falls through to a network-free read of the
    env and stored keys rather than aborting the run.
    """
    if partner_node_token:
        partner = _handed_in_partner_node_token()
        if partner is not None:
            return ("auth_token_comfy_org", partner)
    handed_in = _partner_env_credential()
    handed_in_account = None
    if handed_in is not None and handed_in.kind == "oauth" and partner_node_token:
        handed_in_account = _token_account(handed_in.value)
    if handed_in is not None and handed_in_account is None:
        field = "auth_token_comfy_org" if handed_in.kind == "oauth" else "api_key_comfy_org"
        return (field, handed_in.value)
    sign_in = _SignIn()
    if partner_node_token:
        from comfy_cli.cloud.oauth import SessionNotSaved

        try:
            token = _partner_node_token(sign_in, account=handed_in_account)
            if token is None and handed_in is None:
                token = _fresh_sign_in_token(sign_in)
        except SessionNotSaved:
            token = None
        if token is not None:
            return ("auth_token_comfy_org", token)
    if handed_in is not None:
        return ("auth_token_comfy_org", handed_in.value)
    try:
        cloud = resolve_cloud_credential(purpose="cloud", refresh=not sign_in.refreshed, allow_clear=False)
    except Exception:  # noqa: BLE001 — best-effort: never abort a run on a refresh hiccup
        cloud = resolve_cloud_credential(purpose="cloud", refresh=False, allow_clear=False)
    if cloud is not None and cloud.kind == "oauth":
        return ("auth_token_comfy_org", cloud.value)
    key_credential = find_api_key(purpose="partner")
    if key_credential is None:
        return None
    return ("api_key_comfy_org", key_credential.value)


def _handed_in_partner_node_token() -> str | None:
    """A partner-node token handed in for this loopback run, or ``None``.

    The caller's own renewable token outranks the fifteen minute token it hands
    in through ``COMFY_CLOUD_AUTH_TOKEN`` and any stored sign-in. It is skipped
    when it is not a partner-node token, has a minute or less left, or names
    another user than a handed-in ``COMFY_CLOUD_AUTH_TOKEN``: two tokens for two
    accounts mean a confused caller, and the request-scoped token decides.
    """
    from comfy_cli.cloud import partner_token

    token = partner_token.handed_in(_env_value(PARTNER_NODE_TOKEN_ENV_VAR))
    if token is None:
        return None
    bearer_account = _token_account(cloud_bearer_env_token())
    partner_user = (_token_claims(token) or {}).get("sub")
    if bearer_account is not None and bearer_account[0] is not None and partner_user != bearer_account[0]:
        _log.info("ignoring %s: it names another user than %s", PARTNER_NODE_TOKEN_ENV_VAR, CLOUD_BEARER_ENV_VAR)
        return None
    return token


class _SignIn:
    """The stored sign-in for one credential resolution, which starts at most one refresh sequence.

    After the first refresh, whatever its outcome, later reads take the store as
    it is, so a resolution never repeats a refresh and its retries.
    """

    def __init__(self) -> None:
        self.refreshed = False

    def session(self, *, leeway_s: int = 60) -> CloudSession | None:
        stored = get_session(refresh=False)
        if self.refreshed or stored is None or not stored.refresh_token or not stored.is_expired(leeway_s=leeway_s):
            return stored
        self.refreshed = True
        return get_session(refresh=True, allow_clear=False, leeway_s=leeway_s)


def _partner_node_token(sign_in: _SignIn, *, account: tuple[str | None, str | None] | None = None) -> str | None:
    """The stored sign-in's partner-node token, or ``None``.

    ``account`` (a handed-in token's user and workspace) limits it to a sign-in
    for that same account: another account's token would spend its credits, and
    its refresh token is not this run's to use.
    """
    from comfy_cli import locking
    from comfy_cli.auth import store as auth_store
    from comfy_cli.cloud import partner_token
    from comfy_cli.cloud.oauth import SessionNotSaved

    try:
        with locking.file_lock(auth_store.lock_path(), timeout=_PARTNER_NODE_LOCK_TIMEOUT_S):
            session = get_session(refresh=False)
            key = partner_token.login_key(session)
            if key is None or (account is not None and (key["user"], key["workspace"]) != account):
                return None
            return partner_token.current(session, sign_in.session)
    except SessionNotSaved:
        raise
    except Exception as error:  # noqa: BLE001 — best-effort: the sign-in token is sent instead
        _log.info("no partner-node token for this run: %s", type(error).__name__)
        return None


def _fresh_sign_in_token(sign_in: _SignIn) -> str | None:
    from comfy_cli.cloud.oauth import SessionNotSaved

    try:
        session = sign_in.session(leeway_s=_FULL_SIGN_IN_LEEWAY_S)
    except SessionNotSaved:
        raise
    except Exception:  # noqa: BLE001 — best-effort, as below
        return None
    if session is None or session.is_expired() or not session.access_token:
        return None
    return session.access_token


def keyed_partner_credential(workspace_key: str) -> tuple[str, str]:
    """The partner-node credential for a job running on ``workspace_key``.

    The job runs in the key's workspace, so its partner nodes take that key
    rather than a sign-in's token, unless ``COMFY_API_KEY`` names a partner key
    on purpose. Network-free, unlike :func:`resolve_partner_credential`.
    """
    import os

    partner = (os.environ.get(_PURPOSES["partner"][0]) or "").strip()
    return ("api_key_comfy_org", partner or workspace_key)


def _partner_env_credential() -> Credential | None:
    """The env half of :func:`resolve_partner_credential`, in its order.

    The token comes first: it is request-scoped, and an ambient key ahead of it
    would authenticate the run as the wrong account and spend its credits. Key
    values are stripped, since padding would reach a partner auth header.
    """
    token = cloud_bearer_env_token()
    if token:
        return Credential(kind="oauth", value=token, source=f"env:{CLOUD_BEARER_ENV_VAR}")
    for env_var in (_PURPOSES["partner"][0], _PURPOSES["cloud"][0]):
        value = _env_value(env_var)
        if value:
            return Credential(kind="api_key", value=value, source=f"env:{env_var}")
    return None
