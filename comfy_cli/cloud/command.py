"""``comfy cloud`` — sign in to Comfy Cloud (OAuth) and manage cloud routing config.

The ``cloud`` namespace is the explicit prefix for everything that talks to
Comfy Cloud:

- ``cloud login``       — Authorization Code + PKCE flow against the cloud
- ``cloud logout``      — clear the local OAuth session
- ``cloud whoami``      — inspect the current session + base URL + auth path
- ``cloud status``      — cloud workspace, credit balance, subscription tier,
                            concurrency limit and upgrade suggestion
- ``cloud set-base-url`` — pin a non-prod env (PR preview, staging, …)
- ``cloud set-key``     — testing path: persist a Comfy Cloud API key
                            (canonical sign-in is ``cloud login``)

Third-party API tokens (Civitai, Hugging Face) for ``comfy model download``
live under ``comfy auth`` since they're not cloud-specific.
"""

from __future__ import annotations

import json
import re
import urllib.error
from datetime import datetime, timezone
from typing import Annotated, Any

import typer
from rich import markup as rich_markup

from comfy_cli import cloud_project, knowledge, tracking
from comfy_cli.auth import store
from comfy_cli.cloud import CLIENT_ID, CLIENT_NAME, CONFIG_KEY_BASE_URL, get_base_url, get_resource_url, get_scopes
from comfy_cli.cloud.oauth import OAuthError, run_login
from comfy_cli.config_manager import ConfigManager
from comfy_cli.output import get_renderer, rprint

app = typer.Typer(
    no_args_is_help=True,
    help="Comfy Cloud — sign in, route commands, inspect session.",
)


# ---------------------------------------------------------------------------
# login / logout / whoami
# ---------------------------------------------------------------------------


@app.command(
    "login",
    help=(
        "Sign in to Comfy Cloud via your browser (OAuth + PKCE). Under --json/--json-stream "
        "the authorize URL is emitted as a `login_url` event before the command blocks on the "
        "browser callback, so an agent/MCP parent can open it; see docs/json-output.md."
    ),
)
@tracking.track_command("cloud")
def login_cmd(
    no_browser: Annotated[
        bool,
        typer.Option(
            "--no-browser",
            help="Don't try to open the browser automatically — just print the URL.",
        ),
    ] = False,
    timeout: Annotated[
        int,
        typer.Option(
            "--timeout",
            help="Seconds to wait for the browser callback before giving up.",
        ),
    ] = 300,
):
    renderer = get_renderer()
    client_id = CLIENT_ID

    base_url = get_base_url()
    if renderer.is_pretty():
        rprint(f"Signing in to [bold cyan]Comfy Cloud[/bold cyan] ([dim]{base_url}[/dim])")

    def _on_url(url: str) -> None:
        if renderer.is_pretty():
            # Escape the URL for Rich: an IPv6 base_url (e.g. `http://[::1]:8188`)
            # would otherwise make Rich parse `[::1]` as markup and raise.
            safe_url = rich_markup.escape(url)
            if no_browser:
                rprint("\nOpen this URL in your browser to sign in:")
                rprint(f"  [cyan]{safe_url}[/cyan]\n")
            else:
                rprint("[dim]Opening browser… (if it doesn't appear, copy this URL)[/dim]")
                rprint(f"[dim]  {safe_url}[/dim]")
            return
        # Machine mode: surface the authorize URL as a `login_url` event so an
        # agent/MCP parent driving `comfy --json cloud login` can open (or hand
        # off) the URL. run_login then blocks up to `timeout` seconds on the
        # loopback callback, so upgrade to the NDJSON stream and emit the line
        # now — `event()` writes + flushes, so the parent sees the URL *before*
        # we block on the wait. If the write raises (the piped parent hung up),
        # let it propagate: run_login re-raises OSError from the callback rather
        # than blocking the full timeout on a stream nobody is reading.
        renderer.force_stream()
        renderer.event("login_url", url=url, timeout_s=timeout)

    try:
        result = run_login(
            base_url=base_url,
            resource=get_resource_url(),
            scopes=get_scopes(),
            client_id=client_id,
            client_name=CLIENT_NAME,
            open_browser=not no_browser,
            timeout_s=float(timeout),
            on_url_ready=_on_url,
        )
    except OAuthError as e:
        renderer.error(
            code=e.code,
            message=str(e),
            hint=e.hint,
            details=e.details,
        )
        raise typer.Exit(code=1)
    except OSError:
        # The machine stream broke while emitting `login_url` (the piped parent
        # hung up), so run_login bailed instead of blocking the full timeout.
        # We can't write an envelope to a dead stream — just fail fast.
        raise typer.Exit(code=1)

    from comfy_cli import locking
    from comfy_cli.cloud import partner_token

    with locking.file_lock(store.lock_path()):
        replaced_record = store.get_partner_node_token()
        session = store.save_cloud_session(
            base_url=result.base_url,
            resource=result.resource,
            client_id=result.client_id,
            scope=result.scope,
            access_token=result.tokens.access_token,
            refresh_token=result.tokens.refresh_token,
            token_type=result.tokens.token_type,
            expires_at=result.tokens.expires_at,
        )

    partner_token.warn_if_replaced_token_kept(renderer, partner_token.revoke_replaced(replaced_record))

    # Fill the knowledge cache while the user is online and freshly signed
    # in, so the cache-only attach path has a bundle on a brand-new install.
    knowledge.refresh_if_stale()

    if renderer.is_pretty():
        from comfy_cli.output.branding import welcome_banner

        renderer.console().print("")
        renderer.console().print(
            welcome_banner(
                base_url=session.base_url,
                scope=session.scope,
                client_id=session.client_id,
                expires_at=session.expires_at,
                cta="comfy run --workflow <path> --where cloud",
            )
        )

    renderer.emit(
        {
            "session": session.to_dict(redact=True),
            "action": "login",
        },
        command="cloud login",
        changed=True,
    )


@app.command(
    "logout",
    help=(
        "Sign out of Comfy Cloud: clears the local OAuth session and revokes every partner-node session "
        "of the sign-in, which also ends token renewal for Cloud jobs submitted with it."
    ),
)
@tracking.track_command("cloud")
def logout_cmd():
    from comfy_cli import locking
    from comfy_cli.cloud import partner_token
    from comfy_cli.credentials import get_session

    renderer = get_renderer()
    with locking.file_lock(store.lock_path()):
        session, record = get_session(refresh=False), store.get_partner_node_token()
        removed = store.clear_cloud_session()
    if not removed:
        renderer.error(
            code="auth_not_signed_in",
            message="No active Comfy Cloud session.",
            hint="run: comfy cloud login",
        )
        raise typer.Exit(code=1)
    revoked = partner_token.revoke_sessions(session, record)
    if revoked == "failed":
        renderer.warn(
            "Could not revoke this sign-in's partner-node tokens, if it has any. A local ComfyUI that ran "
            "with one can keep renewing it for up to 7 days; restart that ComfyUI to drop it."
        )
    elif revoked == "token":
        renderer.warn(
            "Revoked only the cached partner-node token. A local ComfyUI that ran with an earlier one "
            "can keep renewing it for up to 7 days; restart that ComfyUI to drop it."
        )
    if renderer.is_pretty():
        rprint("[bold]Signed out of Comfy Cloud.[/bold]")
    renderer.emit({"action": "logout", "partner_node_revocation": revoked}, command="cloud logout", changed=True)


@app.command("whoami", help="Show the current Comfy Cloud sign-in status.")
@tracking.track_command("cloud")
def whoami_cmd():
    from comfy_cli.credentials import env_credential, find_api_key, get_session

    renderer = get_renderer()
    # A credential handed in by env outranks the stored sign-in for every cloud
    # call, so whoami reports that one as the identity in effect.
    handed_in = env_credential("cloud")
    # Refresh first so we report (and persist) a live token rather than a
    # token that quietly lapsed since the last command — but only when the
    # sign-in is what cloud calls will send. Otherwise it is read as stored.
    session = get_session(refresh=handed_in is None)
    configured_base_url = get_base_url()

    # Ambient API key (env / store), reported even when an OAuth session
    # outranks it. ``Credential.source`` is "env:<VAR>" / "stored:<provider>";
    # keep the short "env" / "store" labels the whoami envelope documents.
    ambient_key = find_api_key(purpose="cloud")
    api_key_source: str | None = None
    if ambient_key is not None:
        api_key_source = "env" if ambient_key.source.startswith("env:") else "store"

    # `signed_in` reflects *any* valid auth path. Precedence matches what the
    # client sends: a credential handed in by env (COMFY_CLOUD_AUTH_TOKEN, then
    # COMFY_CLOUD_API_KEY), then a live OAuth session, then the stored key.
    # `credential_source` names the one in effect ("env:<VAR>", "session",
    # "stored:<provider>").
    has_api_key = api_key_source is not None
    has_oauth = session is not None
    expired = session.is_expired() if session else None
    # A session minted for another base URL is never sent to the configured
    # one (the replay-guard in resolve_target), so it is not usable here.
    stale_base_url = (session.base_url != configured_base_url) if session else False
    oauth_usable = has_oauth and not expired and not stale_base_url
    # `signed_in` must reflect whether we can actually authenticate right now:
    # a handed-in credential, a live (non-expired) OAuth session, or an API
    # key. An expired, unrefreshable OAuth session is NOT signed in on its own.
    signed_in = handed_in is not None or oauth_usable or has_api_key
    auth_method: str | None
    credential_source: str | None
    if handed_in is not None:
        auth_method = handed_in.kind
        credential_source = handed_in.source
    elif oauth_usable:
        auth_method = "oauth"
        credential_source = "session"
    elif ambient_key is not None:
        auth_method = "api_key"
        credential_source = ambient_key.source
    else:
        auth_method = None
        credential_source = None

    if renderer.is_pretty():
        if handed_in is not None:
            env_var = handed_in.source.removeprefix("env:")
            rprint(f"[bold]Authenticated via {env_var}[/bold] [dim](handed in by the environment)[/dim]")
            if has_oauth:
                rprint(
                    f"[dim]A stored `comfy cloud login` session ({session.base_url}) is present "
                    f"but unused while {env_var} is set.[/dim]"
                )
        elif has_oauth:
            from comfy_cli.output.branding import whoami_banner

            renderer.console().print(
                whoami_banner(
                    base_url=session.base_url,
                    scope=session.scope,
                    client_id=session.client_id,
                    expires_at=session.expires_at,
                    expired=bool(expired),
                    version=ConfigManager().get_cli_version(),
                )
            )
            if stale_base_url:
                rprint(
                    f"[yellow]Session was minted for [bold]{session.base_url}[/bold] "
                    f"but current configured base URL is [bold]{configured_base_url}[/bold].[/yellow]"
                )
                rprint("[dim]→ run `comfy cloud login` to mint a fresh session against the new base URL.[/dim]")
            if has_api_key:
                if oauth_usable:
                    rprint(
                        f"[dim]OAuth session is preferred; X-API-Key from {api_key_source} present but unused.[/dim]"
                    )
                else:
                    reason = "is for another base URL" if stale_base_url else "expired"
                    rprint(f"[dim]OAuth session {reason} — falling back to X-API-Key from {api_key_source}.[/dim]")
        else:
            from comfy_cli.output.branding import signed_out_banner

            renderer.console().print(
                signed_out_banner(
                    base_url=configured_base_url,
                    version=ConfigManager().get_cli_version(),
                )
            )
            if has_api_key:
                rprint(f"[dim]Authenticated via X-API-Key from {api_key_source}.[/dim]")

    payload: dict[str, object | None] = {
        "signed_in": signed_in,
        "auth_method": auth_method,
        # The URL the credential in effect goes to. Cloud calls always go to the
        # configured URL (a session minted for another one is not used), so
        # this is the configured URL; the session's own URL is in `session`.
        "base_url": configured_base_url,
        "configured_base_url": configured_base_url,
        "api_key_source": api_key_source,
        "credential_source": credential_source,
    }
    if session is not None:
        payload["expired"] = expired
        payload["session"] = session.to_dict(redact=True)
        payload["stale_base_url"] = stale_base_url
    project_id, project_source = cloud_project.resolve()
    payload["cloud_project_id"] = project_id
    payload["cloud_project_source"] = project_source
    if renderer.is_pretty():
        where = (
            f"{rich_markup.escape(project_id)} [dim](from {project_source})[/dim]"
            if project_id
            else "the workspace's default project"
        )
        rprint(f"Cloud project: {where}")

    renderer.emit(payload, command="cloud whoami")


# ---------------------------------------------------------------------------
# status commands - billing, plan, concurrency
# ---------------------------------------------------------------------------

# Billing payloads are small objects. The cap only exists to bound memory on a
# misbehaving server, so it is generous relative to the real bodies (~1 KiB)
# and still nowhere near enough to matter.
_STATUS_MAX_BYTES = 1 * 1024 * 1024


# Bound on the slice of a server error body we quote back in `details`. Read
# via `HTTPError.read(n)` so the cap is applied by the read itself; draining
# the whole body and slicing afterwards would let the server decide how much
# memory we spend on the error path, which is the one path least able to
# afford it.
_MAX_ERROR_BODY_BYTES = 1000


def _as_optional_str(value: Any) -> str | None:
    """Keep a value only if it is genuinely a string, else None.

    Dates and rail names are declared as nullable strings in
    ``cloud_status.json``; a backend sending a number or an object for one of
    them would otherwise produce an envelope that fails our own schema.
    """
    return value if isinstance(value, str) else None


def _read_error_body(e: urllib.error.HTTPError) -> str:
    """Best-effort read of a bounded slice of the server's error body.

    Mirrors ``comfy_cli/command/_cloud_errors.py::_read_error_body``. Failures
    degrade to an empty body rather than escaping: a reset or truncated stream
    while quoting an error must not pre-empt the very envelope the caller is in
    the middle of emitting, turning a transient fault into a traceback.
    """
    try:
        return (e.read(_MAX_ERROR_BODY_BYTES) or b"").decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 — a failed courtesy read must never mask the envelope
        return ""


def _billing_get(url: str, target, *, timeout: float = 30.0):
    """Authenticated GET returning the parsed body. Raises errors verbatim."""
    from comfy_cli.http import request_json

    _, body = request_json(url, target, timeout=timeout, max_bytes=_STATUS_MAX_BYTES)
    return body


def _billing_get_optional(url: str, target, *, timeout: float = 30.0) -> tuple[Any, bool]:
    """Fetch an optional endpoint, returning ``(body, failed)``.

    Used for every endpoint whose absence should degrade one row rather than
    fail the command: an older backend that 404s ``/api/workspaces/current``,
    or a features/plans call that times out, must still let the user see their
    balance and tier. The command's whole job is answering "what do I have",
    so partial data beats no answer.

    The ``failed`` flag exists because ``None`` is ambiguous: it means both
    "the call did not answer" and "the call answered with nothing useful". For
    the balance endpoint those must not be conflated, or a transient blip
    silently changes the trust guard's verdict. See
    :func:`billing.is_unconfirmed`.

    ``ValueError`` is caught alongside the HTTP families because
    ``assert_safe_url`` raises it for a non-loopback plaintext URL, and
    ``comfy cloud set-base-url`` / ``COMFY_CLOUD_BASE_URL`` both accept such a
    URL without validation. Note ``JSONDecodeError`` is a ``ValueError``
    subclass, so naming the parent covers it.
    """
    body, failed, _error = _billing_get_optional_status(url, target, timeout=timeout)
    return body, failed


def _billing_get_optional_status(url: str, target, *, timeout: float = 30.0) -> tuple[Any, bool, Any]:
    """:func:`_billing_get_optional`, plus the ``HTTPError`` of a refusal.

    The third value is the ``urllib.error.HTTPError`` when the server answered
    with an HTTP error, and ``None`` on success or when no HTTP answer arrived.
    The balance read needs it: a 403 there is a role limit or a scope
    challenge, and a 401 is a dead credential, not an unreachable service.
    ``http.client.HTTPException`` (for example a truncated chunked body) is a
    failed read like any other, never an internal error.
    """
    import http.client
    import urllib.error

    from comfy_cli.http import ResponseTooLarge

    try:
        return _billing_get(url, target, timeout=timeout), False, None
    except urllib.error.HTTPError as exc:
        return None, True, exc
    except (
        urllib.error.URLError,
        OSError,
        ValueError,
        ResponseTooLarge,
        http.client.HTTPException,
    ):
        return None, True, None


# Cloud's session-guard refusal codes (services/ingest authentication) whose
# repair is known. Matched case-insensitively; any other code gets the default.
_STATUS_REFUSAL_HINTS = {
    "sso_required": (
        "this account signs in only through its organization's single sign-on: run `comfy cloud login` and "
        "sign in with single sign-on. A personal API key (`COMFY_CLOUD_API_KEY` or a stored key) cannot pass "
        "this check, so unset or replace it"
    ),
    "personal_workspace_disabled": (
        "your organization does not allow personal workspaces: run `comfy cloud login` and choose the "
        "organization's workspace"
    ),
    "account_outside_organization": (
        "this account's email is not on a domain of the organization that manages the workspace, so signing in "
        "again with it will not help and workspace membership cannot admit it; sign in with an account on the "
        "organization's domain"
    ),
}

_STATUS_REFUSAL_DEFAULT_HINT = (
    "this account cannot use the workspace it is signed in to: ask a workspace owner for access, or run "
    "`comfy cloud login` and choose a workspace you can use; contact Comfy support if the workspace is blocked"
)


def _status_refusal_hint(server_code: str | None) -> str:
    """Recovery for a 403 on billing status, by Cloud's refusal code."""
    return _STATUS_REFUSAL_HINTS.get((server_code or "").lower(), _STATUS_REFUSAL_DEFAULT_HINT)


def _refusal_code_and_message(body: str) -> tuple[str | None, str | None]:
    """``(code, message)`` from a Cloud refusal body, in either shape Cloud sends.

    Cloud's HTTP error handler writes ``{"code": "FORBIDDEN", "message": ...}``;
    the job routes write ``{"error": {"type": ..., "message": ...}}``. Anything
    else degrades to ``(None, None)``.
    """
    try:
        parsed = json.loads(body) if body and body.strip() else None
    except (ValueError, RecursionError):
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    inner = parsed.get("error")
    source = inner if isinstance(inner, dict) else parsed
    code = source.get("code") if isinstance(source.get("code"), str) else source.get("type")
    message = source.get("message")
    return (
        code if isinstance(code, str) and code else None,
        message.strip()[:300] if isinstance(message, str) and message.strip() else None,
    )


def _balance_withheld_reason(balance_error, target) -> str:
    """Why a failed balance read published no figure: see ``balance_withheld_reason`` in the schema."""
    status = getattr(balance_error, "code", None)
    if status == 401:
        return "unauthorized"
    if status != 403:
        return "unavailable"
    from comfy_cli.cloud import billing
    from comfy_cli.command._cloud_errors import insufficient_scope_error, read_unauthorized_body

    scope_body, _ = read_unauthorized_body(balance_error)
    if insufficient_scope_error(403, scope_body, getattr(balance_error, "headers", None)) is not None:
        return "scope"
    # A 403 is how Cloud tells an ordinary member of a team workspace that only
    # owners and Workspace admins see the balance. Confirm the role limit from
    # the capabilities read the openapi points to; anything short of that
    # confirmation stays a plain refusal.
    capabilities_body, _ = _billing_get_optional(target.url("billing", "capabilities"), target)
    return "role" if billing.balance_role_limited(capabilities_body) else "refused"


@app.command(
    "status",
    help=(
        "Show the current Comfy Cloud workspace, credit balance, subscription tier, "
        "concurrency limit and upgrade suggestion. Read-only; spends nothing."
    ),
)
@tracking.track_command("cloud")
def status_cmd(
    plans: Annotated[
        bool,
        typer.Option("--plans", help="Include the full tier table, not just the current plan and one suggestion."),
    ] = False,
):
    import urllib.error

    from comfy_cli.cloud import billing
    from comfy_cli.http import ResponseTooLarge
    from comfy_cli.target import resolve_target

    renderer = get_renderer()
    target = resolve_target(where="cloud", with_project=False)
    renderer.where = target.kind

    # Fail before any request when there is no credential at all: an
    # unauthenticated GET would come back 401 and we would report "cloud
    # rejected your token" to someone who never had one.
    if not target.auth_token and not target.api_key:
        renderer.error(
            code="cloud_not_configured",
            message="No Comfy Cloud credential found.",
            hint="run `comfy cloud login`",
        )
        raise typer.Exit(code=1)

    manage_url = billing.manage_url(target.base_url)

    # /api/billing/status is the only required call: without it there is no
    # tier, no status and no rail, so there is nothing meaningful to print.
    status_url = target.url("billing", "status")
    try:
        status_body = _billing_get(status_url, target)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            from comfy_cli.command._cloud_errors import insufficient_scope_error, read_unauthorized_body

            scope_body, display_body = read_unauthorized_body(e)
            scope_error = insufficient_scope_error(
                e.code, scope_body, getattr(e, "headers", None), details={"url": status_url}
            )
            if scope_error is not None:
                renderer.error(**scope_error)
                raise typer.Exit(code=1) from e
            if e.code == 401:
                from comfy_cli.error_codes import CLOUD_401_HINT

                renderer.error(
                    code="cloud_unauthorized",
                    message="Comfy Cloud rejected the credential (HTTP 401).",
                    hint=CLOUD_401_HINT,
                    details={"status": 401, "url": status_url},
                )
                raise typer.Exit(code=1) from e
            # Any member of a workspace may read billing status, so a 403 here
            # is not a role limit: Cloud accepted who the caller is and refused
            # where or how. Relay Cloud's own reason, and pick the recovery from
            # it, because some refusals are repaired by a sign-in and some not.
            server_code, server_message = _refusal_code_and_message(scope_body)
            renderer.error(
                code="cloud_unauthorized",
                message=(
                    "Comfy Cloud accepted the credential but refused the billing status read (HTTP 403)"
                    + (f": {server_message}" if server_message else ".")
                ),
                hint=_status_refusal_hint(server_code),
                details={"status": 403, "url": status_url, "reason": server_code, "body": display_body},
            )
            raise typer.Exit(code=1) from e
        renderer.error(
            code="cloud_billing_unavailable",
            message=f"HTTP {e.code} from {status_url}",
            hint="retry shortly; if it persists, contact Comfy support",
            details={"status": e.code, "body": _read_error_body(e)},
        )
        raise typer.Exit(code=1) from e
    except (urllib.error.URLError, OSError, ValueError, ResponseTooLarge) as e:
        # ValueError covers `assert_safe_url` rejecting a plaintext non-loopback
        # base URL, which a user can reach through the documented
        # `comfy cloud set-base-url` / COMFY_CLOUD_BASE_URL paths. It also
        # covers JSONDecodeError, which subclasses it.
        unsafe_url = not isinstance(e, (urllib.error.URLError, OSError, ResponseTooLarge))
        renderer.error(
            code="cloud_billing_unavailable",
            message=f"failed to fetch {status_url}: {e}",
            hint=(
                "the cloud base URL must be https (or loopback); fix it with `comfy cloud set-base-url`"
                if unsafe_url
                else "check your network connection and try again"
            ),
        )
        raise typer.Exit(code=1) from e

    if not isinstance(status_body, dict):
        renderer.error(
            code="cloud_billing_unavailable",
            message=f"unexpected billing status payload from {status_url}",
            hint="retry shortly; if it persists, contact Comfy support",
        )
        raise typer.Exit(code=1)

    # Everything below degrades independently.
    balance_body, balance_failed, balance_error = _billing_get_optional_status(target.url("billing", "balance"), target)
    balance_withheld_reason = _balance_withheld_reason(balance_error, target) if balance_failed else None
    features_body, _ = _billing_get_optional(target.url("features"), target)
    workspace_body, _ = _billing_get_optional(target.url("workspaces", "current"), target)
    plans_body, _ = _billing_get_optional(target.url("billing", "plans"), target)

    balance_micros = billing.select_effective_balance_micros(balance_body if isinstance(balance_body, dict) else None)
    balance_usd = billing.cents_to_usd(balance_micros)
    balance_credits = billing.usd_to_credits(balance_usd)

    subscription_status = status_body.get("subscription_status")
    # `subscription_tier` is absent entirely (not null) when there is no
    # subscription, so `.get` is the contract, not a convenience.
    subscription_tier = status_body.get("subscription_tier")
    billing_rail = status_body.get("billing_rail")
    has_funds = status_body.get("has_funds")

    unconfirmed = billing.is_unconfirmed(
        balance_micros=balance_micros,
        subscription_status=subscription_status,
        has_funds=has_funds,
        balance_fetch_failed=balance_failed,
    )
    # Distinct from `not unconfirmed`: a failed balance fetch alongside an
    # active subscription is not "unconfirmed" (we know the account is real)
    # but still has no figure to publish.
    balance_confirmed = billing.balance_is_confirmed(
        balance_micros=balance_micros,
        balance_fetch_failed=balance_failed,
        unconfirmed=unconfirmed,
    )
    legacy_rail = billing.is_legacy_rail(billing_rail)

    message: str | None = None
    if unconfirmed:
        role = workspace_body.get("role") if isinstance(workspace_body, dict) else None
        message = billing.unconfirmed_message(manage_url, role=role)
        if not billing.is_known_non_owner(role):
            # The subscribe copy carries an attributed link; record that it was
            # offered so landings can be read against offers.
            tracking.note_finished(handoff="billing_subscribe")
        if legacy_rail:
            message = f"{message} {billing.LEGACY_RAIL_NOTE}"
    elif balance_failed:
        # A request-level failure, so say that plainly instead of borrowing the
        # mid-migration wording, which would be a claim about the account.
        message = {
            "role": billing.BALANCE_ROLE_LIMIT_NOTE,
            "refused": billing.BALANCE_REFUSED_NOTE,
            "scope": billing.BALANCE_SCOPE_NOTE,
            "unauthorized": billing.BALANCE_UNAUTHORIZED_NOTE,
        }.get(balance_withheld_reason or "", billing.BALANCE_UNAVAILABLE_NOTE)
        if legacy_rail:
            message = f"{message} {billing.LEGACY_RAIL_NOTE}"
    elif legacy_rail:
        message = billing.LEGACY_RAIL_NOTE

    cloud_workspace: dict[str, object | None] | None = None
    if isinstance(workspace_body, dict):
        cloud_workspace = {
            "id": _as_optional_str(workspace_body.get("id")),
            "name": _as_optional_str(workspace_body.get("name")),
            "type": _as_optional_str(workspace_body.get("type")),
            "role": _as_optional_str(workspace_body.get("role")),
        }

    # Every server-supplied scalar below goes through a coercion before it
    # enters the payload. `cloud_status.json` constrains these types and agents
    # are told to validate against it, so a backend sending "3" or
    # `is_active: "false"` would otherwise emit an envelope that fails our own
    # schema. Values that don't fit are dropped to null, the same way
    # `normalize_plans` already treats malformed plan entries.
    max_concurrent_jobs = None
    free_tier_balance = None
    if isinstance(features_body, dict):
        max_concurrent_jobs = billing.coerce_int(features_body.get("max_concurrent_jobs"))
        raw_free_tier = features_body.get("free_tier_balance")
        if isinstance(raw_free_tier, dict):
            free_tier_balance = {
                "allowance": billing.coerce_int(raw_free_tier.get("allowance")),
                "used": billing.coerce_int(raw_free_tier.get("used")),
                "remaining": billing.coerce_int(raw_free_tier.get("remaining")),
            }

    plan_list, current_plan_slug = billing.normalize_plans(plans_body)
    if current_plan_slug is None:
        slug = status_body.get("plan_slug")
        # Assign the STRIPPED slug, not the raw one: `normalize_plans` strips
        # every slug it emits, so a whitespace-padded value here would never
        # match in `suggest_upgrade` (silently dropping the suggestion) and the
        # padding would leak into the payload.
        current_plan_slug = slug.strip() if isinstance(slug, str) and slug.strip() else None
    upgrade_suggestion = billing.suggest_upgrade(plan_list, current_plan_slug)

    tier_default_concurrency = None
    if isinstance(subscription_tier, str):
        tier_default_concurrency = billing.TIER_CONCURRENCY.get(subscription_tier.strip().upper())

    payload: dict[str, object | None] = {
        "cloud_workspace": cloud_workspace,
        # Withhold the figure entirely when it isn't confirmed. A null here is
        # "we don't know"; printing 0.0 would assert a balance we cannot back up.
        "credit_balance_usd": balance_usd if balance_confirmed else None,
        "credit_balance_credits": balance_credits if balance_confirmed else None,
        "effective_balance_micros": balance_micros if balance_confirmed else None,
        "currency": "USD",
        "balance_confirmed": balance_confirmed,
        "balance_withheld_reason": balance_withheld_reason,
        "subscription": {
            "tier": subscription_tier if isinstance(subscription_tier, str) else None,
            "status": subscription_status if isinstance(subscription_status, str) else None,
            "is_active": billing.coerce_bool(status_body.get("is_active")),
            "plan_slug": current_plan_slug,
            "renewal_date": _as_optional_str(status_body.get("renewal_date")),
            "cancel_at": _as_optional_str(status_body.get("cancel_at")),
        },
        "billing_rail": billing_rail if isinstance(billing_rail, str) else None,
        "max_concurrent_jobs": max_concurrent_jobs,
        "tier_default_concurrent_jobs": tier_default_concurrency,
        "free_tier_balance": free_tier_balance,
        "upgrade_suggestion": upgrade_suggestion,
        "blocked_upgrades": billing.blocked_upgrade_reasons(plan_list),
        "manage_url": manage_url,
        "message": message,
    }
    seats = {
        "max": billing.coerce_int(status_body.get("max_seats")),
        "occupied": billing.coerce_int(status_body.get("occupied_seats")),
    }
    if seats["max"] is not None or seats["occupied"] is not None:
        payload["seats"] = seats
    if plans:
        payload["plans"] = plan_list

    if renderer.is_pretty():
        from comfy_cli.output.panels import cloud_status_panel

        renderer.console().print(
            cloud_status_panel(
                payload=payload,
                version=ConfigManager().get_cli_version(),
                show_plans=plans,
            )
        )

    renderer.emit(payload, command="cloud status")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


@app.command("set-base-url", help="Persist a custom Comfy Cloud base URL (e.g. a PR-preview env).")
@tracking.track_command("cloud")
def set_base_url_cmd(
    url: Annotated[
        str | None,
        typer.Argument(
            help="Base URL like 'https://fe-pr-12159.testenvs.comfy.org'. Pass '' or omit and use --clear to reset.",
        ),
    ] = None,
    clear: Annotated[
        bool,
        typer.Option("--clear", help="Clear the persisted base URL (falls back to env var, then default)."),
    ] = False,
):
    renderer = get_renderer()
    config = ConfigManager()
    if clear or not url:
        if clear:
            config.set(CONFIG_KEY_BASE_URL, "")
        if renderer.is_pretty():
            rprint(f"[bold]Cloud base URL[/bold] → [cyan]{get_base_url()}[/cyan] (config cleared)")
        renderer.emit(
            {"base_url": get_base_url(), "config_set": False},
            command="cloud set-base-url",
            changed=clear,
        )
        return
    cleaned = url.rstrip("/")
    config.set(CONFIG_KEY_BASE_URL, cleaned)

    from comfy_cli import locking
    from comfy_cli.cloud import partner_token
    from comfy_cli.credentials import get_session

    cleared_stale_session = False
    cleared_record = None
    with locking.file_lock(store.lock_path()):
        session = get_session(refresh=False)
        if session is not None and session.base_url != cleaned:
            if session.is_expired():
                cleared_record = store.get_partner_node_token()
                store.clear_cloud_session()
                cleared_stale_session = True
    partner_token.warn_if_replaced_token_kept(renderer, partner_token.revoke_replaced(cleared_record))

    if renderer.is_pretty():
        rprint(f"[bold green]Persisted cloud base URL[/bold green] → [cyan]{cleaned}[/cyan]")
        if cleared_stale_session:
            rprint("[dim]Cleared an expired session that was pinned to the old URL.[/dim]")
        elif session is not None and session.base_url != cleaned:
            rprint(
                f"[yellow]Warning:[/yellow] an active session is still pinned to "
                f"[bold]{session.base_url}[/bold]. Run `comfy cloud logout` then "
                f"`comfy cloud login` to mint a fresh one against {cleaned}."
            )
        rprint("[dim]Next `comfy cloud login` will use this URL.[/dim]")
    renderer.emit(
        {
            "base_url": cleaned,
            "config_set": True,
            "cleared_stale_session": cleared_stale_session,
        },
        command="cloud set-base-url",
        changed=True,
    )


_PREVIEW = " Preview: available to workspaces with Projects enabled."

project_app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Choose the Comfy Cloud project that cloud commands act in when --cloud-project is not given, "
        "and list and manage cloud projects and their members." + _PREVIEW
    ),
)
app.add_typer(project_app, name="project")


def _emit_project(renderer, command: str, *, changed: bool) -> None:
    project_id, source = cloud_project.resolve()
    if renderer.is_pretty():
        where = rich_markup.escape(project_id) if project_id else "the workspace's default project"
        rprint(f"[bold]Cloud project[/bold] → [cyan]{where}[/cyan]")
        if source == "env":
            rprint(f"[yellow]{cloud_project.ENV_VAR} is set and overrides the saved default.[/yellow]")
    renderer.emit(
        {
            "saved_cloud_project_id": cloud_project.saved_project_id(),
            "cloud_project_id": project_id,
            "source": source,
        },
        command=command,
        changed=changed,
    )


@project_app.command("use", help="Save the cloud project that cloud commands act in by default.")
@tracking.track_command("cloud")
def project_use_cmd(
    project_id: Annotated[
        str,
        typer.Argument(help="The cloud project id.", callback=lambda value: cloud_project.validate(value)),
    ],
):
    cloud_project.env_project_id()  # a malformed override fails before the write, not after
    ConfigManager().set(cloud_project.CONFIG_KEY, project_id)
    _emit_project(get_renderer(), "cloud project use", changed=True)


@project_app.command("clear", help="Forget the saved cloud project; cloud commands use the default project.")
@tracking.track_command("cloud")
def project_clear_cmd():
    cloud_project.env_project_id()  # a malformed override fails before the write, not after
    config = ConfigManager()
    changed = bool(cloud_project.saved_project_id())
    config.set(cloud_project.CONFIG_KEY, "")
    _emit_project(get_renderer(), "cloud project clear", changed=changed)


# --- project and member management (preview) ---------------------------------

_PROJECTS_MAX_BYTES = 4 * 1024 * 1024
_PATH_ID = re.compile(r"[\x21-\x7e]{1,128}")

# Server refusal code -> (message, hint). Errors never echo the project id.
_MANAGEMENT_REFUSALS = {
    "projects_not_available": (
        "Projects is not enabled for this workspace",
        "Projects is not enabled for this workspace; cloud commands use the workspace's default project",
    ),
    "permission_denied": (
        "Your role does not allow this",
        "ask a project or workspace admin for a role that grants it",
    ),
    "project_frozen": (
        "The cloud project is frozen and takes no changes",
        "ask a workspace admin why it is frozen",
    ),
    "not_found": (
        "Comfy Cloud found no such cloud project or member, or you cannot see it",
        "check the ids with `comfy cloud project list` and `comfy cloud project members`",
    ),
    "project_name_taken": (
        "A cloud project with that name already exists in this workspace",
        "choose another name",
    ),
    "project_limit_reached": (
        "The workspace has reached its limit of active cloud projects",
        "see `quota` in `comfy cloud project list`",
    ),
    "not_workspace_member": (
        "The user is not a member of this workspace",
        "invite the user to the workspace first",
    ),
    "invalid_request": (
        "Comfy Cloud refused the request as not valid",
        "a project name is 1-80 characters, a description at most 500, and a role e.g. viewer, editor or project_admin",
    ),
}
# Only these statuses carry a refusal; a 5xx stays a server failure whatever its body says.
_MANAGEMENT_REFUSAL_STATUSES = frozenset({400, 403, 404, 409, 422})
_ID_FREE_OPERATIONS = frozenset({"list", "create"})
_MAX_USER_IDS = 20
_FIELD_NAME = re.compile(r"[A-Za-z0-9_.]{1,64}")
# ProjectQuotaCreateDenialReason -> why `can_create` is false.
_CREATE_DENIALS = {
    "limit_reached": "the workspace is at its project limit",
    "permission_denied": "your role does not allow creating projects",
    "frozen": "the workspace's plan no longer includes Projects",
}


def _path_id(what: str):
    def check(value: str) -> str:
        if value in (".", "..") or not _PATH_ID.fullmatch(value):
            raise typer.BadParameter(f"a {what} is 1-128 visible ASCII characters, and not `.` or `..`")
        return value

    return check


_project_id_arg = _path_id("cloud project id")
_user_id_arg = _path_id("user id")


ProjectIdArg = Annotated[str, typer.Argument(help="The cloud project id.", callback=_project_id_arg)]
UserIdArg = Annotated[str, typer.Argument(help="The member's user id.", callback=_user_id_arg)]
RoleOption = Annotated[
    str,
    typer.Option("--role", help="The member's role, e.g. viewer, editor or project_admin."),
]


def _management_target(renderer, command: str):
    """The signed-in cloud Target with no project selected: these calls name the project in the path.

    Sets ``renderer.command`` first, so a refusal's envelope names the subcommand, not the bare group.
    """
    from comfy_cli.target import resolve_target

    renderer.command = command
    target = resolve_target(where="cloud", with_project=False)
    renderer.where = target.kind
    if not target.auth_token and not target.api_key:
        renderer.error(
            code="cloud_not_configured",
            message="No Comfy Cloud credential found.",
            hint="run `comfy cloud login`",
        )
        raise typer.Exit(code=1)
    return target


def _management_refusal(raw: bytes) -> tuple[str, dict] | None:
    """``(code, details)`` from a ``{"code": ..., "details": {...}}`` body whose code is a known refusal."""
    import json

    try:
        err = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    code = err.get("code") if isinstance(err, dict) else None
    if not isinstance(code, str) or code not in _MANAGEMENT_REFUSALS:
        return None
    details = err.get("details")
    return code, details if isinstance(details, dict) else {}


def _management_http_error(renderer, e: urllib.error.HTTPError, operation: str) -> typer.Exit:
    import io

    from comfy_cli.command._cloud_errors import handle_cloud_http_error

    try:
        raw = e.read(64 * 1024) or b""
    except Exception:  # noqa: BLE001 — a failed read must not pre-empt the envelope
        raw = b""
    refused = _management_refusal(raw) if e.code in _MANAGEMENT_REFUSAL_STATUSES else None
    if refused is None:
        # No project header was sent, so a refusal here is never about the selected project.
        fresh = urllib.error.HTTPError(e.url, e.code, e.msg, e.headers, io.BytesIO(raw))
        return handle_cloud_http_error(
            renderer,
            fresh,
            operation=operation,
            not_found_code="cloud_http_error",
            not_found_message=f"HTTP 404 during {operation}",
            not_found_hint=_not_found_hint(operation),
            id_label="operation",
            resource_id=operation,
            is_cloud=False,
        )
    reason, server_details = refused
    message, hint = _MANAGEMENT_REFUSALS[reason]
    if reason == "not_found" and operation in _ID_FREE_OPERATIONS:
        message, hint = "Comfy Cloud does not serve Projects for this workspace", _not_found_hint(operation)
    details: dict[str, Any] = {"status": e.code, "reason": reason, "operation": operation}
    permission = server_details.get("permission")
    if reason == "permission_denied" and isinstance(permission, str) and permission:
        details["permission"] = permission
        message = f"Your role does not grant the {permission!r} permission"
    user_ids = server_details.get("user_ids")
    if reason == "not_workspace_member" and isinstance(user_ids, list):
        details["user_ids"] = [u for u in user_ids if isinstance(u, str) and _PATH_ID.fullmatch(u)][:_MAX_USER_IDS]
        if details["user_ids"]:
            message = f"Not members of this workspace: {', '.join(details['user_ids'])}"
    fields = server_details.get("fields")
    if reason == "invalid_request" and isinstance(fields, list):
        details["fields"] = [f for f in fields if isinstance(f, str) and _FIELD_NAME.fullmatch(f)]
        if details["fields"]:
            message = f"Comfy Cloud refused these fields as not valid: {', '.join(details['fields'])}"
    renderer.error(code="cloud_project_management_refused", message=message, hint=hint, details=details)
    return typer.Exit(code=1)


def _not_found_hint(operation: str) -> str:
    if operation in _ID_FREE_OPERATIONS:
        return "the projects API may not be available for this workspace; check `comfy cloud whoami`"
    return "check the ids with `comfy cloud project list` and `comfy cloud project members`"


def _check_outcome_hint(operation: str) -> str:
    where = "`comfy cloud project list`" if operation == "create" else "`comfy cloud project members <project_id>`"
    return f"check {where} before retrying"


def _management_call(renderer, target, operation: str, *parts: str, method: str = "GET", body: dict | None = None):
    """``(status, parsed_body)`` for ``/api/projects/<parts>``; every failure becomes an envelope."""
    import http.client
    import urllib.parse

    from comfy_cli.http import ResponseTooLarge, assert_safe_url, request_json, target_auth_headers

    url = target.url("projects", *(urllib.parse.quote(p, safe="") for p in parts))
    # Only fixed text below: these exceptions' messages can carry the URL, and with it a project id.
    try:
        assert_safe_url(url)
    except ValueError as e:
        renderer.error(
            code="cloud_http_error",
            message=f"{operation} failed: unsafe URL",
            hint="the cloud base URL must be https (or loopback); fix it with `comfy cloud set-base-url`",
        )
        raise typer.Exit(code=1) from e
    # Encode the credential headers the way http.client will, without connecting, so a ValueError
    # from the request itself can only come after it was sent.
    probe = http.client.HTTPConnection("localhost")
    probe.putrequest(method, "/", skip_host=True, skip_accept_encoding=True)
    try:
        for name, value in target_auth_headers(target).items():
            probe.putheader(name, value)
    except ValueError as e:
        renderer.error(
            code="cloud_http_error",
            message=f"{operation} failed: the Comfy Cloud credential is not a valid header value",
            hint="run `comfy cloud login` again, or fix COMFY_CLOUD_API_KEY / `comfy cloud set-key`",
        )
        raise typer.Exit(code=1) from e
    try:
        return request_json(url, target, method=method, body=body, max_bytes=_PROJECTS_MAX_BYTES)
    except urllib.error.HTTPError as e:
        raise _management_http_error(renderer, e, operation) from e
    except (OSError, ValueError, ResponseTooLarge, http.client.HTTPException) as e:
        # urllib wraps a failure to connect or send in URLError; anything else came after the request went out.
        sent = not isinstance(e, urllib.error.URLError)
        if sent and method != "GET":
            renderer.error(
                code="cloud_http_error",
                message=f"{operation}: the answer from Comfy Cloud was lost, so whether it took effect is unknown",
                hint=_check_outcome_hint(operation),
            )
            raise typer.Exit(code=1) from e
        if isinstance(e, ValueError):
            raise _unexpected_response(renderer, operation) from e
        reason = "response too large" if isinstance(e, ResponseTooLarge) else "connection error"
        renderer.error(
            code="cloud_http_error",
            message=f"{operation} failed: {reason}",
            hint="check network / `comfy cloud whoami`",
        )
        raise typer.Exit(code=1) from e


def _unexpected_response(renderer, operation: str) -> typer.Exit:
    renderer.error(
        code="cloud_http_error",
        message=f"unexpected response from Comfy Cloud during {operation}",
        hint="retry shortly; if it persists, update comfy-cli",
    )
    return typer.Exit(code=1)


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _quota(raw: Any) -> dict | None:
    """The quota's known keys, each null unless it has the schema's type."""
    if not isinstance(raw, dict):
        return None
    denied = raw.get("denied_reasons")
    return {
        "max_active": _int_or_none(raw.get("max_active")),
        "active": _int_or_none(raw.get("active")),
        "can_create": raw.get("can_create") if isinstance(raw.get("can_create"), bool) else None,
        "denied_reasons": (
            {k: v for k, v in denied.items() if isinstance(k, str) and isinstance(v, str)}
            if isinstance(denied, dict)
            else None
        ),
    }


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


@project_app.command("list", help="List the cloud projects in the workspace and its project quota." + _PREVIEW)
@tracking.track_command("cloud")
def project_list_cmd():
    renderer = get_renderer()
    target = _management_target(renderer, "cloud project list")
    _, body = _management_call(renderer, target, "list")
    if not isinstance(body, dict) or not isinstance(body.get("projects"), list):
        raise _unexpected_response(renderer, "list")
    payload = {
        "projects": _dicts(body["projects"]),
        "quota": _quota(body.get("quota")),
        "projects_in_use": body["projects_in_use"] if isinstance(body.get("projects_in_use"), bool) else None,
    }
    if renderer.is_pretty():
        from rich.table import Table

        from comfy_cli.output.sanitize import sanitize_markup

        tbl = Table(show_header=True, header_style="bold")
        tbl.add_column("id", no_wrap=True)
        tbl.add_column("name")
        tbl.add_column("description", style="dim", overflow="fold")
        for p in payload["projects"]:
            tbl.add_row(*(sanitize_markup(p.get(k) or "") for k in ("id", "name", "description")))
        renderer.console().print(tbl)
        quota = payload["quota"] or {}
        if quota.get("active") is not None:
            limit = f" of {quota['max_active']}" if quota.get("max_active") is not None else ""
            rprint(f"[dim]Active projects: {quota['active']}{limit}[/dim]")
        if quota.get("can_create") is False:
            reason = (quota.get("denied_reasons") or {}).get("can_create")
            reasons = _CREATE_DENIALS.get(reason, sanitize_markup(reason)) if reason else ""
            rprint(f"[yellow]New projects cannot be created{f': {reasons}' if reasons else ''}.[/yellow]")
    renderer.emit(payload, command="cloud project list")


@project_app.command("create", help="Create a cloud project." + _PREVIEW)
@tracking.track_command("cloud")
def project_create_cmd(
    project_name: Annotated[str, typer.Argument(metavar="NAME", help="The new project's name.")],
    project_description: Annotated[
        str | None, typer.Option("--description", show_default=False, help="A description of the project.")
    ] = None,
):
    renderer = get_renderer()
    target = _management_target(renderer, "cloud project create")
    request: dict[str, str] = {"name": project_name}
    if project_description is not None:
        request["description"] = project_description
    _, body = _management_call(renderer, target, "create", method="POST", body=request)
    if not isinstance(body, dict):
        renderer.error(
            code="cloud_http_error",
            message="Comfy Cloud accepted the create but sent no readable project, so it was likely created",
            hint=_check_outcome_hint("create"),
        )
        raise typer.Exit(code=1)
    if renderer.is_pretty():
        from comfy_cli.output.sanitize import sanitize_markup

        rprint(
            f"Created cloud project [bold]{sanitize_markup(body.get('name') or project_name)}[/bold] "
            f"([cyan]{sanitize_markup(body.get('id') or '')}[/cyan])"
        )
    renderer.emit({"project": body}, command="cloud project create", changed=True)


@project_app.command("members", help="List a cloud project's members and their roles." + _PREVIEW)
@tracking.track_command("cloud")
def project_members_cmd(project_id: ProjectIdArg):
    renderer = get_renderer()
    target = _management_target(renderer, "cloud project members")
    _, body = _management_call(renderer, target, "members", project_id, "members")
    if not isinstance(body, dict) or not isinstance(body.get("members"), list):
        raise _unexpected_response(renderer, "members")
    payload: dict[str, Any] = {"project_id": project_id, "members": _dicts(body["members"])}
    if isinstance(body.get("workspace_access"), list):
        payload["workspace_access"] = body["workspace_access"]
    if renderer.is_pretty():
        from rich.table import Table

        from comfy_cli.output.sanitize import sanitize_markup

        tbl = Table(show_header=True, header_style="bold")
        for column in ("user_id", "email", "role"):
            tbl.add_column(column)
        for m in payload["members"]:
            tbl.add_row(*(sanitize_markup(m.get(k) or "") for k in ("user_id", "email", "role")))
        renderer.console().print(tbl)
    renderer.emit(payload, command="cloud project members")


@project_app.command(
    "set-role",
    help="Give a user a role in a cloud project: adds them if they are not a member yet, else changes their role."
    + _PREVIEW,
)
@tracking.track_command("cloud")
def project_set_role_cmd(project_id: ProjectIdArg, user_id: UserIdArg, role: RoleOption):
    renderer = get_renderer()
    target = _management_target(renderer, "cloud project set-role")
    _, body = _management_call(
        renderer, target, "set-role", project_id, "members", user_id, method="PUT", body={"role": role}
    )
    if renderer.is_pretty():
        from comfy_cli.output.sanitize import sanitize_markup

        rprint(f"[bold]{sanitize_markup(user_id)}[/bold] → [cyan]{sanitize_markup(role)}[/cyan]")
    renderer.emit(
        {
            "project_id": project_id,
            "user_id": user_id,
            "role": role,
            "member": body if isinstance(body, dict) else None,
        },
        command="cloud project set-role",
        changed=True,
    )


@project_app.command("remove-member", help="Remove a member from a cloud project." + _PREVIEW)
@tracking.track_command("cloud")
def project_remove_member_cmd(project_id: ProjectIdArg, user_id: UserIdArg):
    renderer = get_renderer()
    target = _management_target(renderer, "cloud project remove-member")
    _management_call(renderer, target, "remove-member", project_id, "members", user_id, method="DELETE")
    if renderer.is_pretty():
        from comfy_cli.output.sanitize import sanitize_markup

        rprint(f"Removed [bold]{sanitize_markup(user_id)}[/bold] from the cloud project")
    renderer.emit(
        {"project_id": project_id, "user_id": user_id, "removed": True},
        command="cloud project remove-member",
        changed=True,
    )


@app.command(
    "set-key",
    help="Persist a Comfy Cloud API key (testing path; canonical sign-in is `comfy cloud login`).",
)
@tracking.track_command("cloud")
def set_key_cmd(
    key: Annotated[str, typer.Option("--key", help="The Comfy Cloud API key.")],
):
    """Store a Comfy Cloud API key.

    The key is sent as ``X-API-Key`` on cloud requests and injected as
    ``api_key_comfy_org`` into ``extra_data`` so partner-API nodes can use
    it. Used as a fallback only — a live OAuth session takes precedence.
    Stored at ``secrets.json`` mode 0600.
    """
    from comfy_cli.target import CLOUD_API_KEY_PROVIDER

    renderer = get_renderer()
    if not key.strip():
        renderer.error(code="auth_invalid_key", message="--key cannot be empty.")
        raise typer.Exit(code=1)
    try:
        record = store.set(CLOUD_API_KEY_PROVIDER, key.strip())
    except ValueError as e:
        renderer.error(code="auth_invalid_key", message=str(e))
        raise typer.Exit(code=1) from e
    if renderer.is_pretty():
        rprint(f"[bold]Stored Comfy Cloud API key[/bold] [dim]({record.to_dict()['key']})[/dim]")
        rprint("[dim]→ stored as a fallback; a live OAuth session takes precedence[/dim]")
    renderer.emit(
        {
            "provider": CLOUD_API_KEY_PROVIDER,
            "path": str(store.secrets_path()),
            "action": "set-key",
        },
        command="cloud set-key",
        changed=True,
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fmt_expiry(expires_at: int | None) -> str:
    if expires_at is None:
        return "unknown"
    try:
        dt = datetime.fromtimestamp(expires_at, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        return "unknown"
    return dt.isoformat(timespec="seconds")
