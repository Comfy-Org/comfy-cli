"""Shared cloud HTTP/URL error → structured-envelope mapping.

``comfy workflow`` and ``comfy jobs`` both talk to Comfy Cloud over ``urllib``
and must turn transport failures into the same structured error envelopes. This
helper is the single source of truth for that mapping so the two call sites
can't drift — historically only ``workflow`` mapped 401/403 to
``cloud_unauthorized`` (with an actionable ``comfy cloud login`` hint) while
``jobs`` emitted a generic ``cloud_http_error``; routing both through here
closes that gap.

The 404 branch is deliberately caller-parameterized: ``workflow`` surfaces
``workflow_not_found`` and ``jobs`` surfaces ``prompt_not_found``, each with its
own message/hint. Everything else — the bounded body read, the
401/403 → ``cloud_unauthorized`` branch, the 429 → ``cloud_rate_limited``
branch, the generic ``cloud_http_error``, and the ``URLError``/``OSError``
network hint — is shared. :func:`emit_status_error` is the 402/429-vs-generic split
on its own, for callers (``run``, ``cloud_http``) that map the other statuses
with their own vocabulary.
"""

from __future__ import annotations

import datetime
import json
import re
import urllib.error

import typer

from comfy_cli.error_codes import CLOUD_401_HINT

# Cap on the server error body we surface in ``details.body``. ``base_url`` is
# env-configurable, so a hostile or misbehaving endpoint must not be able to
# OOM the CLI with an unbounded error response.
_MAX_ERROR_BODY_BYTES = 1000
# Cap on the 403 body read for ``insufficient_scope`` detection. A JSON body
# cut at ``_MAX_ERROR_BODY_BYTES`` no longer parses, so detection reads more
# than ``details.body`` shows — but still a bounded amount.
_MAX_SCOPE_BODY_BYTES = 64 * 1024

# A 401 is unambiguously an authentication failure. A 403 is not — it is also
# how the server denies a forbidden resource, a quota, or an already-finished
# job, so pointing the user straight at re-login would be a misleading
# remediation. Send them to the server's own explanation instead.
_UNAUTHORIZED_HINTS = {
    401: CLOUD_401_HINT,
    403: "re-run `comfy cloud login` if your session expired; otherwise check `details.body` — the server may be denying access to this resource",
}


_INSUFFICIENT_SCOPE_MESSAGE = (
    "Your Comfy Cloud login predates a permission change; run `comfy cloud login` to re-authorize"
)
# One piece of a WWW-Authenticate field (RFC 7235 §2.1): an auth-param
# ``name = "quoted"`` / ``name = token``, or else a bare token, which starts a
# new challenge. Quoted values are consumed whole, so the scan never reads
# inside one such as ``error_description``.
_CHALLENGE_PART = re.compile(
    r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+)"
    r'(?P<param>\s*=\s*(?:"(?P<quoted>(?:[^"\\]|\\.)*)"|(?P<token>[^\s,"]*)))?'
)
# The plain-text body the scope middleware writes: ``insufficient_scope`` or
# ``insufficient_scope: <scope>`` and nothing else. Anchored at both ends so a
# body that merely mentions the token in prose is not mistaken for one.
_BODY_SCOPE = re.compile(r"\s*insufficient_scope(?:\s*:\s*(?P<scope>[^\r\n]*?))?\s*\Z")
# Structured fields a JSON error body may carry the error in.
_BODY_SCOPE_FIELDS = ("message", "error", "code", "type")
# ``required_scope`` comes from the server, and ``base_url`` is configurable,
# so bound it and keep only RFC 6749 §3.3 scope-token characters.
_SCOPE_TOKEN = re.compile(r"[\x21\x23-\x5B\x5D-\x7E]+")
_MAX_REQUIRED_SCOPE_CHARS = 200


def _www_authenticate_values(headers) -> list[str]:
    """Every ``WWW-Authenticate`` value as ``str``; ``[]`` on any odd headers object.

    ``headers`` may also be the values themselves (``HTTPError.www_authenticate``).
    """
    if headers is None:
        return []
    if isinstance(headers, (list, tuple)):
        return [v for v in headers if isinstance(v, str) and v]
    try:
        get_all = getattr(headers, "get_all", None)
        values = get_all("WWW-Authenticate") if callable(get_all) else [headers.get("WWW-Authenticate")]
    except Exception:  # noqa: BLE001
        return []
    return [v for v in (values or []) if isinstance(v, str) and v]


def _challenges(value: str) -> list[tuple[str, dict[str, str]]]:
    """Split one ``WWW-Authenticate`` value into ``(scheme, params)`` challenges."""
    challenges: list[tuple[str, dict[str, str]]] = []
    for m in _CHALLENGE_PART.finditer(value):
        if m.group("param") is None:
            challenges.append((m.group(1).lower(), {}))
        elif challenges:
            raw = m.group("quoted")
            param = re.sub(r"\\(.)", r"\1", raw) if raw is not None else m.group("token")
            challenges[-1][1].setdefault(m.group(1).lower(), param)
    return challenges


def _bearer_scope_challenge(values: list[str]) -> tuple[bool, str | None]:
    """Whether a Bearer challenge says ``error=insufficient_scope``, and the ``scope`` that challenge names."""
    for value in values:
        for scheme, params in _challenges(value):
            if scheme == "bearer" and params.get("error") == "insufficient_scope":
                return True, params.get("scope")
    return False, None


def _body_scope_error(body: str) -> tuple[bool, str | None]:
    """Whether the body is an ``insufficient_scope`` error, and the scope it names.

    A JSON body is judged by its structured fields only; a plain body must be
    exactly the documented ``insufficient_scope[: <scope>]`` form.
    """
    candidates = [body]
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        parsed = None
    if isinstance(parsed, dict):
        candidates = [parsed[k] for k in _BODY_SCOPE_FIELDS if isinstance(parsed.get(k), str)]
        nested = parsed.get("error")
        if isinstance(nested, dict):
            candidates += [nested[k] for k in _BODY_SCOPE_FIELDS if isinstance(nested.get(k), str)]
    elif parsed is not None:
        candidates = [parsed] if isinstance(parsed, str) else []
    for text in candidates:
        m = _BODY_SCOPE.match(text)
        if m:
            return True, m.group("scope")
    return False, None


def _clean_scope(scope: str | None) -> str | None:
    if not scope:
        return None
    tokens = _SCOPE_TOKEN.findall(scope)
    if not tokens or " ".join(tokens) != " ".join(scope.split()):
        return None
    cleaned = " ".join(tokens)
    return cleaned if len(cleaned) <= _MAX_REQUIRED_SCOPE_CHARS else None


def insufficient_scope_error(status: int, body: str | None, headers=None, details: dict | None = None) -> dict | None:
    """The envelope fields for a 403 ``insufficient_scope``, or ``None`` for any other response.

    Comfy Cloud answers a token whose grant lacks a route's scope with
    ``403`` + ``WWW-Authenticate: Bearer error="insufficient_scope", scope="…"``
    (RFC 6750 §3.1) and an ``insufficient_scope: <scope>`` body. Refreshing
    cannot widen a grant, so the only fix is a new authorize flow — the
    envelope says so instead of the generic 403 hint. It never opens a
    browser: the caller may be non-interactive.
    """
    if status != 403:
        return None
    header_hit, header_scope = _bearer_scope_challenge(_www_authenticate_values(headers))
    body_hit, body_scope = _body_scope_error(body if isinstance(body, str) else "")
    if not header_hit and not body_hit:
        return None
    out_details = {**(details or {}), "status": 403, "reason": "insufficient_scope"}
    required_scope = _clean_scope(header_scope) or _clean_scope(body_scope)
    if required_scope:
        out_details["required_scope"] = required_scope
    return {
        "code": "cloud_unauthorized",
        "message": _INSUFFICIENT_SCOPE_MESSAGE,
        "hint": (
            "run `comfy cloud login` to re-authorize; refreshing the existing session cannot add the permission."
            " If you set COMFY_CLOUD_SCOPES or the `cloud_scopes` config, add the required scope to it first"
        ),
        "details": out_details,
    }


def _read_error_body(e: urllib.error.HTTPError) -> str:
    """Best-effort read of a bounded slice of the server's error body.

    A read that raises (reset or truncated stream) must not pre-empt the
    structured envelope this module exists to emit, so failures degrade to an
    empty body rather than escaping as an unhandled traceback.
    """
    try:
        return (e.read(_MAX_ERROR_BODY_BYTES) or b"").decode("utf-8", "replace")
    except Exception:
        return ""


def read_unauthorized_body(e: urllib.error.HTTPError) -> tuple[str, str]:
    """``(detection_body, display_body)`` for a 401/403, from one bounded read.

    Scope detection gets up to ``_MAX_SCOPE_BODY_BYTES`` so a structured
    ``insufficient_scope`` field past the display cap is still seen; only the
    ``details.body`` slice is capped at ``_MAX_ERROR_BODY_BYTES``. Read
    failures degrade to empty bodies, as in ``_read_error_body``.
    """
    try:
        raw = e.read(_MAX_SCOPE_BODY_BYTES) or b""
    except Exception:
        raw = b""
    return raw.decode("utf-8", "replace"), raw[:_MAX_ERROR_BODY_BYTES].decode("utf-8", "replace")


def retry_after_from_headers(headers) -> float | None:
    """The server's ``Retry-After`` (delta-seconds) from a urllib error's headers."""
    from comfy_cli.comfy_client import _parse_retry_after

    return _parse_retry_after(headers)


# How a 429 hint ends when the caller has nothing more specific to say. A 429
# means the server is throttling; it does not by itself prove the request had
# no effect, so a request that creates or changes something is checked before
# it is repeated.
_DEFAULT_RATE_LIMITED_NEXT_STEP = (
    "retry; if the request creates or changes something, check first that it did not already go through"
)


# A plan refusal (free generations used up, subscription required, a partner
# node or model that needs a paid plan) is HTTP 402 with a typed JSON body
# ({"error": {"type": ..., "message": ...}}). Waiting and retrying cannot change
# it, so it is ``cloud_payment_required``, never ``cloud_rate_limited``.
#
# Legacy: the cloud submit endpoint used to send these refusals as 429, telling
# them apart from throttling only by ``error.type``. Until every deployment
# sends 402, a 429 whose type is listed here is still a refusal. QUEUE_LIMIT
# (the workspace's queue is full) and FREE_TIER_UNAVAILABLE (temporarily off)
# are genuine backpressure and stay ``cloud_rate_limited``. Delete this set and
# the 429 branch in ``emit_status_error`` once the server no longer sends them.
_LEGACY_429_PLAN_REFUSAL_TYPES = frozenset(
    {
        "FREE_TIER_EXHAUSTED",
        "FREE_TIER_NOT_ALLOWED",
        "PAYMENT_REQUIRED",
        "CLOUD_SUBSCRIPTION_REQUIRED",
        "PARTNER_NODE_PAYMENT_REQUIRED",
        "MODEL_PAYMENT_REQUIRED",
    }
)


def _typed_error(details: dict) -> tuple[str | None, str | None]:
    """``(error.type, error.message)`` from a JSON error body; ``None`` for whatever is missing or malformed."""
    body = details.get("body")
    if not isinstance(body, str) or not body.strip():
        return None, None
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError, RecursionError):
        return None, None
    if not isinstance(err, dict):
        return None, None
    # A malformed body must degrade, not raise: an unhashable `type` ([] or {})
    # cannot be tested for set membership.
    type_ = err.get("type")
    message = err.get("message")
    return (
        type_ if isinstance(type_, str) and type_ else None,
        message if isinstance(message, str) and message else None,
    )


# ``error.reason`` on a plan refusal whose free allowance needs a Google
# sign-in. Cloud sends it with ``CLOUD_SUBSCRIPTION_REQUIRED`` and the plain
# "a subscription is required" message, so without it the refusal reads as a
# paywall to a free-plan user who only needs to sign in with Google.
GOOGLE_SIGN_IN_REQUIRED = "google_sign_in_required"
_MAX_CAUSE_LEN = 64


def _refusal_cause(details: dict) -> str | None:
    """``error.reason`` from a JSON error body, ``None`` when missing or malformed."""
    body = details.get("body")
    if not isinstance(body, str) or not body.strip():
        return None
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError, RecursionError):
        # RecursionError: a deeply nested body. This runs for every status, so
        # it must not stop the caller's own diagnostic for a 500.
        return None
    if not isinstance(err, dict):
        return None
    cause = err.get("reason")
    # A refusal type is a short token; a longer string is not one and would
    # otherwise reach the envelope unbounded.
    return cause if isinstance(cause, str) and cause and len(cause) <= _MAX_CAUSE_LEN else None


# ``error.reason`` on a hard workspace budget cap (``PAYMENT_REQUIRED``). The
# server's message says only that "a workspace budget has been reached", and a
# plan hint ("needs a plan that allows it") reads as "buy credits or upgrade",
# which does not lift a cap. The body's top-level ``budget.resets_at`` (sent to
# owners and members alike) says when it lifts on its own. Wording follows the
# in-app budget refusal: "budget", "contact a workspace owner", no name from
# ``set_by``, and running jobs finish.
BUDGET_EXCEEDED = "budget_exceeded"
# ``fullmatch``, not ``$``: ``$`` also accepts a trailing newline. The offset is
# range-checked here because ``fromisoformat`` normalizes ``+00:60`` instead of
# rejecting it.
# ``re.ASCII``: ``\d`` would accept other Unicode digits. ``t``/``z`` may be lowercase (RFC 3339).
_RFC3339_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2})(\.\d{1,9})?([Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
    re.ASCII,
)


def _budget_resets_at(details: dict) -> str | None:
    """``budget.resets_at`` from a JSON error body as a UTC ``...Z`` instant, ``None`` unless strict RFC 3339."""
    body = details.get("body")
    if not isinstance(body, str) or not body.strip():
        return None
    try:
        budget = json.loads(body).get("budget")
    except (ValueError, AttributeError, RecursionError):
        return None
    if not isinstance(budget, dict):
        return None
    raw = budget.get("resets_at")
    if not isinstance(raw, str) or len(raw) > 40:
        return None
    m = _RFC3339_RE.fullmatch(raw)
    if not m:
        return None
    offset = "+00:00" if m.group(3) in ("Z", "z") else m.group(3)
    try:
        instant = datetime.datetime.fromisoformat(m.group(1).upper() + offset).astimezone(datetime.timezone.utc)
        # A fraction means the reset is after the whole second: round up so an
        # agent that waits until ``resets_at`` is past the cap.
        if m.group(2) and m.group(2).strip("0."):
            instant += datetime.timedelta(seconds=1)
    except (ValueError, OverflowError):
        return None
    # ``isoformat`` keeps a four-digit year; ``strftime("%Y")`` drops the
    # padding on some platforms, and the published value must match the
    # pattern above.
    return instant.replace(tzinfo=None).isoformat(timespec="seconds") + "Z"


def payment_required_error(
    operation: str,
    status: int,
    reason: str | None,
    server_message: str | None,
    details: dict,
    cause: str | None = None,
    full_body: str | None = None,
) -> dict:
    """The ``cloud_payment_required`` envelope fields for a plan refusal (402, or a legacy typed 429).

    ``cause`` is the body's ``error.reason``. When it is
    :data:`GOOGLE_SIGN_IN_REQUIRED` the hint names the sign-in, because the
    server's own message says only that a subscription is required.
    ``full_body`` is the untruncated response body, read for
    ``budget.resets_at`` because ``run``'s submit cuts ``details.body``.
    """
    label = f"HTTP {status}, {reason}" if reason else f"HTTP {status}"
    out_details = {**details, "status": status}
    if reason:
        out_details["reason"] = reason
    if cause:
        out_details["cause"] = cause
    if cause == BUDGET_EXCEEDED:
        resets_at = _budget_resets_at({"body": full_body if full_body is not None else details.get("body")})
        if resets_at:
            out_details["resets_at"] = resets_at
        hint = (
            "this is a budget set on the workspace, not the credit balance or the plan: adding credits or "
            "upgrading will not lift it, retrying will not help, and nothing was queued. "
            + (f"It resets at {resets_at}. " if resets_at else "")
            + "Tell the user that, and that a workspace owner can raise it sooner"
            + (
                "; jobs already running will finish. Do not resubmit this run unchanged until the budget "
                "resets or is raised"
                if operation == "submit"
                else ""
            )
        )
    elif cause == GOOGLE_SIGN_IN_REQUIRED:
        hint = (
            "this is not throttling, so retrying will not help and nothing was queued: the free allowance needs "
            "a Google sign-in, and this sign-in is not recorded as Google (an older sign-in may not be, even if it "
            "used Google). Tell the user to run `comfy cloud login` and sign in with Google (unset "
            "COMFY_CLOUD_AUTH_TOKEN and COMFY_CLOUD_API_KEY if set, since either outranks a sign-in), or move the "
            "workspace to a paid plan"
        )
    else:
        hint = (
            "this is not throttling, so retrying will not help and nothing was queued: tell the user the "
            "server's message; running this needs a plan that allows it"
        )
    return {
        "code": "cloud_payment_required",
        "message": (
            f"Comfy Cloud refused the {operation} ({label}): {server_message or 'the account plan does not allow this'}"
        ),
        "hint": hint,
        "details": out_details,
    }


def poll_payment_required_error(
    prompt_id: str,
    status: int,
    body: str | None,
    details: dict,
    *,
    cloud_project: str | None = None,
    accepted: bool = True,
) -> dict:
    """The envelope for a plan refusal (402) that arrives while polling an accepted job.

    The submit already returned ``prompt_id``, so ``cloud_payment_required``'s
    "nothing was queued" would be false here, and re-running would queue a
    second job. Its own code, because ADR-AUTOMATION-0003 forbids widening a
    registered code's meaning. Mirrors Cloud MCP, which withholds its "nothing
    was submitted" assurance from any failure at or after dispatch and names
    the task id instead.

    ``cloud_project`` is the project the job was submitted to. Job records do
    not keep it, so the follow-up command names it, as ``run``'s
    ``watch_command`` does; without it the status check could ask another
    project and report ``prompt_not_found``. A body whose ``error.reason`` is
    :data:`GOOGLE_SIGN_IN_REQUIRED` keeps the sign-in guidance of
    :func:`payment_required_error`.

    ``accepted=False`` is a check of an id this machine did not submit (typed by
    the user): the refusal does not prove such a job exists, so the hint names
    the job without claiming it was submitted or forbidding a re-run.
    """
    import shlex

    reason, server_message = _typed_error({"body": body})
    cause = _refusal_cause({"body": body})
    label = f"HTTP {status}, {reason}" if reason else f"HTTP {status}"
    out_details = {**details, "status": status, "prompt_id": prompt_id}
    if reason:
        out_details["reason"] = reason
    if cause:
        out_details["cause"] = cause
    if cloud_project:
        out_details["cloud_project"] = cloud_project
    status_command = f"comfy jobs status {shlex.quote(prompt_id)} --where cloud" + (
        f" --cloud-project {shlex.quote(cloud_project)}" if cloud_project else ""
    )
    if cause == GOOGLE_SIGN_IN_REQUIRED:
        unblock = (
            "the free allowance needs a Google sign-in, and this sign-in is not recorded as Google (an older "
            "sign-in may not be, even if it used Google). Tell the user to run `comfy cloud login` and sign in with "
            "Google (unset COMFY_CLOUD_AUTH_TOKEN and COMFY_CLOUD_API_KEY if set, since either outranks a sign-in), "
            "or move the workspace to a paid plan; then"
        )
    else:
        unblock = "tell the user the server's message, and once the plan allows it"
    return {
        "code": "cloud_poll_payment_required",
        "message": (
            f"Comfy Cloud refused the poll for job {prompt_id} ({label}): "
            f"{server_message or 'the account plan does not allow this'}"
        ),
        "hint": (
            (f"job {prompt_id} was already submitted, so do not re-run it: " if accepted else "")
            + "this is not throttling, so retrying the "
            f"poll will not help; {unblock} check the job with `{status_command}`"
        ),
        "details": out_details,
    }


def free_tier_api_key_error(operation: str, server_message: str | None, details: dict) -> dict:
    """The envelope for a 403 ``FREE_TIER_NOT_ALLOWED``: a FREE-tier account sent an API key.

    Cloud refuses API-key runs on the free tier before its free-allowance gate,
    while a signed-in run on the same account can still use the allowance. The
    caller's generic hint ("check the workflow is valid") would send an agent to
    rewrite a workflow that is fine, so this names the credential instead. An
    env ``COMFY_CLOUD_API_KEY`` outranks a stored sign-in, hence the unset step.
    """
    out_details = {**details, "status": 403, "reason": "FREE_TIER_NOT_ALLOWED"}
    return {
        # Its own code, not ``cloud_payment_required``: that code promises
        # nothing was queued, which a poll-time refusal cannot (ADR-AUTOMATION-0003
        # forbids widening a registered code's meaning).
        "code": "cloud_api_key_not_allowed",
        "message": (
            f"Comfy Cloud refused the {operation} (HTTP 403, FREE_TIER_NOT_ALLOWED): "
            f"{server_message or 'free-tier accounts cannot use an API key'}"
        ),
        "hint": (
            f"Comfy Cloud refused this {operation} because free-tier accounts cannot use an API key, so retrying "
            "will not help: sign in with Google through `comfy cloud login` instead of the key (unset COMFY_CLOUD_API_KEY if it "
            "is set, since it outranks a sign-in) to use the free allowance, or move the workspace to a paid plan"
        ),
        "details": out_details,
    }


def free_tier_refusal(operation: str, status: int, body: str | None, details: dict) -> dict | None:
    """The ``FREE_TIER_NOT_ALLOWED`` envelope for a typed 403, else ``None``.

    One classification for every caller, so ``run``'s poll persists the same
    code in the job record that it renders. Any other 403 stays generic.
    """
    if status != 403:
        return None
    reason, server_message = _typed_error({"body": body})
    if reason != "FREE_TIER_NOT_ALLOWED":
        return None
    return free_tier_api_key_error(operation, server_message, details)


def project_refusal_error(
    status: int,
    body: str | None,
    details: dict,
    *,
    is_cloud: bool,
    redact=None,
    submitted_prompt_id: str | None = None,
) -> dict | None:
    """The ``cloud_project_refused`` envelope fields when a Cloud ``body`` refuses the selected project, else None.

    ``redact`` scrubs the decoded server message (see :func:`comfy_cli.cloud_project.refusal`).
    ``submitted_prompt_id`` names a job known to be accepted in that project, so the
    advice keeps the project instead of dropping it.
    """
    from comfy_cli.cloud_project import get_project_id, refusal

    project_id = get_project_id() if is_cloud else None
    refused = refusal(status, body, redact) if project_id else None
    if refused is None:
        return None
    return cloud_project_refused_error(project_id, *refused, details, submitted_prompt_id=submitted_prompt_id)


def peek_project_refusal(
    e: urllib.error.HTTPError, details: dict, *, is_cloud: bool
) -> tuple[dict | None, urllib.error.HTTPError]:
    """``(cloud_project_refused fields or None, e)`` for a caller that would read ``e`` as its own answer.

    The body is read only while a project is selected and the status can carry a
    project refusal; then the returned error is a copy whose body can still be read.
    """
    import io

    from comfy_cli.cloud_project import _REFUSALS, get_project_id

    if e.code not in _REFUSALS or not (is_cloud and get_project_id()):
        return None, e
    try:
        raw = e.read(_MAX_SCOPE_BODY_BYTES) or b""
    except Exception:  # noqa: BLE001 — a failed read must not pre-empt the caller's envelope
        raw = b""
    fresh = urllib.error.HTTPError(e.url, e.code, e.msg, e.headers, io.BytesIO(raw))
    return project_refusal_error(e.code, raw.decode("utf-8", "replace"), details, is_cloud=True), fresh


_PROJECT_REFUSAL_HINTS = {
    "permission_denied": "your role in the project or in the workspace does not allow this; ask an admin",
    "project_frozen": "the project takes no changes while the workspace's plan does not include Projects",
}


def cloud_project_refused_error(
    project_id: str, reason: str, server_message: str, details: dict, *, submitted_prompt_id: str | None = None
) -> dict:
    """``submitted_prompt_id`` names a job already accepted in this project, which only this project can follow."""
    first = _PROJECT_REFUSAL_HINTS.get(reason, "check the project id and that you are a member of it")
    if submitted_prompt_id:
        import shlex

        second = (
            f"job {submitted_prompt_id} was already submitted in this project, so do not drop the project or re-run; "
            "restore your access to the project, then check the job with "
            f"`comfy jobs status {shlex.quote(submitted_prompt_id)} --where cloud --cloud-project {shlex.quote(project_id)}`"
        )
    else:
        second = (
            "to use the workspace's default project, drop `--cloud-project`, "
            "unset `COMFY_CLOUD_PROJECT_ID` or run `comfy cloud project clear`"
        )
    return dict(
        code="cloud_project_refused",
        message=f"Comfy Cloud refused cloud project {project_id!r} ({reason})"
        + (f": {server_message}" if server_message else ""),
        hint=f"{first}; {second}",
        details={**details, "cloud_project": project_id, "reason": reason},
    )


def cloud_unauthorized_error(details: dict, *, next_step: str | None = None) -> dict:
    """A rejected credential does not establish whether an accepted job failed."""
    return {
        "code": "cloud_unauthorized",
        "message": "Comfy Cloud rejected the credential (HTTP 401)",
        "hint": CLOUD_401_HINT + (f"; then {next_step}" if next_step else ""),
        "details": details,
    }


def emit_status_error(
    renderer,
    *,
    status: int,
    retry_after: float | None,
    operation: str,
    message: str,
    hint: str | None,
    details: dict,
    rate_limited_next_step: str = _DEFAULT_RATE_LIMITED_NEXT_STEP,
    unauthorized_next_step: str | None = None,
    scope_body: str | None = None,
    www_authenticate: tuple[str, ...] | str | None = None,
    is_cloud: bool,
    submitted_prompt_id: str | None = None,
    cloud_project: str | None = None,
    submission_known: bool = True,
    classify_auth: bool = False,
) -> None:
    """Emit the envelope for a cloud HTTP status that has no caller-specific code.

    A 402 is a plan refusal: it gets the non-retryable
    ``cloud_payment_required`` with the server's message and ``error.type``. So
    does a 429 whose type is a legacy plan refusal
    (``_LEGACY_429_PLAN_REFUSAL_TYPES``). Any other 429 is throttling, which
    says nothing about whether the request is valid, so the generic ``cloud_http_error`` (whose callers' hints say "check the
    workflow is valid", "check `details.body`") would send an agent off to
    rewrite a request that may be fine. It gets ``cloud_rate_limited`` and a
    wait-then-next-step hint instead, with the server's ``Retry-After`` in
    ``details.retry_after`` when it sent one. Every other status keeps the
    caller's ``cloud_http_error`` envelope unless ``classify_auth`` opts into
    sign-in guidance for otherwise unclassified 401 and 403 responses.
    ``rate_limited_next_step`` finishes the 429 hint for a caller that knows
    more (``run``'s submit: check the job list before re-running; its poll: the
    job exists, so follow it rather than re-running).
    A cloud 401 is a rejected credential whatever the request: it gets
    ``cloud_unauthorized`` with a credential hint, finished by
    ``unauthorized_next_step`` when the caller has a follow-up worth keeping.
    ``scope_body`` / ``www_authenticate`` let a caller whose ``details`` omit
    the body (``run``'s poll) still have a 403 ``insufficient_scope`` detected.
    ``submitted_prompt_id`` marks a poll of an accepted job: a 402 there gets
    ``cloud_poll_payment_required``, which names the job instead of promising
    nothing was queued, and ``cloud_project`` (the project the job was
    submitted to, if any) keeps its follow-up command asking that project.
    ``submission_known=False`` says that id was typed rather than submitted
    here, so the 402 hint does not claim the job was accepted.
    """
    project_error = project_refusal_error(
        status,
        scope_body if scope_body is not None else details.get("body"),
        details,
        is_cloud=is_cloud,
        submitted_prompt_id=submitted_prompt_id if submission_known else None,
    )
    if project_error is not None:
        renderer.error(**project_error)
        return
    scope_error = insufficient_scope_error(
        status,
        scope_body if scope_body is not None else details.get("body"),
        (www_authenticate,) if isinstance(www_authenticate, str) else www_authenticate,
        details=details,
    )
    if scope_error is not None:
        renderer.error(**scope_error)
        return
    if status == 401 and is_cloud:
        # A 401 says nothing about the request, only the credential. Routed to
        # the generic envelope it carried the caller's request hint ("check the
        # workflow is valid and the cloud server has the required nodes"), so a
        # wrong or revoked API key sent an agent off to edit a valid workflow.
        # ``Unauthenticated`` only covers a missing credential or a dead OAuth
        # refresh; a rejected API key arrives here.
        renderer.error(**cloud_unauthorized_error(details, next_step=unauthorized_next_step))
        return
    # Read from the whole body, like the scope check: ``run``'s poll carries it
    # only in ``scope_body`` and its submit truncates ``details.body``.
    cause = _refusal_cause({"body": scope_body if scope_body is not None else details.get("body")})
    if status == 402:
        if submitted_prompt_id:
            envelope = poll_payment_required_error(
                submitted_prompt_id,
                402,
                scope_body if scope_body is not None else details.get("body"),
                details,
                cloud_project=cloud_project,
                accepted=submission_known,
            )
            if not submission_known:
                # ``cloud_poll_payment_required`` is registered as "the job was
                # queued"; a refused read of a typed id does not establish that.
                envelope["code"] = "cloud_http_error"
            renderer.error(**envelope)
            return
        renderer.error(
            **payment_required_error(
                operation,
                402,
                *_typed_error({"body": scope_body} if scope_body is not None else details),
                details,
                cause,
                full_body=scope_body,
            )
        )
        return
    if status == 403:
        # Same body source as the scope check: ``run``'s poll puts the body only
        # in ``scope_body``, and its submit truncates ``details.body``.
        free_tier = free_tier_refusal(
            operation, status, scope_body if scope_body is not None else details.get("body"), details
        )
        if free_tier is not None:
            renderer.error(**free_tier)
            return
    if classify_auth and status in _UNAUTHORIZED_HINTS:
        renderer.error(code="cloud_unauthorized", message=message, hint=_UNAUTHORIZED_HINTS[status], details=details)
        return
    if status != 429:
        renderer.error(code="cloud_http_error", message=message, hint=hint, details=details)
        return
    reason, server_message = _typed_error({"body": scope_body} if scope_body is not None else details)
    if reason in _LEGACY_429_PLAN_REFUSAL_TYPES:
        renderer.error(
            **payment_required_error(operation, 429, reason, server_message, details, cause, full_body=scope_body)
        )
        return
    renderer.error(
        **rate_limited_error(
            operation,
            retry_after,
            details,
            next_step=rate_limited_next_step,
            reason=reason,
            server_message=server_message,
        )
    )


# A longer Retry-After is shown as "later", not as a number of seconds.
_MAX_SHOWN_RETRY_AFTER_SECONDS = 3600
# Cloud's workspace queue cap (``/api/prompt``; ``/api/v2/jobs`` relabels it).
# Cloud returns it before creating the job, so nothing was queued.
_QUEUE_FULL_TYPES = frozenset({"QUEUE_LIMIT", "QUEUE_FULL"})


def rate_limited_error(
    operation: str,
    retry_after: float | None,
    details: dict,
    *,
    next_step: str = _DEFAULT_RATE_LIMITED_NEXT_STEP,
    reason: str | None = None,
    server_message: str | None = None,
) -> dict:
    """The ``cloud_rate_limited`` envelope fields (``code``/``message``/``hint``/``details``).

    ``reason`` / ``server_message`` are the body's ``error.type`` and
    ``error.message``. The message carries Cloud's own reason, so a full queue
    and a billing outage no longer read the same. A ``QUEUE_LIMIT`` refusal is
    returned before the job is created, so its hint says nothing was queued.

    Shared by :func:`emit_status_error` and callers that record the error
    rather than render it (the job state file), so both carry the same shape:
    ``details.status`` is 429 and ``details.retry_after`` holds the server's
    ``Retry-After`` when it sent one.
    """
    rate_details = {**details, "status": 429}
    if reason:
        rate_details["reason"] = reason
    if retry_after is not None:
        rate_details["retry_after"] = int(retry_after) if float(retry_after).is_integer() else retry_after
        if float(retry_after) > _MAX_SHOWN_RETRY_AFTER_SECONDS:
            # A far-future HTTP-date parsed as "wait 340818619s" is not advice.
            wait = "wait and retry later (the server's `details.retry_after` is unusually long)"
        else:
            wait = f"wait {rate_details['retry_after']}s (`details.retry_after`)"
    else:
        wait = "wait a few seconds"
    if reason and reason.upper() in _QUEUE_FULL_TYPES:
        next_step = (
            "re-run. Nothing was queued: the workspace's queue is full, so cancel or wait for "
            "queued jobs (`comfy jobs ls --where cloud`)"
        )
    shown = server_message.strip()[:300] if isinstance(server_message, str) and server_message.strip() else ""
    return {
        "code": "cloud_rate_limited",
        "message": f"Comfy Cloud rate-limited the {operation} request (HTTP 429): {shown or 'too many requests'}",
        "hint": f"{wait}, then {next_step}",
        "details": rate_details,
    }


def handle_cloud_http_error(
    renderer,
    e: Exception,
    *,
    operation: str,
    not_found_code: str,
    not_found_message: str,
    not_found_hint: str,
    id_label: str,
    resource_id: str | None = None,
    not_found_details: dict | None = None,
    extra_details: dict | None = None,
    is_cloud: bool,
) -> typer.Exit:
    """Map a cloud HTTP/URL failure to a structured error envelope.

    Emits the error via ``renderer.error`` and returns a ``typer.Exit`` for the
    caller to ``raise ... from e`` so the original traceback is preserved.

    Args:
        operation: short verb naming what failed (``"get"``, ``"cancel"``, …);
            used in messages and detail payloads.
        not_found_code / not_found_message / not_found_hint: the 404 envelope,
            which differs per caller (``workflow_not_found`` vs
            ``prompt_not_found``).
        id_label: detail key for ``resource_id`` (``"workflow_id"`` /
            ``"prompt_id"``).
        resource_id: the id being operated on, or ``None`` for id-less
            operations (e.g. ``list``).
        not_found_details: extra ``details`` keys for the 404 envelope only.
        extra_details: extra ``details`` keys merged into every error branch.
        is_cloud: False for a local target, whose errors are never project refusals.
    """
    id_detail = {**(extra_details or {}), id_label: resource_id}
    project_error = None
    if isinstance(e, urllib.error.HTTPError):
        project_error, e = peek_project_refusal(
            e, {"status": e.code, "operation": operation, **id_detail}, is_cloud=is_cloud
        )
    if project_error is not None:
        renderer.error(**project_error)
    elif isinstance(e, urllib.error.HTTPError):
        if e.code == 404:
            renderer.error(
                code=not_found_code,
                message=not_found_message,
                hint=not_found_hint,
                details={**id_detail, "operation": operation, **(not_found_details or {})},
            )
        elif e.code in (401, 403):
            scope_body, body = read_unauthorized_body(e)
            details = {"status": e.code, "body": body, "operation": operation, **id_detail}
            scope_error = insufficient_scope_error(e.code, scope_body, getattr(e, "headers", None), details=details)
            if scope_error is not None:
                renderer.error(**scope_error)
            else:
                renderer.error(
                    code="cloud_unauthorized",
                    message=f"HTTP {e.code} during {operation}",
                    hint=_UNAUTHORIZED_HINTS[e.code],
                    details=details,
                )
        else:
            emit_status_error(
                renderer,
                status=e.code,
                retry_after=retry_after_from_headers(getattr(e, "headers", None)),
                operation=operation,
                message=f"HTTP {e.code} during {operation}",
                hint="check `details.body` for the server's message",
                details={"status": e.code, "body": _read_error_body(e), "operation": operation, **id_detail},
                is_cloud=is_cloud,
            )
    else:
        renderer.error(
            code="cloud_http_error",
            message=f"{operation} failed: {e}",
            hint="check network / `comfy cloud whoami`",
            details={"operation": operation, **id_detail} if extra_details else None,
        )
    return typer.Exit(code=1)
