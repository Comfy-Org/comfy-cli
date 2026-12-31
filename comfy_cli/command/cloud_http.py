"""Shared cloud-HTTP helpers used by ``comfy workflow``'s cloud-saved-workflow
subcommands (and by other commands that talk to Comfy Cloud's ``/api/*``
surface, e.g. ``comfy assets library``).

Extracted verbatim from ``comfy_cli/command/workflow.py`` so call sites in
multiple command modules can share one implementation instead of importing
underscore-prefixed privates across module boundaries.
"""

from __future__ import annotations

import functools
import json

import typer

# The most of a response body ``http_request`` reads.
_MAX_BODY_BYTES = 64 * 1024 * 1024


def deployment_workspace(decision, renderer, *, command: str):
    """Use the authenticated workspace that resolved the deployment, never a local fallback."""
    import http.client

    from comfy_cli import where
    from comfy_cli.cloud_own_models import deployment_store_target
    from comfy_cli.deploy_api_errors import DeployAPIError
    from comfy_cli.deployment_target import load_context

    renderer.where = None
    context = load_context(decision, renderer=renderer, command=command)
    receipt = where.attach_deployment_target_fields(
        renderer.deployment_receipt, decision=decision, catalog_result=context.catalog
    )
    try:
        target = deployment_store_target(context.deployment_id, context.endpoint_origin)
        # A sign-in may have changed while the deployment was being resolved.
        if (
            not (target.api_key or target.auth_token)
            or (target.api_key or target.auth_token) != context.token.current()
        ):
            raise DeployAPIError(
                "deploy_forbidden",
                "The Cloud credential changed during deployment lookup. Retry with the same account.",
            )

        def identity(*parts):
            _, body = http_request(target.url(*parts), target, strict_json=True, follow_redirects=False)
            value = body.get("id") if isinstance(body, dict) else None
            if not isinstance(value, str) or not value.strip():
                raise DeployAPIError("deploy_server_error", "Cloud did not identify the account or workspace.")
            return value

        workspace_id = identity("workspaces", "current")
        dep = context.catalog.deployment
        expected = dep.get("workspaceId") or dep.get("workspace_id")
        if expected and expected != workspace_id:
            raise DeployAPIError("deploy_forbidden", "This deployment belongs to another workspace.")
        account_id = identity("user")
    except DeployAPIError as exc:
        where.emit_deployment_preflight_error(
            renderer, exc, decision=decision, command=command, catalog_result=context.catalog
        )
        raise typer.Exit(1) from exc
    except (OSError, http.client.HTTPException, ResponseUnparseable) as exc:
        status = getattr(exc, "code", None)
        renderer.error(
            code="deploy_forbidden" if status == 403 else "cloud_http_error",
            message="Could not verify the deployment workspace and Cloud account.",
            details={"status": status},
        )
        raise typer.Exit(1) from exc
    receipt.update(workspace_id=workspace_id, account_id=account_id)
    if renderer.is_pretty():
        from comfy_cli.output.sanitize import sanitize_markup

        renderer.info(f"Workspace {sanitize_markup(workspace_id)} · Cloud account {sanitize_markup(account_id)}")
    return target


def cloud_target_or_local_error(where: str | None, renderer, *, command: str = ""):
    """Resolve a cloud or deployment workspace Target, or ``cloud_only_command`` for local."""
    from comfy_cli import where as where_module
    from comfy_cli.target import resolve_target

    decision = where_module.resolve_default_or_exit(where, command=command, supported=("cloud",))
    if decision.is_deployment:
        return deployment_workspace(decision, renderer, command=command)
    target = resolve_target(where=decision.raw)
    if not target.is_cloud:
        renderer.error(
            code="cloud_only_command",
            message="This command requires Comfy Cloud; there is no local equivalent.",
            hint="sign in with `comfy cloud login` and re-run with `--where cloud`",
        )
        raise typer.Exit(code=1)
    return target


def _authed_request(
    url: str, target, *, method: str = "GET", data: bytes | None = None, content_type: str | None = None
):
    """Build an authenticated urllib Request. The return type is annotated
    loosely to keep urllib out of the module's top-level imports."""
    import urllib.request

    from comfy_cli.http import USAGE_SOURCE_HEADERS, target_auth_headers

    req = urllib.request.Request(url, data=data, method=method, headers=USAGE_SOURCE_HEADERS)
    # Unredirected: urllib copies only ``req.headers`` onto a followed redirect;
    # ``_SameOriginRedirectHandler`` puts them back only on a same-origin hop.
    for name, value in target_auth_headers(target).items():
        req.add_unredirected_header(name, value)
    if content_type:
        req.add_header("Content-Type", content_type)
    return req


_REDIRECT_LIMIT = 5
_AUTH_HEADER_NAMES = frozenset({"authorization", "x-api-key", "x-comfy-project-id"})


@functools.cache
def _follow_opener():
    """An http(s)-only opener whose redirects keep auth and the cloud project only within the origin."""
    import urllib.request

    from comfy_cli.http import build_http_only_opener, same_origin

    class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
        max_redirections = _REDIRECT_LIMIT

        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new_req is not None and same_origin(newurl, req.full_url):
                for name, value in req.unredirected_hdrs.items():
                    if name.lower() in _AUTH_HEADER_NAMES:
                        new_req.add_unredirected_header(name, value)
            return new_req

    return build_http_only_opener(_SameOriginRedirectHandler())


class ResponseUnparseable(Exception):
    """A non-empty response body that was not valid JSON.

    Only raised when a caller opts in via ``http_request(..., strict_json=True)``;
    otherwise a decode failure keeps collapsing to ``None`` as it always has.
    """


def http_request(
    url: str,
    target,
    *,
    method: str = "GET",
    body: dict | None = None,
    timeout: float = 30.0,
    strict_json: bool = False,
    follow_redirects: bool = True,
) -> tuple[int, dict | None]:
    """Authed HTTP call returning (status, parsed_json_or_none). Raises
    urllib errors verbatim so callers can surface the right error code.

    An *empty* body is reported as ``None``. A *non-empty* body that fails to
    decode is reported as ``None`` too, unless ``strict_json`` is set — then it
    raises ``ResponseUnparseable``. The two are different answers ("nothing to
    say" vs. "a malformed answer"), and a listing caller that conflates them
    reports a proxy or captive-portal error page as a successful empty listing.

    A connection that closes before the body it declared has arrived raises
    ``http.client.IncompleteRead``, never a decode failure: the answer was cut
    off in transit, not malformed, and a retry may get all of it.

    A body longer than ``_MAX_BODY_BYTES``, chunked or not, is never parsed; it
    gets the decode-failure outcome, since the bytes read are not the whole answer.

    The default opener follows a redirect, keeping the credential and the cloud
    project header only while it stays on the same scheme, host and port.
    ``follow_redirects=False`` sends the request through the shared no-redirect
    opener instead: a 30x raises ``HTTPError``, and a credential goes only to an
    https or loopback URL.
    """
    import http.client

    data = json.dumps(body).encode("utf-8") if body is not None else None
    ct = "application/json" if data is not None else None
    req = _authed_request(url, target, method=method, data=data, content_type=ct)
    if follow_redirects:
        opener = _follow_opener().open
    else:
        from comfy_cli.http import assert_safe_url, no_redirect_urlopen

        if target.api_key or target.auth_token:
            assert_safe_url(url)
        opener = no_redirect_urlopen
    with opener(req, timeout=timeout) as resp:
        status = resp.status
        # One byte past the cap tells a body longer than the cap apart from one
        # exactly the cap, with or without a Content-Length.
        raw = resp.read(_MAX_BODY_BYTES + 1)
        # A chunked body cut short raises IncompleteRead inside `read`, but a
        # bounded read of a Content-Length body returns whatever arrived;
        # http.client still counts the declared bytes that did not (`length`).
        unread = getattr(resp, "length", None)
    over_cap = len(raw) > _MAX_BODY_BYTES
    if isinstance(unread, int) and unread > 0 and not over_cap:
        raise http.client.IncompleteRead(raw, unread)
    # `.strip()` so a whitespace-only body counts as empty rather than as a
    # decode failure: identical to the old behaviour on the default path (it
    # collapsed to `None` either way), but it keeps `strict_json` from calling a
    # server that answers `b"\n"` malformed.
    if not over_cap and not raw.strip():
        return status, None
    try:
        if over_cap:
            # The body runs past the cap: the prefix may happen to be valid
            # JSON, but it is not the answer.
            raise ValueError(f"response body larger than {_MAX_BODY_BYTES} bytes")
        return status, json.loads(raw)
    except (ValueError, RecursionError) as e:
        # Catch the ``ValueError`` BASE, not ``JSONDecodeError``: handed raw bytes,
        # ``json.loads`` rejects a malformed body with three different exceptions and
        # only one of them is a ``JSONDecodeError``. Non-UTF-8 bytes (``b"\xff"``, a
        # binary error page) raise ``UnicodeDecodeError``; a JSON integer past
        # CPython's 4300-digit int/str limit raises a bare ``ValueError``; both
        # subclass ``ValueError``. Pathologically nested input raises
        # ``RecursionError``, which does not — the 64 MiB read permits deep nesting.
        # Narrowing to ``JSONDecodeError`` let those escape past ``strict_json`` and
        # past every call site's ``except``, crashing the CLI with a raw traceback
        # for exactly the malformed response this helper exists to classify. Same
        # reasoning, and the same catch, as the sibling helper in ``workflow.py``.
        if strict_json:
            raise ResponseUnparseable(f"non-JSON response body from {url}") from e
        return status, None


def handle_cloud_http_error(
    renderer, e, *, operation: str, is_cloud: bool, workflow_id: str | None = None
) -> typer.Exit:
    """Map HTTP failures to envelope codes. Returns an Exit to ``raise from``."""
    import http.client
    import urllib.error

    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            from comfy_cli.command._cloud_errors import read_unauthorized_body

            # Detection sees more of the body than the capped `details.body`.
            # read_unauthorized_body already degrades a dropped connection to empty bodies.
            scope_body, body = read_unauthorized_body(e)
        else:
            # Best effort: a server that drops the connection partway through its
            # error body must not keep the status from being classified.
            from comfy_cli.command._cloud_errors import _MAX_SCOPE_BODY_BYTES

            try:
                raw = e.read(_MAX_SCOPE_BODY_BYTES) or b""
            except (http.client.HTTPException, OSError):
                raw = b""
            scope_body, body = raw.decode("utf-8", "replace"), raw[:1000].decode("utf-8", "replace")
        from comfy_cli.command._cloud_errors import project_refusal_error

        project_error = project_refusal_error(
            e.code,
            scope_body,
            {"status": e.code, "operation": operation},
            is_cloud=is_cloud,
        )
        if project_error is not None:
            renderer.error(**project_error)
        elif e.code == 404:
            renderer.error(
                code="workflow_not_found",
                message=f"no saved workflow with id {workflow_id!r}"
                if workflow_id
                else f"workflow not found ({operation})",
                hint="list available workflows via `comfy --json workflow list`",
                details={"workflow_id": workflow_id, "operation": operation},
            )
        elif e.code in (401, 403):
            from comfy_cli.command._cloud_errors import insufficient_scope_error

            scope_error = insufficient_scope_error(
                e.code, scope_body, getattr(e, "headers", None), details={"operation": operation, "body": body}
            )
            if scope_error is not None:
                renderer.error(**scope_error)
            else:
                from comfy_cli.error_codes import CLOUD_401_HINT

                renderer.error(
                    code="cloud_unauthorized",
                    message=f"HTTP {e.code} during {operation}",
                    hint=CLOUD_401_HINT if e.code == 401 else "re-run `comfy cloud login`",
                    details={"status": e.code},
                )
        else:
            from comfy_cli.command._cloud_errors import emit_status_error, retry_after_from_headers

            emit_status_error(
                renderer,
                status=e.code,
                retry_after=retry_after_from_headers(getattr(e, "headers", None)),
                operation=operation,
                message=f"HTTP {e.code} during {operation}",
                hint="check `details.body` for the server's message",
                details={"status": e.code, "body": body, "operation": operation},
                is_cloud=is_cloud,
            )
    else:
        renderer.error(
            code="cloud_http_error",
            message=f"{operation} failed: {e}",
            hint="check network / `comfy cloud whoami`",
        )
    return typer.Exit(code=1)
