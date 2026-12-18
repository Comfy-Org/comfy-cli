"""A client for Asset Manager's admin API: Comfy's storage daemon credentials, storage locations and their grants.

It sends only a person's Cloud token, never a workspace API key, which Asset Manager refuses.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.parse
from dataclasses import replace
from typing import Final

from comfy_cli import credentials
from comfy_cli.http import (
    ResponseTooLarge,
    assert_safe_url,
    read_capped,
    request_json,
    tls_trust_hint,
    tls_verification_failed,
)
from comfy_cli.target import Target

DEFAULT_ASSET_MANAGER_URL: Final = "https://platformapi.comfy.org/asset-manager"
ASSET_MANAGER_URL_ENV: Final = "COMFY_ASSET_MANAGER_URL"
_CREDENTIALS_PATH: Final = "storage-daemon-credentials"
_LOCATIONS_PATH: Final = "storage-locations"
_GRANTS_PATH: Final = "storage-location-grants"
_MAX_JSON: Final = 5 * 1024 * 1024
#: The one storage service Asset Manager registers a bucket of.
_REGISTER_PROVIDER: Final = "gcs"
#: The most rows one page may hold, each list route's own cap.
_PAGE_SIZE: Final = 100
#: A test's answer waits up to 30 seconds for a storage daemon's result, and
#: Asset Manager's admin write timeout is 50 seconds, so the default 30-second
#: read would give up before Asset Manager's own `storage_location_unavailable`.
TEST_READ_TIMEOUT: Final = 60.0
#: Ceiling on pages one listing walks, the deploy client's: a server that
#: always answers with a fresh page token would otherwise spin forever.
MAX_PAGES: Final = 1000

# Asset Manager's refusal statuses, mapped to this CLI's registered codes. Each
# call first maps the (status, Asset Manager code) pairs its route defines, each
# to a code and, where the route alone needs one, a hint; a 404 none of them
# names means the URL serves no such route, Asset Manager's or not.
_STATUS_CODES: Final = {
    400: {"code": "storage_bad_request"},
    401: {"code": "storage_not_signed_in"},
    403: {"code": "storage_not_permitted"},
    503: {"code": "storage_unavailable"},
}
_CREDENTIAL_REFUSALS: Final = {(404, "missing"): {"code": "storage_credential_not_found"}}
_LOCATION_REFUSALS: Final = {(404, "missing"): {"code": "storage_location_not_found"}}
_LOCATION_REGISTER_REFUSALS: Final = {
    (400, "invalid_request"): {"code": "storage_invalid_location"},
    (409, "id_taken"): {"code": "storage_location_id_taken"},
}
_LOCATION_REMOVE_REFUSALS: Final = {**_LOCATION_REFUSALS, (409, "in_use"): {"code": "storage_location_in_use"}}
_LOCATION_TEST_REFUSALS: Final = {
    **_LOCATION_REFUSALS,
    (404, "storage_location_removed"): {"code": "storage_location_removed"},
    (503, "storage_location_unavailable"): {"code": "storage_location_unavailable"},
}
# A grant route refuses with 403 only a token from another client: it answers a person on neither side 404.
_GRANT_NOT_THROUGH_CLI: Final = {
    (403, "not_permitted"): {
        "code": "storage_not_permitted",
        "hint": "if COMFY_CLOUD_AUTH_TOKEN is set, replace or unset it, since it is sent first; otherwise sign in "
        "with `comfy cloud login`",
    }
}
_GRANT_OFFER_REFUSALS: Final = {
    **_GRANT_NOT_THROUGH_CLI,
    (400, "invalid_scope"): {"code": "storage_invalid_scope"},
    (404, "missing"): {
        "code": "storage_location_not_found",
        "hint": "check the id with `comfy storage location ls`; a person who is not one of Comfy's admins gets this "
        "answer for every id, so check that you signed in as one",
    },
    (409, "implicit_grant"): {"code": "storage_implicit_grant"},
}
_GRANT_REFUSALS: Final = {**_GRANT_NOT_THROUGH_CLI, (404, "missing"): {"code": "storage_grant_not_found"}}
_GRANT_ACCEPT_REFUSALS: Final = {
    **_GRANT_NOT_THROUGH_CLI,
    # Only the person a grant is to may accept it: Asset Manager answers Comfy's side 404 too.
    (404, "missing"): {
        "code": "storage_grant_not_found",
        "hint": "check the id `comfy storage grant offer` printed, and that you signed in as the person the grant "
        "is to, in the workspace its scope names; anyone else gets this answer for this grant, the admin who "
        "offered it to another person included",
    },
    (409, "revoked"): {"code": "storage_grant_revoked"},
}
_ENDPOINT_NOT_FOUND: Final = {"code": "storage_endpoint_not_found"}
_SERVER_ERROR: Final = {"code": "storage_server_error"}


class StorageAPIError(Exception):
    """A storage admin call that failed, with the code its command renders.

    ``details`` holds the operation, the HTTP status and Asset Manager's own
    refusal code where it sent one; ``hint`` is set only where this failure
    needs a step the registered code's hint does not give.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict | None = None,
        hint: str | None = None,
    ) -> None:
        self.code = code
        self.details = details or {}
        self.hint = hint
        super().__init__(message)


def _not_signed_in() -> StorageAPIError:
    return StorageAPIError(
        code="storage_not_signed_in",
        message="not signed in: run `comfy cloud login` or set COMFY_CLOUD_AUTH_TOKEN; a workspace API key is not accepted",
    )


def _resolved_base_url() -> tuple[str, str]:
    override = os.getenv(ASSET_MANAGER_URL_ENV)
    if override:
        return override.rstrip("/"), ASSET_MANAGER_URL_ENV
    return DEFAULT_ASSET_MANAGER_URL, "the default"


def _checked_base_url() -> str:
    url, source = _resolved_base_url()
    try:
        assert_safe_url(url)
    except ValueError as error:
        raise StorageAPIError(
            code="storage_insecure_url",
            message=f"refusing to send credentials to non-https, non-loopback URL: {url} (from {source})",
            details={"url": url, "source": source},
        ) from error
    return url


def _error_body(error: urllib.error.HTTPError, url: str) -> tuple[str | None, str | None, dict]:
    """Asset Manager's ``{code, message}`` and the body's other fields, or Nones for a body that is not one."""
    try:
        raw = read_capped(error, url, max_bytes=_MAX_JSON)
    except (OSError, http.client.HTTPException, ResponseTooLarge):
        return None, None, {}
    try:
        parsed = json.loads(raw) if raw else None
    # Any ValueError: json.loads also raises a plain one, e.g. for an integer past the digit limit.
    except (ValueError, RecursionError):
        return None, None, {}
    if not isinstance(parsed, dict):
        return None, None, {}
    code, message = parsed.get("code"), parsed.get("message")
    rest = {key: value for key, value in parsed.items() if key not in ("code", "message")}
    return (code if isinstance(code, str) else None, message if isinstance(message, str) else None, rest)


def _http_error(
    operation: str, error: urllib.error.HTTPError, url: str, refusals: dict[tuple[int, str], dict]
) -> StorageAPIError:
    server_code, server_message, rest = _error_body(error, url)
    status = error.code
    mapped = refusals.get((status, server_code)) if server_code is not None else None
    hint = None
    if mapped is not None:
        code, hint = mapped["code"], mapped.get("hint")
    elif status == 404:
        code = _ENDPOINT_NOT_FOUND["code"]
    else:
        code = _STATUS_CODES.get(status, _SERVER_ERROR)["code"]
    message = server_message or f"Asset Manager answered HTTP {status} {error.reason or ''}".rstrip()
    if code == _ENDPOINT_NOT_FOUND["code"] and not server_message:
        where = url.split("?", 1)[0]
        message = f"{where} answered 404 naming nothing Asset Manager holds, so its admin API is not served there"
    details: dict = {"operation": operation, "status": status}
    if server_code is not None:
        details["server_code"] = server_code
    for key, value in rest.items():
        details.setdefault(key, value)
    return StorageAPIError(code, message, details=details, hint=hint)


def _transport_error(operation: str, error: TimeoutError | urllib.error.URLError) -> StorageAPIError:
    if tls_verification_failed(error):
        return StorageAPIError(
            code="tls_verify_failed",
            message=f"TLS certificate verification failed: {error}",
            details={"operation": operation},
            hint=tls_trust_hint(),
        )
    return StorageAPIError(code="storage_server_error", message=str(error), details={"operation": operation})


def _shape_error(operation: str, what: str) -> StorageAPIError:
    return StorageAPIError(
        code="storage_server_error", message=f"Asset Manager's answer {what}", details={"operation": operation}
    )


def _location_faults(value: object) -> list[str]:
    """The fields a storage location's schema requires that the answer lacks or holds as the wrong type."""
    if not isinstance(value, dict):
        return ["the storage location itself"]
    faults = [
        key
        for key in ("storage_location_id", "provider", "bucket", "prefix", "state", "created_at")
        if not isinstance(value.get(key), str)
    ]
    if "storage_location_id" not in faults and not value["storage_location_id"]:
        faults.append("storage_location_id")
    if not isinstance(value.get("principal", ""), str):
        faults.append("principal")
    return faults


def _shown_location_faults(value: object) -> list[str]:
    """`_location_faults`, plus a binding lacking its member or role, for the one-location answers that print it."""
    faults = _location_faults(value)
    if isinstance(value, dict) and "binding" in value and not _is_binding(value["binding"]):
        faults.append("binding")
    return faults


def _is_binding(value: object) -> bool:
    return isinstance(value, dict) and all(isinstance(value.get(key), str) and value[key] for key in ("member", "role"))


def _test_result_faults(value: object) -> list[str]:
    """The fields a test's answer requires that it lacks or holds as the wrong type."""
    if not isinstance(value, dict):
        return ["the test result itself"]
    faults = []
    if not isinstance(value.get("outcome"), str) or not value["outcome"]:
        faults.append("outcome")
    warnings = value.get("warnings")
    if not isinstance(warnings, list) or not all(isinstance(warning, str) for warning in warnings):
        faults.append("warnings")
    faults += [key for key in ("state",) if not isinstance(value.get(key), str)]
    faults += [key for key in ("failed_step", "error") if not isinstance(value.get(key, ""), str)]
    return faults


def _grant_faults(value: object) -> list[str]:
    """The fields a grant's schema requires that the answer lacks or holds as the wrong type."""
    if not isinstance(value, dict):
        return ["the grant itself"]
    faults = [
        key
        for key in ("grant_id", "storage_location_id", "scope", "state", "created_at")
        if not isinstance(value.get(key), str) or not value[key]
    ]
    faults += [key for key in ("accepted_at", "revoked_at") if not isinstance(value.get(key, ""), str)]
    return faults


def _fields_error(operation: str, faults: list[str]) -> StorageAPIError:
    return _shape_error(operation, f"has these fields missing or of the wrong type: {', '.join(faults)}")


def check_credential_id(credential_id: str) -> None:
    """Refuse an id Asset Manager never issues: an empty one, or one with a dot, such as a pasted secret."""
    if not credential_id.strip() or "." in credential_id:
        raise StorageAPIError(
            code="storage_invalid_credential_id",
            message="a credential id is not empty and holds no dot; pass the id `ls` shows, never the secret",
            details={"operation": "revoke"},
        )


class StorageClient:
    """Calls Asset Manager's admin routes with a person's Cloud token."""

    def __init__(self, base_url: str, token: str, *, refreshes_on_401: bool = False) -> None:
        self.target = Target(kind="cloud", base_url=base_url, path_prefix="/v1", auth_token=token)
        # Only a client built from the stored sign-in may swap its token; one
        # handed a token keeps it and lets the 401 surface.
        self._refreshes_on_401 = refreshes_on_401

    @classmethod
    def from_credentials(cls) -> StorageClient:
        """``COMFY_CLOUD_AUTH_TOKEN``, else the stored sign-in; the URL is checked before either is read."""
        base_url = _checked_base_url()
        token = credentials.platform_env_token()
        if token:
            return cls(base_url, token)
        session = credentials.get_session(refresh=True)
        if session is None or not session.access_token:
            raise _not_signed_in()
        return cls(base_url, session.access_token, refreshes_on_401=True)

    def _call(
        self,
        operation: str,
        method: str,
        parts: tuple[str, ...],
        params: dict | None = None,
        *,
        refusals: dict[tuple[int, str], dict],
        timeout: float | None = None,
        body: dict | None = None,
    ) -> object:
        return self._exchange(operation, method, parts, params, refusals=refusals, timeout=timeout, body=body)[1]

    def _exchange(
        self,
        operation: str,
        method: str,
        parts: tuple[str, ...],
        params: dict | None = None,
        *,
        refusals: dict[tuple[int, str], dict],
        timeout: float | None = None,
        body: dict | None = None,
    ) -> tuple[int, object]:
        """The answer's status and parsed body, for a call whose success statuses mean different things."""
        url = self.target.url(*parts)
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        read_timeout = {} if timeout is None else {"timeout": timeout}

        def send() -> tuple[int, dict | list | None]:
            return request_json(url, self.target, method=method, body=body, max_bytes=_MAX_JSON, **read_timeout)

        try:
            try:
                status, parsed = send()
            except urllib.error.HTTPError as error:
                # The access token lasts fifteen minutes. Asset Manager checks
                # the token before acting, so a 401 changed nothing and the one
                # resend is safe, an issue's included.
                if error.code != 401 or not self._refreshes_on_401:
                    raise
                token = credentials.refreshed_access_token(self.target.auth_token)
                if token is None:
                    raise
                self.target = replace(self.target, auth_token=token)
                status, parsed = send()
        except urllib.error.HTTPError as error:
            raise _http_error(operation, error, url, refusals) from error
        except (TimeoutError, urllib.error.URLError) as error:
            raise _transport_error(operation, error) from error
        except (OSError, http.client.HTTPException) as error:
            # The answer was cut off after its status line, so an issue or a registration may have acted: never resent.
            raise StorageAPIError(
                code="storage_server_error",
                message=f"Asset Manager's answer was cut off: {error!r}",
                details={"operation": operation},
            ) from error
        except ResponseTooLarge as error:
            raise StorageAPIError(
                code="storage_server_error", message=str(error), details={"operation": operation}
            ) from error
        return status, parsed

    def issue_credential(self) -> dict:
        """POST: a new credential of Comfy's scope, ``{credential_id, secret}``; the secret is shown only here."""
        issued = self._call("issue", "POST", (_CREDENTIALS_PATH,), refusals=_CREDENTIAL_REFUSALS)
        if not isinstance(issued, dict):
            raise _shape_error("issue", "holds no credential")
        credential_id, secret = issued.get("credential_id"), issued.get("secret")
        if not isinstance(credential_id, str) or not credential_id or not isinstance(secret, str) or not secret:
            raise _shape_error("issue", "lacks credential_id or secret")
        return {"credential_id": credential_id, "secret": secret}

    def list_credentials(self) -> list[dict]:
        """GET every page, newest first, revoked credentials included."""
        return self._list_every_page("list", _CREDENTIALS_PATH, "credentials", _CREDENTIAL_REFUSALS)

    def revoke_credential(self, credential_id: str) -> None:
        """DELETE: answered once the credential is revoked and every claim begun before it has ended."""
        check_credential_id(credential_id)
        self._call(
            "revoke",
            "DELETE",
            (_CREDENTIALS_PATH, urllib.parse.quote(credential_id, safe="")),
            refusals=_CREDENTIAL_REFUSALS,
        )

    def list_locations(self) -> list[dict]:
        """GET every page of Comfy's storage locations, in every state, newest first."""
        locations = self._list_every_page("list", _LOCATIONS_PATH, "storage_locations", _LOCATION_REFUSALS)
        for location in locations:
            if faults := _location_faults(location):
                raise _fields_error("list", faults)
        return locations

    def get_location(self, storage_location_id: str) -> dict:
        """GET one storage location, in any state."""
        location = self._call(
            "show",
            "GET",
            (_LOCATIONS_PATH, urllib.parse.quote(storage_location_id, safe="")),
            refusals=_LOCATION_REFUSALS,
        )
        if faults := _shown_location_faults(location):
            raise _fields_error("show", faults)
        return location

    def test_location(self, storage_location_id: str) -> dict:
        """POST a test, answered with the storage daemon's result once it reports, within 30 seconds."""
        result = self._call(
            "test",
            "POST",
            (_LOCATIONS_PATH, urllib.parse.quote(storage_location_id, safe=""), "test"),
            refusals=_LOCATION_TEST_REFUSALS,
            timeout=TEST_READ_TIMEOUT,
        )
        if faults := _test_result_faults(result):
            raise _fields_error("test", faults)
        return result

    def register_location(self, storage_location_id: str, bucket: str) -> dict:
        """POST a registration of the whole bucket, answered with the pending location, its principal and binding.

        A repeat of the same id and bucket answers 200 with the same location, and gives one an earlier 503 left
        with no principal its principal, so a person may run it again; a cut-off answer is never resent.
        """
        location = self._call(
            "register",
            "POST",
            (_LOCATIONS_PATH,),
            refusals=_LOCATION_REGISTER_REFUSALS,
            body={"storage_location_id": storage_location_id, "provider": _REGISTER_PROVIDER, "bucket": bucket},
        )
        faults = _shown_location_faults(location)
        if not faults and "binding" not in location:
            faults = ["binding"]
        if faults:
            raise _fields_error("register", faults)
        return location

    def remove_location(self, storage_location_id: str) -> dict:
        """DELETE a location nothing uses, answered with its state after: removed, or removing on the way there.

        A 409 ``storage_location_in_use`` error keeps Asset Manager's counts of what uses it in ``details``.
        """
        location = self._call(
            "remove",
            "DELETE",
            (_LOCATIONS_PATH, urllib.parse.quote(storage_location_id, safe="")),
            refusals=_LOCATION_REMOVE_REFUSALS,
        )
        if faults := _shown_location_faults(location):
            raise _fields_error("remove", faults)
        return location

    def offer_grant(self, storage_location_id: str, scope: str) -> tuple[dict, bool]:
        """POST an offer of the location to the scope, as written; True where it made or re-offered a grant."""
        status, grant = self._exchange(
            "offer",
            "POST",
            (_LOCATIONS_PATH, urllib.parse.quote(storage_location_id, safe=""), "grants"),
            refusals=_GRANT_OFFER_REFUSALS,
            body={"scope": scope},
        )
        if status not in (200, 201):
            raise _shape_error("offer", f"came with HTTP {status}, which is neither 201 for a new offer nor 200")
        if faults := _grant_faults(grant):
            raise _fields_error("offer", faults)
        return grant, status == 201

    def accept_grant(self, grant_id: str) -> dict:
        """POST an accept, for an admin of the grant's scope; a grant already accepted keeps its first accept."""
        grant = self._call(
            "accept",
            "POST",
            (_GRANTS_PATH, urllib.parse.quote(grant_id, safe=""), "accept"),
            refusals=_GRANT_ACCEPT_REFUSALS,
        )
        if faults := _grant_faults(grant):
            raise _fields_error("accept", faults)
        return grant

    def get_grant(self, grant_id: str) -> dict:
        """GET one grant, for an admin of either side, in any state."""
        grant = self._call(
            "show", "GET", (_GRANTS_PATH, urllib.parse.quote(grant_id, safe="")), refusals=_GRANT_REFUSALS
        )
        if faults := _grant_faults(grant):
            raise _fields_error("show", faults)
        return grant

    def revoke_grant(self, grant_id: str) -> None:
        """DELETE, for an admin of either side; a grant already revoked keeps its first revoke time."""
        self._call("revoke", "DELETE", (_GRANTS_PATH, urllib.parse.quote(grant_id, safe="")), refusals=_GRANT_REFUSALS)

    def _list_every_page(
        self, operation: str, path: str, key: str, refusals: dict[tuple[int, str], dict]
    ) -> list[dict]:
        listed: list[dict] = []
        page_token: str | None = None
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            params: dict = {"page_size": _PAGE_SIZE}
            if page_token is not None:
                params["page_token"] = page_token
            page = self._call(operation, "GET", (path,), params, refusals=refusals)
            rows = page.get(key) if isinstance(page, dict) else None
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise _shape_error(operation, f"holds no {key} array of objects")
            listed.extend(rows)
            next_token = page.get("next_page_token")
            if not isinstance(next_token, str) or not next_token:
                return listed
            if next_token in seen:
                raise StorageAPIError(
                    code="storage_server_error",
                    message="Asset Manager repeated a page token",
                    details={"operation": operation, "page_token": next_token},
                )
            seen.add(next_token)
            page_token = next_token
        raise StorageAPIError(
            code="storage_server_error",
            message=f"Asset Manager paginated past {MAX_PAGES} pages",
            details={"operation": operation, "pages": MAX_PAGES},
        )
