"""Shared HTTP helpers: default timeouts, a CA trust store, and an
auth-leak-safe redirect policy."""

import functools
import http.client
import json
import os
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from email.message import Message
from typing import Any, Final

# Default timeout (seconds) for plain, non-streaming API calls. Without an
# explicit timeout ``requests`` blocks forever on a stalled peer; this makes such
# a call fail fast with a typed ``requests.Timeout`` instead of hanging the CLI.
DEFAULT_HTTP_TIMEOUT = 30.0

# Timeout for streaming downloads and large uploads, as a (connect, read) tuple.
# ``requests`` applies the read timeout per socket read rather than to the whole
# transfer, so this caps how long we wait to *start* connecting/receiving without
# capping a legitimately long transfer.
DOWNLOAD_TIMEOUT = (10.0, 60.0)

# Usage-source attribution, sent on every request to a Comfy-owned API (local
# or cloud ComfyUI, the builder, deploy, the registry, sign-in) so the server
# can tell CLI-originated traffic apart from the web UI (#468). Third-party
# hosts (GitHub, PyPI, model hosts, pre-signed storage URLs) never get it.
USAGE_SOURCE_HEADERS: Final[dict[str, str]] = {"Comfy-Usage-Source": "comfy-cli"}

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


def assert_safe_url(url: str) -> None:
    """Reject plaintext HTTP for non-loopback hosts.

    Anything carrying a credential (``X-API-Key`` / Bearer token) over the
    wire must be HTTPS unless the host is a loopback address (where there's
    no network to sniff).
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "https":
        return
    host = (parsed.hostname or "").lower()
    if host in _LOOPBACK_HOSTS:
        return
    raise ValueError(
        f"refusing to send request to non-https, non-loopback URL: {url} "
        "(set COMFY_CLOUD_BASE_URL to an https:// endpoint)"
    )


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse to follow HTTP redirects.

    Following a redirect with ``Authorization: Bearer …`` / ``X-API-Key`` in
    flight risks replaying the credential at the redirect target (auth leak /
    SSRF). None of our authenticated endpoints redirect under normal
    operation; a 30x is almost certainly a misconfiguration or an attack, so
    we surface it as a clear ``HTTPError`` instead of following it.

    ``message`` is parameterizable so call sites can keep their own wording.
    """

    def __init__(self, message: str = "redirect refused"):
        super().__init__()
        self._message = message

    def http_error_301(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(req.full_url, code, self._message, headers, fp)

    http_error_302 = http_error_303 = http_error_307 = http_error_308 = http_error_301


def same_origin(url: str, base_url: str) -> bool:
    """Whether ``url`` has the scheme, host and port of ``base_url``.

    The credential and the cloud project header go only to the Cloud origin
    itself; a link or redirect elsewhere is untrusted.
    """
    try:
        a, b = urllib.parse.urlsplit(url), urllib.parse.urlsplit(base_url)
        default = {"http": 80, "https": 443}
        return (
            a.scheme.lower() == b.scheme.lower()
            and bool(a.hostname)
            and a.hostname == b.hostname
            and (default.get(a.scheme.lower()) if a.port is None else a.port)
            == (default.get(b.scheme.lower()) if b.port is None else b.port)
        )
    except ValueError:
        return False


def target_auth_headers(target) -> dict[str, str]:
    """Auth headers for a routing Target — cloud only.

    Local ComfyUI has no auth; refusing to attach credentials to a non-cloud
    target means a stray token on a local Target can never leak to a
    plaintext server (same defense-in-depth gate as comfy_client.Client).

    ``resolve_target`` resolves a single credential, so at most one of
    api_key / auth_token is ever populated and the tie-break is unreachable in
    production. It is still ordered OAuth-first, to match every other
    credential decision in the codebase: ``resolve_target``'s own precedence
    (a live session beats API keys, which are on a deprecation path), the
    ``auth_token_comfy_org`` credential ``submit_prompt`` injects into
    ``extra_data`` for partner-API nodes, and ``Client._try_refresh_token``,
    which can only self-heal a 401 when the request rode an OAuth token. A
    lone api_key-first branch here would be the one place that disagrees:
    given both credentials it would authenticate at the gateway as the API
    key while handing partner-API nodes the OAuth identity, and the resulting
    401 could never refresh.

    The selected cloud project rides here too, so it shares the ``is_cloud``
    gate and reaches every authed Cloud call a command makes.
    """
    headers: dict[str, str] = {}
    if target.is_cloud:
        if target.auth_token:
            headers["Authorization"] = f"Bearer {target.auth_token}"
        elif target.api_key:
            headers["X-API-Key"] = target.api_key
        if getattr(target, "project_id", None):
            from comfy_cli.cloud_project import HEADER

            headers[HEADER] = target.project_id
    return headers


# Read here rather than left to OpenSSL: an explicitly supplied context bypasses
# them, and `load_default_certs` ignores them entirely on Windows.
CA_FILE_ENV_VAR: Final = "SSL_CERT_FILE"
CA_DIR_ENV_VAR: Final = "SSL_CERT_DIR"

# Consulted only when `certifi` is not importable, for a distribution whose
# Python has no compiled-in OpenSSL trust path either.
_SYSTEM_CA_FILES: Final = (
    "/etc/ssl/certs/ca-certificates.crt",  # Debian, Ubuntu, Alpine, NixOS
    "/etc/pki/tls/certs/ca-bundle.crt",  # RHEL, Fedora, CentOS
    "/etc/ssl/ca-bundle.pem",  # openSUSE
    "/etc/ssl/cert.pem",  # macOS (LibreSSL), FreeBSD
)


@dataclass(frozen=True)
class TrustStore:
    """Which CAs this process verifies against, and where they came from.

    ``source`` is for the human reading a failure. ``pinned`` marks a store named
    through the ``SSL_CERT_*`` env vars, and decides only how a load failure is
    treated: a pinned store that cannot be read is fatal (``error`` is set), a
    missing ``certifi`` is not.
    """

    source: str
    cafile: str | None = None
    capath: str | None = None
    error: str | None = None
    pinned: bool = False


@functools.lru_cache(maxsize=1)
def trust_store() -> TrustStore:
    """Resolve the CA source to load on top of the interpreter's own roots.

    The ``SSL_CERT_*`` env vars if set, else ``certifi``, else the first system
    bundle that exists. Either way it is a supplement; see :func:`ssl_context`.
    """
    cafile = os.environ.get(CA_FILE_ENV_VAR) or None
    capath = os.environ.get(CA_DIR_ENV_VAR) or None
    if cafile or capath:
        named = ", ".join(
            f"{var}={value}" for var, value in ((CA_FILE_ENV_VAR, cafile), (CA_DIR_ENV_VAR, capath)) if value
        )
        try:
            ssl.create_default_context(cafile=cafile, capath=capath)
        except (OSError, ssl.SSLError) as error:
            return TrustStore(
                source=named,
                cafile=cafile,
                capath=capath,
                error=f"{named} could not be loaded: {error}",
                pinned=True,
            )
        return TrustStore(source=named, cafile=cafile, capath=capath, pinned=True)

    try:
        import certifi
    except ImportError:
        pass
    else:
        where = certifi.where()
        if os.path.isfile(where):
            return TrustStore(source=f"the default CA store plus certifi ({where})", cafile=where)

    for candidate in _SYSTEM_CA_FILES:
        if os.path.isfile(candidate):
            return TrustStore(source=f"the default CA store plus the system bundle ({candidate})", cafile=candidate)

    return TrustStore(source="the interpreter's default CA store")


@functools.lru_cache(maxsize=1)
def ssl_context() -> ssl.SSLContext:
    """The one verifying TLS context every opener in the CLI shares.

    **Every source is loaded on top of the interpreter's own roots, never instead
    of them.** ``create_default_context(cafile=…)`` and ``load_default_certs()``
    are exclusive branches in CPython, so naming a file there would narrow the
    store to that file alone — dropping a CA that lives only in the OS store, and
    making ``SSL_CERT_FILE`` replace the default CA *directory* too, which is
    stricter than OpenSSL defines it.

    An unusable pinned store fails closed rather than being swapped for a working
    one: the caller named that trust root on purpose.
    """
    store = trust_store()
    if store.error is not None:
        return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context = ssl.create_default_context()
    if store.cafile or store.capath:
        try:
            context.load_verify_locations(cafile=store.cafile, capath=store.capath)
        except (OSError, ssl.SSLError):
            # Existence is not loadability, and this runs at import, so an empty
            # or truncated bundle would raise before any renderer exists to make
            # an envelope of it. A supplement that will not load is skipped — the
            # interpreter's roots are already here. A pinned one still fails.
            if store.pinned:
                return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return context


def tls_verification_failed(error: BaseException) -> bool:
    """True when ``error`` is a TLS certificate-verification failure.

    The failure arrives wrapped — ``URLError(SSLCertVerificationError(...))`` —
    and its class is not always preserved across the wrapping, so the chain is
    walked and the OpenSSL reason string is accepted as evidence too.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            # Descend without stringifying this link: `URLError.__str__`
            # interpolates `self.reason`, so a cyclic chain never returns —
            # before the `seen` guard gets a say.
            current = reason
            continue
        if "CERTIFICATE_VERIFY_FAILED" in str(current):
            return True
        current = current.__cause__
    return False


def tls_trust_hint() -> str:
    """What to do about a verification failure, naming the store actually in use."""
    store = trust_store()
    if store.error is not None:
        return (
            f"{store.error} — point {CA_FILE_ENV_VAR} at a readable PEM bundle "
            f"(or {CA_DIR_ENV_VAR} at an OpenSSL hash directory), or unset both to use the default store"
        )
    return (
        f"verifying against {store.source}; if that store is missing the server's CA, install `certifi`, "
        f"or point both {CA_FILE_ENV_VAR} and REQUESTS_CA_BUNDLE at a PEM bundle containing it "
        f"(e.g. {_SYSTEM_CA_FILES[0]}) — the two cover different call sites, urllib and requests"
    )


def _https_handler() -> urllib.request.HTTPSHandler:
    return urllib.request.HTTPSHandler(context=ssl_context())


def _http_only_proxy_handler() -> urllib.request.ProxyHandler:
    """A ProxyHandler that can only proxy http(s).

    ``ProxyHandler()`` defaults to ``getproxies()`` and registers a
    ``<scheme>_open`` method for *every* entry it finds, so an ``ftp_proxy`` in
    the environment would give the opener an ``ftp_open`` — servicing
    ``ftp://`` through the proxy and stepping straight past the
    ``UnknownHandler`` that ``build_http_only_opener`` relies on. Filtering the
    map to http(s) keeps real proxy support (``proxy_bypass``/``no_proxy`` read
    the environment directly, not this dict) while leaving non-http schemes
    with nowhere to go.
    """
    proxies = {scheme: url for scheme, url in urllib.request.getproxies().items() if scheme in ("http", "https")}
    return urllib.request.ProxyHandler(proxies)


def build_http_only_opener(*handlers: urllib.request.BaseHandler) -> urllib.request.OpenerDirector:
    """Build an opener that speaks http(s) and nothing else.

    ``build_opener()`` would also install ``FileHandler``/``FTPHandler``/
    ``DataHandler``. Our call sites build their URLs from a trusted
    ``target.base_url``, so that isn't reachable today, but these openers
    attach credentials — pinning them to http(s) means a future caller can't
    be steered into a ``file://``, ``ftp://`` or ``data:`` fetch. Unknown
    schemes fall to ``UnknownHandler``, which raises
    ``URLError("unknown url type")``.

    ``handlers`` are the caller's own additions (e.g. a redirect policy). As in
    ``build_opener``, a caller-supplied handler replaces the default it
    subclasses rather than being appended behind it. Note that no redirect
    handler is installed unless the caller passes one, so a bare opener
    surfaces a 30x as an ``HTTPError`` rather than following it.

    The https handler carries the shared :func:`ssl_context`, so every opener in
    the CLI verifies against one resolved trust store rather than against
    whatever CAs the interpreter happens to find.
    """
    defaults = [
        (urllib.request.ProxyHandler, _http_only_proxy_handler),
        (urllib.request.HTTPHandler, urllib.request.HTTPHandler),
        (urllib.request.HTTPDefaultErrorHandler, urllib.request.HTTPDefaultErrorHandler),
        (urllib.request.HTTPErrorProcessor, urllib.request.HTTPErrorProcessor),
        (urllib.request.UnknownHandler, urllib.request.UnknownHandler),
    ]
    # urllib.request only defines HTTPSHandler on an SSL-capable build; naming it
    # unconditionally would blow up at import time on one without.
    if hasattr(urllib.request, "HTTPSHandler"):
        defaults.append((urllib.request.HTTPSHandler, _https_handler))

    opener = urllib.request.OpenerDirector()
    for klass, factory in defaults:
        if not any(isinstance(handler, klass) for handler in handlers):
            opener.add_handler(factory())
    for handler in handlers:
        opener.add_handler(handler)
    return opener


_AUTHED_OPENER = build_http_only_opener(NoRedirectHandler())

# The uncredentialed fetches — the template gallery on raw.githubusercontent.com
# and the REST calls against a local ``http://{host}:{port}`` ComfyUI server.
# These reached for ``urllib.request.urlopen()``, i.e. the global default
# opener, which also speaks ``file://``, ``ftp://`` and ``data:``. Nothing here
# attaches a credential header, so unlike ``_AUTHED_OPENER`` there is no
# redirect-replay exposure and ``HTTPRedirectHandler`` is installed explicitly
# to keep the redirect-following those call sites have always had. What the
# pinning buys is that a URL which stops being trusted — a gallery URL that
# becomes configurable, say — still can't be steered into a local-file read.
_PLAIN_OPENER = build_http_only_opener(urllib.request.HTTPRedirectHandler())


def plain_urlopen(url, *, timeout: float = 30.0):
    """Open an uncredentialed request via the http(s)-only shared opener.

    ``url`` is a full URL or a prepared ``Request``. Redirects are followed, as
    they were when these call sites used the global default opener.
    """
    return _PLAIN_OPENER.open(url, timeout=timeout)


def no_redirect_urlopen(url, *, timeout: float = 30.0):
    """Open a prepared credential-bearing ``Request`` without following redirects.

    ``authed_urlopen`` covers the common case where the credential rides a
    header we attach ourselves. This is the escape hatch for a request whose
    credential the caller has already placed somewhere we can't build — the
    ``/prompt`` submit carries ``api_key_comfy_org`` inside its JSON body — and
    which therefore wants the same no-redirect policy without the header
    mechanics.
    """
    return _AUTHED_OPENER.open(url, timeout=timeout)


def local_probe_status(url: str, *, headers: dict[str, str], timeout: float) -> int:
    """The HTTP status one GET to a local ComfyUI *url* answers with.

    The liveness probes go through the same openers, and so the same
    :func:`ssl_context`, as the /object_info, /prompt, /queue and /history calls
    they gate. A probe that trusted a different CA set (``requests`` reads
    certifi and ``REQUESTS_CA_BUNDLE``, not the system store or
    ``SSL_CERT_FILE``) would report a proxy behind a corporate or mkcert CA as
    down while the real calls to it succeed.

    Redirects are followed only when no header is attached, so a proxy key is
    never replayed to wherever a 30x points; a refused redirect comes back as its
    3xx status. An error status is returned, not raised. Transport failures
    (``URLError``, ``TimeoutError``, ``ssl.SSLError``, ``http.client.HTTPException``)
    and a URL urllib cannot encode (``ValueError``) propagate for the caller to
    classify.
    """
    # The usage header is not a credential, so it does not turn redirects off.
    request = urllib.request.Request(url, headers={**USAGE_SOURCE_HEADERS, **headers})
    opener = no_redirect_urlopen if headers else plain_urlopen
    try:
        with opener(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as error:
        error.close()
        return error.code


def https_without_userinfo(url: str) -> bool:
    """Through an HTTP proxy urllib sends a link's userinfo, percent-decoded, in its
    clear-text ``CONNECT`` line, so an ``@`` or ``%`` before the path is refused
    (ADR-BUILD-VALIDATION-0015)."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.lower() == "https" and bool(parts.hostname) and not any(c in parts.netloc for c in "@%")


def _within(seconds: float, call: Callable[[], Any]) -> Any:
    """*call* in a daemon thread, or None when it has not returned in *seconds*.

    urllib's timeout bounds each socket operation, not the request: a host that
    sends its headers a little at a time can hold a HEAD open indefinitely. The
    thread left behind is a daemon, so it never keeps the command from exiting."""
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, call()))
        except BaseException as error:  # handed back to the caller below
            outcome.append((False, error))

    worker = threading.Thread(target=run, name="comfy-link-head", daemon=True)
    worker.start()
    worker.join(seconds)
    if not outcome:
        return None
    returned, value = outcome[0]
    if not returned:
        raise value
    return value


def head_headers(url: str, *, timeout: float) -> Message | None:
    """The headers one HEAD to *url* answers with, a refused redirect's included, with
    *timeout* bounding the whole request. None for a link that fails
    :func:`https_without_userinfo`, an error status, or any failure."""
    if not https_without_userinfo(url):
        return None

    def head() -> Message | None:
        try:
            with no_redirect_urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as response:
                return response.headers
        except urllib.error.HTTPError as error:
            # The redirect the opener refused, which is where a host may state a hash.
            headers = error.headers if 300 <= error.code < 400 else None
            error.close()
            return headers
        except (OSError, ValueError, http.client.HTTPException):
            return None

    return _within(timeout, head)


def build_authed_request(
    url: str,
    target,
    *,
    method: str = "GET",
    data: bytes | None = None,
    content_type: str | None = None,
    headers: dict[str, str] | None = None,
) -> urllib.request.Request:
    """Build a urllib Request carrying the target's credential header.

    Delegates to ``target_auth_headers`` for the header itself — that's the
    single ``is_cloud`` gate every other call site goes through, so a local
    Target can't carry a stray credential into this path either.
    """
    req = urllib.request.Request(url, data=data, method=method, headers={**USAGE_SOURCE_HEADERS, **(headers or {})})
    for k, v in target_auth_headers(target).items():
        req.add_header(k, v)
    if content_type:
        req.add_header("Content-Type", content_type)
    add_target_local_headers(req, target)
    return req


def add_target_local_headers(req: urllib.request.Request, target) -> urllib.request.Request:
    """Attach ``COMFY_LOCAL_HEADERS`` to ``req`` when ``target`` is the local server.

    The counterpart of ``target_auth_headers``'s ``is_cloud`` gate: a header a
    user set for their local reverse proxy only ever rides a ``local`` Target,
    so it can never reach Cloud. Headers the CLI already set win.
    """
    if getattr(target, "kind", None) != "local":
        return req
    from comfy_cli.local_address import add_local_headers

    return add_local_headers(req)


def authed_urlopen(
    url: str,
    target,
    *,
    method: str = "GET",
    data: bytes | None = None,
    content_type: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
):
    """Open an authed request via the no-redirect opener. A 30x raises
    HTTPError instead of replaying credentials at the redirect target."""
    req = build_authed_request(url, target, method=method, data=data, content_type=content_type, headers=headers)
    return _AUTHED_OPENER.open(req, timeout=timeout)


class ResponseTooLarge(Exception):
    """A response exceeded the caller's byte cap — refuse to truncate."""


# Default ceiling for a single response body buffered whole into memory.
#
# 64 MiB, picked for this primitive rather than inherited from whichever call
# site happened to be nearest. Two numbers bracket it. The largest legitimate
# body any of these readers sees is ``/api/object_info`` at roughly 9 MB on
# cloud (the template gallery index and the ComfyUI ``/queue`` + ``/history``
# payloads are orders of magnitude smaller), so 64 MiB is ~7x headroom over the
# real ceiling and cannot plausibly reject a well-behaved server. At the other
# end it is a body a laptop can hold twice over without swapping, which is what
# a cap is for: the failure mode being bounded here is a server that streams
# without end, not one that is merely chatty.
#
# It also matches the cap the already-bounded call sites converged on
# independently (``models/search``, both ``workflow`` readers), so the CLI has
# one number rather than five. ``cql.loader`` keeps its own, larger
# ``MAX_INPUT_BYTES`` — that one bounds a user-supplied object_info dump, a
# different thing being measured.
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def read_capped(resp, url: str, *, max_bytes: int = MAX_RESPONSE_BYTES) -> bytes:
    """Read a whole response body, refusing to buffer more than ``max_bytes``.

    The shared bounded-read primitive: an unbounded ``resp.read()`` lets a
    misbehaving or hostile server decide how much of the CLI's memory to
    consume, so every reader that buffers a body whole goes through here.

    Reads one byte past the cap so a body that exactly fills it is still
    recognizable as complete, and raises :class:`ResponseTooLarge` rather than
    returning a silently truncated body — a truncated JSON body would surface
    as a confusing parse error, and a truncated file body would be written to
    disk as if it were whole.

    ``url`` is interpolated into the error message; call sites pass the URL
    they requested, since ``resp`` alone may not name the host after a
    redirect. Callers that need a different ceiling pass ``max_bytes``; see
    ``MAX_RESPONSE_BYTES`` above for why the default is what it is.
    """
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
    raw = resp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ResponseTooLarge(f"response from {url} exceeds {max_bytes} byte cap")
    return raw


def encode_json_body(body: dict) -> bytes:
    """The exact bytes ``request_json`` sends for ``body``.

    Public so a caller that must bound its request size measures the same
    encoding that goes on the wire, rather than a copy that could drift.
    """
    return json.dumps(body).encode("utf-8")


def request_json(
    url: str,
    target,
    *,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_bytes: int,
) -> tuple[int, dict | list | None]:
    """Authed HTTP call returning (status, parsed_json_or_none).

    Raises urllib errors verbatim so callers can map them to envelope codes,
    and ``ResponseTooLarge`` when the body exceeds ``max_bytes`` — an oversize
    body must not masquerade as an unparseable one. An empty or unparseable
    (bad JSON / non-UTF-8 / too-deeply-nested) body parses to ``None``;
    ``UnicodeDecodeError`` is a ``ValueError`` but *not* a ``JSONDecodeError``,
    so it needs naming here or it escapes uncaught.

    ``max_bytes`` is keyword-required with no default so every caller keeps
    owning its own cap constant. Auth headers never go out over the wire
    without this: redirects are refused via the shared no-redirect opener (a
    30x can't replay the credential at another host), and the URL itself
    must be HTTPS or loopback before a credential is attached.
    """
    # ``read_capped`` re-checks this, but only after the request has gone out;
    # validating up front means a bad cap costs no network round-trip.
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
    auth_headers = target_auth_headers(target)
    if auth_headers:
        assert_safe_url(url)
    data = encode_json_body(body) if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in {**USAGE_SOURCE_HEADERS, **(headers or {})}.items():
        req.add_header(k, v)
    for k, v in auth_headers.items():
        req.add_header(k, v)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    add_target_local_headers(req, target)
    with _AUTHED_OPENER.open(req, timeout=timeout) as resp:
        status = resp.status
        # ``read_capped``'s message names the URL and the cap — search
        # interpolates it into its envelope, so it must stay descriptive.
        raw = read_capped(resp, url, max_bytes=max_bytes)
    if not raw:
        return status, None
    try:
        return status, json.loads(raw)
    # Any ValueError: json.loads also raises a plain one, e.g. for an integer past the digit limit.
    except (ValueError, RecursionError):
        return status, None
