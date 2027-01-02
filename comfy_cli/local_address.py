"""Resolve the local ComfyUI address, honoring the ``COMFY_LOCAL_URL`` env var.

comfy-cli's local target defaults to ``127.0.0.1:8188`` unless a per-command
``--host`` / ``--port`` is passed or a comfy-cli-launched background server was
recorded in config. ``COMFY_LOCAL_URL`` is the process-wide override that
points EVERY local command at a different address — e.g. a ComfyUI started
*outside* comfy-cli on ``:8189`` — without threading a flag through each
invocation. It is the local-address analogue of :data:`comfy_cli.where.ENV_DEFAULT`
(``COMFY_WHERE``), which picks the backend but not its address.

Entry points:

- :func:`parse_local_url` — parse the env var's value (``http://host:port``,
  ``host:port``, ``http://host``, or ``https://host/prefix``; scheme optional;
  IPv6 literals bracketed) into ``(host, port)`` where ``port`` is ``None`` when
  the value omits one. Raises ``ValueError`` on garbage.
- :func:`local_base_url` — the URL to build requests on for a resolved
  ``(host, port)``: keeps ``COMFY_LOCAL_URL``'s ``https`` scheme and path
  prefix when it names that address, plain ``http`` at the root otherwise.
- :func:`resolve_local_host_port` — the precedence resolver: explicit flag >
  ``COMFY_LOCAL_URL`` env > ``config.background`` > ``127.0.0.1:8188``, with
  host and port resolved independently.

A malformed ``COMFY_LOCAL_URL`` is *ignored with a one-line stderr warning*
rather than raised, so a typo in the env var can't hard-break every command.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
import urllib.parse
from collections.abc import Mapping
from urllib.parse import urlsplit

ENV_LOCAL_URL = "COMFY_LOCAL_URL"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8188

# URL-injection-unsafe host characters (mirrors ``comfy_cli.host_port``).
# Brackets are included so a stray ``[``/``]`` (e.g. ``a[xyz]`` from a
# non-IPv6 authority) is rejected rather than flowing into a malformed URL or
# being parsed as a Rich markup tag at a display site. A *well-formed* IPv6
# literal never reaches here with brackets: ``_split_host_port`` strips them
# before validating.
_UNSAFE_HOST_CHARS = frozenset("/@?#[]")

# Bad COMFY_LOCAL_URL values already warned about this process, so a resolver
# invoked at several sites per command doesn't spam identical warnings.
_warned: set[str] = set()

# A recorded background server's host is the ``--listen`` value ComfyUI *bound*
# to, not an address to connect to. ``--listen 0.0.0.0`` / ``::`` means "every
# interface"; as a destination a wildcard is not a real address — Windows
# refuses to connect to it outright, and the object_info fetch's loopback guard
# (``cql.engine._load_from_target``) rejects it as a non-loopback local host, so
# passing it through turns a perfectly reachable background server into a hard
# failure. Map it to the loopback of the same family, which is what the operator
# meant and what every other caller of the record already assumes.
_WILDCARD_BIND_HOSTS = {"0.0.0.0": DEFAULT_HOST, "::": "::1", "[::]": "::1"}


def _connectable_bind_host(host: str | None) -> str | None:
    """Canonicalize a wildcard *bind* address into a connectable loopback one."""
    if host is None:
        return None
    return _WILDCARD_BIND_HOSTS.get(host.strip(), host)


def parse_local_url(value: str) -> tuple[str, int | None]:
    """Parse a local ComfyUI address into ``(host, port)``.

    Accepts ``http://host:port``, ``host:port``, or ``http://host`` (``https``
    too). When the value omits a port the returned port is ``None`` (not a
    defaulted 8188) so the resolver can fall a host-only override through to a
    recorded background port before the default — see
    :func:`resolve_local_host_port`. Bracketed IPv6 literals (``[::1]:8189``)
    are supported and the brackets are stripped from the returned host. Raises
    ``ValueError`` on any input that isn't a well-formed local address. The
    scheme and any path prefix are returned by :func:`parse_local_url_parts`.
    """
    _, host, port, _ = parse_local_url_parts(value)
    return host, port


_PATH_SAFE = "/%!$&'()*+,;=:@-._~"


def encode_path_prefix(prefix: str) -> str:
    """Percent-encode a path prefix the way ``COMFY_LOCAL_URL`` parsing does.

    Characters outside RFC 3986 path characters are encoded; existing ``%XX``
    escapes are kept, so applying it twice changes nothing. Job records written
    before prefixes were encoded hold the raw spelling, and comparing them
    through this function keeps them matching the server they came from.
    """
    return urllib.parse.quote(prefix, safe=_PATH_SAFE)


def parse_local_url_parts(value: str) -> tuple[str, str, int | None, str]:
    """Parse a local ComfyUI address into ``(scheme, host, port, path_prefix)``.

    ``scheme`` is ``http`` or ``https`` (``http`` when the value has none).
    ``path_prefix`` is the path a reverse proxy serves ComfyUI under, such as
    ``/comfyui``, with no trailing slash; ``""`` when there is none. A query or
    fragment is discarded (and warned about by the env reader).
    """
    v = value.strip()
    if not v:
        raise ValueError("empty value")

    # Query and fragment carry nothing for a base address; drop them before
    # anything else so a ``/`` or ``://`` inside a query is never mistaken for
    # a path or a scheme, and query text can never reach a parse error.
    for sep in ("#", "?"):
        i = v.find(sep)
        if i != -1:
            v = v[:i]

    scheme = "http"
    if "://" in v:
        raw_scheme, _, rest = v.partition("://")
        scheme = raw_scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"unsupported scheme {raw_scheme!r}: only 'http' and 'https' are supported")
        v = rest
    authority, slash, path = v.partition("/")
    if not authority:
        raise ValueError("missing host")
    prefix = ("/" + path).rstrip("/") if slash else ""
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in prefix):
        raise ValueError("invalid path: contains whitespace or control characters")
    # Percent-encode anything outside RFC 3986 path characters, keeping existing
    # ``%XX`` escapes. urllib's request line is ASCII-only (``/café`` raised a
    # raw UnicodeEncodeError past every URLError handler), and ``[``/``]`` would
    # otherwise reach Rich markup in ``jobs watch`` and ``comfy env``.
    prefix = encode_path_prefix(prefix)

    host, port = _split_host_port(authority)
    if port is None and scheme == "https":
        # An https URL with no port means 443, as everywhere else. Leaving it
        # None let the resolver fall through to a background port or 8188, so
        # ``https://comfy.example.com/comfyui`` was reached at ``:8188``. A
        # plain-http host-only value still falls through: a ``comfy launch
        # --background`` server is http on its recorded port.
        port = 443
    return scheme, host, port, prefix


def _split_host_port(authority: str) -> tuple[str, int | None]:
    """Split ``host[:port]`` (IPv6-aware) into a validated ``(host, port)``.

    ``port`` is ``None`` when the authority carries no port, so the resolver
    can distinguish "no port given" from an explicit value.
    """
    if authority.startswith("["):
        end = authority.find("]")
        if end == -1:
            raise ValueError("unterminated '[' in IPv6 literal")
        host = authority[1:end]
        rest = authority[end + 1 :]
        if rest:
            # Only a ``:port`` suffix may follow the bracket; anything else
            # (e.g. ``[::1]8188``) is a typo we must not silently drop.
            if not rest.startswith(":"):
                raise ValueError("unexpected text after ']'")
            port = _to_port(rest[1:]) if rest[1:] else None
        else:
            port = None
        return _validate_host(host), port
    if authority.count(":") == 1:  # host:port
        h, p = authority.split(":")
        return _validate_host(h), (_to_port(p) if p else None)
    # zero colons -> hostname only; 2+ colons -> bare IPv6 literal (no port)
    return _validate_host(authority), None


def _to_port(s: str) -> int:
    try:
        port = int(s)
    except ValueError:
        raise ValueError(f"invalid port {s!r}: not a number") from None
    if not (1 <= port <= 65535):
        raise ValueError(f"invalid port {port}: out of range (1-65535)")
    return port


def _validate_host(host: str) -> str:
    """Reject hosts that could corrupt a URL built as ``http://{host}:{port}``."""
    if not host:
        raise ValueError("empty host")
    if any(c in host for c in _UNSAFE_HOST_CHARS):
        raise ValueError(f"invalid host {host!r}: contains URL-special characters")
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in host):
        raise ValueError(f"invalid host {host!r}: contains whitespace or control characters")
    return host


def _env_local_host_port(env: Mapping[str, str] | None = None) -> tuple[str | None, int | None]:
    """Parse ``COMFY_LOCAL_URL`` from the environment.

    Returns ``(host, port)`` from a valid value, or ``(None, None)`` when the
    var is unset/empty or malformed. A malformed value is ignored with a
    one-line stderr warning (deduplicated per process) so a typo can't
    hard-break every command.
    """
    e = env if env is not None else os.environ
    raw = e.get(ENV_LOCAL_URL)
    if not raw or not raw.strip():
        return None, None
    try:
        parsed = parse_local_url(raw)
    except ValueError as exc:
        if raw not in _warned:
            _warned.add(raw)
            # Redact any ``user:pass@`` userinfo so credentials in a mistyped
            # value aren't echoed to stderr / captured in CI logs. The value
            # can also surface inside ``exc`` (e.g. an invalid-port token
            # ``s3cret@host``), so redact the whole composed line, not just raw.
            # Query and fragment text is cut too: it can carry a token, and the
            # parse error never needs it (both are dropped before validation).
            # Userinfo is masked BEFORE the cut: a ``?`` or ``#`` inside the
            # password would otherwise remove the ``@`` the mask keys on.
            shown = _display_value(raw)
            detail = _mask_userinfo_pieces(str(exc), raw)
            msg = f"warning: ignoring invalid {ENV_LOCAL_URL}={shown!r}: {detail}"
            print(_redact_userinfo(msg), file=sys.stderr)
        return None, None
    dropped = _dropped_parts(raw)
    if dropped and raw not in _warned:
        _warned.add(raw)
        # The address is still used: only the query or fragment is lost. Only
        # the component NAMES are printed, never their text, because a query
        # or fragment can carry a token and stderr is often captured in CI logs.
        # No destination is named: this runs before flag precedence, so a
        # ``--host``/``--port`` may still override the address it would name.
        msg = f"warning: ignoring the {' and '.join(dropped)} in {ENV_LOCAL_URL}"
        print(msg, file=sys.stderr)
    return parsed


def _dropped_parts(value: str) -> list[str]:
    """Name what :func:`parse_local_url_parts` discards: ``"query"`` and/or ``"fragment"``."""
    v = value.strip()
    v, hash_, _ = v.partition("#")
    _, qmark, _ = v.partition("?")
    parts = []
    if qmark:
        parts.append("query")
    if hash_:
        parts.append("fragment")
    return parts


def _env_local_url_parts(env: Mapping[str, str] | None = None) -> tuple[str, str, int | None, str] | None:
    """``COMFY_LOCAL_URL`` as ``(scheme, host, port, prefix)``, or ``None`` when unset or malformed.

    Silent: the malformed-value warning belongs to :func:`_env_local_host_port`,
    which every resolver path already calls.
    """
    e = env if env is not None else os.environ
    raw = e.get(ENV_LOCAL_URL)
    if not raw or not raw.strip():
        return None
    try:
        return parse_local_url_parts(raw)
    except ValueError:
        return None


_LOOPBACK_SPELLINGS = frozenset({"127.0.0.1", "localhost", "::1"})


def _same_local_host(a: str, b: str) -> bool:
    """Whether two host spellings name one local server.

    Case-insensitive, wildcard binds mapped to loopback, and every loopback
    spelling folded together: ``COMFY_LOCAL_URL=https://localhost:8443/p`` with
    ``--host 127.0.0.1`` is the same proxy, and dropping its https and prefix
    would send requests as plain http to the root of a TLS port.
    """

    def fold(h: str) -> str:
        h = (_connectable_bind_host(h) or "").lower()
        return "127.0.0.1" if h in _LOOPBACK_SPELLINGS else h

    return fold(a) == fold(b)


def local_base_url(host: str, port: int, *, env: Mapping[str, str] | None = None) -> str:
    """The base URL for a resolved local ``host``/``port``, with no trailing slash.

    ``http://{host}:{port}`` unless ``COMFY_LOCAL_URL`` names this same address,
    in which case its scheme (``https``) and path prefix (``/comfyui``) are kept,
    so a ComfyUI behind a TLS or path-prefixed reverse proxy is reached at the
    URL the user gave. A ``--host`` naming a different address gets plain
    ``http`` at the root, exactly as before. ``host`` may be bracketed or not.
    """
    raw_host = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    url_host = f"[{raw_host}]" if ":" in raw_host else raw_host
    parts = _env_local_url_parts(env)
    if parts is not None:
        scheme, env_host, env_port, prefix = parts
        # Compare connectable forms: ``comfy run`` rewrites a wildcard bind
        # host (``0.0.0.0``) to loopback before it gets here.
        same_host = _same_local_host(env_host, raw_host)
        if same_host and (env_port is None or env_port == int(port)):
            return f"{scheme}://{url_host}:{port}{prefix}"
    return f"http://{url_host}:{port}"


def local_ws_url(host: str, port: int, path: str, *, env: Mapping[str, str] | None = None) -> str:
    """The websocket URL for ``path`` (e.g. ``/ws?clientId=...``) on the local server."""
    base = local_base_url(host, port, env=env)
    if base.startswith("https://"):
        return "wss://" + base[len("https://") :] + path
    return "ws://" + base[len("http://") :] + path


ENV_LOCAL_HEADERS = "COMFY_LOCAL_HEADERS"

# RFC 9110 field-name token characters.
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def local_headers(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Extra headers for local ComfyUI requests, from ``COMFY_LOCAL_HEADERS``.

    The value is a JSON object of header name to string value, for a reverse
    proxy that needs e.g. an API key to pass a request through. Unset or blank
    gives ``{}``. A value that is not a JSON object of strings, or that holds an
    invalid header name or a CR/LF in a value, is ignored whole with one stderr
    warning, like a malformed ``COMFY_LOCAL_URL``. The warning names the
    problem, never the header values: they are usually credentials.
    """
    e = env if env is not None else os.environ
    raw = e.get(ENV_LOCAL_HEADERS)
    if not raw or not raw.strip():
        return {}
    problem = None
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed, problem = None, "not valid JSON"
    if problem is None and not isinstance(parsed, dict):
        problem = "not a JSON object"
    if problem is None:
        for name, value in parsed.items():
            if not _HEADER_NAME_RE.fullmatch(name):
                problem = f"invalid header name {name!r}"
            elif not isinstance(value, str):
                problem = f"value for {name!r} is not a string"
            elif "\r" in value or "\n" in value or "\0" in value:
                problem = f"value for {name!r} contains a line break"
            elif not _latin1(value):
                # http.client sends header values as Latin-1; anything else
                # raises UnicodeEncodeError mid-request, far from the cause.
                problem = f"value for {name!r} has characters HTTP headers cannot carry"
            if problem:
                break
    if problem is not None:
        key = ENV_LOCAL_HEADERS + "\0" + raw
        if key not in _warned:
            _warned.add(key)
            print(f"warning: ignoring {ENV_LOCAL_HEADERS}: {problem}", file=sys.stderr)
        return {}
    return dict(parsed)


def merge_local_headers(
    headers: Mapping[str, str] | None = None, *, env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """``COMFY_LOCAL_HEADERS`` merged under ``headers``: a name the CLI sets wins, case-insensitively."""
    own = dict(headers or {})
    taken = {k.lower() for k in own}
    merged = {k: v for k, v in local_headers(env).items() if k.lower() not in taken}
    merged.update(own)
    return merged


def add_local_headers(req, *, env: Mapping[str, str] | None = None):
    """Attach ``COMFY_LOCAL_HEADERS`` to a ``urllib.request.Request`` without overriding its own headers.

    Call it after the CLI has set its headers. Returns ``req`` for chaining.
    """
    headers = local_headers(env)
    if headers:
        _warn_if_cleartext(req.full_url)
    for name, value in headers.items():
        if not req.has_header(name.capitalize()):
            # Unredirected: urllib's redirect handler copies only ``req.headers``
            # to the next request, so a 30x to another host (a login page, a
            # CDN) never receives the proxy credential.
            req.add_unredirected_header(name.capitalize(), value)
    return req


def local_headers_for(url: str, *, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """:func:`local_headers` for a ``requests`` call to ``url``, with the cleartext warning.

    Callers pass ``allow_redirects=not headers``: ``requests`` keeps custom
    headers such as ``X-Api-Key`` on a cross-host redirect.
    """
    headers = local_headers(env)
    if headers:
        _warn_if_cleartext(url)
    return headers


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _warn_if_cleartext(url: str) -> None:
    """Warn once per host when ``COMFY_LOCAL_HEADERS`` go to a non-loopback host unencrypted.

    A warning, not a refusal: plain ``http://`` to another machine is often
    already encrypted underneath (a VPN, Tailscale, an SSH tunnel), and the
    user set both variables on purpose. The warning names the host, never the
    header values.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return
    if parts.scheme not in ("http", "ws") or _is_loopback_host(host):
        return
    key = ENV_LOCAL_HEADERS + "\0cleartext\0" + (host or "")
    if key in _warned:
        return
    _warned.add(key)
    print(
        f"warning: sending {ENV_LOCAL_HEADERS} to {host} over unencrypted {parts.scheme}://; "
        f"anyone on the network path can read them. Use an https:// {ENV_LOCAL_URL} "
        "unless the link is already encrypted (VPN, SSH tunnel).",
        file=sys.stderr,
    )


def _latin1(value: str) -> bool:
    try:
        value.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return True


def local_ws_headers(env: Mapping[str, str] | None = None) -> list[str]:
    """``COMFY_LOCAL_HEADERS`` minus ``Host``, as the ``["Name: value", ...]`` list ``websocket-client`` takes as ``header=``.

    ``Host`` is left out because websocket-client always writes its own Host
    line; a configured one goes through its ``host=`` option instead (see
    :func:`local_ws_connect`), so the handshake carries exactly one.
    """
    return [f"{name}: {value}" for name, value in local_headers(env).items() if name.lower() != "host"]


def local_ws_connect(ws, url: str, *, env: Mapping[str, str] | None = None, **options) -> None:
    """Open ``ws`` to the local ``url``, carrying ``COMFY_LOCAL_HEADERS`` when set.

    With headers set, redirects are refused: websocket-client would replay the
    whole handshake, headers included, to wherever a ``30x`` points (a login
    page on another host, or anywhere an on-path attacker chooses on ``ws://``).
    ``redirect_limit=0`` stops the replay, but websocket-client then treats the
    ``30x`` as connected, so anything other than ``101`` closes the socket and
    raises :class:`websocket.WebSocketException` for the caller's existing
    connection-error handling. Without headers, behaviour is unchanged.
    """
    headers = local_headers(env)
    if not headers:
        ws.connect(url, **options)
        return
    from websocket import WebSocketException

    _warn_if_cleartext(url)
    opts = dict(options, redirect_limit=0)
    rest = [f"{name}: {value}" for name, value in headers.items() if name.lower() != "host"]
    if rest:
        opts["header"] = rest
    host = next((value for name, value in headers.items() if name.lower() == "host"), None)
    if host is not None:
        opts["host"] = host
    ws.connect(url, **opts)
    status = ws.getstatus()
    if status != 101:
        ws.close()
        raise WebSocketException(
            f"the local WebSocket handshake answered {status}, not 101; "
            f"redirects are not followed while {ENV_LOCAL_HEADERS} is set"
        )


# ``[scheme://]userinfo@`` — the userinfo (with an optional ``:password``) is
# everything up to an ``@`` that isn't itself a delimiter/space.
_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://)?[^\s/@'\"]+(?::[^\s/@'\"]*)?@")


def _redact_userinfo(text: str) -> str:
    """Mask any ``user:pass@`` userinfo in ``text`` so secrets aren't logged.

    Deduplication still keys on the original raw value; only the *printed*
    form is redacted. Applied to the whole warning line because the credential
    can appear both in the echoed value and inside the parse error's message.
    """
    return _USERINFO_RE.sub(lambda m: f"{m.group(1) or ''}***@", text)


_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")


def _mask_userinfo_pieces(text: str, raw: str) -> str:
    """Mask pieces of ``raw``'s userinfo that a parse error may echo.

    A password holding ``?`` or ``#`` is cut by the query/fragment strip before
    parsing, so the error can quote the rest (``invalid port 'SECRET'``) with
    no ``@`` left for :func:`_redact_userinfo`. Pieces under 4 characters are
    left alone so masking cannot mangle the message's own words.
    """
    rest = _SCHEME_RE.sub("", raw.strip(), count=1)
    if "@" not in rest:
        return text
    # Everything before the LAST ``@`` may be userinfo: a password can hold
    # ``/``, ``?`` or ``#``, so no delimiter bounds it reliably.
    _, _, tail = rest.rpartition("@")[0].partition(":")
    for token in sorted(set(re.split(r"[/?#]", tail)), key=len, reverse=True):
        if len(token) >= 4:
            text = text.replace(token, "***")
    return text


def _display_value(raw: str) -> str:
    """``raw`` as safe to echo in a warning.

    With no ``@`` the value is shown cut at its query or fragment. With any
    ``@`` the authority cannot be told apart from userinfo once a password may
    hold ``/``, ``?`` or ``#``, so everything after the scheme is hidden.
    """
    v = raw.strip()
    m = _SCHEME_RE.match(v)
    scheme = m.group(0) if m else ""
    if "@" in v[len(scheme) :]:
        return f"{scheme}***"
    return _strip_query_fragment(v)


def _strip_query_fragment(raw: str) -> str:
    """``raw`` cut at its first ``?`` or ``#``, with a marker when anything was cut."""
    cut = min((i for i in (raw.find("?"), raw.find("#")) if i != -1), default=-1)
    return raw if cut == -1 else raw[:cut] + "?<omitted>"


def _redact_host_value(host: str) -> str:
    """Mask the userinfo of one whole ``--host`` value.

    ``_redact_userinfo`` scans free text, so it stops at quotes and whitespace
    and leaves ``user:pa'ss@server`` untouched. A lone flag value has no
    surrounding text, so everything before its last ``@`` is userinfo and is
    masked whatever characters it holds.
    """
    m = _SCHEME_RE.match(host)
    scheme = m.group(0) if m else ""
    rest = host[len(scheme) :]
    if "@" not in rest:
        return host
    return f"{scheme}***@{rest.rpartition('@')[2]}"


def resolve_local_host_port(
    host: str | None,
    port: int | None,
    background: tuple | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, int]:
    """Resolve the local ComfyUI ``(host, port)`` by precedence.

    Precedence, resolved *independently* for host and port:
    explicit flag > ``COMFY_LOCAL_URL`` env > ``config.background`` >
    :data:`DEFAULT_HOST` / :data:`DEFAULT_PORT`. So an explicit ``--port`` with
    no ``--host`` still picks up the env var's host, and vice-versa.

    ``background`` is the persisted ``ConfigManager().background`` tuple
    (``(host, port)``) or ``None``; its host is a *bind* address, so a wildcard
    (``0.0.0.0`` / ``::``) is canonicalized to the matching loopback — see
    :func:`_connectable_bind_host`. The returned host is *raw* (unbracketed);
    callers building a URL bracket IPv6 literals themselves.
    """
    env_host, env_port = _env_local_host_port(env)
    bg_host = _connectable_bind_host(background[0]) if background else None
    bg_port = background[1] if background else None
    resolved_host = host or env_host or bg_host or DEFAULT_HOST
    resolved_port = port or env_port or bg_port or DEFAULT_PORT
    return resolved_host, int(resolved_port)
