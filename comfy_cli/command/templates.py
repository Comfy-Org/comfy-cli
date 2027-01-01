"""``comfy templates`` — workflow-template gallery introspection.

Mirrors the shape of ``comfy nodes`` but queries the curated
**workflow-template gallery** from ``Comfy-Org/workflow_templates``
(the same content that drives comfy.org/workflows). Three primitives:

    comfy templates ls   [--type T] [--category PAT] [--tag T] [--model M]
                         [--provider P] [--name SUB] [--limit N]
    comfy templates show <name>
    comfy templates refresh                            # re-fetch index.json

The gallery file ``templates/index.json`` is cached under
``~/.cache/comfy-cli/gallery/index.json``.

**Source.** With an explicit target (``comfy --where cloud|local`` or
``COMFY_WHERE``) the gallery and the per-template workflow JSONs come from that
ComfyUI's own ``/templates/`` route, so a template is never newer than the
server that will run it (a template on ``workflow_templates`` main can need a
node or widget the target's ComfyUI does not ship yet). ``COMFY_TEMPLATES_BASE_URL``
overrides the source outright. Without either, the source is ``workflow_templates``
main on GitHub, as before. Each source has its own cache. The CLI side here parses the
index in Python (no WASM needed); for the full CQL grammar over templates
use the flag-based filters for browsing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated, Any

import typer

from comfy_cli import knowledge, node_address, tracking, workflow_ops
from comfy_cli.caller import stream_is_tty
from comfy_cli.detach import popen_detached
from comfy_cli.file_utils import atomic_write_bytes, cache_dir
from comfy_cli.http import ResponseTooLarge, plain_urlopen, read_capped
from comfy_cli.local_hints import local_not_running_hint, local_unreachable_hint
from comfy_cli.output import get_renderer, rprint

app = typer.Typer(no_args_is_help=True, help="Browse the Comfy workflow-template gallery.")

GALLERY_URL = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/index.json"

# Overrides where the gallery and the per-template workflows are read from: a
# base URL whose ``index.json`` and ``<name>.json`` children are the gallery
# (e.g. ``https://cloud.comfy.org/templates``). Also how the detached background
# refresh inherits the foreground's resolved source (it never sees ``--where``).
ENV_TEMPLATES_BASE_URL = "COMFY_TEMPLATES_BASE_URL"

# How long a cached gallery index stays fresh before ``_load_gallery`` transparently
# re-fetches it. 24h (not the spec's 7 days): the gallery updates weekly-ish and the
# fetch is one small JSON file, so a tighter TTL keeps agents off a frozen catalog
# cheaply. A network-down machine still lists from the stale cache (fetch failure
# falls back), and ``comfy templates refresh`` remains the manual force-refresh.
GALLERY_TTL_SECONDS = 24 * 60 * 60

# Everything a gallery load can throw. ``_fetch_gallery`` raises ``RuntimeError``
# on a non-200 status (which ``urlopen`` doesn't already turn into an
# ``HTTPError``), and ``_parse_gallery`` also raises ``RuntimeError`` for a
# valid-JSON-but-wrong-shape body. The fetch itself raises ``URLError``/``OSError``
# or, for an over-cap body, ``ResponseTooLarge``. Decoding a 200-with-garbage body
# raises a ``ValueError`` — ``JSONDecodeError`` for malformed JSON, but also a bare
# ``UnicodeDecodeError`` (a ``ValueError`` subclass, *not* a ``JSONDecodeError``)
# for a non-UTF-8 body; catching ``ValueError`` covers both. All of these must
# route through the same stale-cache fallback / command-level error, never an
# uncaught traceback.
_GALLERY_LOAD_ERRORS = (
    urllib.error.URLError,
    OSError,
    RuntimeError,
    ValueError,
    ResponseTooLarge,
)

# How long a single background revalidation "counts" before another may be
# launched. Stale-while-revalidate serves the cache on every call past the TTL;
# without a debounce, an offline host (where the refresh fetch never succeeds and
# so never advances the cache mtime) would spawn a fresh detached refresher on
# *every* ``templates ls/show/fetch`` — unbounded PID fan-out / a local DoS in
# exactly the offline scenario this feature targets. This caps the steady-state
# launch rate to one per window while still revalidating promptly once back online.
_REFRESH_DEBOUNCE_SECONDS = 60.0


# ---------------------------------------------------------------------------
# Gallery loading + caching
# ---------------------------------------------------------------------------


def _templates_base() -> str | None:
    """The target-served templates base URL, or ``None`` for GitHub main. See :func:`_templates_source`."""
    return _templates_source()[0]


def _templates_override() -> str:
    """The ``COMFY_TEMPLATES_BASE_URL`` override, normalized, or ``""`` when unset.
    The one reading of it, so the source and the header gate never disagree."""
    return (os.environ.get(ENV_TEMPLATES_BASE_URL) or "").strip().rstrip("/")


def _templates_source() -> tuple[str | None, bool]:
    """``(base, is_local)``: the target-served templates base URL (``None`` for
    GitHub main) and whether it is the local ComfyUI, the one source that gets
    ``COMFY_LOCAL_HEADERS``. A ``COMFY_TEMPLATES_BASE_URL`` override is never
    treated as local, so a proxy key cannot leak to an arbitrary URL.

    Precedence: ``COMFY_TEMPLATES_BASE_URL`` > an explicit routing target (the
    global ``--where`` flag, then ``COMFY_WHERE``) of ``cloud`` or ``local`` >
    ``None``. Only an *explicit* target counts: a persisted ``where_default`` or
    credential auto-detection does not move a plain ``comfy templates ls`` off
    the public gallery. A deployment target, an unparseable value or any
    resolution error also means ``None``; this never fails a command.
    """
    override = _templates_override()
    if override:
        return override, False
    try:
        from comfy_cli import where as where_module

        raw = where_module.get_global_flag() or (os.environ.get(where_module.ENV_DEFAULT) or "").strip()
        if not raw:
            return None, False
        target, _dep, _raw = where_module.parse_target(raw)
        if target is where_module.WhereTarget.CLOUD:
            from comfy_cli.cloud import get_base_url

            return get_base_url().rstrip("/") + "/templates", False
        if target is where_module.WhereTarget.LOCAL:
            from comfy_cli.host_port import resolve_host_port

            # Same precedence as `run`/`templates run`: COMFY_LOCAL_URL >
            # config.background > 127.0.0.1:8188 (host comes back bracketed).
            host, port = resolve_host_port(None, None)
            from comfy_cli.local_address import local_base_url

            return f"{local_base_url(host, port)}/templates", True
    except Exception:  # noqa: BLE001 — a routing quirk must not break template browsing
        return None, False
    return None, False


def _templates_request(url: str, base: str | None, is_local: bool) -> urllib.request.Request:
    """A GET for ``url``. Under a target-served base (Cloud or the local
    ComfyUI) it carries ``Comfy-Usage-Source``; under the local ComfyUI's base
    it also carries ``COMFY_LOCAL_HEADERS``. The GitHub gallery and a
    ``COMFY_TEMPLATES_BASE_URL`` override get neither: an override is never
    ``is_local`` (see :func:`_templates_source`), and it is excluded from the
    usage-source header here."""
    req = urllib.request.Request(url, headers={"User-Agent": "comfy-cli"})
    under_base = bool(base) and url.startswith(f"{base}/")
    overridden = bool(_templates_override())
    if under_base and not overridden:
        from comfy_cli.http import USAGE_SOURCE_HEADERS

        for name, value in USAGE_SOURCE_HEADERS.items():
            req.add_header(name, value)
    if is_local and under_base:
        from comfy_cli.local_address import add_local_headers

        add_local_headers(req)
    return req


def _source_cache_dir() -> Path:
    """The cache dir for the active source: ``gallery/`` for GitHub main (the
    pre-existing location), ``gallery/sources/<hash>/`` for a target-served
    source, so an index from one ComfyUI is never served for another."""
    base = _templates_base()
    root = cache_dir() / "gallery"
    if base is None:
        return root
    return root / "sources" / hashlib.sha256(base.encode()).hexdigest()[:16]


def _cache_path() -> Path:
    """Where the gallery index lives on disk."""
    return _source_cache_dir() / "index.json"


def _fetch_gallery(url: str | None = None, timeout: float = 15.0) -> bytes:
    """Pull the gallery index from the active source (see ``_templates_base``).
    Bounded read — this is a body from a host we don't control, so it goes
    through the shared cap rather than letting the remote decide how much memory
    we buffer."""
    base, is_local = _templates_source()
    if url is None:
        url = f"{base}/index.json" if base else GALLERY_URL
    req = _templates_request(url, base, is_local)
    with plain_urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"gallery fetch failed: HTTP {resp.status}")
        return read_capped(resp, url)


def _parse_gallery(data: bytes) -> list[Any]:
    """Decode a gallery index body, rejecting anything that isn't a category list.

    ``json.loads`` alone accepts ``"null"``, ``"7"`` and ``{"error": …}`` — all
    valid JSON, none of them a gallery. ``_flatten_templates`` would then walk a
    non-list and raise something unrelated to the actual problem, or silently
    produce zero rows. Checking the shape here means every caller's
    ``_GALLERY_LOAD_ERRORS`` handler catches it as the load failure it is;
    ``RuntimeError`` is used because that tuple already routes it.
    """
    parsed = json.loads(data)
    if not isinstance(parsed, list):
        raise RuntimeError(f"gallery index is not a list of categories (got {type(parsed).__name__})")
    return parsed


def _load_gallery(
    explicit_path: str | None,
    *,
    refresh: bool = False,
    background_ok: bool = True,
) -> list[dict[str, Any]]:
    """Resolve the gallery index. Precedence: explicit --gallery > cache > fetch.

    Returns the raw decoded JSON (a list of category dicts). The CLI does
    its own filtering on top.

    A cache older than ``GALLERY_TTL_SECONDS`` is served immediately and
    revalidated in the background (stale-while-revalidate): a stale
    cache is returned right away and a detached subprocess re-fetches it for
    the *next* invocation, so an offline/firewalled machine never blocks on the
    15s fetch timeout on every call. An explicit ``--refresh`` (or a genuinely
    absent/corrupt cache) still fetches synchronously and surfaces errors.

    ``background_ok=False`` opts a caller out of the stale-while-revalidate fast
    path: an exact-name lookup (``show``/``fetch``) resolves a specific template,
    and serving stale would report a freshly-added template as *not found* until
    a later call — so those callers fetch synchronously on a stale cache (still
    falling back to the stale copy if the fetch fails offline).
    """
    if explicit_path:
        return _parse_gallery(Path(explicit_path).read_bytes())

    cache = _cache_path()
    have_cache = cache.exists()

    if not refresh and have_cache and not _cache_is_stale(cache):
        try:
            return _parse_gallery(cache.read_bytes())
        except _GALLERY_LOAD_ERRORS:
            # A cache poisoned by an older build (which wrote before validating)
            # is treated as a miss rather than raising for the rest of the TTL —
            # fall through and re-fetch so the CLI self-heals.
            have_cache = False

    # Stale-while-revalidate: a TTL-expired *but present* cache is served
    # immediately, and a detached background process re-fetches it for the next
    # invocation. This is what keeps an offline/firewalled machine from hanging
    # on the full fetch timeout once per invocation past the TTL — the fetch
    # never blocks the current call. `--refresh` is an explicit user request and
    # `background_ok=False` (exact-name lookups) both deliberately stay
    # synchronous (fetch + surface errors) below.
    if not refresh and have_cache and background_ok:
        try:
            stale = _parse_gallery(cache.read_bytes())
        except _GALLERY_LOAD_ERRORS:
            # Cache is unreadable/corrupt (bad bytes, non-UTF-8, malformed
            # JSON, wrong shape) — nothing safe to serve, so fall through to a
            # synchronous fetch instead of the SWR fast path.
            stale = None
        if stale is not None:
            spawned = _spawn_background_refresh()
            if spawned:
                get_renderer().warn(
                    f"gallery index is stale (last updated {_cache_age_str(cache)} ago); "
                    "serving the cached copy and refreshing in the background",
                    hint="run `comfy templates refresh` to update it now",
                )
            else:
                # The spawn failed outright (no fork, exec denied); don't claim a
                # refresh is happening when none is.
                get_renderer().warn(
                    f"gallery index is stale (last updated {_cache_age_str(cache)} ago); "
                    "serving the cached copy (couldn't start a background refresh)",
                    hint="run `comfy templates refresh` to update it now",
                )
            return stale

    # No cache at all, an explicit `--refresh`, an exact-name lookup on a stale
    # cache (``background_ok=False``), or an unreadable/wrong-shape stale cache:
    # fetch synchronously. On a TTL auto-refresh with a cache present a fetch
    # failure still falls back to the stale cache; `--refresh` / no-cache surface
    # the error so the user learns it failed.
    ttl_auto_refresh = have_cache and not refresh
    try:
        data = _fetch_gallery()
        # Validate BEFORE we touch the cache: a 200 with a non-JSON body
        # (rate-limit HTML, captive portal, truncated response) or a valid-JSON
        # but wrong-shape body (``{"error": …}``, ``null``) must never clobber
        # the last-known-good cache with garbage.
        parsed = _parse_gallery(data)
    except _GALLERY_LOAD_ERRORS as e:
        if ttl_auto_refresh:
            # The stale cache is our fallback — but a concurrent `refresh` may
            # have removed it or left it corrupt mid-write. If reading it back
            # also fails (or is wrong-shape), surface the original fetch error.
            try:
                stale = _parse_gallery(cache.read_bytes())
            except _GALLERY_LOAD_ERRORS:
                raise e
            get_renderer().warn(
                f"gallery refresh failed ({e}); using cached index (last updated {_cache_age_str(cache)} ago)",
                hint="run `comfy templates refresh` once back online to update it",
            )
            return stale
        raise
    _persist_cache(cache, data)
    return parsed


def _persist_cache(cache: Path, data: bytes) -> str | None:
    """Persist a freshly fetched index to the cache, atomically and best-effort.

    * Atomic — write to a temp file in the same directory then ``os.replace``
      it into place, so a concurrent ``templates`` reader never observes a
      half-written index (which would parse-fail as ``gallery_load_failed``).
    * Best-effort — a read-only cache dir (e.g. a gallery baked into a
      container image) or a full disk must not break the command once we
      already hold valid data, so a write failure is returned rather than
      raised. ``_load_gallery`` ignores it (it has the data); ``templates
      refresh`` reports it, because caching is the whole job of that command.

    Returns ``None`` on success, or the error text when the write failed.
    """
    try:
        # Tier 4 (regenerable cache) per the write policy in
        # comfy_cli/file_utils.py — fsync=False, wrapped best-effort below.
        # The previous inline `tempfile.mkstemp` left the cache at mode 0600
        # (mkstemp hardcodes that and `os.replace` carries it onto the
        # destination); the helper instead reuses the existing cache file's
        # mode when there is one, else falls back to the umask-derived default
        # for a fresh file — either way intentionally relaxed from 0600: the
        # payload is the public template-gallery index, not user data.
        atomic_write_bytes(cache, data, fsync=False)
    except OSError as e:
        # Couldn't persist (read-only dir, disk full, …). We still have valid
        # data in hand, so proceed without caching rather than failing the run.
        return str(e)
    return None


def _cache_is_stale(cache: Path) -> bool:
    """True when the cache file is older than ``GALLERY_TTL_SECONDS``."""
    try:
        age = time.time() - cache.stat().st_mtime
    except OSError:
        # Can't stat it → treat as stale so we attempt a refresh.
        return True
    # A future mtime (clock skew, or a restored/tampered file) yields a
    # negative age; treat it as stale so the cache can't be pinned "fresh"
    # indefinitely until wall-clock time catches up.
    return age < 0 or age > GALLERY_TTL_SECONDS


def _cache_age_str(cache: Path) -> str:
    """Human-friendly age of the cache file for the stale-fallback warning."""
    try:
        age = max(0.0, time.time() - cache.stat().st_mtime)
    except OSError:
        return "unknown time"
    hours = age / 3600.0
    if hours >= 24:
        return f"{hours / 24:.1f}d"
    if hours >= 1:
        return f"{hours:.1f}h"
    return f"{age / 60:.0f}m"


def _refresh_marker_path() -> Path:
    """Debounce marker next to the cache (``index.refresh``). Its mtime is the
    time of the last background-refresh launch."""
    return _cache_path().with_suffix(".refresh")


def _refresh_due(marker: Path) -> bool:
    """True when no background refresh has been launched within the debounce
    window — i.e. a new one may fire. Best-effort rate limiter (mtime-based, no
    hard lock): concurrent callers in the same instant may both spawn, but the
    steady-state launch rate is capped at one per ``_REFRESH_DEBOUNCE_SECONDS``,
    which is what bounds the offline fan-out (see ``_REFRESH_DEBOUNCE_SECONDS``).
    """
    try:
        age = time.time() - marker.stat().st_mtime
    except OSError:
        return True  # no marker yet (or unreadable) → a refresh is due
    # A future-dated marker (clock skew / restored file) must not pin the
    # debounce open indefinitely; treat anything outside the window as due.
    return not (0 <= age < _REFRESH_DEBOUNCE_SECONDS)


def _note_refresh_launched(marker: Path) -> None:
    """Record 'a refresh was just launched' by (re)touching the debounce marker.
    Best-effort: a read-only cache dir simply means no debounce this run (the
    common case is already bounded), never a command failure."""
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    except OSError:
        pass


def _refresh_cwd() -> str | None:
    """A trusted working directory for the detached refresher.

    Running ``sys.executable -m comfy_cli`` prepends the child's cwd to
    ``sys.path``, so inheriting the parent's cwd would let a ``comfy_cli.py`` (or
    ``comfy_cli/`` package) planted in whatever directory the user happened to run
    ``comfy templates`` from be imported and executed by the detached child.
    Anchor the child in our own cache dir instead (created by comfy-cli, under the
    user's home) — writing there already requires home-dir access. ``-P`` on
    3.11+ disables the prepend outright as defense-in-depth.
    """
    parent = _cache_path().parent
    return str(parent) if parent.is_dir() else None


def _spawn_background_refresh() -> bool:
    """Kick off a detached subprocess that re-fetches the gallery index.

    Serve-stale-while-revalidate: the caller has already returned the
    stale cache, so this revalidation must never block or delay process exit —
    a firewalled machine would otherwise hang on the 15s fetch timeout on every
    invocation past the TTL. We spawn a fully detached ``comfy templates
    _refresh-cache`` (stdio → /dev/null; new session on POSIX, native detach
    flags on Windows), broadly like the ``comfy run`` async job watcher does: the
    child re-fetches and atomically rewrites the cache for the *next* invocation,
    and its success or failure never touches the current command.

    Returns ``True`` when a background refresh is now running — freshly spawned,
    or already in flight from a launch within the debounce window; ``False`` only
    when the spawn was attempted and failed and none is in flight (so the caller
    can avoid telling the user a refresh started when it didn't).
    """
    marker = _refresh_marker_path()
    if not _refresh_due(marker):
        # A refresh was launched moments ago and is (at worst) still in flight;
        # don't pile another detached process on top of it. Report True: a
        # refresh is genuinely happening.
        return True

    argv = [sys.executable]
    if sys.version_info >= (3, 11):
        # -P stops Python prepending the process cwd to sys.path (3.11+),
        # neutralizing the `-m comfy_cli` cwd-import vector across the board.
        argv.append("-P")
    argv += ["-m", "comfy_cli", "templates", "_refresh-cache"]

    # The detached child runs the full `comfy` entry callback, which on a
    # first-run / non-TTY host would persist an anonymous user_id via a
    # *non-atomic* config.ini rewrite — racing the foreground process and risking
    # a corrupt config. `_refresh-cache` is contractually 'no telemetry,
    # best-effort', so opt the child out of consent entirely.
    # Pin the child to the cache dir *this* process resolved, not a raw
    # `COMFY_CACHE_DIR` value: the child's cwd is `_refresh_cwd()`, already
    # inside that dir, so re-resolving a relative override there would nest a
    # second cache tree under the first and the foreground cache would never
    # see the refresh.
    child_env = {
        **os.environ,
        "COMFY_CACHE_DIR": str(cache_dir()),
        "COMFY_NO_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    # The child never sees this process's `--where`, so pin the source it must
    # refresh; otherwise it would refresh (and write) the GitHub-main cache.
    base, is_local = _templates_source()
    if _templates_override():
        # A user override: pass it through unchanged.
        child_env[ENV_TEMPLATES_BASE_URL] = base
    elif is_local:
        # Pin the local target, not its URL: a COMFY_TEMPLATES_BASE_URL
        # override never gets COMFY_LOCAL_HEADERS, so pinning the URL would
        # make the child's refresh fail behind a proxy that needs them. The
        # child inherits COMFY_LOCAL_URL and config, so it resolves the same base.
        child_env.pop(ENV_TEMPLATES_BASE_URL, None)
        child_env["COMFY_WHERE"] = "local"
    elif base is not None:
        # Pin the Cloud target, not its URL: the child would read a pinned URL
        # as a user override and drop `Comfy-Usage-Source`, which the foreground
        # fetch of the same URL sends. The child inherits COMFY_CLOUD_BASE_URL
        # and config, so it resolves the same base.
        child_env.pop(ENV_TEMPLATES_BASE_URL, None)
        child_env["COMFY_WHERE"] = "cloud"
    else:
        # GitHub main was chosen (e.g. a global `--where deployment:<id>` over an
        # inherited `COMFY_WHERE=cloud`); the child must not re-resolve to a target.
        child_env.pop(ENV_TEMPLATES_BASE_URL, None)
        child_env.pop("COMFY_WHERE", None)

    kwargs: dict[str, Any] = dict(
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        cwd=_refresh_cwd(),
        env=child_env,
    )
    try:
        # New session on POSIX; native detach (+ job breakaway) flags on Windows
        # so the child survives console-close / Ctrl-C / a parent Job Object.
        popen_detached(argv, **kwargs)
    except OSError:
        # Couldn't spawn the refresher (no fork available, exec denied, …). We
        # already served the stale cache, so degrade silently rather than
        # failing the foreground command. Don't record a launch — a transient
        # failure should be retried on the next call, not debounced away.
        return False
    _note_refresh_launched(marker)
    return True


def _as_str_list(value: Any) -> list[str]:
    """Coerce a gallery field to a list of strings, tolerating the scalar-or-junk
    variance in real data. A bare string is treated as a single-element list (not
    split into characters); a non-list/non-string scalar becomes an empty list.
    """
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(v) for v in value if v]
    return []


def _flatten_templates(categories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Walk the nested (category → templates) shape and flatten to a list.

    Each row gets a few extras: ``category_title``, ``group_category``, and
    ``output_type`` (from the parent category's ``type`` — the per-template
    ``mediaType`` is actually the thumbnail format and is misleading).
    Providers from ``logos[].provider`` are flattened to a flat string list
    that tolerates the scalar-or-array variance in real data.
    """
    rows: list[dict[str, Any]] = []
    for cat in categories:
        if not isinstance(cat, dict):
            continue
        output_type = cat.get("type") or ""
        for t in cat.get("templates", []) or []:
            if not isinstance(t, dict):
                continue
            rows.append(
                {
                    "name": t.get("name") or "",
                    "title": (t.get("title") or "").strip(),
                    "description": t.get("description") or "",
                    "output_type": output_type,
                    "category_title": cat.get("title") or "",
                    "group_category": cat.get("category") or "",
                    "tags": list(t.get("tags") or []),
                    "models": list(t.get("models") or []),
                    "requires_custom_nodes": _as_str_list(t.get("requiresCustomNodes")),
                    "providers": _flatten_providers(t.get("logos") or []),
                    "date": t.get("date") or "",
                    "open_source": bool(t.get("openSource", False)),
                    "usage": int(t.get("usage") or 0),
                    "media_subtype": t.get("mediaSubtype") or "",
                    "io": t.get("io") or {},
                }
            )
    return rows


def _flatten_providers(logos: list[Any]) -> list[str]:
    """``logos[].provider`` may be a string or a list-of-strings. Coalesce."""
    out: list[str] = []
    seen: set[str] = set()
    for logo in logos:
        if not isinstance(logo, dict):
            continue
        prov = logo.get("provider")
        if isinstance(prov, str):
            if prov and prov not in seen:
                seen.add(prov)
                out.append(prov)
        elif isinstance(prov, list):
            for p in prov:
                if isinstance(p, str) and p and p not in seen:
                    seen.add(p)
                    out.append(p)
    return out


# ---------------------------------------------------------------------------
# Filters — Python equivalents of nodegraph/gallery_search.go predicates
# ---------------------------------------------------------------------------


def _matches(
    row: dict[str, Any],
    *,
    type_: str | None,
    category: str | None,
    tag: str | None,
    model: str | None,
    provider: str | None,
    name_sub: str | None,
) -> bool:
    if type_ and (row.get("output_type") or "").lower() != type_.lower():
        return False
    if category and (row.get("category_title") or "").lower() != category.lower():
        return False
    if tag and not any((t or "").lower() == tag.lower() for t in row.get("tags") or []):
        return False
    if model and not (any(_contains(m, model) for m in row.get("models") or []) or _variant_matches(row, model)):
        return False
    if provider and not any(_contains(p, provider) for p in row.get("providers") or []):
        return False
    if name_sub and not _contains(row.get("name"), name_sub):
        return False
    return True


# The gallery and its readers put separators in different places: the gallery
# says "Wan2.2" and "Z-Image-Turbo", a request says "Wan 2.2" and "z image".
_SEPARATORS = re.compile(r"[-_. ]+")


def _contains(haystack: Any, needle: str) -> bool:
    """Case-insensitive substring match that also ignores ``- _ . space``.

    The raw match is tried first so a needle made only of separators (which
    squashes to nothing) still means itself rather than "match everything".
    """
    hay = (haystack or "").lower() if isinstance(haystack, str) else ""
    n = needle.lower()
    if n in hay:
        return True
    squashed = _SEPARATORS.sub("", n)
    return bool(squashed) and squashed in _SEPARATORS.sub("", hay)


# Word boundaries for `_variant_matches`. Wider than `_SEPARATORS` because
# titles also use ":" "," "(" "/" between words ("Krea-2: Text to Image").
# "." is kept so a version stays one word: "5.0", "2.2", "wan2.2".
_WORD_BREAKS = re.compile(r"[^a-z0-9.]+")


def _word_list(text: Any) -> list[str]:
    """Lowercase ``text`` and split it into words, in order; a non-string has none."""
    if not isinstance(text, str):
        return []
    return [w for w in (part.strip(".") for part in _WORD_BREAKS.split(text.lower())) if w]


def _words(text: Any) -> set[str]:
    """The set of words in ``text``, as ``_word_list`` splits them."""
    return set(_word_list(text))


def _variant_matches(row: dict[str, Any], model: str) -> bool:
    """``--model`` written as base model plus variant: ``Seedream 5.0 Lite``, ``krea 2 turbo``.

    The gallery lists the base model in ``models`` ("Seedream 5.0", "Krea 2")
    and names the variant only in the title, tags or template name, so no
    single model name contains the whole query. This matches when, for ONE of
    the template's models:

    - the query's first word is a word of that model name (requests name the
      model first, and the anchor keeps this a model filter: ``Text Image`` is
      not a model even though "Qwen-Image" contains "image");
    - every other word is a word of that model name, the title or the tags,
      or of the template name. A number is the exception: outside the model
      name it counts only in the title, since a template name's numbers are
      not versions (``photo_2``, ``step_2``, ``t2i``).

    Words come from one model so ``Nano Banana Pro`` does not pool "Nano
    Banana 2" and "Gemini-3.1-Pro" from the same template. Whole words, not
    substrings, so ``Wan 2.2`` does not match a "Wan 2.1" title. A one-word
    query has no variant part and is left to ``_contains``.
    """
    words = _word_list(model)
    if len(words) < 2:
        return False
    title_words = _words(row.get("title"))
    text_words = title_words | _words(row.get("name"))
    for tag in row.get("tags") or []:
        text_words |= _words(tag)
    for name in row.get("models") or []:
        model_words = _words(name)
        if words[0] not in model_words:
            continue
        if all(w in model_words or (w in title_words if _is_number(w) else w in text_words) for w in words[1:]):
            return True
    return False


def _is_number(word: str) -> bool:
    """True for a version-like word made of digits and dots, such as ``2``, ``5.0`` or ``2511``."""
    return word.replace(".", "").isdigit()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _ls_via_query(
    renderer,
    query: str,
    gallery_path: str | None,
    refresh: bool,
    limit: int | None,
) -> None:
    """CQL grammar queries over the template gallery are not available.
    Emit an actionable error pointing the user at the flag-based filters instead.
    """
    renderer.error(
        code="cql_query_invalid",
        message="CQL grammar queries are not available. Use flag-based filtering instead.",
        hint="comfy templates ls --type image --tag API --model Flux",
    )
    raise typer.Exit(code=1)


@app.command(
    "ls",
    help="List gallery templates. Filter by type/category/tag/model/provider/name.",
)
@tracking.track_command("templates")
def ls_cmd(
    type_: Annotated[
        str | None,
        typer.Option("--type", help="Output kind: image, video, audio, 3d."),
    ] = None,
    category: Annotated[
        str | None,
        typer.Option("--category", help="Exact category title (e.g. 'Image', 'Video')."),
    ] = None,
    tag: Annotated[
        str | None,
        typer.Option("--tag", help="Tag (case-insensitive exact match, e.g. 'API')."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model name substring (e.g. 'Flux')."),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Provider substring (e.g. 'Kling', 'Black Forest Labs')."),
    ] = None,
    name_sub: Annotated[
        str | None,
        typer.Option("--name", help="Substring match on template name."),
    ] = None,
    query: Annotated[
        str | None,
        typer.Option(
            "--query",
            "-q",
            show_default=False,
            hidden=True,
            help="Removed — there is no CQL grammar over templates. Use the flag filters above.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(show_default=False, help="Cap output to N rows."),
    ] = None,
    gallery_path: Annotated[
        str | None,
        typer.Option(
            "--gallery",
            show_default=False,
            help="Path to a local templates/index.json (skips the cache + fetch).",
        ),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh", help="Re-fetch index.json (and, with --runnable, the template workflows) before listing."
        ),
    ] = False,
    local_only: Annotated[
        bool,
        typer.Option(
            "--local-only",
            help=(
                "Index-only pre-filter: drop templates that need partner-API access "
                "(name starts with `api_`, or an `API` tag). Zero network beyond the "
                "index. NOTE: a known tail of community templates with unmarked API "
                "nodes still leaks through until the workflow_templates tag backfill "
                "lands — use --runnable to catch those via object_info."
            ),
        ),
    ] = False,
    runnable: Annotated[
        bool,
        typer.Option(
            "--runnable",
            help=(
                "Assess runnability on THIS install: applies the --local-only "
                "pre-filter, then fetches each surviving template's workflow (cached "
                "under gallery/templates/) and annotates every row with a `verdict` "
                "(runnable / missing-models / api-required / unknown) and "
                "`missing_count`. Needs a local ComfyUI server to list installed "
                "models; the first run downloads ~300 small JSON files, later runs "
                "hit the cache."
            ),
        ),
    ] = False,
    select: Annotated[
        str | None,
        typer.Option(
            "--select",
            show_default=False,
            help="Project the payload: dot path (rows.0.name), wildcard (rows.#.name), comma multi-select.",
        ),
    ] = None,
):
    renderer = get_renderer()

    # CQL grammar path — routes through WASM with the gallery loaded.
    if query is not None:
        return _ls_via_query(renderer, query, gallery_path, refresh, limit)

    try:
        cats = _load_gallery(gallery_path, refresh=refresh)
    except _GALLERY_LOAD_ERRORS as e:
        renderer.error(
            code="gallery_load_failed",
            message=str(e),
            hint="check your network, or pass --gallery <path> to a local index.json",
        )
        raise typer.Exit(code=1) from e

    rows = _flatten_templates(cats)
    total = len(rows)
    all_names = {r["name"] for r in rows}
    rows = [
        r
        for r in rows
        if _matches(
            r,
            type_=type_,
            category=category,
            tag=tag,
            model=model,
            provider=provider,
            name_sub=name_sub,
        )
    ]
    matched = len(rows)

    # `--runnable` implies the `--local-only` index pre-filter (drop templates
    # that need partner-API access before spending any network on workflows).
    local_only_dropped = 0
    if local_only or runnable:
        pre_filter_count = len(rows)
        rows = [r for r in rows if not _template_is_api_by_index(r["name"], r.get("tags") or [])]
        local_only_dropped = pre_filter_count - len(rows)

    # `--runnable`: fetch + check every surviving row (batched), annotating each
    # with a verdict. Runs on the full post-pre-filter set so the cache warms and
    # the counts are stable; `--limit` is applied to the result below.
    checked: dict[str, dict[str, Any]] = {}
    run_warnings: list[str] = []
    if runnable:
        checked, run_warnings = _batch_check_rows(renderer, rows, refresh=refresh)

    # `--limit` applies AFTER all filtering (flag filters + the local-only
    # pre-filter) so a small limit never truncates ahead of the pre-filter and
    # under-fills the result.
    if limit is not None:
        rows = rows[: max(0, limit)]

    def _row_out(r: dict[str, Any]) -> dict[str, Any]:
        out = {
            "name": r["name"],
            "title": r["title"],
            "output_type": r["output_type"],
            "category_title": r["category_title"],
            "tags": r["tags"],
            "models": r["models"],
            "providers": r["providers"],
            "description": r["description"][:120],
        }
        if runnable:
            res = checked.get(r["name"])
            out["verdict"] = res["verdict"] if res else "unknown"
            out["missing_count"] = len(res["models"]["missing"]) if res else 0
        return out

    ls_warnings: list[str] = list(run_warnings)
    if runnable:
        for r in rows:
            res = checked.get(r["name"])
            if res:
                ls_warnings.extend(res.get("warnings") or [])
        # A folder shared by many templates warns once per template; report it once.
        ls_warnings = list(dict.fromkeys(ls_warnings))

    payload = {
        "total_in_gallery": total,
        "matched": matched,
        "shown": len(rows),
        "filters": {
            "type": type_,
            "category": category,
            "tag": tag,
            "model": model,
            "provider": provider,
            "name": name_sub,
        },
        "rows": [_row_out(r) for r in rows],
    }
    if local_only or runnable:
        payload["local_only"] = True
        payload["local_only_dropped"] = local_only_dropped
    if runnable:
        payload["runnable"] = True
        payload["warnings"] = ls_warnings

    if select is not None:
        from comfy_cli.selector import emit_selected

        return emit_selected(renderer, payload, select, command="templates ls")

    if renderer.is_pretty():
        from rich.table import Table

        from comfy_cli.output.sanitize import sanitize_markup

        if not rows:
            rprint("[dim]0 templates matched.[/dim]")
        else:
            tbl = Table(show_header=True, header_style="bold")
            tbl.add_column("name")
            tbl.add_column("type", style="dim")
            tbl.add_column("title")
            tbl.add_column("tags", style="dim")
            if runnable:
                tbl.add_column("verdict")
                tbl.add_column("missing", style="dim")
            _verdict_color = {
                "runnable": "green",
                "missing-models": "yellow",
                "api-required": "red",
                "unknown": "dim",
            }
            for r in rows:
                # Gallery text is untrusted: a stray `[/bold]` would raise MarkupError.
                cells = [
                    sanitize_markup(r["name"]),
                    sanitize_markup(r["output_type"]),
                    sanitize_markup(r["title"] or "(untitled)"),
                    sanitize_markup(", ".join(r["tags"])),
                ]
                if runnable:
                    res = checked.get(r["name"])
                    verdict = res["verdict"] if res else "unknown"
                    mc = len(res["models"]["missing"]) if res else 0
                    color = _verdict_color.get(verdict, "")
                    cells.append(f"[{color}]{verdict}[/{color}]" if color else verdict)
                    cells.append(str(mc))
                tbl.add_row(*cells)
            renderer.console().print(tbl)
            tail = f" (of {matched} matched, {total} in gallery)" if (matched != len(rows) or matched != total) else ""
            rprint(f"[dim]{len(rows)} template(s){tail}[/dim]")
            if runnable and ls_warnings:
                for w in ls_warnings:
                    rprint(f"  [yellow]⚠[/yellow] {sanitize_markup(w)}")
    knowledge.attach(
        payload,
        command="templates ls",
        queries=[x for x in (tag, name_sub, model) if x],
        templates=[r["name"] for r in rows],
        catalog_templates=all_names,
        thin=(matched - local_only_dropped == 0),
        qualified=any(payload["filters"].values()),
    )
    renderer.emit(payload, command="templates ls")


@app.command(
    "show",
    help="Show full details for a single template by name.",
)
@tracking.track_command("templates")
def show_cmd(
    name: Annotated[str, typer.Argument(help="Template name (e.g. 'image_flux2').")],
    gallery_path: Annotated[
        str | None,
        typer.Option("--gallery", show_default=False, help="Path to a local index.json."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-fetch from GitHub before showing."),
    ] = False,
):
    renderer = get_renderer()
    try:
        # Exact-name lookup: opt out of stale-while-revalidate so a template
        # added upstream since the cache went stale resolves on *this* call
        # rather than being reported not-found until a later background refresh.
        cats = _load_gallery(gallery_path, refresh=refresh, background_ok=False)
    except _GALLERY_LOAD_ERRORS as e:
        renderer.error(code="gallery_load_failed", message=str(e))
        raise typer.Exit(code=1) from e

    rows = _flatten_templates(cats)
    match = next((r for r in rows if r["name"] == name), None)
    if match is None:
        renderer.error(
            code="template_not_found",
            message=f"no template named {name!r}",
            hint="try `comfy templates ls --name <substring>` to search",
        )
        raise typer.Exit(code=1)

    if renderer.is_pretty():
        rprint(f"[bold]{match['name']}[/bold]")
        if match["title"]:
            rprint(f"  [dim]{match['title']}[/dim]")
        rprint(f"  type:        {match['output_type']}")
        rprint(f"  category:    {match['category_title']} ({match['group_category']})")
        if match["tags"]:
            rprint(f"  tags:        {', '.join(match['tags'])}")
        if match["models"]:
            rprint(f"  models:      {', '.join(match['models'])}")
        if match["providers"]:
            rprint(f"  providers:   {', '.join(match['providers'])}")
        if match["date"]:
            rprint(f"  date:        {match['date']}")
        if match["description"]:
            rprint("")
            rprint(match["description"])
    payload = {"template": match}
    knowledge.attach(payload, command="templates show", templates=[name], catalog_templates={r["name"] for r in rows})
    renderer.emit(payload, command="templates show")


@app.command("refresh", help="Re-download templates/index.json into the local cache.")
@tracking.track_command("templates")
def refresh_cmd():
    renderer = get_renderer()
    try:
        data = _fetch_gallery()
        # Validate BEFORE the cache is touched, same rule as `_load_gallery`.
        parsed = _parse_gallery(data)
    except _GALLERY_LOAD_ERRORS as e:
        # Same family `_load_gallery` routes: a non-200 (`RuntimeError`), a
        # non-JSON or wrong-shaped body, and an over-cap body
        # (`ResponseTooLarge`) all surface as this envelope, never a traceback.
        renderer.error(code="gallery_fetch_failed", message=str(e))
        raise typer.Exit(code=1) from e
    cache = _cache_path()
    # Persist exactly the way `_load_gallery` does — validated above, written
    # atomically, and never a bare `write_bytes`. This command used to clobber
    # the cache with whatever came back: a 200 carrying rate-limit HTML was
    # written verbatim, reported success, and then failed every subsequent
    # `templates ls` for the full TTL, with the stale-cache fallback unable to
    # help because the cache *was* the garbage.
    cache_error = _persist_cache(cache, data)
    if cache_error is not None:
        # Unlike the implicit TTL refresh, caching is the entire job here, so a
        # write failure is the command failing — not a detail to swallow.
        renderer.error(
            code="gallery_cache_write_failed",
            message=f"fetched the gallery but could not cache it: {cache_error}",
            hint=f"check permissions and free space on {cache.parent}",
        )
        raise typer.Exit(code=1)
    payload = {"path": str(cache), "bytes": len(data), "categories": len(parsed)}
    if renderer.is_pretty():
        rprint(f"[green]✓[/green] cached gallery to {cache} ({len(data)} bytes, {len(parsed)} categories)")
    renderer.emit(payload, command="templates refresh")


@app.command("_refresh-cache", hidden=True)
def _refresh_cache_cmd():
    """Hidden: the detached background gallery refresh (see
    ``_spawn_background_refresh``).

    Fetch + atomically persist only — no output, no telemetry, never a non-zero
    exit. It is spawned by ``templates ls/show/fetch`` when they serve a stale
    cache, so any failure (offline, rate-limit, garbage 200) must be swallowed:
    the foreground command already succeeded on the stale copy, and a bad body
    must not clobber the last-known-good cache.
    """
    try:
        data = _fetch_gallery()
        # Validate before persisting — never cache garbage. Reject both malformed
        # JSON (and non-UTF-8 bodies, via ValueError) and a valid-JSON-but-wrong-
        # shape body (``{"error": …}``, ``null``) that would poison the cache.
        _parse_gallery(data)
    except _GALLERY_LOAD_ERRORS:
        return
    _persist_cache(_cache_path(), data)


# Where the per-template workflow JSONs live on GitHub. The gallery index lists
# each template by ``name``; the corresponding workflow is at
# ``Comfy-Org/workflow_templates/templates/<name>.json``.
_TEMPLATE_WORKFLOW_URL = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{name}.json"


def _workflow_node_count(workflow: Any) -> int | None:
    """Count the nodes in a workflow, in either serialization format.

    Gallery templates ship in the *frontend* shape — ``{id, revision, nodes,
    links, …}`` — so a plain ``len(workflow)`` counts those wrapper keys and
    reports ~10 for every template regardless of its real size
    (``api_seedance2_0_r2v``, a 3-node workflow, read as 10). The frontend shape
    is identified by its ``nodes`` list; the API shape is a bare
    ``{node_id: {class_type, …}}`` map, where the key count *is* the node count.

    Subgraph interiors are deliberately not counted: this number exists so a
    caller can confirm the workflow it just fetched looks like the workflow it
    asked for, and that's the canvas-level count.
    """
    if not isinstance(workflow, dict):
        return None
    nodes = workflow.get("nodes")
    if isinstance(nodes, list):
        return len(nodes)
    return len(workflow)


def _resolve_template_models(wf: Any, input_path: str | None) -> dict[str, Any]:
    """Check a fetched template's model files against an OFFLINE catalog.

    Only with ``--input`` or ``COMFY_OBJECT_INFO_FILE``: a plain fetch stays
    one network read. A file the catalog lacks becomes its unique
    same-model, other-precision sibling (``model_substitutions``); one with no
    such sibling is reported with its closest options (``unavailable_models``)
    so the caller knows before ``validate`` does. A catalog that fails to load
    is reported, never fatal: the fetch itself succeeded.
    """
    if not isinstance(wf, dict) or not (input_path or os.environ.get("COMFY_OBJECT_INFO_FILE")):
        return {}
    from comfy_cli.cql.engine import DynamicGroupBindingError, Graph
    from comfy_cli.cql.loader import resilient_load_object_info
    from comfy_cli.model_variants import ModelVariantResolutionError, resolve_workflow_models

    try:
        graph = Graph.from_object_info(resilient_load_object_info(input_path=input_path))
    except Exception as e:  # noqa: BLE001 — a missing catalog only skips the check
        return {"model_check_skipped": f"could not load object_info: {e}"}
    try:
        subs, unavailable = resolve_workflow_models(wf, graph)
    except DynamicGroupBindingError as e:
        return {"model_check_skipped": f"could not bind saved widgets: {e}"}
    except ModelVariantResolutionError as e:
        return {"model_check_skipped": f"could not safely resolve promoted model widgets: {e}"}
    notes: dict[str, Any] = {}
    if subs:
        notes["model_substitutions"] = subs
    if unavailable:
        notes["unavailable_models"] = unavailable
        notes["unavailable_models_hint"] = (
            "these model files are not installed here and no other precision of them is, so this template will "
            "fail validate as fetched; `did_you_mean` names the closest installed files, but a different file is "
            "a different model: pick another template, or tell the user which model is missing"
        )
    return notes


def _fetch_template_workflow(name: str, *, timeout: float = 15.0) -> bytes:
    """Pull a single template's workflow JSON from the active source (the target
    ComfyUI's ``/templates/`` when one is explicit, else GitHub main)."""
    base, is_local = _templates_source()
    quoted = urllib.parse.quote(name, safe="")
    url = f"{base}/{quoted}.json" if base else _TEMPLATE_WORKFLOW_URL.format(name=quoted)
    req = _templates_request(url, base, is_local)
    with plain_urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"template workflow fetch failed: HTTP {resp.status}")
        return read_capped(resp, url)


@app.command(
    "fetch",
    help=(
        "Fetch a template's workflow JSON from the curated gallery. "
        "Verifies the name against the gallery index first, then pulls "
        "templates/<name>.json from Comfy-Org/workflow_templates."
    ),
)
@tracking.track_command("templates")
def fetch_cmd(
    name: Annotated[str, typer.Argument(help="Template name (matches `comfy templates ls` rows).")],
    out: Annotated[
        str | None,
        typer.Option("--out", "-o", show_default=False, help="Write to this file instead of stdout."),
    ] = None,
    gallery_path: Annotated[
        str | None,
        typer.Option("--gallery", show_default=False, help="Path to a local index.json (skips the cache + fetch)."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-fetch the gallery index from GitHub before resolving."),
    ] = False,
    emit_ops: Annotated[
        bool,
        typer.Option(
            "--emit-ops",
            help=(
                "Also emit `ops`: the stamped op batch that turns the file being replaced INTO this "
                "template (delete_node + add_node + connect, frozen vocabulary). Replays through a merge "
                "consumer AND is a legal `comfy workflow apply --ops` batch. Omitted, with `ops_skipped` "
                "saying why, for templates the vocabulary cannot express (subgraphs, groups)."
            ),
        ),
    ] = False,
    actor: Annotated[str, typer.Option("--actor", help="Op author id for --emit-ops (CRDT stamping).")] = "cli",
    base_version: Annotated[
        int, typer.Option("--base-version", help="Draft version the emitted ops are stamped against.")
    ] = 0,
    input_path: Annotated[
        str | None,
        typer.Option(
            "--input",
            show_default=False,
            help=(
                "object_info JSON to check the template's model files against (default: COMFY_OBJECT_INFO_FILE). "
                "A file the server lacks is swapped for the one same-model file in another precision, if there is one."
            ),
        ),
    ] = None,
):
    renderer = get_renderer()

    # `--out ""` is not a writable path — treat it as "no file requested" so the
    # write branch and the envelope ride-along agree. Left divergent, an empty
    # string is falsy (nothing written to disk) yet not None (workflow omitted
    # from the envelope), and the fetched workflow vanishes entirely.
    out = out or None

    # Resolve against the gallery index first so we surface "no such template"
    # with the same close_matches affordance the rest of the CLI uses, instead
    # of letting the user hit a raw GitHub 404. Exact-name lookup, so opt out of
    # stale-while-revalidate (background_ok=False): a template added upstream
    # since the cache went stale must resolve now, not on a later call.
    try:
        cats = _load_gallery(gallery_path, refresh=refresh, background_ok=False)
    except _GALLERY_LOAD_ERRORS as e:
        renderer.error(code="gallery_load_failed", message=str(e))
        raise typer.Exit(code=1) from e

    rows = _flatten_templates(cats)
    match = next((r for r in rows if r["name"] == name), None)
    if match is None:
        # Build a small list of close matches so the agent can self-correct.
        lower = name.lower()
        close = [r["name"] for r in rows if lower in r["name"].lower()][:5]
        renderer.error(
            code="template_not_found",
            message=f"no template named {name!r} in the gallery",
            hint="try `comfy templates ls --name <substring>` to search",
            details={"close_matches": close},
        )
        raise typer.Exit(code=1)

    try:
        body = _fetch_template_workflow(name)
    # ``RuntimeError`` (a 2xx-but-not-200 status) and ``ResponseTooLarge`` (an
    # over-cap body) are the same class of upstream misbehaviour as a URLError
    # and belong in the same envelope, not in an uncaught traceback.
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError, ResponseTooLarge) as e:
        status = getattr(e, "code", None)
        renderer.error(
            code="template_fetch_failed",
            message=f"failed to fetch workflow for {name!r}: {e}",
            hint=(
                "the gallery index references a template whose workflow JSON "
                "is missing upstream — report at "
                "https://github.com/Comfy-Org/workflow_templates/issues"
                if status == 404
                else "check network connectivity"
            ),
            details={"status": status} if status else None,
        )
        raise typer.Exit(code=1) from e

    # Parse so we (a) validate it's well-formed JSON and (b) can report the
    # node count in the envelope without re-reading.
    try:
        wf = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        renderer.error(
            code="template_workflow_invalid_json",
            message=f"upstream returned non-JSON for {name!r}: {e}",
            hint="report at https://github.com/Comfy-Org/workflow_templates/issues",
        )
        raise typer.Exit(code=1) from e

    # The graph this fetch is REPLACING, read before the write clobbers it —
    # `--emit-ops` needs it to emit the delete_node half of the batch. Only read
    # when asked: an unparseable file at the target is not an error for a plain
    # fetch (it is about to be overwritten), so it must not become one here.
    previous: dict[str, Any] = {}
    if emit_ops and out:
        try:
            loaded = json.loads(Path(out).expanduser().read_text(encoding="utf-8"))
            previous = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            previous = {}

    model_notes = _resolve_template_models(wf, input_path)
    if model_notes.get("model_substitutions"):
        body = json.dumps(wf, ensure_ascii=False, indent=2).encode("utf-8")

    if out:
        out_path = Path(out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(body)
        target_repr = str(out_path)
    else:
        # In JSON mode, the renderer's emit() is the only thing on stdout — the
        # raw workflow goes into the envelope under data.workflow. In pretty
        # mode we print it to stdout so the user can pipe it.
        if renderer.is_pretty():
            import sys

            sys.stdout.write(body.decode("utf-8"))
            sys.stdout.write("\n")
        target_repr = "stdout"

    payload = {
        "name": name,
        "title": match["title"],
        "output_type": match["output_type"],
        "out": target_repr,
        "bytes": len(body),
        "node_count": _workflow_node_count(wf),
        **model_notes,
    }
    if not out:
        # No file was written, so the JSON envelope is the only place the caller
        # can get the workflow — emit() owns stdout in JSON mode, so without this
        # the fetch would produce nothing but metadata.
        payload["workflow"] = wf
    if emit_ops:
        # A bulk writer that emits ops stops being a whole-document replacement:
        # the consumer folds the batch into the document it already has, so the
        # replaced canvas keeps ONE identity and an attributed history instead of
        # being re-seeded (op-vocabulary-v1 §8.6). Failure is NOT fatal — the
        # fetch itself succeeded and the file is written; the consumer falls back
        # to whatever it did before ops existed, and `ops_skipped` says why.
        try:
            payload["ops"] = workflow_ops.replace_ops(previous, wf, actor=actor, base_version=base_version)
        except workflow_ops.NotExpressibleError as e:
            payload["ops_skipped"] = str(e)
    if renderer.is_pretty() and out:
        rprint(f"[green]✓[/green] wrote {len(body):,} bytes ({payload['node_count']} nodes) to {target_repr}")
    renderer.emit(payload, command="templates fetch")


# ---------------------------------------------------------------------------
# templates get — resolve by ls filters + fetch in ONE call
# ---------------------------------------------------------------------------

# The ONLY filter vocabulary `get --where` accepts: exactly the `templates ls`
# flags, mapped onto the same `_matches` kwargs — no new query language. Keep
# this in lockstep with `_matches`' signature.
_GET_FILTER_KEYS = {
    "type": "type_",
    "category": "category",
    "tag": "tag",
    "model": "model",
    "provider": "provider",
    "name": "name_sub",
}


def _parse_get_filters(renderer, where: list[str]) -> dict[str, str | None]:
    """Parse repeatable ``--where key=value`` pairs into `_matches` kwargs.

    Strict: a pair without ``=``, an empty/unknown key, or no filters at all is
    an error — a filterless `get` is just `ls`, and would always be ambiguous.
    """
    filters: dict[str, str | None] = {v: None for v in _GET_FILTER_KEYS.values()}
    valid = ", ".join(sorted(_GET_FILTER_KEYS))
    if not where:
        renderer.error(
            code="template_filter_invalid",
            message="`templates get` needs at least one --where filter to resolve a single template",
            hint=f"pass --where key=value (repeatable); keys: {valid} — same semantics as `templates ls`",
        )
        raise typer.Exit(code=1)
    for raw in where:
        key, sep, value = raw.partition("=")
        key = key.strip()
        if not sep or not key:
            renderer.error(
                code="template_filter_invalid",
                message=f"--where must be key=value, got {raw!r}",
                hint=f"keys: {valid} — e.g. --where type=video --where tag=API",
            )
            raise typer.Exit(code=1)
        if key not in _GET_FILTER_KEYS:
            renderer.error(
                code="template_filter_invalid",
                message=f"unknown --where key {key!r}",
                hint=f"keys: {valid} — same semantics as the `templates ls` flags",
                details={"key": key, "valid_keys": sorted(_GET_FILTER_KEYS)},
            )
            raise typer.Exit(code=1)
        filters[_GET_FILTER_KEYS[key]] = value
    return filters


def _get_near_misses(rows: list[dict[str, Any]], filters: dict[str, str | None]) -> list[dict[str, Any]]:
    """Leave-one-out suggestions for a zero-match filter set: for each active
    filter, what would have matched with that one filter dropped. Reuses
    `_matches` verbatim, so the suggestions obey exactly the ls semantics."""
    active = {k: v for k, v in filters.items() if v is not None}
    key_by_kwarg = {v: k for k, v in _GET_FILTER_KEYS.items()}
    near: list[dict[str, Any]] = []
    if len(active) < 2 and "name_sub" not in active:
        # With a single non-name filter there is nothing useful to relax against.
        return near
    for dropped in active:
        relaxed = dict(filters)
        relaxed[dropped] = None
        names = [r["name"] for r in rows if _matches(r, **relaxed)][:5]
        if names:
            near.append({"without": key_by_kwarg[dropped], "names": names})
    return near


@app.command(
    "get",
    help=(
        "Resolve ONE template by `templates ls` filters and fetch its workflow in the same call. "
        "Filters are repeatable `--where key=value` pairs (keys: type, category, tag, model, "
        "provider, name — identical semantics to the `templates ls` flags). Errors when zero "
        "or more than one template matches."
    ),
)
@tracking.track_command("templates")
def get_cmd(
    where: Annotated[
        list[str] | None,
        typer.Option(
            "--where",
            "-w",
            metavar="KEY=VALUE",
            show_default=False,
            help="Filter (repeatable): type=…, category=…, tag=…, model=…, provider=…, name=…",
        ),
    ] = None,
    gallery_path: Annotated[
        str | None,
        typer.Option("--gallery", show_default=False, help="Path to a local index.json (skips the cache + fetch)."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-fetch the gallery index from GitHub before resolving."),
    ] = False,
):
    """Fuse `templates ls` (find) + `templates fetch` (get) into one hop.

    Agent loops typically run ls → fetch with the name copied verbatim; `get`
    resolves the same filter predicates and, when exactly ONE template matches,
    returns its workflow in the same envelope `fetch` uses.
    """
    from comfy_cli import where as where_module

    renderer = get_renderer()
    # Keep --where key=value as filters. A standalone deployment token is a route.
    terms = []
    decision = None
    for value in where or ():
        if "=" not in value and value.lower().startswith(("deployment:", "dep-", "dep_")):
            route = where_module.resolve_default_or_exit(value, command="templates get")
            if decision and decision.raw != route.raw:
                renderer.error(code="where_invalid", message="conflicting --where deployment targets")
                raise typer.Exit(1)
            decision = route
        else:
            if "=" not in value:
                try:
                    where_module.parse_target(value, source="flag")
                except where_module.WhereUnsupportedError as exc:
                    raise where_module.where_error_exit(exc, command="templates get") from exc
                except ValueError:
                    pass
            terms.append(value)
    decision = decision or where_module.ambient_deployment(command="templates get")
    filters = _parse_get_filters(renderer, terms)

    try:
        cats = _load_gallery(gallery_path, refresh=refresh)
    except _GALLERY_LOAD_ERRORS as e:
        renderer.error(code="gallery_load_failed", message=str(e))
        raise typer.Exit(code=1) from e

    rows = _flatten_templates(cats)
    matched = [r for r in rows if _matches(r, **filters)]
    shown_filters = {k: filters[v] for k, v in _GET_FILTER_KEYS.items()}

    if not matched:
        near = _get_near_misses(rows, filters)
        near_hint = "; ".join(f"drop {n['without']}= to match {', '.join(n['names'])}" for n in near[:2])
        renderer.error(
            code="template_not_found",
            message=f"no template matches {shown_filters}",
            hint=near_hint or "relax a filter, or browse with `comfy templates ls`",
            details={"filters": shown_filters, "near_misses": near},
        )
        raise typer.Exit(code=1)

    if len(matched) > 1:
        candidates = [
            {
                "name": r["name"],
                "title": r["title"],
                "output_type": r["output_type"],
                "tags": r["tags"],
                "models": r["models"],
            }
            for r in matched[:10]
        ]
        renderer.error(
            code="template_ambiguous",
            message=f"{len(matched)} templates match {shown_filters}; `get` needs exactly one",
            hint="add another --where filter (e.g. name=<substring>) to narrow to a single template",
            details={"filters": shown_filters, "matched": len(matched), "candidates": candidates},
        )
        raise typer.Exit(code=1)

    match = matched[0]
    name = match["name"]

    # From here down this is `fetch` with no --out: same fetch helper, same
    # error envelopes, workflow riding in the envelope (or pretty stdout).
    try:
        body = _fetch_template_workflow(name)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError, ResponseTooLarge) as e:
        status = getattr(e, "code", None)
        renderer.error(
            code="template_fetch_failed",
            message=f"failed to fetch workflow for {name!r}: {e}",
            hint=(
                "the gallery index references a template whose workflow JSON "
                "is missing upstream — report at "
                "https://github.com/Comfy-Org/workflow_templates/issues"
                if status == 404
                else "check network connectivity"
            ),
            details={"status": status} if status else None,
        )
        raise typer.Exit(code=1) from e

    try:
        wf = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        renderer.error(
            code="template_workflow_invalid_json",
            message=f"upstream returned non-JSON for {name!r}: {e}",
            hint="report at https://github.com/Comfy-Org/workflow_templates/issues",
        )
        raise typer.Exit(code=1) from e

    payload = {
        "name": name,
        "title": match["title"],
        "output_type": match["output_type"],
        "filters": shown_filters,
        "bytes": len(body),
        "node_count": _workflow_node_count(wf),
        "workflow": wf,
    }
    if decision:
        check = _deployment_template_check(renderer, decision, match, wf)
        payload.update(check)
    if renderer.is_pretty():
        # Pipeable, exactly like `fetch` with no --out.
        import sys

        sys.stdout.write(body.decode("utf-8"))
        sys.stdout.write("\n")
    knowledge.attach(payload, command="templates get", templates=[name], catalog_templates={r["name"] for r in rows})
    renderer.emit(payload, command="templates get")


# ---------------------------------------------------------------------------
# templates check — per-template runnable/missing/api-required/unknown verdict
# ---------------------------------------------------------------------------


def _template_workflow_cache_path(name: str) -> Path:
    """Where a fetched per-template workflow JSON is cached. Same base-dir logic
    as :func:`_cache_path`, one file per template under ``gallery/templates``.

    ``name`` comes from the (untrusted) gallery index, so it's URL-encoded the
    same way :func:`_fetch_template_workflow` encodes it for the fetch URL —
    ``quote(..., safe="")`` turns any ``/`` or ``..`` segment into ``%2F``/``..``
    with no path separators, keeping the file strictly inside ``gallery/templates``.
    """
    safe_name = urllib.parse.quote(name, safe="")
    return _source_cache_dir() / "templates" / f"{safe_name}.json"


def _cached_workflow_usable(cache_path: Path) -> bool:
    """A cached per-template workflow is reused only while it is at least as new
    as its source's gallery index. A refreshed index (every TTL, or after the
    target ComfyUI rolled its template package back or forward) makes every older
    workflow copy a miss, so ``check``/``ls --runnable`` never judge a graph the
    target no longer serves."""
    try:
        wf_mtime = cache_path.stat().st_mtime
    except OSError:
        return False
    try:
        return wf_mtime >= _cache_path().stat().st_mtime
    except OSError:
        return True  # no index cached (e.g. --gallery <path>): keep the old behavior


def _iter_workflow_nodes(wf: dict[str, Any]):
    """Yield every node dict in a UI-format workflow: top-level ``nodes`` first,
    then the nodes inside each subgraph *definition*.

    The subgraph walk is mandatory — modern templates (e.g. ``image_z_image_turbo``)
    carry their model references only inside subgraph definitions, so a top-level
    walk alone would report them as having zero model requirements.
    """
    if not isinstance(wf, dict):
        return
    top = wf.get("nodes")
    if isinstance(top, list):
        for node in top:
            if isinstance(node, dict):
                yield node
    definitions = wf.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    if isinstance(subgraphs, list):
        for sg in subgraphs:
            if not isinstance(sg, dict):
                continue
            sg_nodes = sg.get("nodes")
            if isinstance(sg_nodes, list):
                for node in sg_nodes:
                    if isinstance(node, dict):
                        yield node


def _collect_model_requirements(wf: dict[str, Any]) -> list[dict[str, str]]:
    """Gather every ``node["properties"]["models"]`` entry across top-level and
    subgraph nodes. Each entry is normalized to ``{name, directory, url}`` and
    deduped by ``(directory, name)`` preserving first-seen order.
    """
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for node in _iter_workflow_nodes(wf):
        props = node.get("properties")
        if not isinstance(props, dict):
            continue
        models = props.get("models")
        if not isinstance(models, list):
            continue
        for m in models:
            if not isinstance(m, dict):
                continue
            name = str(m.get("name") or "")
            directory = str(m.get("directory") or "")
            if not name:
                # A model ref with no filename isn't matchable against a folder
                # listing — keeping it would always report a phantom empty-name
                # "missing" model and wrongly flip the verdict to missing-models.
                continue
            key = (directory, name)
            if key in seen:
                continue
            seen.add(key)
            out.append({"name": name, "directory": directory, "url": str(m.get("url") or "")})
    return out


def _collect_node_class_types(wf: dict[str, Any]) -> list[str]:
    """Distinct ``node["type"]`` values across top-level + subgraph nodes.

    For a regular node this is the ComfyUI class name (``CheckpointLoaderSimple``);
    for a subgraph *instance* it's the definition UUID (never loader-ish, never in
    object_info), which is why the loader/api heuristics simply skip those.
    """
    seen: set[str] = set()
    out: list[str] = []
    for node in _iter_workflow_nodes(wf):
        t = node.get("type")
        if isinstance(t, str) and t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _basename(path: str) -> str:
    """Last path segment of a folder-relative listing entry. Model folder
    listings return paths that may include subdirectories (``sdxl/model.safetensors``)
    and always use ``/`` on the wire; also tolerate a stray backslash defensively.
    """
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _list_local_folder(target, folder: str) -> list[str] | None:
    """List file paths in ``/models/<folder>`` on the local server.

    Returns the folder-relative names, or ``None`` if the folder 404s (a
    custom-node folder like ``SEEDVR2`` that ComfyUI doesn't register). Connection
    errors (server not running) and other HTTP errors propagate to the caller.
    """
    # Reuse the exact target/URL plumbing `comfy models list-folder` uses.
    from comfy_cli.command.models.search import _http_get_json, _models_path_parts

    url = target.url(*_models_path_parts(target), urllib.parse.quote(folder, safe=""))
    try:
        data = _http_get_json(url, target)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    names: list[str] = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                n = entry.get("name", "")
            elif isinstance(entry, str):
                n = entry
            else:
                n = ""
            if n:
                names.append(n)
    return names


def _template_is_api_by_index(name: str, tags: list[str]) -> bool:
    """Index-only API heuristic: an ``api_*`` template name, or an ``API`` tag."""
    if name.startswith("api_"):
        return True
    return any(str(t).strip().lower() == "api" for t in tags)


def _compute_verdict(*, api_dependent: bool, missing: list, required_count: int, node_types: list[str]) -> str:
    """Verdict precedence: api-required > missing-models > runnable > unknown."""
    if api_dependent:
        return "api-required"
    if missing:
        return "missing-models"
    if required_count > 0:
        # Every referenced model resolved on disk.
        return "runnable"
    # Zero model references: runnable only if nothing looks like it *should* load
    # a model; otherwise we genuinely can't tell (loader with no declared models).
    loaderish = any("loader" in (t or "").lower() for t in node_types)
    return "unknown" if loaderish else "runnable"


class TemplateCheckError(Exception):
    """A template-check failure, carrying the fields of its error envelope."""

    def __init__(self, code: str, message: str, *, hint: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details


def _gallery_rows(gallery_path: str | None, *, refresh: bool) -> list[dict[str, Any]]:
    try:
        cats = _load_gallery(gallery_path, refresh=refresh, background_ok=False)
    except _GALLERY_LOAD_ERRORS as e:
        raise TemplateCheckError("gallery_load_failed", str(e)) from e
    return _flatten_templates(cats)


def _template_workflow(
    name: str, rows: list[dict[str, Any]], *, refresh: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve ``name`` against the gallery ``rows`` and return ``(row, workflow)``,
    reading the workflow JSON from the per-template cache or fetching it."""
    match = next((r for r in rows if r["name"] == name), None)
    if match is None:
        lower = name.lower()
        close = [r["name"] for r in rows if lower in r["name"].lower()][:5]
        raise TemplateCheckError(
            "template_not_found",
            f"no template named {name!r} in the gallery",
            hint="try `comfy templates ls --name <substring>` to search",
            details={"close_matches": close},
        )

    cache_path = _template_workflow_cache_path(name)
    body: bytes | None = None
    if not refresh and _cached_workflow_usable(cache_path):
        try:
            body = cache_path.read_bytes()
        except OSError:
            body = None
    if body is None:
        try:
            body = _fetch_template_workflow(name)
        except (urllib.error.URLError, OSError, RuntimeError, ResponseTooLarge) as e:
            status = getattr(e, "code", None)
            raise TemplateCheckError(
                "template_fetch_failed",
                f"failed to fetch workflow for {name!r}: {e}",
                hint=(
                    "the gallery index references a template whose workflow JSON "
                    "is missing upstream — report at "
                    "https://github.com/Comfy-Org/workflow_templates/issues"
                    if status == 404
                    else "check network connectivity"
                ),
                details={"status": status} if status else None,
            ) from e
        # Write atomically: a truncated file (interrupted write / full disk) would
        # otherwise be trusted by the read path above on the next non-refresh run
        # and fail `template_workflow_invalid_json` until the user passed --refresh.
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.parent / f"{cache_path.name}.{os.getpid()}.tmp"
            try:
                tmp_path.write_bytes(body)
                os.replace(tmp_path, cache_path)
            except OSError:
                tmp_path.unlink(missing_ok=True)
                raise
        except OSError:
            pass  # a non-writable cache dir must not fail the check

    try:
        wf = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
        raise TemplateCheckError(
            "template_workflow_invalid_json",
            f"template workflow for {name!r} is not valid JSON: {e}",
            hint="re-run with --refresh to re-fetch, or report upstream",
        ) from e
    if not isinstance(wf, dict):
        raise TemplateCheckError(
            "template_workflow_invalid_json",
            f"template workflow for {name!r} is not a JSON object",
            hint="re-run with --refresh to re-fetch, or report upstream",
        )
    return match, wf


def _match_local_models(
    required: list[dict[str, str]], listings: dict[str, list[str] | None]
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Split ``required`` into ``(present, missing, warnings)`` against the local
    server's model folders, matching by basename.

    ``listings`` caches each folder's listing by directory, so a caller checking
    several templates lists a shared folder once.
    """
    warnings: list[str] = []
    present: list[str] = []
    missing: list[dict[str, str]] = []
    if not required:
        return present, missing, warnings

    from comfy_cli.command.models.search import _is_walkable_folder_name
    from comfy_cli.target import resolve_target

    target = resolve_target(where="local")
    try:
        for directory in dict.fromkeys(req["directory"] for req in required):
            if not _is_walkable_folder_name(directory):
                # Not addressable as a `/models/<folder>` segment — treat as absent.
                listings[directory] = None
                warnings.append(
                    f"model directory {directory!r} isn't a valid model folder — its files are reported missing"
                )
                continue
            if directory not in listings:
                listings[directory] = _list_local_folder(target, directory)
            if listings[directory] is None:
                warnings.append(
                    f"model folder {directory!r} not found on the local server "
                    f"(custom-node folder?) — its files are reported missing"
                )
    except ResponseTooLarge as e:
        raise TemplateCheckError(
            code="model_listing_too_large",
            message=f"a local model folder listing is over the response size cap: {e}",
            hint="check that the server on this host:port is ComfyUI",
        ) from e
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise TemplateCheckError(
            "server_not_running",
            f"local ComfyUI server is unreachable, cannot check installed models: {e}",
            hint=local_unreachable_hint(e, target.base_url),
        ) from e

    for req in required:
        listing = listings.get(req["directory"])
        # Normalize BOTH sides: a model ref may itself carry a subfolder
        # (e.g. ``SDXL/model.safetensors``, as ComfyUI loader widgets emit),
        # so compare basenames on the required side too.
        req_base = _basename(req["name"])
        if listing and any(_basename(entry) == req_base for entry in listing):
            present.append(req["name"])
        else:
            missing.append(dict(req))
    return present, missing, warnings


def _persist_template_workflow(cache_path: Path, body: bytes) -> None:
    """Atomically write a fetched per-template workflow JSON into its cache slot.

    Best-effort: a non-writable cache dir (read-only image, full disk) must never
    fail the caller once we already hold valid data. The temp filename carries
    both the pid *and* the thread id so the ``ls --runnable`` ThreadPool can't
    collide two concurrent writers, and a partial temp file is unlinked on error
    so the read path never trusts a truncated body on the next run.
    """
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.parent / f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_path.write_bytes(body)
            os.replace(tmp_path, cache_path)
        except OSError:
            tmp_path.unlink(missing_ok=True)
            raise
    except OSError:
        pass


def _parse_workflow_body(body: bytes) -> tuple[dict[str, Any] | None, str | None]:
    """Decode a per-template workflow body into ``(workflow, error)``.

    ``error`` is a human string when the body is not a UI-format workflow
    (malformed, non-UTF-8, too deeply nested, a JSON non-object, or an object with
    no ``nodes`` list — an error payload like ``{"error": "rate limited"}`` would
    otherwise check as a zero-node ``runnable`` template). The batch
    ``ls --runnable`` path turns that into a per-template ``unknown`` verdict
    rather than aborting the listing.
    """
    try:
        wf = json.loads(body)
    except (ValueError, RecursionError) as e:  # JSONDecodeError/UnicodeDecodeError are ValueErrors
        return None, f"workflow is not valid JSON: {e}"
    if not isinstance(wf, dict):
        return None, "workflow is not a JSON object"
    if not isinstance(wf.get("nodes"), list):
        return None, "workflow has no `nodes` list (not a ComfyUI workflow)"
    return wf, None


def _fetch_and_cache_workflow(name: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch one template's workflow, cache it, and parse it — for the batch path.

    Returns ``(workflow, error)``; every failure (network, non-200, over-cap
    body, bad JSON) is caught and returned as an ``error`` string so a single
    template's failure degrades to ``unknown`` and never aborts the whole
    ``ls --runnable`` run (or, in the ThreadPool, propagates out of a worker).
    """
    try:
        body = _fetch_template_workflow(name)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError, ResponseTooLarge) as e:
        return None, f"failed to fetch workflow: {e}"
    wf, err = _parse_workflow_body(body)
    # Only a parseable body earns a cache slot, so a bad upstream response is
    # re-fetched next run instead of being served from cache forever.
    if wf is not None:
        _persist_template_workflow(_template_workflow_cache_path(name), body)
    return wf, err


def _batch_load_workflows(names: list[str], *, refresh: bool) -> dict[str, tuple[dict[str, Any] | None, str | None]]:
    """Resolve each template's workflow, reusing the phase-1 per-template cache and
    fetching misses concurrently.

    Returns ``{name: (workflow, error)}``. A cache hit (unless ``refresh``) is a
    plain synchronous read; misses are fetched through a bounded
    ``ThreadPoolExecutor`` (``max_workers=8``) so a cold first run over ~300 small
    JSON files is tolerable while a warmed cache is all local reads. ``refresh``
    bypasses the cache read so ``--refresh`` re-fetches workflows as well as the
    index.
    """
    results: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
    to_fetch: list[str] = []
    for name in names:
        cache_path = _template_workflow_cache_path(name)
        body: bytes | None = None
        if not refresh and _cached_workflow_usable(cache_path):
            try:
                body = cache_path.read_bytes()
            except OSError:
                body = None
        if body is not None:
            wf, err = _parse_workflow_body(body)
            if wf is not None:
                results[name] = (wf, err)
                continue
        # Miss, --refresh, or an unparseable (corrupt/truncated) cache entry → fetch.
        to_fetch.append(name)

    if to_fetch:
        pool = ThreadPoolExecutor(max_workers=8)
        try:
            futures = {pool.submit(_fetch_and_cache_workflow, name): name for name in to_fetch}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    results[name] = fut.result()
                except Exception as e:
                    # A worker crash is one template's `unknown`, never a run abort.
                    results[name] = (None, f"failed to fetch workflow: {e}")
        finally:
            # Ctrl-C mid-run drops the queued fetches instead of draining them all.
            pool.shutdown(wait=True, cancel_futures=True)
    return results


def _list_model_folders(
    target, directories: list[str], warnings: list[str] | None = None
) -> dict[str, list[str] | None]:
    """List each distinct model directory ONCE on the local server.

    ``directories`` is deduped by the caller; unaddressable names (any that
    ``_is_walkable_folder_name`` rejects) are skipped here and left out of the
    returned mapping — :func:`_check_template` re-derives the "isn't a valid model
    folder" warning for them from the directory string, so listing them would only
    waste a request. A folder that 404s maps to ``None`` (custom-node folder). Any
    other HTTP error degrades just that folder to ``None`` too, with a warning
    naming the status appended to ``warnings``. Server-unreachable errors
    propagate to the caller.
    """
    from comfy_cli.command.models.search import _is_walkable_folder_name

    listings: dict[str, list[str] | None] = {}
    for directory in directories:
        if not _is_walkable_folder_name(directory):
            continue
        try:
            listings[directory] = _list_local_folder(target, directory)
        except urllib.error.HTTPError as e:
            # The server answered, so it is reachable: one folder's error is not a run abort.
            listings[directory] = None
            if warnings is not None:
                warnings.append(
                    f"listing model folder {directory!r} failed with HTTP {e.code} — its files are reported missing"
                )
    return listings


def _check_template(
    row: dict[str, Any],
    wf: dict[str, Any],
    listings: dict[str, list[str] | None],
    *,
    graph: Any = None,
    requirements: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Phase-1 runnable verdict for ONE template — the core shared by ``check``
    and ``ls --runnable``.

    * ``row`` is the flattened gallery row (for ``name``/``title``/``tags``/
      ``requires_custom_nodes``).
    * ``wf`` is the parsed workflow JSON object.
    * ``listings`` maps a model directory name to the local server's file listing
      for it (``None`` = the folder 404s / wasn't listable), pre-fetched ONCE per
      distinct directory by the caller so a batch run lists each folder a single
      time rather than once per template.
    * ``graph`` is an optional pre-loaded object_info ``Graph`` for the
      object_info API-node tier; ``None`` restricts the API signal to the index
      heuristic (name / ``API`` tag).

    Returns the verdict dict the payload/table are built from. It never raises for
    a well-formed workflow: an unlistable directory surfaces as ``missing`` plus a
    warning, exactly as the single-template ``check`` does.
    """
    name = row.get("name") or ""
    required = requirements if requirements is not None else _collect_model_requirements(wf)
    node_types = _collect_node_class_types(wf)

    # API dependence: index heuristic, upgraded by object_info when a graph is
    # available. Mirrors `check`'s two-tier logic verbatim.
    api_dependent = _template_is_api_by_index(name, row.get("tags") or [])
    api_source = "index"
    api_nodes: list[str] = []
    if graph is not None:
        try:
            api_nodes = [cls for cls in node_types if (m := graph.node(cls)) is not None and m.is_api_node]
        except Exception:
            # A partial/failed object_info scan must leave `source` reflecting the
            # index heuristic, not claim object_info for a verdict it didn't make.
            api_nodes = []
        if api_nodes:
            api_source = "object_info"
            api_dependent = True

    # Installed intersection against the pre-fetched listings. Warnings are
    # per-directory (deduped) and re-derived from the directory string so this is
    # a pure function of (row, wf, listings) — no second network call.
    warnings: list[str] = []
    present: list[str] = []
    missing: list[dict[str, str]] = []
    from comfy_cli.command.models.search import _is_walkable_folder_name

    warned_dirs: set[str] = set()
    for req in required:
        directory = req["directory"]
        if not _is_walkable_folder_name(directory):
            if directory not in warned_dirs:
                warnings.append(
                    f"model directory {directory!r} isn't a valid model folder — its files are reported missing"
                )
                warned_dirs.add(directory)
            missing.append(dict(req))
            continue
        listing = listings.get(directory)
        if listing is None:
            if directory not in warned_dirs:
                warnings.append(
                    f"model folder {directory!r} not found on the local server "
                    f"(custom-node folder?) — its files are reported missing"
                )
                warned_dirs.add(directory)
            missing.append(dict(req))
            continue
        # Normalize BOTH sides: a model ref may itself carry a subfolder.
        req_base = _basename(req["name"])
        if any(_basename(entry) == req_base for entry in listing):
            present.append(req["name"])
        else:
            missing.append(dict(req))

    custom_nodes_required = list(row.get("requires_custom_nodes") or [])
    verdict = _compute_verdict(
        api_dependent=api_dependent,
        missing=missing,
        required_count=len(required),
        node_types=node_types,
    )
    return {
        "name": name,
        "title": row.get("title") or "",
        "verdict": verdict,
        "models": {"required": len(required), "present": present, "missing": missing},
        "api": {"dependent": api_dependent, "source": api_source, "api_nodes": api_nodes},
        "custom_nodes_required": custom_nodes_required,
        "warnings": warnings,
    }


def _deployment_template_check(renderer, decision, row, wf):
    from comfy_cli import where, workflow_coverage
    from comfy_cli.command.models.search import deployment_model_folders
    from comfy_cli.cql.engine import Graph
    from comfy_cli.deployment_target import load_context
    from comfy_cli.workflow_to_api import WorkflowConversionError

    context = load_context(decision, renderer=renderer, command=renderer.command)
    catalog = context.catalog
    graph = Graph.from_object_info(catalog.object_info)
    try:
        uses = workflow_coverage.find_uses(wf, catalog.object_info)
    except (ValueError, WorkflowConversionError) as exc:
        renderer.error(
            code="workflow_conversion_failed",
            message=str(exc),
            details=where.deployment_preflight_details(decision, catalog_result=catalog),
        )
        raise typer.Exit(1) from exc
    from comfy_cli.command.workflow_models import release_model_files

    required = _collect_model_requirements(wf)
    seen = {(req["directory"], _basename(req["name"])) for req in required}
    workflow_coverage.add_sources(uses["models"], wf, None)
    for model in uses["models"]:
        key = (model["folder"], model["filename"])
        if model["folder"] and key not in seen:
            seen.add(key)
            required.append({"directory": model["folder"], "name": model["value"], "url": model["url"] or ""})
    folders = deployment_model_folders(context, renderer) if required else {}
    if required:
        for folder, files in release_model_files(catalog, renderer, decision).items():
            folders.setdefault(folder, set()).update(files)
    listings = {req["directory"]: sorted(folders.get(req["directory"], ())) for req in required}
    payload = _check_template(row, wf, listings, graph=graph, requirements=required)
    if catalog.coverage != "complete":
        payload["models"]["missing"] = []
        payload["verdict"] = "unknown"
        payload["warnings"] = ["The Release catalogue cannot prove missing nodes or models."]
    else:
        missing = sorted(set(uses["nodes"]) - catalog.object_info.keys())
        payload["nodes_missing"] = missing
        if missing:
            payload["verdict"] = "unknown"
            payload["warnings"].append("Absent from the Release catalogue: " + ", ".join(missing))
    return where.attach_deployment_target_fields(payload, decision=decision, catalog_result=catalog)


def _unknown_verdict(row: dict[str, Any], reason: str) -> dict[str, Any]:
    """A synthetic ``unknown`` verdict for a template whose workflow could not be
    fetched or parsed — so a single template's failure degrades to a warning row
    in ``ls --runnable`` instead of aborting the whole listing."""
    name = row.get("name") or ""
    return {
        "name": name,
        "title": row.get("title") or "",
        "verdict": "unknown",
        "models": {"required": 0, "present": [], "missing": []},
        "api": {
            "dependent": _template_is_api_by_index(name, row.get("tags") or []),
            "source": "index",
            "api_nodes": [],
        },
        "custom_nodes_required": list(row.get("requires_custom_nodes") or []),
        "warnings": [f"could not determine runnability for {name!r}: {reason}"],
    }


def _batch_check_rows(
    renderer, rows: list[dict[str, Any]], *, refresh: bool
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Run the phase-1 check over every row, batching the two network fan-outs.

    Returns ``({name: verdict_dict}, run_warnings)``. Two batching wins the per-template ``check``
    can't get: workflows are fetched through one bounded ThreadPool with the
    phase-1 cache reused, and every distinct model directory across the whole run
    is listed on the local server exactly ONCE.

    A single template's fetch/parse failure degrades to a synthetic ``unknown``
    verdict (a warning row), never aborting the listing. An unreachable local
    server, by contrast, IS fatal when any surviving template declares model
    requirements: ``--runnable`` means "runnable on THIS install", which can't be
    answered without the install (``--local-only`` is the index-only escape hatch).
    """
    from comfy_cli.target import resolve_target

    row_by_name = {r["name"]: r for r in rows}
    names = list(row_by_name)  # de-dupes any repeated name, preserves order
    loaded = _batch_load_workflows(names, refresh=refresh)

    # Distinct model directories across every successfully-parsed workflow.
    distinct_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for name in names:
        wf, _err = loaded.get(name, (None, "not fetched"))
        if wf is None:
            continue
        for req in _collect_model_requirements(wf):
            directory = req["directory"]
            if directory not in seen_dirs:
                seen_dirs.add(directory)
                distinct_dirs.append(directory)

    run_warnings: list[str] = []
    listings: dict[str, list[str] | None] = {}
    if distinct_dirs:
        target = resolve_target(where="local")
        try:
            listings = _list_model_folders(target, distinct_dirs, run_warnings)
        except ResponseTooLarge as e:
            renderer.error(
                code="model_listing_too_large",
                message=f"a local model folder listing is over the response size cap: {e}",
                hint="check that the server on this host:port is ComfyUI",
            )
            raise typer.Exit(code=1) from e
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as e:
            renderer.error(
                code="server_not_running",
                message=f"local ComfyUI server is unreachable, cannot check installed models: {e}",
                hint=local_unreachable_hint(e, target.base_url) + ", or use --local-only for an index-only filter",
            )
            raise typer.Exit(code=1) from e

    # object_info graph once (best-effort) for the API-node tier.
    graph = None
    try:
        from comfy_cli.cql.engine import Graph

        graph = Graph.load(mode="local")
    except Exception:
        graph = None
    if names and graph is None:
        run_warnings.append(
            "object_info unavailable from the local server — partner-API nodes and uninstalled custom nodes "
            "were not detected; verdicts rely on the index `api_`/`API` heuristic alone"
        )

    results: dict[str, dict[str, Any]] = {}
    for name in names:
        wf, err = loaded.get(name, (None, "not fetched"))
        row = row_by_name[name]
        if wf is None:
            results[name] = _unknown_verdict(row, err or "unknown error")
        else:
            results[name] = _check_template(row, wf, listings, graph=graph)
    return results, run_warnings


@app.command(
    "check",
    help=(
        "Report whether a gallery template is runnable on THIS install: which of "
        "its models are present vs missing locally, whether it needs partner-API "
        "access, and any custom nodes it declares. Resolves the name against the "
        "gallery, fetches the workflow, and intersects its model refs with the "
        "local server's model folders."
    ),
)
@tracking.track_command("templates")
def check_cmd(
    name: Annotated[str, typer.Argument(help="Template name (matches `comfy templates ls` rows).")],
    gallery_path: Annotated[
        str | None,
        typer.Option("--gallery", show_default=False, help="Path to a local index.json (skips the cache + fetch)."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-fetch the gallery index AND the template workflow before checking."),
    ] = False,
):
    from comfy_cli import where as where_module

    renderer = get_renderer()
    decision = where_module.ambient_deployment(command="templates check", supported=("local", "deployment"))

    # 1-2. Resolve the name against the gallery index (same affordance as `fetch`)
    #      and read the per-template workflow JSON from cache or fetch it.
    try:
        match, wf = _template_workflow(name, _gallery_rows(gallery_path, refresh=refresh), refresh=refresh)
    except TemplateCheckError as e:
        renderer.error(code=e.code, message=e.message, hint=e.hint, details=e.details)
        raise typer.Exit(code=1) from e

    if decision:
        payload = _deployment_template_check(renderer, decision, match, wf)
        if renderer.is_pretty():
            renderer.info(f"{name}: {payload['verdict']} on {decision.raw}")
            for warning in payload["warnings"]:
                renderer.warn(warning)
        renderer.emit(payload, command="templates check")
        return

    # 3. Model requirements (top-level + subgraph walk) and node class types.
    required = _collect_model_requirements(wf)
    node_types = _collect_node_class_types(wf)

    # 4. API dependence. Tier (a) is the index heuristic; tier (b) upgrades it with
    #    object_info when a local server is reachable (best-effort — a down server
    #    just leaves the index answer in place).
    api_dependent = _template_is_api_by_index(name, match.get("tags") or [])
    api_source = "index"
    api_nodes: list[str] = []
    try:
        from comfy_cli.cql.engine import Graph

        graph = Graph.load(mode="local")
        api_nodes = [cls for cls in node_types if (m := graph.node(cls)) is not None and m.is_api_node]
        # Only attribute the signal to object_info when it actually found API nodes;
        # an empty scan must leave `source` reflecting the index heuristic, not claim
        # object_info as the source of an api-required verdict it didn't produce.
        if api_nodes:
            api_source = "object_info"
            api_dependent = True
    except Exception:
        # Server down / object_info unavailable → index heuristic alone decides.
        # Discard any partial object_info result so `source` and `api_nodes` agree.
        api_nodes = []
        api_source = "index"

    # 5. Installed intersection: list each distinct folder once on the local server
    #    and match required files by basename.
    try:
        present, missing, warnings = _match_local_models(required, {})
    except TemplateCheckError as e:
        renderer.error(code=e.code, message=e.message, hint=e.hint, details=e.details)
        raise typer.Exit(code=1) from e

    # 6. Custom nodes are report-only in v1 (surfaced verbatim, not verified).
    custom_nodes_required = list(match.get("requires_custom_nodes") or [])

    # 7. Verdict.
    verdict = _compute_verdict(
        api_dependent=api_dependent,
        missing=missing,
        required_count=len(required),
        node_types=node_types,
    )

    # 8. Emit.
    payload = {
        "name": name,
        "title": match["title"],
        "verdict": verdict,
        "models": {"required": len(required), "present": present, "missing": missing},
        "api": {"dependent": api_dependent, "source": api_source, "api_nodes": api_nodes},
        "custom_nodes_required": custom_nodes_required,
        "warnings": warnings,
    }

    if renderer.is_pretty():
        # `name`, node-class names, model names/urls and warnings are all untrusted
        # (they come from the gallery index / workflow JSON), so escape them before
        # Rich interprets them — a stray `[foo]` would otherwise raise MarkupError.
        from rich.markup import escape

        mark = "[bold green]✓[/bold green]" if verdict == "runnable" else "[bold red]✗[/bold red]"
        rprint(f"{mark} {escape(name)} — [bold]{verdict}[/bold]")
        if api_dependent:
            extra = f": {escape(', '.join(api_nodes))}" if api_nodes else ""
            rprint(f"  [yellow]needs partner-API access[/yellow] (via {api_source}){extra}")
        if custom_nodes_required:
            rprint(f"  custom nodes: {escape(', '.join(custom_nodes_required))} [dim](not verified)[/dim]")
        if missing:
            from rich.table import Table

            tbl = Table(show_header=True, header_style="bold")
            tbl.add_column("missing model")
            tbl.add_column("directory", style="dim")
            tbl.add_column("download url")
            for m in missing:
                tbl.add_row(escape(m["name"]), escape(m["directory"]), escape(m["url"]) or "[dim](none)[/dim]")
            renderer.console().print(tbl)
        elif required:
            rprint(f"  [dim]{len(present)}/{len(required)} model(s) present[/dim]")
        for w in warnings:
            rprint(f"  [yellow]⚠[/yellow] {escape(w)}")
    renderer.emit(payload, command="templates check")


# ---------------------------------------------------------------------------
# run-template — fetch → fill params → spend-gate → run via the run path
# ---------------------------------------------------------------------------


def _parse_param_value(raw: str) -> Any:
    """Parse a ``--param`` value as JSON; fall back to the literal string.

    Mirrors ``comfy workflow set-slot`` semantics so `--param seed=42` writes
    an int and `--param prompt="a cat"` writes a string.
    """
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _workflow_node_types(workflow: Any) -> set[str]:
    """Collect node class names from a workflow in either format.

    Frontend format: ``nodes[].type`` plus every ``definitions.subgraphs[].nodes[].type``
    (gallery templates routinely hide partner nodes inside UUID subgraphs).
    API format: ``values()[].class_type``.
    """
    types: set[str] = set()
    if not isinstance(workflow, dict):
        return types
    if isinstance(workflow.get("nodes"), list):
        node_lists = [workflow.get("nodes") or []]
        definitions = workflow.get("definitions")
        subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
        if isinstance(subgraphs, list):
            for sg in subgraphs:
                sg_nodes = sg.get("nodes") if isinstance(sg, dict) else None
                if isinstance(sg_nodes, list):
                    node_lists.append(sg_nodes)
        for nodes in node_lists:
            for node in nodes:
                if isinstance(node, dict) and isinstance(node.get("type"), str):
                    types.add(node["type"])
        return types
    for node in workflow.values():
        if isinstance(node, dict) and isinstance(node.get("class_type"), str):
            types.add(node["class_type"])
    return types


def _detect_paid_nodes(workflow: Any, object_info: dict) -> list[str]:
    """Sorted node class names in ``workflow`` that are partner-API (paid) nodes.

    Same signals as ``comfy_cli.command.run``'s partner detection — the
    authoritative ``api_node: true`` flag with a ``partner/`` category-prefix
    fallback — but format-agnostic so it works on the frontend-format JSON
    gallery templates ship as (run's detector only reads API format).
    """
    from comfy_cli.command.run import PARTNER_NODE_CATEGORY_PREFIXES

    out: list[str] = []
    for ct in _workflow_node_types(workflow):
        info = object_info.get(ct) or {}
        if not isinstance(info, dict):
            continue
        if info.get("api_node") is True:
            out.append(ct)
            continue
        category = info.get("category")
        if isinstance(category, str) and category.startswith(PARTNER_NODE_CATEGORY_PREFIXES):
            out.append(ct)
    return sorted(out)


def _gallery_paid_signals(row: dict[str, Any]) -> list[str]:
    """Gallery-index evidence that a template runs partner/API nodes.

    Belt-and-suspenders for the spend gate: when the local server's
    object_info is unavailable (fail-open fetch) node detection can miss, but
    the curated gallery still marks paid templates with the ``API`` tag and
    provider logos. Returns human-readable signal strings, empty = no signal.
    """
    signals: list[str] = []
    for tag in row.get("tags") or []:
        if isinstance(tag, str) and tag.lower() == "api":
            signals.append("tag:API")
    for prov in row.get("providers") or []:
        if isinstance(prov, str) and prov:
            signals.append(f"provider:{prov}")
    return signals


def _enforce_spend_gate(
    renderer,
    *,
    name: str,
    workflow: Any,
    row: dict[str, Any],
    object_info: dict,
    allow_spend: bool,
) -> bool:
    """Consent interlock before submitting a template that spends Comfy credits.

    Returns whether consent was given (--allow-spend or an interactive yes);
    False means no paid signal was seen, so nothing was consented to. Raises
    typer.Exit(1) when consent is withheld.
    """
    import sys

    from rich.markup import escape

    paid_nodes = _detect_paid_nodes(workflow, object_info)
    gallery_signals = _gallery_paid_signals(row)
    if (paid_nodes or gallery_signals) and not allow_spend:
        evidence = {
            "template": name,
            "partner_nodes": paid_nodes,
            "gallery_signals": gallery_signals,
        }
        if renderer.is_pretty() and stream_is_tty(getattr(sys, "stdin", None)):
            rprint(
                f"[yellow]⚠ Template [bold]{escape(name)}[/bold] uses partner-API nodes that spend Comfy credits.[/yellow]"
            )
            if paid_nodes:
                rprint(f"  [dim]nodes:[/dim] {escape(', '.join(paid_nodes))}")
            if gallery_signals:
                rprint(f"  [dim]gallery:[/dim] {escape(', '.join(gallery_signals))}")
            if not typer.confirm("Run anyway and spend credits?", default=False):
                renderer.error(
                    code="spend_consent_required",
                    message="declined — template not submitted, no credits spent",
                    details=evidence,
                )
                raise typer.Exit(code=1)
            return True
        else:
            renderer.error(
                code="spend_consent_required",
                message=(
                    f"template {name!r} uses partner-API (paid) nodes; "
                    "re-run with --allow-spend to consent to spending Comfy credits"
                ),
                hint="paid nodes only run with explicit consent; OSS templates run without this flag",
                details=evidence,
            )
            raise typer.Exit(code=1)
    return allow_spend


def _resolve_param_addresses(
    renderer,
    overrides: dict[str, Any],
    slots: list[dict],
    workflow: dict,
) -> dict[str, Any]:
    """Map ``--param KEY=VALUE`` keys onto slot addresses.

    KEY may be a full slot address (``6.text``, ``62:34.text``) or a bare slot
    name (``prompt``) when exactly one slot carries that name. Ambiguous or
    unknown keys error with the candidate list so agents can self-correct.
    """
    addresses = {s.get("address") for s in slots if isinstance(s, dict)}
    by_name: dict[str, list[str]] = {}
    for s in slots:
        if not isinstance(s, dict):
            continue
        n = s.get("name")
        if isinstance(n, str) and n:
            by_name.setdefault(n.lower(), []).append(str(s.get("address")))

    resolved: dict[str, Any] = {}
    for key, value in overrides.items():
        if key in addresses:
            resolved[key] = value
            continue
        target, dot, widget = key.partition(".")
        if dot and "/" in target and (segments := node_address.resolved_segments(workflow, target)):
            canonical = f"{node_address.format_execution_id(segments)}.{widget}"
            if canonical in addresses:
                resolved[canonical] = value
                continue
        candidates = by_name.get(key.lower(), [])
        if len(candidates) == 1:
            resolved[candidates[0]] = value
            continue
        if len(candidates) > 1:
            renderer.error(
                code="workflow_slot_invalid",
                message=f"--param key {key!r} is ambiguous: {len(candidates)} slots share that name",
                hint="use the full slot address instead: " + ", ".join(f"{a}={key}" for a in candidates[:5]),
                details={"key": key, "candidates": candidates},
            )
            raise typer.Exit(code=1)
        sample = sorted(a for a in addresses if a)[:10]
        renderer.error(
            code="workflow_slot_invalid",
            message=f"--param key {key!r} matches no slot in this template",
            hint=(
                "valid addresses include: " + ", ".join(sample)
                if sample
                else "this template exposes no tweakable slots"
            ),
            details={"key": key, "available": sample},
        )
        raise typer.Exit(code=1)
    return resolved


@tracking.track_command("templates")
def run_template_cmd(
    name: Annotated[str, typer.Argument(help="Template name (matches `comfy templates ls` rows).")],
    params: Annotated[
        list[str] | None,
        typer.Option(
            "--param",
            "-p",
            metavar="KEY=VALUE",
            show_default=False,
            help=(
                "Fill a parameterized input before running (repeatable). KEY is a slot "
                "address (`6.text`) or a unique slot name (`prompt`); VALUE parses as "
                "JSON with string fallback. List slots with `comfy templates fetch "
                "<name> -o wf.json && comfy workflow slots wf.json`."
            ),
        ),
    ] = None,
    allow_spend: Annotated[
        bool,
        typer.Option(
            "--allow-spend",
            help=(
                "Consent to running partner-API (paid) nodes that spend Comfy credits. "
                "Required for API templates when not confirming interactively."
            ),
        ),
    ] = False,
    async_: Annotated[
        bool,
        typer.Option(
            "--async",
            show_default=False,
            help="Submit and return immediately instead of waiting for completion.",
        ),
    ] = False,
    host: Annotated[
        str | None,
        typer.Option(show_default=False, help="ComfyUI host (default 127.0.0.1)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(show_default=False, help="ComfyUI port (default 8188)."),
    ] = None,
    timeout: Annotated[
        int,
        typer.Option(help="Per-event timeout in seconds (same semantics as `comfy run --timeout`)."),
    ] = 120,
    verbose: Annotated[
        bool,
        typer.Option(help="Verbose execution output."),
    ] = False,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            envvar="COMFY_API_KEY",
            help="Comfy API key for partner-API nodes (prefer the COMFY_API_KEY env var).",
        ),
    ] = None,
    gallery_path: Annotated[
        str | None,
        typer.Option("--gallery", show_default=False, help="Path to a local index.json (skips the cache + fetch)."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-fetch the gallery index from GitHub before resolving."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Stream NDJSON run events to stdout (same dialect as `comfy run --json`).",
        ),
    ] = False,
):
    """Fetch a gallery template, fill its parameterized inputs, and run it locally or on a deployment selected by global --where.

    OSS templates need their referenced models installed locally first
    (`comfy model download`); missing models surface through the normal run
    validation errors. Templates that embed partner-API nodes spend Comfy
    credits and are gated behind --allow-spend / an interactive confirmation.
    """
    import tempfile

    from comfy_cli import where as where_module
    from comfy_cli.command import run as run_module
    from comfy_cli.env_checker import check_comfy_server_running

    renderer = get_renderer()
    if json_output:
        renderer.force_stream()
    decision = where_module.ambient_deployment(
        command="run-template", supported=("local", "deployment"), host=host, port=port
    )
    context = None
    if decision:
        from comfy_cli.deployment_target import load_context

        context = load_context(decision, renderer=renderer, command="run-template")

    # -- Parse --param pairs up front so syntax errors fail before any I/O.
    overrides: dict[str, Any] = {}
    for raw in params or []:
        if "=" not in raw:
            renderer.error(
                code="workflow_slot_invalid",
                message=f"Expected `--param KEY=VALUE`, got {raw!r}",
                hint='example: --param 6.text="a cat" or --param prompt="a cat"',
            )
            raise typer.Exit(code=1)
        key, _, val = raw.partition("=")
        overrides[key.strip()] = _parse_param_value(val)

    # -- Resolve the template against the gallery index (close-matches on miss).
    try:
        cats = _load_gallery(gallery_path, refresh=refresh)
    # The full `_GALLERY_LOAD_ERRORS` family, matching every other `_load_gallery`
    # call site — a non-200 or an over-cap body escapes here just as a URLError does.
    except _GALLERY_LOAD_ERRORS as e:
        renderer.error(code="gallery_load_failed", message=str(e))
        raise typer.Exit(code=1) from e

    rows = _flatten_templates(cats)
    row = next((r for r in rows if r["name"] == name), None)
    if row is None:
        lower = name.lower()
        close = [r["name"] for r in rows if lower in r["name"].lower()][:5]
        renderer.error(
            code="template_not_found",
            message=f"no template named {name!r} in the gallery",
            hint="try `comfy templates ls --name <substring>` to search",
            details={"close_matches": close},
        )
        raise typer.Exit(code=1)

    # -- Fetch + parse the template's workflow JSON.
    try:
        body = _fetch_template_workflow(name)
    # ``RuntimeError`` (a 2xx-but-not-200 status) and ``ResponseTooLarge`` (an
    # over-cap body) are the same class of upstream misbehaviour as a URLError
    # and belong in the same envelope, not in an uncaught traceback.
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError, ResponseTooLarge) as e:
        status = getattr(e, "code", None)
        renderer.error(
            code="template_fetch_failed",
            message=f"failed to fetch workflow for {name!r}: {e}",
            hint=(
                "the gallery index references a template whose workflow JSON "
                "is missing upstream — report at "
                "https://github.com/Comfy-Org/workflow_templates/issues"
                if status == 404
                else "check network connectivity"
            ),
            details={"status": status} if status else None,
        )
        raise typer.Exit(code=1) from e
    try:
        workflow = json.loads(body)
    except json.JSONDecodeError as e:
        renderer.error(
            code="template_workflow_invalid_json",
            message=f"upstream returned non-JSON for {name!r}: {e}",
            hint="report at https://github.com/Comfy-Org/workflow_templates/issues",
        )
        raise typer.Exit(code=1) from e

    if context:
        object_info = context.catalog.object_info
    else:
        # -- Resolve host/port through the shared resolver, exactly like `comfy
        # run`'s local branch (cmdline.py). This validates the host (rejecting
        # URL-injection characters), brackets IPv6 literals, and honors
        # config.background — behavior the old hand-rolled block lacked.
        from comfy_cli.host_port import parse_host_port_arg, report_usage_error, resolve_host_port

        # ``report_usage_error``: a rejected ``--host``/``--port`` raises
        # ``typer.BadParameter``, which click renders as a stderr usage panel and
        # exit 2 — with nothing on stdout. Emit the terminating envelope first so
        # JSON/NDJSON consumers still get a parseable final line (exit stays 2).
        with report_usage_error(renderer):
            if host:
                host, parsed_port = parse_host_port_arg(host)
                # ``port is None``, not ``not port``: a typed ``--port`` always wins over
                # one embedded in ``--host h:p``, including ``--port 0``, which
                # ``resolve_host_port`` then rejects as out of range instead of silently
                # running against the embedded port.
                if port is None and parsed_port is not None:
                    port = parsed_port
            host, port = resolve_host_port(host, port)

        if not check_comfy_server_running(port, host, timeout=timeout):
            renderer.error(
                code="server_not_running",
                message=f"ComfyUI not running on specified address ({host}:{port})",
                hint=local_not_running_hint(f"{host}:{port}", launch="run: comfy launch"),
                details={"host": host, "port": port},
            )
            raise typer.Exit(code=1)

        # object_info powers both slot filling and paid-node detection. Fail-open
        # ({}) keeps template runs working against bare servers — the gallery-index
        # signals below still gate paid templates in that case.
        object_info = run_module._fetch_object_info(host, port)

    # -- Fill parameterized inputs via the CQL slot engine.
    if overrides:
        if not isinstance(workflow.get("nodes"), list):
            renderer.error(
                code="workflow_slot_invalid",
                message=f"template {name!r} is not a frontend-format workflow; --param is not supported for it",
                hint="run it without --param, or fetch + edit it directly",
            )
            raise typer.Exit(code=1)
        if not object_info:
            renderer.error(
                code="object_info_unavailable",
                message="could not fetch /object_info from the server; --param needs the node catalog to fill slots",
                hint="check the ComfyUI server logs, or run without --param",
            )
            raise typer.Exit(code=1)
        from comfy_cli.cql.engine import Graph

        graph = Graph.from_object_info(object_info)
        graph._try_default_annotations()
        try:
            schema = graph.get_template_schema(name, workflow)
        except (ValueError, KeyError) as e:
            renderer.error(code="workflow_slot_invalid", message=f"Could not extract slots: {e}")
            raise typer.Exit(code=1) from e
        try:
            resolved = _resolve_param_addresses(renderer, overrides, schema.get("slots") or [], workflow)
            workflow, warnings = graph.apply_slots(workflow, resolved)
        except node_address.AmbiguousNodeAddress as e:
            renderer.error(code=e.code, message=str(e), details=e.details)
            raise typer.Exit(code=1) from e
        except ValueError as e:
            renderer.error(
                code="workflow_slot_invalid",
                message=str(e),
                hint="fetch the template and run `comfy workflow slots <file>` to see valid addresses + types",
            )
            raise typer.Exit(code=1) from e
        if renderer.is_pretty():
            rprint(f"[bold green]✓[/bold green] filled {len(resolved)} parameter(s)")
            for addr in resolved:
                rprint(f"  [dim]·[/dim] {addr}")
            for w in warnings:
                rprint(f"  [yellow]warning:[/yellow] {w}")

    # -- Spend gate: partner-API nodes spend Comfy credits. Require
    # explicit consent before submitting anything that would burn them.
    consented = _enforce_spend_gate(
        renderer,
        name=name,
        workflow=workflow,
        row=row,
        object_info=object_info,
        allow_spend=allow_spend,
    )

    if context:
        return run_module.execute_deployment(
            None,
            decision=decision,
            context=context,
            preloaded=(workflow, name, isinstance(workflow.get("nodes"), list), False),
            wait=not async_,
            verbose=verbose,
            timeout=timeout,
            api_key=api_key,
            allow_spend=consented,
        )

    # -- Hand off to the existing run path (UI→API conversion, partner
    # credential injection, preflight validation, execution, jobs state).
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    fd, tmp_path = tempfile.mkstemp(prefix=f"comfy_template_{safe}_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(workflow, f)
        run_module.execute(
            tmp_path,
            host,
            port,
            wait=not async_,
            verbose=verbose,
            timeout=timeout,
            api_key=api_key,
            # Forward only consent the gate above actually got, so an
            # interactive yes is not asked twice. When it saw no paid signal,
            # execute() gates again on its own catalog fetch: a class that
            # fetch reveals (a node registered between the two reads, or an
            # empty first catalog) still needs consent.
            allow_spend=consented,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
