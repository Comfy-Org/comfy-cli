"""Find, validate, and index the compiled comfy-knowledge bundle.

The bundle (``knowledge.json`` + optional ``manifest.json``) is produced by
the curated knowledge bundle repo. It reaches this process by one of three routes,
tried in order: an explicit ``COMFY_KNOWLEDGE_FILE``, the per-user cache, or a
fetch from ``COMFY_KNOWLEDGE_URL``, which defaults to the knowledge channel
under the cloud base URL. A missing or broken bundle is a normal
state: every entry point here returns ``None`` rather than raising, and nothing
is written to stdout or stderr. :func:`attach` is how discovery commands add a
capped ``knowledge`` block to their payload; it is fail-open for the same reason.
Setting ``COMFY_KNOWLEDGE_DISABLE`` turns that enrichment off without
disturbing the explicit ``comfy knowledge`` verbs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from comfy_cli.cloud import get_base_url
from comfy_cli.file_utils import atomic_write_bytes, cache_dir
from comfy_cli.http import assert_safe_url, authed_urlopen, plain_urlopen, read_capped

SCHEMA_VERSION = 1
ENV_FILE = "COMFY_KNOWLEDGE_FILE"
ENV_URL = "COMFY_KNOWLEDGE_URL"
ENV_TTL = "COMFY_KNOWLEDGE_TTL"
ENV_DISABLE = "COMFY_KNOWLEDGE_DISABLE"
DEFAULT_URL_PATH = "/api/knowledge/knowledge.json"
DEFAULT_TTL_SECONDS = 24 * 60 * 60
FETCH_TIMEOUT_SECONDS = 10.0
MAX_BUNDLE_BYTES = 16 * 1024 * 1024

MAX_MODELS = 3
MAX_MODELS_BRIEF = 20
MAX_PICKS = 8
MAX_LIST_ITEMS = 8
# Suggestions offered when a capability query matches nothing outright. Small on
# purpose: the point of the miss payload is to stop being a catalog dump.
MAX_CANDIDATES = 5
# best_for items per pick. Bounds item count, not bytes: with today's bundle, 1
# keeps every capability's `knowledge pick` envelope under the 4096 bytes the
# cloud agent admits verbatim (2, or not_for alongside, sends image-edit over),
# but a bundle recompile with longer best_for text isn't guaranteed to stay
# under that.
MAX_PICK_BEST_FOR = 1
MAX_BLOCK_BYTES = 8192
MAX_DISCOVERY_ROUTES = 8
MAX_DISCOVERY_ITEMS = 8
MAX_DISCOVERY_TEXT_CHARS = 1024
MAX_DISCOVERY_ID_CHARS = 256
MAX_DISCOVERY_BYTES = 8192
MAX_QUERY_CHARS = 200  # CLI text is unbounded; the clip bounds the lookup key and the nudge echo
MAX_VERSION_CHARS = 64
MAX_AUTHORING_SLICE_BYTES = 8192
MAX_AUTHORING_METADATA_BYTES = 2048
# The producer's vocabulary, not ours: every value here is a `retrieval_classes`
# entry declared by a slice in comfy-knowledge's `custom-node-authoring`
# playbook. A class absent from this tuple makes `_index_custom_node_authoring`
# skip the slice that declares it, so the producer's content stays unreachable
# until the class is added here. Last reconciled against comfy-knowledge
# `7a3574e3deeae860f46901c39e3606f7a3acfc96`, which added `execution-caching`.
AUTHORING_CLASSES = (
    "invocation",
    "ecosystem-reference",
    "api-schema",
    "validation",
    "dependencies-capabilities",
    "troubleshooting",
    "packaging-publishing",
    "frontend-extension",
    "v1-to-v3-migration",
    "execution-caching",
)

UNAVAILABLE_LOCALLY = "the templates or nodes this row resolves to are absent from this install"
# `knowledge pick --check-local` reasons, kept short: each flagged pick repeats one.
UNAVAILABLE_MISSING_MODELS = "model files are missing locally"
UNAVAILABLE_TEMPLATE_NOT_FOUND = "template is not in the gallery"
UNAVAILABLE_MODEL_FOLDER_NOT_FOUND = "model folder not found locally"

# Grammatical filler dropped before subset matching. Deliberately generic English:
# naming a capability, model or gallery tag here would be a second copy of the
# bundle's vocabulary, which then drifts every time comfy-knowledge is recompiled.
_FILLER = frozenset(
    "a an the of to for from with and or in on at by as is are be do it which where while "
    "my me some this that into make create generate".split()
)
# A description counts as match context only up to its first sentence end or
# negator, whichever comes first: what follows says what the row is *not*, or
# how it routes. "e.g." and "No.1" are not ends.
_CONTEXT_END = re.compile(
    r"(?<=[a-z]{2}[.;])\s|\b(?:no|not|never|neither|nor|without|except)\b(?![.\d])", re.IGNORECASE
)
# A one-word key must be at least this long to match on its own. Guards against a
# future alias like "3d" dragging a capability into every query mentioning it.
MIN_SINGLE_TOKEN_CHARS = 4

REASON_ENV_FILE = "COMFY_KNOWLEDGE_FILE is set but could not be loaded"
REASON_SIGNED_OUT = (
    "fetch from the cloud knowledge channel failed and no cached bundle exists; "
    "the usual cause is being signed out (run `comfy cloud login`)"
)
REASON_FETCH_FAILED = "fetch from COMFY_KNOWLEDGE_URL failed and no cached bundle exists"

_CountItems = tuple[tuple[str, int], ...]
_ConversionPairs = tuple[tuple[_CountItems, frozenset[str]], ...]
_CapabilitySpelling = tuple[_CountItems, _ConversionPairs]
_CapabilityScore = tuple[float, int, int, int]


@dataclass(frozen=True)
class Bundle:
    version: str
    source: str  # "env" | "cache" | "fetch" | "stale-cache"
    # Not an age signal. True only on the "stale-cache" path: the TTL expired
    # and no fetch replaced it. A caller that passes COMFY_KNOWLEDGE_FILE takes
    # the "env" branch, where this is always False no matter how old the file
    # is, so a consumer reading it as freshness learns nothing.
    stale: bool
    # When this machine got the file, from its mtime. Says nothing about how
    # old the content is: a bundle fetched at pod start reads as new whatever
    # it holds. Read compiled_at for the content's date.
    as_of: str
    # The content's date, from the manifest's compiled_at. None for a bundle
    # compiled before the key existed, or one built outside a git checkout.
    compiled_at: str | None
    path: str
    models: dict[str, dict]
    capabilities: dict[str, dict]
    deprecations: dict[str, dict]  # keyed by id
    aliases: dict[str, str]  # lowercased alias or model id -> model id
    templates: dict[str, list[str]]  # template id -> model ids
    nodes: dict[str, list[str]]  # node class -> model ids
    model_capabilities: dict[str, list[str]]  # model id -> capability ids that rank it
    custom_node_authoring: tuple[dict[str, Any], ...]
    playbook_slices: dict[str, tuple[dict[str, str], ...]]
    # _normalize(alias) -> id. A key two ids would share is left out, so only the
    # exact path decides it; a real id always keeps its own key.
    normalized_aliases: dict[str, str] = field(default_factory=dict)
    normalized_capabilities: dict[str, str] = field(default_factory=dict)
    # (word multiset, normalized key, conversion pairs, capability id) for
    # every capability id and alias, so an intent phrase reaches the row its
    # own wording names. Each conversion pair retains its own word multiset and
    # directions; an alias can contain extra words or more than one pair. The
    # outer word multiset is not a set, so a key that repeats a word is not
    # fully matched by one of it. See :func:`_resolve_tokens`.
    capability_tokens: tuple[tuple[_CountItems, str, _ConversionPairs, str], ...] = ()
    capability_context: dict[str, frozenset[str]] = field(default_factory=dict)
    # Raw lookup spellings whose final resolution has the same target and whose
    # spelling is eligible for suggestions. Kept raw because lower() can hide
    # non-ASCII characters (e.g. K) and merge case-distinct canonical ids.
    candidate_aliases: dict[str, str] = field(default_factory=dict)


# One-element tuple so a memoized ``None`` is distinguishable from "not loaded yet".
_MEMO: tuple[Bundle | None] | None = None
_LAST_REASON: str | None = None


def _reset_for_testing() -> None:
    global _MEMO, _LAST_REASON
    _MEMO = None
    _LAST_REASON = None


def last_reason() -> str | None:
    """Why the most recent ``load_bundle`` returned ``None``; ``None`` after a hit."""
    return _LAST_REASON


def cache_paths() -> tuple[Path, Path]:
    base = cache_dir() / "knowledge"
    return base / "knowledge.json", base / "manifest.json"


def ttl_seconds() -> float:
    raw = os.environ.get(ENV_TTL)
    if raw is None or not raw.strip():
        return DEFAULT_TTL_SECONDS
    try:
        ttl = float(raw)
    except ValueError:
        return DEFAULT_TTL_SECONDS
    return max(ttl, 0.0) if math.isfinite(ttl) else DEFAULT_TTL_SECONDS


def default_url() -> str:
    """``knowledge.json`` under the cloud base URL, derived on every call.

    Never stored: :func:`_http_get` attaches credentials only under
    ``get_base_url()``, which resolves per invocation, so a remembered
    production URL would silently fetch unauthenticated for anyone pointed at
    another environment.
    """
    return get_base_url().rstrip("/") + DEFAULT_URL_PATH


def bundle_url() -> str:
    """``COMFY_KNOWLEDGE_URL`` when set, else :func:`default_url`."""
    return os.environ.get(ENV_URL, "").strip() or default_url()


def load_bundle(*, force_fetch: bool = False, cache_only: bool = False) -> Bundle | None:
    """Return the indexed bundle, or ``None`` when no usable bundle exists.

    Memoized per process; ``force_fetch=True`` re-runs the load and skips the
    cache TTL gate so a fetch happens unless ``COMFY_KNOWLEDGE_FILE`` is set.
    ``cache_only=True`` never touches the network: env file, then any cache
    (fresh or stale), else ``None``. The memo is shared, except that a
    cache-only miss is not memoized so a later full load can still fetch.
    """
    global _MEMO, _LAST_REASON
    if _MEMO is not None and not force_fetch:
        return _MEMO[0]
    bundle, reason = _load(force_fetch=force_fetch, cache_only=cache_only)
    if bundle is not None or not cache_only:
        _MEMO = (bundle,)
        _LAST_REASON = reason
    return bundle


def _normalize(s: str) -> str:
    """Spelling-variant key: "Hailuo 3", "hailuo-03" and "HAILUO 03" all become "hailuo3"."""
    s = re.sub(r"(?<!\d)0+(?=\d)", "", s.lower())
    return re.sub(r"[^a-z0-9]", "", s)


def _stem(word: str) -> str:
    """Suffix strip, repeated until nothing matches, so "editing", "edits" and "edit" agree.

    Only inflections: "-al" is left alone so "musical" never lands on the alias "Music".
    """
    stripped = True
    while stripped:
        stripped = False
        for suffix in ("ing", "ed", "s", "e"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                stripped = True
                break
    return word


_FILLER_STEMS = frozenset(map(_stem, _FILLER))


def _split(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _tokens(s: str) -> frozenset[str]:
    """Stemmed word set of a key or description, with grammatical filler dropped."""
    return frozenset(w for w in map(_stem, _split(s)) if w not in _FILLER_STEMS)


def _counts(s: str) -> Counter[str]:
    """:func:`_tokens` as a multiset, so a key that says a word twice needs it twice.

    A set collapses "Video to Video" to ``{video}``, which makes the key a full
    match for any query carrying the bare word - and a full match skips the
    description test in :func:`_resolve_tokens` entirely, so one generic noun
    turns its capability into a catch-all.
    """
    return Counter(w for w in map(_stem, _split(s)) if w not in _FILLER_STEMS)


def _stemmed_key(s: str) -> str:
    """Ordered normalized key with each word stemmed independently."""
    return "".join(map(_stem, _split(s)))


_PLACEMENT_VERBS = frozenset({"add", "put", "insert", "overlay", "place", "attach"})


def _ordered_conversion_keys(
    text: str, *, skip_placement: bool = False
) -> list[tuple[tuple[tuple[str, int], ...], str, str]]:
    """Return ``(word counts, direction, reverse)`` for simple media pairs.

    ``from`` reverses its written endpoints; ``to`` and ``into`` do not.  The
    same parser is used for bundle keys and queries so an alias such as
    ``Image from Text`` has the same canonical direction as ``text-to-image``.
    Query-only placement phrasing is excluded: ``add text to image`` describes
    where to put text, not necessarily a request to generate an image.
    """
    words = _split(text)
    keys: list[tuple[tuple[tuple[str, int], ...], str, str]] = []
    for i, word in enumerate(words):
        if not i or word not in {"to", "into", "from"}:
            continue
        j = i + 1
        if j < len(words) and words[j] in {"a", "an", "the", "this", "my", "your"}:
            j += 1
        if j >= len(words):
            continue
        # Only bypass a direction that the placement verb directly governs.
        # An earlier clause such as "do not add a watermark, convert video to
        # image" must not disable the later conversion guard.
        if skip_placement and i >= 2 and words[i - 2] in _PLACEMENT_VERBS:
            continue
        src, dst = words[i - 1], words[j]
        if word == "from":
            src, dst = dst, src
        if src == dst:
            continue
        counts = tuple(sorted(_counts(f"{src} {dst}").items()))
        key = _stemmed_key(f"{src} to {dst}")
        reverse = _stemmed_key(f"{dst} to {src}")
        keys.append((counts, key, reverse))
    return keys


def _conversion_pairs(text: str) -> _ConversionPairs:
    """Canonical directions grouped by the two-word pair that produced them."""
    grouped: dict[tuple[tuple[str, int], ...], set[str]] = defaultdict(set)
    for count_items, direction, _ in _ordered_conversion_keys(text):
        grouped[count_items].add(direction)
    return tuple((count_items, frozenset(directions)) for count_items, directions in grouped.items())


def _short_key(key: str) -> bool:
    """A one-word key (filler aside) under MIN_SINGLE_TOKEN_CHARS never matches on wording."""
    raw = {w for w in _split(key) if _stem(w) not in _FILLER_STEMS}
    return len(raw) == 1 and len(next(iter(raw))) < MIN_SINGLE_TOKEN_CHARS


def _query_counts(s: str) -> Counter[str]:
    """:func:`_counts` plus each adjacent pair joined, so "lip sync" reaches the key ``lipsync``.

    The pair joins are single-counted: they are spelling aids, not words the
    caller wrote twice.
    """
    words = _split(s)
    counts = _counts(s)
    counts.update(frozenset(_stem(a + b) for a, b in zip(words, words[1:])) - set(counts))
    return counts


def _contains_normalized_word_span(query: str, key_norm: str) -> bool:
    """Whether complete adjacent query words normalize exactly to ``key_norm``."""
    words = _split(query)
    for start in range(len(words)):
        span = ""
        for word in words[start:]:
            span += word
            if span == key_norm:
                return True
            if len(span) >= len(key_norm):
                break
    return False


def _normalized_map(keys: dict[str, str], *, ids: Collection[str] = ()) -> dict[str, str]:
    """``_normalize(key) -> target``, with every spelling two targets share left out.

    Ids in ``ids`` are resolved after the aliases and override them, so no alias
    can delete a real id. Two ids sharing one key cancel each other the same way
    two aliases do: the tie stays untied, and only the exact spelling resolves it.
    """
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    for key, target in keys.items():
        norm = _normalize(key)
        if not norm:
            continue
        if out.setdefault(norm, target) != target:
            ambiguous.add(norm)
    for norm in ambiguous:
        del out[norm]

    owners: dict[str, str] = {}
    contested: set[str] = set()
    for identifier in ids:
        norm = _normalize(identifier)
        if not norm:
            continue
        if owners.setdefault(norm, identifier) != identifier:
            contested.add(norm)
    for norm, identifier in owners.items():
        if norm in contested:
            out.pop(norm, None)
        else:
            out[norm] = identifier
    return out


def resolve_id(bundle: Bundle, query: str) -> str | None:
    """Model id for an alias or id; ``None`` unless that id has a row."""
    raw = query.strip()
    if raw in bundle.models:
        return raw
    q = raw.lower()
    model_id = bundle.aliases.get(q)
    if model_id is None:
        model_id = bundle.normalized_aliases.get(_normalize(q))
    return model_id if model_id in bundle.models else None


def resolve(bundle: Bundle, query: str) -> dict | None:
    model_id = resolve_id(bundle, query)
    return bundle.models[model_id] if model_id is not None else None


def _candidate_tokens(value: str) -> list[str]:
    # Token text stays ASCII: discarding a Unicode letter, number, mark, or
    # control could turn a different spelling into a misleading suggestion.
    # Unicode punctuation, symbols, and separators are safe token boundaries.
    for char in value:
        category = unicodedata.category(char)[0]
        if category == "C" or (not char.isascii() and category not in {"P", "S", "Z"}):
            return []
    return re.findall(r"[a-z]+|[0-9]+", value.lower())


def model_candidates(bundle: Bundle, query: str) -> list[str]:
    """At most five canonical ids for an incomplete family/version name.

    Suggestions only: even one candidate requires the caller to confirm the
    model. Match the family word exactly, preserve every numeric component,
    and allow omitted words, not substituted words or reordered tokens.
    """
    if len(query) > MAX_QUERY_CHARS:
        return []
    parts = _candidate_tokens(query)
    numbers = [part for part in parts if part.isdigit()]
    if not parts or not parts[0].isalpha() or not numbers:
        return []
    candidates: set[str] = set()
    for alias, model_id in bundle.candidate_aliases.items():
        if model_id not in bundle.models:
            continue
        words = _candidate_tokens(alias)
        if not words or words[0] != parts[0] or [word for word in words if word.isdigit()] != numbers:
            continue
        remaining = iter(words[1:])
        if all(part in remaining for part in parts[1:]):
            candidates.add(model_id)
    return sorted(candidates)[:5]


def pick(bundle: Bundle, capability: str, *, with_fits: bool = True) -> dict | None:
    """Ranked picks for a capability, keyed exactly, then by spelling, then by wording.

    The wording pass is the same :func:`_resolve_tokens` enrichment uses, so a
    phrased request ("upscale this video") resolves here as well as it does when
    it rides along on a block. ``with_fits=False`` skips copying each pick's fits
    table, for callers that drop it.
    """
    cap_id = capability.strip().lower()
    if cap_id not in bundle.capabilities:
        cap_id = bundle.normalized_capabilities.get(_normalize(cap_id)) or _resolve_tokens(bundle, capability) or cap_id
    cap = bundle.capabilities.get(cap_id)
    if cap is None:
        return None
    raw_picks = cap.get("picks")
    picks = [p for p in raw_picks if isinstance(p, dict)] if isinstance(raw_picks, list) else []
    out = dict(cap)
    # The key resolved through spelling and wording is the answer; a row that
    # omits its own ``id`` must not send the caller back to the raw phrase.
    out["id"] = cap_id
    ranked = sorted(picks, key=_rank_key)
    out["picks"] = [_with_fits(bundle, p) for p in ranked] if with_fits else ranked
    return out


def _with_fits(bundle: Bundle, p: dict) -> dict:
    """The pick plus its model row's ``fits`` block, copied so the bundle stays untouched."""
    model = p.get("model")
    row = bundle.models.get(model) if isinstance(model, str) else None
    fits = _copy_fits(row.get("fits") if row is not None else None)
    if fits is None:
        return p
    return {**p, "fits": fits}


def _copy_fits(value: Any) -> dict | None:
    """A detached, renderable fits table, or ``None`` when optional data is unusable."""
    if not isinstance(value, dict):
        return None
    try:
        copied = copy.deepcopy(value)
        json.dumps(copied, ensure_ascii=False).encode()
    except (RecursionError, UnicodeEncodeError):
        return None
    return copied


def pick_rank(p: dict) -> int | float | None:
    """The pick's numeric ``rank``; ``None`` when missing or not a number."""
    rank = p.get("rank")
    if isinstance(rank, bool) or not isinstance(rank, int | float) or not math.isfinite(rank):
        return None
    return rank


def _rank_key(p: dict) -> tuple[int, float]:
    rank = pick_rank(p)
    return (0, rank) if rank is not None else (1, 0.0)


# ---------------------------------------------------------------------------
# load order
# ---------------------------------------------------------------------------


def _load(*, force_fetch: bool, cache_only: bool = False) -> tuple[Bundle | None, str | None]:
    env_file = os.environ.get(ENV_FILE, "").strip()
    if env_file:
        path = Path(env_file)
        bundle = _load_file(path, path.parent / "manifest.json", source="env")
        return bundle, (None if bundle else REASON_ENV_FILE)

    knowledge_path, manifest_path = cache_paths()
    fresh = _cache_is_fresh(knowledge_path)
    if fresh and not force_fetch:
        bundle = _load_file(knowledge_path, manifest_path, source="cache")
        if bundle is not None:
            return bundle, None

    explicit_url = os.environ.get(ENV_URL, "").strip()
    if not cache_only:
        bundle = _fetch(explicit_url or default_url(), knowledge_path, manifest_path)
        if bundle is not None:
            return bundle, None

    source = "cache" if fresh else "stale-cache"
    bundle = _load_file(knowledge_path, manifest_path, source=source, stale=not fresh)
    if bundle is not None:
        return bundle, None
    return None, (REASON_FETCH_FAILED if explicit_url else REASON_SIGNED_OUT)


def _cache_is_fresh(path: Path) -> bool:
    ttl = ttl_seconds()
    if ttl <= 0:
        return False
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    return 0 <= age < ttl


def _load_file(path: Path, manifest_path: Path, *, source: str, stale: bool = False) -> Bundle | None:
    try:
        raw = path.read_bytes()
        mtime = path.stat().st_mtime
    except OSError:
        return None
    try:
        manifest = _parse_manifest(manifest_path.read_bytes())
    except OSError:
        manifest = None
    data = _parse(raw, manifest)
    if data is None:
        return None
    return _index(data, manifest, source=source, stale=stale, path=str(path), mtime=mtime)


def _fetch(url: str, knowledge_path: Path, manifest_path: Path) -> Bundle | None:
    try:
        assert_safe_url(url)
        raw = _http_get(url)
    except Exception:  # noqa: BLE001 — any failure is "fetch failed"; the caller falls back
        return None
    try:
        manifest_raw: bytes | None = _http_get(urllib.parse.urljoin(url, "manifest.json"))
    except Exception:  # noqa: BLE001 — a missing manifest only disables the sha check
        manifest_raw = None
    manifest = _parse_manifest(manifest_raw) if manifest_raw is not None else None
    data = _parse(raw, manifest)
    if data is None:
        return None
    try:
        # The old manifest's sha256 would reject the new bytes if the manifest
        # write below fails or a reader lands between the two writes; an absent
        # manifest only skips the check.
        manifest_path.unlink(missing_ok=True)
        atomic_write_bytes(knowledge_path, raw)
        if manifest_raw is not None:
            atomic_write_bytes(manifest_path, manifest_raw)
    except OSError:
        pass
    return _index(data, manifest, source="fetch", stale=False, path=str(knowledge_path), mtime=time.time())


def _http_get(url: str) -> bytes:
    """GET ``url`` and return the body; raises on any non-200 or transport error.

    Credentials go only to the cloud base URL; anything else is an anonymous fetch.
    """
    if url.startswith(get_base_url().rstrip("/") + "/"):
        from comfy_cli.target import resolve_target

        # Best-effort background fetch: a spurious refresh failure must not log the user out.
        target = resolve_target(where="cloud", allow_clear=False)
        opened = authed_urlopen(url, target, timeout=FETCH_TIMEOUT_SECONDS)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "comfy-cli"})
        opened = plain_urlopen(req, timeout=FETCH_TIMEOUT_SECONDS)
    with opened as resp:
        # plain_urlopen follows redirects; the final hop must stay https too.
        assert_safe_url(resp.url)
        if resp.status != 200:
            raise RuntimeError(f"knowledge fetch failed: HTTP {resp.status}")
        return read_capped(resp, url, max_bytes=MAX_BUNDLE_BYTES)


# ---------------------------------------------------------------------------
# validation + index
# ---------------------------------------------------------------------------


def _reject_constant(token: str) -> float:
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _loads(raw: bytes) -> Any:
    """``json.loads``, refusing the values that cannot round-trip back out as JSON.

    ``NaN``/``Infinity`` are literals json accepts, and an overflowing exponent
    like ``1e400`` becomes ``inf``. Either one re-emitted into an envelope is a
    bare ``NaN``/``Infinity`` token that a strict consumer refuses, so a bundle
    carrying one is rejected whole.
    """
    return json.loads(raw, parse_constant=_reject_constant, parse_float=_finite_float)


def _parse_manifest(raw: bytes) -> dict | None:
    try:
        manifest = _loads(raw)
    except (ValueError, RecursionError):
        return None
    return manifest if isinstance(manifest, dict) else None


def _parse(raw: bytes, manifest: dict | None) -> dict | None:
    try:
        data = _loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        return None
    if manifest is not None:
        if manifest.get("schema_version") != SCHEMA_VERSION:
            return None
        expected = _manifest_sha256(manifest)
        if expected is not None and expected != hashlib.sha256(raw).hexdigest():
            return None
    return data


def _manifest_sha256(manifest: dict) -> str | None:
    files = manifest.get("files")
    entry = files.get("knowledge.json") if isinstance(files, dict) else None
    sha = entry.get("sha256") if isinstance(entry, dict) else None
    return sha if isinstance(sha, str) else None


def _str_list(value: Any) -> list[str]:
    return [x for x in value if isinstance(x, str)] if isinstance(value, list) else []


def _append_unique(index: dict[str, list[str]], key: str, model_id: str) -> None:
    ids = index.setdefault(key, [])
    if model_id not in ids:
        ids.append(model_id)


def _heading_section(content: str, heading: str) -> str | None:
    """Return one Markdown section named by producer slice metadata."""
    lines = content.splitlines(keepends=True)
    heading_pattern = re.compile(r"^(?P<marks>#+)\s+(?P<title>.*?)\s*$")
    fence_pattern = re.compile(r"^ {0,3}(?P<marker>`{3,}|~{3,})(?P<tail>.*)$")
    start = level = None
    fence: tuple[str, int] | None = None
    for index, line in enumerate(lines):
        fence_match = fence_pattern.match(line)
        if fence_match:
            marker = fence_match.group("marker")
            if fence is None:
                fence = (marker[0], len(marker))
            elif marker[0] == fence[0] and len(marker) >= fence[1] and not fence_match.group("tail").strip():
                fence = None
            continue
        match = heading_pattern.match(line) if fence is None else None
        if match and start is None and match.group("title") == heading:
            start, level = index, len(match.group("marks"))
        elif match and start is not None and len(match.group("marks")) <= level:
            return "".join(lines[start:index]).rstrip() + "\n"
    return None if start is None else "".join(lines[start:]).rstrip() + "\n"


def _utf8_size(value: str) -> int | None:
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError:
        return None


def _index_custom_node_authoring(data: dict) -> tuple[dict[str, Any], ...]:
    """Validate and index the canonical producer's bounded playbook slices."""
    playbooks = data.get("playbooks")
    playbook = playbooks.get("custom-node-authoring") if isinstance(playbooks, dict) else None
    if not isinstance(playbook, dict) or not isinstance(playbook.get("content"), str):
        return ()
    slices = playbook.get("slices")
    if not isinstance(slices, list):
        return ()

    indexed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in slices:
        if not isinstance(item, dict) or set(item) != {"id", "heading", "retrieval_classes", "api_generations"}:
            continue
        slice_id, heading = item["id"], item["heading"]
        classes, generations = item["retrieval_classes"], item["api_generations"]
        if (
            not isinstance(slice_id, str)
            or not isinstance(heading, str)
            or not slice_id
            or slice_id in seen_ids
            or not isinstance(classes, list)
            or not classes
            or not all(isinstance(value, str) and value in AUTHORING_CLASSES for value in classes)
            or len(set(classes)) != len(classes)
            or not isinstance(generations, list)
            or not generations
            or not all(value in ("v1", "v3") for value in generations)
            or len(set(generations)) != len(generations)
        ):
            continue
        metadata_size = _utf8_size(json.dumps(item))
        if metadata_size is None or metadata_size > MAX_AUTHORING_METADATA_BYTES:
            continue
        content = _heading_section(playbook["content"], heading)
        content_size = _utf8_size(content) if content is not None else None
        if content is None or not content.strip() or content_size is None or content_size > MAX_AUTHORING_SLICE_BYTES:
            continue
        seen_ids.add(slice_id)
        indexed.append(
            {
                "id": slice_id,
                "heading": heading,
                "retrieval_classes": tuple(classes),
                "api_generations": tuple(generations),
                "content": content,
            }
        )
    return tuple(indexed)


MAX_PLAYBOOK_SLICES = 256


def _index_playbook_slices(data: dict) -> dict[str, tuple[dict[str, str], ...]]:
    """Index every playbook that declares ``slices``, keyed by playbook name.

    Only ``id`` and ``heading`` are required; routing metadata a slice also
    carries belongs to its own reader. A malformed, duplicate or oversized
    slice is skipped, and a playbook with no usable slice is left out. At most
    ``MAX_PLAYBOOK_SLICES`` entries are read across the bundle.
    ``custom-node-authoring`` is served only by ``knowledge authoring``.
    """
    playbooks = data.get("playbooks")
    if not isinstance(playbooks, dict):
        return {}
    indexed: dict[str, tuple[dict[str, str], ...]] = {}
    budget = MAX_PLAYBOOK_SLICES
    for name, playbook in playbooks.items():
        if (
            name == "custom-node-authoring"
            or not isinstance(playbook, dict)
            or not isinstance(playbook.get("content"), str)
        ):
            continue
        slices = playbook.get("slices")
        if not isinstance(slices, list):
            continue
        rows: dict[str, dict[str, str]] = {}
        for item in slices[:budget]:
            budget -= 1
            if not isinstance(item, dict):
                continue
            slice_id, heading = item.get("id"), item.get("heading")
            if not isinstance(slice_id, str) or not isinstance(heading, str) or not slice_id or slice_id in rows:
                continue
            metadata_size = _utf8_size(slice_id + heading)
            if metadata_size is None or metadata_size > MAX_AUTHORING_METADATA_BYTES:
                continue
            content = _heading_section(playbook["content"], heading)
            content_size = _utf8_size(content) if content is not None else None
            if (
                content is None
                or not content.strip()
                or content_size is None
                or content_size > MAX_AUTHORING_SLICE_BYTES
            ):
                continue
            rows[slice_id] = {"id": slice_id, "heading": heading, "content": content}
        if rows:
            indexed[name] = tuple(rows.values())
    return indexed


def _index(data: dict, manifest: dict | None, *, source: str, stale: bool, path: str, mtime: float) -> Bundle:
    models = {mid: row for mid, row in data["models"].items() if isinstance(mid, str) and isinstance(row, dict)}

    # Exact ids first so no alias can shadow a model's own id; then the compiled
    # alias map, which wins over row-level aliases. Case-distinct ids have no
    # folded owner: exact spelling is the only safe way to choose between them.
    aliases: dict[str, str] = {}
    candidate_sources: list[tuple[str, str]] = []
    id_targets: dict[str, set[str]] = defaultdict(set)
    for mid in models:
        id_targets[mid.lower()].add(mid)
    ambiguous_id_keys = {key for key, targets in id_targets.items() if len(targets) > 1}

    def index_alias(alias: str, mid: str) -> None:
        candidate_sources.append((alias, mid))
        key = alias.lower()
        if key not in ambiguous_id_keys:
            aliases.setdefault(key, mid)

    for mid in models:
        index_alias(mid, mid)
    compiled = data.get("aliases")
    if isinstance(compiled, dict):
        for alias, mid in compiled.items():
            if isinstance(alias, str) and isinstance(mid, str):
                index_alias(alias, mid)
    for mid, row in models.items():
        for alias in _str_list(row.get("aliases")):
            index_alias(alias, mid)

    caps_raw = data.get("capabilities")
    capabilities = (
        {cid: cap for cid, cap in caps_raw.items() if isinstance(cid, str) and isinstance(cap, dict)}
        if isinstance(caps_raw, dict)
        else {}
    )
    custom_node_authoring = _index_custom_node_authoring(data)
    playbook_slices = _index_playbook_slices(data)
    deps_raw = data.get("deprecations")
    deprecations = (
        {d["id"]: d for d in deps_raw if isinstance(d, dict) and isinstance(d.get("id"), str)}
        if isinstance(deps_raw, list)
        else {}
    )

    templates: dict[str, list[str]] = {}
    nodes: dict[str, list[str]] = {}
    for mid, row in models.items():
        resolves = row.get("resolves")
        if isinstance(resolves, dict):
            for template_id in _str_list(resolves.get("templates")):
                _append_unique(templates, template_id, mid)
            for node_class in _str_list(resolves.get("nodes")):
                _append_unique(nodes, node_class, mid)
        routing = row.get("routing")
        if isinstance(routing, list):
            for rule in routing:
                if isinstance(rule, dict) and isinstance(rule.get("use"), str):
                    _append_unique(templates, rule["use"], mid)
    for cap in capabilities.values():
        picks = cap.get("picks")
        if not isinstance(picks, list):
            continue
        for p in picks:
            if isinstance(p, dict) and isinstance(p.get("template"), str) and isinstance(p.get("model"), str):
                _append_unique(templates, p["template"], p["model"])

    model_capabilities: dict[str, list[str]] = {}
    for cid, cap in capabilities.items():
        cap_picks = cap.get("picks")
        if not isinstance(cap_picks, list):
            continue
        for p in cap_picks:
            if isinstance(p, dict) and isinstance(p.get("model"), str):
                _append_unique(model_capabilities, p["model"], cid)

    capability_keys: dict[str, str] = {cid: cid for cid in capabilities}
    for cid, cap in capabilities.items():
        for alias in _str_list(cap.get("aliases")):
            if alias:
                capability_keys.setdefault(alias, cid)

    capability_tokens = tuple(
        (
            tuple(sorted(counts.items())),
            _normalize(key),
            _conversion_pairs(key),
            cid,
        )
        for key, cid in capability_keys.items()
        if (counts := _counts(key)) and not _short_key(key)
    )
    key_words: dict[str, set[str]] = defaultdict(set)
    for count_items, _, _, cid in capability_tokens:
        key_words[cid] |= {word for word, _ in count_items}
    capability_context = {
        cid: _tokens(_CONTEXT_END.split(desc, maxsplit=1)[0]) - key_words[cid]
        for cid, cap in capabilities.items()
        if isinstance(desc := cap.get("description"), str)
    }

    normalized_aliases = _normalized_map(aliases, ids=models)

    def indexed_target(alias: str) -> str | None:
        raw = alias.strip()
        if raw in models:
            return raw
        model_id = aliases.get(raw.lower())
        if model_id is None:
            model_id = normalized_aliases.get(_normalize(raw))
        return model_id if model_id in models else None

    candidate_aliases: dict[str, str] = {}
    for alias, mid in candidate_sources:
        # Eligibility is checked on the raw spelling before lowercasing, and a
        # candidate source and the id it offers must both observe the same
        # precedence as resolve_id. Padded ids remain loaded but are never safe
        # suggestion targets: trimming can select a different row now or later.
        if (
            mid == mid.strip()
            and _candidate_tokens(alias)
            and indexed_target(alias) == mid
            and indexed_target(mid) == mid
        ):
            candidate_aliases.setdefault(alias, mid)

    version = manifest.get("version") if manifest is not None else None
    compiled_at = manifest.get("compiled_at") if manifest is not None else None
    return Bundle(
        version=version[:MAX_VERSION_CHARS] if isinstance(version, str) else "unknown",
        source=source,
        stale=stale,
        as_of=datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        compiled_at=(compiled_at if isinstance(compiled_at, str) and len(compiled_at) <= MAX_VERSION_CHARS else None),
        path=path,
        models=models,
        capabilities=capabilities,
        deprecations=deprecations,
        aliases=aliases,
        candidate_aliases=candidate_aliases,
        templates=templates,
        nodes=nodes,
        model_capabilities=model_capabilities,
        custom_node_authoring=custom_node_authoring,
        playbook_slices=playbook_slices,
        normalized_aliases=normalized_aliases,
        normalized_capabilities=_normalized_map(capability_keys, ids=capabilities),
        capability_tokens=capability_tokens,
        capability_context=capability_context,
    )


# ---------------------------------------------------------------------------
# envelope enrichment
# ---------------------------------------------------------------------------


def _lookup(bundle: Bundle, queries: Iterable[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """-> ([(model_id, matched_key), ...], [capability_id, ...]), de-duplicated, input order.

    Keyed only, through the same :func:`resolve_id` the ``comfy knowledge resolve``
    verb uses, so a string the verb calls unknown never gets a row attached here.
    """
    models: list[tuple[str, str]] = []
    seen: set[str] = set()
    caps: list[str] = []
    for q in queries:
        exact = q.strip().lower()
        mid = resolve_id(bundle, q)
        if mid is not None and mid not in seen:
            seen.add(mid)
            models.append((mid, exact))
        cid = exact if exact in bundle.capabilities else bundle.normalized_capabilities.get(_normalize(q))
        if cid is None:
            cid = _resolve_tokens(bundle, q)
        if cid is not None and cid not in caps:
            caps.append(cid)
    return models, caps


@lru_cache(maxsize=4096)
def _key_counter(count_items: tuple[tuple[str, int], ...]) -> Counter:
    """Counter for a capability key's word multiset, built once per distinct key.

    :data:`Bundle.capability_tokens` stores the multiset as a sorted tuple so the
    frozen dataclass stays hashable, which means a ``Counter`` cannot live in the
    field itself. Rebuilding one per capability *per lookup* made each lookup about
    13x slower than it needs to be (comfy-cli owner review, 2026-10-07): the keys do
    not change between calls, only the query does.

    The returned Counter is SHARED across callers, so treat it as read-only.
    :func:`_resolve_tokens` only ever uses ``-`` and ``&``, which return new Counters
    and leave the operand untouched.
    """
    return Counter(dict(count_items))


# An unordered alias for "start and end frames" would also match
# "start frame and no end frame". Treat the pair as one phrase instead.
_FRAME_PAIR = re.compile(
    r"\bstart(?:ing)?(?:[ -]+frame)?[\s/&,+–-]+(?:and\s+)?(?:(?:an|the)\s+)?end(?:ing)?[ -]+frames?\b",
    re.IGNORECASE,
)
_FRAME_EXCLUSION = re.compile(
    r"\b(?:without|no|not|don['’]t|extract(?:ing)?|trim(?:ming)?|remove)\s+"
    r"(?:(?:use|using|between)\s+)?(?:the\s+)?$",
    re.IGNORECASE,
)


def _conversion_keys(bundle: Bundle, query: str) -> dict[tuple[tuple[str, int], ...], set[str]]:
    """Keep word order for explicit conversions between two single-word media.

    The word counts for "text to speech" and "speech to text" coincide.
    Constrain only that pair, and only if the bundle names a conversion
    in at least one direction. A different key such as "transcribe audio"
    can still match. If both directions are requested, retain both.
    """
    allowed: dict[tuple[tuple[str, int], ...], set[str]] = defaultdict(set)
    capability_keys = {
        direction
        for _, _, conversion_pairs, _ in bundle.capability_tokens
        for _, directions in conversion_pairs
        for direction in directions
    }
    for count_items, key, reverse in _ordered_conversion_keys(query, skip_placement=True):
        if key in capability_keys or reverse in capability_keys:
            allowed[count_items].add(key)
    return allowed


def _score_capabilities(
    bundle: Bundle, query: str
) -> tuple[dict[str, _CapabilityScore], dict[str, tuple[_CapabilitySpelling, ...]]]:
    """Every capability ``query`` touches at all, keyed to its match score.

    Split out of :func:`_resolve_tokens` so the ranking has exactly one
    implementation. That function needs only the unambiguous winner and throws
    the rest away; :func:`capability_candidates` needs the runners-up, and a
    second scoring loop would be free to drift from this one.

    Each key scores by the share of its words the query contains. A full match
    always counts. A partial one counts only when the query shares more words
    with the capability's description than the key words it lacks, so "poster
    with readable text" reaches ``text-in-image`` while "4K video generation"
    reaches nothing. Among capabilities that score the same, the key spelled
    out literally in the query wins ("text to image" over ``text-in-image``),
    then the one whose description the query echoes.

    Repeated words in a key count only when that key is literally present in the
    query. Otherwise each query word contributes at most once, so a phrase that
    happens to repeat a generic noun cannot satisfy a repeated-word alias.
    """
    if "first-last-frame" in bundle.capabilities:
        for pair in _FRAME_PAIR.finditer(query):
            if not _FRAME_EXCLUSION.search(query[: pair.start()]):
                query = query[: pair.start()] + "first last frame" + query[pair.end() :]
                break
    counts = _query_counts(query)
    if not counts:
        # Empty mapping, never None: this used to be `_resolve_tokens`'s own
        # early return, where the later `if not scored` guard absorbed it. A
        # second caller does not have that guard, so a query with no scoring
        # tokens ("generate", "???", non-Latin text) would crash the miss path
        # instead of answering it.
        return {}, {}
    words = frozenset(counts)
    literal = _normalize(query)
    conversions = _conversion_keys(bundle, query)
    scored: dict[str, _CapabilityScore] = {}
    winning_spellings: dict[str, list[_CapabilitySpelling]] = {}
    for count_items, key_norm, conversion_pairs, cid in bundle.capability_tokens:
        relevant_pairs = [
            (pair_counts, directions) for pair_counts, directions in conversion_pairs if pair_counts in conversions
        ]
        if relevant_pairs and any(
            directions.isdisjoint(conversions[pair_counts]) for pair_counts, directions in relevant_pairs
        ):
            continue
        key_counts = _key_counter(count_items)
        # Normalization intentionally ignores punctuation, but a normalized key
        # may also be a prefix of a longer word ("video to videogame").  A
        # repeated-word key is literal only when the query contains enough
        # distinct word tokens to satisfy its multiplicity.
        literal_hit = (
            key_norm in literal and _contains_normalized_word_span(query, key_norm) and not (key_counts - counts)
        )
        query_counts = counts if literal_hit else Counter(words)
        overlap = key_counts & query_counts
        hit = sum(overlap.values())
        if not hit:
            continue
        context = len(bundle.capability_context.get(cid, frozenset()) & words)
        missing = sum(key_counts.values()) - hit
        if missing and context <= missing:
            continue
        # Distinct overlap breaks ties: repeating one generic word must not tie a
        # specialist key that matched two different words.
        score = (hit / (hit + missing), len(overlap), len(key_norm) if literal_hit else 0, context)
        previous = scored.get(cid, (0.0, 0, 0, 0))
        spelling = (count_items, conversion_pairs)
        if score > previous:
            scored[cid] = score
            winning_spellings[cid] = [spelling]
        elif score == previous:
            winning_spellings.setdefault(cid, []).append(spelling)
    return scored, {cid: tuple(spellings) for cid, spellings in winning_spellings.items()}


def _resolve_tokens(bundle: Bundle, query: str) -> str | None:
    """Capability whose id or alias is worded inside ``query``; ``None`` if none is.

    Callers ask in sentences ("image to 3d model mesh") while the bundle is keyed
    on tags and ids ("Image to Model", "image-to-3d"), and :func:`_normalize`
    only strips punctuation, so the exact path misses everything phrased.

    Ambiguity resolves to nothing rather than to a guess, matching
    :func:`_normalized_map`: a tie between two capabilities is not an answer.
    """
    scored, winning_spellings = _score_capabilities(bundle, query)
    if not scored:
        return None
    best = max(scored.values())
    winners = [cid for cid, score in scored.items() if score == best]
    if len(winners) != 1:
        return None

    winner = winners[0]
    conversions = _conversion_keys(bundle, query)
    # Keep nondirectional pair-only spellings available as candidates, but do
    # not let one become a confident conversion answer when the bundle names
    # only the opposite direction. The veto applies only when every spelling
    # that earned this capability's winning score is such a pair-only match;
    # an unrelated winning id or alias remains eligible.
    if conversions and all(
        count_items in conversions and not conversion_pairs
        for count_items, conversion_pairs in winning_spellings[winner]
    ):
        return None
    return winner


def capability_candidates(bundle: Bundle, query: str, limit: int = MAX_CANDIDATES) -> list[str]:
    """Best-scoring capability ids for ``query``, most likely first.

    :func:`_resolve_tokens` answers only when one capability wins outright, which
    is right for routing: a tie must not become a guess. But a caller that got no
    answer still has to be told something, and "here is the whole catalog" is not
    it. These are the rows that scored at all, so a tie becomes two suggestions
    instead of silence.

    Ordering is the full score tuple descending, then id ascending so the list is
    stable for the same bundle and query.
    """
    scored, _ = _score_capabilities(bundle, query)
    ranked = sorted(scored.items(), key=lambda kv: (tuple(-part for part in kv[1]), kv[0]))
    return [cid for cid, _ in ranked[: max(0, limit)]]


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _texts(value: Any, key: str) -> list[str]:
    if not isinstance(value, list):
        return []
    out = [item[key] for item in value if isinstance(item, dict) and isinstance(item.get(key), str)]
    return out[:MAX_LIST_ITEMS]


def _model_entry(bundle: Bundle, model_id: str, row: dict, *, matched_on: str, brief: bool) -> dict:
    dep = bundle.deprecations.get(model_id)
    dep = dep if isinstance(dep, dict) else {}
    entry: dict[str, Any] = {
        "id": model_id,
        "matched_on": matched_on,
        "status": _text(row.get("status")),
        "tier": _text(row.get("tier")),
        "route": _text(row.get("route")),
    }
    superseded_by = dep.get("superseded_by") or row.get("superseded_by")
    if isinstance(superseded_by, str) and superseded_by:
        entry["superseded_by"] = superseded_by
    if isinstance(dep.get("deprecated_on"), str) and dep["deprecated_on"]:
        entry["deprecated_on"] = dep["deprecated_on"]
    if best_for := _str_list(row.get("best_for"))[:MAX_LIST_ITEMS]:
        entry["best_for"] = best_for
    if brief:
        return entry
    for key in ("not_for", "never_confuse_with"):
        if values := _str_list(row.get(key))[:MAX_LIST_ITEMS]:
            entry[key] = values
    routing_raw = row.get("routing")
    routing = (
        [{"when": _text(r.get("when")), "use": _text(r.get("use"))} for r in routing_raw if isinstance(r, dict)][
            :MAX_LIST_ITEMS
        ]
        if isinstance(routing_raw, list)
        else []
    )
    if routing:
        entry["routing"] = routing
    for key, text_key in (("pitfalls", "text"), ("corrections", "claim"), ("warnings", "text")):
        if texts := _texts(row.get(key), text_key):
            entry[key] = texts
    if isinstance(row.get("as_of"), str) and row["as_of"]:
        entry["as_of"] = row["as_of"]
    return entry


def pick_entry(bundle: Bundle, p: dict) -> dict:
    """One pick as emitted, plus the status and routing opinion of its model row.

    ``best_for`` is the head of the row's list, omitted when the row has none.
    The pick's ``caveat`` is written for one capability; the row's ``best_for``
    says what the model is for across all of them, which is what a routing
    decision reads.
    """
    model_id = _text(p.get("model"))
    row = (bundle.models.get(model_id) or {}) if model_id is not None else {}
    dep = (bundle.deprecations.get(model_id) or {}) if model_id is not None else {}
    entry = {
        "rank": pick_rank(p),
        "model": model_id,
        "route": _text(p.get("route")),
        "template": _text(p.get("template")),
        "caveat": _text(p.get("caveat")),
        "status": _text(row.get("status")),
        "superseded_by": _text(dep.get("superseded_by")) or _text(row.get("superseded_by")),
    }
    if best_for := [x for x in _str_list(row.get("best_for")) if x][:MAX_PICK_BEST_FOR]:
        entry["best_for"] = best_for
    return entry


def discovery_entries(capability: dict) -> list[dict]:
    """Project authored discovery routes into a bounded, explicitly unranked contract."""
    raw_routes = capability.get("discovery")
    if not isinstance(raw_routes, list):
        return []
    out: list[dict] = []
    for raw in raw_routes[:MAX_DISCOVERY_ROUTES]:
        if not isinstance(raw, dict):
            continue
        route = _text(raw.get("route"))
        if not route:
            continue
        entry: dict[str, Any] = {"route": route[:MAX_DISCOVERY_ID_CHARS], "ranking": "unranked"}
        if description := _text(raw.get("description")):
            entry["description"] = description[:MAX_DISCOVERY_TEXT_CHARS]
        templates = [x[:MAX_DISCOVERY_ID_CHARS] for x in _str_list(raw.get("templates"))[:MAX_DISCOVERY_ITEMS]]
        if templates:
            entry["templates"] = templates
        nodes = []
        raw_nodes = raw.get("nodes")
        if isinstance(raw_nodes, list):
            for raw_node in raw_nodes[:MAX_DISCOVERY_ITEMS]:
                if not isinstance(raw_node, dict) or not (node_id := _text(raw_node.get("id"))):
                    continue
                node = {"id": node_id[:MAX_DISCOVERY_ID_CHARS]}
                if description := _text(raw_node.get("description")):
                    node["description"] = description[:MAX_DISCOVERY_TEXT_CHARS]
                nodes.append(node)
        if nodes:
            entry["nodes"] = nodes
        raw_requires = raw.get("requires")
        if isinstance(raw_requires, dict):
            requires: dict[str, Any] = {}
            if comfyui := _text(raw_requires.get("comfyui")):
                requires["comfyui"] = comfyui[:MAX_VERSION_CHARS]
            distributions = [
                x[:MAX_VERSION_CHARS] for x in _str_list(raw_requires.get("distributions"))[:MAX_DISCOVERY_ITEMS]
            ]
            if distributions:
                requires["distributions"] = distributions
            if requires:
                entry["requires"] = requires
        out.append(entry)
    while out and len(json.dumps(out, ensure_ascii=False).encode()) > MAX_DISCOVERY_BYTES:
        out.pop()
    return out


def discovery_failure_policy(capability: dict) -> str | None:
    """Return the bounded authored reporting policy for a capability, when present."""
    policy = _text(capability.get("failure_policy"))
    return policy[:MAX_DISCOVERY_TEXT_CHARS] if policy else None


def _pick_entries(bundle: Bundle, capability_id: str, *, catalog_templates: Collection[str] | None) -> list[dict]:
    cap = pick(bundle, capability_id, with_fits=False)
    if cap is None:
        return []
    out: list[dict] = []
    for p in cap["picks"]:
        entry = {"capability": capability_id, **pick_entry(bundle, p)}
        template = entry["template"]
        if catalog_templates is not None and template is not None and template not in catalog_templates:
            entry["available_locally"] = False
            entry["unavailable_reason"] = UNAVAILABLE_LOCALLY
        out.append(entry)
        if len(out) >= MAX_PICKS:
            break
    return out


def _resolves_locally(
    row: dict, *, catalog_templates: Collection[str] | None, catalog_nodes: Collection[str] | None
) -> bool:
    """Version-skew check: False only when the row names ids for the catalogs on
    hand and not one of them is there. Either catalog resolving the row is enough.

    A False row is annotated, never dropped — a curated answer the install cannot
    run today is still the answer, and hiding it reads as "nothing is curated".
    """
    resolves = row.get("resolves")
    if not isinstance(resolves, dict):
        return True
    checked = False
    for catalog, key in ((catalog_templates, "templates"), (catalog_nodes, "nodes")):
        if catalog is None:
            continue
        ids = _str_list(resolves.get(key))
        if not ids:
            continue
        checked = True
        if any(i in catalog for i in ids):
            return True
    return not checked


def _block_bytes(block: dict) -> int:
    """Size of the block as the renderer will actually emit it (UTF-8, unescaped)."""
    return len(json.dumps(block, ensure_ascii=False).encode())


def _nudge_text(block: dict, head: str) -> str:
    """Point at ``capabilities_available`` rather than repeating the id list."""
    if "capabilities_available" not in block:
        return head
    return f"{head}; see capabilities_available"


def _hit_ids(block: dict) -> list[str]:
    """Model ids then ``cap:<id>`` for the capabilities the picks rank, in block order."""
    caps: list[str] = []
    for p in block["picks"]:
        if p["capability"] not in caps:
            caps.append(p["capability"])
    return [m["id"] for m in block["models"]] + [f"cap:{c}" for c in caps]


# Lists of a model row that `_fit` may shorten to keep the row itself, longest
# first. `best_for` stays whole: it is the one line that says what the row is.
_TRIMMABLE_LISTS = ("routing", "pitfalls", "not_for", "never_confuse_with", "warnings", "corrections")


def _trim_row(entry: dict) -> bool:
    """Drop the last item of the row's longest list; False when nothing is left to drop.

    Lists are authored most important first, so the tail goes. Each list keeps
    one item, and the row says it was shortened so a reader does not take a
    partial list for the whole one.
    """
    longest = max(_TRIMMABLE_LISTS, key=lambda k: len(entry.get(k) or ()))
    items = entry.get(longest)
    if not isinstance(items, list) or len(items) <= 1:
        return False
    items.pop()
    entry["trimmed"] = True
    return True


def _add_model_fits(bundle: Bundle, block: dict) -> None:
    """Use spare bytes for the same model constraints that knowledge pick exposes.

    Adding these before _fit could evict a whole model, including its
    availability and deprecation warnings. Try each surviving row in order.
    """
    for entry in block.get("models", []):
        fits = _copy_fits(bundle.models[entry["id"]].get("fits"))
        if fits is None:
            continue
        entry["fits"] = fits
        try:
            too_large = _block_bytes(block) > MAX_BLOCK_BYTES
        except (RecursionError, UnicodeEncodeError):
            too_large = True
        if too_large:
            del entry["fits"]


def _fit(block: dict, *, keep_row: bool = False, trim_row: bool = False) -> None:
    """Drop whole entries until the block fits MAX_BLOCK_BYTES.

    Read alongside :func:`_hit_ids`, which names what survives each pass.

    Models first, then picks, and ``capabilities_available`` last: it is the
    only thing that tells an agent which search terms reach a ranked table, so
    it outlives the answers to the current query.

    ``trim_row`` is for a query that named a model. The last row is then
    shortened before it is dropped, still ahead of the picks and the vocabulary.

    ``keep_row`` is for a call that named a template and asked for nothing
    else. Its first model row is the whole answer, and the search
    vocabulary answers a question that call did not ask. So the other rows go,
    then the vocabulary, then picks, then the tails of the row's own lists, and
    the row itself only when even that does not fit.
    """
    while True:
        block["hit_ids"] = _hit_ids(block)
        if _block_bytes(block) <= MAX_BLOCK_BYTES:
            return
        if keep_row and block["models"]:
            if len(block["models"]) > 1:
                block["models"].pop()
                continue
            if "capabilities_available" in block:
                del block["capabilities_available"]
                continue
            if block["picks"]:
                block["picks"].pop()
                continue
            if _trim_row(block["models"][0]):
                continue
        if block["models"]:
            # A row can exceed the ceiling by itself, so popping the last one
            # would answer a query that names the model with nothing.
            if trim_row and len(block["models"]) == 1 and _trim_row(block["models"][0]):
                continue
            block["models"].pop()
        elif block["picks"]:
            block["picks"].pop()
        elif "capabilities_available" in block:
            del block["capabilities_available"]
        else:
            return


def _capabilities_for(bundle: Bundle, entries: list[dict]) -> list[str]:
    """Capability ids ranking any entry the local catalog cannot resolve, in block order."""
    out: list[str] = []
    for entry in entries:
        if entry.get("available_locally") is not False:
            continue
        for cid in bundle.model_capabilities.get(entry["id"], ()):
            if cid not in out:
                out.append(cid)
    return out


def _set_nudge(block: dict, query: str, *, shed_vocabulary: bool = False) -> None:
    """One line naming the miss and pointing at the ids the bundle does cover.

    The pointer goes first if the block is over the cap, then the whole nudge —
    a block that ships without its nudge still beats one nothing reads.
    ``shed_vocabulary`` drops ``capabilities_available`` ahead of the nudge, for
    an otherwise empty block where the nudge is the only thing left to read.
    """
    head = f"no curated knowledge for {query!r}"
    block["nudge"] = _nudge_text(block, head)
    if _block_bytes(block) > MAX_BLOCK_BYTES:
        block["nudge"] = head
    if shed_vocabulary and _block_bytes(block) > MAX_BLOCK_BYTES:
        block.pop("capabilities_available", None)
    if _block_bytes(block) > MAX_BLOCK_BYTES:
        del block["nudge"]


def log_query(
    command: str,
    queries: list[str],
    *,
    hit_ids: list,
    zero_hit: bool,
    bundle: Bundle,
    uncurated: list[str] | None = None,
) -> None:
    """Feed the curation miss log. Consent-gated and best-effort, like every other event.

    This is the one place a search term ships verbatim, clipped to
    ``MAX_QUERY_CHARS``: what people asked for that the bundle does not cover is
    the whole reason the event exists. The generic ``track_command`` kwarg dump
    gets no search term, which is why ``capability`` sits in its redaction set.

    ``hit_ids`` names capabilities ``cap:<id>`` and models by bare id, the same
    way :func:`attach` fills the block's own ``hit_ids``.

    ``uncurated`` is the subset of ``queries`` the bundle keys nothing for, the
    same list :func:`attach` puts on the block. The verbs that resolve a single
    term omit it rather than send it empty, since ``hit_ids`` already says so.
    """
    try:
        from comfy_cli import tracking

        props = {
            "command": command,
            "queries": queries,
            "hit_ids": hit_ids,
            "zero_hit": zero_hit,
            "bundle_version": bundle.version,
            "compiled_at": bundle.compiled_at,
        }
        if uncurated is not None:
            props["uncurated_queries"] = uncurated
        tracking.track_event("knowledge_query", props)
    except Exception:  # noqa: BLE001 — telemetry never decides whether a payload ships
        return


def attach(
    payload: dict,
    *,
    command: str = "",
    queries: Iterable[str] = (),
    models: Iterable[str] = (),
    templates: Iterable[str] = (),
    nodes: Iterable[str] = (),
    catalog_templates: Collection[str] | None = None,
    catalog_nodes: Collection[str] | None = None,
    brief: bool = False,
    thin: bool = False,
    qualified: bool = True,
) -> None:
    """Append a capped ``knowledge`` block to ``payload`` for what the command was asked about.

    ``queries`` is the subject the caller was asked about, resolved as model
    aliases or capability names. ``models`` are aliases the command listed on its
    own, resolved the same way but never treated as the subject, so a listing's
    rows cannot satisfy the nudge or enter the miss log as a typed query.
    ``templates`` and ``nodes`` go through the reverse index. ``catalog_*`` are the ids the
    command actually loaded; a row or pick they do not resolve is marked
    ``available_locally: false`` rather than hidden, and a row marked that way
    pulls in the ranked picks for its capabilities so the caller still sees
    something runnable. ``thin`` marks a command
    whose own result was empty, which is the only case that earns ``zero_hit``;
    a query that resolved to nothing earns a nudge on its own.

    Three fields carry the miss, and every one of them also reaches
    :func:`log_query`, so a consumer holding only the envelope recovers what the
    consent-gated event was told. ``uncurated_queries`` names the terms the
    bundle keys nothing for, on any block, including one whose rows arrived
    through the reverse index while the typed term matched nothing. ``hit_ids:
    []`` says nothing curated came back at all. ``zero_hit`` says the command's
    own result was empty too, which separates a gap the caller felt from one it
    never noticed.

    A query nothing curated answers therefore still attaches, carrying no rows.
    A rowless block naming ids in ``hit_ids`` and no ``uncurated_queries`` is
    knowledge that exists and did not fit, shed by the byte ceiling, rather than
    a gap in the bundle.

    ``qualified=False`` says the call named no subject — an unfiltered listing,
    whose rows are the whole catalog rather than an answer to anything. Nothing
    is attached there: a curated row picked out of 3655 listed nodes reads as the
    answer to a question nobody asked. Fail-open: any exception leaves ``payload``
    exactly as it was.

    ``COMFY_KNOWLEDGE_DISABLE`` suppresses the block entirely. A cached bundle
    keeps being read once it exists, stale or not, and the default URL means a
    signed-in install fetches one without being asked, so this is the only off
    switch. Following ``DO_NOT_TRACK``, any value but empty or ``"0"`` disables.
    """
    try:
        disable = os.environ.get(ENV_DISABLE, "")
        if disable and disable != "0":
            return
        if not qualified:
            return
        bundle = load_bundle(cache_only=True)
        if bundle is None:
            return
        query_list = [q.strip()[:MAX_QUERY_CHARS] for q in queries if isinstance(q, str) and q.strip()]
        model_hits, cap_hits = _lookup(bundle, query_list)
        # Per term, because one term landing says nothing about the ones beside
        # it: `templates ls --tag lipsync --name-sub FLF2V` resolves the tag and
        # misses the name, and a curator ranking gaps needs to see FLF2V.
        uncurated = [q for q in query_list if _lookup(bundle, [q]) == ([], [])]
        query_resolved = bool(model_hits or cap_hits)
        named_models = {mid for mid, _ in model_hits}
        listed_hits, listed_caps = _lookup(bundle, [m for m in models if isinstance(m, str) and m.strip()])
        seen = named_models.copy()
        for mid, matched_on in listed_hits:
            if mid not in seen:
                seen.add(mid)
                model_hits.append((mid, matched_on))
        cap_hits.extend(cid for cid in listed_caps if cid not in cap_hits)
        reverse_answers: set[str] = set()
        template_answered = False
        for ids, index in ((templates, bundle.templates), (nodes, bundle.nodes)):
            for ident in ids:
                mids = index.get(ident, ())
                if mids:
                    reverse_answers.add(_normalize(ident))
                    template_answered = template_answered or index is bundle.templates
                for mid in mids:
                    if mid not in seen:
                        seen.add(mid)
                        model_hits.append((mid, ident))

        entries: list[dict] = []
        for mid, matched_on in model_hits:
            row = bundle.models.get(mid)
            if not isinstance(row, dict):
                continue
            entry = _model_entry(bundle, mid, row, matched_on=matched_on, brief=brief)
            if not _resolves_locally(row, catalog_templates=catalog_templates, catalog_nodes=catalog_nodes):
                entry["available_locally"] = False
                entry["unavailable_reason"] = UNAVAILABLE_LOCALLY
            entries.append(entry)
        # Both the count cap and _fit discard from the tail. Keep direct
        # matches ahead of incidental rows, preserving rank within each group.
        entries.sort(
            key=lambda e: (e["id"] not in named_models, e.get("tier") != "law", e.get("available_locally") is False)
        )
        entries = entries[: MAX_MODELS_BRIEF if brief else MAX_MODELS]
        if uncurated:
            # A node class or template id passed as both a query and a reverse-index
            # key is a term the bundle does cover. Read before the cap and the
            # model-id dedupe, because a term the bundle answers is not a gap
            # whether or not its row won a place in the block. Normalized on both
            # sides, since node search matches a class name loosely and the term
            # here is whatever the caller typed.
            uncurated = [q for q in uncurated if _normalize(q) not in reverse_answers]
        query_resolved = len(uncurated) < len(query_list)

        picks: list[dict] = []
        for cid in cap_hits:
            picks.extend(_pick_entries(bundle, cid, catalog_templates=catalog_templates))
        if not picks:
            # A row matched by model name rather than by capability, which this
            # install cannot run, would otherwise ship as a dead end: curated,
            # unavailable, and next to nothing the caller could reach for. Its
            # capabilities carry the ranked answer, so borrow them.
            for cid in _capabilities_for(bundle, entries):
                picks.extend(_pick_entries(bundle, cid, catalog_templates=catalog_templates))
        picks = picks[:MAX_PICKS]

        block: dict[str, Any] = {
            "bundle_version": bundle.version,
            "stale": bundle.stale,
            "as_of": bundle.as_of,
            "compiled_at": bundle.compiled_at,
            "models": entries,
            "picks": picks,
            "capabilities_available": sorted(bundle.capabilities),
            "hit_ids": [],
            "zero_hit": False,
        }
        had_hits = bool(entries or picks)
        if uncurated:
            # Inside the block before _fit, so the ceiling sheds a curated row
            # ahead of the record of the gap. A row runs to hundreds of bytes and
            # answers one query; this is every term that missed, and the event it
            # has to agree with sheds nothing.
            block["uncurated_queries"] = uncurated
        matched_ids = _hit_ids(block)
        # A call that named a template and typed no query asked about that one
        # template, so its row is kept ahead of the search vocabulary.
        _fit(
            block,
            keep_row=template_answered and not query_list,
            trim_row=bool(entries and entries[0]["id"] in named_models),
        )
        if _block_bytes(block) > MAX_BLOCK_BYTES:
            # Terms long enough to overrun on their own, after _fit shed all it
            # can. The record is the last thing left to give up.
            block.pop("uncurated_queries", None)
        attached = True
        if not block["models"] and not block["picks"]:
            if had_hits or not (thin and query_list):
                attached = False
            else:
                block["zero_hit"] = True
                _set_nudge(block, query_list[0], shed_vocabulary=True)
        elif query_list and not query_resolved:
            # A browse that returns rows the reverse index enriched, while the
            # query itself matched neither a model nor a capability. Not a
            # zero_hit: that feeds the miss log and means an empty block.
            _set_nudge(block, query_list[0])
        if not attached and query_list:
            # The miss reaches log_query, and a consumer with no telemetry
            # client of its own has only the envelope to read it from. Carrying
            # no rows is what keeps an empty block off the caller's context.
            marker = {
                "bundle_version": bundle.version,
                "stale": bundle.stale,
                "as_of": bundle.as_of,
                "compiled_at": bundle.compiled_at,
                # What matched before _fit, not what survived it. Rows shed to
                # make the ceiling are curated knowledge that exists, and filing
                # them as a gap would put a covered term in the curation inbox.
                "hit_ids": matched_ids,
                "zero_hit": block["zero_hit"],
            }
            if uncurated:
                marker["uncurated_queries"] = uncurated
            if _block_bytes(marker) <= MAX_BLOCK_BYTES:
                block = marker
                attached = True
        if query_list:
            log_query(
                command,
                query_list,
                hit_ids=block.get("hit_ids", []),
                zero_hit=block.get("zero_hit", False),
                uncurated=uncurated or None,
                bundle=bundle,
            )
        if attached:
            if not brief:
                _add_model_fits(bundle, block)
            payload["knowledge"] = block
    except Exception:  # noqa: BLE001 — knowledge is additive; the payload ships unchanged on any failure
        return


def refresh_if_stale() -> None:
    """Re-fetch the bundle when the cache has expired.

    For warm paths only — commands already doing slower work, or holding a
    process open long enough for a fetch to land. :func:`attach` never calls
    this: a discovery turn must not wait on the network.
    """
    try:
        if os.environ.get(ENV_FILE, "").strip():
            return
        knowledge_path, _ = cache_paths()
        if _cache_is_fresh(knowledge_path):
            return
        load_bundle(force_fetch=True)
    except Exception:  # noqa: BLE001 — a refresh that fails leaves the cache exactly as it was
        return
