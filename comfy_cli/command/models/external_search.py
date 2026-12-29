"""Search public models on Civitai or Hugging Face.

``comfy models search --source civitai|hf|external`` reads public search APIs with no
token. Each provider maps its own response into one row shape, so a caller that
asks for "pixel art LoRAs for SDXL" gets comparable rows from both, each with a
``download_url`` that ``comfy model download --url`` accepts.

Measured on 2026-12-29 (25 Civitai LoRA hits across five style queries):

- Civitai has no public v2 search (``GET /api/v2/models`` is 404); v1 is it.
- 11 of 25 Civitai downloads answer 401 without a Civitai token, and nothing in
  the search response predicts which. ``--check-access`` probes each URL with a
  HEAD request and sets ``needs_token``; without it the field is ``None``.
- Providers spell base models differently (``SDXL 1.0`` vs
  ``stabilityai/stable-diffusion-xl-base-1.0``), so rows carry ``base_family``,
  a normalized name, and ``--base`` filters on it.

NSFW results are dropped unless ``--allow-nsfw`` is passed.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

SOURCES = ("civitai", "hf")
TYPES = ("lora", "checkpoint")
_TYPE_ALIASES = {"lora": "lora", "loras": "lora", "checkpoint": "checkpoint", "checkpoints": "checkpoint"}
# Hosts a ``--check-access`` probe may contact. Anything else in a provider's
# response is left unchecked rather than probed.
_PROBE_HOSTS = ("civitai.com", "huggingface.co")
_PROBE_WORKERS = 8
_PROBE_DEADLINE_S = 30.0
_MAX_BYTES = 8 * 1024 * 1024
_UA = {"User-Agent": "comfy-cli (models search)"}

# Normalized base families. Order matters: the first pattern that matches wins,
# so the more specific spellings come before the general ones.
_BASE_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("flux1", re.compile(r"flux[\s._-]*\.?1|flux\.1|black-forest-labs/flux\.?1", re.I)),
    ("sdxl", re.compile(r"sdxl|stable-diffusion-xl|\bpony\b|illustrious|noobai", re.I)),
    ("sd35", re.compile(r"sd[\s._-]*3\.5|stable-diffusion-3\.5", re.I)),
    ("sd15", re.compile(r"sd[\s._-]*1\.5|stable-diffusion-v1-5|stable-diffusion-v1\.5", re.I)),
    ("wan", re.compile(r"\bwan[\s._-]*(video[\s._-]*)?\d|wan-ai/", re.I)),
    ("qwen_image", re.compile(r"qwen[\s._-]*image|qwen/qwen-image", re.I)),
    ("hunyuan_video", re.compile(r"hunyuan[\s._-]*video", re.I)),
)
BASE_FAMILIES = tuple(name for name, _ in _BASE_FAMILIES)


def normalize_type(type_: str | None) -> str | None:
    """``loras`` -> ``lora``; None for a type no provider can filter on."""
    return _TYPE_ALIASES.get((type_ or "").strip().lower())


def base_family(base_model: str | None) -> str | None:
    """Map a provider's base-model string to one normalized family, or None."""
    if not isinstance(base_model, str) or not base_model:
        return None
    for name, pat in _BASE_FAMILIES:
        if pat.search(base_model):
            return name
    return None


@dataclass
class ExternalModelHit:
    source: str
    id: str
    name: str
    type: str  # lora | checkpoint | other
    base_model: str | None
    base_family: str | None
    download_url: str | None  # what `comfy model download --url` takes
    page_url: str
    filename: str | None = None
    size_kb: float | None = None
    sha256: str | None = None
    trained_words: list[str] = field(default_factory=list)
    nsfw: bool = False
    downloads: int | None = None
    commercial_use: list[str] | None = None
    needs_token: bool | None = None  # None = not checked

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


class ExternalSearchProvider(Protocol):
    name: str

    def search(
        self, query: str, *, type_: str | None, base: str | None, limit: int, allow_nsfw: bool
    ) -> list[ExternalModelHit]: ...


def _fetch_json(url: str, timeout: float = 30.0) -> Any:
    """GET a public JSON endpoint, no credentials, body capped at ``_MAX_BYTES``."""
    req = urllib.request.Request(url, headers={**_UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https hosts
        body = resp.read(_MAX_BYTES + 1)
    if len(body) > _MAX_BYTES:
        raise ValueError(f"response from {urllib.parse.urlsplit(url).netloc} exceeded {_MAX_BYTES} bytes")
    return json.loads(body)


def _as_list(x: Any) -> list:
    return x if isinstance(x, list) else []


def _as_dict(x: Any) -> dict:
    return x if isinstance(x, dict) else {}


def _as_str(x: Any) -> str | None:
    return x if isinstance(x, str) else None


def _as_int(x: Any) -> int | None:
    return x if isinstance(x, int) and not isinstance(x, bool) else None


_SHARD = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")


def _pick_hf_file(names: list[str]) -> str | None:
    """One root-level, unsharded ``.safetensors`` weight, or None.

    Nested files are diffusers components or training epochs, and a shard is not
    a usable single-file download, so neither is offered as the install link.
    """
    root = [n for n in names if n.endswith(".safetensors") and "/" not in n and not _SHARD.search(n)]
    return root[0] if len(root) == 1 else (min(root, key=len) if root else None)


_CIVITAI_TYPES = {"lora": "LORA", "checkpoint": "Checkpoint"}
_CIVITAI_TYPES_BACK = {"LORA": "lora", "Checkpoint": "checkpoint"}


class CivitaiProvider:
    name = "civitai"

    def search(self, query, *, type_, base, limit, allow_nsfw):
        params = {"query": query, "limit": str(min(max(limit * 3, 10), 100)), "nsfw": str(allow_nsfw).lower()}
        if type_ in _CIVITAI_TYPES:
            params["types"] = _CIVITAI_TYPES[type_]
        data = _fetch_json("https://civitai.com/api/v1/models?" + urllib.parse.urlencode(params))
        hits: list[ExternalModelHit] = []
        items = data.get("items") if isinstance(data, dict) else None
        for m in items if isinstance(items, list) else []:
            if not isinstance(m, dict) or (m.get("nsfw") and not allow_nsfw):
                continue
            try:
                hit = self._map(m)
            except (TypeError, ValueError, AttributeError, KeyError, IndexError):
                continue  # one malformed item does not sink the page
            if type_ and hit.type != type_:
                continue
            if base and hit.base_family != base:
                continue
            hits.append(hit)
        return hits[:limit]

    def _map(self, m: dict) -> ExternalModelHit:
        versions = m.get("modelVersions")
        v = versions[0] if isinstance(versions, list) and versions and isinstance(versions[0], dict) else {}
        files = [f for f in _as_list(v.get("files")) if isinstance(f, dict)]
        f = next((x for x in files if x.get("primary")), files[0] if files else {})
        mtype = m.get("type")
        url = v.get("downloadUrl")
        return ExternalModelHit(
            source=self.name,
            id=str(m.get("id", "")),
            name=str(m.get("name", "")),
            type=_CIVITAI_TYPES_BACK.get(mtype, "other") if isinstance(mtype, str) else "other",
            base_model=_as_str(v.get("baseModel")),
            base_family=base_family(_as_str(v.get("baseModel"))),
            download_url=url if isinstance(url, str) else None,
            page_url=f"https://civitai.com/models/{m.get('id')}",
            filename=_as_str(f.get("name")),
            size_kb=f.get("sizeKB") if isinstance(f.get("sizeKB"), (int, float)) else None,
            sha256=_as_str(_as_dict(f.get("hashes")).get("SHA256")),
            trained_words=[str(w) for w in _as_list(v.get("trainedWords"))],
            nsfw=bool(m.get("nsfw")),
            downloads=_as_int(_as_dict(m.get("stats")).get("downloadCount")),
            commercial_use=[str(x) for x in _as_list(m.get("allowCommercialUse"))] or None,
        )


class HuggingFaceProvider:
    name = "hf"

    def search(self, query, *, type_, base, limit, allow_nsfw):
        params = [("search", query), ("limit", str(min(max(limit * 3, 10), 100))), ("sort", "downloads")]
        params.append(("full", "true"))
        if type_ == "lora":
            params.append(("filter", "lora"))
        data = _fetch_json("https://huggingface.co/api/models?" + urllib.parse.urlencode(params))
        hits: list[ExternalModelHit] = []
        for m in data if isinstance(data, list) else []:
            if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m.get("id"):
                continue
            try:
                hit = self._map(m)
            except (TypeError, ValueError, AttributeError, KeyError, IndexError):
                continue
            if hit is None or (hit.nsfw and not allow_nsfw):
                continue
            # HF has no checkpoint filter; a repo not tagged lora is "other" and
            # so never matches --type checkpoint rather than matching silently.
            if type_ and hit.type != type_:
                continue
            if base and hit.base_family != base:
                continue
            hits.append(hit)
        return hits[:limit]

    def _map(self, m: dict) -> ExternalModelHit | None:
        tags = [str(t) for t in _as_list(m.get("tags"))]
        names = [str(s.get("rfilename")) for s in _as_list(m.get("siblings")) if isinstance(s, dict)]
        fn = _pick_hf_file(names)
        if fn is None:
            return None  # no single-file weight `comfy model download --url` could take
        base_model = next((t.split(":", 1)[1] for t in tags if t.startswith("base_model:") and t.count(":") == 1), None)
        repo = m["id"]
        # Pin to the listed commit when the API gives one: `resolve/main` 404s on
        # repos whose default branch is not main.
        rev = m.get("sha") if isinstance(m.get("sha"), str) and m.get("sha") else "main"
        return ExternalModelHit(
            source=self.name,
            id=repo,
            name=repo,
            type="lora" if "lora" in tags else "other",
            base_model=base_model,
            base_family=base_family(base_model),
            download_url=f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(fn)}",
            page_url=f"https://huggingface.co/{repo}",
            filename=fn,
            nsfw="not-for-all-audiences" in tags,
            downloads=_as_int(m.get("downloads")),
        )


PROVIDERS: dict[str, ExternalSearchProvider] = {"civitai": CivitaiProvider(), "hf": HuggingFaceProvider()}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _probe_allowed(url: str) -> bool:
    """Only https URLs on a provider's own hosts are probed (no loopback, file: or metadata IPs)."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(host == h or host.endswith("." + h) for h in _PROBE_HOSTS)


def _head_status(url: str, timeout: float = 10.0) -> int:
    # Only HTTPS plus error processing: no file, ftp or data handlers.
    opener = urllib.request.OpenerDirector()
    for handler in (urllib.request.HTTPSHandler(), urllib.request.HTTPErrorProcessor(), _NoRedirect()):
        opener.add_handler(handler)
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    try:
        with opener.open(urllib.request.Request(url, method="HEAD", headers=_UA), timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        code = e.code
        e.close()
        return code


def _needs_token(status: int) -> bool | None:
    """401/403 -> True; 2xx/3xx -> False; anything else (404, 405, 429, 5xx) is unknown."""
    if status in (401, 403):
        return True
    if 200 <= status < 400:
        return False
    return None


def _probe(url: str) -> bool | None:
    try:
        return _needs_token(_head_status(url))
    except (urllib.error.URLError, OSError, ValueError, TypeError, http.client.HTTPException):
        return None


def check_access(hits: list[ExternalModelHit], *, deadline_s: float = _PROBE_DEADLINE_S) -> None:
    """Set ``needs_token`` from an unauthenticated HEAD on each download URL.

    Civitai answers 401 for creator-gated files that look identical in search, so
    this probe is the only signal. A failed, refused, unclear or late probe leaves
    the field ``None``. Probes run concurrently under one overall deadline.
    """
    todo = [h for h in hits if h.download_url and _probe_allowed(h.download_url)]
    if not todo:
        return
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=_PROBE_WORKERS)
    try:
        futs = {pool.submit(_probe, h.download_url): h for h in todo}
        done, _ = concurrent.futures.wait(futs, timeout=deadline_s)
        for fut in done:
            futs[fut].needs_token = fut.result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _interleave(groups: list[list[ExternalModelHit]], limit: int) -> list[ExternalModelHit]:
    out: list[ExternalModelHit] = []
    for i in range(max((len(g) for g in groups), default=0)):
        out += [g[i] for g in groups if i < len(g)]
    return out[:limit]


def search(
    query: str,
    *,
    sources: list[str],
    type_: str | None = None,
    base: str | None = None,
    limit: int = 20,
    allow_nsfw: bool = False,
) -> tuple[list[ExternalModelHit], dict[str, str]]:
    """Fan out to each source. Returns ``(hits, errors)``: one source down does not hide the others.

    Results are interleaved across sources and capped at ``limit`` in total.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    groups: list[list[ExternalModelHit]] = []
    errors: dict[str, str] = {}
    for name in sources:
        try:
            groups.append(PROVIDERS[name].search(query, type_=type_, base=base, limit=limit, allow_nsfw=allow_nsfw))
        except Exception as e:  # noqa: BLE001 - any provider failure becomes a source_errors entry
            errors[name] = f"{type(e).__name__}: {e}"
    return _interleave(groups, limit), errors
