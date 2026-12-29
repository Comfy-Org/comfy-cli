"""Find models the user does not have yet, on Civitai or Hugging Face.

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

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

SOURCES = ("civitai", "hf")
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


def base_family(base_model: str | None) -> str | None:
    """Map a provider's base-model string to one normalized family, or None."""
    if not base_model:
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
        for m in (data or {}).get("items") or []:
            if not isinstance(m, dict) or (m.get("nsfw") and not allow_nsfw):
                continue
            versions = m.get("modelVersions") or [{}]
            v = versions[0] if isinstance(versions[0], dict) else {}
            files = [f for f in v.get("files") or [] if isinstance(f, dict)]
            f = next((x for x in files if x.get("primary")), files[0] if files else {})
            hit = ExternalModelHit(
                source=self.name,
                id=str(m.get("id", "")),
                name=str(m.get("name", "")),
                type=_CIVITAI_TYPES_BACK.get(m.get("type"), "other"),
                base_model=v.get("baseModel"),
                base_family=base_family(v.get("baseModel")),
                download_url=v.get("downloadUrl"),
                page_url=f"https://civitai.com/models/{m.get('id')}",
                filename=f.get("name"),
                size_kb=f.get("sizeKB"),
                sha256=(f.get("hashes") or {}).get("SHA256"),
                trained_words=[str(w) for w in v.get("trainedWords") or []],
                nsfw=bool(m.get("nsfw")),
                downloads=(m.get("stats") or {}).get("downloadCount"),
                commercial_use=m.get("allowCommercialUse"),
            )
            if base and hit.base_family != base:
                continue
            hits.append(hit)
        return hits[:limit]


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
            if not isinstance(m, dict) or not m.get("id"):
                continue
            tags = [str(t) for t in m.get("tags") or []]
            nsfw = "not-for-all-audiences" in tags
            if nsfw and not allow_nsfw:
                continue
            files = [
                s.get("rfilename")
                for s in m.get("siblings") or []
                if isinstance(s, dict) and str(s.get("rfilename", "")).endswith(".safetensors")
            ]
            base_model = next(
                (t.split(":", 1)[1] for t in tags if t.startswith("base_model:") and t.count(":") == 1), None
            )
            fn = files[0] if files else None
            repo = m["id"]
            hit = ExternalModelHit(
                source=self.name,
                id=repo,
                name=repo,
                type="lora" if "lora" in tags else "other",
                base_model=base_model,
                base_family=base_family(base_model),
                download_url=f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(fn)}" if fn else None,
                page_url=f"https://huggingface.co/{repo}",
                filename=fn,
                nsfw=nsfw,
                downloads=m.get("downloads"),
            )
            if base and hit.base_family != base:
                continue
            hits.append(hit)
        return hits[:limit]


PROVIDERS: dict[str, ExternalSearchProvider] = {"civitai": CivitaiProvider(), "hf": HuggingFaceProvider()}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _head_status(url: str, timeout: float = 10.0) -> int:
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        return opener.open(urllib.request.Request(url, method="HEAD", headers=_UA), timeout=timeout).status
    except urllib.error.HTTPError as e:
        return e.code


def check_access(hits: list[ExternalModelHit]) -> None:
    """Set ``needs_token`` from an unauthenticated HEAD on each download URL.

    Civitai answers 401 for creator-gated files that look identical in search, so
    this probe is the only signal. A failed probe leaves the field ``None``.
    """
    for h in hits:
        if not h.download_url:
            continue
        try:
            h.needs_token = _head_status(h.download_url) in (401, 403)
        except (urllib.error.URLError, OSError):
            h.needs_token = None


def search(
    query: str,
    *,
    sources: list[str],
    type_: str | None = None,
    base: str | None = None,
    limit: int = 20,
    allow_nsfw: bool = False,
) -> tuple[list[ExternalModelHit], dict[str, str]]:
    """Fan out to each source. Returns ``(hits, errors)``: one source down does not hide the others."""
    hits: list[ExternalModelHit] = []
    errors: dict[str, str] = {}
    for name in sources:
        try:
            hits += PROVIDERS[name].search(query, type_=type_, base=base, limit=limit, allow_nsfw=allow_nsfw)
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as e:
            errors[name] = f"{type(e).__name__}: {e}"
    return hits, errors
