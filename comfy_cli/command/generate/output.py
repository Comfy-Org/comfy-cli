"""Output handling: --download templating, URL printing, binary response writes.

Templating tokens: ``{request_id}``, ``{index}``, ``{ext}``. A trailing ``/``
on the template means "use a default filename in this directory."
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from pathlib import Path
from string import Formatter

import httpx

# NOT migrated to `comfy_cli.output.rprint` on purpose: `print_urls` / `print_saved`
# are `generate`'s primary result, and `generate` emits no renderer envelope. See
# the note in `comfy_cli/command/generate/app.py`.
from rich import print as rprint

from comfy_cli.command.generate import client

_EXT_FROM_MIME = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/svg+xml": "svg",
}


# The job id and the URL's extension come from the partner's response, so they
# are file-name text, never path text: anything outside this set becomes ``_``
# and leading dots go, so ``..`` or ``/etc/x`` cannot leave the download dir.
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])", re.IGNORECASE)
_SAFE_EXT = re.compile(r"[a-z0-9]{1,10}")
_MAX_NAME_LEN = 128


def _safe_name(value: str) -> str:
    original = str(value)
    name = _UNSAFE_NAME_CHARS.sub("_", original).lstrip(".")
    reserved = _WINDOWS_DEVICE.fullmatch(name.partition(".")[0])
    if (
        name
        and name == original
        and name == name.lower()
        and len(name) <= _MAX_NAME_LEN
        and not name.endswith(".")
        and not reserved
    ):
        return name
    if reserved:
        name = f"_{name}"
    # Replacing characters and truncating both lose information. Keep a
    # digest of the full ID so those jobs still get distinct destinations.
    digest = hashlib.sha256(original.encode("utf-8", errors="surrogatepass")).hexdigest()[:24]
    prefix = (name or "output")[: _MAX_NAME_LEN - len(digest) - 1]
    # The separator cannot appear in an unchanged ID.
    return f"{prefix}~{digest}"


def _safe_ext(ext: str, default: str = "png") -> str:
    ext = ext.lower()
    return ext if _SAFE_EXT.fullmatch(ext) else default


def _ext_from_url(url: str) -> str:
    suffix = Path(url.split("?", 1)[0]).suffix.lstrip(".").lower()
    return _safe_ext(suffix) if suffix else "png"


def _ext_from_response(resp: httpx.Response) -> str:
    ct = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if ct in _EXT_FROM_MIME:
        return _EXT_FROM_MIME[ct]
    guess = mimetypes.guess_extension(ct) or ""
    return guess.lstrip(".") or "bin"


def _resolve_template(template: str, request_id: str, index: int, ext: str, *, auto_index: bool = False) -> Path:
    """Fill the user's template. Only ``template`` may name directories: the
    remote ``request_id`` and ``ext`` are reduced to one safe file-name part."""
    request_id, ext = _safe_name(request_id), _safe_ext(ext, "bin")
    if template.endswith(("/", "\\")) or Path(template).is_dir():
        # Directory shorthand.
        path = Path(template) / f"{request_id}_{index}.{ext}"
    else:
        if auto_index:
            # Replace a literal extension or the extension field, leaving format specs intact.
            literal_tail = ""
            has_extension_field = False
            ext_field_text = ""
            for literal, field, spec, conversion in Formatter().parse(template):
                literal_tail += literal
                if field is not None:
                    has_extension_field = field == "ext" and literal_tail.endswith(".")
                    if has_extension_field:
                        # Keep the whole field ({ext!s}, {ext:3}) so removesuffix matches it.
                        ext_field_text = (
                            "{ext" + (f"!{conversion}" if conversion else "") + (f":{spec}" if spec else "") + "}"
                        )
                        literal_tail = "x." + ext_field_text
                    else:
                        literal_tail = "x"
            if has_extension_field and literal_tail == "x." + ext_field_text:
                suffix = "." + ext_field_text
                # Formatter.parse gives the same empty spec for {ext} and {ext:}.
                empty_spec_suffix = suffix[:-1] + ":}"
                if template.endswith(empty_spec_suffix):
                    suffix = empty_spec_suffix
            else:
                suffix = Path(literal_tail).suffix
                if suffix:
                    suffix = suffix.replace("{", "{{").replace("}", "}}")
            if suffix:
                template = template.removesuffix(suffix)
            template += "_{index}.{ext}"
        path = Path(template.format(request_id=request_id, index=index, ext=ext))
    return path.expanduser()


def save_urls(urls: list[str], template: str, request_id: str) -> list[Path]:
    """Download each URL and save under the resolved template path. Returns saved paths.

    Multi-URL responses (a video + thumbnail from Luma, for example) need a
    per-output filename. If the template has no ``{index}`` placeholder and
    isn't a directory shorthand, we auto-insert ``_<i>`` before the suffix
    and switch the extension to whatever the URL actually points at — so a
    user who typed ``--download out.mp4`` doesn't silently get a thumbnail
    JPEG written into ``out.mp4`` because the model returned two URLs."""
    saved: list[Path] = []
    auto_index = len(urls) > 1 and "{index}" not in template
    for i, url in enumerate(urls):
        ext = _ext_from_url(url)
        dest = _resolve_template(template, request_id, i, ext, auto_index=auto_index)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = client.download_bytes(url)
        dest.write_bytes(data)
        saved.append(dest)
    return saved


def save_inline_blobs(blobs: list[tuple[str, bytes]], template: str, request_id: str) -> list[Path]:
    """Save ``(mime, bytes)`` pairs returned inline (e.g. Gemini's
    ``inlineData``) under the resolved template path. Same auto-indexing rule
    as ``save_urls``: if the template has no ``{index}`` placeholder and isn't
    a directory shorthand, multi-blob responses get ``_<i>`` inserted before
    the suffix so the first blob doesn't get silently overwritten."""
    saved: list[Path] = []
    auto_index = len(blobs) > 1 and "{index}" not in template
    for i, (mime, data) in enumerate(blobs):
        ext = _safe_ext(_EXT_FROM_MIME.get(mime) or (mimetypes.guess_extension(mime) or ".png").lstrip(".") or "png")
        dest = _resolve_template(template, request_id, i, ext, auto_index=auto_index)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        saved.append(dest)
    return saved


def save_binary_response(resp: httpx.Response, template: str, request_id: str) -> Path:
    """Save a single binary response body (some partners answer image/* inline instead of a URL)."""
    ext = _ext_from_response(resp)
    dest = _resolve_template(template, request_id, 0, ext)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return dest


def print_urls(urls: list[str], request_id: str | None = None) -> None:
    if not urls:
        rprint("[yellow]No image URLs found in response. Pass --json to inspect.[/yellow]")
        return
    if request_id:
        rprint(f"[bold green]Request:[/bold green] {request_id}")
    rprint("[bold green]Outputs:[/bold green]")
    for url in urls:
        rprint(f"  {url}")


def print_json(body: dict | list | str) -> None:
    if isinstance(body, str):
        print(body)
        return
    print(json.dumps(body, indent=2, default=str))


def print_saved(paths: list[Path]) -> None:
    if not paths:
        return
    rprint("[bold green]Saved:[/bold green]")
    for p in paths:
        rprint(f"  {p}")

    # Show inline previews for human users
    from comfy_cli.output.preview import preview

    for p in paths:
        preview(p)
