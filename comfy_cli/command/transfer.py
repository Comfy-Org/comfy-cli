"""``comfy upload`` / ``comfy download`` — move files between local disk and ComfyUI.

Upload sends local files to the server's input directory (both local and cloud).
Download fetches outputs from completed jobs to the local filesystem.

Pipe-friendly: ``comfy --json run --wait | comfy download`` reads the prompt_id
and output URLs from stdin, avoiding manual extraction.
"""

from __future__ import annotations

import http.client
import json
import mimetypes
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from comfy_cli.deployment_target import DeploymentContext

import typer

from comfy_cli import jobs_state
from comfy_cli.comfy_client import Client, Unauthenticated, extract_output_entries, extract_text_outputs
from comfy_cli.credentials import DataPlaneToken
from comfy_cli.host_port import report_usage_error, validate_host, validate_port
from comfy_cli.http import NoRedirectHandler, add_target_local_headers, build_http_only_opener, same_origin
from comfy_cli.http import target_auth_headers as _auth_headers
from comfy_cli.local_address import _LOOPBACK_SPELLINGS, _same_local_host, local_headers, parse_local_url_parts
from comfy_cli.output import get_renderer
from comfy_cli.output import rprint as pprint
from comfy_cli.target import Target, local_target, resolve_target


def _default_out_dir() -> str:
    """Return the governing project/1 root's ``outputs/`` dir, else the
    legacy ``default_project_dir`` config key's outputs dir, else ./outputs."""
    # project/1 convention first: downloads land in <root>/outputs by
    # contract (execute_download mkdirs the dest, so it need not exist yet).
    try:
        from comfy_cli.project import find_project

        p = find_project()
        if p is not None:
            return str(p.root / "outputs")
    except Exception:  # noqa: BLE001
        pass
    try:
        from comfy_cli.config_manager import ConfigManager
        from comfy_cli.constants import CONFIG_KEY_DEFAULT_PROJECT_DIR

        project = ConfigManager().get(CONFIG_KEY_DEFAULT_PROJECT_DIR)
        if project:
            from pathlib import Path

            d = Path(project) / "outputs"
            if d.is_dir():
                return str(d)
    except Exception:  # noqa: BLE001
        pass
    return "./outputs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Stripped on every download redirect so auth, and the cloud project it is
# scoped to, never cross origins.
_AUTH_HEADERS_TO_STRIP = frozenset({"authorization", "x-api-key", "x-comfy-api-key", "cookie", "x-comfy-project-id"})
_MAX_REDIRECTS = 5


class _DownloadRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects but strip auth headers — cloud's `/api/view` 302s to
    a signed GCS URL where the signature is the auth."""

    max_redirections = _MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        scheme = urllib.parse.urlsplit(newurl).scheme
        if scheme not in ("http", "https"):
            raise urllib.error.HTTPError(
                req.full_url, code, f"refusing redirect to non-HTTP scheme: {scheme}", headers, fp
            )
        for src in (new_req.headers, new_req.unredirected_hdrs):
            for key in list(src.keys()):
                if key.lower() in _AUTH_HEADERS_TO_STRIP:
                    del src[key]
        return new_req


def _with_local_headers(auth_hdrs: dict[str, str], target) -> dict[str, str]:
    """``auth_hdrs`` plus ``COMFY_LOCAL_HEADERS`` for a local target (the CLI's own names win)."""
    if getattr(target, "kind", None) != "local":
        return auth_hdrs
    from comfy_cli.local_address import local_headers_for, merge_local_headers

    if not local_headers_for(target.base_url):
        return auth_hdrs
    return merge_local_headers(auth_hdrs)


_TRANSFER_OPENER = build_http_only_opener(NoRedirectHandler("redirect refused (auth leak prevention)"))
_DOWNLOAD_OPENER = build_http_only_opener(_DownloadRedirectHandler())

# Per-output safety cap, shared by the HTTP download stream and local-output copies.
_MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB

# Per-socket-op (connect / each read) timeout for output downloads: a stalled
# transfer aborts instead of hanging forever, while a steadily-flowing body of
# any size is unaffected.
_DOWNLOAD_TIMEOUT_S = 30

# Same per-socket-op timeout for uploads. Now that ``--host``/``--port`` can
# aim the POST at an arbitrary address, a peer that completes the TCP handshake
# and then stalls would otherwise wedge the CLI forever (urllib defaults to
# ``socket._GLOBAL_DEFAULT_TIMEOUT``, i.e. no timeout) and hang any automation
# driving it. This bounds each socket operation, not the whole transfer, so a
# steadily-flowing multi-GB body is unaffected.
_UPLOAD_TIMEOUT_S = 30

# Stream/copy chunk size. 1 MiB keeps syscall volume low on multi-GB outputs
# while still bounding memory and letting the size cap trip promptly.
_DOWNLOAD_CHUNK = 1024 * 1024

# The process umask, captured once at import. os has no getter, so reading it
# means the classic set-and-restore dance; doing it here (single-threaded under
# the import lock) avoids a per-download window where the process umask is 0.
_UMASK = os.umask(0)
os.umask(_UMASK)


def _sanitize_multipart_filename(name: str) -> str:
    """Escape a filename for use in Content-Disposition per RFC 7578.

    Strips characters that break multipart framing (quotes, backslashes,
    carriage returns, newlines) to prevent header injection.
    """
    return re.sub(r'["\\\r\n]', "_", name)


def _assert_download_url(url: str) -> None:
    """Reject download URLs that aren't http(s) to prevent SSRF."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"refusing to download from non-HTTP URL: {url}")


def _declared_content_length(resp: Any) -> int | None:
    """Parse the response's Content-Length header; None when absent or invalid.

    A misconfigured proxy can fold duplicate headers into a single
    ``"123, 123"`` value; accept it only when every part agrees (so the
    verified length is unambiguous), otherwise treat the header as absent
    rather than letting ``int()`` raise and silently skip verification.
    """
    raw = resp.headers.get("Content-Length")
    if raw is None:
        return None
    parts = {p.strip() for p in str(raw).split(",")}
    if len(parts) != 1:
        return None
    try:
        value = int(parts.pop())
    except ValueError:
        return None
    return value if value >= 0 else None


def _open_part_file(dst: Path) -> tuple[Any, Path]:
    """Exclusively create a random ``<name>.<rand>.part`` sibling of ``dst``,
    returning it open for binary writing plus its path.

    mkstemp's O_EXCL + random name defeat a symlink planted in the out-dir
    (a plain ``open("wb")`` would follow it) and keep concurrent downloads
    off each other's temp files; its restrictive 0600 mode is widened to the
    process umask so the renamed result keeps ``open("wb")``-equivalent
    permissions. Returning an already-open file keeps the raw descriptor from
    ever crossing back to a caller, and any failure here closes the fd and
    removes the temp file so it can't leak a descriptor or orphan a ``.part``.
    """
    fd, name = tempfile.mkstemp(dir=str(dst.parent), prefix=dst.name + ".", suffix=".part")
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o666 & ~_UMASK)
        return os.fdopen(fd, "wb"), Path(name)
    except OSError:
        os.close(fd)
        Path(name).unlink(missing_ok=True)
        raise


def _copy_local_output_capped(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` via an exclusive sibling temp file.

    The caller's pre-copy ``stat()`` cap check can be defeated by a source
    that grows mid-copy or a pseudo-file that under-reports ``st_size`` —
    enforce ``_MAX_DOWNLOAD_BYTES`` on the bytes actually read, and rename
    into place so ``dst`` never holds a partial copy.
    """
    part_file, part_path = _open_part_file(dst)
    try:
        total = 0
        # part_file is entered first so that if open(src) raises (a source
        # unlinked between the caller's stat() and here), its already-entered
        # context still closes the temp fd — the descriptor never leaks.
        with part_file as df, open(src, "rb") as sf:
            while True:
                chunk = sf.read(_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"local output exceeds {_MAX_DOWNLOAD_BYTES} byte safety limit")
                df.write(chunk)
        part_path.replace(dst)
        part_path = None
    finally:
        if part_path is not None:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass


def _local_source_path(url: str) -> Path | None:
    """Return the on-disk source for a LOCAL output reference, else ``None``.

    A ``comfy run --where local`` job emits bare absolute output paths (see
    ``run.execution.format_image_path``) rather than ``/view`` URLs, so
    ``download`` must copy the file off disk instead of fetching it over HTTP.
    Only a bare absolute filesystem path or a ``file://`` URL with no remote
    host counts as local; anything carrying a network scheme
    (``http``/``https``/``ftp``/…) returns ``None`` so the SSRF guard
    (``_assert_download_url``) still governs it — this branch is purely
    additive and never weakens that guard for real URLs.
    """
    # UNC / network paths (\\host\share, //host/share) are "absolute" on
    # Windows but resolve over SMB — treat them as remote so is_file() can't be
    # coaxed into an outbound NTLM-leaking connection. Reject up front for both
    # the bare-path and file:// forms.
    if url.startswith(("//", "\\\\")):
        return None
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "file":
        # file://host/path with a real host is NOT a local file — leave it to
        # the SSRF guard rather than reading an attacker-chosen path. Use
        # `hostname` (not `netloc`) so the port/IPv6 brackets in
        # `file://localhost:8080/…` or `file://[::1]/…` don't defeat the check.
        host = (parsed.hostname or "").lower()
        if host and host not in ("localhost", "127.0.0.1", "::1"):
            return None
        source = Path(urllib.request.url2pathname(parsed.path))
        # url2pathname can still yield a UNC path on Windows (\\host\share);
        # reject those too.
        if str(source).startswith(("//", "\\\\")):
            return None
        return source
    # A bare absolute filesystem path (POSIX `/…`, Windows `C:\…`). Network
    # URLs are never absolute paths, so they fall through to the SSRF guard.
    if Path(url).is_absolute():
        return Path(url)
    return None


def _sanitize_item_name(item: str) -> str:
    """A filesystem-safe token for an item key used in download filenames."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", item) or "item"


_MAX_EXT_LEN = 20  # generous — real extensions are short; caps an untrusted suffix


def _sanitize_ext(ext: str) -> str:
    """A filesystem/terminal-safe download extension.

    The extension can be derived from an untrusted ``?filename=`` query param
    (a compromised/malicious server), so ``Path(remote_name).suffix`` can carry
    control/ANSI bytes — e.g. ``out.png\\x1b[31mHACK`` yields ``.png\\x1b[31mHACK``
    — which would otherwise land in the on-disk name and inject into the
    terminal when the path is echoed in human mode. Whitelist to a known-safe
    extension charset, dropping everything else, and cap the length so a
    ``?filename=out.<thousands of safe chars>`` suffix can't push ``local_name``
    past NAME_MAX and raise ``OSError(ENAMETOOLONG)`` outside the NDJSON error
    contract. Directory traversal is already impossible because ``Path(...).suffix``
    drops path components before we get here.

    A suffix that survives to only dots/dashes/underscores (e.g. ``.💥``,
    ``.日本語``, ``.<ESC>``) carries no real extension — return ``""`` so the
    caller's ``or ".png"`` fallback applies instead of writing a name with a
    bare trailing dot (``<id>_000.``), which is invalid/silently normalized on
    Windows and desyncs the reported path from the on-disk name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "", ext)[:_MAX_EXT_LEN]
    if not any(c.isalnum() for c in cleaned):
        return ""
    return cleaned


def _collision_safe_path(path: Path) -> Path:
    """Never overwrite an existing download: ``name.ext`` → ``name.1.ext``,
    ``name.2.ext``, … (deterministic, first free slot).

    A retry fan-out reusing the same item ids re-downloads into the same
    out-dir, and the per-job counters restart at 000 — without this, attempt
    2 silently clobbers attempt 1. Symlinks (including dangling ones) count
    as taken so the suffix walk can never be steered into writing through
    one.
    """
    if not path.exists() and not path.is_symlink():
        return path
    n = 1
    while True:
        candidate = path.with_name(f"{path.stem}.{n}{path.suffix}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        n += 1


def _annotate_output_urls(output_urls: list[str], state) -> list[tuple[str | None, str | None]]:
    """Per output URL: ``(node_id, item)`` provenance, ``None`` when unknown.

    Joins URLs back to the state file's final history ``record`` on the
    (filename, subfolder, type) query-param triple — the same triple
    ``Client.view_url`` encodes — so matching survives base_url drift between
    submit and download. ``node_id -> item`` comes from the compose
    ``item_map`` (a node belongs to an item when it appears in the item's
    ``nodes`` list or is its ``save_node``). Without a record everything is
    ``(None, None)`` and the caller falls back to legacy naming.
    """
    if state is None or not isinstance(state.record, dict):
        return [(None, None)] * len(output_urls)

    key_to_node: dict[tuple[str, str, str], str] = {}
    for entry in extract_output_entries(state.record):
        key_to_node.setdefault((entry["filename"], entry["subfolder"], entry["type"]), entry["node_id"])

    node_to_item: dict[str, str] = {}
    for item, entry in (state.item_map or {}).items():
        if not isinstance(entry, dict):
            continue
        members = list(entry.get("nodes") or [])
        if entry.get("save_node") is not None:
            members.append(entry["save_node"])
        for node_id in members:
            node_to_item[str(node_id)] = str(item)

    annotations: list[tuple[str | None, str | None]] = []
    for url in output_urls:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        key = (
            qs.get("filename", [""])[0],
            qs.get("subfolder", [""])[0],
            qs.get("type", ["output"])[0],
        )
        node_id = key_to_node.get(key)
        item = node_to_item.get(node_id) if node_id is not None else None
        annotations.append((node_id, item))
    return annotations


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


def _upload_file(path: Path, target: Any, *, overwrite: bool) -> dict:
    """POST one local file to ``target``'s ``/upload/image`` endpoint.

    This is the ONLY ingestion path the CLI uses — files always travel over
    the server's HTTP API, never by writing into a ComfyUI install's folders.
    Returns the server's parsed JSON response (``name``/``subfolder``/``type``).
    Raises ``urllib.error.HTTPError`` on a non-2xx response; callers own the
    envelope/error rendering.
    """
    filename = path.name
    file_data = path.read_bytes()
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    # Build multipart/form-data body
    boundary = uuid.uuid4().hex
    body = b""
    # -- overwrite field
    body += f"--{boundary}\r\n".encode()
    body += b'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
    body += (b"true" if overwrite else b"false") + b"\r\n"
    # -- file field
    body += f"--{boundary}\r\n".encode()
    safe_filename = _sanitize_multipart_filename(filename)
    body += f'Content-Disposition: form-data; name="image"; filename="{safe_filename}"\r\n'.encode()
    body += f"Content-Type: {content_type}\r\n\r\n".encode()
    body += file_data
    body += b"\r\n"
    body += f"--{boundary}--\r\n".encode()

    url = target.url("upload/image")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    for hdr, val in _auth_headers(target).items():
        req.add_header(hdr, val)
    add_target_local_headers(req, target)

    with _TRANSFER_OPENER.open(req, timeout=_UPLOAD_TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def upload_deployment_input(path: Path, context: DeploymentContext, *, command: str) -> dict[str, Any]:
    """Resolve an explicitly requested input by hash on the validated deployment host."""
    from comfy_cli import where
    from comfy_cli.command.deploy_types import server_shape_error
    from comfy_cli.deploy_api_errors import DeployAPIError
    from comfy_cli.deploy_assets import AssetResolveRequest, DeployAssetClient

    client = DeployAssetClient(context.endpoint_origin, context.token)
    try:
        resolved = client.resolve_asset(AssetResolveRequest(path, path.name))
        asset_id = resolved.asset.get("id")
        if not isinstance(asset_id, str) or not asset_id:
            raise server_shape_error("the deployment returned an asset without an id")
    except DeployAPIError as exc:
        where.emit_deployment_preflight_error(
            get_renderer(), exc, decision=context.decision, command=command, catalog_result=context.catalog
        )
        raise typer.Exit(code=1) from exc
    return {
        "name": resolved.asset.get("file_path") or path.name,
        "asset_id": asset_id,
        "uploaded": bool(resolved.uploaded),
    }


def execute_upload(
    files: list[str],
    *,
    where: str | None = None,
    overwrite: bool = False,
    host: str | None = None,
    port: int | None = None,
    deployment: DeploymentContext | None = None,
) -> list[str]:
    """Upload one or more local files to the ComfyUI server's input directory.

    ``host``/``port`` route a **local** upload at a specific ComfyUI (the
    ``comfy upload --host/--port`` flags); they are ignored for a cloud target,
    whose address comes from the signed-in account. ``resolve_target`` applies
    the usual local precedence: explicit value > ``COMFY_LOCAL_URL`` >
    ``127.0.0.1:8188``.

    Returns the list of server-side filenames (the ``name`` field from each
    upload response).
    """
    renderer = get_renderer()
    # Defence in depth. ``cmdline.upload`` validates the flags, but this
    # function is also called directly (comfy-mcp's ``_with_target`` is the
    # motivating consumer) and ``resolve_target`` drops the host verbatim into
    # ``http://{host}:{port}`` with no checks of its own. Validating here makes
    # the no-URL-injection guarantee a property of ``execute_upload`` rather
    # than of whoever happens to call it.
    # ``report_usage_error`` gives JSON/NDJSON consumers a terminating envelope
    # for that rejection instead of an empty stdout; the exception still
    # escapes, so click's exit-2 usage contract is unchanged. (``cmdline.upload``
    # wraps its own copy of this guard the same way — the renderer's
    # emit-once guard means the pair can never write two envelopes.)
    with report_usage_error(renderer):
        if host is not None:
            host = validate_host(host)
        if port is not None and not (1 <= port <= 65535):
            raise typer.BadParameter(f"invalid port: {port} is out of range (1-65535)")
    target = None if deployment else resolve_target(where=where, host=host, port=port)
    renderer.where = target.kind if target else None

    uploads: list[dict[str, Any]] = []
    cloud_names: list[str] = []

    for filepath in files:
        path = Path(filepath)
        if not path.is_file():
            renderer.error(
                code="upload_failed",
                message=f"File not found: {filepath}",
                hint="check the file path and try again",
                details={"filename": filepath},
            )
            raise typer.Exit(code=1)

        filename = path.name
        file_size = path.stat().st_size
        max_upload = 2 * 1024 * 1024 * 1024  # 2 GB safety cap
        if file_size > max_upload:
            renderer.error(
                code="upload_failed",
                message=f"File too large: {file_size} bytes (limit {max_upload})",
                hint="compress or resize the file before uploading",
                details={"filename": filepath, "size": file_size, "limit": max_upload},
            )
            raise typer.Exit(code=1)
        try:
            if deployment:
                result = upload_deployment_input(path, deployment, command="upload")
            else:
                result = _upload_file(path, target, overwrite=overwrite)
        except urllib.error.HTTPError as e:
            status = e.code
            renderer.error(
                code="upload_failed",
                message=f"Failed to upload {filename}: HTTP {status}",
                hint="check the file exists and the server is reachable",
                details={"status": status, "filename": filename},
            )
            raise typer.Exit(code=1)
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
            UnicodeError,
        ) as e:
            # A connection- or transfer-level failure — not HTTPError. A
            # refused/DNS/timeout/TLS failure at connect raises URLError; a read
            # timeout raises a bare TimeoutError; a reset raises ConnectionError;
            # a truncated (e.g. chunked) response body raises
            # http.client.IncompleteRead (an HTTPException). A non-ASCII host
            # reaches http.client's ``host.encode("idna")`` fallback, which
            # raises UnicodeError (a ValueError, so none of the above catch it)
            # on a pathological label. Surface each as a structured envelope
            # instead of an unhandled traceback that breaks machine/NDJSON
            # consumers.
            reason = getattr(e, "reason", None) or e
            renderer.error(
                code="upload_failed",
                message=f"Failed to upload {filename}: {reason}",
                hint="check that the server is reachable",
                details={"filename": filename, "reason": str(reason)},
            )
            raise typer.Exit(code=1)

        cloud_name = result.get("name", filename)
        subfolder = result.get("subfolder", "")
        file_type = result.get("type", "input")

        cloud_names.append(cloud_name)
        uploads.append(
            {
                "local_path": str(path.resolve()),
                "cloud_name": cloud_name,
                **({"asset_id": result["asset_id"], "uploaded": result["uploaded"]} if deployment else {}),
                "subfolder": subfolder,
                "type": file_type,
            }
        )
        # Human progress line is pretty-mode-only: machine consumers read the
        # envelope, and stdout must stay pure JSON for `| jq` pipelines.
        if renderer.is_pretty():
            pprint(f"✓ uploaded {filename} → {cloud_name} ({file_type})")

    payload = {"uploads": uploads}
    if deployment:
        from comfy_cli.where import attach_deployment_target_fields

        attach_deployment_target_fields(payload, decision=deployment.decision, catalog_result=deployment.catalog)
    renderer.emit(payload, command="upload")
    return cloud_names


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def _copy_local_one(url: str, idx: int, local_source: Path, local_path: Path, renderer) -> None:
    """Copy a LOCAL run's on-disk output into ``local_path`` (no HTTP fetch).

    Extracted verbatim from ``execute_download``'s per-URL loop: the
    ``local_source is not None`` branch. Every guard, envelope, and exit is
    byte-identical to the inline version.
    """
    # On-disk output (local run): copy it in. No HTTP fetch, so the
    # SSRF guard doesn't apply — a bare path/file:// URL has no host to
    # forge a request to. `copyfile` follows a symlinked SOURCE but
    # writes a plain file at `local_path` (the dest-symlink guard above
    # already refused a symlinked destination).
    if not local_source.is_file():
        renderer.error(
            code="download_failed",
            message=f"Local output not found on disk: {local_source}",
            hint="ensure the job completed and its output files still exist",
            details={"url": url, "path": str(local_source), "index": idx},
        )
        raise typer.Exit(code=1)
    # Mirror the HTTP branch's safety cap so a pathological source
    # (e.g. an unbounded pseudo-file that still reports as regular) can't
    # exhaust the disk. stat() follows the symlinked source, matching
    # what copyfile actually reads.
    try:
        source_size = local_source.stat().st_size
    except OSError as e:
        renderer.error(
            code="download_failed",
            message=f"Failed to stat local output {idx}: {e}",
            hint="ensure the output file is readable",
            details={"url": url, "path": str(local_source), "index": idx},
        )
        raise typer.Exit(code=1)
    if source_size > _MAX_DOWNLOAD_BYTES:
        renderer.error(
            code="download_failed",
            message=f"Local output {idx} exceeds {_MAX_DOWNLOAD_BYTES} byte safety limit",
            hint="the source file is too large to copy",
            details={"url": url, "path": str(local_source), "size": source_size, "index": idx},
        )
        raise typer.Exit(code=1)
    # Wrap the copy like the HTTP branch's failure handling: an OSError
    # (permission denied, full/read-only dest) or the mid-copy size cap
    # must surface as a structured envelope, not an unhandled traceback
    # that breaks machine-mode/NDJSON consumers.
    try:
        _copy_local_output_capped(local_source, local_path)
    except (OSError, ValueError) as e:
        renderer.error(
            code="download_failed",
            message=f"Failed to copy local output {idx}: {e}",
            hint="check filesystem permissions and free space in the out-dir",
            details={"url": url, "path": str(local_source), "index": idx},
        )
        raise typer.Exit(code=1)


def _stream_http_one(
    url: str,
    idx: int,
    local_path: Path,
    auth_hdrs: dict[str, str],
    renderer,
    *,
    opener: urllib.request.OpenerDirector | None = None,
) -> None:
    """Stream one HTTP(S) output into ``local_path`` via a verified part-file.

    Extracted verbatim from ``execute_download``'s per-URL loop: the
    ``else`` (non-local) branch. The SSRF assert precedes the ``Request``
    build, and the four cap/truncation checks keep their original order and
    the part-file ``finally`` cleanup its original semantics.
    """
    try:
        _assert_download_url(url)
    except ValueError as e:
        renderer.error(
            code="download_failed",
            message=str(e),
            hint="output URLs should be http or https",
            details={"url": url, "index": idx},
        )
        raise typer.Exit(code=1)

    req = urllib.request.Request(url)
    for hdr, val in auth_hdrs.items():
        # Unredirected, so a redirect never carries a header that
        # _DownloadRedirectHandler's fixed strip list does not name (the
        # user's COMFY_LOCAL_HEADERS); the listed auth names it strips anyway.
        req.add_unredirected_header(hdr.capitalize(), val)

    # Stream into an exclusively-created temp file and rename it into
    # place only once the body is complete and verified, so
    # `local_path` never holds a partial file no matter how the
    # transfer dies.
    part_path: Path | None = None
    try:
        selected_opener = _DOWNLOAD_OPENER if opener is None else opener
        with selected_opener.open(req, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
            expected = _declared_content_length(resp)
            if expected is not None and expected > _MAX_DOWNLOAD_BYTES:
                renderer.error(
                    code="download_failed",
                    message=f"Output {idx} declares {expected} bytes, over the {_MAX_DOWNLOAD_BYTES} byte safety limit",
                    hint="the output is too large to download",
                    details={"url": url, "index": idx, "declared_bytes": expected},
                )
                raise typer.Exit(code=1)
            part_file, part_path = _open_part_file(local_path)
            total = 0
            with part_file as fp:
                while True:
                    chunk = resp.read(_DOWNLOAD_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    if expected is not None and total > expected:
                        # http.client clips plain Content-Length bodies,
                        # but ignores Content-Length when the response
                        # is chunked — that pairing could stream far
                        # past the declared size before the post-loop
                        # check fires.
                        renderer.error(
                            code="download_failed",
                            message=(
                                f"Download of output {idx} exceeds its declared Content-Length of {expected} bytes"
                            ),
                            hint="the server sent more data than it declared",
                            details={
                                "url": url,
                                "index": idx,
                                "declared_bytes": expected,
                                "received_bytes": total,
                            },
                        )
                        raise typer.Exit(code=1)
                    if total > _MAX_DOWNLOAD_BYTES:
                        renderer.error(
                            code="download_failed",
                            message=f"Download of output {idx} exceeds {_MAX_DOWNLOAD_BYTES} byte safety limit",
                            hint="the output is too large to download",
                            details={"url": url, "index": idx, "received_bytes": total},
                        )
                        raise typer.Exit(code=1)
                    fp.write(chunk)
        # http.client returns EOF instead of raising IncompleteRead when
        # a Content-Length body is cut short and read in chunks, so a
        # dropped connection otherwise looks like a completed download —
        # verify the byte count explicitly.
        if expected is not None and total != expected:
            renderer.error(
                code="download_failed",
                message=f"Download of output {idx} truncated: received {total} of {expected} bytes",
                hint="the connection dropped mid-transfer; retry the download",
                details={"url": url, "index": idx, "declared_bytes": expected, "received_bytes": total},
            )
            raise typer.Exit(code=1)
        part_path.replace(local_path)
        part_path = None
    except urllib.error.HTTPError as e:
        renderer.error(
            code="download_failed",
            message=f"Failed to download output {idx}: HTTP {e.code}",
            hint="check that the job completed successfully and the server is reachable",
            details={"status": e.code, "url": url, "index": idx},
        )
        raise typer.Exit(code=1)
    except (OSError, http.client.HTTPException) as e:
        # Everything that isn't an HTTP status lands here: URLError
        # (refused/DNS/TLS — a subclass of OSError), a socket timeout
        # or reset mid-read, filesystem errors from the temp-file
        # create/write/rename, and a truncated *chunked* body — which
        # raises http.client.IncompleteRead (an HTTPException, not an
        # OSError) rather than the silent EOF a Content-Length body
        # gives. Emit the envelope instead of a traceback so
        # machine-mode consumers keep their contract.
        reason = getattr(e, "reason", None) or e
        # A bare TimeoutError()/IncompleteRead can stringify to "",
        # which would emit a reason-less envelope — fall back to the
        # exception's type name so the cause is always diagnosable.
        reason_text = str(reason) or type(e).__name__
        renderer.error(
            code="download_failed",
            message=f"Failed to download output {idx}: {reason_text}",
            hint="check that the server is reachable and the out-dir is writable",
            details={"url": url, "index": idx, "reason": reason_text},
        )
        raise typer.Exit(code=1)
    finally:
        # Cleared after the success rename; on every failure path this
        # removes the partial download.
        if part_path is not None:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass


def _download_one_url(
    url: str,
    idx: int,
    *,
    dest: Path,
    annotations: list[tuple[str | None, str | None]],
    item_counters: dict[str, int],
    short_id: str,
    is_local_job: bool,
    auth_hdrs: dict[str, str],
    renderer,
) -> dict[str, Any]:
    """Fetch or copy one output URL and return its saved-file entry dict.

    Extracted verbatim from ``execute_download``'s per-URL loop body: derive
    the item-aware name, refuse a symlinked destination, dispatch to the local
    copy or HTTP stream branch, then build the entry. ``item_counters`` is
    mutated in place across calls exactly as the inline loop did.
    """
    # A LOCAL run emits a bare on-disk path / file:// URL for an output
    # that already exists — copy it instead of HTTP-fetching it.
    local_source = _local_source_path(url) if is_local_job else None
    # Derive the extension from the source. A bare path has no
    # `?filename=` query param, so read the real suffix off the on-disk
    # file rather than mislabeling everything `.png`; real URLs carry the
    # name in the query param.
    if local_source is not None:
        ext = _sanitize_ext(local_source.suffix) or ".png"
    else:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        remote_name = qs.get("filename", ["output.png"])[0]
        ext = _sanitize_ext(Path(remote_name).suffix) or ".png"
    node_id, item = annotations[idx]
    if item is not None:
        safe_item = _sanitize_item_name(item)
        n = item_counters.get(safe_item, 0)
        item_counters[safe_item] = n + 1
        local_name = f"{safe_item}_{n:03d}{ext}"
    else:
        local_name = f"{short_id}_{idx:03d}{ext}"
    # Suffix deterministically instead of overwriting a prior attempt.
    local_path = _collision_safe_path(dest / local_name)

    # Refuse to overwrite symlinks (could be pointed at arbitrary files).
    if local_path.is_symlink():
        renderer.error(
            code="download_failed",
            message=f"Refusing to write to symlink: {local_path}",
            hint="remove the symlink and retry",
            details={"path": str(local_path), "index": idx},
        )
        raise typer.Exit(code=1)

    if local_source is not None:
        _copy_local_one(url, idx, local_source, local_path, renderer)
    else:
        _stream_http_one(url, idx, local_path, auth_hdrs, renderer)

    file_size = local_path.stat().st_size
    entry: dict[str, Any] = {
        "url": url,
        "path": str(local_path.resolve()),
        "size": file_size,
    }
    # Optional provenance keys — present only when known (no nulls).
    if node_id is not None:
        entry["node_id"] = node_id
    if item is not None:
        entry["item"] = item
    return entry


_FAILED_STATUSES = frozenset({"error", "failed", "cancelled", "canceled", "interrupted"})


def _job_outcome(state: Any, record: Any) -> str | None:
    """``"completed"``, ``"failed"``, or ``None`` when not known to have ended.

    The fetched history record wins over the local state file, which can be
    stale. Reads both status shapes the codebase sees (``status`` or
    ``execution_status``; a dict with ``status_str``/``completed`` or a plain
    string), as ``comfy_client._looks_done`` does.
    """
    if isinstance(record, dict):
        status = record.get("status") or record.get("execution_status")
        if isinstance(status, dict):
            status_str = str(status.get("status_str") or "").lower()
            if status_str in _FAILED_STATUSES:
                return "failed"
            if status_str == "success" or status.get("completed") is True:
                return "completed"
        elif isinstance(status, str):
            lowered = status.lower()
            if lowered in _FAILED_STATUSES:
                return "failed"
            if lowered in {"success", "completed"}:
                return "completed"
    local = getattr(state, "status", None)
    if local == "completed":
        return "completed"
    if local in _FAILED_STATUSES:
        return "failed"
    return None


def _recorded_local_target(state: jobs_state.JobState) -> Target | None:
    """Resolve a recorded local job address, with a fallback only for legacy records.

    Newer records carry the actual scheme and proxy prefix as well as host
    and port. Validate the complete address against those separate fields
    rather than reconstructing it using today's proxy configuration.
    """
    if state.where != "local":
        return None
    try:
        if not isinstance(state.host, str) or type(state.port) is not int:
            raise ValueError("missing or invalid saved host/port")
        host = validate_host(state.host).strip("[]")
        port = validate_port(state.port)
        if state.base_url is None:
            return local_target(host, port)
        if not isinstance(state.base_url, str) or not state.base_url.startswith(("http://", "https://")):
            raise ValueError("invalid saved base URL")
        if "?" in state.base_url or "#" in state.base_url:
            raise ValueError("invalid saved base URL")
        scheme, saved_host, saved_port, prefix = parse_local_url_parts(state.base_url)
        validate_host(saved_host)
        if saved_host.lower() != host.lower() or saved_port != port:
            raise ValueError("saved base URL does not match host/port")
        url_host = f"[{host}]" if ":" in host else host
        return replace(
            local_target(host, port),
            base_url=f"{scheme}://{url_host}:{port}{prefix}",
        )
    except (ValueError, typer.BadParameter):
        if state.base_url is not None:
            raise ValueError("invalid recorded job address") from None
        # Old records may have no address, or a malformed host/port pair.
        # Preserve the configured-target behavior for those records.
        return None


def _same_configured_local_endpoint(recorded: Target, configured: Target) -> bool:
    """Compare logical local endpoints without widening proxy credential scope."""
    try:
        r_scheme, r_host, r_port, r_prefix = parse_local_url_parts(recorded.base_url)
        c_scheme, c_host, c_port, c_prefix = parse_local_url_parts(configured.base_url)
    except ValueError:
        return False
    if r_port is None or (r_scheme, r_port, r_prefix) != (c_scheme, c_port, c_prefix):
        return False
    # Use local_address's explicitly supported loopback spellings only;
    # wildcard bind addresses and arbitrary DNS resolution are not authority
    # equivalence for a proxy credential. The caller will use the configured
    # URL, even when this comparison accepts a different loopback spelling.
    r_host, c_host = r_host.lower(), c_host.lower()
    return r_host == c_host or (
        r_host in _LOOPBACK_SPELLINGS and c_host in _LOOPBACK_SPELLINGS and _same_local_host(r_host, c_host)
    )


def execute_download(
    prompt_id: str | None = None,
    *,
    out_dir: str | None = None,
    where: str | None = None,
    url_only: bool = False,
) -> list[str]:
    """Download all outputs from a completed job to a local directory.

    Supports piped input: ``comfy --json run --wait | comfy download``.
    Returns the list of saved file paths.
    """
    renderer = get_renderer()
    piped_urls: list[str] = []

    # -- Try reading from stdin if prompt_id wasn't given explicitly ----------
    # `comfy --json run --wait | comfy download` is the documented pipe
    # pattern, so this must survive whatever the upstream wrote: an error
    # envelope (`"data": null`), a non-envelope JSON value, or non-JSON
    # garbage — never a traceback.
    if prompt_id is None and not sys.stdin.isatty():
        try:
            envelope = json.load(sys.stdin)
        except (json.JSONDecodeError, ValueError):
            envelope = {}
        if not isinstance(envelope, dict):
            envelope = {}
        data = envelope.get("data")
        if not isinstance(data, dict):
            data = {}
        if envelope.get("ok") is False:
            # Upstream command failed — surface its error (and prompt_id when
            # it carried one, e.g. a --wait poll failure on a still-running
            # job) so the caller can recover instead of guessing.
            upstream_error = envelope.get("error") if isinstance(envelope.get("error"), dict) else None
            upstream_details = (upstream_error or {}).get("details")
            if not isinstance(upstream_details, dict):
                upstream_details = {}
            upstream_prompt_id = data.get("prompt_id") or upstream_details.get("prompt_id")
            details: dict[str, Any] = {"upstream_command": envelope.get("command")}
            if upstream_error is not None:
                details["upstream_error"] = upstream_error
            if upstream_prompt_id:
                details["prompt_id"] = upstream_prompt_id
            renderer.error(
                code="download_no_prompt",
                message="Piped envelope reports a failed upstream command (ok=false) — nothing to download",
                hint=(
                    f"the upstream job may still exist; check `comfy jobs status {upstream_prompt_id}` "
                    f"and retry `comfy download {upstream_prompt_id}`"
                    if upstream_prompt_id
                    else "fix the upstream failure (see details.upstream_error), then re-run the pipe"
                ),
                details=details,
            )
            raise typer.Exit(code=1)
        prompt_id = data.get("prompt_id")
        piped_urls = data.get("outputs") or []

    if not prompt_id:
        renderer.error(
            code="download_no_prompt",
            message="No prompt_id provided",
            hint=("pass a prompt_id argument, or pipe the output of 'comfy --json run --wait' into this command"),
        )
        raise typer.Exit(code=1)

    target = resolve_target(where=where)
    # The sign-in token expires fifteen minutes after it was minted, so a
    # download of many outputs re-reads it before each one rather than sending
    # the token the first file started with. Decided right after resolving, so
    # the stored sign-in it is compared with is the one just read. An observer:
    # a failed refresh must not clear the shared session.
    sign_in = (
        DataPlaneToken.for_target_token(target.auth_token, base_url=target.base_url, allow_clear=False)
        if target.is_cloud and target.auth_token
        else None
    )
    # Stamp the routed target for direct callers (comfy-mcp); `cmdline.download`
    # already stamped its own before calling us, which is what gives the
    # stdin-parsing errors above a non-null `where` on the CLI path.
    renderer.where = target.kind

    # -- Resolve output URLs --------------------------------------------------
    # The state file is read regardless of the URL source: its `record` +
    # `item_map` (when present) drive item-aware file naming below.
    state = jobs_state.read(prompt_id)
    output_urls: list[str] = []
    record = None

    if piped_urls:
        output_urls = list(piped_urls)
    else:
        # Try the on-disk state file first
        if state is not None and state.outputs:
            output_urls = list(state.outputs)
        else:
            # Fall back to querying the API. Download is an observer command —
            # often running in concurrent retry loops — so it must never clear
            # the shared OAuth session on a fatal refresh error.
            recorded_target = None
            if not target.is_cloud and state is not None and state.prompt_id == prompt_id:
                try:
                    recorded_target = _recorded_local_target(state)
                except ValueError as exc:
                    renderer.error(
                        code="download_failed",
                        message="The recorded job address is invalid",
                        hint="check the saved job record and restore its original ComfyUI address",
                        details={"prompt_id": prompt_id, "stage": "history"},
                    )
                    raise typer.Exit(code=1) from exc
                if recorded_target is not None:
                    # A local proxy credential belongs to the configured
                    # server, not a different address from a saved job.
                    if local_headers():
                        if not _same_configured_local_endpoint(recorded_target, target):
                            renderer.error(
                                code="download_failed",
                                message="The recorded job address differs from the configured local ComfyUI address",
                                hint="configure the recorded ComfyUI address and its matching headers, then retry",
                                details={"prompt_id": prompt_id, "stage": "history"},
                            )
                            raise typer.Exit(code=1)
                        # Keep the explicitly configured authority for both
                        # history and downloads. A logically equivalent local
                        # spelling must not redirect the proxy credential to
                        # the address read from the saved job record.
                    else:
                        target = recorded_target
            try:
                client = Client(target, clear_session_on_auth_failure=False)
                record = client.get_history(prompt_id)
                if record is not None:
                    output_urls = client.extract_output_urls(record)
                else:
                    renderer.error(
                        code="download_job_not_found",
                        message=f"Job {prompt_id} not found in state files or API",
                        hint="check the prompt_id and ensure the job has completed",
                        details={"prompt_id": prompt_id},
                    )
                    raise typer.Exit(code=1)
            except Unauthenticated as exc:
                renderer.error(
                    code="download_job_not_found",
                    message=f"Job {prompt_id} not found in local state files and cloud auth is missing",
                    hint="run 'comfy cloud login' or check the prompt_id",
                    details={"prompt_id": prompt_id},
                )
                raise typer.Exit(code=1) from exc
            except (OSError, http.client.HTTPException) as exc:
                if recorded_target is None:
                    raise
                renderer.error(
                    code="download_failed",
                    message="Could not read job history from the recorded local ComfyUI server",
                    hint="restore that server's connection and retry the download",
                    details={"prompt_id": prompt_id, "stage": "history"},
                )
                raise typer.Exit(code=1) from exc

    if not output_urls:
        # A job that has ENDED with nothing to fetch is not "not ready yet".
        # Telling the caller to wait sends an agent into re-runs of a job that
        # will never produce a file, and it reads the silence as an outage: the
        # cloud agent told a user an audio service was down when its runs had
        # completed with no new outputs. Same code, so callers matching on it
        # keep working; the message, hint and details say which case this is.
        outcome = _job_outcome(state, record)
        text_nodes = extract_text_outputs(record) if isinstance(record, dict) else {}
        if outcome == "completed" and text_nodes:
            message = f"Job {prompt_id} completed with text output only — there are no files to download"
            hint = f"read the text with `comfy jobs status {prompt_id}`"
        elif outcome == "completed":
            message = f"Job {prompt_id} completed but produced no output files"
            hint = (
                "waiting will not produce files. Check that the workflow has a save/preview node and look for an "
                f"execution error with `comfy jobs status {prompt_id}`. If both are fine, nothing new ran because "
                "the graph matched an earlier run; change an input or the seed to force a fresh run"
            )
        elif outcome == "failed":
            message = f"Job {prompt_id} ended without completing, so it has no outputs"
            hint = f"see why with `comfy jobs status {prompt_id}`, fix the cause, then run it again"
        else:
            message = f"Job {prompt_id} has no outputs yet"
            hint = "wait for the job to complete before downloading"
        error_details: dict[str, Any] = {"prompt_id": prompt_id}
        if outcome is not None:
            error_details["job_status"] = outcome
        renderer.error(code="download_no_outputs", message=message, hint=hint, details=error_details)
        raise typer.Exit(code=1)

    # -- URL-only mode: emit URLs without downloading --------------------------
    if url_only:
        renderer.emit(
            {
                "prompt_id": prompt_id,
                "urls": output_urls,
                # Cloud /api/view answers 401 without the caller's credential,
                # so a downstream tool handed these URLs cannot open them.
                "urls_need_credential": bool(target.is_cloud),
            },
            command="download",
        )
        return output_urls

    # -- Download each URL ----------------------------------------------------
    dest = Path(out_dir or _default_out_dir())
    dest.mkdir(parents=True, exist_ok=True)

    auth_hdrs = _with_local_headers(_auth_headers(target), target)
    saved_files: list[dict[str, Any]] = []
    saved_paths: list[str] = []
    short_id = prompt_id[:8]

    # Provenance per URL (node id + compose foreach item) from the state
    # file's record/item_map. Item-mapped outputs are named `<item>_<nnn>`
    # with a PER-ITEM counter; everything else keeps `<prompt8>_<idx>`.
    annotations = _annotate_output_urls(output_urls, state)
    item_counters: dict[str, int] = {}

    # Copy-from-disk is only valid for an actual LOCAL job. `output_urls` can
    # arrive from untrusted metadata (a piped stdin envelope's `data.outputs`,
    # or a cloud/remote API `record`), so a bare path / file:// URL there must
    # NOT bypass the SSRF guard — gate the local branch on the job's own
    # `where == "local"` marker from the state file, never on URL shape alone.
    is_local_job = state is not None and getattr(state, "where", None) == "local"

    for idx, url in enumerate(output_urls):
        if idx and sign_in is not None:
            auth_hdrs = _with_local_headers(_auth_headers(replace(target, auth_token=sign_in.current())), target)
        entry = _download_one_url(
            url,
            idx,
            dest=dest,
            annotations=annotations,
            item_counters=item_counters,
            short_id=short_id,
            is_local_job=is_local_job,
            auth_hdrs=auth_hdrs if same_origin(url, target.base_url) else {},
            renderer=renderer,
        )
        saved_files.append(entry)
        saved_paths.append(entry["path"])

    # Human progress line + inline previews are pretty-mode-only: machine
    # consumers read the envelope, and `comfy --json download | jq` requires
    # stdout to carry nothing but JSON (envelope as the last line).
    if renderer.is_pretty():
        pprint(f"✓ downloaded {len(saved_files)} file(s) to {dest}")

        from comfy_cli.output.preview import preview

        for sf in saved_files:
            preview(sf["path"])

    renderer.emit(
        {
            "prompt_id": prompt_id,
            "out_dir": str(dest.resolve()),
            "files": saved_files,
        },
        command="download",
    )
    return saved_paths
