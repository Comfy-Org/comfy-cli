import contextlib
import errno
import logging
import ntpath
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Annotated, Any
from urllib.parse import parse_qs, unquote, urlparse, urlsplit, urlunsplit

import typer
from rich.markup import escape

from comfy_cli import constants, download_state, tracking, ui
from comfy_cli.command.models import search as models_search_command
from comfy_cli.command.models import upload as models_upload_command
from comfy_cli.config_manager import ConfigManager
from comfy_cli.constants import DEFAULT_COMFY_MODEL_PATH
from comfy_cli.detach import popen_detached
from comfy_cli.file_utils import (
    DownloadCancelled,
    DownloadException,
    _friendly_network_error,
    check_unauthorized,
    cleanup_partials,
    download_file,
)
from comfy_cli.output import get_renderer
from comfy_cli.output import rprint as print  # context-aware: stderr in JSON mode
from comfy_cli.output.sanitize import sanitize_markup
from comfy_cli.workspace_manager import WorkspaceManager, WorkspaceType

logger = logging.getLogger(__name__)

app = typer.Typer()


@app.callback()
def _model_group(ctx: typer.Context) -> None:
    """Refuse an explicit remote --where on leaves that act on this machine's models folder."""
    from comfy_cli import where as where_module

    if ctx.invoked_subcommand in where_module.MACHINE_LOCAL_MODEL_COMMANDS:
        where_module.refuse_explicit_remote_flag(ctx, command=f"model {ctx.invoked_subcommand}")
    elif ctx.invoked_subcommand in where_module.MACHINE_LOCAL_DOWNLOAD_RECORD_COMMANDS:
        where_module.refuse_explicit_remote_flag(
            ctx, command=f"model {ctx.invoked_subcommand}", hint=where_module.DOWNLOAD_RECORD_HINT
        )


workspace_manager = WorkspaceManager()
config_manager = ConfigManager()

_MAX_FOLDER_PATHS_BYTES = 1 << 20

# Per-socket inactivity timeout and the wall-clock ceiling on the whole
# model-folder lookup. The second is not redundant: see
# :func:`_folder_paths_within_deadline`.
_FOLDER_PATHS_SOCKET_TIMEOUT_S = 2.0
_FOLDER_PATHS_DEADLINE_S = 3.0

# A local `--type`: one models folder name as ComfyUI keys them (checkpoints,
# text_encoders, upscale_models). Same rule `workflow models` applies to a folder
# taken from a workflow's download notes.
_MODEL_KIND_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

_CIVITAI_SUBDOMAIN_SUFFIXES = tuple(f".{h}" for h in constants.CIVITAI_ALLOWED_HOSTS)


model_path_map = {
    "lora": "loras",
    "hypernetwork": "hypernetworks",
    "checkpoint": "checkpoints",
    "textualinversion": "embeddings",
    "controlnet": "controlnet",
}


def get_workspace() -> pathlib.Path:
    return pathlib.Path(workspace_manager.workspace_path)


def _usable_model_folder(folder: object) -> str | None:
    """``folder`` as a directory we are willing to save a model into, or None.

    The value is whatever process is listening on the loopback port chose to
    return, so it is checked rather than trusted, and every check fails closed
    onto the workspace path:

    * **It must be a non-empty absolute path.** A relative folder would be a
      guess at the server's working directory, and `os.path.join` would resolve
      it against *ours* instead.
    * **A UNC or device path is refused before any filesystem call.** On Windows
      ``\\\\host\\share\\loras`` satisfies ``isabs``, and merely stat-ing it opens an
      outbound SMB connection that can hand the user's NTLM credentials to
      whoever named the host; ``\\\\?\\`` / ``\\\\.\\`` device paths are refused
      alongside it. The check is on the raw string, since the filesystem call is
      itself the thing being avoided.
    * **It must already exist as a directory.** This is the load-bearing one,
      for two separate reasons. A loopback reply is not proof of a shared
      filesystem: ComfyUI in Docker (``-p 8188:8188``), behind ``ssh -L``, or in
      WSL answers on 127.0.0.1 and reports *its* paths
      (``/root/ComfyUI/models/loras``) — which on this machine are absent, so the
      download would fail on ``mkdir`` or, running as root, land in a host
      directory the server never scans while the CLI claimed otherwise. And
      requiring the directory to exist means a responder that is not ComfyUI at
      all cannot make the CLI *create* a tree at a path of its choosing.

    The final ``os.path.isdir`` is a filesystem call on a path the server chose,
    so it can block uninterruptibly on an unresponsive hard-mounted network
    filesystem. That is why this runs inside
    :func:`_server_model_folder_within_deadline`'s worker rather than on the
    caller — see that docstring.

    Residual, stated rather than closed: an existing directory is still accepted
    when it is a symlink, and a process that controls the loopback port can name
    any existing directory the user can write to. Narrowing further would need a
    notion of "a known model root", which Desktop's user-chosen shared library
    does not have. Both require something already listening on the port the CLI
    was pointed at.
    """
    if not isinstance(folder, str) or not folder or not os.path.isabs(folder):
        return None
    if folder[:2] in ("\\\\", "//", "\\/", "/\\"):
        return None
    normalized = os.path.normpath(folder)
    return normalized if os.path.isdir(normalized) else None


def _folder_paths_body(host: str | None = None, port: int | None = None) -> dict | list | None:
    """``/internal/folder_paths`` from the ComfyUI on this machine, or None.

    The Target is built with :func:`target.local_target` rather than resolved
    through ``where``: this is a filesystem question about the local server, and
    ``resolve_target(where=None, ...)`` answers it with the *cloud* target
    whenever a session, ``COMFY_WHERE`` or ``where_default`` says cloud — which
    both skips the server we meant to ask and spends a credential refresh (and,
    on a fatal refresh, the stored session) on a Target that is then discarded.

    ``host``/``port`` name the server to ask (``model download --host/--port``);
    unset, the usual precedence picks it (``COMFY_LOCAL_URL``, the recorded
    background server, the default). A non-loopback answer is never asked for.
    """
    from comfy_cli.cql._net import is_loopback_host
    from comfy_cli.env_checker import _unbracket_host
    from comfy_cli.host_port import resolve_host_port
    from comfy_cli.http import request_json
    from comfy_cli.target import local_target

    # `resolve_host_port` brackets IPv6 literals for URL use; `local_target`
    # re-brackets idempotently and `Target.host` is documented as the raw
    # literal, so the bare form is what goes in.
    host, port = resolve_host_port(host, port)
    bare_host = _unbracket_host(host)
    if not is_loopback_host(bare_host):
        return None
    target = local_target(bare_host, port)
    # Built without the /api prefix on purpose: /internal is its own route
    # namespace on the server, not part of the deprecated unprefixed API
    # surface, so Target.url() would 404 it (issue #1369 follow-up).
    _, body = request_json(
        f"{target.base_url}/internal/folder_paths",
        target,
        timeout=_FOLDER_PATHS_SOCKET_TIMEOUT_S,
        max_bytes=_MAX_FOLDER_PATHS_BYTES,
    )
    return body


def _probe_server_model_folder(kind: str, host: str | None = None, port: int | None = None) -> str | None:
    """Ask the local ComfyUI for its ``kind`` folder and check it. Blocking.

    The server lists its default folder for a kind first, so only the first entry
    is considered: a later one is another configured root, and preferring it on
    the strength of existing locally is how a container path with a familiar name
    gets picked over the workspace.
    """
    body = _folder_paths_body(host, port)
    folders = body.get(kind) if isinstance(body, dict) else None
    first = folders[0] if isinstance(folders, list) and folders else None
    return _usable_model_folder(first)


def _server_model_folder_within_deadline(kind: str, host: str | None = None, port: int | None = None) -> str | None:
    """:func:`_probe_server_model_folder` under a wall-clock cap, or None.

    ``request_json``'s ``timeout`` is urllib's *per-socket-operation* inactivity
    timeout, not a deadline: a listener that dribbles a byte inside every window
    resets it indefinitely, so an optional lookup — and every typed download
    waiting on it — could stall for far longer than the budget suggests. The
    request therefore runs on a daemon thread and the caller stops waiting at
    :data:`_FOLDER_PATHS_DEADLINE_S` no matter what the socket is doing.

    The *whole* probe goes on that thread, the folder check included, and that is
    not tidiness. :func:`_usable_model_folder` ends in ``os.path.isdir`` on a path
    the server chose, which on an unresponsive hard-mounted network filesystem
    blocks uninterruptibly — so leaving it on the caller would reintroduce the
    unbounded stall one call after bounding it.

    Abandoning the thread is safe: it writes nothing, owns nothing but its own
    socket, is still bounded by the per-socket timeout, and being a daemon never
    delays interpreter exit.
    """
    answered: list[str | None] = []
    failed: list[Exception] = []

    def run() -> None:
        try:
            answered.append(_probe_server_model_folder(kind, host, port))
        except Exception as e:  # noqa: BLE001 - optional lookup; the workspace path still works
            failed.append(e)

    worker = threading.Thread(target=run, name="comfy-folder-paths", daemon=True)
    worker.start()
    worker.join(_FOLDER_PATHS_DEADLINE_S)
    if failed:
        logger.debug("could not ask the local ComfyUI for its model folders: %s", failed[0])
        return None
    if not answered:
        logger.debug("the local ComfyUI did not answer with its model folders within %ss", _FOLDER_PATHS_DEADLINE_S)
        return None
    return answered[0]


def _server_model_folder(kind: str, host: str | None = None, port: int | None = None) -> str | None:
    """The folder the local ComfyUI saves ``kind`` to by default, or None if it won't say.

    Comfy Desktop keeps models in a shared library set by `--extra-model-paths-config`,
    so `<workspace>/models/<kind>` can be a folder the server never scans.
    The server lists its default folder first. A download never fails over this: any
    failure, including no server or one too old for the route, keeps the workspace path.

    An explicit `--workspace` wins outright and the server is not asked at all.
    Nothing ties the probed server to the selected workspace — it comes from
    `--host`/`--port`, `COMFY_LOCAL_URL`, the recorded background server or the
    default `127.0.0.1:8188` — so with another install serving (Desktop, a second
    workspace's server), honoring its folder would silently override the one
    place the user said where to put the file.
    """
    if not kind:
        return None
    if workspace_manager.workspace_type is WorkspaceType.SPECIFIED:
        logger.debug("--workspace was given explicitly; not asking a local server where to save")
        return None
    return _server_model_folder_within_deadline(kind, host, port)


def _default_destination(model_path: str, basemodel: str, host: str | None = None, port: int | None = None) -> str:
    """Where a typed download goes when the caller gave no `--relative-path`.

    ``basemodel`` empty (a local ``--type`` download) means the kind's folder
    itself, with no base-model subfolder.
    """
    sub = (basemodel,) if basemodel else ()
    folder = _server_model_folder(model_path, host, port)
    if folder is None:
        return os.path.join(DEFAULT_COMFY_MODEL_PATH, model_path, *sub)
    destination = os.path.join(folder, *sub)
    # `sanitize_markup`, not `escape`: the folder is server-supplied text, so it
    # needs the control-character strip as well as the markup escape — `escape`
    # alone leaves an ANSI/OSC sequence intact to repaint the terminal and spoof
    # the very line that is reporting where the file went.
    print(f"Saving to {sanitize_markup(destination)}, the folder the running ComfyUI scans for {escape(model_path)}")
    return destination


def _format_elapsed(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    rounded = round(seconds, 1)
    if rounded < 60:
        return f"{rounded:.1f}s"
    minutes, secs = divmod(int(rounded), 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {secs}s"


def potentially_strip_param_url(path_name: str) -> str:
    return path_name.split("?")[0]


def _download_failure(
    *,
    code: str,
    message: str,
    hint: str | None = None,
    details: dict | None = None,
) -> typer.Exit:
    """Emit an ``envelope/1`` error for a `model download` failure and return the
    ``typer.Exit`` the caller should raise.

    Every failure path in :func:`download` funnels through here so a `--json`
    consumer always gets a machine-readable ``error.code`` and a non-zero exit —
    never a bare exit that an envelope-synthesizing wrapper would read as a
    success for a download that never happened.

    In pretty mode ``renderer.error`` renders the red error panel, so call sites
    do not print the message themselves. Rich builds the panel body from
    ``rich.text.Text``, which is literal, so a message containing markup
    metacharacters (``[/]``) neither crashes nor gets swallowed — no ``escape()``
    needed.

    ``code`` is keyword-only on purpose: the registry test
    (``tests/comfy_cli/output/test_error_code_registry.py``) AST-scans for
    ``code="..."`` keywords, so a positional call site would silently drop out of
    the both-ways registry enforcement.
    """
    get_renderer().error(
        code=code,
        message=message,
        hint=hint,
        details=details,
        command="model download",
    )
    failure = typer.Exit(code=1)
    # `typer.Exit` carries an exit code and nothing else, so `str(exc)` is empty.
    # The foreground claim record wants the same text the user just saw in its
    # `error` field; stash it here rather than have every raise site thread the
    # message out by hand.
    failure.comfy_error_message = message
    return failure


def _scrub_url(url: str) -> str:
    """Drop the query string, fragment and userinfo from *url*.

    CivitAI download links carry the API token as ``?token=`` — ``tracking._scrub_value``
    already strips it before telemetry, and an error envelope is a *louder* channel
    than telemetry (agent/MCP wrappers capture and log stdout verbatim), so the same
    scrubbing applies to anything we put in ``error.details`` or a log line.
    """
    if not isinstance(url, str):
        return url
    try:
        parts = urlsplit(url)
    except ValueError:  # malformed authority (e.g. an unbracketed IPv6 literal)
        return url.partition("?")[0].partition("#")[0]
    if not parts.scheme:
        return url.partition("?")[0].partition("#")[0]
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))


def _reject_unsafe_component(value: str | None, *, label: str, url: str) -> None:
    """Fail the download if *value* is anything but a single, inert path component.

    ``local_filename`` and ``basemodel`` are joined into the destination path, and
    both can come straight off the CivitAI API response (``file["name"]``,
    ``version["baseModel"]``) — which is remote input, accepted without a prompt in
    non-interactive runs. ``pathlib``/``os.path.join`` do not sanitize ``..`` or an
    absolute component, so an unvalidated value writes outside the workspace.

    Subdirectories are still reachable — via ``--relative-path``, which is the
    option that exists for choosing the destination directory — so this rejects a
    traversal without removing the capability.
    """
    if not value:
        return
    unsafe = (
        value in (".", "..")
        or os.path.isabs(value)
        or bool(ntpath.splitdrive(value)[0])
        or "/" in value
        or "\\" in value
    )
    if unsafe:
        raise _download_failure(
            code="invalid_argument",
            message=f"Unsafe {label}: {value!r} is not a plain name (it contains a path separator, a drive, or '..').",
            hint="use `--relative-path <dir>` to choose the destination directory and `--filename <name>` for a plain name",
            details={"url": _scrub_url(url), label: value},
        )


def _resolve_civitai_source(fetch, url: str):
    """Run a CivitAI metadata lookup, converting any failure into an error envelope.

    The lookups raise on HTTP/parse errors and ``request_civitai_model_version_api``
    returns ``None`` when the version carries no primary file; both used to escape
    as an unhandled traceback with no envelope.
    """
    try:
        resolved = fetch()
    except Exception as e:
        raise _download_failure(
            code="download_failed",
            message=f"Could not resolve a downloadable file from the CivitAI URL: {e}",
            hint="check the model/version exists and is public; a private model needs --set-civitai-api-token",
            details={"url": _scrub_url(url), "stage": "resolve"},
        ) from None
    if resolved is None:
        raise _download_failure(
            code="download_failed",
            message="The CivitAI model version has no primary file to download.",
            hint="pick a version that has a primary file, or pass its direct download URL",
            details={"url": _scrub_url(url), "stage": "resolve"},
        )
    return resolved


# Hugging Face's own hosts, each registrable domain plus its `www.` spelling.
# `hf.co` is HF's documented short domain and redirects to `huggingface.co`;
# `huggingface.com` was already accepted here. Matched on `hostname` rather than
# `netloc` on purpose: `netloc` keeps the port and any userinfo and is not
# lowercased, so `huggingface.co:443`, `HuggingFace.co` and
# `user@huggingface.co` all compare unequal to the literal while naming the same
# host. One set, read by both recognizers, so "on Hugging Face" cannot mean two
# different things two lines apart.
#
# DERIVED from `constants.HF_BASE_HOSTS`, not restated: that is the same tuple
# the bearer-token gate reads, and writing it out twice is what let the
# recognizer and the token gate disagree about a trailing-dot FQDN. See the
# comment on `HF_BASE_HOSTS` and `test_hf_host_sets_agree`.
HUGGINGFACE_HOSTS = frozenset(host for base in constants.HF_BASE_HOSTS for host in (base, f"www.{base}"))

# The path segments after which Hugging Face serves file BYTES rather than a web
# page: `/<marker>/<branch>/<path>`. `resolve` and `blob` are what
# `check_huggingface_url` parses; `raw` is the third one HF serves and it reaches
# the generic direct-URL path, so it must not be mistaken for a page.
HUGGINGFACE_FILE_MARKERS = frozenset({"resolve", "blob", "raw"})

# Hugging Face's repo-type prefixes. A model repo is addressed bare
# (`/<org>/<repo>/...`); a dataset or space carries its type first
# (`/datasets/<org>/<repo>/...`). That one segment is the whole difference
# between the two grammars, and it is why the marker cannot live at a fixed
# index.
HUGGINGFACE_REPO_TYPE_PREFIXES = frozenset({"datasets", "spaces", "models"})


def is_huggingface_host(url: str) -> bool:
    """True when *url*'s host is one of Hugging Face's own."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return host in HUGGINGFACE_HOSTS


def _huggingface_file_marker_index(path_parts: list[str]) -> int | None:
    """Index in *path_parts* of the file marker, or ``None`` for a page URL.

    *path_parts* is the URL path split on ``/`` with empty segments dropped.

    **The marker is found by POSITION, not by scanning for the word.** Hugging
    Face's file URL is ``<repo-id>/<marker>/<branch>/<path...>``, so the marker
    sits at a small, known index — and every segment that is not that one is
    free-form user text. ``resolve``, ``blob`` and ``raw`` are all legal repo
    names, branch names, directory names and file names, so a left-to-right
    scan for the word mistakes:

    * a repo named ``blob`` — ``/org/blob/resolve/main/model.safetensors``
      matches at the repo, so the rewrite below produced
      ``/org/resolve/resolve/main/...`` and a URL that WORKED stopped working;
    * a directory named ``blob`` — ``/org/repo/resolve/main/blob/sub/f`` the
      same way;
    * a ``tree`` listing under one — ``/org/repo/tree/main/blob/sub/f`` is a
      web page, and a scan reads the directory's name as a file marker.

    The candidate indices are the two the grammar allows, tried in order:
    ``3`` then ``2`` after a repo-type prefix, ``2`` then ``1`` without one. The
    second candidate is the unnamespaced legacy form (``/gpt2/resolve/main/f``,
    ``/datasets/squad/resolve/main/f``), and having it also makes
    :data:`HUGGINGFACE_REPO_TYPE_PREFIXES` safe against an *org* that happens to
    be named ``datasets``: ``/datasets/repo/blob/main/f`` misses at ``3`` and
    hits at ``2``.

    The ``len > index + 2`` test is what keeps ``/org/repo/resolve/main`` — a
    branch listing with no file after it — a page.
    """
    if not path_parts:
        return None

    candidates = (3, 2) if path_parts[0] in HUGGINGFACE_REPO_TYPE_PREFIXES else (2, 1)
    for index in candidates:
        if index < len(path_parts) and path_parts[index] in HUGGINGFACE_FILE_MARKERS and len(path_parts) > index + 2:
            return index
    return None


def check_huggingface_url(url: str) -> tuple[bool, str | None, str | None, str | None, str | None]:
    """
    Check if the given URL is a Hugging Face URL and extract relevant information.

    Args:
        url (str): The URL to check.

    Returns:
        Tuple[bool, Optional[str], Optional[str], Optional[str], Optional[str]]:
            - is_huggingface_url (bool): True if it's a Hugging Face URL, False otherwise.
            - repo_id (Optional[str]): The repository ID if it's a Hugging Face URL, None otherwise.
            - filename (Optional[str]): The filename if present, None otherwise.
            - folder_name (Optional[str]): The folder name if present, None otherwise.
            - branch_name (Optional[str]): The git branch name if present, None otherwise.
    """
    parsed_url = urlparse(url)

    if not is_huggingface_host(url):
        return False, None, None, None, None

    path_parts = [p for p in parsed_url.path.split("/") if p]

    if len(path_parts) < 5 or (path_parts[2] != "resolve" and path_parts[2] != "blob"):
        return False, None, None, None, None
    repo_id = f"{path_parts[0]}/{path_parts[1]}"
    branch_name = path_parts[3]

    remaining_path = "/".join(path_parts[4:])
    folder_name = os.path.dirname(remaining_path) if "/" in remaining_path else None
    filename = os.path.basename(remaining_path)

    # URL decode the filename
    filename = unquote(filename)

    return True, repo_id, filename, folder_name, branch_name


def is_huggingface_page_url(url: str) -> bool:
    """True when *url* is on Hugging Face but names a web PAGE, not file bytes.

    This exists because Hugging Face answers every page URL ``200 text/html``.
    Left to the ``else`` branch in :func:`download` ("source is unknown, treat it
    as a direct file URL") the transfer therefore SUCCEEDS: a model card's HTML
    lands at the destination under the caller's ``--filename``, the command
    reports ``Done``, and ``comfy models search`` — which reads filenames and
    never content — lists it as installed. The defect only surfaces much later,
    as an opaque parse error inside ComfyUI, far from its cause. A refusal that
    names the ``/resolve/`` form is worth more than a success that is a lie.

    **A page is identified positively, not as "whatever the file parser
    rejects".** The first cut of this function was
    ``not check_huggingface_url(url)[0]``, and that parser accepts exactly
    ``/<org>/<repo>/{resolve,blob}/<branch>/<path>``. Negating it refuses four
    shapes that are real files and used to download through the generic
    direct-URL branch:

    * dataset and space files — ``/datasets/<org>/<repo>/resolve/<branch>/<file>``
      (ReActor's ``inswapper_128.onnx`` is one), ``/spaces/...``;
    * legacy unnamespaced repos — ``/gpt2/resolve/main/model.safetensors``;
    * ``/raw/<branch>/<file>``, which HF serves as bytes;
    * anything HF adds a namespace for later.

    Refusing those with ``hf_not_a_file`` and a hint naming the ``/resolve/``
    form they already used would be a worse bug than the one being fixed, so the
    rule is instead: a URL on an HF host that carries
    ``<marker>/<branch>/<path>`` for a marker in :data:`HUGGINGFACE_FILE_MARKERS`
    names a file, and every other HF URL is a page.

    Note the consequence, which the tests pin: ``is_huggingface_page_url`` and
    ``check_huggingface_url`` are NOT each other's complement. A dataset
    ``/resolve/`` URL is neither — not a page, and not a shape the HF-hub
    downloader can parse — and falls through to the generic path, which is where
    it worked before and still works.
    """
    if not is_huggingface_host(url):
        return False

    path_parts = [p for p in urlparse(url).path.split("/") if p]
    return _huggingface_file_marker_index(path_parts) is None


def _huggingface_blob_to_resolve(url: str) -> str:
    """Rewrite a Hugging Face ``/blob/`` file URL to its ``/resolve/`` sibling.

    ``/blob/`` serves the HTML file viewer; ``/resolve/`` serves the bytes. So a
    ``/blob/`` link downloads a web page and saves it as the model — the same
    defect ``hf_not_a_file`` refuses a repo page for, and the reason that
    refusal's hint can honestly name ``/blob/`` as a form that works.

    Only the one segment :func:`_huggingface_file_marker_index` identifies as
    the marker is touched, and only on an HF host, so a repo, branch, directory
    or file legitimately NAMED ``blob`` is left alone.

    This runs on **every** HF URL before the download branch is chosen, not
    inside the HF-hub branch. ``check_huggingface_url`` parses only
    ``/<org>/<repo>/{resolve,blob}/<branch>/<path>``, so gating the rewrite on it
    left every other shape of ``/blob/`` link — a dataset's, a space's, a legacy
    unnamespaced repo's — reaching the generic direct-URL branch unrewritten and
    saving the viewer page as the model.
    """
    if not is_huggingface_host(url):
        return url

    split = urlsplit(url)
    raw_parts = split.path.split("/")
    # `_huggingface_file_marker_index` indexes the NON-empty segments, which is
    # the only way to state the grammar once for both recognizers. Rewrite
    # against the raw split anyway, so the rest of the path — a leading slash, a
    # trailing one, an empty `//` run — comes back out byte-identical.
    positions = [position for position, part in enumerate(raw_parts) if part]
    index = _huggingface_file_marker_index([raw_parts[position] for position in positions])
    if index is None or raw_parts[positions[index]] != "blob":
        return url

    raw_parts[positions[index]] = "resolve"
    return urlunsplit(split._replace(path="/".join(raw_parts)))


def check_civitai_url(url: str) -> tuple[bool, bool, int | None, int | None]:
    """
    Returns:
        is_civitai_model_url: True if the url is a civitai *web* model url (e.g. /models/12345)
        is_civitai_api_url: True if the url is a civitai *api* url useful for resolving downloads
        model_id: The model id (for /models/*), else None
        version_id: The version id (for /api/download/models/* or ?modelVersionId=), else None
    """
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host not in constants.CIVITAI_ALLOWED_HOSTS and not host.endswith(_CIVITAI_SUBDOMAIN_SUFFIXES):
            return False, False, None, None
        p_parts = [p for p in parsed.path.split("/") if p]
        query = parse_qs(parsed.query)

        if len(p_parts) >= 4 and p_parts[0] == "api":
            # Case 1: /api/download/models/<version_id>
            # e.g. https://civitai.com/api/download/models/1617665?type=Model&format=SafeTensor
            if p_parts[1] == "download" and p_parts[2] == "models":
                try:
                    version_id = int(p_parts[3])
                    return False, True, None, version_id
                except ValueError:
                    return False, True, None, None

            # Case 2: /api/v1/model-versions/<version_id>
            if p_parts[1] == "v1" and p_parts[2] in ("model-versions", "modelVersions"):
                try:
                    version_id = int(p_parts[3])
                    return False, True, None, version_id
                except ValueError:
                    return False, True, None, None

        # Case 3: /models/<model_id>[/*] with optional ?modelVersionId=<id>
        # e.g. https://civitai.com/models/43331
        #      https://civitai.com/models/43331/majicmix-realistic?modelVersionId=485088
        if len(p_parts) >= 2 and p_parts[0] == "models":
            try:
                model_id = int(p_parts[1])
            except ValueError:
                return False, False, None, None
            version_id = None
            mv = query.get("modelVersionId")
            if mv and len(mv) > 0:
                with contextlib.suppress(ValueError):
                    version_id = int(mv[0])
            if version_id is None:
                mv = query.get("version")
                if mv and len(mv) > 0:
                    with contextlib.suppress(ValueError):
                        version_id = int(mv[0])
            return True, False, model_id, version_id

        return False, False, None, None

    except Exception:
        print("Error parsing CivitAI model URL")
        return False, False, None, None


def request_civitai_model_version_api(version_id: int, headers: dict | None = None):
    # Imported lazily: requests costs ~30ms to import and this module is on
    # the import path of every CLI invocation.
    import requests

    # Make a request to the CivitAI API to get the model information
    response = requests.get(
        f"https://civitai.com/api/v1/model-versions/{version_id}",
        headers=headers,
        timeout=10,
    )
    response.raise_for_status()  # Raise an error for bad status codes

    model_data = response.json()
    for file in model_data["files"]:
        if file.get("primary", False):  # Assuming we want the primary file
            model_name = file["name"]
            download_url = file["downloadUrl"]
            model_type = model_data["model"]["type"].lower()
            basemodel = model_data["baseModel"].replace(" ", "")
            return model_name, download_url, model_type, basemodel


def request_civitai_model_api(model_id: int, version_id: int = None, headers: dict | None = None):
    import requests  # deferred; see request_civitai_model_version_api

    # Make a request to the CivitAI API to get the model information
    response = requests.get(f"https://civitai.com/api/v1/models/{model_id}", headers=headers, timeout=10)
    response.raise_for_status()  # Raise an error for bad status codes

    model_data = response.json()

    # If version_id is None, use the first version
    if version_id is None:
        version_id = model_data["modelVersions"][0]["id"]

    # Find the version with the specified version_id
    for version in model_data["modelVersions"]:
        if version["id"] == version_id:
            # Get the model name and download URL from the files array
            for file in version["files"]:
                if file.get("primary", False):  # Assuming we want the primary file
                    model_name = file["name"]
                    download_url = file["downloadUrl"]
                    model_type = model_data["type"].lower()
                    basemodel = version["baseModel"].replace(" ", "")
                    return model_name, download_url, model_type, basemodel

    # If the specified version_id is not found, raise an error
    raise ValueError(f"Version ID {version_id} not found for model ID {model_id}")


def _download_cloud_target(where: str | None, *, host: str | None = None, port: int | None = None) -> str | None:
    """Keep the local default unless an explicit cloud flag or a deployment selects the library."""
    from comfy_cli import where as where_module

    global_flag = where_module.get_global_flag()
    if where is None and global_flag is None:
        # Only ambient COMFY_WHERE/saved defaults stay local; `comfy --where cloud
        # model download` names the target as explicitly as the leaf's own flag.
        decision = where_module.ambient_deployment(
            command="model download", supported=("local", "cloud", "deployment"), host=host, port=port
        )
        return decision.raw if decision else None

    # resolve() reads the global flag itself when the leaf has none, so the
    # refusal keeps naming `global_flag` as the source.
    source = "flag" if where is not None else "global_flag"
    raw = where if where is not None else global_flag
    try:
        decision = where_module.resolve(flag=where)
    except where_module.WhereUnsupportedError as exc:
        raise where_module.where_error_exit(exc, command="model download", supported=("local", "cloud")) from exc
    except where_module.WhereInvalidError as exc:
        if "targets" in exc.details:
            raise where_module.where_error_exit(exc, command="model download", supported=("local", "cloud")) from exc
        raise _download_failure(
            code="where_invalid",
            message=str(exc),
            hint="use --where local or --where cloud",
            details=where_module.refusal_details(
                command="model download",
                target=raw.strip() or raw,
                source=source,
                supported=("local", "cloud"),
                extra={"where": raw},
            ),
        ) from None
    except ValueError as e:
        raise _download_failure(
            code="where_invalid",
            message=str(e),
            hint="use --where local or --where cloud",
            details=where_module.refusal_details(
                command="model download",
                target=raw.strip() or raw,
                source=source,
                supported=("local", "cloud"),
                extra={"where": raw},
            ),
        ) from None
    if decision.is_deployment:
        where_module.refuse_host_port_for_deployment(
            decision, host=host, port=port, command="model download", supported=("local", "cloud")
        )
    return None if decision.target is where_module.WhereTarget.LOCAL else decision.raw


def _lookup_address(host: str | None, port: int | None) -> tuple[str | None, int | None]:
    """Split and validate an explicit ``--host``/``--port`` before the folder lookup.

    The lookup itself fails open onto the workspace folder, so a typo here
    (``--port 99999``, ``--host ""``) would otherwise be swallowed inside it and
    the file would land somewhere the caller did not ask for. ``--host`` takes
    ``host:port`` like the run verbs; an explicit ``--port`` wins over the
    embedded one.
    """
    from comfy_cli.host_port import parse_host_port_arg, resolve_host_port

    try:
        if host is not None:
            host, embedded = parse_host_port_arg(host)
            if port is None:
                port = embedded
        resolve_host_port(host, port)
    except typer.BadParameter as e:
        raise _download_failure(
            code="invalid_argument",
            message=f"invalid --host/--port: {e.message}",
            hint="pass --host <host> (or host:port) and --port <1-65535>",
            details={"options": ["--host", "--port"]},
        ) from None
    return host, port


def _local_type_destination(kind: str, host: str | None, port: int | None) -> str:
    """Where a local ``--type <kind>`` download goes: the running ComfyUI's folder, else the workspace's.

    ``kind`` names one models folder (``loras``, ``upscale_models``), never a
    path: it is the server's folder key, and a workflow's download notes (third
    party content) are where agents get it, so a separator, ``..`` or an
    absolute path is refused rather than joined.
    """
    kind = kind.strip()
    if not _MODEL_KIND_RE.fullmatch(kind) or ".." in kind:
        raise _download_failure(
            code="invalid_argument",
            message=f"--type must be one models folder name, like loras or checkpoints: {kind!r}",
            hint="pass the folder name alone; name an exact path with --relative-path instead",
            details={"option": "--type", "value": kind},
        )
    return _default_destination(kind, "", host, port)


def _import_to_cloud(url: str, folder: str | None, *, where: str, local_only: dict[str, Any]) -> None:
    """`model download --where cloud`: import ``url`` into the Comfy Cloud model library."""
    from comfy_cli.command.assets_library import run_import

    renderer = get_renderer()
    renderer.where = "cloud" if where == "cloud" else None
    given = [name for name, value in local_only.items() if value is not None]
    if given:
        raise _download_failure(
            code="model_download_option_conflict",
            message=f"{', '.join(given)} {'applies' if len(given) == 1 else 'apply'} only to a local download; "
            "Comfy Cloud names and stores the file itself.",
            hint="drop " + ", ".join(given) + ", or pass --where local",
            details={"options": given, "where": "cloud"},
        )
    if not folder or not folder.strip():
        raise _download_failure(
            code="model_import_invalid",
            message="--where cloud needs --type, the model folder to import into (e.g. loras, checkpoints).",
            hint="`comfy model list-folders --where cloud` lists the folders",
            details={"reason": "missing_type", "url": _scrub_url(url)},
        )
    url = _huggingface_blob_to_resolve(url.strip())
    run_import(url, folder, shown_url=_scrub_url(url), command="model download", where=where)


@app.command(
    help="Download model file from url. With --where cloud, import a Hugging Face or CivitAI model into your "
    "Comfy Cloud model library instead (needs --type)."
)
@tracking.track_command("model")
def download(
    _ctx: typer.Context,
    url: Annotated[
        str,
        typer.Option(help="The URL from which to download the model.", show_default=False),
    ],
    where: Annotated[
        str | None,
        typer.Option(
            "--where",
            show_default=False,
            help="'local' (default) downloads into the local ComfyUI models folder; 'cloud' imports the model "
            "into your Comfy Cloud model library, server side. Only this flag selects cloud: COMFY_WHERE and "
            "the saved default do not.",
        ),
    ] = None,
    folder: Annotated[
        str | None,
        typer.Option(
            "--type",
            show_default=False,
            help="The model folder (e.g. loras, checkpoints, vae). With --where cloud: the folder to import into; "
            "`comfy model list-folders --where cloud` lists them. Locally: save into the folder the running "
            "ComfyUI scans for that type (Comfy Desktop's library, extra_model_paths), else "
            "<workspace>/models/<type>. Not with --relative-path.",
        ),
    ] = None,
    host: Annotated[
        str | None,
        typer.Option(
            "--host",
            show_default=False,
            help="Local download only: the ComfyUI asked where --type (or a typed CivitAI/Hugging Face download) "
            "saves, as host or host:port. Default: COMFY_LOCAL_URL, the background server, 127.0.0.1:8188.",
        ),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", show_default=False, help="Local download only: that ComfyUI's port."),
    ] = None,
    relative_path: Annotated[
        str | None,
        typer.Option(
            help="The relative path from the current workspace to install the model.",
            show_default=True,
        ),
    ] = None,
    filename: Annotated[
        str | None,
        typer.Option(
            help="The filename to save the model.",
            show_default=True,
        ),
    ] = None,
    set_civitai_api_token: Annotated[
        str | None,
        typer.Option(
            "--set-civitai-api-token",
            help="Set the CivitAI API token to use for model downloading.",
            show_default=False,
        ),
    ] = None,
    set_hf_api_token: Annotated[
        str | None,
        typer.Option(
            "--set-hf-api-token",
            help="Set the Hugging Face API token to use for model downloading.",
            show_default=False,
        ),
    ] = None,
    downloader: Annotated[
        str | None,
        typer.Option(
            "--downloader",
            help="Download backend: 'httpx' (default) or 'aria2' (requires aria2 RPC server).",
            show_default=False,
        ),
    ] = None,
    background: Annotated[
        bool,
        typer.Option(
            "--background",
            help=(
                "Detach the byte transfer to a background worker and return immediately with a "
                "download id. Poll it with `comfy model download-status <id>`."
            ),
        ),
    ] = False,
):
    """Download a model file, resolving where to put it before any bytes move.

    `--relative-path` is honored verbatim (only `expanduser`-ed) and is the one
    way to name the destination exactly. Without it, a typed CivitAI or Hugging
    Face download asks :func:`_default_destination` — which prefers the folder
    the running local ComfyUI scans for that model type and otherwise keeps
    `<workspace>/models/<kind>/<basemodel>`. Everything after that (the
    in-flight scan, the destination claim, foreground vs `--background`) is
    keyed on the resolved destination, so it is settled first.
    """
    cloud_target = _download_cloud_target(where, host=host, port=port)
    if cloud_target:
        _import_to_cloud(
            url,
            folder,
            where=cloud_target,
            local_only={
                "--relative-path": relative_path,
                "--filename": filename,
                "--set-civitai-api-token": set_civitai_api_token,
                "--set-hf-api-token": set_hf_api_token,
                "--downloader": downloader,
                "--background": background or None,
                "--host": host,
                "--port": port,
            },
        )
        return
    if folder is not None and relative_path is not None:
        raise _download_failure(
            code="model_download_option_conflict",
            message="--type and --relative-path both name where the file goes; pass one.",
            hint="drop --relative-path to save where the running ComfyUI scans for that type, "
            "or drop --type to name the folder exactly",
            details={"options": ["--type", "--relative-path"], "where": "local"},
        )

    if host is not None or port is not None:
        host, port = _lookup_address(host, port)

    if relative_path is not None:
        relative_path = os.path.expanduser(relative_path)
    elif folder is not None:
        relative_path = _local_type_destination(folder, host, port)

    local_filename = None
    headers = None

    civitai_api_token = config_manager.get_or_override(
        constants.CIVITAI_API_TOKEN_ENV_KEY, constants.CIVITAI_API_TOKEN_KEY, set_civitai_api_token
    )
    hf_api_token = config_manager.get_or_override(
        constants.HF_API_TOKEN_ENV_KEY, constants.HF_API_TOKEN_KEY, set_hf_api_token
    )

    resolved_downloader = downloader or config_manager.get(constants.CONFIG_KEY_DEFAULT_DOWNLOADER) or "httpx"

    # Before the branch is chosen, not inside one: `/blob/` is Hugging Face's
    # HTML file VIEWER, and every branch below that can receive a `/blob/` URL
    # would otherwise save that page as the model. Rewriting it here is also
    # what makes `hf_not_a_file`'s hint ("a `/blob/` link works too") true for
    # every HF URL shape rather than only the two `check_huggingface_url`
    # parses. A no-op on every other host.
    url = _huggingface_blob_to_resolve(url)

    is_civitai_model_url, is_civitai_api_url, model_id, version_id = check_civitai_url(url)
    is_huggingface_url, repo_id, hf_filename, hf_folder_name, hf_branch_name = check_huggingface_url(url)

    if is_civitai_model_url or is_civitai_api_url:
        headers = {
            "Content-Type": "application/json",
        }
        if civitai_api_token is not None:
            headers["Authorization"] = f"Bearer {civitai_api_token}"

    if is_civitai_model_url:
        local_filename, url, model_type, basemodel = _resolve_civitai_source(
            lambda: request_civitai_model_api(model_id, version_id, headers), url
        )
        _reject_unsafe_component(basemodel, label="basemodel", url=url)

        model_path = model_path_map.get(model_type)

        if relative_path is None:
            if model_path is None:
                model_path = ui.prompt_input("Enter model type path (e.g. loras, checkpoints, ...)", default="")

            relative_path = _default_destination(model_path, basemodel, host, port)
    elif is_civitai_api_url:
        local_filename, url, model_type, basemodel = _resolve_civitai_source(
            lambda: request_civitai_model_version_api(version_id, headers), url
        )
        _reject_unsafe_component(basemodel, label="basemodel", url=url)

        model_path = model_path_map.get(model_type)

        if relative_path is None:
            if model_path is None:
                model_path = ui.prompt_input("Enter model type path (e.g. loras, checkpoints, ...)", default="")

            relative_path = _default_destination(model_path, basemodel, host, port)
    elif is_huggingface_url:
        model_id = "/".join(url.split("/")[-2:])

        local_filename = potentially_strip_param_url(url.split("/")[-1])

        if relative_path is None:
            model_path = ui.prompt_input("Enter model type path (e.g. loras, checkpoints, ...)", default="")
            basemodel = ui.prompt_input("Enter base model (e.g. SD1.5, SDXL, ...)", default="")
            relative_path = _default_destination(model_path, basemodel, host, port)
    elif is_huggingface_page_url(url):
        # A Hugging Face PAGE, not a file. This has to refuse BEFORE the generic
        # branch below, because that branch's "treat it as a direct file URL" is
        # exactly what makes this dangerous rather than merely wrong: Hugging
        # Face returns 200 text/html for a repo page, so the download succeeds
        # and writes the HTML where a model belongs. See is_huggingface_page_url.
        raise _download_failure(
            code="hf_not_a_file",
            message=(
                "That Hugging Face URL points at a page, not at a model file, so there is "
                "nothing to download from it. Hugging Face answers a repo or `tree` URL with "
                "the web page itself, which would be saved as the model."
            ),
            hint=(
                "open the file on Hugging Face and use its download link — "
                "`https://huggingface.co/<org>/<repo>/resolve/<branch>/<file>` "
                "(a `/blob/` link works too)"
            ),
            details={"url": _scrub_url(url)},
        )
    else:
        # Neither CivitAI nor Hugging Face — a plain file URL, which IS a supported
        # source: the download proceeds via download_file() below. This is a note,
        # not a failure, so it must not short-circuit.
        # escape() the URL: `print` is Rich's markup-parsing print, and a URL holding
        # markup metacharacters (`[/]`, or an IPv6 literal like `http://[::1]/x`)
        # would otherwise raise MarkupError — an uncaught crash with no envelope,
        # the exact failure mode this command is being hardened against.
        print(f"Model source is unknown; treating {escape(_scrub_url(url))} as a direct file URL")

    if filename is None:
        if local_filename is None:
            local_filename = ui.prompt_input("Enter filename to save model as")
        else:
            local_filename = ui.prompt_input("Enter filename to save model as", default=local_filename)
    else:
        local_filename = filename

    if relative_path is None:
        relative_path = DEFAULT_COMFY_MODEL_PATH

    # None (prompt cancelled / no TTY) and "" (prompting skipped for an agentic
    # caller, which returns the empty default) are the same failure: nothing to
    # save the file as. Both used to end without an envelope — a bare exit 1 and
    # an unhandled DownloadException traceback respectively.
    if not local_filename:
        raise _download_failure(
            code="missing_argument",
            message="Could not determine a filename to save the model as.",
            hint="pass `--filename <name>`",
            details={"url": _scrub_url(url)},
        )

    _reject_unsafe_component(local_filename, label="filename", url=url)

    local_filepath = get_workspace() / relative_path / local_filename

    # A destination-exists check cannot see a transfer that is still in flight: on
    # the httpx path a background download streams into a `.part` sibling and only
    # renames onto `dest` at the end, so the destination stays absent for the whole
    # transfer and two submissions for the same model would both pass, both stream
    # a full copy, and the later rename would silently overwrite the earlier.
    #
    # Ordered *before* `exists()` on purpose: `--downloader aria2` writes straight
    # to the destination (it owns its own `.aria2` resume control file), so a live
    # aria2 transfer makes `exists()` true and the caller would get
    # `model_file_exists` with the hint "remove the existing file" — advice that
    # deletes the output a running worker is still writing. The accurate refusal
    # has to win.
    #
    # Scope, precisely: this refuses a submission — foreground or `--background` —
    # into a destination that any live download has claimed, of either kind. It is
    # kept as a *pre-flight* check even though both submit paths now re-scan after
    # writing their own claim, because it is what lets the common sequential case
    # ("I already have this downloading") refuse early, before filename resolution
    # and an HF round trip, and without leaving a record behind. The post-write
    # re-scan is the authoritative gate; this one is the cheap one.
    #
    # Residual, unchanged and unclosable here: the scan only reads *this*
    # workspace's state directory, so two invocations from different workspaces
    # aimed at the same file (via `--relative-path ../..` or an absolute path)
    # consult disjoint directories and cannot see each other. See
    # `_active_download_for`.
    in_flight = _active_download_for(local_filepath)
    if in_flight is not None:
        raise _in_flight_failure(in_flight, local_filepath)

    if local_filepath.exists():
        raise _download_failure(
            code="model_file_exists",
            message=f"File already exists: {local_filepath}",
            hint="pass `--filename` to save under a different name, or remove the existing file",
            details={"path": str(local_filepath)},
        )

    start_time = time.monotonic()

    # Every resolution step above (metadata requests, token config, filename,
    # destination-exists) has now run in the foreground, so a bad URL, a missing
    # token, or an already-present file still fails fast and synchronously. Only
    # the byte transfer below is eligible to detach.
    needs_hf_auth = False
    if is_huggingface_url and check_unauthorized(url, headers):
        if hf_api_token is None:
            raise _download_failure(
                code="hf_unauthorized",
                message="Unauthorized access to the Hugging Face model, and no Hugging Face API token is configured.",
                hint=(
                    "set the token via `comfy model download --set-hf-api-token <token>` or the "
                    f"`{constants.HF_API_TOKEN_ENV_KEY}` environment variable"
                ),
                details={"url": _scrub_url(url), "repo_id": repo_id},
            )
        needs_hf_auth = True

    if background:
        _submit_background_download(
            url=url,
            dest=local_filepath,
            downloader=resolved_downloader,
            needs_civitai_auth=bool(is_civitai_model_url or is_civitai_api_url),
            needs_hf_auth=needs_hf_auth,
        )
        return

    # A foreground transfer claims its destination too, for the same reason the
    # `--background` one does: until it did, it wrote no record and so was
    # invisible to every other invocation — a second foreground run, or a
    # `--background` submit started during one, passed both the scan above and
    # `exists()` and the two transfers landed on the same file. Claim first, then
    # re-scan (`_enforce_claim`), then move bytes; the record is what makes this
    # run visible to whoever comes next, and it shows up in `comfy model
    # downloads` like any other.
    #
    # Then the same claim lock `--background` takes, in the same order: record
    # write → advisory `_enforce_claim` → claim. The advisory re-scan alone could
    # never arbitrate here for the reason it could not arbitrate a background
    # submit — it is check-then-act. `started_at` is second-resolution and
    # `_claim_order` tie-breaks on a random id, so a foreground record that lands
    # *after* a competitor's re-scan and happens to sort first survives its own
    # `_enforce_claim` while the competitor holds the claim, and both transfers
    # write the destination. The exclusive lock has no such window: the kernel
    # hands it to exactly one caller.
    #
    # Held, not handed off: this process moves the bytes itself, so it keeps the
    # lock for the whole transfer the way `_download_worker` does, and there is
    # no spawn gap to arbitrate. A held lock is the liveness proof every other
    # submitter and worker reads, and a SIGKILL drops it with us.
    claim = _claim_foreground(url=url, dest=local_filepath, downloader=resolved_downloader)
    claim_lock: download_state.ClaimLock | None = None
    completed_size: int | None = None
    record_persisted = False
    if claim is not None:
        # Withdraws our record and raises the refusal if we lost — before the
        # `try` below, so its `finally` never stamps a terminal status onto a
        # record we already withdrew. A None lock (an unusable claims directory,
        # or a filesystem that cannot lock) degrades to the advisory guard,
        # exactly as in `_submit_background_download`, rather than turn a
        # working download into an error.
        _, claim_lock = _take_dest_claim(claim, local_filepath, hold=True)
    # `claim is None` (record unwritable, or no `pid_create_time`) skips the
    # claim entirely: a payload pointing at a record that does not exist reads
    # stale to the next submitter, so holding one would refuse competitors with
    # `model_download_claim_contested` and nothing to name — no better than the
    # advisory guard this degrades to.

    try:
        if needs_hf_auth:
            try:
                import huggingface_hub
            except ImportError:
                print("huggingface_hub not found. Installing...")
                import subprocess

                from comfy_cli.resolve_python import resolve_workspace_python

                try:
                    # NB: this installs into the *workspace* interpreter (pinned by
                    # tests/comfy_cli/test_models_python_resolution.py), which is not
                    # necessarily the one running this process — so the import below
                    # can still fail for e.g. a pipx-installed CLI. That predates this
                    # change and is tracked separately; what's new here is that the
                    # failure now ends in an envelope instead of a traceback.
                    python = resolve_workspace_python(str(get_workspace()))
                    # In --json/--ndjson mode stdout carries only the envelope, so
                    # pip's progress output is dropped there (its errors still go
                    # to stderr). DEVNULL, not fd 2: a detached caller may have no
                    # stderr, and that must not fail the install.
                    pip_stdout = None if get_renderer().is_pretty() else subprocess.DEVNULL
                    subprocess.check_call([python, "-m", "pip", "install", "huggingface_hub"], stdout=pip_stdout)
                    import huggingface_hub
                except Exception as e:
                    raise _download_failure(
                        code="download_failed",
                        message=(
                            f"`huggingface_hub` is required for Hugging Face downloads and could not be installed: {e}"
                        ),
                        hint="install it manually (`pip install huggingface_hub`) and retry",
                        details={"url": _scrub_url(url)},
                    ) from None

            print(f"Downloading model {escape(str(model_id))} from Hugging Face...")
            try:
                output_path = huggingface_hub.hf_hub_download(
                    repo_id=repo_id,
                    filename=hf_filename,
                    subfolder=hf_folder_name,
                    revision=hf_branch_name,
                    token=hf_api_token,
                    local_dir=get_workspace() / relative_path,
                    cache_dir=get_workspace() / relative_path,
                )
            except Exception as e:
                raise _download_failure(
                    code="download_failed",
                    message=f"Hugging Face download failed: {e}",
                    hint="check the repo/revision exists and the token has access to it",
                    details={"url": _scrub_url(url), "repo_id": repo_id},
                ) from None

            # `hf_hub_download` names the file after the *repo* path (`hf_filename`)
            # and nests it under `hf_folder_name`, so the resolved `local_filename` was
            # silently ignored on this branch only — the public-HF path below goes
            # through download_file(local_filepath) and honours it. That split made the
            # `local_filepath.exists()` guard above check a path this branch never
            # writes, and made its `model_file_exists` hint ("pass `--filename`")
            # impossible to act on. Gate the move on the *resolved* name rather than on
            # `--filename`: `local_filename` can equally come from the prompt above
            # (whose default is only a suggestion), so keying on `filename is not None`
            # left the same split open via the prompt door.
            if pathlib.Path(output_path) != local_filepath:
                try:
                    local_filepath.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(output_path), str(local_filepath))
                    output_path = str(local_filepath)
                # Covers `shutil.Error` too — it derives from `OSError` (Lib/shutil.py:
                # `class Error(OSError)`), so the multi-file/partial-move failures
                # `shutil.move` raises under that name land here and end in an
                # envelope, not a bare traceback. Pinned by
                # `test_hf_move_failure_emits_an_envelope_not_a_traceback`, because
                # this branch has no `except Exception` backstop the way the
                # direct-download one below does.
                except OSError as e:
                    raise _download_failure(
                        code="download_failed",
                        message=f"Downloaded the model but could not save it as {local_filepath}: {e}",
                        hint="check the destination directory is writable, or omit `--filename`",
                        details={"url": _scrub_url(url), "path": str(local_filepath)},
                    ) from None

            # `sanitize_markup`, not `escape`: with no `--relative-path` the
            # destination can be a folder the local server named, so the path is
            # partly server-supplied text and needs the control-character strip
            # too. `escape` alone leaves an ANSI/OSC sequence intact.
            print(f"Model downloaded successfully to: {sanitize_markup(output_path)}")
        else:
            print(f"Start downloading URL: {escape(_scrub_url(url))} into {sanitize_markup(local_filepath)}")
            try:
                download_file(
                    url,
                    local_filepath,
                    headers,
                    downloader=resolved_downloader,
                    # Feeds the claim record its byte counts — above all the
                    # total, which is what lets `reconcile` tell a killed-but-
                    # finished run from a killed-mid-flight one. See
                    # `_foreground_progress`.
                    progress_callback=_foreground_progress(claim) if claim is not None else None,
                    # Tag the `.part` with the claim record's id, the same way a
                    # background worker tags its own, so `download-cancel` of some
                    # other (dead) record for this destination can't sweep the temp
                    # this run is streaming into.
                    part_tag=claim.id if claim is not None else None,
                )
            except DownloadException as e:
                # `message` is rendered through `Text` (see `_download_failure`), which
                # never parses markup, and `error_panel` sanitizes it (ANSI/control-byte
                # strip) before it reaches the terminal — so a server-chosen message (the
                # 401 branch of guess_status_code_reason echoes one, and aria2 relays its
                # own) can't clear the screen or repaint earlier output.
                raise _download_failure(
                    code="download_failed",
                    message=str(e),
                    details={"url": _scrub_url(url), "path": str(local_filepath)},
                ) from None
            except OSError as e:
                # download_file() converts network failures to DownloadException, but a
                # local filesystem failure (unwritable dir, disk full) still escapes as
                # OSError — which would end the command with a traceback and no envelope.
                raise _download_failure(
                    code="download_failed",
                    message=f"Could not write the downloaded file to {local_filepath}: {e}",
                    hint="check the destination directory exists, is writable, and has free space",
                    details={"url": _scrub_url(url), "path": str(local_filepath)},
                ) from None
            except Exception as e:
                # Backstop for the invariant this command promises: a `--json` caller must
                # never get a bare traceback with no envelope. The downloader can still
                # raise something neither branch above names — e.g. a malformed
                # `Content-Length` from a broken proxy used to surface as ValueError out of
                # `int(...)` (now guarded in file_utils, but the class of failure remains).
                raise _download_failure(
                    code="download_failed",
                    message=f"Download failed unexpectedly ({type(e).__name__}): {e}",
                    hint="retry; if it persists, re-run without `--json` for the full traceback",
                    details={"url": _scrub_url(url), "path": str(local_filepath)},
                ) from None
    except BaseException as e:
        # `BaseException`, not `Exception`: every failure above raises `typer.Exit`,
        # which derives from `click.exceptions.Exit` — a `BaseException` — so an
        # `Exception` handler would let the ordinary error paths past and leave the
        # record pinned at `downloading` until something reconciled it. This also
        # catches the KeyboardInterrupt the error code's hint tells users to send.
        if claim is not None:
            claim.status = "failed"
            # `_download_failure` stashes the message it rendered; a `typer.Exit`
            # stringifies to "" otherwise.
            claim.error = getattr(e, "comfy_error_message", None) or str(e) or type(e).__name__
        raise
    else:
        # Stat the final file here, while this run still holds the destination
        # claim: after the release below, another run may write the same path.
        with contextlib.suppress(OSError):
            completed_size = os.stat(local_filepath).st_size
        if claim is not None:
            claim.status = "completed"
            # Best-effort, and only on the success path where the file is final:
            # one stat makes `download-status`/`downloads` report a real size and
            # 100% for this record instead of a bare `completed` with no bytes.
            with contextlib.suppress(OSError):
                claim.completed_bytes = os.stat(local_filepath).st_size
                claim.total_bytes = claim.completed_bytes
    finally:
        # Reached on both paths, but never on SIGKILL — which is exactly the case
        # `download_state.reconcile` already handles: a record whose pid and
        # pid_create_time no longer match a live process demotes to `failed`, so a
        # hard-killed foreground run self-clears just like a dead worker.
        record_persisted = _persist_record(claim)
        # Released *after* the terminal status lands, never before: a competitor
        # that takes the lock the instant we drop it reads our id from the
        # payload, and a still-`downloading` record younger than the startup
        # grace is exactly what `_spawn_gap_holder` refuses to — so it would be
        # refused by a run that is already over. Same contract as
        # `_download_worker`'s `release()`. The payload is left in place (it is
        # never blanked on release); naming a terminal record, it reads stale.
        if claim_lock is not None:
            claim_lock.release()

    elapsed = time.monotonic() - start_time
    print(f"Done in {_format_elapsed(elapsed)}")
    # The terminal success envelope ADR-AUTOMATION-0003 requires. Emitted only
    # after the `finally` above has persisted the record and released the claim,
    # so a caller that reads it can immediately start another download into the
    # same destination. Pretty mode: a no-op (the `Done in` line is the result).
    #
    # `download_id` is offered only when the terminal record actually landed: a
    # record left at `downloading` reconciles to `failed` once this process
    # exits, so an id pointing at it would contradict the `completed` here.
    get_renderer().emit(
        {
            "download_id": claim.id if claim is not None and record_persisted else None,
            "dest": str(pathlib.Path(local_filepath).absolute()),
            "total_bytes": completed_size,
            "status": "completed",
            "elapsed_seconds": round(elapsed, 3),
        },
        command="model download",
        changed=True,
    )


# ---------------------------------------------------------------------------
# background downloads: submit, worker, and the poll verbs
# ---------------------------------------------------------------------------


def _civitai_headers() -> dict | None:
    """Rebuild CivitAI request headers from config — never from persisted state."""
    headers = {"Content-Type": "application/json"}
    token = config_manager.get_or_override(constants.CIVITAI_API_TOKEN_ENV_KEY, constants.CIVITAI_API_TOKEN_KEY, None)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _hf_headers() -> dict | None:
    token = config_manager.get_or_override(constants.HF_API_TOKEN_ENV_KEY, constants.HF_API_TOKEN_KEY, None)
    if token is None:
        return None
    return {"Authorization": f"Bearer {token}"}


def _host_allowed(url: str, hosts: tuple[str, ...]) -> bool:
    """True when ``url``'s host is one of ``hosts`` or a subdomain of one.

    The trailing dot is stripped, exactly as :func:`is_huggingface_host` strips
    it: ``huggingface.co.`` is the fully-qualified spelling of
    ``huggingface.co`` and resolves to it, so leaving it in made the two
    predicates disagree about one real URL. The consequence was not a refusal a
    user could read -- it was a ``--background`` transfer that dropped the
    ``Authorization`` header the foreground had already established was
    required, and then failed unauthorized against a repo the token could read.

    Stripping it cannot widen the match to a lookalike domain: the dot is
    removed from the END of the host, and both tests below it are anchored
    there (equality, or a ``.<host>`` suffix), so ``huggingface.co.evil.example``
    is refused before and after.
    """
    try:
        host = (urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    return host in hosts or host.endswith(tuple(f".{h}" for h in hosts))


def _worker_headers(state: download_state.DownloadState) -> dict | None:
    """Derive the transfer headers the worker should use.

    The state file deliberately records only *which* credential the resolved URL
    needs; the secret itself is re-read from config here, exactly as the
    foreground ``download()`` does.

    The url is re-checked against the credential's own hosts before the token is
    attached. ``needs_*_auth`` and ``url`` are separate fields of a file on disk,
    so nothing structurally stops them from disagreeing — and a record that says
    "use the CivitAI token" against ``https://attacker.example`` would hand the
    user's bearer token to the attacker. The check costs nothing and makes that
    combination inert.
    """
    if state.needs_civitai_auth:
        headers = _civitai_headers() or {}
        if not _host_allowed(state.url, constants.CIVITAI_ALLOWED_HOSTS):
            headers.pop("Authorization", None)
        return headers
    if state.needs_hf_auth:
        if not _host_allowed(state.url, constants.HF_ALLOWED_HOSTS):
            return None
        return _hf_headers()
    return None


def _spawn_download_worker(state_file: pathlib.Path, log_file: pathlib.Path) -> int:
    """Detach the transfer worker and return its pid.

    stdin is /dev/null and stdout/stderr are *appended* to the download's log so
    a crashed worker leaves a trace. POSIX gets its own session (so the worker
    outlives the terminal and `download-cancel` can signal one process group);
    Windows gets CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP for the equivalent,
    plus CREATE_BREAKAWAY_FROM_JOB so a parent Job Object closing doesn't take
    the worker down with it (see :mod:`comfy_cli.detach`).
    """
    argv = [sys.executable, "-m", "comfy_cli", "model", "_download-worker", "--state", str(state_file)]

    logfh = open(log_file, "ab")
    try:
        proc = popen_detached(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=logfh,
            stderr=subprocess.STDOUT,
            close_fds=True,
        )
    finally:
        logfh.close()
    return proc.pid


def _submit_background_download(
    *,
    url: str,
    dest: pathlib.Path,
    downloader: str,
    needs_civitai_auth: bool,
    needs_hf_auth: bool,
) -> None:
    """Write the state file, detach the worker, and emit the submit envelope."""
    renderer = get_renderer()
    workspace = get_workspace()
    dest = pathlib.Path(dest).absolute()

    state = download_state.new(
        url=url,
        dest=str(dest),
        downloader=downloader,
        needs_civitai_auth=needs_civitai_auth,
        needs_hf_auth=needs_hf_auth,
    )

    # Retire finished records before adding one, so submitting downloads is what
    # bounds the state directory rather than something the user has to remember
    # to do. Purely bookkeeping: never let it fail a submit.
    with contextlib.suppress(Exception):
        download_state.prune(workspace)

    try:
        # The parent directory has to exist before the worker starts writing, and
        # creating it here means a permission problem surfaces synchronously.
        dest.parent.mkdir(parents=True, exist_ok=True)
        state_file = download_state.write(workspace, state)
        log_file = download_state.log_path(workspace, state.id)
    except OSError as e:
        renderer.error(
            code="download_state_unwritable",
            message=f"Could not create the background download state: {e}",
            hint=(
                f"check that {download_state.state_base(workspace).parent} is writable, set "
                f"{download_state.STATE_DIR_ENV} to a writable absolute directory, or run without --background"
            ),
        )
        raise typer.Exit(code=1) from e

    # Claim `dest` with a *held* lock. Taking an exclusive OS lock on the
    # destination's claim file is what decides ownership: the kernel serializes
    # it, exactly one of any number of simultaneous submitters gets it, and
    # there is no write-then-re-scan window for the losers to slip through. That
    # window is what the record-is-the-claim guard could only narrow — a re-scan
    # cannot see a record that has not landed yet, and nothing ordered a
    # competitor's `write` before our scan, so when we scanned first and lost the
    # `_claim_order` tie neither side withdrew and both streamed a full copy
    # (reproduced at 12 simultaneous submits; `started_at` is second-resolution,
    # so the tie that makes it likely is the common case rather than an exotic
    # one).
    #
    # We hold the lock only long enough to arbitrate and stamp our id into the
    # payload, then hand it to the worker, which re-takes it and holds it for the
    # whole transfer. The gap between our release and the worker's lock is the
    # *spawn gap*, and it is the one thing a bare lock cannot arbitrate — hence
    # the payload check in `_acquire_dest_claim`, which refuses a competitor
    # whose record is active and younger than the startup grace.
    #
    # The record is written *before* the claim, never after: the payload is only
    # a pointer, and a competitor reading it during the spawn gap must never find
    # it pointing at a record of ours that does not exist yet — it would read as
    # stale and be stolen out from under us.
    #
    # The claim lives in one host-global directory, not under `get_workspace()`
    # (comfy-cli#1095), so two invocations run from different workspaces at one
    # destination contend for the same lock. The advisory re-scan below is still
    # per-workspace; it only matters when the claim degraded.
    #
    # Which is why the advisory re-scan survives, and runs *first*, before the
    # claim. It is the only thing that sees a competitor holding no claim lock —
    # a record written by a version that predates this code, or a foreground run
    # degraded past its own claim (unusable claims directory, a filesystem that
    # cannot lock, or no record at all) — and running it before the claim is what keeps it from
    # undoing the claim: after the claim, the records of the submitters we just
    # beat are still on disk for the moment it takes them to withdraw, and a
    # winner that re-scanned then would withdraw against its own losers (every
    # submitter backing off, nothing downloading). It cannot deadlock the other
    # way either: withdrawal here is only ever against a strictly earlier
    # `_claim_order`, so the earliest record never withdraws.
    claim_file, _ = _take_dest_claim(state, dest)
    # None: the claims directory is unusable (a read-only state dir, or
    # something sitting where `claims/` should be). Bookkeeping must not turn a
    # download that used to work into an error, so that degrades to the advisory
    # guard above — which is exactly the behavior that shipped before this.

    try:
        pid = _spawn_download_worker(state_file, log_file)
    except OSError as e:
        state.status = "failed"
        state.error = f"could not start the background worker: {e}"
        with contextlib.suppress(OSError):
            download_state.write(workspace, state)
        if claim_file is not None:
            # No worker will ever come up to take the lock for this record, so
            # the payload we stamped names a download that will never run. It
            # would read stale to the next submitter anyway (the record is
            # `failed`), but blanking it now means the spawn-gap arbitration
            # never has to consider it at all.
            _clear_dest_claim(claim_file, state.id)
        renderer.error(
            code="download_worker_spawn_failed",
            message=f"Could not start the background download worker: {e}",
            hint="run without --background to download in the foreground",
        )
        raise typer.Exit(code=1) from e

    # Deliberately *not* writing the Popen pid back here. Only the worker
    # records its pid, together with its start time, so the two can never
    # disagree and a pid can never be trusted without its identity proof. The
    # window before the worker's first write is covered instead by
    # `reconcile`'s startup grace (a pidless `starting` record stays `starting`)
    # and by the cancel sentinel (a worker that comes up after `download-cancel`
    # sees the request and exits without downloading) — which also removes the
    # read/write race this write-back used to have with a fast worker.
    on_disk = download_state.read_path(state_file)
    if on_disk is not None:
        state = on_disk

    print(f"Downloading in the background: [cyan]{state.id}[/cyan] → {dest}")
    print(f"Track it with: [cyan]comfy model download-status {state.id}[/cyan]")
    renderer.emit(
        {
            "download_id": state.id,
            "pid": pid,
            "dest": str(dest),
            "total_bytes": state.total_bytes,
            "status": state.status,
        },
        command="model download",
        changed=True,
    )


def _source_kind(url: str) -> str:
    """Which host family a download came from, for telemetry: never the URL itself."""
    try:
        if _host_allowed(url, constants.HF_ALLOWED_HOSTS):
            return "huggingface"
        if _host_allowed(url, constants.CIVITAI_ALLOWED_HOSTS):
            return "civitai"
    except Exception:  # noqa: BLE001 — a malformed URL is just "other"
        pass
    return "other"


_KNOWN_DOWNLOADERS = frozenset({"httpx", "aria2"})


def _track_download_result(
    state: download_state.DownloadState,
    *,
    seconds: float | None,
    completed_bytes: int | None = None,
    reason: str | None = None,
    error_type: str | None = None,
) -> None:
    """Send ``model:download_finished`` once a background transfer reaches a terminal status.

    `model download --background` returns as soon as the worker is spawned, so its
    ``command_finished`` row says only that the submit worked; and
    ``download-status`` reports the status without telemetry seeing it. This event
    is where the transfer's result is recorded. Who sends it:

    - the worker, for ``completed`` and ``failed`` (including ``claim_lost``);
    - ``download-cancel``, for ``cancelled``. Cancel writes the sentinel and then
      SIGTERMs the worker, which usually dies before it could report, so the
      worker never reports a cancel and the cancel command always does: one
      event per cancel, whichever side wins the race.

    Not covered: a worker that dies on its own (``reconcile`` later marks it
    ``failed`` without telemetry), and a worker killed between the final rename
    and persisting ``completed``.

    Only the status, the host family, the downloader (from a fixed set), sizes,
    duration and an exception class name go out: never the URL, the destination
    or the error message (either can carry a path or a token). Telemetry must
    never change how a download ends, so any failure here is swallowed.
    """
    props: dict[str, Any] = {
        "status": state.status,
        "source": _source_kind(state.url),
        "downloader": state.downloader if state.downloader in _KNOWN_DOWNLOADERS else "other",
        "seconds": None if seconds is None else round(seconds, 3),
        "completed_bytes": state.completed_bytes if completed_bytes is None else completed_bytes,
        "total_bytes": state.total_bytes,
    }
    if reason is not None:
        props["reason"] = reason
    if error_type is not None:
        props["error_type"] = error_type
    with contextlib.suppress(Exception):
        tracking.track_event("model:download_finished", props)


@app.command("_download-worker", hidden=True)
def _download_worker(
    state_file: Annotated[str, typer.Option("--state", help="Path to the download state file.")],
):
    """Detached worker that performs the byte transfer for one background download.

    Hidden: agents address downloads through `comfy model download-status` /
    `downloads` / `download-cancel`, never by invoking this directly.
    """
    started = time.monotonic()
    path = pathlib.Path(state_file)
    state = download_state.read_path(path)
    if state is None:
        # The submitter always writes the state file before spawning us, so this
        # only happens if it was deleted underneath us. Nothing to do.
        raise typer.Exit(code=1)

    cancel_marker = download_state.cancel_marker_for(path)

    # The submitter stamped this destination's claim with our id and released
    # the lock; taking it back is our first act, and we hold it for the whole
    # transfer. Holding is what makes ownership true rather than inferred: while
    # we have it, no submitter can conclude we are gone from a record that reads
    # terminal (`download-cancel` writes `cancelled` even when `stop_worker`
    # fails) or from a state file it momentarily could not read. And if we are
    # SIGKILLed the kernel drops it, so the next submitter takes the destination
    # immediately — no reconcile, no grace wait, no sweeper.
    #
    # A short blocking window rather than a single attempt: a competing submitter
    # may hold the lock for the moment it takes to read and rewrite the payload,
    # and losing the destination to that would be a spurious refusal.
    #
    # Derived defensively, never carried in the record — the claim is addressed
    # by destination, not by download, through the same resolver the submitter
    # used (`download_state.claim_path`), so the two cannot disagree.
    # `state.dest` is read back off disk, so
    # `_dest_key` (`realpath`) is being handed untrusted text and can raise on a
    # shape the submitter's own `dest` never had. Bookkeeping must never be what
    # stops a transfer from recording its result, so a claim we cannot address is
    # a claim we proceed without.
    claim_file: pathlib.Path | None
    try:
        claim_file = download_state.claim_path(_dest_key(state.dest), path.parent)
    except (OSError, ValueError):
        claim_file = None

    claim_lock: download_state.ClaimLock | None = None
    claim_lost = False
    if claim_file is not None:
        try:
            claim_lock = download_state.lock_claim(claim_file, blocking_timeout=WORKER_CLAIM_LOCK_TIMEOUT_S)
        except OSError:
            # The filesystem cannot lock at all (the submitter will have warned
            # about it already). Degrade to the pre-lock behavior — transfer
            # anyway — rather than refuse a download over bookkeeping.
            claim_lock = None
        else:
            # Held by somebody else for the whole window, or stamped with a
            # different download's id while we were starting: either way the
            # destination is not ours and we must not write a byte of it.
            #
            # A claim with *no* payload is not that case and must not be treated
            # as one. Nobody can own a destination whose lock we are holding, so
            # an unstamped claim means only that nothing stamped it — the
            # submitter degraded past `write_payload` on a transient error, or a
            # sweep removed an unowned file and our own `O_CREAT` re-made it.
            # Refusing there would turn a recoverable submit-side hiccup into a
            # download that never runs. Stamp it and carry on.
            #
            # Nor is a payload naming a download that is no longer live. Payloads
            # are never blanked on release (and never swept on Windows), so a
            # long-dead id is a normal thing to find; only one still inside its
            # own spawn gap — the same test the submit side applies — is a
            # competitor. Anything else is adopted.
            payload = claim_lock.read_payload() if claim_lock is not None else None
            owner = payload.get("download_id") if payload is not None else None
            if owner is not None and owner != state.id and not _claim_owner_live(path, payload):
                # Adopting another download's finished claim. If that download
                # already produced the file, we started too late: writing now
                # would replace a file someone else just finished.
                owner = None if not _dest_exists(state.dest) else owner
            claim_lost = claim_lock is None or (owner is not None and owner != state.id)
            if claim_lock is not None and owner is None:
                with contextlib.suppress(OSError):
                    claim_lock.write_payload(state.id, state.dest, path.absolute())

    def release() -> None:
        nonlocal claim_lock
        if claim_lock is not None:
            claim_lock.release()
            claim_lock = None

    def cancelled() -> bool:
        return cancel_marker.exists()

    # `download-cancel` may have landed while we were still starting up — it
    # can't signal a process that has no pid on file yet, so the sentinel is how
    # it reaches us. Check before claiming the record, and never write a status
    # after one appears.
    if cancelled() or state.is_terminal:
        if not state.is_terminal:
            state.status = "cancelled"
            state.error = None
            with contextlib.suppress(OSError):
                download_state.write_path(path, state)
        # No telemetry here: a cancel is reported by `download-cancel` itself
        # (see `_track_download_result`).
        # This is the `download-cancel`-before-the-worker-starts path: cancel
        # itself never touches the claim, the worker boots, sees the sentinel and
        # releases it here on the way out.
        release()
        raise typer.Exit(code=0)

    if claim_lost:
        # We lost the destination during the spawn gap. Exit refused without
        # touching `dest`, and leave a terminal record behind exactly as the
        # submit-side withdraw path does: a `starting` record we abandon would
        # read as a live claim to `_active_download_for` and to `download-cancel`
        # and refuse every later submission until it aged out of the grace.
        release()
        state.status = "failed"
        state.error = "another download claimed this destination first"
        with contextlib.suppress(OSError):
            download_state.write_path(path, state)
        _track_download_result(state, seconds=time.monotonic() - started, reason="claim_lost")
        raise typer.Exit(code=1)

    result: dict[str, str] | None = None
    try:
        state.pid = os.getpid()
        state.pid_create_time = download_state.process_create_time(os.getpid())
        state.status = "downloading"
        download_state.write_path(path, state)

        last_write = 0.0

        def on_progress(completed: int, total: int | None) -> None:
            nonlocal last_write
            state.completed_bytes = completed
            if total is not None:
                state.total_bytes = total
            now = time.monotonic()
            if now - last_write < download_state.PROGRESS_THROTTLE_S:
                return
            last_write = now
            # Poll for cancellation on the same tick as the progress write, so a
            # cancelled download is never resurrected to `downloading` by a write
            # that raced it.
            if cancelled():
                raise DownloadCancelled()
            with contextlib.suppress(OSError):
                download_state.write_path(path, state)

        try:
            download_file(
                state.url,
                pathlib.Path(state.dest),
                _worker_headers(state),
                downloader=state.downloader,
                progress_callback=on_progress,
                # Tag the `.part` temp with this download's id so a cancel of a
                # sibling download targeting the same destination can't unlink the
                # temp this worker is streaming into. `download_file` refuses an
                # id outside the download-id grammar (a tampered record) rather
                # than let it steer the temp's path.
                part_tag=state.id,
            )
        except DownloadCancelled:
            state.status = "cancelled"
            state.error = None
            # Same split as `download_cancel`: only aria2 wrote to the destination, so
            # only aria2's leftovers are ours to delete. The httpx path raises this
            # from inside the transfer loop, before the rename, and unwinds through
            # `_download_file_httpx`'s own cleanup — the `.part` is already gone and
            # anything at `dest` predates this download.
            if state.downloader == "aria2":
                with contextlib.suppress(OSError):
                    pathlib.Path(state.dest).unlink(missing_ok=True)
            state.completed_bytes = 0
            with contextlib.suppress(OSError):
                download_state.write_path(path, state)
            raise typer.Exit(code=0) from None
        except BaseException as e:  # noqa: BLE001 — any failure must reach the state file
            state.status = "failed"
            state.error = _friendly_network_error(e) if isinstance(e, Exception) else f"{type(e).__name__}"
            with contextlib.suppress(OSError):
                download_state.write_path(path, state)
            result = {"error_type": type(e).__name__}
            raise typer.Exit(code=1) from None

        # A transfer that beat the cancel to the finish line stays `completed` and
        # keeps its file — `download-cancel` re-reads this record before deciding
        # what to delete, so both sides agree that a fully-downloaded model is not
        # something to throw away.
        state.status = "completed"
        state.error = None
        actual = pathlib.Path(state.dest)
        try:
            state.completed_bytes = actual.stat().st_size
        except OSError:
            pass
        if state.total_bytes is None:
            state.total_bytes = state.completed_bytes
        with contextlib.suppress(OSError):
            download_state.write_path(path, state)
        result = {}
    finally:
        release()
        # After `release()`: the terminal status is already on disk, and the
        # first event lazily starts the providers, which must not hold the
        # destination claim against an immediate resubmit.
        if result is not None:
            _track_download_result(state, seconds=time.monotonic() - started, **result)


def _render_download_rows(rows: list[dict]) -> None:
    """Human rendering shared by `download-status` and `downloads`.

    A no-op in JSON/NDJSON mode: `ui.display_table` writes to its own Rich
    console on stdout, which is reserved for the envelope, and a table prepended
    to the JSON would make the output unparseable for the agents this contract
    exists for. They get the same rows in `downloads` / the status payload.
    """
    if get_renderer().is_json():
        return

    def _size(value) -> str:
        if value is None:
            return "?"
        return f"{value / (1024 * 1024):.1f} MB"

    data = [
        (
            row["id"],
            row["status"],
            "—" if row["percent"] is None else f"{row['percent']:.1f}%",
            f"{_size(row['completed_bytes'])} / {_size(row['total_bytes'])}",
            f"{row['elapsed_seconds']:.1f}s",
            row["dest"],
        )
        for row in rows
    ]
    ui.display_table(data, ["ID", "Status", "%", "Bytes", "Elapsed", "Destination"])
    for row in rows:
        if row.get("error"):
            # The state file is written by a detached worker, so this string is
            # server-influenced text read back from disk — sanitize on the way out.
            print(f"[bold red]{row['id']}: {sanitize_markup(row['error'])}[/bold red]")


def _reconciled(state: download_state.DownloadState) -> tuple[download_state.DownloadState, bool]:
    """Reconcile ``state`` against reality, persisting a *status* correction.

    Only a status change is written back. Persisting the byte counts a reader
    derived would let a poll racing a live worker rewind the file to whatever
    this reader happened to load a moment earlier — the worker is the only
    writer of progress, and mid-flight its state file is normally the sole source
    of truth (the destination isn't written until the transfer completes; see
    :func:`download_state.reconcile` for the caveat).
    """
    fresh = download_state.reconcile(state)
    changed = fresh.status != state.status
    if changed:
        workspace = get_workspace()
        # Compare on write: `state` may have been loaded before its worker wrote
        # `completed` and exited, and reconciling that stale copy against the
        # now-dead pid says `failed`. Writing it would erase a finished download's
        # record. If the file moved on since we loaded it, its newer record is
        # the one to report, and the correction is not ours to persist.
        # A record that is gone or unreadable now is not rewritten either: that
        # would resurrect a record something else removed.
        try:
            current = download_state.read(workspace, state.id)
        except (OSError, ValueError):
            current = None
        if current is None:
            return fresh, changed
        if current.to_dict() != state.to_dict():
            fresh = download_state.reconcile(current)
            return fresh, fresh.status != state.status
        with contextlib.suppress(OSError, ValueError):
            download_state.write(workspace, fresh)
    return fresh, changed


def _dest_key(path: pathlib.Path | str) -> str:
    """The comparison key for "the same destination".

    ``realpath``, not ``abspath``: ComfyUI model directories are routinely
    symlinks (``models/loras`` pointing at ``/data/loras``) and get addressed
    both ways, and a lexical normalization leaves those two spellings unequal —
    so both submissions would pass and their transfers would land on the same
    inode. ``realpath`` resolves the symlinks that exist and normalizes the rest,
    which also covers a ``--relative-path`` carrying ``..`` (it is only
    ``expanduser``-ed, never passed through :func:`_reject_unsafe_component`).

    ``normcase`` folds case on Windows; on POSIX it is identity, so a
    case-insensitive macOS volume can still alias two spellings past this — the
    same residual ``local_filepath.exists()`` has.
    """
    return os.path.normcase(os.path.realpath(path))


def _claim_order(state: download_state.DownloadState) -> tuple[str, str]:
    """Total order over competing claims on one destination — advisory only.

    ``started_at`` is second-resolution so ties are common; ``id`` (12 random hex
    chars) breaks them, and because both racers compute the same order over the
    same two records they always agree on who won.

    It no longer decides a download of either kind. Ordering records can only
    rank the ones a racer happens to *see*, and a racer that scans before the
    other's record lands sees no competitor at all — so two runs could rank each
    other into a pair of winners. What decides now is the held claim lock
    (:func:`_acquire_dest_claim`), taken by the foreground path as well as by a
    background submit, where the kernel's arbitration is the order and nobody
    has to see anybody.

    This order survives for the readers that are still advisory and still want a
    deterministic pick: :func:`_active_download_for`'s winner-pick (one live
    claim reported out of several), and :func:`_enforce_claim`, which still runs
    first on both paths — it is what catches a competitor holding no claim lock
    at all (a record written by a version predating the claim, or a run
    degraded past it), and it is the only guard left when the claims directory
    is unusable or cannot be locked.
    """
    return (state.started_at or "", state.id)


def _active_download_for(
    dest: pathlib.Path,
    *,
    exclude_id: str | None = None,
) -> download_state.DownloadState | None:
    """The live download already targeting ``dest``, if any — of either kind.

    Foreground runs write records too (see :func:`_claim_foreground`), so this
    scan now covers foreground-vs-foreground and foreground-vs-background as well
    as the background-vs-background case it was written for. It does not
    distinguish them: a claim is a claim, and the caller words its refusal from
    the winner's ``kind``.

    Reconciles the *matching* records (persisting the correction), so a SIGKILLed
    worker's stale record demotes to ``failed`` here and never wedges the path.
    Records for other destinations are filtered out by ``dest`` first and never
    reconciled: :func:`_reconciled` persists a status correction, and running it
    over every record would make a plain ``comfy model download`` rewrite
    bookkeeping for unrelated downloads — off a stale ``list_all`` snapshot, so a
    worker that completed during the scan could have its ``completed`` record
    overwritten with ``failed``. Reconcile never rewrites ``dest``, so the
    unreconciled value is the right key to filter on.

    The predicate is deliberately "reconciled status is active", *not*
    :func:`download_state.worker_alive`: a just-submitted download sits in
    ``starting`` with no pid for up to :data:`download_state.STARTUP_GRACE_S`
    while its worker's interpreter boots, and ``worker_alive`` reports False for
    a pidless record — so gating on it would pass during exactly the
    near-simultaneous double-submit this guard exists to catch. Reconcile keeps
    both a within-grace ``starting`` record and a live worker blocking, while
    demoting a dead worker's record so it self-clears.

    ``exclude_id`` skips one record: :func:`_submit_background_download` re-runs
    this scan *after* writing its own claim and must not find itself.

    The scan is scoped to ``get_workspace()``'s state directory. Two invocations
    run against *different* workspaces but aimed at one file (a shared Comfy
    Desktop model library, or a ``--relative-path`` outside the workspace) do not
    see each other's records here. The claim lock is what refuses them: it lives
    in one host-global directory (comfy-cli#1095). This scan only stands alone
    when the claim degraded, and then the cross-workspace case is open again.
    """
    wanted = _dest_key(dest)
    winner: download_state.DownloadState | None = None
    try:
        for state in download_state.list_all(get_workspace()):
            if state.id == exclude_id:
                continue
            if _dest_key(state.dest) != wanted:
                continue
            fresh, _ = _reconciled(state)
            if fresh.status not in download_state.ACTIVE_STATUSES:
                continue
            if winner is None or _claim_order(fresh) < _claim_order(winner):
                winner = fresh
    except (OSError, ValueError):
        # The scan is advisory, so an unreadable state directory — or a corrupt
        # record that trips a lookup mid-loop — must degrade to the pre-guard
        # behavior rather than turn a working download into a traceback. This
        # runs on the foreground path too, which never read the state directory
        # before, so a single bad file must not break every download in the
        # workspace. Whole scan, not just `list_all`: the reconcile of a matching
        # record is just as much part of the advisory read.
        return None
    return winner


def _in_flight_failure(
    competitor: download_state.DownloadState,
    dest: pathlib.Path,
    workspace: pathlib.Path | None = None,
) -> typer.Exit:
    """The ``model_download_in_flight`` refusal, worded for the claim we hit.

    Both halves vary by ``kind``. A background download really can be cancelled
    with ``download-cancel``; a live *foreground* one cannot — that command now
    refuses it, because the recorded pid is a user CLI process sharing the
    terminal's foreground process group — so pointing at it would be advice that
    fails. Ctrl-C in the owning terminal is the honest instruction.

    ``workspace`` is the competitor's workspace when it is not ours
    (comfy-cli#1095). `download-status` and `download-cancel` look an id up in
    the selected workspace, so the hint has to select the competitor's.
    """
    kind = "foreground" if competitor.is_foreground else "background"
    if workspace is None:
        comfy = "comfy"
    elif download_state.state_override() is not None:
        # `--workspace` does not move the lookup while our own override is set,
        # so select the holder's state parent through the same variable.
        comfy = f'{download_state.STATE_DIR_ENV}="{workspace}" comfy'
    else:
        comfy = f'comfy --workspace "{workspace}"'
    stop = (
        "interrupt it with Ctrl-C in the terminal running it"
        if competitor.is_foreground
        else f"cancel it with `{comfy} model download-cancel {competitor.id}`"
    )
    details = {
        "path": str(dest),
        "download_id": competitor.id,
        "status": competitor.status,
        "kind": competitor.kind,
    }
    if workspace is not None:
        details["workspace"] = str(workspace)
    return _download_failure(
        code="model_download_in_flight",
        message=f"A {kind} download ({competitor.id}) is already writing to {dest}.",
        hint=f"track it with `{comfy} model download-status {competitor.id}`, or {stop}",
        details=details,
    )


def _holder_workspace(payload: dict | None) -> pathlib.Path | None:
    """The workspace a claim payload's record lives in, when it is not the selected one."""
    if payload is None:
        return None
    try:
        own = download_state.state_base(pathlib.Path(get_workspace()))
        record_file = download_state.claim_holder_state_file(payload, own)
    except (OSError, ValueError, KeyError):
        return None
    if record_file is None or record_file.parent == own:
        return None
    return record_file.parent.parent


def _dest_claim_path(dest: pathlib.Path) -> pathlib.Path | None:
    """Where ``dest``'s claim file lives, or None when claims are unavailable.

    In the host-global claims directory (:func:`download_state.claims_dir`),
    which every workspace shares, rather than next to the model file: it is
    owner-only, and a sidecar in `models/loras` would be something users (and
    `comfy model downloads`) trip over. Keyed by :func:`_dest_key`, the same
    canonical spelling `_active_download_for` compares on, so a symlink and its
    target hash to one claim.

    None rather than a raise when the directory cannot be made: claims are
    bookkeeping, and the caller degrades to the advisory guard.
    """
    try:
        state_dir = download_state.state_base(pathlib.Path(get_workspace()))
        key = _dest_key(dest)
    except (OSError, ValueError):
        return None
    try:
        return download_state.claim_path(key)
    except OSError as e:
        _report_shared_claims_unavailable(e)
    try:
        return download_state.claim_path(key, state_dir)
    except (OSError, ValueError):
        return None


_shared_claims_unavailable_reported = False


def _report_shared_claims_unavailable(exc: OSError) -> None:
    """Warn once per process that claims fell back to this workspace's directory.

    Downloads in this workspace still refuse each other; a download from another
    workspace into the same file is not seen (comfy-cli#1095).
    """
    global _shared_claims_unavailable_reported
    if _shared_claims_unavailable_reported:
        return
    _shared_claims_unavailable_reported = True
    logger.warning(
        "the shared download claims directory is unavailable (%s); using this workspace's own, "
        "which does not see downloads started from other workspaces. Set %s to an absolute, "
        "writable directory to share claims.",
        exc,
        download_state.CLAIMS_DIR_ENV,
    )


def _own_state_file(state: download_state.DownloadState) -> pathlib.Path | None:
    """The state file ``state`` was written to, for a claim payload to point at.

    None when it cannot be named. The payload is then written without a pointer,
    and a reader in this workspace still finds the record by id.
    """
    try:
        return download_state.state_path(get_workspace(), state.id).absolute()
    except (OSError, ValueError):
        return None


# What a claim holder lookup returns when the payload names a record it cannot
# resolve: a pointer that fails validation, or a state directory it cannot stat.
# Not "no record" (which reads as stale), because a download in another
# workspace may sit behind it. See :func:`_spawn_gap_holder`.
_UNRESOLVED_HOLDER: Any = object()


def _claim_holder(payload: dict | None, default_dir: pathlib.Path) -> tuple[Any, pathlib.Path | None]:
    """The record a claim payload names, unreconciled, and the file it came from.

    The record is a ``DownloadState``, None, or ``_UNRESOLVED_HOLDER``. None for
    no payload, a record that is not there, or one that will not parse; every
    reader has always treated those as stale. Never raises.
    """
    if payload is None:
        return None, None
    record_file = download_state.claim_holder_state_file(payload, default_dir)
    if record_file is None:
        return _UNRESOLVED_HOLDER, None
    try:
        return download_state.read_path_strict(record_file), record_file
    except FileNotFoundError:
        return None, record_file
    except (OSError, ValueError):
        # Unreadable is not gone (EACCES, EIO): it proves nothing about the holder.
        return _UNRESOLVED_HOLDER, record_file


def _payload_in_spawn_gap(payload: dict) -> bool:
    """Whether an unresolvable holder's payload was stamped within the startup grace.

    The payload's own ``created_at`` stands in for the record we could not read.
    Bounded by the same grace as :func:`_in_spawn_gap`, so an unresolvable claim
    can refuse a destination for a minute at most, never forever.
    """
    age = download_state.claim_payload_age_s(payload)
    return age is not None and 0.0 <= age < download_state.STARTUP_GRACE_S


def _holder_record_or_none(payload: dict | None) -> download_state.DownloadState | None:
    """The record a claim payload names, wherever it lives, or None. Never raises.

    Every caller is on a *refusal* path, where the record is only wanted to word
    a message, so a lookup that fails must not turn a clean refusal into a
    traceback. The payload may name a download in another workspace
    (comfy-cli#1095), and the refusal should still say what kind it is and how
    to stop it. Not reconciled, as before: wording a refusal rewrites nothing.
    """
    try:
        default_dir = download_state.state_base(pathlib.Path(get_workspace()))
        holder, _ = _claim_holder(payload, default_dir)
    except (OSError, ValueError):
        return None
    return None if holder is _UNRESOLVED_HOLDER else holder


def _spawn_gap_holder(holder_id: str, payload: dict | None = None) -> Any:
    """The record ``holder_id`` names, when it is a submit still inside its spawn gap.

    The one case a held lock cannot arbitrate on its own. Between a submitter's
    release and its worker taking the lock nobody holds it, so a competitor
    arriving in that window acquires cleanly and would otherwise steal a
    destination whose download is about to start.

    The payload is what closes it: a record that is still *active* after
    reconcile and younger than :data:`download_state.STARTUP_GRACE_S` is a submit
    whose worker has not come up yet, and the destination is its own. Anything
    else — no record, a record reconcile has demoted, a terminal one, or one too
    old for its worker to still be booting — is stale, and the caller takes the
    destination under the lock it already holds.

    Bounded by the grace on purpose. Past it, a download that is genuinely live
    holds the lock, so we would never have got here to ask; refusing on the
    payload alone would resurrect exactly the derived-ownership guess this design
    replaced. The residual is the same one the grace has always had: a submitter
    that dies between writing its record and spawning its worker wedges its
    destination for up to a minute.

    The record is found through the payload's state-file pointer, because the
    holder can be a submit in another workspace (comfy-cli#1095). A payload
    whose record cannot be resolved at all is judged on its own ``created_at``:
    inside the grace it returns ``_UNRESOLVED_HOLDER`` (refuse), after it None
    (stale). Reading it as stale outright would steal a destination from another
    workspace's submit whose worker has not come up yet.
    """
    if payload is None:
        payload = {"download_id": holder_id}
    try:
        default_dir = download_state.state_base(pathlib.Path(get_workspace()))
    except (OSError, ValueError):
        return None
    record, record_file = _claim_holder(payload, default_dir)
    if record is _UNRESOLVED_HOLDER:
        return _UNRESOLVED_HOLDER if _payload_in_spawn_gap(payload) else None
    if record is None:
        return None
    if record_file is not None and record_file.parent == default_dir:
        fresh, _ = _reconciled(record)
    else:
        # Another workspace's record is that workspace's to rewrite.
        fresh = download_state.reconcile(record)
    return fresh if _in_spawn_gap(fresh) else None


def _claim_owner_live(state_file: pathlib.Path, payload: dict) -> bool:
    """Whether the payload's owner, found in a claim a worker just locked, is a live competitor.

    The worker-side twin of :func:`_spawn_gap_holder`, with the same rules. A
    payload naming no state file is resolved next to the worker's own state
    file, because the worker is handed ``--state <file>`` and never re-resolves a
    workspace. The record is reconciled without persisting: the worker writes
    only its own record. A record that is not there, or will not parse, is not
    live; one that cannot be resolved at all is live while its payload is
    inside the startup grace.
    """
    record, _ = _claim_holder(payload, pathlib.Path(state_file).parent)
    if record is _UNRESOLVED_HOLDER:
        return _payload_in_spawn_gap(payload)
    if record is None:
        return False
    return _in_spawn_gap(download_state.reconcile(record))


def _dest_exists(dest: str) -> bool:
    """Whether a file is already at ``dest``. An unreadable path reads as absent."""
    try:
        return pathlib.Path(dest).exists()
    except (OSError, ValueError):
        return False


def _in_spawn_gap(fresh: download_state.DownloadState) -> bool:
    """True for an already-reconciled record whose worker may still be booting."""
    return (
        fresh.status in download_state.ACTIVE_STATUSES
        and download_state.elapsed_seconds(fresh) < download_state.STARTUP_GRACE_S
    )


# Statuses only a worker writes, as its last act before releasing the claim
# lock. A held lock over one of these is not that download still writing.
_HOLDER_FINISHED_STATUSES = frozenset({"completed", "failed"})


def _refuse_held_claim(
    state: download_state.DownloadState,
    dest: pathlib.Path,
    claim_file: pathlib.Path,
) -> typer.Exit:
    """Withdraw our record and word the refusal for a claim somebody is holding.

    No liveness judgment is made or needed: a held lock is the liveness proof.
    The payload is read *unlocked* here and purely to name the holder — it may be
    a rewrite in progress, and on Windows the holder's byte-range lock makes the
    read fail outright — so both the id and the record it resolves to are
    best-effort.

    A resolvable record gets the usual `model_download_in_flight` refusal. One we
    cannot resolve gets a distinct code rather than a `model_download_in_flight`
    missing the status/kind fields that code documents: quoting either would mean
    inventing it.

    So does one that reads `completed` or `failed`. The lock and the payload are
    independent — a worker writes its result before it lets go, and a sweep can
    hold the lock over a long-finished download's id — and those two statuses are
    only ever written by the worker as its last act, so "is already writing" would
    be false. `cancelled` is not in that set: `download-cancel` writes it even
    when it failed to stop the worker, and a held lock is that worker still
    writing.
    """
    payload = download_state.read_claim_payload(claim_file)
    holder_id = payload["download_id"] if payload is not None else None
    holder = _holder_record_or_none(payload)
    _withdraw_record(state, dest, holder_id)
    if holder is not None and holder.status not in _HOLDER_FINISHED_STATUSES:
        return _in_flight_failure(holder, dest, _holder_workspace(payload))
    named = f" ({holder_id})" if holder_id else ""
    return _download_failure(
        code="model_download_claim_contested",
        message=f"Another download{named} is holding the claim on {dest}.",
        hint="check `comfy model downloads`, then retry",
        details={"path": str(dest), "claim_file": str(claim_file), "download_id": holder_id},
    )


def _clear_dest_claim(claim_file: pathlib.Path, owner_id: str) -> None:
    """Blank the claim payload we stamped, when it is still ours. Never raises.

    Not an unlink: the claim file is where the lock lives, and unlinking one out
    from under a descriptor another process already opened is how two holders end
    up locking two different inodes for one destination (see
    :meth:`download_state.ClaimLock.release`). Blanking it under the lock is the
    same outcome for every reader — an empty claim resolves to nobody — with none
    of that risk.

    Silent on every failure. Clearing a claim is bookkeeping on an error path
    that is already reporting a real problem to the user.
    """
    try:
        lock = download_state.lock_claim(claim_file)
    except OSError:
        return
    if lock is None:
        return
    try:
        payload = lock.read_payload()
        if payload is not None and payload.get("download_id") == owner_id:
            lock.clear_payload()
    except OSError:
        pass
    finally:
        lock.release()


def _withdraw_record(state: download_state.DownloadState, dest: pathlib.Path, winner_id: str | None) -> None:
    """Take our own just-written record back off disk, having lost the claim.

    Same fallback as :func:`_enforce_claim`'s withdrawal: if the unlink fails,
    a terminal status is the next best thing, because the `starting` record we
    wrote would otherwise read as a live claim to `_active_download_for` and to
    `download-cancel` and refuse every later submission to this destination.
    """
    if download_state.delete(get_workspace(), state.id):
        return
    state.status = "failed"
    state.error = f"withdrew this claim; {winner_id or 'another download'} won {dest}"
    _persist_record(state)


# How long a freshly spawned worker retries the claim lock before concluding it
# lost the destination. Only a competitor *inspecting* the claim holds it while
# we start up, and that is a ~100 byte read and rewrite, so this covers process
# scheduling rather than any real work. A genuine owner holds it for its whole
# transfer, and waiting longer for that one would only delay a refusal.
WORKER_CLAIM_LOCK_TIMEOUT_S = 5.0

# How long a submit retries the claim lock before calling it held. Not zero:
# non-owners take the same lock — `prune`'s claim sweep at the head of every
# submit and every `comfy model downloads`, another submit reading the payload —
# and a submit that lands on one of those momentary holds must not be refused.
# Short, because a genuine owner holds it for the whole transfer and this is how
# long the refusal for that owner is delayed.
SUBMIT_CLAIM_LOCK_TIMEOUT_S = 1.0

# How many times a submit re-reads the claim after judging its holder unlocked.
# The judgment (a record read, reconcile, a psutil query) runs with the lock
# released, so a competitor can re-stamp the claim in between; each round is a
# fresh payload to judge. More rounds than this means the claim is churning, and
# that is a competitor to refuse to rather than a lock to keep fighting for.
SUBMIT_CLAIM_ROUNDS = 3

# The exclusive lock is what makes the claim decisive, and a filesystem that
# cannot take one (some network and container mounts, a kernel with no flock)
# refuses it outright rather than transiently. Told apart from a transient
# failure only to word the warning accurately: both degrade identically, because
# a download that used to work must not become an error over bookkeeping.
# Contention is *not* in here — `lock_claim` reports that by returning None.
_CLAIMS_UNSUPPORTED_ERRNOS = frozenset(
    getattr(errno, name) for name in ("ENOTSUP", "EOPNOTSUPP", "ENOLCK", "ENOSYS") if hasattr(errno, name)
)
# ERROR_INVALID_FUNCTION / ERROR_NOT_SUPPORTED — what Windows returns when the
# volume behind the handle does not implement byte-range locking.
_CLAIMS_UNSUPPORTED_WINERRORS = frozenset((1, 50))

_claims_degraded_reported = False


def _report_claim_degraded(exc: OSError, dest: pathlib.Path) -> None:
    """Warn once per process that destination claims are not atomic here.

    Once, because the alternative is a line per submit for a condition that is a
    property of the filesystem and will not change under a running CLI. It is a
    warning rather than a hard failure for the reason `_dest_claim_path` returns
    None rather than raising: claims are bookkeeping, and the advisory guard
    still catches every competitor it caught before this code existed.
    """
    global _claims_degraded_reported
    if _claims_degraded_reported:
        return
    _claims_degraded_reported = True
    unsupported = exc.errno in _CLAIMS_UNSUPPORTED_ERRNOS or (
        getattr(exc, "winerror", None) in _CLAIMS_UNSUPPORTED_WINERRORS
    )
    why = (
        "this filesystem does not support the exclusive lock they are held with"
        if unsupported
        else "the claim could not be locked"
    )
    logger.warning(
        "atomic destination claims are unavailable (%s: %s); falling back to the "
        "advisory in-flight scan for %s, which cannot arbitrate between simultaneous "
        "submissions",
        why,
        exc,
        dest,
    )


def _acquire_dest_claim(
    state: download_state.DownloadState,
    dest: pathlib.Path,
    claim_file: pathlib.Path,
    *,
    hold: bool = False,
) -> download_state.ClaimLock | None:
    """Take the claim lock on ``dest`` and stamp it, or withdraw and refuse.

    Returns when the destination is ours: None by default, or with ``hold`` the
    stamped lock itself, still held (None again if the claim degraded to the
    advisory guard). Otherwise it belongs to someone
    else: our own record comes back off disk (so we leave no phantom claim) and
    the caller gets the usual `model_download_in_flight` refusal.

    Three outcomes, and only the first two are collisions:

    * **The lock is held.** A live owner has it — that is the whole proof, and it
      is why a worker whose record says `cancelled` while the worker is still
      running no longer loses its destination. Refuse.
    * **We got the lock and the payload names a live, just-submitted download.**
      We won it during another submit's spawn gap, before its worker could take
      it. Refuse (:func:`_spawn_gap_holder`). That judgment is slow, so it runs
      with the lock released, and the payload is re-read under the lock before
      we stamp: if it changed meanwhile, the new id is judged afresh.
    * **We got the lock and the payload is anything else** — empty, unresolvable,
      naming a terminal or reconciled-dead record. Stale: stamp our id in and
      spawn. The steal itself happens under the lock in one step.

    We release before spawning rather than handing the descriptor to the worker:
    the worker re-takes the lock itself (with a short blocking window) and holds
    it for the transfer, which keeps ownership with the process actually writing
    the bytes even if this one exits first. ``hold`` is for the caller that *is*
    that process — a foreground download — and keeps the lock from the moment it
    is stamped, so there is no spawn gap at all.
    """
    judged_stale: str | None = None
    write_error: OSError | None = None
    held: download_state.ClaimLock | None = None
    for _ in range(SUBMIT_CLAIM_ROUNDS):
        try:
            lock = download_state.lock_claim(claim_file, blocking_timeout=SUBMIT_CLAIM_LOCK_TIMEOUT_S)
        except OSError as e:
            # Anything other than contention (a read-only state dir, a vanished
            # claims directory, a filesystem that cannot lock). Degrade to the
            # advisory guard, exactly as an unavailable claims directory does —
            # but say so first: the advisory guard re-scans rather than
            # arbitrates, so this silently gives up the atomicity this whole path
            # exists to provide, and a destination on such a filesystem can be
            # raced again.
            _report_claim_degraded(e, dest)
            _enforce_claim(state, dest)
            return

        if lock is None:
            raise _refuse_held_claim(state, dest, claim_file)

        try:
            payload = lock.read_payload()
            holder_id = payload.get("download_id") if payload is not None else None
            if holder_id is None or holder_id == state.id or holder_id == judged_stale:
                try:
                    lock.write_payload(state.id, str(dest), _own_state_file(state))
                except OSError as e:
                    write_error = e
                else:
                    if hold:
                        held = lock
                break
        finally:
            if held is None:
                lock.release()

        # A foreign id, judged with the lock released: the record read, reconcile
        # and psutil query behind `_spawn_gap_holder` are slow next to a payload
        # read, and a worker that legitimately owns this destination may be
        # waiting on the lock to start its transfer.
        holder = _spawn_gap_holder(holder_id, payload)
        if holder is _UNRESOLVED_HOLDER:
            # Stamped moments ago by a download whose record we cannot read. Not
            # ours to take, and not one we can describe beyond its id.
            raise _refuse_held_claim(state, dest, claim_file)
        if holder is not None:
            _withdraw_record(state, dest, holder.id)
            raise _in_flight_failure(holder, dest, _holder_workspace(payload))
        judged_stale = holder_id
    else:
        # The payload changed under us on every round: somebody keeps stamping
        # this claim. They are a competitor, not a stale owner.
        raise _refuse_held_claim(state, dest, claim_file)

    if write_error is not None:
        # The lock was ours but the payload would not go down (ENOSPC, EIO). A
        # lock we released without stamping decides nothing for the worker we
        # are about to spawn, so this is the same degradation as a filesystem
        # that cannot lock at all. After the release: `_enforce_claim` scans and
        # reconciles the whole state directory.
        _report_claim_degraded(write_error, dest)
        _enforce_claim(state, dest)
    return held


def _take_dest_claim(
    state: download_state.DownloadState,
    dest: pathlib.Path,
    *,
    hold: bool = False,
) -> tuple[pathlib.Path | None, download_state.ClaimLock | None]:
    """Advisory re-scan, then the claim lock — the one sequence both paths use.

    The order is the safety property, which is why it lives in one place: the
    re-scan runs *before* the claim (see :func:`_submit_background_download`
    for why it must not run after), and the record was written before either.
    Raises the caller's refusal when the destination belongs to someone else.

    Returns ``(claim_file, lock)``. ``claim_file`` is None when the claims
    directory is unusable and the caller is left with the advisory guard alone.
    ``lock`` is only ever non-None with ``hold``: the stamped claim, still
    locked, for a caller that moves the bytes itself (see
    :func:`_acquire_dest_claim`).
    """
    _enforce_claim(state, dest)
    claim_file = _dest_claim_path(dest)
    lock = None
    if claim_file is not None:
        lock = _acquire_dest_claim(state, dest, claim_file, hold=hold)
    return claim_file, lock


def _enforce_claim(state: download_state.DownloadState, dest: pathlib.Path) -> None:
    """Re-scan for a competing claim on ``dest`` and withdraw ours if we lost.

    The second half of claim-then-check, shared by both submit paths. The caller
    has already *written* ``state`` — that record is the claim — so this scan sees
    any competitor that also claimed ``dest``, which the pre-flight scan in
    :func:`download` structurally cannot: it runs before the claim exists, with
    the ``--background`` split and (for a Hugging Face url) a whole
    ``check_unauthorized`` round trip between it and the write.

    It is check-then-act and cannot be otherwise — hence the held claim lock
    that now decides both paths (:func:`_acquire_dest_claim`). This stays because
    it is the only thing that sees a competitor holding no claim lock: a record
    written by a version that predates the claim, or a run that degraded past it
    (an unusable claims directory, a filesystem that cannot lock). It is also
    the whole guard when *we* are the degraded one.

    Both racers run this over the same two records and rank them with the same
    :func:`_claim_order`, so they agree on the winner instead of both backing off
    — mutual refusal would wedge the destination and neither download would
    happen. The loser deletes its own record before raising, so it leaves no
    phantom claim behind.

    Raises the ``typer.Exit`` the caller should propagate; returns None when we
    won (or when there was no competitor at all).
    """
    competitor = _active_download_for(dest, exclude_id=state.id)
    if competitor is None or _claim_order(state) < _claim_order(competitor):
        return

    if not download_state.delete(get_workspace(), state.id):
        # The unlink failed (a read-only state directory, a permission change
        # under us). Withdrawing the claim is the whole point of this branch, so
        # falling back to a terminal status is the next best thing: a `failed`
        # record is inert to `_active_download_for` and to `download-cancel`,
        # where the `downloading` one we just wrote would read as a live claim and
        # refuse every later submission to this destination until something
        # reconciled it away.
        state.status = "failed"
        state.error = f"withdrew this claim; {competitor.id} won {dest}"
        _persist_record(state)
    raise _in_flight_failure(competitor, dest)


def _claim_foreground(url: str, dest: pathlib.Path, downloader: str) -> download_state.DownloadState | None:
    """Claim ``dest`` for a transfer about to run in *this* process.

    Before this existed the foreground path wrote no record at all, so it was
    invisible to every other invocation: a second foreground run — or a
    ``--background`` submit started during one — sailed past the destination scan
    and past ``exists()`` (the httpx downloader streams into a ``.part`` sibling,
    so nothing is at ``dest`` until the very end), and the two transfers
    interleaved into one file. With ``--downloader aria2`` they interleave
    literally, since aria2 writes straight to the destination.

    ``pid``/``pid_create_time`` are this CLI process's own, which is what makes
    the record self-clearing: a run that is SIGKILLed never reaches its ``finally``
    to write a terminal status, and :func:`download_state.reconcile` then demotes
    the record exactly as it does for a dead worker. Recording
    ``pid_create_time`` is not optional for that to work — without it
    :func:`download_state.is_worker_process` falls back to matching the *worker's*
    argv marker, which a foreground CLI process does not carry.

    Returns None when the claim could not be persisted, *or* when this process's
    start time could not be read. Both are deliberate degradations to the
    pre-claim behavior rather than failures: the state directory is bookkeeping,
    and an unwritable workspace must not turn a download that used to work into
    an error. (The ``--background`` path *does* fail there, because a detached
    worker has nowhere else to report from.)
    """
    # Absolute, as `_submit_background_download` also takes care to be. `dest` is
    # built from `workspace_manager.workspace_path`, which is not guaranteed
    # absolute, and this string is read back by *other* processes: `_dest_key`
    # resolves it with `realpath`, which anchors a relative path to the reader's
    # cwd, so a relative `dest` would key differently for a reader started
    # elsewhere and the two would not recognize each other's claim.
    # `download_cancel` reads it as a plain path too.
    dest = pathlib.Path(dest).absolute()
    # `_scrub_url`, not `url`: a foreground record is written for its *claim*, and
    # nothing ever reads this field back from one (only the detached worker needs
    # the real url, and it gets its own record). A resolved download url routinely
    # carries a credential — CivitAI links append `?token=`, presigned S3/SAS links
    # carry the signature in the query — so persisting it verbatim would drop a
    # secret into `<workspace>/.comfy-downloads/`, a directory inside the ComfyUI
    # checkout that nothing gitignores, for no reader's benefit.
    state = download_state.new(url=_scrub_url(url), dest=str(dest), downloader=downloader)
    state.kind = "foreground"
    state.status = "downloading"
    state.pid = os.getpid()
    state.pid_create_time = download_state.process_create_time(state.pid)
    if state.pid_create_time is None:
        # Without the start time this claim is unfalsifiable. `worker_alive` falls
        # back to bare pid liveness when `pid_create_time` is None, so once this
        # process exits and the OS recycles its number the record reads *live*
        # forever: `reconcile` never demotes it, every later download to this
        # destination is refused as `model_download_in_flight`, and
        # `download-cancel` refuses it as foreground — leaving hand-deletion of
        # the JSON as the only way out. A claim that cannot retract itself on
        # death is worse than no claim, so degrade to the pre-claim behavior
        # exactly as an unwritable state directory does.
        return None
    workspace = get_workspace()
    # Same bookkeeping as `_submit_background_download`: this path now leaves
    # claim files too, and a claim file is never unlinked on release, so only
    # `prune`'s sweep bounds `claims/` — a foreground-only workflow has to prune
    # as well, or nothing ever would. Never let it fail a download.
    with contextlib.suppress(Exception):
        download_state.prune(workspace)
    try:
        download_state.write(workspace, state)
    except (OSError, ValueError):
        return None
    return state


def _persist_record(state: download_state.DownloadState | None) -> bool:
    """Write a download record to disk. Never raises; returns whether it landed.

    Kind-agnostic, and named that way because it is: the foreground path uses it
    for both the progress writes and the terminal one, and the background
    arbitration path uses it in :func:`_withdraw_record`. The state directory is
    bookkeeping either way, and a download that is otherwise fine must not die
    because a record could not be updated.
    """
    if state is None:
        return False
    try:
        download_state.write(get_workspace(), state)
    except (OSError, ValueError):
        return False
    return True


def _foreground_progress(state: download_state.DownloadState) -> Callable[[int, int | None], None]:
    """A ``progress_callback`` that keeps a foreground claim's counters current.

    Chiefly for ``total_bytes``, which is what lets a foreground record survive a
    SIGKILL honestly. :func:`download_state.reconcile` resolves a dead ``downloading``
    record to ``completed`` only when ``total_bytes`` is known and the file on disk
    reached it; with no callback the field stayed None for the whole transfer, so a
    run killed in the window between the rename and the ``finally`` below left a
    *complete* model at ``dest`` under a record that read ``failed`` forever — and
    ``download-cancel`` then deleted that finished file as an aria2 partial.

    It also makes the record's progress real. ``comfy model downloads`` and
    ``download-status`` now list foreground downloads, and without this they would
    report 0 bytes and no percent for the entire transfer.

    Writes are throttled to :data:`download_state.PROGRESS_THROTTLE_S`, as the
    worker's are, with one exception: a newly-learned total is written
    immediately. It arrives once, before the first chunk, and it is the field
    that matters if this process is killed a moment later.
    """
    last_write = 0.0

    def on_progress(completed: int, total: int | None) -> None:
        nonlocal last_write
        state.completed_bytes = completed
        learned_total = total is not None and state.total_bytes != total
        if total is not None:
            state.total_bytes = total
        now = time.monotonic()
        if not learned_total and now - last_write < download_state.PROGRESS_THROTTLE_S:
            return
        last_write = now
        _persist_record(state)

    return on_progress


@app.command("download-status")
@tracking.track_command("model")
def download_status(
    _ctx: typer.Context,
    download_id: Annotated[str, typer.Argument(help="The download id returned by `download --background`.")],
):
    """Report the progress of one download, background or foreground."""
    renderer = get_renderer()
    state = download_state.read(get_workspace(), download_id)
    if state is None:
        renderer.error(
            code="download_not_found",
            message=f"No download with id {download_id!r}.",
            hint="list the known downloads with `comfy model downloads`",
            details={"id": download_id},
            command="model download-status",
        )
        raise typer.Exit(code=1)

    fresh, _ = _reconciled(state)
    payload = download_state.status_payload(fresh)
    _render_download_rows([payload])
    renderer.emit(payload, command="model download-status")


@app.command("downloads")
@tracking.track_command("model")
def downloads(_ctx: typer.Context):
    """List every download this workspace knows about, newest first.

    Covers both kinds: a plain `comfy model download` claims its destination the
    same way a `--background` one does, so it appears here too (`kind` tells them
    apart). That is what makes a second run refuse instead of racing into the
    same file.
    """
    renderer = get_renderer()
    workspace = get_workspace()
    # Trim before listing: this is the verb whose cost — and whose output — grows
    # with every record the directory has ever accumulated.
    with contextlib.suppress(Exception):
        download_state.prune(workspace)
    rows = [download_state.status_payload(_reconciled(s)[0]) for s in download_state.list_all(workspace)]
    if not rows:
        print("No downloads found.")
    else:
        _render_download_rows(rows)
    renderer.emit({"total": len(rows), "downloads": rows}, command="model downloads")


@app.command("download-cancel")
@tracking.track_command("model")
def download_cancel(
    _ctx: typer.Context,
    download_id: Annotated[str, typer.Argument(help="The download id returned by `download --background`.")],
):
    """Kill a background download's worker and remove its partial file.

    Background only, for a live download: a foreground record's pid is a user CLI
    process sharing its terminal's foreground process group, so the `killpg` this
    sends would take out the surrounding shell job. A live foreground download is
    refused with `model_download_foreground_cancel` and the instruction to Ctrl-C
    it in its own terminal; a *dead* one still sweeps here as usual.
    """
    renderer = get_renderer()
    workspace = get_workspace()
    state = download_state.read(workspace, download_id)
    if state is None:
        renderer.error(
            code="download_not_found",
            message=f"No download with id {download_id!r}.",
            hint="list the known downloads with `comfy model downloads`",
            details={"id": download_id},
            command="model download-cancel",
        )
        raise typer.Exit(code=1)

    # Reconcile before deciding there is anything to cancel: a worker SIGKILLed
    # after the last byte landed but before it could persist `completed` still
    # reads as `downloading`, and cancelling that would delete a finished model.
    # Only a *finished* transfer short-circuits — a dead worker that left a
    # partial behind is exactly what the user is trying to clean up, so it goes
    # through the normal cancel path below.
    if state.status not in download_state.TERMINAL_STATUSES:
        fresh = download_state.reconcile(state)
        if fresh.status == "completed":
            state = fresh
            with contextlib.suppress(OSError, ValueError):
                download_state.write(workspace, state)

    if state.status in download_state.TERMINAL_STATUSES:
        # Reaching a terminal status is not the same as having reclaimed the disk.
        # A SIGKILLed worker's *first* `download-status` poll persists reconcile's
        # `failed` verdict, and from then on this command short-circuits here — so
        # the only path that sweeps the `.part` file would never run, and multi-GB
        # of it would sit there with no command able to reclaim it (unlike the old
        # truncated file at `dest`, a `.part` is invisible to `model list` and
        # `model remove`). Sweep here too, but only once the worker is confirmed
        # gone: a `cancelled` record can have been written while its worker was
        # still running (that is what the "worker may still be running" error
        # says), and that worker would re-create whatever we removed — or worse,
        # find the temp it is streaming into deleted underneath it.
        reclaimed = 0
        if state.status != "completed" and not download_state.worker_alive(state):
            # Scope the sweep to this download's tagged temps (plus the legacy
            # untagged shape a pre-change binary left) so it can't reclaim a
            # sibling download's live temp.
            reclaimed = cleanup_partials(pathlib.Path(state.dest), tag=state.id)
            if reclaimed:
                state.completed_bytes = 0
                with contextlib.suppress(OSError, ValueError):
                    download_state.write(workspace, state)
        payload = download_state.status_payload(state)
        if reclaimed:
            print(f"Download {download_id} is already {state.status}; reclaimed its partial file.")
        else:
            print(f"Download {download_id} is already {state.status}; nothing to cancel.")
        renderer.emit(payload, command="model download-cancel", changed=bool(reclaimed))
        return

    # Refuse a *live* foreground download before anything is signalled — sentinel
    # included. Everything below this point assumes the recorded pid belongs to a
    # detached worker, which `_spawn_download_worker` gives its own session: that
    # is what makes `kill_worker`'s `os.killpg(os.getpgid(pid), ...)` safe, since
    # the worker is its own process-group leader and the group contains only it
    # and its children. A foreground record's pid is the *user's CLI process*,
    # which shares the terminal's foreground process group — so the same killpg
    # would take out the surrounding shell job (the pipeline, an enclosing
    # script), not just the transfer. There is no narrower signal to send from
    # here, so the honest answer is to tell the user where to press Ctrl-C.
    #
    # A *dead* foreground record still goes down the normal path below: the
    # partial file it left behind is exactly what the user is trying to reclaim,
    # and `stop_worker`/`kill_worker` are inert for a pid that no longer matches
    # its recorded start time.
    if state.is_foreground and download_state.worker_alive(state):
        renderer.error(
            code="model_download_foreground_cancel",
            message=f"Download {download_id} is running in the foreground of another terminal (pid {state.pid}).",
            hint="interrupt it with Ctrl-C in the terminal running it",
            details={"id": download_id, "pid": state.pid, "kind": state.kind, "dest": state.dest},
        )
        raise typer.Exit(code=1)

    # Sentinel first, then the signal. The sentinel is what a worker that is
    # still starting up (no pid on file yet) — or one that outlives SIGTERM —
    # will see, and once it exists the worker can only write `cancelled`.
    with contextlib.suppress(OSError, ValueError):
        download_state.request_cancel(download_state.cancel_path(workspace, download_id))

    # Re-read before signalling: a worker that was still starting up when we
    # first read has claimed its pid by now, and stopping the wrong (or no)
    # process is how a "cancelled" download keeps writing bytes.
    state = download_state.read(workspace, download_id) or state

    # Escalates to SIGKILL if the worker doesn't go quietly; nothing below may
    # touch the destination file until it is confirmed gone, or the worker would
    # simply re-create what we delete.
    stopped = download_state.stop_worker(state)

    # Re-read the worker's last word before touching the destination. Our copy
    # predates the kill and can still be missing the total the worker learned
    # from the response headers — and that total is the only thing that tells a
    # finished file from a partial one.
    state = download_state.read(workspace, download_id) or state
    # Whether this cancel is the one that ends the download. A worker that
    # finished or failed in the race already reported that; a foreground record
    # has no worker telemetry contract at all. `cancelled` here is the worker
    # acknowledging *this* invocation's sentinel (a record cancelled earlier
    # returned above), and the worker never reports a cancel, so it is ours.
    report_cancel = not state.is_foreground and state.status not in ("completed", "failed")

    removed = False
    partial = pathlib.Path(state.dest)
    size = None
    with contextlib.suppress(OSError):
        size = partial.stat().st_size

    finished = state.status == "completed" or (
        size is not None and state.total_bytes is not None and size >= state.total_bytes
    )
    if finished:
        # The bytes are all there. Keep the file and record what actually
        # happened rather than deleting a complete model out from under the user.
        state.status = "completed"
        state.error = None
        if size is not None:
            state.completed_bytes = size
    else:
        if stopped:
            # Only aria2 writes straight to the destination (it resumes from its
            # own control file), so only an unfinished *aria2* transfer leaves its
            # bytes here. The httpx path never writes through the destination, so
            # a file sitting at `dest` after an httpx cancel is either one that
            # predates this download — which `download_file` promises survives
            # either way — or a rename that just landed, e.g. an unknown-length
            # transfer (`total_bytes` is None, so the `finished` check above can't
            # see it) whose worker was killed between the rename and persisting
            # `completed`. Deleting it would destroy a complete model this command
            # never wrote.
            if size is not None and state.downloader == "aria2":
                with contextlib.suppress(OSError):
                    partial.unlink()
                    removed = True
            # The httpx downloader streams into a `.part` sibling and only renames
            # onto the destination once the transfer completes, so a worker killed
            # mid-flight leaves its gigabytes *there*, not at `dest`. Without this
            # sweep the cancel would report success and reclaim nothing — the exact
            # hand-cleanup this command exists to spare the user. Scope it to this
            # download's id so a sibling download to the same destination keeps its
            # own live temp.
            if cleanup_partials(partial, tag=state.id):
                removed = True
        state.status = "cancelled"
        state.error = None if stopped else "worker may still be running; partial file left in place"
        progress = state.completed_bytes
        if removed:
            state.completed_bytes = 0

    with contextlib.suppress(OSError, ValueError):
        download_state.write(workspace, state)

    if report_cancel and not finished:
        started_at = download_state._parse_iso(state.started_at)
        _track_download_result(
            state,
            seconds=(datetime.now(timezone.utc) - started_at).total_seconds() if started_at else None,
            completed_bytes=progress,
            reason="cancelled",
        )

    payload = download_state.status_payload(state)
    if finished:
        print(f"Download [cyan]{download_id}[/cyan] had already finished; kept {partial}.")
    else:
        print(f"Cancelled download [cyan]{download_id}[/cyan].")
    renderer.emit(payload, command="model download-cancel", changed=True)


@app.command(help="Remove one or more downloaded models by name or via interactive selection.")
@tracking.track_command("model")
def remove(
    ctx: typer.Context,
    relative_path: str = typer.Option(
        DEFAULT_COMFY_MODEL_PATH,
        help="The relative path from the current workspace where the models are stored.",
        show_default=True,
    ),
    model_names: list[str] | None = typer.Option(
        None,
        help="List of model filenames to delete, separated by spaces",
        show_default=False,
    ),
    confirm: bool = typer.Option(
        False,
        help="Confirm for deletion and skip the prompt",
        show_default=False,
    ),
):
    """Remove one or more downloaded models, either by specifying them directly or through an interactive selection."""
    model_dir = get_workspace() / relative_path
    if get_renderer().is_json():
        _remove_json(model_dir, model_names, confirm)
        return
    available_models = list_models(model_dir)

    if not available_models:
        typer.echo("No models found to remove.")
        return

    model_dir_resolved = model_dir.resolve()

    to_delete = []
    # Scenario #1: User provided model names to delete
    if model_names:
        # Validate and filter models to delete based on provided names
        missing_models = []
        for name in model_names:
            model_path = (model_dir / name).resolve()
            if not model_path.is_relative_to(model_dir_resolved):
                typer.echo(f"Invalid model path: {name}")
                continue
            if model_path.is_file():
                to_delete.append(model_path)
            else:
                missing_models.append(name)

        if missing_models:
            typer.echo("The following models were not found and cannot be removed: " + ", ".join(missing_models))
            if not to_delete:
                return  # Exit if no valid models were found

    # Scenario #2: User did not provide model names, prompt for selection
    else:
        rel_names = [str(model.relative_to(model_dir)) for model in available_models]
        selections = ui.prompt_multi_select("Select models to delete:", rel_names)
        if not selections:
            typer.echo("No models selected for deletion.")
            return
        to_delete = [model_dir / selection for selection in selections]

    # Confirm deletion
    if to_delete and (
        confirm or ui.prompt_confirm_action("Are you sure you want to delete the selected files?", False)
    ):
        for model_path in to_delete:
            model_path.unlink()
            typer.echo(f"Deleted: {model_path}")
    else:
        typer.echo("Deletion canceled.")


def _remove_json(model_dir: pathlib.Path, model_names: list[str] | None, confirm: bool) -> None:
    """`model remove` under `--json`: exactly one envelope on stdout, never a prompt.

    The pretty path prints plain text and asks questions; under `--json` stdout
    belongs to the envelope and nothing can answer a prompt. So the selection
    prompt and the confirmation prompt become refusals, every name is accounted
    for in `data`, and a call that deleted nothing exits 1 instead of 0, because
    an exit-0 call with no envelope reads as a successful delete to a caller
    that synthesizes success from the exit code.
    """
    renderer = get_renderer()
    command = "model remove"
    if not model_names:
        renderer.error(
            code="model_remove_needs_names",
            message="`model remove` needs --model-names when nothing can answer the selection prompt.",
            hint="list the files with `comfy --json model list`, then pass --model-names <path> --confirm",
            details={"model_dir": str(model_dir), "missing": ["--model-names"]},
            command=command,
        )
        raise typer.Exit(code=1)

    model_dir_resolved = model_dir.resolve()
    to_delete: list[tuple[str, pathlib.Path]] = []
    invalid: list[str] = []
    not_found: list[str] = []
    for name in model_names:
        model_path = (model_dir / name).resolve()
        if not model_path.is_relative_to(model_dir_resolved):
            invalid.append(name)
        elif model_path.is_file():
            to_delete.append((name, model_path))
        else:
            not_found.append(name)

    details = {"model_dir": str(model_dir), "not_found": not_found, "invalid": invalid}
    if not to_delete:
        renderer.error(
            code="model_remove_not_found",
            message="None of the named models is a file under the model directory; nothing was deleted.",
            hint="list the files with `comfy --json model list` and pass their `path` values",
            details=details,
            command=command,
        )
        raise typer.Exit(code=1)

    if not confirm:
        renderer.error(
            code="model_remove_needs_confirm",
            message="`model remove` needs --confirm when nothing can answer the confirmation prompt. "
            "Nothing was deleted.",
            hint="ask the person to approve deleting the files named, then pass --confirm",
            details={**details, "would_delete": [str(path) for _, path in to_delete], "missing": ["--confirm"]},
            command=command,
        )
        raise typer.Exit(code=1)

    deleted = []
    for _, model_path in to_delete:
        model_path.unlink()
        deleted.append(str(model_path))
    renderer.emit({**details, "deleted": deleted}, command="model remove", changed=True)


def list_models(path: pathlib.Path) -> list[pathlib.Path]:
    """List all model files recursively in the specified directory."""
    if not path.is_dir():
        return []
    return sorted(f for f in path.rglob("*") if f.is_file())


@app.command(
    "list",
    help="List local models on disk (files already downloaded into the current workspace). "
    "For backend/cloud discovery use `comfy model list-folders` / `list-folder`.",
)
@tracking.track_command("model")
def list_command(
    ctx: typer.Context,
    relative_path: str = typer.Option(
        DEFAULT_COMFY_MODEL_PATH,
        help="The relative path from the current workspace where the models are stored.",
        show_default=True,
    ),
):
    """Display a list of all models currently downloaded in a table format."""
    model_dir = get_workspace() / relative_path
    models = list_models(model_dir)

    renderer = get_renderer()
    if renderer.is_json():
        # `ui.display_table` writes to stdout, which belongs to the envelope here.
        rows = []
        for model in models:
            rel = model.relative_to(model_dir)
            rows.append(
                {
                    "name": model.name,
                    "path": rel.as_posix(),
                    "type": rel.parent.as_posix() if len(rel.parts) > 1 else "",
                    "size_bytes": model.stat().st_size,
                }
            )
        renderer.emit({"model_dir": str(model_dir), "models": rows}, command="model list")
        return

    if not models:
        typer.echo("No models found.")
        return

    # Prepare data for table display
    data = []
    for model in models:
        rel = model.relative_to(model_dir)
        model_type = str(rel.parent) if len(rel.parts) > 1 else ""
        data.append((model.name, model_type, f"{model.stat().st_size // 1024} KB"))
    column_names = ["Model Name", "Type", "Size"]
    ui.display_table(data, column_names)


# The `model` noun owns BOTH the local-filesystem ops defined above
# (download/remove/list) and the backend/cloud discovery leaves
# (list-folders/list-folder/search/show). The discovery leaves are implemented
# on `models_search_command.app`; surface them under `model` by borrowing
# their command registrations (same CommandInfo objects — no logic
# duplication). Done here rather than in `cmdline.py` so the `model` lazy
# subcommand entry there stays a plain `getattr(module, "app")` — it only
# needs to import this module to get the fully-merged tree.
# Mirror the deprecated alias built in `search.py`: carry BOTH the discovery
# leaves and any nested discovery sub-groups so `comfy model …` and the
# `comfy models …` alias stay in lockstep as the discovery tree grows (both
# are empty of sub-groups today). A group callback is deliberately NOT carried
# over here: on the alias it scopes to discovery-only leaves, but `model` also
# owns the local ops (download/remove/list), so mounting discovery's group
# setup on the whole noun would leak it onto those.
app.registered_commands.extend(models_search_command.app.registered_commands)
app.registered_groups.extend(models_search_command.app.registered_groups)
# `comfy model upload` (the Comfy Cloud model library) lives in its own module
# and is carried over the same way. It is not on the `comfy models` alias,
# which covers the discovery leaves only.
app.registered_commands.extend(models_upload_command.app.registered_commands)
