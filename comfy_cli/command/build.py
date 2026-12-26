"""``comfy build`` — package a local ComfyUI environment into a serverless build.

``init`` inspects a local ComfyUI install and writes a canonical authoring spec
covering the two local asset classes a build needs:

- **models** — walk the ``models/`` tree and hash every model file, producing
  ``{type, filename, sha256, sizeBytes}``. This closes the model-path resolution
  gap: a workflow only carries a bare model name (path stripped, no hash), but a
  build needs the placement folder, filename, and a content hash to fetch and
  verify the right file.
- **custom nodes** — walk ``custom_nodes/`` and record each node's most precise
  source: a git ``repository`` + commit ``gitRef`` (the builder fetches
  ``repo@ref``), else the ``id`` + ``registryVersion`` its ``pyproject.toml``
  declares (the builder fetches the published artifact). Nodes with neither are
  marked ``source: local`` — they must be uploaded as a blob.

Initialization runs entirely on the user's machine, including deterministic
content identities for private assets. It does not authenticate or contact the
Builder service.

Surface module (Typer + renderer) in the ``command/project.py`` style; the
scan/hash logic is kept in pure helpers so it stays unit-testable.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, NoReturn
from urllib.parse import urlsplit

import requests
import typer

from comfy_cli import tracking
from comfy_cli._safe_exec import BinaryNotFoundError, resolve_required_binary
from comfy_cli.caller import detect_caller, usage_source_for
from comfy_cli.command import build_quota
from comfy_cli.command.build_diff import (
    DefinitionDiff,
    diff_definitions,
    merge_definition,
    render_definition_diff,
    summarize_definition_diff,
)
from comfy_cli.command.build_digest_cache import ModelDigestCache
from comfy_cli.command.build_package import NodePackageError, package_node
from comfy_cli.command.build_paths import (
    SPEC_SUFFIXES,
    BuildPaths,
    BuildSpecNotFoundError,
    InstallOverrides,
    resolve_build_paths,
    resolve_local_path,
)
from comfy_cli.command.build_pull import UnsyncedDefinitionError, merge_pulled_spec
from comfy_cli.command.build_push import (
    SkippedSymlink,
    already_held_count,
    pending_uploads,
    prepare_push,
    public_node_identities,
    public_node_projection,
    spec_without_stale_source_uris,
    unresolved_models,
    upload_assets,
)
from comfy_cli.command.build_spec import (
    SPEC_SCHEMA,
    BuildSpecInvalidError,
    BuildSpecWriteError,
    read_build_spec,
    write_build_spec,
)
from comfy_cli.command.build_targets import (
    TARGET_FORM,
    BuildTarget,
    BuildTargetInvalidError,
    catalog_choices,
    parse_build_targets,
)
from comfy_cli.command.build_upload_progress import UploadProgressReporter, plan_line
from comfy_cli.command.build_validation import (
    _go_trim,
    lookup_public_model_sources,
    model_label,
    project_wire_definition,
    validate_kept_links,
    validate_local_build_spec,
)
from comfy_cli.command.pack_scan import read_pyproject
from comfy_cli.constants import SUPPORTED_PT_EXTENSIONS
from comfy_cli.http import USAGE_SOURCE_HEADERS
from comfy_cli.interaction import confirm, require_option
from comfy_cli.listing_cursor import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    SEARCH_MAX_PAGES,
    SEARCH_PAGE_SIZE,
    Collected,
    CursorInvalidError,
    Position,
    collect,
    decode_cursor,
    namespaced,
    strip_namespace,
)
from comfy_cli.output import get_renderer
from comfy_cli.output.sanitize import sanitize_markup
from comfy_cli.registry.api import sanitize_error_body
from comfy_cli.utils import parse_rfc3339

if TYPE_CHECKING:
    from comfy_cli.builder_api import BuilderClient

__all__ = ("project_wire_definition", "resolve_local_path")

app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Package a local ComfyUI environment into a serverless build. "
        "[Limited beta] — builder access is granted per account; commands that reach the "
        "builder return a 'not enabled yet' message until your account is enabled."
    ),
)

release_app = typer.Typer(
    no_args_is_help=True,
    help="Inspect and cut Build releases.",
)
app.add_typer(release_app, name="release")

refs_app = typer.Typer(
    no_args_is_help=True,
    help="Inspect the Builder's reference catalogs.",
)
app.add_typer(refs_app, name="refs")

blob_app = typer.Typer(no_args_is_help=True, help="Workspace private blobs (uploaded models / nodes).")
app.add_typer(blob_app, name="blob", hidden=True)

# Bumped only on a breaking change to the emitted definition shape (see the
# machine-output contract note in comfy_cli/output/renderer.py).
DEFINITION_SCHEMA = "distribution-definition/0"

# Bound each git call so a wedged repo (network remote, lock contention) can't
# stall the whole scan.
_GIT_TIMEOUT = 10


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file through SHA-256 in fixed-size chunks so multi-GB models
    aren't loaded fully into memory. SHA-256 (not blake3) because the builder
    is SHA-256 end-to-end: it re-verifies this exact digest at build time."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_model_files(models_root: Path) -> Iterator[tuple[Path, str, str]]:
    """Yield ``(abs_path, model_type, filename)`` for model files under
    ``models_root``.

    - **Follows symlinks.** ComfyUI model dirs are routinely symlinked to
      external storage (``models/loras`` → a shared drive), so a
      symlink-skipping walk would miss most real installs. Directory cycles are
      broken with a resolved-path visited set.
    - ``model_type`` is the POSIX directory path relative to ``models/`` (e.g.
      ``checkpoints``, ``ultralytics/bbox``) — exactly the builder's
      ``Model.type`` placement target.
    - Files sitting directly in ``models/`` (no folder) and dotfiles are
      skipped; a build needs a placement folder.
    """
    visited: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(models_root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in visited:
            dirnames[:] = []  # cycle via symlink — don't recurse back in
            continue
        visited.add(real)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))

        model_type = Path(dirpath).relative_to(models_root).as_posix()
        if model_type == ".":
            continue  # bare models/ root: no placement folder to build into

        for name in sorted(filenames):
            if name.startswith("."):
                continue
            if not name.lower().endswith(SUPPORTED_PT_EXTENSIONS):
                continue
            yield Path(dirpath) / name, model_type, name


def scan_models(models_root: Path) -> list[dict]:
    """Walk ``models_root`` and return one definition entry per model file,
    sorted by ``type`` then ``filename`` for stable, diffable output."""
    root = models_root.resolve()
    models: list[dict] = []
    for path, model_type, filename in _iter_model_files(root):
        models.append(
            {
                "type": model_type,
                "filename": filename,
                "localPath": path.relative_to(root).as_posix(),
                "sha256": _sha256_file(path),
                "sizeBytes": path.stat().st_size,
                # POC: every scanned file is a local blob candidate. The create
                # step decides sourceUri (public catalog match) vs blobId
                # (private upload) per entry.
                "source": "local",
            }
        )
    return models


def _git_output(repo_path: Path, *args: str) -> str | None:
    """Return stripped stdout of ``git -C <repo_path> <args>``, or None on any
    failure (git absent, non-zero exit, timeout, empty output). Never raises —
    a node that can't answer git just falls back to ``source: local``."""
    try:
        git_bin = resolve_required_binary("git")
    except BinaryNotFoundError:
        return None
    try:
        result = subprocess.run(
            [git_bin, "-C", str(repo_path), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


# What the two consumers of a pin accept. The builder rejects a registryVersion
# that is not a package version (definition.go), and a node id is a slug: reading
# either straight out of a pyproject and sending it on lets a pack put arbitrary
# text into a registry URL and into the definition.
_REGISTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_REGISTRY_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_REPOSITORY_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]{0,99}$")
_GITHUB_SCP_RE = re.compile(r"^git@github\.com:(?P<path>.+)$", re.IGNORECASE)


def _read_registry_pin(node_dir: Path) -> tuple[str, str] | None:
    """Return the ``(id, version)`` a pack's ``pyproject.toml`` CLAIMS, or None.

    A pack installed by ``comfy node install`` comes from the Comfy Registry as an
    archive, so it has no git history at all — but its ``pyproject.toml`` still
    carries the two fields that name a published version: ``project.name`` is the
    registry node id and ``project.version`` its package version.

    This is the pack's own claim about itself, not evidence: the file is written by
    whoever wrote the pack, so a pin from here is unverified until the registry is
    asked (see :func:`verify_registry_pins`). Silent on every failure — absent,
    unreadable, malformed, missing either field, or a value neither the registry
    nor the builder would accept — because a pack that cannot answer simply has no
    registry pin, and the scan must not die on one bad neighbour."""
    path = node_dir / "pyproject.toml"
    # Guarded rather than caught: the shared parser reports an absent file to the
    # user, and most packs in a scan do not have one.
    if not path.is_file():
        return None
    try:
        # The repo's one pack-pyproject parser, which also resolves a PEP 621
        # `dynamic = ["version"]`. Muted: it writes advice for someone publishing
        # a pack, which is noise when reading somebody else's install.
        with contextlib.redirect_stderr(io.StringIO()):
            config = read_pyproject(str(path))
    except Exception:
        return None
    if config is None:
        return None
    node_id, version = config.project.name, config.project.version
    if not isinstance(node_id, str) or not isinstance(version, str):
        return None
    node_id, version = node_id.strip(), version.strip()
    if not _REGISTRY_ID_RE.match(node_id) or not _REGISTRY_VERSION_RE.match(version):
        return None
    return node_id, version


def _canonical_github_repository(origin: str) -> str | None:
    """Canonicalize supported GitHub origins and enforce the builder contract."""
    raw = origin.strip()
    scp_match = _GITHUB_SCP_RE.fullmatch(raw)
    if scp_match is not None:
        candidate = f"https://github.com/{scp_match.group('path')}"
    else:
        try:
            parsed_origin = urlsplit(raw)
            origin_port = parsed_origin.port
        except ValueError:
            return None
        if parsed_origin.scheme == "ssh":
            if (
                parsed_origin.hostname != "github.com"
                or parsed_origin.username != "git"
                or parsed_origin.password is not None
                or origin_port is not None
                or parsed_origin.query
                or parsed_origin.fragment
            ):
                return None
            candidate = f"https://github.com{parsed_origin.path}"
        else:
            candidate = raw

    try:
        repository = urlsplit(candidate)
        port = repository.port
    except ValueError:
        return None
    if (
        repository.scheme != "https"
        or repository.hostname != "github.com"
        or repository.username is not None
        or repository.password is not None
        or port is not None
        or repository.query
        or repository.fragment
    ):
        return None

    segments = repository.path.strip("/").split("/")
    if len(segments) != 2:
        return None
    segments[1] = segments[1].removesuffix(".git")
    if any(not _REPOSITORY_SEGMENT_RE.fullmatch(segment) or ".." in segment for segment in segments):
        return None
    return f"https://github.com/{segments[0]}/{segments[1]}"


def _identify_node(node_dir: Path) -> dict:
    """One definition entry for one pack, naming the single source it has."""
    origin = git_ref = None
    if (node_dir / ".git").exists():
        origin = _git_output(node_dir, "remote", "get-url", "origin")
        git_ref = _git_output(node_dir, "rev-parse", "HEAD")
    repository = _canonical_github_repository(origin) if origin else None
    # A repo@ref reconstructs an exact commit, so it wins where both exist.
    if repository and git_ref:
        return {"name": node_dir.name, "repository": repository, "gitRef": git_ref, "source": "git"}
    pin = _read_registry_pin(node_dir)
    if pin:
        # The builder takes exactly one source, so a half-git checkout keeps none
        # of its git fields: an origin without a resolvable HEAD is not fetchable.
        return {"name": node_dir.name, "id": pin[0], "registryVersion": pin[1], "source": "registry"}
    return {"name": node_dir.name, "repository": None, "gitRef": None, "source": "local"}


_SKIPPED_SYMLINK_PREVIEW = 5


def _warn_skipped_symlinks(renderer, skipped: Sequence[SkippedSymlink]) -> list[dict]:
    """Announce symlinks packaging left out, and return them as payload rows.

    Node archives deliberately exclude symlinks, so a node that vendors its
    dependencies through one packages to a near-empty archive. That archive's
    digest becomes the node's ``localDigest`` in a spec the user commits, so
    staying silent ships a release whose first symptom is an ImportError inside
    a container, arbitrarily far from the symlink that caused it.

    Every command that recomputes a node's ``localDigest`` renders its skips
    through here — `init`, `update`, `push`, `pull` and `status` — so they
    cannot drift into describing the same omission differently. The first four
    also carry the returned rows in their payload, including on a `--dry-run`
    that writes nothing; `status` recomputes but exposes no definition to point
    into, so for it the stderr warning is the whole report.
    """
    if not skipped:
        return []
    listed = ", ".join(f"{item.local_path}: {item.member}" for item in skipped[:_SKIPPED_SYMLINK_PREVIEW])
    if len(skipped) > _SKIPPED_SYMLINK_PREVIEW:
        listed += f", and {len(skipped) - _SKIPPED_SYMLINK_PREVIEW} more"
    plural = "s" if len(skipped) > 1 else ""
    renderer.warn(
        f"packaging excluded {len(skipped)} symlink{plural} from the custom nodes: {listed}",
        hint="a symlinked dependency is never packaged; replace it with real files if the node needs it at runtime",
    )
    return [item.as_row() for item in skipped]


def _raise_node_package_error(renderer, error: NodePackageError) -> NoReturn:
    """The single rendering of a packaging failure, for every command that packages.

    ``details.path`` names the *node directory* the user has to fix. Each caller
    reporting its own path would make the same failure arrive as a node folder
    from `init` and as an unrelated spec YAML from `push`, under one error code.
    """
    renderer.error(
        code="build_spec_invalid",
        message=str(error),
        hint=(
            "packaging is all-or-nothing, so anything it cannot package fails the command rather than "
            "shipping a short archive; fix the named path, or move it out of the custom-nodes directory"
        ),
        details={"path": str(error.path)},
    )
    raise typer.Exit(code=1) from error


def _relocate_skipped_symlinks(skipped: Sequence[SkippedSymlink], definition: object) -> list[SkippedSymlink]:
    """Re-point rows at *definition*, dropping nodes it no longer carries.

    ``prepare_push`` numbers ``location`` against the **local** spec, which is
    the definition `push` and `init` go on to ship. `pull` ships the *server's*
    node order and omits any local node the server does not carry, so an
    un-relocated index would name a different node — or none at all. Dropping
    the unmatched rows is not merely tidiness: those nodes are being deleted
    from the spec by this pull, so their packaging is no longer the user's
    problem and warning about them would be noise.
    """
    entries = definition.get("customNodes") if isinstance(definition, dict) else None
    if not isinstance(entries, list):
        return []
    # Only `source: local` entries are candidates. Every row came from a local
    # node, and an unmatched server entry is deep-copied verbatim — so matching
    # on localPath alone would let a server-side path collision re-point a row
    # onto an unrelated node, the exact mislabelling this function prevents.
    #
    # Indexes are pooled per path and consumed one per row, not looked up: a
    # spec may legitimately point two nodes at one directory, and a plain dict
    # would keep only the last, collapsing both rows onto it. Rows left without
    # an index are nodes this pull removes, and are dropped.
    available: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        if isinstance(entry, dict) and isinstance(entry.get("localPath"), str) and entry.get("source") == "local":
            available.setdefault(entry["localPath"], []).append(index)
    relocated: list[SkippedSymlink] = []
    for item in skipped:
        indexes = available.get(item.local_path)
        if indexes:
            relocated.append(replace(item, location=f"definition.customNodes[{indexes.pop(0)}]"))
    return relocated


def scan_custom_nodes(
    custom_nodes_root: Path,
    *,
    on_skip: Callable[[SkippedSymlink], None] | None = None,
) -> list[dict]:
    """Return one definition entry per custom-node directory, sorted by name.

    Each top-level directory under ``custom_nodes/`` is one node, recorded as the
    most precise source the builder can rebuild it from:

    - a git checkout with a fetchable origin → ``repository`` + ``gitRef`` (HEAD),
      which pins an exact commit;
    - otherwise a published registry version → ``id`` + ``registryVersion`` read
      from its ``pyproject.toml``, which pins an exact artifact. This is the case
      for everything ``comfy node install`` writes, since it unpacks archives
      rather than cloning;
    - otherwise ``source: local`` — no upstream, so it must be uploaded as a blob.

    Returns an empty list when the folder is absent (a workflow may use no custom
    nodes)."""
    nodes: list[dict] = []
    if not custom_nodes_root.is_dir():
        return nodes
    root = custom_nodes_root.resolve()
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue  # single-file .py nodes aren't buildable units here
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        node = _identify_node(entry)
        local_path = entry.relative_to(root).as_posix()
        node["localPath"] = local_path
        if node["source"] == "local":
            package = package_node(entry)
            node["localDigest"], node["localSizeBytes"] = package.sha256, package.size_bytes
            if on_skip is not None:
                location = f"definition.customNodes[{len(nodes)}]"
                for member in package.skipped_symlinks:
                    on_skip(SkippedSymlink(location, local_path, member))
        nodes.append(node)
    return nodes


# Matches ComfyUI's `__version__ = "0.3.x"` in comfyui_version.py — the same
# marker comfy_cli/command/outdated.py reads.
_COMFY_VERSION_RE = re.compile(r"""^__version__\s*=\s*['"]([^'"\n]+)['"]""", re.MULTILINE)


def detect_comfy_version(root: Path) -> str | None:
    """Best-effort ComfyUI version for the definition's ``baseComfyVersion``.

    Prefers the packaged marker ``comfyui_version.py`` (the clean released
    version), then ``git describe``, then ``pyproject.toml``. Returns None when
    the root isn't a recognizable ComfyUI install — the builder can still fall
    back to its own default base in that case."""
    marker = root / "comfyui_version.py"
    try:
        m = _COMFY_VERSION_RE.search(marker.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    except (OSError, UnicodeDecodeError):
        pass
    described = _git_output(root, "describe", "--tags", "--always")
    if described:
        return described.lstrip("vV")
    try:
        for line in (root / "pyproject.toml").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("version") and "=" in stripped:
                return stripped.split("=", 1)[1].strip().strip("\"'")
    except (OSError, UnicodeDecodeError):
        pass
    return None


# A bare release number, as `comfyui_version.py` and `/system_stats` report it.
_BARE_RELEASE_RE = re.compile(r"^\d+(?:\.\d+)+$")


def as_comfy_git_ref(version: str) -> str:
    """Return ``version`` as a ref the builder can actually resolve.

    ``baseComfyVersion`` is resolved with ``git ls-remote`` against upstream
    ComfyUI, which tags its releases ``vX.Y.Z`` — but every source we detect the
    version from reports the bare number, so the value we recorded was guaranteed
    to miss, and a build was the first thing to say so. Only a bare release number
    is rewritten; a branch, a commit sha, a describe string or an
    already-prefixed tag is left exactly as given."""
    v = version.strip()
    return "v" + v if _BARE_RELEASE_RE.match(v) else v


# ComfyUI's default local address; the running server reports its version at
# /system_stats even when the code dir has no version marker (split layouts).
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"


def detect_comfy_version_from_server(base_url: str) -> str | None:
    """Ask a running ComfyUI for its version via GET /system_stats. This is the
    fallback that covers split/Desktop layouts where the version isn't on disk
    at the data root. Returns None if no server answers (fast-fail) or the field
    is absent."""
    try:
        resp = requests.get(base_url.rstrip("/") + "/system_stats", headers=USAGE_SOURCE_HEADERS, timeout=2)
        resp.raise_for_status()
        version = resp.json().get("system", {}).get("comfyui_version")
    except (requests.RequestException, ValueError):
        return None
    return version or None


def build_definition(
    models: list[dict],
    custom_nodes: list[dict],
    base_comfy_version: str | None = None,
    pip_dependencies: str | None = None,
    environment: dict | None = None,
) -> dict:
    """Assemble the builder-ready definition from scanned models + nodes.
    Environment fields (baseComfyVersion / pipDependencies / environment) are
    included only when captured (omitted → builder falls back to its default)."""
    definition = {"schema": DEFINITION_SCHEMA, "models": models, "customNodes": custom_nodes}
    if base_comfy_version:
        definition["baseComfyVersion"] = base_comfy_version
    if pip_dependencies:
        definition["pipDependencies"] = pip_dependencies
    if environment:
        definition["environment"] = environment
    return definition


def _venv_pythons(venv_dir: Path) -> tuple[Path, ...]:
    """Both layouts' Python executable inside a venv dir, host's own first.

    A venv's layout is fixed by the platform that CREATED it, not by the one
    reading it, and the two are not always the same machine: under WSL a
    Windows ComfyUI install's venv is a ``Scripts/python.exe`` sitting on a
    POSIX host, which WSL still executes through interop. Probing only the
    host's layout is what made ``--python`` mandatory for that case. The host's
    own layout is returned first so a native venv wins if a tree somehow holds
    both."""
    posix = venv_dir / "bin" / "python"
    windows = venv_dir / "Scripts" / "python.exe"
    return (windows, posix) if os.name == "nt" else (posix, windows)


def find_comfy_python(comfy_root: Path | None, explicit: str | None) -> Path | None:
    """Locate the ComfyUI environment's Python for a `pip freeze`.

    ``--python`` wins. Otherwise only a venv co-located with the ComfyUI *code*
    root (``.venv``/``venv``) counts. We deliberately do NOT fall back to the
    CLI's own interpreter or an ambient ``VIRTUAL_ENV`` (as
    ``resolve_workspace_python`` does): freezing the wrong environment produces
    confidently-wrong provenance — the CLI's packages, not ComfyUI's — which is
    worse than none. Returns None when it can't be located (e.g. a data-only
    ComfyUI directory whose code lives elsewhere)."""
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None
    if comfy_root:
        for name in (".venv", "venv"):
            for py in _venv_pythons(comfy_root / name):
                if py.is_file():
                    return py
    return None


_TORCH_RE = re.compile(r"^torch==(\S+)", re.MULTILINE)


# userinfo in a direct-reference URL, e.g.
# `pkg @ git+https://x-access-token:ghp_xxx@github.com/org/private.git@sha`.
_URL_USERINFO_RE = re.compile(r"(?P<scheme>[a-zA-Z][\w+.-]*://)(?P<userinfo>[^/@\s]+)@")


def _redact_freeze_credentials(freeze: str) -> str:
    """Strip userinfo from any URL in a freeze.

    A freeze can carry direct references to private repositories, and pip writes
    those with whatever credential was used to install them. The definition is
    written to disk, POSTed to the builder, and often committed, so a token in it
    travels a long way from the machine that minted it."""
    return _URL_USERINFO_RE.sub(lambda m: m.group("scheme") + "***@", freeze)


def _freeze_env(python_exe: str) -> str | None:
    """`pip freeze` for a Python env, falling back to `uv pip freeze` when the
    env has no pip module (uv-created venvs, common for ComfyUI). Returns the
    requirements text, or None if both fail."""
    attempts = [[python_exe, "-m", "pip", "freeze"]]
    # Resolve uv the same way as git (absolute path + typed miss) rather than a
    # bare PATH name; skip the fallback only when uv is genuinely absent.
    try:
        attempts.append([resolve_required_binary("uv"), "pip", "freeze", "--python", python_exe])
    except BinaryNotFoundError:
        pass
    # PYTHONPATH would put whatever it points at into the freeze as an installed
    # package, so a caller with one set gets phantom pins the builder then tries
    # to resolve. The freeze must describe the target env and nothing else.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for cmd in attempts:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
        except (subprocess.SubprocessError, OSError):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return _redact_freeze_credentials(r.stdout)
    return None


def capture_pip_provenance(python_exe: str) -> dict | None:
    """Freeze ``python_exe``'s env and capture source-platform provenance.

    Returns ``{environment: {os, arch, pythonVersion, torch}, pipDependencies}``.
    ``pipDependencies`` is the freeze prefixed with a comment header naming the
    source platform, so the pins carry their own "captured on macOS/arm64,
    retarget for the build platform" context downstream — this is *evidence* for
    a resolver, not authoritative target pins (a Mac freeze can't run on
    Linux+CUDA as-is). Returns None if the freeze or platform probe fails."""
    reqs = _freeze_env(python_exe)
    if reqs is None:
        return None
    try:
        probe = subprocess.run(
            [
                python_exe,
                "-c",
                "import platform,json;print(json.dumps({'os':platform.system(),"
                "'arch':platform.machine(),'pythonVersion':platform.python_version()}))",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if probe.returncode != 0:
        return None
    try:
        env = json.loads(probe.stdout.strip())
    except json.JSONDecodeError:
        return None
    m = _TORCH_RE.search(reqs)
    env["torch"] = m.group(1) if m else None
    header = (
        f"# Captured by comfy-cli from the source environment: {env['os']}/{env['arch']}, "
        f"Python {env['pythonVersion']}" + (f", torch {env['torch']}" if env["torch"] else "") + ".\n"
        "# Resolved pins from where the workflow ran locally — a build for a different "
        "OS/GPU must retarget them.\n"
    )
    return {"environment": env, "pipDependencies": header + reqs}


# --- translating a scanned definition for the builder -------------------------
#
# The builder's definition schema (services/comfy-builder/definition/definition.go):
#   Model = { type, filename?, sourceUri? | blobId?, sha256? }  (exactly one source)
#   Node  = { name, repository? + gitRef? | registryVersion? | blobId? }
# The scan already emits type/filename/sha256/name/repository/gitRef under the same
# keys, so translating is a matter of dropping the scan-only fields (sizeBytes,
# source, top-level schema) rather than remapping them.


def snapshot_from_definition(definition: dict) -> dict:
    """Wrap a scanned definition as the snapshot envelope the builder reads.

    The builder's importer is the one place that knows what the Comfy Registry
    actually publishes, which curated base image a Python fits, and how a pin
    normalizes. It takes a Desktop export, and a scan collects the same facts
    under different names, so the scan is translated rather than that knowledge
    being reimplemented here and drifting from it.

    Models have no place in a snapshot and stay with the caller."""
    nodes = []
    for n in definition.get("customNodes", []):
        name = n.get("name") or ""
        if n.get("registryVersion"):
            nodes.append(
                {
                    "type": "cnr",
                    "id": n.get("id") or name,
                    "dirName": name,
                    "version": n["registryVersion"],
                    "enabled": True,
                }
            )
        elif n.get("repository"):
            node = {"type": "git", "id": name, "dirName": name, "url": n["repository"], "enabled": True}
            if n.get("gitRef"):
                node["commit"] = n["gitRef"]
            nodes.append(node)

    # A freeze is one pin per line; a snapshot is a name -> version map. Anything
    # that is not a plain `==` pin (a comment, a direct git reference, an extras
    # marker) has no place in that map, and the importer reports what it drops.
    pips: dict[str, str] = {}
    for line in (definition.get("pipDependencies") or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        pip_name, _, pip_version = line.partition("==")
        if pip_name.strip() and pip_version.strip():
            pips[pip_name.strip()] = pip_version.strip()

    environment = definition.get("environment") or {}
    return {
        "type": "comfyui-desktop-2-snapshot",
        "version": 2,
        "snapshots": [
            {
                "comfyui": {"baseTag": definition.get("baseComfyVersion") or ""},
                "customNodes": nodes,
                "pipPackages": pips,
                "pythonVersion": environment.get("pythonVersion") or "",
            }
        ],
    }


# Each entry is (report key, what it means to the reader). These name custom
# node packs the import left out; an empty snapshot import folds their lines
# into its one warning, and `_pack_lines` renders them.
_PACK_ADVISORIES = (
    ("notInRegistry", "pinned to something the Comfy Registry does not publish"),
    ("collidingNodes", "left out: another pack already claimed the folder they install into"),
    # The importer drops a pending pin, so the pack waits on a new import, not on the build.
    ("registryPending", "left out until the Comfy Registry finishes publishing them, so import again then"),
    ("unresolvedNodes", "named nothing the builder can install from"),
)
# Every other report key `report_advisories` renders from a list of names.
_OTHER_ADVISORIES = (
    ("unverifiedPins", "left unchecked because the registry did not answer"),
    ("skippedPins", "dropped: the build owns these packages"),
    ("unpinnablePins", "dropped: not a public PyPI release"),
    ("unresolvedClasses", "node classes nothing installable provides; the graph will not run without them"),
    ("uncheckedClasses", "node classes the registry never answered for, so the build may not carry them"),
    (
        "packsWithoutVersion",
        "packs the build fetches from their repository, because the registry publishes no version of them",
    ),
    ("collidingPacks", "packs the build leaves out, because another pack already claimed their install folder"),
)

# How many names an advisory line prints before it says how many it held back.
_ADVISORY_NAMES = 8


def _from_server(value) -> str:
    """Scrub one builder-supplied fragment. Class names and filenames travel to
    the builder from the workflow file and come back in the report, so a crafted
    file could otherwise forge terminal lines that read as the CLI's own."""
    return sanitize_error_body(str(value))


def _advisory_line(count: int, meaning: str, names: list[str]) -> str:
    """Count first, then the names, then how many names the line held back."""
    shown = names[:_ADVISORY_NAMES]
    held_back = f" (+{count - len(shown)} more)" if count > len(shown) else ""
    return f"{count} {meaning}: {', '.join(shown)}{held_back}"


def _unrenderable(key: str, value) -> str:
    """The builder sent a key this renderer knows, in a shape it cannot read.
    Say so: dropping it silently is how a partial import comes to look clean."""
    return f"the builder sent `{key}` as {type(value).__name__}, which this CLI cannot render; read it with --json"


def _best_suggestion(entry: dict, field: str) -> str:
    """The highest-scored suggestion's ``field``, or "" when none carries one.
    The catalog ranks what it thinks the workflow meant, so the reader gets the
    lead rather than the whole list."""
    ranked = [s for s in (entry.get("suggestions") or []) if isinstance(s, dict) and s.get(field)]
    if not ranked:
        return ""
    best = max(ranked, key=lambda s: s["score"] if isinstance(s.get("score"), int | float) else 0.0)
    return _from_server(best[field])


def _suggested_pack_lines(entries: list) -> list[str]:
    """`unknownClasses` is the detailed form of `unresolvedClasses`, which already
    prints the names. What it adds is the pack the registry came closest to, so
    that is all this renders, and only for the classes that carry one."""
    suggested = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pack = _best_suggestion(entry, "packId")
        if pack:
            suggested.append(f"{_from_server(entry.get('classType'))} (maybe {pack})")
    if not suggested:
        return []
    meaning = "node classes the registry could not attribute, with the closest pack it named"
    return [_advisory_line(len(suggested), meaning, suggested)]


def _model_lines(entries: list) -> list[str]:
    """A workflow import builds custom nodes and no models, because a workflow
    names a model without saying where it comes from. So every model the graph
    loads is still owed, and ``status`` shapes the wording rather than deciding
    whether a line exists: the shared catalog already holds a matched one, which
    needs only a source pointer, while the rest have to be found first."""
    held, owed = [], []
    for entry in entries:
        if not isinstance(entry, dict):
            owed.append(_from_server(entry))
            continue
        name = _from_server(entry.get("filename"))
        if entry.get("status") == "matched":
            held.append(name)
            continue
        lead = _best_suggestion(entry, "filename")
        owed.append(f"{name} (maybe {lead})" if lead else name)
    lines = []
    if held:
        meaning = (
            "models the shared catalog holds that this build does not carry, each needing a sourceUri in the "
            "definition before you cut"
        )
        lines.append(_advisory_line(len(held), meaning, held))
    if owed:
        meaning = "models the graph loads that nothing has a source for; `comfy build refs resolve` finds candidates"
        lines.append(_advisory_line(len(owed), meaning, owed))
    return lines


# Each entry is (report key, what turns its entries into lines).
_REPORT_ENTRY_ADVISORIES = (
    ("unknownClasses", _suggested_pack_lines),
    ("models", _model_lines),
)


def _table_lines(report: dict, table: tuple[tuple[str, str], ...]) -> tuple[list[str], int]:
    """The advisory line for each key of *table* the report fills, and how many
    names those lines carry."""
    lines, named = [], 0
    for key, meaning in table:
        entries = report.get(key)
        if not entries:
            continue
        # A scalar here would otherwise render one line per character.
        if not isinstance(entries, list | tuple):
            lines.append(_unrenderable(key, entries))
            continue
        names = [_from_server(e) for e in entries]
        lines.append(_advisory_line(len(names), meaning, names))
        named += len(names)
    return lines, named


def _pack_lines(report: dict) -> tuple[list[str], int]:
    """The advisory line for each `_PACK_ADVISORIES` key the report fills, and
    how many packs those lines name. The builder lists a disowned or pending
    Registry pin under ``unresolvedNodes`` too, so that line leaves those names
    out: each pack gets one cause."""
    unresolved = report.get("unresolvedNodes")
    if isinstance(unresolved, list | tuple):
        given = {
            _from_server(e)
            for other in ("notInRegistry", "registryPending")
            if isinstance(report.get(other), list | tuple)
            for e in report[other]
        }
        report = {**report, "unresolvedNodes": [e for e in unresolved if _from_server(e) not in given]}
    return _table_lines(report, _PACK_ADVISORIES)


def report_advisories(report: dict) -> list[str]:
    """One line per thing the importer could not carry, in reader's terms, other
    than the packs it left out: `_pack_lines` names those."""
    lines = []
    # Present and false is the finding; absent means the importer did not say.
    if report.get("pythonSatisfied") is False:
        lines.append(
            "no curated base image matches the scanned Python exactly; the build runs on the closest one, "
            "so a pin resolved against your Python may not resolve against the build's"
        )
    # The release the importer refused, so the empty version field has a reason.
    dropped = report.get("droppedComfyVersion")
    if dropped:
        lines.append(f"the ComfyUI release {str(dropped)!r} is not a ref the build can use, so none was set")
    if report.get("pinnedToLatest") is True:
        lines.append(
            "the importer pinned every pack the workflow named without a version to the registry's newest "
            "published one, so importing the same file later can build something different"
        )
    lines.extend(_table_lines(report, _OTHER_ADVISORIES)[0])
    for key, render in _REPORT_ENTRY_ADVISORIES:
        entries = report.get(key)
        if not entries:
            continue
        if not isinstance(entries, list | tuple):
            lines.append(_unrenderable(key, entries))
            continue
        lines.extend(render(entries))
    # A mapping of class name -> provider, so each name carries who serves it.
    partners = report.get("partnerClasses")
    if partners and not isinstance(partners, dict):
        lines.append(_unrenderable("partnerClasses", partners))
    elif partners:
        served = [f"{_from_server(cls)} ({_from_server(provider)})" for cls, provider in partners.items()]
        meaning = "node classes call a partner API rather than run from an installed pack"
        lines.append(_advisory_line(len(partners), meaning, served))
    return lines


_RESOLVE_BATCH = 32


def _chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def _model_filename(model: dict) -> str | None:
    """``definition.models[].filename`` is optional, so it is never indexed blindly."""
    value = model.get("filename")
    return value if isinstance(value, str) and value else None


def resolve_models_via_builder(models: list[dict], client) -> int:
    """Resolve each model's filename against the builder and, when a returned
    candidate's sha256 matches the local file's hash, annotate the model with
    that candidate's ``sourceUri`` (so ``push`` references it by URL instead of
    uploading it). Returns how many were resolved.

    Only a **hash-confirmed** public match is trusted: a filename alone is a weak
    key, and a renamed local fine-tune must never be mistaken for a public model.
    Candidates the provider didn't hash are left to upload (the safe default).
    The builder re-verifies the sha256 on fetch regardless, so this is an
    optimization to avoid needless uploads — not the integrity boundary."""
    names = sorted({name for name in map(_model_filename, models) if name is not None})
    if not names:
        return 0
    by_name: dict[str, list[dict]] = {}
    for batch in _chunks(names, _RESOLVE_BATCH):
        for res in client.resolve_models(batch):
            by_name[res.get("filename", "")] = res.get("candidates") or []

    resolved = 0
    for m in models:
        local = (m.get("sha256") or "").lower()
        filename = _model_filename(m)
        if not local or m.get("sourceUri") or filename is None:
            continue
        for cand in by_name.get(filename, []):
            uri = cand.get("sourceUri")
            if uri and (cand.get("sha256") or "").lower() == local:
                m["sourceUri"] = uri
                resolved += 1
                break
    return resolved


def _human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}TB"


def _render_models_table(renderer, models: list[dict], total_bytes: int) -> None:
    from rich.table import Table

    table = Table(title=f"{len(models)} models · {_human_size(total_bytes)}")
    table.add_column("type", style="cyan", no_wrap=True)
    table.add_column("filename", style="white")
    table.add_column("size", justify="right", style="green")
    table.add_column("sha256", style="dim")
    for m in models:
        table.add_row(m["type"], m["filename"], _human_size(m["sizeBytes"]), m["sha256"][:12] + "…")
    renderer.console().print(table)


def _render_nodes_table(renderer, nodes: list[dict]) -> None:
    from rich.table import Table

    local = sum(1 for n in nodes if n["source"] == "local")
    title = f"{len(nodes)} custom nodes"
    if local:
        title += f" · {local} need upload"
    table = Table(title=title)
    table.add_column("node", style="cyan", no_wrap=True)
    table.add_column("source", style="green")
    table.add_column("from", style="white")
    table.add_column("pinned to", style="dim")
    for n in nodes:
        # One row per node whatever its source, so a registry pin is as visible as
        # a git one rather than rendering as two dashes.
        if n.get("registryVersion"):
            origin, pin = n.get("id") or "—", n["registryVersion"]
        else:
            origin = n.get("repository") or "—"
            pin = (n["gitRef"][:12] + "…") if n.get("gitRef") else "—"
        table.add_row(n["name"], n["source"], origin, pin)
    renderer.console().print(table)


@dataclass(frozen=True, slots=True)
class ScanRequest:
    """What the shared scan needs beyond the renderer and the click context."""

    paths: BuildPaths
    comfy_version: str | None = None
    comfy_url: str | None = None


class ScanUnavailableError(Exception):
    """This directory cannot be scanned as a ComfyUI installation.

    Raised rather than rendered so the caller decides what it means: fatal for
    `init` and `update`, where a scan is the whole command, but only a skipped
    section for `status`, whose spec-vs-remote half needs no install.
    """

    def __init__(self, code: str, message: str, *, hint: str | None = None, details: dict | None = None) -> None:
        self.code = code
        self.hint = hint
        self.details = details or {}
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ScanResult:
    """One local scan. ``definition`` is the builder-ready document; the rest is
    what the payload reports about how that document was produced."""

    definition: dict
    environment: dict
    total_bytes: int
    skipped_symlinks: tuple[dict, ...] = ()


def _scan_install(renderer, ctx, request: ScanRequest, *, optional: bool = False) -> ScanResult:
    """Scan an installation into a ``definition`` — the path `init` and `update`
    share, so a rescan can never drift from the original scan.

    Every reason the scan cannot run raises :class:`ScanUnavailableError`, so a
    caller for which "no install here" is an ordinary answer can say so instead
    of exiting. ``optional=True`` marks such a caller: nothing prompts, and even
    the packaging failure that otherwise renders itself and exits is raised.
    """
    paths = request.paths
    if not paths.models_dir.is_dir():
        raise ScanUnavailableError(
            code="build_models_dir_missing",
            message=f"No models/ directory to scan at {paths.models_dir}.",
            details={"path": str(paths.models_dir)},
        )

    explicit_python = str(paths.python) if paths.python is not None else None
    python_exe = find_comfy_python(paths.install_root, explicit_python)
    if python_exe is None and not optional:
        selected_python = require_option(
            "--python",
            None,
            prompt_fn=lambda: typer.prompt("ComfyUI Python executable"),
            error_code="build_missing_input",
            ctx=ctx,
        )
        python_exe = find_comfy_python(paths.install_root, selected_python)
    if python_exe is None:
        raise ScanUnavailableError(
            code="build_missing_input",
            message=(
                f"No ComfyUI Python executable under {paths.install_root}."
                if optional
                else "The selected --python executable could not be resolved."
            ),
            hint="pass --python <path> pointing at the ComfyUI environment's Python executable",
            details={"missing": ["--python"], "path": explicit_python},
        )

    provenance = capture_pip_provenance(str(python_exe))
    if provenance is None:
        raise ScanUnavailableError(
            code="build_missing_input",
            message=f"Could not capture dependency provenance from {python_exe}.",
            hint="pass --python <path> pointing at a working ComfyUI environment",
            details={"missing": ["--python"], "path": str(python_exe)},
        )

    renderer.info(f"Scanning models in {paths.models_dir} …")
    models = scan_models(paths.models_dir)

    nodes: list[dict] = []
    reported_symlinks: list[dict] = []
    if paths.custom_nodes_dir.is_dir():
        renderer.info(f"Scanning custom nodes in {paths.custom_nodes_dir} …")
        skipped: list[SkippedSymlink] = []
        try:
            nodes = scan_custom_nodes(paths.custom_nodes_dir, on_skip=skipped.append)
        except NodePackageError as error:
            if optional:
                raise ScanUnavailableError(
                    code="build_spec_invalid", message=str(error), details={"path": str(error.path)}
                ) from error
            _raise_node_package_error(renderer, error)
        reported_symlinks = _warn_skipped_symlinks(renderer, skipped)

    # baseComfyVersion: explicit flag → version marker at the code root → a
    # running ComfyUI's /system_stats (covers split layouts with no on-disk marker).
    base_version = request.comfy_version or detect_comfy_version(paths.install_root)
    if not base_version:
        base_version = detect_comfy_version_from_server(request.comfy_url or DEFAULT_COMFY_URL)
    # Whatever named it, the definition records a ref the builder can resolve.
    if base_version:
        base_version = as_comfy_git_ref(base_version)

    return ScanResult(
        definition=build_definition(
            models,
            nodes,
            base_comfy_version=base_version,
            pip_dependencies=provenance["pipDependencies"],
            environment=provenance["environment"],
        ),
        environment=provenance["environment"],
        total_bytes=sum(m["sizeBytes"] for m in models),
        skipped_symlinks=tuple(reported_symlinks),
    )


def _require_scan(renderer, ctx, request: ScanRequest, *, no_install_hint: str | None = None) -> ScanResult:
    """Scan, or render the reason and exit — for the commands a scan IS.
    *no_install_hint* replaces the hint when there is no models/ folder at all."""
    try:
        return _scan_install(renderer, ctx, request)
    except ScanUnavailableError as error:
        hint = no_install_hint if error.code == "build_models_dir_missing" and no_install_hint else error.hint
        renderer.error(code=error.code, message=str(error), hint=hint, details=error.details)
        raise typer.Exit(code=1) from error


def _reject_scan_options(
    renderer,
    flag: str,
    *,
    models_dir: str | None,
    custom_nodes_dir: str | None,
    python: str | None,
    comfy_url: str | None,
) -> None:
    """Refuse an import ``flag`` alongside any option that only steers a scan.

    The two name different *sources* for the same ``definition``, so combining
    them has no meaning a precedence rule could rescue — silently picking one
    would write a spec nobody asked for. ``--comfy-version`` is deliberately
    absent: it overrides a value in the resulting definition rather than
    directing a scan, so it applies to either source.
    """
    conflicting = [
        option
        for option, value in (
            ("--models-dir", models_dir),
            ("--custom-nodes-dir", custom_nodes_dir),
            ("--python", python),
            ("--comfy-url", comfy_url),
        )
        if value
    ]
    if not conflicting:
        return
    joined = ", ".join(conflicting)
    renderer.error(
        code="build_missing_input",
        message=f"{flag} cannot be combined with {joined}: an imported definition is not a local scan.",
        hint=f"drop {joined} to import, or drop {flag} to scan the install",
        details={"conflict": [flag, *conflicting]},
    )
    raise typer.Exit(code=1)


def _with_build_origin(definition: dict) -> dict:
    """The definition a create sends, naming the client that made the build.

    The builder reports ``uiOrigin`` as ``ui_origin`` on its build analytics,
    so a build made here is told apart from one made in Platform or Desktop:
    ``comfy-cli`` at a terminal, ``comfy-cli/<agent>`` under an agent. The
    CLI made this build, so a create names it even when the spec was pulled
    from a build Desktop or Platform made. A custom ``COMFY_USER_AGENT``
    label gets the same credential scrub as ``caller_kind``."""
    caller = detect_caller()
    if not caller.agentic:
        return {**definition, "uiOrigin": usage_source_for(caller)}
    return {**definition, "uiOrigin": f"comfy-cli/{tracking._sanitize_caller_kind(caller.kind)}"}


def _reject_rival_import(renderer, from_snapshot: str | None, from_workflow: str | None) -> None:
    """Refuse ``--from-snapshot`` and ``--from-workflow`` together.

    Two sources for one ``definition``, and they disagree by construction: a
    snapshot records what was installed, a workflow only what a graph refers to.
    """
    if not (from_snapshot and from_workflow):
        return
    renderer.error(
        code="build_missing_input",
        message="--from-snapshot cannot be combined with --from-workflow: a spec takes its definition from one source.",
        hint="pass whichever one describes the environment you want",
        details={"conflict": ["--from-snapshot", "--from-workflow"]},
    )
    raise typer.Exit(code=1)


@dataclass(frozen=True, slots=True)
class ImportSource:
    """What differs between the two importable sources, and nothing else.

    A snapshot records what was *installed*; a workflow records only what a
    graph *refers to*. Everything after the resolve — advisories, the
    ``--comfy-version`` override, the merge, the diff, the write — is one path,
    so the two can never drift.
    """

    name: str
    flag: str
    label: str
    # Named `code` because it is passed straight to `renderer.error(code=...)`.
    code: str
    resolve: Callable[[BuilderClient, dict], dict]


_SNAPSHOT_SOURCE = ImportSource(
    name="snapshot",
    flag="--from-snapshot",
    label="ComfyUI Desktop snapshot",
    code="build_spec_invalid",
    resolve=lambda client, data: client.resolve_snapshot(as_snapshot_envelope(data)),
)
_WORKFLOW_SOURCE = ImportSource(
    name="workflow",
    flag="--from-workflow",
    label="ComfyUI workflow",
    code="build_workflow_invalid",
    resolve=lambda client, data: client.resolve_workflow(data),
)


@dataclass(frozen=True, slots=True)
class DefinitionImport:
    """One importer round-trip — the other way to obtain a ``definition``.

    ``advisories`` have already been rendered as warnings; they are carried here
    as well so a ``--json`` caller reads them out of the envelope rather than
    parsing stderr.
    """

    definition: dict
    advisories: list[str]
    path: Path
    source: ImportSource
    #: For a snapshot, why an empty import came out empty, read from the input.
    empty_reason: str | None = None


def _import_definition(renderer, source: ImportSource, value: str, *, comfy_version: str | None) -> DefinitionImport:
    """Resolve a snapshot or a workflow into a ``definition``, in one call.

    The builder's importer is the one place that knows what the Comfy Registry
    actually publishes, which curated base image a Python fits, and how a pin
    normalizes, so this path **requires** auth — unlike a plain scan, which is
    entirely local.

    Auth is checked **before** the file is opened. A signed-out caller has no
    route to a definition at all, so reading first would only be work thrown
    away, and it would make ``build_not_signed_in`` depend on whether the file
    happens to exist — two different failures for one cause.
    """
    client = _builder_client(renderer, None)
    path = Path(value).expanduser()
    hint = f"pass {source.flag} <path> naming a {source.label} JSON file"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        renderer.error(
            code=source.code,
            message=f"could not read the {source.label} at {path}: {error}",
            hint=hint,
            details={"path": str(path)},
        )
        raise typer.Exit(code=1) from error
    if not isinstance(data, dict):
        renderer.error(
            code=source.code,
            message=f"{path} is not a {source.label}: expected a JSON object.",
            hint=hint,
            details={"path": str(path)},
        )
        raise typer.Exit(code=1)

    imported = _builder_call(renderer, lambda: source.resolve(client, data))
    definition = imported.get("definition") if isinstance(imported, dict) else None
    if not isinstance(definition, dict):
        renderer.error(
            code="build_builder_error",
            message=f"the builder's importer returned no definition for this {source.name}.",
            details={"path": str(path)},
        )
        raise typer.Exit(code=1)

    # Advisories are warnings, never failures: the importer names what it could
    # not carry so it is visible now rather than inside a build. Every line goes
    # through `renderer.warn`, which writes to stderr in JSON mode, so stdout
    # still carries exactly one envelope.
    report = imported.get("report") if isinstance(imported.get("report"), dict) else {}
    others = report_advisories(report)
    # `--json` carries every line under `advisories`, the pack lines included.
    advisories = [*_pack_lines(report)[0], *others]
    empty_reason = _snapshot_empty_message(data, report) if _empty_snapshot(definition, source.name) else None
    # An empty import that listed packs gives their causes inside its one
    # warning, so stderr names each pack once.
    folded = empty_reason is not None and bool(_snapshot_packs(data))
    for line in others if folded else advisories:
        renderer.warn(line)
    if empty_reason is not None:
        renderer.warn(empty_reason)

    # `--comfy-version` overrides a value in the definition rather than steering
    # a scan, so it is honoured here too; ignoring it on this path would leave a
    # flag that reads as accepted and does nothing.
    if comfy_version:
        definition["baseComfyVersion"] = as_comfy_git_ref(comfy_version)
    return DefinitionImport(
        definition=definition, advisories=advisories, path=path, source=source, empty_reason=empty_reason
    )


#: Said wherever a spec has no ``baseComfyVersion``, which a release cut needs.
_COMFY_VERSION_MISSING = (
    "the spec sets no ComfyUI version (baseComfyVersion), and a release needs one; "
    "set it with `comfy build update --comfy-version <ref>`"
)
_SNAPSHOT_EMPTY = (
    "the snapshot lists no custom nodes or models, so the spec has none; it may be older than the install, "
    "so take a newer one from .launcher/snapshots/ and pass it to --from-snapshot"
)


def _snapshot_packs(snapshot: dict) -> list[dict]:
    snapshots = as_snapshot_envelope(snapshot).get("snapshots")
    first = snapshots[0] if isinstance(snapshots, list) and snapshots and isinstance(snapshots[0], dict) else {}
    packs = first.get("customNodes")
    return [pack for pack in packs if isinstance(pack, dict)] if isinstance(packs, list) else []


def _snapshot_empty_message(snapshot: dict, report: dict) -> str:
    """What to say when a snapshot imports no custom nodes.

    A current snapshot can list packs and still import none, so a newer snapshot
    fixes only one that really lists none. A disabled pack is read off the input;
    every other cause is the importer's own advisory line, and a pack its report
    gives no cause for is said to be left out without a guess at why."""
    packs = _snapshot_packs(snapshot)
    if not packs:
        return _SNAPSHOT_EMPTY
    disabled = sum(1 for pack in packs if pack.get("enabled") is False)
    causes, named = _pack_lines(report)
    parts = [f"{disabled} disabled"] if disabled else []
    parts.extend(causes)
    remaining = len(packs) - disabled - named
    if remaining > 0:
        parts.append(f"{remaining} left out with no reason in the importer's report")
    return (
        f"the snapshot lists {len(packs)} custom node pack{'s' if len(packs) != 1 else ''} and the spec has none "
        f"of them: {'; '.join(parts)}"
    )


def _empty_snapshot(definition: dict, source: str) -> bool:
    return (
        source == "snapshot" and not _entry_count(definition, "customNodes") and not _entry_count(definition, "models")
    )


def _definition_warnings(definition: dict, source: str, empty_reason: str | None = None) -> list[dict[str, str]]:
    """The ``warnings`` a written definition carries: ``{code, message}`` objects,
    so a ``--json`` caller branches on ``code`` rather than reading prose."""
    warnings: list[dict[str, str]] = []
    if not definition.get("baseComfyVersion"):
        warnings.append({"code": "build_comfy_version_missing", "message": _COMFY_VERSION_MISSING})
    if _empty_snapshot(definition, source):
        warnings.append({"code": "build_snapshot_empty", "message": empty_reason or _SNAPSHOT_EMPTY})
    return warnings


def _entry_count(definition: dict, collection: str) -> int:
    """How many entries a definition carries, tolerating an absent collection.

    An imported definition is the builder's document, not the scanner's, so it
    may legitimately omit a collection the scan always writes.
    """
    entries = definition.get(collection)
    return len(entries) if isinstance(entries, list) else 0


def _scanned_payload(paths: BuildPaths, scan: ScanResult) -> dict:
    """`init`'s JSON payload for the local-scan source.

    ``skipped_symlinks`` mirrors `push`'s key so the two commands report the same
    omission the same way — this is the payload that mints the ``localDigest``
    the user commits, so the incompleteness has to be machine-visible here too.
    """
    skipped: dict = {"skipped_symlinks": list(scan.skipped_symlinks)} if scan.skipped_symlinks else {}
    return {
        **skipped,
        "source": "scan",
        "models_dir": str(paths.models_dir),
        "custom_nodes_dir": str(paths.custom_nodes_dir) if paths.custom_nodes_dir.is_dir() else None,
        "base_comfy_version": scan.definition.get("baseComfyVersion"),
        "pip_captured": True,
        "environment": scan.environment,
        "count": _entry_count(scan.definition, "models"),
        "custom_node_count": _entry_count(scan.definition, "customNodes"),
        "total_bytes": scan.total_bytes,
    }


def _imported_payload(imported: DefinitionImport) -> dict:
    """`init`'s JSON payload for an imported source.

    The scan-only numbers are absent rather than zeroed: nothing local was
    measured, and a ``0`` would read as "measured, and there was none".
    """
    return {
        "source": imported.source.name,
        imported.source.name: str(imported.path),
        "base_comfy_version": imported.definition.get("baseComfyVersion"),
        "advisories": imported.advisories,
        "count": _entry_count(imported.definition, "models"),
        "custom_node_count": _entry_count(imported.definition, "customNodes"),
    }


def _render_scan_summary(renderer, paths: BuildPaths, scan: ScanResult) -> None:
    base_version = scan.definition.get("baseComfyVersion")
    if base_version:
        renderer.print(f"ComfyUI version: {base_version}")
    else:
        renderer.warn(
            "ComfyUI version not detected — a build requires it. "
            "Re-run with --comfy-version <ref>, or set baseComfyVersion before `comfy build release create`."
        )
    environment = scan.environment
    torch = f", torch {environment['torch']}" if environment["torch"] else ""
    renderer.print(
        f"pip deps: captured from {environment['os']}/{environment['arch']} "
        f"(Python {environment['pythonVersion']}{torch})"
    )
    models = scan.definition["models"]
    if models:
        _render_models_table(renderer, models, scan.total_bytes)
    else:
        renderer.warn(f"No model files found under {paths.models_dir}.")
    nodes = scan.definition["customNodes"]
    if nodes:
        _render_nodes_table(renderer, nodes)


def _render_import_summary(renderer, imported: DefinitionImport) -> None:
    """The pretty view of what the importer returned.

    Deliberately not the scan tables: an imported entry carries the builder's
    own fields, not the scanner's ``source`` / ``sizeBytes``, so those tables
    would read keys that are not there.
    """
    definition = imported.definition
    base_version = definition.get("baseComfyVersion")
    renderer.print(f"Imported {imported.path} through the builder's {imported.source.name} importer.")
    if base_version:
        renderer.print(f"ComfyUI version: {base_version}")
    else:
        renderer.warn(
            "The importer set no ComfyUI version — a build requires it. "
            "Re-run with --comfy-version <ref>, or set baseComfyVersion in the spec."
        )
    renderer.print(
        f"custom nodes: {_entry_count(definition, 'customNodes')}  ·  models: {_entry_count(definition, 'models')}"
    )


@app.command(
    "init",
    help="Scan a local ComfyUI install and write a comfy-build spec.",
)
@tracking.track_command("build")
def init_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Name for the build."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite an existing local build spec."),
    ] = False,
    from_snapshot: Annotated[
        str | None,
        typer.Option(
            "--from-snapshot",
            help="Import a ComfyUI Desktop snapshot JSON through the builder instead of scanning the install. "
            "Requires sign-in; cannot be combined with --models-dir, --custom-nodes-dir, --python or --comfy-url.",
        ),
    ] = None,
    from_workflow: Annotated[
        str | None,
        typer.Option(
            "--from-workflow",
            help="Import a ComfyUI workflow JSON (editing format or API export) through the builder instead of "
            "scanning the install. A workflow names no model sources, so the spec starts with none — the report "
            "lists what the graph loads. Requires sign-in; same option conflicts as --from-snapshot.",
        ),
    ] = None,
    models_dir: Annotated[
        str | None,
        typer.Option(
            "--models-dir",
            help="Models folder to scan. Default: PATH/models/.",
        ),
    ] = None,
    custom_nodes_dir: Annotated[
        str | None,
        typer.Option(
            "--custom-nodes-dir",
            help="Custom-nodes folder to scan. Default: PATH/custom_nodes/.",
        ),
    ] = None,
    output: Annotated[
        str | None,
        typer.Option(
            "--output",
            "-o",
            help="Write the build spec to this path instead of PATH/comfy-build.yaml.",
        ),
    ] = None,
    python: Annotated[
        str | None,
        typer.Option(
            "--python",
            help="ComfyUI's Python executable, to capture pip deps. Default: a venv beside the install; "
            "required for split/Desktop layouts where the code lives apart from the data dir.",
        ),
    ] = None,
    comfy_version: Annotated[
        str | None,
        typer.Option("--comfy-version", help="Override the detected ComfyUI version (baseComfyVersion)."),
    ] = None,
    base_image: Annotated[
        str | None,
        typer.Option(
            "--base-image",
            help="Build on this curated base image by id, instead of the default the builder picks. "
            "`comfy build refs base-images` lists the ids.",
        ),
    ] = None,
    comfy_url: Annotated[
        str | None,
        typer.Option(
            "--comfy-url", help=f"Running ComfyUI URL to read the version from. Default: {DEFAULT_COMFY_URL}."
        ),
    ] = None,
):
    renderer = get_renderer()
    _reject_rival_import(renderer, from_snapshot, from_workflow)
    import_source = _SNAPSHOT_SOURCE if from_snapshot else _WORKFLOW_SOURCE if from_workflow else None
    if import_source is not None:
        _reject_scan_options(
            renderer,
            import_source.flag,
            models_dir=models_dir,
            custom_nodes_dir=custom_nodes_dir,
            python=python,
            comfy_url=comfy_url,
        )
    build_name = require_option(
        "--name",
        name,
        prompt_fn=lambda: typer.prompt("Build name"),
        error_code="build_missing_input",
        ctx=ctx,
    )
    paths = resolve_build_paths(
        path,
        overrides=InstallOverrides.from_options(models_dir, custom_nodes_dir, python),
        require_spec=False,
    )
    spec_path = Path(output).expanduser() if output else paths.spec_file
    if spec_path.exists() and not force:
        renderer.error(
            code="build_spec_exists",
            message=f"Build spec already exists at {spec_path}.",
            hint="pass --force to overwrite the local spec",
            details={"path": str(spec_path)},
        )
        raise typer.Exit(code=1)

    scan: ScanResult | None = None
    imported: DefinitionImport | None = None
    if import_source is not None:
        imported = _import_definition(
            renderer, import_source, from_snapshot or from_workflow or "", comfy_version=comfy_version
        )
        definition = imported.definition
        payload = _imported_payload(imported)
    else:
        scan = _require_scan(renderer, ctx, ScanRequest(paths, comfy_version=comfy_version, comfy_url=comfy_url))
        definition = scan.definition
        payload = _scanned_payload(paths, scan)
        renderer.event(
            "init_complete",
            models=payload["count"],
            custom_nodes=payload["custom_node_count"],
            total_bytes=scan.total_bytes,
            base_comfy_version=payload["base_comfy_version"],
            pip_captured=True,
        )

    # The builder validates the id on every write and the baker resolves it at
    # build time, so this is the whole of `--base-image`: an absent key means
    # the catalog default.
    if base_image:
        definition["baseImage"] = base_image

    spec = {
        "schema": SPEC_SCHEMA,
        "id": None,
        "name": build_name,
        "description": "",
        "syncedRevision": None,
        "definition": definition,
    }
    try:
        write_build_spec(spec_path, spec)
    except (BuildSpecInvalidError, BuildSpecWriteError) as error:
        renderer.error(
            code=error.code,
            message=str(error),
            details={"path": str(spec_path)},
        )
        raise typer.Exit(code=1) from error

    if renderer.is_pretty():
        if imported is not None:
            _render_import_summary(renderer, imported)
        elif scan is not None:
            _render_scan_summary(renderer, paths, scan)
        renderer.success(f"Wrote build spec → {spec_path}")

    renderer.emit(
        {
            "spec_file": str(spec_path),
            "name": build_name,
            **payload,
            "warnings": _definition_warnings(
                definition, payload["source"], imported.empty_reason if imported is not None else None
            ),
            "definition": definition,
        },
        command="build init",
        changed=True,
    )


def _raise_spec_invalid(renderer, error: BuildSpecInvalidError, spec_file: Path) -> NoReturn:
    """The ``build_spec_invalid`` envelope for a spec the local checks refused. When
    they found several problems the message lists each on its own line, and JSON also
    carries them apart under ``details.invalid``."""
    details: dict = {"path": str(spec_file)}
    if error.issues and not renderer.is_pretty():
        details["invalid"] = error.issues
    renderer.error(code=error.code, message=str(error), hint=error.hint, details=details)
    raise typer.Exit(code=1) from error


#: Said when no folder list was read, so a case variant of a folder passed unchecked.
_FOLDER_CASE_UNCHECKED = "a folder's case (`Loras` for `loras`) was not checked"


def _has_models(spec: Mapping) -> bool:
    definition = spec.get("definition")
    return isinstance(definition, dict) and bool(definition.get("models"))


def _model_directories(renderer, client, spec: Mapping) -> frozenset[str] | None:
    """The builder's vetted model directories, read only by a signed-in command whose
    spec has models, or None. They are what tells a case variant ("Loras") from a new
    folder. A list that cannot be read, or names no folder, refuses nothing, and says
    so: the save warns about the same field. A blank name ("", "  ") names no folder."""
    if client is None or not _has_models(spec):
        return None
    try:
        listed = client.list_model_directories()
    except Exception:
        # Advisory, so no failure to read it (a cut-off body, an oversized one) stops the command.
        listed = None
    vetted = (
        frozenset(name for name in listed if isinstance(name, str) and _go_trim(name))
        if isinstance(listed, list)
        else None
    )
    if not vetted:
        renderer.warn(f"could not read the builder's model folders, so {_FOLDER_CASE_UNCHECKED}")
        return None
    return vetted


def _read_spec(renderer, spec_file: Path) -> dict:
    try:
        return read_build_spec(spec_file)
    except BuildSpecInvalidError as error:
        renderer.error(code=error.code, message=str(error), details={"path": str(spec_file)})
        raise typer.Exit(code=1) from error


@app.command(
    "update",
    help="Rescan the local install and rewrite the build spec's definition.",
)
@tracking.track_command("build")
def update_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Apply the rescan without confirming.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the diff and write nothing.")] = False,
    from_snapshot: Annotated[
        str | None,
        typer.Option(
            "--from-snapshot",
            help="Take the new definition from a ComfyUI Desktop snapshot JSON via the builder instead of "
            "rescanning. Requires sign-in; cannot be combined with --models-dir, --custom-nodes-dir, "
            "--python or --comfy-url. A snapshot describes no models, so the diff will show the spec's "
            "models being removed — review it before confirming.",
        ),
    ] = None,
    from_workflow: Annotated[
        str | None,
        typer.Option(
            "--from-workflow",
            help="Take the new definition from a ComfyUI workflow JSON (editing format or API export) via the "
            "builder instead of rescanning. Requires sign-in; same option conflicts as --from-snapshot. A "
            "workflow names no model sources either, so the diff will show the spec's models being removed — "
            "review it before confirming.",
        ),
    ] = None,
    models_dir: Annotated[
        str | None,
        typer.Option("--models-dir", help="Models folder to scan. Default: PATH/models/."),
    ] = None,
    custom_nodes_dir: Annotated[
        str | None,
        typer.Option("--custom-nodes-dir", help="Custom-nodes folder to scan. Default: PATH/custom_nodes/."),
    ] = None,
    python: Annotated[
        str | None,
        typer.Option("--python", help="ComfyUI's Python executable, to capture pip deps."),
    ] = None,
    comfy_version: Annotated[
        str | None,
        typer.Option(
            "--comfy-version",
            help="Override the detected ComfyUI version (baseComfyVersion). With no install beside the spec "
            "(one imported from a workflow or snapshot), sets only the version, without a rescan.",
        ),
    ] = None,
    base_image: Annotated[
        str | None,
        typer.Option(
            "--base-image",
            help="Change the curated base image the build is built on, by id. "
            "`comfy build refs base-images` lists the ids.",
        ),
    ] = None,
    comfy_url: Annotated[
        str | None,
        typer.Option(
            "--comfy-url", help=f"Running ComfyUI URL to read the version from. Default: {DEFAULT_COMFY_URL}."
        ),
    ] = None,
):
    renderer = get_renderer()
    # Every envelope, failures included, names the subcommand rather than "build".
    renderer.command = "build update"
    _reject_rival_import(renderer, from_snapshot, from_workflow)
    import_source = _SNAPSHOT_SOURCE if from_snapshot else _WORKFLOW_SOURCE if from_workflow else None
    if import_source is not None:
        _reject_scan_options(
            renderer,
            import_source.flag,
            models_dir=models_dir,
            custom_nodes_dir=custom_nodes_dir,
            python=python,
            comfy_url=comfy_url,
        )
    try:
        paths = resolve_build_paths(
            path,
            overrides=InstallOverrides.from_options(models_dir, custom_nodes_dir, python),
        )
    except BuildSpecNotFoundError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error

    spec = _read_spec(renderer, paths.spec_file)
    # `canonicalize_build_spec` has already refused anything else (build_spec.py).
    stored = spec["definition"]
    # Only the *source* of the new definition branches. Everything after it —
    # merge, diff, confirmation, metadata preservation, the canonical write — is
    # the one path, so an imported update can never drift from a rescanned one.
    imported: DefinitionImport | None = None
    scanned: ScanResult | None = None
    # A spec with no install beside it (one imported from a workflow or a
    # snapshot) cannot be rescanned, so `--comfy-version` alone sets the version
    # in the stored definition. A steered scan or an install to scan still rescans.
    version_only = (
        import_source is None
        and bool(comfy_version)
        and not (models_dir or custom_nodes_dir or python or comfy_url)
        and not paths.models_dir.is_dir()
    )
    if import_source is not None:
        imported = _import_definition(
            renderer, import_source, from_snapshot or from_workflow or "", comfy_version=comfy_version
        )
        definition = merge_definition(stored, imported.definition)
    elif version_only:
        definition = {**copy.deepcopy(stored), "baseComfyVersion": as_comfy_git_ref(comfy_version or "")}
    else:
        scanned = _require_scan(
            renderer,
            ctx,
            ScanRequest(paths, comfy_version=comfy_version, comfy_url=comfy_url),
            no_install_hint="there is no install here to rescan. To set only the version, run "
            "`comfy build update --comfy-version <ref>`; to re-import a workflow, run "
            "`comfy build update --from-workflow <file> --comfy-version <ref>`",
        )
        definition = merge_definition(stored, scanned.definition)
    # After the merge, never before: a scan reports no base image, so the merge
    # carries the stored one forward and would overwrite an incoming value.
    if base_image:
        definition["baseImage"] = base_image
    diff = diff_definitions(stored, definition)
    summary = summarize_definition_diff(diff)

    if renderer.is_pretty():
        render_definition_diff(renderer, diff)

    source = imported.source.name if imported is not None else "spec" if version_only else "scan"
    payload = {
        "spec_file": str(paths.spec_file),
        "source": source,
        "models_dir": str(paths.models_dir),
        "custom_nodes_dir": str(paths.custom_nodes_dir) if paths.custom_nodes_dir.is_dir() else None,
        "dry_run": dry_run,
        "summary": summary,
        "diff": diff.as_json(),
        "warnings": _definition_warnings(definition, source, imported.empty_reason if imported is not None else None),
        "definition": definition,
    }
    if imported is not None:
        payload[imported.source.name] = str(imported.path)
        payload["advisories"] = imported.advisories
    # `update` rewrites the committed spec's localDigest exactly as `init` mints
    # it, so an archive that packaging left incomplete has to be as visible here.
    if scanned is not None and scanned.skipped_symlinks:
        payload["skipped_symlinks"] = list(scanned.skipped_symlinks)

    # Before the confirmation, not after: --dry-run promises to write nothing,
    # and a prompt whose only outcome is a write it will not perform is noise.
    if dry_run:
        if renderer.is_pretty():
            renderer.info(f"--dry-run: {paths.spec_file} left untouched.")
        renderer.emit({**payload, "written": False}, command="build update", changed=False)
        return

    if not confirm(
        f"Update the build spec at {paths.spec_file} ({summary})?",
        yes=yes,
        error_code="build_update_needs_confirm",
        ctx=ctx,
    ):
        # Declining needs a prompt, and a prompt needs pretty mode, where `emit`
        # is a no-op; a machine caller is refused above with
        # `build_update_needs_confirm` rather than reaching this branch.
        renderer.info("Aborted.")
        return

    # Only `definition` is recomputed: `id`, `name`, `description` and
    # `syncedRevision` describe the Build, not the installation, and a rescan
    # knows nothing about any of them.
    spec["definition"] = definition
    try:
        write_build_spec(paths.spec_file, spec)
    except (BuildSpecInvalidError, BuildSpecWriteError) as error:
        renderer.error(code=error.code, message=str(error), details={"path": str(paths.spec_file)})
        raise typer.Exit(code=1) from error

    if renderer.is_pretty():
        renderer.success(f"Updated build spec → {paths.spec_file}")
    renderer.emit({**payload, "written": True}, command="build update", changed=not diff.is_empty)


# Builder base URL: the comfy-builder service behind the Developer Platform
# gateway (the gateway strips the /builder prefix and forwards /v1/* to it).
# Prod issuer is cloud.comfy.org, matching the OAuth login token. Override with
# --builder-url or COMFY_BUILDER_URL (e.g. https://stagingplatformapi.comfy.org/builder).
DEFAULT_BUILDER_URL = "https://platformapi.comfy.org/builder"
_BUILDER_URL_OPT = typer.Option("--builder-url", help="Builder base URL. Default: $COMFY_BUILDER_URL, else built-in.")


class _StaleBuildError(Exception):
    pass


def _raise_build_spec_stale(renderer, message: str) -> NoReturn:
    renderer.error(
        code="build_spec_stale",
        message=message,
        hint="run `comfy build pull` to review the remote changes, then retry the push; use --force to overwrite them",
    )
    raise typer.Exit(code=1)


def _update_for_push(client, build_id: str, definition: dict, revision: str | None, name: str, description: str):
    try:
        return client.update_build(
            build_id,
            definition,
            revision,
            name=name,
            description=description,
        )
    except urllib.error.HTTPError as error:
        if error.code == 409:
            raise _StaleBuildError from error
        raise


def _force_update(renderer, client, build_id: str, definition: dict, name: str, description: str) -> dict:
    for _attempt in range(3):
        remote = _builder_call(renderer, lambda: client.get_build(build_id))
        try:
            return _builder_call(
                renderer,
                lambda: _update_for_push(client, build_id, definition, remote["updatedAt"], name, description),
            )
        except _StaleBuildError:
            continue
    _raise_build_spec_stale(renderer, f"build {build_id} changed during all 3 overwrite attempts.")


def _parse_release_targets(renderer, values: Sequence[str]) -> list[BuildTarget]:
    """Every ``--target`` parsed, or one envelope naming the expected form."""
    try:
        return parse_build_targets(values)
    except BuildTargetInvalidError as error:
        renderer.error(
            code="build_missing_input",
            message=str(error),
            hint=f"pass --target {TARGET_FORM}, for example --target linux/nvidia",
            details={"invalid": list(error.values)},
        )
        raise typer.Exit(code=1) from error


def _prompt_release_targets(renderer, builder_url: str | None) -> list[str] | None:
    """Tenet 1's picker: the builder's own build-targets catalog, never a default.

    ``None`` back — an aborted prompt, or a catalog with nothing offerable —
    falls through to ``require_option``'s refusal rather than cutting a release
    for targets nobody chose.
    """
    from comfy_cli.ui import prompt_multi_select

    client = _builder_client(renderer, builder_url)
    choices = catalog_choices(_builder_call(renderer, client.list_build_targets))
    if not choices:
        return None
    return prompt_multi_select("Build targets to release", choices) or None


def _write_spec(renderer, path: Path, spec: dict) -> None:
    try:
        write_build_spec(path, spec)
    except (BuildSpecInvalidError, BuildSpecWriteError) as error:
        renderer.error(code=error.code, message=str(error), details={"path": str(path)})
        raise typer.Exit(code=1) from error


def _repository_is_sendable(repository: str) -> bool:
    """Whether the pin check may send this ``repository``: only a public GitHub
    form that ``_canonical_github_repository`` recognizes (``https://github.com/org/repo``,
    ``git@github.com:org/repo.git`` or ``ssh://git@github.com/org/repo``), with no
    user name other than ssh's ``git`` and no password, query or fragment.

    Anything else is refused before the request, because the builder fetches
    public GitHub repositories only and refuses the rest after receipt, by which
    point a token in the string has left the machine. That includes a URL that
    does not parse (``https://TOKEN@[github.com/org/repo``) and a scp-style
    address with a token for its user (``TOKEN@github.com:org/repo.git``): a
    string that cannot be recognized as safe is not sent."""
    return _canonical_github_repository(repository) is not None


def _refuse_unsendable_repositories(renderer, public_nodes: list[dict], spec_file: Path) -> None:
    """Refuse with ``build_spec_invalid`` a public pack whose ``repository`` is not a
    recognized public GitHub address. It reads the spec only, so a dry run runs it
    before it asks for sign-in: a bad address gets the same answer signed in or out."""
    unsendable = sorted(
        str(node.get("name") or node.get("id") or "-")
        for node in public_nodes
        if node.get("repository") is not None
        and not (isinstance(node["repository"], str) and _repository_is_sendable(node["repository"]))
    )
    if unsendable:
        renderer.error(
            code="build_spec_invalid",
            message="these custom nodes name a repository that is not a public GitHub address without credentials, "
            "so it is never sent: " + ", ".join(unsendable),
            hint="write the repository as https://github.com/<org>/<repo> or git@github.com:<org>/<repo>.git, "
            "with no user name or token; the builder fetches public GitHub repositories only",
            details={"path": str(spec_file)},
        )
        raise typer.Exit(code=1)


def _require_public_pins(renderer, client, public_nodes: list[dict], spec_file: Path) -> None:
    """Ask the builder's importer to place every public pack, and refuse with
    ``build_registry_pin_missing`` naming each identity it could not place: a
    registry version it does not publish (a Flagged one among them), or a
    repository it cannot normalize. A pack the registry never answered about
    (``report.unverifiedPins``) is refused the same way: unchecked is not placed.

    The importer reads the snapshot and writes nothing, which is what lets
    ``push --dry-run`` make the same call and refuse the same way. A lookup that
    itself fails exits through ``_builder_call`` rather than passing the pins.
    A ``repository`` that is not a recognized public GitHub address is refused
    before anything is sent; that covers one that does not parse and one that
    carries a user name or token."""
    _refuse_unsendable_repositories(renderer, public_nodes, spec_file)
    imported = _builder_call(
        renderer,
        lambda: client.resolve_snapshot(snapshot_from_definition({"customNodes": public_nodes})),
    )
    checked = (imported.get("definition") or {}).get("customNodes") or []
    try:
        missing = public_node_identities(public_nodes) - public_node_identities(
            public_node_projection({"customNodes": checked})
        )
    except BuildSpecInvalidError as error:
        renderer.error(code=error.code, message=str(error), details={"path": str(spec_file)})
        raise typer.Exit(code=1) from error
    if missing:
        labels = sorted(f"{identity.kind}:{identity.value}@{identity.version or '-'}" for identity in missing)
        renderer.error(
            code="build_registry_pin_missing",
            message="the builder could not resolve these custom node identities: " + ", ".join(labels),
            hint="edit the spec to name a published registry version or normalized repository, or remove the node",
        )
        raise typer.Exit(code=1)
    # The importer keeps a pack the registry did not answer for in the definition,
    # so the identity check above passes it; the report is the only place that says
    # nothing confirmed it.
    report = imported.get("report") if isinstance(imported, dict) else None
    unverified = report.get("unverifiedPins") if isinstance(report, dict) else None
    if unverified:
        names = (
            sorted(_from_server(name) for name in unverified)
            if isinstance(unverified, list)
            else [_unrenderable("unverifiedPins", unverified)]
        )
        renderer.error(
            code="build_registry_pin_missing",
            message="the registry did not answer for these custom nodes, so their pins were not checked: "
            + ", ".join(names),
            hint="retry when the Comfy Registry is reachable; nothing was uploaded or saved",
        )
        raise typer.Exit(code=1)


_BUILDER_NODE_SIZE_LIMIT_BYTES: Final = 2 * 1024 * 1024 * 1024


@app.command("push", help="Push the local comfy-build spec to the builder.")
@tracking.track_command("build")
def push_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[
        str | None, typer.Option("--id", help="Push to this Build id instead of the spec's id.")
    ] = None,
    release: Annotated[
        bool,
        typer.Option("--release", help="Cut a release for every --target once the push lands."),
    ] = False,
    target: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            help=f"Build target to release, as {TARGET_FORM} (e.g. linux/nvidia). Repeatable; required with --release.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite remote changes, retrying a bounded GET-then-PATCH."),
    ] = False,
    release_despite_warnings: Annotated[
        bool,
        typer.Option(
            "--release-despite-warnings",
            help="With --release, cut the release even though the save warned about a model link.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Compute uploads locally and check public custom node pins with the builder; upload and save nothing.",
        ),
    ] = False,
    models_dir: Annotated[
        str | None,
        typer.Option("--models-dir", help="Models folder used to resolve model localPath values."),
    ] = None,
    custom_nodes_dir: Annotated[
        str | None,
        typer.Option("--custom-nodes-dir", help="Custom-nodes folder used to resolve node localPath values."),
    ] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    if release and dry_run:
        renderer.error(
            code="build_missing_input",
            message="--release cuts a release from a real push, and --dry-run saves nothing.",
            hint="drop --dry-run to cut the release, or drop --release to preview the push",
            details={"conflict": ["--release", "--dry-run"]},
        )
        raise typer.Exit(code=1)
    if release_despite_warnings and not release:
        renderer.error(
            code="build_missing_input",
            message="--release-despite-warnings applies only to the release --release cuts.",
            hint="pass --release to cut a release despite the save's model link warnings",
            details={"missing": ["--release"]},
        )
        raise typer.Exit(code=1)
    targets = _parse_release_targets(renderer, target or ())
    if targets and not release:
        renderer.error(
            code="build_missing_input",
            message="--target applies only to the release --release cuts.",
            hint="pass --release to cut a release for these targets",
            details={"missing": ["--release"]},
        )
        raise typer.Exit(code=1)
    if release and not targets:
        targets = _parse_release_targets(
            renderer,
            require_option(
                "--target",
                None,
                prompt_fn=lambda: _prompt_release_targets(renderer, builder_url),
                error_code="build_missing_input",
                ctx=ctx,
            ),
        )
    client = None if dry_run else _builder_client(renderer, builder_url)
    try:
        paths = resolve_build_paths(
            path,
            overrides=InstallOverrides.from_options(models_dir, custom_nodes_dir),
        )
    except BuildSpecNotFoundError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    spec = _read_spec(renderer, paths.spec_file)
    stored_id = spec.get("id")
    if build_id is not None and stored_id is not None and build_id != stored_id and not force:
        _raise_build_spec_stale(
            renderer,
            f"--id {build_id} differs from the spec's Build id {stored_id}; its syncedRevision belongs to another Build.",
        )
    # The scratch directory holds one archive per local node, and it is released
    # the moment the last upload lands: nothing after this block reads an
    # archive, and the create/update round-trip that follows can take a while.
    directories = _model_directories(renderer, client, spec)
    with tempfile.TemporaryDirectory(prefix="comfy-build-push-") as package_dir:
        try:
            validate_local_build_spec(spec, paths, model_directories=directories)
            preparation = prepare_push(
                spec,
                paths,
                ModelDigestCache(_sha256_file),
                package_dir=Path(package_dir),
                node_size_limit=_BUILDER_NODE_SIZE_LIMIT_BYTES,
            )
            validate_kept_links(preparation.definition)
        except NodePackageError as error:
            _raise_node_package_error(renderer, error)
        except BuildSpecInvalidError as error:
            _raise_spec_invalid(renderer, error, paths.spec_file)

        uploads = pending_uploads(preparation)
        payload = {
            "spec_file": str(paths.spec_file),
            "id": build_id or stored_id,
            "syncedRevision": spec.get("syncedRevision"),
            "created": False,
            "dry_run": dry_run,
            "upload_count": len(uploads),
            "upload_bytes": sum(upload.size_bytes for upload in uploads),
            "uploaded": 0,
            "deduped": 0,
        }
        if _has_models(spec):
            payload["folder_case_checked"] = directories is not None
        reported = _warn_skipped_symlinks(renderer, preparation.skipped_symlinks)
        if reported:
            payload["skipped_symlinks"] = reported
        if dry_run:
            # The pin check is the one question a dry run asks the builder: it is a
            # read, it costs nothing, and it is the refusal a push otherwise meets
            # only after the plan was disclosed. A spec without a public pin asks
            # nothing, so it needs no sign-in.
            public_nodes = public_node_projection(preparation.definition)
            if public_nodes:
                _refuse_unsendable_repositories(renderer, public_nodes, paths.spec_file)
                _require_public_pins(renderer, _builder_client(renderer, builder_url), public_nodes, paths.spec_file)
            payload["public_pins_checked"] = len(public_nodes)
            # The envelope is the whole answer and prints nothing in pretty mode, so a
            # person gets the real push's opening line and word that nothing moved.
            # "Already held" is what the spec records; the builder, never asked,
            # may hold more.
            if renderer.is_pretty():
                renderer.info(plan_line(len(uploads), payload["upload_bytes"], already_held_count(preparation)))
                if public_nodes:
                    count = len(public_nodes)
                    renderer.info(f"The builder resolved {count} public custom node pin{'' if count == 1 else 's'}.")
                    renderer.info(
                        "--dry-run: nothing was uploaded or saved; the builder may already hold more of these "
                        "than the spec records."
                    )
                else:
                    renderer.info(
                        "--dry-run: nothing was sent; the builder may already hold more of these than the spec records."
                    )
                if _has_models(spec):
                    renderer.info(f"--dry-run reads no folder list from the builder, so {_FOLDER_CASE_UNCHECKED}.")
            renderer.emit(payload, command="build push", changed=False)
            return
        assert client is not None

        if preparation.stale_source_uri_models:
            _write_spec(renderer, paths.spec_file, spec_without_stale_source_uris(spec, preparation))

        models = unresolved_models(preparation)
        if models:
            _builder_call(renderer, lambda: resolve_models_via_builder(models, client))
        uploads = pending_uploads(preparation)

        public_nodes = public_node_projection(preparation.definition)
        if public_nodes:
            _require_public_pins(renderer, client, public_nodes, paths.spec_file)
        payload["public_pins_checked"] = len(public_nodes)

        # Said before the first byte moves, and said even when nothing will: a
        # multi-GB upload is otherwise silent until it ends, and "0 files" is
        # the answer to "is it going to upload that again?".
        reporter = UploadProgressReporter(renderer)
        reporter.plan(uploads, already_held=already_held_count(preparation))

        # Checkpoint the reconciled spec after every blob so an interrupted push
        # resumes instead of restarting: `prepare_push` skips entries that
        # already carry a `blobId`, and until this lands on disk the ids exist
        # only in memory — a crash would re-upload the same bytes under new ids
        # and orphan the ones the builder already stored.
        started = time.monotonic()
        try:
            uploaded = _builder_call(
                renderer,
                lambda: upload_assets(
                    preparation, client, lambda: _write_spec(renderer, paths.spec_file, preparation.spec), reporter
                ),
            )
        except BaseException:
            _track_push_upload(uploads, uploaded=None, seconds=time.monotonic() - started)
            raise
        _track_push_upload(uploads, uploaded=uploaded, seconds=time.monotonic() - started)
    wire_definition = project_wire_definition(preparation.definition)
    target_id = build_id or stored_id
    name = str(spec["name"])
    description = str(spec["description"])
    if target_id is None:
        created_definition = _with_build_origin(wire_definition)
        created_build = _builder_call(
            renderer, lambda: client.create_build_response(name, created_definition, description)
        )
        target_id = created_build["id"]
        preparation.spec["definition"]["uiOrigin"] = created_definition["uiOrigin"]
        saved = {
            **_builder_call(renderer, lambda: client.get_build(target_id)),
            "warnings": created_build.get("warnings"),
        }
        created = True
    elif force:
        saved = _force_update(renderer, client, target_id, wire_definition, name, description)
        created = False
    else:
        try:
            saved = _builder_call(
                renderer,
                lambda: _update_for_push(
                    client,
                    target_id,
                    wire_definition,
                    str(spec["syncedRevision"]) if spec.get("syncedRevision") is not None else None,
                    name,
                    description,
                ),
            )
        except _StaleBuildError:
            _raise_build_spec_stale(renderer, f"build {target_id} changed since this spec was last synchronized.")
        created = False

    preparation.spec["id"] = target_id
    preparation.spec["syncedRevision"] = saved["updatedAt"]
    _write_spec(renderer, paths.spec_file, preparation.spec)
    payload.update(
        {
            "id": target_id,
            "syncedRevision": saved["updatedAt"],
            "created": created,
            "upload_count": len(uploads),
            "upload_bytes": sum(upload.size_bytes for upload in uploads),
            "uploaded": uploaded,
            "deduped": len(uploads) - uploaded,
        }
    )
    warnings = _save_warnings(saved)
    if warnings:
        payload["warnings"] = warnings
    _hold_release_on_link_warnings(
        renderer, warnings, target_id, saved["updatedAt"], release and not release_despite_warnings
    )
    release_summary: dict[str, str] | None = None
    if release:
        requested = [item.as_wire() for item in targets]
        release_id, status_url = _builder_call(
            renderer,
            lambda: client.create_release(target_id, requested),
            {"buildId": target_id},
            hint=_CUT_RETRY_HINT,
            models=preparation.definition.get("models") or [],
            on_release_limit=lambda: build_quota.release_limit_details(client),
        )
        release_summary = {"releaseId": release_id, "statusUrl": status_url}
        payload["targets"] = requested
        payload["release"] = release_summary
    if renderer.is_pretty():
        deduped = len(uploads) - uploaded
        summary = f"{uploaded} upload(s)" + (f", {deduped} already stored" if deduped else "")
        renderer.success(f"Pushed build {target_id} ({summary})")
        if release_summary is not None:
            renderer.print(f"  release: {release_summary['releaseId']}")
            renderer.print(f"  status:  {release_summary['statusUrl']}")
    renderer.emit(payload, command="build push", changed=True)


# A warning at this field is comfy-builder's for a model link a deployment could
# not download; it is the whole contract a held release rests on. Any other
# field, such as pipDependencies, is printed and never holds a release.
_MODEL_LINK_FIELD = re.compile(r"models\[\d+\]\.sourceUri")


def _save_warnings(saved: dict) -> list[dict[str, str]]:
    """The warnings a save returned, as field and reason, dropping anything the
    builder sent in another shape rather than failing a push that landed."""
    raw = saved.get("warnings")
    if not isinstance(raw, list):
        return []
    return [
        {"field": item["field"], "reason": item["reason"]}
        for item in raw
        if isinstance(item, dict) and isinstance(item.get("field"), str) and isinstance(item.get("reason"), str)
    ]


def _hold_release_on_link_warnings(
    renderer, warnings: list[dict[str, str]], build_id: str, revision: str, cutting: bool
) -> None:
    """Print every warning the save returned, and refuse the cut a push asked for
    while one is about a model link a deployment could not download. The build is
    already saved and the spec already carries its revision, so a second push with
    the go-ahead option cuts without saving anything twice."""
    for warning in warnings:
        renderer.warn(f"{warning['field']}: {warning['reason']}")
    held = [warning for warning in warnings if _MODEL_LINK_FIELD.fullmatch(warning["field"])]
    if not cutting or not held:
        return
    details: dict = {"id": build_id, "syncedRevision": revision}
    # Text mode has already printed each warning above; only JSON carries them again.
    if not renderer.is_pretty():
        details["warnings"] = warnings
    renderer.error(
        code="build_release_held",
        message=f"saved build {build_id}, but cut no release: the save warned that a deployment could not "
        "download " + ", ".join(warning["field"] for warning in held),
        details=details,
    )
    raise typer.Exit(code=1)


def _track_push_upload(uploads, *, uploaded: int | None, seconds: float) -> None:
    """One event per push that had something to upload: how much, how long, how it
    ended. Nothing measured an upload before this, in the CLI or the portal, so the
    size and the seconds are what say whether a change to uploads changed anything
    for anyone. No filename: a private model's name is the customer's.

    ``uploaded`` is None when the upload did not finish; then ``deduped`` is not
    known either and is left out rather than guessed.
    """
    if not uploads:
        return
    properties: dict[str, Any] = {
        "upload_count": len(uploads),
        "upload_bytes": sum(upload.size_bytes for upload in uploads),
        "seconds": round(seconds, 3),
        "outcome": "ok" if uploaded is not None else "error",
    }
    if uploaded is not None:
        properties["uploaded"] = uploaded
        properties["deduped"] = len(uploads) - uploaded
    tracking.track_event("build:push_upload", properties=properties)


def _prompt_build_id(renderer, client) -> str | None:
    from comfy_cli.ui import prompt_select

    choices = []
    for remote in _builder_call(renderer, client.list_builds):
        build_id = remote.get("id")
        if not isinstance(build_id, str) or not build_id.strip():
            continue
        name = remote.get("name")
        label = f"{name} ({build_id})" if isinstance(name, str) and name else build_id
        choices.append({"name": label, "value": build_id})
    selected = prompt_select("Build", choices) if choices else None
    return selected if isinstance(selected, str) and selected else None


@app.command("pull", help="Replace the local spec with a fetched Build while retaining local asset identities.")
@tracking.track_command("build")
def pull_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[str | None, typer.Option("--id", help="Pull this Build id instead of the spec's id.")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Overwrite the local spec without confirming.")] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Fetch the Build, print the diff, and leave the spec file untouched."),
    ] = False,
    models_dir: Annotated[
        str | None,
        typer.Option("--models-dir", help="Models folder used to recompute model content identities."),
    ] = None,
    custom_nodes_dir: Annotated[
        str | None,
        typer.Option("--custom-nodes-dir", help="Custom-nodes folder used to recompute node content identities."),
    ] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    try:
        paths = resolve_build_paths(
            path,
            overrides=InstallOverrides.from_options(models_dir, custom_nodes_dir),
        )
    except BuildSpecNotFoundError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    spec = _read_spec(renderer, paths.spec_file)
    target_id = require_option(
        "--id",
        build_id or spec.get("id"),
        prompt_fn=lambda: _prompt_build_id(renderer, client),
        error_code="build_id_unknown",
        ctx=ctx,
    )
    remote = _builder_call(renderer, lambda: client.get_build(target_id))
    try:
        # No `package_dir`: pull wants only the reconciled spec and the skip
        # report, never `prepared.uploads`, so it materializes no archive.
        prepared = prepare_push(spec, paths, ModelDigestCache(_sha256_file), package_dir=None)
        pulled = merge_pulled_spec(prepared.spec, remote, target_id)
    except NodePackageError as error:
        _raise_node_package_error(renderer, error)
    except UnsyncedDefinitionError as error:
        renderer.error(
            code=error.code,
            message=str(error),
            details={"path": str(paths.spec_file), "id": target_id, "fields": list(error.fields)},
        )
        raise typer.Exit(code=1) from error
    except BuildSpecInvalidError as error:
        renderer.error(code=error.code, message=str(error), details={"path": str(paths.spec_file)})
        raise typer.Exit(code=1) from error

    # Baselined on the definition on disk, never `prepared`'s: `prepare_push`
    # recomputes model `sha256` and node `localDigest`, and this write lands
    # those too, so diffing the reconciled copy would hide them.
    diff = diff_definitions(spec["definition"], pulled.definition)
    summary = summarize_definition_diff(diff)
    if renderer.is_pretty():
        render_definition_diff(renderer, diff)

    payload = {
        "spec_file": str(paths.spec_file),
        "id": target_id,
        "syncedRevision": pulled.spec["syncedRevision"],
        "dry_run": dry_run,
        "written": False,
        "summary": summary,
        "diff": diff.as_json(),
        "definition": pulled.definition,
    }
    # `pull` carries the local localDigest forward into the spec it writes
    # (`build_pull._NODE_LOCAL_FIELDS`), so it mints the same committed identity
    # `init`, `update` and `push` do and owes the same skip report — but only
    # for the nodes that survive the merge, renumbered into the merged order.
    reported = _warn_skipped_symlinks(
        renderer, _relocate_skipped_symlinks(prepared.skipped_symlinks, pulled.definition)
    )
    if reported:
        payload["skipped_symlinks"] = reported

    # Before the confirmation, not after: --dry-run promises to write nothing,
    # and a prompt whose only outcome is a write it will not perform is noise.
    if dry_run:
        if renderer.is_pretty():
            renderer.info(f"--dry-run: {paths.spec_file} left untouched.")
        renderer.emit(payload, command="build pull", changed=False)
        return

    if not confirm(
        f"Pull build {target_id} and overwrite the local spec at {paths.spec_file} ({summary})?",
        yes=yes,
        error_code="build_pull_needs_confirm",
        ctx=ctx,
    ):
        # Declining needs a prompt, and a prompt needs pretty mode, where `emit`
        # is a no-op; a machine caller is refused above with
        # `build_pull_needs_confirm` rather than reaching this branch.
        renderer.info("Aborted.")
        return

    _write_spec(renderer, paths.spec_file, pulled.spec)
    payload["written"] = True
    if renderer.is_pretty():
        renderer.success(f"Pulled build {target_id} → {paths.spec_file}")
    renderer.emit(payload, command="build pull", changed=True)


def _optional_str(value: object) -> str | None:
    """Proven, never coerced: ``str()`` on a mistyped wire field would render a
    stringified ``{...}`` as a perfectly plausible revision."""
    return value if isinstance(value, str) and value else None


def _render_status(renderer, payload: dict, drift: DefinitionDiff | None) -> None:
    build = payload["build"]
    remote = payload["remote"]
    pushed = remote["state"] == "pushed"
    # `renderer.print` parses Rich markup, and every value below is data: a spec
    # name, a path, a server revision or an error message. Escaped, a name like
    # `Studio[/]` prints as written instead of raising MarkupError.
    build_id = sanitize_markup(build.get("id") or "—")
    renderer.print(f"build:  {build_id}" + (f"  {sanitize_markup(build['name'])}" if build["name"] else ""))
    renderer.print(f"spec:   {sanitize_markup(payload['spec']['path'])}")
    if pushed:
        revision = sanitize_markup(remote["revision"] or "—")
        renderer.print(f"remote: {'behind' if remote['behind'] else 'in sync'} (revision {revision})")
    else:
        renderer.print("remote: not pushed")
    # "not compared" rather than a dash: silence here would read as "no drift".
    local = summarize_definition_diff(drift) if drift is not None else f"not compared ({payload['local']['reason']})"
    renderer.print(f"local:  {sanitize_markup(local)}")
    if payload["hint"] and pushed:
        renderer.warn("the remote Build has moved since this spec was synchronized", hint=payload["hint"])
    elif payload["hint"]:
        renderer.info(payload["hint"])


@app.command("status", help="Report how far the local spec is from the remote Build and from the install.")
@tracking.track_command("build")
def status_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[
        str | None, typer.Option("--id", help="Report on this Build id instead of the spec's id.")
    ] = None,
    models_dir: Annotated[
        str | None,
        typer.Option("--models-dir", help="Models folder to rescan. Default: PATH/models/."),
    ] = None,
    custom_nodes_dir: Annotated[
        str | None,
        typer.Option("--custom-nodes-dir", help="Custom-nodes folder to rescan. Default: PATH/custom_nodes/."),
    ] = None,
    python: Annotated[
        str | None,
        typer.Option("--python", help="ComfyUI's Python executable, to capture pip deps for the rescan."),
    ] = None,
    comfy_version: Annotated[
        str | None,
        typer.Option("--comfy-version", help="Override the detected ComfyUI version (baseComfyVersion)."),
    ] = None,
    comfy_url: Annotated[
        str | None,
        typer.Option(
            "--comfy-url", help=f"Running ComfyUI URL to read the version from. Default: {DEFAULT_COMFY_URL}."
        ),
    ] = None,
    no_scan: Annotated[
        bool,
        typer.Option("--no-scan", help="Report spec-vs-remote only; never scan the install."),
    ] = False,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    try:
        paths = resolve_build_paths(
            path,
            overrides=InstallOverrides.from_options(models_dir, custom_nodes_dir, python),
        )
    except BuildSpecNotFoundError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    spec = _read_spec(renderer, paths.spec_file)
    # A spec with no id was never pushed: there is no Build to compare it with,
    # so the remote half says so and the local half still runs. No picker: any
    # Build it offered would be another spec's.
    target_id = _optional_str(build_id) or _optional_str(spec.get("id"))
    remote_payload: dict = {"state": "not_pushed", "revision": None, "behind": False}
    name = _optional_str(spec.get("name"))
    hint = "run `comfy build push` to create the Build" if target_id is None else None
    if target_id is not None:
        # Signed in only once a Build is named, and before the drift half: a
        # signed-out `status` could still compute local drift, and reporting only
        # that half would silently answer the less interesting question. A spec
        # never pushed reads nothing from the builder, so it needs no sign-in.
        client = _builder_client(renderer, builder_url)
        remote = _builder_call(renderer, lambda: client.get_build(target_id))
        # The wire schema carries `updatedAt`, never a `revision` field, and
        # `updatedAt` is exactly the token `syncedRevision` mirrors — so the report
        # renders it under `remote.revision` but the comparison reads `updatedAt`.
        revision = _optional_str(remote.get("updatedAt"))
        behind = _optional_str(spec.get("syncedRevision")) != revision
        remote_payload = {"state": "pushed", "revision": revision, "behind": behind}
        name = _optional_str(remote.get("name"))
        # In the payload rather than only on stderr: `emit` has no hint field,
        # and the agent reading this envelope is who needs the next step.
        hint = "run `comfy build pull` to take the remote changes" if behind else None

    stored = spec["definition"]
    # Independent halves: only the drift one needs an install, so a hand-authored
    # spec must still be comparable against its remote.
    drift, local = _status_drift(
        renderer, ctx, paths, stored, no_scan=no_scan, comfy_version=comfy_version, comfy_url=comfy_url
    )

    payload = {
        # No `id` key before the first push: `build.id` is a string wherever it appears.
        "build": {"name": name} if target_id is None else {"id": target_id, "name": name},
        "spec": {"path": str(paths.spec_file), "syncedRevision": _optional_str(spec.get("syncedRevision"))},
        "remote": remote_payload,
        "local": local,
        "hint": hint,
    }
    if renderer.is_pretty():
        _render_status(renderer, payload, drift)
    renderer.emit(payload, command="build status", changed=False)


def _status_drift(renderer, ctx, paths, stored: dict, *, no_scan: bool, comfy_version, comfy_url):
    """Spec-vs-install drift, or a stated reason there is none to compute.

    Returns ``(diff | None, local_payload)``. ``local.scanned`` is the flag a
    consumer branches on: ``false`` means the drift half was not computed and
    ``local.reason`` says why, NOT that the spec and the install agree.
    """
    if no_scan:
        return None, {"scanned": False, "reason": "--no-scan was passed", "drift": None}
    try:
        scanned = _scan_install(
            renderer, ctx, ScanRequest(paths, comfy_version=comfy_version, comfy_url=comfy_url), optional=True
        ).definition
    except ScanUnavailableError as error:
        renderer.warn(f"Skipping spec-vs-install drift: {error}", hint=error.hint)
        return None, {"scanned": False, "reason": str(error), "drift": None}
    # Merged before diffing, exactly as `update` does, so drift means "an
    # `update` would rewrite the spec": the cached keys a scan never reports
    # (`blobId`, a resolver's `sourceUri`) must not read as differences.
    drift = diff_definitions(stored, merge_definition(stored, scanned))
    return drift, {"scanned": True, "drift": drift.as_drift()}


def _builder_client(renderer, builder_url: str | None):
    """Build an authed BuilderClient, or emit a not-signed-in envelope + exit(1).

    A caller that already holds a Cloud JWT, such as the Developer Platform agent
    service forwarding the request's token, injects it via ``COMFY_BUILDER_TOKEN``,
    and that explicit token comes first. Otherwise ``from_credentials`` uses a
    Cloud JWT from ``COMFY_CLOUD_AUTH_TOKEN`` or a workspace API key from
    ``COMFY_CLOUD_API_KEY``, which a CI job sets, then the stored sign-in. Empty
    or whitespace-only values count as unset.
    """
    from comfy_cli.builder_api import BuilderAuthError, BuilderClient

    base_url = builder_url or os.environ.get("COMFY_BUILDER_URL") or DEFAULT_BUILDER_URL
    token = (os.environ.get("COMFY_BUILDER_TOKEN") or "").strip()
    if token:
        return BuilderClient(base_url, token)
    try:
        return BuilderClient.from_credentials(base_url)
    except BuilderAuthError as e:
        renderer.error(code="build_not_signed_in", message=str(e))
        raise typer.Exit(code=1) from e


#: comfy-builder refusals the caller can clear itself, keyed on the builder's own
#: ``error`` field under a 409. That field is the contract and its ``message`` is
#: explicitly rewordable, so matching the field beats matching a substring of the
#: body -- which would also break the day the body grows past the cap below. Each
#: row's ``message`` stands in only for a builder that sent none. Everything
#: absent from this table stays on ``build_builder_error``.
_BUILDER_REFUSALS: Final = {
    "RELEASE_LIMIT": {
        "code": "build_release_limit",
        "message": "the workspace already holds as many releases as its limit allows",
    },
    "RELEASE_IN_USE": {
        "code": "build_release_in_use",
        "message": "a deployment still references this release",
    },
    "BUILD_IN_USE": {
        "code": "build_in_use",
        "message": "a deployment still references one of this build's releases",
    },
    "BUILD_LIMIT": {
        "code": "build_limit",
        "message": "the workspace already holds as many builds as its limit allows, counting every member's builds",
    },
}

#: A hostile endpoint can be reached through the env-configurable base URL, so
#: nothing it sends reaches the envelope unbounded: the body is read under
#: ``_BUILDER_ERROR_READ``, excerpted into ``details.body`` at
#: ``_BUILDER_BODY_CAP``, and a carried message is capped at
#: ``_BUILDER_MESSAGE_CAP`` -- room enough for a long list of blocking
#: deployments and their prose without letting one endpoint decide how big an
#: envelope is. The message cap counts **bytes** (see ``_capped_message``),
#: because a cap on characters is one the sender picks the multiplier for: a
#: message of four-byte characters costs four times what it promises. The body
#: excerpt is a debugging aid rather than the envelope's payload, so it keeps its
#: cheaper slice and is bounded in turn by the byte-counted ``_BUILDER_ERROR_READ``.
#:
#: Bounded, not sanitized. What reaches a terminal is sanitized at the terminal
#: (``error_panel``); the envelope stays byte-faithful -- see
#: ``_report_builder_error``.
_BUILDER_BODY_CAP: Final = 1000
_BUILDER_MESSAGE_CAP: Final = 8 * 1024
_BUILDER_ERROR_READ: Final = 64 * 1024


def _capped_message(text: str) -> str:
    """``text`` truncated to ``_BUILDER_MESSAGE_CAP`` UTF-8 bytes, whole characters only.

    Slicing the ``str`` would cap Python characters instead, which bounds the
    envelope only for ASCII. Truncation happens on the encoded form and the
    partial character a byte cut can leave behind is dropped, so what the JSON
    writer receives is always decodable. Text that already fits is returned
    unchanged rather than round-tripped, so the common case stays byte-identical.
    """
    encoded = text.encode("utf-8", "replace")
    if len(encoded) <= _BUILDER_MESSAGE_CAP:
        return text
    return encoded[:_BUILDER_MESSAGE_CAP].decode("utf-8", "ignore")


def _capped_lines(heading: str, lines: list[str], where: str) -> str:
    """*heading* and as many whole *lines* as fit ``_BUILDER_MESSAGE_CAP``, then, when
    some did not fit, a line counting them that says *where* every one is listed.

    ``_capped_message`` would stop the last line mid-word with nothing to say the
    rest were dropped, and the pretty panel leaves ``details.invalid`` out, so the
    rest would be nowhere. Room for the count line is kept back at its longest,
    since how many are dropped is only known once the kept lines are chosen."""
    text = "\n".join([heading, *lines])
    if len(text.encode("utf-8", "replace")) <= _BUILDER_MESSAGE_CAP:
        return text
    more = "  ... and {} more; " + where
    room = _BUILDER_MESSAGE_CAP - len(heading.encode("utf-8", "replace")) - 1 - len(more.format(len(lines)).encode())
    kept = []
    for line in lines:
        room -= len(line.encode("utf-8", "replace")) + 1
        if room < 0:
            break
        kept.append(line)
    return "\n".join([heading, *kept, more.format(len(lines) - len(kept))])


#: Any URL in an exception's text, with its query string. Both shapes ``requests``
#: produces quote what they were talking to: ``raise_for_status`` gives the whole
#: URL ("... for url: https://host/o?sig=..."), while a ``ConnectionError`` gives
#: the path alone ("Max retries exceeded with url: /o?sig=..."), so both forms are
#: matched. The query is lazy-anchored to the FIRST ``?`` in the run, and must be
#: non-empty, so a sentence ending in a question mark is left alone.
_URL_QUERY_RE: Final = re.compile(r"(?:[a-z][a-z0-9+.\-]*://\S*?|/\S*?)\?\S+", re.IGNORECASE)


def _without_signed_query(e: BaseException) -> str:
    """``str(e)`` with the query string cut off every URL it quotes.

    ``upload_assets`` runs inside ``_builder_call``, and it talks to a presigned
    GCS PUT whose query string *is* the credential: an ordinary failed upload
    would otherwise write a still-valid ``X-Goog-Credential`` and
    ``X-Goog-Signature`` to stdout, into the JSON envelope, and into any CI log
    that captured either. Only the query comes off -- the host and the path are
    what make the failure diagnosable.

    This errs toward removing too much: a path with a legitimate ``?`` in it
    loses its tail. That is the correct bias for a redaction, and the same one
    ``tracking._scrub_value`` takes for a URL standing alone as a value.
    """
    return _URL_QUERY_RE.sub(lambda m: m.group(0).partition("?")[0], str(e))


def _report_builder_error(
    renderer,
    e,
    subject: Mapping[str, str] | None = None,
    hint: str | None = None,
    models: Sequence[Mapping] = (),
    *,
    on_release_limit: Callable[[], Mapping[str, Any]] | None = None,
) -> None:
    """Emit one error envelope for a builder failure. Prefers the limited-beta 403,
    then the builder's own error body (e.g. `INVALID_DEFINITION: …` or
    `PAYMENT_REQUIRED: …`) over urllib's opaque "HTTP Error 400", then the
    generic transport error.

    *subject* is the id the command was acting on, spread into every envelope
    that carries details, and spread first so it can never displace `status` or
    `body`. A mapped refusal needs it because clearing the state means deleting
    the named thing; a lost response needs it because retrying means naming the
    id the first attempt used. A call site that passes none invents nothing: the
    old `create` verb's orphan case is gone, because `push` writes the id into
    the spec on disk before it cuts, so a cut that fails afterwards leaves the id
    in the user's own file rather than only in this envelope.

    *hint* is the caller's chance to say what a retry of *this* call does, and it
    reaches only the two ambiguous outcomes — an unmapped builder error and a
    transport failure — where the envelope cannot say whether the write landed.
    The TLS, limited-beta and mapped-refusal branches keep their own remediation,
    which names a cause and a next step the call site does not know about.

    *on_release_limit* is read only for a ``RELEASE_LIMIT`` refusal outside the
    pretty panel, and the keys it returns join ``details`` beside the ones it
    always has. It must not raise: a cut's callers pass
    ``build_quota.release_limit_details``, which answers nothing when its reads
    fail."""
    import urllib.error

    from comfy_cli.http import tls_trust_hint, tls_verification_failed

    # Ahead of the transport clause below, whose hint ("check the builder URL and
    # your access") points away from a failure that is neither: the endpoint and
    # the credential are both fine and the CA store is the problem.
    # Redacted like the transport branch below: a verification failure on the
    # presigned blob PUT quotes that URL, whose query string is the credential.
    if tls_verification_failed(e):
        renderer.error(
            code="tls_verify_failed",
            message=f"TLS certificate verification failed: {_without_signed_query(e)}",
            hint=tls_trust_hint(),
        )
        return
    if isinstance(e, urllib.error.HTTPError):
        body = ""
        try:
            body = (e.read(_BUILDER_ERROR_READ) or b"").decode("utf-8", "replace")
        except Exception:
            pass
        # A 401 means the credential itself was refused, and a client built from the
        # sign-in has already tried a refresh, so the credential has to change. The
        # client knows which credential it sent, so it names the one to replace.
        if e.code == 401:
            from comfy_cli.builder_api import BuilderCredentialRefused

            renderer.error(
                code="build_not_signed_in",
                message="the builder refused the credential (401)",
                hint=e.hint if isinstance(e, BuilderCredentialRefused) else "run `comfy cloud login` first",
            )
            return
        if e.code == 403 and "FEATURE_NOT_ENABLED" in body:
            renderer.error(
                code="build_not_enabled",
                message="The developer platform is in limited beta and your account isn't enabled yet.",
            )
            return
        builder_error, builder_message = _builder_error_fields(body)
        # A definition the builder refused: its reasons lead, one per line, where the
        # generic branch below would lead with the code and leave the reasons in the
        # body excerpt as one JSON string. The caller's retry hint is dropped with it,
        # since only an edit clears this.
        if e.code == 400 and builder_error == "INVALID_DEFINITION":
            invalid = _named_models(_builder_invalid(body), models)
            if invalid or builder_message:
                details = {**(subject or {}), "status": e.code}
                if invalid and not renderer.is_pretty():
                    details["invalid"] = invalid
                lines = [
                    f"  {issue['field']}"
                    + (f" ({issue['model']})" if "model" in issue else "")
                    + f": {issue['reason']}"
                    for issue in invalid
                ]
                # Only the cut refuses a target or a blob, and neither is the definition.
                refused = "the build's definition" if _invalid_kinds(invalid) <= {"spec"} else "the release"
                # The list apart is only in JSON, so that is where the count line points.
                where = (
                    "read every one with `--json`" if renderer.is_pretty() else "read every one in `details.invalid`"
                )
                renderer.error(
                    code="build_definition_invalid",
                    message=(
                        _capped_lines(f"the builder refused {refused}:", lines, where)
                        if invalid
                        else _capped_message(builder_message)
                    ),
                    hint=_definition_invalid_hint(invalid),
                    details=details,
                )
                return
        # Every refusal in the table is 409 in the builder's contract and nothing else
        # sends them, so a mapped code under any other status came from something
        # that is not the builder and must not be answered with its remediation.
        refusal = _BUILDER_REFUSALS.get(builder_error) if e.code == 409 else None
        if refusal is not None:
            # The blocking deployment ids ride in the builder's prose and nowhere
            # else in its contract, so the message is carried unparsed under its
            # own cap: a regex over a rewordable sentence is a contract nobody
            # wrote, and the body excerpt would lose the tail of a long one.
            #
            # Carried BYTE-FAITHFULLY, and deliberately not sanitized. The
            # sanitizer's module docstring rules the JSON/NDJSON paths out, and
            # here the cost is concrete: its unterminated-introducer rule cuts
            # from a stray introducer to the end of the string, so one byte of
            # ordinary mojibake would silently delete every blocking id after it
            # -- the ids being the whole reason an agent reads this refusal.
            # Stripping buys nothing either, since `details.body` beside it
            # carries the same bytes raw. A terminal is protected where the
            # terminal is: `error_panel` sanitizes `message` and every details
            # row on the pretty path.
            details = {**(subject or {}), "status": e.code, "body": body[:_BUILDER_BODY_CAP]}
            # Like `details.invalid` above, a list for an agent: the panel would print it as one dense row.
            if builder_error == "RELEASE_LIMIT" and on_release_limit is not None and not renderer.is_pretty():
                details = {**on_release_limit(), **details}
            renderer.error(
                code=refusal["code"],
                message=_capped_message(builder_message or refusal["message"]),
                details=details,
            )
            return
        detail = _builder_msg(body) or getattr(e, "reason", None) or str(e)
        renderer.error(
            code="build_builder_error",
            message=f"builder call failed ({e.code}): {_capped_message(str(detail))}",
            hint=hint,
            details={**(subject or {}), "status": e.code, "body": body[:_BUILDER_BODY_CAP]},
        )
        return
    # A dropped connection, a reset or a timeout: the caller's own remediation is
    # to retry, which needs the id the lost attempt named. The exception is
    # redacted rather than interpolated raw -- a failed blob upload quotes its
    # presigned PUT URL, whose query string is a live credential (see
    # ``_without_signed_query``).
    renderer.error(
        code="build_builder_error",
        message=f"builder call failed: {_without_signed_query(e)}",
        hint=hint,
        details=dict(subject or {}),
    )


def _builder_call(
    renderer,
    fn,
    subject: Mapping[str, str] | None = None,
    *,
    hint: str | None = None,
    models: Sequence[Mapping] = (),
    on_release_limit: Callable[[], Mapping[str, Any]] | None = None,
):
    """Run a builder API call, mapping every failure class to one error envelope
    + exit(1) via _report_builder_error. *subject* names the id the command is
    acting on, so a refusal an agent must act on says which one.

    Never package inside *fn*. ``NodePackageError`` is a ``ValueError``, so the
    clause below would relabel a packaging failure as ``build_missing_input``
    and drop the node path from ``details`` — the contract
    ``_raise_node_package_error`` exists to hold. Package before the call.

    ``hint`` rides through to the builder-error and transport envelopes for calls
    whose failure leaves the caller unable to tell whether the write landed. See
    ``_CUT_RETRY_HINT``. ``models`` are the models of the definition the builder
    read, when the caller has them, so a refused ``models[<n>]`` names its model.
    ``on_release_limit`` is as for ``_report_builder_error``.
    """
    import urllib.error

    from comfy_cli.http import ResponseTooLarge

    try:
        return fn()
    except ResponseTooLarge as e:
        # Mostly the build log outgrowing even the raised logs cap; a clear message
        # beats an unhandled traceback.
        renderer.error(code="build_builder_error", message=f"builder response exceeded the client size cap ({e})")
        raise typer.Exit(code=1) from e
    # Transport before ValueError: ``requests.exceptions.MissingSchema``,
    # ``InvalidURL`` and ``InvalidSchema`` subclass both, and a malformed builder-supplied upload
    # URL is the builder's failure, reported redacted, not the caller's input.
    except (urllib.error.URLError, requests.RequestException, KeyError) as e:
        _report_builder_error(renderer, e, subject, hint, models, on_release_limit=on_release_limit)
        raise typer.Exit(code=1) from e
    # A response body that stalls past the timeout or drops mid-read is raised by
    # ``resp.read`` (``http.read_capped``), outside urllib's ``URLError`` wrapping of
    # the request itself. Report it as the same transport failure, not a traceback.
    except (TimeoutError, ConnectionError, http.client.IncompleteRead) as e:
        _report_builder_error(renderer, urllib.error.URLError(e), subject, hint, models)
        raise typer.Exit(code=1) from e
    except ValueError as e:
        renderer.error(code="build_missing_input", message=str(e))
        raise typer.Exit(code=1) from e


def _encodable(text: str) -> str:
    """``text`` with anything unencodable replaced, so it can reach stdout.

    A lone surrogate is legal in a JSON string and legal in a Python ``str``, but
    encoding one raises ``UnicodeEncodeError`` — a ``ValueError``, which the JSON
    writer's own except clause swallows, so a crafted ``message`` would cost the
    caller the whole envelope rather than one bad character. Scrubbed where the
    strings are produced, because that writer belongs to every command.
    """
    return text.encode("utf-8", "replace").decode("utf-8", "replace")


def _builder_error_fields(body: str) -> tuple[str, str]:
    """Split a builder JSON error body ({error, message}) into its two fields,
    or ``("", "")`` when the body isn't the expected shape.

    ``RecursionError`` is a ``RuntimeError``, so a deeply nested body escapes the
    ``ValueError`` clause and, uncaught, every clause up to the CLI — leaving the
    caller exit 1 and no envelope on any builder HTTP error path.
    """
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return "", ""
    if not isinstance(parsed, dict):
        return "", ""
    return (
        _encodable(str(parsed.get("error") or "").strip()),
        _encodable(str(parsed.get("message") or "").strip()),
    )


def _builder_invalid(body: str) -> list[dict[str, str]]:
    """The ``invalid`` list of a builder 400 (``[{field, reason}]``), dropping any
    entry in another shape, or ``[]`` when the body carries none."""
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return []
    raw = parsed.get("invalid") if isinstance(parsed, dict) else None
    if not isinstance(raw, list):
        return []
    return [
        {"field": _encodable(item["field"]), "reason": _encodable(item["reason"])}
        for item in raw
        if isinstance(item, dict) and isinstance(item.get("field"), str) and isinstance(item.get("reason"), str)
    ]


_MODEL_FIELD: Final = re.compile(r"models\[(\d+)\]")


def _named_models(invalid: list[dict[str, str]], models: Sequence[Mapping]) -> list[dict[str, str]]:
    """*invalid* with each ``models[<n>]`` issue naming its model as a local refusal
    does (``model_label``), when *models* are the ones the builder counted."""
    named = []
    for issue in invalid:
        match = _MODEL_FIELD.match(issue["field"])
        index = int(match[1]) if match else len(models)
        entry = models[index] if index < len(models) else None
        label = model_label(entry) if isinstance(entry, dict) else ""
        named.append({**issue, "model": _encodable(label)} if label else issue)
    return named


def _invalid_kinds(invalid: list[dict[str, str]]) -> set[str]:
    """What each refused field is about: ``targets`` for the cut's ``targets[<n>]``
    (the n-th ``--target``), ``blob`` for its ``blob:<id>``, ``spec`` for the rest."""
    return {
        "targets" if issue["field"].startswith("targets[") else "blob" if issue["field"].startswith("blob:") else "spec"
        for issue in invalid
    }


#: The fix for a ``targets[<n>]`` field, which releases_cut.go ``validateTargets``
#: returns for a repeated os/gpu pair or one the builder cannot build.
_TARGETS_HINT = (
    "a `targets[<n>]` field is the n-th `--target` value, counting from 0: drop a repeated one or "
    "pick one `comfy build refs build-targets` lists, then run the command again with those `--target` values"
)

#: The fix for a ``blob:<id>`` field. The cut checks a node's zip as well as a
#: model's file, and a push uploads again only a ``source: local`` entry without a
#: ``blobId``. Which kind the entry is lives in the spec, not here, so it covers both.
_BLOB_HINT = (
    "a `blob:<id>` field is a file the definition names (a model's file, a node's zip) that never "
    "reached the builder whole: delete that `blobId` from its entry in the spec, and if that entry has "
    "no `source: local`, give it `source: local` with a `localPath` to the model's file or the node's "
    "directory, or another source it can take (a model's `sourceUri`, a node's `registryVersion` or "
    "`repository`); then run `comfy build push`, which uploads a local file again and saves its new id"
)


def _definition_invalid_hint(invalid: list[dict[str, str]]) -> str | None:
    """The hint for a refused definition or release, or None for the registered one.
    The cut refuses a ``--target`` value and a file that never reached storage under
    the same code as the definition, and no edit to the spec's rules clears either, so
    each kind present names its own fix."""
    kinds = _invalid_kinds(invalid)
    if kinds <= {"spec"}:
        return None
    fixes = {
        "spec": "fix each named definition field in the spec and push it again",
        "targets": _TARGETS_HINT,
        "blob": _BLOB_HINT,
    }
    return "; ".join(fix for kind, fix in fixes.items() if kind in kinds)


def _builder_msg(body: str) -> str:
    """Pull ``"<error>: <message>"`` out of a builder JSON error body ({error, message}),
    or ``""`` when the body isn't the expected shape."""
    err, msg = _builder_error_fields(body)
    return f"{err}: {msg}".strip(": ").strip() if (err or msg) else ""


@dataclass(frozen=True, slots=True)
class _BuildScope:
    ctx: typer.Context
    path: str | None
    build_id: str | None


def _resolve_build_id(renderer, client, scope: _BuildScope) -> str:
    if scope.build_id is not None:
        return strip_namespace("build", scope.build_id)
    try:
        paths = resolve_build_paths(scope.path)
    except BuildSpecNotFoundError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    spec = _read_spec(renderer, paths.spec_file)
    return require_option(
        "--id",
        spec.get("id"),
        prompt_fn=lambda: _prompt_build_id(renderer, client),
        error_code="build_id_unknown",
        ctx=scope.ctx,
    )


_LIMIT_OPT = typer.Option(
    "--limit",
    min=1,
    max=MAX_LIMIT,
    help=f"Return at most this many rows, with a nextCursor to read on (default {DEFAULT_LIMIT}).",
)
_CURSOR_OPT = typer.Option("--cursor", help="Continue from the nextCursor a previous call returned.")


def _cursor_position(renderer, cursor: str | None) -> Position:
    try:
        return decode_cursor(cursor)
    except CursorInvalidError as error:
        renderer.error(
            code="build_missing_input",
            message=str(error),
            hint="pass the nextCursor value from the previous call unchanged, with the same filters",
            details={"invalid": ["--cursor"]},
        )
        raise typer.Exit(code=1) from error


def _page_fields(collected: Collected) -> dict:
    """``nextCursor`` and ``complete`` of a bounded read: complete when every page was read."""
    return {"nextCursor": collected.next_cursor, "complete": collected.complete}


def _more_note(renderer, collected: Collected, what: str) -> None:
    if renderer.is_pretty() and not collected.complete:
        renderer.info(f"More {what} may follow: pass --cursor {collected.next_cursor}")


def _build_row(build: dict) -> dict:
    return {**build, "build": namespaced("build", build.get("id"))}


def _release_row(release: dict, build_id: str | None) -> dict:
    owner = release.get("buildId") if isinstance(release.get("buildId"), str) else build_id
    return {**release, "release": namespaced("release", release.get("id")), "build": namespaced("build", owner)}


@app.command("ls", help="List the builds you can see: your own, or every member's on enterprise.")
@tracking.track_command("build")
def ls_cmd(
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Only Builds with exactly this name (case kept); every match is returned."),
    ] = None,
    limit: Annotated[int | None, _LIMIT_OPT] = None,
    cursor: Annotated[str | None, _CURSOR_OPT] = None,
):
    renderer = get_renderer()
    position = _cursor_position(renderer, cursor)
    client = _builder_client(renderer, builder_url)
    payload: dict
    if name is None and limit is None and cursor is None:
        builds = _builder_call(renderer, client.list_builds)
        payload = {"builds": [_build_row(build) for build in builds]}
        collected = None
    else:
        if name is not None:
            # The builder filters by exact name; each row is checked again, so a
            # builder that ignores the filter still yields only exact matches.
            def read() -> Collected:
                return collect(
                    client.iter_build_pages(name=name, limit=SEARCH_PAGE_SIZE, cursor=position.after),
                    lambda page: page.get("builds") or [],
                    position,
                    limit=limit or DEFAULT_LIMIT,
                    accept=lambda build: build.get("name") == name,
                    max_pages=SEARCH_MAX_PAGES,
                )
        else:

            def read() -> Collected:
                return collect(
                    client.iter_build_pages(limit=limit or DEFAULT_LIMIT, cursor=position.after),
                    lambda page: page.get("builds") or [],
                    position,
                    limit=limit or DEFAULT_LIMIT,
                    max_pages=SEARCH_MAX_PAGES,
                )

        collected = _builder_call(renderer, read)
        builds = collected.rows
        payload = {"builds": [_build_row(build) for build in builds], **_page_fields(collected)}
        if name is not None:
            payload["name"] = name
    if renderer.is_pretty():
        if not builds:
            renderer.info("No builds yet." if name is None else f"No Build is named {sanitize_markup(name)!r}.")
        for build in builds:
            renderer.print(f"  {build.get('id', '?')}  {build.get('name', '')}")
        if collected is not None:
            _more_note(renderer, collected, "builds")
    renderer.emit(payload, command="build ls")


@app.command("quota", help="Show the releases and active deployments the workspace holds, against its limits.")
@tracking.track_command("build")
def quota_cmd(builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None):
    from comfy_cli.deploy_api_errors import DeployAPIError
    from comfy_cli.http import ResponseTooLarge

    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    holders, visible = _builder_call(renderer, lambda: build_quota.release_holders(client))
    try:
        deploy = build_quota.deploy_client()
        rows = deploy.list_all_deployments()
    except DeployAPIError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    except (ResponseTooLarge, OSError, http.client.HTTPException) as error:
        renderer.error(code="deploy_server_error", message=str(error))
        raise typer.Exit(code=1) from error
    # The deploy read takes the deploy commands' URL, whatever moved the builder's.
    overridden = bool(builder_url or os.environ.get("COMFY_BUILDER_URL"))
    notes = [build_quota.builder_url_note(deploy.target.base_url)] if overridden else []
    if build_quota.signed_in_apart(deploy):
        notes.append(build_quota.SIGN_IN_NOTE)
    # A limit that cannot be read is unknown, and the counts still stand.
    build_limits = build_quota.best_effort(client.get_limits)
    deploy_limits = build_quota.best_effort(deploy.get_limits)
    payload = build_quota.quota_payload(
        holders, visible, len(build_quota.active_deployments(rows)), build_limits, deploy_limits, notes=notes
    )
    if renderer.is_pretty():
        renderer.info(build_quota.usage_line("Releases", payload["releases"]))
        renderer.info(build_quota.usage_line("Active deployments", payload["activeDeployments"]))
        for note in (build_quota.count_note(build_limits, deploy_limits), *notes):
            if note:
                renderer.info(f"Note: {note}.")
    renderer.emit(payload, command="build quota")


@app.command("show", help="Show a build and its full definition.")
@tracking.track_command("build")
def show_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[str | None, typer.Option("--id", help="Show this Build id instead of the spec's id.")] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    selected_build_id = _resolve_build_id(renderer, client, _BuildScope(ctx, path, build_id))
    dist = _builder_call(renderer, lambda: client.get_build(selected_build_id))
    if renderer.is_pretty():
        renderer.console().print_json(json.dumps(dist))
    renderer.emit(dist, command="build show")


_RELEASE_POLL_SECONDS = 2.0
#: Failed polls in a row a watch rides out before it ends: transport failures and
#: answers too damaged to read, counted together. With the backoff in
#: ``_poll_call``, about a minute of outage.
_POLL_TRANSPORT_MISSES = 5


#: Sorts below every usable timestamp, so a release the builder dated badly loses
#: the tiebreak instead of winning it on a value nobody can read. A Go zero
#: ``time.Time`` marshals to ``0001-01-01T00:00:00Z`` and ties with it, which is
#: the same answer: neither row carries a date worth ordering on.
_UNDATED: Final = datetime.min.replace(tzinfo=timezone.utc)


def _release_order(release: dict) -> tuple[int, datetime]:
    """Order releases by version, breaking ties on the instant they were cut.

    The instant, not its spelling: the builder marshals Go ``time.Time``, whose
    trailing-zero trimming leaves the fractional part a variable width, and
    comparing those as text sorts a whole-second ``...:16Z`` above the strictly
    later ``...:16.5Z`` — ``.`` precedes ``Z`` in ASCII.
    """
    version = release.get("version")
    created_at = release.get("createdAt")
    try:
        created = parse_rfc3339(created_at) if isinstance(created_at, str) else _UNDATED
    except ValueError:
        created = _UNDATED
    return (version if isinstance(version, int) else -1, created)


def _newest_release_id(renderer, client, build_id: str) -> str:
    releases = _builder_call(renderer, lambda: client.list_releases(build_id))
    if not releases:
        renderer.error(
            code="build_release_not_found",
            message=f"Build {build_id} has no releases.",
            hint=f"run `comfy build release create --target {TARGET_FORM}` first",
            details={"buildId": build_id},
        )
        raise typer.Exit(code=1)
    release_id = max(releases, key=_release_order).get("id")
    if not isinstance(release_id, str) or not release_id:
        renderer.error(
            code="build_builder_error",
            message="the builder returned a release without an id.",
            details={"buildId": build_id},
        )
        raise typer.Exit(code=1)
    return release_id


def _path_shaped(value: str) -> bool:
    """Whether ``value`` is spelled like a path, whatever is on disk.

    `.` and `..`, anything with a path separator, and a `.yaml`/`.json` name (the
    suffixes `resolve_build_paths` reads as a spec file) can never be one release
    id, so they are classified by spelling alone, like `build_paths` classifies
    PATH: one argument means one thing whether or not it exists.
    """
    separators = {"/", os.sep, os.altsep} - {None}
    return (
        value in {".", ".."}
        or any(separator in value for separator in separators)
        or Path(value).suffix in SPEC_SUFFIXES
    )


def _spec_behind(release: str, *, path_shaped: bool) -> tuple[Path | None, bool]:
    """The spec file RELEASE names when read as a PATH, and whether it is there.

    Runs on every RELEASE given without a PATH, ids included, so for a bare
    name it never raises: `Path.is_file` only swallows "not found", and an id
    over 255 characters (file name too long), one naming a folder the caller
    cannot read (`PermissionError`) or a `~name` with no such user
    (`expanduser` raises `RuntimeError`) would otherwise fail the read with a
    traceback. Any of those is "no spec here"; the spec path is ``None`` when it
    cannot even be resolved.

    A ``path_shaped`` RELEASE is a path whatever is on disk, so an error from
    looking at its spec file raises, as it does for the same path given as
    PATH (`release ls locked/`): a spec in a folder the caller cannot read is
    there, and must not be reported as missing.
    """
    try:
        spec_file = resolve_build_paths(release, require_spec=False).spec_file
    except (OSError, ValueError, RuntimeError):
        return None, False
    if path_shaped:
        return spec_file, spec_file.is_file()
    try:
        return spec_file, spec_file.is_file()
    except (OSError, ValueError):
        return spec_file, False


def _release_or_path(
    renderer, release: str | None, path: str | None, build_id: str | None
) -> tuple[str | None, str | None]:
    """Split the read verbs' ``[RELEASE] [PATH]`` into what the caller meant.

    Every sibling verb (`release create`, `release ls`, `build show`, `deploy
    up`) takes a path first, defaulting to `.`, so `release show .` is the
    natural thing to type. Read as a release id, `.` reached the builder as
    `GET /v1/releases/.`, the dot segment collapsed onto the collection, and
    the caller got an opaque 302.

    So with no PATH after it, RELEASE is a path when it looks like one: spelled
    like a path (`_path_shaped`), or a bare name of a folder that holds a build
    spec. A bare name that merely matches some file or folder in the cwd stays a
    release id: the builder's failure text tells callers to run `comfy build
    release logs <versionId> --target ...` with no PATH. A path-shaped RELEASE
    with no spec behind it fails as `build_spec_not_found` here, before any
    request, rather than travelling to the builder as an id (unless `--id`
    names the Build, when PATH is never read, so it is not probed either).

    Whatever id is left is refused when it is blank, only dots, or holds a path
    separator: the read client joins it into the URL unencoded (`Target.url`
    only strips slashes off the ends), so a dot segment aims the read at the
    collection or its parent and a separator at another route. Refused here,
    above the client, so the first envelope is the actionable one rather than a
    sign-in prompt.
    """
    if release is None:
        return None, path
    if release.startswith("release:"):
        # A namespaced id is an id, however it is spelled.
        release = release[len("release:") :]
    elif path is None and release.strip():
        path_shaped = _path_shaped(release)
        if path_shaped and build_id is not None:
            # `--id` picks the Build, and PATH is never read then, so a path
            # is as harmless here as it is after the release id. Checked
            # before the probe, which raises on a path it cannot look at.
            return None, release
        spec_file, has_spec = _spec_behind(release, path_shaped=path_shaped)
        if has_spec:
            return None, release
        if path_shaped:
            if spec_file is not None:
                error = BuildSpecNotFoundError(spec_file)
                renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
                raise typer.Exit(code=1)
            # No spec path to report (`~nosuchuser/x` names no home folder),
            # so it falls to the path-shaped refusal below.
    release = release.strip()
    if not release or set(release) == {"."} or _path_shaped(release):
        renderer.error(
            code="build_missing_input",
            message="RELEASE must name one release, not a path, a blank or a dot-only path segment.",
            hint="pass the release id shown by `comfy build release ls`, or only a build path to read its newest release",
            details={"invalid": [release]},
        )
        raise typer.Exit(code=1)
    return release, path


def _selected_release_id(renderer, client, scope: _BuildScope, release: str | None) -> str:
    if release is not None:
        return release
    return _newest_release_id(renderer, client, _resolve_build_id(renderer, client, scope))


#: The exit a watch that lost its sign-in ends with, as `comfy deploy`'s watches do
#: (``deploy_runtime.EXIT_WATCH_LOST``): only the watch ended, so it must not exit 1,
#: which says the release failed. 75 is EX_TEMPFAIL in sysexits.h.
_EXIT_WATCH_LOST: Final = 75


def _watched_release(renderer, client, release_id: str) -> dict:
    """One read of a release this command has already cut.

    The builder accepted the cut with this sign-in, so a 401 session recovery did
    not clear ends the watch while a refreshable sign-in remains stored. The
    release may continue remotely. A key, a handed token, or a sign-in without
    a refresh token keeps ``build_not_signed_in``.
    """
    from comfy_cli import credentials
    from comfy_cli.builder_api import BuilderCredentialRefused

    try:
        return client.get_release(release_id)
    except BuilderCredentialRefused as error:
        if not credentials.sign_in_still_stored(getattr(client, "sign_in_base_url", None)):
            raise
        renderer.error(
            code="watch_auth_lost",
            message=f"the builder refused the sign-in (401) after attempting session recovery; "
            f"release {release_id} may still be building on the server",
            hint=f"read it with `comfy build release show {release_id}` until its status is complete or stopped; "
            "the stored sign-in was preserved",
            details={"releaseId": release_id},
            exit_code=_EXIT_WATCH_LOST,
        )
        raise typer.Exit(code=_EXIT_WATCH_LOST) from error


def _poll_call(renderer, fn, usable=None):
    """``_builder_call`` for one poll of a watch, which a single timed-out or
    dropped request must not end: the release keeps building either way. A
    transport failure sleeps and polls again, up to ``_POLL_TRANSPORT_MISSES`` in
    a row; the builder's own answer (an ``HTTPError``) and every other failure
    still end the watch on the first one, through the same envelope.

    The builder client is urllib-only: a connect timeout arrives wrapped in a
    ``URLError``, a timeout or reset while awaiting the response arrives bare, and
    a connection closed partway through the body arrives as ``IncompleteRead``.
    A certificate the CA store refuses also arrives as a ``URLError``, but it
    will be refused again, so it ends the watch at once with its trust hint.
    A fixed-length body cut short arrives as no error at all: the HTTP layer
    returns the partial bytes, which parse as ``{}``. So an answer ``usable``
    rejects counts as a miss in the same run, and the last one ends the watch."""
    from comfy_cli.http import tls_verification_failed

    def attempt():
        for miss in range(1, _POLL_TRANSPORT_MISSES + 1):
            try:
                answer = fn()
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as e:
                if isinstance(e, urllib.error.HTTPError) or tls_verification_failed(e):
                    raise
                if miss == _POLL_TRANSPORT_MISSES:
                    if isinstance(e, urllib.error.URLError):
                        raise
                    # Wrapped, or a bare one would escape ``_builder_call`` as a traceback.
                    raise urllib.error.URLError(e) from e
                renderer.warn(f"builder unreachable ({e}); polling again ({miss}/{_POLL_TRANSPORT_MISSES - 1})")
            else:
                if usable is None or usable(answer):
                    return answer
                if miss == _POLL_TRANSPORT_MISSES:
                    renderer.error(
                        code="build_builder_error",
                        message=f"the builder sent no readable answer in {miss} polls in a row.",
                    )
                    raise typer.Exit(code=1)
                renderer.warn(f"builder answer unreadable; polling again ({miss}/{_POLL_TRANSPORT_MISSES - 1})")
            time.sleep(min(_RELEASE_POLL_SECONDS * 2**miss, 30.0))

    return _builder_call(renderer, attempt)


def _readable_log(answer) -> bool:
    """The builder always sends ``log``, empty when none was captured yet, so an
    answer without one is a body cut short."""
    return isinstance(answer, dict) and isinstance(answer.get("log"), str)


def _poll_status(renderer, client, release_id: str) -> dict:
    """One status read of a watch. An answer with no status string is unreadable
    and polled again; a whole answer naming an unknown status is the builder's
    word and ends the watch at the caller."""
    return _poll_call(
        renderer,
        lambda: _watched_release(renderer, client, release_id),
        usable=lambda release: isinstance(release, dict) and isinstance(release.get("status"), str),
    )


def _poll_release(renderer, client, release_id: str) -> dict:
    while True:
        release = _poll_status(renderer, client, release_id)
        status = release.get("status")
        if renderer.is_pretty():
            renderer.info(f"release {release_id}: {status}")
        match status:
            case "complete" | "stopped":
                return release
            case "queued" | "building" | "stopping":
                time.sleep(_RELEASE_POLL_SECONDS)
            case _:
                renderer.error(
                    code="build_builder_error",
                    message=f"the builder returned unknown release status {status!r}.",
                    details={"releaseId": release_id, "status": status},
                )
                raise typer.Exit(code=1)


def _release_failed(release: dict) -> bool:
    counts = release.get("artifactCounts")
    failed = counts.get("failed") if isinstance(counts, dict) else None
    return isinstance(failed, int) and failed > 0


# A cut that fails after the request went out is ambiguous: the builder may have
# committed the release and lost the response. It dedupes on the definition's content
# hash scoped to the Build and re-drives the enqueue of a release it committed but
# never queued, so the retry is the repair and not a second cut. "Spec unchanged" is
# load-bearing — the hash is over the definition, so a `push` in between does cut again.
_CUT_RETRY_HINT = (
    "a cut is idempotent — the builder dedupes on the definition's content hash, so re-running this exact "
    "command with the spec unchanged returns the same release rather than cutting a second one; "
    "`comfy build release ls` shows what exists"
)


def _refuse_cut_without_comfy_version(renderer, client, path: str | None, build_id: str) -> None:
    """Refuse a cut from a spec that sets no ``baseComfyVersion`` when the Build
    it names has none either. The builder cuts its own definition, which another
    writer may have given a version the local spec lacks, so a spec without one
    is checked against the Build before refusing. With ``--id`` there may be no
    spec, and the builder answers for the Build it names."""
    try:
        paths = resolve_build_paths(path)
    except BuildSpecNotFoundError:
        return
    spec = _read_spec(renderer, paths.spec_file)
    if not spec.get("id") or spec["definition"].get("baseComfyVersion"):
        return
    remote = _builder_call(renderer, lambda: client.get_build(build_id))
    definition = remote.get("definition") if isinstance(remote, dict) else None
    if isinstance(definition, dict) and definition.get("baseComfyVersion"):
        return
    renderer.error(
        code="build_comfy_version_missing",
        message=f"the spec at {paths.spec_file} sets no ComfyUI version (baseComfyVersion), and a release needs one.",
        hint="run `comfy build update --comfy-version <ref>`, then `comfy build push`, then cut again",
        details={"path": str(paths.spec_file)},
    )
    raise typer.Exit(code=1)


@release_app.command("create", help="Cut a release from the current Build.")
@tracking.track_command("build")
def release_create(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[
        str | None, typer.Option("--id", help="Cut from this Build id instead of the spec's id.")
    ] = None,
    target: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            help=f"Build target, as {TARGET_FORM} (e.g. linux/nvidia). Repeatable and required.",
        ),
    ] = None,
    watch: Annotated[bool, typer.Option("--watch", help="Poll the release until every target is terminal.")] = False,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    targets = _parse_release_targets(renderer, target or ())
    if not targets:
        targets = _parse_release_targets(
            renderer,
            require_option(
                "--target",
                None,
                prompt_fn=lambda: _prompt_release_targets(renderer, builder_url),
                error_code="build_missing_input",
                ctx=ctx,
            ),
        )
    client = _builder_client(renderer, builder_url)
    selected_build_id = _resolve_build_id(renderer, client, _BuildScope(ctx, path, build_id))
    if build_id is None:
        _refuse_cut_without_comfy_version(renderer, client, path, selected_build_id)
    requested = [item.as_wire() for item in targets]
    release_id, status_url = _builder_call(
        renderer,
        lambda: client.create_release(selected_build_id, requested),
        {"buildId": selected_build_id},
        hint=_CUT_RETRY_HINT,
        on_release_limit=lambda: build_quota.release_limit_details(client),
    )
    payload = {
        "buildId": selected_build_id,
        "releaseId": release_id,
        "statusUrl": status_url,
        "targets": requested,
        "watched": watch,
    }
    if renderer.is_pretty():
        renderer.success(f"Cut release {release_id}")
        renderer.print(f"  status: {status_url}")
    if watch:
        release = _poll_release(renderer, client, release_id)
        payload["release"] = release
        if release.get("status") == "stopped":
            renderer.error(
                code="build_stopped",
                message=f"release {release_id} was stopped.",
                hint=f"inspect it with `comfy build release show {release_id}` and read its target logs",
                details={
                    "releaseId": release_id,
                    "status": "stopped",
                    "artifactCounts": release.get("artifactCounts"),
                },
            )
            raise typer.Exit(code=1)
        if _release_failed(release):
            renderer.error(
                code="build_builder_error",
                message=f"release {release_id} completed with failed targets.",
                details={"releaseId": release_id, "artifactCounts": release.get("artifactCounts")},
            )
            raise typer.Exit(code=1)
    renderer.emit(payload, command="build release create", changed=True)


@release_app.command("ls", help="List the current Build's releases.")
@tracking.track_command("build")
def release_ls(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[
        str | None, typer.Option("--id", help="List releases for this Build id (or build:<id>); no folder needed.")
    ] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
    limit: Annotated[int | None, _LIMIT_OPT] = None,
    cursor: Annotated[str | None, _CURSOR_OPT] = None,
):
    renderer = get_renderer()
    position = _cursor_position(renderer, cursor)
    client = _builder_client(renderer, builder_url)
    selected_build_id = _resolve_build_id(renderer, client, _BuildScope(ctx, path, build_id))
    collected = None
    if limit is None and cursor is None:
        releases = _builder_call(renderer, lambda: client.list_releases(selected_build_id))
    else:
        collected = _builder_call(
            renderer,
            lambda: collect(
                client.iter_release_pages(selected_build_id, limit=limit or DEFAULT_LIMIT, cursor=position.after),
                lambda page: page.get("releases") or page.get("versions") or [],
                position,
                limit=limit or DEFAULT_LIMIT,
                max_pages=SEARCH_MAX_PAGES,
            ),
        )
        releases = collected.rows
    if renderer.is_pretty():
        if not releases:
            renderer.info("No releases yet.")
        for release in releases:
            renderer.print(f"  {release.get('id', '?')}  {release.get('status', '')}")
        if collected is not None:
            _more_note(renderer, collected, "releases")
    payload = {
        "buildId": selected_build_id,
        "build": namespaced("build", selected_build_id),
        "releases": [_release_row(release, selected_build_id) for release in releases],
    }
    if collected is not None:
        payload.update(_page_fields(collected))
    renderer.emit(payload, command="build release ls")


@release_app.command("show", help="Show a release's per-target build status.")
@tracking.track_command("build")
def release_show(
    ctx: typer.Context,
    release: Annotated[
        str | None,
        typer.Argument(
            help="Release id, or a build path (`.`, one with a `/`, or a folder holding comfy-build.yaml). "
            "Default: the current Build's newest release."
        ),
    ] = None,
    path: Annotated[
        str | None, typer.Argument(help="Build spec path used when RELEASE is omitted or is itself a path.")
    ] = None,
    build_id: Annotated[str | None, typer.Option("--id", help="Resolve the newest release from this Build id.")] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    release, path = _release_or_path(renderer, release, path, build_id)
    client = _builder_client(renderer, builder_url)
    release_id = _selected_release_id(renderer, client, _BuildScope(ctx, path, build_id), release)
    detail = _builder_call(renderer, lambda: client.get_release(release_id))
    if renderer.is_pretty():
        renderer.console().print_json(json.dumps(detail))
    renderer.emit(
        {
            **detail,
            "release": namespaced("release", detail.get("id") or release_id),
            "build": namespaced("build", detail.get("buildId")),
        },
        command="build release show",
    )


#: ``--tail`` bounds: a line count, and a character cap so one huge line stays bounded too.
_LOG_TAIL_MAX_LINES: Final = 10000
_LOG_TAIL_MAX_CHARS: Final = 64 * 1024


@release_app.command("logs", help="Read one target's release build log.")
@tracking.track_command("build")
def release_logs(
    ctx: typer.Context,
    release: Annotated[
        str | None,
        typer.Argument(
            help="Release id, or a build path (`.`, one with a `/`, or a folder holding comfy-build.yaml). "
            "Default: the current Build's newest release."
        ),
    ] = None,
    path: Annotated[
        str | None, typer.Argument(help="Build spec path used when RELEASE is omitted or is itself a path.")
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            "--target",
            help=f"Target whose log to read, as {TARGET_FORM} (e.g. linux/nvidia). Default: the builder picks one.",
        ),
    ] = None,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Tail until every target is terminal.")] = False,
    build_id: Annotated[str | None, typer.Option("--id", help="Resolve the newest release from this Build id.")] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
    tail: Annotated[
        int | None,
        typer.Option(
            "--tail",
            min=1,
            max=_LOG_TAIL_MAX_LINES,
            help=f"Return only the log's last N lines, at most {_LOG_TAIL_MAX_CHARS} characters "
            "(with --follow, of the final log).",
        ),
    ] = None,
):
    renderer = get_renderer()
    release, path = _release_or_path(renderer, release, path, build_id)
    selected_target = _parse_release_targets(renderer, [target])[0] if target is not None else None
    client = _builder_client(renderer, builder_url)
    release_id = _selected_release_id(renderer, client, _BuildScope(ctx, path, build_id), release)
    previous_log = ""
    content: dict = {}
    complete = False

    def read_log() -> dict:
        if selected_target is None:
            return client.get_release_logs(release_id)
        return client.get_release_logs(release_id, os=selected_target.os, gpu=selected_target.gpu)

    while True:
        # Only a follow is a watch; a single read fails fast like every other command.
        # A body cut short inside its Content-Length parses as `{}` rather than
        # raising. Before any whole log is in hand the follow polls again, as for
        # a status read; after, publishing it would drop the log already read and
        # fail `build_release_logs.json`, so the last whole log stands until a
        # later read replaces it.
        if follow:
            had_log = _readable_log(content)
            read = _poll_call(renderer, read_log, usable=lambda answer: had_log or _readable_log(answer))
        else:
            read = _builder_call(renderer, read_log)
        if _readable_log(read) or not content:
            content = read
        elif complete:
            renderer.warn(
                "the final log read came back incomplete; showing the log read before the release became terminal"
            )
        log = content.get("log", "")
        if tail is not None and not follow and isinstance(log, str):
            log = _log_tail(log, tail)[0]
        if renderer.is_pretty() and isinstance(log, str) and log:
            renderer.print(log[len(previous_log) :] if log.startswith(previous_log) else log)
            previous_log = log
        if not follow or complete:
            break
        detail = _poll_status(renderer, client, release_id)
        match detail.get("status"):
            case "complete" | "stopped":
                # The log above may predate terminal settlement (a retried status read
                # widens that gap), so read it once more for the final lines.
                complete = True
            case "queued" | "building" | "stopping":
                time.sleep(_RELEASE_POLL_SECONDS)
            case status:
                renderer.error(
                    code="build_builder_error",
                    message=f"the builder returned unknown release status {status!r}.",
                    details={"releaseId": release_id, "status": status},
                )
                raise typer.Exit(code=1)
    if renderer.is_pretty() and not previous_log:
        renderer.print("(no build log captured yet)")
    if content.get("truncated"):
        renderer.warn("log truncated (head and tail kept; middle dropped)")
    # The body is the builder's, and a server predating the version-to-release
    # rename keys the id `versionId`. `build_release_logs.json` requires
    # `releaseId`, so emitting the body untouched would publish a payload that
    # fails this CLI's own schema. The id is already known either way.
    content.pop("versionId", None)
    payload = {**content, "releaseId": release_id, "release": namespaced("release", release_id)}
    if tail is not None:
        log = content.get("log")
        tailed, omitted = _log_tail(log if isinstance(log, str) else "", tail)
        payload.update(log=tailed, tail={"lines": tail, "omittedLines": omitted})
    renderer.emit(payload, command="build release logs")


def _log_tail(log: str, lines: int) -> tuple[str, int]:
    """The last ``lines`` lines of ``log`` within ``_LOG_TAIL_MAX_CHARS``, and how many lines were left out."""
    kept = log.splitlines(keepends=True)
    omitted = max(0, len(kept) - lines)
    text = "".join(kept[omitted:])
    if len(text) > _LOG_TAIL_MAX_CHARS:
        text = text[-_LOG_TAIL_MAX_CHARS:]
        omitted = len(kept) - len(text.splitlines())
    return text, omitted


@app.command("validate", help="Validate the local comfy-build spec without contacting the builder.")
@tracking.track_command("build")
def validate_cmd(
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    remote: Annotated[
        bool,
        typer.Option(
            "--remote",
            help="Also look up public model-source candidates on the builder (requires sign-in), and send one "
            "HEAD to each model's https sourceUri that has a sha256, to compare the hash its host states. "
            "Those HEADs go to the model hosts and share a 15-second budget.",
        ),
    ] = False,
    models_dir: Annotated[
        str | None,
        typer.Option("--models-dir", help="Models folder used to resolve model localPath values."),
    ] = None,
    custom_nodes_dir: Annotated[
        str | None,
        typer.Option("--custom-nodes-dir", help="Custom-nodes folder used to resolve node localPath values."),
    ] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url) if remote else None
    try:
        paths = resolve_build_paths(
            path,
            overrides=InstallOverrides.from_options(models_dir, custom_nodes_dir),
        )
    except BuildSpecNotFoundError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    spec = _read_spec(renderer, paths.spec_file)
    directories = _model_directories(renderer, client, spec)
    try:
        wire_definition = validate_local_build_spec(spec, paths, model_directories=directories)
    except BuildSpecInvalidError as error:
        _raise_spec_invalid(renderer, error, paths.spec_file)

    result = {
        "spec_file": str(paths.spec_file),
        "remote": remote,
        "wire_definition": wire_definition,
        "model_lookups": [],
        "warnings": _definition_warnings(wire_definition, "spec"),
    }
    if _has_models(spec):
        result["folder_case_checked"] = directories is not None
    if client is not None:
        probe = _SourceProbe()
        lookups = _builder_call(
            renderer,
            lambda: lookup_public_model_sources(wire_definition, client.resolve_models, probe),
        )
        result["model_lookups"] = [lookup.as_json() for lookup in lookups]
        if probe.skipped:
            renderer.info(
                f"the link checks used their {_SOURCE_PROBE_BUDGET:g}-second budget, so {probe.skipped} "
                f"model{'s' if probe.skipped != 1 else ''} got the filename lookup without one"
            )
    if renderer.is_pretty():
        renderer.success(f"Build spec is valid → {paths.spec_file}")
        for warning in result["warnings"]:
            renderer.warn(warning["message"])
        # A failed read of the list has already said so.
        if client is None and _has_models(spec):
            renderer.info(f"validate reads the builder's folder list only with --remote, so {_FOLDER_CASE_UNCHECKED}.")
        for lookup in result["model_lookups"]:
            label = lookup["filename"] or lookup["entry"]
            detail = f": {lookup['error']}" if lookup.get("error") else ""
            if lookup["state"] == "declared_mismatch":
                renderer.warn(f"declared_mismatch  {label}: its sourceUri states sha256 {lookup['sourceSha256']}")
                continue
            renderer.info(f"{lookup['state']}  {label}{detail}")
    renderer.emit(result, command="build validate")


#: How long one model link may take to answer the HEAD that reads its hash.
_SOURCE_HEAD_TIMEOUT = 5.0
#: How long all the link HEADs of one `validate --remote` may take together.
_SOURCE_PROBE_BUDGET = 15.0


class _SourceProbe:
    """``_source_sha256`` under one time budget shared by every link in a spec.
    Each HEAD gets what is left, up to its own timeout, measured over the whole
    request (connect, TLS and headers) rather than per socket read; a HEAD still
    running then is abandoned. Once the budget is spent a link is not asked, is
    counted in ``skipped``, and gets the filename lookup."""

    def __init__(self, budget: float = _SOURCE_PROBE_BUDGET) -> None:
        self._deadline = time.monotonic() + budget
        self.skipped = 0

    def __call__(self, uri: str) -> str | None:
        from comfy_cli.http import https_without_userinfo

        if not https_without_userinfo(uri):
            return None
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            self.skipped += 1
            return None
        return _source_sha256(uri, timeout=min(_SOURCE_HEAD_TIMEOUT, remaining))


def _source_sha256(uri: str, *, timeout: float = _SOURCE_HEAD_TIMEOUT) -> str | None:
    """Only ``X-Linked-Etag`` counts, as in the builder's verifier: a plain ``ETag``
    can be 64 hex characters and not a sha256 (ADR-BUILD-VALIDATION-0015)."""
    from comfy_cli.http import head_headers

    headers = head_headers(uri, timeout=timeout)
    if headers is None:
        return None
    value = (headers.get("X-Linked-Etag") or "").strip().removeprefix("W/").strip('"').lower()
    return value if re.fullmatch(r"[0-9a-f]{64}", value) else None


@app.command("delete", help="Delete a build (soft-delete).")
@tracking.track_command("build")
def delete_cmd(
    ctx: typer.Context,
    path: Annotated[
        str | None,
        typer.Argument(help="ComfyUI install directory or build spec path. Default: the current directory."),
    ] = None,
    build_id: Annotated[str | None, typer.Option("--id", help="Delete this Build id instead of the spec's id.")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    selected_build_id = _resolve_build_id(renderer, client, _BuildScope(ctx, path, build_id))
    if not confirm(
        f"Delete build {selected_build_id}?",
        yes=yes,
        error_code="build_delete_needs_confirm",
        details={"buildId": selected_build_id},
        ctx=ctx,
    ):
        # Declining needs a prompt, and a prompt needs pretty mode, where `emit`
        # is a no-op; a machine caller is refused above with
        # `build_delete_needs_confirm` rather than reaching this branch.
        renderer.info("Aborted.")
        return
    _builder_call(renderer, lambda: client.delete_build(selected_build_id), {"buildId": selected_build_id})
    if renderer.is_pretty():
        renderer.success(f"Deleted build {selected_build_id}")
    renderer.emit({"buildId": selected_build_id, "deleted": True}, command="build delete", changed=True)


def as_snapshot_envelope(data: dict) -> dict:
    """Wrap a bare Desktop snapshot in the envelope the importer requires.

    Desktop writes one snapshot per file under `.launcher/snapshots/`, and only
    its export action wraps them. The importer takes the wrapped shape, so the
    file a user actually has on disk is refused as not a Desktop export."""
    if data.get("type") or "snapshots" in data:
        return data
    if "customNodes" not in data and "pipPackages" not in data:
        return data
    return {"type": "comfyui-desktop-2-snapshot", "version": 2, "snapshots": [data]}


@refs_app.command("resolve", help="Resolve model filenames to public download candidates (HF/CivitAI).")
@tracking.track_command("build")
def resolve_cmd(
    filenames: Annotated[list[str], typer.Argument(help="Model filenames to resolve.")],
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    # The builder caps /v1/models/resolve at 32 filenames per call; batch so a large
    # argument list doesn't 400.
    results = _builder_call(
        renderer,
        lambda: [r for batch in _chunks(list(filenames), _RESOLVE_BATCH) for r in client.resolve_models(batch)],
    )
    if renderer.is_pretty():
        renderer.console().print_json(json.dumps(results))
    renderer.emit({"results": results}, command="build refs resolve")


@refs_app.command("base-images", help="List the curated base images a build can build on.")
@tracking.track_command("build")
def base_images_cmd(builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    images = _builder_call(renderer, client.list_base_images)
    if renderer.is_pretty():
        renderer.console().print_json(json.dumps(images))
    renderer.emit({"baseImages": images}, command="build refs base-images")


@refs_app.command("build-targets", help="List the build targets (os/gpu) a version can be cut for.")
@tracking.track_command("build")
def build_targets_cmd(builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    targets = _builder_call(renderer, client.list_build_targets)
    if renderer.is_pretty():
        renderer.console().print_json(json.dumps(targets))
    renderer.emit({"targets": targets}, command="build refs build-targets")


@refs_app.command("model-dirs", help="List the model directories a model may be placed in.")
@tracking.track_command("build")
def model_dirs_cmd(builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None):
    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    dirs = _builder_call(renderer, client.list_model_directories)
    if renderer.is_pretty():
        for d in dirs:
            renderer.print(f"  {d}")
    renderer.emit({"directories": dirs}, command="build refs model-dirs")


@release_app.command("manifest", help="Show a release's models and runtime policies.")
@tracking.track_command("build")
def release_manifest(
    ctx: typer.Context,
    release: Annotated[
        str | None,
        typer.Argument(
            help="Release id, or a build path (`.`, one with a `/`, or a folder holding comfy-build.yaml). "
            "Default: the current Build's newest release."
        ),
    ] = None,
    path: Annotated[
        str | None, typer.Argument(help="Build spec path used when RELEASE is omitted or is itself a path.")
    ] = None,
    build_id: Annotated[str | None, typer.Option("--id", help="Resolve the newest release from this Build id.")] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    renderer = get_renderer()
    release, path = _release_or_path(renderer, release, path, build_id)
    client = _builder_client(renderer, builder_url)
    release_id = _selected_release_id(renderer, client, _BuildScope(ctx, path, build_id), release)
    manifest = _builder_call(renderer, lambda: client.get_release_manifest(release_id))
    if renderer.is_pretty():
        renderer.console().print_json(json.dumps(manifest))
    renderer.emit(manifest, command="build release manifest")


def _catalog_rows(object_info: Mapping, query: str | None) -> list[dict]:
    """Node classes of ``object_info`` in the catalogue's own order, matching ``query`` case-insensitively
    against the class name or its display name."""
    needle = query.casefold() if query else None
    rows = []
    for class_name, info in object_info.items():
        info = info if isinstance(info, Mapping) else {}
        display = info.get("display_name") if isinstance(info.get("display_name"), str) else None
        if needle is not None and needle not in class_name.casefold() and needle not in (display or "").casefold():
            continue
        category = info.get("category") if isinstance(info.get("category"), str) else None
        rows.append({"class": class_name, "displayName": display, "category": category})
    return rows


_CATALOG_COVERAGE: Final = {True: "complete", False: "partial", None: "unavailable"}


@release_app.command(
    "catalog", help="List the node classes in one release's catalogue that match a query, with its coverage."
)
@tracking.track_command("build")
def release_catalog(
    release: Annotated[str, typer.Argument(help="Release id, or release:<id>. No Build folder is needed.")],
    query: Annotated[
        str | None,
        typer.Option("--query", help="Only node classes whose class or display name contains this (any case)."),
    ] = None,
    limit: Annotated[int | None, _LIMIT_OPT] = None,
    cursor: Annotated[str | None, _CURSOR_OPT] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    from comfy_cli.cql.loader import fetch_release_catalog

    renderer = get_renderer()
    release_id = strip_namespace("release", release.strip())
    if not release_id or set(release_id) == {"."} or _path_shaped(release_id):
        renderer.error(
            code="build_missing_input",
            message="RELEASE must name one release, not a path, a blank or a dot-only path segment.",
            hint="pass the release id shown by `comfy build release ls`",
            details={"invalid": [release]},
        )
        raise typer.Exit(code=1)
    position = _cursor_position(renderer, cursor)
    client = _builder_client(renderer, builder_url)
    object_info, _raw, complete = _builder_call(
        renderer,
        lambda: fetch_release_catalog(client, client.target.base_url, release_id),
        {"releaseId": release_id},
    )
    coverage = _CATALOG_COVERAGE[complete]
    matches = _catalog_rows(object_info, query)
    size = limit or DEFAULT_LIMIT
    nodes = matches[position.skip : position.skip + size]
    collected = Collected(
        rows=nodes,
        next=Position(None, position.skip + size) if position.skip + size < len(matches) else None,
    )
    if renderer.is_pretty():
        renderer.info(f"Release {release_id}: catalogue coverage {coverage}.")
        if coverage == "unavailable":
            renderer.warn("no catalogue could be read for this release, so it shows nothing about its nodes")
        elif coverage == "partial":
            renderer.info("A partial catalogue shows which nodes are present, not which are missing.")
        for node in nodes:
            shown = f"  ({sanitize_markup(node['displayName'])})" if node["displayName"] else ""
            renderer.print(f"  {sanitize_markup(node['class'])}{shown}")
        _more_note(renderer, collected, "node classes")
    renderer.emit(
        {
            "release": namespaced("release", release_id),
            "releaseId": release_id,
            "coverage": coverage,
            "query": query,
            "total": len(matches),
            "nodes": nodes,
            **_page_fields(collected),
        },
        command="build release catalog",
    )


@release_app.command("delete", help="Delete a release, freeing its slot against the workspace release limit.")
@tracking.track_command("build")
def release_delete(
    ctx: typer.Context,
    release: Annotated[str, typer.Argument(help="Release id to delete.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    # The one release verb that destroys something names its target and takes no
    # other selector: a caller whose connection dropped retries, and a resolved
    # default would re-resolve against a list the builder has already filtered the
    # first delete out of, destroying a second release nobody asked for.
    renderer = get_renderer()
    # Normalized and refused once, above both the client and the prompt, so the
    # id confirmed, the id deleted and the id reported are one string rather than
    # three. Above the client because `_builder_client` can exit with
    # `build_not_signed_in` after an OAuth round trip: a signed-out caller
    # passing a blank id would be told to sign in, do so, and only then learn the
    # id was never usable. This check needs nothing but the argument, so the
    # first envelope is the actionable one.
    #
    # A segment of only dots is refused rather than encoded: `quote(safe="")`
    # leaves it alone (RFC 3986 unreserved) and nothing between here and the
    # service resolves dot segments, so `.` would aim this DELETE at the
    # collection and `..` a level above it -- and `.` is a plausible argument,
    # since every other `comfy build` verb takes a path defaulting to it.
    # `delete_release` refuses the same ids for any other caller; this is the
    # copy that produces the readable refusal. What else an id may look like is
    # the builder's to say, so nothing here spells out its grammar.
    release = release.strip()
    if not release or set(release) == {"."}:
        renderer.error(
            code="build_missing_input",
            message="RELEASE must name one release, not an empty or dot-only path segment.",
            hint="pass the release id shown by `comfy build release ls`",
            details={"invalid": [release]},
        )
        raise typer.Exit(code=1)
    client = _builder_client(renderer, builder_url)
    if not confirm(
        f"Delete release {release}?",
        yes=yes,
        error_code="build_release_delete_needs_confirm",
        details={"releaseId": release},
        ctx=ctx,
    ):
        # Declining needs a prompt, and a prompt needs pretty mode, where `emit`
        # is a no-op; a machine caller is refused above with
        # `build_release_delete_needs_confirm` rather than reaching this branch.
        renderer.info("Aborted.")
        return
    _builder_call(renderer, lambda: client.delete_release(release), {"releaseId": release})
    if renderer.is_pretty():
        renderer.success(f"Deleted release {release}")
    renderer.emit({"releaseId": release, "deleted": True}, command="build release delete", changed=True)


@blob_app.command("ls", help="List the workspace's private blobs.")
@tracking.track_command("build")
def blob_ls(
    kind: Annotated[str | None, typer.Option("--kind", help="Filter by blob kind: model or node_zip.")] = None,
    builder_url: Annotated[str | None, _BUILDER_URL_OPT] = None,
):
    from comfy_cli.builder_pagination import blob_listing_is_clamped

    renderer = get_renderer()
    client = _builder_client(renderer, builder_url)
    blobs = _builder_call(renderer, lambda: client.list_blobs(kind))
    # Unlike builds and releases this endpoint serves one page and mints no
    # cursor, so there is nothing to walk — but a workspace past the server's
    # clamp then reads as a complete listing that simply has no older blobs.
    truncated = blob_listing_is_clamped(blobs)
    if renderer.is_pretty():
        if not blobs:
            renderer.info("No blobs.")
        for b in blobs:
            renderer.print(f"  {b.get('blobId', b.get('id', '?'))}  {b.get('filename', '')}")
        if truncated:
            renderer.warn(
                f"showing the newest {len(blobs)} blobs; the builder serves this list in a single page",
                hint="older blobs are not reachable from this command",
            )
    renderer.emit({"blobs": blobs, "truncated": truncated}, command="build blob ls")
