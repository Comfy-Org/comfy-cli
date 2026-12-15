"""Run the Cloud custom-node review workflow's deterministic routing check."""

import json
import os
import subprocess
from pathlib import Path
from typing import Literal

Verdict = Literal["passed", "failed", "unknown"]

# Mirrors the RouteGuard walk at the supported Cloud pin: it reads only these
# extensions, prunes these directory names, and does not enter directory symlinks.
ROUTEGUARD_EXTENSIONS = frozenset({".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue", ".html", ".htm"})
ROUTEGUARD_SKIPPED_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules", "venv"})


def has_directory_symlink(pack: Path) -> bool:
    """Whether some directory in the pack is reached only through a symlink.

    Neither Ruff nor RouteGuard follows one, so its contents go unchecked. An
    unreadable directory counts too, since its contents are equally unseen.
    """
    return _walk_finds(pack, lambda rel, name, is_dir_link: is_dir_link)


def _routeguard_misses_files(pack: Path) -> bool:
    def unscanned(rel: tuple[str, ...], name: str, is_dir_link: bool) -> bool:
        if is_dir_link:
            return True
        return bool(ROUTEGUARD_SKIPPED_DIRS.intersection(rel)) and os.path.splitext(name)[1].lower() in (
            ROUTEGUARD_EXTENSIONS
        )

    return _walk_finds(pack, unscanned)


def _walk_finds(pack: Path, match) -> bool:
    errors: list[OSError] = []
    for dirpath, dirnames, filenames in os.walk(pack, onerror=errors.append):
        rel = Path(dirpath).relative_to(pack).parts
        for name in dirnames:
            if os.path.islink(os.path.join(dirpath, name)) and match(rel, name, True):
                return True
        for name in filenames:
            if match(rel, name, False):
                return True
    return bool(errors)


def check_cloud_routes(pack: Path, routeguard: Path | None) -> Verdict:
    # Resolve no tools through PATH or the staged package. The caller supplies
    # the trusted executable; a missing tool is incomplete evidence.
    if routeguard is None or not routeguard.is_absolute():
        return "unknown"
    try:
        # A scanner inside the pack would let the pack choose its own verdict.
        routeguard.resolve().relative_to(pack.resolve())
        return "unknown"
    except ValueError:
        pass
    except (OSError, RuntimeError):
        # RuntimeError: a symlink loop on Python 3.10.
        return "unknown"

    try:
        result = subprocess.run(
            [str(routeguard), "--dir", str(pack), "--format", "json", "--fail-on", "never"],
            capture_output=True,
            check=True,
            timeout=30,
        )
        report = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unknown"

    if not isinstance(report, dict):
        return "unknown"

    violations = report.get("violations")
    warnings = report.get("warnings")
    if type(violations) is not int or type(warnings) is not int or min(violations, warnings) < 0:
        return "unknown"
    if violations:
        return "failed"
    # RouteGuard reports some Cloud authentication cases as warnings because
    # it cannot tell whether the extension supplies credentials at runtime.
    if warnings:
        return "unknown"
    # A clean scan only covers the files RouteGuard read.
    return "unknown" if _routeguard_misses_files(pack) else "passed"
