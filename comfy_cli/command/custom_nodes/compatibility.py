"""Run the Cloud custom-node review workflow's deterministic routing check."""

import json
import subprocess
from pathlib import Path
from typing import Literal

Verdict = Literal["passed", "failed", "unknown"]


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
    return "unknown" if warnings else "passed"
