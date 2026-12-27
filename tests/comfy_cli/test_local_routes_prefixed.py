"""Issue #1369: local-server requests go to the /api form.

Core 0.50 deprecated the unprefixed routes, and comfy-cli's local Target now
sends ``path_prefix="/api"`` so everything through ``Target.url()`` is
covered. Several call sites *do not* flow through it and used to build
``http://{host}:{port}/<route>`` by hand — this guard keeps those from
creeping back.
"""

import re
from pathlib import Path

CLI_ROOT = Path(__file__).parent.parent.parent / "comfy_cli"

# Route names the deprecated unprefixed surface served. A hand-built URL for
# one of them (an f-string carrying a port, a {base}, or a base_url
# concatenation) is a regression; everything that already says /api is exempt.
_ROUTE_RE = re.compile(
    r"""["'}]/(history|queue|prompt|view|object_info|upload|extensions|users|settings|system_stats|userdata|interrupt|free|models)\b"""
)


def test_no_handbuilt_unprefixed_local_routes():
    offenders = []
    for path in CLI_ROOT.rglob("*.py"):
        rel = path.relative_to(CLI_ROOT.parent)
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or "``" in line:
                continue  # comments and docstring prose are not requests
            if "/api/" in line or "'/api" in line or '"/api' in line:
                continue
            if "/internal/" in line:
                continue  # internal is its own route namespace, stays unprefixed
            if not any(token in line for token in ("{port}", "port}", "{base}", "base_url")):
                continue  # only URL-building lines, not docstrings or comments
            if _ROUTE_RE.search(line):
                offenders.append(f"{rel}:{i}: {line.strip()[:110]}")
    assert not offenders, (
        "hand-built unprefixed local routes found (route them through "
        "Target.url() or add /api):\n" + "\n".join(offenders)
    )
