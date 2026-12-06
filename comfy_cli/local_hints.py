"""Hints for a local ComfyUI target that could not be used.

`comfy launch` starts a server on THIS machine, so it is the right hint only
when the target is loopback and nothing answered. A remote `--host` or
COMFY_LOCAL_URL needs the address named instead, a hung server needs "did not
respond", and a server that answered with an HTTP error is already running.
"""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse

from comfy_cli.cql._net import is_loopback_host
from comfy_cli.http import ResponseTooLarge

__all__ = ["LAUNCH_HINT", "local_http_error_hint", "local_not_running_hint", "local_unreachable_hint"]

LAUNCH_HINT = "run `comfy launch` to start a local server"

# Wildcard bind addresses: connecting to them reaches this machine.
_THIS_MACHINE_WILDCARDS = frozenset({"0.0.0.0", "::"})


def _hostname(base_url_or_host: str) -> str:
    s = base_url_or_host or ""
    if "://" not in s:
        s = f"http://{s}"
    try:
        return urllib.parse.urlsplit(s).hostname or ""
    except ValueError:
        # Called from error paths: never replace the error envelope with a traceback.
        return ""


def _is_this_machine(hostname: str) -> bool:
    return hostname in _THIS_MACHINE_WILDCARDS or is_loopback_host(hostname)


def _missing_install_path() -> str | None:
    """The resolved workspace path when it holds no ComfyUI (no main.py), else None.

    Never raises: this runs on error paths, so any failure to resolve the
    workspace falls back to the plain launch hint.
    """
    try:
        from comfy_cli.workspace_manager import WorkspaceManager

        path = WorkspaceManager().workspace_path
    except Exception:
        return None
    if not path or os.path.isfile(os.path.join(path, "main.py")):
        return None
    return path


def local_not_running_hint(address: str, *, launch: str = LAUNCH_HINT) -> str:
    """Nothing answered at *address* (``host:port`` or a base URL)."""
    if _is_this_machine(_hostname(address)):
        missing = _missing_install_path()
        if missing:
            # `comfy launch` alone would fail too: there is nothing to launch.
            # Keep the caller's hint (it may offer an alternative such as Cloud).
            return f"no ComfyUI is installed at {missing}; run `comfy install` first, then {launch}"
        return launch
    return f"nothing is answering at {address}; start ComfyUI on that machine or check `--host`/`--port` or COMFY_LOCAL_URL"


def local_unreachable_hint(e: BaseException, base_url: str, *, launch: str = LAUNCH_HINT) -> str:
    """Hint for a transport failure (or a non-JSON answer) from a local target."""
    if isinstance(e, (json.JSONDecodeError, ResponseTooLarge)):
        return f"{base_url} answered, but not as ComfyUI; check `--host`/`--port` or COMFY_LOCAL_URL points at ComfyUI"
    if isinstance(e, urllib.error.HTTPError):
        # HTTPError subclasses URLError, but the server answered.
        return local_http_error_hint(base_url)
    reason = getattr(e, "reason", e)
    if isinstance(reason, socket.gaierror):
        return f"the host in {base_url} could not be resolved; check `--host` or COMFY_LOCAL_URL"
    if not isinstance(reason, ConnectionRefusedError):
        return f"the local server at {base_url} did not respond; check it is running and reachable"
    return local_not_running_hint(base_url, launch=launch)


def local_http_error_hint(base_url: str) -> str:
    """The server answered with an HTTP error, so it is running; launching another will not help."""
    return f"the server at {base_url} is running but returned an error; check it is ComfyUI and read its log"
