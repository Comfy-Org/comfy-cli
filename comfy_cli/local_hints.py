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


def _install_hint(launch: str) -> str | None:
    """Suggest installation only when the local workspace selection supports it."""
    try:
        from comfy_cli.workspace_manager import WorkspaceManager, WorkspaceType, _has_comfyui_markers

        manager = WorkspaceManager()
        path, workspace_type = manager.workspace_for_hint()
        if not path:
            return None
        explicit = workspace_type == WorkspaceType.SPECIFIED or manager.use_here or manager.use_recent
        if os.path.lexists(path):
            if explicit and not (os.path.isfile(os.path.join(path, "main.py")) and _has_comfyui_markers(path)):
                return f"{path} is not a complete ComfyUI installation; select an installed workspace with `--workspace`, then {launch}"
            if not explicit and not os.path.isfile(os.path.join(path, "main.py")):
                return (
                    f"no ComfyUI installation at {path}; choose a path that does not exist and run "
                    "`comfy --workspace <new-path> install`. Keep the same `--workspace` for local commands, "
                    f"then {launch}"
                )
            return None
        if workspace_type == WorkspaceType.SPECIFIED:
            return f"no ComfyUI workspace exists at {path}; run `comfy --workspace <path> install` with that path and keep `--workspace` for local commands, then {launch}"
        if manager.use_here:
            return f"no ComfyUI workspace exists at {path}; run `comfy --here install` from the same directory and keep `--here` for local commands, then {launch}"
        if manager.use_recent:
            return None
        return f"{launch}; if you have not installed ComfyUI yet, run `comfy install` first"
    except Exception:
        # Formatting the connection error must still work if workspace lookup fails.
        return None


def local_not_running_hint(address: str, *, launch: str = LAUNCH_HINT) -> str:
    """Nothing answered at *address* (``host:port`` or a base URL)."""
    if _is_this_machine(_hostname(address)):
        return _install_hint(launch) or launch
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
