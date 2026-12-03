"""The Comfy Cloud project a command acts in (ADR-CLOUD-0021).

Precedence: ``--cloud-project`` > ``COMFY_CLOUD_PROJECT_ID`` > the
``cloud_project_id`` config key > none (the workspace's default project).
"""

from __future__ import annotations

import json
import os
from typing import Annotated

import typer

ENV_VAR = "COMFY_CLOUD_PROJECT_ID"
CONFIG_KEY = "cloud_project_id"
HEADER = "X-Comfy-Project-ID"

# The server's refusal codes for a request that names a project. A 404 from the
# project check uses lowercase `not_found`; resource lookups answer `NOT_FOUND`.
_REFUSALS = {
    400: frozenset({"project_id_invalid"}),
    403: frozenset({"projects_not_available", "project_frozen", "permission_denied"}),
    404: frozenset({"not_found"}),
}

# Set by the option callback; a process runs one command.
_flag_value: str | None = None


def validate(value: str | None) -> str | None:
    """Strip ``value``; refuse one that cannot be sent as a single header token."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 128 or any(c.isspace() or not c.isprintable() for c in cleaned):
        raise typer.BadParameter("a cloud project id is one token of at most 128 printable characters")
    return cleaned


def _remember_flag(value: str | None) -> str | None:
    global _flag_value
    _flag_value = validate(value)
    return _flag_value


CloudProjectOption = Annotated[
    str | None,
    typer.Option(
        "--cloud-project",
        show_default=False,
        callback=_remember_flag,
        help=(
            f"Comfy Cloud project to act in. Overrides ${ENV_VAR} and `comfy cloud project use`; "
            "omit for the workspace's default project. Ignored for local targets."
        ),
    ),
]


def resolve() -> tuple[str | None, str | None]:
    """``(project_id, source)``; source is ``flag``, ``env`` or ``config``, or both are None."""
    if _flag_value:
        return _flag_value, "flag"
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        return env, "env"
    try:
        from comfy_cli.config_manager import ConfigManager

        stored = (ConfigManager().get(CONFIG_KEY) or "").strip()
    except Exception:  # noqa: BLE001 — a bad config must not break target resolution
        stored = ""
    return (stored, "config") if stored else (None, None)


def get_project_id() -> str | None:
    return resolve()[0]


def refusal(status: int, body: str | None) -> tuple[str, str] | None:
    """``(server_code, server_message)`` when ``body`` is Cloud refusing the named project."""
    codes = _REFUSALS.get(status)
    if not codes or not body:
        return None
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        return None
    code = parsed.get("code") if isinstance(parsed, dict) else None
    if not isinstance(code, str) or code not in codes:
        return None
    message = parsed.get("message")
    return code, message[:300] if isinstance(message, str) else ""
