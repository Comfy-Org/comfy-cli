"""The Comfy Cloud project a command acts in (ADR-PROJECT-SELECTION-0021).

Precedence: ``--cloud-project`` > ``COMFY_CLOUD_PROJECT_ID`` > the
``cloud_project_id`` config key > none (the workspace's default project).
"""

from __future__ import annotations

import json
import os
import re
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

# Visible ASCII without `%`: one header token, and safe to store in the
# interpolating config file.
_VALID_ID = re.compile(r"[\x21-\x24\x26-\x7e]{1,128}")

# Set by the option callback and cleared when that command's context closes;
# the root command also resets it before each invocation.
_flag_value: str | None = None
# Set by the watcher's hidden `--cloud-project-none`: the submit used the default
# project, so a later env or saved value must not redirect the poll.
_force_default = False

_ENV_RECOVERY = f"unset `{ENV_VAR}` or set it to a valid id"
_SAVED_RECOVERY = "run `comfy cloud project clear` to forget it, or `comfy cloud project use <id>` to replace it"


def validate(value: str | None, *, source: str | None = None, recovery: str | None = None) -> str | None:
    """Strip ``value``; refuse one that is not a single visible-ASCII token without ``%``.

    ``recovery`` says how to fix a stored value; it is also the usage-error envelope's ``hint``.
    """
    if value is None:
        return None
    cleaned = value.strip()
    if not _VALID_ID.fullmatch(cleaned):
        message = "a cloud project id is 1-128 visible ASCII characters, without spaces or `%`"
        error = typer.BadParameter(f"{message}; {recovery}" if recovery else message, param_hint=source)
        error.hint = recovery
        raise error
    return cleaned


def _forget_flag() -> None:
    global _flag_value, _force_default
    _flag_value = None
    _force_default = False


def _forget_on_close(ctx: typer.Context) -> None:
    # The command's own context closes only after a full parse; the root's also
    # closes when a later parameter fails, so a half-parsed value never outlives it.
    ctx.call_on_close(_forget_flag)
    root = ctx.find_root()
    if root is not ctx:
        root.call_on_close(_forget_flag)


def _remember_force_default(ctx: typer.Context, value: bool) -> bool:
    global _force_default
    _force_default = bool(value)
    _forget_on_close(ctx)
    return _force_default


def _remember_flag(ctx: typer.Context, value: str | None) -> str | None:
    global _flag_value
    _flag_value = validate(value) if value and value.strip() else None
    # An in-process caller that runs after this command must not inherit its project.
    _forget_on_close(ctx)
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

# Internal: the detached run watcher's way to say the submit named no project.
CloudProjectNoneOption = Annotated[
    bool,
    typer.Option("--cloud-project-none", hidden=True, callback=_remember_force_default),
]


def saved_project_id() -> str | None:
    """The ``cloud_project_id`` config value, read without interpolation."""
    from comfy_cli.config_manager import ConfigManager

    try:
        return ConfigManager().config["DEFAULT"].get(CONFIG_KEY, None, raw=True) or None
    except Exception as e:  # noqa: BLE001 — falling back to the default project would act in the wrong one
        raise typer.BadParameter(f"could not read the config file: {e}", param_hint="the saved default") from e


def env_project_id() -> str | None:
    """The validated ``COMFY_CLOUD_PROJECT_ID``, or None when it is unset or blank."""
    env = os.environ.get(ENV_VAR, "")
    return validate(env, source=ENV_VAR, recovery=_ENV_RECOVERY) if env.strip() else None


def resolve() -> tuple[str | None, str | None]:
    """``(project_id, source)``; source is ``flag``, ``env`` or ``config``, or both are None.

    A malformed env or saved value is a usage error naming where it came from,
    never a silent fall back to the default project.
    """
    if _flag_value:
        return _flag_value, "flag"
    if _force_default:
        return None, None
    if env := env_project_id():
        return env, "env"
    stored = saved_project_id()
    if stored and stored.strip():
        return validate(
            stored, source="the saved default (`comfy cloud project use`)", recovery=_SAVED_RECOVERY
        ), "config"
    return None, None


def get_project_id() -> str | None:
    return resolve()[0]


def refusal(status: int, body: str | None, redact=None) -> tuple[str, str] | None:
    """``(server_code, server_message)`` when ``body`` is Cloud refusing the named project.

    ``redact`` is the caller's own scrubber, applied to the decoded message: a JSON
    escape can hide a secret from one run over the raw body.
    """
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
    if not isinstance(message, str):
        return code, ""
    from comfy_cli.comfy_client import _redact

    message = _redact(message)
    return code, (redact(message) if redact is not None else message)[:300]
