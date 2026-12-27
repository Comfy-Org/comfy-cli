"""``--where`` resolution: pick the backend that handles a routed command.

Targets:

- ``local``           — run against the local ComfyUI server.
- ``cloud``           — talk to Comfy Cloud over HTTPS.
- ``deployment:<id>`` — target a specific managed deployment.

Precedence for ``--where``:

1. Command ``--where`` flag.
2. Global ``comfy --where`` flag.
3. ``COMFY_WHERE`` environment variable.
4. ``defaults.where`` in the governing project/1 ``comfy.yaml``
   (see :mod:`comfy_cli.project`).
5. ``where_default`` in the config file.
6. Auto-detect: ``cloud`` if any cloud credential is configured
   (API key env/store, or active OAuth session), else ``local``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import typer


class WhereTarget(str, Enum):
    LOCAL = "local"
    CLOUD = "cloud"
    DEPLOYMENT = "deployment"


CLOUD_PROVIDER = "comfy-cloud"
ENV_DEFAULT = "COMFY_WHERE"
CONFIG_KEY_WHERE_DEFAULT = "where_default"

# The hint carried by every ``where_invalid`` envelope raised from a *multi-source*
# routing failure — one where the offending value could have come from the flag,
# ``COMFY_WHERE``, ``defaults.where``, or the persisted ``where_default``, so the
# user has to be told where to look.
WHERE_INVALID_HINT = (
    "use --where local, --where cloud, or --where deployment:<id>, and check COMFY_WHERE, "
    "`defaults.where` in comfy.yaml, and `comfy set-default --where`"
)

_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_HOST_PORT_RE = re.compile(r"^(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+):[0-9]{1,5}$")
_DEPLOYMENT_ID_RE = re.compile(
    r"^(?:dep-[A-Za-z0-9](?:[A-Za-z0-9-]{0,57}[A-Za-z0-9])?|dep_[A-Za-z0-9](?:[A-Za-z0-9_-]{0,122}[A-Za-z0-9])?)$"
)

_GLOBAL_FLAG: str | None = None


def set_global_flag(value: str | None) -> None:
    """Record the top-level ``comfy --where`` value for the active invocation."""
    global _GLOBAL_FLAG
    _GLOBAL_FLAG = value


def get_global_flag() -> str | None:
    """Return the active top-level ``comfy --where`` value, if any."""
    return _GLOBAL_FLAG


class WhereError(ValueError):
    """Base routing resolution error carrying structured refusal context."""

    code: str = "where_invalid"

    def __init__(
        self,
        message: str,
        *,
        target: str | None = None,
        source: str | None = None,
        hint: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.target = target
        self.source = source
        self.hint = hint
        self.details: dict[str, Any] = dict(details) if details else {}


class WhereInvalidError(WhereError):
    """Malformed ``--where`` value, bare deployment ID, or conflicting targets."""

    code = "where_invalid"

    def __init__(
        self,
        message: str,
        *,
        target: str | None = None,
        source: str | None = None,
        hint: str | None = None,
        details: Mapping[str, Any] | None = None,
        deployment_like: bool = False,
    ) -> None:
        super().__init__(message, target=target, source=source, hint=hint, details=details)
        self.deployment_like = deployment_like


class WhereUnsupportedError(WhereError):
    """Reserved target form, unsupported target source, or unsupported command."""

    code = "where_unsupported"


@dataclass
class WhereResolution:
    target: WhereTarget
    source: str  # "flag" | "global_flag" | "env" | "project" | "config" | "auto" | "default"
    deployment_id: str | None = None
    raw: str = ""

    def __post_init__(self) -> None:
        if not self.raw:
            if self.target is WhereTarget.DEPLOYMENT and self.deployment_id:
                self.raw = f"deployment:{self.deployment_id}"
            else:
                self.raw = self.target.value

    @property
    def is_deployment(self) -> bool:
        return self.target is WhereTarget.DEPLOYMENT

    @property
    def envelope_where(self) -> str | None:
        """Value for ``envelope/1``'s ``where`` field: ``null`` for deployments."""
        return None if self.target is WhereTarget.DEPLOYMENT else self.target.value


# Sentinel: "caller didn't say" — resolve() then looks up the governing
# project itself, so the existing call sites get project routing without
# changes. Pass ``project_value=None`` to disable the lookup explicitly
# (tests / deliberately project-unaware callers).
_UNSET: Any = object()


def resolve(
    *,
    flag: str | None = None,
    global_flag: str | None = _UNSET,
    env: Mapping[str, str] | None = None,
    config_value: str | None = None,
    project_value: str | None = _UNSET,
) -> WhereResolution:
    """Pick the target. Invalid or unsupported values raise ``WhereError`` (a ``ValueError``)."""
    e = env if env is not None else os.environ
    effective_global: str | None
    if global_flag is _UNSET:
        effective_global = _GLOBAL_FLAG if env is None else None
    else:
        effective_global = global_flag

    if flag is not None and effective_global is not None:
        flag_target, flag_dep, flag_raw = parse_target(flag, source="flag")
        _, _, global_raw = parse_target(effective_global, source="global_flag")
        if flag_raw != global_raw:
            raise WhereInvalidError(
                f"conflicting --where targets in one call: global {effective_global!r} vs command {flag!r}",
                target=flag_raw,
                source="flag",
                hint="pass a single --where target per command invocation",
                details={"targets": [global_raw, flag_raw]},
                deployment_like=True,
            )
        return WhereResolution(target=flag_target, source="flag", deployment_id=flag_dep, raw=flag_raw)

    if flag is not None:
        target, dep_id, raw = parse_target(flag, source="flag")
        return WhereResolution(target=target, source="flag", deployment_id=dep_id, raw=raw)

    if effective_global is not None:
        target, dep_id, raw = parse_target(effective_global, source="global_flag")
        return WhereResolution(target=target, source="global_flag", deployment_id=dep_id, raw=raw)

    env_choice = e.get(ENV_DEFAULT)
    if env_choice:
        target, dep_id, raw = parse_target(env_choice, source="env")
        return WhereResolution(target=target, source="env", deployment_id=dep_id, raw=raw)

    if project_value is _UNSET:
        project_value = _project_where_default()
    if project_value:
        target, dep_id, raw = parse_target(project_value, source="project")
        return WhereResolution(target=target, source="project", deployment_id=dep_id, raw=raw)

    if config_value:
        target, dep_id, raw = parse_target(config_value, source="config")
        return WhereResolution(target=target, source="config", deployment_id=dep_id, raw=raw)

    # Auto-detect: if cloud credentials are configured, default to cloud.
    if _has_cloud_credentials():
        return WhereResolution(target=WhereTarget.CLOUD, source="auto")
    return WhereResolution(target=WhereTarget.LOCAL, source="default")


def resolve_default(
    flag: str | None = None,
    *,
    global_flag: str | None = _UNSET,
    env: Mapping[str, str] | None = None,
    project_value: str | None = _UNSET,
) -> WhereResolution:
    """``resolve()`` with the persisted ``where_default`` config read for you."""
    from comfy_cli.config_manager import ConfigManager

    try:
        config_value = ConfigManager().get(CONFIG_KEY_WHERE_DEFAULT)
    except Exception:  # noqa: BLE001 — never let a bad config break routing
        config_value = None
    return resolve(
        flag=flag,
        global_flag=global_flag,
        env=env,
        config_value=config_value,
        project_value=project_value,
    )


def resolve_default_or_exit(
    flag: str | None = None,
    *,
    global_flag: str | None = _UNSET,
    env: Mapping[str, str] | None = None,
    project_value: str | None = _UNSET,
    command: str = "",
    supported: Sequence[str] = ("local", "cloud"),
) -> WhereResolution:
    """:func:`resolve_default` that emits a ``where_invalid`` or ``where_unsupported`` envelope and exits."""
    try:
        return resolve_default(
            flag=flag,
            global_flag=global_flag,
            env=env,
            project_value=project_value,
        )
    except ValueError as e:
        raise where_error_exit(e, command=command, supported=supported) from e


def resolve_for_ignore_command(flag: str | None = None, *, command: str = "") -> WhereResolution:
    """Resolve untargeted routing for an Ignore command.

    A valid ``deployment:<id>`` target from the global ``--where``,
    ``COMFY_WHERE``, ``defaults.where``, or ``where_default`` is ignored without
    error (falling through to remaining non-deployment defaults before
    auto-detect); malformed values and reserved forms still emit their
    structured refusal envelope.
    """
    from comfy_cli.config_manager import ConfigManager

    try:
        config_value = ConfigManager().get(CONFIG_KEY_WHERE_DEFAULT)
    except Exception:  # noqa: BLE001 — never let a bad config break routing
        config_value = None
    project_value = _project_where_default()

    try:
        decision = resolve(
            flag=flag,
            config_value=config_value,
            project_value=project_value,
        )
        if not decision.is_deployment:
            return decision
        for source_name, candidate in (
            ("env", os.environ.get(ENV_DEFAULT)),
            ("project", project_value),
            ("config", config_value),
        ):
            if candidate:
                cand_target, _, cand_raw = parse_target(candidate, source=source_name)
                if cand_target is not WhereTarget.DEPLOYMENT:
                    return WhereResolution(target=cand_target, source=source_name, raw=cand_raw)
    except ValueError as e:
        raise where_error_exit(e, command=command) from e

    if _has_cloud_credentials():
        return WhereResolution(target=WhereTarget.CLOUD, source="auto")
    return WhereResolution(target=WhereTarget.LOCAL, source="default")


def _active_click_context() -> Any:
    try:
        import importlib

        import typer

        base_pkg = typer.Context.__mro__[1].__module__.rsplit(".", 1)[0]
        globals_mod = importlib.import_module(f"{base_pkg}.globals")
        ctx = globals_mod.get_current_context(silent=True)
        if ctx is not None:
            return ctx
    except Exception:  # noqa: BLE001
        pass
    try:
        import click

        return click.get_current_context(silent=True)
    except Exception:  # noqa: BLE001
        return None


def active_command_name(fallback: str = "") -> str:
    """Return the invoked CLI command path (without the root program name)."""
    ctx = _active_click_context()
    if ctx is not None:
        parts: list[str] = []
        cur = ctx
        while cur is not None:
            if cur.parent is not None and cur.info_name:
                parts.append(cur.info_name)
            cur = cur.parent
        parts.reverse()
        resolved = " ".join(parts).strip()
        if resolved:
            if fallback and fallback != resolved and fallback.endswith(f" {resolved}"):
                return fallback
            return resolved
    if fallback:
        return fallback
    from comfy_cli.output import get_renderer

    return getattr(get_renderer(), "command", "") or ""


def empty_catalog_evidence() -> dict[str, Any]:
    """Default catalogue coverage metadata when no Release catalogue was read."""
    return {"release_id": None, "coverage": "unavailable"}


def attested_deployment_id(catalog_result: Any) -> str:
    """Deployment ID attested by the control-plane deployment record, or ``'unattested'``."""
    deployment = getattr(catalog_result, "deployment", None)
    if isinstance(deployment, Mapping):
        dep_id = deployment.get("id")
        if isinstance(dep_id, str) and dep_id.strip():
            return dep_id.strip()
    return "unattested"


def catalog_evidence_for(catalog_result: Any) -> dict[str, Any]:
    """Return ``{'release_id': ..., 'coverage': ...}`` from *catalog_result* or default unavailable."""
    evidence = getattr(catalog_result, "catalog_evidence", None)
    if isinstance(evidence, Mapping):
        return dict(evidence)
    return empty_catalog_evidence()


def attach_deployment_target_fields(
    payload: dict[str, Any],
    *,
    decision: WhereResolution,
    catalog_result: Any = None,
) -> dict[str, Any]:
    """Attach targeted receipt/evidence fields to a non-job deployment result payload."""
    if not decision.is_deployment:
        return payload
    payload["requested_target"] = decision.raw
    payload["selection_mode"] = "explicit"
    payload["deployment_id"] = attested_deployment_id(catalog_result)
    payload["catalog"] = catalog_evidence_for(catalog_result)
    return payload


def deployment_preflight_details(
    decision: WhereResolution,
    *,
    catalog_result: Any = None,
    phase: str = "preflight",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured refusal details for a deployment-targeted preflight/admission/runtime error."""
    details: dict[str, Any] = dict(extra) if extra else {}
    details.update(
        {
            "phase": phase,
            "validation_phase": phase,
            "requested_target": decision.raw,
            "selection_mode": "explicit",
            "catalog": catalog_evidence_for(catalog_result),
        }
    )
    return details


def emit_deployment_preflight_error(
    renderer: Any,
    error: Any,
    *,
    decision: WhereResolution,
    command: str = "",
    catalog_result: Any = None,
    phase: str = "preflight",
) -> None:
    """Emit a ``DeployAPIError`` for a deployment-targeted command with phase and catalogue evidence."""
    renderer.where = None
    cmd = active_command_name(command)
    details = deployment_preflight_details(
        decision,
        catalog_result=catalog_result,
        phase=phase,
        extra=getattr(error, "details", None),
    )
    renderer.error(
        code=error.code,
        message=str(error),
        hint=getattr(error, "hint", None),
        details=details,
        command=cmd or None,
    )


def refusal_details(
    *,
    command: str,
    target: str,
    source: str,
    supported: Sequence[str] = ("local", "cloud"),
    reason: str | None = None,
    form: str | None = None,
    phase: str = "preflight",
    catalog: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured refusal details for ``where_unsupported`` and targeted refusals."""
    cmd = active_command_name(command)
    details: dict[str, Any] = {
        "command": cmd,
        "target": target,
        "requested_target": target,
        "source": source,
        "supported": list(supported),
        "phase": phase,
        "validation_phase": phase,
        "catalog": dict(catalog) if catalog is not None else empty_catalog_evidence(),
    }
    if reason is not None:
        details["reason"] = reason
    if form is not None:
        details["form"] = form
    if extra:
        details.update(extra)
    return details


def where_error_exit(
    exc: ValueError,
    *,
    command: str = "",
    supported: Sequence[str] = ("local", "cloud"),
    hint: str | None = None,
) -> typer.Exit:
    """Render ``where_unsupported`` or ``where_invalid`` for *exc* and return ``typer.Exit(1)``."""
    import typer

    from comfy_cli.output import get_renderer

    renderer = get_renderer()
    renderer.where = None
    cmd = active_command_name(command)
    cmd_arg = cmd or None

    if isinstance(exc, WhereUnsupportedError):
        extra = {k: v for k, v in exc.details.items() if k not in {"reason", "form"}}
        details = refusal_details(
            command=cmd,
            target=exc.target or "",
            source=exc.source or "flag",
            supported=supported,
            reason=exc.details.get("reason"),
            form=exc.details.get("form"),
            extra=extra or None,
        )
        effective_hint = hint or exc.hint or f"supported targets for `{cmd or 'comfy'}`: {', '.join(supported)}"
        renderer.error(
            code="where_unsupported",
            message=str(exc),
            hint=effective_hint,
            details=details,
            command=cmd_arg,
        )
        return typer.Exit(code=1)

    details_opt: dict[str, Any] | None = None
    if isinstance(exc, WhereError) and exc.target is not None:
        details_opt = refusal_details(
            command=cmd,
            target=exc.target,
            source=exc.source or "flag",
            supported=supported,
            extra=exc.details or None,
        )
    effective_hint = hint or (exc.hint if isinstance(exc, WhereError) else None) or WHERE_INVALID_HINT
    renderer.error(
        code="where_invalid",
        message=str(exc),
        hint=effective_hint,
        details=details_opt,
        command=cmd_arg,
    )
    return typer.Exit(code=1)


def where_invalid_exit(exc: ValueError) -> typer.Exit:
    """Backwards-compatible wrapper around :func:`where_error_exit`."""
    return where_error_exit(exc)


def refuse_host_port_for_deployment(
    decision: WhereResolution,
    *,
    host: str | None = None,
    port: int | None = None,
    command: str = "",
    supported: Sequence[str] = ("local", "cloud"),
) -> None:
    """Refuse ``--host`` or ``--port`` combined with a deployment target before any request."""
    if not decision.is_deployment or (host is None and port is None):
        return
    import typer

    from comfy_cli.local_address import _redact_host_value
    from comfy_cli.output import get_renderer

    renderer = get_renderer()
    renderer.where = None
    cmd = active_command_name(command)
    details = refusal_details(
        command=cmd,
        target=decision.raw,
        source=decision.source,
        supported=supported,
        extra={
            "host": _redact_host_value(host) if host is not None else None,
            "port": port,
        },
    )
    renderer.error(
        code="invalid_argument",
        message=f"--host/--port target a local ComfyUI server and cannot be combined with {decision.raw}",
        hint="pass --where local to aim at a local server, or omit --host/--port for a deployment target",
        details=details,
        command=cmd or None,
    )
    raise typer.Exit(code=1)


def refuse_deployment_target(
    decision: WhereResolution,
    *,
    command: str,
    supported: Sequence[str] = ("local", "cloud"),
    message: str | None = None,
    hint: str | None = None,
) -> None:
    """Refuse a ``deployment:<id>`` target with ``where_unsupported`` and ``where: null``."""
    if not decision.is_deployment:
        return
    import typer

    from comfy_cli.output import get_renderer

    renderer = get_renderer()
    renderer.where = None
    cmd = active_command_name(command)
    if message is None:
        message = f"`{cmd}` does not support deployment targets ({decision.raw})"
    effective_hint = hint or f"supported targets for `{cmd}`: {', '.join(supported)}"
    details = refusal_details(
        command=cmd,
        target=decision.raw,
        source=decision.source,
        supported=supported,
    )
    renderer.error(
        code="where_unsupported",
        message=message,
        hint=effective_hint,
        details=details,
        command=cmd or None,
    )
    raise typer.Exit(code=1)


#: Top-level commands that install, start, stop or configure the ComfyUI on
#: this machine. An explicit global ``--where cloud`` or ``--where
#: deployment:<id>`` cannot be honoured by them, so it is refused rather than
#: silently run here (ROUTING-0025: no silent fallback to ``local``). Ambient
#: targets (``COMFY_WHERE``, saved defaults) are still ignored.
MACHINE_LOCAL_COMMANDS = frozenset(
    {"install", "update", "launch", "stop", "standalone", "manager", "extension", "outdated"}
)

#: ``comfy node`` leaves that read or change this machine's custom nodes.
#: The rest (``init``, ``scaffold``, ``pack``, ``publish``, ``validate``,
#: ``registry-list``, ``check-compatibility``, ``deps-in-workflow``,
#: ``update-cache``) do not depend on a run target.
MACHINE_LOCAL_NODE_COMMANDS = frozenset(
    {
        "install",
        "uninstall",
        "update",
        "enable",
        "disable",
        "fix",
        "reinstall",
        "registry-install",
        "install-deps",
        "restore-dependencies",
        "restore-snapshot",
        "save-snapshot",
        "uv-sync",
        "show",
        "simple-show",
        "deps",
        "bisect",
    }
)

#: ``comfy model`` leaves that read or delete files in this machine's models
#: folder. The rest route by target themselves (``download``,
#: ``list-folder(s)``, ``search``, ``show``, ``upload``).
MACHINE_LOCAL_MODEL_COMMANDS = frozenset({"list", "remove"})

#: ``comfy model`` leaves that read or stop this machine's download records.
#: A Comfy Cloud import keeps no record here: its task lives in Comfy Cloud,
#: keyed on the user and the source url, so the way back to one is the same
#: ``model download --where cloud`` again. A deployment downloads nothing.
MACHINE_LOCAL_DOWNLOAD_RECORD_COMMANDS = frozenset({"downloads", "download-status", "download-cancel"})

#: The hint a refused download-record leaf gives instead of the generic one.
DOWNLOAD_RECORD_HINT = (
    "download records are this machine's: omit --where, or pass --where local. "
    "A Comfy Cloud import has no record here; run the same `comfy model download --where cloud --url <url> "
    "--type <folder>` again to check on it (it re-attaches, it does not download twice)"
)


#: ``ctx.meta`` key under which the root group records the unparsed subcommand argv.
SUBCOMMAND_ARGS_META_KEY = "comfy_cli.subcommand_args"


def _ctx_requests_help(ctx: Any) -> bool:
    """True when the subcommand's own parser would read ``--help`` as its help flag.

    A raw token test is not enough: ``launch -- --help`` forwards ``--help``
    to ComfyUI, and an option may take ``--help`` as its value.
    """
    meta = getattr(ctx, "meta", None) or {}
    remaining = list(meta.get(SUBCOMMAND_ARGS_META_KEY) or [])
    if "--help" not in remaining:
        return False
    name = getattr(ctx, "invoked_subcommand", None)
    try:
        # The root group records its argv; a nested group sees the same list,
        # so the leaf's arguments start after the leaf's own name.
        leaf_args = remaining[remaining.index(name) + 1 :]
        import click

        cmd = ctx.command.get_command(ctx, name)
        parent = ctx
        while True:
            sub = click.Context(cmd, info_name=name, parent=parent, resilient_parsing=True)
            opts, rest, _ = cmd.make_parser(sub).parse_args(leaf_args)
            if opts.get("help") or not hasattr(cmd, "get_command") or not rest:
                break
            # A group's parser stops at its subcommand's name; follow it so
            # `manager disable --help` is read by the leaf that owns it.
            name, leaf_args, parent = rest[0], rest[1:], sub
            cmd = cmd.get_command(sub, name)
            if cmd is None:
                return False
    except Exception:
        # Unparseable argv: the leaf will report the usage error itself.
        # Only a --help before the `--` separator counts.
        head = remaining[: remaining.index("--")] if "--" in remaining else remaining
        return "--help" in head
    return bool(opts.get("help"))


def refuse_explicit_remote_flag(ctx: Any, *, command: str, hint: str = "omit --where, or pass --where local") -> None:
    """Refuse an explicit global ``--where cloud|deployment:<id>`` on a machine-local command.

    Only the global flag is checked: it is the one target a caller asked for
    by name. ``--help`` and shell completion pass through.
    """
    flag = get_global_flag()
    if not flag or getattr(ctx, "resilient_parsing", False) or _ctx_requests_help(ctx):
        return
    try:
        target, _, raw = parse_target(flag, source="global_flag")
    except ValueError:
        return  # already refused by the root callback
    if target is WhereTarget.LOCAL:
        return
    import typer

    from comfy_cli.output import get_renderer

    renderer = get_renderer()
    renderer.where = None
    details = refusal_details(command=command, target=raw, source="global_flag", supported=("local",))
    # A group callback runs before the leaf's context exists, so the active
    # click path names only the group; keep the leaf the caller typed.
    details["command"] = command
    renderer.error(
        code="where_unsupported",
        message=f"`{command}` acts on the ComfyUI installed on this machine and cannot run on {raw}",
        hint=hint,
        details=details,
        command=command,
    )
    raise typer.Exit(code=1)


def ambient_deployment(
    *,
    command: str,
    supported: Sequence[str] = ("local", "cloud"),
    host: str | None = None,
    port: int | None = None,
) -> WhereResolution | None:
    """Resolve ambient deployment targets on a command without its own ``--where`` flag.

    Non-deployment malformed values in ``COMFY_WHERE`` or saved config are left
    alone on commands that did not previously route through ``COMFY_WHERE``,
    preserving untargeted behaviour.
    """
    try:
        ambient = resolve_default()
    except WhereUnsupportedError as exc:
        raise where_error_exit(exc, command=command, supported=supported) from exc
    except WhereInvalidError as exc:
        if exc.deployment_like or exc.source in {"flag", "global_flag"}:
            raise where_error_exit(exc, command=command, supported=supported) from exc
        return
    except ValueError:
        return
    if ambient.is_deployment:
        refuse_host_port_for_deployment(ambient, host=host, port=port, command=command, supported=supported)
        return ambient
    return None


def _project_where_default() -> str | None:
    """``defaults.where`` from the project/1 ``comfy.yaml`` governing cwd, if any."""
    from comfy_cli.project import find_project

    project = find_project()
    if project is None:
        return None
    defaults = project.config.get("defaults")
    value = defaults.get("where") if isinstance(defaults, dict) else None
    return value if isinstance(value, str) and value else None


def _has_cloud_credentials() -> bool:
    """Return True if any cloud auth path is configured (API key or OAuth)."""
    from comfy_cli.credentials import cloud_bearer_env_token, find_api_key, get_session

    if cloud_bearer_env_token() is not None:
        return True
    if find_api_key(purpose="cloud") is not None:
        return True
    return get_session(refresh=False) is not None


def _reserved_error(raw: str, *, form: str, source: str | None) -> WhereUnsupportedError:
    return WhereUnsupportedError(
        f"--where target form {form!r} ({raw!r}) is reserved and not supported",
        target=raw,
        source=source,
        hint="use --where local, --where cloud, or --where deployment:<id>",
        details={"reason": "reserved", "form": form},
    )


def parse_target(value: str, *, source: str | None = None) -> tuple[WhereTarget, str | None, str]:
    """Parse ``value`` into ``(WhereTarget, deployment_id, canonical_raw)``."""
    stripped = value.strip()
    if not stripped:
        raise WhereInvalidError(
            f"invalid --where value {value!r}: expected one of ['local', 'cloud', 'deployment:<id>']",
            target=value,
            source=source,
        )
    lowered = stripped.lower()
    if lowered == "local":
        return (WhereTarget.LOCAL, None, "local")
    if lowered == "cloud":
        return (WhereTarget.CLOUD, None, "cloud")

    # Reserved forms: recognized and refused with where_unsupported so they
    # never acquire another meaning.
    if lowered == "workspace-default":
        raise _reserved_error(stripped, form="workspace-default", source=source)
    if lowered.startswith("deployment://"):
        raise _reserved_error(stripped, form="deployment://", source=source)
    if _URL_SCHEME_RE.match(stripped):
        raise _reserved_error(stripped, form="url", source=source)
    if lowered.startswith("cloud:"):
        tier = stripped[len("cloud:") :]
        if not tier or any(ch.isspace() for ch in tier):
            raise WhereInvalidError(
                f"invalid --where value {value!r}: expected 'cloud'",
                target=stripped,
                source=source,
            )
        form = "cloud:standard" if lowered == "cloud:standard" else lowered
        raise _reserved_error(stripped, form=form, source=source)

    if lowered.startswith("deployment:"):
        rest = stripped[len("deployment:") :]
        if "/" in rest:
            parts = rest.split("/")
            if len(parts) == 2 and all(p and not any(ch.isspace() for ch in p) and p not in {".", ".."} for p in parts):
                raise _reserved_error(stripped, form="deployment:<build>/<name>", source=source)
            raise WhereInvalidError(
                f"invalid --where deployment target {value!r}: expected 'deployment:dep-<id>'",
                target=stripped,
                source=source,
                deployment_like=True,
            )
        if _DEPLOYMENT_ID_RE.fullmatch(rest):
            return (WhereTarget.DEPLOYMENT, rest, f"deployment:{rest}")
        raise WhereInvalidError(
            f"invalid --where deployment target {value!r}: expected 'deployment:dep-<id>'",
            target=stripped,
            source=source,
            deployment_like=True,
        )

    if _HOST_PORT_RE.fullmatch(stripped):
        raise _reserved_error(stripped, form="host:port", source=source)

    if lowered.startswith(("dep-", "dep_")):
        raise WhereInvalidError(
            f"invalid --where value {value!r}: bare deployment IDs are not accepted; use 'deployment:{stripped}'",
            target=stripped,
            source=source,
            deployment_like=True,
        )

    raise WhereInvalidError(
        f"invalid --where value {value!r}: expected one of ['local', 'cloud', 'deployment:<id>']",
        target=stripped,
        source=source,
    )


def _parse(value: str) -> WhereTarget:
    target, _, _ = parse_target(value)
    return target


# ---- cloud client (local-only stub) ---------------------------------------


@dataclass
class CloudError:
    code: str  # "cloud_not_configured" | "cloud_unauthorized" | "cloud_unavailable"
    message: str
    hint: str | None
    details: dict[str, Any]


def cloud_preflight() -> CloudError | None:
    """Return an error envelope payload if the cloud path can't proceed."""
    from comfy_cli.credentials import cloud_bearer_env_token, find_api_key, get_session

    if cloud_bearer_env_token() is not None:
        return None
    if find_api_key(purpose="cloud") is not None:
        return None

    session = get_session(refresh=True)
    if session is None:
        return CloudError(
            code="cloud_not_configured",
            message="Not signed in to Comfy Cloud.",
            hint="run: comfy cloud login (or set COMFY_CLOUD_API_KEY for hidden testing path)",
            details={"provider": CLOUD_PROVIDER},
        )
    if session.is_expired():
        return CloudError(
            code="cloud_unauthorized",
            message="Comfy Cloud session has expired.",
            hint="run: comfy cloud login",
            details={
                "provider": CLOUD_PROVIDER,
                "expires_at": session.expires_at,
            },
        )
    return None


def cloud_preflight_or_exit() -> None:
    """Run :func:`cloud_preflight`; emit a clean error envelope and exit if the
    cloud path can't proceed (not signed in / expired session).
    """
    import typer

    from comfy_cli.output import get_renderer

    err = cloud_preflight()
    if err is None:
        return
    renderer = get_renderer()
    renderer.error(code=err.code, message=err.message, hint=err.hint, details=err.details)
    raise typer.Exit(code=1)
