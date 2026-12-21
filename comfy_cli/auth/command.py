"""``comfy auth`` — manage API tokens for third-party model hosts.

Tokens here are used by ``comfy model download`` when fetching gated
checkpoints / LoRAs / VAEs from Civitai or Hugging Face. Stored locally,
never transmitted except to the issuing provider.

Comfy Cloud sign-in lives in a separate namespace — see ``comfy cloud``.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Annotated

import typer

from comfy_cli import tracking
from comfy_cli.auth import store
from comfy_cli.output import get_renderer, rprint

app = typer.Typer(
    no_args_is_help=True,
    help="Manage API tokens for model hosts (Civitai, Hugging Face).",
)


def _stdin_is_interactive() -> bool:
    """stdin is a console a person can actually type into.

    ``isatty()`` alone lies on Windows: a handle to the NUL device (``... <
    NUL``, a service's default stdin, a CI runner's step stdin) reports
    ``isatty() == True`` but can never answer a prompt — the read would hang
    forever.
    """
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if os.name == "nt":
        return _windows_stdin_is_console()
    # POSIX: a console answers TIOCGWINSZ; NUL and pipes raise OSError.
    try:
        os.get_terminal_size(sys.stdin.fileno())
    except (OSError, ValueError):
        return False
    return True
    # POSIX: a console answers TIOCGWINSZ; NUL and pipes raise OSError.
    if os.name == "nt":
        return _windows_stdin_is_console()
    # POSIX: a console answers TIOCGWINSZ; NUL and pipes raise OSError.
    try:
        os.get_terminal_size(sys.stdin.fileno())
    except (OSError, ValueError):
        return False
    return True


def _windows_stdin_is_console() -> bool:
    """``GetConsoleMode`` on the stdin handle: console input answers, NUL and
    pipes fail.

    ``os.get_terminal_size`` is the wrong probe on Windows: it is implemented
    with ``GetConsoleScreenBufferInfo``, which needs a console *output*
    buffer, while stdin is a console *input* handle — a real console fails
    that check too, so ``auth set`` would never prompt on Windows.
    """
    import msvcrt

    try:
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        GetConsoleMode = kernel32.GetConsoleMode
        GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        GetConsoleMode.restype = ctypes.c_int
        mode = ctypes.c_uint32()
        return bool(GetConsoleMode(ctypes.c_void_p(handle), ctypes.byref(mode)))
    except (OSError, ValueError):
        return False


def _prompt_hidden_key(renderer) -> str | None:
    """Ask for the token with input hidden, or ``None`` when there is no terminal.

    ``None`` means "cannot ask" (piped stdin, or ``--json`` where a prompt would
    corrupt the envelope), so the caller fails with ``auth_key_required``
    instead of hanging on a read that will never end.
    """
    if renderer.is_json():
        return None
    if not _stdin_is_interactive():
        return None
    if os.name != "nt" and not _posix_echo_can_be_suppressed():
        # getpass falls back to reading with echo on when it cannot drive the
        # terminal: the token would land in the terminal and its transcript.
        # Refusing beats half-hiding a credential.
        return None
    try:
        return typer.prompt("API token", hide_input=True)
    except typer.Abort:
        # Ctrl-C at a hidden prompt raises Abort, not KeyboardInterrupt; the
        # tracking contract records a Ctrl-C exit as exit code 130.
        raise typer.Exit(code=130) from None


def _posix_echo_can_be_suppressed() -> bool:
    """termios can drive this stdin, so a hidden prompt really hides.

    ``getpass.getpass`` (what ``typer.prompt(hide_input=True)`` reaches) turns
    a termios failure into a "Warning: Password input may be echoed" and reads
    the secret in plain sight. Probing with the same calls getpass makes turns
    that fallback into a refusal.
    """
    import termios

    try:
        attrs = termios.tcgetattr(sys.stdin.fileno())
    except (ImportError, termios.error, OSError, ValueError):
        # ImportError: termios is POSIX-only; the branch above never calls
        # this on Windows.
        return False
    # tcgetattr returns the positional [iflag, oflag, cflag, lflag, ispeed,
    # ospeed, cc]; getpass suppresses echo through index 3, so a list long
    # enough to carry it means the probe can drive the terminal.
    return len(attrs) >= 4


@app.command("list", help="List third-party API-key providers (civitai, huggingface).")
@tracking.track_command("auth")
def list_cmd():
    renderer = get_renderer()
    records = store.list_records()
    if renderer.is_pretty():
        _render_pretty_list(records=records)
    renderer.emit(
        {
            "providers": [r.to_dict(redact=True) for r in records],
            "supported": list(store.SUPPORTED_PROVIDERS),
            "path": str(store.secrets_path()),
            "action": "list",
        },
        command="auth list",
    )


@app.command("set", help="Set or replace the API token for a third-party model host.")
@tracking.track_command("auth")
def set_cmd(
    provider: Annotated[
        str,
        typer.Argument(help="Provider name — `civitai` or `huggingface`. Comfy Cloud uses `comfy cloud login`."),
    ],
    key: Annotated[
        str | None,
        typer.Option(
            "--key",
            show_default=False,
            help=(
                "The API token. Stored locally; never sent except to the provider. "
                "Omit it in an interactive terminal to enter the token hidden — "
                "keeping it out of shell history and process listings."
            ),
        ),
    ] = None,
):
    renderer = get_renderer()
    if provider == "comfy-cloud":
        renderer.error(
            code="auth_use_login_for_cloud",
            message="Comfy Cloud uses OAuth — `auth set --key` is not supported for `comfy-cloud`.",
            hint="run: comfy cloud login   (or `comfy cloud set-key` for the API-key path)",
            details={"provider": provider},
        )
        raise typer.Exit(code=1)
    # An omitted --key prompts hidden on an interactive terminal (#1334): the
    # token stays out of shell history and process listings. Piped stdin and
    # --json never prompt — they get the actionable error below instead.
    if key is None:
        prompted = _prompt_hidden_key(renderer)
        if prompted:
            key = prompted
    if not key:
        if key is not None:
            renderer.error(code="auth_invalid_key", message="--key cannot be empty.")
            raise typer.Exit(code=1)
        renderer.error(
            code="auth_key_required",
            message="No --key given and no interactive terminal to enter the token in.",
            hint="pass --key <KEY>, or run from an interactive terminal to enter the token hidden",
            details={"provider": provider},
        )
        raise typer.Exit(code=1)
    try:
        record = store.set(provider, key)
    except ValueError as e:
        renderer.error(code="auth_invalid_key", message=str(e))
        raise typer.Exit(code=1)
    if renderer.is_pretty():
        rprint(f"[bold green]Stored token for {record.provider}[/bold green] ({record.to_dict()['key']})")
        if provider not in store.SUPPORTED_PROVIDERS:
            rprint(f"[yellow]Note:[/yellow] {provider!r} is not a well-known provider; stored anyway.")
    renderer.emit(
        {
            "providers": [r.to_dict(redact=True) for r in store.list_records()],
            "supported": list(store.SUPPORTED_PROVIDERS),
            "path": str(store.secrets_path()),
            "action": "set",
        },
        command="auth set",
        changed=True,
    )


@app.command("remove", help="Remove a stored third-party API token.")
@tracking.track_command("auth")
def remove_cmd(
    provider: Annotated[str, typer.Argument(help="Provider name.")],
):
    renderer = get_renderer()
    if provider == "comfy-cloud":
        renderer.error(
            code="auth_use_logout_for_cloud",
            message="Comfy Cloud uses OAuth — use `comfy cloud logout` to clear the session.",
            hint="run: comfy cloud logout",
            details={"provider": provider},
        )
        raise typer.Exit(code=1)
    removed = store.remove(provider)
    if not removed:
        renderer.error(
            code="auth_not_found",
            message=f"No stored key for {provider!r}.",
            hint="run: comfy auth list",
            details={"provider": provider},
        )
        raise typer.Exit(code=1)
    if renderer.is_pretty():
        rprint(f"[bold]Removed token for {provider}[/bold]")
    renderer.emit(
        {
            "providers": [r.to_dict(redact=True) for r in store.list_records()],
            "supported": list(store.SUPPORTED_PROVIDERS),
            "path": str(store.secrets_path()),
            "action": "remove",
        },
        command="auth remove",
        changed=True,
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _render_pretty_list(*, records):
    """Pretty-render the auth list (third-party provider tokens only)."""
    from rich.console import Group
    from rich.text import Text

    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.output.branding import branded_panel
    from comfy_cli.output.panels import auth_empty_panel, auth_list_table

    renderer = get_renderer()
    path = str(store.secrets_path())

    if not records:
        # Empty-state has its own panel; brand it via the canonical wrapper.
        body = auth_empty_panel(supported=list(store.SUPPORTED_PROVIDERS), path=path)
    else:
        redacted = [r.to_dict(redact=True) for r in records]
        body = auth_list_table(redacted, supported=list(store.SUPPORTED_PROVIDERS), path=path)

    hint = Text("Comfy Cloud sign-in lives under `comfy cloud whoami`.", style="dim")
    group = Group(body, Text(""), hint)

    renderer.console().print(branded_panel(group, title="auth", version=ConfigManager().get_cli_version()))
