"""``comfy storage``: Comfy's storage daemon credentials and storage locations.

Asset Manager answers only Comfy's admins, signed in with ``comfy cloud login``.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.text import Text

from comfy_cli import tracking
from comfy_cli.interaction import confirm
from comfy_cli.output import get_renderer
from comfy_cli.output.renderer import Renderer
from comfy_cli.output.sanitize import sanitize_value

app = typer.Typer(no_args_is_help=True, help="Comfy's storage daemons and storage locations (Comfy admins only).")
credential_app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Issue, list and revoke the credentials Comfy's storage daemons poll Asset Manager with. "
        "Rotate every 90 days: issue a new credential, move the daemons to it, then revoke the old one once "
        "`ls` shows its last poll over a minute old. Calls COMFY_ASSET_MANAGER_URL, else the production "
        "platform API, with your `comfy cloud login` sign-in or COMFY_CLOUD_AUTH_TOKEN. Until production serves "
        "Asset Manager, set COMFY_ASSET_MANAGER_URL=https://testplatformapi.comfy.org/asset-manager for dev."
    ),
)
app.add_typer(credential_app, name="daemon-credential")
location_app = typer.Typer(
    no_args_is_help=True,
    help=(
        "List, show and test the storage locations Comfy's storage daemons serve. Calls COMFY_ASSET_MANAGER_URL, "
        "else the production platform API, with your `comfy cloud login` sign-in or COMFY_CLOUD_AUTH_TOKEN. Until "
        "production serves Asset Manager, set COMFY_ASSET_MANAGER_URL=https://testplatformapi.comfy.org/asset-manager "
        "for dev."
    ),
)
app.add_typer(location_app, name="location")


def _next_step(secret_file: Path | None) -> Text:
    start = (
        f"run each storage daemon with {secret_file} as its credential file"
        if secret_file
        else ("start each storage daemon with this credential")
    )
    return Text(
        f"Next: {start}. When rotating, once `comfy storage daemon-credential ls` shows the old credential's last "
        "poll over a minute old, revoke it with `comfy storage daemon-credential revoke <old credential id>`."
    )


class SecretFileError(Exception):
    """The secret file cannot be claimed or written; ``code`` is its registered error code."""

    def __init__(self, code: str, message: str, details: dict) -> None:
        self.code = code
        self.details = details
        super().__init__(message)


_ISSUE = "storage daemon-credential issue"
_LS = "storage daemon-credential ls"
_REVOKE = "storage daemon-credential revoke"


def _fail(renderer: Renderer, error, command: str) -> typer.Exit:
    renderer.error(
        code=error.code,
        message=str(error),
        hint=getattr(error, "hint", None),
        details=error.details,
        command=command,
    )
    return typer.Exit(code=1)


def _claim_secret_file(path: Path) -> int:
    """Create the file, empty, readable and writable by its owner alone, and refuse one that exists.

    ``O_EXCL`` refuses any existing name, a symbolic link included, so a running
    storage daemon's secret is never overwritten. Creating it before the call
    means a path that cannot be written fails before any credential exists.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as error:
        raise SecretFileError(
            code="storage_secret_file_exists",
            message=f"{path} already exists; name a new file, so no storage daemon's secret is overwritten",
            details={"secret_file": str(path)},
        ) from error
    except OSError as error:
        raise SecretFileError(
            code="storage_secret_file_unwritable",
            message=f"cannot create {path}: {error.strerror or error}",
            details={"secret_file": str(path)},
        ) from error
    try:
        _restrict_to_owner(path)
    except (OSError, subprocess.SubprocessError) as error:
        os.close(fd)
        _remove_quietly(path)
        raise SecretFileError(
            code="storage_secret_file_unwritable",
            message=f"cannot make {path} readable only by you: {error}",
            details={"secret_file": str(path)},
        ) from error
    return fd


def _restrict_to_owner(path: Path) -> None:
    """On Windows, where a file's mode sets only its read-only flag, replace its inherited access with its owner's.

    POSIX needs nothing more: ``os.open``'s mode 0600 already limits it.
    """
    if os.name != "nt":
        return
    from comfy_cli._safe_exec import resolve_binary

    icacls = resolve_binary("icacls")
    if icacls is None:
        raise OSError("icacls, which sets the file's access, was not found")
    domain, user = os.environ.get("USERDOMAIN", ""), os.environ.get("USERNAME") or getpass.getuser()
    account = f"{domain}\\{user}" if domain else user
    subprocess.run(
        [icacls, str(path), "/inheritance:r", "/grant:r", f"{account}:F"],
        check=True,
        capture_output=True,
        timeout=30,
    )


def _write_secret(fd: int, path: Path, secret: str, credential_id: str) -> None:
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(secret.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        left = "no copy of it is left" if _remove_quietly(path) else f"{path} may still hold it, so delete that file"
        raise SecretFileError(
            code="storage_secret_file_unwritable",
            message=f"credential {credential_id} was issued, but its secret could not be written to {path} "
            f"({error.strerror or error}); {left}, revoke it with "
            f"`comfy storage daemon-credential revoke {credential_id}` and issue another",
            details={"secret_file": str(path), "credential_id": credential_id},
        ) from error


def _remove_quietly(path: Path) -> bool:
    """Remove the file, and say whether it is gone."""
    try:
        path.unlink()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


@credential_app.command(
    "issue",
    help=(
        "Issue a credential for Comfy's storage daemons. Its secret is shown only once: with --secret-file it "
        "goes to a new file only you can read, and is never printed."
    ),
)
@tracking.track_command("storage")
def issue_cmd(
    secret_file: Annotated[
        Path | None,
        typer.Option(
            "--secret-file",
            help="Write the secret to this new file, readable only by you, instead of printing it. An existing file is refused.",
            show_default=False,
        ),
    ] = None,
) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    path = secret_file.expanduser().absolute() if secret_file is not None else None
    fd: int | None = None
    try:
        if path is not None and os.path.lexists(path):
            raise SecretFileError(
                code="storage_secret_file_exists",
                message=f"{path} already exists; name a new file, so no storage daemon's secret is overwritten",
                details={"secret_file": str(path)},
            )
        client = StorageClient.from_credentials()
        if path is not None:
            fd = _claim_secret_file(path)
        try:
            issued = client.issue_credential()
        except BaseException:
            if fd is not None:
                os.close(fd)
                _remove_quietly(path)
            raise
    except (SecretFileError, StorageAPIError) as error:
        raise _fail(renderer, error, _ISSUE) from error

    credential_id = issued["credential_id"]
    if path is None:
        if renderer.is_pretty():
            renderer.success(f"Issued storage daemon credential {credential_id}.")
            renderer.print(Text("Its secret, shown only now; keep it where only the daemons read it:"))
            # Soft-wrapped: the terminal folds a long secret, but a copy from it holds no line break.
            renderer.console().print(Text(sanitize_value(issued["secret"])), soft_wrap=True)
            renderer.print(_next_step(None))
        renderer.emit(issued, command=_ISSUE, changed=True)
        return

    try:
        _write_secret(fd, path, issued["secret"], credential_id)
    except SecretFileError as error:
        raise _fail(renderer, error, _ISSUE) from error
    if renderer.is_pretty():
        renderer.success(f"Issued storage daemon credential {credential_id}.")
        renderer.print(Text(f"Its secret is in {path}, readable only by you; it was not printed."))
        renderer.print(_next_step(path))
    renderer.emit(
        {"credential_id": credential_id, "secret_file": str(path)},
        command=_ISSUE,
        changed=True,
    )


_COLUMNS = (
    ("ID", "credential_id"),
    ("SCOPE", "scope"),
    ("ISSUED", "created_at"),
    ("REVOKED", "revoked_at"),
    ("LAST POLL", "last_poll_at"),
    ("RELEASE", "last_daemon_version"),
)


def _print_rows(renderer: Renderer, rows: list[dict], columns: tuple[tuple[str, str], ...]) -> None:
    """A table where it fits whole; otherwise one block per row, so no id or time is ever cut short."""
    from rich.measure import Measurement
    from rich.table import Table

    console = renderer.console()
    cells = [[sanitize_value(row.get(key) or "-") for _, key in columns] for row in rows]
    table = Table(box=None, pad_edge=False)
    for heading, _ in columns:
        table.add_column(heading, no_wrap=True)
    for row in cells:
        table.add_row(*(Text(cell) for cell in row))
    # Measured against an unbounded width, since a measurement never exceeds the width it is given.
    if Measurement.get(console, console.options.update_width(sys.maxsize), table).maximum <= console.width:
        console.print(table)
        return
    for index, row in enumerate(cells):
        if index:
            console.print()
        console.print(Text(row[0]), soft_wrap=True)
        for (heading, _), cell in zip(columns[1:], row[1:]):
            console.print(Text(f"  {heading}: {cell}"), soft_wrap=True)


@credential_app.command("ls", help="List Comfy's storage daemon credentials, newest first, revoked ones included.")
@tracking.track_command("storage")
def ls_cmd() -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        credentials = StorageClient.from_credentials().list_credentials()
    except StorageAPIError as error:
        raise _fail(renderer, error, _LS) from error

    if renderer.is_pretty():
        if not credentials:
            renderer.info("No storage daemon credentials.")
        else:
            _print_rows(renderer, credentials, _COLUMNS)
    renderer.emit({"credentials": credentials}, command=_LS, changed=False)


@credential_app.command(
    "revoke",
    help=(
        "Revoke a storage daemon credential. Every storage daemon holding it stops: it takes no more commands, "
        "and its next poll is refused."
    ),
)
@tracking.track_command("storage")
def revoke_cmd(
    ctx: typer.Context,
    credential_id: Annotated[str, typer.Argument(help="The credential's id, as `ls` shows it.", show_default=False)],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient, check_credential_id

    renderer = get_renderer()
    try:
        # Before the id reaches a prompt: a dotted one may be a pasted secret.
        check_credential_id(credential_id)
        client = StorageClient.from_credentials()
    except StorageAPIError as error:
        raise _fail(renderer, error, _REVOKE) from error
    if renderer.is_pretty() and not yes:
        renderer.warn(
            f"Every storage daemon holding credential {credential_id} stops: it takes no more commands, "
            "and its next poll is refused."
        )
    if not confirm(
        f"Revoke storage daemon credential {credential_id}?",
        yes=yes,
        error_code="storage_revoke_needs_confirm",
        details={"credential_id": credential_id},
        ctx=ctx,
    ):
        renderer.info("Not revoked.")
        return
    try:
        client.revoke_credential(credential_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _REVOKE) from error
    if renderer.is_pretty():
        renderer.success(f"Revoked storage daemon credential {credential_id}.")
    # No `changed`: Asset Manager answers 204 for a credential already revoked, too.
    renderer.emit({"credential_id": credential_id, "revoked": True}, command=_REVOKE)


_LOCATION_LS = "storage location ls"
_LOCATION_SHOW = "storage location show"
_LOCATION_TEST = "storage location test"

_LOCATION_COLUMNS = (
    ("ID", "storage_location_id"),
    ("PROVIDER", "provider"),
    ("BUCKET", "bucket"),
    ("STATE", "state"),
    ("PRINCIPAL", "principal"),
    ("REGISTERED", "created_at"),
)


def _location_id_given(value: str) -> str:
    # An empty id would address the list route, so it is refused before any call; Asset Manager checks the rest.
    if not value.strip():
        raise typer.BadParameter("a storage location id is not empty; pass an id `comfy storage location ls` shows")
    return value


_LocationID = Annotated[
    str,
    typer.Argument(
        help="The storage location's id, as `comfy storage location ls` shows it.",
        show_default=False,
        callback=_location_id_given,
    ),
]


@location_app.command("ls", help="List Comfy's storage locations, newest first, in every state.")
@tracking.track_command("storage")
def location_ls_cmd() -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        locations = StorageClient.from_credentials().list_locations()
    except StorageAPIError as error:
        raise _fail(renderer, error, _LOCATION_LS) from error

    if renderer.is_pretty():
        if not locations:
            renderer.info("No storage locations.")
        else:
            _print_rows(renderer, locations, _LOCATION_COLUMNS)
    renderer.emit({"storage_locations": locations}, command=_LOCATION_LS, changed=False)


@location_app.command("show", help="Show one of Comfy's storage locations, in any state.")
@tracking.track_command("storage")
def location_show_cmd(location_id: _LocationID) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        location = StorageClient.from_credentials().get_location(location_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _LOCATION_SHOW) from error

    if renderer.is_pretty():
        console = renderer.console()
        console.print(Text(sanitize_value(location["storage_location_id"])), soft_wrap=True)
        for heading, key in _LOCATION_COLUMNS[1:3] + (("PREFIX", "prefix"),) + _LOCATION_COLUMNS[3:]:
            value = location.get(key)
            if key == "prefix" and value == "":
                value = "(whole bucket)"
            console.print(Text(f"  {heading}: {sanitize_value(value or '-')}"), soft_wrap=True)
    renderer.emit(location, command=_LOCATION_SHOW, changed=False)


@location_app.command(
    "test",
    help=(
        "Test a storage location: one of Comfy's storage daemons writes, reads and deletes one object there as the "
        "location's principal. Waits up to 30 seconds for the result, and exits 1 unless the test succeeded."
    ),
)
@tracking.track_command("storage")
def location_test_cmd(location_id: _LocationID) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        client = StorageClient.from_credentials()
        if renderer.is_pretty():
            renderer.info(f"Testing storage location {location_id}; this waits up to 30 seconds for a storage daemon.")
        result = client.test_location(location_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _LOCATION_TEST) from error

    outcome = result["outcome"]
    if renderer.is_pretty():
        console = renderer.console()
        for heading, key in (("OUTCOME", "outcome"), ("FAILED STEP", "failed_step"), ("ERROR", "error")):
            if result.get(key):
                console.print(Text(f"  {heading}: {sanitize_value(result[key])}"), soft_wrap=True)
        for warning in result["warnings"]:
            console.print(Text(f"  WARNING: {sanitize_value(warning)}"), soft_wrap=True)
        console.print(Text(f"  STATE AFTER IT: {sanitize_value(result['state'])}"), soft_wrap=True)
    if outcome != "succeeded":
        failed_step = result.get("failed_step")
        step = f" at its {failed_step} step" if failed_step else ""
        error = f": {result['error']}" if result.get("error") else ""
        if failed_step:
            hint = (
                f"fix what the error names at the {failed_step} step, most often the IAM binding the bucket's owner "
                "adds for the location's principal, then run the test again"
            )
        elif result.get("error"):
            hint = (
                "the test ran no step: fix what the error names, such as a location with no principal, then run the "
                "test again"
            )
        else:
            hint = (
                f"the outcome {outcome} names no step or error: check `comfy storage location show` for the "
                "location's state and principal, then run the test again"
            )
        renderer.error(
            code="storage_location_test_failed",
            message=f"storage location {location_id} failed its test{step} with {outcome}{error}",
            hint=hint,
            details={"operation": "test", "storage_location_id": location_id, "result": result},
            command=_LOCATION_TEST,
        )
        raise typer.Exit(code=1)
    if renderer.is_pretty():
        renderer.success(f"Storage location {location_id} passed its test.")
    renderer.emit({**result, "storage_location_id": location_id}, command=_LOCATION_TEST)
