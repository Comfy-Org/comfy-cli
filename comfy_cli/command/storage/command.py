"""``comfy storage``: Comfy's storage daemon credentials, storage locations and their grants.

Asset Manager answers only Comfy's admins, and on a grant the person it is to, signed in with ``comfy cloud login``.
"""

from __future__ import annotations

import getpass
import os
import shlex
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

app = typer.Typer(
    no_args_is_help=True,
    help="Comfy's storage daemons and storage locations (Comfy admins only), and grants of a location.",
)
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
        "List, show, test, register and remove the storage locations Comfy's storage daemons serve. Calls "
        "COMFY_ASSET_MANAGER_URL, else the production platform API, with your `comfy cloud login` sign-in or "
        "COMFY_CLOUD_AUTH_TOKEN. Until production serves Asset Manager, set "
        "COMFY_ASSET_MANAGER_URL=https://testplatformapi.comfy.org/asset-manager for dev."
    ),
)
app.add_typer(location_app, name="location")
grant_app = typer.Typer(
    no_args_is_help=True,
    help=(
        "Offer one of Comfy's storage locations to a workspace or a person, accept an offer, show a grant and revoke "
        "it. Comfy's admins offer; the person a grant is to accepts it; either side shows and revokes it. Calls "
        "COMFY_ASSET_MANAGER_URL, else the production platform API, with your `comfy cloud login` sign-in or "
        "COMFY_CLOUD_AUTH_TOKEN. Until production serves Asset Manager, set "
        "COMFY_ASSET_MANAGER_URL=https://testplatformapi.comfy.org/asset-manager for dev."
    ),
)
app.add_typer(grant_app, name="grant")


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
_LOCATION_REGISTER = "storage location register"
_LOCATION_REMOVE = "storage location remove"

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


def _new_location_id_given(value: str) -> str:
    if not value.strip():
        raise typer.BadParameter("a storage location id is not empty; pass the new location's id")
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
        _print_location(renderer, location)
    renderer.emit(location, command=_LOCATION_SHOW, changed=False)


def _print_location(renderer: Renderer, location: dict) -> None:
    console = renderer.console()
    console.print(Text(sanitize_value(location["storage_location_id"])), soft_wrap=True)
    for heading, key in _LOCATION_COLUMNS[1:3] + (("PREFIX", "prefix"),) + _LOCATION_COLUMNS[3:]:
        value = location.get(key)
        if key == "prefix" and value == "":
            value = "(whole bucket)"
        console.print(Text(f"  {heading}: {sanitize_value(value or '-')}"), soft_wrap=True)
    if binding := location.get("binding"):
        console.print(Text(f"  BINDING MEMBER: {sanitize_value(binding['member'])}"), soft_wrap=True)
        console.print(Text(f"  BINDING ROLE: {sanitize_value(binding['role'])}"), soft_wrap=True)


def _bind_command(location: dict) -> str:
    """The gcloud command the bucket's owner runs, each value from Asset Manager's answer and shell-quoted."""
    binding = location["binding"]
    bucket, member, role = (sanitize_value(value) for value in (location["bucket"], binding["member"], binding["role"]))
    return (
        f"gcloud storage buckets add-iam-policy-binding {shlex.quote(f'gs://{bucket}')} "
        f"--member={shlex.quote(member)} --role={shlex.quote(role)}"
    )


def _bucket_given(value: str) -> str:
    if not value.strip():
        raise typer.BadParameter("a bucket is not empty; pass the Google Cloud Storage bucket's name")
    return value


@location_app.command(
    "register",
    help=(
        "Register a whole Google Cloud Storage bucket as one of Comfy's storage locations, pending until a test "
        "passes. Asset Manager makes the location a principal of its own and answers the IAM binding the bucket's "
        "owner adds; this prints the gcloud command that adds it, and never runs it. Registering the same id and "
        "bucket again changes nothing, except to give the location a principal an earlier attempt could not make."
    ),
)
@tracking.track_command("storage")
def location_register_cmd(
    location_id: Annotated[
        str,
        typer.Argument(
            help="The new location's id, which Asset Manager never gives to another location, even once removed.",
            show_default=False,
            callback=_new_location_id_given,
        ),
    ],
    bucket: Annotated[
        str,
        typer.Option(
            "--bucket",
            help="The Google Cloud Storage bucket's name, passed to Asset Manager as written.",
            show_default=False,
            callback=_bucket_given,
        ),
    ],
) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        location = StorageClient.from_credentials().register_location(location_id, bucket)
    except StorageAPIError as error:
        raise _fail(renderer, error, _LOCATION_REGISTER) from error

    if renderer.is_pretty():
        console = renderer.console()
        location_name = sanitize_value(location["storage_location_id"])
        renderer.success(f"Storage location {location_name} is registered, {sanitize_value(location['state'])}.")
        _print_location(renderer, location)
        if location["state"] == "removing":
            # A repeat during a removal answers the location as it is; a test passes there without activating it.
            renderer.print(Text("Asset Manager is removing this location: do not run its binding command, shown here:"))
            console.print(Text(f"  # {_bind_command(location)}"), soft_wrap=True)
        else:
            renderer.print(Text("Next: the bucket's owner adds the location's principal to the bucket:"))
            console.print(Text(f"  {_bind_command(location)}"), soft_wrap=True)
            renderer.print(Text("Then test it; a passing test makes the location active:"))
            console.print(Text(f"  comfy storage location test {shlex.quote(location_name)}"), soft_wrap=True)
    # No `changed`: a repeat answers 200 even where it gave the location the principal an earlier attempt lacked.
    renderer.emit(location, command=_LOCATION_REGISTER)


@location_app.command(
    "remove",
    help=(
        "Remove one of Comfy's storage locations that nothing uses. Removal is final: the location takes no upload "
        "and serves no read, and its id is never given to another location. Asset Manager refuses a location "
        "that assets, upload commands, workspace defaults or accepted grants use, and counts each."
    ),
)
@tracking.track_command("storage")
def location_remove_cmd(
    ctx: typer.Context,
    location_id: _LocationID,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    location_name = sanitize_value(location_id)
    renderer.warn(
        f"Removing storage location {location_name} is final: it takes no upload and serves no read, and its id "
        "is never given to another location."
    )
    # `confirm` refuses through the renderer, which otherwise names the root command.
    renderer.command = _LOCATION_REMOVE
    if not confirm(
        f"Remove storage location {location_name}?",
        yes=yes,
        error_code="storage_remove_needs_confirm",
        details={"storage_location_id": location_id},
        ctx=ctx,
    ):
        renderer.info("Not removed.")
        return
    try:
        # After the question, so a remove nobody confirms builds no client, refreshes no token and sends nothing.
        location = StorageClient.from_credentials().remove_location(location_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _LOCATION_REMOVE) from error
    if renderer.is_pretty():
        renderer.success(f"Storage location {location_name} is {sanitize_value(location['state'])}.")
    # No `changed`: Asset Manager answers a location already removed the same way.
    renderer.emit(location, command=_LOCATION_REMOVE)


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


_GRANT_OFFER = "storage grant offer"
_GRANT_ACCEPT = "storage grant accept"
_GRANT_SHOW = "storage grant show"
_GRANT_REVOKE = "storage grant revoke"

#: Comfy's own bucket's storage location, which every workspace holding no grant of it uploads to.
_COMFY_BUCKET_LOCATION_ID = "assets"

_GRANT_FIELDS = (
    ("LOCATION", "storage_location_id"),
    ("SCOPE", "scope"),
    ("STATE", "state"),
    ("OFFERED", "created_at"),
    ("ACCEPTED", "accepted_at"),
    ("REVOKED", "revoked_at"),
)


def _grant_id_given(value: str) -> str:
    # An empty id would address another route, so it is refused before any call; Asset Manager checks the rest.
    if not value.strip():
        raise typer.BadParameter("a grant id is not empty; pass the grant id `comfy storage grant offer` printed")
    return value


def _scope_given(value: str) -> str:
    if not value.strip():
        raise typer.BadParameter("a scope is not empty; pass workspace:<id> or user:<id>@workspace:<id>")
    return value


_GrantID = Annotated[
    str,
    typer.Argument(
        help="The grant's id, as `comfy storage grant offer` printed it.",
        show_default=False,
        callback=_grant_id_given,
    ),
]


def _print_grant(renderer: Renderer, grant: dict) -> None:
    console = renderer.console()
    console.print(Text(sanitize_value(grant["grant_id"])), soft_wrap=True)
    for heading, key in _GRANT_FIELDS:
        console.print(Text(f"  {heading}: {sanitize_value(grant.get(key) or '-')}"), soft_wrap=True)


@grant_app.command(
    "offer",
    help=(
        "Offer one of Comfy's storage locations to a workspace or a person, as one of Comfy's admins. The scope's "
        "uploads may use the location once its admin accepts the grant. Offering to a scope that already holds an "
        "offered or accepted grant changes nothing."
    ),
)
@tracking.track_command("storage")
def grant_offer_cmd(
    location_id: _LocationID,
    grant_scope: Annotated[
        str,
        typer.Option(
            "--scope",
            help="Who the offer is to, workspace:<id> or user:<id>@workspace:<id>, passed to Asset Manager as written.",
            show_default=False,
            callback=_scope_given,
        ),
    ],
) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        grant, changed = StorageClient.from_credentials().offer_grant(location_id, grant_scope)
    except StorageAPIError as error:
        raise _fail(renderer, error, _GRANT_OFFER) from error

    if renderer.is_pretty():
        grant_id, state = sanitize_value(grant["grant_id"]), sanitize_value(grant["state"])
        if changed:
            renderer.success(f"Offered storage location {sanitize_value(location_id)}: grant {grant_id}, {state}.")
        else:
            renderer.info(f"The scope already holds grant {grant_id} of this location, {state}; nothing changed.")
        _print_grant(renderer, grant)
        if grant["state"] == "offered":
            renderer.print(_accept_step(grant))
    renderer.emit(grant, command=_GRANT_OFFER, changed=changed)


@grant_app.command(
    "accept",
    help="Accept a grant, as the person it is to, so the scope's uploads may use its storage location.",
)
@tracking.track_command("storage")
def grant_accept_cmd(grant_id: _GrantID) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        grant = StorageClient.from_credentials().accept_grant(grant_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _GRANT_ACCEPT) from error

    if renderer.is_pretty():
        renderer.success(f"Grant {sanitize_value(grant['grant_id'])} is {sanitize_value(grant['state'])}.")
        _print_grant(renderer, grant)
    # No `changed`: Asset Manager answers a grant already accepted the same way.
    renderer.emit(grant, command=_GRANT_ACCEPT)


@grant_app.command("show", help="Show one grant, in any state, as an admin of either side.")
@tracking.track_command("storage")
def grant_show_cmd(grant_id: _GrantID) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        grant = StorageClient.from_credentials().get_grant(grant_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _GRANT_SHOW) from error

    if renderer.is_pretty():
        _print_grant(renderer, grant)
    renderer.emit(grant, command=_GRANT_SHOW, changed=False)


def _accept_step(grant: dict) -> Text:
    # Asset Manager admits nobody as a workspace scope's admin, so only a person's grant can be accepted.
    if grant["scope"].startswith("workspace:"):
        return Text(
            "Nobody can accept a workspace's grant yet: Asset Manager admits no workspace admin, so the offer waits."
        )
    return Text(f"Next: the person it is to runs `comfy storage grant accept {sanitize_value(grant['grant_id'])}`.")


def _revoke_warning(grant: dict) -> str:
    location, scope = sanitize_value(grant["storage_location_id"]), sanitize_value(grant["scope"])
    warning = f"Once revoked, {scope} can no longer use storage location {location} through this grant."
    if grant["storage_location_id"] == _COMFY_BUCKET_LOCATION_ID and grant["scope"].startswith("workspace:"):
        warning += (
            " This is Comfy's own bucket: the workspace's uploads there end too, unless something else grants it "
            "the bucket."
        )
    return warning


@grant_app.command(
    "revoke",
    help=(
        "Revoke a grant, as an admin of either side. It reads the grant first and names the location and scope it "
        "ends; only a new offer restores it."
    ),
)
@tracking.track_command("storage")
def grant_revoke_cmd(
    ctx: typer.Context,
    grant_id: _GrantID,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt; the grant is still read.")
    ] = False,
) -> None:
    from comfy_cli.storage_api import StorageAPIError, StorageClient

    renderer = get_renderer()
    try:
        client = StorageClient.from_credentials()
        grant = client.get_grant(grant_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _GRANT_REVOKE) from error
    renderer.warn(_revoke_warning(grant))
    # `confirm` refuses through the renderer, which otherwise names the root command.
    renderer.command = _GRANT_REVOKE
    if not confirm(
        f"Revoke grant {sanitize_value(grant_id)} of storage location "
        f"{sanitize_value(grant['storage_location_id'])} to {sanitize_value(grant['scope'])}?",
        yes=yes,
        error_code="storage_grant_revoke_needs_confirm",
        details={
            "grant_id": grant_id,
            "storage_location_id": grant["storage_location_id"],
            "scope": grant["scope"],
        },
        ctx=ctx,
    ):
        renderer.info("Not revoked.")
        return
    try:
        client.revoke_grant(grant_id)
    except StorageAPIError as error:
        raise _fail(renderer, error, _GRANT_REVOKE) from error
    if renderer.is_pretty():
        renderer.success(
            f"Revoked grant {sanitize_value(grant_id)} of storage location "
            f"{sanitize_value(grant['storage_location_id'])} to {sanitize_value(grant['scope'])}."
        )
    # No `changed`: Asset Manager answers 204 for a grant already revoked, too.
    renderer.emit(
        {
            "grant_id": grant_id,
            "storage_location_id": grant["storage_location_id"],
            "scope": grant["scope"],
            "revoked": True,
        },
        command=_GRANT_REVOKE,
    )
