"""Shared authentication, resolution, and polling for deploy commands."""

from __future__ import annotations

import http.client
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Final, NoReturn, TypeVar

import typer
from typing_extensions import assert_never

from comfy_cli import credentials
from comfy_cli.builder_api import BuilderClient, BuilderCredentialRefused
from comfy_cli.command.build import DEFAULT_BUILDER_URL
from comfy_cli.command.build_paths import BuildSpecNotFoundError, resolve_build_paths
from comfy_cli.command.build_spec import BuildSpecInvalidError, JsonObject, read_build_spec
from comfy_cli.command.deploy_progress import reattach_hint
from comfy_cli.command.deploy_resolve import (
    _STATUS_RANK,
    BuilderReleaseClient,
    DeploymentReference,
    ReleaseReference,
    ReleaseResolveRequest,
    resolve_release,
)
from comfy_cli.command.deploy_types import DeployUpClient, UpRequest, required_string, server_shape_error
from comfy_cli.deploy_api import DeployAPIError, DeployClient
from comfy_cli.output.renderer import Renderer

T = TypeVar("T")

DEPLOY_POLL_SECONDS: Final = 2.0
# Where a watch stops. `unhealthy` is here although the service can still move
# it back to `ready`: it only ever follows `ready`, so a deployment in it has
# already come up, and a watch that waited on it would wait silently for as
# long as the endpoint stays degraded.
_WATCH_TERMINAL: Final = frozenset({"ready", "unhealthy", "failed", "stopped", "stop_failed"})
# The deploy API stops answering for a few seconds each time a new version rolls
# out, and a deployment coming up does not care. So a watch rides out a 5xx or a
# dropped connection on its read, backing off, for about a minute from the first
# failure; a 4xx still ends it at once.
_UNANSWERED_DELAYS: Final = (2.0, 4.0, 8.0, 15.0, 15.0, 15.0)
_UNANSWERED_WINDOW: Final = 60.0
# A watch that gave out knows nothing about the deployment, so it must not exit
# 1, which says the deployment failed. 75 is EX_TEMPFAIL in sysexits.h.
EXIT_WATCH_LOST: Final = 75
# How long `up` follows a move onto another release before handing it back.
# Staging a large release's models can take tens of minutes.
MOVE_WATCH_SECONDS: Final = 3600.0


@dataclass(frozen=True, slots=True)
class _BuilderReleaseAdapter:
    client: BuilderClient

    def get_release(self, release_id: str) -> JsonObject:
        return _refusal_as_deploy_error(lambda: self.client.get_release(release_id))

    def list_releases(self, build_id: str) -> list[JsonObject]:
        return _refusal_as_deploy_error(lambda: self.client.list_releases(build_id))

    def list_builds(self) -> list[JsonObject]:
        return _refusal_as_deploy_error(self.client.list_builds)

    def release_labels(self, release_ids: list[str]) -> list[JsonObject]:
        return _refusal_as_deploy_error(lambda: self.client.release_labels(release_ids))

    def iter_build_pages(
        self, *, name: str | None = None, limit: int, cursor: str | None = None
    ) -> Iterator[JsonObject]:
        pages = self.client.iter_build_pages(name=name, limit=limit, cursor=cursor)
        while (page := _refusal_as_deploy_error(lambda: next(pages, None))) is not None:
            yield page


def _refusal_as_deploy_error(call: Callable[[], T]) -> T:
    """Report the builder refusing this command's credential the way the deploy service would.

    Every deploy command catches a builder ``HTTPError`` as a network failure, so
    without this a revoked key reads as an unreachable service.
    """
    try:
        return call()
    except BuilderCredentialRefused as error:
        raise DeployAPIError(
            "deploy_not_signed_in", "the builder refused the credential (401)", status=401, hint=error.hint
        ) from error


def deploy_client() -> DeployClient:
    """The comfy-deploy client every deploy command, and `comfy build quota`, reads with."""
    return DeployClient.from_credentials()


def command_clients() -> tuple[BuilderReleaseClient, DeployUpClient]:
    deploy = deploy_client()
    builder_url = os.environ.get("COMFY_BUILDER_URL") or DEFAULT_BUILDER_URL
    return _BuilderReleaseAdapter(BuilderClient.from_credentials(builder_url)), deploy


def sleep(seconds: float) -> None:
    time.sleep(seconds)


def render_spec_error(renderer: Renderer, error: BuildSpecNotFoundError | BuildSpecInvalidError) -> None:
    match error:
        case BuildSpecNotFoundError():
            renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        case BuildSpecInvalidError():
            details = {"path": str(error.path)} if error.path is not None else None
            renderer.error(code=error.code, message=str(error), details=details)
        case unreachable:
            assert_never(unreachable)


def terminal_status_error(deployment_id: str, status: str) -> JsonObject:
    """The error block a not-ok deployment envelope carries.

    The read itself succeeded, so ``data`` still holds the whole payload; this
    is the machine-readable statement of the verdict that sat beside it as
    ``error: null``.
    """
    from comfy_cli import error_codes

    registered = error_codes.get("deploy_status_terminal")
    return {
        "code": "deploy_status_terminal",
        "message": f"deployment {deployment_id} is {status}",
        "hint": registered.hint if registered is not None else None,
        "details": {"deployment_id": deployment_id, "status": status},
    }


class DeployWatchLostError(Exception):
    """The deploy API left a watch's reads unanswered for the whole retry window."""

    code = "deploy_watch_lost"

    def __init__(self, deployment_id: str, cause: Exception | None = None, *, message: str | None = None) -> None:
        super().__init__(
            message or f"the deploy API stopped answering while following deployment {deployment_id} ({cause})"
        )
        self.deployment_id = deployment_id


class DeployWatchAuthLostError(DeployWatchLostError):
    """The deploy API refused a watch's read while a refreshable sign-in remains stored.

    The client has already attempted shared session recovery and at most one
    retry. The deployment may continue remotely, so it is the watch that ended.
    """

    code = "watch_auth_lost"

    def __init__(self, deployment_id: str) -> None:
        super().__init__(
            deployment_id,
            message=f"the deploy API refused the sign-in (401) while following deployment {deployment_id}, "
            "after attempting session recovery",
        )


def _unanswered(error: Exception) -> bool:
    """A read the service never answered: a 5xx, or no response at all.

    The client raises `deploy_server_error` without a status only for a transport
    failure; a TLS failure has a code of its own and is not retried.
    """
    if not isinstance(error, DeployAPIError):
        return True
    return error.code == "deploy_server_error" and (error.status is None or error.status >= 500)


def _sign_in_refused(client: DeployUpClient, error: Exception) -> bool:
    """A 401 on a watch's read, from a client whose refreshable sign-in remains.

    A key, a handed token, or a sign-in without a refresh token keeps the
    sign-in code, because changing that credential is the fix.
    """
    if not isinstance(error, DeployAPIError) or error.status != 401:
        return False
    return credentials.sign_in_still_stored(getattr(client, "sign_in_base_url", None))


def exit_watch_lost(renderer: Renderer, error: DeployWatchLostError, hint: str | None = None) -> NoReturn:
    """Say it is the watch that gave out, not the deployment, and how to pick it up again."""
    hint = hint or f"run `{reattach_hint(error.deployment_id)}` to watch it again"
    if isinstance(error, DeployWatchAuthLostError):
        hint = f"{hint}; the stored sign-in was preserved"
    renderer.error(
        code=error.code,
        message=f"{error}; the deployment may still be coming up",
        hint=hint,
        details={"deployment_id": error.deployment_id},
        exit_code=EXIT_WATCH_LOST,
    )
    raise typer.Exit(code=EXIT_WATCH_LOST) from error


def poll_deployment(
    client: DeployUpClient,
    deployment_id: str,
    sleep_fn: Callable[[float], None],
    on_snapshot: Callable[[JsonObject], None] | None = None,
    on_unanswered: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    settled: Callable[[JsonObject], bool] | None = None,
    limit: float | None = None,
) -> JsonObject:
    """Read the deployment until it settles, handing each read to ``on_snapshot``.

    ``settled`` replaces the status test when the watch waits on something
    else, such as a move onto another release, which keeps a ready deployment
    ready throughout; it may count across reads, so each watch passes its own.
    ``limit`` bounds the whole watch in seconds, since such a wait has no
    status of its own to end on.

    The progress a watcher shows rides the same read the loop already makes, so
    watching costs the service nothing it was not already answering. A read the
    service does not answer is retried, and the first of each run of them goes to
    ``on_unanswered``; past the window this raises ``DeployWatchLostError``. A
    401 session recovery did not clear, with a refreshable sign-in still stored,
    raises ``DeployWatchAuthLostError`` at once.
    """
    failures, since, started = 0, 0.0, clock()
    while True:
        if limit is not None and clock() - started >= limit:
            raise DeployWatchLostError(
                deployment_id,
                message=f"deployment {deployment_id} was still updating after {int(limit // 60)} minutes",
            )
        try:
            snapshot = client.get_deployment(deployment_id)
        # The client maps a timeout, but a connection dropped before the status
        # line or partway through a 200's body escapes it unmapped.
        except (DeployAPIError, ConnectionError, http.client.HTTPException) as error:
            if _sign_in_refused(client, error):
                raise DeployWatchAuthLostError(deployment_id) from error
            if not _unanswered(error):
                raise
            if failures == 0:
                since = clock()
                if on_unanswered is not None:
                    on_unanswered()
            if failures == len(_UNANSWERED_DELAYS) or clock() - since >= _UNANSWERED_WINDOW:
                raise DeployWatchLostError(deployment_id, error) from error
            sleep_fn(_UNANSWERED_DELAYS[failures])
            failures += 1
            continue
        failures = 0
        if on_snapshot is not None:
            on_snapshot(snapshot)
        status = required_string(snapshot, "status")
        if settled is not None and settled(snapshot):
            return snapshot
        if settled is None and status in _WATCH_TERMINAL:
            return snapshot
        if status not in _STATUS_RANK:
            raise server_shape_error("the deployment has an unknown status", status=status)
        sleep_fn(DEPLOY_POLL_SECONDS)


def resolved_up_request(builder: BuilderReleaseClient, path: str | None, release_id: str | None) -> UpRequest:
    spec = None
    if release_id is None:
        paths = resolve_build_paths(path)
        spec = read_build_spec(paths.spec_file)
    resolved = resolve_release(builder, ReleaseResolveRequest(release_id=release_id, spec=spec))
    match resolved:
        case ReleaseReference(release=release, build_id=build_id) if build_id is not None:
            return UpRequest(release, build_id, None, None, None, None)
        case ReleaseReference():
            raise server_shape_error("the Builder release has no buildId")
        case DeploymentReference():
            raise server_shape_error("deploy up resolved a deployment instead of a release")
        case unreachable:
            assert_never(unreachable)
