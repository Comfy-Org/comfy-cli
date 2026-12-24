"""List deployments with Build and deletion filtering."""

from __future__ import annotations

import urllib.error
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import typer

from comfy_cli.builder_api import BuilderAuthError
from comfy_cli.command.build_paths import BuildPaths, BuildSpecNotFoundError, resolve_build_paths
from comfy_cli.command.build_spec import BuildSpecInvalidError, JsonObject, JsonValue, read_build_spec
from comfy_cli.command.deploy_resolve import (
    AmbiguousBuildError,
    BuildNotFoundError,
    BuildNotPushedError,
    DeployResolveError,
)
from comfy_cli.command.deploy_runtime import command_clients as _command_clients
from comfy_cli.command.deploy_runtime import render_spec_error
from comfy_cli.command.deploy_types import deployment_name, required_string, server_shape_error
from comfy_cli.deploy_api_errors import DeployAPIError
from comfy_cli.http import ResponseTooLarge
from comfy_cli.listing_cursor import (
    MAX_LIMIT,
    SEARCH_MAX_PAGES,
    SEARCH_PAGE_SIZE,
    Collected,
    CursorInvalidError,
    Position,
    collect,
    decode_cursor,
    namespaced,
)
from comfy_cli.output import get_renderer
from comfy_cli.output.sanitize import sanitize_markup


@dataclass(frozen=True, slots=True)
class ListRequest:
    path: str | None
    include_deleted: bool
    workspace: bool
    status: str | None
    limit: int
    build: str | None = None
    name: str | None = None
    cursor: str | None = None


class ListArgumentError(DeployResolveError):
    code = "deploy_bad_request"

    def __init__(self, message: str, hint: str, details: JsonObject) -> None:
        self.hint = hint
        self.details = details
        super().__init__(message)


@runtime_checkable
class DeploymentPageClient(Protocol):
    def iter_deployments(
        self,
        *,
        status: str | None = None,
        limit: int | None = None,
    ) -> Iterator[JsonObject]: ...


def _version_of(release: JsonObject) -> int | None:
    version = release.get("version")
    return version if isinstance(version, int) and not isinstance(version, bool) else None


def _release_column(deployment: JsonObject) -> str:
    version = deployment.get("releaseVersion")
    if isinstance(version, int):
        return f"  v{version}"
    release_id = deployment.get("releaseId")
    return f"  {release_id}" if isinstance(release_id, str) and release_id else ""


def _editor_of(row: JsonObject) -> bool | None:
    # A comfy-deploy older than the editor switch sends no `editor`.
    editor = row.get("editor")
    return editor if isinstance(editor, bool) else None


def _editor_column(deployment: JsonObject) -> str:
    editor = deployment.get("editor")
    return "" if editor is None else f"  editor {'on' if editor else 'off'}"


def _build_paths_or_workspace(path: str | None) -> BuildPaths | None:
    """The Build's paths, or None to list the workspace.

    A bare `deploy ls` with no spec in the current directory lists the
    workspace, as `--workspace` does. A PATH the caller named still has to hold
    a spec, so a typo is not read as "every Build". The note goes to stderr in
    every mode, so a piped listing holds only the rows."""
    try:
        return resolve_build_paths(path)
    except BuildSpecNotFoundError:
        if path:
            raise
        note = "No build spec here, so this lists every Build's deployments (as --workspace)."
        get_renderer().stderr_console().print(note)
        return None


def _page_rows(page: JsonObject) -> list[JsonObject]:
    page_rows = page.get("deployments")
    if not isinstance(page_rows, list):
        raise server_shape_error("the deployment list page has no deployments array")
    rows: list[JsonObject] = []
    for row in page_rows:
        if not isinstance(row, dict):
            raise server_shape_error("the deployment list contains a non-object row")
        rows.append(row)
    return rows


def _segment(value: str) -> bool:
    """Whether ``value`` can be one Build id in a URL path."""
    return bool(value.strip(".")) and "/" not in value


def _builds_for(builder, value: str) -> tuple[list[JsonObject], bool]:
    """The Builds ``--build`` names, and whether the name search read every page.

    ``build:<id>`` is that id. Anything else is first looked up as an exact
    Build name through the builder's name filter (each returned name checked
    again), and taken as an id when no Build holds that name."""
    if value.startswith("build:"):
        build_id = value[len("build:") :]
        if not _segment(build_id):
            raise BuildNotFoundError(value)
        return [{"id": build_id, "name": None}], True
    found = collect(
        builder.iter_build_pages(name=value, limit=SEARCH_PAGE_SIZE),
        lambda page: page.get("builds") or [],
        Position(),
        limit=MAX_LIMIT,
        accept=lambda build: build.get("name") == value and isinstance(build.get("id"), str) and bool(build["id"]),
        max_pages=SEARCH_MAX_PAGES,
    )
    if found.rows:
        return [{"id": build["id"], "name": build["name"]} for build in found.rows], found.complete
    if not _segment(value):
        raise BuildNotFoundError(value)
    return [{"id": value, "name": None}], found.complete


def _release_versions(builder, build: str, build_id: str) -> dict[str, int | None]:
    try:
        releases = builder.list_releases(build_id)
    except urllib.error.HTTPError as error:
        # comfy-builder answers 404 for a Build the workspace does not hold.
        if error.code == 404:
            raise BuildNotFoundError(build) from error
        raise
    return {required_string(release, "id"): _version_of(release) for release in releases}


def release_build_labels(builder, rows: list[JsonObject]) -> dict[str, JsonObject]:
    """Each row's Build, from the builder's release labels; best effort, as the rows stand without it."""
    release_ids = sorted({row["releaseId"] for row in rows if isinstance(row.get("releaseId"), str)})[:100]
    read = getattr(builder, "release_labels", None)
    if not release_ids or read is None:
        return {}
    try:
        labels = read(release_ids)
    except Exception:  # noqa: BLE001 - a missing Build label never fails the listing
        return {}
    return {
        label["releaseId"]: label
        for label in labels
        if isinstance(label, dict) and isinstance(label.get("releaseId"), str)
    }


def _identified(row: JsonObject, build_id: str | None, build_name: str | None) -> JsonObject:
    deployment = namespaced("deployment", row.get("id"))
    return {
        **row,
        "name": deployment_name(row),
        "editor": _editor_of(row),
        "deployment": deployment,
        "release": namespaced("release", row.get("releaseId")),
        "build": namespaced("build", build_id),
        "buildName": build_name,
        "target": deployment,
    }


def run_ls(request: ListRequest) -> None:
    renderer = get_renderer()
    try:
        position = decode_cursor(request.cursor)
        if request.build is not None and request.workspace:
            raise ListArgumentError(
                "--build and --workspace name different scopes",
                "pass one of them",
                {"invalid": ["--build", "--workspace"]},
            )
        builder, candidate = _command_clients()
        if not isinstance(candidate, DeploymentPageClient):
            raise server_shape_error("the deploy client cannot list deployment pages")

        # The Builds listed, each with its own releases and their versions; None
        # lists the workspace, where rows span Builds.
        scoped: list[tuple[JsonObject, dict[str, int | None]]] | None = None
        builds_complete = True
        # What was listed, in the payload: the fallback note is on stderr only.
        scope: JsonObject = {"scope": "workspace"}
        if request.build is not None:
            builds, builds_complete = _builds_for(builder, request.build)
            if len(builds) > 1 and (request.name is None or request.cursor is not None):
                raise AmbiguousBuildError(request.build, [required_string(build, "id") for build in builds])
            scoped = [
                (build, _release_versions(builder, request.build, required_string(build, "id"))) for build in builds
            ]
            if len(builds) == 1:
                scope = {"scope": "build", "buildId": required_string(builds[0], "id")}
            else:
                scope = {"scope": "builds", "buildIds": [required_string(build, "id") for build in builds]}
        else:
            paths = None if request.workspace else _build_paths_or_workspace(request.path)
            if paths is not None:
                spec = read_build_spec(paths.spec_file)
                build_id = spec.get("id")
                if not isinstance(build_id, str) or not build_id:
                    raise BuildNotPushedError
                scope = {"scope": "build", "buildId": build_id}
                versions = {
                    required_string(release, "id"): _version_of(release) for release in builder.list_releases(build_id)
                }
                scoped = [({"id": build_id, "name": None}, versions)]

        searching = request.name is not None
        page_size = SEARCH_PAGE_SIZE if searching else request.limit

        def accept_for(versions: dict[str, int | None] | None):
            def accept(row: JsonObject) -> bool:
                if versions is not None and required_string(row, "releaseId") not in versions:
                    return False
                if not request.include_deleted and row.get("deletedAt") is not None:
                    return False
                # comfy-deploy's name filter is a narrowing, not a guarantee: every name is checked here.
                return not searching or deployment_name(row) == request.name

            return accept

        def read(build: JsonObject | None, versions: dict[str, int | None] | None, start: Position) -> Collected:
            # Server filters go only with --build: a cursor is reused with the flags that made it.
            filters: JsonObject = {}
            if request.build is not None and build is not None:
                filters["build_id"] = required_string(build, "id")
                if searching:
                    filters["name"] = request.name
            if start.after is not None:
                filters["after"] = start.after
            pages = candidate.iter_deployments(status=request.status, limit=page_size, **filters)
            return collect(
                pages,
                _page_rows,
                start,
                limit=request.limit,
                accept=accept_for(versions),
                max_pages=SEARCH_MAX_PAGES if searching else None,
            )

        deployments: list[JsonObject] = []
        if scoped is None:
            collected = read(None, None, position)
            labels = release_build_labels(builder, collected.rows)
            for row in collected.rows:
                label = labels.get(row["releaseId"], {})
                build_id = label.get("buildId") if isinstance(label.get("buildId"), str) else None
                build_name = label.get("buildName") if isinstance(label.get("buildName"), str) else None
                deployments.append(_identified(row, build_id, build_name))
            next_cursor, complete = collected.next_cursor, collected.complete
        else:
            next_cursor, complete = None, builds_complete
            for build, versions in scoped:
                collected = read(build, versions, position)
                build_id = required_string(build, "id")
                build_name = build.get("name") if isinstance(build.get("name"), str) else None
                for row in collected.rows:
                    named = _identified(row, build_id, build_name)
                    version = versions[row["releaseId"]]
                    deployments.append(named if version is None else {**named, "releaseVersion": version})
                complete = complete and collected.complete
                if len(scoped) == 1:
                    next_cursor = collected.next_cursor

        if renderer.is_pretty():
            if not deployments:
                renderer.info("No deployments found.")
            for deployment in deployments:
                marker = " (deleted)" if deployment.get("deletedAt") is not None else ""
                renderer.print(
                    f"  {sanitize_markup(deployment['name'] or '-')}  {required_string(deployment, 'id')}"
                    f"  {required_string(deployment, 'status')}{_release_column(deployment)}"
                    f"{_editor_column(deployment)}{marker}"
                )
        if renderer.is_pretty() and not complete:
            if next_cursor is not None:
                renderer.info(f"More deployments may follow: pass --cursor {next_cursor}")
            else:
                renderer.info("More deployments may follow: name one Build with --build build:<id> to read on.")
        payload_rows: list[JsonValue] = [*deployments]
        payload: JsonObject = {"deployments": payload_rows, **scope, "nextCursor": next_cursor, "complete": complete}
        if searching:
            payload["name"] = request.name
        renderer.emit(payload, command="deploy ls", changed=False)
    except (BuildSpecNotFoundError, BuildSpecInvalidError) as error:
        render_spec_error(renderer, error)
        raise typer.Exit(code=1) from error
    except DeployResolveError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    except DeployAPIError as error:
        renderer.error(code=error.code, message=str(error), hint=error.hint, details=error.details)
        raise typer.Exit(code=1) from error
    except BuilderAuthError as error:
        renderer.error(code="deploy_not_signed_in", message=str(error))
        raise typer.Exit(code=1) from error
    except CursorInvalidError as error:
        renderer.error(
            code="deploy_bad_request",
            message=str(error),
            hint="pass the nextCursor value from the previous call unchanged, with the same flags",
            details={"invalid": ["--cursor"]},
        )
        raise typer.Exit(code=1) from error
    except (ResponseTooLarge, TimeoutError, urllib.error.URLError, KeyError) as error:
        renderer.error(code="deploy_server_error", message=str(error))
        raise typer.Exit(code=1) from error
