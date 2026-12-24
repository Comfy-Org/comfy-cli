"""Discovery commands: name filters, cursors, partial results and catalogue coverage.

The builder and comfy-deploy are faked at the HTTP transport, so the real
clients build every query and the cursor walk is the one the commands ship.
"""

from __future__ import annotations

import copy
import importlib
import json
import urllib.error
from email.message import Message
from urllib.parse import parse_qs, urlsplit

import jsonschema
import pytest
from typer.testing import CliRunner

from comfy_cli.builder_api import BuilderClient, ReleaseCatalogResponse
from comfy_cli.cmdline import app
from comfy_cli.command.deploy_runtime import _BuilderReleaseAdapter
from comfy_cli.deploy_api import DeployClient
from comfy_cli.discovery import _read_schema as load_schema

BUILDER = "https://builder.test"
CONTROL = "https://control.test"


def _http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "refused", Message(), None)


def _page(rows: list[dict], query: dict[str, list[str]], *, cursor_key: str) -> dict:
    """One page of ``rows`` as the services page them: the cursor is an offset, the limit a page size."""
    start = int(query.get(cursor_key, ["0"])[0])
    size = int(query.get("limit", ["20"])[0])
    page: dict = {"rows": rows[start : start + size]}
    if start + size < len(rows):
        page["nextCursor"] = str(start + size)
    return page


class Builder:
    """comfy-builder's list, release and label routes."""

    def __init__(self, builds: list[dict], *, honors_name: bool = True, releases: dict | None = None) -> None:
        self.builds = builds
        self.honors_name = honors_name
        self.releases = releases or {}
        self.queries: list[tuple[str, dict[str, list[str]]]] = []
        self.list_builds_calls = 0

    def __call__(self, url: str, target: object, **kwargs) -> tuple[int, dict]:
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        self.queries.append((parts.path, query))
        if parts.path == "/v1/builds":
            if "limit" in query and query["limit"] == ["100"] and "name" not in query and "cursor" not in query:
                self.list_builds_calls += 1
            rows = self.builds
            if self.honors_name and "name" in query:
                rows = [build for build in rows if build["name"] == query["name"][0]]
            page = _page(rows, query, cursor_key="cursor")
            return 200, {"builds": page.pop("rows"), **page}
        if parts.path.startswith("/v1/builds/") and parts.path.endswith("/releases"):
            build_id = parts.path.split("/")[3]
            if build_id not in self.releases:
                raise _http_error(url, 404)
            page = _page(self.releases[build_id], query, cursor_key="cursor")
            return 200, {"releases": page.pop("rows"), **page}
        if parts.path == "/v1/release-labels":
            labels = [
                {"releaseId": release["id"], "buildId": build_id, "buildName": self._name(build_id), "version": 1}
                for build_id, releases in self.releases.items()
                for release in releases
                if release["id"] in query.get("id", [])
            ]
            return 200, {"labels": labels}
        if parts.path.startswith("/v1/releases/"):
            release_id = parts.path.rsplit("/", 1)[-1]
            return 200, {"id": release_id, "buildId": "bld-a", "status": "complete", "version": 3}
        pytest.fail(f"unexpected builder call {url}")

    def _name(self, build_id: str) -> str | None:
        return next((build["name"] for build in self.builds if build["id"] == build_id), None)


class Deploy:
    """comfy-deploy's deployment list and read."""

    def __init__(self, rows: list[dict], *, release_builds: dict[str, str], honors_filters: bool = True) -> None:
        self.rows = rows
        self.release_builds = release_builds
        self.honors_filters = honors_filters
        self.queries: list[dict[str, list[str]]] = []
        self.records: dict[str, dict] = {}

    def __call__(self, url: str, target: object, **kwargs) -> tuple[int, dict]:
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        if parts.path == "/v1/deployments":
            self.queries.append(query)
            rows = self.rows
            if self.honors_filters and "buildId" in query:
                rows = [row for row in rows if self.release_builds.get(row["releaseId"]) == query["buildId"][0]]
                if "name" in query:
                    rows = [row for row in rows if row.get("name") == query["name"][0]]
            page = _page(rows, query, cursor_key="after")
            return 200, {"deployments": page.pop("rows"), "total": len(rows), "hasMore": "nextCursor" in page, **page}
        if parts.path.startswith("/v1/deployments/"):
            return 200, copy.deepcopy(self.records[parts.path.rsplit("/", 1)[-1]])
        pytest.fail(f"unexpected comfy-deploy call {url}")


def _deployment(deployment_id: str, name: str | None, release_id: str, **extra) -> dict:
    return {
        "id": deployment_id,
        "name": name,
        "status": "ready",
        "releaseId": release_id,
        "createdAt": "2026-12-01T00:00:00Z",
        "updatedAt": "2026-12-01T00:00:00Z",
        "deletedAt": None,
        **extra,
    }


@pytest.fixture(autouse=True)
def _quiet(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr("comfy_cli.tracking.prompt_tracking_consent", lambda *args, **kwargs: None)
    monkeypatch.setattr("comfy_cli.tracking.track_event", lambda *args, **kwargs: None)
    monkeypatch.setenv("COMFY_BUILDER_TOKEN", "tok")
    monkeypatch.setenv("COMFY_BUILDER_URL", BUILDER)
    # No build spec in the working folder, so `deploy ls` is not scoped to one.
    monkeypatch.chdir(tmp_path)


def _install(monkeypatch: pytest.MonkeyPatch, builder: Builder, deploy: Deploy | None = None) -> None:
    monkeypatch.setattr("comfy_cli.builder_api.request_json", builder)
    if deploy is not None:
        monkeypatch.setattr("comfy_cli.deploy_api.request_json", deploy)
        module = importlib.import_module("comfy_cli.command.deploy_ls")
        # The deploy commands' own builder adapter, as `command_clients` hands it out.
        clients = (_BuilderReleaseAdapter(BuilderClient(BUILDER, "tok")), DeployClient(CONTROL, "tok"))
        monkeypatch.setattr(module, "_command_clients", lambda: clients)
        read_module = importlib.import_module("comfy_cli.command.deploy_read")
        monkeypatch.setattr(read_module, "_command_clients", lambda: clients)


def _run(*args: str) -> tuple[int, dict]:
    result = CliRunner().invoke(app, ["--json", *args])
    envelope = json.loads([line for line in result.stdout.splitlines() if line.strip()][-1])
    assert envelope["schema"] == "envelope/1"
    return result.exit_code, envelope


def _data(command: str, *args: str) -> dict:
    code, envelope = _run(*args)
    assert code == 0, envelope
    jsonschema.validate(envelope["data"], load_schema(command))
    return envelope["data"]


# --- build ls -------------------------------------------------------------------------------------------------------


def test_build_ls_name_returns_the_exact_match_namespaced(monkeypatch) -> None:
    # Given
    builder = Builder([{"id": "bld-a", "name": "studio"}, {"id": "bld-b", "name": "other"}])
    _install(monkeypatch, builder)

    # When
    data = _data("build_ls", "build", "ls", "--name", "studio")

    # Then
    assert [(row["id"], row["build"]) for row in data["builds"]] == [("bld-a", "build:bld-a")]
    assert data["complete"] is True and data["nextCursor"] is None
    assert ("/v1/builds", {"name": ["studio"], "limit": ["100"]}) in builder.queries


def test_build_ls_name_returns_every_build_sharing_the_name(monkeypatch) -> None:
    # Given
    builds = [{"id": "bld-a", "name": "studio"}, {"id": "bld-b", "name": "other"}, {"id": "bld-c", "name": "studio"}]
    _install(monkeypatch, Builder(builds))

    # When
    data = _data("build_ls", "build", "ls", "--name", "studio")

    # Then
    assert [row["id"] for row in data["builds"]] == ["bld-a", "bld-c"]


def test_build_ls_name_discards_near_misses_from_a_builder_that_ignores_the_filter(monkeypatch) -> None:
    # Given: the builder answers every build, a case variant among them.
    builds = [{"id": "bld-a", "name": "Studio"}, {"id": "bld-b", "name": "studio-2"}]
    _install(monkeypatch, Builder(builds, honors_name=False))

    # When
    data = _data("build_ls", "build", "ls", "--name", "studio")

    # Then
    assert data["builds"] == []
    assert data["complete"] is True


def test_build_ls_name_marks_a_search_partial_after_ten_pages_and_continues(monkeypatch) -> None:
    # Given: 1,050 non-matching builds ahead of the one match, and a builder ignoring the filter.
    builds = [{"id": f"bld-{index}", "name": "noise"} for index in range(1050)] + [{"id": "bld-x", "name": "studio"}]
    _install(monkeypatch, Builder(builds, honors_name=False))

    # When
    first = _data("build_ls", "build", "ls", "--name", "studio")
    second = _data("build_ls", "build", "ls", "--name", "studio", "--cursor", first["nextCursor"])

    # Then
    assert first["builds"] == [] and first["complete"] is False and first["nextCursor"]
    assert [row["id"] for row in second["builds"]] == ["bld-x"]
    assert second["complete"] is True


def test_build_ls_limit_pages_and_cursor_continues_without_repeats(monkeypatch) -> None:
    # Given
    builds = [{"id": f"bld-{index}", "name": f"b{index}"} for index in range(5)]
    _install(monkeypatch, Builder(builds))

    # When
    first = _data("build_ls", "build", "ls", "--limit", "2")
    second = _data("build_ls", "build", "ls", "--limit", "2", "--cursor", first["nextCursor"])
    third = _data("build_ls", "build", "ls", "--limit", "2", "--cursor", second["nextCursor"])

    # Then
    ids = [row["id"] for page in (first, second, third) for row in page["builds"]]
    assert ids == [f"bld-{index}" for index in range(5)]
    assert (first["complete"], second["complete"], third["complete"]) == (False, False, True)


def test_build_ls_without_new_flags_still_reads_every_page(monkeypatch) -> None:
    # Given
    builds = [{"id": f"bld-{index}", "name": "b"} for index in range(150)]
    builder = Builder(builds)
    _install(monkeypatch, builder)

    # When
    data = _data("build_ls", "build", "ls")

    # Then: the whole list, no paging fields, as before.
    assert len(data["builds"]) == 150
    assert "nextCursor" not in data and "complete" not in data


def test_build_ls_refuses_a_cursor_it_did_not_issue(monkeypatch) -> None:
    # Given
    _install(monkeypatch, Builder([]))

    # When
    code, envelope = _run("build", "ls", "--cursor", "not-a-cursor")

    # Then
    assert code == 1
    assert envelope["error"]["code"] == "build_missing_input"


# --- build release ls / show / logs ---------------------------------------------------------------------------------


def test_release_ls_by_namespaced_build_id_pages_with_a_cursor(monkeypatch) -> None:
    # Given: no Build folder, only the id.
    releases = {"bld-a": [{"id": f"rel-{index}", "status": "complete", "version": index} for index in range(3)]}
    _install(monkeypatch, Builder([], releases=releases))

    # When
    first = _data("build_release_ls", "build", "release", "ls", "--id", "build:bld-a", "--limit", "2")
    second = _data(
        "build_release_ls", "build", "release", "ls", "--id", "bld-a", "--limit", "2", "--cursor", first["nextCursor"]
    )

    # Then
    assert [row["release"] for row in first["releases"]] == ["release:rel-0", "release:rel-1"]
    assert first["build"] == "build:bld-a" and first["complete"] is False
    assert [row["id"] for row in second["releases"]] == ["rel-2"]
    assert second["complete"] is True


def test_release_show_by_namespaced_release_id_alone(monkeypatch) -> None:
    # Given
    _install(monkeypatch, Builder([]))

    # When
    data = _data("build_release_show", "build", "release", "show", "release:rel-9")

    # Then
    assert data["id"] == "rel-9"
    assert (data["release"], data["build"]) == ("release:rel-9", "build:bld-a")


def test_release_logs_by_release_id_without_a_target_returns_a_bounded_tail(monkeypatch) -> None:
    # Given
    calls: list[tuple] = []

    def logs(self, release_id, *, os=None, gpu=None):
        calls.append((release_id, os, gpu))
        return {"releaseId": release_id, "log": "".join(f"line {index}\n" for index in range(50)), "truncated": False}

    monkeypatch.setattr(BuilderClient, "get_release_logs", logs)

    # When
    data = _data("build_release_logs", "build", "release", "logs", "rel-9", "--tail", "3")

    # Then: the builder picked the target, and only the tail came back.
    assert calls == [("rel-9", None, None)]
    assert data["log"] == "line 47\nline 48\nline 49\n"
    assert data["tail"] == {"lines": 3, "omittedLines": 47}
    assert data["release"] == "release:rel-9"


def test_release_logs_tail_caps_one_huge_line(monkeypatch) -> None:
    # Given
    monkeypatch.setattr(
        BuilderClient,
        "get_release_logs",
        lambda self, release_id, **kwargs: {"releaseId": release_id, "log": "x" * 200_000, "truncated": False},
    )

    # When
    data = _data("build_release_logs", "build", "release", "logs", "rel-9", "--tail", "5")

    # Then
    assert len(data["log"]) == 64 * 1024


# --- build release catalog ------------------------------------------------------------------------------------------

_CATALOG = (
    b'{"KSampler": {"display_name": "KSampler", "category": "sampling"},'
    b' "KSamplerAdvanced": {"display_name": "KSampler (Advanced)", "category": "sampling"},'
    b' "SaveImage": {"display_name": "Save Image", "category": "image"},'
    b' "SamplerCustom": {"display_name": "SamplerCustom", "category": "sampling/custom_sampling"}}'
)


@pytest.fixture
def catalog(monkeypatch):
    """Serve one catalogue read; the Release-ID cache stays empty."""
    state: dict = {"response": ReleaseCatalogResponse(raw_bytes=_CATALOG, complete=True), "calls": 0}

    def read(self, release_id, *, partial=True):
        state["calls"] += 1
        response = state["response"]
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(BuilderClient, "get_release_catalog", read)
    monkeypatch.setattr("comfy_cli.cql.loader.read_release_catalog_cache", lambda *args: None)
    monkeypatch.setattr("comfy_cli.cql.loader.write_release_catalog_cache", lambda *args, **kwargs: None)
    return state


def test_release_catalog_returns_matching_classes_in_catalogue_order_with_complete_coverage(catalog) -> None:
    # When
    data = _data("build_release_catalog", "build", "release", "catalog", "release:rel-9", "--query", "sampler")

    # Then
    assert [node["class"] for node in data["nodes"]] == ["KSampler", "KSamplerAdvanced", "SamplerCustom"]
    assert data["nodes"][1] == {
        "class": "KSamplerAdvanced",
        "displayName": "KSampler (Advanced)",
        "category": "sampling",
    }
    assert (data["coverage"], data["release"], data["total"]) == ("complete", "release:rel-9", 3)
    assert data["complete"] is True


def test_release_catalog_exact_and_no_match(catalog) -> None:
    # When
    exact = _data("build_release_catalog", "build", "release", "catalog", "rel-9", "--query", "Save Image")
    none = _data("build_release_catalog", "build", "release", "catalog", "rel-9", "--query", "NoSuchNode")

    # Then
    assert [node["class"] for node in exact["nodes"]] == ["SaveImage"]
    assert none["nodes"] == [] and none["total"] == 0 and none["coverage"] == "complete"


def test_release_catalog_limit_and_cursor_continue_the_matches(catalog) -> None:
    # When
    first = _data("build_release_catalog", "build", "release", "catalog", "rel-9", "--limit", "3")
    second = _data(
        "build_release_catalog", "build", "release", "catalog", "rel-9", "--limit", "3", "--cursor", first["nextCursor"]
    )

    # Then
    assert [node["class"] for node in first["nodes"] + second["nodes"]] == [
        "KSampler",
        "KSamplerAdvanced",
        "SaveImage",
        "SamplerCustom",
    ]
    assert (first["complete"], second["complete"]) == (False, True)


def test_release_catalog_reports_a_partial_catalogue(catalog) -> None:
    # Given
    catalog["response"] = ReleaseCatalogResponse(raw_bytes=b'{"KSampler": {}}', complete=False)

    # When
    data = _data("build_release_catalog", "build", "release", "catalog", "rel-9")

    # Then
    assert data["coverage"] == "partial"
    assert [node["class"] for node in data["nodes"]] == ["KSampler"]


@pytest.mark.parametrize("failure", [404, 503], ids=["no-catalogue", "builder-down"])
def test_release_catalog_is_unavailable_when_none_can_be_read(catalog, failure: int) -> None:
    # Given
    catalog["response"] = _http_error(f"{BUILDER}/v1/releases/rel-9/catalog", failure)

    # When
    data = _data("build_release_catalog", "build", "release", "catalog", "rel-9")

    # Then: one bounded retry for a server failure, none for a missing catalogue.
    assert data["coverage"] == "unavailable" and data["nodes"] == []
    assert catalog["calls"] == (1 if failure == 404 else 2)


def test_release_catalog_reports_a_refused_credential(catalog) -> None:
    # Given
    catalog["response"] = _http_error(f"{BUILDER}/v1/releases/rel-9/catalog", 401)

    # When
    code, envelope = _run("build", "release", "catalog", "rel-9")

    # Then
    assert code == 1
    assert envelope["error"]["code"] == "build_not_signed_in"


# --- deploy ls ------------------------------------------------------------------------------------------------------

_RELEASES = {
    "bld-a": [{"id": "rel-a1", "version": 1}, {"id": "rel-a2", "version": 2}],
    "bld-b": [{"id": "rel-b1", "version": 1}],
}
_RELEASE_BUILDS = {"rel-a1": "bld-a", "rel-a2": "bld-a", "rel-b1": "bld-b"}


def _deploy_world(rows: list[dict], *, builds: list[dict] | None = None, honors_filters: bool = True):
    builder = Builder(builds or [{"id": "bld-a", "name": "studio"}, {"id": "bld-b", "name": "lab"}], releases=_RELEASES)
    return builder, Deploy(rows, release_builds=_RELEASE_BUILDS, honors_filters=honors_filters)


def test_deploy_ls_build_name_and_deployment_name_find_the_exact_deployment(monkeypatch) -> None:
    # Given
    rows = [
        _deployment("dep-1", "render", "rel-a2"),
        _deployment("dep-2", "preview", "rel-a1"),
        _deployment("dep-3", "render", "rel-b1"),
    ]
    builder, deploy = _deploy_world(rows)
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_ls", "deploy", "ls", "--build", "studio", "--name", "render")

    # Then
    assert len(data["deployments"]) == 1
    row = data["deployments"][0]
    assert (row["deployment"], row["target"], row["build"], row["buildName"], row["release"]) == (
        "deployment:dep-1",
        "deployment:dep-1",
        "build:bld-a",
        "studio",
        "release:rel-a2",
    )
    assert data["scope"] == "build" and data["buildId"] == "bld-a" and data["complete"] is True
    assert deploy.queries[0]["buildId"] == ["bld-a"] and deploy.queries[0]["name"] == ["render"]


def test_deploy_ls_name_without_build_searches_the_workspace_and_returns_every_match(monkeypatch) -> None:
    # Given
    rows = [
        _deployment("dep-1", "render", "rel-a2"),
        _deployment("dep-2", "renderer", "rel-a1"),
        _deployment("dep-3", "render", "rel-b1"),
    ]
    builder, deploy = _deploy_world(rows)
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_ls", "deploy", "ls", "--name", "render")

    # Then: both exact matches, each with its Build; the near miss is gone.
    assert [(row["id"], row["build"]) for row in data["deployments"]] == [
        ("dep-1", "build:bld-a"),
        ("dep-3", "build:bld-b"),
    ]
    assert data["scope"] == "workspace" and data["complete"] is True
    assert "name" not in deploy.queries[0] and "buildId" not in deploy.queries[0]


def test_deploy_ls_name_discards_rows_a_deploy_that_ignores_filters_returns(monkeypatch) -> None:
    # Given
    rows = [_deployment("dep-1", "render-2", "rel-a2"), _deployment("dep-2", "Render", "rel-a1")]
    builder, deploy = _deploy_world(rows, honors_filters=False)
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_ls", "deploy", "ls", "--build", "build:bld-a", "--name", "render")

    # Then
    assert data["deployments"] == []
    assert data["complete"] is True


def test_deploy_ls_workspace_name_search_is_partial_after_ten_pages_and_continues(monkeypatch) -> None:
    # Given: the match sits past 1,000 rows.
    rows = [_deployment(f"dep-{index}", f"n{index}", "rel-b1") for index in range(1005)]
    rows.append(_deployment("dep-x", "render", "rel-a1"))
    builder, deploy = _deploy_world(rows)
    _install(monkeypatch, builder, deploy)

    # When
    first = _data("deploy_ls", "deploy", "ls", "--name", "render")
    second = _data("deploy_ls", "deploy", "ls", "--name", "render", "--cursor", first["nextCursor"])

    # Then
    assert first["deployments"] == [] and first["complete"] is False
    assert len(deploy.queries) == 10 + 1
    assert [row["id"] for row in second["deployments"]] == ["dep-x"]
    assert second["complete"] is True


def test_deploy_ls_cursor_continues_mid_page_after_hidden_rows(monkeypatch) -> None:
    # Given: deleted rows hide among live ones, so a page's rows are not all used.
    rows = [
        _deployment("dep-1", "a", "rel-a1"),
        _deployment("dep-2", "b", "rel-a1", deletedAt="2026-12-02T00:00:00Z"),
        _deployment("dep-3", "c", "rel-a1"),
        _deployment("dep-4", "d", "rel-a1"),
        _deployment("dep-5", "e", "rel-a1"),
    ]
    builder, deploy = _deploy_world(rows)
    _install(monkeypatch, builder, deploy)

    # When
    first = _data("deploy_ls", "deploy", "ls", "--workspace", "--limit", "2")
    second = _data("deploy_ls", "deploy", "ls", "--workspace", "--limit", "2", "--cursor", first["nextCursor"])

    # Then: the second page starts after dep-3, inside the page it was read from.
    assert [row["id"] for row in first["deployments"]] == ["dep-1", "dep-3"]
    assert first["complete"] is False
    assert [row["id"] for row in second["deployments"]] == ["dep-4", "dep-5"]
    assert second["complete"] is True and second["nextCursor"] is None


def test_deploy_ls_build_name_shared_by_two_builds_searches_both(monkeypatch) -> None:
    # Given
    builds = [{"id": "bld-a", "name": "studio"}, {"id": "bld-b", "name": "studio"}]
    rows = [_deployment("dep-1", "render", "rel-a2"), _deployment("dep-2", "render", "rel-b1")]
    builder, deploy = _deploy_world(rows, builds=builds)
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_ls", "deploy", "ls", "--build", "studio", "--name", "render")

    # Then
    assert [(row["id"], row["build"]) for row in data["deployments"]] == [
        ("dep-1", "build:bld-a"),
        ("dep-2", "build:bld-b"),
    ]
    assert data["scope"] == "builds" and data["buildIds"] == ["bld-a", "bld-b"]


def test_deploy_ls_listing_a_build_name_shared_by_two_builds_asks_for_one(monkeypatch) -> None:
    # Given
    builds = [{"id": "bld-a", "name": "studio"}, {"id": "bld-b", "name": "studio"}]
    builder, deploy = _deploy_world([], builds=builds)
    _install(monkeypatch, builder, deploy)

    # When
    code, envelope = _run("deploy", "ls", "--build", "studio")

    # Then
    assert code == 1
    assert envelope["error"]["code"] == "deploy_ambiguous_build"
    assert envelope["error"]["details"]["buildIds"] == ["bld-a", "bld-b"]


def test_deploy_ls_build_id_lists_that_builds_deployments_with_versions(monkeypatch) -> None:
    # Given: the value is no Build's name, so it is the id.
    rows = [_deployment("dep-1", "render", "rel-a2"), _deployment("dep-3", "x", "rel-b1")]
    builder, deploy = _deploy_world(rows)
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_ls", "deploy", "ls", "--build", "bld-a")

    # Then
    assert [(row["id"], row["releaseVersion"]) for row in data["deployments"]] == [("dep-1", 2)]


def test_deploy_ls_unknown_build_is_not_found(monkeypatch) -> None:
    # Given
    builder, deploy = _deploy_world([])
    _install(monkeypatch, builder, deploy)

    # When
    code, envelope = _run("deploy", "ls", "--build", "nope", "--name", "render")

    # Then
    assert code == 1
    assert envelope["error"]["code"] == "deploy_build_not_found"


# --- deploy show ----------------------------------------------------------------------------------------------------


def test_deploy_show_names_build_release_pending_move_and_target(monkeypatch) -> None:
    # Given
    builder, deploy = _deploy_world([])
    deploy.records["dep-1"] = _deployment(
        "dep-1",
        "render",
        "rel-a1",
        endpointUrl="https://dep-1.run.comfy.app",
        pendingUpdate={"releaseId": "rel-a2", "baseRevision": 3, "status": "starting", "since": "t", "kind": "update"},
    )
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_show", "deploy", "show", "--deployment", "deployment:dep-1")

    # Then
    assert data["name"] == "render" and data["status"] == "ready" and data["releaseId"] == "rel-a1"
    assert (data["build"], data["buildName"], data["target"]) == ("build:bld-a", "studio", "deployment:dep-1")
    assert data["pendingMove"] == {
        "releaseId": "rel-a2",
        "release": "release:rel-a2",
        "kind": "update",
        "status": "starting",
        "since": "t",
    }
    assert data["pendingUpdate"]["baseRevision"] == 3


def test_deploy_show_without_a_pending_move_reports_none(monkeypatch) -> None:
    # Given
    builder, deploy = _deploy_world([])
    deploy.records["dep-1"] = _deployment("dep-1", None, "rel-a1")
    _install(monkeypatch, builder, deploy)

    # When
    data = _data("deploy_show", "deploy", "show", "--deployment", "dep-1")

    # Then
    assert data["pendingMove"] is None and data["name"] is None
    assert data["deployment"] == "deployment:dep-1"


@pytest.mark.parametrize(
    "value", ["deployment:", "deployment:..", "deployment:dep-1?x=1", "deployment:dep-1/x", "deployment:abc"]
)
def test_a_namespaced_deployment_that_is_no_id_is_refused_before_any_request(monkeypatch, value: str) -> None:
    # Given: the id goes into the URL path unquoted, so a blank or path-shaped one must never reach it.
    builder, deploy = _deploy_world([])
    _install(monkeypatch, builder, deploy)

    # When
    code, envelope = _run("deploy", "show", "--deployment", value)

    # Then
    assert code == 1
    assert envelope["error"]["code"] == "deploy_bad_request"
    assert builder.queries == []
