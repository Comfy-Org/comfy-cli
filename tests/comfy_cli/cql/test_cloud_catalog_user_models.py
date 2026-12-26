from __future__ import annotations

import http.server
import json
import os
import threading
import urllib.parse

import pytest

from comfy_cli.cql import loader
from comfy_cli.cql.engine import Graph, LoadError
from comfy_cli.target import Target


@pytest.fixture
def cloud_catalog_server():
    requests: list[tuple[str, str | None]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            authorization = self.headers.get("Authorization")
            requests.append((self.path, authorization))
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            include_user_models = query.get("include_user_models") == ["true"]
            model = {
                "Bearer caller-alpha": "alpha-imported.safetensors",
                "Bearer caller-beta": "beta-imported.safetensors",
            }.get(authorization)
            models = [model] if include_user_models and model is not None else []
            body = json.dumps(
                {
                    "SyntheticImportedModelLoader": {
                        "input": {"required": {"model_name": [models, {}]}},
                        "input_order": {"required": ["model_name"]},
                        "output": ["MODEL"],
                        "output_name": ["MODEL"],
                        "category": "testing",
                    }
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _route_cloud_to(server: http.server.ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve_target(**_kwargs: object) -> Target:
        return Target(
            kind="cloud",
            base_url=f"http://127.0.0.1:{server.server_port}",
            path_prefix="/api",
            auth_token=os.environ.get("COMFY_CLOUD_AUTH_TOKEN"),
        )

    monkeypatch.setattr("comfy_cli.target.resolve_target", resolve_target)


def _model_values(object_info: dict) -> list[str]:
    node = Graph.from_object_info(object_info).node("SyntheticImportedModelLoader")
    assert node is not None
    return node.inputs[0].enum_values


def test_cloud_loader_includes_user_models_for_widget_validation(
    cloud_catalog_server, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, requests = cloud_catalog_server
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "caller-alpha")
    _route_cloud_to(server, monkeypatch)

    object_info = loader.resilient_load_object_info(mode="cloud")

    assert requests == [("/api/object_info?include_user_models=true", "Bearer caller-alpha")]
    graph = Graph.from_object_info(object_info)
    node = graph.node("SyntheticImportedModelLoader")
    assert node is not None
    assert graph.widget_order_default(node.id) == ["model_name"]
    assert node.inputs[0].enum_values == ["alpha-imported.safetensors"]
    assert node.inputs[0].validate_catalog("alpha-imported.safetensors") == []

    # A second load exercises the real loader's fresh-cache path.
    assert loader.resilient_load_object_info(mode="cloud") == object_info
    assert len(requests) == 1


def test_cloud_catalog_cache_is_isolated_by_selected_caller(
    cloud_catalog_server, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, requests = cloud_catalog_server
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    _route_cloud_to(server, monkeypatch)

    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "caller-alpha")
    alpha = loader.resilient_load_object_info(mode="cloud")
    alpha_key = loader._resolve_host_key("cloud", None, None)
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "caller-beta")
    beta = loader.resilient_load_object_info(mode="cloud")
    beta_key = loader._resolve_host_key("cloud", None, None)

    assert _model_values(alpha) == ["alpha-imported.safetensors"]
    assert _model_values(beta) == ["beta-imported.safetensors"]
    assert alpha_key != beta_key
    assert "caller-alpha" not in alpha_key
    assert "caller-beta" not in beta_key
    assert loader._cache_target_label(alpha_key) == f"http://127.0.0.1:{server.server_port}"
    assert requests == [
        ("/api/object_info?include_user_models=true", "Bearer caller-alpha"),
        ("/api/object_info?include_user_models=true", "Bearer caller-beta"),
    ]


def test_stale_cloud_catalog_is_available_only_to_its_caller(
    cloud_catalog_server, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, _requests = cloud_catalog_server
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "caller-alpha")
    _route_cloud_to(server, monkeypatch)
    alpha = loader.resilient_load_object_info(mode="cloud")

    def offline(**_kwargs: object) -> dict:
        raise LoadError("synthetic catalog server unavailable")

    monkeypatch.setenv(loader.OBJECT_INFO_TTL_ENV, "0")
    monkeypatch.setattr("comfy_cli.cql.engine._load_from_target", offline)
    warnings: list[str] = []

    assert loader.resilient_load_object_info(mode="cloud", _warn=warnings.append) == alpha
    assert len(warnings) == 1
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "caller-beta")
    with pytest.raises(LoadError, match="synthetic catalog server unavailable"):
        loader.resilient_load_object_info(mode="cloud", _warn=warnings.append)
    assert len(warnings) == 1


def test_pre_user_model_cloud_cache_is_not_compatible(
    cloud_catalog_server, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, requests = cloud_catalog_server
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("COMFY_CLOUD_AUTH_TOKEN", "caller-alpha")
    _route_cloud_to(server, monkeypatch)

    base_url = f"http://127.0.0.1:{server.server_port}"
    loader.write_object_info_cache(base_url, {"LegacyCatalogWithoutImportedModels": {}})

    object_info = loader.resilient_load_object_info(mode="cloud")

    assert _model_values(object_info) == ["alpha-imported.safetensors"]
    assert requests == [("/api/object_info?include_user_models=true", "Bearer caller-alpha")]
    assert loader.object_info_cache_path(base_url).is_file()
    assert loader.object_info_cache_path(loader._resolve_host_key("cloud", None, None)).is_file()


def test_local_catalog_request_keeps_plain_object_info_url(
    cloud_catalog_server, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, requests = cloud_catalog_server
    monkeypatch.setenv("COMFY_CACHE_DIR", str(tmp_path / "cache"))

    def resolve_target(**_kwargs: object) -> Target:
        return Target(kind="local", base_url=f"http://127.0.0.1:{server.server_port}")

    monkeypatch.setattr("comfy_cli.target.resolve_target", resolve_target)

    loader.resilient_load_object_info(mode="local")

    assert requests == [("/object_info", None)]
