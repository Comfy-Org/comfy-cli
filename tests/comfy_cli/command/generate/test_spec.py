"""Tests for the openapi registry — verify the curated image allowlist resolves
against the vendored spec and classifies each endpoint correctly."""

import os
import re
from unittest import mock

import pytest
import yaml

from comfy_cli.command.generate import spec

# A minimal JSON spec body — the shape api.comfy.org/openapi actually serves
# (JSON, not YAML). JSON is a subset of YAML 1.2 so it loads via _YamlLoader.
_VALID_JSON_SPEC = (
    '{"openapi":"3.1.0","servers":[{"url":"https://api.comfy.org"}],'
    '"paths":{"/proxy/openai/images/generations":{"post":{"summary":"Create image",'
    '"requestBody":{"content":{"application/json":{"schema":{"type":"object",'
    '"properties":{"prompt":{"type":"string"}}}}}},'
    '"responses":{"200":{"content":{"application/json":{"schema":{"type":"object"}}}}}}}}}'
)


def test_validate_spec_text_accepts_json_and_rejects_bad_bodies():
    parsed = spec.validate_spec_text(_VALID_JSON_SPEC)
    assert isinstance(parsed["paths"], dict)
    for bad in ("not: [valid: yaml", '{"openapi":"3.1.0"}', "null", "[]"):
        try:
            spec.validate_spec_text(bad)
        except spec.SpecError:
            pass
        else:
            raise AssertionError(f"expected SpecError for {bad!r}")


def test_cached_json_spec_round_trips(monkeypatch, tmp_path):
    """(d) a cached JSON body round-trips through load_raw_spec() and
    get_endpoint() resolves an endpoint from it."""
    cache = tmp_path / "openapi-cache.yml"
    cache.write_text(_VALID_JSON_SPEC, encoding="utf-8")
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    spec.load_raw_spec.cache_clear()
    spec._registry.cache_clear()
    try:
        assert spec.active_spec_path() == cache
        raw = spec.load_raw_spec()
        assert isinstance(raw["paths"], dict)
        ep = spec.get_endpoint("openai/images/generations")
        assert ep.path == "/proxy/openai/images/generations"
        assert ep.method == "post"
    finally:
        # Don't leak the temp spec into other tests via the module-level caches.
        spec.load_raw_spec.cache_clear()
        spec._registry.cache_clear()


def test_registry_loads_and_has_entries():
    eps = spec.list_endpoints()
    assert len(eps) > 20, "expected the v1 allowlist to resolve >20 endpoints"


def test_registry_skips_an_endpoint_whose_schema_cannot_be_resolved(monkeypatch):
    bad_id = "bad/endpoint"
    good_id = "good/endpoint"
    raw = {
        "paths": {
            f"/proxy/{bad_id}": {
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {"bad": True}}}},
                    "responses": {},
                }
            },
            f"/proxy/{good_id}": {
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {},
                }
            },
        }
    }
    real_resolve = spec._resolve

    def resolve(raw_spec, schema, *args, **kwargs):
        if schema.get("bad"):
            raise spec.SpecError("schema resolution exceeded its safe traversal limit")
        return real_resolve(raw_spec, schema, *args, **kwargs)

    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(bad_id, "test", None), (good_id, "test", None)])
    monkeypatch.setattr(spec, "_resolve", resolve)
    spec._registry.cache_clear()
    try:
        assert list(spec._registry()) == [good_id]
    finally:
        spec._registry.cache_clear()


def test_registry_resolves_a_referenced_request_body(monkeypatch):
    endpoint_id = "referenced/endpoint"
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                "put": {"requestBody": {"$ref": "#/components/requestBodies/Generate"}, "responses": {}}
            }
        },
        "components": {
            "requestBodies": {
                "Generate": {
                    "content": {
                        "application/json": {
                            "schema": {"type": "object", "properties": {"model": {"enum": ["example-v1"]}}}
                        }
                    }
                }
            }
        },
    }
    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None)])
    spec._registry.cache_clear()
    try:
        endpoint = spec._registry()[endpoint_id]
        assert endpoint.method == "put"
        assert spec._extract_enum(endpoint.request_schema["properties"]["model"]) == ["example-v1"]
    finally:
        spec._registry.cache_clear()


@pytest.mark.parametrize(
    "path_item",
    ["invalid", {"parameters": []}, {"post": "invalid"}, {"post": {"requestBody": "invalid"}}],
)
def test_registry_skips_malformed_path_and_operation_shapes(monkeypatch, path_item):
    endpoint_id = "bad/endpoint"
    monkeypatch.setattr(spec, "load_raw_spec", lambda: {"paths": {f"/proxy/{endpoint_id}": path_item}})
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None)])
    spec._registry.cache_clear()
    try:
        assert spec._registry() == {}
    finally:
        spec._registry.cache_clear()


@pytest.mark.parametrize(
    "response",
    [
        "invalid",
        {"content": "invalid"},
        {"content": {"application/json": "invalid"}},
        {"content": {"application/json": {"schema": "invalid"}}},
        {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Missing"}}}},
    ],
)
def test_registry_keeps_endpoint_when_only_response_schema_is_malformed(monkeypatch, response):
    endpoint_id = "usable/endpoint"
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {"200": response},
                }
            }
        }
    }
    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None)])
    spec._registry.cache_clear()
    try:
        assert list(spec._registry()) == [endpoint_id]
        assert spec._registry()[endpoint_id].response_schema == {}
    finally:
        spec._registry.cache_clear()


def test_registry_ignores_non_mapping_response_properties_for_polling(monkeypatch):
    endpoint_id = "usable/endpoint"
    schema = {"type": "object", "properties": None}
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {"200": {"content": {"application/json": {"schema": schema}}}},
                }
            }
        }
    }
    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None)])
    spec._registry.cache_clear()
    try:
        endpoint = spec._registry()[endpoint_id]
        assert endpoint.response_schema == schema
        assert endpoint.polling is None
    finally:
        spec._registry.cache_clear()


def test_registry_computes_one_resolution_budget_per_spec(monkeypatch):
    endpoint_ids = ["one/endpoint", "two/endpoint"]
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {"200": {"content": {"application/json": {"schema": {"type": "object"}}}}},
                }
            }
            for endpoint_id in endpoint_ids
        }
    }
    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None) for endpoint_id in endpoint_ids])
    spec._registry.cache_clear()
    try:
        with mock.patch.object(spec, "_schema_resolution_budget", wraps=spec._schema_resolution_budget) as budget:
            assert list(spec._registry()) == endpoint_ids
        assert budget.call_count == 1
    finally:
        spec._registry.cache_clear()


def test_registry_gives_each_endpoint_a_fresh_decrementing_resolution_budget(monkeypatch):
    endpoint_ids = ["one/endpoint", "two/endpoint"]
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {},
                }
            }
            for endpoint_id in endpoint_ids
        }
    }
    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None) for endpoint_id in endpoint_ids])
    budgets: list[list[int]] = []
    real_resolve = spec._resolve

    def resolve(*args, **kwargs):
        budgets.append(kwargs["budget"])
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(spec, "_resolve", resolve)
    spec._registry.cache_clear()
    try:
        assert list(spec._registry()) == endpoint_ids
        assert len(budgets) == len(endpoint_ids)
        assert budgets[0] is not budgets[1]
    finally:
        spec._registry.cache_clear()


def test_registry_bounds_aggregate_failed_resolution_work(monkeypatch):
    endpoint_ids = [f"partner/{index}" for index in range(10)]
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                "post": {"requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}}}
            }
            for endpoint_id in endpoint_ids
        }
    }
    calls = 0

    def exhaust(*args, **kwargs):
        nonlocal calls
        calls += 1
        kwargs["budget"][0] = 0
        raise spec.SpecError("pathological schema")

    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None) for endpoint_id in endpoint_ids])
    monkeypatch.setattr(spec, "_schema_resolution_budget", lambda _raw: 10)
    monkeypatch.setattr(spec, "_resolve", exhaust)
    spec._registry.cache_clear()
    try:
        assert spec._registry() == {}
        assert calls == 4
    finally:
        spec._registry.cache_clear()


def test_registry_ignores_non_string_path_item_method_keys(monkeypatch):
    endpoint_id = "one/endpoint"
    raw = {
        "paths": {
            f"/proxy/{endpoint_id}": {
                200: {"unexpected": True},
                "post": {"requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}}},
            }
        }
    }
    monkeypatch.setattr(spec, "load_raw_spec", lambda: raw)
    monkeypatch.setattr(spec, "_ENDPOINT_ALLOWLIST", [(endpoint_id, "test", None)])
    spec._registry.cache_clear()
    try:
        assert list(spec._registry()) == [endpoint_id]
    finally:
        spec._registry.cache_clear()


def test_schema_object_check_memoizes_shared_acyclic_dag():
    leaf: dict = {"type": "object"}
    root = leaf
    for _ in range(20):
        root = {"allOf": [root, root]}

    with mock.patch.object(spec, "_schema_may_be_object", wraps=spec._schema_may_be_object) as check:
        assert spec._schema_may_be_object(root) is True

    # One completed result per unique schema plus cheap memo hits for the
    # duplicated edges. Without a completed-result memo this DAG takes 2**20
    # recursive calls despite having only 21 distinct schema objects.
    assert check.call_count <= 42


def test_get_endpoint_round_trip():
    ep = spec.get_endpoint("bfl/flux-pro-1.1/generate")
    assert ep.partner == "bfl"
    assert ep.path == "/proxy/bfl/flux-pro-1.1/generate"
    assert ep.method == "post"
    assert ep.polling == "bfl"
    assert ep.category == "text-to-image"


def test_unknown_endpoint_suggests_close_match():
    try:
        spec.get_endpoint("bfl/flux-pro-1.1/genrate")  # typo
    except spec.SpecError as e:
        assert "Did you mean" in str(e)
        assert "bfl/flux-pro-1.1/generate" in str(e)
    else:
        raise AssertionError("expected SpecError")


def test_request_schema_resolved_no_refs():
    ep = spec.get_endpoint("ideogram/ideogram-v3/generate")
    props = ep.request_schema["properties"]
    # `rendering_speed` was a $ref in source; should now be inlined.
    assert isinstance(props["rendering_speed"], dict)
    assert "$ref" not in props["rendering_speed"]


def test_multipart_endpoints_detected():
    ep = spec.get_endpoint("ideogram/ideogram-v3/edit")
    assert ep.request_content_type == "multipart/form-data"


def test_json_endpoints_detected():
    ep = spec.get_endpoint("bfl/flux-pro-1.1/generate")
    assert ep.request_content_type == "application/json"


def test_sync_endpoints_have_no_polling():
    ep = spec.get_endpoint("openai/images/generations")
    assert ep.polling is None


def test_filter_by_partner_and_category():
    bfl = spec.list_endpoints(partner="bfl")
    assert bfl and all(e.partner == "bfl" for e in bfl)
    t2i = spec.list_endpoints(category="text-to-image")
    assert all(e.category == "text-to-image" for e in t2i)


def test_proxy_prefix_accepted():
    ep = spec.get_endpoint("/proxy/bfl/flux-pro-1.1/generate")
    assert ep.id == "bfl/flux-pro-1.1/generate"


def test_unknown_model_suggests_leading_token_family(monkeypatch):
    """Test that unknown-model errors suggest family members keyed on leading token.

    Regression test for difflib alone ranking cross-partner shape-alikes over
    the caller's intended family. Monkeypatches both _registry and _ALIASES to
    fully isolate the candidate pool — difflib returns no close matches, so only
    the family-finding code contributes suggestions.
    """
    # Mock registry with kling-extend, kling-lipsync (kling family), plus runway
    mock_registry = {
        "kling/v1/videos/video-extend": spec.Endpoint(
            id="kling/v1/videos/video-extend",
            path="/proxy/kling/v1/videos/video-extend",
            method="post",
            partner="kling",
            summary="Extend video",
            category="video-extend",
            request_schema={},
            request_content_type="application/json",
            response_schema={},
            polling="kling",
        ),
        "kling/v1/videos/lip-sync": spec.Endpoint(
            id="kling/v1/videos/lip-sync",
            path="/proxy/kling/v1/videos/lip-sync",
            method="post",
            partner="kling",
            summary="Lip sync",
            category="lipsync",
            request_schema={},
            request_content_type="application/json",
            response_schema={},
            polling="kling",
        ),
        "runway/image_to_video": spec.Endpoint(
            id="runway/image_to_video",
            path="/proxy/runway/image_to_video",
            method="post",
            partner="runway",
            summary="Image to video",
            category="image-to-video",
            request_schema={},
            request_content_type="application/json",
            response_schema={},
            polling=None,
        ),
    }
    # Fully isolate candidates: mock both _registry and _ALIASES so the test
    # is not driven by real-world aliases that happen to match the input.
    mock_aliases = {}  # Empty: no alias coincidences to mask the family logic
    spec._registry.cache_clear()
    monkeypatch.setattr(spec, "_registry", lambda: mock_registry)
    monkeypatch.setattr(spec, "_ALIASES", mock_aliases)

    msg = spec._unknown_endpoint_message("kling-image-to-video")

    # difflib finds no close matches (cutoff=0.5, minimal overlap).
    # Only the family-finding code (leading token="kling") contributes suggestions.
    # Exactly two kling family members should appear, sorted, in the message.
    assert msg.startswith("Unknown model: 'kling-image-to-video'")
    assert "Did you mean:" in msg
    assert "kling/v1/videos/lip-sync" in msg
    assert "kling/v1/videos/video-extend" in msg
    assert "comfy generate list" in msg


def test_unknown_model_no_family_still_helpful(monkeypatch):
    """Test that errors are helpful even when there's no family match."""
    # Isolate to ensure _ALIASES is controlled
    mock_aliases = {"some-unrelated": "foo/bar/baz"}
    spec._registry.cache_clear()
    monkeypatch.setattr(spec, "_ALIASES", mock_aliases)

    msg = spec._unknown_endpoint_message("krea-2")
    assert msg.startswith("Unknown model: 'krea-2'")
    assert "comfy generate list" in msg


@pytest.mark.parametrize("text", ["1e+16", "1e-07", "-2e+5"])
def test_pointless_exponent_parses_as_float(text):
    """Regression: the spec is now fetched as JSON, and `json.dumps`
    emits exponents without a decimal point for very large/small floats. PyYAML's
    YAML 1.1 resolver leaves those as strings, which would leak into flag schemas.
    """
    assert isinstance(yaml.load(text, Loader=spec._YamlLoader), float)


@pytest.mark.parametrize("text", ["3.0.2", "on", "off", "v1e5"])
def test_float_resolver_does_not_over_match(text):
    """The added exponent resolver must not swallow version strings or the
    string enums the spec relies on."""
    assert isinstance(yaml.load(text, Loader=spec._YamlLoader), str)


def test_validate_spec_text_accepts_openapi_mapping():
    parsed = spec.validate_spec_text('{"openapi": "3.0.2", "paths": {}}')
    assert parsed["openapi"] == "3.0.2"


@pytest.mark.parametrize(
    "text",
    [
        "<html><body>Just a moment...</body></html>",  # interstitial → str
        "[1, 2, 3]",  # JSON array
        "42",  # JSON scalar
        '{"foo": 1}',  # mapping, but not an OpenAPI doc
    ],
)
def test_validate_spec_text_rejects_non_spec_bodies(text):
    """A non-spec 200 must be refused, not cached for the 7-day TTL."""
    with pytest.raises(spec.SpecError):
        spec.validate_spec_text(text)


# ── model_enum — spec-derived partner model lists ─────────────────────────


def test_model_enum_from_vendored_spec():
    models = spec.model_enum("byteplus/api/v3/contents/generations/tasks")
    assert models, "expected the byteplus tasks request schema to carry a model enum"
    # The endpoint serves the Seedance family under two upstream naming schemes
    # (`seedance-*` and the newer `dreamina-seedance-*`); assert the family
    # rather than one prefix, so a partner adding a variant doesn't red the
    # build for a spec refresh that is working as intended.
    assert all("seedance" in m for m in models)
    assert any(m.startswith("seedance-") for m in models)


def test_model_enum_returns_none_without_enum():
    # Gemini's model variant is a path param, not a request-body property.
    assert spec.model_enum("vertexai/gemini/{model}") is None
    # Property exists but carries no enum.
    assert spec.model_enum("openai/images/generations", field="prompt") is None
    # Unknown endpoint / unknown field — no exception, just None.
    assert spec.model_enum("nope/nope") is None
    assert spec.model_enum("openai/images/generations", field="nope") is None


def test_extract_enum_walks_items_and_variants():
    assert spec._extract_enum({"enum": ["a", "b"]}) == ["a", "b"]
    assert spec._extract_enum({"type": "array", "items": {"enum": ["x"]}}) == ["x"]
    assert spec._extract_enum({"anyOf": [{"type": "integer"}, {"enum": ["y"]}]}) == ["y"]
    assert spec._extract_enum({"anyOf": [{"type": "null"}, {"enum": ["optional"]}]}) == ["optional"]
    assert spec._extract_enum({"oneOf": [{"items": {"enum": ["z"]}}]}) == ["z"]
    # Numeric members coerce to their string form (unquoted YAML values);
    # bools and enum-less schemas don't count.
    assert spec._extract_enum({"enum": [1, 2.5]}) == ["1", "2.5"]
    assert spec._extract_enum({"enum": [True, False]}) is None
    assert spec._extract_enum({"type": "string"}) is None
    assert spec._extract_enum({"anyOf": [{"enum": ["v1"]}, False]}) == ["v1"]
    assert spec._extract_enum({"enum": ["a", "b"], "items": {"enum": ["a"]}}) == ["a", "b"]
    assert spec._extract_enum({"enum": ["a"], "items": {"enum": ["z"]}}) == ["a"]


def test_preferred_media_type_normalizes_parameters_and_structured_json():
    assert spec._preferred_media_type({"application/problem+json; charset=utf-8": {}}) == "application/problem+json"
    assert (
        spec._preferred_media_type({"text/plain": {}, "application/x-www-form-urlencoded; charset=utf-8": {}})
        == "application/x-www-form-urlencoded"
    )


def test_oneof_acceptance_preserves_numeric_and_array_item_enums():
    assert spec._extract_enum({"oneOf": [{"type": "integer", "enum": [1]}, {"const": "two"}]}) == ["1", "two"]
    assert spec._extract_enum({"oneOf": [{"type": "array", "items": {"enum": ["image"]}}, {"const": "video"}]}) == [
        "image",
        "video",
    ]


def test_extract_enum_unions_anyof_and_intersects_allof():
    # A spec that splits the model set across anyOf/oneOf branches surfaces
    # every branch, deduped, not just the first.
    assert spec._extract_enum({"anyOf": [{"enum": ["a", "b"]}, {"enum": ["b", "c"]}]}) == ["a", "b", "c"]
    assert spec._extract_enum({"oneOf": [{"enum": ["x"]}, {"enum": ["y"]}]}) == ["x", "y"]
    assert spec._extract_enum({"oneOf": [{"enum": ["x", "shared"]}, {"enum": ["y", "shared"]}]}) == [
        "x",
        "y",
    ]
    assert spec._extract_enum({"enum": ["a", "b"], "oneOf": [{"type": "string"}, {"const": "a"}]}) == ["b"]
    # allOf branches are constraints: only values valid in every branch count.
    assert spec._extract_enum({"allOf": [{"enum": ["a", "b", "c"]}, {"enum": ["b", "c", "d"]}]}) == ["b", "c"]
    # An empty allOf intersection means no usable enum.
    assert spec._extract_enum({"allOf": [{"enum": ["a"]}, {"enum": ["b"]}]}) is None
    # An enum-less allOf branch constrains nothing.
    assert spec._extract_enum({"allOf": [{"type": "string"}, {"enum": ["k"]}]}) == ["k"]
    assert spec._extract_enum({"enum": ["a", "b"], "allOf": [{"enum": ["a"]}]}) == ["a"]
    assert spec._extract_enum(
        {"anyOf": [{"type": "string"}, {"enum": ["ignored"]}], "allOf": [{"enum": ["kept"]}]}
    ) == ["kept"]
    assert spec._extract_enum({"oneOf": [{"type": "string"}, {"const": "a"}], "allOf": [{"enum": ["a", "b"]}]}) == ["b"]
    assert spec._schema_admits_unconstrained_string({"type": "string", "allOf": [{"enum": ["v2"]}]}) is False
    assert (
        spec._schema_admits_unconstrained_string({"anyOf": [{"type": "string"}], "allOf": [{"const": "v2"}]}) is False
    )


def test_string_acceptance_memoizes_shared_diamonds():
    leaf = {"type": "string"}
    schema = leaf
    for _ in range(30):
        schema = {"allOf": [schema, schema]}
    memo = {}

    assert spec._schema_accepts_string_value(schema, "value", memo=memo)
    assert len(memo) == 31

    rejecting_leaf = {"enum": ["other"]}
    rejecting_schema = rejecting_leaf
    for _ in range(30):
        rejecting_schema = {"allOf": [rejecting_schema, rejecting_schema]}
    rejecting_memo = {}
    assert not spec._schema_accepts_string_value(rejecting_schema, "value", memo=rejecting_memo)
    assert len(rejecting_memo) == 31


def test_resolution_memo_keeps_identity_keys_alive():
    node = {"type": "string"}
    memo = {}

    assert spec._resolve({}, node, memo=memo) == node
    assert memo[("identity-keepalive",)][0][0] is node


def test_find_property_descends_top_level_composition():
    # A request body composed via top-level allOf/anyOf/oneOf still surfaces
    # its model property instead of silently falling back to hardcoded lists.
    composed = {"allOf": [{"type": "object"}, {"properties": {"model": {"enum": ["m1"]}}}]}
    assert spec._find_property(composed, "model") == {"enum": ["m1"]}
    nested = {"anyOf": [{"oneOf": [{"properties": {"model": {"enum": ["m2"]}}}]}]}
    assert spec._find_property(nested, "model") == {"enum": ["m2"]}
    assert spec._find_property({"allOf": [{"type": "object"}]}, "model") is None


# ── dead aliases — retired on /proxy, removed from the alias table ──


@pytest.mark.parametrize("dead", ["kling-extend", "luma", "luma-i2v", "reve", "reve-edit"])
def test_retired_aliases_removed(dead):
    """Aliases dead on /proxy are gone from both tables, and typing
    one yields the normal unknown-model error — not a silent skip."""
    assert dead not in spec._ALIASES
    endpoint_ids = {eid for eid, _cat, _poll in spec._ENDPOINT_ALLOWLIST}
    assert spec.resolve_alias(dead) not in endpoint_ids
    with pytest.raises(spec.SpecError) as excinfo:
        spec.get_endpoint(dead)
    assert "Unknown model" in str(excinfo.value)


@pytest.mark.parametrize("endpoint_id", ["reve/v1/image/create", "reve/v1/image/edit"])
def test_retired_reve_endpoints_are_not_offered_or_resolved(endpoint_id):
    assert spec.list_endpoints(partner="reve") == []
    with pytest.raises(spec.SpecError, match="Unknown model"):
        spec.get_endpoint(endpoint_id)


@pytest.mark.parametrize(("dead", "polling"), [("kling-extend", "kling"), ("luma", "luma"), ("luma-i2v", "luma")])
def test_retired_aliases_stay_resumable(dead, polling):
    """Retiring submit does not retire retrieval: /proxy still serves the GET a
    job is fetched by, so `resume` resolves the retired alias (and its endpoint
    id) while `get_endpoint`, which every submit goes through, refuses it."""
    endpoint = spec.get_resume_endpoint(dead)
    assert endpoint.polling == polling
    assert endpoint.path == spec.PROXY_PREFIX + spec._RESUME_ONLY_ALIASES[dead]
    assert spec.get_resume_endpoint(endpoint.id) == endpoint
    assert endpoint.id not in {e.id for e in spec.list_endpoints()}


def test_resume_endpoint_still_rejects_unknown_models():
    with pytest.raises(spec.SpecError) as excinfo:
        spec.get_resume_endpoint("nope-model")
    assert "Unknown model" in str(excinfo.value)


def test_resume_only_tables_agree_and_exist_in_vendored_spec(monkeypatch, tmp_path):
    resume_only = {endpoint_id for endpoint_id, _, _ in spec._RESUME_ONLY_ALLOWLIST}
    assert set(spec._RESUME_ONLY_ALIASES.values()) == resume_only
    assert not resume_only & {endpoint_id for endpoint_id, _, _ in spec._ENDPOINT_ALLOWLIST}
    assert not set(spec._RESUME_ONLY_ALIASES) & set(spec._ALIASES)
    assert resume_only <= _bundled_proxy_ids(monkeypatch, tmp_path)


# ── _ROUTER_IDS — the alias → Router v2 id table ──


def test_router_ids_exhaustive_over_aliases():
    """Every alias has a Router-id row and vice versa (40 rows after the
    dead-alias removal)."""
    assert set(spec._ROUTER_IDS) == set(spec._ALIASES)
    assert len(spec._ROUTER_IDS) == 40


def test_router_ids_match_router_segment_pattern():
    """Every non-None id matches Router's segment pattern, with `{model}`
    allowed in the model segment of a family id."""
    pattern = re.compile(r"^[a-z0-9]+([._-][a-z0-9]+)*/[a-z0-9{}]+([._-][a-z0-9{}]+)*$")
    for alias, entry in spec._ROUTER_IDS.items():
        if entry is None:
            continue
        template, _default = entry
        assert pattern.match(template), f"{alias}: {template!r} fails the Router segment pattern"


def test_router_id_resolves_families_and_proxy_only():
    assert spec.router_id("recraft") == "recraft/recraftv3"
    assert spec.router_id("recraft", "recraftv4_pro") == "recraft/recraftv4_pro"
    assert spec.router_id("vidu") is None
    # Moonvalley left the Router catalog but its routes stay on /proxy.
    assert spec.router_id("moonvalley-t2v") is None
    assert spec.get_endpoint("moonvalley-t2v").polling == "moonvalley"
    # i2v shares the base alias's id — Router selects image2video from the payload.
    assert spec.router_id("kling-i2v") == spec.router_id("kling")
    # A plain (non-family) id pins one model: naming that model resolves to it,
    # any other model has no Router id rather than being swapped for the pinned one.
    assert spec.router_id("runway-i2v") == "runway/gen4_turbo"
    assert spec.router_id("runway-i2v", "gen4_turbo") == "runway/gen4_turbo"
    assert spec.router_id("runway-i2v", "gen3a_turbo") is None
    assert spec.router_id("grok", "grok-imagine-image-pro") is None
    assert spec.router_id("flux-pro", "anything") is None
    # An alias not in the table is treated as proxy-only.
    assert spec.router_id("not-an-alias") is None


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "x?y", "x#y", "has space", "Upper", "trailing-", "recraftv3\n"])
def test_router_id_rejects_malformed_family_model(bad):
    """A model choice that is not a valid Router segment never yields an id."""
    assert spec.router_id("recraft", bad) is None


def test_router_id_defaults_resolve_to_valid_ids():
    """Every row resolves, with no model given, to an id matching the Router
    segment pattern — the template test alone cannot catch a bad default."""
    pattern = re.compile(r"^[a-z0-9]+([._-][a-z0-9]+)*/[a-z0-9]+([._-][a-z0-9]+)*$")
    for alias, entry in spec._ROUTER_IDS.items():
        if entry is None:
            continue
        resolved = spec.router_id(alias)
        assert resolved is not None, f"{alias}: family row has no default"
        assert pattern.match(resolved), f"{alias}: {resolved!r} fails the Router segment pattern"


# ── allowlist / alias drift against the bundled spec ──────────────────────


def _bundled_proxy_ids(monkeypatch, tmp_path) -> set[str]:
    """Endpoint ids the BUNDLED spec declares under ``/proxy/``.

    Points ``_USER_CACHE`` at a path that does not exist so ``_select_spec_path``
    falls through to the vendored copy — otherwise a developer's own
    ``~/.comfy/openapi-cache.yml`` would decide whether these tests pass.
    """
    monkeypatch.setattr(spec, "_USER_CACHE", tmp_path / "does-not-exist.yml")
    spec.load_raw_spec.cache_clear()
    spec._registry.cache_clear()
    try:
        assert spec.active_spec_path() == spec._BUNDLED_SPEC
        paths = spec.load_raw_spec()["paths"]
        return {p[len(spec.PROXY_PREFIX) :] for p in paths if p.startswith(spec.PROXY_PREFIX)}
    finally:
        # Don't leak the bundled-only load into tests that install their own cache.
        spec.load_raw_spec.cache_clear()
        spec._registry.cache_clear()


def test_every_allowlisted_endpoint_exists_in_vendored_spec(monkeypatch, tmp_path):
    """Every curated tuple must resolve against the spec we ship.

    ``_registry()`` skips a missing node at runtime so a stale user cache can't
    crash ``generate``; that ``continue`` also hid allowlist drift in both
    directions — a retired proxy route stayed advertised by ``generate list``
    until someone noticed by hand. Assert it here instead, where the failure is
    loud and names the offending ids.
    """
    allowlisted = {endpoint_id for endpoint_id, _, _ in spec._ENDPOINT_ALLOWLIST}
    declared = _bundled_proxy_ids(monkeypatch, tmp_path)
    assert allowlisted <= declared, "allowlisted endpoints missing from the vendored spec: " + ", ".join(
        sorted(allowlisted - declared)
    )


def test_every_alias_targets_an_allowlisted_endpoint(monkeypatch, tmp_path):
    """An alias pointing at an id no tuple carries resolves to nothing —
    ``get_endpoint`` raises `Unknown model` for a name ``generate list`` still
    prints. Catch the dangling alias here."""
    allowlisted = {endpoint_id for endpoint_id, _, _ in spec._ENDPOINT_ALLOWLIST}
    dangling = {alias: target for alias, target in spec._ALIASES.items() if target not in allowlisted}
    assert not dangling, f"aliases targeting a non-allowlisted endpoint: {dangling}"
    # And the allowlist itself only names endpoints the bundled spec declares,
    # so every alias is reachable end-to-end.
    assert allowlisted <= _bundled_proxy_ids(monkeypatch, tmp_path)


def test_find_property_preserves_combinator_enum_semantics():
    all_of = {
        "allOf": [
            {"properties": {"model": {"enum": ["allowed", "forbidden"]}}},
            {"properties": {"model": {"enum": ["allowed"]}}},
        ]
    }
    any_of = {
        "anyOf": [
            {"properties": {"model": {"enum": ["v1"]}}},
            {"properties": {"model": {"enum": ["v2"]}}},
        ]
    }

    assert spec._extract_enum(spec._find_property(all_of, "model")) == ["allowed"]
    assert spec._extract_enum(spec._find_property(any_of, "model")) == ["v1", "v2"]


def test_find_property_keeps_values_shared_by_distinct_object_oneof_variants():
    schema = {
        "oneOf": [
            {"properties": {"mode": {"const": "a"}, "model": {"enum": ["m1", "shared"]}}},
            {"properties": {"mode": {"const": "b"}, "model": {"enum": ["m2", "shared"]}}},
        ]
    }

    assert spec._extract_enum(spec._find_property(schema, "model")) == ["m1", "shared", "m2"]


def test_find_property_treats_a_non_declaring_union_branch_as_unconstrained():
    schema = {
        "properties": {"model": {"enum": ["a", "b"]}},
        "anyOf": [
            {"properties": {"model": {"enum": ["a"]}}},
            {"properties": {"other": {"type": "string"}}},
        ],
    }

    assert spec._extract_enum(spec._find_property(schema, "model")) == ["a", "b"]


def test_find_property_treats_an_enumless_declared_union_branch_as_unconstrained():
    schema = {
        "anyOf": [
            {"properties": {"model": {"enum": ["v1"]}}},
            {"properties": {"model": {"type": "string"}}},
        ]
    }

    assert spec._extract_enum(spec._find_property(schema, "model")) is None


@pytest.mark.parametrize("non_object", [{"type": "null"}, {"type": "array", "items": {"type": "object"}}, False])
def test_find_property_skips_union_branches_that_cannot_be_request_objects(non_object):
    schema = {
        "anyOf": [
            {"type": "object", "properties": {"model": {"enum": ["v1"]}}},
            non_object,
        ]
    }

    assert spec._extract_enum(spec._find_property(schema, "model")) == ["v1"]


def test_find_property_skips_closed_object_branches_that_cannot_hold_the_field():
    schema = {
        "oneOf": [
            {
                "type": "object",
                "properties": {"model": {"enum": ["v1"]}},
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"other": {"type": "string"}},
                "additionalProperties": False,
            },
        ]
    }

    assert spec._extract_enum(spec._find_property(schema, "model")) == ["v1"]


def test_schema_object_check_combines_union_and_allof_siblings():
    schema = {
        "anyOf": [{"type": "object"}, {"type": "string"}],
        "allOf": [{"type": "string"}],
    }

    assert spec._schema_may_be_object(schema) is False


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "allOf": [{"type": "string"}]},
        {"const": {}, "oneOf": [{"type": "array"}]},
    ],
)
def test_schema_object_check_applies_composition_to_explicit_base_constraints(schema):
    assert spec._schema_may_be_object(schema) is False


@pytest.mark.parametrize(
    "schema",
    [
        {"enum": []},
        {"type": "object", "enum": ["scalar-only"]},
        {"const": {}, "enum": ["scalar-only"]},
    ],
)
def test_schema_object_check_rejects_unsatisfiable_object_enums(schema):
    assert spec._schema_may_be_object(schema) is False


def test_unsatisfiable_union_branch_does_not_hide_a_real_property():
    schema = {
        "anyOf": [
            {"enum": []},
            {"type": "object", "properties": {"model": {"enum": ["m1"]}}},
        ]
    }

    assert spec._extract_enum(spec._find_property(schema, "model")) == ["m1"]


def test_find_property_shares_the_object_memo_across_union_branches(monkeypatch):
    leaf: dict = {"type": "object"}
    shared = leaf
    for _ in range(20):
        shared = {"allOf": [shared, shared]}
    schema = {"anyOf": [{"properties": {"model": {"enum": ["v1"]}}}, *([shared] * 20)]}
    calls = 0
    original = spec._schema_may_be_object

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(spec, "_schema_may_be_object", counted)
    assert spec._find_property(schema, "model") is None
    assert calls < 100


def test_load_raw_spec_recovers_from_a_corrupt_cache(tmp_path, monkeypatch):
    """A truncated cache (killed refresh) used to poison every generate
    command until the 7-day TTL expired. The load now quarantines it and
    falls back to the vendored spec."""
    cache = tmp_path / "openapi-cache.yml"
    cache.write_text("not: [valid: yaml", encoding="utf-8")
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    spec.load_raw_spec.cache_clear()
    try:
        parsed = spec.load_raw_spec()
        assert isinstance(parsed.get("paths"), dict), "vendored spec won"
        assert cache.with_suffix(cache.suffix + ".corrupt").exists(), "cache quarantined"
    finally:
        spec.load_raw_spec.cache_clear()


def test_write_cache_is_atomic_and_loadable(tmp_path, monkeypatch):
    cache = tmp_path / "nested" / "openapi-cache.yml"
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    spec.load_raw_spec.cache_clear()
    try:
        spec.write_cache(_VALID_JSON_SPEC)
        assert "openapi" in cache.read_text(encoding="utf-8")
        assert spec.load_raw_spec()["openapi"] == "3.1.0"
    finally:
        spec.load_raw_spec.cache_clear()


def test_load_raw_spec_recovers_from_an_empty_cache(tmp_path, monkeypatch):
    """An interrupted write can leave a zero-byte cache: yaml.load returns
    None without raising, so the None/shape guard must quarantine it too."""
    cache = tmp_path / "openapi-cache.yml"
    cache.write_text("", encoding="utf-8")
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    spec.load_raw_spec.cache_clear()
    try:
        parsed = spec.load_raw_spec()
        assert isinstance(parsed.get("paths"), dict), "vendored spec won"
        assert cache.with_suffix(cache.suffix + ".corrupt").exists()
    finally:
        spec.load_raw_spec.cache_clear()


def test_load_raw_spec_recovers_from_invalid_utf8(tmp_path, monkeypatch):
    cache = tmp_path / "openapi-cache.yml"
    cache.write_bytes(b"paths: \xff\xfe\x80 truncated")
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    spec.load_raw_spec.cache_clear()
    try:
        parsed = spec.load_raw_spec()
        assert isinstance(parsed.get("paths"), dict), "vendored spec won"
        assert cache.with_suffix(cache.suffix + ".corrupt").exists()
    finally:
        spec.load_raw_spec.cache_clear()


def test_a_second_corrupt_cache_is_quarantined_too(tmp_path, monkeypatch):
    """``Path.rename`` refuses when the quarantine target already exists, so
    the second corrupt cache used to stay in place - and stay selected by
    mtime for the rest of the TTL. ``os.replace`` makes the quarantine
    idempotent on both platforms."""
    cache = tmp_path / "openapi-cache.yml"
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    try:
        cache.write_text("not: [valid: yaml", encoding="utf-8")
        spec.load_raw_spec.cache_clear()
        spec.load_raw_spec()
        assert not cache.exists(), "the first corruption is quarantined"

        cache.write_text("still: [bad: yaml", encoding="utf-8")
        spec.load_raw_spec.cache_clear()
        parsed = spec.load_raw_spec()
        assert not cache.exists(), "the second corruption is quarantined too"
        assert isinstance(parsed.get("paths"), dict), "vendored spec won"
        assert cache.with_suffix(cache.suffix + ".corrupt").exists()
    finally:
        spec.load_raw_spec.cache_clear()


def test_a_recovered_process_takes_the_next_refresh(tmp_path, monkeypatch):
    """The recovered fallback is memoized for the life of the process
    (``lru_cache`` stores the return value, which is why no inner
    ``cache_clear`` is issued), and only a successful refresh re-selects the
    file - the path that matters for the next corruption."""
    cache = tmp_path / "openapi-cache.yml"
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    try:
        cache.write_text("not: [valid: yaml", encoding="utf-8")
        spec.load_raw_spec.cache_clear()
        spec.load_raw_spec()
        assert not cache.exists()

        spec.write_cache(_VALID_JSON_SPEC)
        assert spec.load_raw_spec()["openapi"] == "3.1.0", "the refresh's cache is selected again"

        # and the fresh cache is corrupted: the same recovery runs again
        cache.write_text("not: [valid: yaml", encoding="utf-8")
        spec.load_raw_spec.cache_clear()
        parsed = spec.load_raw_spec()
        assert not cache.exists()
        assert isinstance(parsed.get("paths"), dict)
    finally:
        spec.load_raw_spec.cache_clear()


def test_quarantine_leaves_a_republished_cache_alone(tmp_path):
    """A concurrent refresh can publish a VALID cache between this process's
    read and its quarantine; the rename moves the pathname, so without the
    identity check the newer valid cache would be moved aside and every later
    command would fall back to the vendored spec (review finding)."""
    cache = tmp_path / "openapi-cache.yml"
    cache.write_text("not: [valid: yaml", encoding="utf-8")
    observed = cache.stat()
    # the concurrent refresh: same pathname, new bytes and a new mtime
    cache.write_text("openapi: 3.1.0\npaths: {}\n", encoding="utf-8")
    os.utime(cache, (observed.st_mtime + 50, observed.st_mtime + 50))

    spec._quarantine(cache, observed)

    assert cache.exists(), "the republished cache is not ours to move"
    assert not cache.with_suffix(cache.suffix + ".corrupt").exists()
    assert cache.read_text(encoding="utf-8") == "openapi: 3.1.0\npaths: {}\n"


def test_quarantine_still_moves_an_unchanged_corrupt_cache(tmp_path):
    """The identity check must not disable the quarantine it guards: a cache
    whose bytes are still the ones we read is moved aside as before."""
    cache = tmp_path / "openapi-cache.yml"
    cache.write_text("not: [valid: yaml", encoding="utf-8")
    observed = cache.stat()

    spec._quarantine(cache, observed)

    assert not cache.exists()
    assert cache.with_suffix(cache.suffix + ".corrupt").exists()


def test_a_cache_that_disappears_before_the_open_is_a_miss(tmp_path, monkeypatch):
    """Two commands can select the same corrupt cache; if one quarantines it
    before the other opens it, that open raised FileNotFoundError - uncaught -
    instead of loading the vendored spec (review finding)."""
    from pathlib import Path

    cache = tmp_path / "openapi-cache.yml"
    cache.write_text("not: [valid: yaml", encoding="utf-8")
    monkeypatch.setattr(spec, "_USER_CACHE", cache)
    real_open = Path.open

    def fake_open(self, *args, **kwargs):
        if self == cache:
            raise FileNotFoundError(str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)
    spec.load_raw_spec.cache_clear()
    try:
        parsed = spec.load_raw_spec()
        assert isinstance(parsed.get("paths"), dict), "the vendored spec won"
    finally:
        spec.load_raw_spec.cache_clear()
