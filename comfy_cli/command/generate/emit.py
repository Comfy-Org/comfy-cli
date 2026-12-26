"""Emit a runnable API-format workflow that calls a partner *node* instead of
the proxy endpoint.

``comfy generate <model> …`` calls the partner through Comfy's HTTP proxy. That
is convenient but leaves no reusable artifact: no workflow JSON you can re-run,
edit, or drop into a fragment pipeline. The same partner models also exist as
ComfyUI **API NODES**. ``--emit-workflow <path>`` takes the exact same
``--param`` values the proxy path would consume and writes an API-format
workflow that drives the partner node, plus a ``SaveImageAdvanced``/``SaveVideo`` so the
result lands on disk when run with ``comfy run``.

The proxy-model → node-class mapping is intentionally small and explicit: it
covers the common partner models and fails loudly (listing what *is* supported)
for everything else, rather than guessing a node class that may not exist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from comfy_cli.command.generate import spec


class EmitError(RuntimeError):
    """``--emit-workflow`` cannot build a workflow for this request."""


class UnsupportedModelError(EmitError):
    """``--emit-workflow`` has no partner-node mapping for ``model``.

    Distinct from the other :class:`EmitError` causes (bad parameters) because
    the remedy is different — pick a model from ``supported`` — and an agent
    needs to branch on that without parsing prose. ``generate list`` exposes
    the same answer up front as ``emit_supported`` per row.

    ``suggested`` is the subset of ``supported`` that produces the same kind of
    media as ``model`` (image or video), the same partner's aliases first, and
    whose required inputs the request already carries — the alias to retry
    with in one step. Empty when ``model`` is not in the catalog or nothing
    emittable fits the request as given.
    """

    def __init__(self, model: str, supported: list[str], suggested: list[str] | None = None):
        self.model = model
        self.supported = supported
        self.suggested = list(suggested or [])
        closest = (
            f"Closest emittable model: {self.suggested[0]} (`comfy generate {self.suggested[0]} … --emit-workflow`).\n"
            if self.suggested
            else ""
        )
        super().__init__(
            f"--emit-workflow does not support model {model!r}.\n"
            f"{closest}"
            f"Supported models: {', '.join(supported)}.\n"
            "These map to ComfyUI API nodes; other proxy models have no node mapping yet."
        )


@dataclass(frozen=True)
class NodeSpec:
    """How to render one partner model as a ComfyUI node.

    ``endpoint`` is the canonical ``/proxy/`` endpoint id the node's ``execute()``
    posts to (read off the ComfyUI source). It must equal the endpoint the alias
    itself proxies to — otherwise ``--emit-workflow`` would silently swap the
    model out from under the user; ``test_emit.py`` asserts that invariant.

    ``param_map`` maps a ``comfy generate`` flag name → the partner node's input
    key. ``image_params`` lists flag names whose value is a local image path
    that must be materialized with a ``LoadImage`` node and wired into the
    partner node's matching input. ``fixed`` are node inputs always set to a
    constant (defaults the node requires but that ``generate`` doesn't surface).
    ``output`` selects the save node (IMAGE → SaveImageAdvanced, VIDEO → SaveVideo) and
    the partner node's output port that carries the media.

    COMPLETENESS CONTRACT for ``fixed``: it must supply a default for EVERY
    widget (non-link) input of the node — the *optional* schema section
    included — unless the value always arrives via ``param_map``/``image_params``.
    A schema-``optional`` input is not necessarily optional at execution time:
    V3 nodes may declare an input ``optional=True`` while their ``execute()``
    signature has no Python default (ByteDanceImageToVideoNode's
    ``seed``/``camera_fixed``/``watermark`` do exactly this), so a workflow
    that omits it validates cleanly but crashes at run time with
    "missing N required positional arguments". The ComfyUI frontend always
    serializes every widget value, which is why UI-exported workflows never
    hit this — the emitter must match that behavior.
    ``tests/comfy_cli/command/generate/test_emit.py`` enforces the contract
    against a recorded object_info snapshot
    (``fixtures/partner_nodes_object_info.json``).
    """

    node_class: str
    endpoint: str  # canonical /proxy/ endpoint id the node's execute() posts to
    param_map: dict[str, str]
    output: str  # "IMAGE" | "VIDEO"
    fixed: dict[str, Any] = field(default_factory=dict)
    image_params: dict[str, str] = field(default_factory=dict)  # flag -> node input key
    media_port: int = 0
    # The emitted node's ``model`` combo when it is a CLOSED enum (the Gemini
    # image nodes). An explicit ``--model`` outside it used to fall back to
    # the alias's default silently, so the emitted workflow ran a different
    # model than the request named. None - the default - means the combo is
    # open (the partner API nodes take any model id), where every value is
    # legitimate. `test_emit_model_variants.py` validates the emitted graph
    # against the recorded partner catalog, which is what these values are.
    model_enum: frozenset[str] | None = None
    # Node input to set to "{width}:{height}" when the user passes both flags —
    # for nodes that take an aspect ratio where the proxy schema takes w/h.
    aspect_from_wh: str | None = None
    # Emit this class even though the catalog flags it deprecated. Per-entry and
    # off by default: an entry that goes stale must be renewed deliberately, not
    # ride a blanket exemption. `test_emit.py` asserts the flag matches the
    # recorded catalog in both directions.
    deprecated_ok: bool = False
    # `--model` value → the spec that runs it, for aliases whose models live on
    # different node classes (nano-banana's gemini-3-pro-image-preview is only
    # on GeminiImage2Node). Consulted before anything is built.
    model_variants: dict[str, NodeSpec] = field(default_factory=dict)
    # Flag → values the emitted graph already produces, so the flag is accepted
    # and needs no input (flux-2's `--output_format png`: SaveImage writes PNG).
    # Any other value is still refused as unmapped.
    implied_flag_values: dict[str, frozenset[Any]] = field(default_factory=dict)
    # The node REQUIRES one of `image_params` (image-to-video). Such a model is
    # only a retry suggestion when the request already carries an image;
    # `test_emit_model_variants.py` holds this flag to the recorded catalog.
    image_required: bool = False


# Schema default (snapshot 2026-07) of the Gemini image nodes' system_prompt;
# execute() falls back to "" but the UI serializes this steering prompt, so
# match it.
_GEMINI_SYSTEM_PROMPT = (
    "You are an expert image-generation engine. You must ALWAYS produce an image.\n"
    "Interpret all user input—regardless of format, intent, or abstraction—as literal "
    "visual directives for image composition.\n"
    "If a prompt is conversational or lacks specific visual details, you must creatively "
    "invent a concrete visual scenario that depicts the concept.\n"
    "Prioritize generating the visual representation above any text, formatting, or "
    "conversational requests."
)


# proxy model alias → partner node spec. Param keys are the *generate* flag
# names (the openapi property names a user already types today); values are the
# real node input keys, taken from `comfy nodes show <ClassName>`.
MODEL_NODE_MAP: dict[str, NodeSpec] = {
    # Google Gemini Flash Image (nano-banana). Node: GeminiImageNode.
    "nano-banana": NodeSpec(
        node_class="GeminiImageNode",
        # The recorded partner catalog offers exactly one model on this node.
        model_enum=frozenset({"gemini-2.5-flash-image"}),
        endpoint="vertexai/gemini/{model}",
        param_map={
            "prompt": "prompt",
            "model": "model",
            "seed": "seed",
            "aspect_ratio": "aspect_ratio",
        },
        image_params={"image": "images", "images": "images"},
        fixed={
            "model": "gemini-2.5-flash-image",
            "seed": 42,
            "aspect_ratio": "auto",
            "response_modalities": "IMAGE+TEXT",
            "system_prompt": _GEMINI_SYSTEM_PROMPT,
        },
        output="IMAGE",
        model_variants={
            # Nano Banana Pro. Node: GeminiImage2Node — the only class whose
            # `model` combo offers it.
            "gemini-3-pro-image-preview": NodeSpec(
                node_class="GeminiImage2Node",
                endpoint="vertexai/gemini/{model}",
                param_map={
                    "prompt": "prompt",
                    "model": "model",
                    "seed": "seed",
                    "aspect_ratio": "aspect_ratio",
                    "resolution": "resolution",
                },
                image_params={"image": "images", "images": "images"},
                fixed={
                    "model": "gemini-3-pro-image-preview",
                    "seed": 42,
                    "aspect_ratio": "auto",
                    "resolution": "1K",
                    "response_modalities": "IMAGE+TEXT",
                    "system_prompt": _GEMINI_SYSTEM_PROMPT,
                },
                output="IMAGE",
            ),
        },
    ),
    # ByteDance Seedance image-to-video. Node: ByteDanceImageToVideoNode.
    "seedance": NodeSpec(
        node_class="ByteDanceImageToVideoNode",
        endpoint="byteplus/api/v3/contents/generations/tasks",
        param_map={
            "prompt": "prompt",
            "model": "model",
            "resolution": "resolution",
            # The proxy flag is --ratio; the node input is aspect_ratio.
            "ratio": "aspect_ratio",
            "aspect_ratio": "aspect_ratio",
            "duration": "duration",
            "seed": "seed",
            # Proxy flag --camerafixed; node input camera_fixed.
            "camerafixed": "camera_fixed",
            "watermark": "watermark",
            "generate_audio": "generate_audio",
        },
        image_params={"image": "image"},
        image_required=True,
        fixed={
            "model": "seedance-1-0-pro-fast-251015",
            "resolution": "720p",
            "aspect_ratio": "16:9",
            "duration": 5,
            # Schema-optional but positionally REQUIRED by execute() — omitting
            # any of these fails the run with "missing required positional
            # arguments" (observed live on cloud). See the NodeSpec docstring.
            "seed": 0,
            "camera_fixed": False,
            "watermark": False,
            "generate_audio": False,
        },
        output="VIDEO",
    ),
    # BFL Flux 2 [pro] (text-to-image). Node: Flux2ImageNode.
    #
    # There is deliberately NO "flux-pro" entry: that alias means BFL Flux Pro
    # 1.1 (`bfl/flux-pro-1.1/generate`), and ComfyUI has no node for it — the
    # only `flux-pro-1.1` node is the Ultra variant below. Mapping it to
    # Flux2ImageNode would emit a workflow for a *different* model, so
    # `flux-pro` falls through to the EmitError instead.
    "flux-2": NodeSpec(
        node_class="Flux2ImageNode",
        endpoint="bfl/flux-2-pro/generate",
        param_map={
            "prompt": "prompt",
            "width": "model.width",
            "height": "model.height",
            "seed": "seed",
        },
        # `model` is the dynamic-combo selector and its sub-widgets are addressed
        # through it. It must be set before them, which `ops_from_api_workflow`
        # guarantees by ordering plain keys ahead of dotted ones.
        #
        # "Flux.2 [pro]" is the option that posts to this entry's `endpoint`.
        # The node's other option, "Flux.2 [max]", is a different model at a
        # different price, so it needs its own alias and endpoint rather than
        # being reachable by accident from this one.
        #
        # No `prompt_upsampling`: the proxy takes it, this node does not expose
        # it, so the emitted workflow cannot carry it. `comfy generate` without
        # --emit-workflow still sends it straight to the proxy.
        fixed={"model": "Flux.2 [pro]", "model.width": 1024, "model.height": 768, "seed": 0},
        output="IMAGE",
        implied_flag_values={"output_format": frozenset({"png"})},
    ),
    # BFL Flux 1.1 [pro] Ultra (text-to-image). Node: FluxProUltraImageNode.
    # The node takes an `aspect_ratio` string where the proxy schema takes
    # width/height, so w/h are folded into it via `aspect_from_wh`.
    "flux-ultra": NodeSpec(
        node_class="FluxProUltraImageNode",
        endpoint="bfl/flux-pro-1.1-ultra/generate",
        param_map={
            "prompt": "prompt",
            "seed": "seed",
            # The endpoint takes these directly (no width/height); each is the
            # same-named widget on the node.
            "aspect_ratio": "aspect_ratio",
            "raw": "raw",
            "prompt_upsampling": "prompt_upsampling",
            "image_prompt_strength": "image_prompt_strength",
        },
        # `image_prompt_strength` is schema-optional but positionally required by
        # execute(); the emitted node must carry every widget input. Default from
        # the cloud catalog (FluxProUltraImageNode).
        fixed={
            "aspect_ratio": "16:9",
            "raw": False,
            "prompt_upsampling": False,
            "seed": 0,
            "image_prompt_strength": 0.1,
        },
        aspect_from_wh="aspect_ratio",
        output="IMAGE",
    ),
    # Kling image-to-video. Node: KlingImage2VideoNode.
    "kling-i2v": NodeSpec(
        node_class="KlingImage2VideoNode",
        endpoint="kling/v1/videos/image2video",
        param_map={
            "prompt": "prompt",
            "negative_prompt": "negative_prompt",
            "model_name": "model_name",
            "cfg_scale": "cfg_scale",
            "mode": "mode",
            "aspect_ratio": "aspect_ratio",
            "duration": "duration",
        },
        image_params={"image": "start_frame", "start_frame": "start_frame"},
        image_required=True,
        fixed={
            "negative_prompt": "",
            "model_name": "kling-v2-master",
            "cfg_scale": 0.8,
            "mode": "std",
            "aspect_ratio": "16:9",
            "duration": "5",
        },
        output="VIDEO",
    ),
}


# BatchImagesNode's autogrow group: template "image", prefix "image", max 50
# (ComfyUI comfy_extras/nodes_post_processing.py, and cloud's object_info).
_BATCH_IMAGES_MAX = 50


def supported_models() -> list[str]:
    """Aliases that ``--emit-workflow`` knows how to render as a node."""
    return sorted(MODEL_NODE_MAP)


def _lookup_model(model: str) -> tuple[str, NodeSpec] | None:
    """(alias, NodeSpec) for a user-typed model — an alias or the canonical
    endpoint id an alias resolves to — or None when nothing maps to a node."""
    if model in MODEL_NODE_MAP:
        return model, MODEL_NODE_MAP[model]
    canonical = spec.resolve_alias(model)
    pref = spec.preferred_alias(canonical)
    if pref and pref in MODEL_NODE_MAP:
        return pref, MODEL_NODE_MAP[pref]
    return None


def is_supported(model: str) -> bool:
    """Whether ``--emit-workflow`` can render ``model`` (alias or canonical id)
    as a partner node. The per-row ``emit_supported`` flag of ``generate list``."""
    return _lookup_model(model) is not None


def node_class_for(model: str) -> str | None:
    """The ComfyUI class ``--emit-workflow`` would mint for ``model``, or None
    when nothing maps to a node. The per-row ``node_class`` of ``generate list``.

    Exposed because :data:`MODEL_NODE_MAP` is hand-written and nothing outside
    this repo could see what it points at. A consumer can check each class
    against the catalog its own ComfyUI serves, which catches a class ComfyUI
    has since deprecated. ``deprecated_ok`` covers the same ground against a
    snapshot recorded HERE; this lets a caller cover it against a live one.
    """
    found = _lookup_model(model)
    return found[1].node_class if found else None


def _endpoint_kind(endpoint_id: str) -> tuple[str, str] | None:
    """(partner, "IMAGE" | "VIDEO") for a curated endpoint id, or None when the
    catalog does not list it. Read off the static allowlist — no spec load."""
    for eid, category, _polling in spec._ENDPOINT_ALLOWLIST:
        if eid == endpoint_id:
            media = "VIDEO" if category.endswith("video") or category in {"video-extend", "lipsync"} else "IMAGE"
            return eid.split("/", 1)[0], media
    return None


def suggested_models(model: str, values: dict[str, Any] | None = None) -> list[str]:
    """Emittable aliases producing the same media as ``model``, same partner
    first — what to retry with when ``model`` itself has no node. A model whose
    node requires an image is left out unless ``values`` already carries one:
    swapping only the model name would emit a graph that cannot run."""
    kind = _endpoint_kind(spec.resolve_alias(model))
    if kind is None:
        return []
    partner, media = kind
    values = values or {}

    def runnable(ns: NodeSpec) -> bool:
        return not ns.image_required or any(values.get(flag) is not None for flag in ns.image_params)

    same = [a for a in supported_models() if MODEL_NODE_MAP[a].output == media and runnable(MODEL_NODE_MAP[a])]
    return sorted(same, key=lambda a: (MODEL_NODE_MAP[a].endpoint.split("/", 1)[0] != partner, a))


def _resolve_model(model: str, values: dict[str, Any] | None = None) -> tuple[str, NodeSpec]:
    found = _lookup_model(model)
    if found is None:
        raise UnsupportedModelError(model, supported_models(), suggested_models(model, values))
    return found


def build_workflow(model: str, values: dict[str, Any], *, output_prefix: str = "generate") -> dict[str, Any]:
    """Build an API-format workflow that drives the partner node for ``model``.

    ``values`` are the parsed ``--param`` values (same dict the proxy client
    receives). Local-file image params are materialized as ``LoadImage`` nodes
    and wired into the partner node; scalar params override the node's fixed
    defaults. A ``SaveImageAdvanced``/``SaveVideo`` is appended so ``comfy run`` writes
    the result to disk.
    """
    _alias, ns = _resolve_model(model, values)
    # An explicit ``--model`` the emitted node's combo does not offer used to
    # fall back to the alias's default: the workflow silently ran a DIFFERENT
    # model than the request named (and for the Gemini image nodes, a value
    # the combo does not contain at all). Where the combo is a closed enum,
    # refuse with the emittable set instead - an emitted workflow must never
    # carry a model the partner node cannot run. An open combo (None) takes
    # any model id, so the request's value passes through as before.
    requested = values.get("model")
    if (
        requested is not None
        and ns.model_enum is not None
        and requested not in ns.model_enum
        and requested not in ns.model_variants
    ):
        raise UnsupportedModelError(requested, sorted(set(ns.model_enum) | set(ns.model_variants)))
    ns = ns.model_variants.get(requested, ns)

    node_inputs: dict[str, Any] = dict(ns.fixed)

    next_id = 2  # the partner node is "1"; loaders/save get 2, 3, …

    # Image-path params → LoadImage nodes wired into the partner node.
    workflow: dict[str, Any] = {}
    for flag, node_key in ns.image_params.items():
        raw = values.get(flag)
        if raw is None:
            continue
        paths = [str(Path(p).expanduser()) for p in (raw if isinstance(raw, list | tuple) else [raw])]
        if not paths:
            raise EmitError(f"--emit-workflow for {model!r} got an empty list for --{flag}; pass at least one file.")
        if len(paths) > _BATCH_IMAGES_MAX:
            raise EmitError(
                f"--emit-workflow for {model!r} takes at most {_BATCH_IMAGES_MAX} files for --{flag} "
                f"(the BatchImagesNode limit); got {len(paths)}."
            )
        loader_ids: list[str] = []
        for path in paths:
            loader_id = str(next_id)
            next_id += 1
            workflow[loader_id] = {
                "class_type": "LoadImage",
                "_meta": {"title": f"load {Path(path).name}"},
                "inputs": {"image": path},
            }
            loader_ids.append(loader_id)
        # One file wires straight in; several fold through ONE core
        # BatchImagesNode, one autogrow slot per file in order, so the partner
        # still receives a single IMAGE stream. Not ImageBatch: ComfyUI has
        # flagged that 2-input class DEPRECATED since v0.35.0.
        if len(loader_ids) == 1:
            node_inputs[node_key] = [loader_ids[0], 0]
            continue
        batch_id = str(next_id)
        next_id += 1
        workflow[batch_id] = {
            "class_type": "BatchImagesNode",
            "_meta": {"title": "batch reference images"},
            "inputs": {f"images.image{i}": [lid, 0] for i, lid in enumerate(loader_ids)},
        }
        node_inputs[node_key] = [batch_id, 0]

    # Scalar params → node inputs, honoring the explicit param_map.
    for flag, node_key in ns.param_map.items():
        if flag in values and values[flag] is not None:
            node_inputs[node_key] = values[flag]

    # Nodes that take an aspect ratio instead of width/height: fold the two
    # proxy flags into the node's single "W:H" input when both are present.
    # A lone --width/--height has no fixed default to fall back on here (unlike
    # flux-2's independent param_map entries), so silently keeping the default
    # aspect ratio would drop the user's flag with no error - fail loudly instead.
    if ns.aspect_from_wh:
        width_given = values.get("width") is not None
        height_given = values.get("height") is not None
        if width_given != height_given:
            raise EmitError(
                f"--emit-workflow for {model!r} needs --width and --height together "
                "to set the aspect ratio; only one was provided."
            )
        if width_given and height_given:
            node_inputs[ns.aspect_from_wh] = f"{values['width']}:{values['height']}"

    # Same rule, generalized: every flag the user actually typed has to land
    # somewhere. `parse_args` fills no defaults, so `values` holds only what argv
    # carried — anything in it that no mapping consumes would be discarded in
    # silence. Some of these the node has no input for (flux-2's
    # `prompt_upsampling`); others it has and this table does not wire yet
    # (flux-2's `input_image` into `model.images`). Either way the emitted graph
    # would ignore the flag, so the error names the mapping, not the node.
    handled = set(ns.param_map) | set(ns.image_params)
    handled |= {flag for flag, implied in ns.implied_flag_values.items() if values.get(flag) in implied}
    if ns.aspect_from_wh:
        handled |= {"width", "height"}
    unsupported = sorted(flag for flag, value in values.items() if value is not None and flag not in handled)
    if unsupported:
        flags = ", ".join(f"--{flag}" for flag in unsupported)
        noun = "that flag" if len(unsupported) == 1 else "those flags"
        raise EmitError(
            f"--emit-workflow for {model!r} does not map {flags} onto {ns.node_class}. "
            f"Drop {noun}, or run `comfy generate {model}` without --emit-workflow, "
            "which sends every flag straight to the proxy."
        )

    partner = {
        "class_type": ns.node_class,
        "_meta": {"title": f"{ns.node_class} ({model})"},
        "inputs": node_inputs,
    }
    workflow["1"] = partner

    save_id = str(next_id)
    if ns.output == "VIDEO":
        workflow[save_id] = {
            "class_type": "SaveVideo",
            "_meta": {"title": "save generated video"},
            "inputs": {
                "video": ["1", ns.media_port],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
            },
        }
    else:
        workflow[save_id] = {
            "class_type": "SaveImageAdvanced",
            "_meta": {"title": "save generated image"},
            "inputs": {
                "images": ["1", ns.media_port],
                "filename_prefix": output_prefix,
                "format": "png",
            },
        }
    return workflow


def write_workflow(
    model: str, values: dict[str, Any], path: Path, *, output_prefix: str = "generate"
) -> dict[str, Any]:
    """Build the workflow for ``model`` and write it to ``path`` as JSON.
    Returns the workflow dict. Raises ``EmitError`` on an unsupported model."""
    workflow = build_workflow(model, values, output_prefix=output_prefix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(workflow, indent=2) + "\n", encoding="utf-8")
    return workflow


# ---------------------------------------------------------------------------
# --emit-ops: the same graph, expressed as the frozen op vocabulary
# ---------------------------------------------------------------------------
#
# ``--emit-workflow`` writes API format, which the canvas and every edit tool
# refuse (workflow_not_frontend_format) and which the CRDT write path cannot
# attribute. Rather than converting API→frontend after the fact — a second
# implementation of widget order and layout — the emitter mints the SAME graph
# as add_node/set_widget/connect specs and lets ``workflow_ops.apply_specs``
# materialize the frontend workflow: the exact machinery every hand edit
# already uses, so widget ordering, autogrow growth and position assignment
# have one answer. The API graph from :func:`build_workflow` stays the single
# source of the model→node mapping; this is a mechanical re-expression of it.


def _is_link_ref(value: Any, node_ids: set[str]) -> bool:
    """An API input value of the shape ``[node_id, output_index]``."""
    return (
        isinstance(value, list)
        and len(value) == 2
        and str(value[0]) in node_ids
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def ops_from_api_workflow(api_wf: dict[str, Any], graph: Any, model: str) -> list[dict[str, Any]]:
    """Re-express ``model``'s API-format graph as batch specs for ``apply_specs``.

    Shape: every ``add_node`` first (each with a batch-local alias), then every
    ``set_widget`` (non-dotted keys before dotted ones, so a dynamic-combo
    selection lands before the sub-widgets it exposes), then every ``connect``
    — an order in which every referenced endpoint already exists.

    ``graph`` is accepted for parity with the applier's signature and future
    schema-aware canonicalization; the current mapping is purely structural.
    """
    del graph  # structural mapping today; see docstring
    node_ids = {str(k) for k in api_wf}
    _alias, ns = _resolve_model(model)
    deprecated_ok = {ns.node_class} if ns.deprecated_ok else set()

    def alias(nid: Any) -> str:
        return f"gen{nid}"

    adds: list[dict[str, Any]] = []
    widgets: list[dict[str, Any]] = []
    connects: list[dict[str, Any]] = []
    for nid in sorted(api_wf, key=str):
        node = api_wf[nid]
        # The deprecation gate exists to stop a GUESSED class, so a mapped one
        # may opt out — but only the entry being emitted, read from its own
        # NodeSpec rather than from a union over the whole table. Anything else
        # the catalog has since flagged deprecated fails here, loudly.
        adds.append(
            {
                "op": "add_node",
                "class_type": node["class_type"],
                "as": alias(nid),
                "allow_deprecated": node["class_type"] in deprecated_ok,
            }
        )
        inputs = node.get("inputs") or {}
        keys = sorted(inputs, key=lambda k: (k.count("."), list(inputs).index(k)))
        for key in keys:
            value = inputs[key]
            if _is_link_ref(value, node_ids):
                connects.append(
                    {
                        "op": "connect",
                        "from": f"${alias(value[0])}.{value[1]}",
                        "to": f"${alias(nid)}.{key}",
                    }
                )
            else:
                widgets.append({"op": "set_widget", "node": f"${alias(nid)}", "widget": key, "value": value})
    return adds + widgets + connects


_EMPTY_FRONTEND: dict[str, Any] = {
    "nodes": [],
    "links": [],
    "version": 0.4,
    "last_node_id": 0,
    "last_link_id": 0,
}


def write_frontend_workflow(
    model: str,
    values: dict[str, Any],
    path: Path,
    graph: Any,
    *,
    actor: str = "cli",
    base_version: int = 0,
    output_prefix: str = "generate",
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, str | None]:
    """Build the workflow for ``model`` as a FRONTEND-format graph and write it
    to ``path``; return ``(workflow, ops, ops_skipped)`` where ``ops`` is the
    stamped ``replace_ops`` batch that turns whatever ``path`` previously held
    into the new graph (empty previous ⇒ no delete half), ready for the envelope
    exactly like ``templates fetch --emit-ops``.

    ``ops`` is ``None`` with ``ops_skipped`` set when the batch cannot be minted.
    That is NOT a failure of the request — the file is written either way, and a
    consumer falls back to the whole-document path it had before ops existed,
    exactly as ``templates fetch --emit-ops`` does. The reason it can happen at
    all is the PREVIOUS document: ``replace_ops`` emits a ``delete_node`` per
    node already at ``path``, so a target that holds a large workflow can push
    the batch past the 1,024-op bound even though the graph being written is
    tiny. That is ordinary user data, not a bug in the built graph, so failing
    the whole command over it would discard a workflow that is perfectly good.

    Raises ``EmitError``/``UnsupportedModelError`` like :func:`write_workflow`;
    an applier failure surfaces as ``EmitError`` (the request itself was
    expressible — a failure here is a schema/catalog mismatch worth reporting),
    except ``DeprecatedNodeType``, which travels out intact.
    """
    from comfy_cli import workflow_ops

    api = build_workflow(model, values, output_prefix=output_prefix)
    specs = ops_from_api_workflow(api, graph, model)
    try:
        workflow, _ops, _aliases = workflow_ops.apply_specs(  # noqa: F841 — wf is the product; batch below is replace-shaped
            json.loads(json.dumps(_EMPTY_FRONTEND)), graph, specs, actor=actor, base_version=base_version
        )
    except workflow_ops.DeprecatedNodeType:
        # Subclasses ValueError, so it has to be caught first. It already carries
        # `node_deprecated`, the replacement class and a hint that names the fix;
        # folding it into EmitError would render the umbrella "check the model
        # name and that all required inputs are provided", which is not the
        # remedy for a stale entry in MODEL_NODE_MAP.
        raise
    except (ValueError, KeyError) as e:
        raise EmitError(f"could not materialize the {model!r} workflow as canvas ops: {e}") from e

    previous: dict[str, Any] = {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("nodes"), list):
            previous = loaded
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        previous = {}

    # The document leaves this process here — through `strip_internal`, like
    # every other write path. `apply_specs` leaves `_applied_ops` and
    # `_widget_stamps` on the workflow; written to disk, the emit run's stamps
    # seed the LWW register and outrank the next `set-widget` (at a higher
    # `--base-version` deterministically, at the defaults on a coin flip), and
    # the edit reports `ok: true` while changing nothing. Strip BEFORE
    # `replace_ops` so the returned workflow, the file and the batch describe
    # one document.
    workflow_ops.strip_internal(workflow)
    ops: list[dict[str, Any]] | None = None
    ops_skipped: str | None = None
    try:
        ops = workflow_ops.replace_ops(previous, workflow, actor=actor, base_version=base_version)
    except workflow_ops.NotExpressibleError as e:
        # Non-fatal, like `templates fetch --emit-ops`: the workflow itself is
        # fine and still gets written. This used to be commented as can't-happen
        # for our own built graph, and for the STRUCTURAL reason it is — but the
        # batch also counts a `delete_node` per node already at `path`, which is
        # user data, so a large existing file could fail the whole command and
        # write nothing. The umbrella `emit_workflow_failed` hint then told the
        # caller to check the model name and its required inputs, for a failure
        # neither of them caused.
        ops_skipped = str(e)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(workflow, indent=2) + "\n", encoding="utf-8")
    return workflow, ops, ops_skipped
