"""Pure-Python CQL graph engine.

Parses ComfyUI's ``object_info.json``, builds an indexed compatibility graph,
and exposes upstream/downstream, path-finding, validation, annotations,
and widget-order resolution.

Port of the Go reference engine's ``nodegraph`` package.
"""

from __future__ import annotations

import copy
import difflib
import hashlib as _hashlib
import json
import logging
import math
import shlex
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from comfy_cli import node_address
from comfy_cli.cql._net import is_loopback_host
from comfy_cli.http import NoRedirectHandler, build_http_only_opener

# ---------------------------------------------------------------------------
# Types — mirrors nodegraph/types.go
# ---------------------------------------------------------------------------

_IMPLICIT_WIDGET_TYPES = frozenset({"STRING", "INT", "FLOAT", "NUMBER", "BOOLEAN", "COMBO"})

# Uppercase custom types the frontend renders as a DOM widget that SERIALIZES
# into ``widgets_values`` (``ComponentWidgetImpl`` / ``DOMWidget``), so they
# occupy a positional slot exactly like an INT. Every other uppercase custom
# type is a link. Kept to types verified against saved workflows:
# ``Load3D.image`` / ``Load3DAdvanced.viewport_state`` (``LOAD_3D``),
# ``SaveGLB``/``Preview3D``'s injected ``image`` (``PREVIEW_3D``),
# ``LoadAudioUI.audioUI`` (``AUDIO_UI``), ``RecordAudio.audio``
# (``AUDIO_RECORD``), ``WebcamCapture.image`` (``WEBCAM``).
# ``LOAD3D_CAMERA`` is deliberately
# absent: ``camera_info`` is ``serialize: false`` and writes no slot.
#
# ``BOUNDING_BOXES``, ``COLORS`` and ``COLOR`` are here for the inputs that
# keep their socket: ``CreateBoundingBoxes.editor_state`` and
# ``BuildJsonPromptIdeogram.color_palette`` (``socketless: false``), and
# old-style ``["COLOR", {"default": "#FFFFFF"}]`` inputs such as LayerStyle's
# ``LayerMask: MaskByColor``. The frontend renders a widget for any type it has
# a constructor for (``widgetStore.inputIsWidget``), and these widgets
# serialize, so the slot exists with or without a socket. Read as a link,
# ``editor_state`` fell out of the widget order: the doc host refused every box
# edit (``unknown_widget``) and the saved boxes decoded into ``last_incoming``;
# a saved MaskByColor ``["#e64549", "", 100, ...]`` put the colour into
# ``color_in_HEX`` and shifted every later value.
_FRONTEND_DOM_WIDGET_TYPES = frozenset(
    {
        "LOAD_3D",
        "LOAD_3D_ADVANCED",
        "PREVIEW_3D",
        "AUDIO_UI",
        "AUDIO_RECORD",
        "WEBCAM",
        "IMAGEUPLOAD",
        "AUDIOUPLOAD",
        "BOUNDING_BOXES",
        "COLORS",
        "COLOR",
    }
)

# What a fresh node serializes in a DOM-widget slot. ``add_node`` must emit
# these for NON-trailing slots (``Load3D.image`` sits before ``width``), or the
# frontend reads ``width`` into the viewport slot.
_FRONTEND_DOM_WIDGET_DEFAULTS: dict[str, Any] = {
    "LOAD_3D": "",
    "LOAD_3D_ADVANCED": "",
    "PREVIEW_3D": "",
    # The frontend's constructors start these at an empty list
    # (``useBoundingBoxesWidget`` / ``useColorsWidget``); ComfyUI's own schemas
    # always declare ``default: []``, but a custom schema may omit it.
    "BOUNDING_BOXES": [],
    "COLORS": [],
}

# Widget types that also keep a TYPED input socket. A connect to one is checked
# against that type, as the frontend checks it; other widget-to-input conversions
# take the source type.
SOCKETED_WIDGET_TYPES = frozenset({"BOUNDING_BOXES", "COLORS", "COLOR"})

# ``getCustomWidgets().LOAD_3D`` adds three button widgets BEFORE its own
# component widget, and only when the node already carries a ``model_file``
# widget — which is why the ``model_3d``-fed viewers (``Preview3DAdvanced``,
# ``SaveGaussianSplat``, …) get none. A button serializes its VALUE, so each
# owns a positional slot holding a fixed string. ``(widget name, value)``; the
# sibling ``PREVIEW_3D`` factory injects no buttons.
_LOAD_3D_BUTTON_SLOTS: tuple[tuple[str, str], ...] = (
    ("upload 3d model", "upload3dmodel"),
    ("upload extra resources", "uploadExtraResources"),
    ("clear", "clear"),
)
# The values, for the converter's gate: it skips a slot only when the saved
# value IS one of these, so a shape written without the buttons keeps its
# straight positional mapping.
LOAD_3D_BUTTON_VALUES = frozenset(value for _name, value in _LOAD_3D_BUTTON_SLOTS)

# Widget names the FRONTEND injects into a node's inputs after object_info
# (``beforeRegisterNodeDef`` in ``uploadImage.ts``/``uploadAudio.ts``/
# ``load3d.ts``/``saveMesh.ts``). They have no schema port. Listed with
# ``control_after_generate`` because all three are marker slots a name<->index
# consumer must be able to name — but they differ as EDIT targets: the seed
# companion carries a real serialized user value (``fixed``/``randomize``/…)
# and stays writable, while the injected button/player/viewport slots (these
# two plus the ``PREVIEW_3D`` ``image`` of ``_PREVIEW_3D_CLASSES``) are refused
# by every write surface — see ``_WidgetEntry.frontend_injected``.
# ---------------------------------------------------------------------------
# Enum option listings on findings
# ---------------------------------------------------------------------------
#
# An enum finding used to carry the WHOLE option list, twice (``suggestions``
# and ``valid_options``). On a model loader that is every installed file, so a
# few bad filenames over a large folder made a huge payload. The closest few
# options and the count are what a caller acts on; the full list stays one
# explicit request away.

#: An option list this short is cheap and is carried whole as ``valid_options``.
ENUM_INLINE_MAX = 12
#: How many closest options a finding names.
ENUM_SUGGEST_MAX = 5

_FULL_ENUM_OPTIONS: ContextVar[bool] = ContextVar("comfy_full_enum_options", default=False)
_CLOUD_ASSET_RECEIPTS: ContextVar[list[dict[str, Any]] | None] = ContextVar("comfy_cloud_asset_receipts", default=None)
_CLOUD_ASSET_HITS: ContextVar[list[Any] | None] = ContextVar("comfy_cloud_asset_hits", default=None)


@contextmanager
def full_enum_options(enabled: bool = True) -> Iterator[None]:
    """Within this block, findings carry every option as ``valid_options``
    whatever the list's length (``validate --full-options``)."""
    token = _FULL_ENUM_OPTIONS.set(enabled)
    try:
        yield
    finally:
        _FULL_ENUM_OPTIONS.reset(token)


@contextmanager
def record_cloud_model_assets() -> Iterator[list[dict[str, Any]]]:
    """Within this block, collect ``{node_id, class_type, field, value}`` rows for
    values accepted via :meth:`Port.is_cloud_model_asset` without repeating the lookup."""
    receipts: list[dict[str, Any]] = []
    token = _CLOUD_ASSET_RECEIPTS.set(receipts)
    try:
        yield receipts
    finally:
        _CLOUD_ASSET_RECEIPTS.reset(token)


def enum_option_fields(options: list, closest: list | None = None) -> dict[str, Any]:
    """The option-listing fields of one enum finding.

    ``suggestions`` is the ``closest`` matches (or, with none, the first
    options), at most :data:`ENUM_SUGGEST_MAX`; ``option_count`` is the whole
    list's length. ``valid_options`` is the full, typed list only when it is
    short (:data:`ENUM_INLINE_MAX`) or the caller asked for it
    (:func:`full_enum_options`); otherwise ``options_omitted`` says how many
    options the finding does not name.
    """
    opts = list(options)
    suggestions = list(closest or [])[:ENUM_SUGGEST_MAX] or opts[:ENUM_SUGGEST_MAX]
    out: dict[str, Any] = {"suggestions": suggestions, "option_count": len(opts)}
    if len(opts) <= ENUM_INLINE_MAX or _FULL_ENUM_OPTIONS.get():
        out["valid_options"] = opts
    else:
        out["options_omitted"] = len(opts) - len(suggestions)
    return out


def enum_listing_hint(
    field: str, options: list, suggestions: list, class_type: str | None = None, *, listing: str = "choices"
) -> str:
    """The hint of an enum finding. A short list is named whole; a long one
    is pointed at — the closest options are already in ``suggestions`` — with
    the way to filter the rest instead of dumping it."""
    n = len(options)
    if n <= ENUM_INLINE_MAX or _FULL_ENUM_OPTIONS.get():
        return f"valid options: {', '.join(str(v) for v in options)}"
    if "." in field:
        # A dotted name is a dynamic-combo sub-input: it sits under
        # `dynamic_options[].inputs`, not top-level `inputs`.
        return (
            f"pick one of `suggestions` ({len(suggestions)} of {n} options); re-run validate with "
            f"--full-options to list all {n}"
        )
    target = shlex.quote(class_type) if class_type else "<class>"
    # Catalog names are untrusted text: encode the field as a selector string
    # literal and shell-quote both arguments, so the copyable command neither
    # breaks the selector nor runs anything a node pack put in a name.
    query = shlex.quote(f'inputs.#(name=={json.dumps(field)}).{listing}.#(%"*<text>*")#')
    return (
        f"pick one of `suggestions` ({len(suggestions)} of {n} options); to search all {n}, filter them with "
        f"`comfy nodes show {target} --select {query}`, or re-run validate with --full-options"
    )


FRONTEND_MARKER_SLOTS = frozenset({"control_after_generate", "upload", "audioUI"})

# ``Comfy.AudioWidget`` appends an ``audioUI`` player to exactly these classes.
_AUDIO_UI_CLASSES = frozenset(
    {"LoadAudio", "SaveAudio", "PreviewAudio", "SaveAudioMP3", "SaveAudioOpus", "SaveAudioAdvanced"}
)
# ``Comfy.UploadImage`` attaches its upload button to the first required media
# COMBO carrying one of these flags (``isMediaUploadComboInput``). Audio has
# its own extension keyed on the ``audio`` input; ``file_upload`` (3D loaders)
# and ``mesh_upload`` attach nothing.
_IMAGE_UPLOAD_FLAGS = frozenset({"image_upload", "animated_image_upload", "video_upload"})
# File extensions that identify a COMBO's option list as a listing of the
# server's INPUT folder rather than an install-time vocabulary. The core
# loaders mark such ports with ``<kind>_upload``; a custom pack that ships its
# own upload button does not (VideoHelperSuite builds ``VHS_LoadVideo.video``
# from ``folder_paths.get_input_directory()`` filtered by its
# ``video_extensions`` and attaches the button by class name in ``VHS.core.js``,
# so object_info carries a bare ``[["bedroom.mp4"]]``). The listing itself is
# the evidence: every option is a media file name, which a model folder
# (``.safetensors``/``.ckpt``/``.gguf``) or a plain enum (``alpha``/``red``)
# never is. Families mirror what the frontend's upload widgets accept — image,
# animated image, video, audio, 3D model.
_INPUT_FILE_EXTENSIONS = frozenset(
    {
        # image / animated image
        "png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "avif", "apng",
        # video (VHS ``video_extensions`` + core LoadVideo)
        "mp4", "webm", "mkv", "mov", "avi", "m4v",
        # audio
        "mp3", "wav", "ogg", "flac", "m4a", "aac", "opus",
        # 3D
        "glb", "gltf", "obj", "fbx", "stl", "ply", "usdz",
    }
)  # fmt: skip
# ``Comfy.Preview3D`` / ``Comfy.SaveGLB`` inject a ``PREVIEW_3D`` ``image`` widget.
_PREVIEW_3D_CLASSES = frozenset({"SaveGLB", "Preview3D"})

# Work budget for ``Graph.search_paths``: the number of frontier states it will
# expand before giving up and reporting ``truncated``. A full cloud catalog has
# thousands of nodes, so an unreachable target must fail fast rather than walk
# the whole type lattice.
_MAX_PATH_SEARCH_STATES = 20_000

# Digits an autogrow slot index may carry before it cannot be one the server
# generated. `Autogrow._MaxNames` caps a group at 100 slots; the bound exists so
# a prompt-supplied key like `image<5000 digits>` is rejected by length rather
# than by `int()`, which raises above 4300 digits.
_MAX_AUTOGROW_INDEX_DIGITS = 6

# The server's `Autogrow._MaxNames` cap: a group never grows more than this many
# slots. Required-name expansion (`[f"{prefix}{i}" for i in range(min)]`) must
# honour it, or a prompt-influenced / catalog `min` of 1e9 with no `max` would
# allocate a billion-element list inside validation.
_MAX_AUTOGROW_NAMES = 100


def _finite_int(value: Any) -> int | None:
    """``int(value)`` for a real, finite JSON number, else ``None``.

    ``/object_info`` is parsed with plain ``json.loads``, which accepts the bare
    ``NaN`` / ``Infinity`` literals a Python-serialized payload emits — and
    ``int()`` raises ``ValueError`` / ``OverflowError`` on those, a crash inside
    ``validate_workflow`` where the validator owes a diagnostic. ``bool`` is
    excluded because ``True`` is an ``int`` but never a numeric bound.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value)


#: The keys of ComfyUI's ``BOUNDING_BOX`` object, in the order a list of four
#: numbers is read: the order ``PrimitiveBoundingBox`` takes them as inputs.
_BOUNDING_BOX_KEYS = ("x", "y", "width", "height")


def _is_box_number(value: Any) -> bool:
    # ``math.isfinite`` raises OverflowError on an int past float range.
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _finite_json_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite number {text}")
    return number


def _refuse_json_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def _bounding_box_from(value: Any) -> dict | None:
    """The ``{x, y, width, height}`` object that JSON text of a box or a list
    of four numbers stands for, else ``None``.

    Text counts only when it holds a flat object with all four keys as finite
    numbers, so the stored box nests no deeper than an op may carry. ``None``
    for any other value, an object included.
    """
    if isinstance(value, list):
        if len(value) == len(_BOUNDING_BOX_KEYS) and all(_is_box_number(v) for v in value):
            return dict(zip(_BOUNDING_BOX_KEYS, value))
        return None
    if not isinstance(value, str):
        return None
    try:
        # A non-finite number in any key would be saved as a bare ``Infinity``
        # or ``NaN``, which strict JSON readers refuse.
        parsed = json.loads(value, parse_float=_finite_json_float, parse_constant=_refuse_json_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or any(isinstance(v, dict | list) for v in parsed.values()):
        return None
    if all(_is_box_number(parsed.get(k)) for k in _BOUNDING_BOX_KEYS):
        return parsed
    return None


@dataclass
class PortOptions:
    min: float | None = None
    max: float | None = None
    step: float | None = None
    default: Any = None
    multiline: bool = False
    # None when the spec omits the flag, so an explicit ``False`` can override
    # the seed/noise_seed name rule (``useIntWidget`` uses ``??``).
    control_after_generate: bool | None = None
    force_input: bool = False
    # ``socketless``: a display-only input (ImageCompare's compare_view slider,
    # Painter's canvas). The frontend renders it and serializes nothing for it,
    # and the server never asks for one, so it is not a required input.
    socketless: bool = False
    # For COMFY_DYNAMICCOMBO_V3: the raw options list ({key, inputs} dicts) so the
    # engine can expand key-dependent sub-widgets (e.g. model → model.resolution),
    # matching the converter. None for ordinary inputs.
    dynamic_options: list | None = None
    # For COMFY_AUTOGROW_V3: the raw ``template`` dict object_info carries for an
    # autogrow input (e.g. {"input": {...}, "prefix": "image", "min": 1, "max": 50}).
    # Use ``Port.autogrow_template`` to pull out just the naming fields.
    template: dict | None = None
    # True when object_info marked this input upload-backed — the frontend renders
    # an upload button and the declared options are the server's *installed input
    # files*, not an install-time enum. See ``Port.is_upload_backed``.
    upload: bool = False
    # True when object_info carried ANY ``<kind>_upload`` key, true or false —
    # an explicit declaration either way, which ``Port.is_upload_backed`` obeys
    # over the option-listing heuristic it otherwise falls back to.
    upload_declared: bool = False
    # The ``<kind>_upload`` flag names that were set (``("image_upload",)``),
    # so callers can tell WHICH frontend upload extension claims the input.
    upload_flags: tuple[str, ...] = ()
    # ``widgetType``: the frontend renders the widget for THIS type instead of
    # the declared socket type (``inputSpec.widgetType ?? inputSpec.type`` in
    # litegraphService), so a ``FLOAT,INT`` or ``STRING,FILE_3D_*`` input with
    # ``widgetType`` set is a widget slot even though its own type reads as a
    # link. None when the schema does not set it.
    widget_type: str | None = None
    tooltip: str | None = None


@dataclass
class Port:
    name: str
    type: str
    required: bool = False
    is_link: bool = False
    enum_values: list[Any] = field(default_factory=list)  # preserves the option's real type (int combos stay int)
    # True when object_info shipped an explicit choice list for this input —
    # *including an empty one*. An empty declared list means "the server has
    # zero options here" (a model folder with no files installed), which is a
    # different statement from "the choices aren't in object_info at all"
    # (remote/dynamic combos, whose options the frontend fetches at runtime).
    # Only the former is safe to validate against.
    enum_declared: bool = False
    options: PortOptions = field(default_factory=PortOptions)
    # V3 dynamic combos (COMFY_DYNAMICCOMBO_V3): the raw option dicts
    # ([{"key": ..., "inputs": {...}}]) retained for sub-input expansion.
    # enum_values carries just the selector keys.
    dynamic_options: list[dict] = field(default_factory=list)
    # The verbatim ``INPUT_TYPES`` spec this port was parsed from. Retained
    # (by reference — no copy) because a dynamic combo's sub-input schema lives
    # in the spec's ``options`` blocks and is NOT recoverable from the parsed
    # fields above. Output ports carry ``None``.
    raw_spec: Any = None
    # Values admitted into this input by :meth:`Graph.admit_combo_value`: models the
    # workspace's Comfy Cloud library holds, which the catalog does not list. They
    # are options here only because a value naming one was admitted, so basename
    # normalization never rewrites another value to one of them.
    admitted_values: list[Any] = field(default_factory=list, compare=False)

    @property
    def is_socketless(self) -> bool:
        """Display-only input: no socket, no widget value, nothing submitted."""
        return self.options.socketless

    @property
    def is_autogrow(self) -> bool:
        """V3 autogrow input (e.g. BatchImagesNode.images): the schema declares
        ONE input, but the server expects autogrown slot keys —
        ``images.image0``, ``images.image1``, … one per connection."""
        return self.type.startswith("COMFY_AUTOGROW")

    @property
    def is_dynamic_group(self) -> bool:
        return self.type == "COMFY_DYNAMICGROUP_V3"

    @property
    def is_dynamic_combo(self) -> bool:
        """V3 dynamic combo (e.g. ``COMFY_DYNAMICCOMBO_V3``): the schema declares
        ONE selector input, but the option the selector names carries its own
        ``INPUT_TYPES`` block, which the frontend — and ``convert_ui_to_api`` —
        lower into dotted slot keys (``model.size_preset``, ``model.width``, …).

        Deliberately the same test the converter applies
        (``workflow_to_api._is_widget_input``), so validation expands exactly the
        tree the converter lowered."""
        return self.type.startswith("COMFY_") and "COMBO" in self.type

    def autogrow_slot_example(self) -> str:
        """Slot-key example for hints: the first two slot names this group
        grows, from the schema template when the catalog carries one
        (``model.images.image_1, model.images.image_2, …``), else the
        historical singular-of-the-input-name guess (``images.image0, …``).

        ``self.name`` may itself be dotted (a dynamic-combo sub-input, e.g.
        ``model.images``) — the prefix fallback derives its stem from just the
        last segment so the example doesn't duplicate the dotted prefix
        (``model.images.image0``, not ``model.images.model.image0``)."""
        template = self.autogrow_element_template or {}
        names = template.get("names")
        if names:
            first = [f"{self.name}.{n}" for n in names[:2]]
        else:
            last = self.name.rsplit(".", 1)[-1]
            prefix = template.get("prefix") or (last[:-1] if last.endswith("s") else last)
            first = [f"{self.name}.{prefix}0", f"{self.name}.{prefix}1"]
        return ", ".join(first) + ", …"

    @property
    def autogrow_template_input_spec(self) -> Any | None:
        """The single inner ``INPUT_TYPES`` spec this autogrow group's schema
        ``template`` declares — the spec the server copies into every grown
        slot (``["IMAGE", {}]`` for ``model.images``).

        ``None`` when there is nothing to read: a non-autogrow port, a template
        with no ``input`` block (an older/partial catalog capture), or one whose
        sections declare no input carrying a usable socket type.
        """
        t = self.options.template
        if not self.is_autogrow or not isinstance(t, dict):
            return None
        inputs = t.get("input")
        if not isinstance(inputs, dict):
            return None
        # Declaration order, not a hardcoded ("required", "optional"): the
        # server's `_expand_schema_for_dynamic` iterates `input.items()` and
        # takes the first value of the first non-empty section, so a template
        # that lists `optional` first is read from `optional`. Scanning later
        # inputs for a string `type_id` would skip a classic list-form COMBO
        # (`[["a", "b"], {}]`) and could return a *later* input's spec.
        for section_def in inputs.values():
            if not isinstance(section_def, dict) or not section_def:
                continue
            spec = next(iter(section_def.values()))
            # `_parse_input_spec` only understands str / list; a tuple wrapper
            # would otherwise yield a Port typed UNKNOWN and a false
            # `edge_type_mismatch`.
            if isinstance(spec, tuple):
                spec = list(spec)
            type_id = spec[0] if isinstance(spec, list) and spec else spec
            # A classic list-form COMBO is a usable spec. A nested autogrow or
            # dynamic-combo type is not: there is no socket type to check a
            # slot against, and inventing one would be the reject-what-you-
            # cannot-read mistake the sibling autogrow accessors all avoid.
            if isinstance(type_id, list):
                return spec
            if not isinstance(type_id, str) or not type_id:
                return None
            if type_id.startswith("COMFY_AUTOGROW") or _is_dynamic_combo_type(type_id):
                return None
            return spec
        return None

    @property
    def autogrow_element_type(self) -> str | None:
        """The socket type every grown slot of this autogrow input carries —
        the single input the schema ``template`` declares (``IMAGE`` for
        ``model.images``, ``VIDEO`` for ``model.reference_videos``). Every
        group in the production catalog declares exactly one template input;
        a template with none (or a non-autogrow port) reads as ``None``, which
        callers treat as "accept the source type".
        """
        spec = self.autogrow_template_input_spec
        if spec is None:
            return None
        # Through `_parse_input_spec`, not `spec[0]`: a classic list-form COMBO
        # (`[["a", "b"], {}]`) has its choice LIST in position 0, and handing
        # that to `Port.type` crashes every hashing type check downstream.
        return _parse_input_spec(spec)[0]

    def autogrow_slot_port(self, slot_key: str, *, required: bool) -> Port | None:
        """A :class:`Port` for one grown slot of this group, parsed from the
        template's inner input — the same input the server copies into the
        node's expanded schema under this ``slot_key``
        (``Autogrow._expand_schema_for_dynamic``).

        Slot keys never appear in ``/object_info``'s own input list, so nothing
        in ``Morphism.inputs`` types them; validation synthesizes one of these
        per present, template-declared key so a slot gets the *same* edge,
        shape and catalog checks as an ordinary input. Everything the inner
        spec declares comes along — ``enum_values``/``enum_declared`` so a COMBO
        template is membership-checked, ``options`` so a ranged ``INT`` template
        is range-checked.

        ``None`` when :attr:`autogrow_template_input_spec` reads nothing (a
        non-autogrow port, or a template with no inner input): with no declared
        inner type there is nothing to check a slot against, and inventing one
        would be the reject-what-you-cannot-read mistake the sibling autogrow
        accessors all avoid.
        """
        spec = self.autogrow_template_input_spec
        if spec is None:
            return None
        return _port_from_spec(slot_key, spec, required)

    @property
    def autogrow_limits(self) -> tuple[int, int | None]:
        """``(min, max)`` slots for this autogrow input, exactly as the frontend
        derives them (``applyAutogrow``): ``min`` defaults to 1, ``max`` is the
        length of ``names`` when the template enumerates them, else the
        template's ``max`` (``None`` when the schema leaves it open — the
        frontend's own default there is 100, but that is a UI choice, not a
        server limit, so it is not asserted here).

        Bounds that are not finite JSON numbers read as undeclared rather than
        crashing the conversion (see :func:`_finite_int`); the ``min`` default
        of 1 is the frontend's, so callers that need the *server's* gate must
        use :attr:`autogrow_declared_min` / :attr:`autogrow_effective_min`,
        which never synthesize one."""
        t = self.options.template if isinstance(self.options.template, dict) else {}
        lo = _finite_int(t.get("min"))
        lo = 1 if lo is None else lo
        names = t.get("names")
        if isinstance(names, list) and names:
            return lo, len(names)
        return lo, _finite_int(t.get("max"))

    @property
    def autogrow_template_required(self) -> bool | None:
        """The server's ``template_required`` gate for this autogrow input:
        whether the template's single inner input sits in the template's OWN
        ``required`` section.

        ``comfy_api/latest/_io.py``, ``Autogrow._expand_schema_for_dynamic``
        walks the template's sections *in declaration order* (``input.items()``,
        JSON insertion order — not a fixed required-then-optional sweep), takes
        the first non-empty one, and sets ``template_required = _input_type ==
        "required"`` — *"for now, get just the first value from dict_input; if
        not required, min can be ignored"*. This walks it the same way, so a
        template that lists a non-empty ``optional`` ahead of ``required``
        reads ``False`` here exactly as it does on the server.

        ``None`` when there is nothing to read — a non-autogrow port, or a
        template carrying no ``input`` block (an older/partial catalog capture
        whose ``min``/``names`` sit beside ``template`` rather than inside it).
        Callers must distinguish that "cannot judge" from a definite ``False``.
        """
        if not self.is_autogrow:
            return None
        t = self.options.template
        if not isinstance(t, dict):
            return None
        inputs = t.get("input")
        if not isinstance(inputs, dict):
            return None
        for section, section_def in inputs.items():
            if not isinstance(section_def, dict) or not section_def:
                continue
            return section == "required"
        return None

    @property
    def autogrow_declared_min(self) -> int | None:
        """The template's OWN ``min``, or ``None`` when the catalog declares
        none (or declares one that isn't a finite number).

        Distinct from ``autogrow_limits[0]``, which substitutes the frontend's
        default of 1: ``applyAutogrow`` picking 1 is a UI choice, while the
        server reads ``value[1]["template"]["min"]`` with no default at all.
        A hard reject must not be built on a number nothing declared, so the
        validation path gates on this and treats ``None`` as "cannot judge".
        """
        t = self.options.template
        if not self.is_autogrow or not isinstance(t, dict):
            return None
        return _finite_int(t.get("min"))

    @property
    def autogrow_effective_min(self) -> int:
        """Slots the server actually places in its ``required`` section — the
        count a prompt must wire before the server will accept the node.

        Slot ``i`` lands in ``required`` only ``if i < min and
        template_required`` (see :attr:`autogrow_template_required`), so a
        Seedream-style group declaring ``min: 0`` inside ``required`` keeps
        validating clean with zero slots, and so does a ``min: 1`` group whose
        inner input sits in the template's ``optional`` section.

        The section the autogrow input ITSELF sits in is deliberately not
        consulted, because the server does not consult it either
        (``_expand_schema_for_dynamic`` ignores its ``input_type`` argument):
        an ``optional``-section group with ``min: 2`` still owes two slots.

        ``0`` whenever the gate is not positively ``True`` — including the two
        "cannot judge" cases (an unreadable ``template_required``, or a
        template declaring no ``min`` of its own), the same "don't reject what
        you can't read" leniency :attr:`autogrow_element_type` applies. A
        caller that wants to keep checking an unreadable template must consult
        :attr:`autogrow_template_required` and :attr:`autogrow_declared_min`
        for the ``None`` itself.

        Clamped to the group's declared capacity, as the server's own
        ``for i, name in enumerate(names)`` loop is: a template naming one slot
        while declaring ``min: 3`` owes one slot, not an unsatisfiable three.
        """
        if not self.autogrow_template_required:
            return 0
        lo = self.autogrow_declared_min
        if lo is None:
            return 0
        lo = max(lo, 0)
        hi = self.autogrow_limits[1]
        return min(lo, hi) if hi is not None else lo

    def autogrow_required_slot_names(self, count: int) -> list[str] | None:
        """The first ``count`` slot names the server places in its ``required``
        section — the *specific* keys a prompt owes, not merely how many.

        ``_expand_schema_for_dynamic`` expands a fixed name list
        (``names`` verbatim, or ``[f"{prefix}{i}" for i in range(max)]``) and
        promotes ``names[:min]`` to ``required``, so a count alone is not the
        server's test: ``images.image1`` + ``images.image2`` satisfies ``min:
        2`` by count while the required ``images.image0`` is still missing, and
        the server rejects it. Gaps like that are not hypothetical — see
        ``workflow_ops._first_free_autogrow_index`` on legacy workflows.

        ``None`` when the catalog declares no naming template at all
        (:attr:`autogrow_template`), so callers fall back to counting rather
        than hard-erroring on the pluralization *guess*
        :attr:`autogrow_element_template` would supply. Clamped to the
        declared maximum, as the server's own ``enumerate(names)`` is.
        """
        t = self.autogrow_template
        if t is None:
            return None
        count = max(count, 0)
        names = t.get("names")
        if names:
            return [str(n) for n in names[:count]]
        hi = self.autogrow_limits[1]
        if hi is not None:
            count = min(count, hi)
        # `Autogrow._MaxNames` is 100: a prefix template with no `max` and a
        # huge `min` (or a caller-supplied count) must not allocate a
        # billion-element list inside validation.
        count = min(count, _MAX_AUTOGROW_NAMES)
        # `autogrow_template` yields `names` or `prefix` and nothing else.
        return [f"{t['prefix']}{i}" for i in range(count)]

    def autogrow_declared_slot_keys(self, keys: Iterable[str]) -> set[str] | None:
        """Those of ``keys`` that are slot keys this group actually grows —
        ``{self.name}.{name}`` for a name the schema's template declares.

        ``_expand_schema_for_dynamic`` expands a fixed name list and puts only
        those ids in the node's schema, so ``images.bogus`` (a typo, or a stale
        key from another node) is not an input of the node at all: the server
        ignores it. Callers use this to keep such a key out of the "known keys"
        set, so it surfaces as ``unknown_input`` rather than being waved
        through by a bare ``startswith`` on the prefix.

        ``None`` when the catalog declares no naming template
        (:attr:`autogrow_template`), so callers fall back to the historical
        prefix match rather than filtering against the pluralization *guess*
        :attr:`autogrow_element_template` would supply.
        """
        t = self.autogrow_template
        if t is None:
            return None
        prefix = f"{self.name}."
        suffixes = {k: k[len(prefix) :] for k in keys if k.startswith(prefix)}
        names = t.get("names")
        if names:
            declared = {str(n) for n in names}
            return {k for k, suffix in suffixes.items() if suffix in declared}
        stem = t["prefix"]
        hi = self.autogrow_limits[1]
        out: set[str] = set()
        for key, suffix in suffixes.items():
            index = suffix[len(stem) :]
            # `isascii()` as well as `isdigit()`: the latter is True for
            # superscripts and other numeric characters that `int()` rejects
            # outright. The length bound is the other half of that — `int()`
            # raises above 4300 digits — and both matter because this runs over
            # prompt-supplied key names. `Autogrow._MaxNames` is 100, so no id
            # the server generates comes anywhere near the bound.
            if not suffix.startswith(stem) or not (index.isascii() and index.isdigit()):
                continue
            if len(index) > _MAX_AUTOGROW_INDEX_DIGITS:
                continue
            # Round-trip the index so only the server's own spelling matches:
            # `image01` is not an id `f"{prefix}{i}"` ever emits.
            if f"{stem}{int(index)}" != suffix:
                continue
            if hi is None or int(index) < hi:
                out.add(key)
        return out

    @property
    def autogrow_template(self) -> dict | None:
        """The V3 autogrow element-naming template from object_info, if the
        catalog carries one: ``{"names": [...]}`` verbatim, or ``{"prefix":
        "..."}`` — the two never co-occur (0/108 catalog cases). None when this
        port isn't autogrow, or the schema carries no template (older/partial
        catalogs, offline edits), so callers fall back to the historical
        ``{base[:-1]}{N}`` pluralization guess in :meth:`autogrow_slot_example`.
        """
        t = self.options.template
        if not self.is_autogrow or not isinstance(t, dict):
            return None
        names = t.get("names")
        if isinstance(names, list) and names:
            return {"names": list(names)}
        prefix = t.get("prefix")
        if isinstance(prefix, str) and prefix:
            return {"prefix": prefix}
        return None

    @property
    def autogrow_required_slots(self) -> list[str]:
        """Slot keys the server requires by name: the first ``min`` of the
        group, when its template input is itself required.

        Mirrors ``Autogrow._expand_schema_for_dynamic``: slot ``i`` is required
        iff ``i < min`` and the template's input sits under ``required``, so a
        lone ``videos.video1`` still leaves ``videos.video0`` missing. Empty
        when the catalog ships no naming template — the name is then unknown.
        """
        template = self.autogrow_template
        t = self.options.template
        if template is None or not isinstance(t, dict):
            return []
        inputs = t.get("input") if isinstance(t.get("input"), dict) else {}
        if not inputs.get("required"):
            return []
        lo, _ = self.autogrow_limits
        names = template.get("names") or [f"{template['prefix']}{i}" for i in range(lo)]
        return [f"{self.name}.{n}" for n in names[:lo]]

    @property
    def autogrow_element_template(self) -> dict | None:
        """The element-naming template a caller should USE for this autogrow
        input — never None for an autogrow port.

        Identical to :attr:`autogrow_template` when object_info ships one;
        otherwise the historical pluralization fallback (``images`` → prefix
        ``image``) that ``workflow_ops._autogrow_elem_name`` applies when the
        schema is silent. Exporters need the *effective* answer: a consumer
        holding only the exported catalog has no object_info to fall back to,
        and omitting the entry would tell it the input does not autogrow at all.
        """
        if not self.is_autogrow:
            return None
        declared = self.autogrow_template
        if declared is not None:
            return declared
        last = self.name.rsplit(".", 1)[-1]
        stem = last[:-1] if last.endswith("s") else last
        return {"prefix": stem}

    @property
    def is_upload_backed(self) -> bool:
        """This COMBO's options are the server's *installed input files*, so the
        catalog snapshot is not authoritative for it.

        ComfyUI marks these inputs in ``object_info`` with a ``<kind>_upload``
        flag (``LoadImage.image`` → ``image_upload``, ``LoadAudio.audio`` →
        ``audio_upload``, ``LoadVideo.file`` → ``video_upload``,
        ``Load3D.model_file`` → ``file_upload``) — the same flag that makes the
        frontend render an upload button. Unlike a model folder (static, set at
        install time), this list is per-user and grows at RUN time: a file the
        user just uploaded can never be in the snapshot we validated against.
        Enum-checking it therefore produces guaranteed false rejections, so the
        port is left unconstrained and the real membership check is the
        server's at run time. The sibling ``LoadImageMask.channel`` carries no
        marker and stays a normal, constrained enum.

        The marker is the CORE loaders' contract. A custom pack that ships its
        own upload button (VideoHelperSuite: ``VHS_LoadVideo.video`` is the
        input folder filtered by ``video_extensions``, button attached by class
        name in ``VHS.core.js``) reaches object_info as a bare option list, and
        the enum check then refused every content hash an agent uploaded to
        Comfy Cloud (``'<64hex>.mp4' not in 1 known options for video``) — a
        whole multi-shot assembly killed at ``run`` preflight. When the catalog
        declares nothing, the listing itself decides: a list made entirely of
        media file names is a folder listing (see
        :data:`_INPUT_FILE_EXTENSIONS`). An explicit ``<kind>_upload: false``
        still wins over that heuristic.
        """
        if self.type != "COMBO":
            return False
        if self.options.upload_declared:
            return self.options.upload
        return _is_input_file_listing(self.enum_values)

    def canonical_combo(self, value: Any) -> Any | None:
        """Map a *mangled* COMBO value to the real option it clearly means, or
        None if it can't be resolved unambiguously.

        A model name is one of these enum options, but an LLM tends to rebuild it
        from memory — adding a directory prefix (``checkpoints/foo.safetensors``
        when the option is bare ``foo.safetensors``), dropping a subfolder, or
        drifting case. The filename is almost always right, so we match by
        basename (case-insensitive, with either path separator). A unique
        basename or full path match returns the original option. Ambiguous or
        unmatched values return None so the caller still surfaces
        ``unknown_enum_value``. Exact values return None (nothing to do).

        Upload-backed ports are exempt for the same reason they are exempt from
        the enum check (see :attr:`is_upload_backed`): the option list is a
        stale directory listing, so "the real option it clearly means" is not a
        question this snapshot can answer. Rewriting there would silently swap a
        just-uploaded ``Beach.JPG`` for the sample ``beach.jpg`` and generate
        from the wrong file.
        """
        if self.type != "COMBO" or not self.enum_values or self.is_upload_backed:
            return None
        opts = [str(e) for e in self.enum_values]
        s = str(value)
        admitted = {str(v) for v in self.admitted_values}
        if s in opts or s in admitted:
            return None
        normalized = s.replace("\\", "/").lower()
        normalized_options = [(option, option.replace("\\", "/").lower()) for option in opts]
        base = normalized.rsplit("/", 1)[-1]
        matches = [option for option, name in normalized_options if name.rsplit("/", 1)[-1] == base]
        if len(matches) == 1:
            return matches[0]
        same_path = [option for option, name in normalized_options if name == normalized]
        if len(same_path) == 1:
            return same_path[0]
        return None

    def suggest_combo(self, value: Any, *, limit: int = 5) -> list[str]:
        """Closest real options to a rejected COMBO value, for a ``did_you_mean``
        hint — so an unavailable model points at the nearest available one the
        agent can substitute or offer, instead of a dead value."""
        if self.type != "COMBO" or not self.enum_values:
            return []
        import difflib

        from comfy_cli.model_variants import precision_sibling

        opts = [str(e) for e in self.enum_values]
        base = str(value).replace("\\", "/").rsplit("/", 1)[-1]
        bases = [option.replace("\\", "/").rsplit("/", 1)[-1] for option in opts]
        # The same model in another precision outranks any spelling neighbour.
        sibling = precision_sibling(value, opts)
        out: list[str] = [sibling] if sibling is not None else []
        for g in difflib.get_close_matches(base, bases, n=limit, cutoff=0.5):
            for o, option_base in zip(opts, bases, strict=True):
                if option_base == g and o not in out:
                    out.append(o)
                    break
        return out[:limit]

    def _numeric_combo_member(self, value: Any) -> bool:
        """Whether a numeric ``value`` equals a numeric option BY NUMBER.

        The string comparison above misses ``1`` against a float option
        ``1.0``: a frontend-saved workflow writes ``1.0`` as ``1`` (JavaScript
        has one number type), and the server's own membership test is Python
        ``1 in [..., 1.0, ...]`` — true. Booleans never count as numbers here.
        """
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        return any(
            not isinstance(o, bool) and isinstance(o, int | float) and o == value for o in self.enum_values or []
        )

    def ratio_combo_match(self, value: Any) -> str | None:
        """The ONE option carrying the same ``W:H`` ratio as ``value``, else ``None``.

        For an aspect-ratio combo the ratio IS the value and the parenthetical
        is a display label: ``'16:9 (Landscape)'`` and a bare ``'16:9'`` both
        mean ``'16:9 (Widescreen)'`` when that is the only option starting
        ``16:9``. Unlike :meth:`best_combo_match` (any leading word, a hint
        only), this is narrow enough for the edit path to WRITE: the token must
        be a numeric ratio and exactly one option must share it.
        """
        if self.type != "COMBO" or not self.enum_values or self.is_upload_backed:
            return None
        import re

        token = _leading_token(value)
        if not re.fullmatch(r"\d+(?:\.\d+)?:\d+(?:\.\d+)?", token):
            return None
        hits = [o for o in self.enum_values if isinstance(o, str) and _leading_token(o) == token]
        if len(hits) != 1 or hits[0] == value:
            return None
        return hits[0]

    def best_combo_match(self, value: Any) -> str | None:
        """The ONE option sharing a rejected value's leading token, else ``None``.

        ``'16:9 (Landscape)'`` against ``'16:9 (Widescreen)'``/``'9:16 (...)'``/…:
        the ratio is the part that matters and exactly one option has it, so
        that option is the likely intent. The caller NAMES it and never writes
        it. A single-token value (a filename, a bare word) has no qualifier to
        disagree on and gets ``None``, as does a token two options share and any
        value with a file extension.
        """
        if self.type != "COMBO" or not self.enum_values:
            return None
        import re

        text = str(value).strip()
        # A filename ('flux dev.safetensors') sharing a leading word with
        # another file is a different model, not a relabelled option.
        if re.search(r"\.[A-Za-z][A-Za-z0-9]{0,11}$", text):
            return None
        token, _, rest = text.partition(" ")
        if not token or not rest.strip():
            return None
        hits = [str(o) for o in self.enum_values if _leading_token(o) == token]
        return hits[0] if len(hits) == 1 else None

    def is_model_port(self) -> bool:
        """Whether this COMBO lists model files (a model loader's file widget)."""
        from comfy_cli.cql.model_assets import MODEL_FILE

        return self.type == "COMBO" and any(isinstance(o, str) and MODEL_FILE.search(o) for o in self.enum_values or [])

    def is_cloud_model_asset(self, value: Any) -> bool:
        """Whether ``value`` is a model Cloud loads from its asset library
        although this catalog does not list it (see :mod:`comfy_cli.cql.model_assets`).

        Asked only for a model port, so a filename never satisfies a dropdown of
        some other kind."""
        if not self.is_model_port():
            return False
        from comfy_cli.cql.model_assets import model_asset_exists

        return model_asset_exists(value)

    def _note_precision_sibling(self, warning: dict, value: Any) -> None:
        """Name the option that is ``value`` in another precision, when there
        is exactly one: an unavailable ``*_int8_convrot`` file whose ``*_fp16``
        build is installed is a one-edit fix, not a model choice."""
        from comfy_cli.model_variants import precision_sibling

        sibling = precision_sibling(value, list(self.enum_values or []))
        if sibling is not None:
            warning["precision_sibling"] = sibling
            warning["message"] += f" ({sibling!r} is the same model in another precision: set it)"

    def coerce(self, value: Any) -> Any:
        """``value`` as an edit should write it: an INT port given a string of
        ASCII digits (optional leading ``-``, surrounding whitespace ignored)
        gets the int, so ``"424242"`` is stored as the JSON number ``424242``.
        A BOUNDING_BOX port given JSON text of a box or a list of four numbers
        gets the object (:func:`_bounding_box_from`), since the node reads only
        an object. Anything else comes back unchanged for :meth:`validate_shape`
        to judge.

        Narrower than :meth:`server_coercion`: ``int()`` also takes ``"+5"``,
        ``"4_2"`` and non-ASCII digits, which an edit should not rewrite
        silently. Python ints are unbounded, so a seed above 2**53 stays exact.
        """
        if self.type == "BOUNDING_BOX":
            box = _bounding_box_from(value)
            return value if box is None else box
        if self.type != "INT" or not isinstance(value, str):
            return value
        text = value.strip()
        digits = text[1:] if text.startswith("-") else text
        if digits.isascii() and digits.isdigit():
            return int(text)
        return value

    def coerce_with_note(self, value: Any, field: str) -> tuple[Any, dict | None]:
        """:meth:`coerce` plus the ``normalized_value`` warning that records the
        rewrite (op-vocabulary amendments v1.18 and v1.20), or ``None`` when nothing changed."""
        coerced = self.coerce(value)
        if coerced is value:
            return value, None
        if self.type == "BOUNDING_BOX":
            message = f"{field} is a BOUNDING_BOX widget; wrote {value!r} as the object {coerced!r}"
        else:
            message = f"{field} is an INT widget; wrote {value!r} as the number {coerced}"
        return coerced, {
            "code": "normalized_value",
            "field": field,
            "message": message,
            "from": value,
            "to": coerced,
        }

    def validate_shape(self, value: Any) -> str | None:
        """Hard-reject on JSON-shape mismatch. Returns error message or None."""
        if self.type == "INT":
            if isinstance(value, bool) or not isinstance(value, int | float):
                return f"{self.name}: expected INT, got {type(value).__name__} {value!r}"
            # json.loads accepts the bare NaN/Infinity tokens, so a workflow file
            # can carry one. int() raises on both (ValueError / OverflowError),
            # which escaped validate_workflow and left `--json` with no envelope
            # to print; the server answers `invalid_input_type` instead.
            if isinstance(value, float) and not math.isfinite(value):
                return f"{self.name}: expected INT, got {value!r}"
            if isinstance(value, float) and value != int(value):
                return f"{self.name}: expected integer, got {value}"
        elif self.type in ("FLOAT", "NUMBER"):
            if isinstance(value, bool) or not isinstance(value, int | float):
                return f"{self.name}: expected {self.type}, got {type(value).__name__}"
        elif self.type == "STRING":
            if not isinstance(value, str):
                return f"{self.name}: expected STRING (string), got {type(value).__name__}"
        elif self.type == "COMBO":
            # COMBO options are usually strings, but the server also ships
            # int-valued combos (e.g. LTXV `duration`/`fps`). Accept any
            # scalar here; membership is the catalog enum check's job. Only
            # bool and container/None shapes are a true mismatch.
            if isinstance(value, bool) or not isinstance(value, str | int | float):
                return f"{self.name}: expected COMBO (string or number), got {type(value).__name__}"
        elif self.type == "BOUNDING_BOX":
            # A value :meth:`coerce` converts passes, so ``validate`` refuses no
            # saved workflow whose node never reads it; the edit paths store the
            # object.
            if not isinstance(value, dict) and _bounding_box_from(value) is None:
                return (
                    f"{self.name}: expected BOUNDING_BOX, an object {{x, y, width, height}}, "
                    f"got {type(value).__name__} {value!r}"
                )
        elif self.type == "BOOLEAN":
            if isinstance(value, str) and value.strip().lower() == "true":
                # The server coerces with bool(), so the string "True" runs as
                # true; some schemas default to it (DrawViTPose.draw_head).
                return None
            if isinstance(value, str):
                return (
                    f"{self.name}: expected BOOLEAN, got str {value!r} — the server reads any non-empty "
                    "string as true; set it to false"
                    if value.strip().lower() == "false"
                    else f"{self.name}: expected BOOLEAN, got str {value!r}"
                )
            if not isinstance(value, bool):
                return f"{self.name}: expected BOOLEAN, got {type(value).__name__}"
        return None

    def server_coercion(self, value: Any) -> Any | None:
        """The typed value the server makes of a literal :meth:`validate_shape`
        refuses, or ``None`` when the server's conversion fails or is not
        mirrored here.

        ``execution.validate_inputs`` runs ``int(val)`` on an INT input,
        ``float(val)`` on a FLOAT one and ``str(val)`` on a STRING one before
        any range check, and the node receives the result: a template that saved
        ``"1536"`` for an INT runs with ``1536``. Only those three conversions
        are mirrored, and none is relaxed further: ``"1536.0"`` is not
        converted for INT (the server's ``int("1536.0")`` raises), nor is a
        non-integral number on INT (``int(1536.9)`` truncates), a bool, a non-finite string (``"nan"``, ``"inf"``; stricter than the
        server, which takes them) or a non-finite number on a STRING input, and
        BOOLEAN is not mirrored at all because ``bool("false")`` is true.
        """
        if isinstance(value, bool):
            return None
        if self.type == "INT" and isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return None
        if self.type == "FLOAT" and isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                return None
            return number if math.isfinite(number) else None
        if self.type == "STRING" and (isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))):
            return str(value)
        return None

    def validate_catalog(self, value: Any) -> list[dict]:
        """Catalog findings for ``value``. Returns a list of finding dicts.

        Every finding carries ``code``, ``severity`` and ``value``:
        ``severity`` so a caller never infers fatality from prose, and ``value``
        so the offending operand is a field rather than something to regex back
        out of ``message``. Fatal codes are :data:`FATAL_FINDING_CODES`.
        """
        if self.validate_shape(value) is not None:
            return []
        warnings: list[dict] = []
        if self.is_upload_backed:
            # Upload-backed input file port: unconstrained, by design. Skipping
            # BOTH enum branches is deliberate — a freshly uploaded file is
            # absent from a POPULATED snapshot just as surely as from an empty
            # one, so gating only the empty-list case would still false-reject
            # (`LoadImage.image` typically ships a handful of sample images).
            pass
        elif self.type == "COMBO" and self.enum_values:
            # Membership compares on the stringified form BOTH ways, so a value
            # matches its option regardless of int/str (`8` ↔ "8", `8.0` ↔ "8").
            # This keeps validate lenient (never false-warns on a real value)
            # while the displayed schema keeps the option's true type. The
            # warning carries the FULL valid list (typed) so a rejection tells
            # the agent exactly what to pick — no truncation, no guessing.
            candidates = {str(value)}
            if isinstance(value, float) and value.is_integer():
                candidates.add(str(int(value)))
            enum_str = {str(e) for e in self.enum_values}
            admitted_str = {str(v) for v in self.admitted_values}
            cloud_asset = False
            if (
                not (candidates & enum_str)
                and not (candidates & admitted_str)
                and not self._numeric_combo_member(value)
            ):
                cloud_asset = self.is_cloud_model_asset(value)
                if cloud_asset:
                    hits = _CLOUD_ASSET_HITS.get()
                    if hits is not None:
                        hits.append(value)
            if (
                not (candidates & enum_str)
                and not (candidates & admitted_str)
                and not self._numeric_combo_member(value)
                and not cloud_asset
            ):
                suggestions = self.suggest_combo(value, limit=ENUM_SUGGEST_MAX)
                best = self.best_combo_match(value)
                if best is not None:
                    suggestions = [best, *(s for s in suggestions if s != best)][:ENUM_SUGGEST_MAX]
                listing = enum_option_fields(self.enum_values, suggestions)
                warning = {
                    "code": "unknown_enum_value",
                    "field": self.name,
                    "message": f"{value!r} not in {len(self.enum_values)} known options for {self.name}",
                    "option_count": listing["option_count"],
                }
                if best is not None:
                    warning["best_match"] = best
                for key in ("suggestions", "valid_options", "options_omitted"):
                    if key in listing:
                        warning[key] = listing[key]
                if suggestions:
                    warning["did_you_mean"] = suggestions
                    warning["message"] += f" — closest: {', '.join(suggestions)}"
                if best is not None:
                    lead = _leading_token(value)
                    warning["message"] += f" ({best!r} is the only option starting {lead!r})"
                self._note_precision_sibling(warning, value)
                warnings.append(warning)
        elif self.type == "COMBO" and self.enum_declared and str(value) not in {str(v) for v in self.admitted_values}:
            # The server declared this field's choices and shipped NONE of them:
            # the folder backing it is empty — no models (or inputs) installed.
            # An empty option list is STRONGER evidence the value is unavailable
            # than a populated one, not weaker: the server rejects every value
            # against an empty list (`execution.validate_inputs` →
            # "Value not in list"), so skipping the check here just defers the
            # failure to run time — and it fails hardest on the fresh install
            # this check exists to serve, where the big downloads (UNETLoader,
            # CLIPLoader) have no built-in options to compare against.
            # Ports whose options are not in object_info at all keep
            # `enum_declared=False` and stay unconstrained (see the field).
            warnings.append(
                {
                    "code": "no_options_available",
                    "field": self.name,
                    "message": f"{value!r} is unavailable: the server reports 0 installed options for {self.name}",
                    "valid_options": [],
                }
            )
        if self.type in ("INT", "FLOAT", "NUMBER") and isinstance(value, int | float):
            if self.options.min is not None and value < self.options.min:
                warnings.append(
                    {
                        "code": "below_min",
                        "field": self.name,
                        "message": f"{self.name}={value} below catalog min {self.options.min}",
                    }
                )
            if self.options.max is not None and value > self.options.max:
                warnings.append(
                    {
                        "code": "above_max",
                        "field": self.name,
                        "message": f"{self.name}={value} above catalog max {self.options.max}",
                    }
                )
        # Stamp centrally: a finding added at any site above inherits its
        # severity from the code table, so none can ship without one.
        for w in warnings:
            w.setdefault("severity", finding_severity(w.get("code", "")))
            w.setdefault("value", value)
            if w.get("code") == "below_min":
                w.setdefault("bound", self.options.min)
            elif w.get("code") == "above_max":
                w.setdefault("bound", self.options.max)
        return warnings


@dataclass
class Morphism:
    id: str
    display_name: str = ""
    description: str = ""
    category: str = ""
    inputs: list[Port] = field(default_factory=list)
    outputs: list[Port] = field(default_factory=list)
    is_output_node: bool = False
    is_api_node: bool = False
    deprecated: bool = False
    experimental: bool = False
    search_aliases: list[str] = field(default_factory=list)
    pack: str = ""
    labels: list[str] = field(default_factory=list)
    cloud_disabled: bool = False

    def output_types(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for p in self.outputs:
            if p.type not in seen:
                seen.add(p.type)
                out.append(p.type)
        return out

    def input_link_types(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for p in self.inputs:
            if p.is_link and p.type not in seen:
                seen.add(p.type)
                out.append(p.type)
        return out

    def required_link_types(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for p in self.inputs:
            if p.is_link and p.required and p.type not in seen:
                seen.add(p.type)
                out.append(p.type)
        return out

    def has_input(self, t: str) -> bool:
        return any(p.is_link and p.type == t for p in self.inputs)

    def has_output(self, t: str) -> bool:
        return any(p.type == t for p in self.outputs)

    def can_apply(self, available: set[str]) -> bool:
        return all(t in available for t in self.required_link_types())


# ---------------------------------------------------------------------------
# Parsing — mirrors nodegraph/parse.go
# ---------------------------------------------------------------------------


# Wildcard socket types: a port carrying one of these accepts/produces ANY type,
# so an edge touching it can never be a type mismatch.
#
# "*" is ComfyUI's classic wildcard. COMFY_MATCHTYPE_V3 is the V3 schema's
# match-type: a generic port whose concrete type is resolved at runtime from
# what it is wired to (ComfySwitchNode, ResizeImageMaskNode and friends). It was
# not recognised here, so every edge into or out of a V3 match-type port was
# reported as edge_type_mismatch — spurious warnings on graphs that were
# correct. An agent then has to explain them away in nearly every reply, which
# teaches it to discount validator output generally.
_WILDCARD_TYPE_PREFIX = "COMFY_MATCHTYPE"
_WILDCARD_TYPES = frozenset({"*"})


# Finding severity. Every catalog finding carries an explicit
# ``severity`` so a consumer never has to infer fatality from prose. The rule the
# codes below encode: a finding is an ERROR when the value cannot resolve at run
# time, which is precisely when `Graph.validate_workflow` already refuses it
# (see `_validate_catalog_value`) — the edit path was the only surface still
# demoting these to advisory warnings on an ``ok:true`` envelope.
SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"

#: Codes whose finding means "the server will reject this value". Callers must
#: treat these as fatal; `workflow_ops` refuses the edit outright rather than
#: writing the value and warning about it.
FATAL_FINDING_CODES = frozenset(
    {
        "unknown_enum_value",
        "no_options_available",
        "below_min",
        "above_max",
    }
)


def finding_severity(code: str) -> str:
    """Severity for a finding code. Unknown codes are advisory, never fatal."""
    return SEVERITY_ERROR if code in FATAL_FINDING_CODES else SEVERITY_WARNING


def is_wildcard_type(type_id: str) -> bool:
    """True when a socket type accepts/produces any type.

    Matches COMFY_MATCHTYPE_V3 by prefix rather than exact string so a future
    match-type revision (V4, ...) does not silently reintroduce the false
    warnings this exists to prevent.
    """
    if not type_id:
        return False
    return type_id in _WILDCARD_TYPES or type_id.startswith(_WILDCARD_TYPE_PREFIX)


def _edge_types_compatible(src_type: str, dst_type: str) -> bool:
    """Whether an output socket of ``src_type`` may drive an input of ``dst_type``.

    A wildcard on either end (``*``, ``COMFY_MATCHTYPE_V3``) always matches.
    Otherwise defer to the converter's ``_is_valid_connection`` — the mirror of
    the frontend's ``isValidConnection`` — which expands a COMMA-SEPARATED
    union on both ends (``INT,FLOAT`` on a math operand, ``MESH,FILE_3D_GLB,…``
    on a 3D importer) before comparing. Comparing the raw strings reported a
    ``FLOAT`` output into an ``INT,FLOAT`` input as ``edge_type_mismatch``,
    on edges the frontend draws and the server runs.
    """
    if is_wildcard_type(src_type) or is_wildcard_type(dst_type):
        return True
    # Lazy: workflow_to_api imports this module at load time.
    from comfy_cli.workflow_to_api import _is_valid_connection

    return _is_valid_connection(src_type, dst_type)


#: ``(class_type, input)`` pairs whose value the frontend captures at queue
#: time, with the shape the server-side node requires. A headless ``add_node``
#: carries only the DOM-widget placeholder and otherwise crashes in the node.
#: ``Load3D.viewport_state`` tolerates a non-dict, so it is not listed.
_FRONTEND_CAPTURE_INPUTS = {
    ("Load3D", "image"): "image_bundle",
    ("RecordAudio", "audio"): "filename",
    ("WebcamCapture", "image"): "filename",
}


#: Types the frontend registers a widget constructor for (``ComfyWidgets`` in
#: ``src/scripts/widgets.ts``) beyond the primitives: their value IS a literal
#: (``COLOR: "#000000"``, ``BOUNDING_BOX: {x, y, width, height}``).
_FRONTEND_REGISTERED_WIDGET_TYPES = frozenset(
    {
        "MARKDOWN", "IMAGEUPLOAD", "COLOR", "IMAGECOMPARE", "BOUNDING_BOX", "CHART", "GALLERIA",
        "PAINTER", "COMPOSITOR", "TEXTAREA", "CURVE", "RANGE", "VIDEO_EDIT", "RESOLUTION_PREVIEW",
        "BOUNDING_BOXES", "COLORS",
        # Registered by frontend extensions (webcamCapture, uploadAudio); the
        # node reads the value as a filename (WebcamCapture.image,
        # RecordAudio.audio), so a literal is exactly right.
        "WEBCAM", "AUDIO_RECORD",
    }
)  # fmt: skip


def _literal_expected(port: Port, value: Any) -> bool:
    """Whether a JSON literal can legitimately fill ``port``.

    True for ``None`` on an optional port (the converter fills an unwired
    optional socket from its ``default: null``, which the node reads as "not
    connected"); for a
    primitive anywhere in a comma-separated union (a ``forceInput`` INT or an
    ``INT,FLOAT`` operand still takes ``5`` — the server converts it); for
    wildcards and ``COMFY_*`` meta types; for frontend-registered widget
    types; and for any port whose schema declares a non-null default — the
    schema itself then says a literal is what the node reads (an extension
    widget like ``COLORCODE: "#222222"``). What remains (``MODEL``,
    ``VHS_BatchManager``, …) has no literal form.
    """
    type_id = port.type
    if value is None:
        # Only an OPTIONAL socket reads null as "not connected"; the server
        # passes a required one's None straight to the node.
        return not port.required
    if not type_id or is_wildcard_type(type_id) or type_id.startswith("COMFY_"):
        return True
    if type_id in _FRONTEND_REGISTERED_WIDGET_TYPES or port.options.default is not None:
        return True
    return any(part.strip() in _IMPLICIT_WIDGET_TYPES for part in type_id.split(","))


def _is_dynamic_combo_type(type_id: str) -> bool:
    """V3 dynamic-combo types (e.g. ``COMFY_DYNAMICCOMBO_V3``): a selector
    widget whose chosen option contributes its own sub-inputs. Same rule the
    UI→API converter applies (``workflow_to_api._is_widget_input``)."""
    return type_id.startswith("COMFY_") and "COMBO" in type_id


def _has_control_after_generate_slot(port: Port) -> bool:
    """True if the frontend places a ``control_after_generate`` marker widget
    right after this port.

    Mirrors ``useIntWidget``: the schema flag when present (an explicit ``false``
    suppresses the slot), else the legacy convention of an
    INT input named exactly ``seed`` or ``noise_seed``. A dynamic-combo
    sub-input is named ``<selector>.<key>`` (``sampling_mode.seed``), so the
    name rule never applies to it, and ``image_seed``/``texture_seed`` get a
    companion only when flagged. Reserving a slot the frontend does not create
    shifts every later widget by one on a saved node (TextGenerate's
    ``presence_penalty`` read from ``thinking``) and makes ``add_node`` write
    stray markers the canvas then loads positionally (Tripo P-series).
    """
    if port.options.control_after_generate is not None:
        return port.options.control_after_generate
    return port.type == "INT" and port.name in ("seed", "noise_seed")


def load_3d_advanced_has_legacy_buttons(widgets_values: list[Any] | dict[str, Any] | None) -> bool:
    """Whether a saved ``Load3DAdvanced`` node still uses the legacy button layout.

    Two consecutive fixed markers right after ``model_file`` are an unambiguous
    legacy prefix. Accepting a single marker could mistake current viewport
    state for the old upload button, while requiring all three makes a
    truncated legacy node unsafe to extend by name. The editor
    (``load_3d_button_slots``) and the API converter both decide through this
    one predicate so they never disagree about which value is which.
    """
    expected = [value for _name, value in _LOAD_3D_BUTTON_SLOTS]
    return isinstance(widgets_values, list) and widgets_values[1:3] == expected[:2]


def load_3d_button_slots(
    m: Morphism, widgets_values: list[Any] | dict[str, Any] | None = None
) -> tuple[tuple[str, str], ...]:
    """The button slots the LOAD_3D custom widget injects into ``m``, if any.

    ``Comfy.Load3DAdvanced`` rewrites that class's raw ``LOAD_3D`` input to
    ``LOAD_3D_ADVANCED`` before widget construction. Its dedicated factory
    adds only the viewport component, so the static catalog and fresh nodes
    must not inherit these slots from the raw ``object_info`` shape. A saved
    legacy node can still contain the three button values, however; the
    value-aware walk names those slots so reads stay positionally aligned, and
    an edit drops them (``strip_legacy_load_3d_buttons``) before writing.

    ``getCustomWidgets().LOAD_3D`` attaches them only when the node already
    carries a ``model_file`` WIDGET (``hasModelFileWidget``), so ``Load3D``
    gets them and viewers fed by a ``model_3d`` link
    (``Preview3DAdvanced``, ``SaveGaussianSplat``, …) do not.
    They are constructed before the component widget, so the caller places them
    immediately BEFORE the ``LOAD_3D`` slot — unlike every entry in
    ``frontend_extra_widget_names``, which trails the declared inputs.
    """
    if getattr(m, "id", "") == "Load3DAdvanced" and not load_3d_advanced_has_legacy_buttons(widgets_values):
        return ()
    if not any(p.name == "model_file" and not p.is_link for p in m.inputs):
        return ()
    return _LOAD_3D_BUTTON_SLOTS


def strip_legacy_load_3d_buttons(m: Morphism, widgets: list[Any]) -> list[Any]:
    """Drop the LOAD_3D button slots a legacy save carries in a
    Load3DAdvanced node (older frontend builds and pre-#1031 comfy-cli both
    wrote them). The current frontend builds that node with four widgets and
    restores widgets_values by position, so the constants would land in
    viewport_state/width/height. Detection is the two-marker rule of
    load_3d_button_slots, and exactly the slots that function names are
    dropped, so the read and write layouts agree on where viewport_state is."""
    if getattr(m, "id", "") != "Load3DAdvanced":
        return widgets
    slots = load_3d_button_slots(m, widgets)
    if not slots:
        return widgets
    return widgets[:1] + widgets[1 + len(slots) :]


def frontend_extra_widget_names(m: Morphism) -> list[str]:
    """Widget names the frontend injects into ``m``'s inputs AFTER object_info.

    ``getOrderedInputSpecs`` walks ``input_order.required``, then
    ``input_order.optional``, then every input not listed there — so an
    extension-injected input always serializes after every declared widget,
    optional ones included. Registration order decides the order among them:
    ``Comfy.AudioWidget`` (``audioUI``) before ``Comfy.UploadAudio`` /
    ``Comfy.UploadImage`` (``upload``); the lazily loaded 3D extensions
    (``PREVIEW_3D`` ``image``) last. A name the server already declares
    (``Load3DAdvanced.viewport_state``) is never injected twice.
    """
    declared = {p.name for p in m.inputs}
    class_id = getattr(m, "id", "")
    extras: list[str] = []
    if class_id in _AUDIO_UI_CLASSES:
        extras.append("audioUI")
    upload = False
    for p in m.inputs:
        if not p.required or p.is_link:
            continue
        flags = set(p.options.upload_flags)
        if p.name == "audio" and "audio_upload" in flags:
            upload = True
        elif p.is_upload_backed and flags & _IMAGE_UPLOAD_FLAGS:
            upload = True
    if upload:
        extras.append("upload")
    if class_id in _PREVIEW_3D_CLASSES:
        extras.append("image")
    return [e for e in extras if e not in declared]


def _is_link(
    type_id: str, is_enum: bool, force_input: bool, widget_type: str | None = None, socketless: bool = False
) -> bool:
    """Determine if an input participates in typed wiring (link) or is inline (widget)."""
    if is_enum:
        return False
    # ``socketless`` hides the input SOCKET and nothing else: litegraph renders
    # the widget as usual and it serializes positionally like any other
    # (``ColorToRGBInt ["#ffffff"]``, ``Painter ["p.png", 1024, 1024,
    # "#000000"]``). An explicit ``forceInput`` still demotes it to a link.
    if socketless and not force_input:
        return False
    # ``widgetType`` overrides the socket type for widget selection (a
    # ``FLOAT,INT`` math input with ``widgetType: "STRING"``, Preview3D's
    # ``STRING,FILE_3D_*`` model_file with ``widgetType: "STRING"``).
    if widget_type and not force_input:
        return False
    # A dynamic combo is a widget port even when its options block is missing
    # or malformed — the frontend always renders the selector inline.
    if _is_dynamic_combo_type(type_id) or type_id == "COMFY_DYNAMICGROUP_V3":
        return False
    if type_id in _FRONTEND_DOM_WIDGET_TYPES and not force_input:
        return False
    if type_id in _IMPLICIT_WIDGET_TYPES and not force_input and type_id != "*":
        return False
    return True


def _derive_pack(python_module: str) -> str:
    if not python_module:
        return "core"
    if (
        python_module.startswith("nodes")
        or python_module.startswith("comfy_extras")
        or python_module.startswith("comfy.comfy_types")
    ):
        return "core"
    if python_module.startswith("custom_nodes."):
        parts = python_module.split(".", 3)
        if len(parts) >= 2:
            return parts[1]
    return "core"


def _upload_marked(opts_raw: dict) -> bool:
    """True when the input's options dict carries an upload marker.

    ComfyUI has no single flag name — the marker is ``<kind>_upload`` and the
    kind varies by loader (``image_upload``, ``audio_upload``, ``video_upload``,
    ``file_upload`` are all present in the production catalog, and custom packs
    add their own). Matching the suffix rather than an allow-list keeps a new
    loader kind from silently regressing into false rejections.
    """
    return any(isinstance(k, str) and k.endswith("_upload") and bool(v) for k, v in opts_raw.items())


def _upload_declared(opts_raw: dict) -> bool:
    """True when the options dict carries an upload marker key at all — set
    either way. ``image_upload: false`` is a declaration, not an absence."""
    return any(isinstance(k, str) and k.endswith("_upload") for k in opts_raw)


def _is_input_file_listing(values: list[Any]) -> bool:
    """True when a COMBO's option list reads as a listing of the server's input
    folder: non-empty, and EVERY option is a file name carrying one of
    :data:`_INPUT_FILE_EXTENSIONS`. One non-file option (a ``none`` sentinel,
    a bare label) makes it a vocabulary that happens to contain file names.
    """
    if not values:
        return False
    for v in values:
        if not isinstance(v, str):
            return False
        name = v.rsplit("/", 1)[-1]
        stem, dot, ext = name.rpartition(".")
        if not dot or not stem or ext.lower() not in _INPUT_FILE_EXTENSIONS:
            return False
    return True


def _parse_port_options(opts_raw: dict) -> PortOptions:
    template_raw = opts_raw.get("template")
    tooltip = opts_raw.get("tooltip")
    return PortOptions(
        min=opts_raw.get("min"),
        max=opts_raw.get("max"),
        step=opts_raw.get("step"),
        default=opts_raw.get("default"),
        multiline=bool(opts_raw.get("multiline", False)),
        control_after_generate=_control_after_generate_set(opts_raw.get("control_after_generate")),
        force_input=bool(opts_raw.get("forceInput", False)),
        socketless=bool(opts_raw.get("socketless", False)),
        template=template_raw if isinstance(template_raw, dict) else None,
        tooltip=tooltip if isinstance(tooltip, str) and tooltip.strip() else None,
        upload=_upload_marked(opts_raw),
        upload_declared=_upload_declared(opts_raw),
        upload_flags=tuple(
            sorted(k for k, v in opts_raw.items() if isinstance(k, str) and k.endswith("_upload") and bool(v))
        ),
        widget_type=opts_raw.get("widgetType")
        if isinstance(opts_raw.get("widgetType"), str) and opts_raw.get("widgetType")
        else None,
    )


def _control_after_generate_set(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val != "" and val != "false"
    return True


def _parse_input_spec(spec: Any) -> tuple[str, bool, list[Any], PortOptions, bool, list[dict]]:
    """Returns (type_id, is_enum, enum_values, options, enum_declared, dynamic_options).

    ``enum_declared`` is True when the spec shipped an explicit choice list —
    *including an empty one* — so validation can tell "this server has zero
    options for the field" from "this field's options aren't in object_info".
    It is deliberately separate from ``is_enum`` (which stays truthiness-based)
    because ``is_enum`` also decides link-vs-widget, and an empty option list
    must not move a port between those.
    """
    if isinstance(spec, str):
        return spec, False, [], PortOptions(), False, []

    if not isinstance(spec, list) or len(spec) == 0:
        return "UNKNOWN", False, [], PortOptions(), False, []

    opts_raw = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    port_opts = _parse_port_options(opts_raw)

    first = spec[0]
    if isinstance(first, str):
        if _is_dynamic_combo_type(first):
            # V3 dynamic combo: options are [{"key": ..., "inputs": {...}}]
            # dicts, NOT membership choices. Expose the keys as the selector's
            # enum and retain the raw option dicts so slot extraction / writes
            # can expand the selected option's sub-inputs.
            options = opts_raw.get("options")
            dyn = [o for o in options if isinstance(o, dict) and "key" in o] if isinstance(options, list) else []
            return first, True, [o["key"] for o in dyn], port_opts, isinstance(options, list), dyn
        # V3 / partner-API combo dialect: the type is the literal string
        # "COMBO" and the choices live in the options dict, e.g.
        # ["COMBO", {"options": ["480p", "720p"]}].
        # Without this, dict-form combos lose their enum and validate can't
        # enum-check them — exactly the partner nodes (ByteDance, BFL, …)
        # where the choices array is the precision check.
        options = opts_raw.get("options")
        if isinstance(options, list) and all(_is_scalar_choice(v) for v in options):
            # Keep each option's real type: an int-valued combo (Sora-2/LTXV
            # `duration`) must stay [4, 8, 12], not ["4","8","12"], so `nodes
            # show` is truthful and agents pass the type the cloud accepts.
            # An EMPTY list is a declared-but-unpopulated combo — still not an
            # enum for wiring purposes (`is_enum` stays False, exactly as
            # before), but flagged as declared so validate can say "0 options
            # installed" instead of silently skipping the check.
            return first, bool(options), list(options), port_opts, True, []
        # An option tree under a plain COMBO: {key, inputs} dicts. The frontend
        # picks its dynamic-combo widget by type name alone, so this renders one
        # selector and serializes one widgets_values slot, with no sub-widgets.
        # The selector's choices are the keys; `dynamic_options` keeps the tree
        # for inspection, and every expansion stays gated on the type name.
        # `enum_declared=True`: the choice list shipped, it just isn't scalar.
        if isinstance(options, list) and options and all(isinstance(v, dict) and "key" in v for v in options):
            return first, True, [v["key"] for v in options], port_opts, True, options
        # No usable `options` key at all: a remote/dynamic combo whose choices
        # the frontend fetches at runtime. Unknowable here — stay unconstrained.
        return first, False, [], port_opts, False, []

    if isinstance(first, list):
        # Same: preserve the option types for the classic list-form combo. The
        # list IS the declaration, so an empty one (a model folder with nothing
        # installed) is declared-but-empty, not unconstrained.
        return "COMBO", True, list(first), port_opts, True, []

    return "UNKNOWN", False, [], port_opts, False, []


def _is_scalar_choice(v: Any) -> bool:
    """A combo option is enumerable only if it's a scalar. Dynamic combos
    (COMFY_DYNAMICCOMBO_V3) carry dict options describing sub-inputs — those
    are not membership choices and must not be flattened into enum_values."""
    return isinstance(v, str | int | float) and not isinstance(v, bool)


def _ordered_names(raw: dict, order: list[str] | None) -> list[str]:
    """Return input names in declared ``input_order``, falling back to raw dict key order."""
    seen: set[str] = set()
    out: list[str] = []
    for name in order or []:
        if name in raw and name not in seen:
            out.append(name)
            seen.add(name)
    for name in raw:
        if name not in seen:
            out.append(name)
    return out


def _port_from_spec(name: str, spec: Any, required: bool) -> Port:
    """One place that turns an ``INPUT_TYPES`` entry into a :class:`Port`."""
    type_id, is_enum, enum_values, opts, enum_declared, dynamic_options = _parse_input_spec(spec)
    return Port(
        name=name,
        type=type_id,
        required=required,
        is_link=_is_link(type_id, is_enum, opts.force_input, opts.widget_type, opts.socketless),
        enum_values=enum_values,
        enum_declared=enum_declared,
        options=opts,
        dynamic_options=dynamic_options,
        raw_spec=spec,
    )


def _parse_inputs(raw: dict, order: list[str] | None, required: bool) -> list[Port]:
    ports: list[Port] = []
    for name in _ordered_names(raw, order):
        ports.append(_port_from_spec(name, raw[name], required))
    return ports


def _unmarshal_string_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str):
        return [val]
    return []


def _parse_morphism(node_id: str, raw: dict) -> Morphism:
    input_block = raw.get("input") or {}
    input_order = raw.get("input_order") or {}
    req_raw = input_block.get("required") or {}
    opt_raw = input_block.get("optional") or {}
    req_order = input_order.get("required")
    opt_order = input_order.get("optional")

    inputs = _parse_inputs(req_raw, req_order, required=True)
    inputs += _parse_inputs(opt_raw, opt_order, required=False)

    raw_outputs = raw.get("output") or []
    output_names = _unmarshal_string_list(raw.get("output_name"))
    outputs: list[Port] = []
    for i, out in enumerate(raw_outputs):
        name = output_names[i] if i < len(output_names) else ""
        t = out if isinstance(out, str) else "COMBO"
        outputs.append(Port(name=name, type=t, required=True, is_link=True))

    # These are declared `str` and every consumer treats them as one (`.lower()`,
    # `.startswith()`, markup escaping). /object_info is server-supplied and a
    # custom node can put any JSON type here, so coerce rather than trust the
    # annotation — an int category used to crash `nodes search` with a raw
    # AttributeError instead of the structured error the command otherwise emits.
    return Morphism(
        id=node_id,
        display_name=str(raw.get("display_name") or node_id),
        description=str(raw.get("description") or ""),
        category=str(raw.get("category") or ""),
        inputs=inputs,
        outputs=outputs,
        is_output_node=bool(raw.get("output_node", False)),
        is_api_node=bool(raw.get("api_node", False)),
        deprecated=bool(raw.get("deprecated", False)),
        experimental=bool(raw.get("experimental", False)),
        search_aliases=_unmarshal_string_list(raw.get("search_aliases")),
        pack=_derive_pack(str(raw.get("python_module") or "")),
    )


# ---------------------------------------------------------------------------
# Annotations — mirrors nodegraph/annotations.go
# ---------------------------------------------------------------------------


def parse_supported_nodes(data: bytes) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Parse supported_nodes.yaml → (node_pack, node_labels)."""
    try:
        import yaml

        cfg = yaml.safe_load(data)
    except Exception:
        return {}, {}
    if not isinstance(cfg, dict):
        return {}, {}
    node_pack: dict[str, str] = {}
    node_labels: dict[str, list[str]] = {}
    for pack in cfg.get("node_packs") or []:
        if not isinstance(pack, dict):
            continue
        pack_name = pack.get("name", "")
        for node_name, labels in (pack.get("node_labels") or {}).items():
            node_pack[node_name] = pack_name
            node_labels[node_name] = list(labels) if isinstance(labels, list) else []
    return node_pack, node_labels


def parse_disable_config(data: bytes) -> set[str]:
    """Parse cloud_disable_config.yaml → set of labels that disable nodes."""
    try:
        import yaml

        cfg = yaml.safe_load(data)
    except Exception:
        return set()
    if not isinstance(cfg, dict):
        return set()
    disable = cfg.get("disable_nodes") or {}
    labels: set[str] = set()
    for rule in disable.get("or") or []:
        if isinstance(rule, dict):
            for label, enabled in rule.items():
                if enabled:
                    labels.add(label)
    return labels


# ---------------------------------------------------------------------------
# Graph — mirrors nodegraph/graph.go
# ---------------------------------------------------------------------------


def _apply_annotation(
    m: Morphism,
    node_pack: dict[str, str],
    node_labels: dict[str, list[str]],
    disable_labels: set[str],
) -> None:
    if m.id in node_pack:
        m.pack = node_pack[m.id]
    if m.id in node_labels:
        m.labels = node_labels[m.id]
    m.cloud_disabled = any(label in disable_labels for label in m.labels)


def migrate_default_input(object_info: dict[str, Any]) -> dict[str, Any]:
    """Apply the frontend's ``defaultInput`` migration to an ``/object_info`` payload.

    Mirrors ``ComfyNodeDefImpl._migrateDefaultInput``: on a REQUIRED input
    ``defaultInput`` has no effect (the input stays a widget); on an OPTIONAL
    input it becomes ``forceInput`` (a link). The UI-to-API converter reads the
    migrated payload, so it agrees with the frontend on which inputs own a
    ``widgets_values`` slot.

    ``Graph.from_object_info`` does not apply it yet: an optional
    ``defaultInput`` input still counts in ``widget_order`` there, because
    dropping it changes the widget catalog shape the cloud agent's doc host
    pins for stored documents (the same hold as the NUMBER change reverted in
    #1302). Apply it there together with a doc host migration.

    Only classes that use ``defaultInput`` on an optional input are copied; the
    rest are shared with the input. Idempotent.
    """
    migrated: dict[str, Any] | None = None
    for class_name, schema in object_info.items():
        input_block = schema.get("input") if isinstance(schema, dict) else None
        optional = input_block.get("optional") if isinstance(input_block, dict) else None
        if not isinstance(optional, dict):
            continue
        names = [
            name
            for name, spec in optional.items()
            if isinstance(spec, (list, tuple))
            and len(spec) > 1
            and isinstance(spec[1], dict)
            and spec[1].get("defaultInput")
            and not spec[1].get("forceInput")
        ]
        if not names:
            continue
        new_optional = dict(optional)
        for name in names:
            spec = optional[name]
            new_optional[name] = [spec[0], {**spec[1], "forceInput": True}, *spec[2:]]
        if migrated is None:
            migrated = dict(object_info)
        migrated[class_name] = {**schema, "input": {**input_block, "optional": new_optional}}
    return object_info if migrated is None else migrated


class _LazyNodes(Mapping[str, Morphism]):
    """Class name -> ``Morphism`` over a raw ``/object_info`` payload, parsing
    each class on first access.

    A catalog holds thousands of classes and a command that reads a workflow
    touches a handful, so parsing them all up front dominated those commands.
    Iteration order, membership and length match the eager dict this replaces:
    insertion order of ``object_info``, entries whose value is not a JSON
    object skipped. Annotations are recorded and replayed in order on every
    class parsed later, so a lazily parsed class ends up exactly as it would
    have had it been parsed before ``annotate`` ran.

    ``values()`` and ``items()`` parse every class, so ``nodes widget-catalog``
    (via ``build_types``) still fails on a malformed class as the eager parse
    did. Callers rely on that to refuse a bad catalog at startup: a catalog
    builder must not stop iterating early or read only some keys.
    """

    __slots__ = ("_raw", "_parsed", "_annotations")

    def __init__(self, object_info: dict[str, Any]) -> None:
        self._raw: dict[str, dict] = {k: v for k, v in object_info.items() if isinstance(v, dict)}
        self._parsed: dict[str, Morphism] = {}
        self._annotations: list[tuple[dict[str, str], dict[str, list[str]], set[str]]] = []

    def _parse(self, name: str, raw: dict) -> Morphism:
        m = _parse_morphism(name, raw)
        _unconstrain_frontend_combos(m)
        for node_pack, node_labels, disable_labels in self._annotations:
            _apply_annotation(m, node_pack, node_labels, disable_labels)
        self._parsed[name] = m
        return m

    def __getitem__(self, name: str) -> Morphism:
        m = self._parsed.get(name)
        if m is not None:
            return m
        return self._parse(name, self._raw[name])

    def get(self, name: str, default: Any = None) -> Any:
        m = self._parsed.get(name)
        if m is not None:
            return m
        raw = self._raw.get(name)
        if raw is None:
            return default
        return self._parse(name, raw)

    def __contains__(self, name: object) -> bool:
        return name in self._raw

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw)

    def __len__(self) -> int:
        return len(self._raw)

    def add_annotation(
        self,
        node_pack: dict[str, str],
        node_labels: dict[str, list[str]],
        disable_labels: set[str],
    ) -> None:
        self._annotations.append((node_pack, node_labels, disable_labels))
        for m in self._parsed.values():
            _apply_annotation(m, node_pack, node_labels, disable_labels)


def _stamp_finding_class_types(findings: list[dict], workflow: dict[str, Any], catalog: Mapping[str, Any]) -> None:
    """Add ``class_type`` to every node-scoped finding whose node class is in the catalog.

    A caller grouping findings by node type (the agent's validate metrics) otherwise has
    to re-derive the class from ``node_id``, which for a converted UI workflow is a
    lowered ``outer:inner`` id it cannot resolve. Only catalog classes are stamped: an
    unknown or malformed class_type is model- or user-written text, so it is left out.
    A finding that already names a class keeps it.
    """
    for finding in findings:
        if not isinstance(finding, dict) or "class_type" in finding:
            continue
        node_id = finding.get("node_id")
        if not isinstance(node_id, str):
            continue
        node = workflow.get(node_id)
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        if isinstance(class_type, str) and class_type and class_type in catalog:
            finding["class_type"] = class_type


class Graph:
    """Indexed compatibility graph over ComfyUI node classes."""

    def __init__(self) -> None:
        # Classes are parsed on first lookup (see ``_LazyNodes``); the type
        # indexes below are built on first access, which parses every class.
        self._nodes: _LazyNodes = _LazyNodes({})
        self._type_index: tuple[dict[str, list[Morphism]], dict[str, list[Morphism]], set[str]] | None = None
        self._annotated = False
        # Lazily-computed closure of types obtainable without wiring anything in
        # (see ``free_types``). Invalidated implicitly: graphs are built once.
        self._free_types: frozenset[str] | None = None
        # The raw ``/object_info`` payload this graph was built from. Retained
        # verbatim so callers that also need to lower a UI-format workflow to
        # API format (``convert_ui_to_api``) can reuse it without a second fetch.
        self._raw: dict[str, Any] = {}

    @property
    def object_info(self) -> dict[str, Any]:
        """The raw ``/object_info`` dict this graph was built from (``{}`` if
        the graph was constructed without one).

        Read-only: this is the graph's live internal schema state, returned by
        reference to avoid copying a large payload. Callers (e.g. the validate
        command handing it to ``convert_ui_to_api``) must not mutate it.
        """
        return self._raw

    @classmethod
    def from_object_info(cls, object_info: dict[str, Any]) -> Graph:
        if not isinstance(object_info, dict):
            raise LoadError(
                "object_info must be a JSON object",
                details={"top_level_type": type(object_info).__name__},
            )
        g = cls()
        g._raw = object_info
        g._nodes = _LazyNodes(object_info)
        return g

    def _build_type_index(self) -> tuple[dict[str, list[Morphism]], dict[str, list[Morphism]], set[str]]:
        if self._type_index is None:
            producers: dict[str, list[Morphism]] = defaultdict(list)
            consumers: dict[str, list[Morphism]] = defaultdict(list)
            types: set[str] = set()
            for m in self._nodes.values():
                # A deprecated class stays addressable by name (show, validate,
                # edits on a graph that already holds it) but is never a
                # discovery answer: upstream/downstream/path/free-producer all
                # read these indexes.
                for t in m.output_types():
                    if not m.deprecated:
                        producers[t].append(m)
                    types.add(t)
                for t in m.input_link_types():
                    if not m.deprecated:
                        consumers[t].append(m)
                    types.add(t)
            # Sort indexes for deterministic output
            for t in producers:
                producers[t].sort(key=lambda m: m.id)
            for t in consumers:
                consumers[t].sort(key=lambda m: m.id)
            self._type_index = (producers, consumers, types)
        return self._type_index

    @property
    def _producers(self) -> dict[str, list[Morphism]]:
        return self._build_type_index()[0]

    @property
    def _consumers(self) -> dict[str, list[Morphism]]:
        return self._build_type_index()[1]

    @property
    def _types(self) -> set[str]:
        return self._build_type_index()[2]

    # -- Annotation --

    def annotate(
        self,
        supported_nodes_yaml: bytes | None = None,
        cloud_disable_yaml: bytes | None = None,
    ) -> None:
        from comfy_cli.cql import annotations_source

        node_pack, node_labels, disable_labels = annotations_source.parsed_annotations(
            supported_nodes_yaml, cloud_disable_yaml
        )

        self._nodes.add_annotation(node_pack, node_labels, disable_labels)
        self._annotated = True

    # -- Lookup --

    def node(self, name: str) -> Morphism | None:
        # A malformed workflow can supply an unhashable class_type (list/dict);
        # dict.get on an unhashable key raises TypeError, so screen it out here
        # rather than crash the reachability walk / lookups.
        if not isinstance(name, str):
            return None
        return self._nodes.get(name)

    def admit_combo_value(self, class_type: str, input_name: str, value: Any) -> bool:
        """Accept ``value`` as one more option of a COMBO input, in this Graph only.

        For a value the target runs although its catalog does not list it:
        Comfy Cloud's ``object_info`` lists Cloud's own models, never the ones a
        workspace uploaded (see :mod:`comfy_cli.cloud_own_models`). Returns
        whether the input exists and is a COMBO.
        """
        m = self.node(class_type)
        port = next((p for p in m.inputs if p.name == input_name), None) if m is not None else None
        if port is None or port.type != "COMBO":
            return False
        if value not in port.enum_values and value not in port.admitted_values:
            # Keep admitted uploads separate from enum_values so they never become
            # a fresh node's default or a normalization target for another value.
            port.admitted_values = [*port.admitted_values, value]
        return True

    def all_nodes(self) -> list[Morphism]:
        return sorted(self._nodes.values(), key=lambda m: m.id)

    def node_count(self) -> int:
        return len(self._nodes)

    # -- Traversal --

    def upstream(self, name: str) -> list[Morphism]:
        m = self._nodes.get(name)
        if m is None:
            return []
        seen: set[str] = set()
        result: list[Morphism] = []
        for t in m.input_link_types():
            for producer in self._producers.get(t, []):
                if producer.id != name and producer.id not in seen:
                    seen.add(producer.id)
                    result.append(producer)
        result.sort(key=lambda m: m.id)
        return result

    def downstream(self, name: str) -> list[Morphism]:
        m = self._nodes.get(name)
        if m is None:
            return []
        seen: set[str] = set()
        result: list[Morphism] = []
        for t in m.output_types():
            for consumer in self._consumers.get(t, []):
                if consumer.id != name and consumer.id not in seen:
                    seen.add(consumer.id)
                    result.append(consumer)
        result.sort(key=lambda m: m.id)
        return result

    def cloud_enabled_nodes(self) -> list[Morphism]:
        """All nodes that are enabled on Comfy Cloud."""
        return sorted([m for m in self._nodes.values() if not m.cloud_disabled], key=lambda m: m.id)

    def packs(self) -> list[str]:
        """All known pack names, sorted."""
        return sorted(set(m.pack for m in self._nodes.values() if m.pack))

    def free_types(self) -> frozenset[str]:
        """Types obtainable without wiring anything in — the fixpoint closure
        over nodes whose required link inputs are already satisfied (loaders,
        primitives, text-to-X API nodes, and whatever those unlock).

        The exact walker uses this to decide whether a step's *other* required
        inputs (a ``VAE`` for ``VAEDecode``, say) could be supplied by a support
        node. Support nodes are reported per path rather than routed through, so
        they never masquerade as steps on the requested path.
        """
        if self._free_types is None:
            free: set[str] = set()
            changed = True
            while changed:
                changed = False
                for m in self._nodes.values():
                    # Same rule as the producer index: a deprecated loader
                    # must not make its type look obtainable.
                    if m.deprecated or not m.can_apply(free):
                        continue
                    for t in m.output_types():
                        if t != "*" and t not in free:
                            free.add(t)
                            changed = True
            self._free_types = frozenset(free)
        return self._free_types

    @staticmethod
    def _is_direct_converter(node: Morphism, source: str, target: str) -> bool:
        """Prefer a converter fed by one required link over a generator or sink.

        A target input or source output can indicate passthrough. Count
        sockets individually because a two-video mixer needs a second link.
        """
        if node.is_api_node or node.is_output_node or not node.has_output(target):
            return False
        if node.has_input(target) or node.has_output(source):
            return False
        return [p.type for p in node.inputs if p.is_link and p.required] == [source]

    def search_paths(
        self,
        from_type: str,
        to_type: str,
        *,
        exact: bool = True,
        max_depth: int = 6,
        max_paths: int = 10,
        max_states: int = _MAX_PATH_SEARCH_STATES,
    ) -> dict:
        """Routed paths from ``from_type`` to ``to_type``, with honest bounds.

        Every step consumes the type the previous step produced — the first step
        consumes ``from_type`` — through a **declared link input of that type**,
        so a node that merely owns a widget *named* like the type (the COMBO
        ``model`` on the partner-API image nodes) is never routed through. Path
        length (the number of steps) is bounded by ``max_depth``.

        In ``exact`` mode a step is only taken when the node's other required
        link inputs are satisfiable — from types produced earlier on the path, or
        from a support node needing no wiring of its own (``free_types``). Those
        support inputs are reported per path under ``support`` instead of being
        spliced into ``steps``. Loose mode skips the satisfiability check and
        reports no support.

        Returns ``{"paths", "truncated", "truncated_by", "depth_limited",
        "collapsed", "not_searched", "not_searched_reason"}``:

        - ``not_searched`` — the walk declined the query outright and never ran,
          so the empty result is an abstention rather than an answer.
          ``not_searched_reason`` names the only shape that does this:
          ``"degenerate_bounds"`` (``max_depth`` or ``max_paths`` below 1, a
          bound no path can satisfy). A same-type query is *answered*, not
          declined — self-returning routes such as
          ``MODEL -> LoraLoaderModelOnly -> MODEL`` are real, and the no-op rule
          below exempts the terminal hop so they are found like any other.
        - ``truncated`` — the walk stopped early (``max_paths`` reached, or the
          internal state budget exhausted), so paths exist that are not listed.
        - ``depth_limited`` — the frontier was still expanding at ``max_depth``,
          so longer paths may exist beyond the requested bound.
        - ``collapsed`` — the walk reached some intermediate state by more than
          one route and explored it only once, so alternate chains through that
          state are not listed. Reachability is unaffected (the surviving route
          explores exactly the same continuations), which is why an **empty**
          result with all four flags false is a proof that no path exists —
          but a non-empty one is a sample of the routes, not the full set.

        A caller may only treat the listing as exhaustive when all four are
        false. Each errs toward true: hitting ``max_paths`` exactly is reported
        as truncated even when nothing further existed, and a revisited state is
        reported as collapsed even when its alternate route led nowhere.
        """
        result: dict = {
            "paths": [],
            "truncated": False,
            "truncated_by": None,
            "depth_limited": False,
            "collapsed": False,
            "not_searched": False,
            "not_searched_reason": None,
        }
        # The one query shape the walk declines outright. The empty result it
        # yields is an abstention, not a proof, so it has to say so — otherwise
        # it reads as "no route exists" with every limit flag reassuringly false.
        if max_depth < 1 or max_paths < 1:
            result["not_searched"] = True
            result["not_searched_reason"] = "degenerate_bounds"
            return result

        free = self.free_types() if exact else frozenset()
        paths: list[dict] = result["paths"]
        # state: (current_type, types produced by the path so far, steps[])
        queue: list[tuple[str, frozenset[str], list[dict]]] = [(from_type, frozenset(), [])]
        visited: set[tuple[str, frozenset[str]]] = {(from_type, frozenset())}
        states = 0

        while queue and len(paths) < max_paths:
            next_queue: list[tuple[str, frozenset[str], list[dict]]] = []
            for cur_type, produced, steps in queue:
                consumers = self._consumers.get(cur_type, [])
                if len(steps) >= max_depth:
                    if consumers:
                        result["depth_limited"] = True
                    continue
                if exact and not steps and from_type != to_type and to_type != "*":
                    # Rank before max_paths can discard a direct conversion.
                    # Keep ID order on ties and leave the shared index intact.
                    consumers = sorted(consumers, key=lambda m: not self._is_direct_converter(m, from_type, to_type))
                available = free | produced | {from_type}
                for consumer in consumers:
                    if exact and not consumer.can_apply(available):
                        continue
                    outs = [t for t in consumer.output_types() if t != "*"]
                    # Loose mode ignores availability, so keeping ``produced``
                    # empty there collapses the visited key back to the type
                    # alone — the pruning loose path-finding has always used.
                    new_produced = produced | frozenset(outs) if exact else produced
                    for out_t in outs:
                        # A step that hands back the type it consumed is a no-op
                        # hop — except when that type is the target, where it is
                        # the terminal step and the only one that can answer the
                        # query (``MODEL -> LoraLoaderModelOnly -> MODEL``). The
                        # exemption is confined to same-type queries: any state
                        # whose output matched ``to_type`` was recorded as a
                        # completed path and never queued, so ``cur_type ==
                        # to_type`` can only hold for the initial frontier item,
                        # i.e. exactly when ``from_type == to_type``.
                        if out_t == cur_type and out_t != to_type:
                            continue
                        step = {"node": consumer.id, "input_type": cur_type, "output_type": out_t}
                        new_steps = steps + [step]
                        if out_t == to_type:
                            paths.append(self._path_record(from_type, to_type, new_steps, free if exact else None))
                            if len(paths) >= max_paths:
                                result["truncated"] = True
                                result["truncated_by"] = "max_paths"
                                return result
                            continue
                        key = (out_t, new_produced)
                        if key in visited:
                            # A second route into a state already queued. Its
                            # continuations are covered by the first one, so
                            # dropping it costs no reachability — but the chains
                            # it would have printed are lost, so the listing can
                            # no longer be called complete.
                            result["collapsed"] = True
                            continue
                        if states >= max_states:
                            result["truncated"] = True
                            result["truncated_by"] = "max_states"
                            return result
                        states += 1
                        visited.add(key)
                        next_queue.append((out_t, new_produced, new_steps))
            queue = next_queue
        return result

    def find_paths(
        self,
        from_type: str,
        to_type: str,
        *,
        max_depth: int = 4,
        max_paths: int = 10,
    ) -> list[dict]:
        """Loose (routing-only) paths — see ``search_paths``."""
        return self.search_paths(from_type, to_type, exact=False, max_depth=max_depth, max_paths=max_paths)["paths"]

    def exact_paths(
        self,
        from_type: str,
        to_type: str,
        *,
        max_depth: int = 6,
        max_paths: int = 10,
    ) -> list[dict]:
        """Satisfiability-aware paths — see ``search_paths``."""
        return self.search_paths(from_type, to_type, exact=True, max_depth=max_depth, max_paths=max_paths)["paths"]

    def _path_record(self, from_type: str, to_type: str, steps: list[dict], free: frozenset[str] | None) -> dict:
        record = {"from": from_type, "to": to_type, "steps": steps}
        if free is not None:
            record["support"] = self._support_for(from_type, steps, free)
        return record

    def _support_for(self, from_type: str, steps: list[dict], free: frozenset[str]) -> list[dict]:
        """Required link inputs a routed path needs *besides* the routed type,
        each with a node that can supply it without wiring of its own."""
        available: set[str] = {from_type}
        support: list[dict] = []
        seen: set[str] = set()
        for step in steps:
            m = self._nodes.get(step["node"])
            if m is None:
                continue
            for t in m.required_link_types():
                if t in available or t in seen:
                    continue
                seen.add(t)
                support.append({"type": t, "node": self._free_producer(t, free)})
            available.update(m.output_types())
        return support

    def _free_producer(self, type_id: str, free: frozenset[str]) -> str | None:
        """A node producing ``type_id`` that needs no incoming links, preferring
        one with no link inputs at all. ``None`` when the type can only be
        obtained by wiring something up first."""
        if type_id not in free:
            return None
        producers = self._producers.get(type_id, [])
        for m in producers:
            if not m.required_link_types():
                return m.id
        for m in producers:
            if m.can_apply(free):
                return m.id
        return None

    # -- Browse --

    def list_types(self) -> list[str]:
        return sorted(self._types)

    def category_tree(self) -> dict:
        """Build a hierarchical category tree with node counts."""
        counts: dict[str, int] = defaultdict(int)
        for m in self._nodes.values():
            if m.category:
                counts[m.category] += 1

        root: dict[str, Any] = {"FullPath": "", "Count": 0, "Children": {}}
        for path, count in sorted(counts.items()):
            parts = path.split("/")
            node = root
            for i, part in enumerate(parts):
                full = "/".join(parts[: i + 1])
                if part not in node["Children"]:
                    node["Children"][part] = {"FullPath": full, "Count": 0, "Children": {}}
                child = node["Children"][part]
                child["Count"] += count
                node = child
        return {"Root": root}

    # -- Widget order --

    def widget_order(self, class_name: str) -> list[str]:
        """Value-independent widget order. A dynamic combo contributes only its
        selector slot; use ``widget_order_for_node`` when the node's current
        ``widgets_values`` are available so the selected option's sub-inputs
        expand into their real positions."""
        m = self._nodes.get(class_name)
        if m is None:
            return []
        order: list[str] = []
        buttons = load_3d_button_slots(m)
        for p in m.inputs:
            if p.is_link:
                continue
            if buttons and p.type == "LOAD_3D":
                order.extend(name for name, _value in buttons)
            order.append(p.name)
            if _has_control_after_generate_slot(p):
                order.append("control_after_generate")
        order.extend(frontend_extra_widget_names(m))
        return order

    def widget_order_default(self, class_name: str) -> list[str]:
        """Static order with every dynamic combo expanded at its declared default.

        :meth:`widget_order` is deliberately value-independent — a combo
        contributes only its selector, because which sub-inputs exist depends on
        the node's current selection. A CATALOG has no node and no selection, but
        its consumers still need the sub-input names in order to address them
        (``set-widget <id>.model.resolution``). So the catalog publishes the order
        a FRESH node would have: the schema default when declared, otherwise
        the first key — the same option ``add_node`` materializes via
        :meth:`widget_defaults`.
        """
        m = self._nodes.get(class_name)
        if m is None:
            return []
        return [e.name for e in _expand_widget_entries(m, [], first_key=True)]

    def widget_order_for_node(
        self,
        class_name: str,
        widgets_values: list[Any] | None,
        saved_widget_names: list[str] | None = None,
    ) -> list[str]:
        """Value-aware widget order: like ``widget_order`` but at each dynamic
        combo the current selector (read from its positional slot) picks an
        option whose widget-like sub-inputs are expanded in place as
        ``<name>.<sub>`` — matching how the frontend inlines the selected
        option's sub-values into the flat positional ``widgets_values``."""
        m = self._nodes.get(class_name)
        if m is None:
            return []
        defaults = widgets_values is None and any(p.is_dynamic_group for p in m.inputs)
        return [
            e.name
            for e in _expand_widget_entries(
                m, widgets_values or [], first_key=defaults, saved_widget_names=saved_widget_names
            )
        ]

    def editable_widget_names(
        self,
        class_name: str,
        widgets_values: list[Any] | None = None,
        saved_widget_names: list[str] | None = None,
    ) -> list[str]:
        """The subset of :meth:`widget_order_for_node` a write may target —
        schema-backed slots only, i.e. what ``comfy workflow slots`` advertises."""
        m = self._nodes.get(class_name)
        if m is None:
            return []
        defaults = widgets_values is None and any(p.is_dynamic_group for p in m.inputs)
        return _editable_widget_names(
            _expand_widget_entries(m, widgets_values or [], first_key=defaults, saved_widget_names=saved_widget_names)
        )

    def frontend_injected_widget_names(self, class_name: str) -> list[str]:
        """Names in the widget order that the frontend injects with no schema
        port (``upload``, ``audioUI``, ``PREVIEW_3D`` ``image``). They own a
        positional slot but are never an edit target."""
        m = self._nodes.get(class_name)
        if m is None:
            return []
        return frontend_extra_widget_names(m)

    def dynamic_combo_options(self, class_name: str) -> dict[str, dict[str, Any]]:
        """Every dynamic-combo selector of ``class_name`` with EVERY option's slots.

        ``{selector: {"default": <declared default or first key>, "options": {key: {"widgets": [...],
        "defaults": {...}}}}}`` — per option, the DIRECT widget slots it inserts
        after its selector, in positional order (the same walk as
        :func:`_expand_widget_entries`: link-only sub-inputs own no slot, a
        control-flagged one is followed by its ``control_after_generate``
        marker), with the value a fresh selection seeds each with. A nested
        selector is listed under its own full dotted name, so expanding the map
        from ``widget_order`` reproduces :meth:`widget_order_for_node` for any
        selection. This is what lets a consumer holding only the catalog (the
        doc host's applier) handle a selection other than the first.
        """
        m = self._nodes.get(class_name)
        if m is None:
            return {}
        out: dict[str, dict[str, Any]] = {}

        def describe(port: Port, name: str, depth: int) -> None:
            if depth >= _MAX_DYNAMIC_COMBO_DEPTH or name in out:
                return
            keys = [o.get("key") for o in port.dynamic_options if o.get("key") is not None]
            options: dict[str, Any] = {}
            for key in keys:
                widgets: list[str] = []
                defaults: dict[str, Any] = {}
                for sub in _dynamic_combo_sub_ports(port.dynamic_options, key, name):
                    if sub.is_link:
                        continue
                    widgets.append(sub.name)
                    defaults[sub.name] = _widget_default(sub)
                    if sub.dynamic_options and _is_dynamic_combo_type(sub.type):
                        describe(sub, sub.name, depth + 1)
                    elif _has_control_after_generate_slot(sub):
                        widgets.append("control_after_generate")
                        defaults["control_after_generate"] = "fixed"
                options[str(key)] = {"widgets": widgets, "defaults": defaults}
            default = _widget_default(port)
            out[name] = {"default": str(default) if default is not None else None, "options": options}

        for p in m.inputs:
            if not p.is_link and p.dynamic_options and _is_dynamic_combo_type(p.type):
                describe(p, p.name, 0)
        return out

    def dynamic_sub_widget_options(
        self, class_name: str, widget: str, widgets_values: list[Any] | None = None
    ) -> tuple[str, list[str]] | None:
        """``(selector, [option keys])`` when ``widget`` is a dynamic-combo
        sub-widget that only SOME of the selector's options reveal, else ``None``.

        ``MinimaxHailuo03TextToVideoNode`` + ``model.prompt_expansion_mode`` →
        ``("model", ["MiniMax H3 Max", "MiniMax H3 Max Turbo"])``: the default
        ``MiniMax H3`` has no such widget, so a write to it on a node still on
        that option must say which option to select first. A widget every
        option reveals (or none) returns ``None``.
        """
        m = self._nodes.get(class_name)
        if m is None:
            return None
        if widgets_values is None:
            combos = self.dynamic_combo_options(class_name)
        else:
            combos = {}
            for entry in _expand_widget_entries(m, widgets_values):
                port = entry.port
                if port is None or not port.dynamic_options or not _is_dynamic_combo_type(port.type):
                    continue
                options: list[tuple[Any, dict[str, Any]]] = []
                for option in port.dynamic_options:
                    key = option.get("key")
                    if key is None:
                        continue
                    sub_ports = _dynamic_combo_sub_ports(port.dynamic_options, key, entry.name)
                    widgets = [sub_port.name for sub_port in sub_ports if not sub_port.is_link]
                    if any(
                        _has_control_after_generate_slot(sub_port) for sub_port in sub_ports if not sub_port.is_link
                    ):
                        widgets.append("control_after_generate")
                    options.append((key, {"widgets": widgets}))
                combos[entry.name] = {"options": options}
        for selector, spec in combos.items():
            options = spec.get("options") or {}
            option_items = options.items() if isinstance(options, dict) else options
            keys = [key for key, opt in option_items if widget in (opt.get("widgets") or [])]
            if keys and len(keys) < len(options):
                return selector, keys
        return None

    def widget_default_for_node(self, class_name: str, widget: str, widgets_values: list[Any] | None = None) -> Any:
        """Schema default for ``widget`` in the node's active dynamic layout.

        Unlike :meth:`widget_defaults`, this follows the outer selections in
        ``widgets_values`` before locating a nested selector, so a truncated
        node does not borrow the same-named selector default from the first
        outer option.
        """
        m = self._nodes.get(class_name)
        if m is None:
            return None
        for entry in _expand_widget_entries(m, widgets_values or []):
            if entry.name == widget and entry.port is not None:
                if entry.port.dynamic_options and _is_dynamic_combo_type(entry.port.type):
                    return _widget_default(entry.port) if entry.port.options.default is not None else None
                return _widget_default(entry.port)
        return None

    def widget_defaults(self, class_name: str) -> dict[str, Any]:
        """Default value per widget-order name — including dynamic-combo selectors
        (declared default or first key), their sub-widgets, and control_after_generate. Used by
        ``add-node`` so a fresh node is runtime-valid, aligned with the converter."""
        m = self._nodes.get(class_name)
        if m is None:
            return {}
        out: dict[str, Any] = {}
        # Same walk as ``widget_order_default`` (declared default or first key
        # at every dynamic combo, link-only sub-inputs skipped), so the two can never disagree
        # about which names own a slot.
        button_values = dict(load_3d_button_slots(m))
        for entry in _expand_widget_entries(m, [], first_key=True):
            if entry.port is None:
                if entry.name == "control_after_generate":
                    out[entry.name] = "fixed"
                elif entry.name in button_values:
                    # A LOAD_3D button DOES serialize (its own value) and sits
                    # before the viewport slot, so a fresh node must write it
                    # or every later value lands one slot early.
                    out[entry.name] = button_values[entry.name]
                # Frontend-injected marker slots (``upload``, ``audioUI``) are
                # trailing and ``serialize: false`` on current frontends: no
                # default, no value.
                continue
            out[entry.name] = _widget_default(entry.port)
        # Frontend-injected slots: the ``upload``/``audioUI`` buttons are
        # ``serialize: false`` on current frontends — no default, no value, so
        # a fresh node ends before them (``_build_node`` drops trailing names
        # with no default). The injected PREVIEW_3D ``image`` (SaveGLB /
        # Preview3D) IS a DOM widget the frontend serializes as ``""`` — the
        # captured shape is ``["mesh/ComfyUI", ""]`` — so it gets the same
        # default a declared PREVIEW_3D port gets.
        if m.id in _PREVIEW_3D_CLASSES and "image" not in out and "image" in frontend_extra_widget_names(m):
            out["image"] = _FRONTEND_DOM_WIDGET_DEFAULTS["PREVIEW_3D"]
        return out

    def autogrow_groups(self, class_name: str, widgets_values: list[Any] | None) -> list[Port]:
        """Every ``COMFY_AUTOGROW_V3`` group a node of ``class_name`` exposes
        for its CURRENT selection, in declaration order: top-level groups
        (``BatchImagesNode.images``) and those nested under the option each
        dynamic combo currently selects, named the way the frontend names
        them — dotted under the combo (``model.reference_images``).

        ``widgets_values`` supplies the selectors (read positionally, exactly
        as ``widget_order_for_node`` does), so a node switched to an option
        without the group stops exposing it. Unknown class → ``[]``.
        """
        m = self._nodes.get(class_name)
        if m is None:
            return []
        sub_links: list[Port] = []
        _expand_widget_entries(m, widgets_values or [], sub_links=sub_links)
        top = [p for p in m.inputs if p.is_autogrow]
        nested = [p for p in sub_links if p.is_autogrow]
        return top + nested

    # -- Validation --

    def validate_workflow(self, workflow: dict[str, Any]) -> dict[str, Any]:
        """Validate an API-format workflow. Returns {valid, errors, warnings}."""
        errors: list[dict] = []
        warnings: list[dict] = []
        all_names = list(self._nodes.keys())
        # No-outputs check: the server rejects any prompt with zero output nodes
        # (execution.py:1155-1162, prompt_no_outputs). Track whether any
        # recognized node is an output node.
        has_output_node = False
        # Server parity: ComfyUI's validate_prompt only validates output nodes
        # and their transitive input ancestors — any node not reachable from an
        # output is pruned and never validated (execution.py). Restrict the
        # promoted hard checks (required-input presence, autogrow-required,
        # below_min/above_max ranges, and edge type mismatches) to that
        # reachable set, so a disconnected/incomplete node the server would
        # silently drop isn't hard-rejected here. Shape/enum checks are left
        # as-is (pre-existing behavior, out of scope).
        reachable = _output_reachable_node_ids(workflow, self)

        for node_id, node_data in workflow.items():
            # `_meta` is the compose/run provenance block (schema/blueprint/items),
            # stripped before submit — not a node and not a mistake. `comfy workflow compose`
            # adds it itself, so warning here is self-inflicted noise.
            if node_id == "_meta":
                continue
            if not isinstance(node_data, dict):
                warnings.append(
                    {
                        "node_id": node_id,
                        "field": node_id,
                        "code": "non_node_key",
                        "message": f"key {node_id!r} is not a workflow node (expected a dict with class_type)",
                    }
                )
                continue
            class_type = node_data.get("class_type", "")
            # A non-string class_type (list/dict from malformed JSON) is unhashable
            # and would crash the self._nodes.get(class_type) lookup below; treat it
            # as absent so it flows to the structured non_node_key path instead.
            if not isinstance(class_type, str):
                class_type = ""
            if not class_type:
                # The server answers `missing_node_type` for this node itself
                # ("Node has no class_type"). Reporting it as a warning and then
                # hard-failing whoever links to it (dangling_edge) sent the
                # reader to the wrong node. Advisory on a node no output
                # reaches, which the server prunes without looking.
                # Not gated on reachability, unlike required-presence and the
                # range checks: the server reads class_type while it BUILDS the
                # graph, so it answers `missing_node_type` ("Node 'ID #9' has no
                # class_type") even for a node no output reaches. Verified
                # against a live server on both an orphan and a wired node.
                errors.append(
                    {
                        "node_id": node_id,
                        "field": node_id,
                        "code": "missing_class_type",
                        "message": f"node {node_id!r} has no class_type — the server will reject this workflow",
                        "hint": 'give it a class_type, e.g. {"class_type": "PreviewImage", "inputs": {…}}',
                    }
                )
                continue

            m = self._nodes.get(class_type)
            if m is None:
                close = difflib.get_close_matches(class_type, all_names, n=3, cutoff=0.6)
                errors.append(
                    {
                        "node_id": node_id,
                        "code": "unknown_class_type",
                        "message": f"class_type {class_type!r} not found in object_info",
                        "hint": f"did you mean: {', '.join(close)}?"
                        if close
                        else "run `comfy nodes search <name>` to find available classes",
                        "suggestions": close,
                    }
                )
                continue

            if m.is_output_node:
                has_output_node = True

            port_by_name = {p.name: p for p in m.inputs}
            # V3 autogrow inputs are declared once (e.g. `images`) but wired as
            # slot keys (`images.image0`, `images.image1`, …), so their
            # slot-count check (`_check_autogrow_required`) counts those keys
            # rather than looking for the base name.
            autogrow_ports = {p.name: p for p in m.inputs if p.is_autogrow}
            node_inputs = node_data.get("inputs")
            # A truthy non-dict `inputs` (e.g. a string/list from malformed JSON)
            # sails through `or {}` and crashes `.items()`; treat it as empty so
            # required-input checks flag the absence instead of raising.
            if not isinstance(node_inputs, dict):
                node_inputs = {}
            # Dynamic combos are checked up front so the generic loop below can
            # exempt STALE dynamic sub-keys (left over from a previous
            # selection): the server ignores unknown sub-keys, so a hard edge
            # check on one would false-error; the unknown_input warning from
            # _check_dynamic_combos already covers it. Sub-keys under an
            # unresolved selection keep the old generic checks.
            dyn_port_names = {p.name for p in m.inputs if p.is_dynamic_combo}
            dyn_errors, dyn_warnings, dyn_valid_keys, dyn_unresolved, dyn_slot_ports = _check_dynamic_combos(
                node_id, class_type, m, node_inputs, range_is_error=node_id in reachable
            )
            group_errors: list[dict] = []
            group_warnings: list[dict] = []
            for group in (p for p in m.inputs if p.is_dynamic_group):
                e, w, _ = _check_dynamic_group(
                    node_id, class_type, group, node_inputs, range_is_error=node_id in reachable
                )
                group_errors.extend(e)
                group_warnings.extend(w)
            # Autogrow slot keys (`images.image0`, `model.images.image_1`, …)
            # are absent from `port_by_name` — object_info declares the GROUP,
            # never its grown slots — so the per-input loop below had no type to
            # check them against: a link-valued slot skipped the
            # `edge_type_mismatch` comparison and a plain value fell out at
            # `if port is None: continue`, before any shape or catalog check.
            # An INT wired into an IMAGE slot validated clean here and was then
            # hard-rejected by the server as `return_type_mismatch`. Synthesize
            # one Port per present, template-declared slot key from the group's
            # own template input so those keys route through exactly the same
            # branches as any other input.
            slot_ports: dict[str, Port] = {}
            for base, agp in autogrow_ports.items():
                matched = {k for k in node_inputs if k.startswith(f"{base}.")}
                # Only the keys the group actually grows: `images.bogus` is not
                # an input of the node, so it gets no synthesized diagnostic.
                # Where the catalog names no slots there is nothing to filter
                # against and the historical prefix match stands.
                declared = agp.autogrow_declared_slot_keys(matched)
                # Only synthesize ports for keys the catalog actually names.
                # When there is no naming template (`declared is None`), a
                # prefix match would invent a type for typos (`images.bogus`)
                # and invert "don't reject what you cannot read".
                if declared is not None:
                    slot_ports.update(_autogrow_slot_ports(base, agp, declared))
            # Nested groups are typed by the dynamic-combo walk, which is the
            # only pass that knows which option expanded them.
            slot_ports.update(dyn_slot_ports)
            for input_name, value in node_inputs.items():
                if input_name in port_by_name and port_by_name[input_name].is_dynamic_group:
                    continue
                if (
                    "." in input_name
                    and input_name.split(".", 1)[0] in dyn_port_names
                    and input_name not in dyn_valid_keys
                    and not any(input_name.startswith(prefix) for prefix in dyn_unresolved)
                ):
                    continue
                if input_name in autogrow_ports and isinstance(value, list) and len(value) == 2:
                    port = autogrow_ports[input_name]
                    errors.append(
                        {
                            "node_id": node_id,
                            "field": input_name,
                            "code": "autogrow_bare_input",
                            "message": (
                                f"input {input_name!r} is an autogrow input ({port.type}) and cannot be "
                                f"wired as a single connection — the server expects one slot key per "
                                f"connection"
                            ),
                            "hint": f"wire one key per connection: {port.autogrow_slot_example()} "
                            f'(e.g. "{input_name}.{input_name[:-1] if input_name.endswith("s") else input_name}0": '
                            f"[{value[0]!r}, {value[1]!r}])",
                        }
                    )
                    continue

                # Declared = the node's schema knows this key. A dotted key
                # only counts when it RESOLVES to a slot the current schema and
                # selections actually declare (an autogrow slot
                # `images.image0`, a combo sub-input `model.images.image0`).
                # Only an autogrow group or a dynamic combo takes dotted keys.
                # Accepting any dotted suffix whose first segment names a port
                # made `images.extra` on a plain IMAGE input look declared, and
                # a malformed link under that decoy hard-failed a prompt the
                # server runs — it ignores every key a node does not declare.
                declared_input = _node_declares_input(port_by_name, input_name, node_inputs)

                # The server validates only output-reachable nodes and prunes
                # the rest, so a structural break on a pruned node does not stop
                # the prompt: it is accepted and runs. Same gate the required,
                # range and edge-type checks above already use.
                def _structural(finding: dict, _node_id: str = node_id, _declared: bool = declared_input) -> None:
                    # The server reads the inputs a node DECLARES and ignores
                    # any other key, so junk under an unknown name cannot fail
                    # a prompt (verified live). The unknown_input warning
                    # already reports the key itself.
                    (errors if _node_id in reachable and _declared else warnings).append(finding)

                # A list value is a link or it is nothing: the server accepts
                # only `[node_id, slot_index]` and answers `bad_linked_input`,
                # "must be a length-2 list", for every other list. Treating a
                # wrong-length list as an opaque literal let `["1"]` validate.
                if isinstance(value, list) and len(value) != 2:
                    _structural(
                        {
                            "node_id": node_id,
                            "field": input_name,
                            "code": "bad_link_shape",
                            "message": (
                                f"input {input_name!r} is a {len(value)}-element list; a link must be "
                                f"[node_id, output_index]"
                            ),
                            "hint": 'wire it as ["<source node id>", <output index>], or give a literal value',
                        }
                    )
                    continue
                # Link references: [source_node_id, output_index]
                if isinstance(value, list) and len(value) == 2:
                    # Prompt keys are strings, so a numeric source id is a node
                    # the server cannot look up: `prompt[1]` raises KeyError and
                    # the submit 400s. str() here resolved it and validated clean.
                    if not isinstance(value[0], str):
                        _structural(
                            {
                                "node_id": node_id,
                                "field": input_name,
                                "code": "bad_link_shape",
                                "message": (
                                    f"input {input_name!r} references node id {value[0]!r} "
                                    f"({type(value[0]).__name__}); node ids are strings"
                                ),
                                "hint": f'use ["{value[0]}", {value[1]!r}]',
                            }
                        )
                        continue
                    src_id = str(value[0])
                    # The index must be an int. Folding a wrong-typed one into
                    # the range check reported "index 0 out of range" for
                    # `["1", "0"]` — nonsense on a node whose only valid index
                    # IS 0. The server calls it a type error too (TypeError:
                    # tuple indices must be integers).
                    if not isinstance(value[1], int) or isinstance(value[1], bool):
                        _structural(
                            {
                                "node_id": node_id,
                                "field": input_name,
                                "code": "output_index_not_an_integer",
                                "message": (
                                    f"input {input_name!r} has output index {value[1]!r} "
                                    f"({type(value[1]).__name__}); it must be an integer"
                                ),
                                "hint": f'use ["{src_id}", 0] for the first output',
                            }
                        )
                        continue
                    out_idx = value[1]

                    # (i) source node exists in workflow
                    src_data = workflow.get(src_id)
                    if isinstance(src_data, dict) and not src_data.get("class_type"):
                        # It exists; it is malformed, and its own
                        # missing_class_type error says so. Calling it "does
                        # not exist" here sent the reader to this node instead.
                        continue
                    if not isinstance(src_data, dict):
                        _structural(
                            {
                                "node_id": node_id,
                                "field": input_name,
                                "code": "dangling_edge",
                                "message": f"input {input_name!r} references node {src_id!r} which does not exist",
                                "hint": f"add node {src_id!r} to the workflow, or rewire this input to an existing node",
                            }
                        )
                        continue

                    src_class = src_data["class_type"]
                    # Route through the guarded lookup: a referenced node with an
                    # unhashable class_type (malformed JSON) would otherwise crash
                    # the dict.get here.
                    src_m = self.node(src_class)
                    if src_m is None:
                        # Source class_type already flagged by the outer loop
                        continue

                    # (ii) output index in range
                    if out_idx is None or out_idx < 0 or out_idx >= len(src_m.outputs):
                        valid_indices = ", ".join(f"[{i}]={p.type}" for i, p in enumerate(src_m.outputs))
                        _structural(
                            {
                                "node_id": node_id,
                                "field": input_name,
                                "code": "output_index_out_of_range",
                                "message": (
                                    f"input {input_name!r} references {src_class}[{value[1]}] "
                                    f"but {src_class} has {len(src_m.outputs)} output(s)"
                                ),
                                "hint": f"valid indices for {src_class}: {valid_indices}",
                            }
                        )
                        continue

                    # (iii) type compatibility — a hard error on a node the
                    # server will actually run, advisory on one it prunes.
                    #
                    # The server hard-rejects a type-mismatched link
                    # (`return_type_mismatch`, "Return type mismatch between
                    # linked nodes" — execution.py's validate_inputs), so
                    # reporting it as a warning produced an `ok:true,
                    # valid:true` envelope for a graph that cannot run: a
                    # downstream agent reads it as runnable, submits, and dies
                    # server-side, wasting a submit and a run slot.
                    #
                    # Gated on output-reachability exactly like
                    # required_input_missing / below_min / above_max: the server
                    # prunes nodes not reachable from an output and never
                    # validates them, so on a pruned node the mismatch stays an
                    # advisory warning rather than hard-rejecting a prompt the
                    # server would happily run.
                    #
                    # KNOWN over-rejection risk, accepted deliberately: the
                    # server SKIPS this check entirely when the destination
                    # node's VALIDATE_INPUTS declares an `input_types` argument
                    # (`'input_types' not in validate_function_inputs`), and
                    # object_info does not expose that signature — we cannot
                    # tell such a node apart from any other. Mitigation is to
                    # keep the permissive side permissive:
                    # `_edge_types_compatible` is strictly MORE permissive than
                    # the server's `validate_node_input` (same comma-separated
                    # union set-intersection, plus COMFY_MATCHTYPE wildcards and
                    # a case-insensitive compare), so only an exact
                    # known-type/empty-intersection mismatch is ever promoted —
                    # a wildcard, a union overlap, or a blank/unknown type on
                    # either end still yields no finding at all.
                    port = port_by_name.get(input_name) or slot_ports.get(input_name)
                    if port is None:
                        # Autogrow suffixes — top-level or nested under a
                        # dynamic combo — are typed only via slot_ports, so a
                        # key the template never declared (`images.bogus`,
                        # `model.images.bogus`) gets no synthesized type. Other
                        # dotted keys (combo sub-inputs) still resolve here.
                        port = _dotted_slot_port(port_by_name, input_name, node_inputs, autogrow_slots=False)
                    if port is not None:
                        src_type = src_m.outputs[out_idx].type
                        dst_type = port.type
                        if not _edge_types_compatible(src_type, dst_type):
                            # Find the correct index for the expected type
                            correct = [
                                f"[{i}]"
                                for i, p in enumerate(src_m.outputs)
                                if _edge_types_compatible(p.type, dst_type)
                            ]
                            hint = (
                                f"use {src_class}{correct[0]} instead"
                                if correct
                                else f"run `comfy nodes ls --produces {dst_type}` to find a source"
                            )
                            finding = {
                                "node_id": node_id,
                                "field": input_name,
                                "code": "edge_type_mismatch",
                                "message": (
                                    f"input {input_name!r} expects {dst_type} but "
                                    f"{src_class}[{out_idx}] produces {src_type}"
                                ),
                                "hint": hint,
                            }
                            # A dynamic-combo selector (COMFY_DYNAMICCOMBO_V3)
                            # is a widget port whose concrete option — and the
                            # sub-inputs it contributes — resolve at execution
                            # time, which is why the expansion checks skip a
                            # wired one. Its declared type is not what the
                            # server ends up comparing, so it stays on the
                            # permissive side of the promotion and keeps the
                            # advisory warning it has always emitted.
                            promote = (
                                node_id in reachable
                                and not _is_dynamic_combo_type(src_type)
                                and not _is_dynamic_combo_type(dst_type)
                            )
                            if promote:
                                errors.append(finding)
                            else:
                                warnings.append(finding)
                    continue

                port = port_by_name.get(input_name) or slot_ports.get(input_name)
                # A dotted key (`videos.video1`, `model.mask`) has no port of its
                # own; it is checked for a literal against the slot or sub-input
                # it resolves to, and every other check below is its group's.
                # Do not promote _dotted_slot_port into `port`: combo sub-inputs
                # are already shape/catalog-checked in the combo walk, and
                # undeclared autogrow suffixes must not gain a synthesized type.
                if port is not None:
                    link_port = port
                else:
                    link_port = _dotted_slot_port(port_by_name, input_name, node_inputs, autogrow_slots=False)
                # A literal on a socket that only carries a node's output. The
                # server does not type-check custom types (only INT/FLOAT/
                # STRING/BOOLEAN/COMBO), so it hands the string to the node,
                # which crashes: VHS_LoadVideo got `meta_batch: "None"` and
                # died on `meta_batch.inputs` 117 times in 30 days.
                if link_port is not None and link_port.is_link and not _literal_expected(link_port, value):
                    finding = {
                        "node_id": node_id,
                        "field": input_name,
                        "code": "literal_on_link_input",
                        "message": (
                            f"input {input_name!r} is a {link_port.type} connection but holds the literal {value!r} "
                            f"— the node receives a raw value where it expects a {link_port.type} object"
                        ),
                        "hint": (
                            f"wire a node that outputs {link_port.type} into {input_name!r}, or remove the value "
                            f"(`comfy nodes ls --produces {link_port.type}` to find a source)"
                        ),
                    }
                    (errors if node_id in reachable else warnings).append(finding)
                    continue
                if port is None:
                    continue
                capture_kind = _FRONTEND_CAPTURE_INPUTS.get((class_type, input_name))
                capture_missing = (
                    capture_kind == "image_bundle" and (not isinstance(value, dict) or "image" not in value)
                ) or (capture_kind == "filename" and (not isinstance(value, str) or not value.strip()))
                if capture_missing:
                    capture_description = (
                        "browser viewport capture ({image, mask, normal, …})"
                        if capture_kind == "image_bundle"
                        else "filename uploaded by the browser capture widget"
                    )
                    finding = {
                        "node_id": node_id,
                        "field": input_name,
                        "code": "frontend_capture_required",
                        "message": (
                            f"{class_type}.{input_name} is the {capture_description} "
                            f"that only the ComfyUI frontend produces at queue time; {value!r} makes the node crash "
                            f"on the server"
                        ),
                        "hint": (
                            "this node cannot run from a headless (CLI/agent) submit — load the model with a node "
                            "that takes a file instead, or queue it from the ComfyUI canvas"
                        ),
                    }
                    (errors if node_id in reachable else warnings).append(finding)
                    continue
                # Shape check (hard error, or a warning when the server converts
                # the value), then catalog checks (enum membership, etc.). Range
                # violations are a hard reject only on a node the server will
                # actually run; on a pruned (output-unreachable) node they stay
                # advisory warnings.
                cat_errors, cat_warnings = _validate_literal_value(
                    node_id, class_type, input_name, port, value, range_is_error=node_id in reachable
                )
                errors.extend(cat_errors)
                warnings.extend(cat_warnings)

            # dyn_warnings are advisory (stray-dotted-key / catalog-membership
            # notices), the same class as the ungated shape/catalog checks the
            # generic per-input loop above already runs for every node
            # regardless of reachability — so they apply here too. This also
            # restores the diagnostic the stale-sub-key exemption above (which
            # itself is NOT reachability-gated, since it needs to run for
            # every node) removes from the generic loop: without it, a stale
            # dangling link on an unreachable node's dynamic sub-key would
            # silently lose its dangling_edge error with nothing standing in
            # for it.
            warnings.extend(dyn_warnings)
            warnings.extend(group_warnings)
            # Required-presence checks apply only to output-reachable nodes: the
            # server prunes unreachable nodes without validating them, so
            # enforcing required inputs on a disconnected node over-rejects a
            # prompt the server would run. dyn_errors carries the same class
            # of required-presence-type hard errors (missing/unknown
            # dynamic-combo selection), so it's gated alongside them.
            if node_id in reachable:
                errors.extend(_check_autogrow_required(node_id, autogrow_ports, node_data))
                errors.extend(_check_required_present(node_id, m, node_data))
                errors.extend(dyn_errors)
                errors.extend(group_errors)

        # A V3 match-type group (the If/Else switch's on_true/on_false, which
        # share template_id "switch") resolves to ONE concrete type. Each edge
        # into it passes the wildcard check above, so a group fed INT on one
        # input and FLOAT on the other validated clean, and the frontend then
        # refused the links on load ("invalid connection"). Advisory: the
        # server runs whichever branch is taken, so this never blocks a run;
        # it tells the author to make the inputs agree.
        warnings.extend(_matchtype_group_mismatches(workflow, self))

        # No-outputs check: the server rejects any prompt with zero output
        # nodes (execution.py:1155-1162, prompt_no_outputs) — including an
        # empty/node-less prompt. Suppress it only when an unknown_class_type
        # error is present: that node could be the real (custom) output node we
        # just can't see, so the missing-output message would be misleading
        # noise on top of the unknown-class error the user must resolve first.
        has_unknown_class = any(e.get("code") == "unknown_class_type" for e in errors)
        if not has_output_node and not has_unknown_class:
            errors.append(
                {
                    # workflow-level error: no owning node, hence None (keeps the
                    # node_id/field keys every other error carries, for schema
                    # consistency).
                    "node_id": None,
                    "field": None,
                    "code": "prompt_no_outputs",
                    "message": "workflow has no output nodes — the server will reject it (prompt_no_outputs)",
                    "hint": "add an output node such as SaveImage/PreviewImage",
                }
            )

        # A cycle is rejected by the server (`dependency_cycle`) before it runs
        # anything, so it is an error here too — reported once for the whole
        # graph rather than once per node on it.
        cycle = _dependency_cycle(workflow, reachable, self)
        if cycle is not None:
            errors.append(
                {
                    "node_id": cycle[0],
                    "field": None,
                    "code": "dependency_cycle",
                    "message": ("dependency cycle: " + " -> ".join(cycle) + " — the server will reject this workflow"),
                    "hint": "break the loop: an input cannot depend on its own node's output, directly or indirectly",
                }
            )

        # A node the server will silently PRUNE (not reachable from any output)
        # is almost always a wiring mistake: the author added it and forgot to
        # route its result onward. Because pruned nodes are skipped by every
        # promoted check above, such a graph could validate as
        # "0 errors, 0 warnings" while doing nothing the author intended.
        #
        # For example, a depth-ControlNet whose output was never wired into the
        # sampler validated completely clean; the graph would then run and
        # produce an image with no pose applied, costing paid GPU runs before
        # the dangling link was found.
        #
        # Advisory, not an error: a scratch node parked mid-build is legitimate,
        # and the server does run the graph. It only has to be VISIBLE.
        if has_output_node:
            for node_id, node_data in workflow.items():
                if node_id == "_meta" or node_id in reachable:
                    continue
                if not isinstance(node_data, dict):
                    continue
                class_type = node_data.get("class_type")
                m = self._nodes.get(class_type) if class_type else None
                # Note-style nodes legitimately feed nothing.
                if m is not None and not m.outputs:
                    continue
                warnings.append(
                    {
                        "node_id": node_id,
                        "field": None,
                        "code": "node_not_reachable_from_output",
                        "message": (
                            f"node {node_id} ({class_type}) feeds no output node — the server prunes it, "
                            f"so it will not run and has no effect on the result"
                        ),
                        "hint": (
                            "wire its output into the chain that reaches a save/preview node, or delete it; "
                            "a node that reaches no output is skipped entirely"
                        ),
                    }
                )

        _stamp_finding_class_types(errors, workflow, self._nodes)
        _stamp_finding_class_types(warnings, workflow, self._nodes)
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    # -- Workflow slot editing --

    def get_template_schema(self, template_id: str, workflow: dict) -> dict:
        """Extract the slot manifest from a frontend-format workflow.

        ``warnings`` is present only when a node contributed no slots for a
        reason a caller should surface — today, a saved widget layout the
        current catalog cannot reconcile.
        """
        warnings: list[dict] = []
        slots = _extract_frontend_slots(workflow, self, warnings)
        schema = {"id": template_id, "slots": slots}
        if warnings:
            schema["warnings"] = warnings
        return schema

    def apply_slots(self, workflow: dict, overrides: dict[str, Any]) -> tuple[dict, list[dict]]:
        """Apply slot overrides. Returns (modified_workflow, warnings)."""
        import copy

        wf = copy.deepcopy(workflow)
        warnings: list[dict] = []
        for addr, value in overrides.items():
            warnings.extend(_apply_one_slot(wf, addr, value, self))
        return wf, warnings

    def expand_variations(self, workflow: dict, variations: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
        """Apply N override sets, return N independent workflow copies."""
        results: list[dict] = []
        all_warnings: list[dict] = []
        for overrides in variations:
            modified, warnings = self.apply_slots(workflow, overrides)
            results.append(modified)
            all_warnings.extend(warnings)
        return results, all_warnings

    # -- Source loading (local / cloud / file) --

    @classmethod
    def load(
        cls,
        *,
        mode: str = "local",
        input_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
        supported_nodes_yaml: bytes | None = None,
        cloud_disable_yaml: bytes | None = None,
    ) -> Graph:
        """Unified entry point: resolve object_info, build graph, annotate.

        Both local and cloud are the same: fetch ``/object_info`` from the
        resolved target. The only differences are base URL, path prefix,
        and auth headers — all handled by ``_load_from_target()``.

        Resolution order:
          1. ``input_path`` → read from local JSON file
          2. ``mode`` → resolve a Target via the CLI's routing chain,
             fetch ``/object_info`` over HTTP (local or cloud).

        Security: loopback-only guard for local, HTTPS-only for cloud,
        bounded read (64 MB), no-redirect policy.
        """
        if input_path is not None:
            raw = _load_from_file(input_path)
        else:
            raw = _load_from_target(mode=mode, host=host, port=port)

        g = cls.from_object_info(raw)
        if supported_nodes_yaml or cloud_disable_yaml:
            g.annotate(supported_nodes_yaml, cloud_disable_yaml)
        else:
            # ``--input <dump>`` is the offline path: the caller handed us a
            # local file precisely so nothing goes over the wire. An incidental
            # annotation lookup must not be the one thing that reaches out.
            g._try_default_annotations(allow_network=input_path is None)
        return g

    def _try_default_annotations(self, *, allow_network: bool = True) -> None:
        """Load node annotation data from Comfy-Org/comfy-complete.

        Resolves via :mod:`comfy_cli.cql.annotations_source`, which prefers a
        TTL-fresh local cache, falls back to a live fetch from the public repo
        (bounded, negative-cached, and skipped entirely when ``allow_network``
        is false), and finally to the package-bundled snapshot — so the data
        stays fresh without a ``pip install -U`` while remaining offline-safe.

        The annotations enrich every node with:
          - pack membership (which custom-node pack it belongs to)
          - behavioral labels (ReadsArbitraryFile, NetworkAccess, etc.)
          - cloud_disabled (whether this node is disabled on cloud)

        Useful for BOTH local and cloud: an agent building a workflow on a
        local server still needs to know which nodes will work on cloud.
        Local-only custom nodes not in comfy-complete simply get no labels
        and cloud_disabled=False (safe default).
        """
        try:
            from comfy_cli.cql import annotations_source

            sup, dis = annotations_source.load_annotation_bytes(allow_network=allow_network)
            if sup or dis:
                self.annotate(sup, dis)
        except Exception:
            pass  # missing data / network is non-fatal

    # -- Serialization helpers for CLI compat --

    def morphism_to_dict(self, m: Morphism) -> dict[str, Any]:
        return {
            "id": m.id,
            "name": m.id,
            "display_name": m.display_name,
            "description": m.description,
            "category": m.category,
            "output_types": m.output_types(),
            "output_node": m.is_output_node,
            "is_api_node": m.is_api_node,
            "deprecated": m.deprecated,
            "pack": m.pack,
            "labels": m.labels,
            "cloud_disabled": m.cloud_disabled,
            "inputs": [_input_payload(p, 0) for p in m.inputs],
            "outputs": [{"name": p.name, "type": p.type} for p in m.outputs],
        }


def _declared_dynamic_default(p: Port) -> Any:
    """The actual option key named by a dynamic combo default, else ``None``."""
    if p.options.default is None:
        return None
    keys = [option.get("key") for option in p.dynamic_options if option.get("key") is not None]
    default = p.options.default
    exact = next((key for key in keys if type(key) is type(default) and key == default), None)
    if exact is not None:
        return exact
    if isinstance(default, int | float) and not isinstance(default, bool):
        numeric = next(
            (key for key in keys if isinstance(key, int | float) and not isinstance(key, bool) and key == default),
            None,
        )
        if numeric is not None:
            return numeric
    string_matches = [key for key in keys if str(key) == str(default)]
    return string_matches[0] if len(string_matches) == 1 else None


def _widget_default(p: Port) -> Any:
    """The value a fresh node carries for widget port ``p`` — a dynamic
    combo's declared default (or first key), else the schema default, else the
    first choice, else the DOM-widget placeholder, else ``None``."""
    if p.is_dynamic_group:
        return p.options.min or 0
    if p.dynamic_options:
        declared = _declared_dynamic_default(p)
        if declared is not None:
            return declared
        return p.enum_values[0] if p.enum_values else None
    if p.options.default is not None:
        return p.options.default
    if p.enum_values:
        return p.enum_values[0]
    if p.type in _FRONTEND_DOM_WIDGET_TYPES:
        # A copy: the list defaults must not be shared between nodes.
        return copy.deepcopy(_FRONTEND_DOM_WIDGET_DEFAULTS.get(p.type))
    return None


def _input_payload(p: Port, depth: int) -> dict[str, Any]:
    """One ``nodes show`` input entry. A dynamic combo lists every option
    with that option's sub-inputs (dotted, recursively); an autogrow input —
    top-level or nested — names its element type, its slot vocabulary and the
    first keys to wire, so an agent can address ``model.images.image_1``
    without first failing a connect to learn the name."""
    entry: dict[str, Any] = {
        "name": p.name,
        "type": p.type,
        "required": p.required,
        "is_link": p.is_link,
        "section": "required" if p.required else "optional",
        # V3 dynamic combos keep their selection keys in enum_values
        # internally (e.g. so widget_defaults can fall back to the first key), but
        # those keys are exposed to callers as `selection_keys` /
        # `dynamic_options[].key` below, not as flat `choices` — they are not
        # membership choices for the field (see _is_scalar_choice).
        "choices": [] if p.is_dynamic_combo else p.enum_values,
        "options": {
            "min": p.options.min,
            "max": p.options.max,
            "step": p.options.step,
            "default": p.options.default,
        },
    }
    if p.options.tooltip is not None:
        entry["options"]["tooltip"] = p.options.tooltip
    if p.is_dynamic_group:
        entry["dynamic_group"] = {
            "template": p.options.template,
            "min": p.options.min if p.options.min is not None else 0,
            "max": p.options.max if p.options.max is not None else 20,
        }
    if p.is_autogrow:
        lo, hi = p.autogrow_limits
        template = p.autogrow_element_template or {}
        entry["autogrow"] = True
        entry["element_type"] = p.autogrow_element_type
        entry["slots"] = {**template, "min": lo, "max": hi}
        entry["wire_as"] = p.autogrow_slot_example()
    if p.is_dynamic_combo:
        entry["selection_keys"] = list(p.enum_values)
    if p.dynamic_options and _is_dynamic_combo_type(p.type) and depth < _MAX_DYNAMIC_COMBO_DEPTH:
        entry["dynamic_options"] = [
            {
                "key": key,
                "inputs": [
                    _input_payload(sub, depth + 1) for sub in _dynamic_combo_sub_ports(p.dynamic_options, key, p.name)
                ],
            }
            for key in p.enum_values
        ]
    return entry


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
#
# Context-independent checks factored out of Graph.validate_workflow so the
# driver loop reads as the connection/class_type walk it is. Each returns the
# error/warning dicts for the caller to append — no shared state is threaded.


def _dependency_cycle(workflow: dict[str, Any], reachable: set[str], graph: Graph) -> list[str] | None:
    """A cycle among the nodes the server would validate, as the node ids on it.

    ComfyUI walks each output's inputs depth-first and rejects the prompt with
    `dependency_cycle` the moment it re-enters a node already on the current
    path (execution.py). It only ever walks what an output reaches, so a cycle
    off to the side is pruned and must not be reported: an unreachable one
    submits fine. Returns the path of the first cycle found, else None.
    """
    state: dict[str, int] = {}  # 0 = on the current path, 1 = finished
    for root in sorted(reachable):
        if state.get(root) == 1:
            continue
        # Iterative DFS: a deep chain would blow the recursion limit, and the
        # validator must not die on the graph it is judging.
        path: list[str] = []
        stack: list[tuple[str, bool]] = [(root, False)]
        while stack:
            node_id, leaving = stack.pop()
            if leaving:
                state[node_id] = 1
                path.pop()
                continue
            if state.get(node_id) == 1:
                continue
            if state.get(node_id) == 0:
                return path[path.index(node_id) :] + [node_id]
            state[node_id] = 0
            path.append(node_id)
            stack.append((node_id, True))
            node_data = workflow.get(node_id)
            if not isinstance(node_data, dict):
                continue
            for src_id in _declared_link_targets(node_data, graph):
                if src_id in reachable and state.get(src_id) != 1:
                    stack.append((src_id, False))
    return None


def _matchtype_template_id(port: Port) -> str | None:
    """The ``template_id`` of a V3 match-type input, or None for any other port."""
    if not is_wildcard_type(port.type) or port.type == "*":
        return None
    template = port.options.template
    template_id = template.get("template_id") if isinstance(template, dict) else None
    return template_id if isinstance(template_id, str) and template_id else None


def _socket_type_alternatives(type_id: str) -> frozenset[str]:
    """The concrete types a socket type stands for: a comma-separated union
    splits, and the compare is case-insensitive like ``_is_valid_connection``."""
    return frozenset(t.strip().upper() for t in type_id.split(",") if t.strip())


def _matchtype_group_mismatches(workflow: dict[str, Any], graph: Graph) -> list[dict]:
    """``matchtype_group_mismatch`` warnings: one per match-type group whose
    linked inputs carry concrete types that cannot share one socket type.

    Only concrete source types are compared. A wildcard source (another
    switch's output, a reroute) is unresolved here and is skipped, and a union
    overlap (``INT,FLOAT`` with ``FLOAT``) is compatible, so the check stays on
    the permissive side like the edge check.
    """
    found: list[dict] = []
    for node_id, node_data in workflow.items():
        if node_id == "_meta" or not isinstance(node_data, dict):
            continue
        class_type = node_data.get("class_type")
        m = graph.node(class_type) if isinstance(class_type, str) and class_type else None
        if m is None:
            continue
        node_inputs = node_data.get("inputs")
        if not isinstance(node_inputs, dict):
            continue
        groups: dict[str, list[tuple[str, str, str]]] = {}
        for port in m.inputs:
            template_id = _matchtype_template_id(port)
            if template_id is None:
                continue
            value = node_inputs.get(port.name)
            if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)):
                continue
            out_idx = value[1]
            if not isinstance(out_idx, int) or isinstance(out_idx, bool):
                continue
            src_data = workflow.get(value[0])
            src_class = src_data.get("class_type") if isinstance(src_data, dict) else None
            src_m = graph.node(src_class) if isinstance(src_class, str) and src_class else None
            if src_m is None or not 0 <= out_idx < len(src_m.outputs):
                continue
            src_type = src_m.outputs[out_idx].type
            if not src_type or any(is_wildcard_type(t.strip()) for t in src_type.split(",")):
                continue
            groups.setdefault(template_id, []).append((port.name, src_type, f"{src_class}[{out_idx}]"))
        for template_id, members in groups.items():
            # The types every member so far can share. A union source
            # (``INT,FLOAT``) narrows it; an empty intersection is the
            # conflict, whatever order the inputs are declared in.
            common = _socket_type_alternatives(members[0][1])
            earlier = [members[0][0]]
            for name, src_type, src in members[1:]:
                narrowed = common & _socket_type_alternatives(src_type)
                if narrowed:
                    common = narrowed
                    earlier.append(name)
                    continue
                shared = ",".join(sorted(common))
                others = ", ".join(repr(n) for n in earlier)
                found.append(
                    {
                        "node_id": node_id,
                        "field": name,
                        "code": "matchtype_group_mismatch",
                        "message": (
                            f"{class_type} node {node_id}: input {name!r} gets {src_type} from {src}, but the "
                            f"inputs it must share one type with (group {template_id!r}: {others}) only allow {shared}"
                        ),
                        "hint": (
                            f"wire {name!r} from an output of type {shared}, or rewire {others} to match "
                            f"{src_type}; the frontend refuses links that disagree"
                        ),
                    }
                )
                break
    return found


def _output_reachable_node_ids(workflow: dict[str, Any], graph: Graph) -> set[str]:
    """Node ids the server would actually validate: output nodes and their
    transitive input ancestors.

    Mirrors ComfyUI's execution.py::validate_prompt, which validates only the
    output nodes (``OUTPUT_NODE``) and everything reachable by walking their
    input links backward — any node not reachable from an output is pruned and
    never validated. We reproduce that reachable set so the promoted hard checks
    (required_input_missing, autogrow_no_slots, autogrow_below_min,
    below_min/above_max, edge_type_mismatch) don't reject a disconnected node the server would
    silently drop.

    An input value shaped ``[source_node_id, output_index]`` is a link edge (the
    same predicate the per-input link walk uses); we follow those edges backward
    from every output node. A reference to a node absent from the workflow (a
    dangling edge, flagged separately) simply isn't traversed.
    """
    reachable: set[str] = set()
    stack: list[str] = []
    for node_id, node_data in workflow.items():
        if node_id == "_meta" or not isinstance(node_data, dict):
            continue
        m = graph.node(node_data.get("class_type", ""))
        if m is not None and m.is_output_node and node_id not in reachable:
            reachable.add(node_id)
            stack.append(node_id)
    while stack:
        node_data = workflow.get(stack.pop())
        if not isinstance(node_data, dict):
            continue
        for src_id in _declared_link_targets(node_data, graph):
            if src_id in workflow and src_id not in reachable:
                reachable.add(src_id)
                stack.append(src_id)
    return reachable


#: COMBO inputs whose options the FRONTEND defines (the node's own widgets), so
#: object_info declares an empty list the server never checks against:
#: ``CustomCombo.validate_inputs`` returns True for any choice. A known-narrow
#: allowlist: object_info carries no structural signal separating "the frontend
#: fills this combo" from "no files installed", so another node with the same
#: pattern still reports no_options_available until it is added here.
_FRONTEND_DEFINED_COMBOS = {"CustomCombo": frozenset({"choice"})}


def _unconstrain_frontend_combos(m: Morphism) -> None:
    """Leave a frontend-defined COMBO unconstrained, like a port whose options
    object_info does not declare at all (no ``no_options_available``)."""
    names = _FRONTEND_DEFINED_COMBOS.get(m.id)
    if names:
        m.inputs = [replace(p, enum_values=[], enum_declared=False) if p.name in names else p for p in m.inputs]


def _closest_options(value: Any, options: list) -> list:
    """Up to :data:`ENUM_SUGGEST_MAX` options closest to ``value`` by name."""
    by_str = {str(o): o for o in options}
    return [by_str[m] for m in difflib.get_close_matches(str(value), list(by_str), n=ENUM_SUGGEST_MAX, cutoff=0.5)]


# Core nodes_lt.py and nodes_wan.py allocate (length - 1) // stride + 1
# temporal slots. Most widget steps are UI increments only. Never infer a
# restriction from step alone, or change a workflow the server will accept.
_VIDEO_LENGTH_STRIDES = {
    "EmptyLTXVLatentVideo": 8,
    "LTXVImgToVideo": 8,
    "WanImageToVideo": 4,
    "WanFirstLastFrameToVideo": 4,
    "WanFunControlToVideo": 4,
    "Wan22FunControlToVideo": 4,
}


def _video_length_warning(node_id: str, class_type: str, port: Port, value: Any) -> dict | None:
    stride = _VIDEO_LENGTH_STRIDES.get(class_type)
    if stride is None or port.type != "INT":
        return None
    # Validation accepts 80.0 as an INT, so it needs the same advice as 80.
    if type(value) is float and value.is_integer():
        value = int(value)
    if type(value) is not int:
        return None
    opts = port.options
    if opts.step != stride or opts.min is None or opts.min < 1 or (opts.min - 1) % stride:
        return None
    lower = value - (value - 1) % stride
    if lower == value:
        return None
    upper = lower + stride
    hint = f"Use {lower} frames"
    if opts.max is None or upper <= opts.max:
        hint += f" or generate {upper} and trim to {value}"
    return {
        "node_id": node_id,
        "field": f"{node_id}.{class_type}.length",
        "code": "video_length_alignment",
        "severity": SEVERITY_WARNING,
        "value": value,
        "message": f"length={value} produces the same temporal latent size as {lower} frames ({stride}n+1).",
        "hint": hint + ". Check the output FPS and duration.",
    }


def _validate_catalog_value(
    node_id: str, class_type: str, input_name: str, port: Port, value: Any, *, range_is_error: bool = True
) -> tuple[list[dict], list[dict]]:
    """Enum-membership and other catalog checks for one scalar input value.

    Returns (errors, warnings): unknown-enum and out-of-range values are hard
    errors (the server rejects them); every other catalog finding is a
    namespaced warning.

    ``range_is_error`` gates the below_min/above_max promotion: the
    server only range-checks nodes it actually runs, so on a pruned
    (output-unreachable) node these are demoted back to advisory warnings.
    """
    errors: list[dict] = []
    warnings: list[dict] = []
    receipts = _CLOUD_ASSET_RECEIPTS.get()
    if receipts is not None:
        hits: list[Any] = []
        token = _CLOUD_ASSET_HITS.set(hits)
        try:
            findings = port.validate_catalog(value)
        finally:
            _CLOUD_ASSET_HITS.reset(token)
        if hits:
            receipts.append({"node_id": node_id, "class_type": class_type, "field": input_name, "value": value})
    else:
        findings = port.validate_catalog(value)
    for w in findings:
        if w["code"] == "unknown_enum_value":
            # The closest options and the count, not the whole list (see
            # enum_option_fields): a short list is still carried whole.
            listing = enum_option_fields(port.enum_values, w.get("did_you_mean"))
            errors.append(
                {
                    "node_id": node_id,
                    "field": input_name,
                    "code": "unknown_enum_value",
                    "message": w["message"],
                    "hint": enum_listing_hint(input_name, port.enum_values, listing["suggestions"], class_type),
                    **listing,
                }
            )
        elif w["code"] == "no_options_available":
            # Declared-but-empty option list: the server has nothing installed
            # for this field, so it rejects EVERY value (value_not_in_list
            # against an empty list — execution.py:1035-1067). Same hard-error
            # tier as unknown_enum_value, and for the same reason; the only
            # difference is that there is no option to suggest. This is the
            # fresh-install case the membership check used to skip in silence:
            # UNETLoader/CLIPLoader ship no built-in options, so on a bare
            # install the two largest missing downloads went unreported while a
            # half-populated install got warned.
            errors.append(
                {
                    "node_id": node_id,
                    "field": input_name,
                    "code": "no_options_available",
                    "message": w["message"],
                    "hint": (
                        f"the server has no files installed for {input_name!r} on {class_type} — "
                        f"install it (e.g. `comfy model download`) or point this input at an installed file"
                    ),
                    "suggestions": [],
                    "valid_options": [],
                }
            )
        elif w["code"] in ("below_min", "above_max"):
            # The server hard-rejects out-of-range values
            # (value_smaller_than_min / value_bigger_than_max, execution.py:1008-1033),
            # so promote these to errors — same as unknown_enum_value above. One
            # theoretical over-strictness: the server skips its built-in range
            # checks for args covered by a node's custom VALIDATE_INPUTS
            # (execution.py:1007); we accept that trade-off exactly as the
            # unknown_enum_value hard error does.
            bound = port.options.min if w["code"] == "below_min" else port.options.max
            op = ">=" if w["code"] == "below_min" else "<="
            entry = {
                "node_id": node_id,
                "field": input_name,
                "code": w["code"],
                "message": w["message"],
                "hint": f"use a value {op} {bound}",
                "value": w["value"],
                "bound": bound,
            }
            # Only a hard reject on a node the server will run; on a pruned node
            # it stays advisory (matching pre-promotion behavior for that node).
            if range_is_error:
                errors.append(entry)
            else:
                # Demoted to an advisory warning: match the fully-qualified
                # `field` schema every other warning uses (preflight renders
                # w["field"]), rather than leaking the bare input_name.
                entry["field"] = f"{node_id}.{class_type}.{input_name}"
                warnings.append(entry)
        else:
            w["field"] = f"{node_id}.{class_type}.{w['field']}"
            warnings.append(w)
    if input_name == "length" and range_is_error and not errors:
        alignment = _video_length_warning(node_id, class_type, port, value)
        if alignment:
            warnings.append(alignment)
    return errors, warnings


def _validate_literal_value(
    node_id: str, class_type: str, input_name: str, port: Port, value: Any, *, range_is_error: bool = True
) -> tuple[list[dict], list[dict]]:
    """Shape and catalog checks for one literal input value. Returns (errors, warnings).

    A wrong JSON type is a ``shape_mismatch`` error unless the server converts
    it (:meth:`Port.server_coercion`): ``"1536"`` on an INT input
    runs, so it is a ``coercible_type`` warning naming the typed value to
    store, and the catalog checks judge the converted value, as the server's
    range check does.
    """
    shape_err = port.validate_shape(value)
    if shape_err is None:
        return _validate_catalog_value(node_id, class_type, input_name, port, value, range_is_error=range_is_error)
    coerced = port.server_coercion(value)
    if coerced is None:
        error = {
            "node_id": node_id,
            "field": input_name,
            "code": "shape_mismatch",
            "message": shape_err,
            "hint": f"expected {port.type}; check the value type",
        }
        return [error], []
    errors, warnings = _validate_catalog_value(
        node_id, class_type, input_name, port, coerced, range_is_error=range_is_error
    )
    typed = json.dumps(coerced)
    address_arg = shlex.quote(f"{node_id}.{input_name}")
    typed_arg = shlex.quote(typed)
    refused = bool(errors) or any(w.get("code") in FATAL_FINDING_CODES for w in warnings)
    finding = {
        "node_id": node_id,
        "field": f"{node_id}.{class_type}.{input_name}",
        "code": "coercible_type",
        "severity": finding_severity("coercible_type"),
        "message": f"{shape_err} — the server converts it to {coerced!r}",
        "hint": (
            f"the converted value is refused too: fix {input_name} per its other finding"
            if refused
            else f"store the typed value {typed} instead"
            if port.is_link
            else f"store the typed value {typed} instead: on a canvas, "
            f"`comfy workflow set-widget <file> [options] {address_arg} -- {typed_arg}`"
        ),
        "value": value,
        "coerced_value": coerced,
    }
    return errors, [finding, *warnings]


def _check_dynamic_group(
    node_id: str, class_type: str, port: Port, present: dict, *, range_is_error: bool = True
) -> tuple[list[dict], list[dict], set[str]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    valid_keys: set[str] = set()
    try:
        if "." in port.name:
            raise DynamicGroupBindingError("CLI does not support DynamicGroup inside DynamicCombo")
        _validate_dynamic_group_port(port)
        fields = _dynamic_group_fields(port)
    except DynamicGroupBindingError as error:
        errors.append(
            {"node_id": node_id, "field": port.name, "code": "invalid_dynamic_group_schema", "message": str(error)}
        )
        return errors, warnings, valid_keys
    field_names = {field.name for field in fields}
    rows: set[int] = set()
    maximum = port.options.max if port.options.max is not None else 20
    minimum = port.options.min if port.options.min is not None else 0
    for key in present:
        if not key.startswith(f"{port.name}."):
            continue
        index, separator, field = key[len(port.name) + 1 :].partition(".")
        if (
            not separator
            or not index.isascii()
            or not index.isdecimal()
            or (len(index) > 1 and index.startswith("0"))
            or field not in field_names
            or len(index) > len(str(maximum))
            or int(index) >= maximum
        ):
            errors.append(
                {
                    "node_id": node_id,
                    "field": key,
                    "code": "invalid_dynamic_group_input",
                    "message": f"expected {port.name}.<index>.<template field>, with index below {maximum}",
                }
            )
            continue
        rows.add(int(index))
        valid_keys.add(key)
    if not minimum <= len(rows) <= maximum:
        errors.append(
            {
                "node_id": node_id,
                "field": port.name,
                "code": "dynamic_group_row_count",
                "message": f"expected {minimum} to {maximum} submitted rows, got {len(rows)}",
            }
        )
    for row in sorted(rows):
        for field in fields:
            name = f"{port.name}.{row}.{field.name}"
            e, w, _, _ = _check_dynamic_combo_sub(
                node_id,
                class_type,
                name,
                field.raw_spec,
                field.required,
                present,
                {},
                0,
                range_is_error=range_is_error,
            )
            errors.extend(e)
            warnings.extend(w)
    return errors, warnings, valid_keys


def _check_required_present(node_id: str, m: Morphism, node_data: dict) -> list[dict]:
    """Required inputs that are absent from ``node_data["inputs"]`` entirely.

    Mirrors the server (execution.py:884-900): any required input the frontend
    didn't serialize is a hard reject (required_input_missing). The per-input
    loop only inspects keys that ARE present, so this catches the absent ones.
    Skipped, because each is handled by its own path (and would otherwise
    double-error): autogrow ports (``_check_autogrow_required``), dynamic combos
    (``_check_dynamic_combos``, which reports the absent selector itself so it can
    also name the valid options), and COMFY_DYNAMICSLOT (always optional
    server-side anyway). The server has NO exemption for required inputs that
    carry a default — the frontend always serializes widget values, so absence
    is a genuine authoring error; we do not skip ports with defaults.
    """
    present = node_data.get("inputs") or {}
    # Same guard as _check_autogrow_required: a truthy non-dict `inputs` gets
    # past `or {}` and raises on the membership test below. Nothing is present
    # on such a node, which is what the required-input errors should say.
    if not isinstance(present, dict):
        present = {}
    errors: list[dict] = []
    for port in m.inputs:
        if not port.required or port.is_autogrow:
            continue
        if port.is_dynamic_combo or port.is_dynamic_group or port.type.startswith("COMFY_DYNAMICSLOT"):
            continue
        if port.name in present:
            continue
        errors.append(
            {
                "node_id": node_id,
                "field": port.name,
                "code": "required_input_missing",
                "message": (
                    f"required input {port.name!r} is missing — "
                    f"the server will reject this node (required_input_missing)"
                ),
                "hint": f"add {port.name!r} to inputs"
                + (
                    f" (e.g. a {port.type} value)"
                    if not port.is_link
                    else f" (wire a {port.type} link: [<node_id>, <output_index>])"
                ),
            }
        )
    return errors


# A dynamic combo's option may declare another dynamic combo among its
# sub-inputs. Mirrors ``workflow_to_api._MAX_DYNAMIC_COMBO_DEPTH`` so validation
# walks the same bounded tree the converter expanded.
_MAX_DYNAMIC_COMBO_DEPTH = 16


def _dynamic_combo_options(spec: Any) -> list[dict]:
    """Every option block a dynamic-combo spec declares, in schema order.

    Shape: ``["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": …, "inputs":
    {"required": {…}, "optional": {…}}}, …]}]``. Non-dict entries are dropped
    rather than raising — object_info is server-supplied and we never want a
    malformed option block to take down validation of the whole workflow.
    (Counterpart of ``workflow_to_api._dynamic_combo_selected_subs``, which
    resolves the same structure for the conversion side.)
    """
    if not isinstance(spec, (list, tuple)) or len(spec) < 2:
        return []
    options_meta = spec[1] if isinstance(spec[1], dict) else {}
    return [o for o in (options_meta.get("options") or []) if isinstance(o, dict)]


def _check_dynamic_combos(
    node_id: str, class_type: str, m: Morphism, node_inputs: dict, *, range_is_error: bool = True
) -> tuple[list[dict], list[dict], set[str], set[str], dict[str, Port]]:
    """Validate every dynamic-combo input against the option its selector names.

    Mirrors the server: ``DynamicCombo._expand_schema_for_dynamic``
    (comfy_api/latest/_io.py) reads the submitted selector, finds the option
    whose ``key`` equals it, and folds THAT option's inputs — and only that
    one's — into the node's finalized required/optional sets under dotted names
    (``model.width``). ``validate_inputs`` (execution.py:886-900) then walks
    those finalized names, so a missing one is a real ``required_input_missing``
    and a present one gets the same type/range/enum checks as any input.

    object_info never declares those dotted keys, so the driver loop skips them
    (``port_by_name`` misses) and ``_check_required_present`` exempts the parent
    selector. Without this walk a workflow that omits or mistypes a sub-input
    validates clean and is then rejected at ``/prompt`` — validation giving
    false confidence right before a paid run.

    Also flags present dotted keys that match no sub-input of the resolved
    selection — a warning, not an error, because the server ignores extra
    keys; that pass lives in ``_unknown_dotted_key_warnings``. Returns
    ``(errors, warnings, valid_keys, unresolved, slot_ports)`` — the caller
    uses ``valid_keys``/``unresolved`` to exempt stale (server-ignored)
    dynamic sub-keys from the generic edge checks, which would otherwise
    hard-error on e.g. a dangling link left over from a previous selection,
    and ``slot_ports`` to type the autogrow slot keys a resolved option
    expanded — this walk is the only pass that knows which option expanded
    them, so the driver loop cannot derive them for itself.
    """
    errors: list[dict] = []
    warnings: list[dict] = []
    present = node_inputs
    dynamic_ports = [p for p in m.inputs if p.is_dynamic_combo]
    if not dynamic_ports:
        return errors, warnings, set(), set(), {}

    valid_keys: set[str] = set()
    unresolved: set[str] = set()
    resolved: dict[str, Any] = {}
    slot_ports: dict[str, Port] = {}
    for port in dynamic_ports:
        e, w, v, u = _check_dynamic_combo_input(
            node_id,
            class_type,
            port.name,
            port.raw_spec,
            port.required,
            present,
            resolved,
            range_is_error=range_is_error,
            slot_ports=slot_ports,
        )
        errors.extend(e)
        warnings.extend(w)
        valid_keys |= v
        unresolved |= u

    warnings.extend(_unknown_dotted_key_warnings(node_id, present, dynamic_ports, valid_keys, unresolved, resolved))
    return errors, warnings, valid_keys, unresolved, slot_ports


def _unknown_dotted_key_warnings(
    node_id: str,
    present: dict,
    dynamic_ports: list[Port],
    valid_keys: set[str],
    unresolved: set[str],
    resolved: dict[str, Any],
) -> list[dict]:
    """Dotted keys on the node that no resolved selection accepts.

    Split out of ``_check_dynamic_combos`` so its two distinct jobs — driving
    per-port validation, and judging the dotted keys left over afterwards —
    stay separately readable and testable.

    Warnings only, never errors: the server silently drops keys outside the
    expanded schema, so the run still proceeds — what the user loses is the
    stale value, which is worth saying out loud but is not a failure.

    Under an unresolved prefix (a required selector that's absent, or one
    that's invalid or link-valued) the sub-keys can't be judged at all — the
    primary error already covers it, so don't pile on.
    """
    warnings: list[dict] = []
    port_specs = {p.name: p.raw_spec for p in dynamic_ports}
    for key in present:
        if "." not in key or key in valid_keys:
            continue
        base = key.split(".", 1)[0]
        if base not in port_specs:
            continue
        if any(key.startswith(prefix) for prefix in unresolved):
            continue
        # Attribute the stray key to the DEEPEST resolved combo prefix, so a
        # stray `model.mode.bogus` under a resolved `model.mode` names
        # `model.mode`'s selection (and lists ITS sub-keys), not `model`'s.
        anchor = max((n for n in resolved if key.startswith(f"{n}.")), key=len, default=base)
        if anchor not in resolved and anchor not in present:
            # An OPTIONAL selector nobody set — the one path that reaches here
            # with no `resolved` entry (a required one exits as an error with
            # its prefix unresolved, and is skipped above). The schema never
            # expanded, so say exactly that: rendering the missing selection
            # as `anchor=None` reads as "you set it to null" and sends the
            # reader hunting for a value they never wrote.
            opts = [str(k) for o in _dynamic_combo_options(port_specs.get(anchor)) if (k := o.get("key")) is not None]
            message = f"input {key!r} sits under {anchor!r}, which is not set — the server will ignore it"
            hint = (
                f"set {anchor!r} to the option declaring this sub-input: "
                + ", ".join(opts[:8])
                + (f" (and {len(opts) - 8} more)" if len(opts) > 8 else "")
                if opts
                else f"set {anchor!r} for this sub-input to apply"
            )
        else:
            selection = resolved.get(anchor, present.get(anchor))
            known = sorted(k for k in valid_keys if k.startswith(f"{anchor}."))
            # Same truncation as the sibling required/unknown-enum hints — an
            # autogrow sub-input's slot count is workflow-specific and can run
            # long, so don't dump the whole list into one line.
            known_hint = ", ".join(known[:8]) + (f" (and {len(known) - 8} more)" if len(known) > 8 else "")
            message = f"input {key!r} matches no sub-input of {anchor}={selection!r} — the server will ignore it"
            hint = (
                f"valid sub-keys for this selection: {known_hint}"
                if known
                else f"selection {selection!r} takes no sub-inputs"
            )
        warnings.append(
            {
                "node_id": node_id,
                "field": key,
                "code": "unknown_input",
                "message": message,
                "hint": hint,
            }
        )
    return warnings


def _check_dynamic_combo_input(
    node_id: str,
    class_type: str,
    name: str,
    spec: Any,
    required: bool,
    present: dict,
    resolved: dict[str, Any],
    depth: int = 0,
    *,
    range_is_error: bool = True,
    slot_ports: dict[str, Port] | None = None,
) -> tuple[list[dict], list[dict], set[str], set[str]]:
    """One dynamic-combo input: resolve its selected option, check its sub-inputs.

    Returns ``(errors, warnings, valid_keys, unresolved)`` — ``valid_keys`` is
    every dotted key this (and any nested, resolved) selection accepts;
    ``unresolved`` is the set of ``"<name>."`` prefixes whose sub-keys can't
    be judged, so the caller skips unknown-key warnings there. ``resolved``
    (mutated) records ``name -> selected key`` for every combo level that DID
    resolve, so the caller can attribute a stray key to the deepest resolved
    prefix.

    ``slot_ports`` is the second mutated accumulator, filled the same way and
    for the same reason: an autogrow group nested in a resolved option grows
    slot keys the top-level driver has no way to type on its own, so this walk
    records a synthesized :class:`Port` per present slot key
    (:func:`_autogrow_slot_ports`) for the driver's edge/shape/catalog checks.
    Optional so the direct callers in the tests need not supply one.
    """
    errors: list[dict] = []
    warnings: list[dict] = []
    options = _dynamic_combo_options(spec)
    # Only a scalar `key` is a real membership choice: an option dict missing
    # `key` would otherwise contribute `None` into `valid_options`/`suggestions`
    # (agent-facing "pick one of these" lists), which is worse than omitting it —
    # an agent could try to set the field to `null`.
    keys = [k for o in options if (k := o.get("key")) is not None]

    if name not in present:
        # ``_check_required_present`` deliberately exempts the dynamic types
        # ("handled by its own path") — this is that path, so the absent
        # selector is reported here and nowhere else (no double-error).
        #
        # NOTE the failure is *later* than a plain missing input. With no
        # selector the server's schema expansion is a no-op
        # (``DynamicCombo._expand_schema_for_dynamic`` returns early), so the
        # selector never enters ``valid_inputs`` and ``/prompt`` does NOT emit
        # ``required_input_missing`` for it — the node's inputs are dropped and
        # it fails at EXECUTION instead, i.e. after a paid node has been
        # entered. Still a hard error here: the workflow cannot run.
        if required:
            # `keys` can be empty here too (an unreadable options container),
            # in which case "set X to one of its options: " with nothing after
            # the colon is self-refuting — say plainly that the schema
            # couldn't be read instead of dangling an empty enumeration.
            hint = (
                f"set {name!r} to one of its options — "
                + enum_listing_hint(name, keys, keys[:ENUM_SUGGEST_MAX], class_type, listing="selection_keys")
                if keys
                else f"{name!r} is required, but its option schema didn't parse — check object_info for this node"
            )
            errors.append(
                {
                    "node_id": node_id,
                    "field": name,
                    "code": "required_input_missing",
                    "message": (
                        f"required dynamic-combo input {name!r} is missing — the server cannot resolve "
                        f"which option's sub-inputs apply, so this node fails at execution"
                    ),
                    "hint": hint,
                    **enum_option_fields(keys),
                }
            )
            return errors, warnings, set(), {f"{name}."}
        # Optional and absent: no error at all for the selector itself — this
        # is a legitimate "not using this option" state, not a problem. Unlike
        # the required-absent case above (whose own error already explains
        # why any of its dotted sub-keys are meaningless) or a link-valued
        # selector (whose expansion is genuinely unknown until execution),
        # here the schema definitely did NOT expand and nothing else says so
        # — so a stray dotted sub-key needs the same treatment as one under a
        # resolved-but-unmatched selection: no false dangling_edge, but still
        # an informational unknown_input warning rather than dead silence.
        return errors, warnings, set(), set()

    if not keys:
        # No option schema parsed (absent/unreadable `options`, or every entry
        # was missing `key`) — we have no basis to judge the selection, so stay
        # lenient rather than hard-erroring on a schema we can't read. Matches
        # the "only strict where the option schema genuinely parsed" rule:
        # unparseable individual entries already degrade this way; an
        # unparseable options container must too (forward-compat with a newer
        # ComfyUI option shape this parser doesn't recognize yet).
        return errors, warnings, set(), {f"{name}."}

    selected = present[name]
    if isinstance(selected, list) and len(selected) == 2:
        # Wired as a link: which option expands is only known at execution time,
        # so there is no static sub-input set to check. The edge itself is
        # already validated by the driver loop.
        return errors, warnings, set(), {f"{name}."}

    option = next((o for o in options if _dynamic_combo_server_key_matches(o.get("key"), selected)), None)
    if option is None:
        # Ordinary Python equality on the key — the same test the server
        # (``DynamicCombo._expand_schema_for_dynamic``) and the converter both
        # apply, including Python's bool/numeric equality.
        #
        # Same late failure as the absent selector above: an unmatched key
        # expands to nothing, so the server drops this node's inputs rather
        # than rejecting the prompt, and the run dies at execution. The
        # converter ALSO failed to expand it, silently misaligning every
        # following widget value — surfacing that is the whole point.
        errors.append(
            {
                "node_id": node_id,
                "field": name,
                "code": "unknown_enum_value",
                "message": (
                    f"{selected!r} not in {len(keys)} known options for {name} — its sub-inputs "
                    f"cannot be resolved, so this node fails at execution"
                ),
                "hint": enum_listing_hint(
                    name,
                    keys,
                    _closest_options(selected, keys) or keys[:ENUM_SUGGEST_MAX],
                    class_type,
                    listing="selection_keys",
                ),
                **enum_option_fields(keys, _closest_options(selected, keys)),
            }
        )
        return errors, warnings, set(), {f"{name}."}

    resolved[name] = selected
    if depth >= _MAX_DYNAMIC_COMBO_DEPTH:
        # Pathological nesting — the converter stops here too. The selection
        # itself DID resolve, but we can't enumerate its sub-inputs, so — same
        # as every other "resolved but can't judge" exit — mark the prefix
        # unresolved rather than leaving real sub-keys exposed to a false
        # unknown_input warning.
        return errors, warnings, set(), {f"{name}."}

    valid_keys: set[str] = set()
    nested_unresolved: set[str] = set()
    sub_def = option.get("inputs")
    if not isinstance(sub_def, dict):
        # The resolved option carries no readable sub-input schema — same
        # "resolved but can't judge" case as the depth cap above.
        return errors, warnings, valid_keys, {f"{name}."}
    for section, sub_required in (("required", True), ("optional", False)):
        section_def = sub_def.get(section)
        if not isinstance(section_def, dict):
            continue
        for sub_name, sub_spec in section_def.items():
            dotted = f"{name}.{sub_name}"
            valid_keys.add(dotted)
            e, w, v, u = _check_dynamic_combo_sub(
                node_id,
                class_type,
                dotted,
                sub_spec,
                sub_required,
                present,
                resolved,
                depth,
                range_is_error=range_is_error,
                slot_ports=slot_ports,
            )
            errors.extend(e)
            warnings.extend(w)
            valid_keys |= v
            nested_unresolved |= u
    return errors, warnings, valid_keys, nested_unresolved


def _check_dynamic_combo_sub(
    node_id: str,
    class_type: str,
    dotted: str,
    sub_spec: Any,
    sub_required: bool,
    present: dict,
    resolved: dict[str, Any],
    depth: int,
    *,
    range_is_error: bool = True,
    slot_ports: dict[str, Port] | None = None,
) -> tuple[list[dict], list[dict], set[str], set[str]]:
    """Presence + shape + catalog checks for one expanded sub-input.

    The sub-input spec is a plain ``INPUT_TYPES`` entry, so it goes through the
    same ``_parse_input_spec`` / :class:`Port` machinery as a top-level input and
    inherits identical shape and enum/range semantics.

    ``slot_ports`` is the mutated accumulator described on
    :func:`_check_dynamic_combo_input`: an autogrow sub-input records one
    synthesized :class:`Port` per slot key it grows into it.
    """
    port = _port_from_spec(dotted, sub_spec, sub_required)

    if port.is_dynamic_combo:
        # Nested dynamic combo: its own selector/presence rules apply one level down.
        return _check_dynamic_combo_input(
            node_id,
            class_type,
            dotted,
            sub_spec,
            sub_required,
            present,
            resolved,
            depth + 1,
            range_is_error=range_is_error,
            slot_ports=slot_ports,
        )

    if port.is_dynamic_group:
        errors, warnings, keys = _check_dynamic_group(node_id, class_type, port, present, range_is_error=range_is_error)
        return errors, warnings, keys, set()

    if port.is_autogrow:
        # An autogrow sub-input wires as `<dotted>.<slot>` keys, so absence of
        # the dotted base itself is never a server reject — the converter emits
        # no key at all for a zero-slot autogrow. Nothing to presence- or
        # shape-check here. Any slot keys actually present are accepted
        # wholesale (not edge-checked here) so they don't surface as
        # unknown_input noise; the generic driver loop still edge-checks
        # whichever slot keys ARE present.
        #
        # What IS enforced is the server's own autogrow minimum, through the
        # same `_autogrow_slot_errors` the top-level driver uses, so the same
        # mistake reports the same code at either depth. A group declaring
        # `min: 0` inside `required` (Seedream's `model.images`) reads as an
        # effective min of 0 and stays lenient; one declaring `min >= 1`
        # (GrokVideoReferenceNode's `model.reference_images`) is a hard reject
        # the server would issue.
        #
        # A bare `dotted: [src, idx]` link, though, is the exact same mistake
        # the top-level autogrow_bare_input check catches — the server expects
        # one slot key per connection, not the base name wired directly. The
        # top-level driver loop never sees this dotted key (it's not in
        # `autogrow_ports`, which only tracks top-level names), so it has to
        # be caught here or it silently validates as an ordinary link.
        if isinstance(present.get(dotted), list) and len(present[dotted]) == 2:
            return (
                [
                    {
                        "node_id": node_id,
                        "field": dotted,
                        "code": "autogrow_bare_input",
                        "message": (
                            f"input {dotted!r} is an autogrow input ({port.type}) and cannot be "
                            f"wired as a single connection — the server expects one slot key per "
                            f"connection"
                        ),
                        "hint": f"wire one key per connection: {port.autogrow_slot_example()}",
                    }
                ],
                [],
                set(),
                set(),
            )
        slot_prefix = f"{dotted}."
        matched = {k for k in present if k.startswith(slot_prefix)}
        # `required=False` deliberately, unlike the top-level caller: the
        # historical "at least one slot" fallback for an unreadable template is
        # a TOP-LEVEL behaviour that predates this check, while a nested group
        # has always been lenient there — a dynamic-combo option routinely
        # declares an autogrow group in `required` with an effective `min: 0`
        # (Seedream's `model.images`), and the converter legitimately emits no
        # slot keys for it. Extending the fallback down here to make the two
        # depths symmetric would reject those real workflows, so the asymmetry
        # stays: nested enforces only a minimum the catalog actually declares.
        errors = _autogrow_slot_errors(node_id, dotted, port, matched, required=False)
        # Only the keys the group actually grows count as known. A key under
        # the prefix that the template never declares (`model.images.bogus`) is
        # not an input of the node at all, so waving it through here would
        # suppress its `unknown_input` warning as well as its slot check.
        # Where the catalog declares no names there is nothing to filter
        # against, so the historical prefix match stands.
        declared = port.autogrow_declared_slot_keys(matched)
        valid = matched if declared is None else declared
        # Type each of those keys off the group's template input, so the driver
        # loop edge/shape/catalog-checks a nested slot exactly as it does a
        # top-level one. Only the valid keys: an undeclared `model.images.bogus`
        # stays an `unknown_input` warning and gets no synthesized diagnostic.
        # And only when the catalog names slots — a `declared is None`
        # prefix match would invent a type for typo keys the same way the
        # top-level path used to.
        if slot_ports is not None and declared is not None:
            slot_ports.update(_autogrow_slot_ports(dotted, port, valid))
        # The valid keys stay valid even when the count is short, so the slots
        # that ARE wired don't regress into `unknown_input` noise on top of the
        # count error. These errors flow into `dyn_errors`, which the driver
        # loop already gates on output-reachability.
        return errors, [], valid, set()

    if dotted not in present:
        if not sub_required:
            return [], [], set(), set()
        return (
            [
                {
                    "node_id": node_id,
                    "field": dotted,
                    "code": "required_input_missing",
                    "message": (
                        f"required input {dotted!r} is missing — the server will reject this node (required_input_missing)"
                    ),
                    "hint": f"add {dotted!r} to inputs"
                    + (
                        f" (e.g. a {port.type} value)"
                        if not port.is_link
                        else f" (wire a {port.type} link: [<node_id>, <output_index>])"
                    ),
                }
            ],
            [],
            set(),
            set(),
        )

    value = present[dotted]
    if isinstance(value, list) and len(value) == 2:
        # A wired sub-input — the driver loop already ran the dangling-edge and
        # output-index checks on this same key.
        return [], [], set(), set()

    errs, warns = _validate_literal_value(node_id, class_type, dotted, port, value, range_is_error=range_is_error)
    return errs, warns, set(), set()


def _autogrow_below_min_error(node_id: str, field: str, port: Port, slots: set[str], lo: int) -> dict | None:
    """One ``autogrow_below_min`` error when ``slots`` — the ``{field}.`` keys
    the prompt wires — don't cover the ones the server places in its
    ``required`` section, else ``None``.

    Where the catalog names the slots, this checks the NAMES the server
    expands (``Port.autogrow_required_slot_names``) rather than the count:
    ``images.image1`` + ``images.image2`` is two slots against ``min: 2`` and
    the server still rejects it for a missing ``images.image0``. Where it names
    none, there is nothing to be precise about and the count is the best test
    available.
    """
    if lo < 1:
        return None
    names = port.autogrow_required_slot_names(lo)
    if names is None:
        n = len(slots)
        if n >= lo:
            return None
        message = (
            f"autogrow input {field!r} has {n} connected slot(s) but declares a minimum of {lo} — "
            f"the server will reject this node"
        )
        hint = f"wire at least {lo} keys, one per connection: {port.autogrow_slot_example()}"
    else:
        missing = [key for name in names if (key := f"{field}.{name}") not in slots]
        if not missing:
            return None
        # Same truncation as the sibling hints — a group's slot list is
        # schema-driven and can run long, so don't dump it all into one line.
        shown = ", ".join(repr(m) for m in missing[:8]) + (
            f" (and {len(missing) - 8} more)" if len(missing) > 8 else ""
        )
        message = (
            f"autogrow input {field!r} is missing {len(missing)} of the {len(names)} slot(s) the server "
            f"places in `required`: {shown} — the server will reject this node"
        )
        hint = f"wire the missing slot key(s), one connection each: {shown}"
    return {
        "node_id": node_id,
        "field": field,
        "code": "autogrow_below_min",
        "message": message,
        "hint": hint,
    }


def _autogrow_slot_errors(node_id: str, field: str, port: Port, slots: set[str], required: bool) -> list[dict]:
    """Every slot-count error one autogrow group owes — shared by the top-level
    driver (:func:`_check_autogrow_required`) and the dynamic-combo-nested path
    (:func:`_check_dynamic_combo_sub`) so the same authoring mistake reports the
    same code at every nesting depth.

    The gate is :attr:`Port.autogrow_effective_min`, not ``required``: the
    server places autogrow slots ``i < min`` in ``required`` whenever the
    template's inner input is itself required, regardless of which section the
    autogrow input sits in — and conversely ignores ``min`` entirely when it is
    not (``comfy_api/latest/_io.py``, ``Autogrow._expand_schema_for_dynamic``).

    One carve-out keeps this strictly additive: a template we cannot read gives
    no ``template_required`` signal, and one whose gate WOULD bind but which
    carries no ``min`` of its own declares no minimum for it to bind to
    (``autogrow_limits`` substitutes the *frontend's* default of 1 there, which
    is no basis for a hard reject). For exactly those two cases this falls back
    to the historical ``required`` gate — and to its historical semantics too,
    "at least one slot", since the ``1`` it stands in for is synthesized here
    rather than declared by the catalog. A gate that reads a definite ``False``
    is not one of them: that is the server telling us it ignores ``min``.
    """
    lo = port.autogrow_effective_min
    # "Cannot judge" is narrower than "no minimum binds": a template whose gate
    # reads a definite `False` tells us the server ignores `min` outright, which
    # is an answer, not a gap. Only an unreadable gate — or a readable one that
    # WOULD bind but declares no `min` for it to bind to — leaves us guessing.
    gate = port.autogrow_template_required
    cannot_judge = gate is None or (gate is True and port.autogrow_declared_min is None)
    if lo < 1:
        if not cannot_judge or not required:
            return []
    if not slots:
        owed = f" but the server places {lo} of them in `required`" if lo >= 1 else ""
        return [
            {
                "node_id": node_id,
                "field": field,
                "code": "autogrow_no_slots",
                "message": (
                    f"autogrow input {field!r} has no connected slots{owed} — the server will reject this node"
                ),
                "hint": (f"wire {lo if lo >= 1 else 1} key(s), one per connection: {port.autogrow_slot_example()}"),
            }
        ]
    if cannot_judge:
        return []
    shortfall = _autogrow_below_min_error(node_id, field, port, slots, lo)
    return [shortfall] if shortfall else []


def _autogrow_slot_ports(field: str, port: Port, slots: Iterable[str]) -> dict[str, Port]:
    """One synthesized :class:`Port` per present slot key of one autogrow group
    — shared by the top-level driver loop and the dynamic-combo-nested path so a
    slot is typed the same way at every nesting depth.

    ``slots`` must already be the keys the group actually grows
    (:meth:`Port.autogrow_declared_slot_keys`, or the historical prefix match
    where the catalog names none): a key the template never declares is not an
    input of the node at all, so synthesizing a Port for it would invent a
    diagnostic about something the server ignores.

    ``required`` per slot is the server's own answer — the specific names it
    places in the expanded schema's ``required`` section
    (:meth:`Port.autogrow_required_slot_names` over
    :attr:`Port.autogrow_effective_min`), not merely the first ``min`` keys the
    prompt happens to wire. It stays ``False`` where the catalog names no slots
    for the same reason the count check falls back there: nothing declared them.

    Empty for a group whose template declares no inner input — there is no type
    to check a slot against, so it keeps the pre-existing "no port, no
    diagnostic" behaviour rather than guessing one. Empty immediately when
    there are no slots to type, so a huge ``min`` is never expanded just to
    build a required-names set that nothing would use.

    Slot Ports share one parsed template Port (``enum_values`` / ``options``
    by reference) and differ only in ``name`` / ``required`` — one parse, not
    one copy of the enum per slot.
    """
    slots = list(slots)
    if not slots:
        return {}
    names = port.autogrow_required_slot_names(port.autogrow_effective_min)
    required_keys = set() if names is None else {f"{field}.{name}" for name in names}
    prototype = port.autogrow_slot_port(slots[0], required=False)
    if prototype is None:
        return {}
    return {key: replace(prototype, name=key, required=key in required_keys) for key in slots}


def _check_autogrow_required(node_id: str, autogrow_ports: dict[str, Port], node_data: dict) -> list[dict]:
    """Autogrow inputs wired with fewer slots than the server requires.

    Every gate and carve-out lives in :func:`_autogrow_slot_errors`, which the
    nested dynamic-combo path shares so both depths report the same code.
    """
    inputs = node_data.get("inputs")
    # A truthy non-dict `inputs` (a scalar from a hand-edited or generated file)
    # survives `or {}` and then raises on the membership tests below —
    # TypeError: argument of type 'int' is not iterable — which escaped as a
    # crash with no envelope. The node is junk either way; treat it as having
    # no inputs so the required-presence checks report it as a verdict.
    if not isinstance(inputs, dict):
        inputs = {}
    errors: list[dict] = []
    for base, port in autogrow_ports.items():
        # The base name wired directly as a single connection is a different
        # mistake, already reported as `autogrow_bare_input` by the driver loop
        # — don't double-error it. Only that exact shape, though: the driver
        # loop tests `isinstance(value, list) and len(value) == 2` too, so
        # `{base: None}` / `{base: ""}` / `{base: [[..], [..], [..]]}` raise no
        # error anywhere (`validate_shape` no-ops for COMFY_AUTOGROW_V3 and
        # `_check_required_present` exempts autogrow ports) and skipping on
        # mere presence of the key would silence the slot check for free.
        value = inputs.get(base)
        if isinstance(value, list) and len(value) == 2:
            continue
        slots = {k for k in inputs if k.startswith(f"{base}.")}
        errors.extend(_autogrow_slot_errors(node_id, base, port, slots, port.required))
    return errors


# ---------------------------------------------------------------------------
# Source loaders
# ---------------------------------------------------------------------------

_logger = logging.getLogger(__name__)

_MAX_OBJECT_INFO_BYTES = 64 * 1024 * 1024


_opener = build_http_only_opener(NoRedirectHandler())


class LoadError(Exception):
    """Failed to load object_info from a source."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None, hint: str | None = None):
        super().__init__(message)
        self.details = details or {}
        # `hint` rides beside `details` rather than inside it. Raise sites that
        # already publish `details["hint"]` keep publishing it -- a consumer
        # reading `error.details.hint` is a contract this cannot break -- while
        # a long envelope-only hint stays out of `details` and so is never
        # rendered twice.
        self.hint = hint


def load_error_envelope_fields(e: LoadError, default_hint: str) -> tuple[str, dict[str, Any]]:
    """The ``hint`` and ``details`` a ``cql_no_graph`` envelope should carry for ``e``.

    A ``LoadError`` that knows its own cause states the next step -- in
    ``e.hint`` when that text belongs only in the envelope's ``hint`` field, or
    in ``details["hint"]`` for the raise sites that have always published it
    there. Everything else falls back to ``default_hint``.

    ``details`` is returned UNCHANGED. The HTTPError and URLError raise sites
    below set ``details["hint"]`` ("run ``comfy cloud login``"), and a `nodes`
    or `validate` consumer reading ``error.details.hint`` has been able to read
    it for as long as those sites existed; dropping it to avoid rendering a
    hint twice would silently change that JSON contract for errors this change
    is not about. The long cause-specific hints avoid the duplicate by never
    entering ``details`` in the first place.
    """
    return (e.hint or e.details.get("hint") or default_hint, e.details)


def _hint_url(url: str) -> str:
    """``url`` as safe copy-paste shell text: no credential, no metacharacter.

    Two things make a hint different from ``details["url"]``. It is meant to be
    pasted into a shell, so an unquoted ``;``, ``&``, ``$(...)`` or backtick in
    a configured base URL would run as a command, and even a bare IPv6
    loopback trips shell globbing. And it reaches surfaces ``details`` does
    not: ``workflow._get_graph`` renders ``hint`` and drops ``details``
    entirely, so a proxy token riding in a configured URL's userinfo would
    reach a terminal that was never meant to show it. Userinfo, query and
    fragment are therefore removed and the remainder is quoted.
    """
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:  # urlsplit unwraps IPv6 brackets; a bare v6 host is not a URL
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return shlex.quote(urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", "")))


def _oversize_catalog_hint(url: str, *, is_cloud: bool) -> str:
    """The next step for a catalog that is over the fetch cap.

    Cloud and local get different text because the same command does not work
    on both. The fetch that hit the cap on a cloud target only worked because
    ``target_auth_headers`` attached a Bearer or ``X-API-Key`` header, so an
    anonymous ``curl`` would save a 401 body as ``object_info.json`` and
    ``--input`` would then load a bogus catalog without complaint; and
    ``comfy launch`` is not even a thing a Comfy Cloud user can be told to
    rule out.

    Both forms fail loudly (``-f``) and carry ``--max-filesize``, which curl
    applies only when the response advertises its size up front: on a chunked
    reply it has no effect, so this is a guard on the ordinary case and not a
    hard ceiling. It is still worth sending -- the cap this hint routes around
    exists to stop a hostile or broken endpoint exhausting memory and disk --
    but nothing here or in the CHANGELOG may describe the download as bounded
    without that condition, and the condition is not restated per curl
    version because no inspected source establishes which versions enforce it.
    """
    cap_mib = _MAX_OBJECT_INFO_BYTES // (1024 * 1024)
    lead = f"this server's object_info is over the {cap_mib} MiB fetch cap, so the server being up is not the problem"
    if is_cloud:
        return (
            f"{lead}; save the catalog and read the file instead — the fetch is authenticated, so "
            f"the command needs your key too: `curl -fsS --max-filesize 512M "
            f'-H "X-API-Key: $COMFY_API_KEY" {_hint_url(url)} > object_info.json`, then pass '
            f"`--input object_info.json` (the file loader has no size cap)"
        )
    return (
        f"{lead} and `comfy launch` is not the fix; save the catalog and read the file instead — "
        f"`curl -fsS --max-filesize 512M {_hint_url(url)} > object_info.json`, then pass "
        f"`--input object_info.json` (the file loader has no size cap)"
    )


def _load_from_file(path: str) -> dict[str, Any]:
    """Read object_info from a local JSON file."""
    from pathlib import Path

    p = Path(path).expanduser()
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as e:
        raise LoadError(f"cannot read object_info: {p}: {e}", details={"path": str(p)}) from e
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise LoadError(f"invalid JSON in {p}: {e}", details={"path": str(p)}) from e


def _load_from_target(*, mode: str = "local", host: str | None = None, port: int | None = None) -> dict[str, Any]:
    """Fetch /object_info from the resolved target — local or cloud.

    Both paths are the same HTTP fetch; only the base URL, path prefix,
    and auth headers differ. The Target abstraction handles all three.

    Security:
      - Local: loopback-only guard (warn on non-loopback)
      - Cloud: HTTPS enforced by Target + auth headers
      - Both: bounded read (64 MB), no-redirect policy
    """
    from comfy_cli.target import resolve_target

    target = resolve_target(where=mode, host=host, port=port)
    url = target.url("object_info")

    # Loopback guard for local targets
    if not target.is_cloud:
        parsed_host = urllib.parse.urlsplit(url).hostname or ""
        if not is_loopback_host(parsed_host):
            raise LoadError(
                f"Refusing to fetch object_info from non-loopback host {parsed_host!r} "
                f"in local mode (potential SSRF). Use --where cloud for remote targets.",
                # No `url` here, unlike the branches below: this one is reached
                # only for a host the caller configured, and a configured URL is
                # where a proxy token rides. The message already names the host.
                #
                # The example is a QUOTED PLACEHOLDER rather than the resolved
                # URL for the same reason, and that also keeps it from naming a
                # port: hard-coding 8188 would hand a remote on :9000 a command
                # that fetches from the wrong endpoint, and an unquoted
                # `<remote>` is parsed by the shell as input redirection.
                hint=(
                    "the catalog fetch is loopback-only in local mode; for Comfy Cloud pass "
                    "`--where cloud`, and for a self-hosted remote save its catalog and read the "
                    "file: `curl -fsS --max-filesize 512M 'http://HOST:PORT/object_info' > "
                    "object_info.json`, then pass `--input object_info.json`"
                ),
            )

    req = urllib.request.Request(url)
    req.add_header("Accept", "application/json")

    # Auth headers (cloud only — local has no auth)
    from comfy_cli.http import add_target_local_headers, target_auth_headers

    for k, v in target_auth_headers(target).items():
        req.add_header(k, v)
    add_target_local_headers(req, target)

    try:
        with _opener.open(req, timeout=30.0) as resp:
            raw = resp.read(_MAX_OBJECT_INFO_BYTES + 1)
            if len(raw) > _MAX_OBJECT_INFO_BYTES:
                raise LoadError(
                    f"response exceeds {_MAX_OBJECT_INFO_BYTES} bytes",
                    details={"url": url},
                    hint=_oversize_catalog_hint(url, is_cloud=target.is_cloud),
                )
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = (e.read(64 * 1024) or b"").decode("utf-8", errors="replace")
        except Exception:
            pass
        if target.is_cloud and target.project_id:
            from comfy_cli.cloud_project import refusal

            refused = refusal(e.code, body)
            if refused is not None:
                from comfy_cli.comfy_client import CloudProjectRefused

                # Not a LoadError: a cached catalog must not answer for a refused project.
                raise CloudProjectRefused(
                    e.code,
                    e.reason or "HTTP error",
                    body,
                    project_id=target.project_id,
                    reason=refused[0],
                    server_message=refused[1],
                ) from e
        body = body[:500]
        hint = "run `comfy cloud login`" if target.is_cloud else "run `comfy launch` first"
        raise LoadError(
            f"HTTP {e.code} from {url}: {body[:200]}",
            details={"url": url, "status": e.code, "hint": hint},
        ) from e
    except urllib.error.URLError as e:
        hint = "run `comfy cloud login`" if target.is_cloud else "run `comfy launch` first"
        raise LoadError(
            f"cannot reach {url}: {e.reason if hasattr(e, 'reason') else e}",
            details={"url": url, "mode": mode, "hint": hint},
        ) from e
    except (json.JSONDecodeError, OSError) as e:
        raise LoadError(f"invalid response from {url}: {e}", details={"url": url}) from e


# ---------------------------------------------------------------------------
# Slot editing helpers — port of nodegraph/frontend.go + runtemplate.go
# ---------------------------------------------------------------------------

# Defends slot recursion against pathological / cyclic subgraph nesting.
_MAX_SUBGRAPH_DEPTH = 32


# Delimiter that separates subgraph-nesting levels in a slot address — the
# frontend's execution-ID separator. The final ``.`` separates the (possibly
# nested) node path from the input name. Examples:
#   ``3.seed``          top-level node 3, widget ``seed``
#   ``10:9.prompt``     subgraph instance 10 → interior node 9, widget ``prompt``
#   ``10:3:7.value``    instance 10 → interior subgraph node 3 → interior node 7
# A node id itself CAN contain the separator: the doc host's
# ``insert_workflow`` remaps an interior node to
# ``insert:<op>:root/definition:%22<uuid>%22:node:27`` — so split a path with
# :func:`split_node_path`, which matches segments against real ids, never with
# a bare ``str.split``. ``comfy_cli.node_address`` owns that grammar (the
# legacy ``/`` spelling is still accepted on input).
_SUBGRAPH_PATH_SEP = node_address.EXECUTION_ID_SEP
_MAX_DEFINITION_ALIAS_MASK_BITS = 8_000_000


def split_node_path(workflow: dict, node_path: str) -> list[str]:
    """Resolve a node address to the ids it walks through.

    Thin alias for :func:`comfy_cli.node_address.split_node_address` — kept so
    the engine's own call sites read in context. Raises
    :class:`~comfy_cli.node_address.AmbiguousNodeAddress` when the document
    supports more than one reading of the text.
    """
    return node_address.split_node_address(workflow, node_path)


def _definition_alias_conflicts(
    definitions: list[dict],
    by_id: dict[str, dict],
    candidates: dict[str, dict],
    name_aliases: dict[str, dict],
) -> set[str]:
    """Candidate names reachable as real node types from their own definition.

    Collapse the definition-id graph into strongly connected components, then
    propagate candidate-name bitsets once over the resulting DAG. This makes
    every alias query an O(1) bit lookup after one serialized-graph walk,
    including long chains and cycles.
    """
    if not candidates:
        return set()
    unique_definitions: list[dict] = []
    index_by_identity: dict[int, int] = {}
    for definition in definitions:
        if id(definition) not in index_by_identity:
            index_by_identity[id(definition)] = len(unique_definitions)
            unique_definitions.append(definition)
    # One Python integer per component carries one bit per candidate. Bound
    # the total logical bit matrix before allocating it; name aliases are an
    # optional compatibility fallback, so overflow is safely ambiguous.
    if len(candidates) * len(unique_definitions) > _MAX_DEFINITION_ALIAS_MASK_BITS:
        return set(candidates)
    edges: list[set[int]] = [set() for _ in unique_definitions]
    bit_by_name = {name: 1 << index for index, name in enumerate(candidates)}
    direct_masks = [0] * len(unique_definitions)
    for index, definition in enumerate(unique_definitions):
        raw_nodes = definition.get("nodes")
        for node in raw_nodes if isinstance(raw_nodes, list) else []:
            if not isinstance(node, dict):
                continue
            node_type = node.get("type")
            if isinstance(node_type, str):
                direct_masks[index] |= bit_by_name.get(node_type, 0)
                # IDs win, but an older definition can itself hold a
                # name-typed nested instance. Follow that edge as well or a
                # conflict below it is invisible to the reachability mask.
                nested = by_id.get(node_type) or name_aliases.get(node_type)
                nested_index = index_by_identity.get(id(nested)) if nested is not None else None
                if nested_index is not None:
                    edges[index].add(nested_index)

    # Kosaraju's two iterative passes avoid Python recursion limits on hostile
    # or simply very deep definition graphs.
    order: list[int] = []
    seen: set[int] = set()
    for start in range(len(unique_definitions)):
        if start in seen:
            continue
        stack = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if node in seen:
                continue
            seen.add(node)
            stack.append((node, True))
            stack.extend((child, False) for child in edges[node] if child not in seen)

    reverse_edges: list[set[int]] = [set() for _ in unique_definitions]
    for parent, children in enumerate(edges):
        for child in children:
            reverse_edges[child].add(parent)
    component = [-1] * len(unique_definitions)
    component_count = 0
    for start in reversed(order):
        if component[start] >= 0:
            continue
        component[start] = component_count
        stack = [start]
        while stack:
            node = stack.pop()
            for parent in reverse_edges[node]:
                if component[parent] < 0:
                    component[parent] = component_count
                    stack.append(parent)
        component_count += 1

    component_masks = [0] * component_count
    component_edges: list[set[int]] = [set() for _ in range(component_count)]
    for node, children in enumerate(edges):
        source_component = component[node]
        component_masks[source_component] |= direct_masks[node]
        for child in children:
            target_component = component[child]
            if source_component != target_component:
                component_edges[source_component].add(target_component)
    indegree = [0] * component_count
    for children in component_edges:
        for child in children:
            indegree[child] += 1
    ready = [index for index, degree in enumerate(indegree) if degree == 0]
    topological: list[int] = []
    while ready:
        current = ready.pop()
        topological.append(current)
        for child in component_edges[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    for current in reversed(topological):
        for child in component_edges[current]:
            component_masks[current] |= component_masks[child]

    conflicts: set[str] = set()
    for name, definition in candidates.items():
        definition_index = index_by_identity.get(id(definition))
        if definition_index is not None and component_masks[component[definition_index]] & bit_by_name[name]:
            conflicts.add(name)
    return conflicts


class _SubgraphDefs(dict[str, dict]):
    """Definition index with per-index promotion traversal caches."""

    def __init__(self) -> None:
        super().__init__()
        self.registered_definition_ids: set[int] = set()
        self._registered_definition_refcounts: dict[int, int] = {}
        self.promotion_visit_limit: int | None = None
        self.promotion_visit_limits: dict[int, int] = {}
        self.promotion_definition_metrics: dict[int, tuple[dict, int, tuple[dict, ...]]] = {}
        self.promotion_budget_roots: dict[str, set[int]] = {}
        self.promotion_holders: dict[int, tuple[dict, dict[Any, list[tuple[dict, int, dict]]]]] = {}
        self.promotion_links: dict[int, tuple[dict, dict[Any, dict]]] = {}
        self.promotion_input_positions: dict[int, tuple[dict, dict[int, int]]] = {}
        self.promotion_input_memberships: dict[int, tuple[dict, dict[Any, set[int]]]] = {}
        self.promotion_sources: dict[
            int,
            tuple[dict, dict[int, tuple[str, str]], dict[tuple[str, str], str]],
        ] = {}
        self.promotion_inputs: dict[int, tuple[dict, list[Any]]] = {}
        self.promotion_boundaries: dict[tuple[int, int], tuple[dict, list[tuple[list[str], str]]]] = {}
        self.promotion_inputs_budget: list[int] | None = None
        self.promotion_sources_budget: list[int] | None = None
        self.promotion_boundary_budget: list[int] | None = None
        self.promotion_inputs_memo: dict[tuple[int, int, tuple[int, ...]], list[Any]] = {}
        self.promotion_inputs_stable_memo: dict[tuple[int, int], tuple[list[Any], frozenset[int]]] = {}
        self.promotion_inputs_dependencies: dict[tuple[int, int, tuple[int, ...]], frozenset[int]] = {}
        self.promotion_inputs_cycle_memo: dict[tuple[int, int, tuple[int, ...]], bool] = {}
        self.promotion_inputs_names: dict[int, dict[str, Any]] = {}
        self.promotion_boundary_memo: dict[tuple[int, int, int, tuple[int, ...]], list[tuple[list[str], str]]] = {}
        self.promotion_boundary_stable_memo: dict[
            tuple[int, int, int], tuple[list[tuple[list[str], str]], frozenset[int]]
        ] = {}
        self.promotion_boundary_dependencies: dict[tuple[int, int, int, tuple[int, ...]], frozenset[int]] = {}
        self.promotion_boundary_cycle_memo: dict[tuple[int, int, int, tuple[int, ...]], bool] = {}
        self.promotion_boundary_names: dict[int, dict[Any, dict]] = {}
        self.promotion_boundary_output_budget: list[int] | None = None

    def _invalidate_derived_state(self) -> None:
        # Local import avoids an engine/promoted import cycle. Definition
        # membership changes can otherwise leave id-keyed results attached to
        # a later object that reuses the removed definition's address.
        from comfy_cli.cql.promoted import _invalidate_promotion_caches

        _invalidate_promotion_caches(self)

    def _add_registered_definition(self, value: object) -> None:
        if not isinstance(value, dict):
            return
        identity = id(value)
        self._registered_definition_refcounts[identity] = self._registered_definition_refcounts.get(identity, 0) + 1
        self.registered_definition_ids.add(identity)

    def _remove_registered_definition(self, value: object) -> None:
        if not isinstance(value, dict):
            return
        identity = id(value)
        remaining = self._registered_definition_refcounts.get(identity, 0) - 1
        if remaining > 0:
            self._registered_definition_refcounts[identity] = remaining
        else:
            self._registered_definition_refcounts.pop(identity, None)
            self.registered_definition_ids.discard(identity)

    def __setitem__(self, key: str, value: dict) -> None:
        exists = key in self
        previous = self.get(key)
        if exists and previous is value:
            return
        if exists:
            self._remove_registered_definition(previous)
        super().__setitem__(key, value)
        self._add_registered_definition(value)
        self._invalidate_derived_state()

    def __delitem__(self, key: str) -> None:
        previous = self[key]
        super().__delitem__(key)
        self._remove_registered_definition(previous)
        self._invalidate_derived_state()

    def update(self, *args, **kwargs) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def clear(self) -> None:
        changed = bool(self)
        super().clear()
        self.registered_definition_ids.clear()
        self._registered_definition_refcounts.clear()
        if changed:
            self._invalidate_derived_state()

    def pop(self, key: str, *args):
        exists = key in self
        value = super().pop(key, *args)
        if exists:
            self._remove_registered_definition(value)
            self._invalidate_derived_state()
        return value

    def popitem(self):
        item = super().popitem()
        self._remove_registered_definition(item[1])
        self._invalidate_derived_state()
        return item

    def setdefault(self, key: str, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self


def _subgraph_defs_by_id(workflow: dict) -> dict[str, dict]:
    """Index subgraph definitions so an instance's ``type`` resolves to its def.

    A subgraph *instance* node's ``type`` is normally the UUID ``id`` of its
    definition, so the UUID is the primary key. Real ComfyUI saves can also
    carry several distinct defs sharing the cosmetic ``name`` "New Subgraph";
    keying by name alone would silently map instances onto the wrong def, so id
    always wins. We still register ``name`` as a *fallback* key (only when it
    doesn't shadow an id and isn't ambiguous across defs) to support older
    name-typed templates that predate UUID ids.

    Containers that are not a ``dict``/``list`` read as "no definitions", so a
    corrupt file degrades to an empty index rather than raising (a truthy
    non-dict ``definitions`` or non-list ``subgraphs``) or walking a string
    per-character. A def whose ``nodes`` is present but not a list is dropped
    too: every caller walks ``sg.get("nodes") or []``, which only replaces a
    falsy value.
    """
    definitions = workflow.get("definitions")
    if not isinstance(definitions, dict):
        return {}
    defs = definitions.get("subgraphs")
    if not isinstance(defs, list):
        return {}
    by_id: dict[str, dict] = _SubgraphDefs()
    name_counts: dict[str, int] = {}
    name_first: dict[str, dict] = {}
    for sg in defs:
        if not isinstance(sg, dict) or not isinstance(sg.get("nodes") or [], list):
            continue
        sg_id = sg.get("id")
        if isinstance(sg_id, str) and sg_id:
            by_id[sg_id] = sg
        name = sg.get("name")
        if isinstance(name, str) and name:
            name_counts[name] = name_counts.get(name, 0) + 1
            name_first.setdefault(name, sg)
    ids_only = dict(by_id)
    definitions = [definition for definition in defs if isinstance(definition, dict)]
    used_types: set[str] = set()
    node_blocks = [workflow.get("nodes"), *(definition.get("nodes") for definition in definitions)]
    for raw_nodes in node_blocks:
        for node in raw_nodes if isinstance(raw_nodes, list) else []:
            if isinstance(node, dict) and isinstance(node.get("type"), str):
                used_types.add(node["type"])
    unique_names = {name: name_first[name] for name, count in name_counts.items() if count == 1 and name not in by_id}
    candidates = {name: definition for name, definition in unique_names.items() if name in used_types}
    # Reject aliases that are already ambiguous through definition-id edges
    # before following any legacy name-typed edges. Otherwise a rejected alias
    # can manufacture a false self-reachability path for another valid alias.
    intrinsic_conflicts = _definition_alias_conflicts(definitions, ids_only, candidates, {})
    viable_aliases = {name: definition for name, definition in unique_names.items() if name not in intrinsic_conflicts}
    conflicts = intrinsic_conflicts | _definition_alias_conflicts(
        definitions,
        ids_only,
        candidates,
        viable_aliases,
    )
    # Conflict analysis only needs bits for names used as node types, but the
    # compatibility index still publishes every unique, non-conflicting name.
    for name, definition in unique_names.items():
        if name not in conflicts:
            by_id[name] = definition
    return by_id


def _leading_token(value: Any) -> str:
    """A combo value's first space-separated token: the ``16:9`` of
    ``'16:9 (Widescreen)'``, the part the combo-match rules compare."""
    return str(value).strip().partition(" ")[0]


def _def_contains_type(
    sg: dict,
    type_name: str,
    by_id: dict[str, dict],
    *,
    budget: list[int] | None = None,
) -> bool:
    """Whether definition ``sg`` holds a node typed ``type_name`` at any depth.

    The walk descends into nested instances by definition id (``by_id`` holds
    only id keys at this point), each definition once, so a cycle terminates.

    A definition cannot contain an instance of itself, so such a node is a real
    node class (gallery templates name a subgraph after the core node inside
    it, e.g. ``WanMoveTrackToVideo``). Registering the name fallback would
    resolve that node to its own definition and every nested-promotion walk
    would recurse into itself. It also shows the name is a node class in this
    workflow, so a bare type of that name anywhere is ambiguous between the
    class and an old-style name-typed instance; the index leaves ambiguous
    names unregistered, as it does for two definitions sharing a name.
    """
    seen: set[int] = set()
    stack = [sg]
    while stack:
        if budget is not None:
            if budget[0] <= 0:
                # A name fallback is optional compatibility. On hostile graphs,
                # ambiguity is safer than spending quadratic work to prove the
                # alias clean.
                return True
            budget[0] -= 1
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        raw_nodes = cur.get("nodes")
        for n in raw_nodes if isinstance(raw_nodes, list) else []:
            if not isinstance(n, dict):
                continue
            node_type = n.get("type")
            if node_type == type_name:
                return True
            nested = by_id.get(str(node_type)) if isinstance(node_type, str) else None
            if nested is not None:
                stack.append(nested)
    return False


def _definition_alias_budget(definitions: list[dict]) -> list[int]:
    """One serialized-graph-sized allowance shared by all name-alias checks."""
    size = len(definitions)
    for definition in definitions:
        nodes = definition.get("nodes")
        if isinstance(nodes, list):
            size += len(nodes)
    return [max(1, size)]


def _widgets_as_list(widgets_values: Any) -> list[Any]:
    """Normalize ``widgets_values`` to a list positionally indexable by widget order.

    ComfyUI's own convention is a positional LIST, but some custom nodes —
    VideoHelperSuite's ``VHS_*`` family (e.g. ``VHS_LoadVideo``) — serialize it
    as a NAMED DICT instead: ``{"video": "...", "force_rate": 0, ...}``. Every
    call site in this module indexes ``widgets_values`` by INTEGER position
    against the schema's widget ``order``; a dict is truthy (so a bare
    ``widgets_values or []`` guard doesn't catch it) and indexing it with an int
    raises ``KeyError``, while ``.extend()`` on it raises ``AttributeError``.
    Anything that isn't a list reads as "no positional values known" — mirrors
    ``workflow_to_api.py``'s non-list handling
    (``test_tolerates_non_list_widgets_values``) so the two code paths agree;
    a node whose widgets can't be positionally read shows as unset rather than
    crashing slot extraction or a set-widget write.
    """
    return list(widgets_values) if isinstance(widgets_values, list) else []


def _widgets_as_positional(widgets_values: Any, graph: Graph | None, class_type: str) -> list[Any]:
    """Positional view of ``widgets_values`` that PRESERVES the named-dict form.

    Lists pass through unchanged. The VHS-style dict serialization is projected
    onto the class's default widget order when the catalog knows it — each
    named value lands at its schema position, names the schema doesn't know are
    dropped (they have no positional home), and missing names read as ``None``.
    Group layouts retain the count and selector defaults used by their walk.
    Without a catalog (or an unknown class) this degrades to
    :func:`_widgets_as_list`'s "no positional values known" behavior.

    Use this wherever a graph is in scope (set-widget, apply/replay, capture,
    slot writes): reading a dict as ``[]`` there meant one write silently
    destroyed every sibling value on the node (``{"width": 768, "height": 512,
    "batch_size": 1}`` + set ``batch_size`` → ``[None, None, 4]``).
    """
    if isinstance(widgets_values, list):
        return list(widgets_values)
    if isinstance(widgets_values, dict) and graph is not None:
        morphism = graph.node(class_type)
        if morphism and any(p.is_dynamic_group for p in morphism.inputs):
            values = []
            for entry in _expand_widget_entries(morphism, widgets_values):
                default = None
                if entry.port:
                    if entry.port.is_dynamic_group:
                        default = 0
                    elif _is_dynamic_combo_type(entry.port.type) and entry.port.dynamic_options:
                        default = entry.port.options.default
                values.append(widgets_values.get(entry.name, default))
            return values
        order = graph.widget_order_default(class_type)
        if order:
            return [widgets_values.get(name) for name in order]
    return _widgets_as_list(widgets_values)


# A dynamic combo may nest another dynamic combo among its sub-inputs. Real
# schemas are one or two levels deep; the cap defends the expansion walk
# against a pathological/malicious object_info entry.
_MAX_DYNAMIC_COMBO_DEPTH = 16


@dataclass
class _WidgetEntry:
    """One positional ``widgets_values`` slot in a node's value-aware order.

    ``port`` is ``None`` for a marker slot with no schema port: the
    ``control_after_generate`` seed companion, or a frontend-injected input
    (``frontend_extra_widget_names``). ``frontend_injected`` tells the two
    apart — the companion carries a real user value and is writable; an
    injected ``upload``/``audioUI``/``PREVIEW_3D`` slot is a button, player or
    viewport state with nothing to validate against, and every write surface
    refuses it by name (``frontend_injected_widget_error``). ``owner`` is the
    dotted name of the dynamic combo whose selected option contributed this
    entry (``None`` for top-level inputs) — used to size a combo's sub-span
    when its selector changes.
    """

    name: str
    port: Port | None
    owner: str | None
    frontend_injected: bool = False


def _editable_widget_names(entries: list[_WidgetEntry]) -> list[str]:
    """The names a write surface advertises: every schema-backed slot, in
    positional order — exactly what ``comfy workflow slots`` lists. Marker
    slots are left out: injected ones are refused, and the writable
    ``control_after_generate`` companion is deliberately unadvertised."""
    return [e.name for e in entries if e.port is not None]


def frontend_injected_widget_error(node_type: str, widget: str, available: list[str]) -> ValueError:
    """The refusal every write surface raises for a frontend-injected slot.

    Worded without ``not found`` on purpose: the address resolved, so the
    sibling-suggestion enrichment (``_enrich_resolution_error``) must not fire.
    """
    return ValueError(
        f"widget {widget!r} on {node_type} is frontend-injected (no schema input; "
        f"`comfy workflow slots` never lists it) and is not editable; "
        f"available widgets: {', '.join(available) if available else '(none — all inputs are links)'}"
    )


def _node_declares_input(port_by_name: dict[str, Port], key: Any, node_inputs: dict) -> bool:
    """Whether a node whose ports are ``port_by_name`` declares ``key``.

    The server reads the inputs a class DECLARES (``validate_inputs`` walks
    ``INPUT_TYPES``) and ignores every other key, so this is the one rule that
    decides whether a key can fail a prompt or be followed as an edge. Autogrow
    groups and DynamicGroup controllers take generated dotted slots; a dynamic
    combo takes only the dotted inputs exposed by its current selection. A
    stale key from another selection and a dotted suffix on an ordinary port
    are not declared.
    """
    if not isinstance(key, str):
        return False
    if key in port_by_name:
        return not port_by_name[key].is_dynamic_group
    base = port_by_name.get(key.split(".", 1)[0])
    if base is None:
        return False
    if base.is_autogrow or base.is_dynamic_group:
        return True
    if not base.is_dynamic_combo:
        return False
    # Only a selection that RESOLVED can call a dotted key stale. When the
    # selection is unknowable — link-valued, absent-but-required, an options
    # container this parser can't read, or the depth cap — the server's
    # expansion is unknown, so reading the key as undeclared would demote its
    # real dangling_edge/bad_link_shape error to a warning and stop
    # _declared_link_targets following the edge, which can drop a feeder node
    # out of `reachable` and hide a cycle. Stay conservative there.
    port, unresolved = _resolve_dotted_slot(port_by_name, key, node_inputs)
    return unresolved or port is not None


def _declared_link_targets(node_data: dict, graph: Graph) -> list[str]:
    """The node ids this node links to through keys it actually declares.

    Both graph walks — output-reachability and cycle detection — used to follow
    every two-item list in ``inputs``, so a decoy key could pull a pruned node
    into the validated set or close a cycle that does not exist. Live proof of
    the latter: a graph whose only cycle ran through ``images.extra`` on a
    plain IMAGE input was accepted by the server (200, no node_errors) while
    the validator reported ``dependency_cycle``.

    An unknown class_type keeps the old permissive walk: with no schema there
    is nothing to check a key against, and the unknown class is reported on its
    own.
    """
    node_inputs = node_data.get("inputs")
    if not isinstance(node_inputs, dict):
        return []
    m = graph.node(node_data.get("class_type", "")) if isinstance(node_data.get("class_type"), str) else None
    port_by_name = {p.name: p for p in m.inputs} if m is not None else None
    targets: list[str] = []
    for key, value in node_inputs.items():
        if port_by_name is not None and not _node_declares_input(port_by_name, key, node_inputs):
            continue
        if isinstance(value, list) and len(value) == 2:
            targets.append(str(value[0]))
    return targets


def _resolve_dotted_slot(
    port_by_name: dict[str, Port], dotted: str, node_inputs: dict, *, autogrow_slots: bool = True
) -> tuple[Port | None, bool]:
    """``(port, unresolved)`` for a dotted wire key.

    ``unresolved`` is True only when a dynamic combo on the path gave no basis
    to judge the key at all — the same four cases
    :func:`_check_dynamic_combo_input` reports as unresolved prefixes (a
    link-valued selector, an unreadable or newer ``options`` shape, a resolved
    option with no ``inputs`` dict, and the depth cap), plus a required
    selector that is absent. It is False for a key the current schema and
    selections genuinely do NOT declare, which is the case a caller may treat
    as stale.

    ``autogrow_slots=False`` returns ``(None, False)`` for a key that lands in
    an autogrow group at any depth, for a caller that types those slots from
    the template instead (:func:`_autogrow_slot_ports`).
    """
    base, _, leaf = dotted.partition(".")
    if not leaf:
        return None, False
    port = port_by_name.get(base)
    if port is None:
        return None, False
    return _resolve_dotted_under(port, dotted, node_inputs, 0, autogrow_slots=autogrow_slots)


def _dotted_slot_port(
    port_by_name: dict[str, Port], dotted: str, node_inputs: dict, *, autogrow_slots: bool = True
) -> Port | None:
    """The port a dotted wire key targets: an autogrow slot or a combo sub-input.

    The server type-checks every entry in a node's ``inputs`` by name, dotted
    or not, so ``images.image0`` and ``resize_type.multiplier`` need a type to
    compare against just as much as a top-level name does — including when the
    group is nested under a dynamic combo's selected option
    (``model.images.image0``, ``model.mode.budget``).

    Returns ``None`` when the key resolves to no port to type-check: an unknown
    group, a sub-key left over from another selection, a dotted suffix on an
    ordinary port, or a dynamic-combo selection that could not be resolved at
    all. The server ignores the first three, so none may hard-fail; a caller
    that must tell the resolvable cases apart from the unresolvable one uses
    :func:`_resolve_dotted_slot`.

    An autogrow slot whose group declares no element type is NOT one of those
    cases: it comes back as a ``"*"``-typed port, so the slot keeps its
    structural link checks and accepts any source type — unless
    ``autogrow_slots=False``, which yields ``None`` for every autogrow slot
    (see :func:`_resolve_dotted_slot`).
    """
    return _resolve_dotted_slot(port_by_name, dotted, node_inputs, autogrow_slots=autogrow_slots)[0]


def _resolve_dotted_under(
    port: Port, dotted: str, node_inputs: dict, depth: int, *, autogrow_slots: bool = True
) -> tuple[Port | None, bool]:
    """Walk ``dotted`` down from ``port``, whose name is a prefix of it.

    Returns ``(port, unresolved)`` as :func:`_resolve_dotted_slot` defines them.

    The FULL dotted path is carried the whole way: a nested selector is read
    from ``inputs`` under its own full name (``model.mode``), and a nested
    autogrow group's slots keep every segment (``model.images.image0``).
    Dropping a segment to recurse looked up a name no map is keyed by, which
    silently skipped the check the caller only runs when a port comes back.
    """
    if port.is_dynamic_group:
        suffix = dotted[len(port.name) + 1 :]
        index, sep, field = suffix.partition(".")
        if sep and index.isascii() and index.isdecimal() and (len(index) == 1 or not index.startswith("0")):
            try:
                fields = _dynamic_group_fields(port, f"{port.name}.{index}")
            except DynamicGroupBindingError:
                return None, False
            return next((p for p in fields if p.name == dotted), None), False
        return None, False
    if port.is_autogrow:
        if not autogrow_slots:
            return None, False
        element = port.autogrow_element_type
        if not element:
            # Older/partial catalogs can omit the element schema while still
            # declaring the generated slot. Preserve structural link checks
            # and accept any source type, matching the validator's historical
            # behavior for these otherwise-untyped slots.
            element = "*"
        # A slot carries the group's element type; the slot NAME is checked
        # elsewhere (autogrow_unknown_slot), so an odd name still gets the
        # type comparison the server will make.
        return replace(port, name=dotted, type=element), False
    if port.is_dynamic_combo:
        # Each early return below mirrors one `unresolved` exit of
        # _check_dynamic_combo_input, so the two agree about when a selection
        # is merely UNMATCHED (stale sub-keys, judgeable) and when it is
        # UNKNOWABLE (nothing can be concluded about the sub-keys at all).
        if depth >= _MAX_DYNAMIC_COMBO_DEPTH:
            return None, True
        if port.name not in node_inputs:
            # A required selector that is absent fails at execution and the
            # expansion is a no-op whose shape we cannot name; an OPTIONAL one
            # definitely did not expand, so its dotted keys really are
            # undeclared. Same split _check_dynamic_combo_input makes.
            return None, port.required
        selector = node_inputs[port.name]
        if isinstance(selector, list) and len(selector) == 2:
            # Wired as a link: which option expands is known only at execution.
            return None, True
        if not port.dynamic_options:
            return None, True
        option = next(
            (o for o in port.dynamic_options if _dynamic_combo_key_matches(o.get("key"), selector)),
            None,
        )
        if option is None or not isinstance(option.get("inputs"), dict):
            # No option matched the selection, or the matched one carries no
            # readable sub-input schema — either way there is no sub-input set
            # to check this key against.
            return None, True
        for sub in _dynamic_combo_option_ports(option, port.name):
            if sub.name == dotted:
                return sub, False
            if dotted.startswith(f"{sub.name}."):
                return _resolve_dotted_under(sub, dotted, node_inputs, depth + 1, autogrow_slots=autogrow_slots)
        # The selection resolved and does not declare this key: genuinely stale.
        return None, False
    return None, False


def _dynamic_combo_key_matches(left: Any, right: Any) -> bool:
    """Match the backend DynamicCombo parser's ordinary Python equality."""
    return left == right


def _dynamic_combo_server_key_matches(left: Any, right: Any) -> bool:
    """Compatibility alias for callers that explicitly name server semantics."""
    return _dynamic_combo_key_matches(left, right)


def _dynamic_combo_sub_ports(dynamic_options: list[dict], selector: Any, prefix: str) -> list[Port]:
    """The selected option's sub-inputs as Ports, dotted under ``prefix``.

    Returns ``[]`` when the selector matches no option or the option block is
    malformed. Connection-only sub-inputs (e.g. ``COMFY_AUTOGROW_V3`` image
    lists) are included with ``is_link=True`` so callers can skip them.
    """
    option = next((o for o in dynamic_options if _dynamic_combo_key_matches(o.get("key"), selector)), None)
    return _dynamic_combo_option_ports(option, prefix) if option is not None else []


def _dynamic_combo_option_ports(option: dict, prefix: str) -> list[Port]:
    sub_def = option.get("inputs")
    if not isinstance(sub_def, dict):
        return []
    ports: list[Port] = []
    for section in ("required", "optional"):
        section_def = sub_def.get(section) or {}
        if not isinstance(section_def, dict):
            continue
        for sub_name, sub_spec in section_def.items():
            ports.append(_port_from_spec(f"{prefix}.{sub_name}", sub_spec, section == "required"))
    return ports


def _dynamic_group_fields(port: Port, prefix: str = "") -> list[Port]:
    template = port.options.template
    if not isinstance(template, dict):
        raise DynamicGroupBindingError("DynamicGroup template must be an object")
    fields: list[Port] = []
    for section in ("required", "optional"):
        section_def = template.get(section, {})
        if not isinstance(section_def, dict):
            raise DynamicGroupBindingError(f"DynamicGroup template section {section!r} must be an object")
        fields.extend(
            _port_from_spec(f"{prefix}.{name}" if prefix else name, spec, section == "required")
            for name, spec in section_def.items()
        )
    return fields


def _dynamic_group_widgets(port: Port, prefix: str = "") -> list[Port]:
    widgets: list[Port] = []
    for widget in _dynamic_group_fields(port, prefix):
        widgets.append(widget)
        if widget.options.control_after_generate:
            widgets.append(
                Port(
                    name=f"{widget.name}.0",
                    type="COMBO",
                    enum_values=["fixed", "increment", "decrement", "randomize"],
                    enum_declared=True,
                    options=PortOptions(default="fixed"),
                )
            )
    return widgets


class DynamicGroupBindingError(ValueError):
    pass


def _dynamic_group_row_count(value: Any, available: int, width: int) -> int:
    # A corrupt controller must not allocate a roster larger than the saved data.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or not width or value * width > available:
        raise DynamicGroupBindingError("DynamicGroup row count does not match the saved widget values")
    return value


def _validate_dynamic_group_port(port: Port) -> None:
    minimum = port.options.min if port.options.min is not None else 0
    maximum = port.options.max if port.options.max is not None else 20
    if (
        isinstance(minimum, bool)
        or isinstance(maximum, bool)
        or not isinstance(minimum, int)
        or not isinstance(maximum, int)
        or not 0 <= minimum <= maximum <= 20
        or maximum == 0
    ):
        raise DynamicGroupBindingError(
            f"DynamicGroup bounds under {port.name!r} require integers 0 <= min <= max and 1 <= max <= 20"
        )
    if port.options.force_input or not isinstance(port.name, str) or not port.name or "." in port.name:
        raise DynamicGroupBindingError(f"DynamicGroup controller {port.name!r} must be a non-forced, undotted widget")
    fields = _dynamic_group_fields(port)
    if not fields or any(
        field.is_link
        or field.options.force_input
        or field.is_autogrow
        or field.is_dynamic_group
        or field.is_dynamic_combo
        or field.dynamic_options
        for field in fields
    ):
        raise DynamicGroupBindingError(
            f"DynamicGroup template under {port.name!r} requires non-dynamic widgets without forceInput"
        )
    for widget in [port, *fields]:
        spec = widget.raw_spec
        options = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
        if options.get("defaultInput"):
            raise DynamicGroupBindingError(f"DynamicGroup widget {widget.name!r} must not use defaultInput")
        control = options.get("control_after_generate")
        if widget is not port and control is not None and not isinstance(control, bool):
            raise DynamicGroupBindingError(
                f"DynamicGroup field {widget.name!r} requires a boolean control_after_generate flag"
            )
    names = [field.name for field in fields]
    if any(not isinstance(name, str) or not name or "." in name for name in names):
        raise DynamicGroupBindingError(f"DynamicGroup template under {port.name!r} requires undotted field names")
    if len(names) != len(set(names)):
        raise DynamicGroupBindingError(f"DynamicGroup duplicate template field under {port.name!r}")


def _validate_dynamic_group_schema(m: Morphism) -> None:
    def reject_nested_group(port: Port, depth: int) -> None:
        if depth >= _MAX_DYNAMIC_COMBO_DEPTH:
            return
        for option in port.dynamic_options:
            for sub in _dynamic_combo_option_ports(option, port.name):
                if sub.type.startswith("COMFY_DYNAMICGROUP"):
                    raise DynamicGroupBindingError("CLI does not support DynamicGroup inside DynamicCombo")
                reject_nested_group(sub, depth + 1)

    for port in m.inputs:
        reject_nested_group(port, 0)
        if port.type.startswith("COMFY_DYNAMICGROUP") and not port.is_dynamic_group:
            raise DynamicGroupBindingError(f"unsupported DynamicGroup schema {port.type!r} on {m.id}")
        if not port.is_dynamic_group:
            continue
        if any(p.name.startswith(f"{port.name}.") for p in m.inputs):
            raise DynamicGroupBindingError(f"DynamicGroup generated-name collision under {port.name!r} on {m.id}")
        _validate_dynamic_group_port(port)


def _validate_dynamic_group_layout(node: dict, m: Morphism) -> list[_WidgetEntry] | None:
    _validate_dynamic_group_schema(m)
    if not any(p.is_dynamic_group for p in m.inputs):
        return None
    values = node.get("widgets_values")
    form = node.get("widgets_values_form")
    source = values
    if "widgets_values_form" in node:
        if not isinstance(form, dict) or set(form) != {"order"}:
            raise DynamicGroupBindingError("widgets_values_form must contain only an order array")
        order = form["order"]
        if not isinstance(order, list) or not order or any(not isinstance(n, str) or not n for n in order):
            raise DynamicGroupBindingError("widgets_values_form.order must be a non-empty array of widget names")
        if isinstance(values, list):
            if len(values) != len(order):
                raise DynamicGroupBindingError("widgets_values_form length does not match widgets_values")
            source = dict(zip(order, values))
        elif isinstance(values, dict):
            if len(order) != len(set(order)) or any(n not in values for n in order):
                raise DynamicGroupBindingError("widgets_values_form has duplicated or missing named values")
        else:
            raise DynamicGroupBindingError("widgets_values_form requires array or object widgets_values")
    saved_names = saved_widget_order(node)
    entries = _expand_widget_entries(
        m,
        source if isinstance(source, (list, dict)) else [],
        saved_widget_names=saved_names,
    )
    saved_length = len(values) if isinstance(values, list) else len(form["order"]) if form is not None else None
    if saved_length is not None:
        while len(entries) > saved_length and entries[-1].frontend_injected:
            entries.pop()
    if form is not None and form["order"] != [e.name for e in entries]:
        raise DynamicGroupBindingError("widgets_values_form does not match the available DynamicGroup schema")
    if isinstance(values, list) and len(entries) != len(values):
        raise DynamicGroupBindingError("DynamicGroup schema does not match the saved widget values")
    for index, entry in enumerate(entries):
        if entry.owner is None or entry.port is None or entry.port.raw_spec is not None:
            continue
        if isinstance(source, dict) and entry.name not in source:
            continue
        companion = source[entry.name] if isinstance(source, dict) else source[index]
        if entry.port.validate_shape(companion) or entry.port.validate_catalog(companion):
            raise DynamicGroupBindingError(f"DynamicGroup companion {entry.name!r} must use a supported control mode")
    return entries


class SavedWidgetLayoutError(ValueError):
    """A recorded positional widget layout cannot be reconciled safely."""


def saved_sub_order(saved_widget_names: list[str] | None, parent: str, sub_names: list[str]) -> list[str] | None:
    """Reorder a dynamic combo's selected sub-input names to the SAVED layout.

    A ``COMFY_DYNAMICCOMBO_V3`` selector's chosen option contributes its
    sub-inputs as contiguous ``widgets_values`` slots right after the selector
    (``dynamicComboWidget.updateWidgets`` -> ``addNodeInput``), and the saved
    graph names them on its ``inputs[]`` entries, dotted and in that order. The
    option's sub-input list in today's catalog is only today's layout, so an
    option that has since gained a sub-input shifts every later slot.

    ``saved_widget_names`` is the node's recorded widget order (the ``widget``
    markers on ``inputs[]``). Returns the dotted children of ``parent`` in that
    order, or ``None`` to mean "no usable saved layout, use the catalog order":

    * nothing recorded for this parent;
    * a recorded child the current option no longer declares, so the two
      layouts disagree beyond repair from here;
    * the recorded order already equals the catalog order.

    Returns ONLY the saved names, in saved order. A sub the save did not name
    owns no ``widgets_values`` slot, because the node the file describes did not
    have that widget: emitting it anyway is what shifted every later slot. The
    caller re-adds the subs that own no slot regardless (connection-only ones),
    since dropping those would change the emitted input set.

    A descendant of a NESTED selector (``model.variant.width`` under
    ``model.variant``) is skipped rather than treated as a disagreement: it is
    not this level's slot, and the recursive walk orders it with the nested
    selector as its own parent. A repeated name is taken once, at its first
    position.

    Shared by the converter (``workflow_to_api._saved_sub_order``) and the
    value-aware widget order an edit indexes by (``_expand_widget_entries``).
    They resolved this independently and disagreed: on a pre-``auto_upscale``
    Seedance save, ``set-widget seed`` wrote the slot holding ``seed``'s
    ``control_after_generate`` marker and left the seed untouched.
    """
    if not saved_widget_names or not sub_names:
        return None
    declared: dict[str, int] = {}
    for name in sub_names:
        declared[name] = declared.get(name, 0) + 1
    prefix = f"{parent}."
    ordered: list[str] = []
    seen: dict[str, int] = {}
    for name in saved_widget_names:
        if not isinstance(name, str) or not name.startswith(prefix):
            continue
        if name not in declared:
            head = name[len(prefix) :].split(".", 1)[0]
            direct_parent = f"{prefix}{head}"
            if direct_parent in declared:
                occurrence = seen.get(direct_parent, 0)
                if occurrence < declared[direct_parent]:
                    seen[direct_parent] = occurrence + 1
                    ordered.append(direct_parent)
                continue
            raise SavedWidgetLayoutError(
                f"saved widget {name!r} under {parent!r} is absent from the current catalog layout"
            )
        occurrence = seen.get(name, 0)
        if occurrence >= declared[name]:
            # A duplicated marker cannot create another positional occurrence.
            continue
        seen[name] = occurrence + 1
        ordered.append(name)
    if not ordered:
        return None
    return None if ordered == sub_names else ordered


def saved_widget_order(
    node: dict | None,
    graph: Graph | None = None,
    class_type: str | None = None,
) -> list[str] | None:
    """The widget names a SAVED node records on its ``inputs[]`` entries, in order.

    ``widgets_values_form.order`` is the explicit A24 layout and wins when it
    exactly describes a positional array. A name-keyed value object needs no
    positional recovery, so input markers are ignored for it.

    Legacy arrays may instead record their layout through ``inputs[].widget``.
    When a graph is supplied, trust those markers only if expanding with them
    accounts for the complete positional array. CLI-built nodes can acquire a
    single marker when one widget is promoted or connected; treating that
    partial marker set as a complete save layout drops unrelated combo slots.
    """
    if not isinstance(node, dict):
        return None
    values = node.get("widgets_values")
    form = node.get("widgets_values_form")
    if isinstance(values, list) and isinstance(form, dict):
        order = form.get("order")
        if (
            set(form) == {"order"}
            and isinstance(order, list)
            and len(order) == len(values)
            and all(isinstance(name, str) and name for name in order)
            and len(order) == len(set(order))
        ):
            return list(order)
        return None
    if isinstance(values, dict):
        return None
    raw = node.get("inputs")
    if not isinstance(raw, list):
        return None
    names = [
        inp["name"] for inp in raw if isinstance(inp, dict) and inp.get("widget") and isinstance(inp.get("name"), str)
    ]
    if not names:
        return None
    if graph is not None and isinstance(values, list):
        morphism = graph.node(class_type or str(node.get("type", "")))
        if morphism is None:
            return None
        entries = _expand_widget_entries(morphism, values, saved_widget_names=names)
        if len(entries) != len(values):
            return None
    return names


def _expand_widget_entries(
    m: Morphism,
    widgets_values: list[Any] | dict[str, Any],
    *,
    first_key: bool = False,
    sub_links: list[Port] | None = None,
    saved_widget_names: list[str] | None = None,
) -> list[_WidgetEntry]:
    """Flatten a node's widget ports into one entry per ``widgets_values`` slot.

    Walks declared ports in order; at a dynamic combo it reads the current
    selector from that combo's own positional slot and expands the matching
    option's widget-like sub-inputs in place (recursing for nested dynamic
    combos; connection sub-inputs contribute no slot). A control-flagged input
    — top-level or sub — is followed by its ``control_after_generate`` marker
    slot, exactly as the frontend serializes it.

    ``first_key=True`` selects every dynamic combo's declared default, falling
    back to its first option, instead of reading ``widgets_values`` — the
    layout of a FRESH node, which is what the static catalog (``widget_order_default``) and ``add_node``
    (``widget_defaults``) publish. One walk for both keeps them from ever
    disagreeing with the value-aware order ``set-widget`` indexes by.

    ``sub_links`` collects the connection-only sub-inputs the selected options
    contribute (``COMFY_AUTOGROW_V3`` groups, ``GEMINI_INPUT_FILES``…) — they
    own no slot, but the wiring side needs to know they exist.
    """
    _validate_dynamic_group_schema(m)
    entries: list[_WidgetEntry] = []

    def saved_value(name: str, index: int, default: Any = None) -> Any:
        if isinstance(widgets_values, dict):
            return widgets_values.get(name, default)
        return widgets_values[index] if index < len(widgets_values) else default

    def emit(name: str, port: Port, owner: str | None, depth: int) -> None:
        entries.append(_WidgetEntry(name=name, port=port, owner=owner))
        if port.is_dynamic_group:
            idx = len(entries) - 1
            fields = _dynamic_group_widgets(port)
            if first_key:
                count = int(port.options.min or 0)
            elif isinstance(widgets_values, dict):
                field_names = {field.name for field in _dynamic_group_fields(port)}
                rows: set[str] = set()
                for key in widgets_values:
                    if not isinstance(key, str) or not key.startswith(f"{name}."):
                        continue
                    row, separator, field_name = key[len(name) + 1 :].partition(".")
                    if (
                        separator
                        and field_name in field_names
                        and row.isascii()
                        and row.isdecimal()
                        and (len(row) == 1 or not row.startswith("0"))
                    ):
                        rows.add(row)
                if rows and name not in widgets_values:
                    raise DynamicGroupBindingError(f"DynamicGroup controller {name!r} is missing for saved rows")
                count = _dynamic_group_row_count(saved_value(name, idx, 0), len(rows), 1)
                limit = str(count)
                count = _dynamic_group_row_count(count, sum((len(row), row) < (len(limit), limit) for row in rows), 1)
            else:
                count = _dynamic_group_row_count(saved_value(name, idx, 0), len(widgets_values) - idx - 1, len(fields))
            for row in range(count):
                for sub in _dynamic_group_widgets(port, f"{name}.{row}"):
                    entries.append(_WidgetEntry(name=sub.name, port=sub, owner=name))
        elif port.dynamic_options and _is_dynamic_combo_type(port.type):
            if depth >= _MAX_DYNAMIC_COMBO_DEPTH:
                return
            idx = len(entries) - 1
            if first_key:
                selector = _widget_default(port)
            else:
                default = _widget_default(port) if port.options.default is not None else None
                selector = saved_value(name, idx, default)
            subs = _dynamic_combo_sub_ports(port.dynamic_options, selector, name)
            order = saved_sub_order(saved_widget_names, name, [s.name for s in subs])
            if order is not None:
                remaining = list(subs)
                kept: list[Port] = []
                for saved_name in order:
                    index = next((i for i, sub in enumerate(remaining) if sub.name == saved_name), None)
                    if index is not None:
                        sub = remaining.pop(index)
                        if sub.is_link:
                            raise SavedWidgetLayoutError(
                                f"saved widget {saved_name!r} is connection-only in the current catalog layout"
                            )
                        kept.append(sub)
                # A sub the save never named owns no slot. Connection-only subs
                # own none either way, so carrying them keeps `sub_links`
                # complete without moving any positional index.
                kept += [sub for sub in remaining if sub.is_link]
                subs = kept
            for sub in subs:
                if sub.is_link:
                    if sub_links is not None:
                        sub_links.append(sub)
                    continue
                emit(sub.name, sub, name, depth + 1)
        elif _has_control_after_generate_slot(port):
            entries.append(_WidgetEntry(name="control_after_generate", port=None, owner=owner))

    buttons = load_3d_button_slots(m, widgets_values)
    for p in m.inputs:
        if p.is_link:
            continue
        if buttons and p.type == "LOAD_3D":
            for name, _value in buttons:
                entries.append(_WidgetEntry(name=name, port=None, owner=None, frontend_injected=True))
        emit(p.name, p, None, 0)
    for name in frontend_extra_widget_names(m):
        entries.append(_WidgetEntry(name=name, port=None, owner=None, frontend_injected=True))
    return entries


def _node_widget_slots(node: dict, prefix: str, graph: Graph, warnings: list[dict] | None = None) -> list[dict]:
    """Surface a regular node's widget inputs as slots under ``prefix``.

    ``prefix`` is the addressable node path (``"3"`` at top level, ``"10:9"``
    inside a subgraph). Returns one slot per widget input the schema knows
    about — including a dynamic combo's selector (enum = its option keys) and
    the selected option's ``<name>.<sub>`` sub-inputs. Returns ``[]`` for
    nodes whose type isn't in object_info.

    A save whose recorded layout the current catalog cannot reconcile
    (:class:`SavedWidgetLayoutError`) also yields ``[]``, with the reason
    appended to ``warnings``. It owns no RESOLVABLE positions, and re-deriving
    them from today's order is the misalignment reading the saved layout exists
    to prevent — so this node advertises nothing rather than a guess. It is
    reported per node instead of raised because a read must not lose the whole
    graph to one stale node: every other node still lists, which is what lets a
    caller see the offending node at all.
    """
    node_type = node.get("type", "")
    m = graph.node(node_type)
    if m is None:
        return []
    _validate_dynamic_group_layout(node, m)
    widgets = _widgets_as_positional(node.get("widgets_values"), graph, node_type)
    slots: list[dict] = []
    try:
        saved_names = saved_widget_order(node, graph, node_type)
        entries = _expand_widget_entries(m, widgets, saved_widget_names=saved_names)
    except SavedWidgetLayoutError as exc:
        if warnings is not None:
            warnings.append(
                {
                    "code": "saved_widget_layout_unreadable",
                    "message": f"node {prefix}: {exc}; its slots are not listed",
                    "instance_id": prefix,
                    "node_type": node_type,
                }
            )
        return []
    for idx, entry in enumerate(entries):
        if entry.port is None:  # control_after_generate / injected marker — not a slot
            continue
        current = widgets[idx] if idx < len(widgets) else None
        slot = {
            "address": f"{prefix}.{entry.name}",
            "name": entry.name,
            "type": entry.port.type,
            "current_value": current,
            "instance_id": prefix,
            "node_type": node_type,
        }
        if entry.port.enum_values:
            slot["enum"] = list(entry.port.enum_values)
        # A widget converted to an input and wired: the link supplies the value
        # at run time and the stored widget value is inert — say so, so a
        # caller edits the source instead (the same rule promoted widgets
        # follow across a subgraph boundary).
        linked = next(
            (
                i.get("link")
                for i in node.get("inputs") or []
                if isinstance(i, dict)
                and isinstance(i.get("widget"), dict)
                and i["widget"].get("name") == entry.name
                and i.get("link") is not None
            ),
            None,
        )
        if linked is not None:
            slot["linked_from"] = linked
        slots.append(slot)
    return slots


def _extract_frontend_slots(workflow: dict, graph: Graph, warnings: list[dict] | None = None) -> list[dict]:
    """Walk workflow nodes and extract tweakable slots.

    For every node we surface its widget inputs at ``<nodePath>.<input>``. When
    a node is a *subgraph instance* (its ``type`` is a UUID matching a def under
    ``definitions.subgraphs``) we additionally recurse INTO the definition and
    surface every interior node's widget inputs under a nested, instance-scoped
    address (``<instanceId>:<interiorId>.<input>``, recursing for deeper
    subgraphs). This is what lets an agent slot-edit a fetched gallery template
    whose editable prompt/seed/image live inside an opaque UUID subgraph.

    Curated subgraph ``inputs[]`` (the proxy parameter list) are still exposed
    at ``<instanceId>.<name>`` for backward compatibility, but the recursion
    means an agent is never stranded when those proxies are missing or dangle
    (fetched templates routinely point proxyWidgets at deleted interior ids).

    ``warnings``, when given, collects the per-node reasons a node advertised no
    slots at all (an unreconcilable saved layout). The walk continues past such
    a node, so one stale save costs its own slots and nothing else.
    """
    defs_by_id = _subgraph_defs_by_id(workflow)
    slots: list[dict] = []
    seen_addrs: set[str] = set()
    checked_duplicates: set[str] = set()

    def add(slot: dict) -> None:
        addr = slot["address"]
        if addr in seen_addrs:
            iid = slot["instance_id"]
            if warnings is not None and iid not in checked_duplicates:
                checked_duplicates.add(iid)
                try:
                    node_address.split_node_address(workflow, iid)
                except node_address.AmbiguousNodeAddress as e:
                    warnings.append({"code": e.code, "message": str(e), "instance_id": iid, "details": e.details})
            return
        seen_addrs.add(addr)
        slots.append(slot)

    from comfy_cli.cql import promoted as _promoted

    def walk(nodes: list, prefix: str, depth: int, exclude: set[tuple[str, str]], scope: dict) -> None:
        if depth > _MAX_SUBGRAPH_DEPTH:
            return
        for node in nodes:
            if not isinstance(node, dict):
                continue
            node_id = str(node.get("id", ""))
            node_path = node_address.qualify(prefix, node_id)
            node_type = node.get("type", "")
            sg = defs_by_id.get(node_type)
            if sg is None:
                for slot in _node_widget_slots(node, node_path, graph, warnings):
                    if (node_id, slot["name"]) not in exclude:
                        add(slot)
                continue

            # Subgraph instance. Its promoted widgets are advertised at the
            # instance address (``57.width``) — the value the frontend runs
            # lives on the host (cql.promoted), so the interior widget behind
            # a promotion is NOT advertised: ``57:13.width`` is exactly the
            # "layer 2" address whose edits the surface overrides. Every
            # other interior widget is reachable at ``<instance>:<inner>.<w>``
            # (recursing for nested instances). A legacy template whose
            # curated surface comes entirely from ``proxyWidgets`` (nothing
            # linked) keeps its hand-picked view without recursion.
            declared, fully_curated = _declared_subgraph_slots(node, sg, node_path, graph, workflow, scope)
            for slot in declared:
                if (node_id, slot["name"]) not in exclude:
                    add(slot)
            promoted = [p for p in _promoted.promoted_inputs(sg, defs_by_id) if p.is_widget]
            if fully_curated and not promoted:
                continue
            hidden = {(str(p.source_node), str(p.source_widget or p.source_input)) for p in promoted}
            # …and the interior widgets a pending legacy repair will own.
            hidden |= _promoted.planned_hidden_sources(workflow, node, graph, defs_by_id)
            walk(sg.get("nodes") or [], node_path, depth + 1, hidden, sg)

    walk(workflow.get("nodes") or [], "", 0, set(), workflow)
    return slots


# Sentinel returned by _resolve_proxy_value when a proxy entry is genuinely
# unresolvable (interior node missing, widget name not in the node's order, or
# index past the end of widgets_values).  Callers must use ``is _UNRESOLVED``
# to distinguish this from a legitimately-null widget value (e.g. seed saved as
# None, or an optional image input that has not yet been set).
_UNRESOLVED = object()


def _declared_subgraph_slots(
    instance: dict,
    sg: dict,
    instance_id: str,
    graph: Graph,
    workflow: dict | None = None,
    scope: dict | None = None,
) -> tuple[list[dict], bool]:
    """Build slots for a subgraph instance's promoted inputs.

    A declared input that a boundary link feeds into an interior widget is a
    promoted WIDGET (``cql.promoted``): its address is ``<instance>.<name>``
    and its current value is the one the frontend runs — the host instance's
    own value when materialized, else the interior default. When an outside
    link feeds the instance input, the slot says so (``linked_from``): a
    write must then go to that source node. Socket-only inputs (``VIDEO``…)
    are link slots, not widget slots. A declared input the definition does
    not back with a link falls back to the legacy ``proxyWidgets`` route.

    Returns ``(slots, fully_curated)`` where ``fully_curated`` is True only when
    at least one widget slot exists and EVERY one resolved to a value (so the
    curated surface is complete and the caller can skip recursion).
    """
    from comfy_cli.cql import promoted as _promoted

    declared: list[dict] = []
    any_declared = False
    all_resolved = True
    defs = _subgraph_defs_by_id(workflow) if workflow is not None else {}
    promoted_by_name = _promoted._promoted_name_index(_promoted.promoted_inputs(sg, defs))
    for inp in sg.get("inputs") or []:
        if not isinstance(inp, dict):
            continue
        inp_name = _promoted._input_name(inp.get("name"))
        if not inp_name:
            continue
        pi = promoted_by_name.get(inp_name)
        linked_from = None
        if pi is not None and pi.is_widget and workflow is not None:
            current = _promoted.host_value(instance, pi)
            if current is _promoted.UNSET:
                current = _promoted.source_value(workflow, sg, pi, graph, defs)
            if current is _promoted.UNSET:
                current = _UNRESOLVED
            # Only a LIVE link counts (the workflow's for a top-level instance,
            # the containing definition's for a nested one); a dangling id is
            # what the frontend drops on load, so the host value runs.
            linked_from = _promoted.live_external_link(scope if scope is not None else workflow, instance, inp_name, sg)
        elif pi is not None and pi.is_widget:
            current = _UNRESOLVED
        else:
            legacy = _resolve_proxy_value(instance, sg, inp_name, graph)
            if legacy is _UNRESOLVED and pi is not None and not pi.is_widget and pi.source_node is None:
                # Declared but unbacked and unproxied — a socket or a dangling
                # declaration. Not a widget slot either way.
                continue
            current = legacy
        any_declared = True
        if current is _UNRESOLVED:
            all_resolved = False
            continue
        inp_type = inp.get("type", {})
        slot = {
            "address": f"{instance_id}.{inp_name}",
            "name": inp_name,
            "type": inp_type if isinstance(inp_type, str) else str(inp_type),
            "current_value": current,
            "instance_id": instance_id,
            "node_type": instance.get("type", ""),
        }
        if linked_from is not None:
            slot["linked_from"] = linked_from
        if pi is not None and pi.is_widget:
            source_address = _promoted_source_address(
                instance_id, sg, pi, defs, graph, instance, scope if scope is not None else workflow
            )
            if source_address is not None:
                slot["source_address"] = source_address
        declared.append(slot)
    if workflow is not None:
        # Legacy ``proxyWidgets`` promotions the definition does not back
        # yet: the frontend repairs them into linked inputs on load, so they
        # are advertised where they will live — ``<instance>.<name>`` with the
        # value the frontend shows (legacy host value, else the interior
        # source). Reads never mutate; the first write performs the repair.
        advertised = {s["name"] for s in declared}
        for entry in _promoted.plan_proxy_migration(workflow, instance, graph, defs):
            if not entry.repairable or entry.name in advertised:
                continue
            advertised.add(entry.name)
            any_declared = True
            current = _promoted.entry_effective_value(workflow, sg, entry, graph, defs)
            if current is _promoted.UNSET:
                all_resolved = False
                continue
            slot = {
                "address": f"{instance_id}.{entry.name}",
                "name": entry.name,
                "type": str(entry.type),
                "current_value": current,
                "instance_id": instance_id,
                "node_type": instance.get("type", ""),
            }
            # A primitive bypass's value lives on an interior PrimitiveNode
            # that may feed several widgets; source_address names one concrete
            # widget, so these rows omit it (documented in SKILL.md).
            if entry.plan == _promoted.PLAN_CREATE:
                source_address = _promoted_source_address(
                    instance_id,
                    sg,
                    entry.as_promoted_input(sg),
                    defs,
                    graph,
                    instance,
                    scope if scope is not None else workflow,
                )
                if source_address is not None:
                    slot["source_address"] = source_address
            declared.append(slot)
    return declared, (any_declared and all_resolved)


def _promoted_source_address(
    instance_id: str,
    sg: dict,
    pi: Any,
    defs: dict[str, dict],
    graph: Graph,
    instance: dict | None = None,
    scope: dict | None = None,
) -> str | None:
    """``<instance>:<interior>[:<deeper>…].<widget>`` — the concrete interior
    widget a promoted row stands for, through any nested promotion chain.
    Informational only: the row is still edited at ``<instance>.<name>``.
    ``None`` when the chain does not resolve to a live interior widget: a
    missing interior node, or a widget the catalog says that class lacks (a
    class the catalog does not know is trusted as saved). A dynamic-combo
    sub-widget is checked against the option execution selects — a promoted
    selector's host value (``instance`` in ``scope``) over the interior one."""
    from comfy_cli.cql import promoted as _promoted

    target = _promoted.deepest_source(sg, pi, defs)
    if target is None:
        return None
    path, widget = target
    class_type, port = promoted_source_port(sg, pi, defs, graph)
    if port is None:
        if not class_type:
            return None
        m = graph.node(class_type)
        if m is not None:
            # A dynamic-combo sub-widget (``model.size_preset``) is not a
            # top-level port; its selector is.
            head = widget.split(".", 1)[0]
            if head == widget or not any(p.name == head and p.is_dynamic_combo for p in m.inputs):
                return None
            # …and only the SELECTED option's sub-widgets exist on the node.
            node = _promoted_source_node(sg, path, defs)
            values = _widgets_as_positional(node.get("widgets_values") if node else None, graph, class_type)
            selected = _promoted_selector_value(instance, scope, sg, path, head, defs)
            order = graph.widget_order_for_node(class_type, values)
            if selected is not _promoted.UNSET and head in order and order.index(head) < len(values):
                values = list(values)
                values[order.index(head)] = selected
                order = graph.widget_order_for_node(class_type, values)
            if widget not in order:
                return None
    return f"{node_address.format_execution_id([instance_id, *path])}.{widget}"


def _promoted_selector_value(
    instance: dict | None, scope: dict | None, sg: dict, path: list[str], selector: str, defs: dict[str, dict]
) -> Any:
    """The host value execution writes over the interior dynamic-combo
    ``selector`` at the end of ``path`` when that selector is itself promoted
    — outermost host first, as the converter's overlay lets an outer host win.
    :data:`promoted.UNSET` when no host materializes it, or when a live link
    feeds it (its value is only known at run time), so the caller keeps the
    interior's saved selection."""
    from comfy_cli.cql import promoted as _promoted

    current_instance, current_scope, current_sg = instance, scope, sg
    for depth in range(len(path)):
        if current_instance is None or current_scope is None:
            break
        remaining = path[depth:]
        for spi in _promoted.promoted_inputs(current_sg, defs):
            if not spi.is_widget or _promoted.deepest_source(current_sg, spi, defs) != (remaining, selector):
                continue
            if _promoted.live_external_link(current_scope, current_instance, spi.name, current_sg) is not None:
                return _promoted.UNSET
            value = _promoted.host_value(current_instance, spi)
            if value is not _promoted.UNSET:
                return value
        inner = _promoted._inner_node(current_sg, remaining[0])
        inner_def = defs.get(str(inner.get("type", ""))) if inner is not None else None
        if inner_def is None:
            break
        current_instance, current_scope, current_sg = inner, current_sg, inner_def
    return _promoted.UNSET


def _promoted_source_node(sg: dict, path: list[str], defs: dict[str, dict]) -> dict | None:
    """The terminal interior node at the end of a promoted source ``path``,
    descending into nested subgraph definitions; ``None`` if any hop is missing."""
    from comfy_cli.cql import promoted as _promoted

    current_sg = sg
    node: dict | None = None
    for seg in path:
        node = _promoted._inner_node(current_sg, seg)
        if node is None:
            return None
        nxt = defs.get(str(node.get("type", "")))
        if nxt is not None:
            current_sg = nxt
    return node


def promoted_source_port(sg: dict, pi: Any, defs: dict[str, dict], graph: Graph) -> tuple[str, Port | None]:
    """``(interior class, Port)`` of the concrete widget behind promoted input
    ``pi`` — the schema a host value is validated against."""
    from comfy_cli.cql import promoted as _promoted

    target = _promoted.deepest_source(sg, pi, defs)
    if target is None:
        return "", None
    path, widget = target
    node = _promoted_source_node(sg, path, defs)
    if node is None:
        return "", None
    class_type = str(node.get("type", ""))
    m = graph.node(class_type)
    if m is None:
        return class_type, None
    return class_type, next((p for p in m.inputs if p.name == widget), None)


def promoted_box_port(pi: Any, host_name: str) -> Port | None:
    """The BOUNDING_BOX port a promoted host write is checked against, named as
    the host shows it, or ``None`` when the input declares another type.

    Decided by the subgraph input's declared type alone, never the catalog, so
    a replica with or without the source's schema stores the same value.
    """
    return Port(name=host_name, type="BOUNDING_BOX") if getattr(pi, "type", None) == "BOUNDING_BOX" else None


def _resolve_proxy_value(instance: dict, subgraph: dict, input_name: str, graph: Graph):
    """Navigate proxyWidgets to find the current widget value.

    Returns the widget's current value (which may be ``None`` for a
    legitimately-null widget) or the module-level ``_UNRESOLVED`` sentinel when
    the proxy entry points at a missing/dangling interior node, when the widget
    name is absent from the node's widget order, when the interior node's saved
    widget layout cannot be reconciled with the current catalog, or when the
    index is past the end of ``widgets_values``.  Callers must use
    ``is _UNRESOLVED`` to test for the unresolvable case so that a real ``None``
    value is preserved.
    """
    proxy = (instance.get("properties") or {}).get("proxyWidgets") or []
    for entry in proxy:
        if not isinstance(entry, list) or len(entry) < 2:
            continue
        name = entry[1] if isinstance(entry[1], str) else str(entry[1])
        if name != input_name:
            continue
        interior_id = str(entry[0])
        for inode in subgraph.get("nodes") or []:
            if not isinstance(inode, dict) or str(inode.get("id", "")) != interior_id:
                continue
            interior_class = inode.get("type", "")
            widgets = _widgets_as_positional(inode.get("widgets_values"), graph, interior_class)
            try:
                saved_names = saved_widget_order(inode, graph, interior_class)
                order = graph.widget_order_for_node(interior_class, widgets, saved_names)
            except SavedWidgetLayoutError:
                # The save records a layout today's catalog cannot reconcile, so
                # this proxy's slot position is unknown — which is exactly what
                # the sentinel means. Reading it off the catalog order instead
                # would hand back a neighbour's value.
                return _UNRESOLVED
            try:
                idx = order.index(name)
            except ValueError:
                return _UNRESOLVED
            return widgets[idx] if idx < len(widgets) else _UNRESOLVED
        break
    return _UNRESOLVED


def _update_named_widget_value(node: dict, order: list[str], input_name: str, value: Any) -> None:
    """Keep the frontend's name-keyed ``widgets_values_named`` register coherent.

    Implements **Amendment A23** (``comfy-multi-player``
    ``docs/multiplayer-schema.md``, 2026-10-02), which this package was not
    maintaining outside DynamicGroup nodes: a ``set-widget`` published the new
    value positionally while leaving the PRE-OP value in the name register, so a
    consumer restoring by name reverted the write on reload. The frontend writes
    that register on every save and prefers it when restoring, so the register
    going stale is a real divergence, not a cosmetic one.

    A23's three gates, in its own order, and the reasoning is its own:

    1. The register must already be stored as a **name-keyed object**. A foreign
       producer's array is left alone rather than reshaped.
    2. It must already **carry this name**. "A register that does not hold the
       name is not stale for it, and inventing an entry would publish a value the
       producer deliberately omitted."
    3. The addressed pair must be the name's **final occurrence**, evaluated
       against the layout AFTER the write. A serializer writing in widget order
       leaves the final same-named widget's value in the register, so one slot
       cannot hold two values. An earlier occurrence must leave it untouched:
       writing there "replaces the final occurrence's value with an earlier
       one's — a corrupt read rather than a stale one."

    This package addresses a widget by name and writes its FIRST occurrence
    (``order.index``), so gate 3 reduces to "the name occurs exactly once". A
    duplicated name means the write did not land on the final occurrence, and the
    register is correctly left as it is rather than updated or dropped.

    Finality is false whenever the layout cannot be resolved — an empty or absent
    order — matching A23: "a node whose layout this package cannot resolve has no
    projected position to be final at."
    """
    stored = node.get("widgets_values_named")
    if not isinstance(stored, dict):
        return
    if input_name not in stored:
        return
    if not order or order.count(input_name) != 1:
        return
    stored[input_name] = value


def _write_widget(node: dict, input_name: str, value: Any, graph: Graph, *, extend: bool) -> list[dict]:
    """Write ``value`` into ``node``'s ``widgets_values`` slot for ``input_name``.

    Validates against the node's schema and returns catalog warnings. ``extend``
    pads a short widget list for top-level direct edits (matches prior behavior);
    interior subgraph nodes always carry a full widget list and are not padded.

    Dynamic combos: the positional order is value-aware, so a selected option's
    sub-inputs (``model.size_preset``) address their real slots. Writing the
    selector itself to a different option rebuilds the node's sub-widget roster
    (see ``_write_dynamic_combo_selector``); a ``<combo>.<sub>`` address that
    doesn't exist under the current selector returns a warning without writing.
    """
    node_type = node.get("type", "")
    m = graph.node(node_type)
    if m is None:
        raise ValueError(f"unknown node type {node_type!r} for node {node.get('id')}")
    group_entries = _validate_dynamic_group_layout(node, m)
    has_group = group_entries is not None
    if has_group and "widgets_values_named" in node and not isinstance(node["widgets_values_named"], dict):
        raise ValueError("widgets_values_named must be an object before editing widgets")
    raw_values = node.get("widgets_values")
    # Stage normalization, padding, and selector defaults locally. A refused or
    # invalid write promises that nothing changed, so none of this may reach the
    # node before the target exists and its value has validated.
    widgets = list(_widgets_as_positional(node.get("widgets_values"), graph, node_type))
    # The canvas would load a legacy button run into viewport/width/height, so
    # an edit writes the node back in the frontend's four-widget shape. This runs
    # before the saved-layout read below because it can refuse the edit outright,
    # and because everything downstream expands against this `widgets` list.
    legacy_widgets = widgets
    widgets = strip_legacy_load_3d_buttons(m, widgets)
    if widgets is not legacy_widgets:
        # The legacy order still names the button slots; refuse them with the
        # same diagnostic a current node gives, not a generic "not found".
        legacy_entries = _expand_widget_entries(m, legacy_widgets)
        if any(e.frontend_injected and e.name == input_name for e in legacy_entries):
            raise frontend_injected_widget_error(node_type, input_name, _editable_widget_names(legacy_entries))
    # `widgets_values` is positional against the layout the node was SAVED with,
    # which its `inputs[].widget` markers record. Expanding a dynamic combo's
    # option from today's catalog instead put every slot after an added
    # sub-input one place out, so the write landed on a neighbour.
    saved_names = saved_widget_order(node, graph, node_type)
    if extend:
        button_defaults = dict(load_3d_button_slots(m, widgets))

        def entry_default(entry: _WidgetEntry) -> Any:
            if entry.port is not None:
                if (
                    entry.port.dynamic_options
                    and _is_dynamic_combo_type(entry.port.type)
                    and _declared_dynamic_default(entry.port) is None
                ):
                    return None
                return _widget_default(entry.port)
            if entry.name == "control_after_generate":
                return "fixed"
            return button_defaults.get(entry.name)

        # A truncated positional array can omit a dynamic selector while its
        # declared default makes a nested sub-widget virtually addressable.
        # Materialize every missing selector ancestor first; otherwise padding
        # writes the sub-value beside ``None`` and the next layout drops or
        # reinterprets it.
        materialized_selectors: set[str] = set()
        while True:
            entries_now = _expand_widget_entries(m, widgets, saved_widget_names=saved_names)
            target_idx = next((idx for idx, entry in enumerate(entries_now) if entry.name == input_name), None)
            missing = next(
                (
                    (idx, entry.port)
                    for idx, entry in enumerate(entries_now)
                    if idx >= len(widgets)
                    and entry.port is not None
                    and entry.port.dynamic_options
                    and _is_dynamic_combo_type(entry.port.type)
                    and entry.port.options.default is not None
                    and (input_name.startswith(f"{entry.name}.") or (target_idx is not None and idx < target_idx))
                ),
                None,
            )
            if missing is None:
                break
            selector_idx, selector = missing
            selector_name = entries_now[selector_idx].name
            if selector_name in materialized_selectors:
                raise ValueError(f"could not stabilize dynamic-combo layout for {node_type}")
            materialized_selectors.add(selector_name)
            for gap_idx in range(len(widgets), selector_idx):
                widgets.append(entry_default(entries_now[gap_idx]))
            selector_default = _widget_default(selector)
            widgets.append(selector_default)
            default_values, _default_names = _dynamic_combo_default_values(
                selector.dynamic_options,
                selector_default,
                selector.name,
            )
            widgets.extend(default_values)
    order = graph.widget_order_for_node(node_type, widgets, saved_names)
    # Dynamic-group rows are the only place a REQUESTED name can occupy two
    # positions, so the ambiguity refusal stays scoped to them. Outside a group
    # the sole repeated name is the frontend's ``control_after_generate`` marker
    # — a node with both ``seed`` and ``noise_seed`` carries two — and that name
    # was editable (first occurrence) long before this saved-layout read, with
    # no per-widget address to disambiguate it. Threading ``saved_names`` in
    # cannot add a duplicate either: ``saved_sub_order`` caps every name at the
    # number of occurrences the catalog declares.
    if has_group and order.count(input_name) > 1:
        raise ValueError(f"ambiguous widget {input_name!r} on {node_type}: multiple occurrences")
    entries = _expand_widget_entries(m, widgets, saved_widget_names=saved_names)
    if any(e.frontend_injected and e.name == input_name for e in entries):
        raise frontend_injected_widget_error(node_type, input_name, _editable_widget_names(entries))
    if group_entries is not None:
        entries = group_entries
    try:
        widget_idx = order.index(input_name)
    except ValueError:
        if saved_names is not None:
            current_entries = _expand_widget_entries(m, widgets)
            current = next((entry for entry in current_entries if entry.name == input_name), None)
            if current is not None and current.port is not None and not current.port.is_link:
                raise ValueError(
                    f"widget {input_name!r} exists in the current catalog but not in this saved workflow's layout; "
                    "the save predates that widget, so no positional slot was guessed or written"
                )
        warning = _unknown_dynamic_sub_warning(
            m,
            input_name,
            order,
            widgets,
            revealed_by=graph.dynamic_sub_widget_options(node_type, input_name, widgets),
        )
        if warning is not None:
            return [warning]
        avail = _editable_widget_names(entries)
        raise ValueError(
            f"widget {input_name!r} not found on {node_type}; "
            f"available widgets: {', '.join(avail) if avail else '(none — all inputs are links)'}"
        )

    port = next((e.port for e in entries if e.name == input_name), None)
    if port is None:
        # control_after_generate marker or an order override without matching
        # entries (tests monkeypatch widget_order_for_node) — fall back to the
        # declared port.
        port = next((p for p in m.inputs if p.name == input_name), None)

    if port is not None and port.is_dynamic_group:
        return _write_dynamic_group_count(node, port, widget_idx, value, entries, widgets)

    if widget_idx >= len(widgets):
        if not extend:
            raise ValueError(f"widget index {widget_idx} out of range for {node_type}")
        button_defaults = dict(load_3d_button_slots(m, widgets))
        # Leave a missing dynamic selector target absent so its writer sees a
        # real option change and materializes that option's complete roster.
        padding_stop = (
            widget_idx
            if port is not None and _is_dynamic_combo_type(port.type) and port.dynamic_options
            else widget_idx + 1
        )
        for gap_idx in range(len(widgets), padding_stop):
            entry = entries[gap_idx] if gap_idx < len(entries) else None
            if entry is None:
                widgets.append(None)
            elif entry.port is not None:
                if (
                    entry.port.dynamic_options
                    and _is_dynamic_combo_type(entry.port.type)
                    and _declared_dynamic_default(entry.port) is None
                ):
                    widgets.append(None)
                else:
                    widgets.append(_widget_default(entry.port))
            elif entry.name == "control_after_generate":
                widgets.append("fixed")
            else:
                widgets.append(button_defaults.get(entry.name))

    if port is not None and _is_dynamic_combo_type(port.type) and port.dynamic_options:
        return _write_dynamic_combo_selector(
            node,
            port,
            input_name,
            widget_idx,
            value,
            entries,
            widgets=widgets,
            extend=extend,
        )

    warnings: list[dict] = []
    if port:
        value, note = port.coerce_with_note(value, input_name)
        err = port.validate_shape(value)
        if err:
            raise ValueError(err)
        warnings = port.validate_catalog(value)
        if note:
            warnings = [note, *warnings]
        if any(p.is_dynamic_group and input_name.startswith(f"{p.name}.") for p in m.inputs):
            fatal = next((finding for finding in warnings if finding.get("severity") == SEVERITY_ERROR), None)
            if fatal:
                raise ValueError(fatal["message"])

    widgets[widget_idx] = value
    # A node that declares its own ``widgets_values_form`` (schema A24) is laid
    # out by that declaration, not by the class order: flattening it to the
    # class's positional array would drop the keys only the declaration names
    # (a frontend extension's own widget) and leave a form that no longer
    # matches its values.
    if isinstance(raw_values, dict) and (has_group or "widgets_values_form" in node):
        node["widgets_values"] = {**raw_values, input_name: value}
    else:
        node["widgets_values"] = widgets
    # Not gated on ``has_group``: the frontend writes this register for every
    # node, so a plain node's edit left it holding the value the edit replaced.
    # ``order`` is the post-write layout, which is what A23's finality gate wants.
    _update_named_widget_value(node, order, input_name, value)
    return warnings


def _write_dynamic_group_count(
    node: dict, port: Port, index: int, count: Any, entries: list[_WidgetEntry], widgets: list[Any]
) -> list[dict]:
    minimum = port.options.min if port.options.min is not None else 0
    maximum = port.options.max if port.options.max is not None else 20
    if isinstance(count, bool) or not isinstance(count, int) or not minimum <= count <= maximum:
        raise ValueError(f"{port.name}: row count must be an integer between {minimum} and {maximum}")
    if "inputs" in node and (
        not isinstance(node["inputs"], list) or any(not isinstance(inp, dict) for inp in node["inputs"])
    ):
        raise ValueError(f"{port.name}: inputs must be an array of input objects before resizing rows")
    raw_values = node.get("widgets_values")
    old_entries = [e for e in entries[index + 1 :] if e.owner == port.name]
    old_values = (
        {e.name: raw_values[e.name] for e in old_entries if e.name in raw_values}
        if isinstance(raw_values, dict)
        else {e.name: value for e, value in zip(old_entries, widgets[index + 1 :])}
    )
    new_fields = [p for row in range(count) for p in _dynamic_group_widgets(port, f"{port.name}.{row}")]
    names = {p.name for p in new_fields}
    removed = {e.name for e in old_entries} - names
    if any(i.get("name") in removed and i.get("link") is not None for i in node.get("inputs", [])):
        raise ValueError(f"{port.name}: disconnect the removed rows before reducing their count")
    surviving_inputs = [
        (index, inp) for index, inp in enumerate(node.get("inputs") or []) if inp.get("name") not in removed
    ]
    if any(
        inp.get("link") is not None and previous != current for current, (previous, inp) in enumerate(surviving_inputs)
    ):
        raise ValueError(f"{port.name}: disconnect shifted inputs before reducing their count")
    old_names = {e.name for e in old_entries}
    new_values = {
        p.name: old_values[p.name] if p.name in old_values else _widget_default(p)
        for p in new_fields
        if p.name in old_values or p.name not in old_names
    }
    if isinstance(raw_values, dict):
        node["widgets_values"] = {
            **{name: value for name, value in raw_values.items() if name not in removed},
            port.name: count,
            **new_values,
        }
    else:
        node["widgets_values"] = (
            widgets[:index]
            + [count]
            + [new_values[p.name] for p in new_fields]
            + widgets[index + 1 + len(old_entries) :]
        )
    if "widgets_values_named" in node:
        named = node["widgets_values_named"]
        for name in removed:
            named.pop(name, None)
        named[port.name] = count
        named.update(new_values)
    if "widgets_values_form" in node:
        node["widgets_values_form"]["order"] = (
            [e.name for e in entries[: index + 1]]
            + [p.name for p in new_fields]
            + [e.name for e in entries[index + 1 + len(old_entries) :]]
        )
    if "inputs" in node:
        node["inputs"] = [inp for _, inp in surviving_inputs]
    return []


def _unknown_dynamic_sub_warning(
    m: Morphism,
    input_name: str,
    order: list[str],
    widgets: list[Any],
    *,
    revealed_by: tuple[str, list[str]] | None = None,
) -> dict | None:
    """Warning dict for a ``<combo>.<sub>`` address not present under the
    combo's CURRENT selector, or ``None`` when ``input_name`` isn't a
    dynamic-combo sub-address (caller falls through to the hard error).

    ``revealed_by`` is :meth:`Graph.dynamic_sub_widget_options` for the
    address: when another option of the combo has the widget, the warning
    names those options instead of a bare ``<option>`` placeholder."""
    if "." not in input_name:
        return None
    base = input_name.split(".", 1)[0]
    base_port = next((p for p in m.inputs if p.name == base), None)
    if base_port is None or not _is_dynamic_combo_type(base_port.type) or base not in order:
        return None
    # A nested selector (`model.mode` for `model.mode.refine`) is the one to
    # name when the node's current outer option has it. Otherwise fall back to
    # the outer combo with no option hint rather than point at a selector the
    # node does not have.
    if revealed_by is not None and revealed_by[0] in order:
        base = revealed_by[0]
    base_idx = order.index(base)
    selector = widgets[base_idx] if base_idx < len(widgets) else None
    valid = [n for n in order if n.startswith(f"{base}.")]
    keys = revealed_by[1] if revealed_by is not None and revealed_by[0] == base else []
    switch = " or ".join(repr(k) for k in keys) if keys else "<option>"
    warning = {
        "code": "unknown_dynamic_sub_input",
        "field": input_name,
        "message": (
            f"{input_name!r} does not exist under the current {base}={selector!r} selection; nothing was written"
        ),
        "hint": (
            f"valid {base}.* addresses: {', '.join(valid)}"
            if valid
            else f"{base}={selector!r} has no widget sub-inputs"
        )
        + f" — set {base}={switch} first to switch rosters",
        "valid_addresses": valid,
    }
    if keys:
        warning["revealed_by"] = keys
    return warning


def _write_dynamic_combo_selector(
    node: dict,
    port: Port,
    input_name: str,
    widget_idx: int,
    value: Any,
    entries: list[_WidgetEntry],
    widgets: list[Any],
    *,
    extend: bool,
) -> list[dict]:
    """Write a dynamic combo's selector, rebuilding the sub-widget roster when
    the selected option changes.

    The frontend inlines the selected option's widget sub-values right after
    the selector in ``widgets_values``, so switching options changes how many
    positional slots the combo owns. We keep every value before the combo,
    write the new selector, fill the new option's widget sub-inputs from schema
    defaults (option sub-spec ``default``; first enum option for combos), and
    keep the trailing values (seed/marker/watermark/…) aligned after them.
    """
    raw_values = node.get("widgets_values")
    preserve_named = isinstance(raw_values, dict) and (
        "widgets_values_form" in node or any(e.port and e.port.is_dynamic_group for e in entries)
    )
    if not any(_dynamic_combo_key_matches(value, key) for key in port.enum_values):
        valid = ", ".join(repr(k) for k in port.enum_values)
        raise ValueError(f"{input_name}: {value!r} is not a known option; valid options: {valid}")

    current = widgets[widget_idx] if widget_idx < len(widgets) else None
    if _dynamic_combo_key_matches(value, current):
        # Same option — the roster is unchanged; plain in-place write.
        if widget_idx >= len(widgets):
            if not extend:
                raise ValueError(f"widget index {widget_idx} out of range for {node.get('type')}")
            widgets.extend([None] * (widget_idx + 1 - len(widgets)))
        widgets[widget_idx] = value
        node["widgets_values"] = {**raw_values, input_name: value} if preserve_named else widgets
        # Not gated on DynamicGroup: the frontend writes this register for every
        # node, so a plain node's selector edit left the PRE-OP option sitting in
        # the name register. The roster is unchanged here, so the entries' own
        # names are already the post-write layout.
        _update_named_widget_value(node, [entry.name for entry in entries], input_name, value)
        return []

    # Sub-entries owned (directly or via nesting) by this combo sit contiguously
    # after it; their count is the positional span the OLD roster occupied.
    old_span = sum(
        1
        for e in entries[widget_idx + 1 :]
        if e.owner and (e.owner == input_name or e.owner.startswith(f"{input_name}."))
    )
    head = list(widgets[:widget_idx])
    if len(head) < widget_idx:
        if not extend:
            raise ValueError(f"widget index {widget_idx} out of range for {node.get('type')}")
        head.extend([None] * (widget_idx - len(head)))
    tail = list(widgets[widget_idx + 1 + old_span :])
    new_subs, new_names = _dynamic_combo_default_values(port.dynamic_options, value, input_name)
    if preserve_named:
        old_names = {e.name for e in entries[widget_idx + 1 : widget_idx + 1 + old_span]}
        node["widgets_values"] = {
            **{name: saved for name, saved in raw_values.items() if name not in old_names},
            input_name: value,
            **dict(zip(new_names, new_subs)),
        }
    else:
        node["widgets_values"] = head + [value] + new_subs + tail
    _clear_dynamic_combo_widget_markers(node, input_name)
    new_order = (
        [entry.name for entry in entries[: widget_idx + 1]]
        + new_names
        + [entry.name for entry in entries[widget_idx + 1 + old_span :]]
    )
    has_dynamic_group = any(entry.port and entry.port.is_dynamic_group for entry in entries)
    if has_dynamic_group and "widgets_values_form" in node:
        node["widgets_values_form"]["order"] = new_order
    if isinstance(node.get("widgets_values_named"), dict):
        named = node["widgets_values_named"]
        # The removed sub-entries' names no longer exist in `new_order` either
        # way, so drop them regardless of which branch below repopulates it.
        for entry in entries[widget_idx + 1 : widget_idx + 1 + old_span]:
            named.pop(entry.name, None)
        if has_dynamic_group:
            # A DynamicGroup node's composite form owns the whole roster, so
            # its register entries are (re)written unconditionally — this is
            # the pre-existing, form-specific (A24) behavior, not A23's gates.
            named[input_name] = value
            named.update(zip(new_names, new_subs))
        else:
            # Not gated on DynamicGroup: the frontend writes this register for
            # every node, so a plain node's roster rebuild left the OLD
            # selector value sitting in the name register.
            # `_update_named_widget_value` applies A23's gates (dict-shaped,
            # already carries the name, exactly one occurrence) to the
            # selector and to each freshly defaulted sub-widget, same as every
            # other writer — a name the register never held is left
            # uninvented rather than published.
            _update_named_widget_value(node, new_order, input_name, value)
            for name, sub_value in zip(new_names, new_subs):
                _update_named_widget_value(node, new_order, name, sub_value)
    return [
        {
            "code": "dynamic_combo_roster_rebuilt",
            "field": input_name,
            "message": (
                f"{input_name}: {current!r} → {value!r} changed the sub-widget roster; "
                f"replaced {old_span} sub-value(s) with {len(new_subs)} schema default(s) "
                f"({', '.join(new_names) if new_names else 'none'}) — "
                f"values before and after the combo were preserved"
            ),
        }
    ]


def _clear_dynamic_combo_widget_markers(node: dict, parent: str) -> None:
    """Invalidate legacy markers after rebuilding a combo's positional roster.

    The positional values have just been replaced with today's selected-option
    layout. Keeping the previous option's dotted markers would make the next
    read interpret those new values using the old layout. Clear only markers in
    this selector's subtree and preserve the input objects themselves, including
    any link/socket metadata. Do not fabricate replacement input objects: CLI-
    built nodes intentionally keep value widgets out of ``inputs`` and adding
    them changes their connectable socket surface. With no saved subtree marker,
    subsequent reads use the same pinned catalog order that built the new array.
    """
    inputs = node.get("inputs")
    if not isinstance(inputs, list) or any(not isinstance(item, dict) for item in inputs):
        return
    prefix = f"{parent}."
    for item in inputs:
        name = item.get("name")
        if isinstance(name, str) and name.startswith(prefix):
            item.pop("widget", None)


def _dynamic_combo_default_values(
    dynamic_options: list[dict], selector: Any, prefix: str, depth: int = 0
) -> tuple[list[Any], list[str]]:
    """Schema-default ``widgets_values`` for the selected option's widget
    sub-inputs (positional, including nested combos' expansions and
    ``control_after_generate`` markers). Returns (values, dotted_names)."""
    values: list[Any] = []
    names: list[str] = []
    for sub in _dynamic_combo_sub_ports(dynamic_options, selector, prefix):
        if sub.is_link:
            continue
        default = _widget_default(sub)
        values.append(default)
        names.append(sub.name)
        if _is_dynamic_combo_type(sub.type) and sub.dynamic_options:
            if depth < _MAX_DYNAMIC_COMBO_DEPTH:
                nested_values, nested_names = _dynamic_combo_default_values(
                    sub.dynamic_options, default, sub.name, depth + 1
                )
                values.extend(nested_values)
                names.extend(nested_names)
        elif _has_control_after_generate_slot(sub):
            values.append("fixed")
            names.append("control_after_generate")
    return values, names


def _resolve_node_path(workflow: dict, segments: list[str], defs_by_id: dict[str, dict]) -> dict:
    """Walk a ``/``-separated node path into (possibly nested) subgraphs.

    The first segment names a top-level node; each subsequent segment names an
    interior node of the subgraph definition the previous segment instantiated.
    Returns the resolved (mutable) node dict, or raises ValueError describing
    the first hop that couldn't be found.

    Isolation: every non-terminal hop is forked (if its subgraph definition is
    shared) before descending, so interior writes at any depth can't alias
    sibling instances — not just the first hop.
    """
    nodes = workflow.get("nodes") or []
    node = next((n for n in nodes if isinstance(n, dict) and str(n.get("id", "")) == segments[0]), None)
    if node is None:
        raise ValueError(f"node {segments[0]} not found in workflow")
    for seg in segments[1:]:
        # ``node`` is a non-terminal hop we are about to descend into: fork its
        # shared definition first so the write below this hop stays isolated.
        _isolate_shared_subgraph(workflow, node, defs_by_id)
        defs_by_id = _subgraph_defs_by_id(workflow)  # rebuild: node.type may have changed
        sg = defs_by_id.get(node.get("type", ""))
        if sg is None:
            raise ValueError(f"node {node.get('id')} is not a subgraph; cannot descend to {seg!r}")
        inner = next((n for n in (sg.get("nodes") or []) if isinstance(n, dict) and str(n.get("id", "")) == seg), None)
        if inner is None:
            raise ValueError(f"interior node {seg} not found in subgraph {sg.get('id')}")
        node = inner
    return node


def _count_instances(workflow: dict, def_id: str) -> int:
    """Count nodes (top-level + interior-of-definitions) instantiating ``def_id``."""
    count = 0
    for n in workflow.get("nodes") or []:
        if isinstance(n, dict) and str(n.get("type", "")) == def_id:
            count += 1
    definitions = workflow.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    if isinstance(subgraphs, list):
        for sg in subgraphs:
            sg_nodes = sg.get("nodes") if isinstance(sg, dict) else None
            if isinstance(sg_nodes, list):
                for n in sg_nodes:
                    if isinstance(n, dict) and str(n.get("type", "")) == def_id:
                        count += 1
    return count


def _isolate_shared_subgraph(
    workflow: dict, instance: dict, defs_by_id: dict[str, dict], *, prefer_retainer: bool = False
) -> None:
    """If ``instance``'s subgraph definition is shared with another instance,
    deep-copy it under a fresh id and repoint ``instance`` so an interior write
    can't alias sibling instances. No-op when the instance already owns its def.

    The fork id is DERIVED DETERMINISTICALLY from ``(definition id, instance id)``
    — never a random UUID — so two replicas replaying the same op produce
    byte-identical graphs (a convergence requirement of the op model in
    :mod:`comfy_cli.workflow_ops`).

    ``prefer_retainer=False`` (the default, used by every interior-WRITE
    caller via ``_resolve_node_path``) keeps the original rule: fork whenever
    ``def_id`` is CURRENTLY shared by more than one instance, else mutate it
    in place. That rule is correct there because an interior write always
    targets exactly one instance per call — the sibling, if any, is never
    itself the subject of a concurrent decision in the same apply, so "am I
    currently alone" is a stable question.

    ``prefer_retainer=True`` (the two legacy-proxy-migration call sites in
    this module and in ``workflow_ops.py``) is for the case CodeRabbit flagged
    on comfy-cli#1168 (discussion r4693109354): TWO instances sharing one
    definition can EACH independently need their own repair, so each one's
    fork-or-retain decision is itself part of the same cross-replica
    convergence question. There, the LIVE share count is the wrong signal:
    whichever instance is applied FIRST sees the definition still shared and
    forks; the other is then applied against what looks like a now-unshared
    definition and keeps the original id, mutating it in place. Reversing
    the apply order flips which of the two instances ends up on which id —
    same final widget values, different documents.

    ``prefer_retainer=True`` instead asks ``_shared_definition_cohort`` for
    the full, ORIGINAL set of instances that ever shared ``def_id`` (an
    instance that already forked is still recognized as a cohort member:
    its current type is ``_deterministic_fork_id(def_id, its own scoped
    key)`` — see ``_cohort_member_key`` for why the key is scope-qualified
    rather than a bare local id), and always forks every member except the
    one whose scoped key sorts first (string order) — a decision that
    depends only on instance identity, never on which of the cohort's
    members has been applied yet.

    Forking every non-retainer happens EAGERLY, the first time ANY cohort
    member is processed while the definition is still pristine (nobody has
    forked yet) — not lazily, one at a time as each member's own write
    happens to come up. Forking lazily would let the retainer's own flush
    mutate the STILL-SHARED original in place before an unprocessed
    non-retainer sibling gets a turn; that sibling's later fork would then
    deep-copy the retainer's already-mutated original, baking the
    retainer's unrelated repair into a definition the sibling never asked
    for — a structural difference an opposite apply order would not
    produce (the non-retainer would have forked a still-pristine original
    instead). Forking every non-retainer up front, before either of them
    has run its own flush, means both the retainer's in-place mutation and
    every non-retainer's own fork always start from the same pristine
    content regardless of apply order.
    """
    def_id = str(instance.get("type", ""))
    sg = defs_by_id.get(def_id)
    if sg is None:
        return
    if not prefer_retainer:
        if _count_instances(workflow, def_id) <= 1:
            return
        new_sg = copy.deepcopy(sg)
        new_id = _deterministic_fork_id(def_id, instance.get("id"))
        new_sg["id"] = new_id
        workflow.setdefault("definitions", {}).setdefault("subgraphs", []).append(new_sg)
        instance["type"] = new_id
        return
    cohort = _shared_definition_cohort_nodes(workflow, def_id)
    if len(cohort) <= 1:
        return
    retainer_key = min((key for key, _n in cohort), key=str)
    pristine = copy.deepcopy(sg)
    for key, n in cohort:
        if key == retainer_key or str(n.get("type", "")) != def_id:
            continue  # the retainer, or a member some earlier call already forked
        new_sg = copy.deepcopy(pristine)
        new_id = _deterministic_fork_id(def_id, key)
        new_sg["id"] = new_id
        workflow.setdefault("definitions", {}).setdefault("subgraphs", []).append(new_sg)
        n["type"] = new_id


def _cohort_member_key(scope: str, local_id: Any) -> str:
    """Scope-qualify a cohort member's bare local id by the id of its
    immediately enclosing subgraph definition (``scope == ""`` for a
    top-level workflow node).

    ``definitions.subgraphs`` is a FLAT, global table — a definition nested
    ten levels deep sits in the same list, at the same single level, as a
    top-level one. A bare local node id is only unique WITHIN its own
    immediate container, not across that whole flat table: two unrelated
    definitions can each independently contain a node with local id ``"2"``.
    Without this qualifier, retainer selection and fork-id generation in
    ``_isolate_shared_subgraph`` compared (and hashed) those bare ids
    directly, so two such nodes sharing one target definition were
    indistinguishable from each other — both satisfied "am I the retainer",
    so neither forked, aliasing two logically independent instances the
    moment either one's flush mutated the still-shared definition in place.
    https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4699160878

    Top-level workflow nodes (``scope == ""``) have no such ambiguity —
    ``workflow["nodes"]`` is a single flat list, so their ids are already
    unique document-wide — so they keep the bare (unqualified) id rather
    than gaining a vestigial prefix. That preserves the exact fork ids
    already pinned for the top-level-only case (e.g.
    ``test_shared_definition_is_forked_not_mutated``), and only changes the
    id actually used for a nested host.
    """
    if not scope:
        return str(local_id)
    return f"{scope}\x1f{local_id}"


def _shared_definition_cohort_nodes(workflow: dict, def_id: str) -> list[tuple[str, dict]]:
    """``(scoped_key, node)`` pairs for every instance that ORIGINALLY shared
    ``def_id`` (top-level + interior-of-definitions), independent of how many
    of them this replica's apply order has already forked away from it.

    ``scoped_key`` is ``_cohort_member_key(scope, node id)`` — see that
    function for why a bare local id is not enough to identify a cohort
    member uniquely.

    An instance still pointing at ``def_id`` directly is a cohort member, and
    so is one whose current ``type`` equals ``_deterministic_fork_id(def_id,
    its own scoped key)`` — the exact marker ``_isolate_shared_subgraph``
    leaves behind when it forks that instance off this ``def_id``. Checking
    for that marker (rather than only counting live sharers of ``def_id``, as
    ``_count_instances`` does) is what makes the cohort — and so the fork/
    retain decision above — the same regardless of which sharing instance is
    processed first. Returning the actual node dicts (not just ids) lets the
    caller repoint a cohort member OTHER than the one it was invoked for.
    """
    cohort: list[tuple[str, dict]] = []

    def _collect(scope: str, nodes: Any) -> None:
        if not isinstance(nodes, list):
            return
        for n in nodes:
            if not isinstance(n, dict):
                continue
            key = _cohort_member_key(scope, n.get("id"))
            t = str(n.get("type", ""))
            if t == def_id or t == _deterministic_fork_id(def_id, key):
                cohort.append((key, n))

    _collect("", workflow.get("nodes"))
    definitions = workflow.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    if isinstance(subgraphs, list):
        for sg in subgraphs:
            if isinstance(sg, dict):
                _collect(str(sg.get("id", "")), sg.get("nodes"))
    return cohort


def _deterministic_fork_id(def_id: str, instance_id: Any) -> str:
    """A stable id for the isolated copy of ``def_id`` owned by ``instance_id``.
    Deterministic across processes (``hashlib``, not the salted builtin ``hash``)
    so replaying the same op anywhere yields the same id. SHA-256 (not SHA-1) —
    this isn't a security boundary, but there's no reason to reach for a broken
    hash, and it keeps the scanners quiet."""
    seed = f"{def_id}\x00{instance_id}".encode()
    return "sg-" + _hashlib.sha256(seed).hexdigest()[:32]


def _suggest_slots_for_input(workflow: dict, input_name: str, graph: Graph, *, limit: int = 6) -> list[str]:
    """Real slot addresses whose widget name matches ``input_name``.

    Turns an unresolvable address into an actionable correction: an agent that
    named the right widget but the wrong node or separator (e.g.
    ``285:288.vae_name`` when the VAELoader is ``285:29``)
    is pointed at the address that actually carries ``vae_name``. Best-effort —
    any extraction failure yields no suggestions rather than masking the error.
    """
    if not input_name:
        return []
    try:
        slots = _extract_frontend_slots(workflow, graph)
    except Exception:
        return []
    out: list[str] = []
    for s in slots:
        if s.get("name") == input_name:
            addr = s.get("address") or ""
            node_type = s.get("node_type") or ""
            out.append(f"{addr} ({node_type})" if node_type else addr)
            if len(out) >= limit:
                break
    return out


def _apply_one_slot(workflow: dict, addr: str, value: Any, graph: Graph) -> list[dict]:
    """Apply one slot override, enriching *not-found* errors with real address
    suggestions so a mistargeted edit self-corrects in one step.

    An LLM that reconstructs an interior address from memory (rather than copying
    it from ``slots``) tends to hit a real *sibling* node — e.g. writing
    ``285:288.vae_name`` (a CLIPLoader) when the VAELoader is ``285:29``. The
    intended widget name is almost always right, so on a not-found failure we
    scan the workflow for the address that actually carries that widget and name
    it in the error. Shape/enum errors (the target resolved fine) pass through
    unchanged.
    """
    try:
        return _apply_one_slot_impl(workflow, addr, value, graph)
    except node_address.AmbiguousNodeAddress:
        raise
    except ValueError as e:
        if "not found" not in str(e):
            raise
        input_name = addr.split(".", 1)[1] if "." in addr else ""
        suggestions = _suggest_slots_for_input(workflow, input_name, graph)
        if not suggestions:
            raise
        raise ValueError(
            f"{e}. Did you mean: {'; '.join(suggestions)}? "
            "Copy the address verbatim from `comfy workflow slots` — never rebuild it."
        ) from e


def _apply_one_slot_impl(workflow: dict, addr: str, value: Any, graph: Graph) -> list[dict]:
    """Apply a single slot override. Returns warnings. Raises ValueError on hard errors.

    Address forms (see ``_extract_frontend_slots`` / ``_SUBGRAPH_PATH_SEP``):
      * ``<id>.<input>``                 — top-level node widget (direct mode).
      * ``<id>.<declaredInput>``         — curated subgraph proxy input, routed
                                           through ``proxyWidgets`` to its interior
                                           node (legacy template mode).
      * ``<instanceId>:<innerId>.<input>`` (and deeper) — a widget on an interior
                                           node reached by descending into the
                                           subgraph definition(s).
    """
    if "." not in addr:
        raise ValueError(f"invalid slot address {addr!r} (expected 'instance_id.input_name')")
    # Node paths use '/' as separator; node IDs are numeric or UUID (no '.').
    # Input names may legitimately contain dots (e.g. 'images.image0').
    # Always split on the FIRST dot so multi-dot input names are preserved.
    node_path, input_name = addr.split(".", 1)
    segments = split_node_path(workflow, node_path)
    defs_by_id = _subgraph_defs_by_id(workflow)

    from comfy_cli.cql import promoted as _promoted

    # One resolution for every address form — the same one set-widget uses —
    # so a promoted widget's value lands on the host (or the outside node that
    # feeds it), an unpromoted interior widget lands in the definition, and a
    # plain node lands on itself. See ``cql.promoted.resolve_write``.
    target = _promoted.resolve_write(workflow, graph, segments, input_name)
    if target.kind == "host":
        # Fork every shared definition along the path before writing so a
        # nested host's siblings stay independent (a top-level host has no
        # non-terminal hop and is not forked — its values are its own).
        instance = _resolve_node_path(workflow, target.segments, defs_by_id)
        sg = _subgraph_defs_by_id(workflow).get(str(instance.get("type", "")))
        if target.repair is not None:
            pi = target.repair.as_promoted_input(sg)
        else:
            pi = _promoted.find_promoted(sg, _subgraph_defs_by_id(workflow), target.widget)
        _class, port = promoted_source_port(sg, pi, _subgraph_defs_by_id(workflow), graph)
        port = promoted_box_port(pi, str(target.widget)) or port
        warnings: list[dict] = []
        if port is not None:
            value, note = port.coerce_with_note(value, addr)
            err = port.validate_shape(value)
            if err:
                raise ValueError(err)
            warnings = [dict(w, field=addr) for w in port.validate_catalog(value)]
            if note:
                warnings = [note, *warnings]
        plan = _promoted.plan_proxy_migration(workflow, instance, graph)
        if target.repair is not None or plan:
            # A legacy ``proxyWidgets`` promotion: run the frontend's forward
            # migration on this instance first, exactly as the op path does.
            # Unconditional over the WHOLE plan — not just a ``repairable``
            # (``createSubgraphInput``/``primitiveBypass``) entry — because
            # ``set_host_value`` below writes by DECLARED-order
            # ``value_index`` into ``widgets_values``, which stays in legacy
            # PROXY order until a flush runs at least once. A plan of only
            # ``alreadyLinked``/``quarantine`` entries never flushed here
            # would leave that array misaligned forever, so a later write
            # would land in the wrong widget's slot.
            # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4670514870
            if target.repair is not None or any(e.repairable for e in plan):
                # The definition is MUTATED only for a repairable entry, so
                # the (possibly shared) definition is forked only then — a
                # plan of only ``alreadyLinked``/``quarantine`` entries
                # leaves the definition exactly as the flush found it, so
                # forking a shared definition for it would fork it for
                # nothing.
                # https://github.com/Comfy-Org/comfy-cli/pull/1168#discussion_r4623941911
                _isolate_shared_subgraph(workflow, instance, _subgraph_defs_by_id(workflow), prefer_retainer=True)
            _promoted.flush_proxy_migration(workflow, instance, graph, instance_path=list(target.segments))
        _promoted.set_host_value(workflow, instance, target.widget, value, graph)
        return warnings
    if target.kind == "interior":
        inner = _resolve_node_path(workflow, target.segments, defs_by_id)
        return _write_widget(inner, target.widget, value, graph, extend=False)
    if target.kind == "legacy_primitive":
        node = target.node
        values = node.get("widgets_values")
        values = list(values) if isinstance(values, list) else []
        if not values:
            values.append(None)
        values[0] = value
        node["widgets_values"] = values
        # A23: a legacy PrimitiveNode has no catalog entry, so its layout is
        # the frontend's own fixed order (``value``, then an optional
        # ``control_after_generate``) rather than something `_write_widget`
        # can resolve — mirror a present register under that fixed name
        # directly, through the same gates (foreign/non-dict register, name
        # never carried, duplicated name) every other writer uses.
        _update_named_widget_value(node, list(_promoted._PRIMITIVE_WIDGET_ORDER), "value", value)
        return []
    # --- Direct mode: a regular top-level node (or the primitive feeding a promoted input). ---
    return _write_widget(target.node, target.widget, value, graph, extend=True)
