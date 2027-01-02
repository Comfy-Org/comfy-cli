"""Machine-readable help for the Typer/Click command tree.

``comfy --help-json`` writes a single JSON document describing every command,
its options, types, defaults, and examples. The shape is the contract for
agents that drive the CLI without reading source.

Examples are looked up from ``HELP_EXAMPLES`` (a module-level dict keyed by
fully-qualified command path) so we can attach one-liners without bloating
docstrings. Phase 2 will hoist this alongside ``comfy discover`` and add a
``schemas`` field that points at each command's output schema.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, get_args, get_origin
from uuid import UUID

import typer

if TYPE_CHECKING:
    import click

# One-liner examples per fully-qualified command path. Agents copy/paste.
# Keys match the full ``path`` we emit (``"comfy <subcommand> ..."``).
HELP_EXAMPLES: dict[str, list[str]] = {
    "comfy env": ["comfy env", "comfy --json env"],
    "comfy which": ["comfy which", "comfy --json which"],
    "comfy discover": [
        "comfy --json discover",
        "comfy --json discover --schemas-only",
    ],
    "comfy nodes ls": [
        "comfy --json nodes ls --produces MODEL",
        "comfy nodes ls --input object_info.json --category 'loaders*'",
    ],
    "comfy auth": ["comfy auth list", "comfy auth set civitai --key ..."],
    "comfy auth set": ["comfy auth set civitai --key sk-…"],
    "comfy auth list": ["comfy auth list", "comfy --json auth list"],
    "comfy auth remove": ["comfy auth remove civitai"],
    "comfy install": [
        "comfy install --nvidia",
        "comfy install --cpu --skip-manager",
    ],
    "comfy launch": [
        "comfy launch",
        "comfy launch -- --listen 0.0.0.0 --port 8188",
    ],
    "comfy run": [
        "comfy run --workflow path/to/workflow_api.json",
        "comfy --json-stream run --workflow path/to/workflow_api.json",
    ],
    "comfy stop": ["comfy stop"],
    "comfy logs": ["comfy logs", "comfy --json logs --tail 50"],
    "comfy set-default": ["comfy set-default /path/to/ComfyUI"],
    "comfy update": ["comfy update", "comfy update all"],
    "comfy standalone": ["comfy standalone"],
    "comfy feedback": ["comfy feedback"],
    "comfy model": ["comfy model download --url ..."],
    "comfy model download": [
        "comfy model download --url https://civitai.com/api/download/models/12345",
    ],
    "comfy node": ["comfy node show installed"],
    "comfy manager": ["comfy manager disable-gui"],
    "comfy workflow print": [
        "comfy workflow print wf.json --input object_info.json",
        "comfy --json workflow print wf.json --select bindings",
    ],
}


def _param_to_dict(param: click.Parameter) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": param.name,
        "param_kind": param.param_type_name,  # "option" or "argument"
        "required": bool(param.required),
        "hidden": bool(getattr(param, "hidden", False)),
        "default": _coerce_default(param.default),
        "help": getattr(param, "help", None),
        "is_flag": bool(getattr(param, "is_flag", False)),
        "multiple": bool(getattr(param, "multiple", False)),
    }
    type_info = _param_type_info(param)
    info["type"] = type_info["type"]
    if "choices" in type_info:
        info["choices"] = type_info["choices"]
    # Duck-type "is this an option?" via ``param_type_name`` rather than
    # ``isinstance(param, click.Option)``: typer >= 0.13 ships ``TyperOption`` /
    # ``TyperArgument`` whose MRO is ``-> click.Parameter`` (they no longer
    # subclass click.Option/Argument), so the isinstance check silently dropped
    # ``flags``/``envvar`` from every option in the help JSON contract.
    if param.param_type_name == "option":
        info["flags"] = list(param.opts) + list(param.secondary_opts)
        info["envvar"] = param.envvar
    return info


def _param_type_info(param: click.Parameter) -> dict[str, Any]:
    """Resolve a parameter's ``{type, choices?}`` across typer versions.

    click (and typer < 0.29) expose the resolved ``click.ParamType`` as
    ``param.type``. typer >= 0.29 rebuilt its parameter model: ``TyperOption`` /
    ``TyperArgument`` no longer carry a ``type`` attribute (the click param is
    built lazily at parse time), and the resolved annotation now lives on
    ``param.type_descriptor``. Read whichever one is present and produce the same
    contract either way, so the help JSON is identical on both.
    """
    t = getattr(param, "type", None)
    if t is not None:
        return _type_to_dict(t)
    td = getattr(param, "type_descriptor", None)
    if td is not None:
        return _type_from_descriptor(td)
    # Unknown typer internals (a future refactor). pyproject.toml caps typer below
    # 0.29; name the fix when an install bypasses that cap (``pip install
    # --no-deps``, a resolver override) instead of an AttributeError. The
    # newest-typer CI lane (see .github/workflows/pytest.yml) surfaces this early.
    raise RuntimeError(
        f"comfy --help --json cannot read option {param.name!r}: the installed typer "
        "exposes neither a click parameter type nor a type descriptor. comfy-cli needs "
        "typer<0.29: pip install 'typer<0.29'"
    )


def _descriptor_flag(td: Any, name: str) -> bool:
    """Read a boolean ``TypeDescriptor`` property, defaulting to False.

    typer >= 0.29 computes several of these lazily and some (e.g. ``is_ranged``)
    raise on non-class annotations like ``list[str]`` — a bare ``getattr`` default
    only absorbs ``AttributeError``, so swallow any error and treat the flag as
    unset. Every flag we read is "is the type this shape?", so False-on-error is
    the correct, contract-preserving answer for the annotations that trip it.
    """
    try:
        return bool(getattr(td, name))
    except Exception:
        return False


def _type_from_descriptor(td: Any) -> dict[str, Any]:
    """Build the ``{type, choices?}`` contract from a typer >= 0.29 TypeDescriptor.

    Maps the descriptor back to the same ``type`` strings the ``click.ParamType``
    path emits — ``"choice"``, ``"int range"`` / ``"float range"``, ``"path"`` /
    ``"file"`` / ``"directory"``, ``"filename"``, ``"boolean"``, ``"int"``, ``"float"``, ``"str"`` — so the contract does not
    drift when the installed typer crosses 0.29.
    """
    if _descriptor_flag(td, "is_choice"):
        # ``choices`` are enum members on typer >= 0.29; emit their values, as the
        # ``click.Choice`` path did (``schemas/help.json`` requires strings).
        choices = getattr(td, "choices", None) or ()
        return {
            "type": "choice",
            "choices": [str(getattr(c, "value", c)) for c in choices],
        }
    args = get_args(td.annotation)
    # A ``tuple[...]`` option is one composite value; the click path named every
    # component (``click.Tuple`` -> ``"<str int>"``), so do the same.
    # Typer 0.33 removed is_tuple. Exclude repeatable tuple[T, ...] options.
    if get_origin(td.annotation) is tuple and args and args[-1] is not Ellipsis:
        return {"type": "<" + " ".join(_element_type_name(td, a) for a in args) + ">"}
    # ``multiple`` options carry a ``list[...]`` annotation; the click path
    # reported the element type, so unwrap to it. typer 0.31 renamed the flag
    # ``is_list`` -> ``is_variadic``; read either.
    if (_descriptor_flag(td, "is_list") or _descriptor_flag(td, "is_variadic")) and args:
        return {"type": _element_type_name(td, args[0])}
    return {"type": _element_type_name(td, td.annotation)}


def _element_type_name(td: Any, annotation: Any) -> str:
    """Name one scalar ``annotation`` the way its ``click.ParamType`` would.

    Re-checks the flags against ``annotation`` with the parameter's own
    ``min``/``max`` metadata (``td.parameter_info``), as the click path did per
    element: ``list[int]`` with ``min=1`` is ``"int range"``, without it ``"int"``.
    """
    elem = replace(td, annotation=annotation)
    if _descriptor_flag(elem, "is_choice"):
        return "choice"
    if isinstance(annotation, type) and annotation not in _NOT_PATH_ROUTED:
        # typer < 0.29 built a ``click.Path`` (named from ``file_okay`` /
        # ``dir_okay``) for a path annotation *or* any parameter carrying path
        # metadata, checked before its file markers: a ``FileText`` option with
        # ``resolve_path=True`` was ``"path"``, not ``"filename"``.
        if issubclass(annotation, PurePath) or _has_path_routing(td.parameter_info):
            return _path_type_name(td.parameter_info)
        # typer's file markers built a ``click.File``, named ``"filename"``.
        if issubclass(annotation, _FILE_MARKERS):
            return "filename"
    base = {bool: "boolean", int: "int", float: "float", str: "str"}.get(
        annotation, getattr(annotation, "__name__", str(annotation)).lower()
    )
    if _descriptor_flag(elem, "is_ranged"):
        return f"{base} range"
    return base


_FILE_MARKERS = (typer.FileText, typer.FileTextWrite, typer.FileBinaryRead, typer.FileBinaryWrite)

# typer < 0.29 resolved these annotations to their own click types before it
# considered path metadata, so ``allow_dash`` / ``resolve_path`` never made them
# a ``click.Path``.
_NOT_PATH_ROUTED = (bool, int, float, str, UUID, datetime)


def _has_path_routing(parameter_info: Any) -> bool:
    """Whether typer < 0.29 would have built a ``click.Path`` from this metadata."""
    return any(getattr(parameter_info, k, None) for k in ("allow_dash", "path_type", "resolve_path"))


def _path_type_name(parameter_info: Any) -> str:
    """Name a path the way ``click.Path`` does: ``"file"``, ``"directory"`` or ``"path"``."""
    file_okay = getattr(parameter_info, "file_okay", True)
    dir_okay = getattr(parameter_info, "dir_okay", True)
    if file_okay and not dir_okay:
        return "file"
    if dir_okay and not file_okay:
        return "directory"
    return "path"


def _type_to_dict(t: click.ParamType) -> dict[str, Any]:
    name = getattr(t, "name", t.__class__.__name__).lower()
    out: dict[str, Any] = {"type": name}
    # Duck-type the choice list instead of ``isinstance(t, click.Choice)``:
    # typer >= 0.24 runs on a vendored click, so the param types it builds are
    # no instance of the installed ``click``'s classes and the isinstance check
    # silently dropped ``choices`` from every enum option.
    choices = getattr(t, "choices", None)
    if isinstance(choices, (list, tuple)):
        # ``schemas/help.json`` requires strings, and click >= 8.2 allows a
        # ``Choice`` over enum members.
        out["choices"] = [str(c) for c in choices]
    return out


def _coerce_default(default: Any) -> Any:
    # Typer wraps defaults in OptionInfo / ArgumentInfo; unwrap.
    if hasattr(default, "default"):
        default = default.default
    if callable(default):
        return None
    if default is ... or default is None:
        return None
    try:
        import json

        json.dumps(default)
        return default
    except TypeError:
        return str(default)


def _command_to_dict(cmd: click.Command, *, path: list[str]) -> dict[str, Any]:
    fqp = " ".join(path)
    params = [_param_to_dict(p) for p in cmd.params]
    entry: dict[str, Any] = {
        "name": cmd.name,
        "path": fqp,
        "help": (cmd.help or "").strip() or None,
        "short_help": (cmd.short_help or "").strip() or None,
        "hidden": bool(getattr(cmd, "hidden", False)),
        "params": params,
        "examples": HELP_EXAMPLES.get(fqp, []),
    }
    # Duck-type the group capability instead of ``isinstance(cmd, click.Group)``.
    # typer >= 0.13 / click >= 8.2 ship a ``TyperGroup`` that no longer subclasses
    # ``click.Group`` (its MRO is ``TyperGroup -> click.Command``), so the isinstance
    # check silently returned no subcommands and produced an empty command tree.
    if hasattr(cmd, "list_commands") and hasattr(cmd, "get_command"):
        subs: dict[str, Any] = {}
        for sub_name in sorted(cmd.list_commands(ctx=None)):  # type: ignore[arg-type]
            sub = cmd.get_command(None, sub_name)  # type: ignore[arg-type]
            if sub is None:
                continue
            subs[sub_name] = _command_to_dict(sub, path=path + [sub_name])
        entry["subcommands"] = subs
    return entry


def build_help_json(app: typer.Typer, *, prog_name: str = "comfy") -> dict[str, Any]:
    """Walk the Typer app and produce a help JSON document."""
    click_command = typer.main.get_command(app)
    root = _command_to_dict(click_command, path=[prog_name])
    return {
        "prog": prog_name,
        "commands": root.get("subcommands", {}),
        "root": {
            "help": root.get("help"),
            "params": root.get("params", []),
        },
    }


def iter_command_paths(app: typer.Typer, *, prog_name: str = "comfy") -> list[str]:
    """Return every leaf-command path as a flat list. Useful for tests."""
    doc = build_help_json(app, prog_name=prog_name)
    out: list[str] = []

    def walk(node: dict[str, Any], path: list[str]) -> None:
        subs = node.get("subcommands")
        if subs:
            for name, child in subs.items():
                walk(child, path + [name])
        else:
            out.append(" ".join(path))

    walk({"subcommands": doc["commands"]}, [prog_name])
    return out
