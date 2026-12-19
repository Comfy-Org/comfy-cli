"""Every path-named, ``str``-typed CLI option is either redacted in telemetry or
listed below on purpose.

``tracking._SENSITIVE_EXACT`` is a hand-kept list. An option typed ``Path``
reaches telemetry as a ``pathlib.Path``, which ``_is_trackable`` drops because
it is not JSON-serializable. The same option typed ``str`` ships the user's
path verbatim unless its name is on that list, and nothing checked that new
options were added to it. This test walks the real command tree, so a new
``--something-dir`` typed ``str`` fails here until it is either redacted or
added to one of the two lists with a reason.

Known leaks are keyed on (option name, command), so a new command that takes
an existing leaky name such as ``path`` still fails. The test permits
explicit additions to the list, which require a reason and review. When a name gets redacted, the stale-entry test fails and asks for it
to be removed, so the list keeps matching what actually ships.
"""

from __future__ import annotations

import re
import sys
import typing

import click
import typer

from comfy_cli import tracking
from comfy_cli.cmdline import app

# Option names that read as a filesystem location. Matched per `_`-separated
# word, so `out_dir` and `data_dir_opt` match while `timeout` does not.
# The option strings (`--output-file` -> `output_file`) are matched too, so a
# parameter whose Python name hides the path is still caught.
_PATH_WORD = re.compile(r"(^|_)(dirs?|director(y|ies)|folders?|dest|paths?|files?|filenames?|lib|deps|out|output)(_|$)")

# str-typed path options that ship verbatim today. Each one is a real leak of a
# local path. Each (name, command) site needs explicit review. Redact the name
# in `tracking._SENSITIVE_EXACT` to remove its entries.
KNOWN_UNREDACTED_PATHS: dict[str, frozenset[str]] = {
    "args": frozenset({"comfy deploy rename"}),
    "fragment": frozenset({"comfy workflow fragment show", "comfy workflow fragment validate"}),
    "python": frozenset({"comfy build init", "comfy build update", "comfy build status"}),
    "template": frozenset({"comfy workflow insert-workflow"}),
    "changelog_file": frozenset(
        {
            "comfy node publish",
        }
    ),
    "data_dir_opt": frozenset(
        {
            "comfy agent allow",
            "comfy agent deny",
            "comfy agent permissions",
        }
    ),
    "definition_file": frozenset(
        {
            "comfy workflow define-subgraph",
        }
    ),
    "filename": frozenset(
        {
            "comfy model download",
        }
    ),
    "filenames": frozenset(
        {
            "comfy build refs resolve",
        }
    ),
    "files": frozenset(
        {
            "comfy upload",
        }
    ),
    "gallery_path": frozenset(
        {
            "comfy run-template",
            "comfy templates check",
            "comfy templates fetch",
            "comfy templates get",
            "comfy templates ls",
            "comfy templates show",
        }
    ),
    "params_file": frozenset(
        {
            "comfy workflow foreach",
        }
    ),
    "relative_path": frozenset(
        {
            "comfy model download",
            "comfy model list",
            "comfy model remove",
        }
    ),
    "state_file": frozenset(
        {
            "comfy model _download-worker",
        }
    ),
    "workflow_file": frozenset(
        {
            "comfy workflow save",
        }
    ),
    "workspace_path": frozenset(
        {
            "comfy set-default",
        }
    ),
}

# These command sites accept paths under names the heuristic cannot identify.
_PATHS_WITH_GENERIC_NAMES = frozenset(
    {
        ("args", "comfy deploy rename"),
        ("fragment", "comfy workflow fragment show"),
        ("fragment", "comfy workflow fragment validate"),
        ("python", "comfy build init"),
        ("python", "comfy build update"),
        ("python", "comfy build status"),
        ("template", "comfy workflow insert-workflow"),
    }
)

# Command sites where a path-like name carries an identifier.
NOT_A_PATH = frozenset(
    {
        ("output_node_ids", "comfy run"),  # graph node IDs
        ("folder", "comfy assets library upload"),  # model folder IDs
        ("folder", "comfy model upload"),
        ("folder", "comfy model download"),
        ("folder", "comfy model list-folder"),
        ("folder", "comfy models list-folder"),
        ("folder", "comfy deploy models add"),
    }
)


def _str_params() -> dict[str, list[str]]:
    """Every ``str``-typed parameter name in the command tree -> the commands
    that take it. ``Path``-typed and non-string parameters are skipped: the
    former never reach telemetry, the latter cannot hold a path."""
    return {name: [where for where, _ in sites] for name, sites in _str_param_sites().items()}


def _is_str_param(p) -> bool:
    """True for a ``str`` (or list-of-``str``) parameter on every supported typer.

    typer <= 0.2x hands click a ``StringParamType`` on ``p.type`` (matched by class
    name: typer may ship its own click). typer 0.29 vendors click and drops
    ``p.type``; its ``bare_type()`` returns the annotation (or its name) with ``Optional`` peeled.
    """
    t = getattr(p, "type", None)
    if t is not None:
        return type(t).__name__ == "StringParamType"
    bare = getattr(p, "bare_type", None)
    if not callable(bare):
        return False
    resolved = bare()
    if isinstance(resolved, str):  # name string, e.g. under ``from __future__ import annotations``
        return resolved.replace(" ", "") in {"str", "list[str]", "List[str]"}
    return resolved is str or typing.get_args(resolved) == (str,)


def _str_param_sites() -> dict[str, list[tuple[str, list[str]]]]:
    """name -> [(command, option strings)] for every ``str``-typed parameter."""
    root = typer.main.get_command(app)
    ctx = click.Context(root)
    found: dict[str, list[tuple[str, list[str]]]] = {}

    def walk(cmd, trail: list[str]) -> None:
        for p in cmd.params:
            if _is_str_param(p) and p.name:
                found.setdefault(p.name, []).append((" ".join(["comfy", *trail]), list(p.opts)))
        # Duck-typed: the lazy root group is not a click.Group subclass.
        if hasattr(cmd, "list_commands"):
            for name in cmd.list_commands(ctx):
                sub = cmd.get_command(ctx, name)
                if sub is not None:
                    walk(sub, [*trail, name])

    walk(root, [])
    return found


def _looks_like_path(name: str, opts: list[str]) -> bool:
    return any(_PATH_WORD.search(n) for n in [name, *(o.lstrip("-").replace("-", "_") for o in opts)])


def _unredacted_path_sites() -> set[tuple[str, str]]:
    """(name, command) for every str option that reads as a path and is not redacted."""
    return {
        (name, where)
        for name, sites in _str_param_sites().items()
        if not tracking._is_sensitive(name)
        for where, opts in sites
        if (name, where) not in NOT_A_PATH
        and (_looks_like_path(name, opts) or (name, where) in _PATHS_WITH_GENERIC_NAMES)
    }


def _known_sites() -> set[tuple[str, str]]:
    return {(name, where) for name, cmds in KNOWN_UNREDACTED_PATHS.items() for where in cmds}


def test_walk_reaches_nested_commands():
    # Guards the walk itself: if lazy groups stop expanding, every test below
    # would pass on the root's handful of options alone.
    params = _str_params()
    assert "workflow" in params and "out" in params and "models_dir" in params


def test_no_new_unredacted_path_option():
    new = sorted(_unredacted_path_sites() - _known_sites())
    assert not new, (
        "str-typed option(s) named like a path would ship the user's path verbatim in telemetry: "
        + "; ".join(f"{name} ({where})" for name, where in new)
        + ". Add the name to tracking._SENSITIVE_EXACT, type the option `Path`, "
        "or, if it is not a path, add it to NOT_A_PATH in this file with a reason."
    )


def test_known_lists_have_no_stale_entries():
    live = _unredacted_path_sites()
    stale = sorted(_known_sites() - live)
    live_sites = {(name, where) for name, sites in _str_param_sites().items() for where, _ in sites}
    stale_command_sites = sorted((NOT_A_PATH | _PATHS_WITH_GENERIC_NAMES) - live_sites)
    assert not stale and not stale_command_sites, (
        f"no longer an unredacted str option (redacted, retyped or removed): {stale + stale_command_sites}. "
        "Remove it from the command-site tables so the list keeps matching what ships."
    )


def _with_synthetic_site(monkeypatch, name: str, where: str, opts: list[str]) -> None:
    real = _str_param_sites()

    def fake():
        out = {k: list(v) for k, v in real.items()}
        out.setdefault(name, []).append((where, opts))
        return out

    monkeypatch.setattr(sys.modules[__name__], "_str_param_sites", fake)


def _assert_flags(site: str) -> None:
    try:
        test_no_new_unredacted_path_option()
    except AssertionError as e:
        assert site in str(e), str(e)
    else:
        raise AssertionError(f"unlisted unredacted path option {site} did not fail the check")


def test_check_fails_on_a_new_path_option(monkeypatch):
    # The check above must be able to fail, independent of any real leak.
    _with_synthetic_site(monkeypatch, "synthetic_out_dir", "comfy synthetic", ["--synthetic-out-dir"])
    _assert_flags("synthetic_out_dir (comfy synthetic)")


def test_check_fails_on_a_known_name_at_a_new_command(monkeypatch):
    name = "synthetic_path"
    _with_synthetic_site(monkeypatch, name, "comfy existing", ["--synthetic-path"])
    _with_synthetic_site(monkeypatch, name, "comfy synthetic", ["--synthetic-path"])
    monkeypatch.setitem(KNOWN_UNREDACTED_PATHS, name, frozenset({"comfy existing"}))
    assert _unredacted_path_sites() - _known_sites() == {(name, "comfy synthetic")}


def test_check_limits_nonpath_exceptions_to_known_commands(monkeypatch):
    _with_synthetic_site(monkeypatch, "folder", "comfy synthetic", ["--output-file"])
    _assert_flags("folder (comfy synthetic)")


def test_check_reads_the_option_string_not_only_the_name(monkeypatch):
    _with_synthetic_site(monkeypatch, "target", "comfy synthetic", ["--output-file"])
    _assert_flags("target (comfy synthetic)")
