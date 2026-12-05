"""Every path-named, ``str``-typed CLI option is either redacted in telemetry or
listed below on purpose.

``tracking._SENSITIVE_EXACT`` is a hand-kept list. An option typed ``Path``
reaches telemetry as a ``pathlib.Path``, which ``_is_trackable`` drops because
it is not JSON-serializable. The same option typed ``str`` ships the user's
path verbatim unless its name is on that list, and nothing checked that new
options were added to it. This test walks the real command tree, so a new
``--something-dir`` typed ``str`` fails here until it is either redacted or
added to one of the two lists with a reason.

The lists only shrink. When a name gets redacted, the stale-entry test fails
and asks for it to be removed, so the list keeps matching what actually ships.
"""

from __future__ import annotations

import re

import click
import typer

from comfy_cli import tracking
from comfy_cli.cmdline import app

# Option names that read as a filesystem location. Matched per `_`-separated
# word, so `out_dir` and `data_dir_opt` match while `timeout` does not.
_PATH_WORD = re.compile(r"(^|_)(dirs?|paths?|files?|filenames?|lib|deps|out|output)(_|$)")

# str-typed path options that ship verbatim today. Each one is a real leak of a
# local path; this list records them so the test can stop the list growing.
# Shrink it by adding the name to `tracking._SENSITIVE_EXACT`.
KNOWN_UNREDACTED_PATHS = frozenset(
    {
        "changelog_file",
        "custom_nodes_dir",
        "data_dir_opt",
        "definition_file",
        "deps",
        "filename",
        "filenames",
        "files",
        "gallery_path",
        "input_path",
        "lib",
        "ops_file",
        "out_dir",
        "output",
        "params_file",
        "path",
        "project_dir",
        "recipe_file",
        "relative_path",
        "state_file",
        "workflow_file",
        "workspace_path",
    }
)

# Names the pattern matches that do not carry a path.
NOT_A_PATH = frozenset(
    {
        "output_node_ids",  # `comfy run --output-node-ids`: graph node ids
    }
)


def _str_params() -> dict[str, list[str]]:
    """Every ``str``-typed parameter name in the command tree -> the commands
    that take it. ``Path``-typed and non-string parameters are skipped: the
    former never reach telemetry, the latter cannot hold a path."""
    root = typer.main.get_command(app)
    ctx = click.Context(root)
    found: dict[str, list[str]] = {}

    def walk(cmd, trail: list[str]) -> None:
        for p in cmd.params:
            # By name: typer ships its own click, so the class is not click.types.StringParamType.
            if type(p.type).__name__ == "StringParamType" and p.name:
                found.setdefault(p.name, []).append(" ".join(["comfy", *trail]))
        # Duck-typed: the lazy root group is not a click.Group subclass.
        if hasattr(cmd, "list_commands"):
            for name in cmd.list_commands(ctx):
                sub = cmd.get_command(ctx, name)
                if sub is not None:
                    walk(sub, [*trail, name])

    walk(root, [])
    return found


def _unredacted_path_params() -> dict[str, list[str]]:
    return {
        name: where
        for name, where in _str_params().items()
        if _PATH_WORD.search(name) and not tracking._is_sensitive(name)
    }


def test_walk_reaches_nested_commands():
    # Guards the walk itself: if lazy groups stop expanding, every test below
    # would pass on the root's handful of options alone.
    params = _str_params()
    assert "workflow" in params and "out" in params and "models_dir" in params


def test_no_new_unredacted_path_option():
    new = {
        name: where
        for name, where in _unredacted_path_params().items()
        if name not in KNOWN_UNREDACTED_PATHS | NOT_A_PATH
    }
    assert not new, (
        "str-typed option(s) named like a path would ship the user's path verbatim in telemetry: "
        + "; ".join(f"{name} ({', '.join(sorted(set(where)))})" for name, where in sorted(new.items()))
        + ". Add the name to tracking._SENSITIVE_EXACT, type the option `Path`, "
        "or, if it is not a path, add it to NOT_A_PATH in this file with a reason."
    )


def test_known_lists_have_no_stale_entries():
    live = _unredacted_path_params()
    stale = sorted(n for n in KNOWN_UNREDACTED_PATHS | NOT_A_PATH if n not in live)
    assert not stale, (
        f"no longer an unredacted str option (redacted, retyped or removed): {stale}. "
        "Remove it from KNOWN_UNREDACTED_PATHS / NOT_A_PATH so the list keeps matching what ships."
    )


def test_check_fails_on_a_new_path_option(monkeypatch):
    # The check above must be able to fail: drop one known leak from the list.
    monkeypatch.setattr(__import__(__name__), "KNOWN_UNREDACTED_PATHS", KNOWN_UNREDACTED_PATHS - {"out_dir"})
    try:
        test_no_new_unredacted_path_option()
    except AssertionError as e:
        assert "out_dir (" in str(e)
    else:
        raise AssertionError("an unlisted unredacted path option did not fail the check")
