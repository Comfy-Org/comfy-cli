"""``comfy skills`` — install the agent skills so Claude / Cursor / an AGENTS.md reader can drive comfy.

The unlock: instead of running an MCP server, this command teaches every
agent on the machine how to call ``comfy`` natively. One file per skill,
three targets, zero protocol.

Bundled skills — see ``comfy skills list`` for descriptions:

  - ``comfy``           — the consolidated driver skill (command surface,
                          output contract, routing, discovery, execution,
                          image, video, audio, cloud, edit, condition, pipeline)
  - ``comfy-debug``     — debugging when workflows fail or jobs hang
  - ``comfy-relay``     — what to put in chat while driving the CLI
  - ``comfy-director``  — narrative multi-shot video production (screenplay,
                          continuity, audio design, conform discipline)
  - ``comfy-build``     — building a custom ComfyUI environment on the developer
                          platform, versioned with this CLI release
  - ``comfy-deploy``    — running a Build release as a serverless deployment:
                          compute choice, worker bounds, submitting workflows,
                          and what keeps costing money
  - ``comfy-custom-nodes`` — writing or fixing a custom node pack
  - ``comfy-run-on-cloud`` — one local workflow onto Comfy Cloud: Comfy Cloud
                          itself first, then an existing build, then a node
                          swap, then a custom build; ends with the saved
                          workflow's link

Reference skills (``REFERENCE_SKILLS``) are the other half: ``show`` resolves
them and no default install writes them, so a parent skill can cite one by name
and load its depth only on the tasks that need it. A bare name passed to
``install`` is redirected to ``show``; a path to the CLI's own copy, or a
direct ``install()`` call, still writes one, and ``uninstall <name>`` removes it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import typer

from comfy_cli import knowledge, tracking
from comfy_cli.output import get_renderer, rprint
from comfy_cli.skills import (
    BUNDLED_SKILLS,
    DEFAULT_TARGETS,
    REFERENCE_SKILLS,
    SHIPPED_NAME_HINT,
    ShippedSkillNameError,
    TargetKind,
    _agents_block_present,
    _compute_skill_state,
    _looks_like_path,
    codex_home,
    default_skill_names,
    frontmatter_description,
    load_skill_source,
    plan_install,
    read_manifest,
    readable_skill_names,
    reference_skill_names,
    refuse_shipped_name,
    skill_content,
)
from comfy_cli.skills import (
    install as _install,
)
from comfy_cli.skills import (
    prune_retired as _prune_retired,
)
from comfy_cli.skills import (
    uninstall as _uninstall,
)

app = typer.Typer(
    no_args_is_help=True,
    help="Install the comfy agent skills — Claude Code, Cursor, and an AGENTS.md any agent can be pointed at.",
)


def _print_skill_panel(title: str, body) -> None:
    """Helper: render any ``skill <verb>`` body inside the canonical
    branded panel so install / uninstall / list / status all share chrome."""
    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.output.branding import branded_panel

    get_renderer().console().print(branded_panel(body, title=title, version=ConfigManager().get_cli_version()))


# The names people pass to ``--target``, mapped onto the kinds that exist.
# Only spellings of a kind this command actually writes are in here. Matching is
# case-insensitive and ignores surrounding whitespace.
_TARGET_ALIASES: dict[str, TargetKind] = {
    "claude-code": "claude-code",
    "claude": "claude-code",
    "claudecode": "claude-code",
    "claude_code": "claude-code",
    "cursor": "cursor",
    "agents-md": "agents-md",
    "agents.md": "agents-md",
    "agents_md": "agents-md",
    "agentsmd": "agents-md",
    "codex": "codex",
}

_TARGET_CHOICES = ("claude-code", "cursor", "agents-md", "codex")

# Names that are NOT aliases, each with the reason and what to do instead. A
# tool only earns an alias when the file it actually reads is the file the
# target writes; mapping it on anyway turns a loud refusal into a silent no-op,
# which is strictly worse than being refused. ``agents-md`` writes
# ``~/AGENTS.md`` at user scope and ``<project root>/AGENTS.md`` at project
# scope, and that is the whole of what it writes. ``codex`` is a target of its
# own: ``~/.codex/AGENTS.md`` at user scope, the project AGENTS.md at project
# scope.
_TARGET_NOT_AN_ALIAS: dict[str, str] = {
    "aider": (
        "Aider does not pick up AGENTS.md on its own: it reads a conventions file only when one is "
        "passed with --read or listed under read: in .aider.conf.yml. Install `--target agents-md` "
        "and then point Aider at the file it reports writing"
    ),
    "agents": (
        "`agents` is ambiguous between the AGENTS.md file and a .agents/ skills directory, and this "
        "command writes only the first. Pass agents-md for it"
    ),
}

# A path-shaped value is often one of our own destinations, named instead of
# chosen. Mapping it back saves the user a second refusal from --skill.
_DESTINATION_PARTS: dict[str, TargetKind] = {
    ".claude": "claude-code",
    ".cursor": "cursor",
    "agents.md": "agents-md",
}


def _shaped_like_path(token: str) -> bool:
    """Classify an option value as path-shaped on its spelling alone.

    Deliberately does not touch the filesystem. ``skills._looks_like_path``
    ends in an ``exists()`` probe, which is right for a ``--skill`` token (it
    may genuinely be a file) and wrong here: on an option value it makes an
    unknown name that happens to collide with a file in the working directory
    read as a path, and it can raise ``OSError`` — ENAMETOOLONG on a long value,
    EACCES from an unsearchable cwd — out of what should be a ``BadParameter``.
    """
    return bool(token) and ("/" in token or os.sep in token or token.startswith((".", "~")))


def _path_parts(token: str) -> list[str]:
    """A path-shaped option value as its non-empty, lowercased segments."""
    return [part for part in token.lower().replace(os.sep, "/").split("/") if part]


def _is_rooted(token: str) -> bool:
    """True when *token* is absolute or ``~``-prefixed, so it names one file
    regardless of the working directory."""
    return token.startswith(("/", "~")) or os.path.isabs(token)


def _is_codex_home_agents_md(token: str) -> bool:
    """True when *token* names the ``codex`` target's own user-scope file.

    That is ``~/.codex/AGENTS.md`` or ``$CODEX_HOME/AGENTS.md`` exactly, not any
    ``.codex/AGENTS.md``: ``./.codex/AGENTS.md`` or ``/repo/.codex/AGENTS.md`` is
    a file the codex target never writes. A relative token never matches: with
    ``CODEX_HOME=/work/profile``, ``work/profile/AGENTS.md`` names a file under
    the working directory, not the one the codex target writes.
    """
    parts = _path_parts(token)
    if len(parts) < 2 or parts[-1] != "agents.md" or not _is_rooted(token):
        return False
    configured = codex_home() / "AGENTS.md"
    candidates = {tuple(_path_parts(str(configured)))}
    # The default-home spellings name the destination only when CODEX_HOME
    # does not move it elsewhere.
    if configured == Path.home() / ".codex" / "AGENTS.md":
        candidates.add(("~", ".codex", "agents.md"))
    return tuple(parts) in candidates


def _is_foreign_agents_md(token: str) -> bool:
    """True when *parts* names an AGENTS.md that no scope of this command writes.

    ``--target agents-md`` writes exactly ``~/AGENTS.md`` at ``--scope user``
    and ``<project root>/AGENTS.md`` at ``--scope project``. An AGENTS.md inside
    a tool's own config directory is a different file, and hinting
    ``--target agents-md`` for it sends the user to a command that writes
    ``~/AGENTS.md`` and reports success. ``~/.codex/AGENTS.md`` is the one such
    file this command does write, as the ``codex`` target, so it is not foreign.

    Identified by the parent segment being a dot-directory. ``.`` and ``..`` are
    not: ``./AGENTS.md`` and ``../AGENTS.md`` are ordinary project paths.
    """
    parts = _path_parts(token)
    if len(parts) < 2 or parts[-1] != "agents.md":
        return False
    if _is_codex_home_agents_md(token):
        # The ``codex`` target's own destination.
        return False
    parent = parts[-2]
    return parent.startswith(".") and parent not in (".", "..")


def _is_skill_path(parts: list[str]) -> bool:
    """True when *parts* names one skill rather than a destination.

    A skill is a directory named after the skill containing ``SKILL.md``, and the
    loader takes either form. The file form was already excluded from the hints
    by its ``.md`` suffix; the directory form has no suffix, so
    ``~/.claude/skills/my-skill`` reached the destination scan and came back as
    ``--target claude-code`` — a command that installs the bundled defaults and
    not ``my-skill``. Both forms name the same thing and belong to ``--skill``.
    """
    if not parts:
        return False
    if parts[-1].endswith(".md"):
        # AGENTS.md is the one markdown file that IS a destination.
        return parts[-1] != "agents.md"
    return any(part == "skills" and index + 1 < len(parts) for index, part in enumerate(parts))


def _destination_hint(token: str) -> TargetKind | None:
    """The target a path-shaped value is pointing at, when it names one.

    Nothing that names one SKILL gets a hint, and neither does an AGENTS.md this
    command does not write — in both cases the hint would answer a different
    question than the one asked, and following it would write the wrong thing
    while reporting success.
    """
    parts = _path_parts(token)
    if not parts or _is_skill_path(parts) or _is_foreign_agents_md(token):
        return None
    if parts[-1] == "agents.md":
        return "codex" if _is_codex_home_agents_md(token) else "agents-md"
    for part in parts:
        kind = _DESTINATION_PARTS.get(part)
        if kind is not None:
            return kind
    return None


def _unknown_target(token: str) -> typer.BadParameter:
    """Refuse one ``--target`` token, saying which mistake it looks like.

    Four shapes show up in practice and each needs a different sentence: a tool
    we have deliberately not aliased, a flag the option swallowed as its value,
    a filesystem path meant for ``--skill``, and a name we simply do not have a
    target for. The old single message named the choices for all four, which
    answers only the last. No message names a command, because ``_kinds`` is
    shared with ``uninstall``: the choices are spelled out instead.
    """
    normalized = token.strip().lower()
    reason = _TARGET_NOT_AN_ALIAS.get(normalized)
    if reason is not None:
        return typer.BadParameter(f"--target has no {normalized} target. {reason}")
    if normalized.startswith("-"):
        return typer.BadParameter(
            f"--target got {token!r}, which looks like another flag rather than a value. "
            f"Pass one of {', '.join(_TARGET_CHOICES)}"
        )
    if _shaped_like_path(normalized):
        hint = _destination_hint(normalized)
        if hint == "codex":
            return typer.BadParameter(
                f"--target got {token!r}, which looks like a path. --target takes a target name, "
                "and that destination is the codex target at --scope user; pass `--target codex` "
                "(at --scope project the codex target writes <project root>/AGENTS.md instead)"
            )
        if hint is not None:
            return typer.BadParameter(
                f"--target got {token!r}, which looks like a path. --target takes a target name, "
                f"and that destination is the {hint} target; pass `--target {hint}`"
            )
        if _is_foreign_agents_md(normalized):
            return typer.BadParameter(
                f"--target got {token!r}, which is an AGENTS.md this command does not write. "
                "`--target agents-md` writes ~/AGENTS.md at --scope user and "
                "<project root>/AGENTS.md at --scope project, and `--target codex` writes "
                "$CODEX_HOME/AGENTS.md (default ~/.codex/AGENTS.md) at --scope user; nothing else"
            )
        return typer.BadParameter(
            f"--target got {token!r}, which looks like a path. --target picks where skills are "
            f"written ({', '.join(_TARGET_CHOICES)}); a skill file or directory goes to --skill"
        )
    return typer.BadParameter(f"unknown target {token!r}; pick {', '.join(_TARGET_CHOICES)}")


def _kinds(targets: list[str] | None) -> list[TargetKind] | None:
    if not targets:
        return None
    valid: list[TargetKind] = []
    for t in targets:
        kind = _TARGET_ALIASES.get(t.strip().lower())
        if kind is None:
            raise _unknown_target(t)
        # An alias and its canonical name can both be passed in one command
        # line; writing that target twice is not what either meant.
        if kind not in valid:
            valid.append(kind)
    return valid


def _validate_skills(skills: list[str] | None, *, refuse_reference: bool = True) -> list[str] | None:
    """Validate ``--skill`` tokens for install or uninstall.

    ``refuse_reference`` is the asymmetry between the two verbs. A bare
    reference name passed to ``install`` is nearly always the right intent with
    the wrong verb, so it is redirected to ``show`` rather than written. The
    same name passed to ``uninstall`` is unambiguous — it can only mean a file
    already on disk — so it is accepted. Refusing there would strand anything
    an explicit install had put down, which is the one case where naming it is
    the only way to remove it.
    """
    if not skills:
        return None
    renderer = get_renderer()
    known = default_skill_names() if refuse_reference else readable_skill_names()
    for s in skills:
        if _looks_like_path(s):
            # Path-based token: validate it eagerly so we fail fast before any writes.
            # A path is an explicit request, including for the CLI's own copy of a
            # reference skill, so it is honoured rather than redirected (see the
            # branch below). Install refuses a path claiming a shipped name; uninstall
            # (refuse_reference=False) accepts one, since removing overwrites nothing.
            try:
                src = load_skill_source(s)
                if refuse_reference:
                    refuse_shipped_name(src, s)
            except ValueError as e:
                renderer.error(
                    code="skill_invalid",
                    message=str(e),
                    hint=SHIPPED_NAME_HINT
                    if isinstance(e, ShippedSkillNameError)
                    else "a skill is a directory named after the skill containing SKILL.md with `name:` and `description:` frontmatter; check with `comfy skills validate <path>`",
                )
                raise typer.Exit(code=1) from e
        elif refuse_reference and s in reference_skill_names():
            # A nudge, not a boundary: the reach is for the material, not for a
            # file that would then sit in every agent's context on every task.
            # Anyone who does want it installed passes the CLI's own copy by path,
            # or calls `install()`.
            raise typer.BadParameter(
                f"{s!r} is a reference skill, which is read on demand rather than installed; "
                f"run `comfy skills show {s}` to read it"
            )
        elif s not in known:
            raise typer.BadParameter(f"unknown skill {s!r}; choices: {', '.join(known)}")
    return skills


def _scope(scope: str) -> Literal["user", "project"]:
    normalized = scope.strip().lower()
    if normalized in ("user", "project"):
        return normalized  # type: ignore[return-value]
    if normalized.startswith("-"):
        raise typer.BadParameter(
            f"--scope got {scope!r}, which looks like another flag rather than a value. Pass user or project"
        )
    if _shaped_like_path(normalized):
        raise typer.BadParameter(
            f"--scope got {scope!r}, which looks like a path. --scope is user (your home) or "
            "project (this directory); it does not take a destination"
        )
    raise typer.BadParameter(f"unknown scope {scope!r}; scope must be 'user' or 'project'")


_PROJECT_MARKERS = (".git", "pyproject.toml", "package.json", "Cargo.toml", "go.mod", "AGENTS.md")


def _ensure_project_root(cwd: Path) -> None:
    """Refuse `--scope project` when cwd doesn't look like a project root."""
    for marker in _PROJECT_MARKERS:
        if (cwd / marker).exists():
            return
    raise typer.BadParameter(
        f"--scope project from {cwd} doesn't look like a project root "
        f"(no {', '.join(_PROJECT_MARKERS)}). cd into your project first, "
        "or run `touch AGENTS.md` to mark this directory."
    )


@app.command("install", help="Write the comfy skills into Claude Code, Cursor, and AGENTS.md.")
@tracking.track_command("skill")
def install_cmd(
    scope: Annotated[
        str,
        typer.Option(
            "--scope",
            help="user → ~/.claude/ ~/.cursor/ ~/AGENTS.md (default); project → ./.claude/ ./.cursor/ ./AGENTS.md.",
        ),
    ] = "user",
    target: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            help="Install only the named target(s): claude-code, cursor, agents-md, codex. Repeatable. Default: claude-code, cursor, agents-md (codex is opt-in).",
        ),
    ] = None,
    skill: Annotated[
        list[str] | None,
        typer.Option(
            "--skill",
            help=f"Install only the named skill(s). Repeatable. Default: all {len(default_skill_names())} "
            "(see `comfy skills list`).",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be written without touching anything."),
    ] = False,
):
    renderer = get_renderer()
    s = _scope(scope)
    cwd = Path.cwd()
    if s == "project":
        _ensure_project_root(cwd)
    kinds = _kinds(target)
    skills = _validate_skills(skill)
    # Prune skills we've since retired so old machines converge on every install.
    # Surface only the ones that actually changed — `absent` is a non-event.
    prune_results = [
        r for r in _prune_retired(scope=s, targets=kinds, dry_run=dry_run, project_root=cwd) if r.action != "absent"
    ]
    results = prune_results + _install(scope=s, targets=kinds, skills=skills, dry_run=dry_run, project_root=cwd)
    if not dry_run:
        # The skills being written are what reads the bundle; this is the one
        # command whose whole job is setting that up, so it pays for the fetch.
        knowledge.refresh_if_stale()

    if renderer.is_pretty():
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        title_word = "would install" if dry_run else "installed"
        tbl = Table(
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
            pad_edge=False,
            expand=True,
        )
        tbl.add_column("Skill", style="bold cyan", no_wrap=True)
        tbl.add_column("Target", style="bold white", no_wrap=True)
        tbl.add_column("Action", no_wrap=True)
        tbl.add_column("Path", style="dim", overflow="fold")
        for r in results:
            action_style = {
                "wrote": "bold green",
                "would_write": "yellow",
                "skipped": "red",
                "absent": "dim",
                "removed": "yellow",
                "would_remove": "yellow",
            }.get(r.action, "white")
            tbl.add_row(r.skill, r.kind, f"[{action_style}]{r.action}[/{action_style}]", str(r.path))

        header = Text(f"{title_word} · {s} scope", style="dim")
        body = Group(header, Text(""), tbl)
        # One line per skipped target: every remaining skip is a per-path OSError,
        # so two targets of one skill fail with two different reasons and the table
        # has nowhere to put either.
        for r in results:
            if r.action == "skipped" and r.reason:
                body = Group(body, Text(f"{r.skill} ({r.kind}) skipped: {r.reason}", style="yellow"))
        if not dry_run and any(r.action == "wrote" for r in results):
            body = Group(
                body,
                Text(""),
                Text(
                    "Done. Restart Claude Code / Cursor to pick up the new skills.",
                    style="bold green",
                ),
            )
            # Claude Code and Cursor find their own files; an AGENTS.md is only
            # read by the agents that look for one, and several have to be told
            # where it is. Saying "Done" and nothing else is how an install the
            # named agent never sees reads as a success.
            agents_md = [r for r in results if r.action == "wrote" and r.kind == "agents-md"]
            wrote_codex = any(r.action == "wrote" and r.kind == "codex" for r in results)
            if agents_md:
                # The Codex half is SCOPE-DEPENDENT, and getting it wrong is how
                # this notice became the same silent no-op the alias refusals
                # exist to prevent. Codex reads a project AGENTS.md from the
                # directory it runs in, and globally only ~/.codex/AGENTS.md.
                # So at project scope "run it from here" is the whole answer,
                # while at the default user scope the file written is
                # ~/AGENTS.md, which Codex never reads from anywhere — there is
                # no directory to run it from and the answer is a project-scope
                # install instead.
                codex_note = (
                    "Codex when run from this directory (globally it reads $CODEX_HOME/AGENTS.md, "
                    "default ~/.codex/AGENTS.md)"
                    if s == "project"
                    else "Codex reads the $CODEX_HOME/AGENTS.md also written"
                    if wrote_codex
                    else "Codex not at all at --scope user — it reads $CODEX_HOME/AGENTS.md "
                    "(default ~/.codex/AGENTS.md), never "
                    "~/AGENTS.md, so run `comfy skill install --target codex` for the file it does read"
                )
                body = Group(
                    body,
                    Text(
                        f"Agents that do not read AGENTS.md on their own need pointing at "
                        f"{agents_md[0].path} — Aider with `--read`, {codex_note}.",
                        style="yellow",
                    ),
                )
        _print_skill_panel("skill install", body)
    renderer.emit(
        {
            "scope": s,
            "dry_run": dry_run,
            "results": [r.to_dict() for r in results],
        },
        command="skill install",
        changed=not dry_run,
    )


@app.command("uninstall", help="Remove the comfy skills from Claude Code, Cursor, and AGENTS.md.")
@tracking.track_command("skill")
def uninstall_cmd(
    scope: Annotated[str, typer.Option("--scope")] = "user",
    target: Annotated[
        list[str] | None,
        typer.Option("--target", help="Remove from the named target(s): claude-code, cursor, agents-md, codex."),
    ] = None,
    skill: Annotated[
        list[str] | None,
        typer.Option(
            "--skill",
            help="Uninstall only the named skill(s), including a reference skill something "
            "installed explicitly. Default: all bundled.",
        ),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
):
    renderer = get_renderer()
    s = _scope(scope)
    kinds = _kinds(target)
    skills = _validate_skills(skill, refuse_reference=False)
    results = _uninstall(scope=s, targets=kinds, skills=skills, dry_run=dry_run, project_root=Path.cwd())

    if renderer.is_pretty():
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        tbl = Table(
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
            pad_edge=False,
            expand=True,
        )
        tbl.add_column("Skill", style="bold cyan", no_wrap=True)
        tbl.add_column("Target", style="bold white", no_wrap=True)
        tbl.add_column("Action", no_wrap=True)
        tbl.add_column("Path", style="dim", overflow="fold")
        for r in results:
            style = {
                "removed": "yellow",
                "would_remove": "yellow",
                "absent": "dim",
                "skipped": "red",
            }.get(r.action, "white")
            tbl.add_row(r.skill, r.kind, f"[{style}]{r.action}[/{style}]", str(r.path))

        header = Text(f"{s} scope", style="dim")
        _print_skill_panel("skill uninstall", Group(header, Text(""), tbl))
    renderer.emit(
        {
            "scope": s,
            "dry_run": dry_run,
            "results": [r.to_dict() for r in results],
        },
        command="skill uninstall",
        changed=not dry_run,
    )


_LIST_HELP = (
    "List the skills `comfy skills install` writes ("
    + ", ".join(default_skill_names())
    + "), plus the reference skills `comfy skills show` reads on demand."
)


def _skill_rows(catalog: tuple[tuple[str, str], ...]) -> list[dict]:
    return [{"name": name, "description": frontmatter_description(skill_content(name))} for name, _ in catalog]


def _skill_table(rows: list[dict], *, heading: str):
    from rich.table import Table

    tbl = Table(
        show_header=True,
        header_style="bold magenta",
        border_style="dim",
        pad_edge=False,
        expand=True,
        title=heading,
        title_justify="left",
    )
    tbl.add_column("Skill", style="bold cyan", no_wrap=True)
    tbl.add_column("Description", style="white", overflow="fold")
    for r in rows:
        tbl.add_row(r["name"], r["description"])
    return tbl


@app.command("list", help=_LIST_HELP)
@tracking.track_command("skill")
def list_cmd():
    renderer = get_renderer()
    rows = _skill_rows(BUNDLED_SKILLS)
    reference_rows = _skill_rows(REFERENCE_SKILLS)

    if renderer.is_pretty():
        from rich.console import Group

        _print_skill_panel(
            "skill list",
            Group(
                _skill_table(rows, heading="Installed by `comfy skills install`"),
                "",
                _skill_table(reference_rows, heading="Read on demand with `comfy skills show <name>`"),
            ),
        )
    renderer.emit({"skills": rows, "reference_skills": reference_rows}, command="skill list")


@app.command("show", help="Print a bundled or reference SKILL.md to stdout (default: comfy).")
@tracking.track_command("skill")
def show_cmd(
    name: Annotated[
        str,
        typer.Argument(
            help="Which skill to print — any installed skill, or a reference skill a parent cites "
            "(see `comfy skills list` for both)."
        ),
    ] = "comfy",
):
    renderer = get_renderer()
    try:
        content = skill_content(name)
    except ValueError as e:
        renderer.error(code="unknown_skill", message=str(e), hint="run `comfy skills list`")
        raise typer.Exit(code=1) from e
    if renderer.is_pretty():
        from rich.markdown import Markdown

        renderer.console().print(Markdown(content))
        return
    renderer.emit({"name": name, "content": content}, command="skill show")


@app.command("status", help="Show which skills are installed across Claude Code / Cursor / AGENTS.md.")
@tracking.track_command("skill")
def status_cmd(
    scope: Annotated[str, typer.Option("--scope")] = "user",
):
    renderer = get_renderer()
    s = _scope(scope)
    # List the opt-in ``codex`` file too, so blocks an explicit ``--target codex``
    # install wrote stay visible (uninstall covers it the same way).
    plans = plan_install(scope=s, targets=(*DEFAULT_TARGETS, "codex"), project_root=Path.cwd())
    manifest = read_manifest()
    rows = []
    for p in plans:
        state = _compute_skill_state(p.path, p.skill, manifest)
        if p.kind == "codex":
            try:
                block = _agents_block_present(p.path, p.skill)
            except (OSError, UnicodeDecodeError):
                block = False
            if not block:
                state = "missing"
        rows.append(
            {
                "skill": p.skill,
                "kind": p.kind,
                "scope": p.scope,
                "path": str(p.path),
                "installed": p.exists if p.kind != "codex" else state != "missing",
                "state": state,
            }
        )
    if renderer.is_pretty():
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        tbl = Table(
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
            pad_edge=False,
            expand=True,
        )
        tbl.add_column("Skill", style="bold cyan", no_wrap=True)
        tbl.add_column("Target", style="bold white", no_wrap=True)
        tbl.add_column("State", no_wrap=True)
        tbl.add_column("Path", style="dim", overflow="fold")
        _STATE_STYLES = {
            "current": "[bold green]current[/bold green]",
            "stale": "[yellow]stale[/yellow]",
            "modified": "[bold yellow]modified[/bold yellow]",
            "missing": "[dim]missing[/dim]",
            "unmanaged": "[cyan]unmanaged[/cyan]",
        }
        for r in rows:
            badge = _STATE_STYLES.get(r["state"], r["state"])
            tbl.add_row(r["skill"], r["kind"], badge, r["path"])
        header = Text(f"{s} scope", style="dim")
        _print_skill_panel("skill status", Group(header, Text(""), tbl))
    renderer.emit({"scope": s, "targets": rows}, command="skill status")


@app.command("validate", help="Validate a skill directory or SKILL.md against the format contract.")
@tracking.track_command("skill")
def validate_cmd(
    path: Annotated[str, typer.Argument(help="Skill dir or SKILL.md path.")],
):
    renderer = get_renderer()
    try:
        src = load_skill_source(path)
        refuse_shipped_name(src, path)
    except ValueError as e:
        renderer.error(
            code="skill_invalid",
            message=str(e),
            hint=SHIPPED_NAME_HINT
            if isinstance(e, ShippedSkillNameError)
            else "a skill is a directory named after the skill containing SKILL.md with `name:` and `description:` frontmatter",
        )
        raise typer.Exit(code=1) from e
    payload = {"valid": True, "name": src.name, "bundled": src.bundled, "path": path}
    if renderer.is_pretty():
        rprint(f"[green]✓[/green] {src.name} is a valid skill")
    renderer.emit(payload, command="skills validate")
