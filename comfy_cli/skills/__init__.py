"""Agent skill installer — multi-skill bundle.

Ships a small set of SKILL.md files (the agent-facing description of how to
drive ``comfy``) and writes them into every supported agent host on the
user's machine:

- Claude Code        — ``<scope>/.claude/skills/<name>/SKILL.md``
- Cursor             — ``<scope>/.cursor/rules/<name>.mdc``
- AGENTS.md (any)    — append a fenced ``<name>`` block

The point: instead of running an MCP server, one command teaches every agent
on the box how to drive ``comfy`` directly. This is the productized form of
the agent-first CLI.

Every skill is **bundled** — shipped in this package's tree, versioned with
the CLI release. See ``BUNDLED_SKILLS``. ``comfy skills list`` names them all.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

from comfy_cli.file_utils import atomic_write_text

# Where the bundled skills live. Each tuple is (skill_name, package_subdir).
# ``skill_name`` is the public identifier used in AGENTS.md fences and as the
# subdir name in installed targets. ``package_subdir`` is the local resource
# directory.
_SKILL_PACKAGE_ROOT = "comfy_cli.skills"
_SKILL_FILE = "SKILL.md"


# (name, subdir) — the subdir is named after the skill, same as the rule
# `skills validate` enforces on third-party skills (directory == frontmatter
# name). The bundled skills must satisfy their own convention.
BUNDLED_SKILLS: tuple[tuple[str, str], ...] = (
    ("comfy", "comfy"),
    ("comfy-debug", "comfy-debug"),
    ("comfy-relay", "comfy-relay"),
    ("comfy-director", "comfy-director"),
    ("comfy-build", "comfy-build"),
    ("comfy-deploy", "comfy-deploy"),
    ("comfy-custom-nodes", "comfy-custom-nodes"),
    ("comfy-run-on-cloud", "comfy-run-on-cloud"),
)


# Reference skills: resolvable by `comfy skills show`, and deliberately outside
# `default_skill_names()`, so no plain `install` writes one. A parent skill cites
# one by name so its depth loads on demand instead of sitting in every agent's
# context on every task. An explicit request, a path to the CLI's own copy or
# `skills=` here, still installs one, and `uninstall` accepts these names so it
# can come back off.
#
# This exists because the usual progressive-disclosure pattern — a short
# SKILL.md pointing at sibling `references/*.md` — cannot work here. Only
# `SKILL.md` is ever read (see `skill_content`), and two of the three install
# targets are single files with no directory to hold a sibling: a relative
# pointer would resolve in this repo and dangle on every machine that installed
# it. Routing through the CLI keeps the loader and the shipped artifact the same
# thing.
REFERENCE_SKILLS: tuple[tuple[str, str], ...] = (
    ("comfy-build-authoring", "comfy-build-authoring"),
    ("comfy-build-pins", "comfy-build-pins"),
    ("comfy-build-failures", "comfy-build-failures"),
    ("comfy-deploy-failures", "comfy-deploy-failures"),
    ("comfy-agent-permissions", "comfy-agent-permissions"),
    ("comfy-custom-nodes-invocation", "comfy-custom-nodes-invocation"),
    ("comfy-custom-nodes-search", "comfy-custom-nodes-search"),
    ("comfy-custom-nodes-api-schema", "comfy-custom-nodes-api-schema"),
    ("comfy-custom-nodes-validation", "comfy-custom-nodes-validation"),
    ("comfy-custom-nodes-dependencies", "comfy-custom-nodes-dependencies"),
    ("comfy-custom-nodes-troubleshooting", "comfy-custom-nodes-troubleshooting"),
    ("comfy-custom-nodes-packaging", "comfy-custom-nodes-packaging"),
    ("comfy-custom-nodes-frontend", "comfy-custom-nodes-frontend"),
    ("comfy-custom-nodes-migration", "comfy-custom-nodes-migration"),
    ("comfy-custom-nodes-caching", "comfy-custom-nodes-caching"),
)


# Skills we used to bundle and have since folded into the consolidated `comfy`
# skill. `install()` prunes any of these left behind on disk so machines that
# installed an older bundle converge to the current set on the next install.
RETIRED_SKILLS: tuple[str, ...] = (
    "comfy-image",
    "comfy-video",
    "comfy-audio",
    "comfy-edit",
    "comfy-condition",
    "comfy-pipeline",
    "comfy-cloud",
)


def bundled_skill_names() -> tuple[str, ...]:
    return tuple(name for name, _ in BUNDLED_SKILLS)


def reference_skill_names() -> tuple[str, ...]:
    return tuple(name for name, _ in REFERENCE_SKILLS)


def readable_skill_names() -> tuple[str, ...]:
    """Every bundled name ``skill_content`` resolves, installed or not."""
    return bundled_skill_names() + reference_skill_names()


def _resolve_subdir(skill_name: str) -> str:
    for name, subdir in (*BUNDLED_SKILLS, *REFERENCE_SKILLS):
        if name == skill_name:
            return subdir
    raise ValueError(f"unknown bundled skill {skill_name!r}; choices: {', '.join(readable_skill_names())}")


TargetKind = Literal["claude-code", "cursor", "agents-md", "codex"]

# Kinds whose file is an AGENTS.md carrying one fenced block per skill.
_FENCED_KINDS: frozenset[str] = frozenset({"agents-md", "codex"})

# What an install with no --target writes. ``codex`` is opt-in: it writes into
# ~/.codex/, and creating that directory for someone who does not use Codex is
# not something an argument-free install should do.
DEFAULT_TARGETS: tuple[TargetKind, ...] = ("claude-code", "cursor", "agents-md")

# What an argument-free install writes into an AGENTS.md. Claude Code and
# Cursor load a skill's body only when its description matches, but every
# AGENTS.md is read whole on every session: the full bundled set there is
# ~219 KB, ~54.6k tokens before the first prompt (measured with Codex 0.172.0).
# So a default install writes only the parent skill there, with a pointer that
# reads a sibling on demand. Naming skills explicitly still writes them.
FENCED_DEFAULT_SKILLS: tuple[str, ...] = ("comfy",)
_FENCED_SIBLING_NOTE = (
    "\n\n> This AGENTS.md carries only the `comfy` skill, because the whole file loads "
    "on every session. Read a sibling skill named above when the task needs it: "
    "`comfy skills show <name>`."
)


def _skip_for_fenced_default(name: str, kind: str, skills: Sequence[str] | None) -> bool:
    """True when a default install should not write ``name`` into an AGENTS.md."""
    return not skills and kind in _FENCED_KINDS and name not in FENCED_DEFAULT_SKILLS


_FENCE_START_RE = re.compile(r"<!-- ([^\s:]+):start -->")


def _sync_sibling_notes(kinds: dict[Path, TargetKind], scope: Scope) -> list[TargetResult]:
    """Sync each file's pointer; a failure is reported, not swallowed, so a retry can repair it."""
    failures: list[TargetResult] = []
    for path, kind in kinds.items():
        try:
            _sync_sibling_note(path)
        except (OSError, UnicodeDecodeError) as e:
            failures.append(
                TargetResult(
                    skill=FENCED_DEFAULT_SKILLS[0],
                    kind=kind,
                    scope=scope,
                    path=path,
                    action="skipped",
                    reason=f"could not update the sibling-skill pointer: {e}",
                )
            )
    return failures


def _sync_sibling_note(path: Path) -> None:
    """Carry the sibling pointer in the ``comfy`` block iff no other block is in the file.

    Decided from the file, not from the call, so ``--skill comfy`` after a lean
    install keeps the pointer and ``--skill comfy-debug`` drops it.
    """
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    parent = FENCED_DEFAULT_SKILLS[0]
    start, end = _agents_fence(parent)
    if start not in text or end not in text:
        return
    body = text.partition(start)[2].partition(end)[0].strip("\n")
    bare = body.removesuffix(_FENCED_SIBLING_NOTE)
    # Only a complete block of a shipped sibling or reference skill counts; an unrelated
    # ``<!-- notes:start -->`` the user wrote must not suppress the pointer.
    siblings = [
        n
        for n in set(_FENCE_START_RE.findall(text))
        if n in readable_skill_names() and n not in FENCED_DEFAULT_SKILLS and _agents_fence(n)[1] in text
    ]
    wanted = bare if siblings else bare + _FENCED_SIBLING_NOTE
    if wanted != body:
        _upsert_agents_md_block(path, wanted, skill_name=parent)


Scope = Literal["user", "project"]


@dataclass(frozen=True)
class TargetPlan:
    """A planned write to a single agent host for a single skill."""

    skill: str
    kind: TargetKind
    scope: Scope
    path: Path
    exists: bool  # whether the file already exists at `path`


@dataclass
class TargetResult:
    """Outcome of executing a TargetPlan."""

    skill: str
    kind: TargetKind
    scope: Scope
    path: Path
    action: Literal["wrote", "skipped", "removed", "absent", "would_write", "would_remove"]
    reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "skill": self.skill,
            "kind": self.kind,
            "scope": self.scope,
            "path": str(self.path),
            "action": self.action,
            "reason": self.reason,
        }


def skill_content(name: str = "comfy") -> str:
    """Return the SKILL.md text for the named bundled skill."""
    subdir = _resolve_subdir(name)
    pkg = resources.files(_SKILL_PACKAGE_ROOT) / subdir
    return (pkg / _SKILL_FILE).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Third-party / path-based skill source resolution
# ---------------------------------------------------------------------------

_FRONTMATTER_NAME_RE = re.compile(r"^name:\s*(\S+)\s*$", re.MULTILINE)
_FRONTMATTER_DESC_RE = re.compile(r"^description:\s*(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class SkillSource:
    name: str  # canonical skill name (frontmatter ``name:``)
    content: str  # full SKILL.md content
    bundled: bool  # False for path-loaded skills


def load_skill_source(token: str) -> SkillSource:
    """Resolve a --skill token: a bundled name, or a path to a skill dir/SKILL.md.

    Path rules: the path may be a directory containing SKILL.md or the SKILL.md
    itself. Frontmatter must declare ``name:`` (matching the directory name when
    a directory is given) and a non-empty ``description:``. Raises ValueError
    with a human-readable reason on any violation.
    """
    p = Path(token).expanduser()
    looks_like_path = os.sep in token or token.startswith((".", "~")) or p.exists()
    if not looks_like_path:
        return SkillSource(name=token, content=skill_content(token), bundled=True)

    md = p / "SKILL.md" if p.is_dir() else p
    if not md.is_file():
        raise ValueError(f"no SKILL.md found at {p}")
    content = md.read_text(encoding="utf-8")
    if not content.startswith("---"):
        raise ValueError(f"{md}: missing frontmatter block")
    name_m = _FRONTMATTER_NAME_RE.search(content)
    desc_m = _FRONTMATTER_DESC_RE.search(content)
    if not name_m:
        raise ValueError(f"{md}: frontmatter must declare `name:`")
    if not desc_m or not desc_m.group(1).strip():
        raise ValueError(f"{md}: frontmatter must declare a non-empty `description:`")
    name = name_m.group(1)
    # The name becomes a directory component of the install target — restrict it
    # to a simple slug so a hostile SKILL.md can't traverse out of the skills dir.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(
            f"{md}: frontmatter name {name!r} must be a simple slug ([A-Za-z0-9_-], no leading dot/separators)"
        )
    if p.is_dir() and p.name != name:
        raise ValueError(f"{md}: frontmatter name {name!r} must match directory name {p.name!r}")
    return SkillSource(name=name, content=content, bundled=False)


class ShippedSkillNameError(ValueError):
    """A path-loaded skill claims a name the CLI ships."""


SHIPPED_NAME_HINT = "give the skill a `name:` of its own; `comfy skills show <name>` prints the shipped one"


def refuse_shipped_name(src: SkillSource, origin: str) -> None:
    """Raise ShippedSkillNameError when a path-loaded skill claims a name the CLI ships.

    The install target is named from the frontmatter, so without this a file
    declaring ``name: comfy`` overwrites the shipped driver skill in every agent.
    Names compare case-folded, since ``Comfy`` and ``comfy`` are one folder on
    macOS and Windows. The shipped text itself still passes, which keeps a path
    to the CLI's own copy of a reference skill working. Uninstall never calls
    this: removing a shipped skill overwrites nothing.
    """
    if src.bundled:
        return
    shipped = next((n for n in readable_skill_names() if n.casefold() == src.name.casefold()), None)
    if shipped is None or src.content == skill_content(shipped):
        return
    raise ShippedSkillNameError(
        f"{origin}: frontmatter name {src.name!r} is the skill {shipped!r} that comfy-cli ships, "
        "and a path cannot replace it"
    )


# ---------------------------------------------------------------------------
# Install manifest — provenance and staleness tracking
# ---------------------------------------------------------------------------


def manifest_path() -> Path:
    """Return the path to the skills install manifest (in the CLI config dir)."""
    from comfy_cli.config_manager import ConfigManager

    return Path(ConfigManager().get_config_path()) / "skills-manifest.json"


def read_manifest() -> dict:
    """Read the manifest; returns {} on missing or corrupt file."""
    try:
        return json.loads(manifest_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_manifest(manifest: dict) -> None:
    """Atomically write the manifest (tmp + rename so a SIGINT can't corrupt it)."""
    atomic_write_text(manifest_path(), json.dumps(manifest, indent=2))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_installed(target_path: Path, skill_name: str, content: str) -> None:
    """Add or update the manifest entry for a successfully installed skill file."""
    from comfy_cli.config_manager import ConfigManager

    try:
        cli_version = ConfigManager().get_cli_version()
    except Exception:
        cli_version = "0.0.0"

    manifest = read_manifest()
    manifest[str(target_path)] = {
        "skill": skill_name,
        "sha256": _sha256(content),
        "cli_version": cli_version,
    }
    write_manifest(manifest)


def _remove_manifest_entry(target_path: Path) -> None:
    """Remove the manifest entry for an uninstalled skill file (if present)."""
    manifest = read_manifest()
    key = str(target_path)
    if key in manifest:
        del manifest[key]
        write_manifest(manifest)


SkillState = Literal["current", "stale", "modified", "missing", "unmanaged"]


def _compute_skill_state(path: Path, skill_name: str, manifest: dict) -> SkillState:
    """Compute the provenance state for a single installed skill file.

    States:
    - missing    — file does not exist on disk
    - current    — file matches the current bundled content exactly
    - stale      — file matches the manifest sha (user hasn't edited) but bundled moved on
    - modified   — file differs from manifest sha (user has edited it)
    - unmanaged  — file exists, no manifest entry, and differs from bundled content
    """
    if not path.exists():
        return "missing"

    try:
        file_content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "missing"

    file_sha = _sha256(file_content)

    # Try to get the current bundled content hash for comparison.
    try:
        bundled_content = skill_content(skill_name)
        bundled_sha = _sha256(bundled_content)
    except ValueError:
        # Not a bundled skill (path-based) — only manifest tells us if it's unmodified.
        bundled_sha = None

    if bundled_sha is not None and file_sha == bundled_sha:
        return "current"

    entry = manifest.get(str(path))
    if entry is None:
        # File exists, no manifest, differs from bundled — unmanaged.
        return "unmanaged"

    manifest_sha = entry.get("sha256", "")
    if file_sha == manifest_sha:
        # Matches what was installed, so the user hasn't edited it. For a bundled
        # skill that means the bundle moved on; for a path-installed one, with no
        # local copy to compare against, it is simply current, and calling it
        # stale would leave it permanently stale.
        return "stale" if bundled_sha is not None else "current"

    # File differs from both manifest and bundled — user edited it.
    return "modified"


def _agents_fence(skill_name: str) -> tuple[str, str]:
    return (f"<!-- {skill_name}:start -->", f"<!-- {skill_name}:end -->")


def codex_home() -> Path:
    """Codex's home directory: ``$CODEX_HOME`` when set, else ``~/.codex``."""
    env = os.environ.get("CODEX_HOME", "").strip()
    return Path(env).expanduser() if env else Path.home() / ".codex"


def _resolve_paths(*, skill_name: str, scope: Scope, project_root: Path) -> dict[TargetKind, Path]:
    """Map each target kind to the path it would be written to under `scope`.

    For ``user`` scope, paths are under ``~``.
    For ``project`` scope, paths are under ``project_root`` (typically cwd).
    """
    if scope == "user":
        home = Path.home()
        return {
            "claude-code": home / ".claude" / "skills" / skill_name / "SKILL.md",
            "cursor": home / ".cursor" / "rules" / f"{skill_name}.mdc",
            "agents-md": home / "AGENTS.md",
            # Codex reads its global instructions from $CODEX_HOME/AGENTS.md
            # (default ~/.codex/AGENTS.md).
            "codex": codex_home() / "AGENTS.md",
        }
    # At project scope Codex reads <project root>/AGENTS.md, the same file
    # ``agents-md`` writes, so ``codex`` has no entry of its own here and
    # ``_select_kinds`` folds it into ``agents-md``.
    return {
        "claude-code": project_root / ".claude" / "skills" / skill_name / "SKILL.md",
        "cursor": project_root / ".cursor" / "rules" / f"{skill_name}.mdc",
        "agents-md": project_root / "AGENTS.md",
    }


def _select_kinds(
    targets: Sequence[TargetKind] | None, all_paths: dict[TargetKind, Path], *, defaults: Sequence[TargetKind]
) -> list[TargetKind]:
    """The kinds to act on, each naming a distinct file.

    ``codex`` at project scope is the ``agents-md`` file; it is folded into that
    kind so one run never writes, removes or reports the same block twice.
    """
    requested: Sequence[TargetKind] = targets if targets else [k for k in defaults if k in all_paths]
    out: list[TargetKind] = []
    for kind in requested:
        if kind not in all_paths and kind == "codex":
            kind = "agents-md"
        if kind not in out:
            out.append(kind)
    return out


def default_skill_names() -> tuple[str, ...]:
    """Every skill an argument-free install writes: the bundled set."""
    return bundled_skill_names()


def _looks_like_path(token: str) -> bool:
    return os.sep in token or token.startswith((".", "~")) or Path(token).expanduser().exists()


@dataclass(frozen=True)
class _ResolvedSkill:
    """One skill to install, resolved from a token."""

    name: str
    content: str | None = None  # None when not fetched


def _resolve(skills: Sequence[str] | None, *, fetch: bool, refuse_shipped: bool = False) -> list[_ResolvedSkill]:
    """Resolve skill tokens once, so planning and installing cannot disagree.

    With ``fetch=False`` content stays None. That is all planning and ``status``
    need.

    The default set is resolved by name and never as a path. A directory in the
    working directory can share a skill's name, which every ComfyUI checkout
    does, and it must not shadow the bundled skill or abort the install.
    """
    if not skills:
        return [_resolve_named(name, fetch=fetch) for name in default_skill_names()]
    out: list[_ResolvedSkill] = []
    for token in skills:
        if _looks_like_path(token):
            # Raises ValueError on invalid path skills — caller handles.
            src = load_skill_source(token)
            if refuse_shipped:
                refuse_shipped_name(src, token)
            out.append(_ResolvedSkill(name=src.name, content=src.content if fetch else None))
        else:
            out.append(_resolve_named(token, fetch=fetch))
    return out


def _resolve_named(name: str, *, fetch: bool) -> _ResolvedSkill:
    _resolve_subdir(name)  # validates bundled name; raises ValueError on unknown
    return _ResolvedSkill(name=name, content=skill_content(name) if fetch else None)


def plan_install(
    *,
    scope: Scope = "user",
    targets: Sequence[TargetKind] | None = None,
    skills: Sequence[str] | None = None,
    project_root: Path | None = None,
) -> list[TargetPlan]:
    """Return a TargetPlan per (skill, target) pair.

    Default skills: every bundled one. Default targets: ``DEFAULT_TARGETS``.
    Default scope: user.
    """
    root = project_root or Path.cwd()
    plans: list[TargetPlan] = []
    for resolved in _resolve(skills, fetch=False):
        name = resolved.name
        all_paths = _resolve_paths(skill_name=name, scope=scope, project_root=root)
        kinds = _select_kinds(targets, all_paths, defaults=DEFAULT_TARGETS)
        for kind in kinds:
            path = all_paths[kind]
            plans.append(TargetPlan(skill=name, kind=kind, scope=scope, path=path, exists=path.exists()))
    return plans


def install(
    *,
    scope: Scope = "user",
    targets: Sequence[TargetKind] | None = None,
    skills: Sequence[str] | None = None,
    project_root: Path | None = None,
    dry_run: bool = False,
) -> list[TargetResult]:
    """Install (or preview) the chosen skills across the chosen targets.

    AGENTS.md gets one fenced block per skill (idempotent re-installs replace
    the block). Other targets are full file writes per skill.
    """
    root = project_root or Path.cwd()
    results: list[TargetResult] = []
    fenced_paths: dict[Path, TargetKind] = {}
    for resolved in _resolve(skills, fetch=True, refuse_shipped=True):
        all_paths = _resolve_paths(skill_name=resolved.name, scope=scope, project_root=root)
        kinds = _select_kinds(targets, all_paths, defaults=DEFAULT_TARGETS)
        for kind in kinds:
            path = all_paths[kind]
            if _skip_for_fenced_default(resolved.name, kind, skills):
                # A lean install also drops a sibling block an older full
                # install left, or the file stays at its full size forever.
                pruned = _prune_one(resolved.name, kind, scope, path, dry_run)
                if pruned.action != "absent":
                    results.append(pruned)
                fenced_paths.setdefault(path.resolve(), kind)
                continue
            if dry_run:
                results.append(
                    TargetResult(skill=resolved.name, kind=kind, scope=scope, path=path, action="would_write")
                )
                continue
            content = resolved.content or ""
            try:
                if kind == "claude-code":
                    _write_claude_skill(path, content)
                    _record_installed(path, resolved.name, content)
                elif kind == "cursor":
                    _write_cursor_rule(path, content, skill_name=resolved.name)
                    _record_installed(path, resolved.name, content)
                elif kind in _FENCED_KINDS:
                    _upsert_agents_md_block(path, content, skill_name=resolved.name)
                    fenced_paths.setdefault(path.resolve(), kind)
                results.append(TargetResult(skill=resolved.name, kind=kind, scope=scope, path=path, action="wrote"))
            except (OSError, UnicodeDecodeError) as e:
                results.append(
                    TargetResult(
                        skill=resolved.name, kind=kind, scope=scope, path=path, action="skipped", reason=str(e)
                    )
                )
    if not dry_run:
        results.extend(_sync_sibling_notes(fenced_paths, scope))
    return results


def uninstall(
    *,
    scope: Scope = "user",
    targets: Sequence[TargetKind] | None = None,
    skills: Sequence[str] | None = None,
    project_root: Path | None = None,
    dry_run: bool = False,
) -> list[TargetResult]:
    """Remove the chosen skills from each target. AGENTS.md keeps its other content."""
    results: list[TargetResult] = []
    # Removal also covers the opt-in ``codex`` file, so a bare uninstall undoes
    # an explicit ``--target codex`` install. At project scope it folds into
    # ``agents-md``.
    chosen = targets if targets else (*DEFAULT_TARGETS, "codex")
    fenced_paths: dict[Path, TargetKind] = {}
    for plan in plan_install(scope=scope, targets=chosen, skills=skills, project_root=project_root):
        if dry_run:
            try:
                present = _agents_block_present(plan.path, plan.skill) if plan.kind in _FENCED_KINDS else plan.exists
            except (OSError, UnicodeDecodeError):
                present = plan.exists
            action: Literal["would_remove", "absent"] = "would_remove" if present else "absent"
            results.append(
                TargetResult(skill=plan.skill, kind=plan.kind, scope=plan.scope, path=plan.path, action=action)
            )
            continue
        try:
            if plan.kind in _FENCED_KINDS:
                removed = _remove_agents_md_block(plan.path, skill_name=plan.skill)
                # Sync even when the block was already gone: a retry after a
                # failed pointer write must still repair the file.
                fenced_paths.setdefault(plan.path.resolve(), plan.kind)
                results.append(
                    TargetResult(
                        skill=plan.skill,
                        kind=plan.kind,
                        scope=plan.scope,
                        path=plan.path,
                        action="removed" if removed else "absent",
                    )
                )
            else:
                if plan.path.exists():
                    plan.path.unlink()
                    _remove_manifest_entry(plan.path)
                    results.append(
                        TargetResult(
                            skill=plan.skill,
                            kind=plan.kind,
                            scope=plan.scope,
                            path=plan.path,
                            action="removed",
                        )
                    )
                else:
                    results.append(
                        TargetResult(
                            skill=plan.skill,
                            kind=plan.kind,
                            scope=plan.scope,
                            path=plan.path,
                            action="absent",
                        )
                    )
        except (OSError, UnicodeDecodeError) as e:
            results.append(
                TargetResult(
                    skill=plan.skill,
                    kind=plan.kind,
                    scope=plan.scope,
                    path=plan.path,
                    action="skipped",
                    reason=str(e),
                )
            )
    # Removing the last sibling makes the pointer true again; restore it.
    results.extend(_sync_sibling_notes(fenced_paths, scope))
    return results


def _agents_block_present(path: Path, skill_name: str) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    start, end = _agents_fence(skill_name)
    return start in text and end in text


def _prune_one(name: str, kind: TargetKind, scope: Scope, path: Path, dry_run: bool) -> TargetResult:
    try:
        present = _agents_block_present(path, name) if kind in _FENCED_KINDS else path.exists()
    except (OSError, UnicodeDecodeError) as e:
        return TargetResult(skill=name, kind=kind, scope=scope, path=path, action="skipped", reason=str(e))
    if not present:
        return TargetResult(skill=name, kind=kind, scope=scope, path=path, action="absent")

    # Manifest guard: only delete a file when:
    #   (a) the manifest records it as comfy-managed, OR
    #   (b) no manifest file exists (legacy pre-manifest installs — converge anyway).
    if kind not in _FENCED_KINDS:
        mfile = manifest_path()
        manifest_exists = mfile.exists()
        if manifest_exists:
            manifest = read_manifest()
            if str(path) not in manifest:
                # File exists but is not comfy-managed — skip to preserve user files.
                return TargetResult(skill=name, kind=kind, scope=scope, path=path, action="absent")

    if dry_run:
        return TargetResult(
            skill=name,
            kind=kind,
            scope=scope,
            path=path,
            action="would_remove",
        )
    try:
        if kind in _FENCED_KINDS:
            _remove_agents_md_block(path, skill_name=name)
        else:
            path.unlink()
            _remove_manifest_entry(path)
            # Claude skills live in their own <name>/ dir — drop it if now empty.
            if kind == "claude-code" and not any(path.parent.iterdir()):
                path.parent.rmdir()
        return TargetResult(skill=name, kind=kind, scope=scope, path=path, action="removed")
    except OSError as e:
        return TargetResult(skill=name, kind=kind, scope=scope, path=path, action="skipped", reason=str(e))


def prune_retired(
    *,
    scope: Scope = "user",
    targets: Sequence[TargetKind] | None = None,
    project_root: Path | None = None,
    dry_run: bool = False,
) -> list[TargetResult]:
    """Remove any retired skills (see ``RETIRED_SKILLS``) left on disk.

    Idempotent and safe when none exist — every absent target reports
    ``absent``. Lets a machine that installed an older bundle converge to the
    current set on the next ``install``.
    """
    root = project_root or Path.cwd()
    results: list[TargetResult] = []
    for name in RETIRED_SKILLS:
        all_paths = _resolve_paths(skill_name=name, scope=scope, project_root=root)
        # ``codex`` is opt-in: no retired skill was ever written there, so a
        # bare prune leaves the user's Codex instructions file untouched.
        kinds = _select_kinds(targets, all_paths, defaults=DEFAULT_TARGETS)
        for kind in kinds:
            results.append(_prune_one(name, kind, scope, all_paths[kind], dry_run))
    return results


# ---------------------------------------------------------------------------
# per-target writers
# ---------------------------------------------------------------------------


def _backup_if_user_edited(path: Path, expected_content: str) -> Path | None:
    """If `path` exists with content that differs from what we'd write, save a
    timestamped `.bak` so a user's hand-edits aren't silently destroyed.

    Returns the backup path (or None if no backup was needed).
    """
    if not path.exists():
        return None
    try:
        current = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if current == expected_content:
        return None
    from datetime import datetime

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    bak = path.with_suffix(path.suffix + f".{ts}.bak")
    try:
        bak.write_text(current, encoding="utf-8")
    except OSError:
        return None
    return bak


def _write_claude_skill(path: Path, content: str) -> None:
    _backup_if_user_edited(path, content)
    atomic_write_text(path, content)


def frontmatter_description(content: str) -> str:
    """The skill's ``description:`` from its frontmatter, whitespace-collapsed, or "".

    Searches the frontmatter block alone. A ``description:`` line in the body,
    inside a YAML example say, documents something else.

    Read as YAML rather than as a line, so a description quoted to carry a
    ``": "`` gives back its value and not its quotes. The regex stays as the
    fallback for frontmatter YAML rejects, and for frontmatter it reads as
    something other than a string: ``description: #1 way to break YAML`` parses
    fine and yields None. Either is still worth a description here, because this
    feeds ``comfy skills list`` and the Cursor rule.
    """
    if not content.startswith("---\n"):
        return ""
    _, _, rest = content.partition("---\n")
    front, _, _ = rest.partition("---\n")

    import yaml

    try:
        parsed = yaml.safe_load(front)
    except Exception:
        # Not just YAMLError: a deeply nested document raises RecursionError, which
        # would otherwise escape into install() and abort it between two targets.
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("description"), str):
        return " ".join(parsed["description"].split())

    m = _FRONTMATTER_DESC_RE.search(front)
    return " ".join(m.group(1).split()) if m and m.group(1).strip() else ""


def _cursor_description_for(skill_name: str, content: str) -> str:
    """The Cursor rule's description, taken from the skill's own frontmatter.

    Cursor decides whether to surface a rule from this line, so it has to say
    what the skill is for. Reading it from the skill means one description per
    skill rather than a second copy here that goes stale — which the copy this
    replaced had already done, having never gained an entry for a skill added
    after it was written.
    """
    return frontmatter_description(content) or f"comfy CLI skill: {skill_name}"


def _write_cursor_rule(path: Path, content: str, *, skill_name: str) -> None:
    body = _strip_frontmatter(content)
    # Quote the description: a path-installed skill's text is not ours to
    # constrain. An unquoted `Build: a thing` or a leading `#`
    # is a YAML parse error, so Cursor drops a rule that installed fine. A JSON
    # string is a valid YAML double-quoted scalar, and the description is already
    # whitespace-collapsed to one line.
    description = json.dumps(_cursor_description_for(skill_name, content), ensure_ascii=False)
    rule = f'---\ndescription: {description}\nglobs: "**/*"\nalwaysApply: false\n---\n\n{body}'
    _backup_if_user_edited(path, rule)
    atomic_write_text(path, rule)


def _upsert_agents_md_block(path: Path, content: str, *, skill_name: str) -> None:
    start, end = _agents_fence(skill_name)
    if start in content or end in content:
        # A body carrying its own fence marker would end the block early, and
        # whatever followed would survive uninstall and prune.
        raise OSError(f"skill body contains its own fence marker {end!r}; refusing to write it")
    # Write through a symlink (e.g. a dotfiles-managed AGENTS.md) rather than
    # replacing the link with a regular file.
    path = path.resolve()
    block = f"\n{start}\n{content}\n{end}\n"
    if not path.exists():
        atomic_write_text(path, block.lstrip("\n"))
        return
    existing = path.read_text(encoding="utf-8")
    if start in existing and end in existing:
        before, _, rest = existing.partition(start)
        _, _, after = rest.partition(end)
        new = before.rstrip() + "\n\n" + block.lstrip("\n") + after.lstrip("\n")
    else:
        new = existing.rstrip() + "\n" + block
    atomic_write_text(path, new)


def _remove_agents_md_block(path: Path, *, skill_name: str) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    start, end = _agents_fence(skill_name)
    if start not in text or end not in text:
        return False
    before, _, rest = text.partition(start)
    _, _, after = rest.partition(end)
    new = before.rstrip() + ("\n" + after.lstrip("\n") if after.strip() else "\n")
    atomic_write_text(path.resolve(), new)
    return True


def _strip_frontmatter(content: str) -> str:
    if not content.startswith("---\n"):
        return content
    _, _, rest = content.partition("---\n")
    _, _, body = rest.partition("---\n")
    return body.lstrip("\n")
