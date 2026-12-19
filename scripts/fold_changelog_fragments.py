"""Fold `changelog.d/` fragments into `## [Unreleased]` in CHANGELOG.md.

Every PR that edits `## [Unreleased]` directly conflicts with every other PR that does, because
they all append to the same few lines. A fragment is one new file per change, and two PRs that add
two different files cannot conflict. The release roll (CONTRIBUTING.md, "Cutting a release",
step 1) runs this script first, so the fragments land in CHANGELOG.md before the heading is
renamed.

A fragment is `changelog.d/<slug>.<section>.md`, where `<section>` is one of the Keep a Changelog
sections below (lower case), and its body is the Markdown bullet(s) to add. Each fragment's body is
appended under the first `### <Section>` heading inside `## [Unreleased]`; a missing heading is
created in Keep a Changelog order.

Usage:
    python scripts/fold_changelog_fragments.py                  # fold, then delete the folded fragments
    python scripts/fold_changelog_fragments.py --check          # validate fragment names and bodies only
    python scripts/fold_changelog_fragments.py --check --empty  # also fail if any fragment is left
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

SECTIONS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
_NAME = re.compile(r"^(?P<slug>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<section>[a-z]+)\.md$")
_IGNORED = {"README.md", ".gitkeep"}
# A heading inside a fragment would move the section boundaries the fold relies on.
_HEADING = re.compile(r"^\s*#{1,6}(\s|$)")


def _ignored(name: str) -> bool:
    # Dotfiles (.DS_Store, .x.md.swp) and editor backups (x.md~) are never fragments.
    return name in _IGNORED or name.startswith(".") or name.endswith("~")


class FragmentError(ValueError):
    pass


def read_fragments(directory: Path) -> list[tuple[Path, str, str]]:
    """Return (path, Section, body) per fragment, sorted by file name. Raises on a bad fragment."""
    found: list[tuple[Path, str, str]] = []
    errors: list[str] = []
    if directory.is_symlink():
        raise FragmentError(f"{directory.name}: must be a directory, not a symlink")
    if not directory.is_dir():
        return found
    for path in sorted(directory.iterdir()):
        if _ignored(path.name):
            continue
        if path.is_symlink() or not path.is_file():
            kind = "a symlink" if path.is_symlink() else "a directory" if path.is_dir() else "not a regular file"
            errors.append(f"{path.name}: is {kind}; fragments are regular files directly in changelog.d/")
            continue
        m = _NAME.match(path.name)
        section = m and m.group("section").capitalize()
        if not m or section not in SECTIONS:
            errors.append(
                f"{path.name}: name must be <slug>.<section>.md, where <slug> uses only letters, digits, "
                "'-' and '_' (no dots), and <section> is one of "
                f"{', '.join(s.lower() for s in SECTIONS)}"
            )
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as f:
                body = f.read().replace("\r\n", "\n").strip()
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{path.name}: unreadable ({exc})")
            continue
        if not body:
            errors.append(f"{path.name}: empty fragment")
            continue
        if not body.startswith("- "):
            errors.append(f"{path.name}: body must be Markdown bullet(s) starting with '- '")
            continue
        bad = next(
            (
                line
                for line in body.split("\n")
                if _HEADING.match(line) or (line.strip() and not line.startswith(("- ", " ", "\t")))
            ),
            None,
        )
        if bad is not None:
            errors.append(
                f"{path.name}: every line must be a '- ' bullet, an indented continuation or blank; got {bad!r}"
            )
            continue
        found.append((path, section, body))
    if errors:
        raise FragmentError("\n".join(errors))
    return found


def _heading(line: str) -> str:
    """`line` stripped if it is a Markdown ATX heading (at most 3 leading spaces), else ''.

    Every lookup and every boundary scan in `fold` goes through this, so a heading one
    of them recognises is never invisible to the other.
    """
    stripped = line.lstrip(" ")
    return line.strip() if len(line) - len(stripped) <= 3 and stripped.startswith("#") else ""


def fold(changelog: str, fragments: list[tuple[Path, str, str]]) -> str:
    """Return `changelog` with each fragment body appended under its Unreleased section."""
    # split("\n"), not splitlines(): the latter also breaks on U+2028 and friends.
    newline = "\r\n" if changelog.count("\n") == changelog.count("\r\n") and "\r\n" in changelog else "\n"
    trailing = changelog.endswith(newline)
    lines = (changelog[: -len(newline)] if trailing else changelog).split(newline)
    try:
        start = next(i for i, line in enumerate(lines) if _heading(line) == "## [Unreleased]")
    except StopIteration:
        raise FragmentError("CHANGELOG.md has no '## [Unreleased]' heading") from None
    for _path, section, body in fragments:
        end = next(
            (i for i in range(start + 1, len(lines)) if _heading(lines[i]).startswith("## ")),
            len(lines),
        )
        heading = next(
            (i for i in range(start + 1, end) if _heading(lines[i]) == f"### {section}"),
            None,
        )
        if heading is None:
            # Insert before the first existing section that comes later in Keep a Changelog order.
            later = SECTIONS[SECTIONS.index(section) + 1 :]
            at = next(
                (i for i in range(start + 1, end) if _heading(lines[i]) in {f"### {s}" for s in later}),
                end,
            )
            block = [f"### {section}", "", *body.split("\n"), ""]
            if lines[at - 1].strip():
                block.insert(0, "")
            lines[at:at] = block
            continue
        # Append after the last non-blank line of this section.
        sec_end = next(
            (i for i in range(heading + 1, end) if _heading(lines[i]).startswith("### ")),
            end,
        )
        last = sec_end - 1
        while last > heading and not lines[last].strip():
            last -= 1
        new = body.split("\n")
        if last == heading:
            new.insert(0, "")  # empty heading: keep the blank line under it
        if last + 1 == sec_end and sec_end < len(lines):
            new.append("")
        lines[last + 1 : last + 1] = new
    return newline.join(lines) + (newline if trailing else "")


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="validate fragments, change nothing")
    parser.add_argument(
        "--empty", action="store_true", help="with --check: fail if any fragment is left (run on main before tagging)"
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    try:
        fragments = read_fragments(args.root / "changelog.d")
        if args.check:
            if args.empty and fragments:
                print(
                    f"{len(fragments)} changelog fragment(s) not folded: "
                    + ", ".join(p.name for p, _, _ in fragments)
                    + ". Fold them into this release before tagging.",
                    file=sys.stderr,
                )
                return 1
            print(f"{len(fragments)} changelog fragment(s) valid")
            return 0
        if not fragments:
            print("no changelog fragments to fold")
            return 0
        changelog_path = args.root / "CHANGELOG.md"
        with changelog_path.open(encoding="utf-8", newline="") as f:
            folded = fold(f.read(), fragments)
        _write_atomic(changelog_path, folded)
    except FragmentError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"Could not fold changelog fragments: {exc}", file=sys.stderr)
        return 1
    left = []
    for path, _section, _body in fragments:
        try:
            path.unlink()
        except OSError:
            left.append(path)
    if left:
        print(
            "CHANGELOG.md now contains every fragment, but these could not be deleted. Delete them by hand "
            "and do NOT re-run the fold, or their entries are added twice:\n" + "\n".join(f"  {p}" for p in left),
            file=sys.stderr,
        )
        return 1
    print(f"folded {len(fragments)} changelog fragment(s) into CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
