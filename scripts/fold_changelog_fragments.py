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
    python scripts/fold_changelog_fragments.py          # fold, then delete the folded fragments
    python scripts/fold_changelog_fragments.py --check  # validate fragment names and bodies only
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SECTIONS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
_NAME = re.compile(r"^(?P<slug>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<section>[a-z]+)\.md$")
_IGNORED = {"README.md", ".gitkeep"}


class FragmentError(ValueError):
    pass


def read_fragments(directory: Path) -> list[tuple[Path, str, str]]:
    """Return (path, Section, body) per fragment, sorted by file name. Raises on a bad fragment."""
    found: list[tuple[Path, str, str]] = []
    errors: list[str] = []
    if not directory.is_dir():
        return found
    for path in sorted(directory.iterdir()):
        if path.name in _IGNORED or path.is_dir():
            continue
        m = _NAME.match(path.name)
        section = m and m.group("section").capitalize()
        if not m or section not in SECTIONS:
            errors.append(
                f"{path.name}: name must be <slug>.<section>.md with section one of "
                f"{', '.join(s.lower() for s in SECTIONS)}"
            )
            continue
        body = path.read_text(encoding="utf-8").strip()
        if not body:
            errors.append(f"{path.name}: empty fragment")
            continue
        if not body.startswith("- "):
            errors.append(f"{path.name}: body must be Markdown bullet(s) starting with '- '")
            continue
        found.append((path, section, body))
    if errors:
        raise FragmentError("\n".join(errors))
    return found


def fold(changelog: str, fragments: list[tuple[Path, str, str]]) -> str:
    """Return `changelog` with each fragment body appended under its Unreleased section."""
    lines = changelog.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "## [Unreleased]")
    except StopIteration:
        raise FragmentError("CHANGELOG.md has no '## [Unreleased]' heading") from None
    for _path, section, body in fragments:
        end = next(
            (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
            len(lines),
        )
        heading = next(
            (i for i in range(start + 1, end) if lines[i].strip() == f"### {section}"),
            None,
        )
        if heading is None:
            # Insert before the first existing section that comes later in Keep a Changelog order.
            later = SECTIONS[SECTIONS.index(section) + 1 :]
            at = next(
                (i for i in range(start + 1, end) if lines[i].strip() in {f"### {s}" for s in later}),
                end,
            )
            block = [f"### {section}", "", *body.splitlines(), ""]
            if at == end and lines[at - 1].strip():
                block.insert(0, "")
            lines[at:at] = block
            continue
        # Append after the last non-blank line of this section.
        sec_end = next(
            (i for i in range(heading + 1, end) if lines[i].startswith("### ")),
            end,
        )
        last = sec_end - 1
        while last > heading and not lines[last].strip():
            last -= 1
        lines[last + 1 : last + 1] = body.splitlines()
    return "\n".join(lines) + ("\n" if changelog.endswith("\n") else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="validate fragments, change nothing")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    try:
        fragments = read_fragments(args.root / "changelog.d")
        if args.check:
            print(f"{len(fragments)} changelog fragment(s) valid")
            return 0
        changelog_path = args.root / "CHANGELOG.md"
        changelog_path.write_text(fold(changelog_path.read_text(encoding="utf-8"), fragments), encoding="utf-8")
    except FragmentError as exc:
        print(exc, file=sys.stderr)
        return 1
    for path, _section, _body in fragments:
        path.unlink()
    print(f"folded {len(fragments)} changelog fragment(s) into CHANGELOG.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
