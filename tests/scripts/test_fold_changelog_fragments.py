import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fold_changelog_fragments",
    Path(__file__).resolve().parents[2] / "scripts" / "fold_changelog_fragments.py",
)
fold_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fold_mod)

BASE = """# Changelog

## [Unreleased]

### Added

- existing added entry.

### Fixed

- existing fix.

## [1.0.0] - 2026-01-01

### Added

- shipped.
"""


def _repo(tmp_path: Path, fragments: dict[str, str], changelog: str = BASE) -> Path:
    (tmp_path / "CHANGELOG.md").write_text(changelog)
    d = tmp_path / "changelog.d"
    d.mkdir()
    (d / "README.md").write_text("how to write a fragment\n")
    for name, body in fragments.items():
        (d / name).write_text(body)
    return tmp_path


def test_appends_under_existing_section_and_deletes_fragments(tmp_path):
    root = _repo(tmp_path, {"a.added.md": "- new added.\n", "b.fixed.md": "- new fix.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text()
    assert "- existing added entry.\n- new added.\n\n### Fixed" in text
    assert "- existing fix.\n- new fix.\n\n## [1.0.0]" in text
    assert sorted(p.name for p in (root / "changelog.d").iterdir()) == ["README.md"]


def test_missing_section_is_created_in_keep_a_changelog_order(tmp_path):
    root = _repo(tmp_path, {"c.changed.md": "- changed thing.\n", "s.security.md": "- sec.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text()
    assert text.index("### Added") < text.index("### Changed") < text.index("### Fixed")
    assert text.index("### Fixed") < text.index("### Security") < text.index("## [1.0.0]")
    # The released section is untouched.
    assert text.endswith("## [1.0.0] - 2026-01-01\n\n### Added\n\n- shipped.\n")


def test_two_fragments_for_one_section_fold_in_file_name_order(tmp_path):
    root = _repo(tmp_path, {"z.added.md": "- second.\n", "a.added.md": "- first.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text()
    assert "- existing added entry.\n- first.\n- second.\n" in text


@pytest.mark.parametrize(
    "name,body",
    [
        ("bad.misc.md", "- x\n"),
        ("noext.added", "- x\n"),
        ("empty.added.md", "\n"),
        ("prose.added.md", "not a bullet\n"),
    ],
)
def test_bad_fragment_fails_check_and_changes_nothing(tmp_path, name, body):
    root = _repo(tmp_path, {name: body})
    assert fold_mod.main(["--root", str(root), "--check"]) == 1
    assert fold_mod.main(["--root", str(root)]) == 1
    assert (root / "CHANGELOG.md").read_text() == BASE
    assert (root / "changelog.d" / name).exists()


def test_check_counts_valid_fragments_without_writing(tmp_path, capsys):
    root = _repo(tmp_path, {"a.added.md": "- x\n"})
    assert fold_mod.main(["--root", str(root), "--check"]) == 0
    assert "1 changelog fragment(s) valid" in capsys.readouterr().out
    assert (root / "CHANGELOG.md").read_text() == BASE


def test_no_unreleased_heading_is_an_error(tmp_path):
    root = _repo(tmp_path, {"a.added.md": "- x\n"}, changelog="# Changelog\n\n## [1.0.0]\n")
    assert fold_mod.main(["--root", str(root)]) == 1
    assert (root / "changelog.d" / "a.added.md").exists()
