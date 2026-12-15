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
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    d = tmp_path / "changelog.d"
    d.mkdir()
    (d / "README.md").write_text("how to write a fragment\n")
    for name, body in fragments.items():
        (d / name).write_text(body, encoding="utf-8")
    return tmp_path


def test_appends_under_existing_section_and_deletes_fragments(tmp_path):
    root = _repo(tmp_path, {"a.added.md": "- new added.\n", "b.fixed.md": "- new fix.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "- existing added entry.\n- new added.\n\n### Fixed" in text
    assert "- existing fix.\n- new fix.\n\n## [1.0.0]" in text
    assert sorted(p.name for p in (root / "changelog.d").iterdir()) == ["README.md"]


def test_missing_section_is_created_in_keep_a_changelog_order(tmp_path):
    root = _repo(tmp_path, {"c.changed.md": "- changed thing.\n", "s.security.md": "- sec.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.index("### Added") < text.index("### Changed") < text.index("### Fixed")
    assert text.index("### Fixed") < text.index("### Security") < text.index("## [1.0.0]")
    # The released section is untouched.
    assert text.endswith("## [1.0.0] - 2026-01-01\n\n### Added\n\n- shipped.\n")


def test_two_fragments_for_one_section_fold_in_file_name_order(tmp_path):
    root = _repo(tmp_path, {"z.added.md": "- second.\n", "a.added.md": "- first.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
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
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == BASE
    assert (root / "changelog.d" / name).exists()


def test_check_counts_valid_fragments_without_writing(tmp_path, capsys):
    root = _repo(tmp_path, {"a.added.md": "- x\n"})
    assert fold_mod.main(["--root", str(root), "--check"]) == 0
    assert "1 changelog fragment(s) valid" in capsys.readouterr().out
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == BASE


def test_dot_in_slug_names_the_slug_rule(tmp_path, capsys):
    root = _repo(tmp_path, {"v1.2-fix.fixed.md": "- x\n"})
    assert fold_mod.main(["--root", str(root), "--check"]) == 1
    captured = capsys.readouterr()
    assert "(no dots)" in captured.out + captured.err


def test_no_unreleased_heading_is_an_error(tmp_path):
    root = _repo(tmp_path, {"a.added.md": "- x\n"}, changelog="# Changelog\n\n## [1.0.0]\n")
    assert fold_mod.main(["--root", str(root)]) == 1
    assert (root / "changelog.d" / "a.added.md").exists()


@pytest.mark.parametrize(
    "body",
    [
        "- entry.\n\n## [0.9.0]\n\n- moved.\n",
        "- entry.\n### Fixed\n- misfiled.\n",
        "- entry.\n  ## indented heading\n",
        "- entry.\nnot a bullet\n",
    ],
)
def test_fragment_that_would_move_section_boundaries_is_rejected(tmp_path, body):
    root = _repo(tmp_path, {"x.added.md": body})
    assert fold_mod.main(["--root", str(root)]) == 1
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == BASE
    assert (root / "changelog.d" / "x.added.md").exists()


def test_indented_continuation_lines_are_accepted(tmp_path):
    root = _repo(tmp_path, {"x.added.md": "- entry\n  continued.\n"})
    assert fold_mod.main(["--root", str(root)]) == 0
    assert "- entry\n  continued.\n" in (root / "CHANGELOG.md").read_text(encoding="utf-8")


def test_subdirectory_and_symlink_are_errors_and_dotfiles_are_skipped(tmp_path):
    root = _repo(tmp_path, {".DS_Store": "x", "x.added.md~": "x"})
    assert fold_mod.main(["--root", str(root), "--check"]) == 0
    (root / "changelog.d" / "fixed").mkdir()
    (root / "changelog.d" / "y.fixed.md").symlink_to(root / "CHANGELOG.md")
    with pytest.raises(fold_mod.FragmentError, match=r"fixed: is a directory[\s\S]*y\.fixed\.md: is a symlink"):
        fold_mod.read_fragments(root / "changelog.d")


def test_bom_and_crlf_fragment_is_read(tmp_path):
    root = _repo(tmp_path, {})
    (root / "changelog.d" / "x.added.md").write_bytes("﻿- bom entry.\r\n".encode())
    assert fold_mod.main(["--root", str(root)]) == 0
    assert "- existing added entry.\n- bom entry.\n" in (root / "CHANGELOG.md").read_text(encoding="utf-8")


def test_unrelated_line_separators_survive_the_fold(tmp_path):
    changelog = BASE.replace("- shipped.", "- shipped still one line.")
    root = _repo(tmp_path, {"x.fixed.md": "- y.\n"}, changelog=changelog)
    assert fold_mod.main(["--root", str(root)]) == 0
    assert "- shipped still one line." in (root / "CHANGELOG.md").read_text(encoding="utf-8")


def test_no_fragments_leaves_changelog_untouched(tmp_path):
    root = _repo(tmp_path, {})
    before = (root / "CHANGELOG.md").stat().st_mtime_ns
    assert fold_mod.main(["--root", str(root)]) == 0
    assert (root / "CHANGELOG.md").stat().st_mtime_ns == before


def test_check_empty_fails_while_fragments_remain(tmp_path, capsys):
    root = _repo(tmp_path, {"x.added.md": "- x.\n"})
    assert fold_mod.main(["--root", str(root), "--check", "--empty"]) == 1
    assert "x.added.md" in capsys.readouterr().err
    (root / "changelog.d" / "x.added.md").unlink()
    assert fold_mod.main(["--root", str(root), "--check", "--empty"]) == 0


def test_failed_delete_names_the_leftovers_and_says_not_to_rerun(tmp_path, capsys, monkeypatch):
    root = _repo(tmp_path, {"x.added.md": "- x.\n"})
    real_unlink = Path.unlink

    def refuse(self, *a, **k):
        if self.name == "x.added.md":
            raise PermissionError("read-only")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", refuse)
    assert fold_mod.main(["--root", str(root)]) == 1
    err = capsys.readouterr().err
    assert "x.added.md" in err and "do NOT re-run" in err
    assert "- x." in (root / "CHANGELOG.md").read_text(encoding="utf-8")


def test_empty_heading_keeps_a_blank_line_and_new_block_is_separated(tmp_path):
    changelog = BASE.replace("### Fixed\n\n- existing fix.\n", "### Fixed\n")
    root = _repo(tmp_path, {"a.fixed.md": "- f.\n", "b.changed.md": "- c.\n"}, changelog=changelog)
    assert fold_mod.main(["--root", str(root)]) == 0
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "### Fixed\n\n- f.\n" in text
    assert "- existing added entry.\n\n### Changed\n\n- c.\n\n### Fixed" in text


def test_crlf_changelog_keeps_its_line_endings(tmp_path):
    root = _repo(tmp_path, {"x.added.md": "- new.\n"})
    changelog = root / "CHANGELOG.md"
    changelog.write_bytes(BASE.replace("\n", "\r\n").encode())
    assert fold_mod.main(["--root", str(root)]) == 0
    expected = BASE.replace("- existing added entry.", "- existing added entry.\n- new.")
    assert changelog.read_bytes() == expected.replace("\n", "\r\n").encode()


def test_undecodable_changelog_leaves_fragments_available(tmp_path, capsys):
    root = _repo(tmp_path, {"x.added.md": "- new.\n"})
    changelog = root / "CHANGELOG.md"
    changelog.write_bytes(b"\xff")
    assert fold_mod.main(["--root", str(root)]) == 1
    assert "Could not fold changelog fragments" in capsys.readouterr().err
    assert changelog.read_bytes() == b"\xff"
    assert (root / "changelog.d" / "x.added.md").exists()


@pytest.mark.parametrize(
    "fixed_heading, release_heading",
    [("  ### Fixed", "## [1.0.0] - 2026-01-01"), ("### Fixed", "  ## [1.0.0] - 2026-01-01")],
)
def test_indented_heading_is_a_boundary_as_well_as_a_match(fixed_heading, release_heading):
    """Lookup and boundary scans agree on an indented heading (comfy-cli#1251 review)."""
    changelog = BASE.replace("### Fixed", fixed_heading, 1).replace("## [1.0.0] - 2026-01-01", release_heading)
    out = fold_mod.fold(changelog, [(Path("a.md"), "Added", "- new added entry.")])
    lines = out.split("\n")
    added = lines.index("- new added entry.")
    assert lines.index("- existing added entry.") < added < lines.index(fixed_heading)
    out = fold_mod.fold(changelog, [(Path("b.md"), "Fixed", "- new fix.")])
    lines = out.split("\n")
    assert lines.index(fixed_heading) < lines.index("- new fix.") < lines.index(release_heading)
