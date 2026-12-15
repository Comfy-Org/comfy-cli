- Changelog entries can be added as one file per change in `changelog.d/`
  (`<slug>.<section>.md`) instead of editing `## [Unreleased]`, so PRs stop
  conflicting with each other on `CHANGELOG.md`.
  `scripts/fold_changelog_fragments.py` folds them in at release time, and CI
  checks fragment names and bodies.
