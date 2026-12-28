# Changelog fragments

Record a user-facing change as **one new file here** instead of editing
`## [Unreleased]` in `CHANGELOG.md`. Two PRs that each add a file cannot
conflict; two PRs that each append to `## [Unreleased]` always do.

- Name: `<slug>.<section>.md`, for example `codex-skills-target.added.md`.
  `<slug>` uses only letters, digits, `-` and `_` (no dots).
  `<section>` is one of `added`, `changed`, `deprecated`, `removed`, `fixed`,
  `security`.
- Body: the Markdown bullet(s) exactly as they should read in `CHANGELOG.md`,
  starting with `- `. Mark a change that alters what a script sees
  `**Breaking:**`, as CONTRIBUTING.md asks.
- Check locally: `python scripts/fold_changelog_fragments.py --check`.

The release roll runs `python scripts/fold_changelog_fragments.py`, which
appends each fragment under its section in `## [Unreleased]` and deletes the
folded files. Editing `CHANGELOG.md` directly still works; fragments just
avoid the conflict.
