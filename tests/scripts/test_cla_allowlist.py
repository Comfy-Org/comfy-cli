"""The CLA allowlist derivation, exercised against the bypasses it exists to close.

`.github/workflows/cla.yml` runs on `pull_request_target`, so every value it
derives from a commit is attacker-controlled. The step therefore allowlists only
logins GitHub itself resolved. These tests run the shipped shell text -- not a
copy of it -- with the `gh api` call replaced by a fixture, so a future edit that
reintroduces a free-form git name fails here rather than in production.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "cla.yml"
_SENTINEL = "commit_logins"


def _derivation_script() -> str:
    """Return the step's shell text with the API fetch replaced by a fixture.

    Keeping the real text is the point: a test that restates the logic would pass
    while the workflow regressed.
    """
    workflow = yaml.safe_load(_WORKFLOW.read_text())
    runs = [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if _SENTINEL in step.get("run", "")
    ]
    assert len(runs) == 1, f"expected exactly one step deriving {_SENTINEL}, found {len(runs)}"
    body = runs[0]

    # Drop the `gh api` guard; the fixture supplies `commit_logins` instead.
    # The YAML loader strips the block scalar's indentation, so match whatever
    # indentation the closing `fi` ends up with rather than the file's.
    body, substitutions = re.subn(
        r"if ! commit_logins=\$\(gh api.*?\n\s*fi\n",
        "",
        body,
        count=1,
        flags=re.DOTALL,
    )
    assert substitutions == 1, "could not find the API fetch guard to replace"
    assert "gh api" not in body, "the API fetch was not replaced; the test would hit the network"
    assert "commit_logins" in body, "fixture variable is no longer read by the step"
    return body


_SCRIPT = _derivation_script()


def _derive(author: str, commit_logins: str, *, pipefail: bool = False) -> str:
    """Run the step and return the allowlist suffix it appended, or ""."""
    flags = "set -eo pipefail\n" if pipefail else "set -e\n"
    prelude = (
        f"{flags}"
        f"PR_AUTHOR={author!r}\n"
        f"BASE_ALLOWLIST=BASE\n"
        f"commit_logins=$(cat <<'__FIXTURE__'\n{commit_logins}\n__FIXTURE__\n)\n"
    )
    proc = subprocess.run(
        ["bash", "-c", prelude + _SCRIPT],
        capture_output=True,
        text=True,
        env={"GITHUB_OUTPUT": "/dev/stdout", "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, f"step aborted: {proc.stderr}"
    written = [ln for ln in proc.stdout.splitlines() if ln.startswith("allowlist=")]
    assert len(written) == 1, f"expected one allowlist line, got {written}"
    value = written[0][len("allowlist=") :]
    return "" if value == "BASE" else value.removeprefix("BASE,")


def test_the_author_alone_is_never_allowlisted() -> None:
    """The author must sign, so their own login must not reach the allowlist."""
    assert _derive("alice", "alice\nalice") == ""


def test_a_co_committers_login_is_allowlisted() -> None:
    assert _derive("alice", "alice\nbob") == "bob"


def test_several_co_committers_are_joined_with_commas() -> None:
    assert _derive("alice", "carol\nbob\nalice") == "bob,carol"


def test_the_author_comparison_ignores_case() -> None:
    """GitHub logins are case-insensitive, so `Alice` is still the author."""
    assert _derive("alice", "Alice\nALICE") == ""


@pytest.mark.parametrize(
    ("label", "value"),
    [
        # A derived "*" became an unanchored regex inside the CLA action and
        # matched every committer, satisfying the CLA with no signature.
        ("a bare star", "*"),
        # The action splits the allowlist on ",", so a name containing one
        # injects an extra entry.
        ("a comma-bearing display name", "Last, First"),
        # The action `.trim()`s each entry and JS trim() strips Unicode
        # whitespace, so this trimmed back to the author's own login.
        ("the author with a trailing U+00A0", "alice "),
        ("the author with a trailing U+FEFF", "alice﻿"),
        # An interior CR can act as a line break for the runner and start a
        # further workflow command.
        ("a value containing a carriage return", "bob\r::add-mask::x"),
        # Any accepted value is an allowlist entry, so an author committing
        # under an unlinked email was allowlisted by their display name.
        ("an ordinary display name", "Some Name"),
        ("a login-shaped value with a leading hyphen", "-bob"),
        ("a login-shaped value with a double hyphen", "b--ob"),
    ],
)
def test_values_that_are_not_resolvable_logins_are_rejected(label: str, value: str) -> None:
    assert _derive("alice", value) == "", label


def test_an_internal_single_hyphen_is_a_valid_login() -> None:
    """The charset filter must not reject the bot logins this step exists to pass."""
    assert _derive("alice", "comfy-pr-bot") == "comfy-pr-bot"


def test_unresolved_identities_contribute_nothing() -> None:
    """Blank lines are commits whose email matched no account: the CLA must ask."""
    assert _derive("alice", "\n\n") == ""


def test_the_step_survives_pipefail() -> None:
    """Each grep exits 1 on a legitimate PR, so `|| true` is load-bearing.

    The workflow's default shell is `bash -e`; this pins the behaviour against a
    future change to `bash -eo pipefail`, which would otherwise abort the step
    before it wrote an allowlist.
    """
    assert _derive("alice", "alice\nalice", pipefail=True) == ""
