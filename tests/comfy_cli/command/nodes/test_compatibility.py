import json
import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from comfy_cli.command.custom_nodes.command import app

runner = CliRunner()


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "generated-pack"\nversion = "1.0.0"\nlicense = "MIT"\n',
        encoding="utf-8",
    )
    return tmp_path


def verdict(*args):
    result = runner.invoke(app, ["check-compatibility", *args])
    assert result.exit_code == 0, (result.output, result.exception)
    output = json.loads(result.stdout)
    assert output == {
        "schema_version": 1,
        "local_validation": output["local_validation"],
        "cloud_compatibility": output["cloud_compatibility"],
        "cloud_check": "routeguard",
    }
    return output["local_validation"], output["cloud_compatibility"]


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ({"violations": 1, "warnings": 0}, "failed"),
        ({"violations": 0, "warnings": 0}, "passed"),
        ({"violations": 0, "warnings": 1}, "unknown"),
        ({"violations": False, "warnings": 0}, "unknown"),
        ({"violations": 0}, "unknown"),
        (None, "unknown"),
    ],
)
def test_independent_verdict(pack, monkeypatch, report, expected):
    scanner = pack.parent / "routeguard"
    run = subprocess.run

    def run_check(args, **kwargs):
        if args[0] == str(scanner):
            assert args[1:] == ["--dir", str(pack), "--format", "json", "--fail-on", "never"]
            return subprocess.CompletedProcess(args, 0, json.dumps(report), "")
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_check)
    assert verdict("--routeguard", str(scanner)) == ("passed", expected)


def test_unavailable_scanner(pack):
    assert verdict("--routeguard", str(pack.parent / "missing-routeguard")) == ("passed", "unknown")
    assert verdict() == ("passed", "unknown")


def test_invalid_local_metadata(pack):
    (pack / "pyproject.toml").unlink()
    assert verdict() == ("failed", "unknown")


def test_unreadable_local_metadata_is_unknown(pack):
    (pack / "pyproject.toml").unlink()
    (pack / "pyproject.toml").mkdir()
    assert verdict() == ("unknown", "unknown")


def test_unavailable_local_check_does_not_mask_cloud_denial(pack, monkeypatch):
    scanner = pack.parent / "routeguard"

    def run_check(args, **kwargs):
        if args[0] == str(scanner):
            return subprocess.CompletedProcess(args, 0, '{"violations": 1, "warnings": 0}', "")
        return subprocess.CompletedProcess(args, 1, "", "No module named ruff")

    monkeypatch.setattr(subprocess, "run", run_check)
    assert verdict("--routeguard", str(scanner)) == ("unknown", "failed")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('fetch("/interrupt", {method: "POST"});', "failed"),
        ('api.fetchApi("/interrupt", {method: "POST"});', "passed"),
        ('fetch(api.apiURL("/interrupt"), {method: "POST"});', "unknown"),
    ],
)
def test_pinned_routeguard_matches_cloud(pack, source, expected):
    scanner = os.environ.get("TEST_CLOUD_ROUTEGUARD")
    if not scanner:
        pytest.skip("Set TEST_CLOUD_ROUTEGUARD to the compiled Cloud RouteGuard executable")
    (pack / "__init__.py").write_text('WEB_DIRECTORY = "./web"\nNODE_CLASS_MAPPINGS = {}\n', encoding="utf-8")
    web = pack / "web"
    web.mkdir()
    (web / "extension.js").write_text(source, encoding="utf-8")
    local = subprocess.run([sys.executable, "-m", "comfy_cli", "node", "validate"], capture_output=True, text=True)
    assert local.returncode == 0, (local.stdout, local.stderr)
    result = subprocess.run(
        [sys.executable, "-m", "comfy_cli", "node", "check-compatibility", "--routeguard", scanner],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "schema_version": 1,
        "local_validation": "passed",
        "cloud_compatibility": expected,
        "cloud_check": "routeguard",
    }
