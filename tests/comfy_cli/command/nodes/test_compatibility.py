import json
import os
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from comfy_cli.command.custom_nodes.command import app
from comfy_cli.output.renderer import reset_renderer_for_testing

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
    # One envelope per process; each invocation here stands in for a fresh process.
    reset_renderer_for_testing()
    result = runner.invoke(app, ["check-compatibility", *args])
    assert result.exit_code == 0, (result.output, result.exception)
    return read_envelope(result.stdout)


def read_envelope(stdout):
    lines = stdout.splitlines()
    assert len(lines) == 1, stdout
    envelope = json.loads(lines[0])
    assert envelope["schema"] == "envelope/1"
    assert envelope["type"] == "envelope"
    assert envelope["ok"] is True
    assert envelope["command"] == "node check-compatibility"
    data = envelope["data"]
    assert data == {
        "local_validation": data["local_validation"],
        "cloud_compatibility": data["cloud_compatibility"],
        "cloud_check": "routeguard",
    }
    return data["local_validation"], data["cloud_compatibility"]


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


def test_pack_cannot_replace_ruff(pack):
    marker = pack.parent / "pack-code-ran"
    (pack / "ruff.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    (pack / "ruff").mkdir()
    (pack / "ruff" / "__main__.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    assert verdict()[0] == "passed"
    assert not marker.exists()


def test_pack_config_cannot_hide_findings_or_change_bytes(pack):
    with open(pack / "pyproject.toml", "a", encoding="utf-8") as f:
        f.write('[tool.ruff]\nexclude = ["*.py"]\ncache-dir = "../ruff-cache"\n')
    (pack / "nodes.py").write_text("x = (\n", encoding="utf-8")
    before = sorted(p.name for p in pack.iterdir())
    assert verdict()[0] == "unknown"
    assert sorted(p.name for p in pack.iterdir()) == before
    assert not (pack.parent / "ruff-cache").exists()


@pytest.mark.parametrize(
    "hidden", ["dist/nodes.py", "node_modules/nodes.py", "ignored/nodes.py", "__comfy_cli_exclude_nothing__/nodes.py"]
)
def test_default_excludes_cannot_hide_unparsed_files(pack, hidden):
    (pack / ".git").mkdir()  # Ruff applies .gitignore inside a repository
    (pack / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (pack / hidden).parent.mkdir()
    (pack / hidden).write_text("x = (\n", encoding="utf-8")
    assert verdict()[0] == "unknown"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions as non-root")
def test_unreadable_source_is_unknown(pack):
    source = pack / "nodes.py"
    source.write_text("x = 1\n", encoding="utf-8")
    source.chmod(0)
    try:
        assert verdict()[0] == "unknown"
    finally:
        source.chmod(0o644)


def test_scanner_symlink_loop_is_unknown(pack):
    loop = pack.parent / "routeguard-loop"
    try:
        loop.symlink_to(loop)
    except OSError:
        pytest.skip("symlinks unavailable")
    try:
        assert verdict("--routeguard", str(loop))[1] == "unknown"
    finally:
        loop.unlink()


def clean_scanner(pack, monkeypatch):
    scanner = pack.parent / "routeguard"
    run = subprocess.run

    def run_check(args, **kwargs):
        if args[0] == str(scanner):
            return subprocess.CompletedProcess(args, 0, '{"violations": 0, "warnings": 0}', "")
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_check)
    return str(scanner)


@pytest.mark.parametrize("hidden", ["node_modules/ui/extension.js", "venv/extension.mjs", ".git/x.vue"])
def test_clean_scan_of_skipped_web_files_is_unknown(pack, monkeypatch, hidden):
    scanner = clean_scanner(pack, monkeypatch)
    assert verdict("--routeguard", scanner)[1] == "passed"
    (pack / hidden).parent.mkdir(parents=True)
    (pack / hidden).write_text("fetch('/interrupt', {method: 'POST'});\n", encoding="utf-8")
    assert verdict("--routeguard", scanner)[1] == "unknown"


def test_directory_symlink_leaves_both_checks_unknown(pack, monkeypatch):
    scanner = clean_scanner(pack, monkeypatch)
    target = pack.parent / "real-web"
    target.mkdir()
    (target / "extension.js").write_text("fetch('/interrupt', {method: 'POST'});\n", encoding="utf-8")
    try:
        (pack / "web").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert verdict("--routeguard", scanner) == ("unknown", "unknown")


def test_security_findings_are_warnings(pack):
    (pack / "nodes.py").write_text('exec("1")\n', encoding="utf-8")
    assert verdict()[0] == "passed"


def test_markup_in_pack_output_is_not_parsed(pack):
    (pack / "nodes.py").write_text('exec("1")  # [/bold]\n', encoding="utf-8")
    env = {**os.environ, "COMFY_OUTPUT": "pretty"}
    for args in (["node", "validate"], ["node", "check-compatibility"]):
        result = subprocess.run([sys.executable, "-m", "comfy_cli", *args], capture_output=True, text=True, env=env)
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert "MarkupError" not in result.stdout + result.stderr
    assert read_envelope(result.stdout) == ("passed", "unknown")


def test_unexpected_local_error_does_not_hide_cloud_denial(pack, monkeypatch):
    scanner = pack.parent / "routeguard"
    run = subprocess.run

    def run_check(args, **kwargs):
        if args[0] == str(scanner):
            return subprocess.CompletedProcess(args, 0, '{"violations": 1, "warnings": 0}', "")
        return run(args, **kwargs)

    def explode(*args, **kwargs):
        raise RecursionError("deeply nested")

    monkeypatch.setattr(subprocess, "run", run_check)
    monkeypatch.setattr("comfy_cli.command.custom_nodes.command.extract_node_configuration", explode)
    assert verdict("--routeguard", str(scanner)) == ("unknown", "failed")


def test_scanner_inside_pack_is_not_trusted(pack, monkeypatch):
    def forbid(args, **kwargs):
        raise AssertionError("ran a scanner from inside the pack")

    (pack / "routeguard").write_text("", encoding="utf-8")
    monkeypatch.setattr("comfy_cli.command.custom_nodes.compatibility.subprocess.run", forbid)
    assert verdict("--routeguard", str(pack / "routeguard"))[1] == "unknown"
    outside = pack.parent / "link-to-pack-routeguard"
    try:
        outside.symlink_to(pack / "routeguard")
    except OSError:
        pytest.skip("symlinks unavailable")
    assert verdict("--routeguard", str(outside))[1] == "unknown"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions as non-root")
def test_unreadable_dynamic_version_is_unknown(pack):
    (pack / "pyproject.toml").write_text(
        '[project]\nname = "generated-pack"\ndynamic = ["version"]\nlicense = "MIT"\n'
        '[tool.comfy.version]\npath = "_version.py"\n',
        encoding="utf-8",
    )
    version = pack / "_version.py"
    version.write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    assert verdict()[0] == "passed"
    version.chmod(0)
    try:
        assert verdict()[0] == "unknown"
    finally:
        version.chmod(0o644)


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
    assert read_envelope(result.stdout) == ("passed", expected)
