"""``comfy auth`` integration: set / list / remove via subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import jsonschema
import pytest

SCHEMAS_DIR = Path(__file__).parent.parent.parent.parent / "comfy_cli" / "schemas"


def _validator_for(name: str) -> jsonschema.Validator:
    schema = json.loads((SCHEMAS_DIR / name).read_text())
    store: dict[str, dict] = {}
    for path in SCHEMAS_DIR.glob("*.json"):
        s = json.loads(path.read_text())
        if s.get("$id"):
            store[s["$id"]] = s
        store[path.name] = s
    base = SCHEMAS_DIR.absolute().as_uri() + "/"
    resolver = jsonschema.RefResolver(base_uri=base, referrer=schema, store=store)
    return jsonschema.Draft202012Validator(schema, resolver=resolver)


@pytest.fixture
def cli_env(tmp_path):
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    env["COMFY_SECRETS_PATH"] = str(tmp_path / "secrets.json")
    return env


def _run(args, env, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "comfy_cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        stdin=stdin,
    )


def _last_json(stdout: str) -> dict:
    last = [line for line in stdout.splitlines() if line.strip()][-1]
    return json.loads(last)


def test_auth_list_empty_envelope(cli_env):
    res = _run(["--json", "auth", "list"], cli_env)
    assert res.returncode == 0, res.stderr
    env = _last_json(res.stdout)
    _validator_for("envelope.json").validate(env)
    _validator_for("auth.json").validate(env["data"])
    assert env["data"]["providers"] == []
    # `auth` is now scoped to third-party model-host tokens only.
    # Comfy Cloud sign-in lives under `comfy cloud`.
    assert "comfy-cloud" not in env["data"]["supported"]
    assert "civitai" in env["data"]["supported"]
    assert "huggingface" in env["data"]["supported"]


def test_auth_set_then_list_shows_redacted(cli_env):
    res = _run(["--json", "auth", "set", "civitai", "--key", "abcd1234efgh5678abcd1234"], cli_env)
    assert res.returncode == 0, res.stderr
    env = _last_json(res.stdout)
    assert env["changed"] is True
    providers = {p["provider"]: p for p in env["data"]["providers"]}
    assert providers["civitai"]["key"] == "abcd…1234"
    assert providers["civitai"]["key_redacted"] is True
    # Plaintext key must not appear in the envelope.
    assert "abcd1234efgh5678abcd1234" not in json.dumps(env)


def test_auth_set_without_key_in_json_fails_with_auth_key_required(cli_env):
    """--json must never prompt: an omitted --key fails with the actionable
    error envelope instead of hanging on a read."""
    res = _run(["--json", "auth", "set", "civitai"], cli_env)
    assert res.returncode == 1, res.stdout
    env = _last_json(res.stdout)
    assert env["error"]["code"] == "auth_key_required"
    assert "abcd" not in json.dumps(env)


def test_auth_set_without_key_on_piped_stdin_fails_clearly(cli_env):
    """A non-interactive pretty run cannot prompt either: it fails with the
    same registered error instead of waiting forever."""
    res = _run(["auth", "set", "civitai"], {**cli_env, "COMFY_OUTPUT": "pretty"}, stdin=subprocess.DEVNULL)
    assert res.returncode == 1, res.stdout
    assert "auth_key_required" in (res.stderr + res.stdout)


def test_auth_set_explicit_empty_key_still_auth_invalid_key(cli_env):
    """--key '' is an explicit empty value, not a prompt request."""
    res = _run(["--json", "auth", "set", "civitai", "--key", ""], cli_env)
    assert res.returncode == 1
    env = _last_json(res.stdout)
    assert env["error"]["code"] == "auth_invalid_key"


class _FakeRenderer:
    def __init__(self, is_json=False):
        self._is_json = is_json

    def is_json(self):
        return self._is_json


class _FakeStdin:
    def __init__(self, tty=True):
        self._tty = tty

    def isatty(self):
        return self._tty

    def fileno(self):
        return 0


class _FakeMsvcrt:
    """Stands in for the Windows-only msvcrt module on any platform."""

    handle = 999

    @classmethod
    def get_osfhandle(cls, _fd):
        return cls.handle


def _fake_getconsolemode(result):
    """A kernel32.GetConsoleMode standing in for a real console answer.

    Returns the object ``ctypes.WinDLL(...)`` should produce: something whose
    ``GetConsoleMode`` answers ``result`` whatever handle it is given."""

    class _Kernel32:
        pass

    k32 = _Kernel32()

    def _GetConsoleMode(_handle, _mode):
        return result

    # A plain function so the argtypes/restype assignments in the probe work.
    k32.GetConsoleMode = _GetConsoleMode
    return k32


def test_prompt_hidden_key_asked_only_on_a_tty(monkeypatch):
    """The hidden prompt runs only on an interactive, non-JSON session."""
    from comfy_cli.auth import command as auth_command

    asked = []

    def fake_prompt(*args, **kwargs):
        asked.append((args, kwargs))
        return "tok123"

    monkeypatch.setattr(auth_command.typer, "prompt", fake_prompt)
    # Force the POSIX probe branch so this test is not platform-dependent.
    # The fake replaces the module reference in auth_command's namespace only:
    # patching os.name on the real module would leak into pathlib.Path, whose
    # __new__ reads os.name per call, and pytest would die formatting any
    # later failure with "cannot instantiate 'WindowsPath' on your system".
    fake_posix = types.SimpleNamespace(name="posix", get_terminal_size=lambda _fd: os.terminal_size((80, 24)))
    monkeypatch.setattr(auth_command, "os", fake_posix)
    monkeypatch.setattr(auth_command.sys, "stdin", _FakeStdin(tty=True))
    # A termios that can drive the terminal: the branch is POSIX-only, so the
    # test must not depend on a real termios module existing.
    monkeypatch.setitem(
        __import__("sys").modules,
        "termios",
        # tcgetattr returns the positional [iflag, oflag, cflag, lflag, ...].
        types.SimpleNamespace(tcgetattr=lambda _fd: [0, 0, 0, 0, 9600, 9600, b""]),
    )
    assert auth_command._prompt_hidden_key(_FakeRenderer(False)) == "tok123"
    assert asked, "interactive tty must be prompted"
    # The no-echo property is the point of the feature: assert the flag, not
    # just that the prompt happened.
    assert asked[0][1].get("hide_input") is True

    # --json never prompts, even on a tty.
    assert auth_command._prompt_hidden_key(_FakeRenderer(True)) is None
    # Piped stdin never prompts.
    monkeypatch.setattr(auth_command.sys, "stdin", _FakeStdin(tty=False))
    assert auth_command._prompt_hidden_key(_FakeRenderer(False)) is None


def test_windows_stdin_check_rejects_nul_and_accepts_console(monkeypatch):
    """Windows: NUL reports isatty() == True but never answers a prompt, so it
    must fail the check; a real console input handle passes GetConsoleMode."""
    from comfy_cli.auth import command as auth_command

    fake_nt = types.SimpleNamespace(name="nt")
    monkeypatch.setattr(auth_command, "os", fake_nt)
    monkeypatch.setattr(auth_command.sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setitem(__import__("sys").modules, "msvcrt", _FakeMsvcrt)

    # NUL and pipes fail GetConsoleMode (returns 0) — the gate refuses.
    # raising=False: ctypes.WinDLL only exists on Windows, and these tests
    # must exercise the Windows branch on every platform.
    monkeypatch.setattr(
        auth_command.ctypes, "WinDLL", staticmethod(lambda *a, **k: _fake_getconsolemode(0)), raising=False
    )
    assert auth_command._stdin_is_interactive() is False

    # A real console input handle succeeds (nonzero) — the gate prompts.
    monkeypatch.setattr(
        auth_command.ctypes, "WinDLL", staticmethod(lambda *a, **k: _fake_getconsolemode(1)), raising=False
    )
    assert auth_command._stdin_is_interactive() is True


def test_prompt_hidden_key_posix_echo_unsuppressible_refuses(monkeypatch):
    """POSIX: a stdin that passes the tty checks but whose termios cannot be
    driven (a getpass echo fallback waiting to happen) must be refused, not
    read with echo on."""
    from comfy_cli.auth import command as auth_command

    class FakeTermios:
        class error(Exception):
            pass

        @staticmethod
        def tcgetattr(_fd):
            raise FakeTermios.error("cannot drive this terminal")

    fake_posix = types.SimpleNamespace(name="posix", get_terminal_size=lambda _fd: os.terminal_size((80, 24)))
    monkeypatch.setattr(auth_command, "os", fake_posix)
    monkeypatch.setattr(auth_command.sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setitem(__import__("sys").modules, "termios", FakeTermios)

    prompted = []
    monkeypatch.setattr(auth_command.typer, "prompt", lambda *a, **k: prompted.append(1) or "tok")
    assert auth_command._prompt_hidden_key(_FakeRenderer(False)) is None
    assert not prompted, "must refuse instead of reading with echo on"


def test_prompt_hidden_key_nul_stdin_does_not_prompt(monkeypatch):
    """The Windows NUL case end to end: no prompt, the caller fails instead of
    hanging the command."""
    from comfy_cli.auth import command as auth_command

    monkeypatch.setattr(auth_command, "os", types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(auth_command.sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setitem(__import__("sys").modules, "msvcrt", _FakeMsvcrt)
    # raising=False: ctypes.WinDLL only exists on Windows, and these tests
    # must exercise the Windows branch on every platform.
    monkeypatch.setattr(
        auth_command.ctypes, "WinDLL", staticmethod(lambda *a, **k: _fake_getconsolemode(0)), raising=False
    )
    assert auth_command._stdin_is_interactive() is False
    assert auth_command._prompt_hidden_key(_FakeRenderer()) is None


def test_auth_remove_idempotent(cli_env):
    _run(["auth", "set", "civitai", "--key", "abcd1234efgh5678"], cli_env)
    res = _run(["--json", "auth", "remove", "civitai"], cli_env)
    assert res.returncode == 0
    res2 = _run(["--json", "auth", "remove", "civitai"], cli_env)
    assert res2.returncode != 0
    env = _last_json(res2.stdout)
    assert env["error"]["code"] == "auth_not_found"


def test_run_where_cloud_without_key_returns_cloud_not_configured(cli_env, tmp_path):
    wf = tmp_path / "workflow.json"
    wf.write_text(json.dumps({"1": {"class_type": "Anything", "inputs": {}}}))
    res = _run(["--json", "run", "--workflow", str(wf), "--where", "cloud"], cli_env)
    assert res.returncode != 0
    env = _last_json(res.stdout)
    assert env["ok"] is False
    assert env["error"]["code"] == "cloud_not_configured"
    assert env["error"]["hint"] is not None


def test_run_where_cloud_with_expired_session_returns_unauthorized(cli_env, tmp_path):
    # Plant an *expired* OAuth session with NO refresh token (so proactive
    # refresh is skipped — no network) → preflight surfaces unauthorized.
    secrets_path = Path(cli_env["COMFY_SECRETS_PATH"])
    secrets_path.write_text(
        json.dumps(
            {
                "providers": {},
                "cloud_session": {
                    "base_url": "https://testcloud.comfy.org",
                    "resource": "https://testcloud.comfy.org/mcp",
                    "client_id": "mcp-dyn-fake-id",
                    "scope": "mcp:tools:read mcp:tools:call",
                    "saved_at": "2026-05-15T00:00:00+00:00",
                    "tokens": {
                        "access_token": "fake-access-token-aaaaaaaa",
                        "refresh_token": None,  # unrefreshable
                        "token_type": "Bearer",
                        "expires_at": 1,  # long expired
                    },
                },
            }
        )
    )
    wf = tmp_path / "workflow.json"
    wf.write_text(json.dumps({"1": {"class_type": "Anything", "inputs": {}}}))
    res = _run(["--json", "run", "--workflow", str(wf), "--where", "cloud"], cli_env)
    assert res.returncode != 0
    env = _last_json(res.stdout)
    assert env["error"]["code"] == "cloud_unauthorized"
    assert "comfy cloud login" in env["error"]["hint"]


def test_cloud_whoami_expired_unrefreshable_session_is_not_signed_in(cli_env):
    # An expired OAuth session with no refresh token must report signed_in=False
    # (and expired=True) — not a misleading signed_in=True.
    secrets_path = Path(cli_env["COMFY_SECRETS_PATH"])
    secrets_path.write_text(
        json.dumps(
            {
                "providers": {},
                "cloud_session": {
                    "base_url": "https://testcloud.comfy.org",
                    "resource": "https://testcloud.comfy.org/mcp",
                    "client_id": "mcp-dyn-fake-id",
                    "scope": "mcp:tools:read",
                    "saved_at": "2026-05-15T00:00:00+00:00",
                    "tokens": {
                        "access_token": "fake-access-token-aaaaaaaa",
                        "refresh_token": None,  # unrefreshable
                        "token_type": "Bearer",
                        "expires_at": 1,  # long expired
                    },
                },
            }
        )
    )
    res = _run(["--json", "cloud", "whoami"], cli_env)
    assert res.returncode == 0
    env = _last_json(res.stdout)
    assert env["data"]["signed_in"] is False
    assert env["data"]["expired"] is True


def test_auth_set_comfy_cloud_rejected(cli_env):
    res = _run(
        ["--json", "auth", "set", "comfy-cloud", "--key", "sk-test-1234567890"],
        cli_env,
    )
    assert res.returncode != 0
    env = _last_json(res.stdout)
    assert env["error"]["code"] == "auth_use_login_for_cloud"
    assert "comfy cloud login" in (env["error"]["hint"] or "")


def test_cloud_set_key_visible_in_help(cli_env):
    """`set-key` is no longer hidden — it must show up in `comfy cloud --help`.
    The ecosystem (and comfy-local-mcp's missing-credential guidance) routes
    users to `comfy cloud set-key`, so it can't be an undiscoverable back door."""
    res = _run(["cloud", "--help"], cli_env)
    assert res.returncode == 0, res.stderr
    assert "set-key" in res.stdout


def test_cloud_whoami_not_signed_in(cli_env):
    """`whoami` lives under the `cloud` namespace now, not `auth`."""
    res = _run(["--json", "cloud", "whoami"], cli_env)
    assert res.returncode == 0
    env = _last_json(res.stdout)
    assert env["command"] == "cloud whoami"
    assert env["data"]["signed_in"] is False
    assert env["data"]["auth_method"] is None
    assert env["data"]["api_key_source"] is None
    assert env["data"]["base_url"].startswith("https://")


def test_cloud_whoami_signed_in_via_api_key_env(cli_env):
    """API key in env should make whoami report signed_in=true, auth_method=api_key."""
    env = dict(cli_env)
    env["COMFY_CLOUD_API_KEY"] = "sk-test-1234567890"
    res = _run(["--json", "cloud", "whoami"], env)
    assert res.returncode == 0
    payload = _last_json(res.stdout)
    assert payload["data"]["signed_in"] is True
    assert payload["data"]["auth_method"] == "api_key"
    assert payload["data"]["api_key_source"] == "env"
    # Plaintext key must never appear in the envelope.
    assert "sk-test-1234567890" not in json.dumps(payload)


def test_cloud_whoami_signed_in_via_api_key_store(cli_env):
    """API key in the on-disk store should also flip signed_in=true."""
    secrets_path = Path(cli_env["COMFY_SECRETS_PATH"])
    secrets_path.write_text(
        json.dumps(
            {
                "providers": {
                    "comfy-cloud-api-key": {"key": "sk-store-1234567890", "updated_at": "2026-05-19T00:00:00+00:00"}
                },
                "cloud_session": None,
            }
        )
    )
    res = _run(["--json", "cloud", "whoami"], cli_env)
    assert res.returncode == 0
    payload = _last_json(res.stdout)
    assert payload["data"]["signed_in"] is True
    assert payload["data"]["auth_method"] == "api_key"
    assert payload["data"]["api_key_source"] == "store"
    assert "sk-store-1234567890" not in json.dumps(payload)


def test_legacy_auth_whoami_is_gone(cli_env):
    """We removed the alias deliberately — `auth whoami` is no longer a command."""
    res = _run(["auth", "whoami"], cli_env)
    assert res.returncode != 0


def test_run_where_invalid_value_errors(cli_env, tmp_path):
    wf = tmp_path / "workflow.json"
    wf.write_text("{}")
    res = _run(["--json", "run", "--workflow", str(wf), "--where", "spaceship"], cli_env)
    assert res.returncode != 0
    env = _last_json(res.stdout)
    assert env["error"]["code"] == "where_invalid"
