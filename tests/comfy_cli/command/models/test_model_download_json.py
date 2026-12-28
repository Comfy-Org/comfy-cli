"""`comfy --json model download` failure paths must emit `envelope/1` errors.

The invariant under test: **every** failure of `model download` exits non-zero
AND puts exactly one `envelope/1` object with `ok: false` on stdout. Two of these
paths used to exit 0 with no envelope (file-exists, HF-unauthorized), which the
local MCP's `plain_ok` synthesizer turned into a synthesized *success* for a
download that never happened.

A foreground success ends in exactly one `ok: true` envelope too
(ADR-AUTOMATION-0003). The local MCP's `_run_comfy` fast path prefers a real
envelope over its exit-0 synthesizer, so it reads the same success either way.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import jsonschema
import pytest
import typer.testing

from comfy_cli import constants
from comfy_cli.command.models import models
from comfy_cli.command.models.models import app
from comfy_cli.file_utils import DownloadException
from comfy_cli.output.renderer import (
    OutputMode,
    Renderer,
    reset_renderer_for_testing,
    set_renderer,
)

runner = typer.testing.CliRunner()

# The renderer's machine stream (stdout in real runs) is pinned to this buffer so
# the "exactly one envelope on stdout, nothing else" assertion holds regardless of
# whether the installed Click version mixes stderr into CliRunner's captured
# output. Human log lines go to `_HUMAN` (stderr in real runs) and must never
# appear in `_MACHINE`.
_MACHINE = io.StringIO()
_HUMAN = io.StringIO()


@pytest.fixture(autouse=True)
def json_renderer():
    """Install a JSON-mode renderer with pinned streams, and tear it down.

    The renderer is a process-wide singleton, so the teardown matters: without it
    the pretty-mode expectations of the neighbouring `test_models.py` would break
    depending on test ordering.
    """
    global _MACHINE, _HUMAN
    reset_renderer_for_testing()
    _MACHINE = io.StringIO()
    _HUMAN = io.StringIO()
    r = Renderer()
    r.mode = OutputMode.JSON
    r.machine_stream = _MACHINE
    r.pretty_stream = _HUMAN
    set_renderer(r)
    yield r
    reset_renderer_for_testing()


def _stdout() -> str:
    return _MACHINE.getvalue()


def _envelope() -> dict[str, Any]:
    """Parse the single envelope the command is allowed to put on stdout."""
    output = _stdout()
    objects = []
    for line in output.strip().splitlines():
        if not line.strip():
            continue
        try:
            objects.append(json.loads(line))
        except json.JSONDecodeError:
            pytest.fail(f"non-JSON line on stdout in --json mode: {line!r}\nfull stdout:\n{output}")
    assert len(objects) == 1, f"expected exactly one envelope on stdout, got {len(objects)}:\n{output}"
    return objects[0]


def _assert_error_envelope(result, code: str) -> dict[str, Any]:
    assert result.exit_code == 1, f"expected exit 1, got {result.exit_code}\n{result.output}"
    env = _envelope()
    assert env["schema"] == "envelope/1"
    assert env["ok"] is False
    assert env["error"]["code"] == code
    assert env["error"]["hint"], "every error must carry a navigation hint"
    return env


def _invoke(args: list[str], **patches):
    """Run `model download` with the network/prompt surface stubbed out.

    Defaults: not a CivitAI URL, not a Hugging Face URL, no config values. Each
    test overrides only the piece it exercises.

    Note: there is deliberately no ``patch("comfy_cli.tracking.track_command")``
    here. ``download`` is decorated at import time, so patching the factory
    afterwards never rebinds the wrapper — the mock would be pure decoration. The
    real wrapper runs and no-ops because telemetry consent is off under pytest.
    """
    cfg = patches.pop("config_manager", None)
    if cfg is None:
        cfg = Mock()
        cfg.get_or_override.return_value = None
        cfg.get.return_value = None

    # The two source probes are defaults rather than fixtures so a CivitAI/HF test
    # can override them through the same `**patches` door as everything else,
    # instead of rebuilding the whole stack by hand.
    merged = {
        "check_civitai_url": {"return_value": (False, False, None, None)},
        "check_huggingface_url": {"return_value": (False, None, None, None, None)},
        **patches,
    }

    with patch("comfy_cli.command.models.models.config_manager", cfg):
        stack = []
        try:
            for target, kwargs in merged.items():
                p = patch(f"comfy_cli.command.models.models.{target}", **kwargs)
                stack.append(p)
                p.start()
            return runner.invoke(app, ["download", *args])
        finally:
            for p in reversed(stack):
                p.stop()


# --------------------------------------------------------------------------- #
# transfer failure — the headline acceptance case
# --------------------------------------------------------------------------- #


def test_download_exception_emits_download_failed(tmp_path):
    result = _invoke(
        ["--url", "https://example.com/missing.safetensors", "--filename", "x.safetensors"],
        get_workspace={"return_value": tmp_path},
        download_file={"side_effect": DownloadException("404 Not Found")},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert "404 Not Found" in env["error"]["message"]
    assert env["error"]["details"]["url"] == "https://example.com/missing.safetensors"


def test_local_write_failure_emits_download_failed(tmp_path):
    """`download_file` converts *network* failures to DownloadException, but a local
    filesystem failure still surfaces as OSError — which used to end the command
    with a traceback and no envelope."""
    result = _invoke(
        ["--url", "https://example.com/m.bin", "--filename", "x.bin"],
        get_workspace={"return_value": tmp_path},
        download_file={"side_effect": PermissionError(13, "Permission denied")},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert "Permission denied" in env["error"]["message"]


def test_download_exception_message_with_markup_survives(tmp_path):
    """A server message containing rich-markup metacharacters must reach the
    envelope verbatim — the JSON path never runs it through Rich markup."""
    result = _invoke(
        ["--url", "https://example.com/m.bin", "--filename", "x.bin"],
        get_workspace={"return_value": tmp_path},
        download_file={"side_effect": DownloadException("server said [/] at /path/[id]/resource")},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert env["error"]["message"] == "server said [/] at /path/[id]/resource"


# --------------------------------------------------------------------------- #
# file already exists — used to exit 0 with no envelope
# --------------------------------------------------------------------------- #


def test_file_exists_emits_error_and_exits_nonzero(tmp_path):
    target = tmp_path / "models" / "checkpoints" / "x.safetensors"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"already here")

    result = _invoke(
        [
            "--url",
            "https://example.com/x.safetensors",
            "--relative-path",
            "models/checkpoints",
            "--filename",
            "x.safetensors",
        ],
        get_workspace={"return_value": tmp_path},
        download_file={},
    )

    env = _assert_error_envelope(result, "model_file_exists")
    assert env["error"]["details"]["path"] == str(target)


def test_file_exists_does_not_download(tmp_path):
    target = tmp_path / "x.bin"
    target.write_bytes(b"already here")

    with patch("comfy_cli.command.models.models.download_file") as mock_dl:
        result = _invoke(
            ["--url", "https://example.com/x.bin", "--relative-path", ".", "--filename", "x.bin"],
            get_workspace={"return_value": tmp_path},
        )

    assert result.exit_code == 1
    assert not mock_dl.called


# --------------------------------------------------------------------------- #
# Hugging Face unauthorized with no token — used to exit 0 with no envelope
# --------------------------------------------------------------------------- #


def test_hf_unauthorized_without_token_emits_error(tmp_path):
    # `_invoke`'s default config_manager already reports no CivitAI and no HF token.
    with patch("comfy_cli.command.models.models.download_file") as mock_dl:
        result = _invoke(
            [
                "--url",
                "https://huggingface.co/org/repo/resolve/main/m.safetensors",
                "--relative-path",
                "models/checkpoints",
                "--filename",
                "m.safetensors",
            ],
            check_huggingface_url={"return_value": (True, "org/repo", "m.safetensors", None, "main")},
            check_unauthorized={"return_value": True},
            get_workspace={"return_value": tmp_path},
        )

    env = _assert_error_envelope(result, "hf_unauthorized")
    assert constants.HF_API_TOKEN_ENV_KEY in env["error"]["hint"]
    assert env["error"]["details"]["repo_id"] == "org/repo"
    assert not mock_dl.called


# --------------------------------------------------------------------------- #
# no resolvable filename — used to be a bare `typer.Exit(1)` / a raw traceback
# --------------------------------------------------------------------------- #


def test_unprompted_empty_filename_emits_missing_argument(tmp_path):
    """`ui.prompt_input` returns its (empty) default when prompting is skipped —
    e.g. for an agentic caller. That used to raise an unhandled
    DownloadException("Filename cannot be empty") and print a traceback."""
    result = _invoke(
        ["--url", "https://example.com/"],
        get_workspace={"return_value": tmp_path},
        download_file={},
        ui={"new": Mock(**{"prompt_input.return_value": ""})},
    )

    _assert_error_envelope(result, "missing_argument")


def test_cancelled_filename_prompt_emits_missing_argument(tmp_path):
    """`questionary` returns None when the prompt is cancelled / gets EOF. That
    used to be a bare `typer.Exit(1)` with no message and no envelope."""
    result = _invoke(
        ["--url", "https://example.com/"],
        get_workspace={"return_value": tmp_path},
        download_file={},
        ui={"new": Mock(**{"prompt_input.return_value": None})},
    )

    _assert_error_envelope(result, "missing_argument")


# --------------------------------------------------------------------------- #
# CivitAI metadata resolution — used to escape as an unhandled traceback
# --------------------------------------------------------------------------- #


def test_civitai_lookup_failure_emits_download_failed(tmp_path):
    result = _invoke(
        ["--url", "https://civitai.com/models/4242", "--filename", "x.safetensors"],
        check_civitai_url={"return_value": (True, False, 4242, None)},
        request_civitai_model_api={"side_effect": RuntimeError("404 Client Error")},
        get_workspace={"return_value": tmp_path},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert env["error"]["details"]["stage"] == "resolve"


def test_civitai_version_without_primary_file_emits_download_failed(tmp_path):
    result = _invoke(
        ["--url", "https://civitai.com/api/download/models/777", "--filename", "x.safetensors"],
        check_civitai_url={"return_value": (False, True, None, 777)},
        request_civitai_model_version_api={"return_value": None},
        get_workspace={"return_value": tmp_path},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert env["error"]["details"]["stage"] == "resolve"


# --------------------------------------------------------------------------- #
# the success path ends in one ok envelope, exit 0
# --------------------------------------------------------------------------- #


def test_direct_url_success_emits_one_ok_envelope(tmp_path):
    """A plain (non-CivitAI, non-Hugging-Face) file URL is a SUPPORTED source —
    it must still download, and a foreground success must end in exactly one
    `ok: true` envelope naming where the file landed, not an empty stdout."""

    def fake_download(url, local_filepath, *args, **kwargs):
        local_filepath.parent.mkdir(parents=True, exist_ok=True)
        local_filepath.write_bytes(b"x" * 7)

    with patch("comfy_cli.command.models.models.download_file", side_effect=fake_download) as mock_dl:
        result = _invoke(
            ["--url", "https://example.com/model.bin", "--relative-path", ".", "--filename", "model.bin"],
            get_workspace={"return_value": tmp_path},
        )

    assert result.exit_code == 0, result.output
    assert mock_dl.called, "a direct file URL must still be downloaded"
    env = _envelope()
    assert env["schema"] == "envelope/1"
    assert env["ok"] is True
    assert env["command"] == "model download"
    assert env["data"]["status"] == "completed"
    assert env["data"]["dest"] == str((tmp_path / "." / "model.bin").absolute())
    assert env["data"]["total_bytes"] == 7
    assert env["data"]["download_id"], "the foreground claim record id is returned"
    # The published schema must accept exactly this payload (and only the foreground variant).
    schema_path = Path(models.__file__).resolve().parents[2] / "schemas" / "download.json"
    jsonschema.validate(env["data"], json.loads(schema_path.read_text()))
    assert "Done in" in _HUMAN.getvalue(), "the human-facing log still goes to stderr"
    assert "Done in" not in _stdout()


def test_success_envelope_omits_id_when_terminal_record_did_not_land(tmp_path):
    """`_persist_record` never raises. If the terminal `completed` write failed, the
    stored record still says `downloading` and reconciles to `failed` once this
    process exits, so the envelope must not hand out an id that contradicts it."""

    def fake_download(url, local_filepath, *args, **kwargs):
        local_filepath.parent.mkdir(parents=True, exist_ok=True)
        local_filepath.write_bytes(b"y" * 3)

    with (
        patch("comfy_cli.command.models.models.download_file", side_effect=fake_download),
        patch("comfy_cli.command.models.models._persist_record", return_value=False),
    ):
        result = _invoke(
            ["--url", "https://example.com/model.bin", "--relative-path", ".", "--filename", "model.bin"],
            get_workspace={"return_value": tmp_path},
        )

    assert result.exit_code == 0, result.output
    env = _envelope()
    assert env["ok"] is True
    assert env["data"]["download_id"] is None
    assert env["data"]["total_bytes"] == 3


# --------------------------------------------------------------------------- #
# the URL is never echoed back with its credentials attached
# --------------------------------------------------------------------------- #


def test_error_details_url_is_scrubbed_of_token(tmp_path):
    """CivitAI download links carry the API token as `?token=`. `tracking._scrub_value`
    strips it before telemetry; an error envelope is a louder channel than telemetry
    (agent/MCP wrappers log stdout verbatim), so it must be stripped there too."""
    result = _invoke(
        ["--url", "https://example.com/m.bin?token=SUPERSECRET#frag", "--filename", "x.bin"],
        get_workspace={"return_value": tmp_path},
        download_file={"side_effect": DownloadException("boom")},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert env["error"]["details"]["url"] == "https://example.com/m.bin"
    assert "SUPERSECRET" not in json.dumps(env)
    assert "SUPERSECRET" not in _HUMAN.getvalue(), "the human log leaks the token too"


def test_userinfo_is_stripped_from_details_url(tmp_path):
    result = _invoke(
        ["--url", "https://user:pw@example.com/m.bin", "--filename", "x.bin"],
        get_workspace={"return_value": tmp_path},
        download_file={"side_effect": DownloadException("boom")},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert env["error"]["details"]["url"] == "https://example.com/m.bin"


# --------------------------------------------------------------------------- #
# a filename must not escape the workspace
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", ["../../.bashrc", "..", "sub/dir.bin", "C:evil.bin", "a\\b.bin"])
def test_traversing_filename_is_rejected_before_any_download(tmp_path, bad):
    """`--filename` — and, in a non-interactive run, the CivitAI-supplied `file["name"]`
    that becomes its default — is joined into the destination with no sanitisation by
    `pathlib`, so `..` or an absolute value writes outside the workspace."""
    with patch("comfy_cli.command.models.models.download_file") as mock_dl:
        result = _invoke(
            ["--url", "https://example.com/m.bin", "--relative-path", ".", "--filename", bad],
            get_workspace={"return_value": tmp_path},
        )

    env = _assert_error_envelope(result, "invalid_argument")
    assert "--relative-path" in env["error"]["hint"], "the hint must point at the supported way to pick a directory"
    assert not mock_dl.called


def test_plain_filename_is_still_accepted(tmp_path):
    """The traversal guard must not deny the ordinary case."""
    with patch("comfy_cli.command.models.models.download_file") as mock_dl:
        result = _invoke(
            ["--url", "https://example.com/m.bin", "--relative-path", "models/checkpoints", "--filename", "v1.5.bin"],
            get_workspace={"return_value": tmp_path},
        )

    assert result.exit_code == 0, result.output
    assert mock_dl.called


def test_traversing_civitai_basemodel_is_rejected(tmp_path):
    """`version["baseModel"]` is remote input joined straight into the destination path."""
    with patch("comfy_cli.command.models.models.download_file") as mock_dl:
        result = _invoke(
            ["--url", "https://civitai.com/api/download/models/777"],
            check_civitai_url={"return_value": (False, True, None, 777)},
            request_civitai_model_version_api={
                "return_value": ("m.safetensors", "https://civitai.com/x", "checkpoint", "../../../..")
            },
            get_workspace={"return_value": tmp_path},
        )

    _assert_error_envelope(result, "invalid_argument")
    assert not mock_dl.called


# --------------------------------------------------------------------------- #
# rich markup in dynamic values must not become the crash it was meant to catch
# --------------------------------------------------------------------------- #


def test_markup_hostile_url_does_not_crash_the_log_line(tmp_path):
    """`print` here is Rich's markup-parsing print. A URL holding `[/]` (or an IPv6
    literal) raised MarkupError out of the *logging*, ending the command with a
    traceback and no envelope — the exact failure this command promises not to have."""
    with patch("comfy_cli.command.models.models.download_file") as mock_dl:
        result = _invoke(
            ["--url", "http://[::1]/a/[/]/m.bin", "--relative-path", ".", "--filename", "m.bin"],
            get_workspace={"return_value": tmp_path},
        )

    assert result.exit_code == 0, result.output
    assert mock_dl.called


# --------------------------------------------------------------------------- #
# nothing escapes without an envelope, including what we didn't name
# --------------------------------------------------------------------------- #


def test_unexpected_downloader_exception_still_emits_envelope(tmp_path):
    """The downloader can raise something neither `DownloadException` nor `OSError` —
    a malformed `Content-Length` used to surface as ValueError out of `int()`. The
    `--json` contract is an envelope on *every* failure, so there's a backstop."""
    result = _invoke(
        ["--url", "https://example.com/m.bin", "--filename", "x.bin"],
        get_workspace={"return_value": tmp_path},
        download_file={"side_effect": ValueError("invalid literal for int()")},
    )

    env = _assert_error_envelope(result, "download_failed")
    assert "ValueError" in env["error"]["message"]


# --------------------------------------------------------------------------- #
# --filename is honoured on the gated Hugging Face path too
# --------------------------------------------------------------------------- #


def test_hf_download_honours_explicit_filename(tmp_path):
    """`hf_hub_download` names the file after the repo path, so `--filename` was
    silently ignored on the *authenticated* HF branch only. That made the
    `local_filepath.exists()` guard inspect a path this branch never writes, and made
    the `model_file_exists` hint ("pass `--filename`") impossible to act on."""
    hf_written = tmp_path / "models" / "checkpoints" / "repo-name.safetensors"
    hf_written.parent.mkdir(parents=True)
    hf_written.write_bytes(b"weights")

    fake_hub = Mock()
    fake_hub.hf_hub_download.return_value = str(hf_written)

    cfg = Mock()
    cfg.get_or_override.return_value = "hf_token"
    cfg.get.return_value = None

    with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        result = _invoke(
            [
                "--url",
                "https://huggingface.co/org/repo/resolve/main/repo-name.safetensors",
                "--relative-path",
                "models/checkpoints",
                "--filename",
                "mine.safetensors",
            ],
            config_manager=cfg,
            check_huggingface_url={"return_value": (True, "org/repo", "repo-name.safetensors", None, "main")},
            check_unauthorized={"return_value": True},
            get_workspace={"return_value": tmp_path},
        )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "checkpoints" / "mine.safetensors").read_bytes() == b"weights"
    assert not hf_written.exists()


def test_hf_download_honours_prompted_filename(tmp_path):
    """The same split, via the prompt door: with no `--filename` the name comes from
    `ui.prompt_input`, whose default is only a *suggestion* — a user can type
    something else. Gating the move on `filename is not None` left that case landing
    at the repo path while the exists-guard and its hint pointed at the typed name."""
    hf_written = tmp_path / "models" / "checkpoints" / "repo-name.safetensors"
    hf_written.parent.mkdir(parents=True)
    hf_written.write_bytes(b"weights")

    fake_hub = Mock()
    fake_hub.hf_hub_download.return_value = str(hf_written)

    cfg = Mock()
    cfg.get_or_override.return_value = "hf_token"
    cfg.get.return_value = None

    with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        result = _invoke(
            [
                "--url",
                "https://huggingface.co/org/repo/resolve/main/repo-name.safetensors",
                "--relative-path",
                "models/checkpoints",
            ],
            config_manager=cfg,
            check_huggingface_url={"return_value": (True, "org/repo", "repo-name.safetensors", None, "main")},
            check_unauthorized={"return_value": True},
            get_workspace={"return_value": tmp_path},
            ui={"new": Mock(**{"prompt_input.return_value": "typed.safetensors"})},
        )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "checkpoints" / "typed.safetensors").read_bytes() == b"weights"
    assert not hf_written.exists()


def test_hf_move_failure_emits_an_envelope_not_a_traceback(tmp_path):
    """`shutil.move` raises `shutil.Error` for a partial/multi-file move failure.

    It derives from `OSError` (Lib/shutil.py: `class Error(OSError)`), so the
    branch's `except OSError` does catch it — but this is the branch with no
    `except Exception` backstop, so the one invariant this whole file pins (a
    `--json` caller always gets an envelope) rests entirely on that class
    relationship continuing to hold. Pin it.
    """
    hf_written = tmp_path / "models" / "checkpoints" / "repo-name.safetensors"
    hf_written.parent.mkdir(parents=True)
    hf_written.write_bytes(b"weights")

    fake_hub = Mock()
    fake_hub.hf_hub_download.return_value = str(hf_written)

    cfg = Mock()
    cfg.get_or_override.return_value = "hf_token"
    cfg.get.return_value = None

    fake_shutil = Mock()
    fake_shutil.Error = shutil.Error
    fake_shutil.move.side_effect = shutil.Error("Destination path already exists")

    with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        result = _invoke(
            [
                "--url",
                "https://huggingface.co/org/repo/resolve/main/repo-name.safetensors",
                "--relative-path",
                "models/checkpoints",
                "--filename",
                "mine.safetensors",
            ],
            config_manager=cfg,
            check_huggingface_url={"return_value": (True, "org/repo", "repo-name.safetensors", None, "main")},
            check_unauthorized={"return_value": True},
            get_workspace={"return_value": tmp_path},
            shutil={"new": fake_shutil},
        )

    env = _assert_error_envelope(result, "download_failed")
    assert "could not save it as" in env["error"]["message"]


# --------------------------------------------------------------------------- #
# Hugging Face page URL — the failure that used to be a SUCCESS.
#
# The other cases in this file are failures that exited 0 with no envelope. This
# one is worse: `comfy model download --url https://huggingface.co/<org>/<repo>
# --filename x.safetensors` reported "Done in 0.6s" and wrote 276,289 bytes of
# model-card HTML to `models/checkpoints/x.safetensors`. Hugging Face answers a
# repo page `200 text/html` and nothing on this path reads content, so the
# transfer genuinely succeeded — at writing a web page where a model belongs.
# `comfy models search` then lists it as installed (filenames only), and the
# defect surfaces much later as an opaque parse error inside ComfyUI.
#
# These tests pin the refusal, and pin that it happens BEFORE any transfer.
# --------------------------------------------------------------------------- #


def test_bare_hf_repo_url_refuses_instead_of_downloading_the_page(tmp_path):
    download = Mock()
    result = _invoke(
        [
            "--url",
            "https://huggingface.co/black-forest-labs/FLUX.1-dev",
            "--relative-path",
            "models/checkpoints",
            "--filename",
            "flux1-dev.safetensors",
        ],
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    env = _assert_error_envelope(result, "hf_not_a_file")
    assert env["error"]["details"]["url"] == "https://huggingface.co/black-forest-labs/FLUX.1-dev"
    # The hint has to carry the form that works, or the refusal just moves the
    # user's confusion rather than ending it.
    assert "/resolve/" in env["error"]["hint"]
    # The whole point: nothing was fetched and nothing was written.
    download.assert_not_called()
    assert not (tmp_path / "models" / "checkpoints" / "flux1-dev.safetensors").exists()


def test_hf_tree_url_refuses(tmp_path):
    result = _invoke(
        ["--url", "https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/main", "--filename", "x.safetensors"],
        get_workspace={"return_value": tmp_path},
        download_file={"new": Mock()},
    )
    _assert_error_envelope(result, "hf_not_a_file")


def test_hf_resolve_url_still_downloads(tmp_path):
    """The refusal must not touch the form that names a file.

    Guards the direction that would be a regression rather than a fix: a
    `/resolve/` link is how every working Hugging Face download is spelled,
    including the ones the `local-mcp-dl-*` eval cases read out of a template's
    notes.
    """
    download = Mock()
    result = _invoke(
        [
            "--url",
            "https://huggingface.co/org/repo/resolve/main/repo-name.safetensors",
            "--relative-path",
            "models/checkpoints",
            "--filename",
            "mine.safetensors",
        ],
        check_huggingface_url={"return_value": (True, "org/repo", "repo-name.safetensors", None, "main")},
        check_unauthorized={"return_value": False},
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, _stdout() + "\n" + result.output
    assert "hf_not_a_file" not in _stdout()
    download.assert_called_once()


def test_non_hf_unknown_source_still_downloads(tmp_path):
    """A plain file URL on any other host is a supported source and stays one."""
    download = Mock()
    result = _invoke(
        ["--url", "https://example.com/sd-v1-4.ckpt", "--filename", "sd-v1-4.ckpt"],
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, result.output
    download.assert_called_once()


def test_hf_dataset_resolve_url_still_downloads(tmp_path):
    """The regression the negated recognizer would have shipped.

    `https://huggingface.co/datasets/<org>/<repo>/resolve/<branch>/<file>` names
    one file — ReActor's `inswapper_128.onnx` is distributed exactly this way —
    but `check_huggingface_url` cannot parse it (its third path segment is the
    repo, not `resolve`), so it reaches the generic direct-URL branch and
    downloads. Defining a page as "whatever that parser rejects" refused it with
    `hf_not_a_file` and a hint naming the `/resolve/` form already in the URL.
    """
    download = Mock()
    result = _invoke(
        [
            "--url",
            "https://huggingface.co/datasets/org/weights/resolve/main/inswapper_128.onnx",
            "--filename",
            "inswapper_128.onnx",
        ],
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, _stdout() + "\n" + result.output
    assert "hf_not_a_file" not in _stdout()
    download.assert_called_once()


def test_hf_legacy_and_raw_file_urls_still_download(tmp_path):
    """Unnamespaced legacy repos (`/gpt2/resolve/...`) and `/raw/` both serve
    bytes and both reached the generic branch before this change."""
    for url, filename in (
        ("https://huggingface.co/gpt2/resolve/main/model.safetensors", "model.safetensors"),
        ("https://huggingface.co/org/repo/raw/main/config.json", "config.json"),
    ):
        download = Mock()
        result = _invoke(
            ["--url", url, "--filename", filename],
            get_workspace={"return_value": tmp_path / filename},
            download_file={"new": download},
        )
        assert result.exit_code == 0, url + "\n" + _stdout() + "\n" + result.output
        download.assert_called_once(), url


def test_hf_short_domain_repo_page_is_refused(tmp_path):
    """`hf.co` is Hugging Face's own short domain. The guard compared the raw
    `netloc` against two literals, so this one skipped it and saved the page."""
    download = Mock()
    result = _invoke(
        ["--url", "https://hf.co/black-forest-labs/FLUX.1-dev", "--filename", "flux1-dev.safetensors"],
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    _assert_error_envelope(result, "hf_not_a_file")
    download.assert_not_called()


def test_hf_blob_url_downloads_the_resolve_sibling(tmp_path):
    """`/blob/` is the HTML viewer, and `hf_not_a_file`'s hint recommends it.

    On a public repo `needs_hf_auth` is False and the URL goes to
    `download_file` unchanged, so before the rewrite a `/blob/` link saved the
    file-viewer page as the model — the same failure this command now refuses a
    repo page for, reached by following its own hint.
    """
    download = Mock()
    result = _invoke(
        [
            "--url",
            "https://huggingface.co/stabilityai/sdxl-turbo/blob/main/model.safetensors",
            "--relative-path",
            "models/checkpoints",
            "--filename",
            "model.safetensors",
        ],
        check_huggingface_url={"return_value": (True, "stabilityai/sdxl-turbo", "model.safetensors", None, "main")},
        check_unauthorized={"return_value": False},
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, _stdout() + "\n" + result.output
    download.assert_called_once()
    sent = download.call_args.args[0] if download.call_args.args else download.call_args.kwargs["url"]
    assert sent == "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/model.safetensors"


def test_hf_dataset_blob_url_downloads_the_resolve_sibling(tmp_path):
    """The hole the first `/blob/` rewrite left open — a SUCCESS that was a lie.

    The rewrite ran only inside the `check_huggingface_url` branch, and that
    parser rejects `/datasets/<org>/<repo>/blob/<branch>/<file>` (its third path
    segment is the repo, not `blob`). The URL is not a page either, because it
    carries a file marker. So it reached the generic direct-URL branch
    unrewritten, `download_file` fetched Hugging Face's HTML file viewer, and the
    command wrote that page to `models/checkpoints/` and reported `Done` — the
    exact defect `hf_not_a_file` refuses a repo page for, reached by following
    this command's own hint that "a `/blob/` link works too".

    Red before the rewrite moved ahead of the branch selection: `sent` was the
    `/blob/` URL.
    """
    download = Mock()
    result = _invoke(
        [
            "--url",
            "https://huggingface.co/datasets/org/weights/blob/main/inswapper_128.onnx",
            "--relative-path",
            "models/insightface",
            "--filename",
            "inswapper_128.onnx",
        ],
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, _stdout() + "\n" + result.output
    download.assert_called_once()
    sent = download.call_args.args[0] if download.call_args.args else download.call_args.kwargs["url"]
    assert sent == "https://huggingface.co/datasets/org/weights/resolve/main/inswapper_128.onnx"


def test_hf_legacy_repo_blob_url_downloads_the_resolve_sibling(tmp_path):
    """Same hole, reached through the unnamespaced legacy form
    (`/gpt2/blob/main/<file>`), which `check_huggingface_url` also rejects."""
    download = Mock()
    result = _invoke(
        ["--url", "https://huggingface.co/gpt2/blob/main/model.safetensors", "--filename", "model.safetensors"],
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, _stdout() + "\n" + result.output
    download.assert_called_once()
    sent = download.call_args.args[0] if download.call_args.args else download.call_args.kwargs["url"]
    assert sent == "https://huggingface.co/gpt2/resolve/main/model.safetensors"


def test_hf_resolve_url_under_a_repo_named_blob_is_not_rewritten(tmp_path):
    """`blob` is a legal repo name, and this URL already names the bytes.

    A left-to-right scan for the word rewrote the repo segment, so this working
    download started requesting `/org/resolve/resolve/main/model.safetensors`.
    """
    download = Mock()
    result = _invoke(
        [
            "--url",
            "https://huggingface.co/org/blob/resolve/main/model.safetensors",
            "--relative-path",
            ".",
            "--filename",
            "model.safetensors",
        ],
        check_huggingface_url={"return_value": (True, "org/blob", "model.safetensors", None, "main")},
        check_unauthorized={"return_value": False},
        get_workspace={"return_value": tmp_path},
        download_file={"new": download},
    )

    assert result.exit_code == 0, _stdout() + "\n" + result.output
    download.assert_called_once()
    sent = download.call_args.args[0] if download.call_args.args else download.call_args.kwargs["url"]
    assert sent == "https://huggingface.co/org/blob/resolve/main/model.safetensors"
