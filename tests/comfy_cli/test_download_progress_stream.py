"""A download's progress bar never draws on stdout under --json, even on a terminal.

stdout carries the one JSON envelope there; a Rich bar on a TTY used to write its
frames to stdout before it (CodeRabbit on #1339). Pretty mode keeps it on stdout.
"""

from __future__ import annotations

import io
import sys
from unittest.mock import Mock

import pytest

from comfy_cli import file_utils, ui
from comfy_cli.output.renderer import OutputMode, Renderer, set_renderer


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _httpx_bar() -> None:
    assert list(ui.show_progress([b"ab", b"c"], total=3)) == [b"ab", b"c"]


def _aria2_bar() -> None:
    file_utils._poll_aria2_download(Mock(total_length=3, completed_length=3, is_complete=True))


def _capture(monkeypatch, mode: OutputMode, draw) -> tuple[str, str]:
    # Patched in the test body: pytest re-installs its own capture streams
    # between fixture setup and the call, which would undo a fixture's patch.
    # Rich draws no transient frames on TERM=dumb, whatever isatty() says.
    monkeypatch.setenv("TERM", "xterm-256color")
    out, err = _Tty(), _Tty()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    set_renderer(Renderer(mode=mode, command="model download"))
    draw()
    return out.getvalue(), err.getvalue()


BARS = pytest.mark.parametrize("draw", [_httpx_bar, _aria2_bar], ids=["httpx", "aria2"])


@BARS
@pytest.mark.parametrize("mode", [OutputMode.JSON, OutputMode.NDJSON])
def test_json_mode_draws_the_bar_on_stderr(monkeypatch, mode, draw):
    out, err = _capture(monkeypatch, mode, draw)

    assert out == ""
    assert "Downloading" in err


@BARS
def test_pretty_mode_keeps_the_bar_on_stdout(monkeypatch, draw):
    out, err = _capture(monkeypatch, OutputMode.PRETTY, draw)

    assert "Downloading" in out
    assert err == ""
