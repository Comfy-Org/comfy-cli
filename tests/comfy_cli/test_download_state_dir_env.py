"""COMFY_DOWNLOAD_STATE_DIR moves download state out of the workspace (comfy-cli#1285)."""

from __future__ import annotations

import os
import sys

import pytest

from comfy_cli import download_state


def test_unset_keeps_workspace_layout(tmp_path):
    assert download_state.state_base(tmp_path) == tmp_path / ".comfy-downloads"


def test_absolute_value_names_a_parent(tmp_path, monkeypatch):
    elsewhere = tmp_path / "state"
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(elsewhere))
    ws = tmp_path / "ws"
    assert download_state.state_base(ws) == elsewhere / ".comfy-downloads"
    made = download_state.state_dir(ws)
    assert made == elsewhere / ".comfy-downloads" and made.is_dir()
    assert not ws.exists()
    assert download_state.workspace_claims_dir(ws).parent == made


@pytest.mark.parametrize("value", ["", "   ", "relative/dir"])
def test_relative_or_empty_value_is_ignored(tmp_path, monkeypatch, value):
    monkeypatch.setenv(download_state.STATE_DIR_ENV, value)
    assert download_state.state_base(tmp_path) == tmp_path / ".comfy-downloads"


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions as non-root")
def test_read_only_workspace_writes_state_under_override(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    ws.chmod(0o555)
    try:
        with pytest.raises(OSError):
            download_state.state_dir(ws)
        monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path / "writable"))
        path = download_state.state_path(ws, "abc123")
        assert path.parent == tmp_path / "writable" / ".comfy-downloads"
    finally:
        ws.chmod(0o755)


def test_list_all_and_prune_read_the_override(tmp_path, monkeypatch):
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path / "state"))
    ws = tmp_path / "ws"
    assert download_state.list_all(ws) == []
    assert download_state.prune(ws) == 0
    assert not (ws / ".comfy-downloads").exists()
