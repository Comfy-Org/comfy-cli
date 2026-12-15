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
    # The legacy pre-#1095 claims dir stays workspace-relative so prune still sweeps it.
    assert download_state.workspace_claims_dir(ws) == ws / ".comfy-downloads" / "claims"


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


def test_tilde_value_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv(download_state.STATE_DIR_ENV, "~/state")
    assert download_state.state_base(tmp_path / "ws") == tmp_path / "state" / ".comfy-downloads"


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX ownership and modes")


@posix_only
def test_override_leaf_is_writable_under_a_restrictive_umask(tmp_path, monkeypatch):
    # umask 0200 makes mkdir create 0500; owner write is restored after validation
    # so state can actually be written (CodeRabbit r4899988009).
    parent = tmp_path / "state"
    parent.mkdir()
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    previous_umask = os.umask(0o200)
    try:
        leaf = download_state.state_dir(tmp_path / "ws")
        (leaf / "probe.json").write_text("{}")
    finally:
        os.umask(previous_umask)
    assert leaf.stat().st_mode & 0o777 == 0o700


@posix_only
def test_override_path_replaced_after_validation_is_refused(tmp_path, monkeypatch):
    parent = tmp_path / "state"
    parent.mkdir()
    leaf = parent / ".comfy-downloads"
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    real_close = download_state.os.close

    def swapping_close(fd):
        real_close(fd)
        if leaf.exists() and not (parent / "moved").exists():
            os.rename(leaf, parent / "moved")
            os.mkdir(leaf, 0o700)

    monkeypatch.setattr(download_state.os, "close", swapping_close)
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")


@posix_only
def test_symlinked_override_leaf_is_refused(tmp_path, monkeypatch):
    parent = tmp_path / "shared"
    parent.mkdir()
    target = tmp_path / "someone-elses"
    target.mkdir(mode=0o700)
    (parent / ".comfy-downloads").symlink_to(target)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")


@posix_only
def test_foreign_owned_override_leaf_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path))
    download_state.state_dir(tmp_path / "ws")
    other = os.getuid() + 1
    monkeypatch.setattr(download_state.os, "getuid", lambda: other)
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")


def test_in_flight_hint_selects_holder_state_dir_through_the_variable(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from comfy_cli.command.models import models

    competitor = SimpleNamespace(is_foreground=False, id="abc123", status="downloading", kind="background")
    holder_parent = tmp_path / "state-a"
    captured = {}
    monkeypatch.setattr(models, "_download_failure", lambda **kw: captured.update(kw))

    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path / "state-b"))
    models._in_flight_failure(competitor, tmp_path / "m.safetensors", holder_parent)
    assert f'COMFY_DOWNLOAD_STATE_DIR="{holder_parent}" comfy model download-status abc123' in captured["hint"]

    monkeypatch.delenv(download_state.STATE_DIR_ENV)
    models._in_flight_failure(competitor, tmp_path / "m.safetensors", holder_parent)
    assert f'comfy --workspace "{holder_parent}" model download-status abc123' in captured["hint"]


@posix_only
def test_shared_override_leaf_is_refused_before_chmod(tmp_path, monkeypatch):
    leaf = tmp_path / ".comfy-downloads"
    leaf.mkdir()
    leaf.chmod(0o777)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path))
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")
    assert leaf.stat().st_mode & 0o777 == 0o777


@posix_only
def test_symlinked_override_leaf_target_mode_is_untouched(tmp_path, monkeypatch):
    parent = tmp_path / "shared"
    parent.mkdir()
    target = tmp_path / "someone-elses"
    target.mkdir()
    target.chmod(0o755)
    (parent / ".comfy-downloads").symlink_to(target)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")
    assert target.stat().st_mode & 0o777 == 0o755


@posix_only
def test_readers_refuse_a_foreign_override_leaf_without_pruning_it(tmp_path, monkeypatch):
    parent = tmp_path / "shared"
    parent.mkdir()
    target = tmp_path / "someone-elses"
    target.mkdir(mode=0o700)
    record = target / "abc123.json"
    record.write_text("{}")
    (parent / ".comfy-downloads").symlink_to(target)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    with pytest.raises(PermissionError):
        download_state.list_all(tmp_path / "ws")
    assert download_state.prune(tmp_path / "ws") == 0
    assert record.exists()


def test_readers_do_not_create_a_missing_override_leaf(tmp_path, monkeypatch):
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path / "state"))
    assert download_state.list_all(tmp_path / "ws") == []
    assert not (tmp_path / "state").exists()


@posix_only
def test_global_claims_acceptance_does_not_depend_on_the_override(tmp_path, monkeypatch):
    # A symlinked `download-claims` the user owns is the same global claims
    # directory with or without the record override, so both downloads share it.
    private = tmp_path / "private-claims"
    private.mkdir(mode=0o700)
    config = tmp_path / "config"
    config.mkdir()
    (config / download_state.GLOBAL_CLAIMS_DIRNAME).symlink_to(private)
    monkeypatch.setenv(download_state.CLAIMS_DIR_ENV, str(config))
    without = download_state.claims_dir(tmp_path / "ws" / ".comfy-downloads")
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path / "state"))
    leaf = download_state.state_dir(tmp_path / "ws")
    assert download_state.claims_dir(leaf) == without == config / download_state.GLOBAL_CLAIMS_DIRNAME


@posix_only
def test_prune_sweeps_fallback_claims_under_the_override(tmp_path, monkeypatch):
    monkeypatch.setenv(download_state.CLAIMS_DIR_ENV, "relative")  # global claims unavailable
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(tmp_path / "state"))
    leaf = download_state.state_dir(tmp_path / "ws")
    claims = download_state.claims_dir(leaf)
    assert claims == leaf / download_state.CLAIMS_DIRNAME
    orphan = claims / download_state.claim_filename("/models/a.safetensors")
    orphan.write_text("")
    download_state.prune(tmp_path / "ws")
    assert not orphan.exists()


@posix_only
def test_prune_validates_the_override_before_sweeping_claims(tmp_path, monkeypatch):
    legacy = tmp_path / "ws" / ".comfy-downloads" / download_state.CLAIMS_DIRNAME
    legacy.mkdir(parents=True)
    orphan = legacy / download_state.claim_filename("/models/a.safetensors")
    orphan.write_text("")
    parent = tmp_path / "shared"
    parent.mkdir()
    target = tmp_path / "someone-elses"
    target.mkdir(mode=0o700)
    (parent / ".comfy-downloads").symlink_to(target)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    assert download_state.prune(tmp_path / "ws") == 0
    assert orphan.exists()


@posix_only
def test_symlink_created_before_exclusive_mkdir_is_refused_untouched(tmp_path, monkeypatch):
    # Another process plants the symlink between our parent mkdir and leaf mkdir.
    parent = tmp_path / "shared"
    target = tmp_path / "someone-elses"
    target.mkdir()
    target.chmod(0o755)
    leaf = parent / ".comfy-downloads"
    real_mkdir = download_state.Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        if self == leaf and not os.path.lexists(leaf):
            leaf.symlink_to(target)
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(download_state.Path, "mkdir", racing_mkdir)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")
    assert target.stat().st_mode & 0o777 == 0o755


@posix_only
def test_shared_directory_swapped_in_after_mkdir_is_refused_untouched(tmp_path, monkeypatch):
    # Another process replaces our freshly made leaf with an open directory holding
    # planted records. It must be refused, not tightened into looking private.
    parent = tmp_path / "shared"
    leaf = parent / ".comfy-downloads"
    real_mkdir = download_state.Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        result = real_mkdir(self, *args, **kwargs)
        if self == leaf:
            os.rmdir(leaf)
            os.mkdir(leaf)
            leaf.chmod(0o777)
            (leaf / "planted.json").write_text("{}")
        return result

    monkeypatch.setattr(download_state.Path, "mkdir", racing_mkdir)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")
    assert leaf.stat().st_mode & 0o777 == 0o777


@posix_only
def test_symlink_swapped_in_after_mkdir_is_refused_untouched(tmp_path, monkeypatch):
    # Another process replaces our freshly made leaf with a symlink before we tighten it.
    parent = tmp_path / "shared"
    target = tmp_path / "someone-elses"
    target.mkdir()
    target.chmod(0o755)
    leaf = parent / ".comfy-downloads"
    real_mkdir = download_state.Path.mkdir

    def racing_mkdir(self, *args, **kwargs):
        result = real_mkdir(self, *args, **kwargs)
        if self == leaf:
            os.rmdir(leaf)
            leaf.symlink_to(target)
        return result

    monkeypatch.setattr(download_state.Path, "mkdir", racing_mkdir)
    monkeypatch.setenv(download_state.STATE_DIR_ENV, str(parent))
    with pytest.raises(PermissionError):
        download_state.state_dir(tmp_path / "ws")
    assert target.stat().st_mode & 0o777 == 0o755
