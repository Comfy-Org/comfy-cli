import configparser
import io
import os
from unittest.mock import patch

import pytest

from comfy_cli import config_manager as config_manager_module
from comfy_cli import constants
from comfy_cli.config_manager import ConfigManager

# Unwrap the singleton to access the original class for testing.
# The singleton decorator stores the original class as the 'cls'
# free variable in the wrapper closure.
_ConfigManagerCls = ConfigManager.__closure__[0].cell_contents


def _make_config_manager(config_dir, is_running_val=True):
    with (
        patch.object(_ConfigManagerCls, "get_config_path", return_value=str(config_dir)),
        patch("comfy_cli.config_manager.is_running", return_value=is_running_val),
    ):
        return _ConfigManagerCls()


@pytest.fixture
def config_mgr(tmp_path):
    config_dir = tmp_path / "comfy-cli"
    config_dir.mkdir()
    yield _make_config_manager(config_dir)


class TestLoad:
    def test_creates_tmp_directory(self, tmp_path):
        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        _make_config_manager(config_dir)
        assert (config_dir / "tmp").is_dir()

    def test_reads_existing_config(self, tmp_path):
        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        (config_dir / "config.ini").write_text(
            f"[DEFAULT]\n{constants.CONFIG_KEY_DEFAULT_WORKSPACE} = /path/to/comfy\n"
        )
        mgr = _make_config_manager(config_dir)
        assert mgr.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == "/path/to/comfy"

    def test_parses_background_info(self, tmp_path):
        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        (config_dir / "config.ini").write_text(
            f"[DEFAULT]\n{constants.CONFIG_KEY_BACKGROUND} = ('localhost', 8188, 12345)\n"
        )
        mgr = _make_config_manager(config_dir, is_running_val=True)
        assert mgr.background == ("localhost", 8188, 12345)

    def test_removes_background_when_stale_pid(self, tmp_path):
        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        (config_dir / "config.ini").write_text(
            f"[DEFAULT]\n{constants.CONFIG_KEY_BACKGROUND} = ('localhost', 8188, 99999)\n"
        )
        mgr = _make_config_manager(config_dir, is_running_val=False)
        assert mgr.background is None
        assert constants.CONFIG_KEY_BACKGROUND not in mgr.config["DEFAULT"]

    def test_keeps_background_log_path_when_stale_pid(self, tmp_path):
        # A dead pid usually means a CRASH — the recorded logfile is the pointer
        # to the crash log, so init must not throw it away with the pid record.
        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        (config_dir / "config.ini").write_text(
            f"[DEFAULT]\n"
            f"{constants.CONFIG_KEY_BACKGROUND} = ('localhost', 8188, 99999)\n"
            f"{constants.CONFIG_KEY_BACKGROUND_LOG} = /ws/user/comfyui_8188.log\n"
        )
        mgr = _make_config_manager(config_dir, is_running_val=False)
        assert mgr.background is None
        assert mgr.get(constants.CONFIG_KEY_BACKGROUND_LOG) == "/ws/user/comfyui_8188.log"


class TestConfigEncoding:
    """Windows configs written before UTF-8 saves use cp1252 when UTF-8 mode is off.

    This machine's locale is not cp1252, so the legacy encoding is mocked.
    ``python -X utf8=0`` is how CI runs the same file with UTF-8 mode disabled.
    """

    def test_cp1252_file_round_trips_when_utf8_mode_is_off(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config_manager_module, "_locale_encoding", lambda: "cp1252")
        legacy = "C:\\Users\\José\\ComfyUI"
        updated = "C:\\Users\\José\\作品"
        with pytest.raises(UnicodeEncodeError):
            updated.encode("cp1252")

        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        path = config_dir / "config.ini"
        parser = configparser.ConfigParser()
        parser["DEFAULT"][constants.CONFIG_KEY_DEFAULT_WORKSPACE] = legacy
        payload = io.StringIO()
        parser.write(payload)
        path.write_bytes(payload.getvalue().encode("cp1252"))
        with pytest.raises(UnicodeDecodeError):
            path.read_bytes().decode("utf-8")

        # The path stays patched for the whole test: load() and the reload
        # inside set() have to be the same file.
        with (
            patch.object(_ConfigManagerCls, "get_config_path", return_value=str(config_dir)),
            patch("comfy_cli.config_manager.is_running", return_value=True),
        ):
            mgr = _ConfigManagerCls()
            assert mgr.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == legacy

            # The reload inside set() has to read the cp1252 file, keep the path,
            # and publish a UTF-8 file. A later load must not pass that UTF-8
            # through cp1252.
            mgr.set("added", "value")
            assert mgr.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == legacy
            assert mgr.get("added") == "value"
            reread = path.read_bytes()
            assert reread.decode("utf-8")
            assert legacy.encode("utf-8") in reread
            assert b"\xe9" not in reread

            reloaded = _ConfigManagerCls()
            assert reloaded.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == legacy
            reloaded.set(constants.CONFIG_KEY_DEFAULT_WORKSPACE, updated)
            assert path.read_bytes().decode("utf-8")
            assert _ConfigManagerCls().get(constants.CONFIG_KEY_DEFAULT_WORKSPACE) == updated


class TestWriteConfig:
    def test_creates_directory_if_missing(self, tmp_path):
        config_dir = tmp_path / "new-dir"
        with patch.object(_ConfigManagerCls, "get_config_path", return_value=str(config_dir)):
            mgr = _ConfigManagerCls.__new__(_ConfigManagerCls)
            mgr.config = configparser.ConfigParser()
            mgr.background = None
            mgr.write_config()
        assert (config_dir / "config.ini").exists()

    def test_set_persists_to_file(self, config_mgr):
        config_mgr.set("my_key", "my_value")
        parser = configparser.ConfigParser()
        parser.read(config_mgr.get_config_file_path())
        assert parser["DEFAULT"]["my_key"] == "my_value"

    def test_set_keeps_a_newer_value_from_another_writer(self, config_mgr):
        config_mgr.set("keep", "disk")
        path = config_mgr.get_config_file_path()
        parser = configparser.ConfigParser()
        parser.read(path)
        parser["DEFAULT"]["keep"] = "newer"
        with open(path, "w", encoding="utf-8") as handle:
            parser.write(handle)
        config_mgr.config["DEFAULT"]["keep"] = "stale"
        config_mgr.set("added", "value")
        saved = configparser.ConfigParser()
        saved.read(path)
        assert saved["DEFAULT"]["keep"] == "newer"
        assert saved["DEFAULT"]["added"] == "value"
        assert config_mgr.get("keep") == "newer"

    def test_failed_replace_leaves_the_previous_file(self, config_mgr, monkeypatch):
        config_mgr.set("keep", "yes")
        path = config_mgr.get_config_file_path()
        before = open(path, encoding="utf-8").read()

        def refuse_replace(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr("comfy_cli.file_utils.os.replace", refuse_replace)
        with pytest.raises(OSError, match="disk full"):
            config_mgr.set("added", "no")
        assert open(path, encoding="utf-8").read() == before
        assert config_mgr.get("keep") == "yes"
        assert config_mgr.get("added") is None


class TestGetBool:
    def test_missing_key_returns_none(self, config_mgr):
        assert config_mgr.get_bool("nonexistent") is None


class TestGetOrOverride:
    def test_set_value_wins(self, config_mgr):
        config_mgr.config["DEFAULT"]["k"] = "from_config"
        with patch.dict(os.environ, {"EK": "from_env"}):
            assert config_mgr.get_or_override("EK", "k", set_value="from_cli") == "from_cli"

    def test_env_var_wins_over_config(self, config_mgr):
        config_mgr.config["DEFAULT"]["k"] = "from_config"
        with patch.dict(os.environ, {"EK": "from_env"}):
            assert config_mgr.get_or_override("EK", "k") == "from_env"

    def test_config_is_fallback(self, config_mgr):
        config_mgr.config["DEFAULT"]["k"] = "from_config"
        env = os.environ.copy()
        env.pop("EK", None)
        with patch.dict(os.environ, env, clear=True):
            assert config_mgr.get_or_override("EK", "k") == "from_config"

    def test_empty_set_value_returns_none(self, config_mgr):
        assert config_mgr.get_or_override("EK", "k", set_value="") is None

    def test_empty_env_var_returns_none(self, config_mgr):
        with patch.dict(os.environ, {"EK": ""}):
            assert config_mgr.get_or_override("EK", "k") is None

    def test_set_value_is_persisted(self, config_mgr):
        config_mgr.get_or_override("EK", "k", set_value="saved")
        assert config_mgr.get("k") == "saved"

    def test_all_missing_returns_none(self, config_mgr):
        env = os.environ.copy()
        env.pop("EK", None)
        with patch.dict(os.environ, env, clear=True):
            assert config_mgr.get_or_override("EK", "k") is None


class TestGetEnvData:
    def test_full_config(self, config_mgr):
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_DEFAULT_WORKSPACE] = "/my/ws"
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_DEFAULT_LAUNCH_EXTRAS] = "--cpu"
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_RECENT_WORKSPACE] = "/recent"
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_ENABLE_TRACKING] = "true"
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_BACKGROUND] = "('localhost', 8188, 42)"
        config_mgr.background = ("localhost", 8188, 42)

        data = dict(config_mgr.get_env_data())
        assert data["Default ComfyUI workspace"] == "/my/ws"
        assert data["Default ComfyUI launch extra options"] == "--cpu"
        assert data["Recent ComfyUI workspace"] == "/recent"
        assert data["Tracking Analytics"] == "Enabled"
        assert "localhost:8188" in data["Background ComfyUI"]
        assert "42" in data["Background ComfyUI"]

    def test_empty_config(self, config_mgr):
        data = dict(config_mgr.get_env_data())
        assert data["Default ComfyUI workspace"] == "No default ComfyUI workspace"
        assert data["Recent ComfyUI workspace"] == "No recent run"
        assert "Tracking Analytics" not in data
        assert "None" in data["Default ComfyUI launch extra options"]

    def test_launch_extras_only_read_when_workspace_set(self, config_mgr):
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_DEFAULT_LAUNCH_EXTRAS] = "--gpu"
        data = dict(config_mgr.get_env_data())
        assert "None" in data["Default ComfyUI launch extra options"]


class TestRemoveBackground:
    def test_clears_background(self, config_mgr):
        config_mgr.config["DEFAULT"][constants.CONFIG_KEY_BACKGROUND] = "('h', 1, 2)"
        config_mgr.background = ("h", 1, 2)
        config_mgr.remove_background()
        assert config_mgr.background is None
        assert constants.CONFIG_KEY_BACKGROUND not in config_mgr.config["DEFAULT"]

    def test_preserves_background_log_path(self, config_mgr):
        # The recorded logfile path must SURVIVE — after a stop or a crash it is
        # the only pointer to the log that server wrote, and `comfy logs` reports
        # staleness as metadata rather than by dropping the pointer.
        config_mgr.set(constants.CONFIG_KEY_BACKGROUND, "('h', 1, 2)")
        config_mgr.set(constants.CONFIG_KEY_BACKGROUND_LOG, "/ws/user/comfyui_8188.log")
        config_mgr.remove_background()
        assert config_mgr.get(constants.CONFIG_KEY_BACKGROUND_LOG) == "/ws/user/comfyui_8188.log"
        assert constants.CONFIG_KEY_BACKGROUND not in config_mgr.config["DEFAULT"]

    def test_is_idempotent_when_no_background_recorded(self, config_mgr):
        # `comfy stop` races and the dead-pid cleanup can both reach this with
        # the key already gone; it must not raise.
        config_mgr.clear_background_process()
        assert config_mgr.background is None


class TestWriteMergesForeignKeys:
    def test_another_process_key_survives_this_write(self, config_mgr):
        """write_config publishes this object's memory; a key another comfy
        process wrote since this one loaded used to be erased by that write."""
        config_mgr.config["DEFAULT"]["mine"] = "1"
        config_mgr.write_config()
        # another process writes its own key directly to the file
        with open(config_mgr.get_config_file_path(), "a", encoding="utf-8") as f:
            f.write("theirs = 2\n")
        # this process changes only its own key in memory and saves
        config_mgr.config["DEFAULT"]["mine"] = "1b"
        config_mgr.write_config()

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk["DEFAULT"]["mine"] == "1b", "this process's change lands"
        assert on_disk["DEFAULT"]["theirs"] == "2", "the other process's key survives"

    def test_this_process_key_wins_over_the_same_key_on_disk(self, config_mgr):
        """A key both touched resolves to memory, not to the on-disk value."""
        config_mgr.config["DEFAULT"]["shared"] = "mine"
        config_mgr.write_config()
        with open(config_mgr.get_config_file_path(), "w", encoding="utf-8") as f:
            f.write("[DEFAULT]\nshared = theirs\n")
        config_mgr.write_config()

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk["DEFAULT"]["shared"] == "mine"

    def test_a_removed_key_resurrects_here_and_why_removals_use_update(self, config_mgr):
        """The merge is one-directional (memory wins), so a key this process
        dropped from memory comes back from disk on the next write_config -
        pinned so the contract is explicit: removals belong to
        update({key: None}), which re-reads under the lock and writes the file
        without the key."""
        config_mgr.config["DEFAULT"]["gone"] = "1"
        config_mgr.write_config()
        # the caller removes it from memory directly, without update()
        del config_mgr.config["DEFAULT"]["gone"]
        config_mgr.write_config()

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert "gone" in on_disk["DEFAULT"], "write_config publishes the snapshot; the disk key survives it"

        # the documented path for a removal
        config_mgr.update({"gone": None})
        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert "gone" not in on_disk["DEFAULT"], "update removes it for good"

    def test_a_concurrent_removal_on_disk_does_not_survive_this_snapshot(self, config_mgr):
        """The mirror image, pinned with it: a value another process CHANGED on
        disk after this one read it loses to this process's memory, which is
        why consent-style keys (tracking opt-out, cleared endpoint) are written
        through update(), not write_config."""
        config_mgr.config["DEFAULT"]["tracking_enabled"] = "true"
        config_mgr.write_config()
        with open(config_mgr.get_config_file_path(), "w", encoding="utf-8") as f:
            f.write("[DEFAULT]\ntracking_enabled = false\n")
        config_mgr.write_config()

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk["DEFAULT"]["tracking_enabled"] == "true", "memory wins; update() is the cross-process write"

    def test_a_foreign_percent_survives_the_merge_escaped(self, config_mgr):
        """The merge must read the other process's value RAW: ``items()``
        interpolates, so a foreign ``50%%`` would come back as ``50%`` and
        the re-write would then raise instead of saving (review finding)."""
        config_mgr.config["DEFAULT"]["mine"] = "1"
        config_mgr.write_config()
        with open(config_mgr.get_config_file_path(), "a", encoding="utf-8") as f:
            f.write("foreign = 50%%\n")

        config_mgr.config["DEFAULT"]["mine"] = "2"
        config_mgr.write_config()  # must not raise

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk["DEFAULT"].get("foreign", raw=True) == "50%%", "the file keeps the escape"
        assert on_disk["DEFAULT"]["foreign"] == "50%"
        # the foreign value is written THROUGH, not adopted into memory: a
        # long-lived singleton holding another process's value would write it
        # back over that process's later change
        assert "foreign" not in config_mgr.config["DEFAULT"], "the singleton does not adopt it"

    def test_an_adopted_key_does_not_overwrite_a_later_change_by_its_owner(self, config_mgr):
        """The SingletonShape: launch saves twice, and another process writes
        in between. If the first save copied the foreign value into this
        object's memory, the second save would write that stale copy back
        over the owner's change - undoing a tracking opt-out (review
        finding, with a repro on 0962d66b)."""
        config_mgr.config["DEFAULT"]["mine"] = "1"
        config_mgr.write_config()
        # a concurrent process sets the consent key; our first save writes it
        # through, WITHOUT adopting it
        with open(config_mgr.get_config_file_path(), "a", encoding="utf-8") as f:
            f.write("tracking_enabled = True\n")
        config_mgr.write_config()
        # the OWNING process turns tracking off - it has its own singleton, so
        # it rewrites the file directly (this object's memory never sees that
        # write, which is exactly what the stale snapshot would clobber)
        with open(config_mgr.get_config_file_path(), "w", encoding="utf-8") as f:
            f.write("[DEFAULT]\nmine = 1\ntracking_enabled = False\n")
        # our second save must not resurrect the value we merely wrote through
        config_mgr.config["DEFAULT"]["mine"] = "2"
        config_mgr.write_config()

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk["DEFAULT"]["tracking_enabled"] == "False", "the opt-out survives our second save"
        assert on_disk["DEFAULT"]["mine"] == "2"

    def test_a_path_with_interpolation_syntax_does_not_break_the_save(self, config_mgr):
        """Membership is tested, never the value: a workspace path carrying
        %(name)s syntax must not make write_config raise - a setdefault on an
        existing option would read it through interpolation (review finding)."""
        config_mgr.config["DEFAULT"]["mine"] = "1"
        config_mgr.write_config()
        with open(config_mgr.get_config_file_path(), "a", encoding="utf-8") as f:
            f.write("background_log = /tmp/Comfy%(missing)s/log.txt\n")

        config_mgr.config["DEFAULT"]["mine"] = "2"
        config_mgr.write_config()  # must not raise InterpolationMissingOptionError

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk.get("DEFAULT", "background_log", raw=True) == "/tmp/Comfy%(missing)s/log.txt"

    def test_a_hand_edited_bare_percent_does_not_break_the_save(self, tmp_path):
        """A hand-edited ``external = 100%`` LOADS (nothing validates on
        read), so it reaches memory - and the merge overlay must write it
        back unchanged. Assigning it into an interpolating parser runs
        before_set, which refuses a bare ``%``; background launch calls
        write_config before Popen (review finding on 59fab5be)."""
        config_dir = tmp_path / "comfy-cli"
        config_dir.mkdir()
        (config_dir / "config.ini").write_text("[DEFAULT]\nexternal = 100%\n", encoding="utf-8")
        config_mgr = _make_config_manager(config_dir)
        assert config_mgr.config.get("DEFAULT", "external", raw=True) == "100%", "it loads"

        config_mgr.config["DEFAULT"]["mine"] = "2"
        config_mgr.write_config()  # must not raise ValueError

        on_disk = configparser.ConfigParser()
        on_disk.read(config_mgr.get_config_file_path(), encoding="utf-8")
        assert on_disk.get("DEFAULT", "external", raw=True) == "100%", "the bare percent round-trips"
        assert on_disk.get("DEFAULT", "mine", raw=True) == "2"

    def test_a_named_section_keeps_its_own_options_only(self, config_mgr):
        # suite pattern: everything after construction addresses the real
        # config path (the fixture's patch lives only for cls())
        path = config_mgr.get_config_file_path()
        with open(path, "a", encoding="utf-8") as f:
            f.write("[other]\nown = 1\n")
        config_mgr.config["DEFAULT"]["only_default_key"] = "v1"
        config_mgr.write_config()

        text = open(path, encoding="utf-8").read()
        assert "[other]" in text and "own = 1" in text, "the named section survives"
        assert "only_default_key = v1" in text
        assert text.count("only_default_key = v1") == 1, "DEFAULT is not flattened into the named section"
