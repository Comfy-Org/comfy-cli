import configparser
import io
import locale
import os
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

from comfy_cli import constants, logging
from comfy_cli.utils import get_os, is_running, singleton


def _locale_encoding() -> str:
    """Encoding ``open()`` used for ``config.ini`` before writes were UTF-8.

    ``locale.getencoding`` ignores Python UTF-8 mode, matching a Windows
    cp1252 install with ``-X utf8`` off. Python 3.10 only has
    ``getpreferredencoding(False)``; with UTF-8 mode off that is the same
    locale encoding.
    """
    getencoding = getattr(locale, "getencoding", None)
    if getencoding is not None:
        return getencoding()
    return locale.getpreferredencoding(False)


def _read_config_text(path: Path) -> str:
    """Decode ``config.ini`` so a locale file and a UTF-8 file agree.

    Every writer encodes UTF-8. A file saved before that used the locale
    encoding (cp1252 on Windows). An accented path in that file is not valid
    UTF-8, so UTF-8 is tried first and the locale encoding is used only when
    those bytes are not UTF-8. A path saved now is valid UTF-8, so it is not
    passed through cp1252 and comes back unchanged with UTF-8 mode off.
    """
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(_locale_encoding())


def _parser_from_path(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    if path.is_file():
        parser.read_file(io.StringIO(_read_config_text(path)), source=str(path))
    return parser


@singleton
class ConfigManager:
    def __init__(self):
        self.config = configparser.ConfigParser()
        self.background: tuple[str, int, int] | None = None
        self.load()

    @staticmethod
    def get_config_path():
        return constants.DEFAULT_CONFIG[get_os()]

    def get_config_file_path(self):
        return os.path.join(self.get_config_path(), "config.ini")

    def write_config(self):
        """Write this object's config. Callers that already changed memory use this.

        The bytes land in a sibling temp file and replace ``config.ini`` only
        when the write finishes, so a full disk cannot leave an empty file.

        The on-disk state is re-read under the lock first and its FOREIGN
        ``DEFAULT`` keys - ones this process never touched, written by another
        comfy process since this one loaded - are merged in: this object's own
        keys win, and a key the other process ADDED survives instead of being
        erased by this write. Only ``DEFAULT`` is merged, which is every
        section the config writer produces.

        The merge is one-directional: memory wins. A key this process REMOVED
        from memory and then saved here comes back from disk, so removals
        belong to ``update({key: None})``, which re-reads under the lock and
        writes the file without the key - and a value another process changed
        on disk after this one read it (a tracking opt-out, a cleared endpoint)
        likewise loses to this process's memory, so writers of those keys use
        ``update`` rather than ``write_config``. ``write_config`` publishes a
        snapshot; ``update`` is the cross-process write.
        """
        from comfy_cli import locking

        path = Path(self.get_config_file_path())
        with locking.file_lock(path.with_name("config.ini.lock")):
            fresh = _parser_from_path(path)
            # This object's own keys win; keys only ANOTHER process wrote are
            # written through without being adopted into this object's memory.
            # Adopting one (a setdefault) would copy that process's value into
            # a long-lived singleton, and this process's next save would then
            # write the stale copy back over the owner's later change - a
            # background launch's second save could undo a tracking opt-out
            # made in between. Membership is tested, never the value: reading
            # an existing value runs interpolation, and a legitimate workspace
            # path carrying %(name)s syntax must not make the save raise.
            #
            # The overlay is built and written through a RAW parser: assigning
            # into a ConfigParser runs BasicInterpolation.before_set, which
            # validates ``%`` and refuses a hand-edited value such as
            # ``external = 100%`` - a file that loads and that ``main``'s write
            # path round-trips unchanged - so background launch would die
            # before Popen on a value it did not write.
            merged = configparser.RawConfigParser()
            merged["DEFAULT"] = dict(fresh.items("DEFAULT", raw=True))
            # ``items(section)`` merges DEFAULT into every named section, so
            # copying through it would FLATTEN DEFAULT into them; main writes
            # the explicitly stored options only, and so does this copy.
            for section, options in fresh._sections.items():
                merged[section] = dict(options)
            for option in self.config["DEFAULT"]:
                merged["DEFAULT"][option] = self.config["DEFAULT"].get(option, raw=True)
            self._replace_config_file(merged)

    def update(self, changes: dict[str, str | None]) -> None:
        """Change only ``changes`` in the config file that is on disk now.

        ``None`` removes a key. The file is locked and read again before the
        change is applied, then replaced atomically. This object's memory is
        updated only after that replace succeeds, so a failed save leaves both
        the file and the in-memory config as they were.
        """

        def apply(parser: configparser.ConfigParser) -> None:
            section = parser["DEFAULT"]
            for key, value in changes.items():
                if value is None:
                    section.pop(key, None)
                else:
                    section[key] = value

        self.rewrite(apply)

    def rewrite(self, mutate: Callable[[configparser.ConfigParser], None]) -> None:
        """Lock, reload, apply ``mutate``, and publish memory only after the replace."""
        from comfy_cli import locking
        from comfy_cli.file_utils import atomic_write_text

        path = Path(self.get_config_file_path())
        with locking.file_lock(path.with_name("config.ini.lock")):
            fresh = _parser_from_path(path)
            mutate(fresh)
            payload = io.StringIO()
            fresh.write(payload)
            # Cross-process state: temp file, fsync, then os.replace. A crash
            # before the replace leaves the previous config.ini intact.
            atomic_write_text(path, payload.getvalue(), fsync=True)
            self.config = fresh
            self._remember_background()

    def _replace_config_file(self, parser: configparser.ConfigParser) -> None:
        from comfy_cli.file_utils import atomic_write_text

        payload = io.StringIO()
        parser.write(payload)
        atomic_write_text(Path(self.get_config_file_path()), payload.getvalue())

    def set(self, key, value):
        """
        Set a key-value pair in the config file.
        """
        self.update({key: value})

    def get(self, key):
        """
        Get a value from the config file. Returns None if the key does not exist.
        """
        return self.config["DEFAULT"].get(key, None)  # Returns None if the key does not exist

    def get_bool(self, key) -> bool | None:
        """
        Get a boolean value from the config file using configparser's built-in
        getboolean, which accepts: true/false, yes/no, on/off, 1/0 (case-insensitive).

        Returns None if the key does not exist.
        """
        if not self.config.has_option("DEFAULT", key):
            return None
        return self.config.getboolean("DEFAULT", key)

    def get_or_override(self, env_key: str, config_key: str, set_value: str | None = None) -> str | None:
        """
        Resolves and conditionally stores a config value.

        The selected value and action is determined by the following priority:

        1. Use CLI-provided `--set-*` value (if not None), and save it to config via `set()`.
        2. Use process environment variable if exists (empty strings are allowed).
        3. Otherwise, use the current config value via `get()`.

        Returns None if the selected value is an empty string.
        """

        if set_value is not None:
            self.set(config_key, set_value)
            return set_value or None
        elif env_key in os.environ:
            return os.environ[env_key] or None
        else:
            return self.get(config_key) or None

    def load(self):
        config_file_path = self.get_config_file_path()
        if os.path.exists(config_file_path):
            self.config = _parser_from_path(Path(config_file_path))

        # TODO: We need a policy for clearing the tmp directory.
        tmp_path = os.path.join(self.get_config_path(), "tmp")
        # exist_ok: several `comfy` processes can share one HOME and load()
        # concurrently (the comfy-agent runs read-only tool calls in parallel),
        # so a check-then-create races — both see the dir missing and the loser
        # dies with FileExistsError before running its command.
        os.makedirs(tmp_path, exist_ok=True)

        self._remember_background()
        if self.background is not None and not is_running(self.background[2]):
            # The recorded pid is gone — but the logfile it points at is the
            # ONLY pointer to a crash log, so clear the process record and
            # keep CONFIG_KEY_BACKGROUND_LOG.
            self.clear_background_process()

    def _remember_background(self) -> None:
        """Mirror ``CONFIG_KEY_BACKGROUND`` into ``self.background`` without writing."""
        if constants.CONFIG_KEY_BACKGROUND not in self.config["DEFAULT"]:
            self.background = None
            return
        bg_info = self.config["DEFAULT"][constants.CONFIG_KEY_BACKGROUND].strip("()").split(",")
        bg_info = [item.strip().strip("'") for item in bg_info]
        self.background = bg_info[0], int(bg_info[1]), int(bg_info[2])

    def get_env_data(self):
        """
        Get environment data as a list of tuples for display.

        Returns:
            List[Tuple[str, str]]: List of (key, value) tuples for environment data.
        """
        data = []
        data.append(("Config Path", self.get_config_file_path()))

        launch_extras = ""
        if self.config.has_option("DEFAULT", constants.CONFIG_KEY_DEFAULT_WORKSPACE):
            data.append(
                (
                    "Default ComfyUI workspace",
                    self.config["DEFAULT"][constants.CONFIG_KEY_DEFAULT_WORKSPACE],
                )
            )
            launch_extras = self.config["DEFAULT"].get(constants.CONFIG_KEY_DEFAULT_LAUNCH_EXTRAS, "")
        else:
            data.append(("Default ComfyUI workspace", "No default ComfyUI workspace"))

        if launch_extras == "":
            launch_extras = "[bold red]None[/bold red]"

        data.append(("Default ComfyUI launch extra options", launch_extras))

        if self.config.has_option("DEFAULT", constants.CONFIG_KEY_RECENT_WORKSPACE):
            data.append(
                (
                    "Recent ComfyUI workspace",
                    self.config["DEFAULT"][constants.CONFIG_KEY_RECENT_WORKSPACE],
                )
            )
        else:
            data.append(("Recent ComfyUI workspace", "No recent run"))

        tracking = self.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING)
        if tracking is not None:
            data.append(
                (
                    "Tracking Analytics",
                    "Enabled" if tracking else "Disabled",
                )
            )

        if self.config.has_option("DEFAULT", constants.CONFIG_KEY_BACKGROUND):
            bg_info = self.background
            if bg_info:
                data.append(
                    (
                        "Background ComfyUI",
                        f"http://{bg_info[0]}:{bg_info[1]} (pid={bg_info[2]})",
                    )
                )
        else:
            data.append(("Background ComfyUI", "[bold red]No[/bold red]"))

        return data

    def get_data(self) -> dict:
        """Structured snapshot of config, used by ``comfy env --json``.

        Returned values are JSON-serializable; absent keys are null.
        """
        default_workspace = self.get(constants.CONFIG_KEY_DEFAULT_WORKSPACE)
        return {
            "path": self.get_config_file_path(),
            "default_workspace": default_workspace,
            "default_launch_extras": self.get(constants.CONFIG_KEY_DEFAULT_LAUNCH_EXTRAS) or None,
            "recent_workspace": self.get(constants.CONFIG_KEY_RECENT_WORKSPACE),
            "tracking_enabled": self.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING),
            "background": (
                {
                    "host": self.background[0],
                    "port": self.background[1],
                    "pid": self.background[2],
                }
                if self.background is not None
                else None
            ),
        }

    def clear_background_process(self):
        """Forget the recorded background server, PRESERVING its logfile path.

        ``CONFIG_KEY_BACKGROUND_LOG`` is deliberately kept: once the pid is dead
        that key is the only pointer to the log the dead server wrote, which is
        exactly what a post-mortem `comfy logs` needs. Dropping it used to send
        resolution back to the hard-coded default port, serving the wrong file
        (or none) while the crash output sat elsewhere. Staleness is now reported
        as `comfy logs` metadata (``source`` / ``mtime`` / ``port_mismatch``)
        instead of enforced by deleting the pointer.
        """
        self.update({constants.CONFIG_KEY_BACKGROUND: None})

    def remove_background(self):
        """Clear the background server record (`comfy stop`, dead-pid cleanup).

        Preserves the logfile pointer — see :meth:`clear_background_process`.
        """
        self.clear_background_process()

    def get_cli_version(self):
        # Note: this approach should work for users installing the CLI via
        # PyPi and Homebrew (e.g., pip install comfy-cli)
        try:
            return version("comfy-cli")
        except Exception as e:
            logging.debug(f"Error occurred while retrieving CLI version using importlib.metadata: {e}")

        return "0.0.0"
