"""Regression tests for `comfy launch --background`.

Guards against the Python 3.14 crash where `asyncio.get_event_loop()` raised
`RuntimeError: There is no current event loop in thread 'MainThread'` because
implicit main-thread loop creation was removed. `background_launch` now uses
`asyncio.run(...)`, which works identically on 3.10-3.14+.
"""

import os
from unittest.mock import AsyncMock, patch

import pytest
import typer

from comfy_cli.caller import Caller
from comfy_cli.command import launch
from comfy_cli.output.renderer import (
    OutputMode,
    Renderer,
    reset_renderer_for_testing,
    set_renderer,
)
from comfy_cli.workspace_manager import WorkspaceType


@pytest.fixture
def pretty_renderer():
    """Pin PRETTY mode: under pytest stdout is not a TTY, so the default
    resolution would pick JSON and never render the failure Panel at all."""
    reset_renderer_for_testing()
    r = Renderer.resolve(
        is_stdout_tty=True,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
    )
    r.mode = OutputMode.PRETTY
    set_renderer(r)
    yield r
    reset_renderer_for_testing()


@patch("comfy_cli.command.launch.os._exit")
@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.check_comfy_server_running", return_value=False)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_drives_coroutine_without_event_loop_error(
    mock_config_manager, mock_check_running, mock_monitor, mock_exit
):
    """The background monitor path must run the coroutine without touching
    the removed `asyncio.get_event_loop()` implicit-loop behavior."""
    mock_config_manager.return_value.background = None
    mock_monitor.return_value = None

    # No RuntimeError should escape here on Python 3.14 (or any 3.10+ version),
    # and the monitor coroutine must actually be awaited.
    launch.background_launch(extra=[])

    mock_monitor.assert_awaited_once()
    mock_exit.assert_called_once_with(1)
    # The port-in-use probe asks about this machine, never COMFY_LOCAL_URL's
    # scheme or prefix.
    assert mock_check_running.call_args_list[0].kwargs == {"plain": True}


def test_background_launch_does_not_use_deprecated_get_event_loop():
    """`asyncio.run` is the forward-compatible idiom; `asyncio.get_event_loop`
    (removed-behavior on 3.14) must not reappear in the launch module."""
    import inspect

    source = inspect.getsource(launch)
    assert "asyncio.get_event_loop()" not in source
    assert "asyncio.run(" in source


@patch("comfy_cli.command.launch.os._exit")
@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.check_comfy_server_running", return_value=False)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_surfaces_error_log(mock_config_manager, mock_check_running, mock_monitor, mock_exit):
    """When the monitor returns a failure log, it is rendered and the process
    exits non-zero."""
    mock_config_manager.return_value.background = None
    mock_monitor.return_value = ["boom\n"]

    with patch("comfy_cli.command.launch.print") as mock_print:
        launch.background_launch(extra=[])

    mock_monitor.assert_awaited_once()
    assert mock_print.called
    mock_exit.assert_called_once_with(1)


@patch("comfy_cli.command.launch.os._exit")
@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.check_comfy_server_running", return_value=False)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_error_panel_neutralizes_log_text(
    mock_config_manager, mock_check_running, mock_monitor, mock_exit, pretty_renderer, capsys
):
    """The failure Panel parses its content as Rich markup, so the captured log
    goes through `sanitize_markup`: an unbalanced `[/red]` used to raise
    MarkupError from inside the failure handler (and any other bracketed run was
    silently deleted), while escape bytes reached the terminal unfiltered."""
    mock_config_manager.return_value.background = None
    mock_monitor.return_value = ["[/red] boom\n", "\x1b[2Jerased\n", "[INFO] tail\n"]

    launch.background_launch(extra=[])

    out = capsys.readouterr().out
    # No MarkupError escaped, and the bracket text is visible rather than eaten.
    assert "[/red]" in out
    assert "[INFO]" in out
    assert "boom" in out
    assert "erased" in out
    # ...with nothing the terminal would act on left in the rendered panel.
    assert "\x1b[2J" not in out
    mock_exit.assert_called_once_with(1)


@patch("comfy_cli.command.launch.os._exit")
@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.check_comfy_server_running", return_value=False)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_error_panel_survives_a_stray_escape_introducer(
    mock_config_manager, mock_check_running, mock_monitor, mock_exit, pretty_renderer, capsys
):
    """A crashed process can dump a bare `\\x1b]` into the captured output. The
    panel exists to show the traceback under it, so the sanitizer bounds that
    introducer at its line (`sanitize_log_markup`) instead of letting it eat the
    rest of the capture the way the authored-message `sanitize` does."""
    mock_config_manager.return_value.background = None
    mock_monitor.return_value = [
        "Traceback (most recent call last):\n",
        "\x1b]0;stray introducer\n",
        '  File "node.py", line 42\n',
        "RuntimeError: boom\n",
    ]

    launch.background_launch(extra=[])

    out = capsys.readouterr().out
    assert "RuntimeError: boom" in out
    assert "node.py" in out
    assert "\x1b]" not in out
    mock_exit.assert_called_once_with(1)


@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.check_comfy_server_running", return_value=False)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_rejects_non_integer_port(mock_config_manager, mock_check_running, mock_monitor):
    """A non-integer --port is rejected before it can be interpolated into the
    log path (`comfyui_<port>.log`), where a value like `../../x` would escape
    the workspace."""
    import typer

    mock_config_manager.return_value.background = None

    with pytest.raises(typer.Exit):
        launch.background_launch(extra=["--port", "../../etc/pwn"])

    # Never reached the launch path.
    mock_monitor.assert_not_awaited()


@patch("comfy_cli.command.launch.utils.is_running", return_value=True)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_refuses_when_already_running(mock_config_manager, mock_is_running):
    """A second background launch is rejected before reaching the asyncio path."""
    import typer

    mock_config_manager.return_value.background = ("127.0.0.1", 8188, 4242)

    with pytest.raises(typer.Exit):
        launch.background_launch(extra=[])


@patch("comfy_cli.command.launch.os._exit")
@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_refuses_port_held_by_https_listener(mock_config_manager, mock_monitor, mock_exit):
    """A plain-http probe cannot talk to a TLS listener; the configured-address
    probe is the fallback, so an https ComfyUI on the port still blocks launch."""
    mock_config_manager.return_value.background = None

    def probe(port, *, plain=False, **_):
        return not plain  # plain http fails, the https COMFY_LOCAL_URL answers

    with patch("comfy_cli.command.launch.check_comfy_server_running", side_effect=probe) as mock_probe:
        with pytest.raises(typer.Exit):
            launch.background_launch(extra=[])
    assert [c.kwargs for c in mock_probe.call_args_list] == [{"plain": True}, {}]
    mock_monitor.assert_not_awaited()
    mock_exit.assert_not_called()


@patch("comfy_cli.command.launch.os._exit")
@patch("comfy_cli.command.launch.launch_and_monitor", new_callable=AsyncMock)
@patch("comfy_cli.command.launch.check_comfy_server_running", return_value=False)
@patch("comfy_cli.command.launch.ConfigManager")
def test_background_launch_threads_log_file_to_monitor(
    mock_config_manager, mock_check_running, mock_monitor, mock_exit
):
    """#692: --log-file rides down to the monitor, which truncates and records
    that path instead of the workspace default."""
    mock_config_manager.return_value.background = None
    mock_monitor.return_value = None

    launch.background_launch(extra=[], log_file="/tmp/supervisor/comfy.log")

    assert mock_monitor.call_args[1]["log_file"] == "/tmp/supervisor/comfy.log"


def test_background_log_path_override_env_and_default(tmp_path, monkeypatch):
    """#692: --log-file and COMFY_CLI_BACKGROUND_LOG replace the whole path
    verbatim; with neither set, the workspace default is unchanged."""
    monkeypatch.delenv("COMFY_CLI_BACKGROUND_LOG", raising=False)
    assert launch.background_log_path(8188, str(tmp_path)) == str(tmp_path / "user" / "comfyui_8188.log")

    monkeypatch.setenv("COMFY_CLI_BACKGROUND_LOG", "env-placed.log")
    assert launch.background_log_path(8188, str(tmp_path)) == os.path.abspath("env-placed.log")

    monkeypatch.delenv("COMFY_CLI_BACKGROUND_LOG")
    assert launch.background_log_path(8188, str(tmp_path), override="given.log") == os.path.abspath("given.log")


@pytest.fixture
def _launchable_workspace(monkeypatch, tmp_path):
    """Make launch()'s module-level workspace_manager point at tmp_path."""
    cfg = {"DEFAULT": {}}
    patch(
        "comfy_cli.command.launch.workspace_manager",
        **{
            "workspace_path": str(tmp_path),
            "workspace_type": WorkspaceType.DEFAULT,
            "config_manager.config": cfg,
            "set_recent_workspace.return_value": None,
        },
    ).start()
    monkeypatch.setattr(launch, "resolve_workspace_python", lambda _ws: "python")
    monkeypatch.setattr(launch, "_get_manager_flags", lambda: [])
    (tmp_path / "main.py").touch()  # launch refuses a workspace without one
    (tmp_path / "user").mkdir(exist_ok=True)  # chdir target for the callers
    yield tmp_path
    patch.stopall()


def test_launch_anchors_relative_log_file_before_chdir(_launchable_workspace, monkeypatch):
    """A relative --log-file must resolve against the caller's cwd, not the
    workspace launch() chdirs into (the mirror image of the argv[0] anchor)."""
    monkeypatch.delenv("COMFY_CLI_BACKGROUND_LOG", raising=False)
    monkeypatch.chdir(_launchable_workspace / "user")  # start somewhere else

    captured = {}
    with patch.object(launch, "background_launch", side_effect=lambda *a, **k: captured.update(k)):
        launch.launch(background=True, log_file="comfy.log")

    assert captured["log_file"] == os.path.abspath(os.path.join(_launchable_workspace / "user", "comfy.log"))
    # and the process is left in the workspace, as before
    assert os.path.realpath(os.getcwd()) == os.path.realpath(_launchable_workspace)


def test_launch_anchors_relative_background_log_env_before_chdir(_launchable_workspace, monkeypatch):
    """COMFY_CLI_BACKGROUND_LOG anchors the same way: a supervisor that sets a
    relative path means "next to my own logs", not the workspace."""
    caller_dir = _launchable_workspace / "user"
    monkeypatch.chdir(caller_dir)
    monkeypatch.setenv("COMFY_CLI_BACKGROUND_LOG", "env.log")

    captured = {}
    with patch.object(launch, "background_launch", side_effect=lambda *a, **k: captured.update(k)):
        launch.launch(background=True)

    assert captured["log_file"] == os.path.abspath(caller_dir / "env.log")
