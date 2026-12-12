"""The conftest fixture must restore the instance the CLI writes into.

These run in file order. The first resets the ``@singleton`` cache, the second
sets ``skip_prompting`` on the instance ``cmdline`` holds, and the third checks
that neither leaked (#1288, #1296).
"""

from comfy_cli import cmdline
from comfy_cli.utils import reset_singleton_for_testing
from comfy_cli.workspace_manager import WorkspaceManager


def test_a_reset_singleton_cache():
    reset_singleton_for_testing(WorkspaceManager)
    assert WorkspaceManager() is not cmdline.workspace_manager


def test_b_cli_instance_sets_skip_prompt():
    assert WorkspaceManager() is cmdline.workspace_manager
    cmdline.workspace_manager.skip_prompting = True


def test_c_nothing_leaked():
    assert WorkspaceManager() is cmdline.workspace_manager
    assert not cmdline.workspace_manager.skip_prompting
