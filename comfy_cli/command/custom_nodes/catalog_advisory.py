"""Advisory: does this pack move the inputs of node classes that are already installed?

A ComfyUI workflow stores widget values by position. When a pack redefines a
node class the running ComfyUI already has (an update of the pack, or a second
pack registering the same class name) and the new class removes, renames or
reorders its widgets, saved workflows put their values into the wrong inputs.

The rule that decides whether such a change is safe lives in one place: the
local agent's document host (``orderVerdict``), which guards every agent edit
with it. This check never re-implements it. It builds the widget catalog of the
overlapping classes twice, as the running ComfyUI serves them and as this pack
defines them, and asks the running local agent (``POST /agent/catalog-changes``,
loopback only, session token from the agent's data dir) for the verdicts.

Loading the pack's classes means importing the pack. That runs in a separate
process with the workspace's Python, the same import ComfyUI does at startup,
and only when a local agent is running to judge the result. Every failure is a
note, never an error: the check is advice and must not fail validation.
"""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROBE_TIMEOUT_SECONDS = 120
AGENT_TIMEOUT_SECONDS = 15
SESSION_HEADER = "X-Comfy-Agent-Session"
_MARKER = "@@comfy-cli-pack-classes@@"

# Runs in the workspace's Python with the ComfyUI checkout as cwd. It mirrors
# how ComfyUI's nodes.load_custom_node imports a pack (V1 NODE_CLASS_MAPPINGS
# first, else a V3 comfy_entrypoint) and how server.py's node_info turns a class
# into its object_info entry. Pack imports print freely, so the result is the
# one line that starts with the marker.
_PROBE_SCRIPT = r"""
import asyncio, importlib.util, inspect, json, os, sys

workspace, pack, marker = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, workspace)
out = {"classes": {}, "errors": []}


def node_info(cid, cls, display, internal):
    if internal is not None and isinstance(cls, type) and issubclass(cls, internal):
        return cls.GET_NODE_INFO_V1()
    inputs = cls.INPUT_TYPES()
    returns = getattr(cls, "RETURN_TYPES", ())
    return {
        "input": inputs,
        "input_order": {k: list(v.keys()) for k, v in inputs.items()},
        "is_input_list": getattr(cls, "INPUT_IS_LIST", False),
        "output": returns,
        "output_is_list": getattr(cls, "OUTPUT_IS_LIST", [False] * len(returns)),
        "output_name": getattr(cls, "RETURN_NAMES", returns),
        "name": cid,
        "display_name": display.get(cid, cid),
        "description": getattr(cls, "DESCRIPTION", ""),
        "category": getattr(cls, "CATEGORY", "sd"),
        "output_node": getattr(cls, "OUTPUT_NODE", False) is True,
    }


async def main():
    try:
        from comfy_api.internal import _ComfyNodeInternal as internal
    except Exception:
        internal = None
    name = os.path.basename(os.path.normpath(pack)).replace(".", "_x_")
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(pack, "__init__.py"), submodule_search_locations=[pack]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    classes, display = {}, {}
    if getattr(module, "NODE_CLASS_MAPPINGS", None) is not None:
        classes = dict(module.NODE_CLASS_MAPPINGS)
        display = dict(getattr(module, "NODE_DISPLAY_NAME_MAPPINGS", None) or {})
    elif callable(getattr(module, "comfy_entrypoint", None)):
        entry = module.comfy_entrypoint
        extension = await entry() if inspect.iscoroutinefunction(entry) else entry()
        await extension.on_load()
        for cls in await extension.get_node_list():
            schema = cls.GET_SCHEMA()
            classes[schema.node_id] = cls
            if schema.display_name is not None:
                display[schema.node_id] = schema.display_name
    for cid, cls in classes.items():
        try:
            out["classes"][cid] = node_info(cid, cls, display, internal)
        except Exception as e:
            out["errors"].append(f"{cid}: {type(e).__name__}: {e}")


try:
    os.chdir(workspace)
    asyncio.run(main())
except BaseException as e:
    out["errors"].append(f"importing the pack failed: {type(e).__name__}: {e}")
sys.stdout.write("\n" + marker + json.dumps(out, default=str) + "\n")
sys.stdout.flush()
"""


@dataclass(frozen=True)
class CatalogChange:
    class_type: str
    compatibility: str
    before: list[str]
    after: list[str]


def find_local_agent(root: Path | None = None) -> tuple[int, str] | None:
    """The running local agent's ``(port, session token)`` from its discovery file, or None."""
    from comfy_cli.agent import DISCOVERY_FILE, data_dir

    path = (root or data_dir()) / DISCOVERY_FILE
    try:
        disc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(disc, dict):
        return None
    port, token = disc.get("port"), disc.get("token")
    # bool is an int subclass; a JSON true must not become port 1.
    if type(port) is not int or not 1 <= port <= 65535 or not isinstance(token, str) or not token:
        return None
    return port, token


def agent_is_live(port: int) -> bool:
    """True when the agent's own /health answers on ``port`` (same probe as ``comfy agent permissions``)."""
    from comfy_cli.agent.command import _AGENT_LIVE, _probe_agent

    return _probe_agent(port)[0] == _AGENT_LIVE


def load_pack_classes(
    pack: Path, workspace: str, python: str, notes: list[str], timeout: float = PROBE_TIMEOUT_SECONDS
) -> dict[str, Any]:
    """``{class_type: object_info entry}`` for the pack's classes, imported in the workspace's Python."""
    if not (pack / "__init__.py").is_file():
        notes.append("the pack has no __init__.py, so its node classes could not be loaded")
        return {}
    try:
        proc = subprocess.run(
            [python, "-c", _PROBE_SCRIPT, workspace, str(pack.resolve()), _MARKER],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        notes.append(f"loading the pack's node classes took over {int(timeout)}s")
        return {}
    except OSError as e:
        notes.append(f"could not start the workspace Python ({python}): {e}")
        return {}
    result = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARKER):
            try:
                result = json.loads(line[len(_MARKER) :])
            except ValueError:
                result = None
            break
    if not isinstance(result, dict) or not isinstance(result.get("classes"), dict):
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["no output"]
        notes.append(f"loading the pack's node classes failed: {tail[0]}")
        return {}
    for err in result.get("errors") or []:
        notes.append(str(err))
    return {k: v for k, v in result["classes"].items() if isinstance(v, dict)}


def _catalog(object_info: dict[str, Any]) -> dict[str, Any]:
    from comfy_cli.cql.engine import Graph
    from comfy_cli.cql.widget_catalog import build_catalog

    return build_catalog(Graph.from_object_info(object_info))


def ask_agent(agent: tuple[int, str], before: dict[str, Any], current: dict[str, Any], notes: list[str]) -> list | None:
    """The agent's ``changes`` list for two catalogs, or None (with a note) when it gave no verdict."""
    from comfy_cli.http import build_http_only_opener

    port, token = agent
    body = json.dumps({"before_catalog": before, "current_catalog": current}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/agent/catalog-changes",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", SESSION_HEADER: token},
    )
    # An empty ProxyHandler: a shell behind the agent's own egress proxy exports
    # HTTP_PROXY, and a loopback call must not go through it.
    opener = build_http_only_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=AGENT_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 503:
            notes.append("the local agent's document host is not running (see the agent's /health)")
        elif e.code in (401, 403):
            notes.append("the local agent refused the session token; restart the agent or check AGENT_DATA_DIR")
        elif e.code == 404:
            notes.append("the running local agent is too old to compare catalogs; update comfy-agent")
        else:
            notes.append(f"the local agent could not compare catalogs (HTTP {e.code})")
        return None
    except (urllib.error.URLError, OSError, ValueError) as e:
        reason = getattr(e, "reason", e)
        notes.append(f"no local agent answered on port {port} ({reason})")
        return None
    changes = data.get("changes") if isinstance(data, dict) else None
    if not isinstance(changes, list):
        notes.append("the local agent's answer had no changes list")
        return None
    return changes


def check_pack(
    pack: Path,
    agent: tuple[int, str],
    workspace: str | None,
    python: str,
    host: str,
    port: int,
    notes: list[str],
) -> list[CatalogChange]:
    """Installed classes this pack redefines whose widget order moves, with the agent's verdict for each."""
    if not workspace:
        notes.append("no ComfyUI workspace found to load the pack with")
        return []
    # agent.json outlives a stopped agent. Confirm one answers before importing
    # the pack, so a stale file never runs pack code for no verdict.
    if not agent_is_live(agent[0]):
        notes.append(f"no local agent answered on port {agent[0]} (its agent.json may be stale)")
        return []
    pack_info = load_pack_classes(pack, workspace, python, notes)
    if not pack_info:
        return []

    from comfy_cli.cql.engine import LoadError, _load_from_target

    try:
        installed = _load_from_target(mode="local", host=host, port=port)
    except LoadError as e:
        notes.append(f"could not read the running ComfyUI's node list: {e}")
        return []
    overlap = sorted(set(pack_info) & set(installed))
    if not overlap:
        return []
    before = _catalog({k: installed[k] for k in overlap})
    current = _catalog({k: pack_info[k] for k in overlap})
    # A class whose schema the catalog builder refuses is left out of `types`,
    # so the agent never judges it: say so rather than imply it is unchanged.
    for side, cat in (("installed", before), ("pack", current)):
        for w in cat.get("warnings") or []:
            notes.append(f"{side} version not compared: {w.get('message', w)}")
    changes = ask_agent(agent, before, current, notes)
    if changes is None:
        return []
    out = []
    for c in changes:
        if not isinstance(c, dict) or not isinstance(c.get("class_type"), str):
            continue
        cid = c["class_type"]
        out.append(
            CatalogChange(
                class_type=cid,
                compatibility=str(c.get("compatibility", "")),
                before=list(before["types"].get(cid, {}).get("widget_order", [])),
                after=list(current["types"].get(cid, {}).get("widget_order", [])),
            )
        )
    return out


def describe(change: CatalogChange) -> str:
    """Which inputs moved, for a human. The verdict itself is the agent's; this is only the listing."""
    removed = [n for n in change.before if n not in change.after]
    added = [n for n in change.after if n not in change.before]
    parts = []
    if removed:
        parts.append("removed " + ", ".join(removed))
    if added:
        parts.append("added " + ", ".join(added))
    kept_before = [n for n in change.before if n in change.after]
    kept_after = [n for n in change.after if n in change.before]
    if kept_before != kept_after:
        parts.append("reordered " + ", ".join(kept_after))
    return "; ".join(parts) or "widget order changed"
