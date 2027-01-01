"""Whether a run loads a model this machine downloaded from Civitai or Hugging Face.

External model search (`comfy models search --source civitai|hf|external`) is
judged by how often a search leads to a successful run with the model it found.
No event names a run's models, and none should: a filename or URL can carry a
private path. So the match happens here, on the device. ``comfy model download``
(foreground, or ``--background`` as MCP's ``download_model`` submits) keeps a
record with the URL and destination; a run compares the graph it is about to
submit with the basenames of completed Civitai and Hugging Face records, and only
the count of distinct models, their host families and the minutes since the
newest matched download leave the machine, on the run's ``execution_success`` or
``execution_error``.

What counts as use: a node input whose key names a model file (``ckpt_name``,
``lora_name``, ``unet_name``, ``clip_name1``, ``model``...) and whose whole value
ends in that basename. A prompt that merely mentions the filename does not count.
This is a filename match on loader inputs, not proof the file was read: a custom
loader with an unusual input name is missed, and a same-named file from elsewhere
is counted.

Only local runs on a loopback ComfyUI are matched (a remote server cannot load
this machine's files), only records younger than the download prune age, and not
``--print-prompt`` runs, which submit nothing. Not seen: a file renamed after
download.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

_EXTERNAL_SOURCES = frozenset({"civitai", "huggingface"})
# Same retention as download_state.PRUNE_MAX_AGE_S; not imported so this module
# stays cheap for cmdline to import.
_MAX_AGE = timedelta(days=7)
# Bounds the walk over untrusted workflow JSON: nodes and inputs visited.
_MAX_NODES = 5_000
_MAX_INPUTS = 50_000
# Input keys that name a model file in core and common custom loaders.
_MODEL_INPUT = re.compile(r"(?:^|_)(?:name|model|lora|checkpoint|ckpt)\d*$", re.IGNORECASE)


def _basename(value: str) -> str:
    return pathlib.PurePosixPath(value.replace("\\", "/")).name


def _loader_values(prompt: Any) -> set[str]:
    """Basenames of string values on model-naming inputs of an API-format graph."""
    seen: set[str] = set()
    if not isinstance(prompt, dict):
        return seen
    budget = _MAX_INPUTS
    for i, node in enumerate(prompt.values()):
        if i >= _MAX_NODES or budget <= 0:
            break
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        for key, value in inputs.items():
            budget -= 1
            if budget <= 0:
                break
            if isinstance(key, str) and isinstance(value, str) and value and _MODEL_INPUT.search(key):
                seen.add(_basename(value))
    return seen


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def match(prompt: Any, states: list, source_kind, now: datetime | None = None) -> dict[str, Any]:
    """Telemetry properties for submitting API-format ``prompt``; empty when nothing was downloaded.

    ``states`` are download records; ``source_kind`` maps a URL to its host family.
    """
    now = now or datetime.now(timezone.utc)
    # basename -> (host family, newest completion time)
    eligible: dict[str, tuple[str, datetime]] = {}
    for state in states:
        if getattr(state, "status", None) != "completed":
            continue
        kind = source_kind(getattr(state, "url", "") or "")
        name = _basename(getattr(state, "dest", "") or "")
        done = _parse_time(getattr(state, "updated_at", "") or "")
        if kind not in _EXTERNAL_SOURCES or not name or done is None or now - done > _MAX_AGE:
            continue
        prior = eligible.get(name)
        if prior is None or done > prior[1]:
            eligible[name] = (kind, done)
    if not eligible:
        return {}
    used = _loader_values(prompt)
    matched = [eligible[name] for name in used if name in eligible]
    props: dict[str, Any] = {"downloaded_models_matched": len(matched)}
    if matched:
        props["downloaded_model_sources"] = sorted({kind for kind, _ in matched})
        newest = max(done for _, done in matched)
        props["minutes_since_download"] = round(max(0.0, (now - newest).total_seconds() / 60), 1)
    return props


# The current run's match, read once by the ``run`` command for its end event.
_pending: dict[str, Any] = {}


def note_run(prompt: Any) -> None:
    """Record the match for this run's ``execution_success``/``execution_error``. Never raises."""
    _pending.clear()
    with contextlib.suppress(Exception):
        from comfy_cli import download_state
        from comfy_cli.command.models import models
        from comfy_cli.workspace_manager import WorkspaceManager

        workspace = WorkspaceManager().workspace_for_hint()[0]
        if not workspace:
            return
        states = download_state.list_all(pathlib.Path(workspace))
        _pending.update(match(prompt, states, models._source_kind))


def take() -> dict[str, Any]:
    """The pending match, cleared so a second run in one process starts empty."""
    props = dict(_pending)
    _pending.clear()
    return props
