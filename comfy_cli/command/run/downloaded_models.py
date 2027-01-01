"""Whether a run uses a model this machine downloaded from Civitai or Hugging Face.

External model search (`comfy models search --source civitai|hf|external`) is
judged by how often a search leads to a successful run with the model it found.
No event names a run's models, and none should: a filename or URL can carry a
private path. So the match happens here, on the device. ``comfy model download
--background`` (what MCP's ``download_model`` submits) keeps a record with the
URL and destination for a week; a run compares its workflow's string values with
the basenames of completed Civitai and Hugging Face records, and only the count,
the host families and the minutes since the newest matched download leave the
machine, on the run's ``execution_success`` or ``execution_error``.

Not seen: foreground downloads (no record), records older than the prune age,
and a file renamed after download.
"""

from __future__ import annotations

import contextlib
import pathlib
from datetime import datetime, timezone
from typing import Any

_EXTERNAL_SOURCES = frozenset({"civitai", "huggingface"})
# Bounds the walk over untrusted workflow JSON.
_MAX_STRINGS = 20_000


def _basename(value: str) -> str:
    return pathlib.PurePosixPath(value.replace("\\", "/")).name


def _workflow_strings(workflow: Any) -> set[str]:
    seen: set[str] = set()
    stack = [workflow]
    while stack and len(seen) < _MAX_STRINGS:
        node = stack.pop()
        if isinstance(node, str):
            if node:
                seen.add(_basename(node))
        elif isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return seen


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def match(workflow: Any, states: list, source_kind, now: datetime | None = None) -> dict[str, Any]:
    """Telemetry properties for a run of ``workflow``; empty when nothing was downloaded.

    ``states`` are download records; ``source_kind`` maps a URL to its host family.
    """
    eligible = []
    for state in states:
        if getattr(state, "status", None) != "completed":
            continue
        kind = source_kind(getattr(state, "url", "") or "")
        name = _basename(getattr(state, "dest", "") or "")
        if kind in _EXTERNAL_SOURCES and name:
            eligible.append((name, kind, state))
    if not eligible:
        return {}
    strings = _workflow_strings(workflow)
    matched = [(kind, state) for name, kind, state in eligible if name in strings]
    props: dict[str, Any] = {"downloaded_models_matched": len(matched)}
    if matched:
        props["downloaded_model_sources"] = sorted({kind for kind, _ in matched})
        now = now or datetime.now(timezone.utc)
        ages = [
            (now - t).total_seconds() / 60
            for t in (_parse_time(getattr(s, "updated_at", "")) for _, s in matched)
            if t is not None
        ]
        if ages:
            props["minutes_since_download"] = round(max(0.0, min(ages)), 1)
    return props


# The last run's match, read once by the ``run`` command for its end event.
_pending: dict[str, Any] = {}


def note_run(workflow: Any) -> None:
    """Record the match for this run's ``execution_success``/``execution_error``. Never raises."""
    _pending.clear()
    with contextlib.suppress(Exception):
        from comfy_cli import download_state
        from comfy_cli.command.models import models

        _pending.update(match(workflow, download_state.list_all(models.get_workspace()), models._source_kind))


def take() -> dict[str, Any]:
    """The pending match, cleared so a second run in one process starts empty."""
    props = dict(_pending)
    _pending.clear()
    return props
