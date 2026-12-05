#!/usr/bin/env python3
"""Regenerate (or --check) the bundled partner-node class-type list.

The spend gate in ``comfy run`` / ``comfy run-template`` reads ``api_node`` from
the target's ``/object_info``. When that catalog cannot be loaded it falls back
to this static list so a known paid node still asks for consent.

Sources, unioned: a ComfyUI ``/object_info`` dump (normally Comfy Cloud's, which
needs an API key) and/or a ComfyUI checkout's ``comfy_api_nodes/`` (public, no key).
Core ships partner nodes before Cloud lists them, so the list is the union.

    curl -fsSH "X-API-Key: $COMFY_API_KEY" https://cloud.comfy.org/api/object_info > oi.json
    python scripts/generate_partner_node_list.py --object-info oi.json --core ../ComfyUI   # rewrite
    python scripts/generate_partner_node_list.py --core ../ComfyUI --check                 # no key needed

``--check`` exits 1 if a source names a class type the bundled list lacks. Removals are
flagged only when both sources are given, since the list is their union. Rewriting also
needs both sources, so a one-source run can never shrink the list.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "comfy_cli" / "cql" / "data" / "partner_node_class_types.json"
PARTNER_NODE_CATEGORY_PREFIXES = ("partner/",)


def partner_class_types(object_info: dict) -> list[str]:
    out = []
    for ct, info in object_info.items():
        if not isinstance(info, dict):
            continue
        category = info.get("category")
        if info.get("api_node") is True or (
            isinstance(category, str) and category.startswith(PARTNER_NODE_CATEGORY_PREFIXES)
        ):
            out.append(ct)
    return sorted(out)


# Left-anchored so `parent_node_id = "X"` does not match; allows `NODE_ID: str = "X"`.
_CORE_NODE_ID = re.compile(
    r"""(?<![A-Za-z0-9_])(?:node_id|NODE_ID)\s*(?::\s*[A-Za-z_][A-Za-z0-9_\[\]]*\s*)?=\s*["']([A-Za-z0-9_.\- ]+)["']"""
)


def core_class_types(comfyui_root: Path) -> list[str]:
    """Class types declared under a ComfyUI checkout's ``comfy_api_nodes/`` (V1 ``NODE_ID`` or V3 ``node_id=``)."""
    nodes_dir = comfyui_root / "comfy_api_nodes"
    if not nodes_dir.is_dir():
        raise FileNotFoundError(f"{nodes_dir} is not a directory; is --core a ComfyUI checkout?")
    out: set[str] = set()
    for py in sorted(nodes_dir.rglob("*.py")):
        out.update(_CORE_NODE_ID.findall(py.read_text(encoding="utf-8")))
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object-info", type=Path, help="path to an /object_info JSON dump")
    ap.add_argument("--core", type=Path, help="path to a ComfyUI checkout (reads comfy_api_nodes/)")
    ap.add_argument("--check", action="store_true", help="exit 1 if the bundled list differs")
    args = ap.parse_args(argv)
    if not args.object_info and not args.core:
        ap.error("give --object-info, --core, or both")

    fresh_set: set[str] = set()
    if args.object_info:
        object_info = json.loads(args.object_info.read_text(encoding="utf-8"))
        if not isinstance(object_info, dict) or not object_info:
            print("object_info dump is empty or not an object; refusing to write an empty list", file=sys.stderr)
            return 2
        from_cloud = partner_class_types(object_info)
        if not from_cloud or "KSampler" not in object_info:
            print(
                "object_info dump has no partner nodes or no KSampler; likely an error body, refusing to use it",
                file=sys.stderr,
            )
            return 2
        fresh_set.update(from_cloud)
    if args.core:
        try:
            fresh_set.update(core_class_types(args.core))
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 2
    fresh = sorted(fresh_set)
    if not fresh:
        print("sources have no partner nodes; refusing to write an empty list", file=sys.stderr)
        return 2

    if args.check:
        current = json.loads(OUT.read_text(encoding="utf-8"))["class_types"]
        added = sorted(set(fresh) - set(current))
        removed = sorted(set(current) - set(fresh)) if (args.object_info and args.core) else []
        if added or removed:
            print(f"partner-node list drifted: +{len(added)} -{len(removed)}", file=sys.stderr)
            for ct in added:
                print(f"  + {ct}", file=sys.stderr)
            for ct in removed:
                print(f"  - {ct}", file=sys.stderr)
            return 1
        print(f"partner-node list current ({len(current)} class types)")
        return 0

    if not (args.object_info and args.core):
        print("rewriting needs both --object-info and --core (the list is their union)", file=sys.stderr)
        return 2
    OUT.write_text(
        json.dumps(
            {
                "_comment": "Generated by scripts/generate_partner_node_list.py from Comfy Cloud /object_info plus ComfyUI comfy_api_nodes. "
                "Fallback for the spend gate when the target's catalog cannot be loaded. Do not edit by hand.",
                "class_types": fresh,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(fresh)} class types to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
