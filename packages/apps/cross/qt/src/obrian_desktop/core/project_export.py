"""Project manifest export — serializes a research project to JSON."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

SCHEMA = "obrian.project/1"


def slugify(name: str) -> str:
    """Filesystem-safe slug for the export filename."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    return slug or "project"


def build_manifest(
    project: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    exported_at: float | None = None,
) -> dict[str, Any]:
    """Assemble the manifest payload.

    ``items`` are already-resolved rows: ``kind``, ``ref_id``, ``note`` plus a
    ``resolved`` dict carrying display metadata (or ``exists=False``).
    """
    return {
        "schema": SCHEMA,
        "name": project.get("name", ""),
        "description": project.get("description", ""),
        "notes": project.get("notes", ""),
        "exported_at": exported_at if exported_at is not None else time.time(),
        "items": [
            {
                "kind": it.get("kind", ""),
                "ref_id": it.get("ref_id", ""),
                "note": it.get("note", ""),
                **{k: v for k, v in (it.get("resolved") or {}).items()},
            }
            for it in items
        ],
    }


def write_manifest(manifest: dict[str, Any], directory: str | Path) -> Path:
    """Write ``<slug>.project.json`` into ``directory``; returns the path.

    Collision-safe: an existing manifest is never overwritten — the export
    lands at ``<slug>_v2.project.json`` etc. via ``core.outputs``.
    """
    from obrian_desktop.core.outputs import allocate_path, atomic_write_text

    slug = slugify(manifest.get("name", ""))
    out = allocate_path(directory, f"{slug}.project", ".json")
    atomic_write_text(out, json.dumps(manifest, indent=2, default=str) + "\n")
    return out
