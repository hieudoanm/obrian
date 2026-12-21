"""Batch experiment worker — sequential encode over recordings (worker thread)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from obrian_desktop.core.outputs import allocate_path


def run_one(ctx, model, entry, out_dir: Path, model_id: str) -> dict[str, Any]:
    """Encode one recording → ``.obrian`` bundle; errors become row status."""
    t0 = time.monotonic()
    try:
        rec = ctx.sdk.load_recording(entry.path, entry.modality)
        result = ctx.sdk.encode(model, rec)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(entry.name).stem) or "rec"
        base = f"{model_id}_{stem}-{str(entry.id)[:8]}"
        dest = allocate_path(out_dir, base, ".obrian")
        saved = ctx.sdk.save_result(result, dest)
        return {
            "recording": entry.name,
            "status": "ok",
            "path": str(saved),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    except Exception as exc:
        return {
            "recording": entry.name,
            "status": "error",
            "error": str(exc),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }


def execute_batch(
    ctx, handle, targets, model_id: str, device: str, out_dir: Path
) -> dict[str, Any]:
    """Load the model once, then encode each recording in order."""
    rows: list[dict[str, Any]] = []
    try:
        model = ctx.sdk.load(model_id, device=device)
    except Exception as exc:
        return {"ok": False, "error": f"Could not load {model_id}: {exc}", "rows": []}
    try:
        for i, entry in enumerate(targets):
            if getattr(handle, "cancelled", False):
                break
            handle.report(i / len(targets), entry.name)
            rows.append(run_one(ctx, model, entry, out_dir, model_id))
    finally:
        try:
            ctx.sdk.unload(model_id)
        except Exception:
            pass
    return {"ok": True, "rows": rows}
