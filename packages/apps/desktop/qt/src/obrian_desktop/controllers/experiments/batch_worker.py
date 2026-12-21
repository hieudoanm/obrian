"""Batch experiment worker — sequential encode under the batch contract.

Every target gets an item record upfront; cancelled runs keep completed
outputs and report ``not_started`` for untouched items. The model is
loaded once for the whole sweep and released in ``finally`` — Phase-5
lease semantics are layered on top by the caller.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from obrian_desktop.core.batch import (
    finish_item,
    new_item,
    start_item,
    summarize,
)
from obrian_desktop.core.outputs import allocate_path


def run_one(ctx, model, entry, out_dir: Path, model_id: str, item: dict[str, Any]) -> None:
    """Encode one recording → ``.obrian`` bundle; outcome lands in ``item``."""
    start_item(item)
    t0 = time.monotonic()
    try:
        rec = ctx.sdk.load_recording(entry.path, entry.modality)
        result = ctx.sdk.encode(model, rec)
        from obrian_desktop.core.model_input import stamp_result_manifest

        manifest = ctx.sdk.get_model(model_id)
        stamp_result_manifest(result, rec, manifest)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(entry.name).stem) or "rec"
        base = f"{model_id}_{stem}-{str(entry.id)[:8]}"
        dest = allocate_path(out_dir, base, ".obrian")
        saved = ctx.sdk.save_result(result, dest)
        finish_item(item, ok=True, output=str(saved))
        item["elapsed_s"] = round(time.monotonic() - t0, 2)
    except Exception as exc:
        finish_item(item, ok=False, error=str(exc))
        item["elapsed_s"] = round(time.monotonic() - t0, 2)


def execute_batch(
    ctx, handle, targets, model_id: str, device: str, out_dir: Path
) -> dict[str, Any]:
    """Load the model once, then encode each recording in order."""
    items = [
        new_item(e.id, e.name, source_path=e.path, params={"model": model_id}) for e in targets
    ]
    try:
        lease = ctx.models.lease(model_id, device=device)
        model = lease.__enter__()
    except Exception as exc:
        for item in items:
            finish_item(item, ok=False, error=f"model load failed: {exc}")
        return {
            "ok": True,
            "batch": True,
            "items": items,
            "summary": summarize(items),
            "error": f"Could not load {model_id}: {exc}",
        }
    try:
        for entry, item in zip(targets, items, strict=True):
            if getattr(handle, "cancelled", False):
                break
            handle.report(
                sum(1 for i in items if i["status"] != "not_started") / len(items),
                entry.name,
            )
            run_one(ctx, model, entry, out_dir, model_id, item)
    finally:
        lease.__exit__(None, None, None)
    cancelled = bool(getattr(handle, "cancelled", False))
    return {
        "ok": True,
        "batch": True,
        "items": items,
        "summary": summarize(items, cancelled=cancelled),
    }
