"""Standard batch result contract — item outcomes + overall status.

Every batch operation (workbench pipelines, batch inference, benchmark
sweeps) reports per-item records and a single overall status computed by
:func:`summarize`. The rules are centralised here so controllers cannot
drift into reporting a cancelled or partially-failed batch as "success".

Item statuses: ``completed``, ``failed``, ``skipped`` (intentionally not
run, e.g. incompatible input), ``not_started`` (never reached — typically
because of cancellation), ``cancelled`` (interrupted mid-item).

Overall statuses: ``succeeded``, ``partially_succeeded``, ``failed``,
``cancelled``, ``interrupted`` (app restarted mid-batch — recovery only).
"""

from __future__ import annotations

import time
from typing import Any

ITEM_COMPLETED = "completed"
ITEM_FAILED = "failed"
ITEM_SKIPPED = "skipped"
ITEM_NOT_STARTED = "not_started"
ITEM_CANCELLED = "cancelled"

OVERALL = ("succeeded", "partially_succeeded", "failed", "cancelled", "interrupted")


def new_item(
    source_id: str,
    source_name: str,
    *,
    source_path: str = "",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A pending item record — fill in ``status``/``output``/``error`` as it runs."""
    return {
        "source_id": source_id,
        "source_name": source_name,
        "source_path": source_path,
        "status": ITEM_NOT_STARTED,
        "started_at": None,
        "finished_at": None,
        "output": None,
        "error": None,
        "warnings": [],
        "params": params or {},
        "retry_eligible": True,
    }


def start_item(item: dict[str, Any]) -> None:
    item["status"] = ITEM_COMPLETED  # optimistic; caller may downgrade
    item["started_at"] = time.time()


def finish_item(
    item: dict[str, Any],
    *,
    ok: bool,
    output: str | None = None,
    error: str | None = None,
    warnings: list[str] | None = None,
) -> None:
    item["status"] = ITEM_COMPLETED if ok else ITEM_FAILED
    item["finished_at"] = time.time()
    if output is not None:
        item["output"] = output
    if error is not None:
        item["error"] = error
    if warnings:
        item["warnings"].extend(warnings)


def skip_item(item: dict[str, Any], reason: str) -> None:
    """Mark intentionally skipped (incompatible input, duplicate output, …)."""
    item["status"] = ITEM_SKIPPED
    item["finished_at"] = time.time()
    item["error"] = reason
    item["retry_eligible"] = False


def summarize(items: list[dict[str, Any]], *, cancelled: bool = False) -> dict[str, Any]:
    """Compute counts + overall status for a batch's item records.

    ``total = completed + failed + skipped + not_started + cancelled``.
    A cancelled batch reports ``cancelled`` even when some items completed —
    the completed outputs are preserved in the item records.
    """
    keys = (ITEM_COMPLETED, ITEM_FAILED, ITEM_SKIPPED, ITEM_NOT_STARTED, ITEM_CANCELLED)
    counts = {s: 0 for s in keys}
    for it in items:
        st = it.get("status", ITEM_NOT_STARTED)
        counts[st] = counts.get(st, 0) + 1
    total = len(items)
    done = counts[ITEM_COMPLETED]
    bad = counts[ITEM_FAILED] + counts[ITEM_SKIPPED] + counts[ITEM_CANCELLED]
    if cancelled or counts[ITEM_CANCELLED]:
        status = "cancelled"
    elif total and done == total:
        status = "succeeded"
    elif done == 0 and counts[ITEM_NOT_STARTED] == 0:
        status = "failed" if bad else "succeeded"
    elif done == 0:
        status = "failed" if bad else "cancelled"
    else:
        status = "partially_succeeded"
    return {
        "status": status,
        "total": total,
        "completed": done,
        "failed": counts[ITEM_FAILED],
        "skipped": counts[ITEM_SKIPPED],
        "not_started": counts[ITEM_NOT_STARTED],
        "cancelled_items": counts[ITEM_CANCELLED],
        "cancelled": bool(cancelled or counts[ITEM_CANCELLED]),
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Human-readable one-liner, e.g. ``"87 completed · 5 failed · 8 not started · Cancelled"``.

    Completed/failed always show; skipped/not-started appear only when
    non-zero so clean runs stay short.
    """
    parts = [
        f"{summary.get('completed', 0)} completed",
        f"{summary.get('failed', 0)} failed",
    ]
    if summary.get("skipped"):
        parts.append(f"{summary['skipped']} skipped")
    if summary.get("not_started"):
        parts.append(f"{summary['not_started']} not started")
    text = " · ".join(parts)
    if summary.get("cancelled"):
        text += " · Cancelled"
    return text
