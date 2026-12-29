"""Benchmark run-history row builders — pure helpers, no Qt."""

from __future__ import annotations

import time
from typing import Any


def _ms(v: float | None) -> float | None:
    return round(v * 1000.0, 3) if isinstance(v, (int, float)) else None


def compare_row(run: dict[str, Any], m: dict[str, Any]) -> dict[str, Any]:
    """One comparison-table row from a stored run's per-model detail."""
    lat = m.get("latency") or {}
    mem = m.get("memory") or {}
    brief = run.get("recording") or {}
    return {
        "run_id": run.get("id"),
        "run_label": run.get("label") or "",
        "created_at": run.get("created_at"),
        "recording": brief.get("name") or brief.get("source_path") or "",
        "model": m.get("model"),
        "name": m.get("model_name") or m.get("model"),
        "status": m.get("status"),
        "compat": m.get("compatibility_status"),
        "device": m.get("device_resolved"),
        "load_s": m.get("load_seconds"),
        "median_ms": _ms(lat.get("median")),
        "mean_ms": _ms(lat.get("mean")),
        "std_ms": _ms(lat.get("std")),
        "min_ms": _ms(lat.get("min")),
        "max_ms": _ms(lat.get("max")),
        "memory_mb": round(mem["value_bytes"] / 1048576.0, 2)
        if isinstance(mem.get("value_bytes"), (int, float))
        else None,
        "output_shape": (m.get("output_info") or {}).get("shape"),
        "error": m.get("error"),
    }


def fmt_time(ts: float | None) -> str:
    if not ts:
        return ""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
