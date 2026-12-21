"""Benchmark result serialisation — JSON-safe payloads + provenance summary."""

from __future__ import annotations

from typing import Any


def _as_dict(value: Any) -> dict[str, Any]:
    """Normalise a provenance/preprocessing payload to a plain dict."""
    if isinstance(value, dict):
        return value
    for meth in ("to_dict", "model_dump"):
        fn = getattr(value, meth, None)
        if callable(fn):
            try:
                out = fn()
                if isinstance(out, dict):
                    return out
            except Exception:
                pass
    return {}


def preprocessing_summary(provenance: dict[str, Any]) -> str:
    """One-line summary of the adapter preprocessing actually applied."""
    pp = _as_dict((provenance or {}).get("preprocessing"))
    if not pp:
        return ""
    parts: list[str] = []
    res = _as_dict(pp.get("resampling"))
    if res.get("applied") and res.get("to_hz"):
        parts.append(f"resample→{res['to_hz']:g}Hz")
    scaling = _as_dict(pp.get("scaling"))
    if scaling.get("method") and scaling["method"] != "none":
        parts.append(f"scale:{scaling['method']}")
    if pp.get("reference"):
        parts.append(f"ref:{pp['reference']}")
    if pp.get("filters"):
        parts.append(f"{len(pp['filters'])} filter(s)")
    win = _as_dict(pp.get("windowing"))
    if win.get("n_windows"):
        parts.append(f"{win['n_windows']} windows")
    return "; ".join(parts)


def serialize_result(res: Any, entry: Any) -> dict[str, Any]:
    """JSON-safe payload for one recording's ``BenchmarkResult``."""
    detail = res.to_dict(include_outputs=False) if hasattr(res, "to_dict") else {"models": []}
    models = {m.get("model"): m for m in detail.get("models", [])}
    rows = []
    for row in res.summary():
        row = dict(row)
        row["recording"] = entry.name
        row["recording_id"] = entry.id
        m = models.get(row.get("model"), {})
        lat = m.get("latency") or {}
        for src, dst in (("min", "min_latency_s"), ("max", "max_latency_s")):
            if lat.get(src) is not None:
                row[dst] = lat[src]
        row["latency_samples"] = lat.get("count") or lat.get("samples")
        row["preprocessing"] = preprocessing_summary(m.get("provenance") or {})
        row["compat_findings"] = len(m.get("compatibility_findings") or [])
        rows.append(row)
    return {
        "entry": {
            "id": entry.id,
            "name": entry.name,
            "path": entry.path,
            "modality": entry.modality or "",
        },
        "status": getattr(res, "status", "completed"),
        "fingerprint": getattr(res, "recording_fingerprint", ""),
        "recording_brief": getattr(res, "recording", {}) or {},
        "config": getattr(res, "config", {}) or {},
        "warnings": list(getattr(res, "warnings", []) or []),
        "summary": rows,
        "detail": detail,
    }
