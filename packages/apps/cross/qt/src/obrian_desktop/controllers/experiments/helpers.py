"""Small helpers for .obrian result bundles."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any


def _peek_bundle(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("result.json"))
    except Exception:
        return {}


def _short(obj: Any, limit: int = 400) -> str:
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s if len(s) <= limit else s[:limit] + "…"


def _preprocess_summary(prov: dict[str, Any]) -> str:
    """One-line summary of the adapter preprocessing record (A4)."""
    pre = prov.get("preprocessing")
    if isinstance(pre, str):
        return pre[:120]
    if not isinstance(pre, dict):
        return "—"
    parts: list[str] = []
    res = pre.get("resampling") or {}
    if isinstance(res, dict) and res.get("applied"):
        parts.append(f"resample {res.get('from_hz')}→{res.get('to_hz')} Hz")
    elif res.get("to_hz"):
        parts.append(f"target {res.get('to_hz')} Hz")
    scaling = pre.get("scaling") or {}
    if isinstance(scaling, dict) and scaling.get("method"):
        parts.append(f"scale {scaling['method']}")
    if pre.get("normalization"):
        parts.append(f"norm {pre['normalization']}")
    win = pre.get("windowing") or {}
    if isinstance(win, dict) and win.get("window_samples"):
        parts.append(f"win {win['window_samples']} smp ×{win.get('n_windows', 0)}")
    ch = pre.get("channels") or {}
    if isinstance(ch, dict) and ch.get("names"):
        parts.append(f"{len(ch['names'])} ch")
    return "; ".join(parts) if parts else "declared, details in provenance"
