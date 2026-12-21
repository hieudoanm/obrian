"""Events / annotations stored inside recording files or sidecars."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from obrian_desktop.core.inspect.common import MNE_SUFFIXES, sidecar


def file_events(path: str | Path) -> list[dict[str, Any]]:
    """Events/annotations stored *inside* the recording file.

    MNE formats expose ``raw.annotations``; NumPy recordings may carry an
    ``events``/``annotations`` list in their ``.json`` sidecar. Returns
    ``[{onset_s, duration_s, description, kind}]`` sorted by onset.
    """
    p = Path(path).expanduser()
    suffix = p.suffix.lower()
    if suffix in (".npy", ".npz"):
        meta = sidecar(p)
        raw = meta.get("events") or meta.get("annotations") or []
        out = []
        for e in raw if isinstance(raw, list) else []:
            if not isinstance(e, dict):
                continue
            out.append(
                {
                    "onset_s": _float_or(e.get("onset_s", e.get("onset", 0.0))),
                    "duration_s": _float_or(e.get("duration_s", e.get("duration", 0.0))),
                    "description": str(e.get("description", e.get("text", ""))),
                    "kind": str(e.get("kind", "file")),
                }
            )
        return sorted(out, key=lambda e: e["onset_s"])
    if suffix in MNE_SUFFIXES:
        try:
            import mne
        except ImportError:
            return []
        try:
            raw = mne.io.read_raw(p, preload=False, verbose="ERROR")
        except Exception:
            return []
        try:
            anns = raw.annotations
            if anns is None:
                return []
            out = []
            for a in anns:
                out.append(
                    {
                        "onset_s": float(a["onset"]),
                        "duration_s": float(a.get("duration", 0.0) or 0.0),
                        "description": str(a.get("description", "")),
                        "kind": str(a.get("kind", "file")),
                    }
                )
            return sorted(out, key=lambda e: e["onset_s"])
        finally:
            raw.close()
    return []


def _float_or(v: Any) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0
