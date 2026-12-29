"""Shared memory estimation + headroom checks for scientific workloads.

Estimates are *approximate* — they cover the dense array plus known
intermediate copies (e.g. float64 filter work arrays), not allocator
overhead, page cache, or model weights. Display them as such in the UI.
"""

from __future__ import annotations

import os
import sys
from typing import Any

#: Per-segment float64 budget used by chunked filtering (signal_ops).
_SEG_BUDGET_BYTES = 256 * 1024 * 1024

_BYTES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "float16": 2,
    "float32": 4,
    "float64": 8,
    "complex64": 8,
    "complex128": 16,
}


def dtype_size(dtype: Any) -> int:
    """Bytes per element for a numpy dtype/string."""
    name = getattr(dtype, "name", None) or str(dtype)
    name = name.removeprefix("dtype(").removesuffix(")")
    if name in _BYTES:
        return _BYTES[name]
    try:
        import numpy as np

        return int(np.dtype(dtype).itemsize)
    except Exception:
        return 8  # conservative default


def estimate_array_bytes(shape: tuple[int, ...] | list[int], dtype: Any = "float32") -> int:
    """``prod(shape) × itemsize`` — the dense-array baseline."""
    n = 1
    for s in shape or ():
        n *= int(s)
    return n * dtype_size(dtype)


def estimate_recording_bytes(rec: Any) -> dict[str, Any]:
    """Estimate materialisation cost for a BrainRecording-like object.

    Returns ``{est_bytes, dtype, shape, note}`` — ``est_bytes`` counts the
    array plus one float64 work copy (filters/resample upcast internally).
    """
    shape = tuple(rec.shape or ())
    dtype = getattr(rec, "dtype", None) or (rec.metadata or {}).get("dtype") or "float32"
    base = estimate_array_bytes(shape, dtype)
    # Filtering upcasts the whole array to float64, then sosfiltfilt runs on
    # ~256 MiB segments (core.signal_ops._CHUNK_WORK_BYTES) with ~4 float64
    # intermediates each. Small arrays filter in one pass.
    total = base // max(dtype_size(dtype), 1)
    lead = 1
    for s in shape[:-1]:
        lead *= int(s)
    n_times = int(shape[-1]) if shape else 0
    seg_samples = min(n_times, int(_SEG_BUDGET_BYTES / (8 * max(lead, 1))))
    seg_elems = seg_samples * max(lead, 1)
    work = 8 * total + 4 * 8 * min(seg_elems, total)
    return {
        "est_bytes": base + work,
        "array_bytes": base,
        "work_bytes": work,
        "dtype": str(dtype),
        "shape": list(shape),
        "note": "approximate — array + float64 upcast + ~4 chunked filter work copies",
    }


def available_memory() -> int | None:
    """System RAM in bytes, or ``None`` when it cannot be determined."""
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if sys.platform == "win32":
        return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * size)
    except (ValueError, OSError, AttributeError):
        return None


def headroom_check(est_bytes: int, *, fraction: float = 0.5) -> dict[str, Any]:
    """Compare an estimate against available RAM.

    Returns ``{ok, available, est_bytes, level}`` — ``level`` is ``"ok"``,
    ``"warn"`` (estimate exceeds ``fraction`` of RAM) or ``"unknown"`` when
    RAM cannot be determined. Never a hard reject — callers decide.
    """
    avail = available_memory()
    if avail is None or avail <= 0:
        return {"ok": True, "level": "unknown", "available": None, "est_bytes": est_bytes}
    level = "warn" if est_bytes > avail * fraction else "ok"
    return {"ok": level == "ok", "level": level, "available": avail, "est_bytes": est_bytes}


def fmt_bytes(n: int | float | None) -> str:
    """Human-readable byte count (``"≈1.2 GB"``)."""
    if n is None:
        return "unknown"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"
