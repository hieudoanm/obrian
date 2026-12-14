"""Slice → PNG/statistics rendering for the volume viewer."""

from __future__ import annotations

import base64
import io

import numpy as np


def slice_stats(sl: np.ndarray) -> dict[str, float]:
    """Finite-only min/max/mean of a slice."""
    finite = sl[np.isfinite(sl)]
    if not finite.size:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "n_nan": int(sl.size)}
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "n_nan": int(sl.size - finite.size),
    }


def normalize(sl: np.ndarray, vmin: float | None, vmax: float | None) -> np.ndarray:
    """Map slice to [0,1] with optional intensity window (clipped)."""
    a = np.nan_to_num(sl.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(a, 1)) if vmin is None else float(vmin)
    hi = float(np.percentile(a, 99)) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def png_b64(arr: np.ndarray) -> str:
    """Float 2-D array in [0,1] → base64 PNG (grayscale)."""
    from PIL import Image

    img8 = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img8, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_slice(
    sl: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[str, dict[str, float]]:
    """Slice array → (png_b64, stats)."""
    stats = slice_stats(sl)
    png = png_b64(normalize(sl, vmin, vmax))
    return png, stats


def volume_series(n: int, max_slices: int = 64) -> list[int]:
    """Evenly spaced slice indices, capped at ``max_slices``."""
    if n <= 0:
        return []
    if n <= max_slices:
        return list(range(n))
    # evenly spaced incl. both endpoints — exactly max_slices unique indices
    return [round(i * (n - 1) / (max_slices - 1)) for i in range(max_slices)]
