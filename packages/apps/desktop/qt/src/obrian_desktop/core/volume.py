"""NIfTI volume inspection + slice extraction (nibabel, lazy import)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

NIFTI_SUFFIXES = {".nii", ".nii.gz"}


def is_nifti(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def _img(path: str | Path):
    import nibabel as nib

    return nib.load(str(path))


def inspect_volume(path: str | Path) -> dict[str, Any]:
    """Header-only NIfTI probe — never loads the full array."""
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    try:
        img = _img(p)
    except Exception as e:
        return {"ok": False, "error": f"Cannot read NIfTI: {type(e).__name__}: {e}"}
    hdr = img.header
    shape = [int(s) for s in img.shape]
    zooms = [float(z) for z in hdr.get_zooms()[:3]]
    return {
        "ok": True,
        "path": str(p),
        "shape": shape,
        "ndim": len(shape),
        "dtype": str(hdr.get_data_dtype()),
        "zoom_mm": zooms,
        "units": str(hdr.get_xyzt_units()[1] or "unknown"),
        "qform": bool(hdr["qform_code"]),
        "sform": bool(hdr["sform_code"]),
        "nifti_version": str(getattr(hdr, "version", "?")),
    }


def read_slice(path: str | Path, axis: str = "axial", index: int = 0) -> dict[str, Any]:
    """One orthogonal slice as a normalised 2-D array + PNG preview.

    ``axis`` ∈ axial|coronal|sagittal — the slice is taken along that
    axis's *display* plane (axial = z, coronal = y, sagittal = x). Returns
    ``{ok, axis, index, max_index, png_b64, min, max, mean}``.
    """
    import numpy as np

    img = _img(path)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    axes = {"axial": 2, "coronal": 1, "sagittal": 0}
    ax = axes.get(axis)
    if ax is None:
        return {"ok": False, "error": f"Unknown axis '{axis}'"}
    if data.ndim < 3:
        return {"ok": False, "error": f"Volume is {data.ndim}-D — need ≥3-D for slices"}
    max_index = int(data.shape[ax]) - 1
    index = max(0, min(index, max_index))
    sl = np.take(data, index, axis=ax)
    # transpose so rows/cols match radiological display roughly
    sl = np.rot90(sl, 1) if ax == 2 else sl
    finite = sl[np.isfinite(sl)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    norm = (sl - lo) / (hi - lo) if hi > lo else np.zeros_like(sl)
    png = _png_b64(norm)
    return {
        "ok": True,
        "axis": axis,
        "index": index,
        "max_index": max_index,
        "shape": list(img.shape),
        "png_b64": png,
        "min": lo,
        "max": hi,
        "mean": float(finite.mean()) if finite.size else 0.0,
    }


def volume_series(path: str | Path, axis: str = "axial", max_slices: int = 64) -> list[int]:
    """Slice indices available along an axis (for slider bounds)."""
    img = _img(path)
    axes = {"axial": 2, "coronal": 1, "sagittal": 0}
    ax = axes.get(axis, 2)
    n = int(img.shape[ax]) if img.ndim > ax else 0
    return list(range(n))


def _png_b64(arr: Any) -> str:
    """Float 2-D array → base64 PNG (grayscale, autocontrast)."""
    import numpy as np
    from PIL import Image

    a = np.nan_to_num(np.asarray(arr, dtype=np.float32))
    lo, hi = float(a.min()), float(a.max())
    if hi > lo:
        a = (a - lo) / (hi - lo)
    img8 = (a * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img8, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
