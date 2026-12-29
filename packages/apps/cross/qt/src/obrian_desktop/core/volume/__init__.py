"""NIfTI volume inspection + orientation-aware slice extraction.

Public API kept stable for callers: ``is_nifti``, ``inspect_volume``,
``read_slice``, ``volume_series``. ``read_slice`` additionally accepts a
``time`` index for 4-D volumes and returns orientation/voxel/world
coordinates; proxies are cached via :func:`get_proxy`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian_desktop.core.volume.proxy import NIFTI_SUFFIXES, VolumeProxy, get_proxy
from obrian_desktop.core.volume.render import (
    normalize,
    png_b64,
    render_slice,
    slice_stats,
    volume_series,
)


def is_nifti(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def inspect_volume(path: str | Path) -> dict[str, Any]:
    """Header-only NIfTI probe — never loads the full array."""
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    try:
        proxy = get_proxy(p)
    except Exception as e:
        return {"ok": False, "error": f"Cannot read NIfTI: {type(e).__name__}: {e}"}
    hdr = proxy.img.header
    return {
        "ok": True,
        "path": str(p),
        "shape": proxy.shape,
        "ndim": proxy.ndim,
        "dtype": str(hdr.get_data_dtype()),
        "zoom_mm": [float(z) for z in hdr.get_zooms()[:3]],
        "units": str(hdr.get_xyzt_units()[1] or "unknown"),
        "orientation": proxy.orientation,
        "time_points": proxy.time_points(),
        "qform": bool(hdr["qform_code"]),
        "sform": bool(hdr["sform_code"]),
        "nifti_version": str(getattr(hdr, "version", "?")),
    }


def read_slice(
    path: str | Path,
    axis: str = "axial",
    index: int = 0,
    time: int = 0,
    vmin: float | None = None,
    vmax: float | None = None,
) -> dict[str, Any]:
    """One orthogonal slice as PNG + stats.

    ``axis`` ∈ axial|coronal|sagittal — chosen by world direction via the
    image affine (see ``proxy`` docstring for the display convention).
    ``index`` < 0 selects the middle slice. ``time`` selects the 4-D volume
    index. ``vmin``/``vmax`` set an intensity window for display only
    (data stats are unaffected).
    """
    p = Path(path)
    if axis not in ("axial", "coronal", "sagittal"):
        return {"ok": False, "error": f"Unknown axis '{axis}'"}
    try:
        proxy = get_proxy(p)
        if index < 0:
            index = proxy.shape[proxy.slice_axis(axis)] // 2
        sl = proxy.slice_array(axis, index, t=time)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"Cannot read slice: {type(e).__name__}: {e}"}
    png, stats = render_slice(sl, vmin, vmax)
    voxel = _voxel_of(proxy, axis, index, time)
    return {
        "ok": True,
        "axis": axis,
        "index": int(np_clip(index, proxy.shape[proxy.slice_axis(axis)])),
        "max_index": int(proxy.shape[proxy.slice_axis(axis)]) - 1,
        "time": int(np_clip(time, max(1, proxy.time_points()))),
        "time_max": proxy.time_points() - 1,
        "shape": proxy.shape,
        "orientation": proxy.orientation,
        "voxel": voxel,
        "world_mm": proxy.world_coords(*voxel[:3]),
        "window": [vmin, vmax],
        "png_b64": png,
        **stats,
    }


def _voxel_of(proxy: VolumeProxy, axis: str, index: int, t: int) -> list[int]:
    """Best-effort voxel coordinate of the slice centre."""
    ax = proxy.slice_axis(axis)
    centre = [s // 2 for s in proxy.shape[:3]]
    centre[ax] = int(np_clip(index, proxy.shape[ax]))
    if proxy.ndim == 4:
        centre.append(int(np_clip(t, proxy.time_points())))
    return centre


def np_clip(v: int, n: int) -> int:
    return max(0, min(int(v), int(n) - 1))


__all__ = [
    "NIFTI_SUFFIXES",
    "VolumeProxy",
    "get_proxy",
    "inspect_volume",
    "is_nifti",
    "normalize",
    "png_b64",
    "read_slice",
    "render_slice",
    "slice_stats",
    "volume_series",
]
