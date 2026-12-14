"""Lazy NIfTI access — nibabel image proxy with orientation-aware slices.

``VolumeProxy`` wraps a nibabel image *without* materialising the array:
``dataobj`` slicing reads only the requested slab whenever the underlying
format permits (uncompressed ``.nii`` ArrayProxy; ``.nii.gz`` may decompress
more but still avoids a full-array copy where possible).

Views are chosen by *world direction*, not raw voxel index: "axial" slices
along the voxel axis whose affine maps to S/I, "coronal" to A/P,
"sagittal" to R/L (falling back to the conventional voxel axis when the
affine is absent or ambiguous). Each 2-D slice is oriented to the
radiological convention — axial: patient-right on image-left, anterior on
top; coronal: superior on top, patient-right on image-left; sagittal:
superior on top, anterior on image-left. The reported ``orientation``
string (e.g. ``"RAS"``) lets the UI show the convention honestly; it is
``"unknown"`` when no usable affine exists.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

NIFTI_SUFFIXES = {".nii", ".nii.gz"}
VIEWS = ("axial", "coronal", "sagittal")

#: view → (through-plane world codes, row world codes, col world codes,
#:         row forward label, col forward label)
_VIEW_SPEC = {
    "axial": ({"S", "I"}, {"A", "P"}, {"R", "L"}, "P", "L"),
    "coronal": ({"A", "P"}, {"S", "I"}, {"R", "L"}, "I", "L"),
    "sagittal": ({"R", "L"}, {"S", "I"}, {"A", "P"}, "I", "P"),
}
_OPPOSITE = {"A": "P", "P": "A", "S": "I", "I": "S", "R": "L", "L": "R"}
_FALLBACK_AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}


class VolumeProxy:
    """Cached nibabel image with lazy, orientation-aware slice extraction."""

    def __init__(self, path: str | Path):
        import nibabel as nib

        self.path = Path(path)
        self.img = nib.load(str(self.path))
        self.shape = [int(s) for s in self.img.shape]
        self.ndim = len(self.shape)
        self._axcodes = self._orientation()
        self._slice_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()

    _SLICE_CACHE_MAX = 48  # ~48 × (256×256×4 B) ≈ 12 MB worst case

    # -- metadata ---------------------------------------------------------

    def _orientation(self) -> tuple[str, ...]:
        try:
            import nibabel as nib

            return tuple(nib.aff2axcodes(self.img.affine))
        except Exception:
            return ()

    @property
    def orientation(self) -> str:
        """e.g. ``"RAS"`` or ``"unknown"`` when no affine is usable."""
        if not self._axcodes or len(self._axcodes) < 3 or any(not c for c in self._axcodes[:3]):
            return "unknown"
        return "".join(c[0].upper() for c in self._axcodes[:3])

    def time_points(self) -> int:
        return self.shape[3] if self.ndim == 4 else 1

    def world_coords(self, i: int, j: int, k: int) -> list[float]:
        """Voxel index → world mm via the affine (zeros when unavailable)."""
        try:
            aff = self.img.affine
            if aff is None or not np.isfinite(np.asarray(aff, dtype=float)).all():
                return [0.0, 0.0, 0.0]
            vec = np.asarray(aff, dtype=float) @ np.array([i, j, k, 1.0])
            return [round(float(vec[n]), 2) for n in range(3)]
        except Exception:
            return [0.0, 0.0, 0.0]

    # -- slices -----------------------------------------------------------

    def slice_axis(self, view: str) -> int:
        """Voxel axis to slice along for ``view`` (world-direction aware)."""
        through, _, _, _, _ = _VIEW_SPEC[view]
        for ax in range(min(3, self.ndim)):
            code = self._code(ax)
            if code in through:
                return ax
        return _FALLBACK_AXIS[view]

    def slice_array(self, view: str, index: int, t: int = 0) -> np.ndarray:
        """2-D slice as float32 in display orientation.

        Requests only the needed slab from ``dataobj``: a single index on
        the through-plane axis, full extent on the two in-plane axes, and
        the timepoint on 4-D data — never the whole 3-D volume.
        """
        if view not in VIEWS:
            raise ValueError(f"Unknown view '{view}'")
        if self.ndim < 3:
            raise ValueError(f"Volume is {self.ndim}-D — need ≥3-D for slices")
        ax = self.slice_axis(view)
        max_index = self.shape[ax] - 1
        index = max(0, min(index, max_index))
        t = max(0, min(t, self.time_points() - 1))
        idx: list[Any] = [slice(None)] * self.ndim
        idx[ax] = index
        if self.ndim == 4:
            idx[3] = t
        key = (view, index, t)
        cached = self._slice_cache.get(key)
        if cached is not None:
            self._slice_cache.move_to_end(key)
            return cached
        sl = np.asarray(self.img.dataobj[tuple(idx)], dtype=np.float32)
        out = self._display_2d(sl, view, ax)
        self._slice_cache[key] = out
        while len(self._slice_cache) > self._SLICE_CACHE_MAX:
            self._slice_cache.popitem(last=False)
        return out

    def _code(self, voxel_axis: int) -> str:
        if voxel_axis < len(self._axcodes) and self._axcodes[voxel_axis]:
            return self._axcodes[voxel_axis][0].upper()
        return ""

    def _display_2d(self, sl: np.ndarray, view: str, ax: int) -> np.ndarray:
        """Reorder/flip the 2-D slice into the documented convention."""
        _, row_codes, col_codes, row_fwd, col_fwd = _VIEW_SPEC[view]
        in_plane = [a for a in range(3) if a != ax]
        # assign voxel axes to display row/col by world-direction codes
        row_vox = col_vox = None
        for v in in_plane:
            code = self._code(v)
            if code in row_codes and row_vox is None:
                row_vox = v
            elif code in col_codes and col_vox is None:
                col_vox = v
        if row_vox is None or col_vox is None:
            row_vox, col_vox = in_plane[0], in_plane[1]
            row_fwd = col_fwd = ""
        # transpose so (row, col) order matches display
        axes_now = in_plane  # sl axes follow remaining voxel order
        perm = [axes_now.index(row_vox), axes_now.index(col_vox)]
        sl = sl.transpose(perm[0], perm[1]) if perm != [0, 1] else sl
        if row_fwd and self._code(row_vox) == _OPPOSITE.get(row_fwd, ""):
            sl = sl[::-1, :]
        if col_fwd and self._code(col_vox) == _OPPOSITE.get(col_fwd, ""):
            sl = sl[:, ::-1]
        return sl


# -- process-wide proxy cache ----------------------------------------------------

_CACHE_SIZE = 4
_cache: OrderedDict[str, VolumeProxy] = OrderedDict()


def _cache_key(path: str | Path) -> str:
    """Path + (mtime, size) — a replaced file gets a fresh proxy, not stale slices."""
    p = Path(path).resolve()
    try:
        st = p.stat()
        return f"{p}|{st.st_mtime_ns}|{st.st_size}"
    except OSError:
        return f"{p}|missing"


def get_proxy(path: str | Path) -> VolumeProxy:
    """Return a cached VolumeProxy for ``path`` (LRU, small bound)."""
    key = _cache_key(path)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    proxy = VolumeProxy(path)
    _cache[key] = proxy
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return proxy


def clear_cache() -> None:
    _cache.clear()
