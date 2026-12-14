"""Tests for the lazy NIfTI proxy — orientation, 4-D, caching, windows."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from obrian_desktop.core.volume import (
    get_proxy,
    inspect_volume,
    read_slice,
    volume_series,
)
from obrian_desktop.core.volume.proxy import clear_cache


def _img(path, shape=(6, 7, 8), affine=None, ndim4=False):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    if ndim4:
        data = np.stack([data, data + 100, data + 200], axis=-1)
    nib.save(nib.Nifti1Image(data, affine if affine is not None else np.eye(4)), str(path))
    return path


@pytest.fixture(autouse=True)
def _clear():
    clear_cache()
    yield
    clear_cache()


def test_proxy_is_lazy_and_cached(tmp_path):
    p = _img(tmp_path / "v.nii")
    proxy = get_proxy(p)
    assert proxy.shape == [6, 7, 8] and proxy.ndim == 3
    assert get_proxy(p) is proxy  # LRU cache hit
    clear_cache()
    assert get_proxy(p) is not proxy


def test_inspect_4d(tmp_path):
    p = _img(tmp_path / "v4.nii", ndim4=True)
    rep = inspect_volume(p)
    assert rep["ok"] and rep["ndim"] == 4 and rep["time_points"] == 3
    assert rep["shape"] == [6, 7, 8, 3]


def test_read_slice_time_and_mid(tmp_path):
    p = _img(tmp_path / "v4.nii", ndim4=True)
    mid = read_slice(p, axis="axial", index=-1, time=1)
    assert mid["ok"] and mid["time"] == 1 and mid["time_max"] == 2
    # middle index of axial (eye(4) affine → slice axis 2, size 8)
    assert mid["index"] == 4 and mid["max_index"] == 7
    t0 = read_slice(p, axis="axial", index=0, time=0)
    assert t0["ok"] and t0["time"] == 0


def test_read_slice_window_and_coords(tmp_path):
    p = _img(tmp_path / "v.nii")
    rep = read_slice(p, axis="sagittal", index=2)
    assert rep["ok"] and rep["orientation"] == "RAS"
    assert len(rep["voxel"]) == 3 and len(rep["world_mm"]) == 3
    assert rep["window"] == [None, None]
    win = read_slice(p, axis="sagittal", index=2, vmin=10.0, vmax=20.0)
    assert win["window"] == [10.0, 20.0]
    assert win["min"] <= win["max"]


def test_orientation_flipped_affine(tmp_path):
    # Radiological-style flip: negate x axis → different axis codes
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])
    aff[3, 3] = 1.0
    p = _img(tmp_path / "flip.nii", affine=aff)
    rep = inspect_volume(p)
    assert rep["ok"] and rep["orientation"] != "unknown"
    sl = read_slice(p, axis="axial", index=0)
    assert sl["ok"]


def test_read_slice_errors(tmp_path):
    bad = tmp_path / "bad.nii"
    bad.write_bytes(b"junk")
    assert not read_slice(bad)["ok"]
    assert not read_slice(tmp_path / "missing.nii")["ok"]


def test_volume_series_respects_max():
    assert volume_series(0) == []
    assert volume_series(10) == list(range(10))
    idx = volume_series(100, max_slices=10)
    assert len(idx) == 10 and idx == sorted(idx) and idx[-1] == 99


def test_slice_nan_and_window_edges(tmp_path):
    p = tmp_path / "nan.nii"
    data = np.full((4, 4, 4), np.nan, dtype=np.float32)
    data[0, 0, 0] = 5.0
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(p))
    rep = read_slice(p, axis="axial", index=0)
    assert rep["ok"] and rep["n_nan"] > 0
    assert rep["max"] == 5.0


def test_world_coords_degenerate_affine(tmp_path):
    p = _img(tmp_path / "v.nii")
    proxy = get_proxy(p)
    # eye(4) affine → voxel (1,2,3) maps to itself
    assert proxy.world_coords(1, 2, 3) == [1.0, 2.0, 3.0]


def test_slice_array_matches_reference_and_is_2d(tmp_path):
    """Direct dataobj indexing returns the same 2-D slice as full-volume take."""
    shape = (5, 6, 7)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    p = tmp_path / "ref.nii"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(p))
    proxy = get_proxy(p)
    ax = proxy.slice_axis("axial")
    for view in ("axial", "coronal", "sagittal"):
        ax = proxy.slice_axis(view)
        sl = proxy.slice_array(view, 2)
        assert sl.ndim == 2
        # reference: take the same index from the in-plane axes
        ref = np.take(data, 2, axis=ax)
        # display transform may transpose/flip — compare sorted content
        assert sl.size == ref.size
        assert np.allclose(np.sort(sl.ravel()), np.sort(ref.ravel()))


def test_slice_array_4d_timepoint_isolated(tmp_path):
    shape = (4, 5, 6)
    base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    data4 = np.stack([base, base + 1000, base + 2000], axis=-1)
    p = tmp_path / "v4.nii"
    nib.save(nib.Nifti1Image(data4, np.eye(4)), str(p))
    proxy = get_proxy(p)
    sl_t1 = proxy.slice_array("axial", 1, t=1)
    ax = proxy.slice_axis("axial")
    ref = np.take(data4[:, :, :, 1], 1, axis=ax)
    assert np.allclose(np.sort(sl_t1.ravel()), np.sort(ref.ravel()))
    # different timepoints give different slices
    sl_t2 = proxy.slice_array("axial", 1, t=2)
    assert not np.allclose(sl_t1, sl_t2)


def test_slice_cache_bounded_and_evicts(tmp_path):
    p = _img(tmp_path / "c.nii")
    proxy = get_proxy(p)
    proxy._SLICE_CACHE_MAX = 4  # shrink for the test
    for i in range(10):
        proxy.slice_array("axial", i % proxy.shape[proxy.slice_axis("axial")])
    assert len(proxy._slice_cache) <= 4
    # repeat access hits cache (same object)
    a = proxy.slice_array("axial", 0)
    b = proxy.slice_array("axial", 0)
    assert a is b


def test_get_proxy_stale_on_file_change(tmp_path):
    p = _img(tmp_path / "s.nii")
    proxy1 = get_proxy(p)
    # rewrite the file with different data → new proxy, not the stale one
    data = np.zeros((6, 7, 8), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(p))
    import os
    import time

    os.utime(p, (time.time() + 2, time.time() + 2))
    proxy2 = get_proxy(p)
    assert proxy2 is not proxy1
