"""A6 — bounded-memory performance validation.

Assertions target *bounds* (no full-volume/full-recording
materialisation, bounded caches, sane latency), never fragile
machine-specific wall-clock thresholds.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")


def _make_nii(path: Path, shape=(96, 96, 48, 40)) -> Path:
    """~70 MB 4-D NIfTI (float32)."""
    data = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    nib.save(img, path)
    return path


def test_nifti_slice_reads_do_not_materialise_volume(tmp_path):
    """tracemalloc peak across many slice reads stays far below volume size."""
    from obrian_desktop.core.volume.proxy import get_proxy

    shape = (96, 96, 48, 40)
    vol_bytes = int(np.prod(shape)) * 4
    p = _make_nii(tmp_path / "big.nii.gz")
    get_proxy.cache_clear() if hasattr(get_proxy, "cache_clear") else None

    tracemalloc.start()
    try:
        proxy = get_proxy(p)
        for view in ("axial", "coronal", "sagittal"):
            for i in range(0, proxy.shape[proxy.slice_axis(view)], 8):
                for t in (0, proxy.time_points() - 1):
                    proxy.slice_array(view, i, t=t)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # volume is ~70 MB; peak must stay a small fraction of it
    assert peak < vol_bytes * 0.5, f"peak {peak} vs volume {vol_bytes}"


def test_nifti_slice_latency_sane(tmp_path):
    from obrian_desktop.core.volume.proxy import get_proxy

    p = _make_nii(tmp_path / "lat.nii")
    proxy = get_proxy(p)
    t0 = time.perf_counter()
    n = 30
    for i in range(n):
        proxy.slice_array("axial", i % proxy.shape[proxy.slice_axis("axial")], t=0)
    per_slice = (time.perf_counter() - t0) / n
    # generous bound — catches pathological regressions only
    assert per_slice < 2.0


def test_preview_of_long_recording_is_bounded(tmp_path):
    """preview_channels on a file-backed recording returns a small window."""
    from obrian_desktop.core.preview import preview_channels

    # 32 ch × 1 M samples float32 = 128 MB on disk, mmap-backed
    p = tmp_path / "long.npy"
    arr = np.lib.format.open_memmap(p, mode="w+", dtype="float32", shape=(32, 1_000_000))
    arr[:] = 0.01
    arr.flush()

    class Rec:
        data = p
        sampling_rate = 1000.0
        channel_names = [f"C{i}" for i in range(32)]

    names, sfreq, data = preview_channels(Rec(), max_channels=24, max_seconds=10.0)
    assert len(names) <= 24
    assert data.shape[0] <= 24 and data.shape[1] <= 4000
    assert data.nbytes < 5 * 1024 * 1024


def test_preprocess_memory_estimate_covers_work_copy():
    from obrian import BrainRecording

    from obrian_desktop.core.memory import estimate_recording_bytes, headroom_check

    rec = BrainRecording.from_array(
        np.zeros((64, 500_000), dtype="float32"),
        modality="eeg",
        sampling_rate=1000.0,
        channel_names=[f"C{i}" for i in range(64)],
    )
    est = estimate_recording_bytes(rec)
    arr_mb = 64 * 500_000 * 4 / 1e6
    # estimate must cover array + float64 work copy
    assert est["est_bytes"] >= arr_mb * 1e6
    assert est["work_bytes"] > est["array_bytes"]
    check = headroom_check(est["est_bytes"])
    assert check["level"] in ("ok", "warn", "unknown")


def test_batch_item_count_bounded_memory(tmp_path):
    """Processing many small recordings sequentially doesn't accumulate."""
    import gc

    from obrian import BrainRecording

    from obrian_desktop.core.preprocess import apply_ops

    recs = [
        BrainRecording.from_array(
            np.random.default_rng(i).standard_normal((8, 20_000)).astype("float32"),
            modality="eeg",
            sampling_rate=250.0,
        )
        for i in range(10)
    ]
    # warm up once so one-time allocations (scipy plans etc.) don't count
    apply_ops(recs[0], [{"key": "bandpass", "params": {"low_hz": 1, "high_hz": 40}}])
    tracemalloc.start()
    try:
        for r in recs[1:]:
            out, _ = apply_ops(r, [{"key": "bandpass", "params": {"low_hz": 1, "high_hz": 40}}])
            del out
        gc.collect()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # 9 sequential 0.6 MB-array ops must not accumulate — peak stays near
    # one item's working set, not 9× it
    assert peak < 30 * 1024 * 1024
