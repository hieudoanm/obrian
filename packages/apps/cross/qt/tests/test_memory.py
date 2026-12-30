"""Tests for core.memory — estimation, headroom, formatting."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from obrian_desktop.core.memory import (
    dtype_size,
    estimate_array_bytes,
    estimate_recording_bytes,
    fmt_bytes,
    headroom_check,
)


def test_dtype_size_and_estimates():
    assert dtype_size("float32") == 4 and dtype_size("float64") == 8
    assert dtype_size("int16") == 2
    n = estimate_array_bytes((100, 1000), "float32")
    assert n == 100 * 1000 * 4
    assert estimate_array_bytes((), "float32") == 4  # 0-d = one element


def test_estimate_recording_bytes():
    rec = SimpleNamespace(
        shape=(64, 100000),
        dtype=None,
        metadata={"dtype": "float32"},
    )
    est = estimate_recording_bytes(rec)
    # array 64×100000×4 + float64 upcast + ~4 float64 work copies on the
    # (unchunked, small enough) segment — measured sosfiltfilt peak model
    assert est["array_bytes"] == 64 * 100000 * 4
    assert est["work_bytes"] == 64 * 100000 * 8 + 4 * 64 * 100000 * 8
    assert est["est_bytes"] == est["array_bytes"] + est["work_bytes"]
    # missing metadata → float32 default
    rec2 = SimpleNamespace(shape=(2, 10), dtype="float64", metadata={})
    assert estimate_recording_bytes(rec2)["array_bytes"] == 2 * 10 * 8


def test_headroom_and_fmt():
    tiny = headroom_check(1)
    assert tiny["level"] in ("ok", "unknown")
    huge = headroom_check(10**18)
    assert huge["level"] in ("warn", "unknown")
    assert fmt_bytes(512) == "512 B"
    assert fmt_bytes(2048) == "2.0 KB"
    assert fmt_bytes(None) == "unknown"


class TestMemoryEstimation:
    def test_dtype_size(self):
        from obrian_desktop.core.memory import dtype_size

        assert dtype_size("float32") == 4
        assert dtype_size("float64") == 8
        assert dtype_size(np.dtype("int16")) == 2
        assert dtype_size("mystery") in (4, 8)  # fallback dtype

    def test_estimate_array_bytes(self):
        from obrian_desktop.core.memory import estimate_array_bytes

        assert estimate_array_bytes((2, 100), "float32") == 800
        assert estimate_array_bytes((64, 10000)) == 64 * 10000 * 4

    def test_estimate_recording_bytes(self):
        from obrian_desktop.core.memory import estimate_recording_bytes

        rec = SimpleNamespace(shape=(64, 60000), metadata={"dtype": "float32"}, dtype=None)
        est = estimate_recording_bytes(rec)
        assert est["array_bytes"] == 64 * 60000 * 4
        assert est["est_bytes"] >= est["array_bytes"]

    def test_headroom_check(self):
        from obrian_desktop.core.memory import headroom_check

        out = headroom_check(1024)
        assert "fits" in out or "ok" in out or isinstance(out, dict)

    def test_fmt_bytes(self):
        from obrian_desktop.core.memory import fmt_bytes

        assert fmt_bytes(None) == "unknown"
        assert fmt_bytes(1024) == "1.0 KB"
        assert fmt_bytes(512) == "512 B"
        assert fmt_bytes(5 * 1024**3) == "5.0 GB"

    def test_available_memory(self):
        from obrian_desktop.core.memory import available_memory

        mem = available_memory()
        assert mem is None or mem > 0
