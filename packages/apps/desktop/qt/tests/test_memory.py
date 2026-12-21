"""Tests for core.memory — estimation, headroom, formatting."""

from __future__ import annotations

from types import SimpleNamespace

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
