"""Scientific validation — desktop DSP vs established reference (MNE)."""

from __future__ import annotations

import numpy as np
import pytest

from obrian_desktop.core.preprocess import apply_ops, materialise
from obrian_desktop.core.signal_ops import apply_array_op

mne = pytest.importorskip("mne")


def _signal(n_ch=8, n_times=4000, sfreq=250.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / sfreq
    # alpha-ish rhythm + noise + line noise at 50 Hz
    sig = (
        0.5 * np.sin(2 * np.pi * 10 * t)
        + 0.2 * np.sin(2 * np.pi * 50 * t)
        + 0.05 * rng.standard_normal(n_times)
    )
    return np.stack([sig + 0.01 * rng.standard_normal(n_times) for _ in range(n_ch)]).astype(
        "float32"
    )


def test_bandpass_matches_mne_filter_data():
    """sosfiltfilt Butterworth ≈ MNE's filter_data (same SOS core)."""
    data = _signal()
    out, meta, warns = apply_array_op("bandpass", data, 250.0, {"low_hz": 1.0, "high_hz": 40.0})
    # our SOS Butterworth is IIR; compare against MNE's iir_sos path
    ref_iir = mne.filter.filter_data(
        data.astype(np.float64),
        sfreq=250.0,
        l_freq=1.0,
        h_freq=40.0,
        method="iir",
        iir_params={"order": 4, "ftype": "butter", "output": "sos"},
    )
    assert out.shape == data.shape and out.dtype == np.float32
    # same filter family → outputs agree in the interior; edge samples
    # differ because MNE pads the signal before filtering (documented
    # numerical difference, ~filter impulse-response length at each end)
    edge = 400  # MNE reflect-pads ~padlen samples; transient dies out by ~350
    np.testing.assert_allclose(out[:, edge:-edge], ref_iir[:, edge:-edge], rtol=1e-2, atol=1e-2)
    # sanity: 10 Hz content preserved, 50 Hz attenuated
    spec = np.abs(np.fft.rfft(out, axis=-1))
    freqs = np.fft.rfftfreq(out.shape[-1], 1 / 250.0)
    i10 = np.argmin(np.abs(freqs - 10))
    i50 = np.argmin(np.abs(freqs - 50))
    assert spec[:, i10].mean() > spec[:, i50].mean() * 5


def test_notch_attenuates_line_frequency():
    data = _signal()
    out, _, _ = apply_array_op("notch", data, 250.0, {"freq_hz": 50.0, "bandwidth_hz": 2.0})
    ref = np.abs(np.fft.rfft(data, axis=-1)).mean(axis=0)
    got = np.abs(np.fft.rfft(out, axis=-1)).mean(axis=0)
    freqs = np.fft.rfftfreq(data.shape[-1], 1 / 250.0)
    i50 = np.argmin(np.abs(freqs - 50))
    assert got[i50] < ref[i50] * 0.5


def test_average_reference_matches_manual_pool():
    """Explicit ref set → subtract exactly that pool's mean."""
    data = _signal(n_ch=6)
    out, meta, warns = apply_array_op(
        "average_reference",
        data,
        250.0,
        {"ref_channels": "C0,C1,C2"},
        channel_names=[f"C{i}" for i in range(6)],
        channel_types=["eeg"] * 6,
        modality="eeg",
    )
    pool = data[:3].mean(axis=0, keepdims=True)
    np.testing.assert_allclose(out, data - pool, atol=1e-5)
    assert meta["reference_channels"] == ["C0", "C1", "C2"]


def test_resample_preserves_duration(tmp_path):
    """Resample 250→125 Hz halves samples, keeps duration + sfreq honest."""
    from obrian import BrainRecording

    data = _signal(n_ch=4, n_times=2000)
    rec = BrainRecording.from_array(data, sampling_rate=250.0, modality="eeg")
    out, _ = apply_ops(rec, [{"key": "resample", "params": {"to_hz": 125.0}}])
    assert out.sampling_rate == 125.0
    assert out.data.shape[-1] == 1000
    assert (out.metadata or {}).get("operations")


def test_materialise_never_mutates_source(tmp_path):
    """Pipeline output is a new recording; the source array is untouched."""
    import json

    from obrian import BrainRecording

    p = tmp_path / "src.npy"
    data = _signal(n_ch=4, n_times=500)
    np.save(p, data)
    (tmp_path / "src.npy.json").write_text(json.dumps({"sampling_rate": 250.0}))
    rec = BrainRecording.from_file(p)
    out, _ = apply_ops(rec, [{"key": "highpass", "params": {"freq_hz": 0.5}}])
    arr = materialise(rec).data
    np.testing.assert_array_equal(np.asarray(arr), data)
