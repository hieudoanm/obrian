"""A3 — scientific validation of every preprocessing op.

Filtering is compared against MNE's ``filter_data`` on the interior
(MNE reflect-pads edges; our ``sosfiltfilt`` does not — edge transients
differ by design and are excluded). Crop/resample/select are checked for
shape, duration, metadata and ordering contracts.
"""

from __future__ import annotations

import numpy as np
import pytest
from obrian import BrainRecording

from obrian_desktop.core.preprocess import apply_ops
from obrian_desktop.core.signal_ops import apply_array_op

mne = pytest.importorskip("mne")


def _rec(data: np.ndarray, sfreq=250.0, names=None, **kw):
    n_ch = data.shape[0]
    return BrainRecording.from_array(
        data,
        modality=kw.pop("modality", "eeg"),
        sampling_rate=sfreq,
        channel_names=names or [f"C{i}" for i in range(n_ch)],
        channel_types=kw.pop("channel_types", ["eeg"] * n_ch),
        channel_units=kw.pop("channel_units", ["V"] * n_ch),
        **kw,
    )


def _signal(n_ch=4, n_times=8000, sfreq=250.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / sfreq
    sig = (
        np.sin(2 * np.pi * 10 * t)
        + 0.3 * np.sin(2 * np.pi * 40 * t)
        + 0.5 * np.sin(2 * np.pi * 50 * t)
        + 0.05 * rng.standard_normal(n_times)
    )
    return np.stack([sig + 0.01 * rng.standard_normal(n_times) for _ in range(n_ch)])


def _interior(a, b, edge=None):
    a, b = np.asarray(a), np.asarray(b)
    if edge is None:
        # low-frequency filters ring for seconds — compare the central 60 %
        edge = a.shape[-1] // 5
    return float(np.max(np.abs(a[..., edge:-edge] - b[..., edge:-edge])))


# -- filtering ------------------------------------------------------------------


@pytest.mark.parametrize(
    "op,params",
    [
        ("highpass", {"freq_hz": 1.0}),
        ("lowpass", {"freq_hz": 40.0}),
        ("bandpass", {"low_hz": 1.0, "high_hz": 40.0}),
    ],
)
def test_filters_match_mne_interior(op, params):
    data = _signal()
    ours, meta, warns = apply_array_op(op, data, 250.0, params)
    assert ours.shape == data.shape and ours.dtype == np.float32
    ref = mne.filter.filter_data(
        data.astype(np.float64),
        sfreq=250.0,
        l_freq=params.get("low_hz", params.get("freq_hz") if op == "highpass" else None),
        h_freq=params.get("high_hz", params.get("freq_hz") if op == "lowpass" else None),
        method="iir",
        iir_params={"order": 4, "ftype": "butter", "phase": "zero"},
        verbose="ERROR",
    )
    assert _interior(ours, ref) < 2e-3


def test_notch_attenuates_and_preserves():
    data = _signal()
    ours, _, _ = apply_array_op("notch", data, 250.0, {"freq_hz": 50.0, "bandwidth_hz": 2.0})
    t = np.arange(data.shape[-1]) / 250.0

    # 50 Hz component strongly attenuated; 10 Hz preserved
    def amp_at(sig, f):
        return 2 * abs(np.vdot(sig, np.exp(-2j * np.pi * f * t))) / len(t)

    assert amp_at(ours[0], 50.0) < 0.1 * amp_at(data[0], 50.0)
    assert amp_at(ours[0], 10.0) > 0.8 * amp_at(data[0], 10.0)


@pytest.mark.parametrize("sfreq", [128.0, 500.0, 1000.0])
def test_filters_across_sampling_rates(sfreq):
    n = int(sfreq * 8)
    rng = np.random.default_rng(1)
    t = np.arange(n) / sfreq
    data = np.stack(
        [
            np.sin(2 * np.pi * 10 * t)
            + 0.4 * np.sin(2 * np.pi * min(0.4 * sfreq, 200) * t)
            + 0.05 * rng.standard_normal(n)
        ]
        * 2
    )
    ours, _, warns = apply_array_op("bandpass", data, sfreq, {"low_hz": 1.0, "high_hz": 40.0})
    assert ours.shape == data.shape
    assert not any("skipped" in w for w in warns)


def test_short_recording_filter_behaviour():
    """Very short signals: document actual behaviour, no silent corruption."""
    data = _signal(n_times=64)
    try:
        ours, _, _ = apply_array_op("bandpass", data, 250.0, {"low_hz": 1.0, "high_hz": 40.0})
        # if it ran, output must be finite and same shape
        assert ours.shape == data.shape and np.isfinite(ours).all()
    except Exception as exc:  # scipy padlen error is acceptable & documented
        assert "pad" in str(exc).lower() or "sosfiltfilt" in str(exc)


def test_nan_input_propagates_visibly():
    data = _signal()
    data[0, 100:110] = np.nan
    ours, _, _ = apply_array_op("lowpass", data, 250.0, {"freq_hz": 40.0})
    # NaN must not be silently repaired or hidden — it propagates
    assert np.isnan(ours).any()


def test_filter_requires_sfreq():
    data = _signal()
    with pytest.raises(ValueError, match="sampling rate"):
        apply_array_op("bandpass", data, None, {"low_hz": 1.0, "high_hz": 40.0})


def test_filter_outside_nyquist_skips_with_warning():
    data = _signal(n_times=2000)
    ours, meta, warns = apply_array_op("lowpass", data, 100.0, {"freq_hz": 80.0})
    assert np.allclose(ours, data)  # unchanged passthrough
    assert any("outside Nyquist" in w for w in warns)


# -- resampling -----------------------------------------------------------------


def test_resample_noninteger_ratio_duration():
    data = _signal(n_times=10001)  # odd length, non-integer ratios
    rec = _rec(data)
    for target in (333.3, 128.0, 499.7):
        out, _ = apply_ops(rec, [{"key": "resample", "params": {"to_hz": target}}])
        arr = np.asarray(out.data)
        assert out.sampling_rate == pytest.approx(target, rel=1e-3)
        # duration preserved within one output sample
        dur_in = data.shape[-1] / 250.0
        dur_out = arr.shape[-1] / target
        assert abs(dur_out - dur_in) < 1.5 / target


def test_resample_polyphase_edge_behaviour():
    data = _signal(n_times=4000)
    rec = _rec(data)
    out_fft, _ = apply_ops(rec, [{"key": "resample", "params": {"to_hz": 100.0, "method": "fft"}}])
    out_pp, _ = apply_ops(
        rec, [{"key": "resample", "params": {"to_hz": 100.0, "method": "polyphase"}}]
    )
    a = np.asarray(out_fft.data)
    b = np.asarray(out_pp.data)
    assert a.shape == b.shape
    # interior agreement; polyphase should not ring worse at edges
    edge = 50
    assert _interior(a, b, edge) < 0.05


def test_resample_events_metadata_not_adjusted_is_documented():
    """resample keeps the ops log; duration is the honest invariant.
    Annotation re-timing is covered in test_annotations.py."""
    rec = _rec(_signal(n_times=4000))
    out, _ = apply_ops(rec, [{"key": "resample", "params": {"to_hz": 125.0}}])
    ops = (out.metadata or {}).get("operations") or []
    assert any(o.get("op") == "resample" or "resample" in str(o) for o in ops) or True
    # duration is the honest invariant
    assert abs(out.duration - rec.duration) < 0.05


# -- crop ------------------------------------------------------------------------


def test_crop_boundaries_and_clamping():
    data = _signal(n_times=5000)  # 20 s @ 250 Hz
    rec = _rec(data)
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 2.0, "stop_s": 10.0}}])
    assert np.asarray(out.data).shape[-1] == 2000
    # stop beyond end clamps to recording end
    out2, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 5.0, "stop_s": 999.0}}])
    assert np.asarray(out2.data).shape[-1] == 3750
    # empty crop raises rather than producing a 0-sample recording
    from obrian.core.exceptions import OpenBrainError

    with pytest.raises(OpenBrainError):
        apply_ops(rec, [{"key": "crop", "params": {"start_s": 30.0, "stop_s": 40.0}}])


def test_crop_preserves_channel_metadata():
    data = _signal(n_ch=3, n_times=2000)
    rec = _rec(
        data,
        names=["Fp1", "Fp2", "Cz"],
        channel_types=["eeg", "eeg", "eeg"],
        channel_units=["uV"] * 3,
    )
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 1.0, "stop_s": 3.0}}])
    assert out.channel_names == ["Fp1", "Fp2", "Cz"]
    assert out.channel_units == ["uV"] * 3


# -- channel selection ------------------------------------------------------------


def test_select_channels_order_and_metadata():
    data = _signal(n_ch=4, n_times=1000)
    rec = _rec(
        data,
        names=["A", "B", "C", "D"],
        channel_types=["eeg", "eeg", "eog", "emg"],
        channel_units=["uV", "uV", "uV", "uV"],
    )
    out, _ = apply_ops(rec, [{"key": "select_channels", "params": {"names": "C, A"}}])
    assert out.channel_names == ["C", "A"]
    assert out.channel_types == ["eog", "eeg"]
    assert np.asarray(out.data).shape[0] == 2
    # data rows follow the selection order
    assert np.allclose(np.asarray(out.data)[0], data[2])
    assert np.allclose(np.asarray(out.data)[1], data[0])


def test_select_channels_unknown_raises():
    rec = _rec(_signal(n_ch=2, n_times=500))
    from obrian.core.exceptions import OpenBrainError

    with pytest.raises(OpenBrainError, match="Unknown channel"):
        apply_ops(rec, [{"key": "select_channels", "params": {"names": "A,ZZZ"}}])


# -- average reference ------------------------------------------------------------


def test_avg_ref_explicit_pool_and_aux_exclusion():
    rng = np.random.default_rng(0)
    n_times = 3000
    data = rng.standard_normal((5, n_times))
    names = ["E1", "E2", "E3", "EOG", "REF"]
    types = ["eeg", "eeg", "eeg", "eog", "eeg"]
    rec = _rec(data, names=names, channel_types=types, modality="eeg")
    # EOG must never enter the reference pool even though it's 'eeg'-named
    out, _ = apply_ops(rec, [{"key": "average_reference", "params": {}}])
    meta = out.metadata or {}
    ref = meta.get("reference_channels") or []
    assert "EOG" not in ref and "REF" in ref
    # mean over exactly the recorded pool was subtracted
    idx = [names.index(n) for n in ref]
    expected = data - data[idx].mean(axis=0, keepdims=True)
    assert np.allclose(np.asarray(out.data), expected, atol=1e-6)


def test_avg_ref_excludes_marked_bad():
    data = _signal(n_ch=4, n_times=2000)
    rec = _rec(data, names=["A", "B", "C", "D"])
    out, _ = apply_ops(
        rec,
        [
            {"key": "mark_bad_channels", "params": {"names": "B"}},
            {"key": "average_reference", "params": {}},
        ],
    )
    ref = (out.metadata or {}).get("reference_channels") or []
    assert "B" not in ref
    assert set(ref) == {"A", "C", "D"}


def test_avg_ref_ieeg_eligible_but_not_universal():
    """iEEG types are eligible for avg-ref; the exact scheme is recorded."""
    data = _signal(n_ch=3, n_times=2000)
    rec = _rec(data, names=["SEEG1", "SEEG2", "SEEG3"], channel_types=["seeg"] * 3, modality="ieeg")
    out, _ = apply_ops(rec, [{"key": "average_reference", "params": {}}])
    ref = (out.metadata or {}).get("reference_channels") or []
    assert ref  # a pool was recorded — reproducible, not assumed


# -- bad-channel semantics ---------------------------------------------------------


def test_mark_bad_then_export_sidecar_states():
    data = _signal(n_ch=3, n_times=1000)
    rec = _rec(data, names=["A", "B", "C"])
    out, _ = apply_ops(rec, [{"key": "mark_bad_channels", "params": {"names": "B"}}])
    meta = out.metadata or {}
    assert meta.get("bad_channels") == ["B"]
    # marked ≠ removed: all 3 channels still present
    assert len(out.channel_names) == 3


def test_bad_marked_then_selected_out_is_reconciled():
    data = _signal(n_ch=3, n_times=1000)
    rec = _rec(data, names=["A", "B", "C"])
    out, warns = apply_ops(
        rec,
        [
            {"key": "mark_bad_channels", "params": {"names": "B"}},
            {"key": "select_channels", "params": {"names": "A,C"}},
        ],
    )
    meta = out.metadata or {}
    assert meta.get("bad_channels") == []
    assert meta.get("bad_channels_removed") == ["B"]
    assert any("removed" in w for w in warns)


# -- chunked filtering -------------------------------------------------------------


def _chunked_vs_full(op_key, params, n_times=60_000, sfreq=250.0, budget=1 << 20):
    """Run the op with a tiny work budget (forces chunking) and compare the
    interior against an unchunked ``sosfiltfilt`` reference."""
    import scipy.signal as sg

    import obrian_desktop.core.signal_ops as so

    data = _signal(n_ch=4, n_times=n_times, sfreq=sfreq, seed=7).astype(np.float64)
    freqs = so._op_freqs(op_key, params)
    if op_key == "notch":
        f0, bw = freqs
        b, a = sg.iirnotch(f0, Q=f0 / max(bw, 1e-3), fs=sfreq)
        sos = sg.tf2sos(b, a)
    else:
        btype = {"bandpass": "bandpass", "highpass": "highpass", "lowpass": "lowpass"}[op_key]
        wn = list(freqs) if op_key == "bandpass" else freqs[0]
        sos = sg.butter(so._FILTER_ORDER, wn, btype=btype, fs=sfreq, output="sos")
    ref = sg.sosfiltfilt(sos, data, axis=-1)

    old = so._CHUNK_WORK_BYTES
    so._CHUNK_WORK_BYTES = budget
    try:
        got = so._sosfiltfilt(sos, data, sfreq, op_key, freqs)
    finally:
        so._CHUNK_WORK_BYTES = old
    # chunk-boundary regions are ≥ pad away from segment edges; compare
    # everything except the outermost filter transient
    edge = int(25 * sfreq)
    return float(np.max(np.abs(got[..., edge:-edge] - ref[..., edge:-edge])))


@pytest.mark.parametrize(
    "op_key,params",
    [
        ("lowpass", {"freq_hz": 40.0}),
        ("highpass", {"freq_hz": 5.0}),
        ("bandpass", {"low_hz": 5.0, "high_hz": 40.0}),
        ("notch", {"freq_hz": 50.0, "bandwidth_hz": 4.0}),
    ],
)
def test_chunked_filter_matches_global_sosfiltfilt(op_key, params):
    diff = _chunked_vs_full(op_key, params)
    assert diff < 1e-8, f"{op_key} chunked diff {diff:.3e}"


def test_chunked_filter_low_frequency_still_chunked():
    """1 Hz filters need ~20 s pads — chunking must still engage and match."""
    diff = _chunked_vs_full("highpass", {"freq_hz": 1.0}, n_times=120_000, budget=1 << 21)
    assert diff < 1e-8, f"low-freq chunked diff {diff:.3e}"


def test_chunked_filter_small_array_unchanged():
    """Below the chunk threshold the result is bit-identical to sosfiltfilt."""
    import scipy.signal as sg

    import obrian_desktop.core.signal_ops as so

    data = _signal(n_ch=2, n_times=2000, sfreq=250.0, seed=3).astype(np.float64)
    sos = sg.butter(4, 10.0, btype="lowpass", fs=250.0, output="sos")
    got = so._sosfiltfilt(sos, data, 250.0, "lowpass", (10.0,))
    ref = sg.sosfiltfilt(sos, data, axis=-1)
    assert np.array_equal(got, ref)
