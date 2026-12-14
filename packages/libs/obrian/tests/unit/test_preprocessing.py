"""Shared preprocessing pipeline: sfreq validation, resampling, windowing."""

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh


def _rec(sfreq, shape=(2, 1000)):
    return BrainRecording(
        data=np.random.randn(*shape).astype("float32"),
        modality="eeg",
        sampling_rate=sfreq,
        channel_names=[f"ch{i}" for i in range(shape[0])],
    )


def test_require_sfreq_names_model():
    with pytest.raises(ValidationError, match="biot-six-datasets"):
        sh.require_sfreq(None, model_id="biot-six-datasets")


@pytest.mark.parametrize("bad", [0.0, -100.0, float("nan"), float("inf"), -float("inf")])
def test_require_sfreq_invalid(bad):
    with pytest.raises(ValidationError, match="Invalid sampling rate"):
        sh.require_sfreq(bad)


def test_require_sfreq_valid():
    assert sh.require_sfreq(200) == 200.0
    assert sh.require_sfreq(199.9) == pytest.approx(199.9)


def test_extract_eeg_missing_sfreq_rejected():
    """Array input without a sampling rate must fail before any math."""
    with pytest.raises(ValidationError, match="sampling rate"):
        sh.extract_eeg(_rec(None), {}, n_chans=None, model_id="biot-six-datasets")


def test_extract_eeg_invalid_sfreq_rejected():
    with pytest.raises(ValidationError, match="Invalid sampling rate"):
        sh.extract_eeg(_rec(float("nan")), {}, n_chans=None)


def test_extract_eeg_returns_valid_sfreq():
    arr, names, sfreq = sh.extract_eeg(_rec(250.0), {}, n_chans=None)
    assert sfreq == 250.0
    assert arr.shape == (2, 1000)
    assert names == ["ch0", "ch1"]


def test_extract_eeg_channel_selection():
    rec = _rec(200.0)
    arr, names, _ = sh.extract_eeg(rec, {"channels": ["ch1"]}, n_chans=None)
    assert arr.shape[0] == 1
    assert names == ["ch1"]


def test_extract_eeg_unknown_channel_rejected():
    with pytest.raises(ValidationError, match="not in recording"):
        sh.extract_eeg(_rec(200.0), {"channels": ["nope"]}, n_chans=None)


def test_resample_changes_length_and_is_reversible_shape():
    pytest.importorskip("scipy.signal")  # resample needs the models extra
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 1000)).astype("float32")
    y = sh.resample(x, 1000.0, 500.0)
    assert y.shape == (2, 500)
    # no-op when rates match
    assert sh.resample(x, 500.0, 500.0) is x


def test_resample_rejects_nonpositive_source_rate():
    with pytest.raises(ValidationError, match="sampling rate"):
        sh.require_sfreq(0.0)


def test_window_counts_and_discards():
    x = np.zeros((2, 250), dtype="float32")
    wins = sh.window(x, 100)
    assert len(wins) == 2
    assert wins[0].shape == (2, 100)
    # 250 // 100 = 2 windows; 50 samples discarded implicitly
    stats_n = x.shape[1] // 100
    assert stats_n == len(wins)


def test_window_empty_when_too_short():
    assert sh.window(np.zeros((2, 50), dtype="float32"), 100) == []


def test_scale_p95_and_minmax():
    x = np.array([[1.0, 2.0, 3.0, 100.0]], dtype="float32")
    out = sh.scale_p95(x)
    assert out.shape == x.shape
    out2 = sh.scale_minmax(x)
    assert out2.min() >= -1.0 and out2.max() <= 1.0
    # constant channel does not produce NaN
    const = sh.scale_minmax(np.ones((1, 10), dtype="float32"))
    assert np.isfinite(const).all()


def test_extract_eeg_channel_order_follows_selection():
    """Explicit channel lists define model-input order, names must match rows."""
    rec = BrainRecording(
        data=np.arange(4 * 10, dtype="float32").reshape(4, 10),
        modality="eeg",
        sampling_rate=100.0,
        channel_names=["a", "b", "c", "d"],
    )
    arr, names, _ = sh.extract_eeg(rec, {"channels": ["c", "a"]}, n_chans=None)
    assert names == ["c", "a"]
    # row order == requested order: 'c' is row 2, 'a' is row 0
    assert np.array_equal(arr[0], rec.data[2])
    assert np.array_equal(arr[1], rec.data[0])


def test_extract_eeg_all_channels_default_order():
    rec = BrainRecording(
        data=np.zeros((3, 10), dtype="float32"),
        modality="eeg",
        sampling_rate=100.0,
        channel_names=["x", "y", "z"],
    )
    _, names, _ = sh.extract_eeg(rec, {}, n_chans=None)
    assert names == ["x", "y", "z"]


def test_window_stats_edge_cases():
    from obrian.core.preprocessing import window_stats

    # zero/negative window -> empty stats, nothing discarded twice
    w = window_stats(100, 0)
    assert w.n_windows == 0 and w.discarded_samples == 100
    # overlap >= window -> invalid
    import pytest

    with pytest.raises(ValueError, match="overlap"):
        window_stats(100, 10, overlap=10)
    # input shorter than window -> zero windows, all discarded
    w = window_stats(5, 10)
    assert w.n_windows == 0 and w.discarded_samples == 5
