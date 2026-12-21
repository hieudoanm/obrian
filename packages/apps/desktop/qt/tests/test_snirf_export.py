"""SNIRF derivative export — spec-shaped HDF5 + MNE round-trip."""

from __future__ import annotations

import json

import numpy as np
import pytest
from obrian import BrainRecording

from obrian_desktop.core.preprocess_export import export_derivative
from obrian_desktop.core.snirf_export import can_export_snirf, export_snirf


def _fnirs_rec(n_src: int = 3, n_det: int = 3, n_times: int = 200, sfreq: float = 10.0):
    names, pos = [], []
    for s in range(1, n_src + 1):
        for d in range(1, n_det + 1):
            for w in (760.0, 850.0):
                names.append(f"S{s}_D{d} {int(w)}")
                pos.append(
                    [
                        s * 0.03,
                        0.0,
                        0.0,
                        d * 0.03,
                        0.01,
                        0.0,
                        (s + d) * 0.015,
                        0.005,
                        0.0,
                        w,
                        np.nan,
                        np.nan,
                    ]
                )
    data = np.random.default_rng(0).standard_normal((len(names), n_times)).astype("float32")
    return BrainRecording.from_array(
        data,
        modality="fnirs",
        sampling_rate=sfreq,
        channel_names=names,
        channel_types=["fnirs_cw_amplitude"] * len(names),
        channel_positions=pos,
        units="V",
        metadata={
            "annotations": [{"onset_s": 1.0, "duration_s": 2.0, "description": "task"}],
            "coord_frame": 4,
        },
    )


def test_can_export_snirf_requires_probe_geometry():
    rec = _fnirs_rec()
    assert can_export_snirf(rec)
    # no positions → cannot invent geometry
    bare = BrainRecording.from_array(
        np.zeros((4, 100), dtype="float32"),
        modality="fnirs",
        sampling_rate=10.0,
        channel_names=[f"S{i}_D{i} 760" for i in range(1, 5)],
        channel_types=["fnirs_cw_amplitude"] * 4,
    )
    assert not can_export_snirf(bare)
    # non-fnirs refused
    eeg = BrainRecording.from_array(
        np.zeros((2, 100), dtype="float32"), modality="eeg", sampling_rate=100.0
    )
    assert not can_export_snirf(eeg)


def test_export_snirf_roundtrip_mne(tmp_path):
    mne = pytest.importorskip("mne")
    rec = _fnirs_rec()
    dest = export_snirf(rec, tmp_path / "out.snirf")
    assert dest.suffix == ".snirf" and dest.is_file()
    sidecar = json.loads(dest.with_suffix(".snirf.json").read_text())
    assert sidecar["schema"] == "obrian.derivative/1"
    assert sidecar["format"] == "snirf"

    raw = mne.io.read_raw_snirf(str(dest), preload=True, verbose="ERROR")
    assert raw.info["sfreq"] == pytest.approx(10.0)
    assert len(raw.ch_names) == len(rec.channel_names)
    assert raw.ch_names[:3] == rec.channel_names[:3]
    assert set(raw.get_channel_types()) == {"fnirs_cw_amplitude"}
    assert np.allclose(raw.get_data(), np.asarray(rec.data), atol=1e-6)
    assert len(raw.annotations) == 1
    assert raw.annotations[0]["description"] == "task"
    # probe geometry survived
    assert len(raw.info["dig"]) >= 2 * 3  # sources + detectors


def test_export_snirf_refuses_missing_geometry(tmp_path):
    bare = BrainRecording.from_array(
        np.zeros((4, 100), dtype="float32"),
        modality="fnirs",
        sampling_rate=10.0,
        channel_names=[f"S{i}_D{i} 760" for i in range(1, 5)],
        channel_types=["fnirs_cw_amplitude"] * 4,
    )
    with pytest.raises(ValueError, match="SNIRF"):
        export_snirf(bare, tmp_path / "x.snirf")


def test_export_derivative_dispatches_snirf_suffix(tmp_path):
    rec = _fnirs_rec()
    dest = export_derivative(rec, tmp_path / "d.snirf")
    assert dest.suffix == ".snirf"
    # .npy destination keeps the lightweight path even for fNIRS
    dest2 = export_derivative(rec, tmp_path / "d.npy")
    assert dest2.suffix == ".npy"
    assert dest2.with_suffix(".npy.json").is_file()
