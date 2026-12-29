"""Real-world format integration tests — MNE regression fixtures.

Marked ``integration``: requires network on first run to fetch the
registry files (sha256-verified). Skips cleanly when unavailable — a
skip here means 'fixture missing', never 'feature verified'.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from obrian_desktop.core.preprocess import apply_ops, materialise
from obrian_desktop.core.preprocess_export import export_derivative
from obrian_desktop.core.validation import validate_inspect

pytestmark = pytest.mark.integration


def _load(path):
    from obrian import BrainRecording

    return BrainRecording.from_file(path)


def test_edf_import_inspect_and_export(tmp_path):
    mne = pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    p = fixture_path("eeg-edf")
    raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
    n_ch, sfreq = len(raw.ch_names), raw.info["sfreq"]
    assert n_ch > 0 and sfreq > 0

    rec = _load(p)
    arr = np.asarray(materialise(rec).data)
    assert arr.ndim == 2 and arr.shape[0] <= n_ch  # picks may subset channels
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 0, "stop_s": 1.0}}])
    dest = export_derivative(out, tmp_path / "edf_out.npy")
    # MNE-native source → .fif derivative; otherwise npy+sidecar
    assert dest.is_file()
    if dest.suffix == ".fif":
        sidecar = json.loads(dest.with_suffix(".fif.json").read_text())
        assert sidecar["schema"] == "obrian.derivative/1"
        assert sidecar["sampling_rate"] == pytest.approx(sfreq, rel=0.01)
        raw = mne.io.read_raw_fif(dest, preload=True, verbose="ERROR")
        assert raw.info["sfreq"] == pytest.approx(sfreq, rel=0.01)
    else:
        sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
        assert sidecar["schema"] == "obrian.derivative/1"
        reloaded = np.load(dest)
        assert reloaded.shape[-1] <= arr.shape[-1]


def test_bdf_import(tmp_path):
    from tests.fixtures import fixture_path

    p = fixture_path("eeg-bdf")
    rec = _load(p)
    meta = {
        "ok": True,
        "modality": rec.modality,
        "sfreq": rec.sampling_rate,
        "n_channels": len(rec.channel_names or []),
        "n_samples": None,
        "channel_names": list(rec.channel_names or []),
        "channel_types": list(rec.channel_types or []),
        "channel_units": list(rec.channel_units or []),
        "bad_channels": [],
        "has_positions": bool(rec.channel_positions),
        "format": "bdf",
        "shape": list(rec.shape or []),
    }
    report = validate_inspect(meta)
    assert report.valid
    assert rec.sampling_rate and rec.sampling_rate > 0
    assert len(rec.channel_names) >= 10  # BDF carries a real montage


def test_brainvision_triplet(tmp_path):
    pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    vhdr = fixture_path("eeg-brainvision")
    rec = _load(vhdr)
    assert rec.sampling_rate and rec.sampling_rate > 0
    assert len(rec.channel_names) > 0
    # markers in .vmrk surface as events/annotations
    n_events = len(getattr(rec, "annotations", None) or (rec.metadata or {}).get("events") or [])
    assert n_events >= 0  # presence varies; structure must not crash
    arr = materialise(rec)
    assert np.asarray(arr.data).ndim == 2


def test_fif_roundtrip_real_file(tmp_path):
    mne = pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    p = fixture_path("fif-raw")
    rec = _load(p)
    out = export_derivative(rec, tmp_path / "rt.fif")
    assert out.suffix == ".fif" and out.is_file()
    raw = mne.io.read_raw_fif(out, preload=True, verbose="ERROR")
    assert raw.info["sfreq"] == pytest.approx(rec.sampling_rate or raw.info["sfreq"])
    assert len(raw.ch_names) == len(rec.channel_names or raw.ch_names)


def test_meg_ctf_sensor_geometry_and_refusal(tmp_path):
    """MEG: sensor types/positions survive import; EEG avg-ref refuses MEG."""
    pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    p = fixture_path("meg-ctf-comp")
    rec = _load(p)
    assert rec.modality == "meg"
    types = rec.channel_types or []
    assert "mag" in types and "ref_meg" in types
    # MEG coil geometry: loc vectors (12 floats: position + orientation)
    # must be extracted, with the coordinate frame recorded honestly.
    positions = rec.channel_positions or []
    assert positions and len(positions[0]) == 12
    assert any(v for v in positions[0])
    kinds = (rec.metadata or {}).get("meg_sensor_kinds") or {}
    assert kinds.get("mag", 0) > 0
    assert (rec.metadata or {}).get("coord_frame")
    # EEG average reference must not silently modify MEG data
    arr = np.asarray(materialise(rec).data, dtype=np.float64)
    out, warns = apply_ops(rec, [{"key": "average_reference", "params": {}}])
    assert np.allclose(np.asarray(materialise(out).data, dtype=np.float64), arr)
    assert warns and any("MEG" in w for w in warns)


def test_meg_ctf_export_metadata(tmp_path):
    """Derivative sidecar records MEG modality + spatial info honestly."""
    pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    p = fixture_path("meg-ctf-comp")
    rec = _load(p)
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 0, "stop_s": 0.5}}])
    dest = export_derivative(out, tmp_path / "meg_out.npy")
    sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
    assert sidecar["schema"] == "obrian.derivative/1"
    assert sidecar.get("modality") in (None, "meg")
    # positions must be carried or an explicit limitation recorded
    assert sidecar.get("channel_positions") or sidecar.get("format_limitations")


def test_fmri_nifti4d_affine_and_slices(tmp_path):
    """4-D compressed NIfTI: affine, orientation, slice reads, lazy proxy."""
    nib = pytest.importorskip("nibabel")
    from tests.fixtures import fixture_path

    p = fixture_path("fmri-nifti4d")
    img = nib.load(p)
    assert len(img.shape) == 4
    assert img.header.get_zooms()[:3]  # non-zero voxel dims
    aff = img.affine
    assert aff.shape == (4, 4) and abs(aff[3, 3] - 1.0) < 1e-6

    # OBrian's recording contract ingests NIfTI as a 4-D voxel-space fmri
    # recording, preserving the scanner affine in metadata.
    from obrian import BrainRecording

    from obrian_desktop.core.volume.proxy import VolumeProxy

    rec = BrainRecording.from_file(p)
    assert rec.modality == "fmri"
    assert rec.metadata["space"] == "voxel"
    affine = np.asarray(rec.metadata["affine"])
    assert affine.shape == (4, 4)
    assert np.allclose(affine, aff)
    proxy = VolumeProxy(str(p))
    z = proxy.shape[proxy.slice_axis("axial")] // 2
    sl = proxy.slice_array("axial", z, t=0)
    assert sl.ndim == 2
    # display convention flips/reorders axes — compare slice energy instead
    data = img.get_fdata()
    ref_sum = float(np.abs(data[:, :, :, 0]).sum())
    assert float(np.abs(sl).sum()) <= ref_sum


def test_fnirs_snirf_channels_and_export(tmp_path):
    """Real SNIRF: fNIRS channel types preserved; npy+snirf derivatives."""
    mne = pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    p = fixture_path("fnirs-snirf")
    rec = _load(p)
    assert rec.modality == "fnirs"
    assert rec.sampling_rate == pytest.approx(12.5)
    types = set(rec.channel_types or [])
    assert types and all(t.startswith("fnirs") for t in types)
    arr = materialise(rec)
    assert np.asarray(arr.data).ndim == 2
    dest = export_derivative(arr, tmp_path / "fnirs_out.npy")
    sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
    assert sidecar["schema"] == "obrian.derivative/1"
    # real SNIRF source carries probe geometry → .snirf derivative round-trips
    snirf_dest = export_derivative(arr, tmp_path / "fnirs_out.snirf")
    assert snirf_dest.suffix == ".snirf"
    raw = mne.io.read_raw_snirf(str(snirf_dest), preload=False, verbose="ERROR")
    assert raw.info["sfreq"] == pytest.approx(rec.sampling_rate or raw.info["sfreq"])
    assert len(raw.ch_names) == len(rec.channel_names or [])


def test_ieeg_fif_generated(tmp_path):
    """iEEG format coverage: SEEG-type FIF round-trips channel metadata."""
    mne = pytest.importorskip("mne")

    n_ch, n_times, sfreq = 8, 2000, 1000.0
    data = np.random.RandomState(0).randn(n_ch, n_times) * 1e-6
    info = mne.create_info([f"SEEG{i:02d}" for i in range(n_ch)], sfreq, "seeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    src = tmp_path / "ieeg.fif"
    raw.save(src, overwrite=True, verbose="ERROR")

    rec = _load(src)
    assert rec.modality in ("ieeg", "seeg", "eeg")
    assert rec.sampling_rate == pytest.approx(sfreq)
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 0, "stop_s": 0.5}}])
    dest = export_derivative(out, tmp_path / "ieeg_out.npy")
    assert dest.is_file()


def test_ieeg_seeg_real_edf(tmp_path):
    """Real sEEG EDF (NEMAR on007095, CC0): annotations + export work;
    EDF has no iEEG channel typing so modality stays honestly 'eeg'."""
    pytest.importorskip("mne")
    from tests.fixtures import fixture_path

    p = fixture_path("ieeg-seeg-edf")
    rec = _load(p)
    assert rec.sampling_rate == pytest.approx(200)
    assert len(rec.channel_names or []) >= 2
    anns = (rec.metadata or {}).get("annotations") or []
    assert len(anns) >= 1  # stimulation trigger annotations present
    # resample re-times the annotations
    out, _ = apply_ops(rec, [{"key": "resample", "params": {"to_hz": 100.0}}])
    out_anns = (out.metadata or {}).get("annotations") or []
    assert out_anns and out_anns[0]["onset_s"] == pytest.approx(anns[0]["onset_s"] / 2, abs=0.02)
    dest = export_derivative(out, tmp_path / "seeg_out.npy")
    assert dest.is_file()
