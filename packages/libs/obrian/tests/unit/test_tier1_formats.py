"""Tier-1 format ingestion: EEGLAB .set, CIFTI .ptseries.nii, MEG routing.

Synthetic data only — EEGLAB files are written with scipy.io.savemat,
CIFTI parcellated series are constructed with nibabel.cifti2.
"""

from pathlib import Path

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording


def _write_eeglab(path: Path, data: np.ndarray, srate: float, names: list[str]) -> Path:
    """Write a minimal continuous EEGLAB .set (MATLAB v5) mne can read."""
    scipy = pytest.importorskip("scipy.io")
    cl = np.zeros((1, len(names)), dtype=[("labels", "O")])
    for i, name in enumerate(names):
        cl["labels"][0, i] = np.array([name])
    eeg = {
        "data": data,
        "srate": srate,
        "nbchan": data.shape[0],
        "pnts": data.shape[1],
        "trials": 1,
        "xmin": 0.0,
        "xmax": (data.shape[1] - 1) / srate,
        "chanlocs": cl,
        "setname": "synthetic",
        "event": np.array([]),
    }
    scipy.savemat(str(path), {"EEG": eeg}, format="5", oned_as="column")
    return path


def _has_mne() -> bool:
    try:
        import mne  # noqa: F401

        return True
    except ImportError:
        return False


needs_mne = pytest.mark.skipif(not _has_mne(), reason="requires mne (models extra)")


@needs_mne
class TestEeglabIngestion:
    def test_set_loads_as_eeg_with_channels_and_rate(self, tmp_path):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((4, 1000)) * 1e-5
        names = ["Fp1", "Fp2", "F3", "F4"]
        path = _write_eeglab(tmp_path / "rec.set", data, 250.0, names)
        rec = load_recording(path)
        assert rec.modality == "eeg"
        assert rec.source_format == "set"
        assert rec.sampling_rate == pytest.approx(250.0)
        assert rec.channel_names == names
        # file-backed contract: adapters re-read through mne themselves
        assert rec.source_path == path

    def test_garbage_set_fails_loudly(self, tmp_path):
        path = tmp_path / "broken.set"
        path.write_bytes(b"not a matlab file at all")
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)


@needs_mne
class TestMegFormatRouting:
    """CTF/KIT files can't be synthesized without real scanner headers —
    these tests pin the routing and the honest failure paths."""

    def test_ctf_ds_directory_routes_to_mne(self, tmp_path):
        ds = tmp_path / "recording.ds"
        ds.mkdir()  # a CTF dataset is a directory
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(ds)

    def test_kit_sqd_routes_to_mne(self, tmp_path):
        path = tmp_path / "rec.sqd"
        path.write_bytes(b"\x00" * 64)
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)

    def test_kit_con_routes_to_mne(self, tmp_path):
        path = tmp_path / "rec.con"
        path.write_bytes(b"\x00" * 64)
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)


nib = pytest.importorskip("nibabel")


def _write_ptseries(path: Path, matrix: np.ndarray, names: list[str], step_ms: float) -> Path:
    import nibabel.cifti2 as c2

    n_t, n_p = matrix.shape
    series = c2.SeriesAxis(start=0.0, step=step_ms, size=n_t)
    voxels = tuple(np.array([[i % 10, 0, 0]], dtype=np.int64) for i in range(n_p))
    vertices = [{} for _ in range(n_p)]
    parcels = c2.ParcelsAxis(
        names,
        voxels,
        vertices,
        affine=np.eye(4),
        volume_shape=(10, 10, 10),
        nvertices={},
    )
    img = c2.Cifti2Image(matrix.astype(np.float32), header=(series, parcels))
    nib.save(img, str(path))
    return path


class TestPtseriesIngestion:
    def test_parcel_series_transposed_with_names_and_tr(self, tmp_path):
        rng = np.random.default_rng(0)
        matrix = rng.standard_normal((50, 7)).astype(np.float32)  # (T, parcels)
        names = [f"roi{i}" for i in range(7)]
        path = _write_ptseries(tmp_path / "bold.ptseries.nii", matrix, names, 800.0)
        rec = load_recording(path)
        arr = np.asarray(rec.data)
        assert arr.shape == (7, 50)  # (parcels, T)
        assert np.allclose(arr, matrix.T)
        assert rec.channel_names == names
        assert rec.modality == "fmri"
        assert rec.source_format == "cifti-ptseries"
        assert rec.metadata["space"] == "parcels"
        assert rec.metadata["tr_seconds"] == pytest.approx(0.8)
        assert rec.sampling_rate == pytest.approx(1.25)
        assert rec.metadata["n_parcels"] == 7

    def test_non_fmri_modality_rejected(self, tmp_path):
        matrix = np.zeros((10, 3), dtype=np.float32)
        path = _write_ptseries(tmp_path / "x.ptseries.nii", matrix, ["a", "b", "c"], 800.0)
        with pytest.raises(ValidationError, match="fmri"):
            load_recording(path, modality="eeg")

    def test_dscalar_still_rejected_with_reason(self, tmp_path):
        path = tmp_path / "stat.dscalar.nii"
        path.write_bytes(b"\x00" * 16)
        with pytest.raises(ValidationError, match="dense scalar"):
            load_recording(path)

    def test_dlabel_rejected_with_reason(self, tmp_path):
        path = tmp_path / "atlas.dlabel.nii"
        path.write_bytes(b"\x00" * 16)
        with pytest.raises(ValidationError, match="dense label"):
            load_recording(path)
