"""NIfTI/CIFTI ingestion + parcellation — synthetic data only, no downloads."""

from pathlib import Path

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording
from obrian.data.parcellate import SCHEMES, list_schemes, parcellate_recording

nib = pytest.importorskip("nibabel")


def _write_nii(path: Path, arr: np.ndarray, affine: np.ndarray, tr: float = 2.0) -> Path:
    img = nib.Nifti1Image(arr.astype(np.float32), affine)
    zooms = (2.0, 2.0, 2.0, tr) if arr.ndim == 4 else (2.0, 2.0, 2.0)
    img.header.set_zooms(zooms)
    nib.save(img, str(path))
    return path


AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])


class TestNiftiLoader:
    def test_4d_volume_loads_with_spatial_metadata(self, tmp_path):
        arr = np.random.default_rng(0).standard_normal((6, 7, 8, 12)).astype(np.float32)
        path = _write_nii(tmp_path / "bold.nii.gz", arr, AFFINE, tr=2.0)
        rec = load_recording(path)
        assert rec.modality == "fmri"
        assert rec.source_format == "nifti"
        assert np.asarray(rec.data).shape == (6, 7, 8, 12)
        assert rec.metadata["affine"] == AFFINE.tolist()
        assert rec.metadata["tr_seconds"] == 2.0
        assert rec.sampling_rate == pytest.approx(0.5)
        assert rec.metadata["n_frames"] == 12

    def test_plain_nii_extension(self, tmp_path):
        arr = np.zeros((4, 4, 4, 3), dtype=np.float32)
        path = _write_nii(tmp_path / "vol.nii", arr, AFFINE)
        rec = load_recording(path)
        assert np.asarray(rec.data).shape == (4, 4, 4, 3)

    def test_3d_volume_gets_singleton_time(self, tmp_path):
        arr = np.zeros((4, 4, 4), dtype=np.float32)
        path = _write_nii(tmp_path / "structural.nii.gz", arr, AFFINE)
        rec = load_recording(path)
        assert np.asarray(rec.data).shape == (4, 4, 4, 1)

    def test_non_fmri_modality_rejected(self, tmp_path):
        arr = np.zeros((4, 4, 4, 2), dtype=np.float32)
        path = _write_nii(tmp_path / "bold.nii.gz", arr, AFFINE)
        with pytest.raises(ValidationError, match="fmri"):
            load_recording(path, modality="eeg")


class TestParcellation:
    def _toy_atlas(self, labels_arr):
        return nib.Nifti1Image(labels_arr.astype(np.int32), AFFINE)

    def test_mean_signal_per_label(self):
        nilearn = pytest.importorskip("nilearn")  # noqa: F841
        # 4x4x4 volume: labels 1 and 2 partition the volume
        rng = np.random.default_rng(1)
        vol = rng.standard_normal((4, 4, 4, 5)).astype(np.float32)
        labels = np.zeros((4, 4, 4), dtype=np.int32)
        labels[:2] = 1
        labels[2:] = 2
        # recording built directly — the file round-trip is covered by the loader tests
        from obrian.data.recording import BrainRecording

        rec = BrainRecording(
            data=vol,
            modality="fmri",
            sampling_rate=0.5,
            metadata={"affine": AFFINE.tolist(), "space": "voxel"},
        )
        out = parcellate_recording(rec, "schaefer400", atlas_img=self._toy_atlas(labels))
        ts = np.asarray(out.data)
        assert ts.shape == (2, 5)
        # label means match direct computation
        for t in range(5):
            assert ts[0, t] == pytest.approx(vol[:2, :, :, t].mean(), rel=1e-5)
            assert ts[1, t] == pytest.approx(vol[2:, :, :, t].mean(), rel=1e-5)
        assert out.metadata["parcellation"] == "schaefer400"
        assert out.metadata["space"] == "parcellated"
        assert out.channel_names == ["schaefer400_roi0", "schaefer400_roi1"]
        assert out.sampling_rate == rec.sampling_rate

    def test_unknown_scheme_rejected(self):
        rec = _voxel_rec()
        with pytest.raises(ValidationError, match="unknown parcellation scheme"):
            parcellate_recording(rec, "nosuchatlas")

    def test_known_but_unsupported_scheme_explained(self):
        rec = _voxel_rec()
        with pytest.raises(ValidationError, match="not supported"):
            parcellate_recording(rec, "a424")

    def test_missing_affine_rejected(self):
        from obrian.data.recording import BrainRecording

        rec = BrainRecording(data=np.zeros((4, 4, 4, 3), dtype=np.float32), modality="fmri")
        with pytest.raises(ValidationError, match="affine"):
            parcellate_recording(rec, "schaefer400")

    def test_already_parcellated_rejected(self):
        from obrian.data.recording import BrainRecording

        rec = BrainRecording(
            data=np.zeros((400, 20), dtype=np.float32),
            modality="fmri",
            metadata={"affine": AFFINE.tolist()},
        )
        with pytest.raises(ValidationError, match="4-D"):
            parcellate_recording(rec, "schaefer400")

    def test_non_fmri_rejected(self):
        from obrian.data.recording import BrainRecording

        rec = BrainRecording(data=np.zeros((4, 4, 4, 3), dtype=np.float32), modality="eeg")
        with pytest.raises(ValidationError, match="fmri"):
            parcellate_recording(rec, "schaefer400")


def _voxel_rec():
    from obrian.data.recording import BrainRecording

    return BrainRecording(
        data=np.zeros((4, 4, 4, 3), dtype=np.float32),
        modality="fmri",
        metadata={"affine": AFFINE.tolist(), "space": "voxel"},
    )


class _StubBrainModel:
    def __init__(self, structure, size):
        self.structure = structure
        self.size = size


class _StubAxis:
    def __init__(self, structs=None, step=None):
        self._structs = structs or []
        self.step = step

    def iter_structures(self):
        for s in self._structs:
            yield slice(None), s


class _StubHeader:
    def __init__(self, structs, step_ms):
        self._bm = _StubAxis(structs)
        self._series = _StubAxis(step=step_ms)

    def get_axis(self, i):
        return self._series if i == 0 else self._bm


class TestCiftiLoader:
    """CIFTI dense-series parsing via a stub Cifti2Image (nibabel's real
    BrainModelAxis construction is version-fiddly; what matters is OUR
    transpose/TR/structure logic against the interface contract)."""

    def _write_stub(self, tmp_path, monkeypatch, data, structs, step_ms):

        class StubImg:
            ndim = 2
            dataobj = data

            def __init__(self):
                self.header = _StubHeader(structs, step_ms)

        def fake_load(_path):
            return StubImg()

        monkeypatch.setattr(nib, "load", fake_load)
        monkeypatch.setattr(nib, "Cifti2Image", StubImg)
        path = tmp_path / "series.dtseries.nii"
        path.write_bytes(b"")
        return path

    def test_dense_series_transpose_and_tr(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((7, 5)).astype(np.float32)  # (T, grayordinates)
        structs = [
            _StubBrainModel("CIFTI_STRUCTURE_CORTEX_LEFT", 2),
            _StubBrainModel("CIFTI_STRUCTURE_CORTEX_RIGHT", 3),
        ]
        path = self._write_stub(tmp_path, monkeypatch, data, structs, 2000.0)
        rec = load_recording(path)
        arr = np.asarray(rec.data)
        assert arr.shape == (5, 7)  # (grayordinates, T)
        assert np.allclose(arr, data.T)
        assert rec.metadata["tr_seconds"] == 2.0  # ms converted to seconds
        assert rec.sampling_rate == pytest.approx(0.5)
        assert rec.metadata["cifti_structures"] == {"cortex_left": 2, "cortex_right": 3}
        assert rec.metadata["n_grayordinates"] == 5
        assert rec.source_format == "cifti"

    def test_channel_names_are_structure_labels(self, tmp_path, monkeypatch):
        data = np.zeros((4, 3), dtype=np.float32)
        structs = [_StubBrainModel("CIFTI_STRUCTURE_ACCUMBENS_LEFT", 3)]
        path = self._write_stub(tmp_path, monkeypatch, data, structs, 1000.0)
        rec = load_recording(path)
        assert rec.channel_names == ["CIFTI_STRUCTURE_ACCUMBENS_LEFT"] * 3

    def test_non_fmri_rejected(self, tmp_path, monkeypatch):
        data = np.zeros((4, 3), dtype=np.float32)
        path = self._write_stub(tmp_path, monkeypatch, data, [], 1000.0)
        with pytest.raises(ValidationError, match="fmri"):
            load_recording(path, modality="meg")


class TestSchemeRegistry:
    def test_schemes_listed(self):
        assert list_schemes() == ["schaefer100", "schaefer1000", "schaefer400"]

    def test_scheme_roi_counts(self):
        assert SCHEMES["schaefer400"].n_rois == 400
        assert SCHEMES["schaefer100"].n_rois == 100
