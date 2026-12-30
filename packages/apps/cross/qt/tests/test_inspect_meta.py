"""Metadata-only inspection of NIfTI volumes and GIFTI surface files."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


def _nifti(path, shape=(4, 4, 4, 10), tr=2.0):
    import nibabel as nib

    data = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    zooms = (2.0, 2.0, 2.0, tr)[: len(shape)]
    img.header.set_zooms(zooms)
    nib.save(img, str(path))
    return path


class TestInspectMeta:
    def test_nifti_volume_inspected(self, tmp_path):
        from obrian_desktop.core.inspect.meta import inspect_file

        path = _nifti(tmp_path / "bold.nii.gz")
        meta = inspect_file(path)
        assert meta["ok"] is True
        assert meta["modality"] == "fmri"
        assert meta["sfreq"] == pytest.approx(0.5)
        assert meta["n_samples"] == 10
        assert meta["duration_s"] == pytest.approx(20.0)
        assert meta["shape"] == [4, 4, 4, 10]

    def test_nifti_corrupt_loud(self, tmp_path):
        from obrian_desktop.core.inspect.meta import inspect_file

        bad = tmp_path / "broken.nii.gz"
        bad.write_bytes(b"definitely not a nifti")
        meta = inspect_file(bad)
        assert not meta["ok"]
        assert "Cannot read" in meta["error"]

    def test_nifti_3d_no_timepoints(self, tmp_path):
        from obrian_desktop.core.inspect.meta import inspect_file

        path = _nifti(tmp_path / "anat.nii.gz", shape=(4, 4, 4))
        meta = inspect_file(path)
        assert meta["ok"] is True
        assert meta["n_samples"] == 1

    def test_gifti_series_inspected(self, tmp_path):
        import nibabel as nib
        from nibabel.gifti import GiftiDataArray, GiftiImage

        from obrian_desktop.core.inspect.meta import inspect_file

        img = GiftiImage()
        for _ in range(5):
            arr = GiftiDataArray(data=np.zeros(20, dtype=np.float32), intent="NIFTI_INTENT_NORMAL")
            arr.intent = 0
            img.add_gifti_data_array(arr)
        path = tmp_path / "series.func.gii"
        nib.save(img, str(path))
        meta = inspect_file(path)
        assert meta["ok"] is True
        assert meta["n_samples"] == 5
        assert meta["n_channels"] == 20
        assert meta["sfreq"] is None

    def test_gifti_geometry_rejected_loudly(self, tmp_path):
        import nibabel as nib
        from nibabel.gifti import GiftiImage

        from obrian_desktop.core.inspect.meta import inspect_file

        # build a mesh: coords intent 1008, triangles intent 1009
        img = GiftiImage()
        from nibabel.gifti import GiftiDataArray

        coords = GiftiDataArray(data=np.zeros((4, 3), dtype=np.float32), intent=1008)
        tris = GiftiDataArray(data=np.zeros((2, 3), dtype=np.int32), intent=1009)
        img.add_gifti_data_array(coords)
        img.add_gifti_data_array(tris)
        path = tmp_path / "mesh.surf.gii"
        nib.save(img, str(path))
        meta = inspect_file(path)
        assert not meta["ok"]
        assert "geometry" in meta["error"]

    def test_gifti_label_rejected(self, tmp_path):
        import nibabel as nib
        from nibabel.gifti import GiftiDataArray, GiftiImage

        from obrian_desktop.core.inspect.meta import inspect_file

        img = GiftiImage()
        arr = GiftiDataArray(data=np.zeros(10, dtype=np.int32), intent=1002)
        img.add_gifti_data_array(arr)
        path = tmp_path / "atlas.label.gii"
        nib.save(img, str(path))
        meta = inspect_file(path)
        assert not meta["ok"]
        assert "label" in meta["error"].lower()

    def test_gifti_single_frame_rejected(self, tmp_path):
        import nibabel as nib
        from nibabel.gifti import GiftiDataArray, GiftiImage

        from obrian_desktop.core.inspect.meta import inspect_file

        img = GiftiImage()
        arr = GiftiDataArray(data=np.zeros(10, dtype=np.float32), intent=0)
        img.add_gifti_data_array(arr)
        path = tmp_path / "map.func.gii"
        nib.save(img, str(path))
        meta = inspect_file(path)
        assert not meta["ok"]
        assert "Single spatial map" in meta["error"]
