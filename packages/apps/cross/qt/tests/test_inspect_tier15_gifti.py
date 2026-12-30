"""Scanner/inspect coverage for tier-1.5 formats and GIFTI surfaces."""

import numpy as np
import pytest

from obrian_desktop.core.bids.entities import SUFFIXES, file_suffix
from obrian_desktop.core.inspect import inspect_file

nib = pytest.importorskip("nibabel")


class TestScannerRecognition:
    @pytest.mark.parametrize("suffix", [".cnt", ".mff", ".lay", ".gdf", ".gii"])
    def test_tier15_formats_inspectable(self, suffix):
        assert SUFFIXES[suffix]["inspectable"] is True

    def test_compound_gifti_suffixes_resolve(self):
        assert file_suffix("bold.func.gii") == ".func.gii"
        assert file_suffix("mesh.surf.gii") == ".surf.gii"
        assert file_suffix("atlas.label.gii") == ".label.gii"


def _write_func_gii(path, matrix):
    from nibabel.gifti import GiftiDataArray, GiftiImage

    arrays = [
        GiftiDataArray(matrix[:, t].astype(np.float32), intent="NIFTI_INTENT_TIME_SERIES")
        for t in range(matrix.shape[1])
    ]
    nib.save(GiftiImage(darrays=arrays), str(path))
    return path


class TestGiftiInspection:
    def test_func_gii_reports_vertices_and_frames(self, tmp_path):
        matrix = np.random.default_rng(0).standard_normal((10, 15)).astype(np.float32)
        path = _write_func_gii(tmp_path / "bold.func.gii", matrix)
        rep = inspect_file(path)
        assert rep["ok"] is True
        assert rep["modality"] == "fmri"
        assert rep["n_channels"] == 10
        assert rep["n_samples"] == 15

    def test_geometry_explains_rejection(self, tmp_path):
        from nibabel.gifti import GiftiDataArray, GiftiImage

        coords = GiftiDataArray(np.zeros((5, 3), dtype=np.float32), intent="NIFTI_INTENT_POINTSET")
        tris = GiftiDataArray(np.array([[0, 1, 2]], dtype=np.int32), intent="NIFTI_INTENT_TRIANGLE")
        path = tmp_path / "mesh.surf.gii"
        nib.save(GiftiImage(darrays=[coords, tris]), str(path))
        rep = inspect_file(path)
        assert rep["ok"] is False
        assert "geometry" in rep["error"]

    def test_label_explains_rejection(self, tmp_path):
        from nibabel.gifti import GiftiDataArray, GiftiImage

        labels = GiftiDataArray(np.zeros(8, dtype=np.int32), intent="NIFTI_INTENT_LABEL")
        path = tmp_path / "atlas.label.gii"
        nib.save(GiftiImage(darrays=[labels]), str(path))
        rep = inspect_file(path)
        assert rep["ok"] is False
        assert "label" in rep["error"]

    def test_mff_directory_accepted_as_existing(self, tmp_path):
        # .mff is a directory like .ds — existence must not fail as "not found"
        mff = tmp_path / "rec.mff"
        mff.mkdir()
        rep = inspect_file(mff)
        assert "not found" not in (rep["error"] or "").lower()
