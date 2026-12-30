"""Tier-1.5 (cnt/mff/lay/gdf routing) and Tier-3 GIFTI ingestion.

Neuroscan/EGI/Persyst/GDF files can't be synthesized without real scanner
headers — routing tests pin loud failure. GIFTI files round-trip through
nibabel, so those tests use real files.
"""

import numpy as np
import pytest

from obrian.core.exceptions import ValidationError
from obrian.data.formats import load_recording


def _has_mne() -> bool:
    try:
        import mne  # noqa: F401

        return True
    except ImportError:
        return False


needs_mne = pytest.mark.skipif(not _has_mne(), reason="requires mne (models extra)")


@needs_mne
class TestTier15Routing:
    @pytest.mark.parametrize("ext", [".cnt", ".mff", ".lay", ".gdf"])
    def test_garbage_files_fail_loudly(self, tmp_path, ext):
        path = tmp_path / f"rec{ext}"
        path.write_bytes(b"\x00" * 64)
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)

    def test_tier15_formats_in_mne_dispatch(self):
        # the file-backed contract relies on adapters re-reading through
        # mne.io.read_raw — pin that every wired tier-1.5 extension is in
        # the dispatch table, so an mne regression surfaces here
        import inspect

        import mne.io

        mod = inspect.getmodule(mne.io.read_raw)
        readers = mod._get_readers()  # noqa: SLF001
        for ext in (".cnt", ".mff", ".lay", ".gdf"):
            assert ext in readers, f"{ext} dropped from mne auto-dispatch"

    def test_dat_not_registered(self, tmp_path):
        # plain .dat is far too generic to claim as Persyst — users pass
        # the .lay header and the .dat rides alongside
        path = tmp_path / "rec.dat"
        path.write_bytes(b"\x00" * 64)
        with pytest.raises(ValidationError, match="Unsupported file format"):
            load_recording(path)


nib = pytest.importorskip("nibabel")


def _write_func_gii(path, matrix: np.ndarray):
    """Write a surface series: one (n_vertices,) array per timepoint."""
    from nibabel.gifti import GiftiDataArray, GiftiImage

    n_vertices, n_t = matrix.shape
    arrays = [
        GiftiDataArray(matrix[:, t].astype(np.float32), intent="NIFTI_INTENT_TIME_SERIES")
        for t in range(n_t)
    ]
    nib.save(GiftiImage(darrays=arrays), str(path))
    return path


class TestGiftiIngestion:
    def test_func_gii_loads_as_vertex_series(self, tmp_path):
        rng = np.random.default_rng(0)
        matrix = rng.standard_normal((8, 20)).astype(np.float32)  # (vertices, T)
        path = _write_func_gii(tmp_path / "bold.func.gii", matrix)
        rec = load_recording(path)
        arr = np.asarray(rec.data)
        assert arr.shape == (8, 20)
        assert np.allclose(arr, matrix)
        assert rec.modality == "fmri"
        assert rec.source_format == "gifti"
        assert rec.sampling_rate is None  # GIFTI carries no TR — never guessed
        assert rec.metadata["space"] == "surface"
        assert rec.metadata["n_vertices"] == 8

    def test_geometry_rejected_with_explanation(self, tmp_path):
        from nibabel.gifti import GiftiDataArray, GiftiImage

        coords = GiftiDataArray(np.zeros((5, 3), dtype=np.float32), intent="NIFTI_INTENT_POINTSET")
        tris = GiftiDataArray(np.array([[0, 1, 2]], dtype=np.int32), intent="NIFTI_INTENT_TRIANGLE")
        path = tmp_path / "mesh.surf.gii"
        nib.save(GiftiImage(darrays=[coords, tris]), str(path))
        with pytest.raises(ValidationError, match="geometry"):
            load_recording(path)

    def test_label_rejected_with_explanation(self, tmp_path):
        from nibabel.gifti import GiftiDataArray, GiftiImage

        labels = GiftiDataArray(np.zeros(10, dtype=np.int32), intent="NIFTI_INTENT_LABEL")
        path = tmp_path / "atlas.label.gii"
        nib.save(GiftiImage(darrays=[labels]), str(path))
        with pytest.raises(ValidationError, match="parcellation"):
            load_recording(path)

    def test_single_map_rejected(self, tmp_path):
        from nibabel.gifti import GiftiDataArray, GiftiImage

        one = GiftiDataArray(np.zeros(10, dtype=np.float32), intent="NIFTI_INTENT_SHAPE")
        path = tmp_path / "stat.shape.gii"
        nib.save(GiftiImage(darrays=[one]), str(path))
        with pytest.raises(ValidationError, match="single spatial map"):
            load_recording(path)

    def test_non_fmri_modality_rejected(self, tmp_path):
        matrix = np.zeros((4, 5), dtype=np.float32)
        path = _write_func_gii(tmp_path / "x.func.gii", matrix)
        with pytest.raises(ValidationError, match="fmri"):
            load_recording(path, modality="eeg")

    def test_garbage_gii_fails_loudly(self, tmp_path):
        path = tmp_path / "broken.func.gii"
        path.write_bytes(b"not xml at all")
        with pytest.raises(ValidationError, match="Cannot read"):
            load_recording(path)
