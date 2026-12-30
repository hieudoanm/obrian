"""Coverage-gap batch 4 — inspect meta, projects export slots, bundles."""

from __future__ import annotations

import json
import zipfile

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


class TestProjectsExportSlots:
    def _ctrl(self, ctx, state):
        from obrian_desktop.controllers.projects.export import ExportMixin

        emitted = []

        class Sig:
            def emit(self, *a):
                emitted.append(a)

        class Ctrl(ExportMixin):
            def __init__(self):
                self.ctx = ctx
                self._selected = None
                self._items = []
                self.errorOccurred = Sig()
                self.projectExported = Sig()
                self.refresh_called = False

            def refresh(self):
                self.refresh_called = True

        return Ctrl(), emitted

    def test_export_project_writes_manifest(self, ctx, state, tmp_path):
        ctrl, emitted = self._ctrl(ctx, state)
        pid = state.create_project("Expo")
        ctrl._selected = pid
        ctrl._items = []
        ctrl.exportProject(str(tmp_path))
        exports = [e for e in emitted if str(e[0]).endswith(".json")]
        assert exports, emitted
        manifest = json.loads(open(exports[0][0]).read())
        assert manifest["name"] == "Expo"

    def test_export_noop_without_selection(self, ctx, state, tmp_path):
        ctrl, emitted = self._ctrl(ctx, state)
        ctrl.exportProject(str(tmp_path))
        ctrl.exportProjectArchive(str(tmp_path), False)
        ctrl.importProjectArchive("")
        assert emitted == []

    def test_export_unknown_project_errors(self, ctx, state, tmp_path):
        ctrl, emitted = self._ctrl(ctx, state)
        ctrl._selected = "no-such-project"
        ctrl.exportProject(str(tmp_path))
        assert any("not found" in str(e[0]) for e in emitted)

    def test_export_archive_roundtrip(self, ctx, state, tmp_path):
        ctrl, emitted = self._ctrl(ctx, state)
        f = tmp_path / "r.npy"
        np.save(f, np.zeros((2, 50)))
        entry = state.add_recording(f, modality="eeg")
        pid = state.create_project("ZipMe")
        state.add_project_item(pid, "recording", entry.id)
        ctrl._selected = pid
        ctrl._items = [
            {
                "kind": "recording",
                "ref_id": entry.id,
                "name": "r.npy",
                "exists": True,
                "path": str(f),
            }
        ]
        ctrl.exportProjectArchive(str(tmp_path / "out"), True)
        out = [e for e in emitted if ".zip" in str(e[0])]
        assert out, emitted
        zpath = str(out[0][0]).split(" ")[0]
        assert zipfile.is_zipfile(zpath)

    def test_import_archive_refreshes(self, ctx, state, tmp_path):
        ctrl, emitted = self._ctrl(ctx, state)
        # build a real archive first via the export path
        pid = state.create_project("RoundTrip")
        ctrl._selected = pid
        ctrl._items = []
        outdir = tmp_path / "out"
        outdir.mkdir()
        ctrl.exportProjectArchive(str(outdir), False)
        emitted.clear()
        zfiles = list(outdir.glob("*.zip"))
        assert zfiles
        ctrl.importProjectArchive(str(zfiles[0]))
        assert ctrl.refresh_called
        assert any("Imported" in str(e[0]) for e in emitted)

    def test_import_garbage_errors(self, ctx, state, tmp_path):
        ctrl, emitted = self._ctrl(ctx, state)
        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"junk")
        ctrl.importProjectArchive(str(bad))
        assert any("Import failed" in str(e[0]) for e in emitted)


class TestBundleFigures:
    def test_benchmark_figures_empty(self):
        from obrian_desktop.core.bundles import benchmark_figures

        result = type("R", (), {"output": {}})()
        assert benchmark_figures(result) == []

    def test_load_bundle_missing_keys(self, tmp_path):
        from obrian_desktop.core.bundles import load_bundle

        z = tmp_path / "bad.obrian"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("whatever.txt", "x")
        with pytest.raises(Exception, match="Invalid"):
            load_bundle(z)
