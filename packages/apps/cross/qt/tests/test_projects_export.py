"""Projects export slots — manifest, archive roundtrip, import error paths."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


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
