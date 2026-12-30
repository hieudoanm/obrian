"""Coverage-gap batch 3 — formatting helpers, project archives, annotations ops."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestFormattingHelpers:
    def test_fmt_size(self):
        from obrian_desktop.controllers.recordings.formatting import fmt_size

        assert fmt_size(None) == "—"
        assert fmt_size(512) == "512 B"
        assert fmt_size(2048) == "2.0 KB"
        assert fmt_size(3 * 1024**2) == "3.0 MB"
        assert fmt_size(2 * 1024**4) == "2.0 TB"

    def test_fmt_duration(self):
        from obrian_desktop.controllers.recordings.formatting import fmt_duration

        assert fmt_duration(None) == "—"
        assert fmt_duration(30) == "30.0 s"
        assert fmt_duration(125) == "2m 5s"
        assert fmt_duration(3700) == "1h 1m"

    def test_type_summary_counts(self):
        from obrian_desktop.controllers.recordings.formatting import type_summary

        assert type_summary([]) == "—"
        assert type_summary(["eeg"]) == "eeg"
        assert type_summary(["eeg", "eeg", "meg"]) == "eeg×2, meg"

    def test_cmp_str(self):
        from obrian_desktop.controllers.recordings.formatting import cmp_str

        assert cmp_str(None) == "—"
        assert cmp_str(2.5) == "2.5"
        assert cmp_str("x") == "x"
        assert cmp_str(list(range(100))) == "100 items"
        assert cmp_str([1, 2]) == "[1, 2]"

    def test_jsonable(self):
        from obrian_desktop.controllers.recordings.formatting import jsonable

        assert jsonable([1, 2]) == "[1, 2]"
        assert jsonable({"a": 1}) == '{"a": 1}'
        assert jsonable("plain") == "plain"

    def test_meta_update_keeps_concrete_modality(self):
        from obrian_desktop.controllers.recordings.formatting import meta_update

        out = meta_update({"ok": True, "modality": "unknown", "sfreq": 256.0, "shape": (2, 100)})
        assert "modality" not in out  # unknown never overwrites
        assert out["sfreq"] == 256.0
        assert out["status"] == "ok"
        assert out["metadata"]["shape"] == (2, 100)

    def test_meta_update_error_status(self):
        from obrian_desktop.controllers.recordings.formatting import meta_update

        out = meta_update({"ok": False, "error": "corrupt file"})
        assert out["status"] == "error"
        assert "corrupt" in out["status_detail"]


class TestProjectArchive:
    def _seed_project(self, state, tmp_path):
        rec_file = tmp_path / "rec.npy"
        np.save(rec_file, np.zeros((2, 100)))
        entry = state.add_recording(rec_file, modality="eeg")
        pid = state.create_project("Arch", "archive test")
        state.add_project_item(pid, "recording", entry.id)
        project = state.project(pid)
        items = state.project_items(pid)
        return project, items

    def test_export_inspect_import_roundtrip(self, state, tmp_path):
        from obrian_desktop.core.project_archive import (
            export_archive,
            import_archive,
            inspect_archive,
        )

        project, items = self._seed_project(state, tmp_path)
        outdir = tmp_path / "out"
        outdir.mkdir()
        archive_path, estimate = export_archive(state, project, items, outdir)
        assert archive_path.is_file()
        assert estimate["bytes"] >= 0
        # inspect before import
        info = inspect_archive(archive_path)
        assert info["ok"] is True
        # import into a fresh state
        from obrian_desktop.core.state import DesktopState

        fresh = DesktopState(path=tmp_path / "fresh_home" / "state.json")
        result = import_archive(fresh, archive_path)
        assert isinstance(result, dict)
        names = [p["name"] for p in fresh.projects()]
        assert "Arch" in names

    def test_inspect_rejects_garbage(self, tmp_path):
        from obrian_desktop.core.project_archive import inspect_archive

        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"not a zip")
        out = inspect_archive(bad)
        assert out["ok"] is False

    def test_inspect_rejects_missing_manifest(self, tmp_path):
        from obrian_desktop.core.project_archive import inspect_archive

        z = tmp_path / "nomanifest.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("x.txt", "x")
        out = inspect_archive(z)
        assert out["ok"] is False

    def test_safe_members_blocks_zipslip(self, tmp_path):
        from obrian_desktop.core.project_archive import _safe_members

        z = tmp_path / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("ok.txt", "fine")
            zf.writestr("../escape.txt", "evil")
        with zipfile.ZipFile(z) as zf:
            with pytest.raises(ValueError, match="Unsafe"):
                _safe_members(zf)

    def test_safe_members_blocks_absolute(self, tmp_path):
        from obrian_desktop.core.project_archive import _safe_members

        z = tmp_path / "abs.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("/etc/passwd", "evil")
        with zipfile.ZipFile(z) as zf:
            with pytest.raises(ValueError):
                _safe_members(zf)

    def test_estimate_archive(self, state, tmp_path):
        from obrian_desktop.core.project_archive import estimate_archive

        project, items = self._seed_project(state, tmp_path)
        est = estimate_archive(state, items)
        assert est["bytes"] >= 0
        assert isinstance(est["missing_refs"], list)


class TestAnnotationOps:
    def test_add_update_delete_cycle(self, state, tmp_path):
        f = tmp_path / "r.npy"
        np.save(f, np.zeros((2, 100)))
        entry = state.add_recording(f, modality="eeg")
        assert state.add_annotation("no-such-rec", 0.0, 1.0, "x") is None
        ann = state.add_annotation(entry.id, 0.5, 0.25, "stim")
        assert ann is not None and ann["onset_s"] == 0.5
        anns = state.annotations_for(entry.id)
        assert len(anns) == 1
        updated = state.update_annotation(entry.id, ann["id"], text="stim2")
        assert updated["text"] == "stim2"
        assert state.delete_annotation(entry.id, ann["id"])
        assert state.annotations_for(entry.id) == []

    def test_annotation_export_shape(self, state, tmp_path):
        f = tmp_path / "r.npy"
        np.save(f, np.zeros((2, 100)))
        entry = state.add_recording(f, modality="eeg")
        state.add_annotation(entry.id, 0.5, 0.25, "stim")
        exported = state.annotation_export(entry.id)
        assert isinstance(exported, dict)
