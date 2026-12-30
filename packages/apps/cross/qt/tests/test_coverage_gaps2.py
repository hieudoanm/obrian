"""Coverage-gap batch 2 — project item resolution, recordings exporter,
formatting helpers."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("obrian_home")


class TestResolveRow:
    """The pure static resolution logic of projects/items.py."""

    def _resolve(self, kind, ref, recs=None, dss=None, runs=None, pipes=None):
        from obrian_desktop.controllers.projects.items import ItemsMixin

        return ItemsMixin._resolve_row(
            {"kind": kind, "ref_id": ref},
            recs or {},
            dss or {},
            runs or {},
            pipes or {},
        )

    def test_pipeline_present_and_removed(self):
        pipes = {"p1": {"name": "clean", "ops": [{"op": "a"}, {"op": "b"}]}}
        out = self._resolve("pipeline", "p1", pipes=pipes)
        assert out["name"] == "clean"
        assert "2 ops" in out["subtitle"]
        assert out["exists"] is True
        out = self._resolve("pipeline", "gone", pipes=pipes)
        assert out["exists"] is False
        assert "removed" in out["subtitle"]

    def test_result_bundle_paths(self, tmp_path):
        bundle = tmp_path / "result.obrian"
        bundle.write_bytes(b"x")
        out = self._resolve("result", str(bundle))
        assert out["exists"] is True
        assert out["path"] == str(bundle)
        out = self._resolve("result", str(tmp_path / "missing.obrian"))
        assert out["exists"] is False
        assert "missing" in out["subtitle"]

    def test_recording_resolution_details(self):
        rec = SimpleNamespace(
            modality="eeg",
            format="npy",
            sfreq=256.0,
            duration_s=2.5,
            name="r.npy",
            path="/x/r.npy",
            exists=True,
        )
        out = self._resolve("recording", "r1", recs={"r1": rec})
        assert out["name"] == "r.npy"
        assert "256 Hz" in out["subtitle"]
        assert "2.5 s" in out["subtitle"]
        assert out["exists"] is True
        out = self._resolve("recording", "gone", recs={"r1": rec})
        assert out["exists"] is False

    def test_dataset_resolution(self):
        ds = SimpleNamespace(name="cohort", root="/bids")
        out = self._resolve("dataset", "d1", dss={"d1": ds})
        assert out["name"] == "cohort"
        assert out["exists"] is True
        out = self._resolve("dataset", "gone", dss={"d1": ds})
        assert out["exists"] is False

    def test_benchmark_run_resolution(self):
        run = {"id": "b1", "label": "sweep", "created_at": time.time()}
        out = self._resolve("benchmark_run", "b1", runs={"b1": run})
        assert out["name"] == "sweep"
        assert out["exists"] is True
        out = self._resolve("benchmark_run", "gone", runs={"b1": run})
        assert out["exists"] is False


class TestExporterSlots:
    """recordings/exporter.py slot logic with a minimal controller harness."""

    def _make(self, ctx, entry=None, detail_meta="{}"):
        from obrian_desktop.controllers.recordings.exporter import ExportMixin

        emitted = []

        class FakeSignal:
            def emit(self, *args):
                emitted.append(args)

        class FakeSession:
            current = entry
            errorOccurred = FakeSignal()

        class Ctrl(ExportMixin):
            def __init__(self):
                self.ctx = ctx
                self.session = FakeSession()
                self._detail = SimpleNamespace(metadataJson=detail_meta)
                self._export_pending = None
                self.exportRequested = FakeSignal()
                self.bidsExportRequested = FakeSignal()
                self._status = None

            def _set_status(self, msg):
                self._status = msg

        return Ctrl(), emitted

    def test_export_metadata_emits_payload(self, ctx, tmp_path):
        entry = SimpleNamespace(id="e1", name="rec.npy", sfreq=256.0)
        ctrl, emitted = self._make(ctx, entry, '{"a": 1}')
        ctrl.requestExportMetadata()
        assert emitted[0][0] == "metadata"
        assert emitted[0][1] == '{"a": 1}'
        assert "rec-metadata.json" in emitted[0][2]

    def test_export_metadata_noop_without_selection(self, ctx):
        ctrl, emitted = self._make(ctx, entry=None)
        ctrl.requestExportMetadata()
        ctrl.requestExportAnnotations()
        ctrl.requestExportEventsTsv()
        assert emitted == []

    def test_export_annotations_uses_state(self, ctx, tmp_path, state):
        entry = SimpleNamespace(id="e1", name="rec.npy", sfreq=256.0)
        ctrl, emitted = self._make(ctx, entry)
        ctrl.requestExportAnnotations()
        assert emitted[0][0] == "annotations"
        assert json.loads(emitted[0][1])["annotations"] == []

    def test_events_tsv_requires_annotations(self, ctx):
        entry = SimpleNamespace(id="e1", name="rec.npy", sfreq=256.0)
        ctrl, emitted = self._make(ctx, entry)
        ctrl.requestExportEventsTsv()
        # no annotations → error signal, no export payload
        assert all(e[0] != "events.tsv" for e in emitted)

    def test_events_tsv_written_when_annotations_exist(self, ctx, tmp_path):
        rec = tmp_path / "r.npy"
        np.save(rec, np.zeros((2, 100)))
        entry = ctx.state.add_recording(rec, modality="eeg")
        ctx.state.add_annotation(entry.id, 0.5, 0.25, "stim")
        e = SimpleNamespace(id=entry.id, name="r.npy", sfreq=100.0)
        ctrl, emitted = self._make(ctx, e)
        ctrl.requestExportEventsTsv()
        payloads = [x for x in emitted if x[0] == "events.tsv"]
        assert payloads, emitted
        assert "stim" in payloads[0][1]

    def test_confirm_export_writes_atomically(self, ctx, tmp_path):
        entry = SimpleNamespace(id="e1", name="rec.npy", sfreq=1.0)
        ctrl, _emitted = self._make(ctx, entry, '{"x": 2}')
        ctrl.requestExportMetadata()
        dest = tmp_path / "out.json"
        ctrl.confirmExport(str(dest))
        assert dest.read_text() == '{"x": 2}'

    def test_confirm_export_without_pending_noop(self, ctx, tmp_path):
        ctrl, _ = self._make(ctx, None)
        ctrl.confirmExport(str(tmp_path / "nope.json"))
        assert not (tmp_path / "nope.json").exists()
