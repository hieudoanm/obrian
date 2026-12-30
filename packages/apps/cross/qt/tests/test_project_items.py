"""Project item resolution logic (pipelines, results, recordings, datasets, runs)."""

from __future__ import annotations

import time
from types import SimpleNamespace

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
