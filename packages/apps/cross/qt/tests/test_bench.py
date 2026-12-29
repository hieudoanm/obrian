"""Tests for the Benchmark Lab controller (fake benchmark, no real models)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from obrian_desktop.controllers.bench import BenchController
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.tasks import TaskManager


class FakeBench:
    blocking = False  # class flag — cancel test sets it before run()

    def __init__(self, path, ids, **cfg):
        self.path, self.ids, self.cfg = path, ids, cfg
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        import time

        if self.blocking:
            deadline = time.time() + 5
            while time.time() < deadline and not self.cancelled:
                time.sleep(0.01)
        rows = [
            {
                "model": "m1",
                "name": "Model One",
                "status": "ok",
                "median_latency_s": 0.012,
                "memory_bytes": 5 * 1048576,
            }
        ]
        models = [
            {
                "model": "m1",
                "model_name": "Model One",
                "status": "ok",
                "compatibility_status": "compatible",
                "device_resolved": "cpu",
                "load_seconds": 0.5,
                "latency": {
                    "count": 3,
                    "mean": 0.012,
                    "median": 0.012,
                    "std": 0.001,
                    "min": 0.011,
                    "max": 0.013,
                },
                "memory": {"value_bytes": 5 * 1048576},
                "output_info": {"shape": [1, 128]},
                "provenance": {
                    "preprocessing": {
                        "resampling": {"applied": True, "to_hz": 256.0},
                        "filters": [{}, {}],
                        "reference": "average",
                    }
                },
            }
        ]
        status = "cancelled" if self.cancelled else "completed"
        return SimpleNamespace(
            status=status,
            config={"warmup_runs": 1, "measured_runs": 3},
            summary=lambda: rows,
            recording={"modality": "eeg", "sampling_rate": 256.0},
            recording_fingerprint="fp123",
            warnings=[],
            to_dict=lambda include_outputs=True: {"models": models, "status": status},
        )


class FakeSDK:
    def __init__(self):
        self.benches = []

    def list_models(self, query="", **filters):
        return [
            SimpleNamespace(id="m1", name="Model One", version="1.0"),
            SimpleNamespace(id="m2", name="Model Two", version="2.0"),
        ]

    def make_benchmark(self, recording, ids, **cfg):
        b = FakeBench(recording, ids, **cfg)
        self.benches.append(b)
        return b


@pytest.fixture()
def bench_ctx(tmp_path, qapp):
    state = DesktopState(path=tmp_path / "state.json")
    p = tmp_path / "rec.npy"
    np.save(p, np.zeros((2, 256), dtype=np.float32))
    (tmp_path / "rec.npy.json").write_text(json.dumps({"sampling_rate": 256.0}))
    state.add_recording(p)
    tasks = TaskManager()
    sdk = FakeSDK()
    ctx = DesktopContext(sdk=sdk, state=state, tasks=tasks, window=None)  # type: ignore[arg-type]
    return ctx, sdk


def _wait(qapp, ctl, timeout=10.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if not ctl.busy:
            return
        time.sleep(0.01)


def test_refresh_models_and_recordings(bench_ctx, qapp):
    ctx, _ = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    assert len(ctl.recordings) == 1 and len(ctl.models) == 2
    assert all(not m["selected"] for m in ctl.models)


def test_toggle_and_select_all(bench_ctx, qapp):
    ctx, _ = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.toggleModel("m1")
    assert ctl.models[0]["selected"] and not ctl.models[1]["selected"]
    ctl.toggleModel("m1")
    ctl.selectAllModels()
    assert all(m["selected"] for m in ctl.models)
    ctl.clearModels()
    assert not any(m["selected"] for m in ctl.models)


def test_config_bounds(bench_ctx, qapp):
    ctx, _ = bench_ctx
    ctl = BenchController(ctx)
    ctl.setWarmupRuns(-3)
    ctl.setMeasuredRuns(0)
    assert ctl.warmupRuns == 0 and ctl.measuredRuns == 1


def test_run_produces_summary(bench_ctx, qapp):
    ctx, sdk = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.toggleModel("m1")
    ctl.toggleModel("m2")
    ctl.setWarmupRuns(2)
    ctl.setMeasuredRuns(5)
    ctl.run()
    _wait(qapp, ctl)
    assert len(sdk.benches) == 1
    bench = sdk.benches[0]
    assert bench.ids == ["m1", "m2"]
    assert bench.cfg == {"warmup_runs": 2, "measured_runs": 5, "device": "auto"}
    assert ctl.summary and ctl.summary[0]["model"] == "m1"
    assert ctl.meta["fingerprint"] == "fp123" and ctl.meta["status"] == "completed"


def test_run_guards(bench_ctx, qapp):
    ctx, _ = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.run()  # nothing selected
    assert ctl.summary == []
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.run()  # no models selected
    assert ctl.summary == []


def test_run_failure(bench_ctx, qapp):
    ctx, sdk = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.toggleModel("m1")

    def boom(*a, **k):
        raise RuntimeError("bench boom")

    sdk.make_benchmark = boom
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.run()
    _wait(qapp, ctl)
    assert not ctl.busy and errors and ctl.meta.get("error")


def test_cancel(bench_ctx, qapp):
    ctx, sdk = bench_ctx
    FakeBench.blocking = True
    try:
        ctl = BenchController(ctx)
        ctl.refresh()
        ctl.selectRecording(ctl.recordings[0]["id"])
        ctl.toggleModel("m1")
        ctl.run()
        # wait until bench exists then cancel
        import time

        deadline = time.time() + 5
        while time.time() < deadline and not sdk.benches:
            qapp.processEvents()
            time.sleep(0.005)
        ctl.cancel()
        _wait(qapp, ctl)
        assert sdk.benches and sdk.benches[0].cancelled
        assert ctl.meta.get("status") == "cancelled"
    finally:
        FakeBench.blocking = False


# -- M3: multi-recording sweeps, persistence, comparison -------------------------


def _add_rec(state, tmp_path, name):
    p = tmp_path / name
    np.save(p, np.zeros((2, 256), dtype=np.float32))
    (tmp_path / f"{name}.json").write_text(json.dumps({"sampling_rate": 256.0}))
    return state.add_recording(p)


def test_multi_recording_sweep(bench_ctx, tmp_path, qapp):
    ctx, sdk = bench_ctx
    _add_rec(ctx.state, tmp_path, "rec2.npy")
    ctl = BenchController(ctx)
    ctl.refresh()
    assert len(ctl.recordings) == 2
    ctl.selectAllRecordings()
    ctl.toggleModel("m1")
    ctl.run()
    _wait(qapp, ctl)
    assert len(sdk.benches) == 2
    assert ctl.meta["n_recordings"] == 2
    assert len(ctl.summary) == 2  # one row per recording
    assert {r["recording"] for r in ctl.summary} == {"rec.npy", "rec2.npy"}
    # both runs persisted under one batch
    runs = ctx.state.benchmark_runs()
    assert len(runs) == 2 and len({r["batch_id"] for r in runs}) == 1
    assert ctl.meta["batch_id"] == runs[0]["batch_id"]


def test_run_persisted_and_viewable(bench_ctx, qapp):
    ctx, _ = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.toggleModel("m1")
    ctl.run()
    _wait(qapp, ctl)
    runs = ctx.state.benchmark_runs()
    assert len(runs) == 1 and runs[0]["n_models"] == 1
    run = ctx.state.benchmark_run(runs[0]["id"])
    m = run["detail"]["models"][0]
    assert m["latency"]["median"] == 0.012
    # view restores summary + meta
    ctl.viewRun(runs[0]["id"])
    assert ctl.summary[0]["model"] == "m1"
    assert ctl.meta["run_id"] == runs[0]["id"]
    # delete
    ctl.deleteRun(runs[0]["id"])
    assert ctx.state.benchmark_runs() == []


def test_compare_rows(bench_ctx, qapp):
    ctx, _ = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.toggleModel("m1")
    ctl.run()
    _wait(qapp, ctl)
    rid = ctx.state.benchmark_runs()[0]["id"]
    ctl.toggleCompareRun(rid)
    rows = ctl.compareRows
    assert len(rows) == 1
    r = rows[0]
    assert r["median_ms"] == 12.0 and r["memory_mb"] == 5.0
    assert r["min_ms"] == 11.0 and r["max_ms"] == 13.0
    assert r["load_s"] == 0.5 and r["device"] == "cpu"
    ctl.toggleCompareRun(rid)
    assert ctl.compareRows == []
    ctl.clearCompareRuns()


def test_preprocessing_summary_and_serialize():
    from obrian_desktop.controllers.bench.serialize import (
        preprocessing_summary,
        serialize_result,
    )

    prov = {
        "preprocessing": {
            "resampling": {"applied": True, "to_hz": 256.0},
            "scaling": {"method": "zscore"},
            "filters": [{"type": "bandpass"}],
            "reference": "average",
            "windowing": {"n_windows": 4},
        }
    }
    s = preprocessing_summary(prov)
    assert "256Hz" in s and "zscore" in s and "average" in s and "4 windows" in s
    assert preprocessing_summary({}) == ""
    assert preprocessing_summary({"preprocessing": {"resampling": {"applied": False}}}) == ""

    entry = SimpleNamespace(id="e1", name="rec", path="/tmp/r.npy", modality="eeg")
    res = SimpleNamespace(
        status="completed",
        recording_fingerprint="fp",
        recording={"modality": "eeg"},
        config={"warmup_runs": 1},
        warnings=["w"],
        summary=lambda: [{"model": "m1", "status": "ok"}],
        to_dict=lambda include_outputs=True: {
            "models": [
                {
                    "model": "m1",
                    "status": "ok",
                    "latency": {"min": 0.01, "max": 0.02, "median": 0.015},
                    "provenance": prov,
                }
            ]
        },
    )
    payload = serialize_result(res, entry)
    row = payload["summary"][0]
    assert row["recording"] == "rec" and row["min_latency_s"] == 0.01
    assert "256Hz" in row["preprocessing"]


def test_device_config(bench_ctx, qapp):
    ctx, sdk = bench_ctx
    ctl = BenchController(ctx)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.toggleModel("m1")
    ctl.setDevice("mps")
    ctl.run()
    _wait(qapp, ctl)
    assert sdk.benches[0].cfg["device"] == "mps"


def test_set_selected_recordings(bench_ctx, qapp):
    ctx, _ = bench_ctx
    p2 = ctx.state.root_dir / "rec2.npy"
    np.save(p2, np.zeros((2, 256), dtype=np.float32))
    ctx.state.add_recording(p2)
    ctl = BenchController(ctx)
    ctl.refresh()
    ids = [r["id"] for r in ctl.recordings]
    assert len(ids) >= 2
    ctl.setSelectedRecordings([ids[0], "bogus-id"])
    assert ctl.selectedCount == 1 and ctl.selectedId == ids[0]
    ctl.setSelectedRecordings([])
    assert ctl.selectedCount == 0
