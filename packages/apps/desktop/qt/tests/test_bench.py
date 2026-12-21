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
        return SimpleNamespace(
            status="cancelled" if self.cancelled else "completed",
            summary=lambda: rows,
            recording={"modality": "eeg"},
            recording_fingerprint="fp123",
            warnings=[],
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
    assert bench.cfg == {"warmup_runs": 2, "measured_runs": 5}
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
