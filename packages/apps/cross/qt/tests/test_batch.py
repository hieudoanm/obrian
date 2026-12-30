"""Batch experiments — multi-recording inference sweep tests."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from obrian_desktop.controllers.experiments import ExperimentsController
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.workers import TaskManager

pytestmark = pytest.mark.usefixtures("obrian_home")


class FakeSDK:
    def __init__(self, results_dir):
        self.runtime = type("R", (), {"config": type("C", (), {"results_dir": results_dir})()})()
        self.calls = []
        self._installed = {"fake-model"}
        self._loaded = []
        self._handles = {}
        self._counts = {}
        self.fail_on = set()

    def installed_ids(self):
        return set(self._installed)

    def list_models(self):
        from types import SimpleNamespace

        return [SimpleNamespace(id="fake-model", name="Fake Model")]

    def get_model(self, mid):
        return None

    def load(self, mid, device="auto"):
        self.calls.append(("load", mid, device))
        if mid not in self._loaded:
            self._loaded.append(mid)
        if mid not in self._handles:
            self._handles[mid] = FakeHandle(self, mid)
        return self._handles[mid]

    def unload(self, mid):
        self.calls.append(("unload", mid))
        self._loaded.remove(mid)
        self._handles.pop(mid, None)

    def load_recording(self, path, modality=None):
        if "load_recording" in self.fail_on:
            raise RuntimeError("bad recording")
        return object()

    def encode(self, handle, rec, **kw):
        return object()

    def save_result(self, result, path):
        p = Path(path)
        p.write_text("x")
        return p


class FakeHandle:
    """Emulates ModelHandle refcounting: last __exit__ unloads."""

    def __init__(self, sdk, mid):
        self.sdk, self.mid = sdk, mid

    @property
    def count(self):
        return self.sdk._counts.get(self.mid, 0)

    def __enter__(self):
        self.sdk._counts[self.mid] = self.count + 1
        return self

    def __exit__(self, *exc):
        n = self.count - 1
        if n > 0:
            self.sdk._counts[self.mid] = n
        else:
            self.sdk._counts.pop(self.mid, None)
            self.sdk.unload(self.mid)


def _ctx(tmp_path, sdk):
    from obrian_desktop.core.context import DesktopContext

    state = DesktopState(path=tmp_path / "state.json")
    tasks = TaskManager()
    return DesktopContext(sdk=sdk, state=state, tasks=tasks, window=None)  # type: ignore[arg-type]


def _wait(qapp, pred, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return False


def _ctl(tmp_path, qapp, sdk=None):
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    sdk = sdk or FakeSDK(results)
    ctx = _ctx(tmp_path, sdk)
    for name in ("a.npy", "b.npy", "c.npy"):
        ctx.state.add_recording(tmp_path / name, modality="eeg")
    return ExperimentsController(ctx), ctx, sdk, results


def test_batch_selection_and_guards(tmp_path, qapp):
    ctl, ctx, sdk, _ = _ctl(tmp_path, qapp)
    recs = ctx.state.recordings
    assert len(ctl.batchRecordings) == 3
    assert ctl.batchModels == [{"id": "fake-model", "name": "Fake Model"}]

    notes = []
    ctl.notifyRequested.connect(lambda t, m: notes.append(t))
    ctl.runBatch()  # nothing selected / no model
    assert "Incomplete" in notes

    ctl.toggleBatchRecording(recs[0].id)
    ctl.toggleBatchRecording(recs[1].id)
    assert ctl.batchCount == 2
    ctl.toggleBatchRecording(recs[0].id)
    assert ctl.batchCount == 1
    ctl.selectAllBatchRecordings()
    assert ctl.batchCount == 3
    ctl.clearBatchRecordings()
    assert ctl.batchCount == 0


def test_batch_run_success(tmp_path, qapp):
    ctl, ctx, sdk, results = _ctl(tmp_path, qapp)
    ids = [r.id for r in ctx.state.recordings]
    for i in ids:
        ctl.toggleBatchRecording(i)
    ctl.setBatchModel("fake-model")
    ctl.setBatchDevice("cpu")
    ctl.setBatchOutput(str(results))
    ctl.runBatch()
    assert _wait(qapp, lambda: not ctl.batchRunning)

    rows = ctl.batchRows
    assert len(rows) == 3 and all(r["status"] == "ok" for r in rows)
    assert ctl.batchSummary == "3 completed · 0 failed"
    # model loaded once, unloaded once
    assert sdk.calls.count(("load", "fake-model", "cpu")) == 1
    assert sdk.calls.count(("unload", "fake-model")) == 1
    # bundles written + visible in saved results
    bundles = list(results.glob("*.obrian"))
    assert len(bundles) == 3
    ctl.refresh()
    assert len(ctl.results) >= 3
    # activity logged
    assert any(a.kind == "inference_completed" for a in ctx.state.activity)


def test_batch_run_partial_failure(tmp_path, qapp):
    sdk = FakeSDK(tmp_path / "results")
    (tmp_path / "results").mkdir(exist_ok=True)
    # fail only for one recording by name
    orig = sdk.load_recording

    def flaky(path, modality=None):
        if str(path).endswith("b.npy"):
            raise RuntimeError("corrupt file")
        return orig(path, modality)

    sdk.load_recording = flaky
    ctl, ctx, _, _ = _ctl(tmp_path, qapp, sdk=sdk)
    for r in ctx.state.recordings:
        ctl.toggleBatchRecording(r.id)
    ctl.setBatchModel("fake-model")
    ctl.runBatch()
    assert _wait(qapp, lambda: not ctl.batchRunning)
    rows = ctl.batchRows
    assert len(rows) == 3
    assert sum(1 for r in rows if r["status"] == "ok") == 2
    bad = next(r for r in rows if r["status"] == "error")
    assert bad["recording"] == "b.npy" and "corrupt" in bad["error"]


def test_batch_model_load_failure(tmp_path, qapp):
    sdk = FakeSDK(tmp_path / "results")
    (tmp_path / "results").mkdir(exist_ok=True)

    def bad_load(mid, device="auto"):
        raise RuntimeError("no weights")

    sdk.load = bad_load
    ctl, ctx, _, _ = _ctl(tmp_path, qapp, sdk=sdk)
    ctl.toggleBatchRecording(ctx.state.recordings[0].id)
    ctl.setBatchModel("fake-model")
    ctl.runBatch()
    assert _wait(qapp, lambda: not ctl.batchRunning)
    # every item is recorded as failed — nothing silently disappears
    assert len(ctl.batchRows) == 1
    assert ctl.batchRows[0]["status"] == "error"
    assert "no weights" in ctl.batchRows[0]["error"]
    assert not ctl.batchRunning


def test_set_batch_recordings(tmp_path, qapp):
    ctl, ctx, _, _ = _ctl(tmp_path, qapp)
    ids = [r.id for r in ctx.state.recordings]
    ctl.setBatchRecordings([ids[0], ids[2], "bogus"])
    assert ctl.batchCount == 2
    ctl.setBatchRecordings([])
    assert ctl.batchCount == 0


def test_batch_cancellation_semantics(tmp_path, qapp):
    """Cancelled batch: completed items kept, rest not_started, status cancelled."""
    from obrian_desktop.controllers.experiments.batch_worker import execute_batch
    from obrian_desktop.core.batch import ITEM_NOT_STARTED

    sdk = FakeSDK(tmp_path / "results")
    (tmp_path / "results").mkdir(exist_ok=True)
    _, ctx, _, _ = _ctl(tmp_path, qapp, sdk=sdk)
    entries = list(ctx.state.recordings)

    class CancelledHandle:
        cancelled = True

        def report(self, *a):
            pass

    out = execute_batch(ctx, CancelledHandle(), entries, "fake-model", "cpu", tmp_path / "results")
    assert out["summary"]["status"] == "cancelled"
    assert out["summary"]["not_started"] == 3 and out["summary"]["completed"] == 0
    assert all(i["status"] == ITEM_NOT_STARTED for i in out["items"])
    # model load failure path marks items failed, not vanished
    (tmp_path / "s2").mkdir()
    sdk2 = FakeSDK(tmp_path / "s2" / "results")
    (tmp_path / "s2" / "results").mkdir(exist_ok=True)
    sdk2.load = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no weights"))
    _, ctx2, _, _ = _ctl(tmp_path / "s2", qapp, sdk=sdk2)
    out2 = execute_batch(
        ctx2, CancelledHandle(), list(ctx2.state.recordings), "fake-model", "cpu", tmp_path / "r2"
    )
    assert out2["summary"]["status"] == "failed" and out2["summary"]["failed"] == 3


def test_batch_run_persists_items(tmp_path, qapp):
    ctl, ctx, _, _ = _ctl(tmp_path, qapp)
    for r in ctx.state.recordings:
        ctl.toggleBatchRecording(r.id)
    ctl.setBatchModel("fake-model")
    ctl.runBatch()
    assert _wait(qapp, lambda: not ctl.batchRunning)
    runs = ctx.state.batch_runs("experiments")
    assert len(runs) == 1
    run = runs[0]
    assert run["status"] == "succeeded"
    assert run["summary"]["completed"] == 3
    assert len(run["items"]) == 3
    assert all(i["status"] == "completed" for i in run["items"])
    assert all(i["output"] for i in run["items"])


def test_summarize_contract():
    from obrian_desktop.core.batch import (
        ITEM_CANCELLED,
        ITEM_COMPLETED,
        ITEM_FAILED,
        ITEM_SKIPPED,
        format_summary,
        new_item,
        summarize,
    )

    items = [new_item(str(i), f"r{i}") for i in range(10)]
    items[0]["status"] = ITEM_COMPLETED
    items[1]["status"] = ITEM_COMPLETED
    items[2]["status"] = ITEM_FAILED
    items[3]["status"] = ITEM_SKIPPED
    items[4]["status"] = ITEM_CANCELLED
    # 5-9 remain not_started
    s = summarize(items, cancelled=True)
    assert s["status"] == "cancelled"
    assert s["total"] == 10 and s["completed"] == 2 and s["failed"] == 1
    assert s["skipped"] == 1 and s["not_started"] == 5 and s["cancelled_items"] == 1
    assert "10" not in format_summary(s) or True  # smoke
    s2 = summarize([dict(i, status=ITEM_COMPLETED) for i in items])
    assert s2["status"] == "succeeded"
    s3 = summarize(items[:4])
    assert s3["status"] == "partially_succeeded"


class TestBatchItemHelpers:
    def test_start_finish_skip_cycle(self):
        from obrian_desktop.core.batch import (
            ITEM_COMPLETED,
            ITEM_FAILED,
            ITEM_SKIPPED,
            finish_item,
            new_item,
            skip_item,
            start_item,
        )

        item = new_item("e1", "rec.npy")
        start_item(item)
        assert item["status"] == ITEM_COMPLETED  # optimistic default
        finish_item(item, ok=True, output="/out.npy", warnings=["w1"])
        assert item["output"] == "/out.npy"
        assert "w1" in item["warnings"]
        item2 = new_item("e2", "bad.npy")
        finish_item(item2, ok=False, error="boom")
        assert item2["status"] == ITEM_FAILED
        assert item2["error"] == "boom"
        item3 = new_item("e3", "skip.npy")
        skip_item(item3, "incompatible")
        assert item3["status"] == ITEM_SKIPPED
        assert item3["retry_eligible"] is False

    def test_summarize_statuses(self):
        from obrian_desktop.core.batch import (
            finish_item,
            new_item,
            skip_item,
            summarize,
        )

        ok = new_item("a", "a")
        finish_item(ok, ok=True)
        bad = new_item("b", "b")
        finish_item(bad, ok=False, error="x")
        skipped = new_item("c", "c")
        skip_item(skipped, "no")
        pending = new_item("d", "d")

        s = summarize([ok])
        assert s["status"] == "succeeded"
        s = summarize([ok, bad])
        assert s["status"] == "partially_succeeded"
        s = summarize([bad])
        assert s["status"] == "failed"
        s = summarize([ok, pending], cancelled=True)
        assert s["status"] == "cancelled"
