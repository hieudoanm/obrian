"""Live core machinery — worker loop, latency stats, decimation."""

from __future__ import annotations

import threading
from queue import Queue

import numpy as np

from obrian_desktop.core.live import LatencyStats, _decimate, _embedding_of, live_worker


class FakeRec:
    def __init__(self, data, t0=0.0, t1=1.0):
        self.data = data
        self.channel_names = ["C1", "C2"]
        self.sampling_rate = 256.0
        self.metadata = {"lsl_t0": t0, "lsl_t1": t1, "samples_dropped_this_window": 0}


class FakeReader:
    """Yields a fixed number of windows then blocks until stopped."""

    def __init__(self, n_windows=3):
        self.n = n_windows
        self.calls = 0

    def next_window(self, timeout_s=5.0):
        self.calls += 1
        if self.calls > self.n:
            raise TimeoutError("no more data")
        rng = np.random.default_rng(self.calls)
        return FakeRec(rng.standard_normal((2, 256)).astype("float32"), self.calls, self.calls + 1)


def test_latency_stats_summary():
    s = LatencyStats(step_s=2.0)
    assert s.mean == 0.0 and s.ratio == 0.0 and s.keeping_up
    s.add(0.5)
    s.add(1.5)
    out = s.summary()
    assert out["mean_s"] == 1.0
    assert out["max_s"] == 1.5
    assert out["ratio"] == 0.5
    assert out["keeping_up"] is True
    assert out["n_windows"] == 2


def test_latency_stats_behind():
    s = LatencyStats(step_s=1.0)
    s.add(2.0)
    assert s.keeping_up is False
    assert s.summary()["ratio"] == 2.0


def test_worker_emits_windows_then_error_when_source_ends():
    q = Queue()
    stop = threading.Event()

    def encode(rec):
        return {"output": np.ones(16, dtype=np.float32)}

    live_worker(FakeReader(3), encode, q, stop, step_s=2.0)
    msgs = []
    while not q.empty():
        msgs.append(q.get())
    windows = [m for m in msgs if m["kind"] == "window"]
    errors = [m for m in msgs if m["kind"] == "error"]
    dones = [m for m in msgs if m["kind"] == "done"]
    assert len(windows) == 3
    assert len(errors) == 1 and errors[0]["fatal"] is True
    assert len(dones) == 1
    # ordering + metadata contract
    assert [w["index"] for w in windows] == [1, 2, 3]
    assert windows[0]["embedding_dim"] == 16
    assert len(windows[0]["embedding_preview"]) == 8
    assert windows[0]["lsl_t0"] == 1
    assert windows[0]["latency"]["n_windows"] >= 1


def test_worker_stops_cooperatively():
    q = Queue()
    stop = threading.Event()
    stop.set()  # already stopping before first pull

    def encode(rec):
        raise AssertionError("must never encode when stopped")

    live_worker(FakeReader(10), encode, q, stop, step_s=2.0)
    kinds = [q.get()["kind"] for _ in range(q.qsize())]
    assert kinds == ["done"]
    assert q.empty()


def test_worker_encode_failure_is_fatal_data_not_crash():
    q = Queue()
    stop = threading.Event()

    def encode(rec):
        raise RuntimeError("model exploded")

    live_worker(FakeReader(3), encode, q, stop, step_s=2.0)
    msgs = [q.get() for _ in range(q.qsize())]
    assert any(m["kind"] == "error" and "model exploded" in m["error"] for m in msgs)
    assert not any(m["kind"] == "window" for m in msgs)
    assert msgs[-1]["kind"] == "done"


def test_embedding_extraction_variants():
    e = _embedding_of({"output": {"embeddings": np.zeros((2, 8))}})
    assert e is not None and e.size == 16
    e2 = _embedding_of({"output": np.zeros(4)})
    assert e2.size == 4
    # garbage in → None, never raise
    assert _embedding_of({"output": object()}) is None


def test_decimate_bounds_points():
    data = np.random.default_rng(0).standard_normal((4, 10000))
    rows = _decimate(data, max_points=500)
    assert len(rows) == 4
    assert all(len(r) <= 501 for r in rows)  # step rounding can add one
    assert _decimate(np.zeros(5)) == []


def test_worker_signal_rows_bounded():
    q = Queue()
    stop = threading.Event()

    def encode(rec):
        return {"output": np.ones(4)}

    live_worker(FakeReader(1), encode, q, stop, step_s=2.0)
    win = q.get()
    assert win["kind"] == "window"
    assert len(win["signal"]) == 2  # channels
    assert len(win["signal"][0]) <= 256
