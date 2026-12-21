"""TaskManager info model, cancellation, progress, persistence."""

from __future__ import annotations

import time

from obrian_desktop.controllers.tasks import TasksController
from obrian_desktop.core.state import DesktopState


def _all_done(tasks) -> bool:
    return not any(i["status"] in ("queued", "running", "cancelling") for i in tasks.infos())


def test_submit_zero_and_one_arg(tasks, qtbot):
    done = []
    tasks.task_finished.connect(lambda tid, res: done.append(res))
    tid1 = tasks.submit(lambda: 41 + 1, name="plain")
    tid2 = tasks.submit(lambda h: h.report(0.5, "half") or "handled", name="with-handle")
    qtbot.waitUntil(lambda: len(done) == 2, timeout=5000)
    assert sorted(done, key=str) == [42, "handled"]
    infos = {i["id"]: i for i in tasks.infos()}
    assert infos[tid1]["status"] == "succeeded"
    assert infos[tid2]["status"] == "succeeded"
    assert infos[tid2]["message"] == "half"


def test_progress_signal(tasks, qtbot):
    msgs = []
    tasks.task_progress.connect(lambda tid, m: msgs.append(m))
    tasks.submit(lambda h: (h.report(0.25, "quarter"), h.report(1.0, "done"))[1], name="prog")
    qtbot.waitUntil(lambda: "done" in msgs, timeout=5000)
    assert "quarter" in msgs


def test_cancel_queued_and_running(tasks, qtbot):
    # Long-ish task we cancel mid-flight via handle check.
    def job(h):
        for _ in range(100):
            if h.cancelled:
                raise RuntimeError("stop")
            time.sleep(0.005)
        return "finished"

    failed = []
    tasks.task_failed.connect(lambda tid, msg: failed.append(msg))
    tid = tasks.submit(job, name="cancellable")
    # wait until running then cancel
    qtbot.waitUntil(lambda: tasks.info(tid)["status"] == "running", timeout=5000)
    tasks.cancel(tid)
    qtbot.waitUntil(lambda: bool(failed), timeout=5000)
    info = tasks.info(tid)
    assert info["status"] == "cancelled"


def test_infos_and_clear_history(tasks, qtbot):
    tasks.submit(lambda: 1, name="a")
    qtbot.waitUntil(lambda: _all_done(tasks), timeout=5000)
    infos = tasks.infos()
    assert any(i["name"] == "a" and i["status"] == "succeeded" for i in infos)
    tasks.clear_history()
    assert tasks.infos() == []


def test_task_controller_persistence(qtbot, tmp_path):
    state = DesktopState(path=tmp_path / "desktop" / "state.json")
    from obrian_desktop.core.context import DesktopContext
    from obrian_desktop.core.sdk import DesktopSDK
    from obrian_desktop.core.workers import TaskManager

    tm = TaskManager()
    ctx = DesktopContext(sdk=DesktopSDK(tm), state=state, tasks=tm, window=None)
    ctl = TasksController(ctx)
    tm.submit(lambda: "ok", name="persist-me")
    qtbot.waitUntil(lambda: ctl.runningCount == 0, timeout=5000)
    qtbot.waitUntil(lambda: bool(state.task_history()), timeout=5000)
    hist = state.task_history()
    assert hist[0]["name"] == "persist-me"
    assert hist[0]["status"] == "succeeded"
    # in-memory list still shows it
    assert any(t["name"] == "persist-me" for t in ctl.tasks)
    state.clear_task_history()
    assert state.task_history() == []


def test_state_task_ops_roundtrip(tmp_path):
    state = DesktopState(path=tmp_path / "s" / "state.db")
    state.record_task(
        {
            "id": 1,
            "name": "t",
            "status": "failed",
            "message": "boom",
            "created": 1.0,
            "finished": 2.0,
        }
    )
    hist = state.task_history()
    assert hist[0]["status"] == "failed"
    assert hist[0]["message"] == "boom"


def test_interrupted_task_recovery(tmp_path):
    """Tasks left running at shutdown are marked interrupted on next start."""
    from obrian_desktop.core.state import DesktopState

    db = tmp_path / "state.db"
    st = DesktopState(path=db)
    st.record_task({"id": 1, "name": "old-run", "status": "running", "created": 1.0})
    st.record_task(
        {
            "id": 2,
            "name": "done-run",
            "status": "succeeded",
            "created": 2.0,
            "finished": 3.0,
        }
    )
    st.close()

    st2 = DesktopState(path=db)
    n = st2.mark_interrupted()
    assert n == 1
    hist = {r["name"]: r["status"] for r in st2.task_history()}
    assert hist["old-run"] == "interrupted"
    assert hist["done-run"] == "succeeded"
    st2.close()


def test_invalid_transitions_rejected(qapp):
    """Terminal states can't be overwritten; queued can't jump to succeeded."""
    from obrian_desktop.core.tasks import TaskManager

    tm = TaskManager()
    tid = tm.submit(lambda: 1, name="t")
    # simulate signals in order
    tm._on_started(tid)
    assert tm.info(tid)["status"] == "running"
    tm._on_finished(tid, 1)
    assert tm.info(tid)["status"] == "succeeded"
    # late duplicate finish must not resurrect/change the record
    tm._on_failed(tid, "late error")
    assert tm.info(tid)["status"] == "succeeded"
    # unknown transition is a no-op, not a crash
    assert tm._transition_locked(tid, "running") is False


def test_cancel_before_start_marks_cancelled(qapp):
    from obrian_desktop.core.tasks import TaskManager

    tm = TaskManager()
    tid = tm.submit(lambda: 1, name="t")
    tm.cancel(tid)
    assert tm.info(tid)["status"] == "cancelling"
    tm._on_failed(tid, "cancelled")
    assert tm.info(tid)["status"] == "cancelled"


def test_shutdown_cancels_and_waits(qapp):
    import threading

    from obrian_desktop.core.tasks import TaskManager

    tm = TaskManager()
    release = threading.Event()
    tid = tm.submit(lambda: release.wait(30), name="slow")
    # let it start
    import time

    deadline = time.time() + 5
    while tm.info(tid)["status"] != "running" and time.time() < deadline:
        time.sleep(0.01)
    tm.shutdown(timeout_ms=2000)
    assert tm.info(tid)["status"] in ("cancelling", "cancelled", "failed")
    release.set()


def test_cleanup_stale_outputs(tmp_path):
    from obrian_desktop.core.outputs import cleanup_stale_outputs

    d = tmp_path / "out"
    d.mkdir()
    stale = d / ".rec.npy.abcd1234.tmp"
    stale.write_bytes(b"partial")
    fif_tmp = d / ".rec.tmp.fif"
    fif_tmp.write_bytes(b"partial")
    keep = d / "rec.npy"
    keep.write_bytes(b"done")
    user = d / "notes.tmp"  # not OBrian's hidden-tmp pattern
    user.write_bytes(b"user")
    assert cleanup_stale_outputs([d]) == 2
    assert not stale.exists() and not fif_tmp.exists()
    assert keep.exists() and user.exists()
