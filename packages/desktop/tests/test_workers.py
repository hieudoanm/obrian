"""Background task tests — lifecycle, results, failure propagation."""

from __future__ import annotations

import pytest

from obrian_desktop.core.workers import TaskManager

pytestmark = pytest.mark.usefixtures("obrian_home")


def test_task_returns_result(qtbot):
    tasks = TaskManager()
    got = []
    tasks.task_finished.connect(lambda tid, res: got.append(res))
    tasks.submit(lambda: 40 + 2, name="add")
    qtbot.waitUntil(lambda: bool(got), timeout=5000)
    assert got == [42]


def test_task_failure_emits_error(qtbot):
    tasks = TaskManager()
    errors = []
    tasks.task_failed.connect(lambda tid, msg: errors.append(msg))

    def boom():
        raise ValueError("nope")

    tasks.submit(boom, name="boom")
    qtbot.waitUntil(lambda: bool(errors), timeout=5000)
    assert "ValueError" in errors[0] and "nope" in errors[0]


def test_duplicate_tasks_have_unique_ids(qtbot):
    tasks = TaskManager()
    ids = []
    tasks.task_started.connect(lambda tid, name: ids.append(tid))
    tasks.submit(lambda: None, name="a")
    tasks.submit(lambda: None, name="b")
    qtbot.waitUntil(lambda: len(ids) >= 2, timeout=5000)
    assert len(set(ids)) == 2


def test_task_removed_after_completion(qtbot):
    tasks = TaskManager()
    done = []
    tasks.task_done.connect(lambda tid: done.append(tid))
    tid = tasks.submit(lambda: "ok", name="t")
    qtbot.waitUntil(lambda: bool(done), timeout=5000)
    assert tid not in tasks.running()


def test_task_cancel_flag(qtbot):
    from obrian_desktop.core.workers import Task, TaskSignals

    sig = TaskSignals()
    t = Task(lambda: 1, sig, name="x")
    assert not t.is_cancelled
    t.cancel()
    assert t.is_cancelled


def test_task_name_defaults_to_fn_name(qtbot):
    from obrian_desktop.core.workers import Task, TaskSignals

    def my_fn():
        return 1

    t = Task(my_fn, TaskSignals())
    assert t.name == "my_fn"


def test_task_failure_debug_env(qtbot, monkeypatch):
    from obrian_desktop.core.workers import os_environ_debug

    monkeypatch.setenv("OBRIAN_DESKTOP_DEBUG", "1")
    assert os_environ_debug()

    tasks = TaskManager()
    errors = []
    tasks.task_failed.connect(lambda tid, msg: errors.append(msg))

    def boom():
        raise ValueError("dbg")

    tasks.submit(boom, name="boom")
    qtbot.waitUntil(lambda: any("Traceback" in e for e in errors), timeout=5000)
    monkeypatch.delenv("OBRIAN_DESKTOP_DEBUG")
    assert not os_environ_debug()


def test_manager_cancel_and_progress(qtbot):
    tasks = TaskManager()
    # cancel unknown id → no-op
    tasks.cancel(999999)
    # progress signal plumbing
    prog = []
    tasks.task_progress.connect(lambda tid, msg: prog.append(msg))
    tasks._signals.progress.emit(123, "halfway")
    qtbot.waitUntil(lambda: prog == ["halfway"], timeout=5000)
    # started signal carries task name via manager
    names = []
    tasks.task_started.connect(lambda tid, name: names.append(name))
    tid = tasks.submit(lambda: None, name="named-task")
    qtbot.waitUntil(lambda: "named-task" in names, timeout=5000)
    qtbot.waitUntil(lambda: tid not in tasks.running(), timeout=5000)
