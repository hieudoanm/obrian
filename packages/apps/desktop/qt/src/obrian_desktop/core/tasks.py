"""TaskManager — owns the QThreadPool and tracks task lifecycle for the UI.

Every background job gets a ``TaskInfo`` record (status, progress, message,
timestamps) so the UI can render a unified task list. Workers report
progress via ``TaskManager.report(task_id, frac, msg)`` and may cooperate
with cancellation by declaring a single-argument callable — it receives a
``TaskHandle`` exposing ``cancelled`` and ``report``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal

from obrian_desktop.core.workers import Task, TaskHandle, TaskSignals

MAX_HISTORY = 50


class TaskManager(QObject):
    """Owns the QThreadPool and tracks task lifecycle for the UI."""

    task_started = Signal(int, str)
    task_progress = Signal(int, str)
    task_finished = Signal(int, object)
    task_failed = Signal(int, str)
    task_done = Signal(int)  # terminal state reached (finished or failed)
    tasks_changed = Signal()  # any info record changed — UI should re-read

    def __init__(self, parent: QObject | None = None, max_workers: int = 2) -> None:
        super().__init__(parent)
        from PySide6.QtCore import QThreadPool

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max_workers)
        # ``report``/``is_cancelled`` run on worker threads while the Qt
        # slots and ``infos()`` read on the GUI thread — all shared state
        # goes through this lock.
        self._lock = threading.RLock()
        self._tasks: dict[int, Task] = {}
        self._info: dict[int, dict[str, Any]] = {}
        self._signals = TaskSignals(self)
        self._signals.started.connect(self._on_started)
        self._signals.progress.connect(self._on_progress)
        self._signals.finished.connect(self._on_finished)
        self._signals.failed.connect(self._on_failed)

    # -- submission ---------------------------------------------------------

    def submit(self, fn: Callable[..., Any], name: str = "") -> int:
        """Queue ``fn`` on the pool; returns the task id immediately.

        ``fn`` may take zero arguments, or one argument — a ``TaskHandle``
        for progress reporting and cooperative cancellation.
        """
        wrapped = self._wrap(fn)
        task = Task(wrapped, self._signals, name=name)
        box = getattr(wrapped, "_task_id_box", None)
        if box is not None:
            box.append(task.task_id)
        self._tasks[task.task_id] = task
        self._info[task.task_id] = {
            "id": task.task_id,
            "name": task.name,
            "status": "queued",
            "progress": 0.0,
            "message": "",
            "created": time.time(),
            "finished": None,
        }
        self.task_started.emit(task.task_id, task.name)
        self.tasks_changed.emit()
        self._pool.start(task)
        return task.task_id

    def _wrap(self, fn: Callable[..., Any]) -> Callable[[], Any]:
        import inspect

        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            params = []
        wants_handle = any(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
            for p in params
        ) or any(p.kind is p.VAR_POSITIONAL for p in params)
        if not wants_handle:
            return fn
        task_id_box: list[int] = []

        def call() -> Any:
            # task_id is assigned right after Task() construction in submit();
            # the callable only runs later on a worker, so the box is filled.
            return fn(TaskHandle(self, task_id_box[0]))

        call._task_id_box = task_id_box  # type: ignore[attr-defined]
        return call

    # -- worker-side reporting (thread-safe: signals are queued) ------------

    def report(self, task_id: int, frac: float, message: str = "") -> None:
        with self._lock:
            info = self._info.get(task_id)
            if info is not None:
                info["progress"] = max(0.0, min(1.0, frac))
                if message:
                    info["message"] = message
        self._signals.progress.emit(task_id, message or f"{frac:.0%}")

    def is_cancelled(self, task_id: int) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            return task is not None and task.is_cancelled

    # -- control ------------------------------------------------------------

    def cancel(self, task_id: int) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task.cancel()
            info = self._info.get(task_id)
            if info is not None and self._transition_locked(task_id, "cancelling"):
                self.tasks_changed.emit()

    def running(self) -> dict[int, Task]:
        with self._lock:
            return dict(self._tasks)

    # -- info model ---------------------------------------------------------

    def info(self, task_id: int) -> dict[str, Any] | None:
        with self._lock:
            rec = self._info.get(task_id)
            return dict(rec) if rec is not None else None

    def infos(self) -> list[dict[str, Any]]:
        """All known tasks, newest first — active and recent history."""
        with self._lock:
            active = [i for i in self._info.values() if i["status"] not in _TERMINAL]
            done = sorted(
                (i for i in self._info.values() if i["status"] in _TERMINAL),
                key=lambda i: i["finished"] or 0,
                reverse=True,
            )[:MAX_HISTORY]
            return [dict(i) for i in active + done]

    def clear_history(self) -> None:
        """Drop terminal records; running tasks are untouched."""
        with self._lock:
            for tid in [t for t, i in self._info.items() if i["status"] in _TERMINAL]:
                del self._info[tid]
        self.tasks_changed.emit()

    def shutdown(self, timeout_ms: int = 5000) -> None:
        """Stop accepting work, cancel everything, wait bounded time."""
        for tid in list(self.running()):
            self.cancel(tid)
        self._pool.waitForDone(timeout_ms)

    # -- signal handlers ------------------------------------------------------

    def _on_started(self, task_id: int) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            name = task.name if task else ""
            self._transition_locked(task_id, "running")
        self.task_started.emit(task_id, name)
        self.tasks_changed.emit()

    def _on_progress(self, task_id: int, message: str) -> None:
        self.task_progress.emit(task_id, message)

    def _on_finished(self, task_id: int, result: Any) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)
            # A task the user cancelled that still returned (e.g. a batch
            # that finished its in-flight item) reports cancelled, not ok.
            cancelled = self._was_cancelled(task_id)
            self._finish_locked(task_id, "cancelled" if cancelled else "succeeded")
        self.task_finished.emit(task_id, result)
        self.task_done.emit(task_id)

    def _on_failed(self, task_id: int, msg: str) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)
            cancelled = self._was_cancelled(task_id)
            self._finish_locked(task_id, "cancelled" if cancelled else "failed", msg)
        self.task_failed.emit(task_id, msg)
        self.task_done.emit(task_id)

    def _was_cancelled(self, task_id: int) -> bool:
        # Task was already popped; consult the recorded status instead.
        info = self._info.get(task_id)
        return info is not None and info["status"] == "cancelling"

    def _transition_locked(self, task_id: int, status: str) -> bool:
        """Apply ``status`` iff the lifecycle allows it. Lock held."""
        info = self._info.get(task_id)
        if info is None:
            return False
        if status not in _TRANSITIONS.get(info["status"], set()):
            return False
        info["status"] = status
        return True

    def _finish_locked(self, task_id: int, status: str, message: str = "") -> None:
        info = self._info.get(task_id)
        if info is not None and self._transition_locked(task_id, status):
            info["finished"] = time.time()
            if message:
                info["message"] = message
        self.tasks_changed.emit()


_TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}

#: Allowed runtime status transitions. ``interrupted`` is only ever set by
#: persistence (``mark_interrupted``), never at runtime.
_TRANSITIONS: dict[str, set[str]] = {
    "queued": {"running", "cancelling", "cancelled", "failed"},
    "running": {"succeeded", "failed", "cancelling", "cancelled"},
    "cancelling": {"succeeded", "failed", "cancelled"},
}
