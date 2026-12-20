"""Background task execution via QThreadPool.

All expensive SDK operations (model pulls, loads, inference, recording reads)
run here so the UI thread never blocks. Workers emit Qt signals; they never
touch widgets directly.
"""

from __future__ import annotations

import itertools
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

_task_ids = itertools.count(1)


class TaskSignals(QObject):
    """Signals emitted by a running task — delivered to the GUI thread."""

    started = Signal(int)
    progress = Signal(int, str)  # task_id, human-readable status
    finished = Signal(int, object)  # task_id, result
    failed = Signal(int, str)  # task_id, error message


class Task(QRunnable):
    """Wraps a callable; reports lifecycle via signals."""

    def __init__(self, fn: Callable[[], Any], signals: TaskSignals, name: str = "") -> None:
        super().__init__()
        self.fn = fn
        self.signals = signals
        self.task_id = next(_task_ids)
        self.name = name or getattr(fn, "__name__", "task")
        self._cancelled = False

    def cancel(self) -> None:
        """Request cancellation. Only honoured if ``fn`` checks ``is_cancelled``.

        Native SDK operations (checkpoint downloads, model inference) are not
        interruptible mid-call — cancellation takes effect between steps.
        """
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        self.signals.started.emit(self.task_id)
        try:
            result = self.fn()
        except Exception as e:  # propagate a readable message, not a traceback
            msg = f"{type(e).__name__}: {e}"
            if os_environ_debug():
                msg += "\n" + traceback.format_exc()
            self.signals.failed.emit(self.task_id, msg)
            return
        self.signals.finished.emit(self.task_id, result)


def os_environ_debug() -> bool:
    import os

    return os.environ.get("OBRIAN_DESKTOP_DEBUG", "") != ""


class TaskManager(QObject):
    """Owns the QThreadPool and tracks task lifecycle for the UI."""

    task_started = Signal(int, str)
    task_progress = Signal(int, str)
    task_finished = Signal(int, object)
    task_failed = Signal(int, str)
    task_done = Signal(int)  # terminal state reached (finished or failed)

    def __init__(self, parent: QObject | None = None, max_workers: int = 2) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max_workers)
        self._tasks: dict[int, Task] = {}
        self._signals = TaskSignals(self)
        self._signals.started.connect(self._on_started)
        self._signals.progress.connect(self.task_progress)
        self._signals.finished.connect(self._on_finished)
        self._signals.failed.connect(self._on_failed)

    def submit(self, fn: Callable[[], Any], name: str = "") -> int:
        """Queue ``fn`` on the pool; returns the task id immediately."""
        task = Task(fn, self._signals, name=name)
        self._tasks[task.task_id] = task
        self.task_started.emit(task.task_id, task.name)
        self._pool.start(task)
        return task.task_id

    def cancel(self, task_id: int) -> None:
        task = self._tasks.get(task_id)
        if task is not None:
            task.cancel()

    def running(self) -> dict[int, Task]:
        return dict(self._tasks)

    def _on_started(self, task_id: int) -> None:
        self.task_started.emit(task_id, self._tasks[task_id].name)

    def _on_finished(self, task_id: int, result: Any) -> None:
        self._tasks.pop(task_id, None)
        self.task_finished.emit(task_id, result)
        self.task_done.emit(task_id)

    def _on_failed(self, task_id: int, msg: str) -> None:
        self._tasks.pop(task_id, None)
        self.task_failed.emit(task_id, msg)
        self.task_done.emit(task_id)
