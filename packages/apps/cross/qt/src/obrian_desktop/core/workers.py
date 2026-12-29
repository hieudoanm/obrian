"""Background task execution via QThreadPool.

All expensive SDK operations (model pulls, loads, inference, recording reads)
run here so the UI thread never blocks. Workers emit Qt signals; they never
touch widgets directly.

``TaskManager`` (with the task info/status model) lives in
``obrian_desktop.core.tasks``; it is re-exported here for convenience.
"""

from __future__ import annotations

import itertools
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Signal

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
        if self._cancelled:
            self.signals.failed.emit(self.task_id, "cancelled")
            return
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


class TaskHandle:
    """Worker-side view of its own task — passed to 1-arg callables.

    Exposes cooperative ``cancelled`` checks and ``report(frac, msg)``
    progress updates. Defined here (not in core.tasks) to avoid a cycle.
    """

    def __init__(self, manager: Any, task_id: int) -> None:
        self._manager = manager
        self._task_id = task_id

    @property
    def cancelled(self) -> bool:
        return self._manager.is_cancelled(self._task_id)

    def report(self, frac: float, message: str = "") -> None:
        self._manager.report(self._task_id, frac, message)


# TaskManager lives in core.tasks (status model + info tracking); re-exported
# lazily so ``from obrian_desktop.core.workers import TaskManager`` keeps
# working without a circular-import hazard.
def __getattr__(name: str):
    if name == "TaskManager":
        from obrian_desktop.core.tasks import TaskManager

        return TaskManager
    raise AttributeError(name)
