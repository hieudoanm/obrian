"""Shared recordings session state + task router.

``RecordingSession`` is the single source of truth mutated by the recordings
controllers; ``session.changed`` fans out to every controller's
``on_session_changed`` so each can emit its own QML notify signals.

``TaskRouter`` maps ``TaskManager`` task ids back to a string kind and
dispatches results to the handler registered for that kind.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import RecordingEntry
from obrian_desktop.core.workers import TaskManager

MAX_VIEW_CHANNELS = 32
MAX_VIEW_POINTS = 2400


class ViewerState:
    """Mutable signal-viewer state shared between detail and signal controllers."""

    def __init__(self) -> None:
        self.all_names: list[str] = []
        self.visible: set[str] | None = None  # None = all channels shown
        self.span = 10.0
        self.offset = 0.0
        self.result: dict[str, Any] = {}
        self.req = 0  # request sequence — stale windows are dropped
        self.normalize = False


class RecordingSession(QObject):
    """Shared state for the open recording + library selection."""

    changed = Signal()
    errorOccurred = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[RecordingEntry] = []
        self.current: RecordingEntry | None = None
        self.inspect: dict[str, Any] = {}
        self.file_events: list[dict[str, Any]] = []
        self.findings: list[dict[str, str]] = []
        self.viewer = ViewerState()
        self.compare_id: str | None = None

    def notify(self) -> None:
        self.changed.emit()

    def reset_detail(self) -> None:
        """Clear per-recording view state; keeps ``current`` and library."""
        self.inspect = {}
        self.file_events = []
        self.findings = []
        self.compare_id = None
        v = self.viewer
        v.result = {}
        v.visible = None
        v.offset = 0.0
        duration = 0.0
        if self.current is not None and self.current.duration_s:
            duration = float(self.current.duration_s)
        v.span = min(10.0, duration) if duration else 10.0


Handler = Callable[[str, Any, str | None], None]


class TaskRouter(QObject):
    """Dispatches TaskManager completions to kind-registered handlers.

    ``submit(kind, fn)`` records ``task_id -> kind``; when the task finishes
    the handler for ``kind`` is invoked as ``handler(kind, result, error)``
    (``error`` is None on success). Kinds containing ``":"`` (e.g.
    ``viewer:3``) fall back to their prefix for handler lookup.
    """

    def __init__(self, tasks: TaskManager) -> None:
        super().__init__()
        self._tasks = tasks
        self._handlers: dict[str, Handler] = {}
        self._by_tid: dict[int, str] = {}
        tasks.task_finished.connect(self._on_finished)
        tasks.task_failed.connect(self._on_failed)

    def handle(self, kind: str, fn: Handler) -> None:
        self._handlers[kind] = fn

    def submit(self, kind: str, fn: Callable[[], Any], name: str = "") -> int:
        tid = self._tasks.submit(fn, name=name or kind)
        self._by_tid[tid] = kind
        return tid

    def _handler_for(self, kind: str) -> Handler | None:
        h = self._handlers.get(kind)
        if h is None and ":" in kind:
            h = self._handlers.get(kind.split(":", 1)[0])
        return h

    def _on_finished(self, task_id: int, result: Any) -> None:
        kind = self._by_tid.pop(task_id, None)
        if kind is None:
            return
        h = self._handler_for(kind)
        if h is not None:
            h(kind, result, None)

    def _on_failed(self, task_id: int, msg: str) -> None:
        kind = self._by_tid.pop(task_id, None)
        if kind is None:
            return
        h = self._handler_for(kind)
        if h is not None:
            h(kind, None, msg)


def build_session(ctx: DesktopContext) -> RecordingSession:
    """Fresh session (kept as a function so tests can reset state)."""
    return RecordingSession()
