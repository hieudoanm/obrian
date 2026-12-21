"""Tasks page/shell controller — unified view over ``ctx.tasks``.

Exposes the live task list (queued/running/succeeded/failed/cancelled) to QML
and persists terminal records into ``DesktopState`` so history survives
restarts. All heavy work still flows through ``TaskManager``; this controller
is a read model + control surface (cancel, clear history).
"""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext

_TERMINAL = {"succeeded", "failed", "cancelled"}


class TasksController(QObject):
    tasksChanged = Signal()
    runningCountChanged = Signal()

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        # Rows left non-terminal by a previous process are dead — mark them.
        try:
            ctx.state.mark_interrupted()
        except Exception:
            pass
        self.ctx.tasks.tasks_changed.connect(self._on_tasks_changed)
        self.ctx.tasks.task_done.connect(self._persist_terminal)
        self.ctx.tasks.task_started.connect(self._persist_started)
        self._sweep_stale_outputs()

    # -- QML read model ------------------------------------------------------

    @Property("QVariantList", notify=tasksChanged)
    def tasks(self) -> list[dict[str, Any]]:
        now = time.time()
        out = []
        for info in self.ctx.tasks.infos():
            row = dict(info)
            end = row.get("finished") or now
            row["elapsed"] = f"{max(0.0, end - (row.get('created') or end)):.1f}s"
            out.append(row)
        return out

    @Property(int, notify=runningCountChanged)
    def runningCount(self) -> int:
        return sum(
            1 for i in self.ctx.tasks.infos() if i["status"] in ("queued", "running", "cancelling")
        )

    @Property(bool, notify=runningCountChanged)
    def busy(self) -> bool:
        return self.runningCount > 0

    # -- control ---------------------------------------------------------------

    @Slot(int)
    def cancelTask(self, task_id: int) -> None:
        self.ctx.tasks.cancel(task_id)

    @Slot()
    def clearHistory(self) -> None:
        self.ctx.tasks.clear_history()
        self.ctx.state.clear_task_history()

    @Slot()
    def refresh(self) -> None:
        self.tasksChanged.emit()
        self.runningCountChanged.emit()

    # -- persistence -----------------------------------------------------------

    def _persist_started(self, task_id: int, _name: str) -> None:
        """Record in-flight tasks so a crash leaves an ``interrupted`` row."""
        info = self.ctx.tasks.info(task_id)
        if info is not None:
            try:
                self.ctx.state.record_task(info)
            except Exception:
                pass

    def _sweep_stale_outputs(self) -> None:
        """Delete orphaned OBrian tmp files from dirs we manage."""
        from obrian_desktop.core.outputs import cleanup_stale_outputs

        dirs = [self.ctx.state.root_dir, self.ctx.state.root_dir / "preprocessed"]
        try:
            dirs.append(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            pass
        try:
            cleanup_stale_outputs(dirs)
        except Exception:
            pass

    def _persist_terminal(self, task_id: int) -> None:
        info = self.ctx.tasks.info(task_id)
        if info is not None and info.get("status") in _TERMINAL:
            self.ctx.state.record_task(info)

    def _on_tasks_changed(self) -> None:
        self.tasksChanged.emit()
        self.runningCountChanged.emit()
