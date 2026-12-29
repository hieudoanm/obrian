"""Studio runner — figure render task routing + viewer task routing."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal


class RunnerMixin:
    """Runner state lives on the controller (see ``__init__.py``)."""

    figuresChanged = Signal()

    @Property(bool, notify=figuresChanged)
    def busy(self) -> bool:
        return self._busy

    @Property("QVariantList", notify=figuresChanged)
    def figures(self) -> list[dict[str, Any]]:
        return self._figures

    @Property("QVariantMap", notify=figuresChanged)
    def info(self) -> dict[str, Any]:
        return dict(self._info)

    # -- internals -----------------------------------------------------------------

    def _wire(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_done)
        self.ctx.tasks.task_failed.connect(self._on_failed)

    def _on_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id == self._view_task:
            self._on_view_done(task_id, result)
            return
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        if result.get("ok"):
            self._figures = result.get("figures", [])
            self._info = {k: v for k, v in result.items() if k not in ("figures", "ok")}
        else:
            self._figures = []
            self._info = {"error": result.get("error", "visualisation failed")}
            self.errorOccurred.emit(self._info["error"])
        self.figuresChanged.emit()

    def _on_failed(self, task_id: int, msg: str) -> None:
        if task_id == self._view_task:
            self._view_task = None
            self._v_result = {"ok": False, "error": msg}
            self.viewerChanged.emit()
            return
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        self._figures = []
        self._info = {"error": msg}
        self.figuresChanged.emit()
        self.errorOccurred.emit(msg)
