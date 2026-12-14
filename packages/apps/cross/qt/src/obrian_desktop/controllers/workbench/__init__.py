"""Preprocessing workbench controller — pipeline builder + runner."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject

from obrian_desktop.controllers.workbench.builder import BuilderMixin
from obrian_desktop.controllers.workbench.runner import RunnerMixin
from obrian_desktop.core.context import DesktopContext


class WorkbenchController(BuilderMixin, RunnerMixin, QObject):
    """Context property ``workbenchCtl`` — one facade for the page."""

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self.ctx = ctx
        self._recordings: list[Any] = []
        self._selected: Any = None
        self._ops: list[dict[str, Any]] = []
        self._out_dir = ""
        self._batch_ids: set[str] = set()
        self._busy = False
        self._run_task: int | None = None
        self._result: dict[str, Any] = {}
        self._wired = False
        self.ctx.tasks.task_finished.connect(self._on_task_finished)
        self.ctx.tasks.task_failed.connect(self._on_task_failed)
