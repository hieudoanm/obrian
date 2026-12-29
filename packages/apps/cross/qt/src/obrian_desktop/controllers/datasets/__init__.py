"""Datasets page controller — registry, scanning, validation, file viewer."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject

from obrian_desktop.controllers.datasets.handlers import TaskHandlersMixin
from obrian_desktop.controllers.datasets.registry import RegistryMixin
from obrian_desktop.controllers.datasets.viewer import ViewerMixin
from obrian_desktop.core.context import DesktopContext


class DatasetsController(TaskHandlersMixin, RegistryMixin, ViewerMixin, QObject):
    """Context property ``datasetsCtl`` — one facade for the page.

    Signals are defined on the mixins that emit them.
    """

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self.ctx = ctx
        self._datasets: list[Any] = []
        self._selected: Any = None
        self._scan: dict[str, Any] | None = None
        self._scan_task: int | None = None
        self._verify_task: int | None = None
        self._validate_task: int | None = None
        self._validation: dict[str, Any] | None = None
        self._scan_cache: dict[str, dict[str, Any]] = {}
        self._file: dict[str, Any] | None = None
        self._vol: dict[str, Any] | None = None
        self._slice: dict[str, Any] | None = None
        self._slice_task: int | None = None
        self._slice_time = 0
        self._window: tuple[float | None, float | None] = (None, None)
        self.ctx.tasks.task_finished.connect(self._on_task_finished)
        self.ctx.tasks.task_failed.connect(self._on_task_failed)
