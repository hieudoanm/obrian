"""Visualization Studio controller — figures + interactive signal viewer."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject

from obrian_desktop.controllers.studio.runner import RunnerMixin
from obrian_desktop.controllers.studio.session import SessionMixin
from obrian_desktop.controllers.studio.viewer import ViewerMixin
from obrian_desktop.core.context import DesktopContext


class StudioController(SessionMixin, ViewerMixin, RunnerMixin, QObject):
    """Context property ``studioCtl`` — one facade for the page."""

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self.ctx = ctx
        self._files: list[dict[str, Any]] = []
        self._selected = ""
        self._figures: list[dict[str, Any]] = []
        self._info: dict[str, Any] = {}
        self._busy = False
        self._task: int | None = None
        self._view_task: int | None = None
        self._active_bench: Any = None
        self._v_offset = 0.0
        self._v_span = 10.0
        self._v_duration: float | None = None
        self._v_result: dict[str, Any] = {}
        self._v_available = False
        self._v_channels: list[str] | None = None
        self._compare: str | None = None
        self._wired = False
