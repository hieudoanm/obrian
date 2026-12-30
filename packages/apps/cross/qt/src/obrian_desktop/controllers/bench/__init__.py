"""Benchmark Lab controller — persistent multi-recording benchmark runs."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject

from obrian_desktop.controllers.bench.history import HistoryMixin
from obrian_desktop.controllers.bench.probe import ProbeMixin
from obrian_desktop.controllers.bench.runner import RunnerMixin
from obrian_desktop.controllers.bench.session import SessionMixin
from obrian_desktop.core.context import DesktopContext


class BenchController(SessionMixin, HistoryMixin, RunnerMixin, ProbeMixin, QObject):
    """Context property ``benchCtl`` — one facade for the page."""

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self.ctx = ctx
        self._recordings: list[Any] = []
        self._selected_ids: set[str] = set()
        self._models: list[dict[str, Any]] = []
        self._selected_models: set[str] = set()
        self._warmup = 1
        self._measured = 3
        self._device = "auto"
        self._busy = False
        self._task: int | None = None
        self._active_bench: Any = None
        self._summary: list[dict[str, Any]] = []
        self._meta: dict[str, Any] = {}
        self._compare_ids: list[str] = []
        self._batch_id = ""
        self._wired = False
        # probe/leaderboard state
        self._probe_csv = ""
        self._probe_rows: list[dict[str, Any]] = []
        self._probe_busy = False
        self._probe_error = ""
        self._probe_task: int | None = None
        self._lb_rows: list[dict[str, Any]] = []
        self._lb_history: list[dict[str, Any]] = []
        self._lb_meta = ""
