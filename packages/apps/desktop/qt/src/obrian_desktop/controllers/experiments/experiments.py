"""Experiments page controller — run inference, saved results, detail view."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal

from obrian_desktop.controllers.experiments.batch import BatchMixin
from obrian_desktop.controllers.experiments.compare import CompareMixin
from obrian_desktop.controllers.experiments.results import ResultsMixin
from obrian_desktop.controllers.experiments.tasks import TaskMixin
from obrian_desktop.controllers.experiments.wizard import WizardMixin
from obrian_desktop.core.context import DesktopContext


class ExperimentsController(
    BatchMixin, CompareMixin, ResultsMixin, WizardMixin, TaskMixin, QObject
):
    resultsChanged = Signal()
    detailChanged = Signal()
    runChanged = Signal()
    wizardChanged = Signal()
    errorOccurred = Signal(str)
    notifyRequested = Signal(str, str)

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._results: list[dict[str, Any]] = []
        self._paths: list[Path] = []
        self._selected: Path | None = None
        # Wizard state
        self._wiz_open = False
        self._wiz_rec_id = ""
        self._wiz_model_id = ""
        self._wiz_device = "auto"
        self._wiz_output = ""
        self._wiz_compat = ""
        self._wiz_input: dict = {}
        self._wiz_progress = ""
        self._recording_obj = None
        self._manifest = None
        self._pending_rec: str | None = None
        self._pending_rec_task: int | None = None
        self._running_task: int | None = None
        self._results_error = ""
        self._t0 = 0.0
        self._wired = False
        # Batch state
        self._batch_sel: set[str] = set()
        self._batch_model = ""
        self._batch_device = "auto"
        self._batch_output = ""
        self._batch_task: int | None = None
        self._batch_rows: list[dict[str, Any]] = []
        self._batch_summary: dict[str, Any] = {}
        self._batch_wired = False
        self._compare_idx: set[int] = set()

    # -- saved results ---------------------------------------------------------

    @Property(list, notify=resultsChanged)
    def results(self) -> list[dict[str, Any]]:
        return self._results_list()

    @Property(str, notify=resultsChanged)
    def emptyText(self) -> str:
        return self._empty_text()

    @Property(str, notify=resultsChanged)
    def resultsError(self) -> str:
        return self._results_error

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._detail_visible()

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        return self._detail_map()

    # -- run wizard ---------------------------------------------------------------

    @Property(bool, notify=wizardChanged)
    def wizardVisible(self) -> bool:
        return self._wiz_open

    @Property("QVariantList", notify=wizardChanged)
    def recOptions(self) -> list[dict[str, str]]:
        return self._rec_options()

    @Property("QVariantList", notify=wizardChanged)
    def modelOptions(self) -> list[dict[str, str]]:
        return self._model_options()

    @Property(str, notify=wizardChanged)
    def wizardRecId(self) -> str:
        return self._wiz_rec_id

    @Property(str, notify=wizardChanged)
    def wizardModelId(self) -> str:
        return self._wiz_model_id

    @Property(str, notify=wizardChanged)
    def wizardDevice(self) -> str:
        return self._wiz_device

    @Property(str, notify=wizardChanged)
    def wizardOutput(self) -> str:
        return self._wiz_output

    @Property(str, notify=wizardChanged)
    def wizardCompat(self) -> str:
        return self._wiz_compat

    @Property("QVariantMap", notify=wizardChanged)
    def wizardInputInfo(self):
        return self._wiz_input

    @Property(str, notify=wizardChanged)
    def wizardProgress(self) -> str:
        return self._wiz_progress

    @Property(bool, notify=runChanged)
    def running(self) -> bool:
        return self._running_task is not None
