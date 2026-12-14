"""Models page controller — catalogue grid, detail view, lifecycle, compat.

QML-facing properties/signals live here; behaviour lives in the mixins
(catalog/detail/lifecycle/compat/tasks).
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal

from obrian_desktop.controllers.models.catalog import CatalogMixin
from obrian_desktop.controllers.models.compat import CompatMixin
from obrian_desktop.controllers.models.detail import DetailMixin
from obrian_desktop.controllers.models.lifecycle import LifecycleMixin
from obrian_desktop.controllers.models.tasks import TaskOpsMixin
from obrian_desktop.core.context import DesktopContext


class ModelsController(
    CatalogMixin, DetailMixin, LifecycleMixin, CompatMixin, TaskOpsMixin, QObject
):
    modelsChanged = Signal()
    detailChanged = Signal()
    compatChanged = Signal()
    busyChanged = Signal()
    errorOccurred = Signal(str)
    removeRequested = Signal(str)  # model id — QML confirms, then calls confirmRemove()

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._manifests: list[Any] = []
        self._current: Any = None
        self._sort = "name"
        self._modality = ""
        self._status_filter = "all"
        self._query = ""
        self._pending_action: str | None = None
        self._busy_label = ""
        self._compat_pending: tuple[str, str] | None = None
        self._compat_task: int | None = None
        self._compat_report: list[dict[str, str]] = []
        self._catalog_error = ""
        self._task_callbacks: dict[int, tuple] = {}
        self._wired = False

    @Property(list, notify=modelsChanged)
    def models(self) -> list[dict[str, Any]]:
        return self._models_list()

    @Property(str, notify=modelsChanged)
    def countText(self) -> str:
        return self._count_text()

    @Property(str, notify=modelsChanged)
    def emptyText(self) -> str:
        return self._empty_text()

    @Property(str, notify=modelsChanged)
    def catalogError(self) -> str:
        return self._catalog_error

    @Property("QVariantList", notify=modelsChanged)
    def modalities(self) -> list[str]:
        return self._modalities_list()

    @Property("QVariantList", notify=modelsChanged)
    def statusFilters(self) -> list[str]:
        return self._status_filters_list()

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._detail_visible()

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        return self._detail_map()

    @Property("QVariantList", notify=compatChanged)
    def recordings(self) -> list[dict[str, str]]:
        return self._recordings_list()

    @Property("QVariantList", notify=compatChanged)
    def compatReport(self) -> list[dict[str, str]]:
        return self._compat_report_list()
