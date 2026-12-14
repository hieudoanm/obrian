"""Model detail view + open/close (ModelsController mixin)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Slot

from obrian_desktop.controllers.models.cards import EMPTY_DETAIL, detail_map


class DetailMixin:
    """Detail properties + slots — expects ctx/_current/_compat_report/etc."""

    def _detail_visible(self) -> bool:
        return self._current is not None

    def _detail_map(self) -> dict[str, Any]:
        m = self._current
        if m is None:
            return dict(EMPTY_DETAIL)
        return detail_map(self.ctx, m, self._busy_label)

    def _recordings_list(self) -> list[dict[str, str]]:
        return [{"id": e.id, "name": e.name} for e in self.ctx.state.recordings]

    def _compat_report_list(self) -> list[dict[str, str]]:
        return self._compat_report

    @Slot(str)
    def openModel(self, model_id: str) -> None:
        manifest = next((m for m in self._manifests if m.id == model_id), None)
        if manifest is None:
            return
        self._current = manifest
        self._compat_report = []
        self._emit_detail()

    @Slot()
    def closeDetail(self) -> None:
        self._current = None
        self.detailChanged.emit()

    def _emit_detail(self) -> None:
        self.detailChanged.emit()
        self.compatChanged.emit()
