"""Benchmark Lab session — recording/model selection, config."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot


class SessionMixin:
    """Session state lives on the controller (see ``__init__.py``)."""

    recordingsChanged = Signal()
    modelsChanged = Signal()
    configChanged = Signal()
    errorOccurred = Signal(str)

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=recordingsChanged)
    def recordings(self) -> list[dict[str, Any]]:
        return [
            {
                "id": r.id,
                "name": r.name,
                "path": r.path,
                "modality": r.modality or "",
                "selected": r.id in self._selected_ids,
            }
            for r in self._recordings
        ]

    @Property(str, notify=recordingsChanged)
    def selectedId(self) -> str:
        return next(iter(sorted(self._selected_ids)), "")

    @Property(int, notify=recordingsChanged)
    def selectedCount(self) -> int:
        return len(self._selected_ids)

    @Property("QVariantList", notify=modelsChanged)
    def models(self) -> list[dict[str, Any]]:
        return self._models

    @Property(int, notify=configChanged)
    def warmupRuns(self) -> int:
        return self._warmup

    @Property(int, notify=configChanged)
    def measuredRuns(self) -> int:
        return self._measured

    @Property(str, notify=configChanged)
    def device(self) -> str:
        return self._device

    # -- slots -------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        self._recordings = [r for r in self.ctx.state.recordings if r.exists]
        self._selected_ids &= {r.id for r in self._recordings}
        self.recordingsChanged.emit()
        try:
            manifests = self.ctx.sdk.list_models(installed=True)
        except Exception:
            manifests = []
        self._models = [
            {
                "id": m.id,
                "name": getattr(m, "name", m.id),
                "version": str(getattr(m, "version", "")),
                "selected": m.id in self._selected_models,
            }
            for m in manifests
        ]
        self.modelsChanged.emit()
        self.runsChanged.emit()

    @Slot(str)
    def toggleRecording(self, entry_id: str) -> None:
        if entry_id in self._selected_ids:
            self._selected_ids.discard(entry_id)
        else:
            self._selected_ids.add(entry_id)
        self.recordingsChanged.emit()

    @Slot(str)
    def selectRecording(self, entry_id: str) -> None:
        """Exclusive selection — kept for single-recording callers/tests."""
        self._selected_ids = {entry_id} if entry_id else set()
        self.recordingsChanged.emit()

    @Slot("QVariantList")
    def setSelectedRecordings(self, ids: list[str]) -> None:
        """Replace the multi-selection (project handoff, tests)."""
        valid = {r.id for r in self.ctx.state.recordings if r.exists}
        self._selected_ids = {i for i in ids if i in valid}
        self.recordingsChanged.emit()

    @Slot()
    def selectAllRecordings(self) -> None:
        self._selected_ids = {r.id for r in self._recordings}
        self.recordingsChanged.emit()

    @Slot()
    def clearRecordings(self) -> None:
        self._selected_ids.clear()
        self.recordingsChanged.emit()

    @Slot(str)
    def toggleModel(self, model_id: str) -> None:
        if model_id in self._selected_models:
            self._selected_models.discard(model_id)
        else:
            self._selected_models.add(model_id)
        for m in self._models:
            m["selected"] = m["id"] in self._selected_models
        self.modelsChanged.emit()

    @Slot()
    def selectAllModels(self) -> None:
        self._selected_models = {m["id"] for m in self._models}
        for m in self._models:
            m["selected"] = True
        self.modelsChanged.emit()

    @Slot()
    def clearModels(self) -> None:
        self._selected_models.clear()
        for m in self._models:
            m["selected"] = False
        self.modelsChanged.emit()

    @Slot(int)
    def setWarmupRuns(self, n: int) -> None:
        self._warmup = max(0, n)
        self.configChanged.emit()

    @Slot(int)
    def setMeasuredRuns(self, n: int) -> None:
        self._measured = max(1, n)
        self.configChanged.emit()

    @Slot(str)
    def setDevice(self, device: str) -> None:
        self._device = device or "auto"
        self.configChanged.emit()

    # -- internals -----------------------------------------------------------------

    def _selected_entries(self) -> list[Any]:
        by_id = {r.id: r for r in self.ctx.state.recordings}
        return [by_id[i] for i in sorted(self._selected_ids) if i in by_id]
