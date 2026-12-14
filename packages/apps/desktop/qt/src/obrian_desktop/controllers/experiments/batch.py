"""Batch experiments — one model × many recordings → .obrian bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.controllers.experiments.batch_worker import execute_batch
from obrian_desktop.core.batch import ITEM_COMPLETED, format_summary


class BatchMixin:
    """Batch state lives on the controller (see ``__init__.py``)."""

    batchChanged = Signal()

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=batchChanged)
    def batchRecordings(self) -> list[dict[str, Any]]:
        return [
            {"id": e.id, "name": e.name, "selected": e.id in self._batch_sel}
            for e in self.ctx.state.recordings
        ]

    @Property(int, notify=batchChanged)
    def batchCount(self) -> int:
        return len(self._batch_sel)

    @Property("QVariantList", notify=batchChanged)
    def batchModels(self) -> list[dict[str, str]]:
        return self._model_options()

    @Property(str, notify=batchChanged)
    def batchModelId(self) -> str:
        return self._batch_model

    @Property(str, notify=batchChanged)
    def batchDevice(self) -> str:
        return self._batch_device

    @Property(str, notify=batchChanged)
    def batchOutput(self) -> str:
        return self._batch_output

    @Property(bool, notify=batchChanged)
    def batchRunning(self) -> bool:
        return self._batch_task is not None

    @Property("QVariantList", notify=batchChanged)
    def batchRows(self) -> list[dict[str, Any]]:
        return self._batch_rows

    @Property(str, notify=batchChanged)
    def batchSummary(self) -> str:
        return format_summary(self._batch_summary) if self._batch_summary else ""

    # -- slots -----------------------------------------------------------------

    @Slot(str)
    def toggleBatchRecording(self, entry_id: str) -> None:
        if entry_id in self._batch_sel:
            self._batch_sel.discard(entry_id)
        else:
            self._batch_sel.add(entry_id)
        self.batchChanged.emit()

    @Slot()
    def selectAllBatchRecordings(self) -> None:
        self._batch_sel = {e.id for e in self.ctx.state.recordings}
        self.batchChanged.emit()

    @Slot()
    def clearBatchRecordings(self) -> None:
        self._batch_sel.clear()
        self.batchChanged.emit()

    @Slot("QVariantList")
    def setBatchRecordings(self, ids: list[str]) -> None:
        """Replace the batch selection (project handoff, tests)."""
        valid = {e.id for e in self.ctx.state.recordings}
        self._batch_sel = {i for i in ids if i in valid}
        self.batchChanged.emit()

    @Slot(str)
    def setBatchModel(self, model_id: str) -> None:
        self._batch_model = model_id
        self.batchChanged.emit()

    @Slot(str)
    def setBatchDevice(self, device: str) -> None:
        self._batch_device = device or "auto"
        self.batchChanged.emit()

    @Slot(str)
    def setBatchOutput(self, path: str) -> None:
        self._batch_output = path
        self.batchChanged.emit()

    @Slot()
    def runBatch(self) -> None:
        if self._batch_task is not None:
            self.notifyRequested.emit("Busy", "A batch is already running.")
            return
        if not self._batch_sel or not self._batch_model:
            self.notifyRequested.emit("Incomplete", "Select recordings and an installed model.")
            return
        by_id = {e.id: e for e in self.ctx.state.recordings}
        targets = [by_id[i] for i in sorted(self._batch_sel) if i in by_id]
        if not targets:
            self.notifyRequested.emit("Empty", "Selected recordings no longer exist.")
            return
        out_dir = (
            Path(self._batch_output)
            if self._batch_output
            else self.ctx.sdk.runtime.config.results_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        self._batch_rows = []
        self._batch_summary = {}
        self.batchChanged.emit()
        self._batch_task = self.ctx.tasks.submit(
            lambda handle: execute_batch(
                self.ctx, handle, targets, self._batch_model, self._batch_device, out_dir
            ),
            name=f"batch {self._batch_model} ×{len(targets)}",
        )
        self._ensure_batch_wired()

    @Slot()
    def cancelBatch(self) -> None:
        if self._batch_task is not None:
            self.ctx.tasks.cancel(self._batch_task)

    # -- internals ---------------------------------------------------------------

    def _ensure_batch_wired(self) -> None:
        if getattr(self, "_batch_wired", False):
            return
        self._batch_wired = True
        self.ctx.tasks.task_finished.connect(self._on_batch_finished)
        self.ctx.tasks.task_failed.connect(self._on_batch_failed)

    def _on_batch_finished(self, task_id: int, result) -> None:
        if task_id != self._batch_task:
            return
        self._batch_task = None
        if not result.get("ok"):
            self.batchChanged.emit()
            self.errorOccurred.emit(str(result.get("error") or "Batch failed"))
            return
        items = result.get("items", [])
        self._batch_rows = [
            {
                "recording": it.get("source_name", "?"),
                "status": "ok" if it.get("status") == ITEM_COMPLETED else "error",
                "path": it.get("output") or "",
                "error": it.get("error") or "",
                "elapsed_s": it.get("elapsed_s", 0.0),
                "item_status": it.get("status", ""),
            }
            for it in items
        ]
        self._batch_summary = result.get("summary", {})
        for it in items:
            if it.get("status") == ITEM_COMPLETED and it.get("output"):
                self.ctx.state.log(
                    "inference_completed",
                    f"{self._batch_model} → {Path(it['output']).name}",
                )
        self._persist_batch(result)
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            status = self._batch_summary.get("status", "?")
            set_status(f"Batch {status}: {format_summary(self._batch_summary)}")
        self.batchChanged.emit()
        self._load_results()

    def _persist_batch(self, result: dict[str, Any]) -> None:
        """Store item outcomes so a partially completed batch survives restart."""
        try:
            self.ctx.state.save_batch_run(
                "experiments",
                result.get("summary", {}).get("status", "unknown"),
                result.get("items", []),
                params={"model": self._batch_model, "device": self._batch_device},
                summary=result.get("summary", {}),
            )
        except Exception:
            pass  # persistence must not mask the batch result

    def _on_batch_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._batch_task:
            return
        self._batch_task = None
        self.batchChanged.emit()
        self.errorOccurred.emit(f"Batch failed: {msg}")
