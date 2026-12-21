"""Benchmark Lab controller — run obrian.benchmark.Benchmark from the GUI."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext


class BenchController(QObject):
    recordingsChanged = Signal()
    modelsChanged = Signal()
    configChanged = Signal()
    resultChanged = Signal()
    errorOccurred = Signal(str)

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._recordings: list[Any] = []
        self._selected: Any = None
        self._models: list[dict[str, Any]] = []
        self._selected_models: set[str] = set()
        self._warmup = 1
        self._measured = 3
        self._busy = False
        self._task: int | None = None
        self._active_bench: Any = None
        self._summary: list[dict[str, Any]] = []
        self._meta: dict[str, Any] = {}
        self._wired = False

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=recordingsChanged)
    def recordings(self) -> list[dict[str, Any]]:
        return [{"id": r.id, "name": r.name, "path": r.path} for r in self._recordings]

    @Property(str, notify=recordingsChanged)
    def selectedId(self) -> str:
        return self._selected.id if self._selected else ""

    @Property("QVariantList", notify=modelsChanged)
    def models(self) -> list[dict[str, Any]]:
        return self._models

    @Property(int, notify=configChanged)
    def warmupRuns(self) -> int:
        return self._warmup

    @Property(int, notify=configChanged)
    def measuredRuns(self) -> int:
        return self._measured

    @Property(bool, notify=resultChanged)
    def busy(self) -> bool:
        return self._busy

    @Property("QVariantList", notify=resultChanged)
    def summary(self) -> list[dict[str, Any]]:
        return self._summary

    @Property("QVariantMap", notify=resultChanged)
    def meta(self) -> dict[str, Any]:
        return dict(self._meta)

    # -- slots -------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        self._recordings = [r for r in self.ctx.state.recordings if r.exists]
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

    @Slot(str)
    def selectRecording(self, entry_id: str) -> None:
        self._selected = next((r for r in self.ctx.state.recordings if r.id == entry_id), None)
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

    @Slot()
    def run(self) -> None:
        if self._selected is None or not self._selected_models or self._busy:
            return
        ids = sorted(self._selected_models)
        cfg = {"warmup_runs": self._warmup, "measured_runs": self._measured}
        path = self._selected.path
        self._busy = True
        self.resultChanged.emit()
        self._task = self.ctx.tasks.submit(
            lambda handle: self._execute(handle, path, ids, cfg), name="benchmark"
        )
        self._wire()

    @Slot()
    def cancel(self) -> None:
        if self._task is not None:
            self.ctx.tasks.cancel(self._task)
        if self._active_bench is not None:
            self._active_bench.cancel()

    # -- internals -----------------------------------------------------------------

    def _execute(
        self, handle: Any, path: str, ids: list[str], cfg: dict[str, Any]
    ) -> dict[str, Any]:
        bench = self.ctx.sdk.make_benchmark(path, ids, **cfg)
        self._active_bench = bench
        try:
            if getattr(handle, "cancelled", False):
                bench.cancel()
            res = bench.run()
            return {
                "ok": True,
                "status": res.status,
                "summary": res.summary(),
                "recording": res.recording,
                "fingerprint": res.recording_fingerprint,
                "warnings": res.warnings,
            }
        finally:
            self._active_bench = None

    def _wire(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_done)
        self.ctx.tasks.task_failed.connect(self._on_failed)

    def _on_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        self._summary = result.get("summary", []) if result.get("ok") else []
        self._meta = {k: result.get(k) for k in ("status", "recording", "fingerprint", "warnings")}
        self.resultChanged.emit()
        if result.get("ok"):
            name = self._selected.name if self._selected else "recording"
            self.ctx.state.log("benchmark", f"Benchmark {result.get('status')} on {name}")

    def _on_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        self._meta = {"error": msg}
        self.resultChanged.emit()
        self.errorOccurred.emit(msg)
