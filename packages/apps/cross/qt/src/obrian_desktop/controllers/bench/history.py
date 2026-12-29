"""Benchmark run history — persisted runs, view, compare, delete."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.controllers.bench.history_rows import compare_row


class HistoryMixin:
    """History state lives on the controller (see ``__init__.py``)."""

    runsChanged = Signal()

    @Property("QVariantList", notify=runsChanged)
    def runs(self) -> list[dict[str, Any]]:
        return self.ctx.state.benchmark_runs()

    @Property("QVariantList", notify=runsChanged)
    def compareRows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for rid in self._compare_ids:
            run = self.ctx.state.benchmark_run(rid)
            if run is None:
                continue
            for m in (run.get("detail") or {}).get("models", []):
                rows.append(compare_row(run, m))
        return rows

    @Slot(str)
    def viewRun(self, run_id: str) -> None:
        run = self.ctx.state.benchmark_run(run_id)
        if run is None:
            return
        self._summary = list(run.get("summary") or [])
        brief = dict(run.get("recording") or {})
        brief["name"] = run.get("label", "")
        self._meta = {
            "status": run.get("status"),
            "recording": brief,
            "fingerprint": run.get("fingerprint"),
            "warnings": run.get("warnings") or [],
            "run_id": run_id,
            "created_at": run.get("created_at"),
            "n_recordings": 1,
        }
        self.resultChanged.emit()

    @Slot(str)
    def toggleCompareRun(self, run_id: str) -> None:
        if run_id in self._compare_ids:
            self._compare_ids.remove(run_id)
        else:
            self._compare_ids.append(run_id)
        self.runsChanged.emit()

    @Slot()
    def clearCompareRuns(self) -> None:
        self._compare_ids.clear()
        self.runsChanged.emit()

    @Slot(str)
    def deleteRun(self, run_id: str) -> None:
        self.ctx.state.delete_benchmark_run(run_id)
        if run_id in self._compare_ids:
            self._compare_ids.remove(run_id)
        self.runsChanged.emit()
