"""Benchmark Lab runner — background sweeps, result persistence."""

from __future__ import annotations

import uuid
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.controllers.bench.serialize import serialize_result


class RunnerMixin:
    """Runner state lives on the controller (see ``__init__.py``)."""

    resultChanged = Signal()

    @Property(bool, notify=resultChanged)
    def busy(self) -> bool:
        return self._busy

    @Property("QVariantList", notify=resultChanged)
    def summary(self) -> list[dict[str, Any]]:
        return self._summary

    @Property("QVariantMap", notify=resultChanged)
    def meta(self) -> dict[str, Any]:
        return dict(self._meta)

    @Slot()
    def run(self) -> None:
        entries = self._selected_entries()
        ids = sorted(self._selected_models)
        if not entries or not ids or self._busy:
            return
        cfg = {
            "warmup_runs": self._warmup,
            "measured_runs": self._measured,
            "device": self._device,
        }
        self._busy = True
        self.resultChanged.emit()
        self._batch_id = uuid.uuid4().hex[:12]
        targets = [(e.id, e.path, e.name) for e in entries]
        self._task = self.ctx.tasks.submit(
            lambda handle: self._execute(handle, targets, ids, cfg), name="benchmark"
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
        self,
        handle: Any,
        targets: list[tuple[str, str, str]],
        ids: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        payloads: list[dict[str, Any]] = []
        for entry_id, path, name in targets:
            if getattr(handle, "cancelled", False):
                break
            entry = SimpleEntry(id=entry_id, path=path, name=name)
            bench = self.ctx.sdk.make_benchmark(path, ids, **cfg)
            self._active_bench = bench
            try:
                res = bench.run()
            finally:
                self._active_bench = None
            payloads.append(serialize_result(res, entry))
        cancelled = bool(getattr(handle, "cancelled", False))
        return {
            "ok": True,
            "runs": payloads,
            "batch_id": self._batch_id,
            "config": cfg,
            "cancelled": cancelled,
            "total": len(targets),
            "not_started": len(targets) - len(payloads),
        }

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
        payloads = result.get("runs", []) if result.get("ok") else []
        if payloads:
            self._persist(payloads, result.get("batch_id"), result.get("config", {}))
        statuses = [p["status"] for p in payloads]
        status = (
            "cancelled"
            if result.get("cancelled")
            or ("cancelled" in statuses and not any(s == "completed" for s in statuses))
            else "partial"
            if any(s != "completed" for s in statuses) or result.get("not_started")
            else "completed"
        )
        self._summary = [row for p in payloads for row in p["summary"]]
        first = payloads[0] if payloads else {}
        self._meta = {
            "status": status if payloads else result.get("status", "completed"),
            "recording": first.get("recording_brief", {}),
            "fingerprint": first.get("fingerprint", ""),
            "warnings": [w for p in payloads for w in p["warnings"]],
            "batch_id": result.get("batch_id", ""),
            "n_recordings": len(payloads),
            "total_recordings": result.get("total", len(payloads)),
            "not_started": result.get("not_started", 0),
            "recording_names": [p["entry"]["name"] for p in payloads],
            "error": None if payloads else result.get("error"),
        }
        self.resultChanged.emit()
        self.runsChanged.emit()
        if payloads:
            self.ctx.state.log(
                "benchmark",
                f"Benchmark {self._meta['status']} on {len(payloads)} recording(s)",
            )

    def _persist(self, payloads: list[dict[str, Any]], batch_id: str, cfg: dict[str, Any]) -> None:
        for p in payloads:
            entry = p["entry"]
            brief = dict(p.get("recording_brief") or {})
            brief.update({"id": entry["id"], "name": entry["name"], "path": entry["path"]})
            self.ctx.state.save_benchmark_run(
                status=p["status"],
                label=f"{entry['name']} × {len(p['summary'])} model(s)",
                config=p.get("config") or cfg,
                recording=brief,
                fingerprint=p.get("fingerprint", ""),
                summary=p["summary"],
                detail=p["detail"],
                warnings=p["warnings"],
                batch_id=batch_id,
            )

    def _on_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._task:
            return
        self._task = None
        self._busy = False
        self._meta = {"error": msg}
        self.resultChanged.emit()
        self.errorOccurred.emit(msg)


class SimpleEntry:
    """Minimal entry stand-in for serialization (id/name/path/modality)."""

    def __init__(self, id: str, path: str, name: str, modality: str = "") -> None:
        self.id, self.path, self.name, self.modality = id, path, name, modality
