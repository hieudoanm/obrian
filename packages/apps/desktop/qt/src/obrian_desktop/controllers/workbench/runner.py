"""Workbench pipeline runner — background execution + derived registration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.op_registry import pipeline_issues
from obrian_desktop.core.outputs import allocate_path
from obrian_desktop.core.preprocess import apply_ops, export_npy
from obrian_desktop.core.provenance import build_provenance


class RunnerMixin:
    """Runner state lives on the controller (see ``__init__.py``)."""

    resultChanged = Signal()

    @Property(bool, notify=resultChanged)
    def busy(self) -> bool:
        return self._busy

    @Property("QVariantMap", notify=resultChanged)
    def result(self) -> dict[str, Any]:
        return dict(self._result)

    @Slot()
    def run(self) -> None:
        if self._selected is None or not self._ops or self._busy:
            return
        errors = [i for i in self.issues if i["level"] == "error"]
        if errors:
            self.errorOccurred.emit(
                "Pipeline has incompatible steps: " + "; ".join(i["message"] for i in errors[:3])
            )
            return
        self._busy = True
        self.resultChanged.emit()
        ops = [dict(o, params=dict(o.get("params", {}))) for o in self._ops]
        self._run_task = self.ctx.tasks.submit(
            lambda: self._execute(self._selected, ops), name="preprocess"
        )

    def _execute(self, entry: Any, ops: list[dict[str, Any]]) -> dict[str, Any]:
        rec = self.ctx.reader.load(entry.path)
        out, log = apply_ops(rec, ops)
        out_dir = self._out_dir or str(self.ctx.state.root_dir / "preprocessed")
        written = export_npy(out, self._dest_for(entry, out_dir), ops=ops)
        return self._result_row(entry, written, out, log, ops)

    def _dest_for(self, entry: Any, out_dir: str) -> Path:
        """Collision-safe derivative path — stable per recording, versioned on repeat."""
        stem = Path(entry.name).stem
        base = f"{stem}-{str(entry.id)[:8]}_preprocessed"
        return allocate_path(out_dir, base, ".npy")

    @staticmethod
    def _result_row(entry: Any, written: Path, out: Any, log: list, ops: list) -> dict:
        return {
            "ok": True,
            "path": str(written),
            "entry_id": entry.id,
            "entry_name": entry.name,
            "modality": out.modality or entry.modality,
            "ops": log,
            "shape": list(out.shape or ()),
            "sampling_rate": out.sampling_rate,
            "n_channels": len(out.channel_names),
            "ops_spec": ops,
        }

    def _execute_batch(
        self, handle: Any, entries: list[Any], ops: list[dict[str, Any]]
    ) -> dict[str, Any]:
        out_dir = self._out_dir or str(self.ctx.state.root_dir / "preprocessed")
        rows: list[dict[str, Any]] = []
        for entry in entries:
            if getattr(handle, "cancelled", False):
                break
            errors = [
                i for i in pipeline_issues(entry.modality or "", ops) if i["level"] == "error"
            ]
            if errors:
                rows.append(
                    {
                        "ok": False,
                        "entry_id": entry.id,
                        "entry_name": entry.name,
                        "error": "; ".join(i["message"] for i in errors[:2]),
                    }
                )
                continue
            try:
                rec = self.ctx.reader.load(entry.path)
                out, log = apply_ops(rec, ops)
                written = export_npy(out, self._dest_for(entry, out_dir), ops=ops)
                rows.append(self._result_row(entry, written, out, log, ops))
            except Exception as exc:  # per-file failure must not abort the batch
                rows.append(
                    {
                        "ok": False,
                        "entry_id": entry.id,
                        "entry_name": entry.name,
                        "error": str(exc),
                    }
                )
        done = sum(1 for r in rows if r.get("ok"))
        return {"ok": True, "batch": True, "results": rows, "done": done, "total": len(entries)}

    @Slot(list)
    def runBatch(self, entry_ids: list[str]) -> None:
        wanted = [e for e in self._recordings if e.id in set(entry_ids)]
        if not wanted or not self._ops or self._busy:
            return
        self._busy = True
        self.resultChanged.emit()
        ops = [dict(o, params=dict(o.get("params", {}))) for o in self._ops]
        self._run_task = self.ctx.tasks.submit(
            lambda handle: self._execute_batch(handle, wanted, ops), name="preprocess_batch"
        )

    @Slot()
    def cancel(self) -> None:
        if self._run_task is not None:
            self.ctx.tasks.cancel(self._run_task)

    # -- task routing -------------------------------------------------------------------

    def _on_task_finished(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._run_task:
            return
        self._run_task = None
        self._busy = False
        if result.get("ok") and result.get("batch"):
            self._save_ops()
            self._register_batch(result.get("results", []))
        elif result.get("ok"):
            self._save_ops()
            self._register_derived(result, self._selected)
        self._result = result
        self.resultChanged.emit()

    def _register_batch(self, rows: list[dict[str, Any]]) -> None:
        entries = {e.id: e for e in self._recordings}
        for row in rows:
            if not row.get("ok"):
                continue
            entry = entries.get(row.get("entry_id", ""))
            if entry is not None:
                self._register_derived(row, entry)

    def _register_derived(self, result: dict[str, Any], entry: Any) -> None:
        """Register the exported derivative, linked to its source recording."""
        if entry is None or not result.get("path"):
            return
        ops = result.get("ops_spec") or [
            dict(o, params=dict(o.get("params", {}))) for o in self._ops
        ]
        derived = self.ctx.state.add_recording(
            result["path"],
            modality=result.get("modality") or entry.modality,
            derived_from=entry.id,
            meta={
                "workbench_ops": ops,
                "provenance": build_provenance(
                    source_path=entry.path,
                    output_path=result["path"],
                    output_format="npy+json-sidecar",
                    method="obrian-desktop workbench",
                    params={"ops": ops},
                    source_kind=entry.modality or "",
                ),
            },
        )
        self.ctx.state.log("preprocess", f"Preprocessed {entry.name} → {derived.name}")

    def _on_task_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._run_task:
            return
        self._run_task = None
        self._busy = False
        self._result = {"ok": False, "error": msg}
        self.resultChanged.emit()
        self.errorOccurred.emit(msg)
