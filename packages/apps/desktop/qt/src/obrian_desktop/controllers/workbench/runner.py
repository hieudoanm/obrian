"""Workbench pipeline runner — background execution + derived registration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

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
        stem = Path(entry.name).stem
        dest = Path(out_dir) / f"{stem}_preprocessed.npy"
        written = export_npy(out, dest, ops=ops)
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
        }

    # -- task routing -------------------------------------------------------------------

    def _on_task_finished(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._run_task:
            return
        self._run_task = None
        self._busy = False
        if result.get("ok"):
            self._save_ops()
            self._register_derived(result)
        self._result = result
        self.resultChanged.emit()

    def _register_derived(self, result: dict[str, Any]) -> None:
        """Register the exported derivative, linked to its source recording."""
        entry = self._selected
        if entry is None or not result.get("path"):
            return
        ops = [dict(o, params=dict(o.get("params", {}))) for o in self._ops]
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
