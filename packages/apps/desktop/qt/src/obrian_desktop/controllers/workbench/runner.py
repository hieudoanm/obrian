"""Workbench pipeline runner — background execution + derived registration."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.batch import (
    ITEM_CANCELLED,
    ITEM_COMPLETED,
    finish_item,
    new_item,
    skip_item,
    start_item,
    summarize,
)
from obrian_desktop.core.op_registry import pipeline_issues
from obrian_desktop.core.outputs import allocate_path
from obrian_desktop.core.preprocess import apply_ops, export_derivative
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
        extras = self._annotation_extras([self._selected])
        self._run_task = self.ctx.tasks.submit(
            lambda: self._execute(self._selected, ops, extras), name="preprocess"
        )

    def _annotation_extras(self, entries: list[Any]) -> dict[str, dict[str, Any]]:
        """User annotations per entry, fetched on the GUI thread for the worker."""
        out: dict[str, dict[str, Any]] = {}
        for e in entries:
            try:
                anns = self.ctx.state.annotations_for(e.id)
            except Exception:
                anns = []
            if anns:
                out[e.id] = {"annotations": anns}
        return out

    def _execute(
        self, entry: Any, ops: list[dict[str, Any]], extras: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        rec = self.ctx.reader.load(entry.path)
        out, log = apply_ops(rec, ops)
        out_dir = self._out_dir or str(self.ctx.state.root_dir / "preprocessed")
        written = export_derivative(
            out,
            self._dest_for(entry, out_dir, out),
            ops=ops,
            extra=(extras or {}).get(entry.id),
        )
        return self._result_row(entry, written, out, log, ops)

    def _dest_for(self, entry: Any, out_dir: str, rec: Any = None) -> Path:
        """Collision-safe derivative path — stable per recording, versioned on repeat."""
        from obrian_desktop.core.snirf_export import can_export_snirf

        stem = Path(entry.name).stem
        base = f"{stem}-{str(entry.id)[:8]}_preprocessed"
        ext = ".snirf" if rec is not None and can_export_snirf(rec) else ".npy"
        return allocate_path(out_dir, base, ext)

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
        self,
        handle: Any,
        entries: list[Any],
        ops: list[dict[str, Any]],
        extras: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run ``ops`` over ``entries`` under the standard batch contract.

        Every target gets an item record upfront — items never reached stay
        ``not_started`` and a cancelled run reports ``cancelled`` rather
        than success. Per-file failures are isolated; completed outputs are
        preserved.
        """
        out_dir = self._out_dir or str(self.ctx.state.root_dir / "preprocessed")
        items = [new_item(e.id, e.name, source_path=e.path, params={"ops": ops}) for e in entries]
        for entry, item in zip(entries, items, strict=True):
            if getattr(handle, "cancelled", False):
                break
            errors = [
                i for i in pipeline_issues(entry.modality or "", ops) if i["level"] == "error"
            ]
            if errors:
                skip_item(item, "; ".join(i["message"] for i in errors[:2]))
                continue
            start_item(item)
            try:
                rec = self.ctx.reader.load(entry.path)
                out, log = apply_ops(rec, ops)
                if getattr(handle, "cancelled", False):
                    item["status"] = ITEM_CANCELLED
                    item["finished_at"] = time.time()
                    continue
                written = export_derivative(
                    out,
                    self._dest_for(entry, out_dir, out),
                    ops=ops,
                    extra=(extras or {}).get(entry.id),
                )
                row = self._result_row(entry, written, out, log, ops)
                finish_item(
                    item,
                    ok=True,
                    output=row["path"],
                    warnings=[w for w in log if w.startswith("warning:")],
                )
                item["modality"] = row["modality"]
                item["ops_spec"] = ops
            except Exception as exc:  # per-file failure must not abort the batch
                finish_item(item, ok=False, error=str(exc))
        cancelled = bool(getattr(handle, "cancelled", False))
        return {
            "ok": True,
            "batch": True,
            "items": items,
            "summary": summarize(items, cancelled=cancelled),
        }

    @Slot(list)
    def runBatch(self, entry_ids: list[str]) -> None:
        wanted = [e for e in self._recordings if e.id in set(entry_ids)]
        if not wanted or not self._ops or self._busy:
            return
        self._busy = True
        self.resultChanged.emit()
        ops = [dict(o, params=dict(o.get("params", {}))) for o in self._ops]
        extras = self._annotation_extras(wanted)
        self._run_task = self.ctx.tasks.submit(
            lambda handle: self._execute_batch(handle, wanted, ops, extras),
            name="preprocess_batch",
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
            self._register_batch(result.get("items", []))
            self._persist_batch(result)
        elif result.get("ok"):
            self._save_ops()
            self._register_derived(result, self._selected)
        self._result = result
        self.resultChanged.emit()

    def _persist_batch(self, result: dict[str, Any]) -> None:
        """Store item outcomes so a partially completed batch survives restart."""
        try:
            self.ctx.state.save_batch_run(
                "workbench",
                result.get("summary", {}).get("status", "unknown"),
                result.get("items", []),
                params={"ops": [o.get("key") for o in self._ops]},
                summary=result.get("summary", {}),
            )
        except Exception:
            pass  # persistence must not mask the batch result

    def _register_batch(self, items: list[dict[str, Any]]) -> None:
        entries = {e.id: e for e in self._recordings}
        for item in items:
            if item.get("status") != ITEM_COMPLETED or not item.get("output"):
                continue
            entry = entries.get(item.get("source_id", ""))
            if entry is not None:
                self._register_derived(
                    {
                        "path": item["output"],
                        "modality": item.get("modality") or entry.modality,
                        "ops_spec": item.get("ops_spec") or self._ops,
                    },
                    entry,
                )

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
