"""Background-task plumbing + run slot (ExperimentsController mixin)."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Slot

from obrian_desktop.core.outputs import allocate_path


class TaskMixin:
    """Task wiring + run() — expects ctx/_running_task/_pending_rec_task/etc."""

    def _ensure_wired(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_task_finished)
        self.ctx.tasks.task_failed.connect(self._on_task_failed)

    def _on_task_finished(self, task_id: int, result) -> None:
        if task_id == self._running_task:
            self._running_task = None
            self._wiz_progress = ""
            payload = result
            elapsed = time.monotonic() - self._t0
            res = payload["result"]
            path = payload["path"]
            self.ctx.state.log("inference_completed", f"{res.model} → {path.name} ({elapsed:.1f}s)")
            set_status = getattr(self.ctx, "set_status", None)
            if callable(set_status):
                set_status(f"Done in {elapsed:.1f}s — saved {path.name}")
            self.runChanged.emit()
            self.wizardChanged.emit()
            self.closeWizard()
            self._load_results()
            if self._paths:
                self.selectResult(0)
            return
        if task_id == self._pending_rec_task:
            self._pending_rec_task = None
            entry_id = self._pending_rec
            self._pending_rec = None
            if entry_id == self._wiz_rec_id:
                self._recording_obj = result
                self._wiz_progress = ""
                self._refresh_compat()

    def _on_task_failed(self, task_id: int, msg: str) -> None:
        if task_id == self._running_task:
            self._running_task = None
            self._wiz_progress = ""
            self.runChanged.emit()
            self.wizardChanged.emit()
            self.errorOccurred.emit(f"Inference failed: {msg}")
            return
        if task_id == self._pending_rec_task:
            self._pending_rec_task = None
            self._pending_rec = None
            self._wiz_progress = ""
            self._wiz_compat = f"Could not read recording: {msg}"
            self.wizardChanged.emit()

    @Slot()
    def run(self) -> None:
        if self._running_task is not None:
            self.notifyRequested.emit("Busy", "An experiment is already running.")
            return
        if not self._recording_obj or not self._wiz_model_id:
            self.notifyRequested.emit(
                "Incomplete", "Select both a recording and an installed model."
            )
            return
        model_id = self._wiz_model_id
        device = self._wiz_device or "auto"
        out_dir = (
            Path(self._wiz_output) if self._wiz_output else self.ctx.sdk.runtime.config.results_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        rec_entry = self.ctx.state.recording(self._wiz_rec_id) if self._wiz_rec_id else None
        rec_stem = Path(rec_entry.name).stem if rec_entry else "recording"
        base = f"{model_id}_{rec_stem}-{str(rec_entry.id)[:8] if rec_entry else 'run'}"
        out_path = allocate_path(out_dir, base, ".obrian")

        self._t0 = time.monotonic()
        self._wiz_progress = f"Running {model_id}…"
        self.wizardChanged.emit()
        self.runChanged.emit()

        def job():
            with self.ctx.models.lease(model_id, device=device) as handle:
                result = self.ctx.sdk.encode(handle, self._recording_obj)
                from obrian_desktop.core.model_input import stamp_result_manifest

                stamp_result_manifest(result, self._recording_obj, self._manifest)
                saved = self.ctx.sdk.save_result(result, out_path)
                return {"result": result, "path": saved, "handle": handle}

        self._running_task = self.ctx.tasks.submit(job, name=f"inference {model_id}")
        self._ensure_wired()
