"""Experiments page controller — run inference, saved results, detail view."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext


def _peek_bundle(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("result.json"))
    except Exception:
        return {}


def _short(obj: Any, limit: int = 400) -> str:
    try:
        s = json.dumps(obj, default=str)
    except Exception:
        s = str(obj)
    return s if len(s) <= limit else s[:limit] + "…"


class ExperimentsController(QObject):
    resultsChanged = Signal()
    detailChanged = Signal()
    runChanged = Signal()
    wizardChanged = Signal()
    errorOccurred = Signal(str)
    notifyRequested = Signal(str, str)

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._results: list[dict[str, Any]] = []
        self._paths: list[Path] = []
        self._selected: Path | None = None
        # Wizard state
        self._wiz_open = False
        self._wiz_rec_id = ""
        self._wiz_model_id = ""
        self._wiz_device = "auto"
        self._wiz_output = ""
        self._wiz_compat = ""
        self._wiz_progress = ""
        self._recording_obj = None
        self._manifest = None
        self._pending_rec: str | None = None
        self._pending_rec_task: int | None = None
        self._running_task: int | None = None
        self._results_error = ""
        self._t0 = 0.0
        self._wired = False

    # -- saved results ---------------------------------------------------------

    @Property(list, notify=resultsChanged)
    def results(self) -> list[dict[str, Any]]:
        return self._results

    @Property(str, notify=resultsChanged)
    def emptyText(self) -> str:
        return "No saved results — run an experiment to produce a .obrian bundle."

    @Property(str, notify=resultsChanged)
    def resultsError(self) -> str:
        return self._results_error

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._selected is not None

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        if self._selected is None:
            return {
                "title": "",
                "meta": "",
                "prov": "",
                "openEnabled": False,
                "exportEnabled": False,
            }
        path = self._selected
        meta = _peek_bundle(path)
        prov = meta.get("provenance") or {}
        lines = [
            f"File: {path}",
            f"Task: {meta.get('task', '—')}    "
            f"Duration: {meta.get('duration_seconds') or '—'} s    "
            f"Version: {meta.get('model_version', '—')}",
        ]
        if prov:
            dev = prov.get("device") or (prov.get("runtime") or {}).get("device")
            rec = prov.get("recording", prov.get("input", "—"))
            lines.append(f"Device: {dev or '—'}    Recording: {rec}")
        return {
            "title": meta.get("model", path.stem),
            "meta": "\n".join(lines),
            "prov": "Provenance: " + (_short(prov) if prov else "none recorded"),
            "openEnabled": True,
            "exportEnabled": True,
        }

    @Slot()
    def refresh(self) -> None:
        self._load_results()
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            running = (
                "running…" if self._running_task is not None else f"{len(self._results)} results"
            )
            set_status(running)

    def _results_dirs(self) -> list[Path]:
        dirs = []
        try:
            dirs.append(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            pass
        custom = self.ctx.state.settings.output_dir
        if custom:
            dirs.append(Path(custom))
        return dirs

    def _load_results(self) -> None:
        self._results = []
        self._paths = []
        self._results_error = ""
        seen = set()
        try:
            for d in self._results_dirs():
                if not d.is_dir():
                    continue
                for p in sorted(d.glob("*.obrian"), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p in seen:
                        continue
                    seen.add(p)
                    meta = _peek_bundle(p)
                    shape = meta.get("output_shape") or (meta.get("metadata") or {}).get(
                        "output_shape"
                    )
                    self._results.append(
                        {
                            "model": meta.get("model", p.stem),
                            "shape": str(shape) if shape else "—",
                            "duration": f"{meta.get('duration_seconds') or '—'} s",
                            "file": p.name,
                        }
                    )
                    self._paths.append(p)
        except Exception as e:
            self._results_error = str(e)
        self.resultsChanged.emit()

    @Slot(int)
    def selectResult(self, index: int) -> None:
        if index < 0:
            self._selected = None
            self.detailChanged.emit()
            return
        if index < len(self._paths):
            self._selected = self._paths[index]
            self.detailChanged.emit()

    @Slot()
    def openBundle(self) -> None:
        # QML FileDialog sets _picked_bundle then calls confirmOpenBundle().
        pass

    @Slot(str)
    def pickBundle(self, path: str) -> None:
        p = Path(path)
        if p.suffix == ".obrian" and p.exists():
            self._selected = p
            self.detailChanged.emit()

    @Slot()
    def exportCopy(self) -> None:
        # QML FileDialog sets _export_dest then calls confirmExport().
        pass

    @Slot(str)
    def confirmExport(self, dest: str) -> None:
        if self._selected is None or not dest:
            return
        import shutil

        shutil.copy2(self._selected, dest)
        self.ctx.state.log("experiment_saved", f"Exported {Path(dest).name}")
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(f"Exported to {dest}")

    # -- run wizard ---------------------------------------------------------------

    @Property(bool, notify=wizardChanged)
    def wizardVisible(self) -> bool:
        return self._wiz_open

    @Property("QVariantList", notify=wizardChanged)
    def recOptions(self) -> list[dict[str, str]]:
        return [{"id": e.id, "name": e.name} for e in self.ctx.state.recordings]

    @Property("QVariantList", notify=wizardChanged)
    def modelOptions(self) -> list[dict[str, str]]:
        try:
            installed = self.ctx.sdk.installed_ids()
            out = []
            for m in self.ctx.sdk.list_models():
                if m.id in installed:
                    out.append({"id": m.id, "name": m.name or m.id})
            return out
        except Exception:
            return []

    @Property(str, notify=wizardChanged)
    def wizardRecId(self) -> str:
        return self._wiz_rec_id

    @Property(str, notify=wizardChanged)
    def wizardModelId(self) -> str:
        return self._wiz_model_id

    @Property(str, notify=wizardChanged)
    def wizardDevice(self) -> str:
        return self._wiz_device

    @Property(str, notify=wizardChanged)
    def wizardOutput(self) -> str:
        return self._wiz_output

    @Property(str, notify=wizardChanged)
    def wizardCompat(self) -> str:
        return self._wiz_compat

    @Property(str, notify=wizardChanged)
    def wizardProgress(self) -> str:
        return self._wiz_progress

    @Property(bool, notify=runChanged)
    def running(self) -> bool:
        return self._running_task is not None

    @Slot()
    def openWizard(self) -> None:
        self._wiz_open = True
        self._wiz_rec_id = ""
        self._wiz_model_id = ""
        self._wiz_device = self.ctx.state.settings.default_device or "auto"
        try:
            self._wiz_output = str(self.ctx.sdk.runtime.config.results_dir)
        except Exception:
            self._wiz_output = ""
        self._wiz_compat = ""
        self._wiz_progress = ""
        self._recording_obj = None
        self._manifest = None
        self.wizardChanged.emit()

    @Slot()
    def closeWizard(self) -> None:
        self._wiz_open = False
        self.wizardChanged.emit()

    @Slot(str)
    def setWizardRec(self, entry_id: str) -> None:
        self._wiz_rec_id = entry_id
        self._recording_obj = None
        self._manifest = self.ctx.sdk.get_model(self._wiz_model_id) if self._wiz_model_id else None
        self._wiz_compat = ""
        self._wiz_progress = "Reading recording…"
        self._refresh_compat()
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        self._pending_rec_task = self.ctx.tasks.submit(
            lambda: self.ctx.sdk.load_recording(entry.path, entry.modality),
            name="load recording",
        )
        self._pending_rec = entry_id
        self._ensure_wired()

    @Slot(str)
    def setWizardModel(self, model_id: str) -> None:
        self._wiz_model_id = model_id
        self._manifest = self.ctx.sdk.get_model(model_id) if model_id else None
        self._refresh_compat()

    @Slot(str)
    def setWizardDevice(self, device: str) -> None:
        self._wiz_device = device

    @Slot(str)
    def setWizardOutput(self, path: str) -> None:
        self._wiz_output = path

    def _refresh_compat(self) -> None:
        if self._recording_obj is None or self._manifest is None:
            return
        try:
            report = self.ctx.sdk.inspect_compatibility(self._manifest, self._recording_obj)
        except Exception as e:
            self._wiz_compat = f"Compatibility check failed: {e}"
            self.wizardChanged.emit()
            return
        kind = {
            "compatible": "Compatible",
            "requires_preprocessing": "Compatible after preprocessing",
            "incompatible": "Incompatible",
            "unknown": "Unknown",
        }.get(report.status, report.status)
        details = "; ".join(f.message for f in report.findings[:3])
        self._wiz_compat = f"{kind}. {details}" if details else kind
        self.wizardChanged.emit()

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
        out_path = out_dir / f"{model_id}_{int(time.time())}.obrian"

        self._t0 = time.monotonic()
        self._wiz_progress = f"Running {model_id}…"
        self.wizardChanged.emit()
        self.runChanged.emit()

        def job():
            handle = self.ctx.sdk.load(model_id, device=device)
            try:
                result = self.ctx.sdk.encode(handle, self._recording_obj)
                saved = self.ctx.sdk.save_result(result, out_path)
                return {"result": result, "path": saved, "handle": handle}
            finally:
                try:
                    self.ctx.sdk.unload(model_id)
                except Exception:
                    pass

        self._running_task = self.ctx.tasks.submit(job, name=f"inference {model_id}")
        self._ensure_wired()
