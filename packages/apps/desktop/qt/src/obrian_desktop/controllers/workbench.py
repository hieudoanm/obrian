"""Preprocessing workbench controller — op pipeline builder + runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.preprocess import OPS, apply_ops, export_npy, op_label, preview


class WorkbenchController(QObject):
    recordingsChanged = Signal()
    pipelineChanged = Signal()
    resultChanged = Signal()
    errorOccurred = Signal(str)

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._recordings: list[Any] = []
        self._selected: Any = None
        self._ops: list[dict[str, Any]] = []
        self._out_dir = ""
        self._busy = False
        self._run_task: int | None = None
        self._result: dict[str, Any] = {}
        self._wired = False

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=recordingsChanged)
    def recordings(self) -> list[dict[str, Any]]:
        return [
            {"id": r.id, "name": r.name, "path": r.path, "format": r.format or ""}
            for r in self._recordings
        ]

    @Property(str, notify=recordingsChanged)
    def selectedId(self) -> str:
        return self._selected.id if self._selected else ""

    @Property("QVariantList", notify=pipelineChanged)
    def opSpecs(self) -> list[dict[str, Any]]:
        return [{"key": k, **v} for k, v in OPS.items()]

    @Property("QVariantList", notify=pipelineChanged)
    def ops(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "key": o["key"],
                "label": op_label(o),
                "spec": OPS.get(o["key"], {}).get("params", []),
                "params": {k: str(v) for k, v in o.get("params", {}).items()},
            }
            for i, o in enumerate(self._ops)
        ]

    @Property("QVariantMap", notify=pipelineChanged)
    def previewInfo(self) -> dict[str, Any]:
        if self._selected is None or not self._ops:
            return {}
        try:
            rec = self.ctx.reader.load(self._selected.path)
            return preview(rec, self._ops)
        except Exception:
            return {}

    @Property(str, notify=pipelineChanged)
    def outputDir(self) -> str:
        return self._out_dir

    @Property(bool, notify=resultChanged)
    def busy(self) -> bool:
        return self._busy

    @Property("QVariantMap", notify=resultChanged)
    def result(self) -> dict[str, Any]:
        return dict(self._result)

    # -- slots -------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        self._recordings = [r for r in self.ctx.state.recordings if r.exists]
        self.recordingsChanged.emit()

    @Slot(str)
    def selectRecording(self, entry_id: str) -> None:
        self._selected = next((r for r in self.ctx.state.recordings if r.id == entry_id), None)
        self._ops = self._load_saved_ops()
        self.pipelineChanged.emit()

    @Slot(str)
    def addOp(self, key: str) -> None:
        spec = OPS.get(key)
        if spec is None:
            return
        params = {p["key"]: p["default"] for p in spec["params"]}
        self._ops.append({"key": key, "params": params})
        self.pipelineChanged.emit()

    @Slot(int)
    def removeOp(self, index: int) -> None:
        if 0 <= index < len(self._ops):
            del self._ops[index]
            self.pipelineChanged.emit()

    @Slot(int, str, str)
    def updateOpParam(self, index: int, key: str, value: str) -> None:
        if not (0 <= index < len(self._ops)):
            return
        p = self._ops[index].setdefault("params", {})
        num = value.replace(".", "", 1).replace("-", "", 1)
        try:
            p[key] = float(value) if num.isdigit() else value
        except ValueError:
            p[key] = value
        self.pipelineChanged.emit()

    @Slot()
    def clearOps(self) -> None:
        self._ops = []
        self.pipelineChanged.emit()

    @Slot(str)
    def setOutputDir(self, path: str) -> None:
        self._out_dir = path
        self.pipelineChanged.emit()

    @Slot()
    def run(self) -> None:
        if self._selected is None or not self._ops or self._busy:
            return
        self._busy = True
        self.resultChanged.emit()
        ops = [dict(o, params=dict(o.get("params", {}))) for o in self._ops]
        self._run_task = self.ctx.tasks.submit(
            lambda: self._execute(self._selected.path, ops), name="preprocess"
        )
        self._wire()

    def _execute(self, path: str, ops: list[dict[str, Any]]) -> dict[str, Any]:
        rec = self.ctx.reader.load(path)
        out, log = apply_ops(rec, ops)
        out_dir = self._out_dir or str(self.ctx.state.root_dir / "preprocessed")
        stem = Path(self._selected.name).stem if self._selected else "recording"
        dest = Path(out_dir) / f"{stem}_preprocessed.npy"
        written = export_npy(out, dest, ops=ops)
        return {
            "ok": True,
            "path": str(written),
            "ops": log,
            "shape": list(out.shape or ()),
            "sampling_rate": out.sampling_rate,
            "n_channels": len(out.channel_names),
        }

    def _load_saved_ops(self) -> list[dict[str, Any]]:
        saved = (self._selected.metadata or {}).get("workbench_ops", []) if self._selected else []
        return [dict(o, params=dict(o.get("params", {}))) for o in saved]

    def _save_ops(self) -> None:
        if self._selected is not None:
            meta = dict(self._selected.metadata or {})
            meta["workbench_ops"] = [
                {"key": o["key"], "params": {k: str(v) for k, v in o.get("params", {}).items()}}
                for o in self._ops
            ]
            self.ctx.state.update_recording(self._selected.id, metadata=meta)

    def _wire(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_done)
        self.ctx.tasks.task_failed.connect(self._on_failed)

    def _on_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._run_task:
            return
        self._run_task = None
        self._busy = False
        if result.get("ok"):
            self._save_ops()
            self.ctx.state.log("preprocess", f"Preprocessed {self._selected.name}")
        self._result = result
        self.resultChanged.emit()

    def _on_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._run_task:
            return
        self._run_task = None
        self._busy = False
        self._result = {"ok": False, "error": msg}
        self.resultChanged.emit()
        self.errorOccurred.emit(msg)
