"""Workbench pipeline builder — source selection, op editing, configs."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.op_registry import OPS, op_label, pipeline_issues
from obrian_desktop.core.preprocess import preview


class BuilderMixin:
    """Builder state lives on the controller (see ``__init__.py``)."""

    recordingsChanged = Signal()
    pipelineChanged = Signal()
    errorOccurred = Signal(str)

    # -- props -----------------------------------------------------------------

    @Property("QVariantList", notify=recordingsChanged)
    def recordings(self) -> list[dict[str, Any]]:
        return [
            {
                "id": r.id,
                "name": r.name,
                "path": r.path,
                "format": r.format or "",
                "modality": r.modality or "",
            }
            for r in self._recordings
        ]

    @Property(str, notify=recordingsChanged)
    def selectedId(self) -> str:
        return self._selected.id if self._selected else ""

    @Property("QVariantList", notify=recordingsChanged)
    def batchIds(self) -> list[str]:
        return list(self._batch_ids)

    @Slot(str)
    def toggleBatch(self, entry_id: str) -> None:
        if entry_id in self._batch_ids:
            self._batch_ids.discard(entry_id)
        else:
            self._batch_ids.add(entry_id)
        self.recordingsChanged.emit()

    @Slot()
    def selectAllBatch(self) -> None:
        self._batch_ids = {r.id for r in self._recordings}
        self.recordingsChanged.emit()

    @Slot()
    def clearBatch(self) -> None:
        self._batch_ids.clear()
        self.recordingsChanged.emit()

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
                "enabled": o.get("enabled", True),
                "spec": OPS.get(o["key"], {}).get("params", []),
                "params": {k: str(v) for k, v in o.get("params", {}).items()},
            }
            for i, o in enumerate(self._ops)
        ]

    @Property("QVariantList", notify=pipelineChanged)
    def issues(self) -> list[dict[str, Any]]:
        if self._selected is None:
            return []
        return pipeline_issues(self._selected.modality or "", self._ops)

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

    @Property("QVariantList", notify=pipelineChanged)
    def pipelines(self) -> list[dict[str, Any]]:
        return self.ctx.state.pipelines()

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
        self._ops.append({"key": key, "params": params, "enabled": True})
        self.pipelineChanged.emit()

    @Slot(int)
    def removeOp(self, index: int) -> None:
        if 0 <= index < len(self._ops):
            del self._ops[index]
            self.pipelineChanged.emit()

    @Slot(int, int)
    def moveOp(self, index: int, direction: int) -> None:
        """Reorder: direction -1 = up, +1 = down."""
        j = index + (1 if direction > 0 else -1)
        if 0 <= index < len(self._ops) and 0 <= j < len(self._ops):
            self._ops[index], self._ops[j] = self._ops[j], self._ops[index]
            self.pipelineChanged.emit()

    @Slot(int, bool)
    def setOpEnabled(self, index: int, enabled: bool) -> None:
        if 0 <= index < len(self._ops):
            self._ops[index]["enabled"] = bool(enabled)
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

    # -- pipeline configs ------------------------------------------------------------

    @Slot(str)
    def savePipeline(self, name: str) -> None:
        rec = self.ctx.state.save_pipeline(name, self._ops)
        self.ctx.state.log("pipeline_saved", f"Saved pipeline '{rec['name']}'")
        self.pipelineChanged.emit()

    @Slot(str)
    def loadPipeline(self, pipeline_id: str) -> None:
        rec = next((p for p in self.ctx.state.pipelines() if p["id"] == pipeline_id), None)
        if rec is not None:
            self._ops = [dict(o, params=dict(o.get("params", {}))) for o in rec["ops"]]
            self.pipelineChanged.emit()

    @Slot(str)
    def deletePipeline(self, pipeline_id: str) -> None:
        self.ctx.state.delete_pipeline(pipeline_id)
        self.pipelineChanged.emit()

    # -- internals ---------------------------------------------------------------------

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
