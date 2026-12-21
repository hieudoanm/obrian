"""Datasets page controller — dataset registry, BIDS/plain scanning, viewer."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.bids import scan_dataset
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.volume import inspect_volume, read_slice

_FILE_LIMIT = 500  # rows shown in the file list
_SLICE_KEYS = ("ok", "axis", "index", "max_index", "png_b64", "min", "max", "mean", "error")


class DatasetsController(QObject):
    datasetsChanged = Signal()
    detailChanged = Signal()
    sliceChanged = Signal()
    errorOccurred = Signal(str)

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._datasets: list[Any] = []
        self._selected: Any = None
        self._scan: dict[str, Any] | None = None
        self._scan_task: int | None = None
        self._file: dict[str, Any] | None = None
        self._vol: dict[str, Any] | None = None
        self._slice: dict[str, Any] | None = None
        self._wired: set[str] = set()

    # -- dataset registry -----------------------------------------------------

    @Property(list, notify=datasetsChanged)
    def datasets(self) -> list[dict[str, Any]]:
        return [
            {"id": d.id, "name": d.name, "root": d.root, "kind": d.kind} for d in self._datasets
        ]

    @Property(str, notify=datasetsChanged)
    def countText(self) -> str:
        n = len(self._datasets)
        return f"{n} dataset{'s' if n != 1 else ''}"

    @Property(str, notify=detailChanged)
    def selectedId(self) -> str:
        return self._selected.id if self._selected is not None else ""

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._selected is not None

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        s = self._scan or {}
        return {
            "name": s.get("name", ""),
            "is_bids": s.get("is_bids", False),
            "bids_version": s.get("bids_version", ""),
            "subjects": s.get("subjects", []),
            "sessions": s.get("sessions", []),
            "modalities": s.get("modalities", {}),
            "n_files": s.get("n_files", 0),
            "skipped": s.get("skipped", 0),
            "scanning": self._scan_task is not None,
        }

    @Property("QVariantList", notify=detailChanged)
    def files(self) -> list[dict[str, str]]:
        return (self._scan or {}).get("files", [])[:_FILE_LIMIT]

    # -- file / volume viewer ---------------------------------------------------

    @Property("QVariantMap", notify=sliceChanged)
    def fileInfo(self) -> dict[str, Any]:
        f = self._file or {}
        return {k: f.get(k) for k in ("path", "name", "kind", "modality", "rel")}

    @Property("QVariantMap", notify=sliceChanged)
    def volumeInfo(self) -> dict[str, Any]:
        return dict(self._vol or {})

    @Property("QVariantMap", notify=sliceChanged)
    def sliceInfo(self) -> dict[str, Any]:
        s = self._slice or {}
        return {k: s.get(k) for k in _SLICE_KEYS}

    # -- slots ------------------------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        self._datasets = list(self.ctx.state.datasets)
        self.datasetsChanged.emit()
        if self._selected is not None:
            self.selectDataset(self._selected.id)

    @Slot(str)
    def addDataset(self, path: str) -> None:
        if not path:
            return
        scan = scan_dataset(path)
        if not scan.get("ok"):
            self.errorOccurred.emit(scan.get("error") or "Cannot scan folder")
            return
        entry = self.ctx.state.add_dataset(path, kind="bids" if scan.get("is_bids") else "")
        self.ctx.state.log("dataset_added", f"Dataset {entry.name}")
        self.refresh()
        self.selectDataset(entry.id)

    @Slot(str)
    def removeDataset(self, entry_id: str) -> None:
        self.ctx.state.remove_dataset(entry_id)
        if self._selected is not None and self._selected.id == entry_id:
            self._selected = None
            self._scan = self._file = self._vol = self._slice = None
            self.detailChanged.emit()
            self.sliceChanged.emit()
        self.refresh()

    @Slot(str)
    def selectDataset(self, entry_id: str) -> None:
        ds = next((d for d in self.ctx.state.datasets if d.id == entry_id), None)
        if ds is None:
            return
        self._selected = ds
        self._scan = {"name": ds.name, "files": []}
        self._file = self._vol = self._slice = None
        self.detailChanged.emit()
        self.sliceChanged.emit()
        self._scan_task = self.ctx.tasks.submit(
            lambda: scan_dataset(ds.root), name=f"scan {ds.name}"
        )
        self._wire("scan")

    @Slot(str)
    def openFile(self, path: str) -> None:
        f = next((x for x in (self._scan or {}).get("files", []) if x["path"] == path), None)
        if f is None:
            return
        self._file = f
        self._vol = inspect_volume(path) if f["kind"] == "volume" else None
        self._slice = None
        if self._vol and self._vol.get("ok"):
            self._request_slice("axial", self._vol["shape"][2] // 2)
        self.sliceChanged.emit()

    @Slot(str)
    def setSliceAxis(self, axis: str) -> None:
        mid = (self._slice or {}).get("max_index")
        if isinstance(mid, int):
            self._request_slice(axis, mid // 2)

    @Slot(int)
    def setSliceIndex(self, index: int) -> None:
        self._request_slice((self._slice or {}).get("axis", "axial"), index)

    # -- internals ----------------------------------------------------------------

    def _request_slice(self, axis: str, index: int) -> None:
        path = (self._file or {}).get("path", "")
        if not path:
            return
        self._slice_task = self.ctx.tasks.submit(
            lambda: read_slice(path, axis=axis, index=index), name="volume slice"
        )
        self._wire("slice")

    def _wire(self, name: str) -> None:
        if name in self._wired:
            return
        self._wired.add(name)
        if name == "scan":
            self.ctx.tasks.task_finished.connect(self._on_scan_done)
            self.ctx.tasks.task_failed.connect(self._on_scan_failed)
        else:
            self.ctx.tasks.task_finished.connect(self._on_slice_done)

    def _on_scan_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._scan_task:
            return
        self._scan_task = None
        self._scan = result
        self.detailChanged.emit()

    def _on_scan_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._scan_task:
            return
        self._scan_task = None
        self._scan = {"name": "", "files": [], "error": msg}
        self.detailChanged.emit()

    def _on_slice_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._slice_task or self._slice_task is None:
            return
        self._slice_task = None
        self._slice = result if result.get("ok") else {"ok": False, "error": result.get("error")}
        self.sliceChanged.emit()
