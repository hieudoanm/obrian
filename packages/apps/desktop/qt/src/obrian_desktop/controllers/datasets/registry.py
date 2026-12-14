"""Dataset registry: list, add/remove, cached+verified scans, validation."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.bids import validate_dataset

_FILE_LIMIT = 500  # rows shown in the file list
_FINDING_LIMIT = 200  # findings kept in the validation payload


class RegistryMixin:
    """Registry state lives on the controller (see ``__init__.py``)."""

    datasetsChanged = Signal()
    detailChanged = Signal()
    validationChanged = Signal()
    errorOccurred = Signal(str)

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
            "participants": s.get("participants", []),
            "subjects": s.get("subjects", []),
            "sessions": s.get("sessions", []),
            "tasks": s.get("tasks", []),
            "runs": s.get("runs", []),
            "acquisitions": s.get("acquisitions", []),
            "modalities": s.get("modalities", {}),
            "datatypes": s.get("datatypes", {}),
            "n_files": s.get("n_files", 0),
            "n_meta": s.get("n_meta", 0),
            "skipped": s.get("skipped", 0),
            "scanning": self._scan_task is not None or self._verify_task is not None,
            "verifying": self._verify_task is not None,
            "truncated": s.get("truncated", False),
            "cancelled": s.get("cancelled", False),
            "n_duplicates": len(s.get("duplicates") or []),
            "n_missing": len(s.get("missing") or []),
            "error": s.get("error", ""),
        }

    @Property("QVariantList", notify=detailChanged)
    def files(self) -> list[dict[str, Any]]:
        return (self._scan or {}).get("files", [])[:_FILE_LIMIT]

    @Property("QVariantMap", notify=detailChanged)
    def hierarchy(self) -> dict[str, Any]:
        return (self._scan or {}).get("hierarchy") or {}

    @Property("QVariantMap", notify=validationChanged)
    def validation(self) -> dict[str, Any]:
        v = self._validation or {}
        findings = v.get("findings", [])
        return {
            "status": v.get("status", ""),
            "n_errors": v.get("n_errors", 0),
            "n_warnings": v.get("n_warnings", 0),
            "checked_at": v.get("checked_at", 0),
            "validator": v.get("validator", ""),
            "running": self._validate_task is not None,
            "error": v.get("error", ""),
            "findings": findings[:_FINDING_LIMIT],
            "n_findings": len(findings),
        }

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
        from pathlib import Path

        if not Path(path).expanduser().is_dir():
            self.errorOccurred.emit(f"Not a directory: {path}")
            return
        entry = self.ctx.state.add_dataset(path)
        self.refresh()
        self.selectDataset(entry.id)

    @Slot(str)
    def removeDataset(self, entry_id: str) -> None:
        self.ctx.state.remove_dataset(entry_id)
        self._scan_cache.pop(entry_id, None)
        if self._selected is not None and self._selected.id == entry_id:
            self._selected = None
            self._scan = self._file = self._vol = self._slice = None
            self._validation = None
            self.detailChanged.emit()
            self.sliceChanged.emit()
            self.validationChanged.emit()
        self.refresh()

    @Slot(str)
    def selectDataset(self, entry_id: str) -> None:
        ds = next((d for d in self.ctx.state.datasets if d.id == entry_id), None)
        if ds is None:
            return
        self._selected = ds
        self._scan = {"name": ds.name, "files": []}
        self._validation = None
        self._file = self._vol = self._slice = None
        self.detailChanged.emit()
        self.sliceChanged.emit()
        self.validationChanged.emit()
        self._load_scan(ds)

    @Slot(str)
    def rescanDataset(self, entry_id: str) -> None:
        ds = next((d for d in self.ctx.state.datasets if d.id == entry_id), None)
        if ds is None:
            return
        self.ctx.state.clear_dataset_scan(entry_id)
        self._scan_cache.pop(entry_id, None)
        if self._selected is not None and self._selected.id == entry_id:
            self.selectDataset(entry_id)
        else:
            self._scan_cache.pop(entry_id, None)
            self._run_scan(ds)

    @Slot()
    def cancelScan(self) -> None:
        for tid in (self._scan_task, self._verify_task):
            if tid is not None:
                self.ctx.tasks.cancel(tid)

    @Slot(str, str, result=bool)
    def relinkDataset(self, entry_id: str, new_root: str) -> bool:
        """Repoint a dataset whose folder moved; cached scan is dropped."""
        entry = self.ctx.state.relink_dataset(entry_id, new_root)
        if entry is None:
            self.errorOccurred.emit(f"Cannot relink to {new_root}")
            return False
        self._scan_cache.pop(entry_id, None)
        self.refresh()
        return True

    @Slot()
    def validateDataset(self) -> None:
        ds = self._selected
        if ds is None or self._validate_task is not None:
            return
        self._validation = {"status": "", "running": True, "findings": []}
        self.validationChanged.emit()
        self._validate_task = self.ctx.tasks.submit(
            lambda: validate_dataset(ds.root), name=f"validate {ds.name}"
        )
