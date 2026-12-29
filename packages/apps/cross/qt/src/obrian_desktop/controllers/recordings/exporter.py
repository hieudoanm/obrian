"""JSON/TSV export mixin for the recordings library controller."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Slot

from obrian_desktop.core.bids.events import annotations_to_events_tsv
from obrian_desktop.core.outputs import atomic_write_text


class ExportMixin:
    """Export slots; relies on TransferController's session/ctx/detail attrs."""

    @Slot()
    def requestExportMetadata(self) -> None:
        if self._detail is None:
            return
        e = self.session.current
        if e is None:
            return
        self._export_pending = (
            "metadata",
            self._detail.metadataJson,
            self._export_name("metadata"),
        )
        self.exportRequested.emit(*self._export_pending)

    @Slot()
    def requestExportAnnotations(self) -> None:
        e = self.session.current
        if e is None:
            return
        payload = json.dumps(self.ctx.state.annotation_export(e.id), indent=2)
        self._export_pending = ("annotations", payload, self._export_name("annotations"))
        self.exportRequested.emit(*self._export_pending)

    @Slot()
    def requestExportEventsTsv(self) -> None:
        e = self.session.current
        if e is None:
            return
        anns = self.ctx.state.annotations_for(e.id)
        if not anns:
            self.session.errorOccurred.emit("No annotations to export")
            return
        stem = e.name.rsplit(".", 1)[0]
        tsv = annotations_to_events_tsv(anns, sfreq=e.sfreq or None)
        self._export_pending = ("events.tsv", tsv, f"{stem}_events.tsv")
        self.exportRequested.emit(*self._export_pending)

    @Slot()
    def requestExportBids(self) -> None:
        """Ask the shell to pick a folder for a BIDS derivative export."""
        self.bidsExportRequested.emit()

    @Slot(str)
    def exportBidsDerivative(self, dest: str) -> None:
        """Write the current recording as a BIDS derivative dataset tree."""
        e = self.session.current
        if e is None:
            return
        try:
            from obrian_desktop.core.bids_export import export_bids

            rec = self.ctx.reader.load(e.path)
            root = export_bids(rec, dest)
        except Exception as exc:
            self.session.errorOccurred.emit(f"BIDS export failed: {exc}")
            return
        self.ctx.state.log("bids_exported", f"BIDS derivative for {e.name} → {root}")
        self._set_status(f"BIDS derivative → {Path(root).name}")

    def _export_name(self, kind: str) -> str:
        e = self.session.current
        stem = (e.name if e else "recording").rsplit(".", 1)[0]
        return f"{stem}-{kind}.json"

    @Slot(str)
    def confirmExport(self, dest: str) -> None:
        pending = self._export_pending
        self._export_pending = None
        if pending is None:
            return
        kind, payload, _ = pending
        path = Path(dest)
        try:
            atomic_write_text(path, payload)
        except OSError as exc:
            self.session.errorOccurred.emit(f"Export failed: {exc}")
            return
        name = self.session.current.name if self.session.current else "?"
        self.ctx.state.log("metadata_exported", f"Exported {kind} for {name}")
        self._set_status(f"Exported {path.name}")
