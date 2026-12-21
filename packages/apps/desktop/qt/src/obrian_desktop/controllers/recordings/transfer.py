"""Import/export controller — file pickers, probes, batch import, JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

from obrian_desktop.controllers.recordings.formatting import fmt_duration, fmt_num, fmt_sfreq
from obrian_desktop.controllers.recordings.session import RecordingSession, TaskRouter
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.inspect import SUPPORTED_SUFFIXES, inspect_file


class TransferController(QObject):
    importProbeReady = Signal(str, str, str, str, str, str)  # name,mod,sfreq,ch,dur,fmt
    importRequested = Signal()
    importBatchDone = Signal(int, int)  # imported, failed
    exportRequested = Signal(str, str, str)  # kind, json payload, suggested name

    def __init__(
        self,
        ctx: DesktopContext,
        session: RecordingSession,
        router: TaskRouter,
        on_library_changed=None,
        detail=None,
    ) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._router = router
        self._on_library_changed = on_library_changed or (lambda: None)
        self._detail = detail
        self._pending_import: Path | None = None
        self._import_probe: tuple[str, dict[str, Any]] | None = None
        self._export_pending: tuple[str, str, str] | None = None
        router.handle("import_probe", self._on_probe_result)
        router.handle("batch", self._on_batch_import)

    # ------------------------------------------------------------- import

    @Slot()
    def requestImport(self) -> None:
        """Ask the shell to open the single-file import picker."""
        self.importRequested.emit()

    @Slot(str)
    def probeImport(self, path: str) -> None:
        """Single-file import with a confirmation dialog."""
        p = Path(path)
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            self.session.errorOccurred.emit(self._unsupported_message(p))
            return
        self._pending_import = p
        self._router.submit(
            "import_probe",
            lambda: self.ctx.sdk.inspect_file(p),
            name=f"probe {p.name}",
        )

    @staticmethod
    def _unsupported_message(p: Path) -> str:
        info = inspect_file(p)
        return info.get("error") or f"Unsupported format '{p.suffix}'."

    def _on_probe_result(self, kind: str, result: Any, error: str | None) -> None:
        p = self._pending_import
        self._pending_import = None
        if p is None:
            return
        if error is not None:
            self.session.errorOccurred.emit(f"Import failed: {error}")
            return
        meta = result or {}
        if not meta.get("ok"):
            self.session.errorOccurred.emit(f"Cannot import {p.name}:\n{meta.get('error')}")
            return
        self._import_probe = (str(p), meta)
        self.importProbeReady.emit(
            p.name,
            str(meta.get("modality") or "unknown"),
            fmt_sfreq(meta.get("sfreq")),
            fmt_num(meta.get("n_channels")),
            fmt_duration(meta.get("duration_s")),
            str(meta.get("format") or p.suffix.lstrip(".")),
        )

    @Slot()
    def confirmImport(self) -> None:
        pending = self._import_probe
        if pending is None:
            return
        path, meta = pending
        self._import_probe = None
        self._register_import(path, meta)
        self.importProbeReady.emit("", "", "", "", "", "")  # close probe dialog

    def _register_import(self, path: str, meta: dict[str, Any]) -> None:
        entry = self.ctx.state.add_recording(Path(path), meta=meta)
        self._on_library_changed()
        self._set_status(f"Imported {entry.name}")

    @Slot("QVariantList")
    def importPaths(self, paths: list[str]) -> None:
        """Batch import (multi-select dialog / drag & drop). No per-file dialog."""
        clean = [str(p) for p in paths if p]
        if not clean:
            return
        self._router.submit(
            "batch",
            lambda: [(p, self.ctx.sdk.inspect_file(p)) for p in clean],
            name=f"import {len(clean)} file(s)",
        )

    def _on_batch_import(self, kind: str, results: Any, error: str | None) -> None:
        if error is not None:
            self.session.errorOccurred.emit(f"Import failed: {error}")
            return
        ok = fail = 0
        errors: list[str] = []
        for path, meta in results or []:
            if meta.get("ok"):
                self._register_import(path, meta)
                ok += 1
            else:
                fail += 1
                errors.append(f"{Path(path).name}: {meta.get('error')}")
        self.importBatchDone.emit(ok, fail)
        if errors:
            shown = "\n".join(errors[:8])
            if len(errors) > 8:
                shown += f"\n… and {len(errors) - 8} more"
            self.session.errorOccurred.emit(f"Some files could not be imported:\n{shown}")
        if ok:
            self._set_status(f"Imported {ok} recording(s)" + (f", {fail} failed" if fail else ""))

    # ------------------------------------------------------------- export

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
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload)
        except OSError as exc:
            self.session.errorOccurred.emit(f"Export failed: {exc}")
            return
        name = self.session.current.name if self.session.current else "?"
        self.ctx.state.log("metadata_exported", f"Exported {kind} for {name}")
        self._set_status(f"Exported {path.name}")

    def on_session_changed(self) -> None:
        pass

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
