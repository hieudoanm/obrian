"""Recordings page controller — library grid, detail, import, signal preview."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import RecordingEntry

_SUPPORTED_SUFFIXES = {
    ".npy",
    ".npz",
    ".fif",
    ".edf",
    ".bdf",
    ".vhdr",
    ".snirf",
    ".nir",
    ".hdr",
}


def _entry_card(e: RecordingEntry) -> dict[str, Any]:
    path = Path(e.path)
    fmt = path.suffix.lstrip(".").lower() or "file"
    kind = (e.modality or fmt).upper() or "FILE"
    return {
        "id": e.id,
        "name": e.name,
        "badgeText": kind,
        "sub": f"{fmt} · {path.parent}",
        "added": f"Added {datetime.datetime.fromtimestamp(e.added_at).strftime('%b %d, %Y')}",
    }


class RecordingsController(QObject):
    itemsChanged = Signal()
    detailChanged = Signal()
    previewChanged = Signal()
    importProbeReady = Signal(str, str, str, str, str)  # name, modality, sfreq, ch, dur
    importRequested = Signal()
    errorOccurred = Signal(str)
    removeRequested = Signal(str)  # entry id

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._entries: list[RecordingEntry] = []
        self._query = ""
        self._recording_obj = None
        self._current: RecordingEntry | None = None
        self._pending_entry: RecordingEntry | None = None
        self._pending_entry_task: int | None = None
        self._pending_import: Path | None = None
        self._pending_import_task: int | None = None
        self._preview_task: int | None = None
        self._preview_names: list[str] = []
        self._preview_sfreq = 0.0
        self._preview_data: list[float] = []  # row-major ch*max_pts+t, decimated
        self._preview_shape = (0, 0)
        self._wired = False

    # -- library -----------------------------------------------------------------

    @Property(list, notify=itemsChanged)
    def items(self) -> list[dict[str, Any]]:
        return [_entry_card(e) for e in self._visible()]

    @Property(str, notify=itemsChanged)
    def countText(self) -> str:
        return f"{len(self._visible())} / {len(self._entries)} recordings"

    @Property(bool, notify=itemsChanged)
    def isEmpty(self) -> bool:
        return not self._entries

    def _visible(self) -> list[RecordingEntry]:
        query = self._query.strip().lower()
        if not query:
            return self._entries
        return [
            e
            for e in self._entries
            if query in " ".join([e.name, e.path, e.modality or ""]).lower()
        ]

    @Slot()
    def refresh(self) -> None:
        self._entries = self.ctx.state.recordings
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(f"{len(self._entries)} recordings")
        self.itemsChanged.emit()
        if self._current is not None and self.detailVisible:
            self.detailChanged.emit()

    @Slot(str)
    def setSearchText(self, text: str) -> None:
        self._query = text
        self.itemsChanged.emit()

    # -- detail --------------------------------------------------------------------

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._current is not None

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        e = self._current
        if e is None:
            return {
                "name": "",
                "meta": "",
                "findings": [],
                "previewEnabled": False,
                "removeEnabled": False,
            }
        return {
            "name": e.name,
            "meta": getattr(self, "_meta_text", "Reading metadata…"),
            "findings": getattr(self, "_findings", []),
            "previewEnabled": self._recording_obj is not None,
            "removeEnabled": True,
        }

    @Slot(str)
    def openRecording(self, entry_id: str) -> None:
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        self._current = entry
        self._recording_obj = None
        self._meta_text = "Reading metadata…"
        self._findings = []
        self._preview_data = []
        self.detailChanged.emit()
        self.previewChanged.emit()
        self._pending_entry_task = self.ctx.tasks.submit(
            lambda: self.ctx.sdk.load_recording(entry.path, entry.modality),
            name=f"inspect {entry.name}",
        )
        self._pending_entry = entry
        self._ensure_wired()

    @Slot()
    def closeDetail(self) -> None:
        self._current = None
        self._recording_obj = None
        self.detailChanged.emit()
        self.previewChanged.emit()

    @Slot()
    def requestRemove(self) -> None:
        if self._current is not None:
            self.removeRequested.emit(self._current.id)

    @Slot()
    def confirmRemove(self) -> None:
        if self._current is not None:
            self.ctx.state.remove_recording(self._current.id)
            self._current = None
            self._recording_obj = None
            self.refresh()
            self.closeDetail()

    def _ensure_wired(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_task_finished)
        self.ctx.tasks.task_failed.connect(self._on_task_failed)

    def _on_task_finished(self, task_id: int, result) -> None:
        # Recording inspect
        if task_id == self._pending_entry_task:
            self._pending_entry_task = None
            entry = self._pending_entry
            self._pending_entry = None
            if entry is not None and entry.id == (self._current.id if self._current else None):
                self._recording_obj = result
                self._fill_detail(entry, result)
                return
        # Import probe
        if task_id == self._pending_import_task:
            self._pending_import_task = None
            p = self._pending_import
            self._pending_import = None
            info = result.info()
            modality = info.get("modality") or "unknown"
            self._import_probe = (str(p), modality)
            self.importProbeReady.emit(
                p.name,
                info.get("modality") or "unknown",
                str(info.get("sampling_rate", "—")),
                str(info.get("n_channels", "—")),
                str(info.get("duration_s", "—")),
            )
            return
        # Signal preview
        if task_id == self._preview_task:
            self._preview_task = None
            names, sfreq, data = result
            self._preview_names = list(names)
            self._preview_sfreq = float(sfreq or 0.0)
            import numpy as np

            arr = np.asarray(data, dtype=np.float32)
            # Flatten row-major for QML; downsample columns to <= 800 pts.
            max_pts = 800
            if arr.shape[1] > max_pts:
                step = int(np.ceil(arr.shape[1] / max_pts))
                arr = arr[:, ::step]
                self._preview_sfreq = self._preview_sfreq / step if self._preview_sfreq else 0.0
            self._preview_shape = (int(arr.shape[0]), int(arr.shape[1]))
            self._preview_data = arr.reshape(-1).tolist()
            self.previewChanged.emit()

    def _on_task_failed(self, task_id: int, msg: str) -> None:
        if task_id == self._pending_entry_task:
            self._pending_entry_task = None
            entry = self._pending_entry
            self._pending_entry = None
            if self._current is not None and entry is not None and entry.id == self._current.id:
                self._meta_text = f"Failed to read recording:\n{msg}"
                self.detailChanged.emit()
            return
        if task_id == self._pending_import_task:
            self._pending_import_task = None
            self._pending_import = None
            self.errorOccurred.emit(f"Import failed: {msg}")
            return
        if task_id == self._preview_task:
            self._preview_task = None
            self.errorOccurred.emit(f"Preview failed: {msg}")

    def _fill_detail(self, entry: RecordingEntry, recording) -> None:
        info = recording.info()
        meta = (
            f"Modality: {info.get('modality', '—')}    "
            f"Sampling rate: {info.get('sampling_rate', '—')} Hz\n"
            f"Channels: {info.get('n_channels', '—')}    "
            f"Duration: {info.get('duration_s', '—')} s\n"
            f"Format: {info.get('source_format', '—')}    "
            f"Shape: {(info.get('metadata') or {}).get('shape', '—')}    "
            f"Units: {info.get('units') or '—'}\n"
            f"Path: {entry.path}"
        )
        self._meta_text = meta
        findings: list[dict[str, str]] = []
        try:
            raw = recording.findings()
        except Exception as e:
            raw = []
            findings.append({"text": f"Validation error: {e}", "kind": "neutral"})
        if not raw and not findings:
            findings.append({"text": "Valid", "kind": "success"})
        for f in raw:
            kind = {"error": "error", "warning": "warning"}.get(
                getattr(f, "severity", ""), "neutral"
            )
            txt = getattr(f, "message", str(f))
            findings.append({"text": f"{getattr(f, 'severity', '?')}: {txt}", "kind": kind})
        self._findings = findings
        self.detailChanged.emit()

    # -- signal preview ----------------------------------------------------------------

    @Property("QVariantList", notify=previewChanged)
    def previewChannels(self) -> list[str]:
        return self._preview_names

    @Property(float, notify=previewChanged)
    def previewSfreq(self) -> float:
        return self._preview_sfreq

    @Property("QVariantList", notify=previewChanged)
    def previewData(self) -> list[float]:
        return self._preview_data

    @Property(int, notify=previewChanged)
    def previewRows(self) -> int:
        return self._preview_shape[0]

    @Property(int, notify=previewChanged)
    def previewCols(self) -> int:
        return self._preview_shape[1]

    @Slot()
    def requestPreview(self) -> None:
        if self._recording_obj is None:
            return
        self._preview_task = self.ctx.tasks.submit(
            lambda: self.ctx.sdk.preview_channels(self._recording_obj),
            name="signal preview",
        )
        self._ensure_wired()

    @Slot()
    def openImport(self) -> None:
        self.importRequested.emit()

    # -- import -------------------------------------------------------------------------

    @Slot(str)
    def probeImport(self, path: str) -> None:
        p = Path(path)
        if p.suffix.lower() not in _SUPPORTED_SUFFIXES:
            self.errorOccurred.emit(
                f"Unsupported format '{p.suffix}'.\n\n"
                "Supported: .npy .npz .fif .edf .bdf .vhdr .snirf .nir .hdr"
            )
            return
        self._pending_import_task = self.ctx.tasks.submit(
            lambda: self.ctx.sdk.load_recording(p),
            name=f"import {p.name}",
        )
        self._pending_import = p
        self._ensure_wired()

    @Slot()
    def confirmImport(self) -> None:
        # Called by QML after the user accepts the probe dialog; the probe
        # result is stored so we can register with the probed modality.
        pending = getattr(self, "_import_probe", None)
        if pending is None:
            return
        path, modality = pending
        self._import_probe = None
        self.ctx.state.add_recording(path, modality=modality)
        self.refresh()
        set_status = getattr(self.ctx, "set_status", None)
        if callable(set_status):
            set_status(f"Imported {Path(path).name}")
        self.importProbeReady.emit("", "", "", "", "")  # close probe dialog
