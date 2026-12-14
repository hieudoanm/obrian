"""Derived-recording controller — export the current viewer window."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.controllers.recordings.session import RecordingSession, TaskRouter
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import RecordingEntry


class DeriveController(QObject):
    deriveDialogRequested = Signal()
    estimateChanged = Signal()

    def __init__(self, ctx: DesktopContext, session: RecordingSession, router: TaskRouter) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._router = router
        self._pending: tuple[str, float, float] | None = None
        router.handle("derive", self._on_derived)

    @Property(int, notify=estimateChanged)
    def deriveEstimate(self) -> int:
        """Lower-bound sample count of the window being derived (preview size)."""
        r = self.session.viewer.result or {}
        return int(r.get("rows") or 0) * int(r.get("cols") or 0)

    @Slot()
    def requestDerive(self) -> None:
        """Offer 'save current viewer window as a new recording'."""
        e = self.session.current
        r = self.session.viewer.result or {}
        if e is None or not e.exists or not r.get("data"):
            self.session.errorOccurred.emit("Open a recording and load the signal view first.")
            return
        self._pending = (e.id, float(r.get("t0") or 0.0), float(r.get("t1") or 0.0))
        self.deriveDialogRequested.emit()

    @Slot(str)
    def confirmDerive(self, dest: str) -> None:
        pending = self._pending
        if pending is None:
            return
        entry_id, start_s, stop_s = pending
        self._pending = None
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        path = Path(dest)
        if path.suffix.lower() != ".npy":
            path = path.with_suffix(".npy")
        self._router.submit(
            "derive",
            lambda: self._derive_work(entry, path, start_s, stop_s),
            name=f"derive {entry.name}",
        )

    def _derive_work(self, entry: RecordingEntry, dest: Path, start_s: float, stop_s: float) -> str:
        from obrian_desktop.core.inspect import extract_window
        from obrian_desktop.core.outputs import atomic_save_npy, atomic_write_text

        win = extract_window(entry.path, start_s=start_s, stop_s=stop_s)
        import numpy as np

        written = atomic_save_npy(dest, np.asarray(win["data"], dtype=np.float32))
        sidecar = {
            "sampling_rate": win["sfreq"],
            "modality": entry.modality or "unknown",
            "units": win.get("units"),
            "channel_names": win["names"],
            "subject": entry.subject,
            "session": entry.session,
            "task": entry.task,
            "derived_from": {
                "path": entry.path,
                "start_s": start_s,
                "stop_s": stop_s,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        }
        sidecar = {k: v for k, v in sidecar.items() if v is not None}
        atomic_write_text(written.with_suffix(".npy.json"), json.dumps(sidecar, indent=2))
        return str(written)

    def _on_derived(self, kind: str, dest_str: Any, error: str | None) -> None:
        if error is not None:
            self.session.errorOccurred.emit(f"Could not create derived recording: {error}")
            return
        dest = Path(str(dest_str))
        meta = self.ctx.sdk.inspect_file(dest)
        parent_id = self.session.current.id if self.session.current else None
        entry = self.ctx.state.add_recording(dest, meta=meta, derived_from=parent_id)
        self.session.notify()
        self._set_status(f"Saved derived recording {entry.name}")

    def on_session_changed(self) -> None:
        self.estimateChanged.emit()

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
