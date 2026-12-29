"""File operations controller — remove, locate, relink, experiment hand-off."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

from obrian_desktop.controllers.recordings.probe import probe_entry
from obrian_desktop.controllers.recordings.session import RecordingSession, TaskRouter
from obrian_desktop.core.context import DesktopContext


class OperationsController(QObject):
    removeRequested = Signal(str)  # entry id
    locateRequested = Signal(str)  # absolute path
    relinkRequested = Signal(str)  # entry id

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
        self._pending_relink_id: str | None = None
        router.handle("relink", self._on_relink_probe)

    # ------------------------------------------------------------- file ops

    @Slot()
    def requestRemove(self) -> None:
        if self.session.current is not None:
            self.removeRequested.emit(self.session.current.id)

    @Slot()
    def confirmRemove(self) -> None:
        if self.session.current is not None:
            self.ctx.state.remove_recording(self.session.current.id)
            self._on_library_changed()
            if self._detail is not None:
                self._detail.closeDetail()

    @Slot()
    def requestLocate(self) -> None:
        e = self.session.current
        if e is not None and e.exists:
            self.locateRequested.emit(e.path)

    @Slot()
    def requestRelink(self) -> None:
        e = self.session.current
        if e is not None:
            self._pending_relink_id = e.id
            self.relinkRequested.emit(e.id)

    @Slot(str)
    def confirmRelink(self, new_path: str) -> None:
        entry_id = self._pending_relink_id
        self._pending_relink_id = None
        entry = self.ctx.state.recording(entry_id) if entry_id else self.session.current
        if entry is None:
            return
        p = Path(new_path).expanduser()
        if not p.is_file():
            self.session.errorOccurred.emit(f"File not found: {p}")
            return
        if self.ctx.state.relink_recording(entry.id, p) is None:
            self.session.errorOccurred.emit("Recording no longer in library.")
            return
        is_current = self.session.current is not None and self.session.current.id == entry.id
        if is_current:
            self.session.current = self.ctx.state.recording(entry.id)
            self.session.reset_detail()
            self._router.submit(
                "relink",
                lambda e=entry: probe_entry(self.ctx, e),
                name=f"re-inspect {p.name}",
            )
        self._on_library_changed()
        self._set_status(f"Relinked {p.name}")

    def _on_relink_probe(self, kind: str, result: Any, error: str | None) -> None:
        if error is not None:
            self.session.errorOccurred.emit(f"Relink inspection failed: {error}")
            return
        meta = dict(result or {})
        entry_id = self.session.current.id if self.session.current else None
        if self._detail is not None:
            self._detail.apply_probe(meta, entry_id=entry_id)
        else:
            self.session.notify()

    # ------------------------------------------------------------- hand-off

    @Slot()
    def useInExperiment(self) -> None:
        e = self.session.current
        if e is None:
            return
        ctl = getattr(self.ctx, "ctl_experiments", None)
        nav = getattr(self.ctx, "navigate", None)
        if ctl is not None and hasattr(ctl, "openWizard"):
            ctl.openWizard()
            if hasattr(ctl, "setWizardRec"):
                ctl.setWizardRec(e.id)
        if callable(nav):
            nav("experiments")

    def on_session_changed(self) -> None:
        pass

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
