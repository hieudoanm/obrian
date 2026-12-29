"""Annotations controller — merged file+user event timeline, CRUD."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.controllers.recordings import builders_rows as br
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext


class AnnotationController(QObject):
    eventsChanged = Signal()

    def __init__(self, ctx: DesktopContext, session: RecordingSession) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session

    @Property("QVariantList", notify=eventsChanged)
    def eventRows(self) -> list[dict[str, Any]]:
        e = self.session.current
        if e is None:
            return []
        return br.event_rows(self.session.file_events, self.ctx.state.annotations_for(e.id))

    def _duration(self) -> float:
        insp = self.session.inspect or {}
        if insp.get("duration_s"):
            return float(insp["duration_s"])
        e = self.session.current
        return float(e.duration_s) if e and e.duration_s else 0.0

    @Slot(float, float, str)
    def addAnnotation(self, onset_s: float, duration_s: float, text: str) -> None:
        e = self.session.current
        if e is None:
            return
        text = (text or "").strip()
        if not text:
            self.session.errorOccurred.emit("Annotation text cannot be empty.")
            return
        if onset_s < 0 or duration_s < 0:
            self.session.errorOccurred.emit("Annotation times must be ≥ 0.")
            return
        duration = self._duration()
        if duration and onset_s > duration:
            self.session.errorOccurred.emit(
                f"Onset {onset_s:.2f} s is beyond the recording duration ({duration:.2f} s)."
            )
            return
        if self.ctx.state.add_annotation(e.id, onset_s, duration_s, text[:500]) is None:
            self.session.errorOccurred.emit("Could not save annotation.")
            return
        self.ctx.state.log("annotation_added", f"Annotation on {e.name} @ {onset_s:.2f}s")
        self.eventsChanged.emit()
        self._set_status("Annotation saved")

    @Slot(str, float, float, str)
    def updateAnnotation(self, ann_id: str, onset_s: float, duration_s: float, text: str) -> None:
        e = self.session.current
        if e is None:
            return
        text = (text or "").strip()
        if not text or onset_s < 0 or duration_s < 0:
            self.session.errorOccurred.emit("Annotation needs text and non-negative times.")
            return
        if (
            self.ctx.state.update_annotation(
                e.id, ann_id, onset_s=onset_s, duration_s=duration_s, text=text[:500]
            )
            is None
        ):
            self.session.errorOccurred.emit("Annotation not found.")
            return
        self.eventsChanged.emit()

    @Slot(str)
    def deleteAnnotation(self, ann_id: str) -> None:
        e = self.session.current
        if e is None:
            return
        if not self.ctx.state.delete_annotation(e.id, ann_id):
            self.session.errorOccurred.emit("Annotation not found.")
            return
        self.eventsChanged.emit()

    def on_session_changed(self) -> None:
        self.eventsChanged.emit()

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
