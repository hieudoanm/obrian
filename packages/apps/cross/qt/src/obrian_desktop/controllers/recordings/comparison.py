"""Comparison controller — side-by-side metadata diff of two recordings."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.controllers.recordings import builders_rows as br
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext


class ComparisonController(QObject):
    comparisonChanged = Signal()
    comparePickerRequested = Signal()

    def __init__(self, ctx: DesktopContext, session: RecordingSession) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session

    @Property("QVariantList", notify=comparisonChanged)
    def compareCandidates(self) -> list[dict[str, str]]:
        e = self.session.current
        return [
            {"id": x.id, "name": x.name} for x in self.session.entries if e is None or x.id != e.id
        ]

    @Property(bool, notify=comparisonChanged)
    def comparisonVisible(self) -> bool:
        return self.session.compare_id is not None and self.session.current is not None

    @Property(str, notify=comparisonChanged)
    def comparisonTitle(self) -> str:
        if not self.comparisonVisible:
            return ""
        other = self.ctx.state.recording(self.session.compare_id or "")
        cur = self.session.current
        return f"{cur.name if cur else '?'}  ↔  {other.name if other else '?'}"

    @Property("QVariantList", notify=comparisonChanged)
    def comparisonRows(self) -> list[dict[str, Any]]:
        if not self.comparisonVisible:
            return []
        a, b = self.session.current, self.ctx.state.recording(self.session.compare_id or "")
        if a is None or b is None:
            return []
        return br.compare_rows(a, b)

    @Slot()
    def startCompare(self) -> None:
        if self.session.current is not None:
            self.comparePickerRequested.emit()

    @Slot(str)
    def pickCompare(self, entry_id: str) -> None:
        if self.session.current is None or entry_id == self.session.current.id:
            return
        if self.ctx.state.recording(entry_id) is None:
            return
        self.session.compare_id = entry_id
        self.comparisonChanged.emit()

    @Slot()
    def clearCompare(self) -> None:
        self.session.compare_id = None
        self.comparisonChanged.emit()

    def on_session_changed(self) -> None:
        self.comparisonChanged.emit()
