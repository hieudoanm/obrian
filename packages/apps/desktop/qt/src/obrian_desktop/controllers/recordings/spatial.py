"""Spatial controller — channel-position projection for the topo view."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal

from obrian_desktop.controllers.recordings import builders_rows as br
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext


class SpatialController(QObject):
    spatialChanged = Signal()

    def __init__(self, ctx: DesktopContext, session: RecordingSession) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session

    @Property(bool, notify=spatialChanged)
    def spatialAvailable(self) -> bool:
        return bool((self.session.inspect or {}).get("has_positions"))

    @Property("QVariantList", notify=spatialChanged)
    def spatialNames(self) -> list[str]:
        return br.spatial_names(self.spatialPoints)

    @Property("QVariantList", notify=spatialChanged)
    def spatialPoints(self) -> list[dict[str, Any]]:
        return br.spatial_points(self.session.inspect)

    def on_session_changed(self) -> None:
        self.spatialChanged.emit()
