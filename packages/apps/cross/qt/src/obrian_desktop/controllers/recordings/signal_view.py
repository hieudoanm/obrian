"""Signal-viewer controller — windowed reads, pan/zoom, channel toggles."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Slot

from obrian_desktop.controllers.recordings.session import (
    MAX_VIEW_CHANNELS,
    MAX_VIEW_POINTS,
    RecordingSession,
    TaskRouter,
)
from obrian_desktop.controllers.recordings.signal_props import SignalViewerProps
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import RecordingEntry


class SignalController(SignalViewerProps, QObject):
    def __init__(self, ctx: DesktopContext, session: RecordingSession, router: TaskRouter) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._router = router
        router.handle("viewer", self._on_window)

    # ------------------------------------------------------------- helpers

    def _viewer(self):
        return self.session.viewer

    def _entry(self) -> RecordingEntry | None:
        return self.session.current

    def _duration(self) -> float:
        insp = self.session.inspect or {}
        if insp.get("duration_s"):
            return float(insp["duration_s"])
        e = self.session.current
        return float(e.duration_s) if e and e.duration_s else 0.0

    def _visible_names(self) -> list[str]:
        v = self._viewer()
        if v.visible is None:
            return list(v.all_names)
        return [n for n in v.all_names if n in v.visible]

    # ------------------------------------------------------------- window io

    def on_data_loaded(self) -> None:
        """Called by DetailController after inspect applies — load first window."""
        self._reset_window()
        self._submit_window()

    def _reset_window(self) -> None:
        duration = self._duration()
        v = self._viewer()
        v.span = min(10.0, duration) if duration else 10.0
        v.offset = 0.0
        v.result = {}

    def _submit_window(self) -> None:
        e = self._entry()
        insp = self.session.inspect or {}
        if e is None or not e.exists or not insp.get("ok"):
            return
        duration = self._duration()
        v = self._viewer()
        span = v.span if duration <= 0 else min(v.span, duration)
        start = min(v.offset, max(0.0, duration - span)) if duration else v.offset
        stop = start + span if duration else None
        names = self._visible_names()[:MAX_VIEW_CHANNELS]
        if not names:
            v.result = {"error": "No channels selected."}
            self.viewerChanged.emit()
            return
        v.req += 1
        req = v.req
        # Keep the previous frame visible while the new window loads.
        v.result = {**v.result, "loading": True, "error": ""}
        self.viewerChanged.emit()

        def work():
            return self.ctx.sdk.read_window(
                e.path,
                start_s=start,
                stop_s=stop,
                channel_names=names,
                max_points=MAX_VIEW_POINTS,
            )

        self._router.submit(f"viewer:{req}", work, name="signal window")

    def _on_window(self, kind: str, result: dict[str, Any], error: str | None) -> None:
        # Only the most recent request may paint — stale windows are dropped.
        try:
            req = int(kind.split(":", 1)[1])
        except (IndexError, ValueError):
            return
        if req != self._viewer().req:
            return
        self._viewer().result = {"error": error} if error is not None else dict(result or {})
        self.viewerChanged.emit()

    # ------------------------------------------------------------- slots

    @Slot()
    def viewerReset(self) -> None:
        self._viewer().offset = 0.0
        self._reset_window()
        self._submit_window()

    @Slot(float)
    def viewerPan(self, fraction: float) -> None:
        """Pan by ``fraction`` of the current window (negative = earlier)."""
        duration = self._duration()
        v = self._viewer()
        if duration <= 0:
            return
        v.offset = max(0.0, min(duration - v.span, v.offset - fraction * v.span))
        self.viewerChanged.emit()
        self._submit_window()

    @Slot(float)
    def viewerZoom(self, factor: float) -> None:
        """Zoom the time window: factor < 1 shrinks it (in), > 1 grows (out)."""
        duration = self._duration()
        v = self._viewer()
        if duration <= 0 or factor <= 0:
            return
        new_span = max(0.02, min(duration, v.span * factor))
        centre = v.offset + v.span / 2.0
        v.span = new_span
        v.offset = max(0.0, min(duration - new_span, centre - new_span / 2.0))
        self.viewerChanged.emit()
        self._submit_window()

    @Slot(str)
    def toggleChannelVisible(self, name: str) -> None:
        v = self._viewer()
        if v.visible is None:
            v.visible = set(v.all_names)
        if name in v.visible:
            v.visible.discard(name)
        elif len(v.visible) < MAX_VIEW_CHANNELS:
            v.visible.add(name)
        else:
            self.session.errorOccurred.emit(
                f"At most {MAX_VIEW_CHANNELS} channels can be shown at once."
            )
            return
        self.session.notify()
        self._submit_window()

    @Slot(bool)
    def setAllChannelsVisible(self, visible: bool) -> None:
        v = self._viewer()
        v.visible = None if visible else set()
        self.session.notify()
        self._submit_window()

    @Slot(bool)
    def setViewerNormalize(self, on: bool) -> None:
        self._viewer().normalize = on
        self.viewerChanged.emit()

    # ------------------------------------------------------------- plumbing

    def on_session_changed(self) -> None:
        self.viewerChanged.emit()
