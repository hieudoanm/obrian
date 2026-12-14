"""Studio interactive signal viewer — windowed reads, pan/zoom."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot

from obrian_desktop.core.studio_signal import MAX_VIEW_POINTS


class ViewerMixin:
    """Viewer state lives on the controller (see ``__init__.py``)."""

    viewerChanged = Signal()

    # -- props -----------------------------------------------------------------

    @Property(bool, notify=viewerChanged)
    def viewerAvailable(self) -> bool:
        return self._v_available

    @Property("QVariantMap", notify=viewerChanged)
    def viewerInfo(self) -> dict[str, Any]:
        r = self._viewer_result()
        if not r.get("ok"):
            return {}
        return {
            "names": r.get("names") or [],
            "all_names": r.get("all_names") or [],
            "sfreq": r.get("sfreq"),
            "t0": r.get("t0"),
            "t1": r.get("t1"),
            "rows": r.get("rows", 0),
            "cols": r.get("cols", 0),
            "duration_s": r.get("duration_s"),
            "loading": r.get("loading", False),
            "error": r.get("error", ""),
        }

    @Property("QVariantList", notify=viewerChanged)
    def viewerData(self) -> list[float]:
        return list(self._viewer_result().get("data") or [])

    @Property("QVariantList", notify=viewerChanged)
    def viewerEvents(self) -> list[dict[str, Any]]:
        return list(self._viewer_result().get("events") or [])

    # -- slots -------------------------------------------------------------------

    @Slot()
    def viewerReset(self) -> None:
        self._v_offset = 0.0
        if self._v_duration:
            self._v_span = min(self._v_span, self._v_duration)
        self._submit_view(self._selected)

    @Slot(float)
    def viewerPan(self, fraction: float) -> None:
        """Pan by ``fraction`` of the current window (negative = earlier)."""
        if not self._v_duration:
            return
        self._v_offset = max(
            0.0, min(self._v_duration - self._v_span, self._v_offset - fraction * self._v_span)
        )
        self.viewerChanged.emit()
        self._submit_view(self._selected)

    @Slot(float, float)
    def viewerPanTo(self, start_s: float, span_s: float) -> None:
        """Jump the window to ``[start_s, start_s + span_s)`` (canvas drag)."""
        if not self._v_duration or span_s <= 0:
            return
        self._v_span = min(span_s, self._v_duration)
        self._v_offset = max(0.0, min(self._v_duration - self._v_span, start_s))
        self._submit_view(self._selected)

    @Slot(str)
    def viewerToggleChannel(self, name: str) -> None:
        """Show/hide one channel; the last visible channel cannot be removed."""
        if not self._v_available or not name:
            return
        current = self._current_channels()
        if not current:
            return
        if name in current:
            if len(current) <= 1:
                return
            current = [c for c in current if c != name]
        elif name in (self._viewer_result().get("all_names") or []):
            current = current + [name]
        else:
            return
        self._v_channels = current
        self.viewerChanged.emit()
        self._submit_view(self._selected)

    @Slot()
    def viewerResetChannels(self) -> None:
        """Back to the default channel set (first N from the file)."""
        if self._v_channels is None:
            return
        self._v_channels = None
        self.viewerChanged.emit()
        self._submit_view(self._selected)

    @Slot(float)
    def viewerZoom(self, factor: float) -> None:
        """Zoom: factor < 1 shrinks the window (in), > 1 grows (out)."""
        if not self._v_duration or factor <= 0:
            return
        new_span = max(0.02, min(self._v_duration, self._v_span * factor))
        centre = self._v_offset + self._v_span / 2.0
        self._v_span = new_span
        self._v_offset = max(0.0, min(self._v_duration - new_span, centre - new_span / 2.0))
        self.viewerChanged.emit()
        self._submit_view(self._selected)

    # -- internals -----------------------------------------------------------------

    def _viewer_result(self) -> dict[str, Any]:
        return self._v_result if isinstance(self._v_result, dict) else {}

    def _current_channels(self) -> list[str]:
        """Channels the viewer would show right now."""
        if self._v_channels is not None:
            return list(self._v_channels)
        return list(self._viewer_result().get("names") or [])

    def _submit_view(self, path: str) -> None:
        if not path:
            return
        duration = self._v_duration or 0.0
        span = self._v_span if duration <= 0 else min(self._v_span, duration)
        start = min(self._v_offset, max(0.0, duration - span)) if duration else self._v_offset
        stop = start + span if duration else None
        channels = list(self._v_channels) if self._v_channels is not None else None
        self._v_result = {**self._v_result, "loading": True, "error": ""}
        self.viewerChanged.emit()

        def work() -> dict[str, Any]:
            from obrian_desktop.core.studio_signal import signal_window

            return signal_window(
                path,
                start_s=start,
                stop_s=stop,
                channel_names=channels,
                max_points=MAX_VIEW_POINTS,
            )

        self._view_task = self.ctx.tasks.submit(work, name="signal window")

    def _on_view_done(self, task_id: int, result: dict[str, Any]) -> None:
        if task_id != self._view_task:
            return
        self._view_task = None
        r = dict(result or {})
        if r.get("ok"):
            if r.get("duration_s"):
                self._v_duration = float(r["duration_s"])
            r["loading"] = False
        else:
            self._v_available = False
            r = {"ok": False, "error": r.get("error", "signal view unavailable")}
        self._v_result = r
        self.viewerChanged.emit()
