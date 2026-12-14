"""Viewer property getters — mixin for :class:`SignalController`.

Kept separate so the controller file stays focused on window I/O and input
handling; every getter reads ``self._viewer()`` (the session ViewerState).
"""

from __future__ import annotations

from PySide6.QtCore import Property, Signal


class SignalViewerProps:
    """QML-facing read-only viewer state (notify=viewerChanged)."""

    viewerChanged = Signal()

    @Property(bool, notify=viewerChanged)
    def viewerLoading(self) -> bool:
        return bool(self._viewer().result.get("loading"))

    @Property(str, notify=viewerChanged)
    def viewerError(self) -> str:
        return str(self._viewer().result.get("error") or "")

    @Property(bool, notify=viewerChanged)
    def viewerHasData(self) -> bool:
        return bool(self._viewer().result.get("data"))

    @Property(float, notify=viewerChanged)
    def viewerT0(self) -> float:
        return float(self._viewer().result.get("t0") or 0.0)

    @Property(float, notify=viewerChanged)
    def viewerT1(self) -> float:
        return float(self._viewer().result.get("t1") or 0.0)

    @Property(float, notify=viewerChanged)
    def viewerSfreq(self) -> float:
        return float(self._viewer().result.get("sfreq") or 0.0)

    @Property(int, notify=viewerChanged)
    def viewerRows(self) -> int:
        return int(self._viewer().result.get("rows") or 0)

    @Property(int, notify=viewerChanged)
    def viewerCols(self) -> int:
        return int(self._viewer().result.get("cols") or 0)

    @Property("QVariantList", notify=viewerChanged)
    def viewerData(self) -> list[float]:
        return list(self._viewer().result.get("data") or [])

    @Property("QVariantList", notify=viewerChanged)
    def viewerNames(self) -> list[str]:
        return list(self._viewer().result.get("names") or [])

    @Property(str, notify=viewerChanged)
    def viewerWindowText(self) -> str:
        if not self.viewerHasData:
            return ""
        return f"{self.viewerT0:.2f} – {self.viewerT1:.2f} s"

    @Property(float, notify=viewerChanged)
    def viewerDuration(self) -> float:
        return self._duration()

    @Property(float, notify=viewerChanged)
    def viewerOffset(self) -> float:
        return self._viewer().offset

    @Property(float, notify=viewerChanged)
    def viewerSpan(self) -> float:
        return self._viewer().span

    @Property(bool, notify=viewerChanged)
    def viewerNormalize(self) -> bool:
        return self._viewer().normalize

    @Property(int, notify=viewerChanged)
    def visibleChannelCount(self) -> int:
        return len(self._visible_names())
