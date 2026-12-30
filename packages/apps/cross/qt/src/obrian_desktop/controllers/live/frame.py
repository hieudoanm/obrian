"""Live frame mixin — latest-window display state."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal


class FrameMixin:
    """Frame state lives on the facade controller."""

    frameChanged = Signal()

    @Property(int, notify=frameChanged)
    def windowIndex(self) -> int:
        return self._window_index

    @Property("QVariantList", notify=frameChanged)
    def signalRows(self) -> list[list[float]]:
        return list(self._signal)

    @Property("QVariantList", notify=frameChanged)
    def channelNames(self) -> list[str]:
        return list(self._channels)

    @Property("QVariantList", notify=frameChanged)
    def embeddingPreview(self) -> list[float]:
        return list(self._embedding)

    @Property(int, notify=frameChanged)
    def embeddingDim(self) -> int:
        return self._embedding_dim

    @Property(int, notify=frameChanged)
    def droppedSamples(self) -> int:
        return self._dropped

    @Property(float, notify=frameChanged)
    def sfreq(self) -> float:
        return self._sfreq

    @Property("QVariantMap", notify=frameChanged)
    def latency(self) -> dict[str, Any]:
        return dict(self._latency)
