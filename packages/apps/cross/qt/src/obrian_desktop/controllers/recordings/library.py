"""Recordings library controller — browse, search, filter, sort."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.controllers.recordings import library_logic as logic
from obrian_desktop.controllers.recordings.formatting import entry_card
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext


class LibraryController(QObject):
    itemsChanged = Signal()

    def __init__(self, ctx: DesktopContext, session: RecordingSession) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._filters = logic.LibraryFilters()

    # ------------------------------------------------------------- properties

    def _visible(self):
        return logic.visible_entries(self.session.entries, self._filters)

    @Property(list, notify=itemsChanged)
    def items(self) -> list[dict[str, Any]]:
        return [entry_card(e) for e in self._visible()]

    @Property(str, notify=itemsChanged)
    def countText(self) -> str:
        vis = self._visible()
        return f"{len(vis)} / {len(self.session.entries)} recordings"

    @Property(bool, notify=itemsChanged)
    def isEmpty(self) -> bool:
        return not self.session.entries

    @Property("QVariantList", notify=itemsChanged)
    def modalityFilters(self) -> list[str]:
        mods = sorted({(e.modality or "unknown") for e in self.session.entries})
        return [""] + mods

    @Property("QVariantList", notify=itemsChanged)
    def formatFilters(self) -> list[str]:
        fmts = sorted({(e.format or "unknown") for e in self.session.entries})
        return [""] + fmts

    @Property("QVariantList", constant=True)
    def sfreqBuckets(self) -> list[str]:
        return list(logic.SFREQ_BUCKETS)

    @Property("QVariantList", constant=True)
    def channelBuckets(self) -> list[str]:
        return list(logic.CHANNEL_BUCKETS)

    @Property("QVariantList", constant=True)
    def durationBuckets(self) -> list[str]:
        return list(logic.DURATION_BUCKETS)

    @Property("QVariantList", constant=True)
    def statusFilters(self) -> list[str]:
        return list(logic.STATUS_FILTERS)

    @Property("QVariantList", constant=True)
    def sortOptions(self) -> list[dict[str, str]]:
        return list(logic.SORT_OPTIONS)

    # ------------------------------------------------------------- slots

    @Slot()
    def refresh(self) -> None:
        self.session.entries = self.ctx.state.recordings
        self._set_status(f"{len(self.session.entries)} recordings")
        self.session.notify()
        self.itemsChanged.emit()

    def on_session_changed(self) -> None:
        self.itemsChanged.emit()

    @Slot(str)
    def setSearchText(self, text: str) -> None:
        self._filters.query = text
        self.itemsChanged.emit()

    @Slot(str)
    def setModalityFilter(self, value: str) -> None:
        self._filters.modality = value
        self.itemsChanged.emit()

    @Slot(str)
    def setFormatFilter(self, value: str) -> None:
        self._filters.format = value
        self.itemsChanged.emit()

    @Slot(str)
    def setSfreqFilter(self, value: str) -> None:
        self._filters.sfreq = value if value in logic.SFREQ_BUCKETS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setChannelFilter(self, value: str) -> None:
        self._filters.channels = value if value in logic.CHANNEL_BUCKETS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setDurationFilter(self, value: str) -> None:
        self._filters.duration = value if value in logic.DURATION_BUCKETS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setStatusFilter(self, value: str) -> None:
        self._filters.status = value if value in logic.STATUS_FILTERS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setSort(self, key: str) -> None:
        self._filters.sort = key if key in logic.SORTS else "newest"
        self.itemsChanged.emit()

    # ------------------------------------------------------------- utils

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
