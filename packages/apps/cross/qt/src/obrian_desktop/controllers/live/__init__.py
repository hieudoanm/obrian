"""Live page controller facade — LSL stream monitor + live inference."""

from __future__ import annotations

import threading
from queue import Queue
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer

from obrian_desktop.controllers.live.frame import FrameMixin
from obrian_desktop.controllers.live.scan import ScanMixin
from obrian_desktop.controllers.live.session import SessionMixin

if TYPE_CHECKING:
    from obrian_desktop.core.context import DesktopContext

# poll cadence — fast enough for a live feel, far below encode rates
POLL_MS = 120


class LiveController(ScanMixin, SessionMixin, FrameMixin, QObject):
    """Context property ``liveCtl`` — one facade for the page.

    The worker (plain thread, ``core.live.live_worker``) reports through a
    queue polled on the GUI thread — the safest cross-thread path since
    nothing Qt-native is touched off-thread. Reader/model construction also
    happens on the worker thread: stream resolution blocks for seconds.
    """

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        self.ctx = ctx
        # scan state
        self._streams: list[dict[str, Any]] = []
        self._models: list[dict[str, Any]] = []
        self._scanning = False
        self._lsl_ok = True
        self._error = ""
        # session state
        self._active = False
        self._stop = threading.Event()
        self._queue: Queue = Queue()
        self._thread: threading.Thread | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._drain)
        # latest-frame display state
        self._window_index = 0
        self._signal: list[list[float]] = []
        self._channels: list[str] = []
        self._embedding: list[float] = []
        self._embedding_dim = 0
        self._latency: dict[str, Any] = {}
        self._dropped = 0
        self._sfreq = 0.0
        self._stream_name = ""
        self._model_id = ""
