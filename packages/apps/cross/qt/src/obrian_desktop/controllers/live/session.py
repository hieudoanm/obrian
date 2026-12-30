"""Live session mixin — streaming lifecycle."""

from __future__ import annotations

from queue import Empty

from PySide6.QtCore import Property, Signal, Slot


class SessionMixin:
    """Session state lives on the facade controller."""

    sessionChanged = Signal()
    frameChanged = Signal()

    @Property(bool, notify=sessionChanged)
    def active(self) -> bool:
        return self._active

    @Property(str, notify=sessionChanged)
    def error(self) -> str:
        return self._error

    @Property(str, notify=sessionChanged)
    def streamName(self) -> str:
        return self._stream_name

    @Property(str, notify=sessionChanged)
    def modelId(self) -> str:
        return self._model_id

    @Slot(str, str, float, float)
    def start(self, stream_name: str, model_id: str, window_s: float, step_s: float) -> None:
        """Start streaming. Errors surface in ``error`` — never thrown at QML."""
        if self._active or not stream_name:
            return
        self._error = ""
        self._stop.clear()
        self._stream_name = stream_name
        self._model_id = model_id
        self._window_index = 0
        self._dropped = 0
        self._embedding = []
        self._signal = []
        self._latency = {}
        self._active = True
        self.sessionChanged.emit()
        self.frameChanged.emit()
        import threading

        self._thread = threading.Thread(
            target=self._run_worker,
            args=(stream_name, model_id, window_s, step_s),
            daemon=True,
            name="live-stream",
        )
        self._thread.start()
        self._timer.start()

    def _run_worker(self, stream_name: str, model_id: str, window_s: float, step_s: float) -> None:
        """Worker thread: construct reader+model, then loop. Failures are data."""
        from obrian_desktop.core.live import live_worker

        try:
            reader = self.ctx.sdk.open_lsl_reader(stream_name, window_s, step_s)
        except Exception as e:
            self._queue.put({"kind": "error", "error": str(e), "fatal": True})
            self._queue.put({"kind": "done", "n_windows": 0, "latency": {}})
            return
        try:
            handle = self.ctx.sdk.load(model_id)
        except Exception as e:
            self._queue.put({"kind": "error", "error": str(e), "fatal": True})
            self._queue.put({"kind": "done", "n_windows": 0, "latency": {}})
            return

        def encode(rec):
            return self.ctx.sdk.encode(handle, rec)

        live_worker(reader, encode, self._queue, self._stop, step_s)

    @Slot()
    def stop(self) -> None:
        """Cooperative stop — the worker finishes its current window first."""
        self._stop.set()

    def _drain(self) -> None:
        """GUI thread: consume worker messages, update display state."""
        got = False
        while True:
            try:
                msg = self._queue.get_nowait()
            except Empty:
                break
            got = True
            kind = msg.get("kind")
            if kind == "window":
                self._window_index = int(msg.get("index", 0))
                self._signal = msg.get("signal") or []
                self._channels = msg.get("channels") or []
                self._embedding = msg.get("embedding_preview") or []
                self._embedding_dim = int(msg.get("embedding_dim", 0))
                self._latency = msg.get("latency") or {}
                self._dropped = int(msg.get("dropped", 0))
                self._sfreq = float(msg.get("sfreq") or 0.0)
            elif kind == "error":
                self._error = str(msg.get("error", ""))
                self.sessionChanged.emit()
                if msg.get("fatal"):
                    self._stop.set()
            elif kind == "done":
                self._latency = msg.get("latency") or self._latency
                self._active = False
                self._timer.stop()
                self.sessionChanged.emit()
        if got:
            self.frameChanged.emit()
