"""Live scan mixin — LSL stream discovery."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, Signal, Slot


class ScanMixin:
    """Scan state lives on the facade controller."""

    streamsChanged = Signal()

    @Property(bool, notify=streamsChanged)
    def lslAvailable(self) -> bool:
        return self._lsl_ok

    @Property(bool, notify=streamsChanged)
    def scanning(self) -> bool:
        return self._scanning

    @Property("QVariantList", notify=streamsChanged)
    def streamList(self) -> list[dict[str, Any]]:
        return list(self._streams)

    @Property("QVariantList", notify=streamsChanged)
    def modelList(self) -> list[dict[str, Any]]:
        return list(self._models)

    @Slot()
    def scan(self) -> None:
        """Resolve network-visible LSL streams off-thread."""
        if self._scanning or self._active:
            return

        def work(_handle):
            streams = self.ctx.sdk.scan_lsl_streams(timeout=2.5)
            models = [
                {"id": m.id, "name": getattr(m, "name", m.id)}
                for m in self.ctx.sdk.list_models()
                if self.ctx.sdk.is_installed(m.id)
            ]
            return {"streams": streams, "models": models}

        task_id = self.ctx.tasks.submit(work, name="Scanning for LSL streams")
        self._scanning = True
        self.streamsChanged.emit()

        def teardown() -> None:
            for sig, handler in (
                (self.ctx.tasks.task_finished, on_done),
                (self.ctx.tasks.task_failed, on_fail),
            ):
                try:
                    sig.disconnect(handler)
                except RuntimeError:
                    pass  # already disconnected — never fatal

        def on_done(_tid: int, result: Any) -> None:
            if _tid != task_id:
                return
            teardown()
            self._scanning = False
            self._streams = list((result or {}).get("streams") or [])
            self._models = list((result or {}).get("models") or [])
            self.streamsChanged.emit()

        def on_fail(_tid: int, message: str) -> None:
            if _tid != task_id:
                return
            teardown()
            self._scanning = False
            # import failure means the lsl extra is missing — distinct UI state
            self._lsl_ok = "pylsl" not in message and "Import" not in message
            self._error = message
            self.streamsChanged.emit()
            self.sessionChanged.emit()

        self.ctx.tasks.task_finished.connect(on_done)
        self.ctx.tasks.task_failed.connect(on_fail)
