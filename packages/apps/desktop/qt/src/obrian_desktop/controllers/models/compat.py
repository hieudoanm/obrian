"""Manifest↔recording compatibility checks (ModelsController mixin)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Slot


class CompatMixin:
    """Compatibility check — expects ctx/tasks/_compat_*/_current."""

    @Slot(str)
    def checkCompat(self, recording_id: str) -> None:
        m = self._current
        if m is None or not recording_id:
            return
        entry = self.ctx.state.recording(recording_id)
        if entry is None:
            return
        self._compat_report = [{"text": "Inspecting…", "kind": "neutral"}]
        self.compatChanged.emit()
        self._compat_pending = (m.id, entry.id)
        self._compat_task = self.ctx.tasks.submit(
            lambda: (
                self.ctx.reader.load(entry.path, entry.modality),
                m,
            ),
            name="compatibility check",
        )
        self.ctx.tasks.task_finished.connect(
            self._on_compat_loaded, Qt.ConnectionType.UniqueConnection
        )
        self.ctx.tasks.task_failed.connect(
            self._on_compat_failed, Qt.ConnectionType.UniqueConnection
        )

    def _on_compat_loaded(self, task_id: int, result) -> None:
        if self._compat_pending is None or task_id != self._compat_task:
            return
        self._compat_pending = None
        self._compat_task = None
        recording, manifest = result
        try:
            report = self.ctx.sdk.inspect_compatibility(manifest, recording)
        except Exception as e:
            self._compat_report = [{"text": f"Check failed: {e}", "kind": "neutral"}]
            self.compatChanged.emit()
            return
        kind = {
            "compatible": "success",
            "requires_preprocessing": "warning",
            "incompatible": "error",
            "unknown": "neutral",
        }.get(report.status, "neutral")
        rows = [{"text": report.summary, "kind": kind}]
        for f in report.findings:
            lvl = getattr(f, "level", "info")
            k = {"error": "error", "warning": "warning"}.get(lvl, "neutral")
            msg = getattr(f, "message", str(f))
            field = getattr(f, "field", "")
            action = getattr(f, "action", "")
            text = f"[{field}] {msg}" + (f" — {action}" if action else "")
            rows.append({"text": text, "kind": k})
        self._compat_report = rows
        self.compatChanged.emit()

    def _on_compat_failed(self, task_id: int, msg: str) -> None:
        if task_id != self._compat_task:
            return
        self._compat_pending = None
        self._compat_task = None
        self._compat_report = [{"text": f"Compatibility check failed: {msg}", "kind": "neutral"}]
        self.compatChanged.emit()
