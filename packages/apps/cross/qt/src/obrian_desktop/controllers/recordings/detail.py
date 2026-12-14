"""Recording detail controller — open/close, overview, findings, validation."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.controllers.recordings import builders_detail as bd
from obrian_desktop.controllers.recordings import builders_rows as br
from obrian_desktop.controllers.recordings import task_handlers as th
from obrian_desktop.controllers.recordings.formatting import metadata_json
from obrian_desktop.controllers.recordings.probe import probe_entry
from obrian_desktop.controllers.recordings.session import RecordingSession, TaskRouter
from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.state import RecordingEntry


class DetailController(QObject):
    detailChanged = Signal()
    findingsChanged = Signal()
    channelsChanged = Signal()
    metadataChanged = Signal()

    def __init__(
        self,
        ctx: DesktopContext,
        session: RecordingSession,
        router: TaskRouter,
        on_data_loaded=None,
    ) -> None:
        super().__init__()
        self.ctx = ctx
        self.session = session
        self._router = router
        self._on_data_loaded = on_data_loaded
        self._pending_entry: RecordingEntry | None = None
        router.handle("inspect", self._on_inspect_task)
        router.handle("validate", self._on_validate_task)

    # ------------------------------------------------------------- properties

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self.session.current is not None

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        return bd.detail_map(
            self.session.current, self.session.inspect, len(self.session.file_events)
        )

    @Property("QVariantList", notify=detailChanged)
    def overviewRows(self) -> list[dict[str, str]]:
        e = self.session.current
        if e is None:
            return []
        derived = ""
        if e.derived_from:
            src = self.ctx.state.recording(e.derived_from)
            derived = src.name if src else e.derived_from
        return bd.overview_rows(e, self.session.inspect, derived)

    @Property("QVariantList", notify=findingsChanged)
    def findings(self) -> list[dict[str, str]]:
        return list(self.session.findings)

    @Property("QVariantList", notify=channelsChanged)
    def channelRows(self) -> list[dict[str, Any]]:
        return br.channel_rows(self.session.inspect, self.session.viewer)

    @Property("QVariantList", notify=metadataChanged)
    def metadataSections(self) -> list[dict[str, Any]]:
        e = self.session.current
        if e is None:
            return []
        return bd.metadata_sections(e, self.session.inspect)

    @Property(str, notify=metadataChanged)
    def metadataJson(self) -> str:
        e = self.session.current
        if e is None:
            return "{}"
        return metadata_json(e, self.session.inspect, self.ctx.state.annotation_export)

    # ------------------------------------------------------------- slots

    @Slot(str)
    def openRecording(self, entry_id: str) -> None:
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        self.session.current = entry
        self.session.reset_detail()
        self.ctx.state.touch_recording(entry_id)
        self.session.notify()
        if not entry.exists:
            self._set_status(f"{entry.name} — file not found")
            return
        self._pending_entry = entry
        self._submit(
            "inspect",
            lambda: probe_entry(self.ctx, entry),
            name=f"inspect {entry.name}",
        )

    @Slot()
    def closeDetail(self) -> None:
        self.session.current = None
        self.session.reset_detail()
        self._pending_entry = None
        self.session.notify()

    @Slot()
    def validateRecording(self) -> None:
        e = self.session.current
        if e is None or not e.exists:
            return
        self.session.findings = [{"text": "Validating…", "kind": "neutral"}]
        self.session.notify()
        self._submit(
            "validate",
            lambda: self.ctx.reader.load(e.path, e.modality),
            name=f"validate {e.name}",
        )

    # ------------------------------------------------------------- tasks

    def _submit(self, kind: str, fn, name: str = "") -> int:
        return self._router.submit(kind, fn, name=name or kind)

    def apply_probe(self, meta: dict[str, Any], entry_id: str | None = None) -> None:
        """Apply an inspect result (used by open + relink flows)."""
        entry = self.ctx.state.recording(entry_id) if entry_id else self.session.current
        th.apply_inspect(self.ctx, self.session, dict(meta), entry=entry)
        is_current = self.session.current is not None and entry is not None
        is_current = is_current and self.session.current.id == entry.id
        if is_current and self._on_data_loaded is not None:
            self._on_data_loaded()

    def _on_inspect_task(self, kind: str, result: Any, error: str | None) -> None:
        if error is not None:
            self._pending_entry = None
            th.inspect_failed(self.ctx, self.session, error)
            return
        self._pending_entry = None
        self.apply_probe(result or {})

    def _on_validate_task(self, kind: str, result: Any, error: str | None) -> None:
        th.validate_result(self.ctx, self.session, result, error)

    # ------------------------------------------------------------- plumbing

    def on_session_changed(self) -> None:
        self.detailChanged.emit()
        self.findingsChanged.emit()
        self.channelsChanged.emit()
        self.metadataChanged.emit()

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)
