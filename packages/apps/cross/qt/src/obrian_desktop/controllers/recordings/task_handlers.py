"""Task-result handlers shared by the recordings controllers."""

from __future__ import annotations

from typing import Any

from obrian_desktop.controllers.recordings.formatting import findings_from_inspect, meta_update
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.context import DesktopContext


def apply_inspect(
    ctx: DesktopContext,
    session: RecordingSession,
    meta: dict[str, Any],
    entry: Any = None,
) -> None:
    """Apply an inspect_file() result to session + persisted entry state.

    Session inspect/events/findings are only replaced when ``entry`` is the
    open recording — probing a different (e.g. relinked background) entry
    updates its persisted metadata without disturbing the open detail view.
    """
    events = meta.pop("_events", []) or []
    entry = entry or session.current
    if entry is None:
        return
    ctx.state.update_recording(entry.id, **meta_update(meta))
    is_current = session.current is not None and session.current.id == entry.id
    if is_current:
        session.inspect = meta
        session.file_events = events
        session.current = ctx.state.recording(entry.id) or entry
        session.findings = findings_from_inspect(meta)
        prime_viewer_names(session, meta)
    session.notify()


def prime_viewer_names(session: RecordingSession, meta: dict[str, Any]) -> None:
    from obrian_desktop.controllers.recordings.builders_rows import channel_names

    session.viewer.all_names = channel_names(meta)
    names = session.viewer.all_names
    session.viewer.visible = None if len(names) <= 24 else set(names[:24])


def inspect_failed(ctx: DesktopContext, session: RecordingSession, error: str) -> None:
    entry = session.current
    if entry is None:
        return
    session.inspect = {"ok": False, "error": error}
    ctx.state.update_recording(entry.id, status="error", status_detail=error[:500])
    session.current = ctx.state.recording(entry.id) or entry
    session.findings = [{"text": f"Inspection failed: {error}", "kind": "error"}]
    session.notify()


def validate_result(
    ctx: DesktopContext, session: RecordingSession, result: Any, error: str | None
) -> None:
    e = session.current
    if e is None:
        return
    findings: list[dict[str, str]] = []
    if error is not None:
        findings.append({"text": f"Validation error: {error}", "kind": "error"})
    else:
        try:
            raw = result.findings()
        except Exception as exc:
            raw = []
            findings.append({"text": f"Validation error: {exc}", "kind": "error"})
        for f in raw:
            sev = {"error": "error", "warning": "warning"}.get(
                getattr(f, "severity", ""), "neutral"
            )
            findings.append(
                {
                    "text": f"{getattr(f, 'severity', '?')}: {getattr(f, 'message', str(f))}",
                    "kind": sev,
                }
            )
    if not findings:
        findings = [{"text": "Valid", "kind": "success"}]
    session.findings = findings
    has_error = any(f["kind"] == "error" for f in findings)
    new_status = "error" if has_error else "ok"
    ctx.state.update_recording(e.id, status=new_status, status_detail="")
    session.current = ctx.state.recording(e.id) or e
    session.notify()
