"""Shared worker probe — inspect metadata + file events in one pass."""

from __future__ import annotations

from typing import Any

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.inspect import file_events
from obrian_desktop.core.state import RecordingEntry


def probe_entry(ctx: DesktopContext, entry: RecordingEntry) -> dict[str, Any]:
    """Worker-side: ``inspect_file`` plus file-native events/annotations."""
    meta = ctx.sdk.inspect_file(entry.path)
    try:
        meta["_events"] = file_events(entry.path)
    except Exception:
        meta["_events"] = []
    return meta
