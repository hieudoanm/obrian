"""One-time import of the legacy ``state.json`` into SQLite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from obrian_desktop.core.state.models import ActivityItem, DesktopSettings, RecordingEntry


def import_legacy_json(conn: sqlite3.Connection, json_path: Path) -> bool:
    """Copy recordings/annotations/activity/settings from state.json.

    Returns True when the file existed and was consumed (caller should then
    rename it aside). Malformed entries are skipped exactly like the old
    JSON loader did.
    """
    if not json_path.is_file():
        return False
    try:
        raw = json.loads(json_path.read_text())
    except (json.JSONDecodeError, OSError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}

    for d in raw.get("recordings", []):
        try:
            e = RecordingEntry.from_dict(d)
        except TypeError:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO recordings (id, name, path, modality, added_at,"
            " format, sfreq, n_channels, n_samples, duration_s, file_size,"
            " subject, session, task, status, status_detail, last_opened,"
            " derived_from, metadata) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                e.id,
                e.name,
                e.path,
                e.modality,
                e.added_at,
                e.format,
                e.sfreq,
                e.n_channels,
                e.n_samples,
                e.duration_s,
                e.file_size,
                e.subject,
                e.session,
                e.task,
                e.status,
                e.status_detail,
                e.last_opened,
                e.derived_from,
                json.dumps(e.metadata),
            ),
        )
    for entry_id, anns in (raw.get("annotations") or {}).items():
        if not isinstance(anns, list):
            continue
        for a in anns:
            if not isinstance(a, dict):
                continue
            conn.execute(
                "INSERT OR IGNORE INTO annotations"
                " (entry_id, ann_id, onset_s, duration_s, text, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    str(entry_id),
                    str(a.get("id") or ""),
                    _f(a.get("onset_s")),
                    _f(a.get("duration_s")),
                    str(a.get("text", "")),
                    _f(a.get("created_at")),
                    _f(a.get("updated_at")),
                ),
            )
    for d in raw.get("activity", [])[-50:]:
        try:
            a = ActivityItem.from_dict(d)
        except TypeError:
            continue
        conn.execute(
            "INSERT INTO activity (kind, text, at) VALUES (?,?,?)",
            (a.kind, a.text, a.at),
        )
    s = raw.get("settings", {})
    if isinstance(s, dict):
        defaults = DesktopSettings()
        for k, v in s.items():
            if hasattr(defaults, k):
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value) VALUES (?,?)",
                    (k, json.dumps(v)),
                )
    conn.commit()
    return True


def _f(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
