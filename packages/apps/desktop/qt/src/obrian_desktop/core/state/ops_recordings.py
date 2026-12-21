"""Recording-library operations on the SQLite store (DesktopState mixin)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from obrian_desktop.core.state.models import RecordingEntry

_COLUMNS = (
    "id, name, path, modality, added_at, format, sfreq, n_channels, n_samples,"
    " duration_s, file_size, subject, session, task, status, status_detail,"
    " checksum, last_opened, derived_from, metadata"
)


class RecordingOps:
    """Recording library CRUD — expects ``self._conn`` (sqlite3)."""

    @property
    def recordings(self) -> list[RecordingEntry]:
        self._ensure_loaded()
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM recordings ORDER BY added_at DESC"
        ).fetchall()
        return [_entry_from_row(r) for r in rows]

    @staticmethod
    def _meta_fields(meta: dict[str, Any] | None) -> dict[str, Any]:
        """Map an inspect_file() result onto RecordingEntry fields."""
        m = meta or {}
        out: dict[str, Any] = {}
        for key in (
            "format",
            "modality",
            "sfreq",
            "n_channels",
            "n_samples",
            "duration_s",
            "file_size",
            "subject",
            "session",
            "task",
        ):
            if m.get(key) is not None:
                out[key] = m[key]
        if m.get("ok"):
            out["status"] = "ok"
            out["status_detail"] = ""
        elif m.get("error"):
            out["status"] = "error"
            out["status_detail"] = str(m["error"])[:500]
        extra = {
            k: m[k]
            for k in ("shape", "dtype", "units", "has_positions", "n_events", "channel_types")
            if k in m
        }
        if extra:
            out["metadata"] = extra
        return out

    def add_recording(
        self,
        path: str | Path,
        modality: str | None = None,
        meta: dict[str, Any] | None = None,
        derived_from: str | None = None,
    ) -> RecordingEntry:
        self._ensure_loaded()
        p = Path(path).expanduser().resolve()
        row = self._conn.execute("SELECT id FROM recordings WHERE path = ?", (str(p),)).fetchone()
        if row is not None:
            return self.recording(row["id"])  # type: ignore[return-value]
        fields = self._meta_fields(meta)
        if modality is not None:
            fields["modality"] = modality
        entry = RecordingEntry(
            id=uuid.uuid4().hex[:12],
            name=p.name,
            path=str(p),
            derived_from=derived_from,
            **{k: v for k, v in fields.items() if k != "metadata"},
            metadata=fields.get("metadata", {}),
        )
        self._insert_recording(entry)
        self.log("recording_imported", f"Imported {entry.name}")
        return entry

    def _insert_recording(self, e: RecordingEntry) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO recordings (id, name, path, modality, added_at,"
            " format, sfreq, n_channels, n_samples, duration_s, file_size,"
            " subject, session, task, status, status_detail, checksum,"
            " last_opened, derived_from, metadata)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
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
                e.checksum,
                e.last_opened,
                e.derived_from,
                json.dumps(e.metadata),
            ),
        )
        self._conn.commit()

    def remove_recording(self, entry_id: str) -> None:
        self._ensure_loaded()
        row = self._conn.execute("SELECT name FROM recordings WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            return
        self._conn.execute("DELETE FROM recordings WHERE id = ?", (entry_id,))
        self._conn.execute("DELETE FROM annotations WHERE entry_id = ?", (entry_id,))
        self._conn.commit()
        self.log("recording_removed", f"Removed {row['name']} from library")

    def recording(self, entry_id: str) -> RecordingEntry | None:
        self._ensure_loaded()
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM recordings WHERE id = ?", (entry_id,)
        ).fetchone()
        return _entry_from_row(row) if row is not None else None

    def update_recording(self, entry_id: str, **fields: Any) -> RecordingEntry | None:
        """Update whitelisted fields on an entry; unknown keys are ignored."""
        self._ensure_loaded()
        e = self.recording(entry_id)
        if e is None:
            return None
        allowed = set(RecordingEntry.__dataclass_fields__) - {"id", "path", "added_at"}
        changed = {k: v for k, v in fields.items() if k in allowed}
        if not changed:
            return e
        for k, v in changed.items():
            setattr(e, k, v)
        self._insert_recording(e)
        return e

    def relink_recording(self, entry_id: str, new_path: str | Path) -> RecordingEntry | None:
        """Point an entry at a moved file. Keeps id, annotations and history."""
        self._ensure_loaded()
        e = self.recording(entry_id)
        if e is None:
            return None
        p = Path(new_path).expanduser().resolve()
        if not p.is_file():
            return None
        e.path = str(p)
        e.name = p.name
        e.status = "unknown"
        e.status_detail = ""
        e.file_size = None
        e.checksum = ""  # re-verify integrity against the new location
        self._insert_recording(e)
        self.log("recording_relinked", f"Relinked {e.name}")
        return e

    def touch_recording(self, entry_id: str) -> None:
        self.update_recording(entry_id, last_opened=time.time())


def _entry_from_row(row: Any) -> RecordingEntry:
    d = {k: row[k] for k in RecordingEntry.__dataclass_fields__ if k in row.keys()}
    try:
        d["metadata"] = json.loads(d.get("metadata") or "{}")
    except (json.JSONDecodeError, TypeError):
        d["metadata"] = {}
    if not isinstance(d["metadata"], dict):
        d["metadata"] = {}
    fields = RecordingEntry.__dataclass_fields__
    return RecordingEntry(**{k: v for k, v in d.items() if k in fields})
