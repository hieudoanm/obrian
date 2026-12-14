"""User annotations on the SQLite store (DesktopState mixin)."""

from __future__ import annotations

import time
import uuid
from typing import Any


class AnnotationOps:
    """Annotation CRUD — expects ``self._conn`` (sqlite3)."""

    # User-created markers live in the desktop state — NEVER inside the source
    # recording file. File-native events/annotations are read live from the
    # recording by the inspector and merged at display time.

    def annotations_for(self, entry_id: str) -> list[dict[str, Any]]:
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT ann_id, onset_s, duration_s, text, created_at, updated_at"
            " FROM annotations WHERE entry_id = ?"
            " ORDER BY COALESCE(onset_s, 0), ann_id",
            (entry_id,),
        ).fetchall()
        return [
            {
                "id": r["ann_id"],
                "onset_s": r["onset_s"],
                "duration_s": r["duration_s"],
                "text": r["text"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def add_annotation(
        self, entry_id: str, onset_s: float, duration_s: float, text: str
    ) -> dict[str, Any] | None:
        self._ensure_loaded()
        if self.recording(entry_id) is None:
            return None
        ann = {
            "id": uuid.uuid4().hex[:10],
            "onset_s": float(onset_s),
            "duration_s": float(duration_s),
            "text": text,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        self._conn.execute(
            "INSERT INTO annotations"
            " (entry_id, ann_id, onset_s, duration_s, text, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                entry_id,
                ann["id"],
                ann["onset_s"],
                ann["duration_s"],
                ann["text"],
                ann["created_at"],
                ann["updated_at"],
            ),
        )
        self._conn.commit()
        return ann

    def update_annotation(self, entry_id: str, ann_id: str, **fields: Any) -> dict[str, Any] | None:
        self._ensure_loaded()
        row = self._conn.execute(
            "SELECT ann_id FROM annotations WHERE entry_id = ? AND ann_id = ?",
            (entry_id, ann_id),
        ).fetchone()
        if row is None:
            return None
        sets, vals = [], []
        for k in ("onset_s", "duration_s", "text"):
            if k in fields:
                sets.append(f"{k} = ?")
                vals.append(fields[k])
        sets.append("updated_at = ?")
        vals.append(time.time())
        vals += [entry_id, ann_id]
        self._conn.execute(
            f"UPDATE annotations SET {', '.join(sets)} WHERE entry_id = ? AND ann_id = ?",
            vals,
        )
        self._conn.commit()
        for ann in self.annotations_for(entry_id):
            if ann["id"] == ann_id:
                return ann
        return None

    def delete_annotation(self, entry_id: str, ann_id: str) -> bool:
        self._ensure_loaded()
        cur = self._conn.execute(
            "DELETE FROM annotations WHERE entry_id = ? AND ann_id = ?",
            (entry_id, ann_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def annotation_export(self, entry_id: str) -> dict[str, Any]:
        """Machine-readable annotation document for export."""
        entry = self.recording(entry_id)
        return {
            "schema": "obrian-desktop/annotations/1",
            "recording": {
                "id": entry_id,
                "name": entry.name if entry else None,
                "path": entry.path if entry else None,
            },
            "annotations": self.annotations_for(entry_id),
        }
