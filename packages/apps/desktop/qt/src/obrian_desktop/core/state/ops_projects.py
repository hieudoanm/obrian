"""Research projects — CRUD plus associated library items (DesktopState mixin)."""

from __future__ import annotations

import time
import uuid
from typing import Any

ITEM_KINDS = ("recording", "dataset", "benchmark_run", "pipeline", "result")


class ProjectOps:
    """Project CRUD — expects ``self._conn``."""

    # -- projects -------------------------------------------------------------

    def projects(self) -> list[dict[str, Any]]:
        """All projects, newest activity first, with item counts."""
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT p.id, p.name, p.description, p.created_at, p.updated_at,"
            " (SELECT COUNT(*) FROM project_items i WHERE i.project_id = p.id) AS n_items"
            " FROM projects p ORDER BY p.updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def project(self, project_id: str) -> dict[str, Any] | None:
        self._ensure_loaded()
        r = self._conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return dict(r) if r else None

    def create_project(self, name: str, description: str = "") -> str:
        self._ensure_loaded()
        pid = uuid.uuid4().hex[:12]
        now = time.time()
        self._conn.execute(
            "INSERT INTO projects (id, name, description, notes, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?)",
            (pid, name.strip() or "Untitled project", description.strip(), "", now, now),
        )
        self._conn.commit()
        return pid

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        notes: str | None = None,
    ) -> bool:
        """Patch project fields; ``None`` leaves a field unchanged."""
        self._ensure_loaded()
        sets, vals = [], []
        for col, val in (("name", name), ("description", description), ("notes", notes)):
            if val is not None:
                sets.append(f"{col} = ?")
                vals.append(val.strip() if col != "notes" else val)
        if not sets:
            return False
        sets.append("updated_at = ?")
        vals += [time.time(), project_id]
        cur = self._conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id = ?", vals)
        self._conn.commit()
        return cur.rowcount > 0

    def delete_project(self, project_id: str) -> bool:
        """Delete a project; items cascade via FK."""
        self._ensure_loaded()
        cur = self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        self._conn.commit()
        return cur.rowcount > 0

    # -- items ------------------------------------------------------------------

    def project_items(self, project_id: str) -> list[dict[str, Any]]:
        """Associated items in insertion order."""
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT id, project_id, kind, ref_id, note, position, added_at"
            " FROM project_items WHERE project_id = ? ORDER BY position, added_at",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def add_project_item(self, project_id: str, kind: str, ref_id: str, note: str = "") -> bool:
        """Associate an item; idempotent per (project, kind, ref)."""
        self._ensure_loaded()
        if kind not in ITEM_KINDS or not ref_id:
            return False
        row = self._conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS pos FROM project_items WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO project_items"
            " (project_id, kind, ref_id, note, position, added_at) VALUES (?,?,?,?,?,?)",
            (project_id, kind, ref_id, note, row["pos"], time.time()),
        )
        if cur.rowcount:
            self._conn.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?", (time.time(), project_id)
            )
        self._conn.commit()
        return cur.rowcount > 0

    def update_project_item_note(self, item_id: int, note: str) -> bool:
        self._ensure_loaded()
        cur = self._conn.execute("UPDATE project_items SET note = ? WHERE id = ?", (note, item_id))
        self._conn.commit()
        return cur.rowcount > 0

    def remove_project_item(self, item_id: int) -> bool:
        self._ensure_loaded()
        cur = self._conn.execute("DELETE FROM project_items WHERE id = ?", (item_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def project_has_item(self, project_id: str, kind: str, ref_id: str) -> bool:
        self._ensure_loaded()
        r = self._conn.execute(
            "SELECT 1 FROM project_items WHERE project_id = ? AND kind = ? AND ref_id = ?",
            (project_id, kind, ref_id),
        ).fetchone()
        return r is not None
