"""Background-task history on the SQLite store (DesktopState mixin)."""

from __future__ import annotations

from typing import Any


class TaskOps:
    """Task history persistence — expects ``self._conn``."""

    MAX_TASK_HISTORY = 100

    def record_task(self, info: dict[str, Any]) -> None:
        """Upsert a terminal task record (id, name, status, message, times)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO tasks (id, name, status, message, created, finished)"
            " VALUES (?,?,?,?,?,?)",
            (
                info.get("id"),
                info.get("name", ""),
                info.get("status", ""),
                info.get("message", ""),
                info.get("created"),
                info.get("finished"),
            ),
        )
        self._conn.execute(
            "DELETE FROM tasks WHERE id NOT IN ("
            "  SELECT id FROM tasks ORDER BY COALESCE(finished, created) DESC LIMIT ?)",
            (self.MAX_TASK_HISTORY,),
        )
        self._conn.commit()

    def task_history(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT id, name, status, message, created, finished FROM tasks"
            " ORDER BY COALESCE(finished, created) DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_interrupted(self) -> int:
        """Mark persisted non-terminal tasks ``interrupted`` (app restart).

        Called once at startup — any row still ``queued``/``running``/
        ``cancelling`` belongs to a process that no longer exists.
        """
        self._ensure_loaded()
        cur = self._conn.execute(
            "UPDATE tasks SET status = 'interrupted',"
            " finished = COALESCE(finished, created)"
            " WHERE status IN ('queued', 'running', 'cancelling')"
        )
        self._conn.commit()
        return cur.rowcount

    def clear_task_history(self) -> None:
        self._conn.execute("DELETE FROM tasks")
        self._conn.commit()
