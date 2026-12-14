"""Saved preprocessing pipeline configs (DesktopState mixin)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any


class PipelineOps:
    """Pipeline CRUD — expects ``self._conn``."""

    def pipelines(self) -> list[dict[str, Any]]:
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT id, name, ops, created_at, updated_at FROM pipelines ORDER BY updated_at DESC"
        ).fetchall()
        out = []
        for r in rows:
            try:
                ops = json.loads(r["ops"] or "[]")
            except json.JSONDecodeError:
                ops = []
            out.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "ops": ops if isinstance(ops, list) else [],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )
        return out

    def save_pipeline(self, name: str, ops: list[dict[str, Any]]) -> dict[str, Any]:
        """Create or update a named pipeline; returns the stored record."""
        self._ensure_loaded()
        name = (name or "").strip() or "Untitled pipeline"
        row = self._conn.execute("SELECT id FROM pipelines WHERE name = ?", (name,)).fetchone()
        now = time.time()
        if row is not None:
            pid = row["id"]
            self._conn.execute(
                "UPDATE pipelines SET ops = ?, updated_at = ? WHERE id = ?",
                (json.dumps(ops), now, pid),
            )
        else:
            pid = uuid.uuid4().hex[:12]
            self._conn.execute(
                "INSERT INTO pipelines (id, name, ops, created_at, updated_at) VALUES (?,?,?,?,?)",
                (pid, name, json.dumps(ops), now, now),
            )
        self._conn.commit()
        return {"id": pid, "name": name, "ops": ops, "updated_at": now}

    def delete_pipeline(self, pipeline_id: str) -> None:
        self._ensure_loaded()
        self._conn.execute("DELETE FROM pipelines WHERE id = ?", (pipeline_id,))
        self._conn.commit()
