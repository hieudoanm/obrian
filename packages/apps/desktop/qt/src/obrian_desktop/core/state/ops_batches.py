"""Batch-run persistence — per-item outcomes survive restarts (DesktopState mixin)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

MAX_BATCH_RUNS = 50


class BatchOps:
    """Batch run records — expects ``self._conn``."""

    def save_batch_run(
        self,
        kind: str,
        status: str,
        items: list[dict[str, Any]],
        *,
        params: dict[str, Any] | None = None,
        summary: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> str:
        """Persist a finished (or interrupted) batch; returns the run id."""
        self._ensure_loaded()
        rid = run_id or uuid.uuid4().hex[:12]
        now = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO batch_runs"
            " (id, kind, status, params, summary, items, created_at, finished_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (
                rid,
                kind,
                status,
                json.dumps(params or {}, default=str),
                json.dumps(summary or {}, default=str),
                json.dumps(items, default=str),
                now,
                now,
            ),
        )
        self._conn.execute(
            "DELETE FROM batch_runs WHERE id NOT IN ("
            "  SELECT id FROM batch_runs ORDER BY created_at DESC LIMIT ?)",
            (MAX_BATCH_RUNS,),
        )
        self._conn.commit()
        return rid

    def batch_runs(self, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_loaded()
        if kind:
            rows = self._conn.execute(
                "SELECT * FROM batch_runs WHERE kind = ? ORDER BY created_at DESC LIMIT ?",
                (kind, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM batch_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for key in ("params", "summary", "items"):
                try:
                    d[key] = json.loads(d.get(key) or ("{}" if key != "items" else "[]"))
                except (TypeError, ValueError):
                    d[key] = [] if key == "items" else {}
            out.append(d)
        return out

    def batch_run(self, run_id: str) -> dict[str, Any] | None:
        self._ensure_loaded()
        r = self._conn.execute("SELECT * FROM batch_runs WHERE id = ?", (run_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        for key in ("params", "summary", "items"):
            try:
                d[key] = json.loads(d.get(key) or ("{}" if key != "items" else "[]"))
            except (TypeError, ValueError):
                d[key] = [] if key == "items" else {}
        return d
