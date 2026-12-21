"""Persisted benchmark runs (DesktopState mixin)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any


class BenchmarkOps:
    """Benchmark-run CRUD — expects ``self._conn``."""

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, default=str)

    @staticmethod
    def _loads(text: str | None, default: Any) -> Any:
        try:
            return json.loads(text) if text else default
        except json.JSONDecodeError:
            return default

    def benchmark_runs(self) -> list[dict[str, Any]]:
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT id, created_at, status, label, batch_id, recording, fingerprint,"
            " summary, warnings FROM benchmark_runs ORDER BY created_at DESC"
        ).fetchall()
        out = []
        for r in rows:
            rec = self._loads(r["recording"], {}) or {}
            out.append(
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "status": r["status"],
                    "label": r["label"] or "",
                    "batch_id": r["batch_id"],
                    "recording_name": rec.get("name") or rec.get("source_path") or "",
                    "fingerprint": r["fingerprint"],
                    "n_models": len(self._loads(r["summary"], []) or []),
                    "warnings": len(self._loads(r["warnings"], []) or []),
                }
            )
        return out

    def save_benchmark_run(
        self,
        *,
        status: str,
        label: str,
        config: dict[str, Any],
        recording: dict[str, Any],
        fingerprint: str,
        summary: list[dict[str, Any]],
        detail: dict[str, Any],
        warnings: list[str],
        batch_id: str | None = None,
        run_id: str | None = None,
    ) -> str:
        """Persist one benchmark result; returns the run id."""
        self._ensure_loaded()
        rid = run_id or uuid.uuid4().hex[:12]
        now = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO benchmark_runs"
            " (id, created_at, status, label, batch_id, config, recording,"
            "  fingerprint, summary, detail, warnings)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                rid,
                now,
                status,
                label,
                batch_id,
                self._json(config),
                self._json(recording),
                fingerprint,
                self._json(summary),
                self._json(detail),
                self._json(warnings),
            ),
        )
        self._conn.commit()
        return rid

    def benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        """Full stored run — summary rows plus per-model detail."""
        self._ensure_loaded()
        r = self._conn.execute("SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone()
        if r is None:
            return None
        return {
            "id": r["id"],
            "created_at": r["created_at"],
            "status": r["status"],
            "label": r["label"],
            "batch_id": r["batch_id"],
            "config": self._loads(r["config"], {}),
            "recording": self._loads(r["recording"], {}),
            "fingerprint": r["fingerprint"],
            "summary": self._loads(r["summary"], []),
            "detail": self._loads(r["detail"], {}),
            "warnings": self._loads(r["warnings"], []),
        }

    def delete_benchmark_run(self, run_id: str) -> None:
        self._ensure_loaded()
        self._conn.execute("DELETE FROM benchmark_runs WHERE id = ?", (run_id,))
        self._conn.commit()
