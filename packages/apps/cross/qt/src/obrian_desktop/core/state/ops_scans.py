"""Persisted dataset scan indexes (DesktopState mixin)."""

from __future__ import annotations

import json
import time
from typing import Any


class ScanOps:
    """Cached dataset index payloads — expects ``self._conn``."""

    def save_dataset_scan(
        self, dataset_id: str, payload: dict[str, Any], fingerprint: dict[str, Any]
    ) -> None:
        self._ensure_loaded()
        self._conn.execute(
            "INSERT OR REPLACE INTO dataset_scans (dataset_id, scanned_at, fingerprint, payload)"
            " VALUES (?,?,?,?)",
            (
                dataset_id,
                time.time(),
                json.dumps(fingerprint, sort_keys=True),
                json.dumps(payload),
            ),
        )
        self._conn.commit()

    def dataset_scan(self, dataset_id: str) -> dict[str, Any] | None:
        """Return ``{scanned_at, fingerprint, payload}`` or None."""
        self._ensure_loaded()
        row = self._conn.execute(
            "SELECT scanned_at, fingerprint, payload FROM dataset_scans WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            return {
                "scanned_at": row["scanned_at"],
                "fingerprint": json.loads(row["fingerprint"] or "{}"),
                "payload": json.loads(row["payload"] or "{}"),
            }
        except (json.JSONDecodeError, TypeError):
            return None

    def clear_dataset_scan(self, dataset_id: str) -> None:
        self._ensure_loaded()
        self._conn.execute("DELETE FROM dataset_scans WHERE dataset_id = ?", (dataset_id,))
        self._conn.commit()
