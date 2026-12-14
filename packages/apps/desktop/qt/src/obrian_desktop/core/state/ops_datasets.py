"""Dataset registry operations (DesktopState mixin)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from obrian_desktop.core.state.models import DatasetEntry


class DatasetOps:
    """Dataset CRUD — expects ``self._conn``."""

    @property
    def datasets(self) -> list[DatasetEntry]:
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT id, name, root, kind, added_at FROM datasets ORDER BY added_at DESC"
        ).fetchall()
        return [
            DatasetEntry(
                id=r["id"],
                name=r["name"],
                root=r["root"],
                kind=r["kind"] or "",
                added_at=r["added_at"],
            )
            for r in rows
        ]

    def add_dataset(self, root: str | Path, name: str = "", kind: str = "") -> DatasetEntry:
        self._ensure_loaded()
        p = Path(root).expanduser().resolve()
        row = self._conn.execute("SELECT id FROM datasets WHERE root = ?", (str(p),)).fetchone()
        if row is not None:
            return self.dataset(row["id"])  # type: ignore[return-value]
        e = DatasetEntry(
            id=uuid.uuid4().hex[:12],
            name=name or p.name,
            root=str(p),
            kind=kind,
            added_at=time.time(),
        )
        self._conn.execute(
            "INSERT INTO datasets (id, name, root, kind, added_at) VALUES (?,?,?,?,?)",
            (e.id, e.name, e.root, e.kind, e.added_at),
        )
        self._conn.commit()
        self.log("dataset_added", f"Added dataset {e.name}")
        return e

    def dataset(self, entry_id: str) -> DatasetEntry | None:
        self._ensure_loaded()
        r = self._conn.execute(
            "SELECT id, name, root, kind, added_at FROM datasets WHERE id = ?", (entry_id,)
        ).fetchone()
        if r is None:
            return None
        return DatasetEntry(
            id=r["id"], name=r["name"], root=r["root"], kind=r["kind"] or "", added_at=r["added_at"]
        )

    def set_dataset_kind(self, entry_id: str, kind: str) -> None:
        self._ensure_loaded()
        self._conn.execute("UPDATE datasets SET kind = ? WHERE id = ?", (kind, entry_id))
        self._conn.commit()

    def remove_dataset(self, entry_id: str) -> None:
        self._ensure_loaded()
        row = self._conn.execute("SELECT name FROM datasets WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            return
        self._conn.execute("DELETE FROM datasets WHERE id = ?", (entry_id,))
        self._conn.execute("DELETE FROM dataset_scans WHERE dataset_id = ?", (entry_id,))
        self._conn.commit()
        self.log("dataset_removed", f"Removed dataset {row['name']}")

    def relink_dataset(self, entry_id: str, new_root: str | Path) -> DatasetEntry | None:
        """Point a dataset entry at a moved root; drops the cached scan index."""
        self._ensure_loaded()
        p = Path(new_root).expanduser().resolve()
        if not p.is_dir():
            return None
        row = self._conn.execute("SELECT id FROM datasets WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            return None
        self._conn.execute("UPDATE datasets SET root = ? WHERE id = ?", (str(p), entry_id))
        self._conn.execute("DELETE FROM dataset_scans WHERE dataset_id = ?", (entry_id,))
        self._conn.commit()
        self.log("dataset_relinked", f"Relinked dataset to {p}")
        return self.dataset(entry_id)
