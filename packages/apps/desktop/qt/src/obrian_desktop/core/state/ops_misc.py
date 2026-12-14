"""Activity log + settings on the SQLite store (DesktopState mixin)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from obrian_desktop.core.state.models import ActivityItem, DesktopSettings


class MiscOps:
    """Activity/settings/root_dir — expects ``self._conn`` and ``self._path``."""

    @property
    def root_dir(self) -> Path:
        """Directory holding desktop state (``<obrian root>/desktop``)."""
        return self._path.parent

    @property
    def settings(self) -> DesktopSettings:
        self._ensure_loaded()
        if self._settings is None:
            self._settings = self._load_settings()
        return self._settings

    def _load_settings(self) -> DesktopSettings:
        s = DesktopSettings()
        for row in self._conn.execute("SELECT key, value FROM settings"):
            if not hasattr(s, row["key"]):
                continue
            try:
                setattr(s, row["key"], json.loads(row["value"]))
            except (json.JSONDecodeError, TypeError):
                continue
        return s

    # -- activity ------------------------------------------------------------

    @property
    def activity(self) -> list[ActivityItem]:
        self._ensure_loaded()
        rows = self._conn.execute(
            "SELECT kind, text, at FROM activity ORDER BY seq DESC"
        ).fetchall()
        return [ActivityItem(kind=r["kind"], text=r["text"], at=r["at"]) for r in rows]

    def log(self, kind: str, text: str) -> None:
        self._ensure_loaded()
        self._conn.execute(
            "INSERT INTO activity (kind, text, at) VALUES (?,?,?)",
            (kind, text, __import__("time").time()),
        )
        # Cap the feed — drop everything older than the newest MAX_ACTIVITY.
        self._conn.execute(
            "DELETE FROM activity WHERE seq NOT IN ("
            "  SELECT seq FROM activity ORDER BY seq DESC LIMIT ?)",
            (self.MAX_ACTIVITY,),
        )
        self._conn.commit()

    # -- settings ------------------------------------------------------------

    def update_settings(self, **kwargs: Any) -> None:
        self._ensure_loaded()
        s = self.settings
        for k, v in kwargs.items():
            if hasattr(s, k):
                setattr(s, k, v)
                self._conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value) VALUES (?,?)",
                    (k, json.dumps(v)),
                )
        self._conn.commit()

    def backup(self, dest: str | Path) -> Path:
        """Online backup of state.db via SQLite's backup API — safe while
        the app is running. Returns the destination path."""
        import sqlite3
        from pathlib import Path

        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        out = sqlite3.connect(str(target))
        try:
            self._conn.backup(out)
        finally:
            out.close()
        return target
