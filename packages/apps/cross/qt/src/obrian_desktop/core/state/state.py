"""DesktopState — SQLite-backed GUI state under the OBrian config root.

The SDK has no "recording library" or "experiment history" concept, so the
GUI keeps its own store at ``<obrian root>/desktop/state.db``. It stores
pointers to user files (never copies them), cached inspection metadata, user
annotations, plus UI settings. SDK-owned state (model installs, runtime
status) is always read live from the SDK.

``DesktopState(path=...)`` accepts the legacy ``state.json`` location: the
JSON file is imported once into the sibling ``.db`` and renamed aside, so
existing installs migrate transparently.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from obrian_desktop.core.state.json_import import import_legacy_json
from obrian_desktop.core.state.models import (
    ActivityItem,
    DatasetEntry,
    DesktopSettings,
    RecordingEntry,
)
from obrian_desktop.core.state.ops_annotations import AnnotationOps
from obrian_desktop.core.state.ops_batches import BatchOps
from obrian_desktop.core.state.ops_benchmarks import BenchmarkOps
from obrian_desktop.core.state.ops_datasets import DatasetOps
from obrian_desktop.core.state.ops_integrity import IntegrityOps
from obrian_desktop.core.state.ops_misc import MiscOps
from obrian_desktop.core.state.ops_pipelines import PipelineOps
from obrian_desktop.core.state.ops_projects import ProjectOps
from obrian_desktop.core.state.ops_recordings import RecordingOps
from obrian_desktop.core.state.ops_scans import ScanOps
from obrian_desktop.core.state.ops_tasks import TaskOps
from obrian_desktop.core.store.db import connect

__all__ = ["ActivityItem", "DatasetEntry", "DesktopSettings", "DesktopState", "RecordingEntry"]


class DesktopState(
    RecordingOps,
    AnnotationOps,
    BatchOps,
    MiscOps,
    TaskOps,
    IntegrityOps,
    DatasetOps,
    ScanOps,
    PipelineOps,
    BenchmarkOps,
    ProjectOps,
):
    """SQLite-backed GUI state. Cheap to construct; migrates on open."""

    MAX_ACTIVITY = 50

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from obrian.core.config import Config

            path = Config().root / "desktop" / "state.json"
        self._path = Path(path)
        # Legacy callers pass state.json — the live store is state.db beside it.
        self._db_path = (
            self._path.with_suffix(".db") if self._path.suffix == ".json" else self._path
        )
        self._conn: sqlite3.Connection = connect(self._db_path)
        self._settings: DesktopSettings | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._migrate_legacy_json()

    def _migrate_legacy_json(self) -> None:
        legacy = self._path.with_suffix(".json.migrated")
        if self._path.suffix != ".json" or legacy.exists():
            return
        if import_legacy_json(self._conn, self._path):
            try:
                self._path.replace(legacy)
            except OSError:
                pass

    def save(self) -> None:
        """Commit pending writes (SQLite autocommits per statement anyway)."""
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
