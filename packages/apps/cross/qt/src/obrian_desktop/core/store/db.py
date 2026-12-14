"""SQLite connection + versioned schema migrations for desktop state."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

#: Ordered migrations — append new versions, never edit applied ones.
MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE recordings (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            path TEXT NOT NULL,
            modality TEXT,
            added_at REAL,
            format TEXT,
            sfreq REAL,
            n_channels INTEGER,
            n_samples INTEGER,
            duration_s REAL,
            file_size INTEGER,
            subject TEXT,
            session TEXT,
            task TEXT,
            status TEXT,
            status_detail TEXT,
            last_opened REAL,
            derived_from TEXT,
            metadata TEXT
        );
        CREATE INDEX idx_recordings_path ON recordings(path);
        CREATE TABLE annotations (
            entry_id TEXT NOT NULL,
            ann_id TEXT NOT NULL,
            onset_s REAL,
            duration_s REAL,
            text TEXT,
            created_at REAL,
            updated_at REAL,
            PRIMARY KEY (entry_id, ann_id)
        );
        CREATE TABLE activity (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT,
            text TEXT,
            at REAL
        );
        CREATE TABLE settings (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """,
    ),
    (
        2,
        """
        CREATE TABLE tasks (
            id INTEGER PRIMARY KEY,
            name TEXT,
            status TEXT,
            message TEXT,
            created REAL,
            finished REAL
        );
        CREATE INDEX idx_tasks_finished ON tasks(finished);
        """,
    ),
    (
        3,
        """
        ALTER TABLE recordings ADD COLUMN checksum TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        4,
        """
        CREATE TABLE datasets (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            root TEXT NOT NULL,
            kind TEXT,
            added_at REAL
        );
        CREATE INDEX idx_datasets_root ON datasets(root);
        """,
    ),
    (
        5,
        """
        CREATE TABLE dataset_scans (
            dataset_id TEXT PRIMARY KEY,
            scanned_at REAL,
            fingerprint TEXT,
            payload TEXT
        );
        """,
    ),
    (
        6,
        """
        CREATE TABLE pipelines (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            ops TEXT NOT NULL,
            created_at REAL,
            updated_at REAL
        );
        CREATE INDEX idx_pipelines_updated ON pipelines(updated_at DESC);
        """,
    ),
    (
        7,
        """
        CREATE TABLE benchmark_runs (
            id TEXT PRIMARY KEY,
            created_at REAL,
            status TEXT,
            label TEXT,
            batch_id TEXT,
            config TEXT,
            recording TEXT,
            fingerprint TEXT,
            summary TEXT,
            detail TEXT,
            warnings TEXT
        );
        CREATE INDEX idx_benchmark_runs_created ON benchmark_runs(created_at DESC);
        CREATE INDEX idx_benchmark_runs_batch ON benchmark_runs(batch_id);
        """,
    ),
    (
        8,
        """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '',
            created_at REAL,
            updated_at REAL
        );
        CREATE INDEX idx_projects_updated ON projects(updated_at DESC);
        CREATE TABLE project_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            ref_id TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            position INTEGER NOT NULL DEFAULT 0,
            added_at REAL,
            UNIQUE(project_id, kind, ref_id)
        );
        CREATE INDEX idx_project_items_project ON project_items(project_id, position);
        """,
    ),
    (
        9,
        """
        CREATE TABLE batch_runs (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            params TEXT NOT NULL DEFAULT '{}',
            summary TEXT NOT NULL DEFAULT '{}',
            items TEXT NOT NULL DEFAULT '[]',
            created_at REAL,
            finished_at REAL
        );
        CREATE INDEX idx_batch_runs_created ON batch_runs(created_at DESC);
        """,
    ),
]


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the desktop state database and migrate it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # enforced for tables that declare FKs
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(version INTEGER PRIMARY KEY, applied_at REAL)"
    )
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    for version, sql in MIGRATIONS:
        if version in applied:
            continue
        conn.executescript(sql)
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (version, time.time()),
        )
    conn.commit()


def schema_version(conn: sqlite3.Connection) -> int:
    try:
        row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    except sqlite3.Error:
        return 0
