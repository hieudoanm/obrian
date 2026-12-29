"""Bounded dataset scanner — discovery and indexing (not validation).

``scan_dataset`` walks a directory tree with hard bounds on *traversed*
entries (not just returned records), reports progress, honours a
cancellation callback, and returns a structured index: BIDS entities,
per-datatype modality counts, sidecar summaries, a navigable hierarchy,
and conflict hints. Validation is a separate step (``validate.py``) —
filename recognition here is not compliance checking.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from obrian_desktop.core.bids import build
from obrian_desktop.core.bids.classify import classify

ProgressFn = Callable[[int, str], None]
CancelFn = Callable[[], bool]

_SKIP_DIRS = {".git", "node_modules", "__pycache__"}


def scan_dataset(
    root: str | Path,
    max_files: int = 5000,
    max_entries: int = 50000,
    progress: ProgressFn | None = None,
    cancelled: CancelFn | None = None,
) -> dict[str, Any]:
    """Inventory a dataset folder. Safe on huge trees (bounded walk).

    ``max_entries`` bounds *filesystem entries visited*; ``max_files``
    bounds records kept. ``truncated`` is set when either bound hit.
    """
    p = Path(root).expanduser()
    out: dict[str, Any] = {
        "ok": False,
        "root": str(p),
        "is_bids": False,
        "name": p.name,
        "bids_version": "",
        "participants": [],
        "subjects": [],
        "sessions": [],
        "tasks": [],
        "runs": [],
        "acquisitions": [],
        "modalities": {},
        "datatypes": {},
        "n_files": 0,
        "n_meta": 0,
        "files": [],
        "hierarchy": {},
        "missing": [],
        "duplicates": [],
        "skipped": 0,
        "truncated": False,
        "cancelled": False,
        "stamp": {},
        "error": "",
    }
    if not p.is_dir():
        out["error"] = f"Not a directory: {p}"
        return out
    out["ok"] = True
    build.bids_meta(p, out)

    electrodes = build.find_electrodes(p)
    records: list[dict[str, Any]] = []
    seen_keys: dict[str, str] = {}
    entries = kept = 0
    max_mtime = 0.0
    truncated = cancelled_flag = False

    for dirpath, dirnames, filenames in os.walk(p, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if cancelled is not None and cancelled():
                cancelled_flag = True
                break
            f = Path(dirpath) / fname
            entries += 1
            if entries > max_entries:
                truncated = True
                break
            try:
                max_mtime = max(max_mtime, f.stat().st_mtime)
            except OSError:
                out["skipped"] += 1
                continue
            if progress is not None and entries % 512 == 0:
                progress(entries, fname)
            rel = f.relative_to(p)
            cls = classify(f, rel.parts[:-1])
            if cls is None:
                if not fname.startswith((".", "_")):
                    out["skipped"] += 1
                continue
            if kept >= max_files:
                truncated = True
                continue
            kept += 1
            rec = build.make_record(f, rel, rel.parts[:-1], cls, electrodes)
            build.dup_check(rec, seen_keys, out["duplicates"])
            records.append(rec)
        if cancelled_flag or truncated:
            break

    out["truncated"] = truncated
    out["cancelled"] = cancelled_flag
    out["stamp"] = {"entries": entries, "max_mtime": max_mtime}
    build.aggregate(records, out)
    try:
        sub_dirs = {d.name for d in p.iterdir() if d.is_dir() and d.name.startswith("sub-")}
        out["missing"] = sorted(sub_dirs - set(out["subjects"]))
    except OSError:
        pass
    out["n_files"] = sum(1 for r in records if r["kind"] != "meta")
    out["n_meta"] = sum(1 for r in records if r["kind"] == "meta")
    out["files"] = records
    return out


def fingerprint(root: str | Path, max_entries: int = 50000) -> dict[str, Any]:
    """Cheap change-detection stamp — entry count + max mtime, no parsing."""
    p = Path(root).expanduser()
    entries = 0
    max_mtime = 0.0
    if not p.is_dir():
        return {"entries": 0, "max_mtime": 0.0, "ok": False}
    for dirpath, dirnames, filenames in os.walk(p, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        for fname in filenames:
            entries += 1
            if entries > max_entries:
                return {"entries": entries, "max_mtime": max_mtime, "ok": True, "truncated": True}
            try:
                max_mtime = max(max_mtime, (Path(dirpath) / fname).stat().st_mtime)
            except OSError:
                continue
    return {"entries": entries, "max_mtime": max_mtime, "ok": True}
