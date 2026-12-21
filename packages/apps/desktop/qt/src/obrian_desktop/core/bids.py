"""Dataset scanning — BIDS-aware folder explorer (no pybids dependency).

``scan_dataset(root)`` walks a directory and returns a light inventory:
whether it looks like BIDS, subject/session entities, per-modality file
counts, and the list of openable files (signal recordings + NIfTI volumes).
Everything is filename/sidecar-level — no signal data is loaded.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from obrian_desktop.core.inspect.common import SUPPORTED_SUFFIXES
from obrian_desktop.core.volume import NIFTI_SUFFIXES

SIGNAL_SUFFIXES = SUPPORTED_SUFFIXES
ALL_SUFFIXES = SIGNAL_SUFFIXES | NIFTI_SUFFIXES

_ENTITY = re.compile(
    r"(sub-[A-Za-z0-9]+|ses-[A-Za-z0-9]+|task-[A-Za-z0-9]+|run-\d+|space-[A-Za-z0-9]+)"
)
_BIDS_DATATYPES = {"eeg", "meg", "ieeg", "fnirs", "fmri", "anat", "derivatives"}


def scan_dataset(root: str | Path, max_files: int = 5000) -> dict[str, Any]:
    """Inventory a dataset folder. Safe on huge trees (bounded walk)."""
    p = Path(root).expanduser()
    out: dict[str, Any] = {
        "ok": False,
        "root": str(p),
        "is_bids": False,
        "name": p.name,
        "bids_version": "",
        "subjects": [],
        "sessions": [],
        "modalities": {},
        "n_files": 0,
        "files": [],
        "skipped": 0,
        "error": "",
    }
    if not p.is_dir():
        out["error"] = f"Not a directory: {p}"
        return out
    out["ok"] = True
    _bids_meta(p, out)
    subjects: set[str] = set()
    sessions: set[str] = set()
    modalities: dict[str, int] = {}
    files: list[dict[str, Any]] = []
    count = 0
    for f in sorted(p.rglob("*")):
        if not f.is_file():
            continue
        count += 1
        if count > max_files:
            out["skipped"] += 1
            continue
        if f.name.startswith((".", "_")) or f.suffix in {".json", ".tsv", ".md", ".pdf", ".png"}:
            continue
        suffix = ".nii.gz" if f.name.lower().endswith(".nii.gz") else f.suffix.lower()
        if suffix not in ALL_SUFFIXES:
            out["skipped"] += 1
            continue
        kind = "volume" if suffix in NIFTI_SUFFIXES else "signal"
        rel = f.relative_to(p)
        parts = rel.parts
        modality = _modality_of(parts, f)
        entities = _entities_of(parts)
        subjects.update(entities["subjects"])
        sessions.update(entities["sessions"])
        modalities[modality] = modalities.get(modality, 0) + 1
        files.append(
            {
                "path": str(f),
                "name": f.name,
                "rel": str(rel),
                "kind": kind,
                "modality": modality,
                "subject": entities["subjects"][0] if entities["subjects"] else "",
                "session": entities["sessions"][0] if entities["sessions"] else "",
            }
        )
    out.update(
        is_bids=out["is_bids"],
        subjects=sorted(subjects),
        sessions=sorted(sessions),
        modalities=modalities,
        n_files=len(files),
        files=files,
    )
    return out


def _bids_meta(root: Path, out: dict[str, Any]) -> None:
    desc = root / "dataset_description.json"
    if desc.is_file():
        try:
            meta = json.loads(desc.read_text())
            out["is_bids"] = True
            out["bids_version"] = str(meta.get("BIDSVersion", ""))
            if meta.get("Name"):
                out["name"] = str(meta["Name"])
        except (json.JSONDecodeError, OSError):
            pass
    if not out["is_bids"] and (root / "participants.tsv").is_file():
        out["is_bids"] = True
    parts = root / "participants.tsv"
    if parts.is_file():
        try:
            with parts.open(newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    pid = row.get("participant_id", "")
                    if pid:
                        out.setdefault("_participants", []).append(pid)
        except (OSError, csv.Error):
            pass


def _entities_of(parts: tuple[str, ...]) -> dict[str, list[str]]:
    subs, ses = [], []
    for part in parts:
        for m in _ENTITY.finditer(part):
            tok = m.group(1)
            if tok.startswith("sub-") and tok not in subs:
                subs.append(tok)
            elif tok.startswith("ses-") and tok not in ses:
                ses.append(tok)
    return {"subjects": subs, "sessions": ses}


def _modality_of(parts: tuple[str, ...], f: Path) -> str:
    for part in parts:
        if part.lower() in _BIDS_DATATYPES:
            return part.lower()
    name = f.name.lower()
    for suffix, mod in (("_bold", "fmri"), ("_eeg", "eeg"), ("_meg", "meg")):
        if suffix in name:
            return mod
    return f.suffix.lstrip(".").lower() or "file"
