"""BIDS sidecar readers — dataset-level and per-recording metadata.

Filename-level reads only: JSON/TSV sidecars that sit next to data files.
No signal data is ever touched.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def read_tsv(path: Path, max_rows: int = 1000) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as fh:
            return list(csv.DictReader(fh, delimiter="\t"))[:max_rows]
    except (OSError, csv.Error, UnicodeDecodeError):
        return []


def dataset_description(root: Path) -> dict[str, Any]:
    meta = read_json(root / "dataset_description.json")
    meta["_present"] = (root / "dataset_description.json").is_file()
    return meta


def participants(root: Path) -> list[dict[str, str]]:
    return read_tsv(root / "participants.tsv")


_DATA_EXTS = (".nii.gz", ".vhdr", ".edf", ".bdf", ".fif", ".set", ".snirf", ".nir", ".nii")


def sidecar_stems(path: Path) -> list[str]:
    """Filename stems a sidecar may hang off.

    BIDS sidecars drop the modality suffix (``_eeg``, ``_bold``, ``_T1w``),
    so both ``<entities>_<modality>`` and ``<entities>`` stems are tried.
    """
    name = path.name
    low = name.lower()
    for ext in _DATA_EXTS:
        if low.endswith(ext):
            base = name[: -len(ext)]
            stems = [base]
            if "_" in base:
                stems.append(base.rsplit("_", 1)[0])
            return stems
    return [path.stem]


def _sibling(path: Path, tag: str) -> Path | None:
    for stem in sidecar_stems(path):
        cand = path.with_name(stem + tag)
        if cand.is_file():
            return cand
    return None


def coordsystem(path: Path) -> dict[str, Any]:
    """``<entities>_coordsystem.json`` next to a data file, if present."""
    cand = _sibling(path, "_coordsystem.json")
    return read_json(cand) if cand else {}


def channels_tsv(path: Path) -> list[dict[str, str]]:
    """Sibling ``*_channels.tsv`` for a recording file."""
    cand = _sibling(path, "_channels.tsv")
    return read_tsv(cand) if cand else []


def events_tsv(path: Path) -> list[dict[str, str]]:
    """Sibling ``*_events.tsv`` for a recording file."""
    cand = _sibling(path, "_events.tsv")
    return read_tsv(cand) if cand else []


def electrodes_tsv(root: Path) -> list[dict[str, str]]:
    for sub in root.rglob("electrodes.tsv"):
        return read_tsv(sub)
    return []


def sidecar_summary(path: Path, electrodes: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Compact per-recording sidecar summary for the scan index."""
    out: dict[str, Any] = {}
    coords = coordsystem(path)
    if coords:
        out["coord_system"] = coords.get("CoordSystem", {})
    chans = channels_tsv(path)
    if chans:
        out["n_channels_meta"] = len(chans)
        out["channel_names"] = [c.get("name", "") for c in chans[:64]]
        types = {c.get("type", "") for c in chans}
        out["channel_types_meta"] = sorted(t for t in types if t)
    ev = events_tsv(path)
    if ev:
        out["n_events_meta"] = len(ev)
    if electrodes:
        out["n_electrodes_meta"] = len(electrodes)
    return out
