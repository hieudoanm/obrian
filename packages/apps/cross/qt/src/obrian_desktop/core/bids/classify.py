"""File classification — path + suffix tables → scan record kind/modality.

``classify`` decides whether a filesystem entry is a data record, a
metadata sidecar, or ignorable. It is discovery-level only; compliance
checking lives in ``validate.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from obrian_desktop.core.bids.entities import (
    _META_NAMES,
    DATATYPES,
    SUFFIXES,
    file_suffix,
    parse_entities,
)


def classify(path: Path, parts: tuple[str, ...]) -> dict[str, Any] | None:
    """Classify a file into a scan record, or ``None`` for non-data files.

    Returns ``{kind, modality, entities, datatype, inspectable}`` where
    ``kind`` ∈ signal|volume|meta and ``modality`` is the BIDS datatype dir
    or an inferred modality label.
    """
    name = path.name
    if name.startswith((".", "_")) or name in _META_NAMES:
        return None
    suffix = file_suffix(name)
    info = SUFFIXES.get(suffix)
    if info is None:
        return None
    if info["kind"] == "meta":
        # TSV/JSON sidecars still get surfaced as meta records when they
        # carry BIDS meaning (events/channels/electrodes/coordsystem).
        role = _meta_role(name)
        if role is None:
            return None
        merged: dict[str, str] = {}
        for part in parts:
            merged.update(parse_entities(part))
        merged.update(parse_entities(path.stem))
        return {
            "kind": "meta",
            "role": role,
            "modality": _modality_of(parts, name),
            "entities": merged,
            "datatype": _datatype_of(parts),
            "inspectable": False,
        }
    # Entities may live in directory names (sub-01/) as well as the filename;
    # filename entities win on conflict.
    merged: dict[str, str] = {}
    for part in parts:
        merged.update(parse_entities(part))
    merged.update(parse_entities(path.stem))
    return {
        "kind": info["kind"],
        "role": "",
        "modality": _modality_of(parts, name),
        "entities": merged,
        "datatype": _datatype_of(parts),
        "inspectable": bool(info["inspectable"]),
    }


def _meta_role(name: str) -> str | None:
    low = name.lower()
    if low.endswith("_events.tsv") or low == "events.tsv":
        return "events"
    if low.endswith("_channels.tsv") or low == "channels.tsv":
        return "channels"
    if low.endswith("_electrodes.tsv") or low == "electrodes.tsv":
        return "electrodes"
    if low.endswith("_scans.tsv") or low == "scans.tsv":
        return "scans"
    if low.endswith(".json") and any(
        k in low for k in ("coordsystem", "_events", "channels", "electrodes")
    ):
        return "sidecar"
    return None


def _datatype_of(parts: tuple[str, ...]) -> str:
    matches = [part.lower() for part in parts if part.lower() in DATATYPES]
    for dt in matches:
        if dt not in {"derivatives", "code", "sourcemodel"}:
            return dt
    return matches[0] if matches else ""


def _modality_of(parts: tuple[str, ...], name: str) -> str:
    dt = _datatype_of(parts)
    if dt in {"eeg", "meg", "ieeg", "fnirs", "fmri", "anat"}:
        return dt
    low = name.lower()
    for suffix, mod in (("_bold", "fmri"), ("_eeg", "eeg"), ("_meg", "meg"), ("_ieeg", "ieeg")):
        if suffix in low:
            return mod
    return dt or "file"
