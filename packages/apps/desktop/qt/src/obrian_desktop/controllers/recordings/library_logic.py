"""Library filter/sort engine — pure functions over RecordingEntry lists."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from obrian_desktop.core.state import RecordingEntry

SORTS = {
    "newest": ("added_at", True),
    "oldest": ("added_at", False),
    "name": ("name", False),
    "name_desc": ("name", True),
    "longest": ("duration_s", True),
    "shortest": ("duration_s", False),
    "most_channels": ("n_channels", True),
    "largest": ("file_size", True),
    "modality": ("modality", False),
}

SFREQ_BUCKETS = ("", "lt64", "64_256", "gt256")
CHANNEL_BUCKETS = ("", "le19", "20_64", "gt64")
DURATION_BUCKETS = ("", "lt60", "60_600", "gt600")
STATUS_FILTERS = ("", "ok", "error", "missing", "unknown")

SORT_OPTIONS = [
    {"key": "newest", "label": "Newest first"},
    {"key": "oldest", "label": "Oldest first"},
    {"key": "name", "label": "Name A–Z"},
    {"key": "name_desc", "label": "Name Z–A"},
    {"key": "longest", "label": "Longest duration"},
    {"key": "shortest", "label": "Shortest duration"},
    {"key": "most_channels", "label": "Most channels"},
    {"key": "largest", "label": "Largest file"},
    {"key": "modality", "label": "Modality"},
]


@dataclass
class LibraryFilters:
    query: str = ""
    modality: str = ""
    format: str = ""
    sfreq: str = ""
    channels: str = ""
    duration: str = ""
    status: str = ""
    sort: str = "newest"
    extra: dict[str, Any] = field(default_factory=dict)


def _bucket_ok(e: RecordingEntry, f: LibraryFilters) -> bool:
    sf, ch, du = e.sfreq, e.n_channels, e.duration_s
    if f.sfreq:
        if sf is None:
            return False
        if f.sfreq == "lt64" and not sf < 64:
            return False
        if f.sfreq == "64_256" and not 64 <= sf <= 256:
            return False
        if f.sfreq == "gt256" and not sf > 256:
            return False
    if f.channels:
        if ch is None:
            return False
        if f.channels == "le19" and not ch <= 19:
            return False
        if f.channels == "20_64" and not 20 <= ch <= 64:
            return False
        if f.channels == "gt64" and not ch > 64:
            return False
    if f.duration:
        if du is None:
            return False
        if f.duration == "lt60" and not du < 60:
            return False
        if f.duration == "60_600" and not 60 <= du <= 600:
            return False
        if f.duration == "gt600" and not du > 600:
            return False
    return True


def visible_entries(entries: list[RecordingEntry], f: LibraryFilters) -> list[RecordingEntry]:
    q = f.query.strip().lower()
    out = []
    for e in entries:
        if (
            q
            and q
            not in " ".join(
                [e.name, e.path, e.modality or "", e.subject or "", e.task or ""]
            ).lower()
        ):
            continue
        if f.modality and (e.modality or "unknown") != f.modality:
            continue
        if f.format and (e.format or "unknown") != f.format:
            continue
        if f.status:
            if f.status == "missing":
                if e.exists:
                    continue
            elif f.status == "unknown":
                if e.status != "unknown" or not e.exists:
                    continue
            elif e.status != f.status:
                continue
        if not _bucket_ok(e, f):
            continue
        out.append(e)
    key, rev = SORTS.get(f.sort, SORTS["newest"])
    present, missing_val = [], []
    for e in out:
        v = getattr(e, key, None)
        (missing_val if v is None else present).append(e)
    try:
        present.sort(key=lambda e: getattr(e, key), reverse=rev)
    except TypeError:
        present.sort(key=lambda e: str(getattr(e, key, "")).lower(), reverse=rev)
    return present + missing_val  # unknown values always sort last
