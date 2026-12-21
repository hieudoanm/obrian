"""Shared formatting + inspection-metadata helpers for recordings controllers."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from obrian_desktop.core.state import RecordingEntry

_META_KEYS = (
    "format",
    "modality",
    "sfreq",
    "n_channels",
    "n_samples",
    "duration_s",
    "file_size",
    "subject",
    "session",
    "task",
)

_EXCESS_META_KEYS = ("shape", "dtype", "units", "has_positions", "n_events", "channel_types")


def fmt_size(n: int | float | None) -> str:
    if n is None:
        return "—"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return "—"


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    s = float(seconds)
    if s < 60:
        return f"{s:.1f} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{int(m)}m {s:.0f}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m"


def fmt_sfreq(sfreq: float | None) -> str:
    return f"{sfreq:g} Hz" if sfreq else "—"


def fmt_num(n: int | float | None) -> str:
    return "—" if n is None else f"{n:,}"


def fmt_time(ts: float | None) -> str:
    if not ts:
        return "—"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def type_summary(values: list[str]) -> str:
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    if not counts:
        return "—"
    return ", ".join(f"{k}×{v}" if v > 1 else k for k, v in sorted(counts.items()))


def cmp_str(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        s = str(v)
        return s if len(s) < 60 else f"{len(v)} items"
    return str(v)


def jsonable(v: Any) -> str:
    if isinstance(v, (list, dict)):
        return json.dumps(v, default=str)
    return str(v)


def meta_update(meta: dict[str, Any]) -> dict[str, Any]:
    """RecordingEntry field updates from an inspect_file() result.

    A detected ``unknown`` modality never overwrites a concrete one — e.g. a
    sidecar-less .npy keeps whatever modality the user/import assigned.
    """
    fields = {k: meta[k] for k in _META_KEYS if meta.get(k) is not None}
    if fields.get("modality") == "unknown":
        fields.pop("modality", None)
    fields["status"] = "ok" if meta.get("ok") else "error"
    fields["status_detail"] = str(meta.get("error") or "")[:500]
    extra = {k: meta[k] for k in _EXCESS_META_KEYS if k in meta}
    if extra:
        fields["metadata"] = extra
    return fields


def findings_from_inspect(meta: dict[str, Any]) -> list[dict[str, str]]:
    if meta.get("ok"):
        out = [{"text": "File inspected successfully", "kind": "success"}]
    else:
        out = [{"text": f"Inspection failed: {meta.get('error')}", "kind": "error"}]
    if meta.get("bad_channels"):
        out.append(
            {
                "text": f"{len(meta['bad_channels'])} channel(s) flagged bad in file metadata",
                "kind": "warning",
            }
        )
    if meta.get("sfreq") is None:
        out.append(
            {
                "text": "Sampling rate unknown — add 'sampling_rate' to the sidecar",
                "kind": "warning",
            }
        )
    return out


def entry_card(e: RecordingEntry) -> dict[str, Any]:
    missing = not e.exists
    bits = []
    if e.format:
        bits.append(e.format.upper())
    if e.sfreq:
        bits.append(fmt_sfreq(e.sfreq))
    if e.n_channels:
        bits.append(f"{e.n_channels} ch")
    if e.duration_s:
        bits.append(fmt_duration(e.duration_s))
    if e.file_size:
        bits.append(fmt_size(e.file_size))
    if missing:
        status_kind = "warning"
    elif e.status == "ok":
        status_kind = "success"
    elif e.status == "error":
        status_kind = "error"
    else:
        status_kind = "neutral"
    return {
        "id": e.id,
        "name": e.name,
        "badgeText": (e.modality or e.format or "file").upper(),
        "sub": " · ".join(bits) if bits else str(e.path),
        "added": f"Added {time.strftime('%b %d, %Y', time.localtime(e.added_at))}",
        "missing": missing,
        "statusKind": status_kind,
        "derived": e.derived_from is not None,
    }


def metadata_json(
    e: RecordingEntry,
    inspect: dict[str, Any],
    annotation_export: Callable[[str], dict[str, Any]],
) -> str:
    doc = {
        "schema": "obrian-desktop/recording-metadata/1",
        "recording": e.to_dict(),
        "inspection": dict(inspect or {}),
        "annotations": annotation_export(e.id),
    }
    return json.dumps(doc, indent=2, default=str)
