"""Pure builders for the recording detail tabs (overview/metadata)."""

from __future__ import annotations

import time
from typing import Any

from obrian_desktop.controllers.recordings.formatting import (
    fmt_duration,
    fmt_num,
    fmt_sfreq,
    fmt_size,
    fmt_time,
    jsonable,
    type_summary,
)
from obrian_desktop.core.state import RecordingEntry

_INSPECT_SKIP = {
    "shape",
    "dtype",
    "units",
    "has_positions",
    "n_events",
    "channel_types",
    "channel_names",
    "channel_units",
    "channel_positions",
    "bad_channels",
}


def detail_map(e: RecordingEntry | None, inspect: dict[str, Any], n_events: int) -> dict[str, Any]:
    if e is None:
        return {
            "name": "",
            "path": "",
            "missing": False,
            "statusText": "",
            "statusDetail": "",
            "modality": "",
            "format": "",
            "derived": False,
            "canSignal": False,
            "hasPositions": False,
            "nEvents": 0,
        }
    insp = inspect or {}
    status = (
        "Missing — file not found"
        if not e.exists
        else {
            "ok": "Validated",
            "error": "Inspection failed",
            "unknown": "Not inspected yet",
        }.get(e.status, e.status)
    )
    meta = e.metadata or {}
    return {
        "name": e.name,
        "path": e.path,
        "missing": not e.exists,
        "statusText": status,
        "statusDetail": e.status_detail or str(insp.get("error") or ""),
        "modality": (e.modality or insp.get("modality") or "unknown").upper(),
        "format": (e.format or insp.get("format") or "—").upper(),
        "derived": e.derived_from is not None,
        "canSignal": bool(insp.get("ok"))
        and insp.get("sfreq") is not None
        and (insp.get("n_channels") or 0) > 0,
        "hasPositions": bool(meta.get("has_positions") or insp.get("has_positions")),
        "nEvents": int(meta.get("n_events") or insp.get("n_events") or n_events),
    }


def overview_rows(
    e: RecordingEntry,
    inspect: dict[str, Any],
    derived_name: str,
) -> list[dict[str, str]]:
    insp = inspect or {}
    meta = e.metadata or {}

    def pick(key: str, entry_val: Any, insp_key: str | None = None):
        v = entry_val if entry_val is not None else insp.get(insp_key or key)
        return v if v is not None else meta.get(key)

    rows = [
        ("Name", e.name),
        ("Path", e.path),
        ("Format", str(pick("format", e.format) or "—").upper()),
        ("Modality", str(pick("modality", e.modality) or "unknown").upper()),
        ("Sampling rate", fmt_sfreq(pick("sfreq", e.sfreq))),
        ("Channels", fmt_num(pick("n_channels", e.n_channels))),
        ("Samples", fmt_num(pick("n_samples", e.n_samples))),
        ("Duration", fmt_duration(pick("duration_s", e.duration_s))),
        ("Units", insp.get("units") or meta.get("units") or "—"),
        ("Shape", insp.get("shape") or meta.get("shape") or "—"),
        ("Dtype", insp.get("dtype") or meta.get("dtype") or "—"),
        ("File size", fmt_size(e.file_size)),
        ("Subject", e.subject or insp.get("subject") or "—"),
        ("Session", e.session or "—"),
        ("Task", e.task or "—"),
        ("Added", fmt_time(e.added_at)),
        ("Last opened", fmt_time(e.last_opened)),
        ("Status", e.status + (f" — {e.status_detail}" if e.status_detail else "")),
    ]
    if derived_name:
        rows.append(("Derived from", derived_name))
    bads = insp.get("bad_channels") or []
    if bads:
        shown = ", ".join(bads[:12]) + ("…" if len(bads) > 12 else "")
        rows.append(("Bad channels", shown))
    return [{"k": k, "v": str(v)} for k, v in rows]


def metadata_sections(e: RecordingEntry, inspect: dict[str, Any]) -> list[dict[str, Any]]:
    insp = inspect or {}
    meta = e.metadata or {}
    sections = [
        (
            "Recording",
            [
                ("Library ID", e.id),
                ("Name", e.name),
                ("Source path", e.path),
                ("Format", e.format or insp.get("format") or "—"),
                ("Modality", e.modality or insp.get("modality") or "—"),
                ("Status", e.status),
                ("Added", time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(e.added_at))),
                (
                    "Last opened",
                    time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(e.last_opened))
                    if e.last_opened
                    else "—",
                ),
                ("Derived from", e.derived_from or "—"),
            ],
        ),
        (
            "Acquisition",
            [
                ("Sampling rate", f"{insp.get('sfreq')} Hz" if insp.get("sfreq") else "—"),
                ("Samples", insp.get("n_samples", "—")),
                (
                    "Duration",
                    f"{insp.get('duration_s'):.3f} s"
                    if insp.get("duration_s") is not None
                    else "—",
                ),
                ("Units", insp.get("units") or meta.get("units") or "—"),
                ("Shape", insp.get("shape") or meta.get("shape") or "—"),
                ("Dtype", insp.get("dtype") or meta.get("dtype") or "—"),
                ("Subject", e.subject or insp.get("subject") or "—"),
                ("Session", e.session or "—"),
                ("Task", e.task or "—"),
                ("Bad channels", ", ".join(insp.get("bad_channels") or []) or "none"),
                ("File events", insp.get("n_events", 0)),
            ],
        ),
        (
            "Channels",
            [
                ("Count", insp.get("n_channels", "—")),
                ("Types", type_summary(insp.get("channel_types") or [])),
                ("Units", type_summary(insp.get("channel_units") or [])),
                (
                    "Spatial positions",
                    "available" if insp.get("has_positions") else "not available",
                ),
            ],
        ),
    ]
    skip = _INSPECT_SKIP | {"channel_units", "channel_positions"}
    extra = {k: v for k, v in meta.items() if k not in skip}
    if extra:
        sections.append(("App metadata", sorted(extra.items())))
    sections.append(("Inspection", sorted((k, v) for k, v in insp.items() if k not in skip)))
    return [
        {
            "title": title,
            "rows": [{"k": str(k), "v": jsonable(v)} for k, v in rows],
        }
        for title, rows in sections
    ]
