"""Pure builders for channels/events/spatial/compare rows."""

from __future__ import annotations

import time
from typing import Any

from obrian_desktop.controllers.recordings.formatting import cmp_str
from obrian_desktop.controllers.recordings.session import ViewerState
from obrian_desktop.core.inspect import positions_2d
from obrian_desktop.core.state import RecordingEntry


def channel_names(inspect: dict[str, Any]) -> list[str]:
    names = list(inspect.get("channel_names") or [])
    n = inspect.get("n_channels") or 0
    if not names and n:
        names = [f"ch{i}" for i in range(int(n))]
    return names


def channel_rows(inspect: dict[str, Any], viewer: ViewerState) -> list[dict[str, Any]]:
    insp = inspect or {}
    names = channel_names(insp)
    types = list(insp.get("channel_types") or [])
    units = list(insp.get("channel_units") or [])
    bads = set(insp.get("bad_channels") or [])
    positions = insp.get("channel_positions") or []
    visible = viewer.visible
    rows = []
    for i, name in enumerate(names):
        has_pos = False
        if i < len(positions):
            try:
                has_pos = any(float(v) != 0.0 for v in positions[i][:3])
            except (TypeError, ValueError, IndexError):
                has_pos = False
        rows.append(
            {
                "index": i,
                "name": name,
                "type": types[i] if i < len(types) else "—",
                "unit": units[i] if i < len(units) else "—",
                "bad": name in bads,
                "hasPos": has_pos,
                "visible": visible is None or name in visible,
            }
        )
    return rows


def event_rows(
    file_events: list[dict[str, Any]], user_annotations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ev in file_events:
        rows.append(
            {
                "kind": "file",
                "id": "",
                "onset": f"{ev.get('onset_s', 0.0):.3f} s",
                "duration": (f"{ev.get('duration_s', 0.0):.3f} s" if ev.get("duration_s") else "—"),
                "description": ev.get("description") or "(unlabeled)",
                "editable": False,
                "onsetS": float(ev.get("onset_s") or 0.0),
                "sortKey": float(ev.get("onset_s") or 0.0),
            }
        )
    for ann in user_annotations:
        rows.append(
            {
                "kind": "user",
                "id": ann["id"],
                "onset": f"{float(ann.get('onset_s') or 0):.3f} s",
                "duration": f"{float(ann.get('duration_s') or 0):.3f} s",
                "description": ann.get("text", ""),
                "editable": True,
                "onsetS": float(ann.get("onset_s") or 0),
                "sortKey": float(ann.get("onset_s") or 0),
            }
        )
    rows.sort(key=lambda r: (r["sortKey"], 0 if r["kind"] == "file" else 1))
    for r in rows:
        r.pop("sortKey", None)
    return rows


def spatial_points(inspect: dict[str, Any]) -> list[dict[str, Any]]:
    insp = inspect or {}
    names = channel_names(insp)
    pts = positions_2d(insp.get("channel_positions"))
    out: list[dict[str, Any]] = []
    for i, p in enumerate(pts):
        # Drop all-zero points — they carry no real geometry — but keep the
        # channel name attached so labels stay aligned with positions.
        if p["x"] == 0.0 and p["y"] == 0.0 and p["z"] == 0.0:
            continue
        out.append({**p, "name": names[i] if i < len(names) else f"pt{i}"})
    return out


def spatial_names(points: list[dict[str, Any]]) -> list[str]:
    return [str(p.get("name") or "") for p in points]


def compare_rows(a: RecordingEntry, b: RecordingEntry) -> list[dict[str, Any]]:
    am, bm = a.metadata or {}, b.metadata or {}
    fields = [
        ("Modality", a.modality, b.modality),
        ("Format", a.format, b.format),
        ("Sampling rate (Hz)", a.sfreq, b.sfreq),
        ("Channels", a.n_channels, b.n_channels),
        ("Samples", a.n_samples, b.n_samples),
        ("Duration (s)", a.duration_s, b.duration_s),
        ("File size (B)", a.file_size, b.file_size),
        ("Subject", a.subject, b.subject),
        ("Session", a.session, b.session),
        ("Task", a.task, b.task),
        ("Status", a.status, b.status),
        ("Units", am.get("units"), bm.get("units")),
        ("Shape", am.get("shape"), bm.get("shape")),
        ("Dtype", am.get("dtype"), bm.get("dtype")),
        ("File events", am.get("n_events"), bm.get("n_events")),
        (
            "Added",
            time.strftime("%Y-%m-%d", time.localtime(a.added_at)),
            time.strftime("%Y-%m-%d", time.localtime(b.added_at)),
        ),
    ]
    rows = []
    for label, va, vb in fields:
        sa, sb = cmp_str(va), cmp_str(vb)
        rows.append(
            {
                "field": label,
                "left": sa,
                "right": sb,
                "differs": sa != sb and not (sa == "—" and sb == "—"),
            }
        )
    return rows
