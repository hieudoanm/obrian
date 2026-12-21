"""Recordings page controller — library, inspection, signal viewer, annotations.

Layers:

- ``core.inspect`` does lazy file inspection (metadata only) and bounded
  windowed reads — the controller never loads a whole recording to browse it.
- ``DesktopState`` persists the library index, cached metadata, and user
  annotations (annotations live in app state, never in source files).
- ``DesktopSDK`` stays the authority for anything that touches OBrian models.

All file I/O runs on ``ctx.tasks`` workers; the GUI thread only ever sees
small dict/list payloads.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot

from obrian_desktop.core.context import DesktopContext
from obrian_desktop.core.inspect import SUPPORTED_SUFFIXES, file_events, positions_2d
from obrian_desktop.core.state import RecordingEntry

_MAX_VIEW_CHANNELS = 32
_MAX_VIEW_POINTS = 2400

_SORTS = {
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

_SFREQ_BUCKETS = ("", "lt64", "64_256", "gt256")
_CHANNEL_BUCKETS = ("", "le19", "20_64", "gt64")
_DURATION_BUCKETS = ("", "lt60", "60_600", "gt600")
_STATUS_FILTERS = ("", "ok", "error", "missing", "unknown")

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


def _fmt_size(n: int | float | None) -> str:
    if n is None:
        return "—"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return "—"


def _fmt_duration(seconds: float | None) -> str:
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


def _fmt_sfreq(sfreq: float | None) -> str:
    return f"{sfreq:g} Hz" if sfreq else "—"


def _fmt_num(n: int | float | None) -> str:
    return "—" if n is None else f"{n:,}"


def _entry_card(e: RecordingEntry) -> dict[str, Any]:
    missing = not e.exists
    bits = []
    if e.format:
        bits.append(e.format.upper())
    if e.sfreq:
        bits.append(_fmt_sfreq(e.sfreq))
    if e.n_channels:
        bits.append(f"{e.n_channels} ch")
    if e.duration_s:
        bits.append(_fmt_duration(e.duration_s))
    if e.file_size:
        bits.append(_fmt_size(e.file_size))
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


def _meta_update(meta: dict[str, Any]) -> dict[str, Any]:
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


class RecordingsController(QObject):
    itemsChanged = Signal()
    detailChanged = Signal()
    findingsChanged = Signal()
    channelsChanged = Signal()
    viewerChanged = Signal()
    eventsChanged = Signal()
    spatialChanged = Signal()
    metadataChanged = Signal()
    comparisonChanged = Signal()
    importProbeReady = Signal(str, str, str, str, str, str)  # name,mod,sfreq,ch,dur,fmt
    importRequested = Signal()
    importBatchDone = Signal(int, int)  # imported, failed
    errorOccurred = Signal(str)
    removeRequested = Signal(str)  # entry id
    locateRequested = Signal(str)  # absolute path
    exportRequested = Signal(str, str, str)  # kind, json payload, suggested name
    comparePickerRequested = Signal()
    relinkRequested = Signal(str)  # entry id
    deriveDialogRequested = Signal()

    def __init__(self, ctx: DesktopContext, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._entries: list[RecordingEntry] = []
        # filters
        self._query = ""
        self._f_modality = ""
        self._f_format = ""
        self._f_sfreq = ""
        self._f_channels = ""
        self._f_duration = ""
        self._f_status = ""
        self._sort = "newest"
        # detail state
        self._current: RecordingEntry | None = None
        self._inspect: dict[str, Any] = {}
        self._findings: list[dict[str, str]] = []
        self._file_events_cache: list[dict[str, Any]] = []
        self._wired = False
        # task bookkeeping: kind (or "viewer:<seq>") -> task_id
        self._tasks: dict[str, int] = {}
        self._pending_entry: RecordingEntry | None = None
        self._pending_import: Path | None = None
        self._pending_relink_id: str | None = None
        self._pending_relink_id_probe: str | None = None
        self._pending_derive: tuple[str, float, float] | None = None
        self._derive_estimate = 0
        self._export_pending: tuple[str, str, str] | None = None  # kind,json,name
        self._import_probe: tuple[str, dict[str, Any]] | None = None
        # signal viewer state
        self._viewer_span = 10.0
        self._viewer_offset = 0.0
        self._viewer_all_names: list[str] = []
        self._viewer_visible: set[str] | None = None
        self._viewer_normalize = False
        self._viewer_result: dict[str, Any] = {}
        self._viewer_req = 0
        # comparison
        self._compare_id: str | None = None

    # ------------------------------------------------------------------ utils

    def _ensure_wired(self) -> None:
        if self._wired:
            return
        self._wired = True
        self.ctx.tasks.task_finished.connect(self._on_task_finished)
        self.ctx.tasks.task_failed.connect(self._on_task_failed)

    def _submit(self, kind: str, fn, name: str = "") -> int:
        self._ensure_wired()
        tid = self.ctx.tasks.submit(fn, name=name or kind)
        self._tasks[kind] = tid
        return tid

    def _set_status(self, text: str) -> None:
        fn = getattr(self.ctx, "set_status", None)
        if callable(fn):
            fn(text)

    # ------------------------------------------------------------- library list

    @Property(list, notify=itemsChanged)
    def items(self) -> list[dict[str, Any]]:
        return [_entry_card(e) for e in self._visible()]

    @Property(str, notify=itemsChanged)
    def countText(self) -> str:
        vis = self._visible()
        return f"{len(vis)} / {len(self._entries)} recordings"

    @Property(bool, notify=itemsChanged)
    def isEmpty(self) -> bool:
        return not self._entries

    @Property("QVariantList", notify=itemsChanged)
    def modalityFilters(self) -> list[str]:
        mods = sorted({(e.modality or "unknown") for e in self._entries})
        return [""] + mods

    @Property("QVariantList", notify=itemsChanged)
    def formatFilters(self) -> list[str]:
        fmts = sorted({(e.format or "unknown") for e in self._entries})
        return [""] + fmts

    @Property("QVariantList", constant=True)
    def sfreqBuckets(self) -> list[str]:
        return list(_SFREQ_BUCKETS)

    @Property("QVariantList", constant=True)
    def channelBuckets(self) -> list[str]:
        return list(_CHANNEL_BUCKETS)

    @Property("QVariantList", constant=True)
    def durationBuckets(self) -> list[str]:
        return list(_DURATION_BUCKETS)

    @Property("QVariantList", constant=True)
    def statusFilters(self) -> list[str]:
        return list(_STATUS_FILTERS)

    @Property("QVariantList", constant=True)
    def sortOptions(self) -> list[dict[str, str]]:
        return [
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

    def _bucket_ok(self, e: RecordingEntry) -> bool:
        sf, ch, du = e.sfreq, e.n_channels, e.duration_s
        if self._f_sfreq:
            if sf is None:
                return False
            if self._f_sfreq == "lt64" and not sf < 64:
                return False
            if self._f_sfreq == "64_256" and not 64 <= sf <= 256:
                return False
            if self._f_sfreq == "gt256" and not sf > 256:
                return False
        if self._f_channels:
            if ch is None:
                return False
            if self._f_channels == "le19" and not ch <= 19:
                return False
            if self._f_channels == "20_64" and not 20 <= ch <= 64:
                return False
            if self._f_channels == "gt64" and not ch > 64:
                return False
        if self._f_duration:
            if du is None:
                return False
            if self._f_duration == "lt60" and not du < 60:
                return False
            if self._f_duration == "60_600" and not 60 <= du <= 600:
                return False
            if self._f_duration == "gt600" and not du > 600:
                return False
        return True

    def _visible(self) -> list[RecordingEntry]:
        q = self._query.strip().lower()
        out = []
        for e in self._entries:
            if (
                q
                and q
                not in " ".join(
                    [e.name, e.path, e.modality or "", e.subject or "", e.task or ""]
                ).lower()
            ):
                continue
            if self._f_modality and (e.modality or "unknown") != self._f_modality:
                continue
            if self._f_format and (e.format or "unknown") != self._f_format:
                continue
            if self._f_status:
                if self._f_status == "missing":
                    if e.exists:
                        continue
                elif self._f_status == "unknown":
                    if e.status != "unknown" or not e.exists:
                        continue
                elif e.status != self._f_status:
                    continue
            if not self._bucket_ok(e):
                continue
            out.append(e)
        key, rev = _SORTS.get(self._sort, _SORTS["newest"])
        present, missing_val = [], []
        for e in out:
            v = getattr(e, key, None)
            (missing_val if v is None else present).append(e)
        try:
            present.sort(key=lambda e: getattr(e, key), reverse=rev)
        except TypeError:
            present.sort(key=lambda e: str(getattr(e, key, "")).lower(), reverse=rev)
        return present + missing_val  # unknown values always sort last

    # -- filter/sort slots -----------------------------------------------------

    @Slot()
    def refresh(self) -> None:
        self._entries = self.ctx.state.recordings
        self._set_status(f"{len(self._entries)} recordings")
        self.itemsChanged.emit()
        if self._current is not None and self.detailVisible:
            self.detailChanged.emit()

    @Slot(str)
    def setSearchText(self, text: str) -> None:
        self._query = text
        self.itemsChanged.emit()

    @Slot(str)
    def setModalityFilter(self, value: str) -> None:
        self._f_modality = value
        self.itemsChanged.emit()

    @Slot(str)
    def setFormatFilter(self, value: str) -> None:
        self._f_format = value
        self.itemsChanged.emit()

    @Slot(str)
    def setSfreqFilter(self, value: str) -> None:
        self._f_sfreq = value if value in _SFREQ_BUCKETS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setChannelFilter(self, value: str) -> None:
        self._f_channels = value if value in _CHANNEL_BUCKETS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setDurationFilter(self, value: str) -> None:
        self._f_duration = value if value in _DURATION_BUCKETS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setStatusFilter(self, value: str) -> None:
        self._f_status = value if value in _STATUS_FILTERS else ""
        self.itemsChanged.emit()

    @Slot(str)
    def setSort(self, key: str) -> None:
        self._sort = key if key in _SORTS else "newest"
        self.itemsChanged.emit()

    # -- detail -----------------------------------------------------------------

    @Property(bool, notify=detailChanged)
    def detailVisible(self) -> bool:
        return self._current is not None

    @Property("QVariantMap", notify=detailChanged)
    def detail(self) -> dict[str, Any]:
        e = self._current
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
        insp = self._inspect or {}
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
            "nEvents": int(
                meta.get("n_events") or insp.get("n_events") or len(self._file_events_cache)
            ),
        }

    @Property("QVariantList", notify=detailChanged)
    def overviewRows(self) -> list[dict[str, str]]:
        e = self._current
        if e is None:
            return []
        insp = self._inspect or {}
        meta = e.metadata or {}
        derived_name = ""
        if e.derived_from:
            src = self.ctx.state.recording(e.derived_from)
            derived_name = src.name if src else e.derived_from

        def pick(key: str, entry_val: Any, insp_key: str | None = None):
            v = entry_val if entry_val is not None else insp.get(insp_key or key)
            return v if v is not None else meta.get(key)

        rows = [
            ("Name", e.name),
            ("Path", e.path),
            ("Format", str(pick("format", e.format) or "—").upper()),
            ("Modality", str(pick("modality", e.modality) or "unknown").upper()),
            ("Sampling rate", _fmt_sfreq(pick("sfreq", e.sfreq))),
            ("Channels", _fmt_num(pick("n_channels", e.n_channels))),
            ("Samples", _fmt_num(pick("n_samples", e.n_samples))),
            ("Duration", _fmt_duration(pick("duration_s", e.duration_s))),
            ("Units", insp.get("units") or meta.get("units") or "—"),
            ("Shape", insp.get("shape") or meta.get("shape") or "—"),
            ("Dtype", insp.get("dtype") or meta.get("dtype") or "—"),
            ("File size", _fmt_size(e.file_size)),
            ("Subject", e.subject or insp.get("subject") or "—"),
            ("Session", e.session or "—"),
            ("Task", e.task or "—"),
            ("Added", time.strftime("%Y-%m-%d %H:%M", time.localtime(e.added_at))),
            (
                "Last opened",
                time.strftime("%Y-%m-%d %H:%M", time.localtime(e.last_opened))
                if e.last_opened
                else "—",
            ),
            ("Status", e.status + (f" — {e.status_detail}" if e.status_detail else "")),
        ]
        if derived_name:
            rows.append(("Derived from", derived_name))
        bads = insp.get("bad_channels") or []
        if bads:
            shown = ", ".join(bads[:12]) + ("…" if len(bads) > 12 else "")
            rows.append(("Bad channels", shown))
        return [{"k": k, "v": str(v)} for k, v in rows]

    @Property("QVariantList", notify=findingsChanged)
    def findings(self) -> list[dict[str, str]]:
        return list(self._findings)

    def _channel_names(self) -> list[str]:
        insp = self._inspect or {}
        names = list(insp.get("channel_names") or [])
        n = insp.get("n_channels") or 0
        if not names and n:
            names = [f"ch{i}" for i in range(int(n))]
        return names

    @Property("QVariantList", notify=channelsChanged)
    def channelRows(self) -> list[dict[str, Any]]:
        insp = self._inspect or {}
        names = self._channel_names()
        types = list(insp.get("channel_types") or [])
        units = list(insp.get("channel_units") or [])
        bads = set(insp.get("bad_channels") or [])
        positions = insp.get("channel_positions") or []
        visible = self._viewer_visible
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

    @Property("QVariantList", notify=eventsChanged)
    def eventRows(self) -> list[dict[str, Any]]:
        e = self._current
        if e is None:
            return []
        rows: list[dict[str, Any]] = []
        for ev in self._file_events_cache:
            rows.append(
                {
                    "kind": "file",
                    "id": "",
                    "onset": f"{ev.get('onset_s', 0.0):.3f} s",
                    "duration": (
                        f"{ev.get('duration_s', 0.0):.3f} s" if ev.get("duration_s") else "—"
                    ),
                    "description": ev.get("description") or "(unlabeled)",
                    "editable": False,
                    "onsetS": float(ev.get("onset_s") or 0.0),
                    "sortKey": float(ev.get("onset_s") or 0.0),
                }
            )
        for ann in self.ctx.state.annotations_for(e.id):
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

    @Property(bool, notify=spatialChanged)
    def spatialAvailable(self) -> bool:
        return bool((self._inspect or {}).get("has_positions"))

    @Property("QVariantList", notify=spatialChanged)
    def spatialNames(self) -> list[str]:
        return [str(p.get("name") or "") for p in self.spatialPoints]

    @Property("QVariantList", notify=spatialChanged)
    def spatialPoints(self) -> list[dict[str, Any]]:
        insp = self._inspect or {}
        names = self._channel_names()
        pts = positions_2d(insp.get("channel_positions"))
        out: list[dict[str, Any]] = []
        for i, p in enumerate(pts):
            # Drop all-zero points — they carry no real geometry — but keep the
            # channel name attached so labels stay aligned with positions.
            if p["x"] == 0.0 and p["y"] == 0.0 and p["z"] == 0.0:
                continue
            out.append({**p, "name": names[i] if i < len(names) else f"pt{i}"})
        return out

    @Property("QVariantList", notify=metadataChanged)
    def metadataSections(self) -> list[dict[str, Any]]:
        e = self._current
        if e is None:
            return []
        insp = self._inspect or {}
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
                    (
                        "Sampling rate",
                        f"{insp.get('sfreq')} Hz" if insp.get("sfreq") else "—",
                    ),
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
                    ("Types", _type_summary(insp.get("channel_types") or [])),
                    ("Units", _type_summary(insp.get("channel_units") or [])),
                    (
                        "Spatial positions",
                        "available" if insp.get("has_positions") else "not available",
                    ),
                ],
            ),
        ]
        skip = {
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
        extra = {k: v for k, v in meta.items() if k not in skip}
        if extra:
            sections.append(("App metadata", sorted(extra.items())))
        sections.append(("Inspection", sorted((k, v) for k, v in insp.items() if k not in skip)))
        return [
            {
                "title": title,
                "rows": [{"k": str(k), "v": _jsonable(v)} for k, v in rows],
            }
            for title, rows in sections
        ]

    @Property(str, notify=metadataChanged)
    def metadataJson(self) -> str:
        e = self._current
        if e is None:
            return "{}"
        doc = {
            "schema": "obrian-desktop/recording-metadata/1",
            "recording": e.to_dict(),
            "inspection": dict(self._inspect or {}),
            "annotations": self.ctx.state.annotation_export(e.id),
        }
        return json.dumps(doc, indent=2, default=str)

    # -- open / close ------------------------------------------------------------

    @Slot(str)
    def openRecording(self, entry_id: str) -> None:
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        self._current = entry
        self._inspect = {}
        self._findings = []
        self._file_events_cache = []
        self._viewer_result = {}
        self._viewer_visible = None
        self._viewer_offset = 0.0
        self._compare_id = None
        self.ctx.state.touch_recording(entry_id)
        self._reset_viewer_window()
        for sig in (
            self.detailChanged,
            self.findingsChanged,
            self.channelsChanged,
            self.viewerChanged,
            self.eventsChanged,
            self.spatialChanged,
            self.metadataChanged,
            self.comparisonChanged,
            self.itemsChanged,
        ):
            sig.emit()
        if not entry.exists:
            self._set_status(f"{entry.name} — file not found")
            return
        self._pending_entry = entry
        self._submit(
            "inspect",
            lambda: self._probe(entry),
            name=f"inspect {entry.name}",
        )

    @Slot()
    def closeDetail(self) -> None:
        self._current = None
        self._inspect = {}
        self._findings = []
        self._file_events_cache = []
        self._viewer_result = {}
        self._compare_id = None
        self._tasks.pop("inspect", None)
        self._tasks.pop("validate", None)
        for sig in (
            self.detailChanged,
            self.findingsChanged,
            self.channelsChanged,
            self.viewerChanged,
            self.eventsChanged,
            self.spatialChanged,
            self.metadataChanged,
            self.comparisonChanged,
        ):
            sig.emit()

    def _probe(self, entry: RecordingEntry) -> dict[str, Any]:
        """Worker: inspect metadata + file events in one pass."""
        meta = self.ctx.sdk.inspect_file(entry.path)
        try:
            meta["_events"] = file_events(entry.path)
        except Exception:
            meta["_events"] = []
        return meta

    # -- task dispatch -------------------------------------------------------------

    def _on_task_finished(self, task_id: int, result) -> None:
        kind = next((k for k, v in self._tasks.items() if v == task_id), None)
        if kind is None:
            return
        self._tasks.pop(kind, None)
        base = kind.split(":", 1)[0]
        if base == "inspect":
            self._on_inspect(result)
        elif base == "viewer":
            self._on_viewer_window(kind, result)
        elif base == "validate":
            self._on_validated(result)
        elif base == "relink":
            self._on_relink_probe(result)
        elif base == "derive":
            self._on_derived(result)
        elif base == "batch":
            self._on_batch_import(result)
        elif base == "import_probe":
            self._on_probe_result(result)

    def _on_task_failed(self, task_id: int, msg: str) -> None:
        kind = next((k for k, v in self._tasks.items() if v == task_id), None)
        if kind is None:
            return
        self._tasks.pop(kind, None)
        base = kind.split(":", 1)[0]
        if base == "inspect":
            entry = self._pending_entry
            self._pending_entry = None
            if entry is not None and self._current is not None and entry.id == self._current.id:
                self._inspect = {"ok": False, "error": msg}
                self.ctx.state.update_recording(entry.id, status="error", status_detail=msg[:500])
                self._findings = [{"text": f"Inspection failed: {msg}", "kind": "error"}]
                for sig in (
                    self.detailChanged,
                    self.findingsChanged,
                    self.channelsChanged,
                    self.spatialChanged,
                    self.metadataChanged,
                    self.eventsChanged,
                ):
                    sig.emit()
        elif base == "viewer":
            self._viewer_result = {"error": msg}
            self.viewerChanged.emit()
        elif base == "validate":
            self.errorOccurred.emit(f"Validation failed: {msg}")
        elif base == "relink":
            self.errorOccurred.emit(f"Relink inspection failed: {msg}")
        elif base == "derive":
            self.errorOccurred.emit(f"Could not create derived recording: {msg}")
        elif base == "batch":
            self.errorOccurred.emit(f"Import failed: {msg}")
        elif base == "import_probe":
            self._pending_import = None
            self.errorOccurred.emit(f"Import failed: {msg}")

    def _on_inspect(self, meta: dict[str, Any]) -> None:
        entry = self._pending_entry
        self._pending_entry = None
        if entry is None or self._current is None or entry.id != self._current.id:
            return
        events = meta.pop("_events", []) or []
        self._inspect = meta
        self._file_events_cache = events
        self.ctx.state.update_recording(entry.id, **_meta_update(meta))
        self._current = self.ctx.state.recording(entry.id) or entry
        self._findings = self._findings_from_inspect(meta)
        names = list(meta.get("channel_names") or [])
        n_ch = meta.get("n_channels") or 0
        self._viewer_all_names = names or [f"ch{i}" for i in range(int(n_ch))]
        self._apply_default_visible_channels()
        self._reset_viewer_window()
        self._emit_detail_signals()
        self.refresh()
        self._submit_viewer_window()

    def _emit_detail_signals(self) -> None:
        for sig in (
            self.detailChanged,
            self.findingsChanged,
            self.channelsChanged,
            self.viewerChanged,
            self.eventsChanged,
            self.spatialChanged,
            self.metadataChanged,
        ):
            sig.emit()

    def _findings_from_inspect(self, meta: dict[str, Any]) -> list[dict[str, str]]:
        if meta.get("ok"):
            out = [{"text": "File inspected successfully", "kind": "success"}]
        else:
            out = [{"text": f"Inspection failed: {meta.get('error')}", "kind": "error"}]
        if meta.get("bad_channels"):
            out.append(
                {
                    "text": (
                        f"{len(meta['bad_channels'])} channel(s) flagged bad in file metadata"
                    ),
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

    # -- validation -----------------------------------------------------------------

    @Slot()
    def validateRecording(self) -> None:
        e = self._current
        if e is None or not e.exists:
            return
        self._findings = [{"text": "Validating…", "kind": "neutral"}]
        self.findingsChanged.emit()
        self._submit(
            "validate",
            lambda: self.ctx.sdk.load_recording(e.path, e.modality),
            name=f"validate {e.name}",
        )

    def _on_validated(self, recording) -> None:
        e = self._current
        if e is None:
            return
        findings: list[dict[str, str]] = []
        try:
            raw = recording.findings()
        except Exception as exc:
            raw = []
            findings.append({"text": f"Validation error: {exc}", "kind": "error"})
        for f in raw:
            kind = {"error": "error", "warning": "warning"}.get(
                getattr(f, "severity", ""), "neutral"
            )
            findings.append(
                {
                    "text": f"{getattr(f, 'severity', '?')}: {getattr(f, 'message', str(f))}",
                    "kind": kind,
                }
            )
        if not findings:
            findings = [{"text": "Valid", "kind": "success"}]
        self._findings = findings
        has_error = any(f["kind"] == "error" for f in findings)
        self.ctx.state.update_recording(
            e.id, status="error" if has_error else "ok", status_detail=""
        )
        e.status = "error" if has_error else "ok"
        self.findingsChanged.emit()
        self.detailChanged.emit()
        self.itemsChanged.emit()

    # -- signal viewer ----------------------------------------------------------------

    def _reset_viewer_window(self) -> None:
        insp = self._inspect or {}
        duration = insp.get("duration_s") or (self._current.duration_s if self._current else None)
        self._viewer_span = min(10.0, duration) if duration else 10.0
        self._viewer_offset = 0.0
        self._viewer_result = {}

    def _apply_default_visible_channels(self) -> None:
        names = self._viewer_all_names
        self._viewer_visible = None if len(names) <= 24 else set(names[:24])

    def _visible_names(self) -> list[str]:
        if self._viewer_visible is None:
            return list(self._viewer_all_names)
        return [n for n in self._viewer_all_names if n in self._viewer_visible]

    def _viewer_duration(self) -> float:
        insp = self._inspect or {}
        if insp.get("duration_s"):
            return float(insp["duration_s"])
        e = self._current
        return float(e.duration_s) if e and e.duration_s else 0.0

    def _submit_viewer_window(self) -> None:
        e = self._current
        if e is None or not e.exists:
            return
        insp = self._inspect or {}
        if not insp.get("ok"):
            return
        duration = self._viewer_duration()
        span = self._viewer_span if duration <= 0 else min(self._viewer_span, duration)
        start = (
            min(self._viewer_offset, max(0.0, duration - span)) if duration else self._viewer_offset
        )
        stop = start + span if duration else None
        names = self._visible_names()[:_MAX_VIEW_CHANNELS]
        if not names:
            self._viewer_result = {"error": "No channels selected."}
            self.viewerChanged.emit()
            return
        self._viewer_req += 1
        req = self._viewer_req
        # Keep the previous frame visible while the new window loads.
        self._viewer_result = {**self._viewer_result, "loading": True, "error": ""}
        self.viewerChanged.emit()

        def work():
            return self.ctx.sdk.read_window(
                e.path,
                start_s=start,
                stop_s=stop,
                channel_names=names,
                max_points=_MAX_VIEW_POINTS,
            )

        tid = self.ctx.tasks.submit(work, name="signal window")
        self._tasks[f"viewer:{req}"] = tid
        self._ensure_wired()

    def _on_viewer_window(self, kind: str, result: dict[str, Any]) -> None:
        # Only the most recent request may paint — stale windows are dropped.
        try:
            req = int(kind.split(":", 1)[1])
        except (IndexError, ValueError):
            return
        if req != self._viewer_req:
            return
        self._viewer_result = dict(result)
        self.viewerChanged.emit()
        self.channelsChanged.emit()

    # -- viewer properties ---------------------------------------------------------

    @Property(bool, notify=viewerChanged)
    def viewerLoading(self) -> bool:
        return bool(self._viewer_result.get("loading"))

    @Property(str, notify=viewerChanged)
    def viewerError(self) -> str:
        return str(self._viewer_result.get("error") or "")

    @Property(bool, notify=viewerChanged)
    def viewerHasData(self) -> bool:
        return bool(self._viewer_result.get("data"))

    @Property(float, notify=viewerChanged)
    def viewerT0(self) -> float:
        return float(self._viewer_result.get("t0") or 0.0)

    @Property(float, notify=viewerChanged)
    def viewerT1(self) -> float:
        return float(self._viewer_result.get("t1") or 0.0)

    @Property(float, notify=viewerChanged)
    def viewerSfreq(self) -> float:
        return float(self._viewer_result.get("sfreq") or 0.0)

    @Property(int, notify=viewerChanged)
    def viewerRows(self) -> int:
        return int(self._viewer_result.get("rows") or 0)

    @Property(int, notify=viewerChanged)
    def viewerCols(self) -> int:
        return int(self._viewer_result.get("cols") or 0)

    @Property("QVariantList", notify=viewerChanged)
    def viewerData(self) -> list[float]:
        return list(self._viewer_result.get("data") or [])

    @Property("QVariantList", notify=viewerChanged)
    def viewerNames(self) -> list[str]:
        return list(self._viewer_result.get("names") or [])

    @Property(str, notify=viewerChanged)
    def viewerWindowText(self) -> str:
        if not self.viewerHasData:
            return ""
        return f"{self.viewerT0:.2f} – {self.viewerT1:.2f} s"

    @Property(float, notify=viewerChanged)
    def viewerDuration(self) -> float:
        return self._viewer_duration()

    @Property(float, notify=viewerChanged)
    def viewerOffset(self) -> float:
        return self._viewer_offset

    @Property(float, notify=viewerChanged)
    def viewerSpan(self) -> float:
        return self._viewer_span

    @Property(bool, notify=viewerChanged)
    def viewerNormalize(self) -> bool:
        return self._viewer_normalize

    @Property(int, notify=channelsChanged)
    def visibleChannelCount(self) -> int:
        return len(self._visible_names())

    # -- viewer slots ---------------------------------------------------------------

    @Slot()
    def viewerReset(self) -> None:
        self._viewer_offset = 0.0
        self._reset_viewer_window()
        self._submit_viewer_window()

    @Slot(float)
    def viewerPan(self, fraction: float) -> None:
        """Pan by ``fraction`` of the current window (negative = earlier)."""
        duration = self._viewer_duration()
        if duration <= 0:
            return
        delta = -fraction * self._viewer_span
        self._viewer_offset = max(
            0.0, min(duration - self._viewer_span, self._viewer_offset + delta)
        )
        self.viewerChanged.emit()
        self._submit_viewer_window()

    @Slot(float)
    def viewerZoom(self, factor: float) -> None:
        """Zoom the time window: factor < 1 shrinks it (in), > 1 grows (out)."""
        duration = self._viewer_duration()
        if duration <= 0 or factor <= 0:
            return
        new_span = max(0.02, min(duration, self._viewer_span * factor))
        centre = self._viewer_offset + self._viewer_span / 2.0
        self._viewer_span = new_span
        self._viewer_offset = max(0.0, min(duration - new_span, centre - new_span / 2.0))
        self.viewerChanged.emit()
        self._submit_viewer_window()

    @Slot(str)
    def toggleChannelVisible(self, name: str) -> None:
        if self._viewer_visible is None:
            self._viewer_visible = set(self._viewer_all_names)
        if name in self._viewer_visible:
            self._viewer_visible.discard(name)
        elif len(self._viewer_visible) < _MAX_VIEW_CHANNELS:
            self._viewer_visible.add(name)
        else:
            self.errorOccurred.emit(f"At most {_MAX_VIEW_CHANNELS} channels can be shown at once.")
            return
        self.channelsChanged.emit()
        self._submit_viewer_window()

    @Slot(bool)
    def setAllChannelsVisible(self, visible: bool) -> None:
        self._viewer_visible = None if visible else set()
        self.channelsChanged.emit()
        self._submit_viewer_window()

    @Slot(bool)
    def setViewerNormalize(self, on: bool) -> None:
        self._viewer_normalize = on
        self.viewerChanged.emit()

    # -- annotations ------------------------------------------------------------------

    @Slot(float, float, str)
    def addAnnotation(self, onset_s: float, duration_s: float, text: str) -> None:
        e = self._current
        if e is None:
            return
        text = (text or "").strip()
        if not text:
            self.errorOccurred.emit("Annotation text cannot be empty.")
            return
        if onset_s < 0 or duration_s < 0:
            self.errorOccurred.emit("Annotation times must be ≥ 0.")
            return
        duration = self._viewer_duration()
        if duration and onset_s > duration:
            self.errorOccurred.emit(
                f"Onset {onset_s:.2f} s is beyond the recording duration ({duration:.2f} s)."
            )
            return
        if self.ctx.state.add_annotation(e.id, onset_s, duration_s, text[:500]) is None:
            self.errorOccurred.emit("Could not save annotation.")
            return
        self.ctx.state.log("annotation_added", f"Annotation on {e.name} @ {onset_s:.2f}s")
        self.eventsChanged.emit()
        self._set_status("Annotation saved")

    @Slot(str, float, float, str)
    def updateAnnotation(self, ann_id: str, onset_s: float, duration_s: float, text: str) -> None:
        e = self._current
        if e is None:
            return
        text = (text or "").strip()
        if not text or onset_s < 0 or duration_s < 0:
            self.errorOccurred.emit("Annotation needs text and non-negative times.")
            return
        if (
            self.ctx.state.update_annotation(
                e.id, ann_id, onset_s=onset_s, duration_s=duration_s, text=text[:500]
            )
            is None
        ):
            self.errorOccurred.emit("Annotation not found.")
            return
        self.eventsChanged.emit()

    @Slot(str)
    def deleteAnnotation(self, ann_id: str) -> None:
        e = self._current
        if e is None:
            return
        if not self.ctx.state.delete_annotation(e.id, ann_id):
            self.errorOccurred.emit("Annotation not found.")
            return
        self.eventsChanged.emit()

    @Slot()
    def requestRemove(self) -> None:
        if self._current is not None:
            self.removeRequested.emit(self._current.id)

    @Slot()
    def confirmRemove(self) -> None:
        if self._current is not None:
            self.ctx.state.remove_recording(self._current.id)
            self.refresh()
            self.closeDetail()

    # -- operations --------------------------------------------------------------------

    @Slot()
    def requestLocate(self) -> None:
        e = self._current
        if e is not None and e.exists:
            self.locateRequested.emit(e.path)

    @Slot()
    def requestExportMetadata(self) -> None:
        self._export_pending = (
            "metadata",
            self.metadataJson,
            self._export_name("metadata"),
        )
        self.exportRequested.emit(*self._export_pending)

    @Slot()
    def requestExportAnnotations(self) -> None:
        e = self._current
        if e is None:
            return
        payload = json.dumps(self.ctx.state.annotation_export(e.id), indent=2)
        self._export_pending = (
            "annotations",
            payload,
            self._export_name("annotations"),
        )
        self.exportRequested.emit(*self._export_pending)

    def _export_name(self, kind: str) -> str:
        e = self._current
        stem = (e.name if e else "recording").rsplit(".", 1)[0]
        return f"{stem}-{kind}.json"

    @Slot(str)
    def confirmExport(self, dest: str) -> None:
        pending = self._export_pending
        self._export_pending = None
        if pending is None:
            return
        kind, payload, _ = pending
        path = Path(dest)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload)
        except OSError as exc:
            self.errorOccurred.emit(f"Export failed: {exc}")
            return
        name = self._current.name if self._current else "?"
        self.ctx.state.log("metadata_exported", f"Exported {kind} for {name}")
        self._set_status(f"Exported {path.name}")

    @Slot()
    def requestRelink(self) -> None:
        e = self._current
        if e is not None:
            self._pending_relink_id = e.id
            self.relinkRequested.emit(e.id)

    @Slot(str)
    def confirmRelink(self, new_path: str) -> None:
        entry_id = self._pending_relink_id
        self._pending_relink_id = None
        entry = self.ctx.state.recording(entry_id) if entry_id else self._current
        if entry is None:
            return
        p = Path(new_path).expanduser()
        if not p.is_file():
            self.errorOccurred.emit(f"File not found: {p}")
            return
        if self.ctx.state.relink_recording(entry.id, p) is None:
            self.errorOccurred.emit("Recording no longer in library.")
            return
        if self._current is not None and self._current.id == entry.id:
            self._current = self.ctx.state.recording(entry.id)
            self._inspect = {}
            self._file_events_cache = []
            self._pending_entry = self._current
            self._pending_relink_id_probe = entry.id
            self._submit(
                "relink",
                lambda e=entry: self._probe(e),
                name=f"re-inspect {p.name}",
            )
            self._emit_detail_signals()
        self.refresh()
        self._set_status(f"Relinked {p.name}")

    def _on_relink_probe(self, meta: dict[str, Any]) -> None:
        events = meta.pop("_events", []) or []
        entry_id = self._pending_relink_id_probe
        self._pending_relink_id_probe = None
        entry = self.ctx.state.recording(entry_id) if entry_id else None
        if entry is None:
            return
        self.ctx.state.update_recording(entry.id, **_meta_update(meta))
        if self._current is not None and self._current.id == entry.id:
            self._inspect = meta
            self._file_events_cache = events
            self._findings = self._findings_from_inspect(meta)
            names = list(meta.get("channel_names") or [])
            n_ch = meta.get("n_channels") or 0
            self._viewer_all_names = names or [f"ch{i}" for i in range(int(n_ch))]
            self._apply_default_visible_channels()
            self._reset_viewer_window()
            self._emit_detail_signals()
            self.refresh()
            self._submit_viewer_window()

    @Property(int, notify=viewerChanged)
    def deriveEstimate(self) -> int:
        """Lower-bound sample count of the window being derived (preview size)."""
        return self._derive_estimate

    @Slot()
    def requestDerive(self) -> None:
        """Offer 'save current viewer window as a new recording'."""
        e = self._current
        if e is None or not e.exists or not self.viewerHasData:
            self.errorOccurred.emit("Open a recording and load the signal view first.")
            return
        estimated = (self.viewerRows or 0) * (self.viewerCols or 0)
        self._pending_derive = (e.id, self.viewerT0, self.viewerT1)
        # Full fidelity can be much larger than the decimated preview — the
        # QML dialog warns using viewerRows×viewerCols as a lower bound.
        self._derive_estimate = estimated
        self.deriveDialogRequested.emit()

    @Slot(str)
    def confirmDerive(self, dest: str) -> None:
        pending = self._pending_derive
        if pending is None:
            return
        entry_id, start_s, stop_s = pending
        self._pending_derive = None
        entry = self.ctx.state.recording(entry_id)
        if entry is None:
            return
        path = Path(dest)
        if path.suffix.lower() != ".npy":
            path = path.with_suffix(".npy")
        self._submit(
            "derive",
            lambda: self._derive_work(entry, path, start_s, stop_s),
            name=f"derive {entry.name}",
        )

    def _derive_work(self, entry: RecordingEntry, dest: Path, start_s: float, stop_s: float) -> str:
        from obrian_desktop.core.inspect import extract_window

        win = extract_window(entry.path, start_s=start_s, stop_s=stop_s)
        import numpy as np

        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, np.asarray(win["data"], dtype=np.float32))
        sidecar = {
            "sampling_rate": win["sfreq"],
            "modality": entry.modality or "unknown",
            "units": win.get("units"),
            "channel_names": win["names"],
            "subject": entry.subject,
            "session": entry.session,
            "task": entry.task,
            "derived_from": {
                "path": entry.path,
                "start_s": start_s,
                "stop_s": stop_s,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        }
        sidecar = {k: v for k, v in sidecar.items() if v is not None}
        dest.with_suffix(".npy.json").write_text(json.dumps(sidecar, indent=2))
        return str(dest)

    def _on_derived(self, dest_str: str) -> None:
        dest = Path(dest_str)
        meta = self.ctx.sdk.inspect_file(dest)
        parent_id = self._current.id if self._current else None
        entry = self.ctx.state.add_recording(dest, meta=meta, derived_from=parent_id)
        self.refresh()
        self._set_status(f"Saved derived recording {entry.name}")

    # -- comparison ---------------------------------------------------------------------

    @Slot()
    def startCompare(self) -> None:
        if self._current is not None:
            self.comparePickerRequested.emit()

    @Slot(str)
    def pickCompare(self, entry_id: str) -> None:
        if self._current is None or entry_id == self._current.id:
            return
        if self.ctx.state.recording(entry_id) is None:
            return
        self._compare_id = entry_id
        self.comparisonChanged.emit()

    @Slot()
    def clearCompare(self) -> None:
        self._compare_id = None
        self.comparisonChanged.emit()

    @Property("QVariantList", notify=itemsChanged)
    def compareCandidates(self) -> list[dict[str, str]]:
        e = self._current
        return [{"id": x.id, "name": x.name} for x in self._entries if e is None or x.id != e.id]

    @Property(bool, notify=comparisonChanged)
    def comparisonVisible(self) -> bool:
        return self._compare_id is not None and self._current is not None

    @Property(str, notify=comparisonChanged)
    def comparisonTitle(self) -> str:
        if not self.comparisonVisible:
            return ""
        other = self.ctx.state.recording(self._compare_id or "")
        return f"{self._current.name}  ↔  {other.name if other else '?'}"

    @Property("QVariantList", notify=comparisonChanged)
    def comparisonRows(self) -> list[dict[str, Any]]:
        if not self.comparisonVisible:
            return []
        a, b = self._current, self.ctx.state.recording(self._compare_id or "")
        if a is None or b is None:
            return []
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
            sa, sb = _cmp_str(va), _cmp_str(vb)
            rows.append(
                {
                    "field": label,
                    "left": sa,
                    "right": sb,
                    "differs": sa != sb and not (sa == "—" and sb == "—"),
                }
            )
        return rows

    # -- import -------------------------------------------------------------------------

    @Slot()
    def requestImport(self) -> None:
        """Ask the shell to open the single-file import picker."""
        self.importRequested.emit()

    @Slot(str)
    def probeImport(self, path: str) -> None:
        """Single-file import with a confirmation dialog."""
        p = Path(path)
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            self.errorOccurred.emit(self._unsupported_message(p))
            return
        self._pending_import = p
        self._submit(
            "import_probe",
            lambda: self.ctx.sdk.inspect_file(p),
            name=f"probe {p.name}",
        )

    @staticmethod
    def _unsupported_message(p: Path) -> str:
        from obrian_desktop.core.inspect import inspect_file

        info = inspect_file(p)
        return info.get("error") or f"Unsupported format '{p.suffix}'."

    def _on_probe_result(self, meta: dict[str, Any]) -> None:
        p = self._pending_import
        self._pending_import = None
        if p is None:
            return
        if not meta.get("ok"):
            self.errorOccurred.emit(f"Cannot import {p.name}:\n{meta.get('error')}")
            return
        self._import_probe = (str(p), meta)
        self.importProbeReady.emit(
            p.name,
            str(meta.get("modality") or "unknown"),
            _fmt_sfreq(meta.get("sfreq")),
            _fmt_num(meta.get("n_channels")),
            _fmt_duration(meta.get("duration_s")),
            str(meta.get("format") or p.suffix.lstrip(".")),
        )

    @Slot()
    def confirmImport(self) -> None:
        pending = self._import_probe
        if pending is None:
            return
        path, meta = pending
        self._import_probe = None
        self._register_import(path, meta)
        self.importProbeReady.emit("", "", "", "", "", "")  # close probe dialog

    def _register_import(self, path: str, meta: dict[str, Any]) -> None:
        entry = self.ctx.state.add_recording(Path(path), meta=meta)
        self.refresh()
        self._set_status(f"Imported {entry.name}")

    @Slot("QVariantList")
    def importPaths(self, paths: list[str]) -> None:
        """Batch import (multi-select dialog / drag & drop). No per-file dialog."""
        clean = [str(p) for p in paths if p]
        if not clean:
            return
        self._submit(
            "batch",
            lambda: [(p, self.ctx.sdk.inspect_file(p)) for p in clean],
            name=f"import {len(clean)} file(s)",
        )

    def _on_batch_import(self, results: list[tuple[str, dict[str, Any]]]) -> None:
        ok = fail = 0
        errors: list[str] = []
        for path, meta in results:
            if meta.get("ok"):
                self._register_import(path, meta)
                ok += 1
            else:
                fail += 1
                errors.append(f"{Path(path).name}: {meta.get('error')}")
        self.importBatchDone.emit(ok, fail)
        if errors:
            shown = "\n".join(errors[:8])
            if len(errors) > 8:
                shown += f"\n… and {len(errors) - 8} more"
            self.errorOccurred.emit(f"Some files could not be imported:\n{shown}")
        if ok:
            self._set_status(f"Imported {ok} recording(s)" + (f", {fail} failed" if fail else ""))

    # -- experiment hand-off --------------------------------------------------------------

    @Slot()
    def useInExperiment(self) -> None:
        e = self._current
        if e is None:
            return
        ctl = getattr(self.ctx, "ctl_experiments", None)
        nav = getattr(self.ctx, "navigate", None)
        if ctl is not None and hasattr(ctl, "openWizard"):
            ctl.openWizard()
            if hasattr(ctl, "setWizardRec"):
                ctl.setWizardRec(e.id)
        if callable(nav):
            nav("experiments")


def _type_summary(values: list[str]) -> str:
    counts: dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    if not counts:
        return "—"
    return ", ".join(f"{k}×{v}" if v > 1 else k for k, v in sorted(counts.items()))


def _cmp_str(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        s = str(v)
        return s if len(s) < 60 else f"{len(v)} items"
    return str(v)


def _jsonable(v: Any) -> str:
    if isinstance(v, (list, dict)):
        return json.dumps(v, default=str)
    return str(v)
