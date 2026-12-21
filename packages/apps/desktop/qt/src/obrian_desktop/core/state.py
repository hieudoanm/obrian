"""Application state — persisted under the OBrian config root.

The SDK has no "recording library" or "experiment history" concept, so the
GUI keeps a small JSON index at ``<obrian root>/desktop/state.json``. It stores
pointers to user files (never copies them), cached inspection metadata, user
annotations, plus UI settings. SDK-owned state (model installs, runtime
status) is always read live from the SDK.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RecordingEntry:
    """A file the user imported into the desktop library.

    Scalar fields are a cached copy of :func:`obrian_desktop.core.inspect.
    inspect_file` output so the library can filter/sort without re-reading
    files. ``metadata`` carries anything else worth keeping (shape, dtype,
    units, channel-position availability).
    """

    id: str
    name: str
    path: str
    modality: str | None = None
    added_at: float = field(default_factory=time.time)
    # Cached inspection results (None = not yet inspected).
    format: str | None = None
    sfreq: float | None = None
    n_channels: int | None = None
    n_samples: int | None = None
    duration_s: float | None = None
    file_size: int | None = None
    subject: str | None = None
    session: str | None = None
    task: str | None = None
    status: str = "unknown"  # unknown | ok | error — "missing" is checked live
    status_detail: str = ""
    last_opened: float | None = None
    # Provenance for derived recordings (id of the library entry it came from).
    derived_from: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RecordingEntry:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @property
    def file_path(self) -> Path:
        return Path(self.path)

    @property
    def exists(self) -> bool:
        """Live check — never cached, so relinking is detected honestly."""
        try:
            return self.file_path.is_file()
        except OSError:
            return False


@dataclass
class ActivityItem:
    kind: str  # model_installed | recording_imported | inference_completed | experiment_saved | ...
    text: str
    at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ActivityItem:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class DesktopSettings:
    theme: str = "light"  # dark | light | system
    default_device: str = "auto"
    output_dir: str = ""  # empty -> obrian config results_dir
    examples_seeded: bool = False


class DesktopState:
    """JSON-backed GUI state. Cheap to construct; loads lazily."""

    MAX_ACTIVITY = 50

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from obrian.core.config import Config

            path = Config().root / "desktop" / "state.json"
        self._path = Path(path)
        self._recordings: dict[str, RecordingEntry] = {}
        self._annotations: dict[str, list[dict[str, Any]]] = {}
        self._activity: list[ActivityItem] = []
        self._settings = DesktopSettings()
        self._loaded = False

    @property
    def root_dir(self) -> Path:
        """Directory holding desktop state (``<obrian root>/desktop``)."""
        self._ensure_loaded()
        return self._path.parent

    @property
    def settings(self) -> DesktopSettings:
        self._ensure_loaded()
        return self._settings

    # -- persistence ---------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text())
        except (json.JSONDecodeError, OSError):
            return
        for d in raw.get("recordings", []):
            try:
                e = RecordingEntry.from_dict(d)
                self._recordings[e.id] = e
            except TypeError:
                continue
        for entry_id, anns in (raw.get("annotations") or {}).items():
            if isinstance(anns, list):
                self._annotations[str(entry_id)] = [a for a in anns if isinstance(a, dict)]
        for d in raw.get("activity", [])[-self.MAX_ACTIVITY :]:
            try:
                self._activity.append(ActivityItem.from_dict(d))
            except TypeError:
                continue
        s = raw.get("settings", {})
        for k, v in s.items():
            if hasattr(self._settings, k):
                setattr(self._settings, k, v)

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "recordings": [e.to_dict() for e in self._recordings.values()],
            "annotations": self._annotations,
            "activity": [a.to_dict() for a in self._activity[-self.MAX_ACTIVITY :]],
            "settings": asdict(self._settings),
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self._path)

    # -- recordings ----------------------------------------------------------

    @property
    def recordings(self) -> list[RecordingEntry]:
        self._ensure_loaded()
        return sorted(self._recordings.values(), key=lambda e: e.added_at, reverse=True)

    @staticmethod
    def _meta_fields(meta: dict[str, Any] | None) -> dict[str, Any]:
        """Map an inspect_file() result onto RecordingEntry fields."""
        m = meta or {}
        out: dict[str, Any] = {}
        for key in (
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
        ):
            if m.get(key) is not None:
                out[key] = m[key]
        if m.get("ok"):
            out["status"] = "ok"
            out["status_detail"] = ""
        elif m.get("error"):
            out["status"] = "error"
            out["status_detail"] = str(m["error"])[:500]
        extra = {
            k: m[k]
            for k in ("shape", "dtype", "units", "has_positions", "n_events", "channel_types")
            if k in m
        }
        if extra:
            out["metadata"] = extra
        return out

    def add_recording(
        self,
        path: str | Path,
        modality: str | None = None,
        meta: dict[str, Any] | None = None,
        derived_from: str | None = None,
    ) -> RecordingEntry:
        self._ensure_loaded()
        p = Path(path).expanduser().resolve()
        for e in self._recordings.values():
            if Path(e.path) == p:
                return e
        fields = self._meta_fields(meta)
        if modality is not None:
            fields["modality"] = modality
        entry = RecordingEntry(
            id=uuid.uuid4().hex[:12],
            name=p.name,
            path=str(p),
            derived_from=derived_from,
            **{k: v for k, v in fields.items() if k != "metadata"},
            metadata=fields.get("metadata", {}),
        )
        self._recordings[entry.id] = entry
        self.log("recording_imported", f"Imported {entry.name}")
        self.save()
        return entry

    def remove_recording(self, entry_id: str) -> None:
        self._ensure_loaded()
        e = self._recordings.pop(entry_id, None)
        if e:
            self._annotations.pop(entry_id, None)
            self.log("recording_removed", f"Removed {e.name} from library")
            self.save()

    def recording(self, entry_id: str) -> RecordingEntry | None:
        self._ensure_loaded()
        return self._recordings.get(entry_id)

    def update_recording(self, entry_id: str, **fields: Any) -> RecordingEntry | None:
        """Update whitelisted fields on an entry; unknown keys are ignored."""
        self._ensure_loaded()
        e = self._recordings.get(entry_id)
        if e is None:
            return None
        allowed = set(RecordingEntry.__dataclass_fields__) - {"id", "path", "added_at"}
        for k, v in fields.items():
            if k in allowed:
                setattr(e, k, v)
        self.save()
        return e

    def relink_recording(self, entry_id: str, new_path: str | Path) -> RecordingEntry | None:
        """Point an entry at a moved file. Keeps id, annotations and history."""
        self._ensure_loaded()
        e = self._recordings.get(entry_id)
        if e is None:
            return None
        p = Path(new_path).expanduser().resolve()
        e.path = str(p)
        e.name = p.name
        e.status = "unknown"
        e.status_detail = ""
        e.file_size = None
        self.log("recording_relinked", f"Relinked {e.name}")
        self.save()
        return e

    def touch_recording(self, entry_id: str) -> None:
        self.update_recording(entry_id, last_opened=time.time())

    # -- annotations ---------------------------------------------------------
    #
    # User-created markers live in the desktop state — NEVER inside the source
    # recording file. File-native events/annotations are read live from the
    # recording by the inspector and merged at display time.

    def annotations_for(self, entry_id: str) -> list[dict[str, Any]]:
        self._ensure_loaded()
        return sorted(
            self._annotations.get(entry_id, []),
            key=lambda a: (float(a.get("onset_s") or 0.0), str(a.get("id") or "")),
        )

    def add_annotation(
        self, entry_id: str, onset_s: float, duration_s: float, text: str
    ) -> dict[str, Any] | None:
        self._ensure_loaded()
        if self._recordings.get(entry_id) is None:
            return None
        ann = {
            "id": uuid.uuid4().hex[:10],
            "onset_s": float(onset_s),
            "duration_s": float(duration_s),
            "text": text,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        self._annotations.setdefault(entry_id, []).append(ann)
        self.save()
        return ann

    def update_annotation(self, entry_id: str, ann_id: str, **fields: Any) -> dict[str, Any] | None:
        self._ensure_loaded()
        for ann in self._annotations.get(entry_id, []):
            if ann.get("id") == ann_id:
                for k in ("onset_s", "duration_s", "text"):
                    if k in fields:
                        ann[k] = fields[k]
                ann["updated_at"] = time.time()
                self.save()
                return ann
        return None

    def delete_annotation(self, entry_id: str, ann_id: str) -> bool:
        self._ensure_loaded()
        anns = self._annotations.get(entry_id, [])
        kept = [a for a in anns if a.get("id") != ann_id]
        if len(kept) == len(anns):
            return False
        self._annotations[entry_id] = kept
        self.save()
        return True

    def annotation_export(self, entry_id: str) -> dict[str, Any]:
        """Machine-readable annotation document for export."""
        entry = self.recording(entry_id)
        return {
            "schema": "obrian-desktop/annotations/1",
            "recording": {
                "id": entry_id,
                "name": entry.name if entry else None,
                "path": entry.path if entry else None,
            },
            "annotations": self.annotations_for(entry_id),
        }

    # -- activity ------------------------------------------------------------

    @property
    def activity(self) -> list[ActivityItem]:
        self._ensure_loaded()
        return list(reversed(self._activity))

    def log(self, kind: str, text: str) -> None:
        self._ensure_loaded()
        self._activity.append(ActivityItem(kind=kind, text=text))
        self._activity = self._activity[-self.MAX_ACTIVITY :]
        self.save()

    # -- settings ------------------------------------------------------------

    def update_settings(self, **kwargs: Any) -> None:
        self._ensure_loaded()
        for k, v in kwargs.items():
            if hasattr(self._settings, k):
                setattr(self._settings, k, v)
        self.save()
