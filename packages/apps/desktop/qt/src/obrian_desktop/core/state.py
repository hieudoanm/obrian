"""Application state — persisted under the OBrian config root.

The SDK has no "recording library" or "experiment history" concept, so the
GUI keeps a small JSON index at ``<obrian root>/desktop/state.json``. It stores
pointers to user files (never copies them) plus UI settings. SDK-owned state
(model installs, runtime status) is always read live from the SDK.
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
    """A file the user imported into the desktop library."""

    id: str
    name: str
    path: str
    modality: str | None = None
    added_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RecordingEntry:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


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

    def add_recording(self, path: str | Path, modality: str | None = None) -> RecordingEntry:
        self._ensure_loaded()
        p = Path(path).expanduser().resolve()
        for e in self._recordings.values():
            if Path(e.path) == p:
                return e
        entry = RecordingEntry(
            id=uuid.uuid4().hex[:12],
            name=p.name,
            path=str(p),
            modality=modality,
        )
        self._recordings[entry.id] = entry
        self.log("recording_imported", f"Imported {entry.name}")
        self.save()
        return entry

    def remove_recording(self, entry_id: str) -> None:
        self._ensure_loaded()
        e = self._recordings.pop(entry_id, None)
        if e:
            self.log("recording_removed", f"Removed {e.name} from library")
            self.save()

    def recording(self, entry_id: str) -> RecordingEntry | None:
        self._ensure_loaded()
        return self._recordings.get(entry_id)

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
