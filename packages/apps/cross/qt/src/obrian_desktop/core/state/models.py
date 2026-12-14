"""Desktop state dataclasses — recordings, activity, settings."""

from __future__ import annotations

import time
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
    checksum: str = ""  # SHA-256 of file contents; "" = not yet computed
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
class DatasetEntry:
    """A registered dataset root folder (BIDS or plain directory)."""

    id: str
    name: str
    root: str
    kind: str = ""  # "bids" | "" (plain folder)
    added_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DatasetEntry:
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
