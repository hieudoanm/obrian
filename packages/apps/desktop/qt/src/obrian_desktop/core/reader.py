"""Shared recording reader — one cached ``BrainRecording`` per file.

Several pages need the fully-loaded recording object (detail view, run
wizard, compatibility check). Loading an MNE file is expensive, so reads go
through this service: results are cached by ``(path, mtime, size)`` and
bounded LRU-style. All loading still happens on worker threads via
``TaskManager`` — this class only deduplicates the expensive part.

Threading: ``TaskManager`` allows up to two workers, so the cache is guarded
by a lock. A duplicate load racing on the same file is harmless (last write
wins); we accept that over serialising loads.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any


class RecordingReader:
    """LRU cache over ``DesktopSDK.load_recording``."""

    def __init__(self, sdk: Any, max_entries: int = 4) -> None:
        self._sdk = sdk
        self._max = max_entries
        self._cache: OrderedDict[tuple[str, float, int], Any] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _key(path: str | Path, modality: str | None) -> tuple[str, float, int, str]:
        p = Path(path)
        try:
            st = p.stat()
            stamp = (st.st_mtime, st.st_size)
        except OSError:
            stamp = (0.0, -1)
        return (str(p), stamp[0], stamp[1], modality or "")

    def load(self, path: str | Path, modality: str | None = None) -> Any:
        """Return the cached BrainRecording for ``path``, loading on miss."""
        key = self._key(path, modality)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        recording = self._sdk.load_recording(path, modality)
        with self._lock:
            self._cache[key] = recording
            self._cache.move_to_end(key)
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return recording

    def invalidate(self, path: str | Path | None = None) -> None:
        """Drop cached entries — all of them, or those under ``path``."""
        with self._lock:
            if path is None:
                self._cache.clear()
                return
        prefix = str(Path(path))
        with self._lock:
            for key in [k for k in self._cache if k[0] == prefix]:
                del self._cache[key]

    def cached_ids(self) -> list[str]:
        with self._lock:
            return [k[0] for k in self._cache]
