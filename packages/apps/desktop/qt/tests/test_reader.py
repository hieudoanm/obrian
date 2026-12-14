"""RecordingReader — shared BrainRecording cache."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from obrian_desktop.core.reader import RecordingReader


class FakeSDK:
    def __init__(self):
        self.calls: list[tuple[str, str | None]] = []
        self.n = 0

    def load_recording(self, path, modality=None):
        self.calls.append((str(path), modality))
        self.n += 1
        return SimpleNamespace(tag=self.n)


def _file(tmp_path: Path, name: str = "a.npy") -> Path:
    p = tmp_path / name
    p.write_bytes(b"data")
    return p


def test_load_caches_by_path(tmp_path):
    sdk = FakeSDK()
    reader = RecordingReader(sdk)
    p = _file(tmp_path)
    r1 = reader.load(p, "eeg")
    r2 = reader.load(p, "eeg")
    assert r1 is r2
    assert sdk.calls == [(str(p), "eeg")]


def test_modality_is_part_of_key(tmp_path):
    sdk = FakeSDK()
    reader = RecordingReader(sdk)
    p = _file(tmp_path)
    reader.load(p, "eeg")
    reader.load(p, "meg")
    assert len(sdk.calls) == 2


def test_mtime_change_invalidates(tmp_path):
    sdk = FakeSDK()
    reader = RecordingReader(sdk)
    p = _file(tmp_path)
    reader.load(p)
    time.sleep(0.01)
    p.write_bytes(b"changed-data")
    # ensure a different mtime
    st = p.stat()
    import os

    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    reader.load(p)
    assert len(sdk.calls) == 2


def test_missing_file_still_loads(tmp_path):
    sdk = FakeSDK()
    reader = RecordingReader(sdk)
    p = tmp_path / "gone.npy"
    reader.load(p)
    reader.load(p)
    assert len(sdk.calls) == 1  # stamp (0.0, -1) is stable → cached


def test_lru_bound(tmp_path):
    sdk = FakeSDK()
    reader = RecordingReader(sdk, max_entries=2)
    paths = [_file(tmp_path, f"{i}.npy") for i in range(3)]
    for p in paths:
        reader.load(p)
    assert len(reader.cached_ids()) == 2
    # oldest evicted
    assert str(paths[0]) not in reader.cached_ids()


def test_invalidate_path(tmp_path):
    sdk = FakeSDK()
    reader = RecordingReader(sdk)
    a = _file(tmp_path, "a.npy")
    b = _file(tmp_path, "b.npy")
    reader.load(a)
    reader.load(b)
    reader.invalidate(a)
    assert reader.cached_ids() == [str(b)]
    reader.load(a)
    assert len(sdk.calls) == 3
    reader.invalidate()
    assert reader.cached_ids() == []
