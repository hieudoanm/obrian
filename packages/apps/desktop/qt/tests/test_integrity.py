"""File integrity — checksums, missing detection, storage report, cleanup."""

from __future__ import annotations

import hashlib

from obrian_desktop.controllers.recordings.integrity import IntegrityController
from obrian_desktop.controllers.recordings.session import RecordingSession
from obrian_desktop.core.integrity import file_stamp, sha256_file, verify_entry
from obrian_desktop.core.state import DesktopState


def _state(tmp_path):
    return DesktopState(path=tmp_path / "desktop" / "state.json")


def test_sha256_file(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello")
    assert sha256_file(p) == hashlib.sha256(b"hello").hexdigest()
    assert file_stamp(p) is not None
    assert file_stamp(tmp_path / "nope") is None


def test_verify_entry(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"data")
    entry = type("E", (), {"path": str(p), "checksum": ""})()
    rep = verify_entry(entry)
    assert rep["exists"] and not rep["changed"]
    entry.checksum = rep["checksum"]
    assert not verify_entry(entry)["changed"]
    p.write_bytes(b"tampered")
    assert verify_entry(entry)["changed"]
    entry.path = str(tmp_path / "gone")
    assert not verify_entry(entry)["exists"]


def test_library_storage_and_checksum(tmp_path):
    state = _state(tmp_path)
    f = tmp_path / "rec.npy"
    f.write_bytes(b"x" * 100)
    e = state.add_recording(f, meta={"ok": True, "format": "npy", "file_size": 100})
    info = state.library_storage()
    assert info["entries"] == 1 and info["present"] == 1
    assert info["total_bytes"] == 100 and info["checksummed"] == 0

    state.set_checksum(e.id, "abc123")
    assert state.recording(e.id).checksum == "abc123"
    assert state.library_storage()["checksummed"] == 1


def test_verify_library(tmp_path):
    state = _state(tmp_path)
    f1 = tmp_path / "a.npy"
    f1.write_bytes(b"aaa")
    f2 = tmp_path / "b.npy"
    f2.write_bytes(b"bbb")
    e1 = state.add_recording(f1)
    state.add_recording(f2)
    state.set_checksum(e1.id, "stale")

    report = state.verify_library(sha256_file)
    assert report["checked"] == 2
    assert report["changed"] == ["a.npy"]
    # stored checksums updated to real digests
    assert state.recording(e1.id).checksum == sha256_file(f1)

    # missing file reported, not hashed
    f2.unlink()
    report = state.verify_library(sha256_file)
    assert report["missing"] == ["b.npy"]
    assert report["checked"] == 1


def test_prune_missing(tmp_path):
    state = _state(tmp_path)
    f = tmp_path / "gone.npy"
    f.write_bytes(b"x")
    state.add_recording(f)
    f.unlink()
    assert state.prune_missing() == 1
    assert state.recordings == []
    assert state.prune_missing() == 0


def test_integrity_controller_verify(qtbot, tmp_path):
    from obrian_desktop.core.context import DesktopContext
    from obrian_desktop.core.sdk import DesktopSDK
    from obrian_desktop.core.workers import TaskManager

    state = _state(tmp_path)
    f = tmp_path / "rec.npy"
    f.write_bytes(b"payload")
    state.add_recording(f)

    tasks = TaskManager()
    ctx = DesktopContext(sdk=DesktopSDK(tasks), state=state, tasks=tasks, window=None)
    session = RecordingSession()
    refreshed = []
    ctl = IntegrityController(ctx, session, on_library_changed=lambda: refreshed.append(1))

    statuses = []
    ctx.set_status = statuses.append
    ctl.verifyFiles()
    qtbot.waitUntil(lambda: ctl._verify_task is None, timeout=5000)
    qtbot.waitUntil(lambda: bool(refreshed), timeout=5000)
    assert statuses and "Verified 1 files" in statuses[-1]
    assert state.recordings[0].checksum == sha256_file(f)

    # empty library → early return, no task
    state2 = _state(tmp_path / "other")
    ctx2 = DesktopContext(sdk=DesktopSDK(tasks), state=state2, tasks=tasks, window=None)
    ctl2 = IntegrityController(ctx2, RecordingSession())
    ctl2.verifyFiles()
    assert ctl2._verify_task is None


def test_integrity_prune_missing(qtbot, tmp_path):
    from obrian_desktop.core.context import DesktopContext
    from obrian_desktop.core.sdk import DesktopSDK
    from obrian_desktop.core.workers import TaskManager

    state = _state(tmp_path)
    f = tmp_path / "gone.npy"
    f.write_bytes(b"x")
    state.add_recording(f)
    f.unlink()
    tasks = TaskManager()
    ctx = DesktopContext(sdk=DesktopSDK(tasks), state=state, tasks=tasks, window=None)
    ctl = IntegrityController(ctx, RecordingSession())
    ctl.pruneMissing()
    assert state.recordings == []


def test_probe_file_statuses(tmp_path):
    from obrian_desktop.core.integrity import probe_file

    f = tmp_path / "a.bin"
    f.write_bytes(b"x")
    assert probe_file(f)["status"] == "present"
    assert probe_file(tmp_path / "nope")["status"] == "missing"
    d = tmp_path / "dir_only"
    d.mkdir()
    rep = probe_file(d)
    assert rep["status"] == "present" and rep["is_file"] is False
