"""State persistence tests — recordings library, activity, settings."""

from __future__ import annotations

from obrian_desktop.core.state import DesktopState


def test_recording_add_dedup_and_remove(tmp_path):
    state = DesktopState(path=tmp_path / "s.json")
    e1 = state.add_recording("/data/a.npy", modality="eeg")
    e2 = state.add_recording("/data/a.npy", modality="eeg")
    assert e1.id == e2.id  # same path deduplicates
    assert len(state.recordings) == 1

    state.add_recording("/data/b.fif", modality="meg")
    assert len(state.recordings) == 2

    state.remove_recording(e1.id)
    assert [e.name for e in state.recordings] == ["b.fif"]
    # Source file is never touched — library is a pointer index.
    assert state.recording(e1.id) is None


def test_state_survives_reload(tmp_path):
    p = tmp_path / "s.json"
    s1 = DesktopState(path=p)
    s1.add_recording("/data/x.edf")
    s1.log("model_installed", "Installed foo")
    s1.update_settings(theme="light")

    s2 = DesktopState(path=p)
    assert len(s2.recordings) == 1
    assert s2.recordings[0].name == "x.edf"
    assert s2.activity[0].text == "Installed foo"
    assert s2.settings.theme == "light"


def test_activity_capped(tmp_path):
    state = DesktopState(path=tmp_path / "s.json")
    for i in range(DesktopState.MAX_ACTIVITY + 10):
        state.log("test", f"event {i}")
    assert len(state.activity) <= DesktopState.MAX_ACTIVITY


def test_missing_file_is_empty(tmp_path):
    state = DesktopState(path=tmp_path / "nope" / "s.json")
    assert state.recordings == []
    assert state.activity == []
    assert state.settings.theme == "light"


def test_corrupt_json_loads_empty(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json!!")
    state = DesktopState(path=p)
    assert state.recordings == []
    assert state.settings.theme == "light"


def test_load_skips_malformed_entries(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(
        '{"recordings": [{"id": "x"}, {"id": "y", "name": "n", "path": "/p"}],'
        ' "activity": [{"kind": "k"}, {"kind": "k2", "text": "t"}],'
        ' "settings": {"theme": "dark", "bogus_key": 1}}'
    )
    state = DesktopState(path=p)
    # entry missing required fields is skipped; valid one survives
    assert len(state.recordings) == 1
    assert state.recordings[0].id == "y"
    # activity item missing 'text' skipped
    assert len(state.activity) == 1
    assert state.settings.theme == "dark"
    assert not hasattr(state.settings, "bogus_key")


def test_root_dir_and_activity_order(tmp_path):
    state = DesktopState(path=tmp_path / "sub" / "s.json")
    assert state.root_dir == tmp_path / "sub"
    state.log("a", "first")
    state.log("b", "second")
    assert state.activity[0].text == "second"  # newest first


def test_relink_recording_and_dataset(tmp_path):
    state = DesktopState(path=tmp_path / "s.json")
    rec_file = tmp_path / "old.fif"
    rec_file.write_bytes(b"data")
    e = state.add_recording(str(rec_file))
    moved = tmp_path / "moved.fif"
    moved.write_bytes(b"data")
    out = state.relink_recording(e.id, str(moved))
    assert out is not None and out.path == str(moved.resolve())
    assert out.checksum == ""
    assert state.relink_recording(e.id, str(tmp_path / "nope.fif")) is None
    d = state.add_dataset(str(tmp_path))
    newroot = tmp_path / "sub"
    newroot.mkdir()
    out = state.relink_dataset(d.id, str(newroot))
    assert out is not None and out.root == str(newroot.resolve())
    assert state.relink_dataset(d.id, str(tmp_path / "nope_dir")) is None


def test_state_backup(tmp_path):
    state = DesktopState(path=tmp_path / "s.json")
    state.add_dataset("/data/x")
    dest = state.backup(tmp_path / "backup" / "state.db")
    assert dest.is_file() and dest.stat().st_size > 0
    clone = DesktopState(path=dest)
    assert len(clone.datasets) == 1
    clone.close()
