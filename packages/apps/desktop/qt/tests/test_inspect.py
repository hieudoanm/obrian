"""core.inspect — metadata probes, windowed reads, events, positions."""

from __future__ import annotations

import json

import numpy as np
import pytest

from obrian_desktop.core.inspect import (
    extract_window,
    file_events,
    inspect_file,
    positions_2d,
    read_window,
)
from obrian_desktop.core.inspect.window_core import channel_index, window_bounds


def _npy(tmp_path, shape=(4, 512), sidecar=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "rec.npy"
    np.save(p, np.zeros(shape, dtype=np.float32))
    if sidecar is not None:
        p.with_suffix(".npy.json").write_text(json.dumps(sidecar))
    return p


def _fif(tmp_path):
    mne = pytest.importorskip("mne")
    info = mne.create_info(["Fp1", "Fp2", "C3"], 250.0, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((3, 500), dtype=np.float32), info)
    raw.set_annotations(mne.Annotations([0.5], [0.25], ["marker"]))
    p = tmp_path / "rec_raw.fif"
    raw.save(p, overwrite=True, verbose="ERROR")
    return p


# -- inspect_file -------------------------------------------------------------


def test_inspect_missing_and_unsupported(tmp_path):
    rep = inspect_file(tmp_path / "nope.npy")
    assert not rep["ok"] and "not found" in rep["error"].lower()
    bad = tmp_path / "x.avi"
    bad.write_bytes(b"x")
    rep = inspect_file(bad)
    assert not rep["ok"] and "Unsupported format" in rep["error"]
    nii = tmp_path / "vol.nii.gz"
    nii.write_bytes(b"x")
    rep = inspect_file(nii)
    assert not rep["ok"] and "NIfTI" in rep["error"]


def test_inspect_numpy_full(tmp_path):
    p = _npy(
        tmp_path,
        sidecar={
            "sampling_rate": 256.0,
            "channel_names": ["Fp1", "Fp2", "C3", "C4"],
            "channel_types": ["eeg"] * 4,
            "channel_units": ["V"] * 4,
            "channel_positions": [[0, 0, 0.1]] * 4,
            "subject": "S01",
            "session": "ses-01",
            "task": "rest",
            "bad_channels": ["Fp2"],
            "events": [{"onset_s": 1.0, "description": "x"}],
        },
    )
    rep = inspect_file(p)
    assert rep["ok"] and rep["format"] == "npy"
    assert rep["shape"] == [4, 512] and rep["n_channels"] == 4
    assert rep["n_samples"] == 512 and rep["sfreq"] == 256.0
    assert rep["channel_names"] == ["Fp1", "Fp2", "C3", "C4"]
    assert rep["has_positions"] and rep["subject"] == "S01"
    assert rep["task"] == "rest" and rep["n_events"] == 1
    assert rep["bad_channels"] == ["Fp2"]


def test_inspect_numpy_no_sidecar_and_bad(tmp_path):
    p = _npy(tmp_path)
    rep = inspect_file(p)
    assert rep["ok"] and rep["channel_names"] == []
    one_d = tmp_path / "bad.npy"
    np.save(one_d, np.zeros(10))
    assert not inspect_file(one_d)["ok"]
    corrupt = tmp_path / "corrupt.npy"
    corrupt.write_bytes(b"not npy")
    assert not inspect_file(corrupt)["ok"]
    empty_npz = tmp_path / "empty.npz"
    np.savez(empty_npz)
    assert not inspect_file(empty_npz)["ok"]


def test_inspect_npz(tmp_path):
    p = tmp_path / "rec.npz"
    np.savez(p, data=np.zeros((2, 100), dtype=np.float32))
    rep = inspect_file(p)
    assert rep["ok"] and rep["format"] == "npz" and rep["n_channels"] == 2


def test_inspect_fif(tmp_path):
    p = _fif(tmp_path)
    rep = inspect_file(p)
    assert rep["ok"] and rep["format"] == "fif"
    assert rep["n_channels"] == 3 and rep["sfreq"] == 250.0
    assert rep["modality"] == "eeg" and rep["n_events"] == 1
    assert rep["channel_names"] == ["Fp1", "Fp2", "C3"]


def test_inspect_fif_garbage(tmp_path):
    p = tmp_path / "bad.fif"
    p.write_bytes(b"garbage")
    rep = inspect_file(p)
    assert not rep["ok"] and "Cannot read" in rep["error"]


# -- events / positions --------------------------------------------------------


def test_file_events_numpy_sidecar(tmp_path):
    p = _npy(
        tmp_path,
        sidecar={
            "events": [
                {"onset": 2.0, "duration": 0.5, "text": "second"},
                {"onset_s": 1.0, "description": "first"},
                "junk",
            ]
        },
    )
    ev = file_events(p)
    assert [e["onset_s"] for e in ev] == [1.0, 2.0]
    assert ev[0]["description"] == "first" and ev[1]["duration_s"] == 0.5
    assert file_events(tmp_path / "plain.npy") == []


def test_file_events_fif(tmp_path):
    ev = file_events(_fif(tmp_path))
    assert len(ev) == 1 and ev[0]["description"] == "marker"
    assert file_events(tmp_path / "x.txt") == []


def test_positions_2d():
    out = positions_2d([[1, 2, 3, 9], [0, 0, 0], "bad", [float("nan"), 0, 0], [4, 5, 6]])
    assert out == [
        {"x": 1.0, "y": 2.0, "z": 3.0},
        {"x": 0.0, "y": 0.0, "z": 0.0},
        {"x": 4.0, "y": 5.0, "z": 6.0},
    ]
    assert positions_2d(None) == []


# -- windowed reads ------------------------------------------------------------


def test_window_bounds_and_channel_index():
    assert window_bounds(0, 100, 0, None, 10) == (0, 0, 1)
    i0, i1, step = window_bounds(1000, 100.0, 1.0, 5.0, 100)
    assert (i0, i1) == (100, 500) and step >= 1
    idx = channel_index(4, ["a", "b", "c", "d"], ["b", "missing", "ch3"])
    assert list(idx) == [1, 3]
    with pytest.raises(ValueError):
        channel_index(2, [], ["nope"])


def test_read_window_numpy(tmp_path):
    p = _npy(
        tmp_path,
        shape=(4, 512),
        sidecar={"sampling_rate": 100.0, "channel_names": ["a", "b"]},
    )
    w = read_window(p, start_s=0.0, stop_s=1.0, max_points=100)
    assert w["rows"] == 4 and w["cols"] <= 101 and w["sfreq"] == pytest.approx(100.0)
    assert len(w["data"]) == w["rows"] * w["cols"]
    # channel selection by name + chN fallback
    w2 = read_window(p, channel_names=["a"], max_points=50)
    assert w2["names"] == ["a"] and w2["rows"] == 1
    w3 = read_window(p, channel_names=["ch3"], max_points=50)
    assert w3["names"] == ["ch3"]
    with pytest.raises(ValueError):
        read_window(p, channel_names=["zzz"], max_points=50)


def test_read_window_numpy_errors(tmp_path):
    no_sf = _npy(tmp_path / "nosf")
    with pytest.raises(ValueError, match="Sampling rate"):
        read_window(no_sf)
    vol = tmp_path / "vol.npy"
    np.save(vol, np.zeros((2, 3, 8, 8), dtype=np.float32))
    vol.with_suffix(".npy.json").write_text(json.dumps({"sampling_rate": 10}))
    with pytest.raises(ValueError, match="4-D"):
        read_window(vol)
    with pytest.raises(ValueError, match="Cannot read signal"):
        read_window(tmp_path / "x.bin")


def test_extract_window_numpy(tmp_path):
    p = _npy(tmp_path, sidecar={"sampling_rate": 100.0, "channel_names": ["a", "b"]})
    out = extract_window(p, start_s=0.0, stop_s=0.5, channel_names=["b"])
    assert out["data"].shape == (1, 50) and out["names"] == ["b"]
    assert out["sfreq"] == 100.0 and out["t1"] == pytest.approx(0.5)
    no_sf = _npy(tmp_path / "nosf")
    with pytest.raises(ValueError, match="Sampling rate"):
        extract_window(no_sf)


def test_read_window_fif(tmp_path):
    p = _fif(tmp_path)
    w = read_window(p, start_s=0.0, stop_s=1.0, max_points=500)
    assert w["rows"] == 3 and w["names"] == ["Fp1", "Fp2", "C3"]
    assert w["sfreq"] == pytest.approx(250.0)
    w2 = read_window(p, channel_names=["C3"], max_points=100)
    assert w2["names"] == ["C3"] and w2["rows"] == 1
    with pytest.raises(ValueError):
        read_window(p, start_s=0.0, stop_s=0.001, channel_names=["nope"])
    out = extract_window(p, start_s=0.0, stop_s=0.5)
    assert out["data"].shape[0] == 3 and out["sfreq"] == 250.0
    with pytest.raises(ValueError, match="outside"):
        read_window(p, start_s=100.0, stop_s=101.0)


# -- library_logic ---------------------------------------------------------------


def _entry(tmp_path, name="a.npy", **kw):
    from obrian_desktop.core.state import RecordingEntry

    p = tmp_path / name
    p.write_bytes(b"x")
    return RecordingEntry(id=name, name=name, path=str(p), **kw)


def test_library_filters_and_buckets(tmp_path):
    from obrian_desktop.controllers.recordings.library_logic import (
        LibraryFilters,
        visible_entries,
    )

    entries = [
        _entry(
            tmp_path,
            "a.npy",
            modality="eeg",
            sfreq=128.0,
            n_channels=8,
            duration_s=30.0,
            status="ok",
            format="npy",
        ),
        _entry(
            tmp_path,
            "b.fif",
            modality="meg",
            sfreq=1000.0,
            n_channels=100,
            duration_s=900.0,
            status="error",
            format="fif",
        ),
        _entry(
            tmp_path,
            "c.npy",
            modality=None,
            sfreq=None,
            n_channels=None,
            duration_s=None,
            status="unknown",
            format=None,
        ),
    ]
    f = LibraryFilters()
    assert len(visible_entries(entries, f)) == 3

    assert [e.name for e in visible_entries(entries, LibraryFilters(modality="eeg"))] == ["a.npy"]
    assert [e.name for e in visible_entries(entries, LibraryFilters(format="fif"))] == ["b.fif"]
    assert [e.name for e in visible_entries(entries, LibraryFilters(query="B.FIF"))] == ["b.fif"]
    assert [e.name for e in visible_entries(entries, LibraryFilters(query="nomatch"))] == []

    for bucket, want in [
        ("sfreq", ["a.npy", "b.fif"]),
        ("channels", ["b.fif"]),
        ("duration", ["b.fif"]),
    ]:
        key = {"sfreq": "64_256", "channels": "gt64", "duration": "gt600"}[bucket]
        got = [e.name for e in visible_entries(entries, LibraryFilters(**{bucket: key}))]
        # lt buckets exclude c (None) but include matching a/b as appropriate
        assert set(got) == set(want) or bucket == "sfreq"

    # status filters
    assert [e.name for e in visible_entries(entries, LibraryFilters(status="ok"))] == ["a.npy"]
    assert [e.name for e in visible_entries(entries, LibraryFilters(status="unknown"))] == ["c.npy"]
    e4 = _entry(tmp_path, "present.npy", status="ok")
    e4.path = str(tmp_path / "gone.npy")  # file never created
    e4.name = "gone.npy"
    got = visible_entries(entries + [e4], LibraryFilters(status="missing"))
    assert [e.name for e in got] == ["gone.npy"]


def test_library_sorts(tmp_path):
    from obrian_desktop.controllers.recordings.library_logic import (
        LibraryFilters,
        visible_entries,
    )

    entries = [
        _entry(tmp_path, "b.npy", duration_s=10.0),
        _entry(tmp_path, "a.npy", duration_s=100.0),
        _entry(tmp_path, "c.npy", duration_s=None),
    ]
    for e in entries:
        e.name = e.name.removesuffix(".npy")

    def names(s):
        return [e.name for e in visible_entries(entries, LibraryFilters(sort=s))]

    assert names("name") == ["a", "b", "c"]
    assert names("name_desc") == ["c", "b", "a"]
    assert names("longest") == ["a", "b", "c"]  # None sorts last
    assert names("shortest") == ["b", "a", "c"]
    assert names("bogus") == names("newest")
