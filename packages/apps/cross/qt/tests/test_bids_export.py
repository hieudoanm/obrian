"""BIDS derivative export — dataset tree, sidecars, entity handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from obrian import BrainRecording

from obrian_desktop.core.bids_export import can_export_bids, export_bids


def _eeg_rec(tmp_path: Path | None = None, name: str = "rec.edf") -> BrainRecording:
    n_ch, n_times = 6, 500
    data = np.random.default_rng(0).standard_normal((n_ch, n_times)).astype("float32")
    names = [f"EEG{i:02d}" for i in range(n_ch)]
    rec = BrainRecording.from_array(
        data,
        modality="eeg",
        sampling_rate=100.0,
        channel_names=names,
        channel_types=["eeg"] * n_ch,
        channel_units=["V"] * n_ch,
        channel_positions=[[i * 0.02, 0.0, 0.0] + [0.0] * 9 for i in range(n_ch)],
        metadata={
            "annotations": [
                {"onset_s": 1.0, "duration_s": 0.5, "description": "cue A"},
                {"onset_s": 3.0, "duration_s": 0.0, "description": "cue B"},
            ],
            "bad_channels": ["EEG02"],
            "coord_frame": 4,
        },
    )
    if tmp_path is not None:
        rec = rec.model_copy(update={"source_path": tmp_path / name})
    return rec


def test_export_bids_eeg_tree(tmp_path):
    mne = pytest.importorskip("mne")
    rec = _eeg_rec()
    root = export_bids(rec, tmp_path / "ds", entities={"sub": "01", "task": "rest", "run": "01"})

    assert (root / "dataset_description.json").is_file()
    assert (root / "participants.tsv").is_file()
    assert (root / "_obrian_provenance.json").is_file()
    data_dir = root / "sub-01" / "eeg"
    prefix = "sub-01_task-rest_run-01_eeg"
    assert (data_dir / f"{prefix}.edf").is_file()
    assert (data_dir / f"{prefix}_channels.tsv").is_file()
    assert (data_dir / f"{prefix}_events.tsv").is_file()
    assert (data_dir / f"{prefix}_electrodes.tsv").is_file()
    assert (data_dir / f"{prefix}_coordsystem.json").is_file()

    raw = mne.io.read_raw_edf(data_dir / f"{prefix}.edf", preload=True, verbose="ERROR")
    assert raw.info["sfreq"] == pytest.approx(100.0)
    assert raw.info["nchan"] == 6
    assert raw.ch_names == [f"EEG{i:02d}" for i in range(6)]
    assert len(raw.annotations) == 2
    # EDF cannot carry bad flags — channels.tsv status is the BIDS channel
    channels = (data_dir / f"{prefix}_channels.tsv").read_text().splitlines()
    assert channels[0].startswith("name\ttype\tunits")
    eeg02 = next(line for line in channels if line.startswith("EEG02"))
    assert "\tbad\t" in eeg02
    events = (data_dir / f"{prefix}_events.tsv").read_text()
    assert "cue A" in events and "1.000000" in events
    coordsys = json.loads((data_dir / f"{prefix}_coordsystem.json").read_text())
    assert coordsys["CoordinateSystem"] == "Other"


def test_export_bids_entities_from_filename(tmp_path):
    src = tmp_path / "sub-07_ses-02_task-nback_run-03.edf"
    src.touch()
    rec = _eeg_rec(tmp_path, name=src.name)
    root = export_bids(rec, tmp_path / "out")
    data_dir = root / "sub-07" / "ses-02" / "eeg"
    assert (data_dir / "sub-07_ses-02_task-nback_run-03_eeg.edf").is_file()


def test_export_bids_requires_sub(tmp_path):
    rec = _eeg_rec()
    with pytest.raises(ValueError, match="subject entity"):
        export_bids(rec, tmp_path / "ds")


def test_export_bids_refuses_nonempty_target(tmp_path):
    rec = _eeg_rec()
    target = tmp_path / "ds"
    target.mkdir()
    (target / "junk.txt").write_text("x")
    with pytest.raises(ValueError, match="not an empty directory"):
        export_bids(rec, target, entities={"sub": "01"})


def test_export_bids_unsupported_modality(tmp_path):
    rec = BrainRecording.from_array(
        np.zeros((2, 100), dtype="float32"), modality="fmri", sampling_rate=1.0
    )
    assert not can_export_bids(rec)
    with pytest.raises(ValueError, match="BIDS export supports"):
        export_bids(rec, tmp_path / "ds", entities={"sub": "01"})


def test_export_bids_meg_fif(tmp_path):
    mne = pytest.importorskip("mne")
    n_ch, n_times = 4, 300
    data = np.random.default_rng(0).standard_normal((n_ch, n_times)).astype("float32")
    rec = BrainRecording.from_array(
        data,
        modality="meg",
        sampling_rate=100.0,
        channel_names=[f"MEG{i}" for i in range(n_ch)],
        channel_types=["mag"] * n_ch,
        channel_units=["T"] * n_ch,
    )
    root = export_bids(rec, tmp_path / "megds", entities={"sub": "02"})
    fif = root / "sub-02" / "meg" / "sub-02_meg.fif"
    assert fif.is_file()
    raw = mne.io.read_raw_fif(fif, preload=False, verbose="ERROR")
    assert raw.info["nchan"] == n_ch
