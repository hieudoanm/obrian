"""Tests for the core.bids package — entities, sidecars, scanning, validation."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np

from obrian_desktop.core.bids import (
    classify,
    dataset_description,
    entity_key,
    file_suffix,
    fingerprint,
    parse_entities,
    participants,
    scan_dataset,
    validate_dataset,
)


def _nifti(path, shape=(4, 4, 4)):
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), str(path))


# -- entities -----------------------------------------------------------------


def test_parse_entities():
    e = parse_entities("sub-01_ses-02_task-rest_run-01_eeg")
    assert e == {"sub": "01", "ses": "02", "task": "rest", "run": "01"}
    assert parse_entities("plain_name") == {}


def test_entity_key_orders():
    key = entity_key({"run": "01", "sub": "01", "task": "rest"})
    assert key == "sub-01_task-rest_run-01"


def test_file_suffix():
    assert file_suffix("a.nii.gz") == ".nii.gz"
    assert file_suffix("a.NII") == ".nii"
    assert file_suffix("a.tar.gz") == ".gz"


def test_classify_signal_and_meta(tmp_path):
    rec = classify(tmp_path / "x_eeg.fif", ("sub-01", "eeg"))
    assert rec["kind"] == "signal" and rec["modality"] == "eeg" and rec["inspectable"]
    assert rec["entities"]["sub"] == "01"
    meta = classify(tmp_path / "sub-01_task-x_run-01_events.tsv", ("sub-01", "eeg"))
    assert meta["kind"] == "meta" and meta["role"] == "events"
    assert classify(tmp_path / "notes.txt", ()) is None
    assert classify(tmp_path / "_hidden.fif", ()) is None


def test_classify_volume_and_derivatives(tmp_path):
    rec = classify(tmp_path / "sub-01_T1w.nii.gz", ("sub-01", "derivatives", "anat"))
    assert rec["kind"] == "volume" and rec["datatype"] == "anat"


# -- sidecars -----------------------------------------------------------------


def test_sidecar_readers(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "DS", "BIDSVersion": "1.9.0"})
    )
    (tmp_path / "participants.tsv").write_text("participant_id\tage\n01\t30\n")
    desc = dataset_description(tmp_path)
    assert desc["_present"] and desc["Name"] == "DS"
    parts = participants(tmp_path)
    assert parts[0]["participant_id"] == "01"
    assert dataset_description(tmp_path / "empty")["_present"] is False


# -- scan extras ---------------------------------------------------------------


def test_fingerprint(tmp_path):
    _nifti(tmp_path / "v.nii")
    fp = fingerprint(tmp_path)
    assert fp["ok"] and fp["entries"] >= 1 and fp["max_mtime"] > 0
    assert not fingerprint(tmp_path / "nope")["ok"]


def test_scan_cancelled(tmp_path):
    _nifti(tmp_path / "v.nii")
    rep = scan_dataset(tmp_path, cancelled=lambda: True)
    assert rep["ok"] and rep["cancelled"] and rep["n_files"] == 0


def test_scan_max_entries(tmp_path):
    for i in range(4):
        _nifti(tmp_path / f"v{i}.nii", shape=(2, 2, 2))
    rep = scan_dataset(tmp_path, max_entries=2)
    assert rep["truncated"]


def test_scan_duplicates_and_missing(tmp_path):
    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    (eeg / "sub-01_task-x_run-01_eeg.fif").write_bytes(b"a")
    (eeg / "sub-01_task-x_run-01_eeg-2.fif").write_bytes(b"b")
    (tmp_path / "sub-02" / "eeg").mkdir(parents=True)
    rep = scan_dataset(tmp_path)
    assert rep["duplicates"], "same entity+suffix slot should be flagged"
    assert "sub-02" in rep["missing"]


def test_scan_events_and_channels_sidecars(tmp_path):
    sub = tmp_path / "sub-01" / "eeg"
    sub.mkdir(parents=True)
    (sub / "sub-01_task-x_run-01_eeg.vhdr").write_bytes(b"x")
    (sub / "sub-01_task-x_run-01_events.tsv").write_text(
        "onset\tduration\ttrial_type\n0.0\t1.0\ta\n"
    )
    (sub / "sub-01_task-x_run-01_channels.tsv").write_text("name\ttype\tstatus\nFp1\tEEG\tgood\n")
    rep = scan_dataset(tmp_path)
    roles = {f["role"] for f in rep["files"] if f["kind"] == "meta"}
    assert {"events", "channels"} <= roles


def test_scan_hierarchy(tmp_path):
    sub = tmp_path / "sub-01" / "ses-01" / "eeg"
    sub.mkdir(parents=True)
    (sub / "sub-01_ses-01_task-x_run-01_eeg.fif").write_bytes(b"x")
    rep = scan_dataset(tmp_path)
    node = rep["hierarchy"]["sub-01"]["ses-01"]["task-x"]["eeg"]
    assert node == ["sub-01/ses-01/eeg/sub-01_ses-01_task-x_run-01_eeg.fif"]


# -- validation ------------------------------------------------------------------


def _bids_min(root, desc=True):
    root.mkdir(parents=True, exist_ok=True)
    if desc:
        (root / "dataset_description.json").write_text(
            json.dumps({"Name": "DS", "BIDSVersion": "1.9.0"})
        )


def test_validate_not_bids(tmp_path):
    rep = validate_dataset(tmp_path)
    assert rep["status"] == "not_bids" and rep["ok"]


def test_validate_missing_dir(tmp_path):
    rep = validate_dataset(tmp_path / "nope")
    assert not rep["ok"] and rep["status"] == "unavailable"


def test_validate_clean(tmp_path):
    _bids_min(tmp_path)
    rep = validate_dataset(tmp_path)
    assert rep["status"] == "valid", rep["findings"]


def test_validate_requires_description(tmp_path):
    _bids_min(tmp_path, desc=False)
    (tmp_path / "participants.tsv").write_text("participant_id\nsub-01\n")
    rep = validate_dataset(tmp_path)
    assert rep["status"] == "invalid"
    assert any(f["field"] == "dataset_description.json" for f in rep["findings"])


def test_validate_participants_mismatch(tmp_path):
    _bids_min(tmp_path)
    (tmp_path / "participants.tsv").write_text("participant_id\nsub-01\nsub-02\n")
    (tmp_path / "sub-01" / "eeg").mkdir(parents=True)
    (tmp_path / "sub-01" / "eeg" / "sub-01_task-x_run-01_eeg.fif").write_bytes(b"x")
    (tmp_path / "sub-03" / "eeg").mkdir(parents=True)
    (tmp_path / "sub-03" / "eeg" / "sub-03_task-x_run-01_eeg.fif").write_bytes(b"x")
    rep = validate_dataset(tmp_path)
    msgs = " ".join(f["message"] for f in rep["findings"])
    assert "sub-02" in msgs and "sub-03" in msgs
    assert rep["status"] in {"warnings", "invalid"}


def test_validate_bad_json_and_entity_order(tmp_path):
    _bids_min(tmp_path)
    (tmp_path / "dataset_description.json").write_text("{not json")
    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    (eeg / "run-01_task-x_sub-01_eeg.fif").write_bytes(b"x")
    rep = validate_dataset(tmp_path)
    assert rep["status"] == "invalid"
    assert any("Not valid JSON" in f["message"] for f in rep["findings"])
    assert any(f["field"] == "entities" for f in rep["findings"])


# -- sidecar details + per-file checks -----------------------------------------


def test_sidecar_detail_readers(tmp_path):
    from obrian_desktop.core.bids import sidecars

    rec = tmp_path / "sub-01_task-x_run-01_eeg.vhdr"
    rec.write_bytes(b"x")
    (tmp_path / "sub-01_task-x_run-01_eeg_coordsystem.json").write_text(
        json.dumps({"CoordSystem": {"EEGCoordinateUnits": "mm"}})
    )
    (tmp_path / "sub-01_task-x_run-01_channels.tsv").write_text(
        "name\ttype\tstatus\nFp1\tEEG\tgood\n"
    )
    (tmp_path / "sub-01_task-x_run-01_events.tsv").write_text(
        "onset\tduration\ttrial_type\n0\t1\ta\n"
    )
    coords = sidecars.coordsystem(rec)
    assert coords["CoordSystem"]["EEGCoordinateUnits"] == "mm"
    assert len(sidecars.channels_tsv(rec)) == 1
    assert len(sidecars.events_tsv(rec)) == 1
    summary = sidecars.sidecar_summary(rec)
    assert summary["n_channels_meta"] == 1 and summary["n_events_meta"] == 1
    assert summary["channel_names"] == ["Fp1"]
    # no sidecars → empty summary, empty readers
    other = tmp_path / "plain.fif"
    other.write_bytes(b"x")
    assert sidecars.coordsystem(other) == {}
    assert sidecars.channels_tsv(other) == [] and sidecars.events_tsv(other) == []
    assert sidecars.sidecar_summary(other) == {}
    assert sidecars.electrodes_tsv(tmp_path) == []


def test_sidecar_summary_electrodes(tmp_path):
    from obrian_desktop.core.bids import sidecars

    elec_dir = tmp_path / "sub-01" / "ieeg"
    elec_dir.mkdir(parents=True)
    (elec_dir / "electrodes.tsv").write_text("name\tx\ty\tz\nE1\t0\t0\t0\n")
    rec = elec_dir / "sub-01_task-x_run-01_ieeg.edf"
    rec.write_bytes(b"x")
    rows = sidecars.electrodes_tsv(tmp_path)
    assert rows and rows[0]["name"] == "E1"
    summary = sidecars.sidecar_summary(rec, electrodes=rows)
    assert summary["n_electrodes_meta"] == 1


def test_checks_entity_order_and_format(tmp_path):
    from pathlib import Path

    from obrian_desktop.core.bids import checks

    out: list = []
    cls = {"inspectable": True, "kind": "signal", "modality": "eeg"}
    checks.entities_order(Path("sub-01/eeg/run-01_task-x_sub-01_eeg.fif"), cls, out)
    assert any(f["field"] == "entities" for f in out)
    out.clear()
    checks.format_support(Path("sub-01/meg/sub-01_con.fif"), {**cls, "inspectable": False}, out)
    assert any(f["field"] == "format" for f in out)
    # sidecar columns: missing recommended column → warning
    d = tmp_path / "sub-01" / "eeg"
    d.mkdir(parents=True)
    f = d / "sub-01_task-x_run-01_eeg.vhdr"
    f.write_bytes(b"x")
    (d / "sub-01_task-x_run-01_events.tsv").write_text("onset\ttrial_type\n0\ta\n")
    out.clear()
    seen: set = set()
    checks.sidecar_columns(f, Path("sub-01/eeg/x.vhdr"), cls, seen, out)
    assert any(f2["field"] == "duration" for f2 in out)


def test_events_tsv_annotations():
    from obrian_desktop.core.bids.events import annotations_to_events_tsv

    anns = [
        {"onset_s": 1.5, "duration_s": 0.25, "text": "cue\tmark"},
        {"onset_s": None, "duration_s": 0.0, "text": "skip"},
        {"onset_s": 3.0, "duration_s": None, "text": ""},
    ]
    tsv = annotations_to_events_tsv(anns, sfreq=250.0)
    lines = tsv.strip().split("\n")
    assert lines[0].split("\t") == ["onset", "duration", "trial_type", "value", "sample"]
    assert len(lines) == 3  # None-onset row skipped
    row = lines[1].split("\t")
    assert row[0] == "1.500000" and row[2] == "cue mark" and row[4] == "375"
    row3 = lines[2].split("\t")
    assert row3[2] == "event" and row3[3] == ""

    nosfreq = annotations_to_events_tsv(anns).strip().split("\n")
    assert "sample" not in nosfreq[0].split("\t")
    assert len(nosfreq[1].split("\t")) == 4
