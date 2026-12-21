"""Tests for BIDS/plain dataset scanning, NIfTI volume helpers, dataset state ops."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pytest

from obrian_desktop.controllers.datasets import DatasetsController
from obrian_desktop.core.bids import scan_dataset
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.volume import inspect_volume, is_nifti, read_slice


def _nifti(path, shape=(8, 9, 10)):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))


def _bids_tree(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "TestDS", "BIDSVersion": "1.8.0"})
    )
    sub = root / "sub-01" / "ses-01" / "eeg"
    sub.mkdir(parents=True)
    (sub / "sub-01_ses-01_task-rest_run-01_eeg.fif").write_bytes(b"fif")
    anat = root / "sub-01" / "anat"
    anat.mkdir(parents=True)
    _nifti(anat / "sub-01_T1w.nii.gz", shape=(6, 6, 6))


# -- bids.py -----------------------------------------------------------------


def test_scan_plain_folder(tmp_path):
    _nifti(tmp_path / "vol.nii")
    (tmp_path / "notes.txt").write_text("hi")
    rep = scan_dataset(tmp_path)
    assert rep["ok"] and not rep["is_bids"]
    assert rep["n_files"] == 1
    f = rep["files"][0]
    assert f["kind"] == "volume" and f["name"] == "vol.nii"


def test_scan_bids(tmp_path):
    _bids_tree(tmp_path)
    rep = scan_dataset(tmp_path)
    assert rep["ok"] and rep["is_bids"]
    assert rep["bids_version"] == "1.8.0" and rep["name"] == "TestDS"
    assert rep["subjects"] == ["sub-01"] and rep["sessions"] == ["ses-01"]
    kinds = {f["kind"] for f in rep["files"]}
    assert kinds == {"signal", "volume"}
    eeg = next(f for f in rep["files"] if f["kind"] == "signal")
    assert eeg["modality"] == "eeg" and eeg["subject"] == "sub-01"
    assert eeg["session"] == "ses-01"


def test_scan_missing_and_empty(tmp_path):
    rep = scan_dataset(tmp_path / "nope")
    assert not rep["ok"] and "Not a directory" in rep["error"]
    rep = scan_dataset(tmp_path)
    assert rep["ok"] and rep["n_files"] == 0


def test_scan_max_files(tmp_path):
    for i in range(5):
        _nifti(tmp_path / f"v{i}.nii", shape=(2, 2, 2))
    rep = scan_dataset(tmp_path, max_files=3)
    assert rep["n_files"] == 3 and rep["skipped"] >= 2


def test_scan_participants_only(tmp_path):
    (tmp_path / "participants.tsv").write_text("participant_id\nsub-01\n")
    rep = scan_dataset(tmp_path)
    assert rep["is_bids"]


# -- volume.py -----------------------------------------------------------------


def test_is_nifti():
    assert is_nifti("a.nii") and is_nifti("a.NII.GZ")
    assert not is_nifti("a.fif") and not is_nifti("a.nii.bak")


def test_inspect_volume(tmp_path):
    p = tmp_path / "vol.nii.gz"
    _nifti(p, shape=(4, 5, 6))
    rep = inspect_volume(p)
    assert rep["ok"] and rep["shape"] == [4, 5, 6]
    assert rep["ndim"] == 3 and rep["dtype"].startswith("float")
    assert rep["zoom_mm"] and len(rep["zoom_mm"]) == 3


def test_inspect_volume_errors(tmp_path):
    assert not inspect_volume(tmp_path / "nope.nii")["ok"]
    bad = tmp_path / "bad.nii"
    bad.write_bytes(b"junk")
    rep = inspect_volume(bad)
    assert not rep["ok"] and "Cannot read" in rep["error"]


def test_read_slice(tmp_path):
    p = tmp_path / "vol.nii"
    _nifti(p, shape=(4, 5, 6))
    for axis, max_i in (("axial", 5), ("coronal", 4), ("sagittal", 3)):
        rep = read_slice(p, axis=axis, index=max_i)
        assert rep["ok"] and rep["max_index"] == max_i
        assert rep["index"] == max_i and rep["png_b64"]
        assert rep["min"] <= rep["mean"] <= rep["max"]
    rep = read_slice(p, axis="bogus")
    assert not rep["ok"] and "Unknown axis" in rep["error"]


def test_read_slice_clamps_and_2d(tmp_path):
    p = tmp_path / "vol.nii"
    _nifti(p, shape=(4, 5, 6))
    rep = read_slice(p, axis="axial", index=999)
    assert rep["index"] == 5
    p2 = tmp_path / "flat.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4), dtype=np.float32), np.eye(4)), str(p2))
    rep = read_slice(p2)
    assert not rep["ok"] and "need" in rep["error"]


# -- state ops ------------------------------------------------------------------


def test_dataset_crud(tmp_path):
    state = DesktopState(path=tmp_path / "s.json")
    assert state.datasets == []
    d = state.add_dataset("/data/bids", name="BIDS", kind="bids")
    assert d.name == "BIDS" and d.kind == "bids" and d.root == "/data/bids"
    assert state.datasets[0].id == d.id
    # dedup by root
    d2 = state.add_dataset("/data/bids")
    assert d2.id == d.id and len(state.datasets) == 1
    state.remove_dataset(d.id)
    assert state.datasets == []


def test_dataset_persistence(tmp_path):
    p = tmp_path / "s.json"
    s1 = DesktopState(path=p)
    s1.add_dataset("/data/x", kind="bids")
    s2 = DesktopState(path=p)
    assert len(s2.datasets) == 1 and s2.datasets[0].root == "/data/x"


# -- controller -----------------------------------------------------------------


def test_controller_add_select_remove(ctx, tmp_path, qapp):
    ctl = DatasetsController(ctx)
    ctl.refresh()
    assert ctl.datasets == [] and not ctl.detailVisible
    _bids_tree(tmp_path / "ds")
    root = tmp_path / "ds"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("obrian_desktop.controllers.datasets.scan_dataset", lambda r: scan_dataset(r))
        ctl.addDataset(str(root))
        qapp.processEvents()
    assert len(ctl.datasets) == 1
    ds_id = ctl.datasets[0]["id"]
    ctl.selectDataset(ds_id)
    # scan runs on task pool — wait for finish
    for _ in range(100):
        qapp.processEvents()
        if not ctl.detail["scanning"]:
            break
    assert ctl.detail["is_bids"] and ctl.detail["n_files"] == 2
    ctl.removeDataset(ds_id)
    assert ctl.datasets == [] and not ctl.detailVisible


def test_controller_add_bad_path(ctx, qapp):
    ctl = DatasetsController(ctx)
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.addDataset(str(ctx.state.root_dir / "nope"))
    qapp.processEvents()
    assert errors and ctl.datasets == []
