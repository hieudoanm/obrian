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
    assert rep["n_files"] == 3 and rep["truncated"]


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


def test_dataset_scan_cache(tmp_path):
    state = DesktopState(path=tmp_path / "s.json")
    d = state.add_dataset("/data/x")
    assert state.dataset_scan(d.id) is None
    payload = {"ok": True, "stamp": {"entries": 3, "max_mtime": 1.0}, "files": []}
    state.save_dataset_scan(d.id, payload, payload["stamp"])
    got = state.dataset_scan(d.id)
    assert got["payload"]["stamp"] == payload["stamp"]
    assert got["scanned_at"] > 0
    state.set_dataset_kind(d.id, "bids")
    assert state.dataset(d.id).kind == "bids"
    state.clear_dataset_scan(d.id)
    assert state.dataset_scan(d.id) is None
    state.remove_dataset(d.id)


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
        mp.setattr(
            "obrian_desktop.controllers.datasets.handlers.scan_dataset",
            lambda r, **kw: scan_dataset(r, **kw),
        )
        ctl.addDataset(str(root))
        qapp.processEvents()
    assert len(ctl.datasets) == 1
    ds_id = ctl.datasets[0]["id"]
    ctl.selectDataset(ds_id)
    # scan runs on task pool — wait for finish (real timeout, not spin)
    import time

    deadline = time.time() + 10.0
    while time.time() < deadline:
        qapp.processEvents()
        if not ctl.detail["scanning"]:
            break
        time.sleep(0.01)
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


def _wait(ctx, qapp, pred, timeout=10.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_controller_volume_viewer(ctx, tmp_path, qapp):
    root = tmp_path / "vols"
    root.mkdir()
    data = np.zeros((4, 5, 6, 3), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(root / "v4.nii"))
    ctl = DatasetsController(ctx)
    ctl.addDataset(str(root))
    ds_id = ctl.datasets[0]["id"]
    assert _wait(ctx, qapp, lambda: not ctl.detail["scanning"])
    path = next(f["path"] for f in ctl.files if f["kind"] == "volume")
    ctl.openFile(path)
    assert ctl.volumeInfo["ok"] and ctl.volumeInfo["time_points"] == 3
    assert _wait(ctx, qapp, lambda: ctl.sliceInfo.get("ok") is True)
    sl = ctl.sliceInfo
    assert sl["time_max"] == 2 and sl["orientation"] == "RAS"
    ctl.setSliceTime(2)
    ctl.setSliceWindow(0.0, 1.0)
    assert _wait(ctx, qapp, lambda: ctl.sliceInfo.get("time") == 2 and ctl.sliceInfo.get("ok"))
    assert ctl.sliceInfo["window"] == [0.0, 1.0]
    ctl.resetSliceWindow()
    ctl.setSliceAxis("coronal")
    assert _wait(ctx, qapp, lambda: ctl.sliceInfo.get("axis") == "coronal")
    ctl.removeDataset(ds_id)


def test_controller_validate_and_rescan(ctx, tmp_path, qapp):
    root = tmp_path / "bids"
    _bids_tree(root)
    ctl = DatasetsController(ctx)
    ctl.addDataset(str(root))
    ds_id = ctl.datasets[0]["id"]
    assert _wait(ctx, qapp, lambda: not ctl.detail["scanning"])
    assert ctl.detail["is_bids"]
    # cached index serves instantly on reselect; verify runs in background
    ctl.selectDataset(ds_id)
    assert _wait(ctx, qapp, lambda: ctl.detail["n_files"] == 2)
    ctl.validateDataset()
    assert _wait(ctx, qapp, lambda: not ctl.validation["running"])
    assert ctl.validation["status"] in {"valid", "warnings", "invalid"}
    assert ctl.validation["validator"]
    # rescan clears cache and re-indexes
    ctl.rescanDataset(ds_id)
    assert _wait(ctx, qapp, lambda: not ctl.detail["scanning"] and ctl.detail["n_files"] == 2)
    ctl.removeDataset(ds_id)
