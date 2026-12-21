"""Tests for preprocessing ops, materialisation, npy export, workbench controller."""

from __future__ import annotations

import json

import numpy as np
import pytest

from obrian_desktop.controllers.workbench import WorkbenchController
from obrian_desktop.core.preprocess import OPS, apply_ops, export_npy, op_label, preview


def _rec(tmp_path, n_ch=4, n_times=512, sfreq=256.0):
    from obrian import BrainRecording

    rng = np.random.default_rng(0)
    data = (1e-6 * rng.standard_normal((n_ch, n_times))).astype("float32")
    p = tmp_path / "rec.npy"
    np.save(p, data)
    (tmp_path / "rec.npy.json").write_text(
        json.dumps({"sampling_rate": sfreq, "channel_names": [f"C{i}" for i in range(n_ch)]})
    )
    return BrainRecording.from_file(p)


def test_op_registry_and_labels():
    assert set(OPS) == {"crop", "resample", "select_channels"}
    assert "Crop" in op_label({"key": "crop", "params": {"start_s": 1, "stop_s": ""}})
    assert "128" in op_label({"key": "resample", "params": {"to_hz": 128, "method": "fft"}})
    assert "2 channels" in op_label({"key": "select_channels", "params": {"names": "C1, C2"}})
    assert "all" in op_label({"key": "select_channels", "params": {"names": ""}})
    assert op_label({"key": "mystery", "params": {}}) == "mystery"


def test_apply_crop_resample_select(tmp_path):
    rec = _rec(tmp_path)
    ops = [
        {"key": "crop", "params": {"start_s": 0.5, "stop_s": 1.0}},
        {"key": "resample", "params": {"to_hz": 128.0, "method": "fft"}},
        {"key": "select_channels", "params": {"names": "C0,C2"}},
    ]
    out, log = apply_ops(rec, ops)
    assert len(log) == 3
    assert out.sampling_rate == 128.0
    assert out.channel_names == ["C0", "C2"]
    # crop 0.5–1.0s @256Hz = 128 samples → resampled to 64 @128Hz
    assert out.data.shape[-1] == 64
    meta_ops = [o["op"] for o in out.metadata["operations"]]
    assert meta_ops == ["crop", "resample", "select_channels"]


def test_apply_ops_errors(tmp_path):
    rec = _rec(tmp_path, n_times=100)
    with pytest.raises(ValueError, match="Unknown preprocessing"):
        apply_ops(rec, [{"key": "bogus", "params": {}}])
    with pytest.raises(Exception, match="Unknown channel"):
        apply_ops(rec, [{"key": "select_channels", "params": {"names": "NOPE"}}])
    # select with blank names is a no-op
    out, log = apply_ops(rec, [{"key": "select_channels", "params": {"names": "  "}}])
    assert out.channel_names == rec.channel_names and log == ["Select channels (all)"]


def test_preview(tmp_path):
    rec = _rec(tmp_path)
    p = preview(
        rec,
        [
            {"key": "crop", "params": {"start_s": 0.0, "stop_s": 1.0}},
            {"key": "resample", "params": {"to_hz": 128.0}},
        ],
    )
    assert p["n_channels"] == 4 and p["sampling_rate"] == 128.0
    assert p["n_times"] == 128 and p["duration_s"] == 1.0


def test_export_npy_roundtrip(tmp_path):
    rec = _rec(tmp_path)
    out, _ = apply_ops(rec, [{"key": "crop", "params": {"start_s": 0, "stop_s": 0.5}}])
    dest = export_npy(out, tmp_path / "out" / "pre.nii")  # non-.npy suffix → .npy
    assert dest.suffix == ".npy" and dest.is_file()
    sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
    assert sidecar["sampling_rate"] == 256.0
    assert sidecar["channel_names"] == out.channel_names
    # reload through the SDK loader
    from obrian import BrainRecording

    back = BrainRecording.from_file(dest)
    assert back.sampling_rate == 256.0 and back.data.shape[-1] == 128


# -- controller -----------------------------------------------------------------


def _ctl(ctx, tmp_path):
    p = tmp_path / "rec.npy"
    np.save(p, np.zeros((2, 256), dtype=np.float32))
    (tmp_path / "rec.npy.json").write_text(json.dumps({"sampling_rate": 256.0}))
    ctx.state.add_recording(p)
    return WorkbenchController(ctx)


def test_controller_pipeline(ctx, tmp_path, qapp):
    ctl = _ctl(ctx, tmp_path)
    ctl.refresh()
    assert len(ctl.recordings) == 1
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.addOp("crop")
    ctl.updateOpParam(0, "stop_s", "0.5")
    ctl.addOp("resample")
    ctl.updateOpParam(1, "to_hz", "128")
    assert len(ctl.ops) == 2
    assert "0.5" in ctl.ops[0]["label"] or "Crop" in ctl.ops[0]["label"]
    assert ctl.previewInfo["sampling_rate"] == 128.0
    ctl.run()
    for _ in range(200):
        qapp.processEvents()
        if not ctl.busy:
            break
    assert ctl.result["ok"] and ctl.result["path"].endswith(".npy")
    # ops persisted on the recording entry
    entry = ctx.state.recordings[0]
    assert entry.metadata["workbench_ops"][0]["key"] == "crop"
    ctl.removeOp(0)
    assert len(ctl.ops) == 1
    ctl.clearOps()
    assert ctl.ops == []


def test_controller_run_guards(ctx, tmp_path, qapp):
    ctl = _ctl(ctx, tmp_path)
    ctl.refresh()
    ctl.run()  # nothing selected → no-op
    assert ctl.result == {}
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.run()  # no ops → no-op
    assert ctl.result == {}
    ctl.addOp("resample")
    ctl.setOutputDir(str(tmp_path / "out"))
    assert ctl.outputDir.endswith("out")


def test_controller_run_failure(ctx, tmp_path, qapp):
    ctl = _ctl(ctx, tmp_path)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.addOp("select_channels")
    ctl.updateOpParam(0, "names", "DOES_NOT_EXIST")
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.run()
    for _ in range(200):
        qapp.processEvents()
        if not ctl.busy:
            break
    assert not ctl.result["ok"] and errors


def test_export_npy_provenance(tmp_path):
    import json as _json

    rec = _rec(tmp_path)
    ops = [{"key": "crop", "params": {"start_s": 0.0, "stop_s": 1.0}}]
    dest = export_npy(rec, tmp_path / "out.npy", ops=ops)
    side = _json.loads(dest.with_suffix(".npy.json").read_text())
    prov = side["provenance"]
    assert prov["schema"] == 1 and prov["method"] == "obrian-desktop workbench"
    assert prov["params"]["ops"] == ops
    assert prov["software"]["numpy"]
    assert prov["source"]["path"] or prov["output"]["path"]
    assert "channel_types" not in side  # absent metadata keys are dropped


def test_provenance_merge_metadata():
    from obrian_desktop.core.provenance import build_provenance, merge_metadata

    base = {"sfreq": 256.0, "channel_names": ["Fp1"], "provenance": {"schema": 1}}
    prov = build_provenance("src.fif", "out.npy", "npy", "test", {"a": 1})
    merged = merge_metadata(base, {"provenance": prov, "shape": [2, 100]})
    assert merged["sfreq"] == 256.0 and merged["shape"] == [2, 100]
    assert merged["provenance"] == [{"schema": 1}, prov]
    assert merge_metadata(None, {}) == {}
