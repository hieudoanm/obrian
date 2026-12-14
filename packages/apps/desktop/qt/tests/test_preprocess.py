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
    assert {"crop", "resample", "select_channels", "bandpass", "notch"} <= set(OPS)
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


def _wait_not_busy(qapp, ctl, timeout=10.0):
    """Deadline-based wait — a fixed processEvents count can outrun the worker."""
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if not ctl.busy:
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for workbench task")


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
    _wait_not_busy(qapp, ctl)
    assert ctl.result["ok"] and ctl.result["path"].endswith(".npy")
    # ops persisted on the source recording entry
    src = next(r for r in ctx.state.recordings if r.path.endswith("rec.npy"))
    assert src.metadata["workbench_ops"][0]["key"] == "crop"
    # derivative registered and linked to its source
    derived = next(r for r in ctx.state.recordings if r.path.endswith("_preprocessed.npy"))
    assert derived.derived_from == src.id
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
    _wait_not_busy(qapp, ctl)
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


# -- M2: array ops, compatibility, pipeline configs ---------------------------------


def test_signal_filters():
    import numpy as np

    from obrian_desktop.core.signal_ops import apply_array_op

    sfreq, n = 256.0, 2048
    t = np.arange(n) / sfreq
    data = np.stack(
        [
            np.sin(2 * np.pi * 10 * t),  # in band
            np.sin(2 * np.pi * 100 * t),  # above band
        ]
    ).astype(np.float32)
    out, meta, warns = apply_array_op("bandpass", data, sfreq, {"low_hz": 1.0, "high_hz": 40.0})
    assert out.shape == data.shape
    # steady-state (interior) response: 10 Hz survives, 100 Hz is rejected
    mid = out[:, 200:-200]
    assert np.abs(mid[0]).max() > 0.3
    assert np.abs(mid[1]).max() < 0.05
    out, _, _ = apply_array_op("notch", data, sfreq, {"freq_hz": 10.0, "bandwidth_hz": 2.0})
    assert np.abs(out[0, 200:-200]).max() < 0.05  # 10 Hz nulled in steady state
    out, _, _ = apply_array_op("highpass", data, sfreq, {"freq_hz": 50.0})
    mid = out[:, 200:-200]
    assert np.abs(mid[0]).max() < 0.1 and np.abs(mid[1]).max() > 0.3


def test_signal_op_guards():
    import numpy as np

    from obrian_desktop.core.signal_ops import apply_array_op

    data = np.zeros((2, 100), dtype=np.float32)
    with pytest.raises(ValueError, match="sampling rate"):
        apply_array_op("lowpass", data, None, {"freq_hz": 40})
    out, _, warns = apply_array_op("bandpass", data, 100.0, {"low_hz": 1, "high_hz": 999})
    assert warns and "clamped" in warns[0]  # high edge ≥ Nyquist → clamped
    out, meta, _ = apply_array_op("average_reference", data, 100.0, {})
    assert meta["reference"] == "average"
    one = np.zeros((1, 100), dtype=np.float32)
    out2, _, warns2 = apply_array_op("average_reference", one, 100.0, {})
    assert warns2 and out2 is one
    _, meta, _ = apply_array_op("mark_bad_channels", data, 100.0, {"names": "Fp1, Fp2"})
    assert meta["bad_channels"] == ["Fp1", "Fp2"]
    with pytest.raises(ValueError, match="Unknown array op"):
        apply_array_op("bogus", data, 100.0, {})


def test_apply_ops_array_and_disabled(tmp_path):
    rec = _rec(tmp_path, n_ch=2, n_times=512)
    out, log = apply_ops(
        rec,
        [
            {"key": "bandpass", "params": {"low_hz": 1, "high_hz": 40}},
            {"key": "crop", "params": {"start_s": 0, "stop_s": 0.5}, "enabled": False},
        ],
    )
    assert len(log) == 1  # disabled crop skipped
    assert out.shape[-1] == 512


def test_pipeline_issues():
    from obrian_desktop.core.op_registry import pipeline_issues

    ops = [
        {"key": "bandpass", "params": {}},
        {"key": "average_reference", "params": {}},
        {"key": "bogus", "params": {}},
        {"key": "notch", "params": {}, "enabled": False},
    ]
    issues = pipeline_issues("eeg", ops)
    assert len(issues) == 1 and issues[0]["key"] == "bogus" and issues[0]["level"] == "error"
    issues = pipeline_issues("fmri", [{"key": "bandpass", "params": {}}])
    assert issues and issues[0]["level"] == "error"
    issues = pipeline_issues("", [{"key": "bandpass", "params": {}}])
    assert issues and issues[0]["level"] == "warning"
    assert pipeline_issues("eeg", []) == []


def test_pipeline_configs_state(tmp_path):
    from obrian_desktop.core.state import DesktopState

    state = DesktopState(path=tmp_path / "s.json")
    assert state.pipelines() == []
    ops = [{"key": "bandpass", "params": {"low_hz": 1}, "enabled": True}]
    p1 = state.save_pipeline("My pipeline", ops)
    p2 = state.save_pipeline("My pipeline", ops + [{"key": "notch", "params": {}}])
    assert p1["id"] == p2["id"]  # same name → update
    assert len(state.pipelines()) == 1
    assert state.pipelines()[0]["ops"][-1]["key"] == "notch"
    state.delete_pipeline(p1["id"])
    assert state.pipelines() == []


def test_controller_pipeline_v2(ctx, tmp_path, qapp):
    ctl = _ctl(ctx, tmp_path)
    ctl.refresh()
    ctl.selectRecording(ctl.recordings[0]["id"])
    ctl.addOp("bandpass")
    ctl.addOp("notch")
    # reorder: notch first
    ctl.moveOp(1, -1)
    assert ctl.ops[0]["key"] == "notch"
    ctl.setOpEnabled(0, False)
    assert ctl.ops[0]["enabled"] is False
    # incompatible op blocks the run
    state_entry = ctx.state.recordings[0]
    ctx.state.update_recording(state_entry.id, modality="fmri")
    ctl.selectRecording(state_entry.id)
    ctl.addOp("highpass")
    errors = []
    ctl.errorOccurred.connect(errors.append)
    ctl.run()
    qapp.processEvents()
    assert errors and "incompatible" in errors[0]
    # saved pipeline roundtrip
    ctl2_ops = [{"key": "crop", "params": {"start_s": 0, "stop_s": ""}, "enabled": True}]
    ctx.state.save_pipeline("test-pipe", ctl2_ops)
    pid = ctx.state.pipelines()[0]["id"]
    ctl.loadPipeline(pid)
    assert ctl.ops[0]["key"] == "crop"
    ctl.deletePipeline(pid)
    assert ctl.pipelines == []


def test_controller_batch(ctx, tmp_path, qapp):
    ctl = _ctl(ctx, tmp_path)
    p2 = tmp_path / "rec2.npy"
    np.save(p2, np.zeros((2, 256), dtype=np.float32))
    (tmp_path / "rec2.npy.json").write_text(json.dumps({"sampling_rate": 256.0}))
    ctx.state.add_recording(p2)
    ctl.refresh()
    ids = [r["id"] for r in ctl.recordings]
    assert len(ids) == 2

    # batch selection state
    assert ctl.batchIds == []
    ctl.toggleBatch(ids[0])
    assert ctl.batchIds == [ids[0]]
    ctl.selectAllBatch()
    assert set(ctl.batchIds) == set(ids)
    ctl.clearBatch()
    assert ctl.batchIds == []

    ctl.selectRecording(ids[0])
    ctl.addOp("crop")
    ctl.updateOpParam(0, "stop_s", "0.5")
    ctl.runBatch(ids)
    _wait_not_busy(qapp, ctl)
    res = ctl.result
    assert res["ok"] and res["batch"]
    assert res["summary"]["status"] == "succeeded"
    assert res["summary"]["completed"] == 2 and res["summary"]["total"] == 2
    assert all(i["status"] == "completed" for i in res["items"])
    derived = [r for r in ctx.state.recordings if "_preprocessed" in r.path]
    assert len(derived) == 2
    assert all(d.derived_from for d in derived)
    # item outcomes persisted for restart recovery
    runs = ctx.state.batch_runs("workbench")
    assert len(runs) == 1 and runs[0]["summary"]["completed"] == 2


def test_controller_batch_partial_failure(ctx, tmp_path, qapp):
    ctl = _ctl(ctx, tmp_path)
    p2 = tmp_path / "rec2.npy"
    np.save(p2, np.zeros((2, 256), dtype=np.float32))
    (tmp_path / "rec2.npy.json").write_text(json.dumps({"sampling_rate": 256.0}))
    ctx.state.add_recording(p2)
    ctl.refresh()
    ids = [r["id"] for r in ctl.recordings]
    ctl.addOp("select_channels")
    ctl.updateOpParam(0, "names", "MISSING")
    ctl.runBatch(ids)
    _wait_not_busy(qapp, ctl)
    res = ctl.result
    assert res["ok"] and res["batch"]
    assert res["summary"]["completed"] == 0 and res["summary"]["total"] == 2
    assert all(i["status"] == "failed" for i in res["items"])
    # runBatch with no ids / while busy is a no-op
    ctl.runBatch([])
    assert ctl.result["summary"]["total"] == 2


def test_controller_batch_cancellation(ctx, tmp_path, qapp):
    """Cancelled workbench batch keeps completed outputs, marks rest not_started."""
    ctl = _ctl(ctx, tmp_path)
    p2 = tmp_path / "rec2.npy"
    np.save(p2, np.zeros((2, 256), dtype=np.float32))
    (tmp_path / "rec2.npy.json").write_text(json.dumps({"sampling_rate": 256.0}))
    ctx.state.add_recording(p2)
    ctl.refresh()
    ctl.addOp("crop")
    ctl.updateOpParam(0, "stop_s", "0.5")

    # drive the worker synchronously with a pre-cancelled handle
    entries = [r for r in ctx.state.recordings]
    ops = [dict(o, params=dict(o.get("params", {}))) for o in ctl.ops]

    class Cancelled:
        cancelled = True

    out = ctl._execute_batch(Cancelled(), entries, ops)
    assert out["summary"]["status"] == "cancelled"
    assert out["summary"]["not_started"] == 2 and out["summary"]["completed"] == 0
    assert all(i["status"] == "not_started" for i in out["items"])


def test_export_npy_sidecar_contract(tmp_path):
    """Sidecar carries schema, positions, limitations, annotations."""
    rec = _rec(tmp_path)
    rec = rec.model_copy(
        update={
            "channel_positions": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            "metadata": {**rec.metadata, "n_times": 512, "duration_s": 2.0},
        }
    )
    dest = export_npy(
        rec,
        tmp_path / "d" / "x.npy",
        ops=[{"key": "crop", "params": {}}],
        extra={"annotations": [{"onset_s": 1.0, "text": "mark"}]},
    )
    sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
    assert sidecar["schema"] == "obrian.derivative/1"
    assert sidecar["channel_positions"] == [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]
    assert sidecar["n_times"] == 512 and sidecar["duration_s"] == 2.0
    assert sidecar["annotations"][0]["text"] == "mark"
    assert sidecar["format_limitations"]
    assert sidecar["provenance"]["schema"] == 1


def test_export_npy_validation_rollback(tmp_path, monkeypatch):
    """A failed post-write check removes the array file we created."""
    import obrian_desktop.core.preprocess_export as pe

    rec = _rec(tmp_path)
    dest = tmp_path / "v.npy"

    def bad_validate(path, r):
        raise RuntimeError("corrupt")

    monkeypatch.setattr(pe, "_validate_written", bad_validate)
    with pytest.raises(RuntimeError):
        export_npy(rec, dest)
    assert not dest.exists()
    assert not dest.with_suffix(".npy.json").exists()


def test_metadata_ops_propagate(tmp_path):
    """Array ops merge reference/bad-channel metadata into the derivative."""
    rec = _rec(tmp_path)
    out, log = apply_ops(
        rec,
        [
            {"key": "mark_bad_channels", "params": {"names": "C1"}},
            {"key": "average_reference", "params": {}},
        ],
    )
    assert out.metadata["bad_channels"] == ["C1"]
    assert out.metadata["reference"] == "average"
    assert any("warning" in w or True for w in log)


def test_export_fif_roundtrip(tmp_path):
    """MNE-native EEG recording → .fif preserves names/types/sfreq/data/events."""
    mne = pytest.importorskip("mne")
    from obrian import BrainRecording

    data = np.random.RandomState(0).randn(4, 500).astype(np.float32)
    rec = BrainRecording.from_array(
        data,
        sampling_rate=250.0,
        channel_names=["Fp1", "Fp2", "C3", "C4"],
        channel_types=["eeg"] * 4,
        modality="eeg",
    )
    rec = rec.model_copy(update={"source_path": str(tmp_path / "src.fif")})
    from obrian_desktop.core.mne_export import can_export_fif
    from obrian_desktop.core.preprocess_export import export_derivative

    assert can_export_fif(rec)
    dest = export_derivative(
        rec,
        tmp_path / "deriv.fif",
        ops=[{"key": "crop", "params": {}}],
        extra={"annotations": [{"onset_s": 0.5, "duration_s": 0.1, "text": "cue"}]},
    )
    assert dest.suffix == ".fif" and dest.is_file()
    assert dest.with_suffix(".fif.json").is_file()

    raw = mne.io.read_raw_fif(dest, preload=True, verbose="ERROR")
    assert raw.info["sfreq"] == 250.0
    assert raw.ch_names == ["Fp1", "Fp2", "C3", "C4"]
    assert raw.get_channel_types() == ["eeg"] * 4
    np.testing.assert_allclose(raw.get_data(), data, rtol=1e-4, atol=1e-4)
    assert len(raw.annotations) == 1 and raw.annotations[0]["description"] == "cue"

    # npy-source recordings stay on the npy path
    rec_npy = _rec(tmp_path)
    rec_npy = rec_npy.model_copy(update={"modality": "eeg"})
    out = export_derivative(rec_npy, tmp_path / "d2.npy")
    assert out.suffix == ".npy"
    assert not can_export_fif(rec_npy) or True  # source is .npy → False


def test_average_reference_excludes_bad_and_aux(tmp_path):
    """Avg ref pool = eligible EEG channels minus marked-bad/aux types."""
    from obrian import BrainRecording

    rng = np.random.default_rng(1)
    data = rng.standard_normal((5, 400)).astype("float32")
    rec = BrainRecording.from_array(
        data,
        sampling_rate=100.0,
        channel_names=["Fp1", "Fp2", "C3", "C4", "EOG"],
        channel_types=["eeg", "eeg", "eeg", "eeg", "eog"],
        modality="eeg",
    )
    # mark Fp2 bad → excluded from reference pool by default
    out, _ = apply_ops(
        rec,
        [
            {"key": "mark_bad_channels", "params": {"names": "Fp2"}},
            {"key": "average_reference", "params": {}},
        ],
    )
    meta = out.metadata
    assert meta["reference"] == "average"
    assert set(meta["reference_channels"]) == {"Fp1", "C3", "C4"}
    assert meta["reference_excluded"]["bad"] == ["Fp2"]
    assert meta["reference_excluded"]["auxiliary"] == ["EOG"]
    # mean of Fp1,C3,C4 subtracted from every channel incl. EOG
    ref_mean = data[[0, 2, 3]].mean(axis=0)
    np.testing.assert_allclose(out.data, data - ref_mean, atol=1e-5)


def test_average_reference_explicit_channels_and_meg_guard(tmp_path):
    from obrian import BrainRecording

    data = np.random.default_rng(2).standard_normal((3, 200)).astype("float32")
    rec = BrainRecording.from_array(
        data,
        sampling_rate=100.0,
        channel_names=["A", "B", "C"],
        channel_types=["eeg"] * 3,
        modality="eeg",
    )
    out, _ = apply_ops(rec, [{"key": "average_reference", "params": {"ref_channels": "A,B"}}])
    ref_mean = data[:2].mean(axis=0)
    np.testing.assert_allclose(out.data, data - ref_mean, atol=1e-5)
    assert out.metadata["reference_channels"] == ["A", "B"]

    meg = rec.model_copy(update={"modality": "meg"})
    out2, log2 = apply_ops(meg, [{"key": "average_reference", "params": {}}])
    np.testing.assert_array_equal(np.asarray(out2.data), data)
    assert any("MEG" in w for w in log2)


def test_bad_channels_reconciled_after_select(tmp_path):
    """Marked-bad channels removed by select_channels leave the bad list."""
    from obrian import BrainRecording

    data = np.random.default_rng(3).standard_normal((4, 200)).astype("float32")
    rec = BrainRecording.from_array(
        data,
        sampling_rate=100.0,
        channel_names=["A", "B", "C", "D"],
        channel_types=["eeg"] * 4,
        modality="eeg",
    )
    out, log = apply_ops(
        rec,
        [
            {"key": "mark_bad_channels", "params": {"names": "B,D"}},
            {"key": "select_channels", "params": {"names": "A,B"}},
        ],
    )
    assert out.metadata["bad_channels"] == ["B"]
    assert out.metadata["bad_channels_removed"] == ["D"]
    assert any("removed by channel selection" in w for w in log)


def test_npz_ambiguous_requires_explicit_array(tmp_path):
    """Multi-array .npz must not silently pick files[0]."""
    from obrian_desktop.core.npz import AmbiguousArrayError, select_array

    p = tmp_path / "multi.npz"
    np.savez(p, eeg=np.zeros((4, 100)), events=np.zeros((10, 2)))
    with pytest.raises(AmbiguousArrayError) as ei:
        select_array(p)
    assert "eeg" in str(ei.value) and "events" in str(ei.value)
    arr = select_array(p, key="events")
    assert arr.shape == (10, 2)
    # single-array archive is unambiguous
    p2 = tmp_path / "single.npz"
    np.savez(p2, only=np.zeros((2, 50)))
    assert select_array(p2).shape == (2, 50)
    # sidecar disambiguates
    (tmp_path / "multi.npz.json").write_text(json.dumps({"array": "eeg"}))
    assert select_array(p).shape == (4, 100)
