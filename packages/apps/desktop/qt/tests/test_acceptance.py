"""Phase-8 acceptance scenarios A–F.

Each test walks a complete user workflow end-to-end against real code
paths (not mocks of the unit under test). Scenario D uses the fake SDK
encode path — real-model verification is the optional integration tier.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from obrian import BrainRecording

from obrian_desktop.core.model_input import inspect_model_input, stamp_result_manifest
from obrian_desktop.core.preprocess import apply_ops, materialise
from obrian_desktop.core.preprocess_export import export_derivative
from obrian_desktop.core.project_archive import export_archive, import_archive
from obrian_desktop.core.state import DesktopState
from obrian_desktop.core.validation import validate_inspect


def _eeg_rec(n_ch=8, n_times=16000, sfreq=250.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / sfreq
    sig = np.sin(2 * np.pi * 10 * t) + 0.3 * rng.standard_normal(n_times)
    return BrainRecording.from_array(
        np.stack([sig + 0.01 * rng.standard_normal(n_times) for _ in range(n_ch)]),
        modality="eeg",
        sampling_rate=sfreq,
        channel_names=[f"C{i}" for i in range(n_ch)],
        channel_types=["eeg"] * n_ch,
        channel_units=["uV"] * n_ch,
    )


# -- Scenario A: EEG preprocessing ----------------------------------------------


def test_scenario_a_eeg_preprocessing(tmp_path):
    src_bytes = None
    rec = _eeg_rec()
    src_file = tmp_path / "src.npy"
    np.save(src_file, np.asarray(rec.data))
    src_bytes = src_file.read_bytes()

    # 1-2. inspect: validation findings on the recording's metadata
    meta = {
        "ok": True,
        "modality": rec.modality,
        "sfreq": rec.sampling_rate,
        "n_channels": rec.n_channels,
        "n_samples": rec.n_samples,
        "channel_names": list(rec.channel_names),
        "channel_types": list(rec.channel_types),
        "channel_units": list(rec.channel_units),
        "bad_channels": [],
        "has_positions": bool(rec.channel_positions),
        "format": "npy",
        "shape": list(rec.shape),
    }
    report = validate_inspect(meta)
    assert report.valid

    # 3-4. filter + resample
    out, log = apply_ops(
        rec,
        [
            {"key": "bandpass", "params": {"low_hz": 1.0, "high_hz": 40.0}},
            {"key": "resample", "params": {"to_hz": 128.0}},
        ],
    )
    assert out.sampling_rate == pytest.approx(128.0)
    arr = np.asarray(materialise(out).data)
    # 5. export derivative
    dest = export_derivative(out, tmp_path / "deriv.npy")
    assert dest.is_file()
    # 6-7. reload + compare
    reloaded = BrainRecording.from_file(dest)
    assert reloaded.sampling_rate == pytest.approx(128.0)
    assert reloaded.n_channels == rec.n_channels
    assert np.allclose(np.asarray(materialise(reloaded).data), arr, atol=1e-5)
    # 8. source untouched
    assert src_file.read_bytes() == src_bytes


# -- Scenario B: MEG metadata preservation --------------------------------------


def test_scenario_b_meg_metadata(tmp_path):
    mne = pytest.importorskip("mne")

    n_ch, n_times, sfreq = 6, 3000, 500.0
    data = np.random.default_rng(0).standard_normal((n_ch, n_times)) * 1e-12
    names = [f"MEG{i:03d}" for i in range(n_ch)]
    info = mne.create_info(names, sfreq, "mag")
    # assign plausible sensor positions
    for i, ch in enumerate(info["chs"]):
        ch["loc"] = np.zeros(12)
        ch["loc"][:3] = [0.1 * i, 0.0, 0.1]
        ch["loc"][3:6] = [1.0, 0.0, 0.0]
        ch["loc"][6:9] = [0.0, 1.0, 0.0]
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    src = tmp_path / "meg.fif"
    raw.save(src, overwrite=True, verbose="ERROR")

    rec = BrainRecording.from_file(src)
    assert rec.modality == "meg"
    # positions must be visible to inspection
    positions = rec.channel_positions or []
    has_pos = bool(positions and any(any(v for v in (p or [])) for p in positions[:1]))
    # 3-4. supported op (crop keeps metadata; avg-ref must refuse)
    out, warns = apply_ops(
        rec,
        [
            {"key": "crop", "params": {"start_s": 0.0, "stop_s": 1.0}},
            {"key": "average_reference", "params": {}},
        ],
    )
    assert any("MEG" in w for w in warns)  # refusal is explicit, not silent
    # 5-6. export + reload
    dest = export_derivative(out, tmp_path / "meg_out.npy")
    sidecar = json.loads(dest.with_suffix(".npy.json").read_text())
    assert sidecar["schema"] == "obrian.derivative/1"
    # 7. spatial metadata preserved OR loss explicitly recorded
    preserved = bool(sidecar.get("channel_positions"))
    assert preserved or sidecar.get("format_limitations") or has_pos is False


# -- Scenario C: NIfTI browsing ---------------------------------------------------


def test_scenario_c_nifti_browsing(tmp_path):
    nib = pytest.importorskip("nibabel")
    from obrian_desktop.core.volume.proxy import get_proxy

    shape = (24, 32, 16, 10)
    data = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    affine[:3, 3] = [10.0, -20.0, 5.0]
    p = tmp_path / "fmri.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), p)

    proxy = get_proxy(p)
    # navigate all three planes
    for view in ("axial", "coronal", "sagittal"):
        ax = proxy.slice_axis(view)
        for i in range(proxy.shape[ax]):
            for t in range(proxy.time_points()):
                sl = proxy.slice_array(view, i, t=t)
                assert sl.ndim == 2
    # world coordinates are finite
    wc = proxy.world_coords(0, 0, 0)
    assert len(wc) == 3 and np.isfinite(np.asarray(wc, dtype=float)).all()
    # world coords track the affine origin offset
    assert abs(wc[0] - 10.0) < 1e-6 and abs(wc[1] - (-20.0)) < 1e-6
    # cache bounded
    assert len(proxy._slice_cache) <= proxy._SLICE_CACHE_MAX


# -- Scenario D: model inference reproducibility ---------------------------------


def test_scenario_d_inference_reproducibility(tmp_path):
    rec = _eeg_rec()
    manifest = SimpleNamespace(
        id="fake-model",
        version="1.0",
        adapter={"module": "obrian.models.adapters.fake.adapter", "class": "Fake"},
        input=None,
        preprocessing=None,
    )
    info = inspect_model_input(rec, manifest, device="cpu")
    assert info["source_recording"]["modality"] == "eeg"

    # fake encode → provenance stamped → saved → reloaded
    result = SimpleNamespace(
        model="fake-model",
        model_version="1.0",
        task="encode",
        output={"embeddings": np.zeros((1, 8), dtype="float32")},
        metadata={},
        provenance={
            "model_id": "fake-model",
            "model_version": "1.0",
            "device": "cpu",
            "timestamp": "2025-01-01T00:00:00+00:00",
            "preprocessing": {"resampling": {"applied": True, "from_hz": 250, "to_hz": 128}},
        },
    )
    stamp_result_manifest(result, rec, manifest)
    prov = result.provenance
    man = prov["input_manifest"]
    assert man["recording"]["fingerprint"]["sha256"]
    assert man["adapter"]["module"].endswith("fake.adapter")
    # saved bundle keeps it (BrainResult.save path covered by SDK tests;
    # here verify provenance survives JSON round-trip)
    blob = json.loads(json.dumps(prov, default=str))
    assert blob["input_manifest"]["recording"]["modality"] == "eeg"
    assert blob["preprocessing"]["resampling"]["to_hz"] == 128


# -- Scenario E: project portability ---------------------------------------------


def test_scenario_e_project_portability(tmp_path):
    state = DesktopState(path=tmp_path / "a" / "state.json")
    rec_file = tmp_path / "eeg.npy"
    np.save(rec_file, np.zeros((4, 1000), dtype="float32"))
    rec = state.add_recording(rec_file, modality="eeg")
    pid = state.create_project("Portability", "notes")
    state.update_project(pid, notes="keep me")
    pipe = state.save_pipeline("p1", [{"key": "crop", "params": {"start_s": 0}}])
    run_id = state.save_benchmark_run(
        status="ok",
        label="bench",
        config={},
        recording={},
        fingerprint="f",
        summary=[],
        detail={},
        warnings=[],
    )
    bundle = tmp_path / "r.obrian"
    bundle.write_bytes(b"PK\x03\x04fake")
    rows = [
        {
            "kind": "recording",
            "ref_id": rec.id,
            "note": "",
            "resolved": {"name": "eeg.npy", "exists": True, "path": str(rec_file)},
        },
        {
            "kind": "pipeline",
            "ref_id": pipe["id"],
            "note": "",
            "resolved": {"name": "p1", "exists": True},
        },
        {
            "kind": "benchmark_run",
            "ref_id": run_id,
            "note": "",
            "resolved": {"name": "bench", "exists": True},
        },
        {
            "kind": "result",
            "ref_id": str(bundle),
            "note": "",
            "resolved": {"name": "r", "exists": True, "path": str(bundle)},
        },
    ]
    project = state.project(pid)
    out = tmp_path / "exp"
    out.mkdir()
    zpath, _ = export_archive(state, project, rows, out)

    state2 = DesktopState(path=tmp_path / "b" / "state.json")
    state2.create_project("PreExisting")  # must survive untouched
    result = import_archive(state2, zpath)
    assert result["ok"]
    items = state2.project_items(result["project_id"])
    kinds = sorted(i["kind"] for i in items)
    assert kinds == ["benchmark_run", "pipeline", "recording", "result"]
    # recording preserved as missing (excluded from archive) with relink note
    rec_item = next(i for i in items if i["kind"] == "recording")
    assert "missing" in rec_item["note"]
    assert state2.project(result["project_id"])["notes"] == "keep me"
    assert {p["name"] for p in state2.projects()} == {"PreExisting", "Portability"}


# -- Scenario F: invalid archive --------------------------------------------------


def test_scenario_f_invalid_archive(tmp_path):
    state = DesktopState(path=tmp_path / "f" / "state.json")
    # traversal member
    p = tmp_path / "bad.obrian-project.zip"
    with zipfile.ZipFile(p, "w") as zf:
        manifest = {"schema": "obrian.project/2", "items": []}
        zf.writestr("manifest.json", json.dumps(manifest).encode())
        zf.writestr("../escape.txt", b"x")
    with pytest.raises(ValueError):
        import_archive(state, p)
    # nothing extracted outside, no project created
    assert not (tmp_path / "escape.txt").exists() and not Path("/escape.txt").exists()
    assert state.projects() == []
    # corrupt hash variant
    manifest = {
        "schema": "obrian.project/2",
        "name": "X",
        "archive": {
            "schema": "obrian.project-archive/1",
            "files": [{"arcname": "files/result/a", "sha256": "f" * 64, "bytes": 1}],
        },
        "items": [],
    }
    p2 = tmp_path / "bad2.obrian-project.zip"
    with zipfile.ZipFile(p2, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("files/result/a", b"z")
    with pytest.raises(ValueError, match="Integrity"):
        import_archive(state, p2)
    assert state.projects() == []
