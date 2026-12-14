"""A4 — model input inspection + reproducibility manifest."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from obrian import BrainRecording

from obrian_desktop.core.model_input import inspect_model_input


def _rec(sampling_rate=256.0, **kw):
    return BrainRecording.from_array(
        np.random.default_rng(0).standard_normal((4, 2000)).astype("float32"),
        modality="eeg",
        sampling_rate=sampling_rate,
        channel_names=["Fp1", "Fp2", "C3", "C4"],
        channel_types=["eeg"] * 4,
        channel_units=["V"] * 4,
        **kw,
    )


def _manifest(**kw):
    base = dict(
        id="fake-model",
        version="1.2.3",
        adapter={"name": "fake-adapter", "module": "x.y"},
        input={
            "representation": "continuous_timeseries",
            "sampling_rate_hz": 128.0,
            "units": "V",
            "channels": {"count": 64},
            "window": {"duration_seconds": 4.0},
        },
        preprocessing={
            "resampling": "to 128 Hz",
            "normalization": "z-score",
            "scaling": "p95",
            "filters": ["0.5-40 Hz bandpass"],
        },
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_inspect_model_input_records_source_and_contract():
    rec = _rec()
    info = inspect_model_input(rec, _manifest(), device="cpu")
    assert info["schema"] == "obrian.model-input/1"
    src = info["source_recording"]
    assert src["modality"] == "eeg"
    assert src["sampling_rate_hz"] == 256.0
    assert src["channel_names"] == ["Fp1", "Fp2", "C3", "C4"]
    assert src["n_channels"] == 4
    assert src["fingerprint"]["sha256"]
    assert info["model"]["id"] == "fake-model"
    assert info["model"]["version"] == "1.2.3"
    assert info["device"] == "cpu"
    contract = info["adapter_contract"]
    assert contract["input"]["sampling_rate_hz"] == 128.0
    assert contract["preprocessing"]["normalization"] == "z-score"


def test_inspect_model_input_never_invents_final_tensor():
    info = inspect_model_input(_rec(), _manifest())
    final = info["final_input"]
    assert final["known"] is False
    assert "provenance" in final["note"]
    # no fabricated tensor shape/dtype keys
    assert "shape" not in final and "dtype" not in final


def test_inspect_model_input_file_fingerprint(tmp_path):
    src = tmp_path / "rec.npy"
    np.save(src, np.zeros((2, 500), dtype="float32"))
    rec = BrainRecording.from_file(src)
    info = inspect_model_input(rec, _manifest())
    fp = info["source_recording"]["fingerprint"]
    assert fp["kind"] == "file"
    assert fp["sha256"] == __import__("hashlib").sha256(src.read_bytes()).hexdigest()


def test_inspect_model_input_compatibility_warnings():
    compat = SimpleNamespace(
        status="requires_preprocessing",
        findings=[SimpleNamespace(level="warning", field="sfreq", message="resample needed")],
    )
    info = inspect_model_input(_rec(), _manifest(), compatibility=compat)
    assert info["compatibility"]["status"] == "requires_preprocessing"
    assert any("resample needed" in w for w in info["compatibility"]["warnings"])


def test_inspect_model_input_missing_optional_fields_not_invented():
    """A manifest without input/preprocessing specs yields empty contract,
    not guessed values."""
    m = SimpleNamespace(id="m", version="1", adapter={}, input=None, preprocessing=None)
    bare = SimpleNamespace(
        data=np.zeros((2, 100), dtype="float32"),
        modality="eeg",
        sampling_rate=None,
        channel_names=[],
        channel_types=[],
        channel_units=[],
        shape=[2, 100],
        dtype="float32",
        n_channels=2,
        duration=None,
        source_path=None,
    )
    info = inspect_model_input(bare, m)
    assert info["adapter_contract"] == {"input": {}, "preprocessing": {}}
    assert info["source_recording"]["sampling_rate_hz"] is None


def test_preprocess_summary_variants():
    from obrian_desktop.controllers.experiments.helpers import _preprocess_summary

    assert _preprocess_summary({}) == "—"
    res = {"preprocessing": {"resampling": {"applied": True, "from_hz": 256, "to_hz": 128}}}
    assert _preprocess_summary(res) == "resample 256→128 Hz"
    full = {
        "preprocessing": {
            "resampling": {"applied": True, "from_hz": 256.0, "to_hz": 128.0},
            "scaling": {"method": "p95"},
            "normalization": "z-score",
            "windowing": {"window_samples": 512, "n_windows": 3},
            "channels": {"names": ["a", "b"]},
        }
    }
    s = _preprocess_summary(full)
    assert "resample 256.0→128.0 Hz" in s
    assert "scale p95" in s and "norm z-score" in s
    assert "512 smp ×3" in s and "2 ch" in s


def test_result_detail_includes_preprocessing(tmp_path, qtbot):
    """Saved-result detail surfaces the preprocessing record (A4 acceptance)."""
    from tests.test_controllers import _bundle, _experiments

    results = tmp_path / "results"
    results.mkdir()
    _bundle(
        results / "m.obrian",
        provenance={
            "device": "cpu",
            "recording": "rec.npy",
            "preprocessing": {
                "resampling": {"applied": True, "from_hz": 256, "to_hz": 128},
                "scaling": {"method": "p95"},
            },
        },
    )
    ctl, _ctx = _experiments(qtbot, tmp_path, results_dir=results)
    ctl.refresh()
    qtbot.waitUntil(lambda: len(ctl.results) == 1, timeout=5000)
    ctl.selectResult(0)
    detail = ctl.detail
    assert "Input preprocessing" in detail["meta"]
    assert "resample" in detail["meta"]


def test_compare_rows_include_input_preprocessing(tmp_path, qtbot):
    from tests.test_controllers import _bundle, _experiments

    results = tmp_path / "results"
    results.mkdir()
    _bundle(results / "a.obrian", provenance={"preprocessing": {"scaling": {"method": "p95"}}})
    _bundle(results / "b.obrian", provenance={"preprocessing": {"normalization": "z-score"}})
    ctl, _ctx = _experiments(qtbot, tmp_path, results_dir=results)
    ctl.refresh()
    qtbot.waitUntil(lambda: len(ctl.results) == 2, timeout=5000)
    ctl.toggleCompareResult(0)
    ctl.toggleCompareResult(1)
    rows = {r["label"]: r["cells"] for r in ctl.compareRows}
    assert "Input preprocessing" in rows
    cells = rows["Input preprocessing"]
    assert any("p95" in c for c in cells) and any("z-score" in c for c in cells)


def test_stamp_result_manifest_enriches_provenance():
    from obrian_desktop.core.model_input import stamp_result_manifest

    rec = _rec()
    result = SimpleNamespace(provenance={"model_id": "fake-model", "timestamp": "t"})
    stamp_result_manifest(result, rec, _manifest())
    man = result.provenance["input_manifest"]
    assert man["schema"] == "obrian.model-input/1"
    assert man["model_id"] == "fake-model"
    assert man["adapter"]["module"] == "x.y"
    assert man["recording"]["fingerprint"]["sha256"]
    # additive: original fields preserved
    assert result.provenance["timestamp"] == "t"


def test_stamp_result_manifest_tolerates_missing_provenance():
    from obrian_desktop.core.model_input import stamp_result_manifest

    result = SimpleNamespace(provenance=None)
    stamp_result_manifest(result, _rec(), _manifest())  # must not raise
