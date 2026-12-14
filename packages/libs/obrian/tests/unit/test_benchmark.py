"""Benchmark Lab tests — fake adapters only, no real weights."""

import json
import sys
import types
import zipfile

import numpy as np
import pytest
from pydantic import ValidationError

from obrian.benchmark import (
    Benchmark,
    BenchmarkConfig,
    BenchmarkError,
    BenchmarkResult,
    summarize,
)
from obrian.benchmark.measurements import LatencyStats, MemorySample, memory_delta
from obrian.benchmark.results import inspect_output, recording_fingerprint
from obrian.core.runtime import BrainRuntime
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter


class FakeAdapter(BaseModelAdapter):
    """Configurable fake: ``sleep_s`` slows encode, ``fail`` makes it raise."""

    sleep_s = 0.0
    fail = False
    dim = 8

    def __init__(self, model_dir=None):
        self.loaded = False

    def load(self, device="auto"):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def validate_input(self, data, modality=None):
        pass

    def encode(self, data, **kwargs):
        if self.fail:
            raise RuntimeError("fake inference failure")
        import time

        if self.sleep_s:
            time.sleep(self.sleep_s)
        rng = np.random.default_rng(0)
        return {
            "embeddings": rng.standard_normal((2, self.dim)).astype("float32"),
            "shape": [2, self.dim],
            "dtype": "float32",
            "device": "cpu",
        }

    def get_info(self):
        return {"id": "fake"}


class SlowAdapter(FakeAdapter):
    sleep_s = 0.005
    dim = 16


class FailingAdapter(FakeAdapter):
    fail = True


class MegOnlyAdapter(FakeAdapter):
    pass


class EmbAdapter(FakeAdapter):
    """Returns a (4, 8) embedding — enough rows for PCA/UMAP tests."""

    def encode(self, data, **kwargs):
        rng = np.random.default_rng(0)
        return {
            "embeddings": rng.standard_normal((4, 8)).astype("float32"),
            "shape": [4, 8],
            "dtype": "float32",
            "device": "cpu",
        }


class PlainAdapter(FakeAdapter):
    """Returns a bare ndarray — exercises non-dict output handling."""

    def encode(self, data, **kwargs):
        return np.zeros((2, 4), dtype="float32")


class UnloadFailAdapter(FakeAdapter):
    def unload(self):
        self.loaded = False
        raise RuntimeError("unload boom")


def _manifest(mid, name, modalities, adapter_cls="FakeAdapter", module="fake_bench_mod"):
    return f"""
id: {mid}
name: {name}
modalities: [{", ".join(modalities)}]
capabilities: [encode]
adapter:
  module: {module}
  class: {adapter_cls}
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/{mid}
supported_devices: [cpu]
"""


@pytest.fixture()
def bench_runtime(config, tmp_path):
    mod = types.ModuleType("fake_bench_mod")
    mod.FakeAdapter = FakeAdapter
    mod.SlowAdapter = SlowAdapter
    mod.FailingAdapter = FailingAdapter
    mod.MegOnlyAdapter = MegOnlyAdapter
    mod.EmbAdapter = EmbAdapter
    mod.PlainAdapter = PlainAdapter
    mod.UnloadFailAdapter = UnloadFailAdapter
    sys.modules["fake_bench_mod"] = mod

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "fake-a.yaml").write_text(_manifest("fake-a", "Fake A", ["eeg"]))
    (manifest_dir / "fake-b.yaml").write_text(_manifest("fake-b", "Fake B", ["eeg"], "SlowAdapter"))
    (manifest_dir / "fake-fail.yaml").write_text(
        _manifest("fake-fail", "Fake Fail", ["eeg"], "FailingAdapter")
    )
    (manifest_dir / "fake-meg.yaml").write_text(
        _manifest("fake-meg", "Fake MEG", ["meg"], "MegOnlyAdapter")
    )
    (manifest_dir / "fake-emb.yaml").write_text(
        _manifest("fake-emb", "Fake Emb", ["eeg"], "EmbAdapter")
    )
    (manifest_dir / "fake-plain.yaml").write_text(
        _manifest("fake-plain", "Fake Plain", ["eeg"], "PlainAdapter")
    )
    (manifest_dir / "fake-ul.yaml").write_text(
        _manifest("fake-ul", "Fake UL", ["eeg"], "UnloadFailAdapter")
    )
    (manifest_dir / "fake-pp.yaml").write_text(
        _manifest("fake-pp", "Fake PP", ["eeg"], "FakeAdapter")
        + "input:\n  sampling_rate_hz: 1000.0\n"
    )

    from obrian.core.registry import Registry

    class FakeRegistry(Registry):
        def __init__(self):
            super().__init__(extra_dirs=[manifest_dir])

    rt = BrainRuntime(config)
    rt.manager.registry = FakeRegistry()
    for mid in (
        "fake-a",
        "fake-b",
        "fake-fail",
        "fake-meg",
        "fake-emb",
        "fake-plain",
        "fake-ul",
        "fake-pp",
    ):
        (config.models_dir / mid).mkdir(parents=True, exist_ok=True)
    return rt


@pytest.fixture()
def recording():
    return BrainRecording(
        data=np.random.default_rng(1).standard_normal((4, 400)).astype("float32"),
        modality="eeg",
        sampling_rate=200.0,
        channel_names=[f"ch{i}" for i in range(4)],
        units="V",
    )


def _config(**kw):
    base = dict(device="cpu", warmup_runs=1, measured_runs=3, measure_memory=False)
    base.update(kw)
    return BenchmarkConfig(**base)


# -- config ---------------------------------------------------------------------


def test_config_defaults_and_validation():
    cfg = BenchmarkConfig()
    assert cfg.device == "auto"
    assert cfg.warmup_runs == 1 and cfg.measured_runs == 3
    assert cfg.execution == "sequential"
    with pytest.raises(ValidationError):
        BenchmarkConfig(measured_runs=0)
    with pytest.raises(ValidationError):
        BenchmarkConfig(warmup_runs=-1)
    with pytest.raises(ValidationError):
        BenchmarkConfig(execution="parallel")
    assert BenchmarkConfig.from_dict(cfg.to_dict()).to_dict() == cfg.to_dict()


# -- execution --------------------------------------------------------------------


def test_run_two_models(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "fake-b"], _config())
    result = bench.run()
    assert result.status == "completed"
    assert [m.model for m in result.models] == ["fake-a", "fake-b"]
    for m in result.models:
        assert m.status == "ok"
        assert m.latency.count == 3
        assert m.latency.median is not None and m.latency.median > 0
        assert m.load_seconds is not None and m.load_seconds >= 0
        assert m.device_resolved == "cpu"
        assert m.compatibility_status in (
            "compatible",
            "requires_preprocessing",
            "unknown",
        )
        assert m.output_info["category"] == "embedding"
        assert m.output_info["shape"] == [2, 8 if m.model == "fake-a" else 16]
    assert bench_runtime.loaded_ids() == []  # benchmark unloads what it loaded


def test_incompatible_model_skipped(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "fake-meg"], _config())
    result = bench.run()
    meg = result.models[1]
    assert meg.status == "skipped"
    assert meg.compatibility_status == "incompatible"
    assert result.models[0].status == "ok"


def test_failing_model_isolated(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-fail", "fake-a"], _config())
    result = bench.run()
    assert result.models[0].status == "error"
    assert result.models[0].error_type == "ModelExecutionError"
    assert "fake inference failure" in result.models[0].error
    assert result.models[1].status == "ok"
    assert result.status == "partial"


def test_continue_on_error_false_aborts(bench_runtime, recording):
    bench = Benchmark(
        bench_runtime,
        recording,
        ["fake-fail", "fake-a", "fake-b"],
        _config(continue_on_error=False),
    )
    result = bench.run()
    assert result.models[0].status == "error"
    assert result.models[1].status == "skipped"
    assert "continue_on_error" in result.models[1].skip_reason
    assert result.models[2].status == "skipped"


def test_unknown_model_error(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["nope"], _config())
    result = bench.run()
    assert result.models[0].status == "error"
    assert result.models[0].error_type == "ModelNotFoundError"


def test_empty_models_rejected(bench_runtime, recording):
    with pytest.raises(BenchmarkError):
        Benchmark(bench_runtime, recording, [], _config())


def test_warmup_excluded_from_latency(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-b"], _config(warmup_runs=2, measured_runs=4))
    result = bench.run()
    m = result.models[0]
    assert m.warmup_runs_completed == 2
    assert m.latency.count == 4
    assert len(m.latency.samples) == 4


def test_preloaded_model_not_unloaded(bench_runtime, recording):
    bench_runtime.load("fake-a", device="cpu")
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config())
    bench.run()
    assert "fake-a" in bench_runtime.loaded_ids()  # we didn't load it → keep it


def test_cancel(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "fake-b", "fake-fail"], _config())
    bench.cancel()
    result = bench.run()
    assert result.status == "cancelled"
    assert all(m.status == "cancelled" for m in result.models)


def test_strict_compatibility_skips_unknown(bench_runtime, recording):
    # fake manifests declare no `input` contract → compatibility "unknown"
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config(strict_compatibility=True))
    result = bench.run()
    m = result.models[0]
    # unknown + strict → skipped before load
    if m.compatibility_status == "unknown":
        assert m.status == "skipped"


def test_recording_from_path(bench_runtime, tmp_path):
    arr = np.random.default_rng(2).standard_normal((4, 400)).astype("float32")
    p = tmp_path / "rec.npy"
    np.save(p, arr)
    bench = Benchmark(bench_runtime, p, ["fake-a"], _config())
    result = bench.run()
    assert result.models[0].status == "ok"
    assert result.recording["source_format"] == "numpy"


# -- measurements -----------------------------------------------------------------


def test_latency_stats():
    stats = summarize([1.0, 2.0, 3.0, 4.0])
    assert stats.count == 4
    assert stats.mean == pytest.approx(2.5)
    assert stats.median == pytest.approx(2.5)
    assert stats.min == 1.0 and stats.max == 4.0
    assert stats.std == pytest.approx(1.290994, rel=1e-4)
    assert LatencyStats().median is None


def test_memory_delta_unavailable_and_peak():
    s = memory_delta(None, 100, "psutil")
    assert not s.available and s.value_bytes is None
    s2 = memory_delta(100, 250, "psutil.Process.memory_info().rss")
    assert s2.value_bytes == 150 and "process-wide" in s2.limitation
    s3 = memory_delta(100, 250, "resource.getrusage(ru_maxrss)")
    assert "peak watermark" in s3.limitation


def test_memory_sample_to_dict():
    assert MemorySample(5, "m").to_dict()["available"] is True
    assert MemorySample(None, "m").to_dict()["available"] is False


# -- output inspection --------------------------------------------------------------


def test_inspect_output_categories():
    assert inspect_output({"embeddings": np.zeros((2, 4))})["category"] == "embedding"
    assert inspect_output({"predictions": np.zeros(3)})["category"] == "prediction"
    assert inspect_output({"logits": np.zeros((1, 5))})["category"] == "prediction"
    assert inspect_output({"reconstruction": np.zeros((2, 10))})["category"] == "reconstruction"
    assert inspect_output({"foo": np.zeros(2)})["category"] == "other"
    assert inspect_output("not a dict")["category"] == "other"
    info = inspect_output({"embeddings": np.array([[np.nan, 1.0]])})
    assert info["has_nan_or_inf"] is True


# -- persistence ----------------------------------------------------------------------


def test_save_load_roundtrip(bench_runtime, recording, tmp_path):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "fake-b"], _config())
    result = bench.run()
    path = result.save(tmp_path / "bench.obrian")
    assert path.suffix == ".obrian" and path.is_file()
    loaded = BenchmarkResult.load(path)
    assert loaded.experiment_id == result.experiment_id
    assert loaded.status == result.status
    assert loaded.recording_fingerprint == result.recording_fingerprint
    assert len(loaded.models) == 2
    for orig, new in zip(result.models, loaded.models, strict=False):
        assert new.model == orig.model
        assert new.status == orig.status
        assert new.latency.samples == orig.latency.samples
        assert new.output_info == orig.output_info
        # retained outputs round-trip as arrays
        if orig.output:
            assert "embeddings" in new.output
            assert isinstance(new.output["embeddings"], np.ndarray)
            np.testing.assert_array_equal(new.output["embeddings"], orig.output["embeddings"])


def test_save_without_outputs(bench_runtime, recording, tmp_path):
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config(retain_outputs=False))
    result = bench.run()
    assert result.models[0].output == {}
    path = result.save(tmp_path / "bench.obrian")
    loaded = BenchmarkResult.load(path)
    assert loaded.models[0].status == "ok"


def test_load_rejects_bad_files(tmp_path):
    bad = tmp_path / "bad.obrian"
    bad.write_text("not a zip")
    with pytest.raises(BenchmarkError):
        BenchmarkResult.load(bad)
    with pytest.raises(BenchmarkError):
        BenchmarkResult.load(tmp_path / "x.txt")
    # wrong format marker
    good = tmp_path / "other.obrian"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("benchmark.json", json.dumps({"format": "nope"}))
    with pytest.raises(BenchmarkError):
        BenchmarkResult.load(good)


def test_partial_result_saveable(bench_runtime, recording, tmp_path):
    bench = Benchmark(bench_runtime, recording, ["fake-fail", "fake-a"], _config())
    result = bench.run()
    path = result.save(tmp_path / "partial.obrian")
    loaded = BenchmarkResult.load(path)
    assert loaded.status == "partial"
    assert loaded.models[0].error_type == "ModelExecutionError"
    assert loaded.models[1].status == "ok"


# -- summary -------------------------------------------------------------------------


def test_summary_rows(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "fake-meg"], _config())
    result = bench.run()
    rows = result.summary()
    assert len(rows) == 2
    assert rows[0]["model"] == "fake-a" and rows[0]["status"] == "ok"
    assert rows[1]["status"] == "skipped"
    d = result.to_dict()
    assert d["format"] == "obrian-benchmark"
    assert d["environment"]["python_version"]


def test_recording_fingerprint_stable(recording):
    fp1 = recording_fingerprint(recording)
    fp2 = recording_fingerprint(recording)
    assert fp1 == fp2 and len(fp1) == 16
    other = BrainRecording(
        data=np.zeros((4, 400), dtype="float32"),
        modality="eeg",
        sampling_rate=200.0,
    )
    assert recording_fingerprint(other) != fp1


# -- visualisation (requires matplotlib — skip cleanly otherwise) ------------------------


@pytest.mark.parametrize("meth", ["plot_latency", "plot_memory", "plot_output_dimensions"])
def test_plots_return_figures(bench_runtime, recording, meth):
    plt = pytest.importorskip("matplotlib.pyplot")
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config())
    result = bench.run()
    fig = getattr(result, meth)()
    assert fig is not None
    plt.close(fig)


def test_export_figures_169(bench_runtime, recording, tmp_path):
    pytest.importorskip("matplotlib.pyplot")
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config())
    result = bench.run()
    paths = result.export_figures(tmp_path / "figs")
    names = {p.name for p in paths}
    assert "benchmark_latency.png" in names
    assert "benchmark_latency.svg" in names
    assert "benchmark_memory.png" in names
    assert "benchmark_output_dimensions.svg" in names
    # 16:9 canvas: figsize (16, 9) → PNG pixel ratio 16:9
    import matplotlib.image as mpimg

    img = mpimg.imread(tmp_path / "figs" / "benchmark_latency.png")
    h, w = img.shape[:2]
    assert abs(w / h - 16 / 9) < 0.05


def test_plot_embeddings_requires_rows(bench_runtime, recording):
    pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("sklearn")
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config())
    result = bench.run()
    with pytest.raises(BenchmarkError, match="≥3 rows|3 rows"):
        result.plot_embeddings()


# -- additional branch coverage ------------------------------------------------------


def test_as_recording_errors(bench_runtime):
    from obrian.benchmark.runner import Benchmark as B

    with pytest.raises(BenchmarkError, match="Could not load recording"):
        B(bench_runtime, "/nonexistent/file.xyz", ["fake-a"])
    with pytest.raises(BenchmarkError, match="Unsupported benchmark input"):
        B(bench_runtime, 123, ["fake-a"])


def test_validate_reports_missing_models(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "nope"], _config())
    problems = bench.validate()
    assert len(problems) == 1 and "nope" in problems[0]
    assert Benchmark(bench_runtime, recording, ["fake-a"], _config()).validate() == []


def test_requires_preprocessing_skipped(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-pp"], _config())
    result = bench.run()
    m = result.models[0]
    assert m.compatibility_status == "requires_preprocessing"
    assert m.status == "skipped"
    assert "sampling" in m.skip_reason.lower() or "preprocessing" in m.skip_reason


def test_measure_latency_and_load_time_disabled(bench_runtime, recording):
    bench = Benchmark(
        bench_runtime,
        recording,
        ["fake-a"],
        _config(measure_latency=False, measure_load_time=False),
    )
    result = bench.run()
    m = result.models[0]
    assert m.status == "ok"
    assert m.latency.count == 0 and m.latency.median is None
    assert m.load_seconds is None
    assert m.output_info["shape"] == [2, 8]


def test_measure_memory_enabled(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a"], _config(measure_memory=True))
    result = bench.run()
    m = result.models[0]
    assert m.memory.method != "not measured"
    # value may be None on platforms without psutil/resource — never zero-filled
    assert m.memory.to_dict()["available"] == (m.memory.value_bytes is not None)


def test_unload_failure_recorded_as_warning(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-ul"], _config())
    result = bench.run()
    m = result.models[0]
    assert m.status == "ok"
    assert any("unload failed" in w for w in m.warnings)


def test_plain_array_output(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-plain"], _config())
    result = bench.run()
    m = result.models[0]
    assert m.status == "ok"
    assert m.output_info["category"] == "other"
    assert m.output["value"].shape == (2, 4)


def test_inference_params_forwarded(bench_runtime, recording):
    bench = Benchmark(
        bench_runtime,
        recording,
        ["fake-a"],
        _config(inference_params={"foo": "bar"}),
    )
    result = bench.run()
    m = result.models[0]
    assert m.inference_params == {"foo": "bar"}
    assert m.provenance["inference_params"] == {"foo": "bar"}


def test_cancel_mid_run(bench_runtime, recording):
    bench = Benchmark(bench_runtime, recording, ["fake-a", "fake-b"], _config(measured_runs=1))
    orig_load = bench_runtime.load

    def load_then_cancel(model_id, device="auto"):
        handle = orig_load(model_id, device=device)
        bench.cancel()
        return handle

    bench_runtime.load = load_then_cancel
    try:
        result = bench.run()
    finally:
        bench_runtime.load = orig_load
    assert result.status == "cancelled"
    assert result.models[0].status == "cancelled"
    assert result.models[1].status == "cancelled"


# -- measurements extras --------------------------------------------------------------


def test_time_call_and_sync():
    from obrian.benchmark.measurements import _sync, time_call

    out, dt = time_call(lambda: 42, device="cpu")
    assert out == 42 and dt >= 0
    _sync("cpu")  # no-op without cuda
    _sync("cuda")  # no-op when torch/cuda absent or unavailable


def test_process_memory_bytes():
    from obrian.benchmark.measurements import process_memory_bytes

    value, method = process_memory_bytes()
    assert method
    assert value is None or value > 0


def test_environment_info():
    from obrian.benchmark.measurements import environment_info

    env = environment_info()
    for key in ("python_version", "platform", "obrian_version", "numpy_version"):
        assert key in env


def test_progress_emit():
    from obrian.benchmark.measurements import Progress

    p = Progress()
    p.model = "m"
    p.emit("load", seconds=1.0)
    assert p.events == [{"phase": "load", "model": "m", "seconds": 1.0}]


# -- visualisation extras ---------------------------------------------------------------


def test_plots_empty_result():
    plt = pytest.importorskip("matplotlib.pyplot")
    bench_result = BenchmarkResult(
        experiment_id="x",
        started_at="t",
        finished_at="t",
        config={},
        recording={"modality": "eeg"},
        recording_fingerprint="f",
        models=[],
        environment={},
    )
    for meth in ("plot_latency", "plot_memory", "plot_output_dimensions"):
        fig = getattr(bench_result, meth)()
        plt.close(fig)


def test_embeddings_pca_and_export(bench_runtime, recording, tmp_path):
    pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("sklearn")
    bench = Benchmark(bench_runtime, recording, ["fake-emb"], _config())
    result = bench.run()
    fig = result.plot_embeddings(method="pca")
    import matplotlib.pyplot as plt

    plt.close(fig)
    paths = result.export_figures(tmp_path / "figs2", formats=("png",))
    assert any("embeddings_pca" in p.name for p in paths)


def test_plot_embeddings_bad_method(bench_runtime, recording):
    pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("sklearn")
    bench = Benchmark(bench_runtime, recording, ["fake-emb"], _config())
    result = bench.run()
    with pytest.raises(BenchmarkError, match="Unknown embedding method"):
        result.plot_embeddings(method="tsne")


def test_embedding_array_helper():
    from obrian.benchmark.results import BenchmarkModelResult
    from obrian.benchmark.visualization import _embedding_array

    m = BenchmarkModelResult(
        model="x",
        output={"embeddings": np.zeros((2, 3, 4), dtype="float32")},
    )
    arr = _embedding_array(m)
    assert arr.shape == (2, 12)  # ndim>2 flattened
    m2 = BenchmarkModelResult(model="y", output={"other": np.zeros(3)})
    assert _embedding_array(m2) is None
