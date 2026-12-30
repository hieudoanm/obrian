"""SDK v0.2 tests: BrainRecording API, BrainResult, batch, dataset,
pipeline, comparator, runtime lifecycle, remote client."""

import json
import sys
import types

import numpy as np
import pytest

import obrian
from obrian.core.exceptions import (
    NotLoadedError,
    RecordingValidationError,
    RemoteAPIError,
    RemoteConnectionError,
    ValidationError,
)
from obrian.core.result import BatchResult, BrainResult
from obrian.core.runtime import BrainRuntime
from obrian.data.dataset import BrainDataset
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter


class FakeAdapter(BaseModelAdapter):
    def __init__(self, model_dir=None):
        self.loaded = False

    def load(self, device="auto"):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def validate_input(self, data, modality=None):
        pass

    def encode(self, data, **kwargs):
        return {
            "embeddings": np.zeros((1, 4)),
            "shape": [1, 4],
            "dtype": "float32",
            "device": "cpu",
            "preprocessing": {},
        }

    def get_info(self):
        return {"id": "fake-model"}


class FlakyAdapter(FakeAdapter):
    def encode(self, data, **kwargs):
        if getattr(data, "metadata", {}).get("boom"):
            raise RuntimeError("adapter exploded")
        return super().encode(data, **kwargs)


@pytest.fixture()
def fake_runtime(config, tmp_path):
    mod = types.ModuleType("fake_adapter_mod")
    mod.FakeAdapter = FakeAdapter
    mod.FlakyAdapter = FlakyAdapter
    sys.modules["fake_adapter_mod"] = mod

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "fake.yaml").write_text(
        """
id: fake-model
name: Fake Model
modalities: [eeg, fnirs]
capabilities: [encode]
adapter:
  module: fake_adapter_mod
  class: FakeAdapter
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/repo
supported_devices: [cpu]
"""
    )
    (manifest_dir / "flaky.yaml").write_text(
        """
id: flaky-model
name: Flaky Model
modalities: [eeg]
capabilities: [encode]
adapter:
  module: fake_adapter_mod
  class: FlakyAdapter
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/repo2
supported_devices: [cpu]
"""
    )
    from obrian.core.registry import Registry

    class FakeRegistry(Registry):
        def __init__(self):
            super().__init__(extra_dirs=[manifest_dir])

    rt = BrainRuntime(config)
    rt.manager.registry = FakeRegistry()
    (config.models_dir / "fake-model").mkdir(parents=True, exist_ok=True)
    (config.models_dir / "flaky-model").mkdir(parents=True, exist_ok=True)
    return rt


def _rec(n_ch=4, n_times=100, sr=200.0, **kw):
    return BrainRecording.from_array(
        np.random.randn(n_ch, n_times).astype("float32"),
        modality="eeg",
        sampling_rate=sr,
        channel_names=[f"C{i}" for i in range(n_ch)],
        **kw,
    )


# -- BrainRecording constructors ------------------------------------------------


def test_from_array_basic():
    rec = _rec()
    assert rec.n_channels == 4
    assert rec.n_samples == 100
    assert rec.duration == pytest.approx(0.5)
    assert rec.source_format == "numpy"
    assert rec.channel_names == ["C0", "C1", "C2", "C3"]


def test_from_array_rejects_bad_inputs():
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(np.zeros(10), modality="eeg", sampling_rate=100)
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(np.zeros((2, 10)), modality="eeg", sampling_rate=0)
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(np.zeros((2, 10)), modality="eeg", sampling_rate=-1)
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(np.zeros((2, 10)), modality="eeg", sampling_rate=float("nan"))
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(np.zeros((2, 10)), modality="not-a-modality", sampling_rate=100)
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(
            np.zeros((2, 10)),
            modality="eeg",
            sampling_rate=100,
            channel_names=["only-one"],
        )
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array("not an array", modality="eeg", sampling_rate=100)


def test_from_array_3d():
    rec = BrainRecording.from_array(np.zeros((5, 4, 100)), modality="eeg", sampling_rate=100)
    assert rec.n_channels == 4
    assert rec.n_samples == 100


def test_from_file_delegates(tmp_path):
    arr = np.random.randn(3, 50).astype("float32")
    p = tmp_path / "r.npy"
    np.save(p, arr)
    (tmp_path / "r.npy.json").write_text(
        json.dumps({"sampling_rate": 128, "modality": "eeg", "subject": "s1"})
    )
    rec = BrainRecording.from_file(p)
    assert rec.source_path == p
    assert rec.sampling_rate == 128


def test_from_mne(tmp_path):
    mne = pytest.importorskip("mne")
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256, "eeg")
    raw = mne.io.RawArray(np.random.randn(4, 2560), info)
    rec = BrainRecording.from_mne(raw)
    assert rec.modality == "eeg"
    assert rec.sampling_rate == 256
    assert rec.n_channels == 4
    assert rec.n_samples == 2560
    assert rec.data.shape == (4, 2560)
    assert rec.channel_types == ["eeg"] * 4
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_mne(raw, modality="meg")
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_mne("not raw")


def test_info_and_validate():
    rec = _rec()
    info = rec.info()
    assert info["modality"] == "eeg"
    assert info["n_channels"] == 4
    assert info["sampling_rate"] == 200.0
    assert rec.validate() is rec
    bad = BrainRecording(data=np.zeros((2, 10)), modality="eeg", channel_types=["eeg"])
    with pytest.raises(RecordingValidationError):
        bad.validate()


# -- transformations ------------------------------------------------------------


def test_transformations_return_new_and_record_ops():
    rec = _rec(n_ch=4, n_times=200, sr=200.0)
    sub = rec.select_channels(["C1", "C3"])
    assert sub.n_channels == 2
    assert sub.channel_names == ["C1", "C3"]
    assert sub.data.shape == (2, 200)
    assert rec.data.shape == (4, 200)  # original untouched
    assert sub.metadata["operations"][-1]["op"] == "select_channels"

    cropped = sub.crop(start=0.5, stop=1.0)
    assert cropped.n_samples == 100
    assert cropped.metadata["operations"][-1]["op"] == "crop"

    rs = cropped.resample(100.0)
    assert rs.sampling_rate == 100.0
    assert rs.n_samples == 50
    op = rs.metadata["operations"][-1]
    assert {k: op[k] for k in ("op", "from_hz", "to_hz")} == {
        "op": "resample",
        "from_hz": 200.0,
        "to_hz": 100.0,
    }
    # history entries carry timestamp, shapes, rates and obrian version
    assert op["recorded_at"] and op["obrian_version"] == obrian.__version__
    assert op["input_shape"] == [2, 100] and op["output_shape"] == [2, 50]
    assert op["input_sampling_rate"] == 200.0 and op["output_sampling_rate"] == 100.0
    # chained ops accumulate
    assert len(rs.metadata["operations"]) == 3


def test_transform_errors():
    rec = _rec()
    with pytest.raises(RecordingValidationError):
        rec.select_channels(["NOPE"])
    with pytest.raises(RecordingValidationError):
        rec.crop(start=5.0, stop=1.0)
    path_rec = BrainRecording(data="/tmp/x.fif", modality="eeg", sampling_rate=100)
    with pytest.raises(RecordingValidationError, match="array-backed"):
        path_rec.crop(0, 1)
    no_sr = BrainRecording.from_array(
        np.zeros((2, 10)), modality="eeg", sampling_rate=100
    ).model_copy(update={"sampling_rate": None})
    with pytest.raises(RecordingValidationError, match="sampling_rate"):
        no_sr.resample(50)


# -- BrainResult -----------------------------------------------------------------


def test_result_mapping_compat(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    result = handle.encode(_rec())
    assert isinstance(result, BrainResult)
    assert result["output"]["shape"] == [1, 4]
    assert result["task"] == "encode"
    assert result.get("provenance")["model_id"] == "fake-model"
    assert dict(result)["model"] == "fake-model"
    assert "output" in result
    # typed accessors
    assert result.model == "fake-model"
    assert result.embeddings is not None
    assert result.tokens is None
    assert result.output_shape == [1, 4]
    assert result.output_dtype == "float32"
    assert result.duration_seconds is not None


def test_result_export(fake_runtime, tmp_path):
    handle = fake_runtime.load("fake-model", device="cpu")
    result = handle.encode(_rec())
    npz = result.save(tmp_path / "out.npz")
    assert npz.suffix == ".npz"
    loaded = np.load(npz)
    assert loaded["embeddings"].shape == (1, 4)
    meta = result.save_metadata(tmp_path / "prov.json")
    payload = json.loads(meta.read_text())
    assert payload["model_id"] == "fake-model"
    js = result.to_json()
    assert "fake-model" in js
    d = result.to_dict()
    assert d["output"]["shape"] == [1, 4]


def test_result_save_no_arrays(tmp_path):
    result = BrainResult(
        model="m",
        model_version="1",
        task="encode",
        output={"note": "no arrays"},
        metadata={},
        provenance=None,
    )
    from obrian.core.exceptions import ResultSerializationError

    with pytest.raises(ResultSerializationError):
        result.save(tmp_path / "x.npz")
    meta = result.save_metadata(tmp_path / "m.json")
    assert json.loads(meta.read_text()) == {"metadata": {}}


# -- encode_batch -----------------------------------------------------------------


def test_encode_batch_order_and_progress(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    recs = [_rec(n_ch=2), _rec(n_ch=3), _rec(n_ch=4)]
    seen = []
    batch = handle.encode_batch(recs, on_progress=lambda c, t, r: seen.append((c, t)))
    assert isinstance(batch, BatchResult)
    assert batch.total == 3 and batch.succeeded == 3 and batch.failed == 0
    assert [r.output_shape for r in batch.results] == [[1, 4]] * 3
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert batch.duration_seconds >= 0


def test_encode_batch_continue_on_error(fake_runtime):
    handle = fake_runtime.load("flaky-model", device="cpu")
    good = _rec()
    bad = _rec().model_copy(update={"metadata": {"boom": True}})
    from obrian.core.exceptions import ModelExecutionError

    with pytest.raises(ModelExecutionError):
        handle.encode_batch([good, bad])
    batch = handle.encode_batch([good, bad, good], continue_on_error=True)
    assert batch.succeeded == 2 and batch.failed == 1
    assert batch.results[0] is not None and batch.results[1] is None
    assert batch.failures[0].index == 1
    assert batch.failures[0].error_type == "ModelExecutionError"
    assert "adapter exploded" in batch.failures[0].message


def test_encode_batch_empty(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    batch = handle.encode_batch([])
    assert batch.total == 0 and batch.results == []


# -- ModelHandle / BrainRuntime lifecycle -----------------------------------------


def test_context_manager_unloads(fake_runtime):
    with fake_runtime.load("fake-model", device="cpu") as handle:
        assert handle.is_loaded
        assert "fake-model" in fake_runtime.loaded_ids()
    assert "fake-model" not in fake_runtime.loaded_ids()
    assert not handle.adapter.loaded


def test_context_manager_keeps_model_on_exception(fake_runtime):
    with pytest.raises(RuntimeError):
        with fake_runtime.load("fake-model", device="cpu"):
            raise RuntimeError("boom")
    assert "fake-model" not in fake_runtime.loaded_ids()


def test_nested_contexts(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    with handle:
        with handle:
            pass
        assert "fake-model" in fake_runtime.loaded_ids()  # outer still holds
    assert "fake-model" not in fake_runtime.loaded_ids()


def test_runtime_close_and_context(fake_runtime):
    fake_runtime.load("fake-model", device="cpu")
    fake_runtime.load("flaky-model", device="cpu")
    fake_runtime.close()
    assert fake_runtime.loaded_ids() == []
    fake_runtime.load("fake-model", device="cpu")
    with fake_runtime:
        assert "fake-model" in fake_runtime.loaded_ids()
    assert fake_runtime.loaded_ids() == []


def test_get_loaded_and_unload_errors(fake_runtime):
    with pytest.raises(NotLoadedError):
        fake_runtime.get_loaded("fake-model")
    with pytest.raises(NotLoadedError):
        fake_runtime.unload("fake-model")


# -- BrainDataset -------------------------------------------------------------------


def test_dataset_from_directory(tmp_path):
    for i in range(3):
        np.save(tmp_path / f"sub-{i:02d}.npy", np.zeros((2, 50), dtype="float32"))
        (tmp_path / f"sub-{i:02d}.npy.json").write_text(
            json.dumps({"sampling_rate": 100, "subject": f"sub-{i:02d}"})
        )
    (tmp_path / "notes.txt").write_text("x")
    ds = BrainDataset.from_directory(tmp_path)
    assert len(ds) == 3
    assert ds.metadata["n_recordings"] == 3
    assert ds.metadata["subjects"] == ["sub-00", "sub-01", "sub-02"]
    rec = ds[0]
    assert isinstance(rec, BrainRecording)
    assert rec.metadata["dataset"]["subject"] == "sub-00"
    assert rec.metadata["dataset"]["id"].endswith(".npy")
    # lazy: entries carry no array data until accessed
    assert all(e.modality == "eeg" for e in ds.entries)


def test_dataset_from_files_and_filter(tmp_path):
    paths = []
    for i, mod in enumerate(["eeg", "fnirs"]):
        p = tmp_path / f"r{i}.npy"
        np.save(p, np.zeros((2, 50), dtype="float32"))
        (tmp_path / f"r{i}.npy.json").write_text(
            json.dumps({"sampling_rate": 100, "modality": mod, "session": "ses-1"})
        )
        paths.append(p)
    ds = BrainDataset.from_files(paths, ids=["a", "b"])
    assert [e.recording_id for e in ds.entries] == ["a", "b"]
    eeg = ds.filter(modality="eeg")
    assert len(eeg) == 1
    ses = ds.filter(session="ses-1")
    assert len(ses) == 2
    assert len(ds.filter(modality="meg")) == 0
    with pytest.raises(ValidationError):
        BrainDataset.from_files([tmp_path / "missing.npy"])
    with pytest.raises(ValidationError):
        BrainDataset.from_files(paths, ids=["only-one"])
    with pytest.raises(ValidationError):
        BrainDataset.from_directory(tmp_path / "nope")


def test_dataset_validate_report(tmp_path):
    good = tmp_path / "g.npy"
    np.save(good, np.zeros((2, 50), dtype="float32"))
    bad = tmp_path / "b.npy"
    bad.write_bytes(b"not a numpy file")
    ds = BrainDataset.from_files([good, bad])
    report = ds.validate()
    assert report["total"] == 2 and report["ok"] == 1 and len(report["errors"]) == 1


# -- BrainPipeline ------------------------------------------------------------------


def test_pipeline_single_recording(fake_runtime, tmp_path):
    from obrian.pipeline import BrainPipeline

    pipe = BrainPipeline(fake_runtime, model="fake-model", device="cpu", output_dir=tmp_path)
    result = pipe.run(_rec())
    assert isinstance(result, BrainResult)
    assert (tmp_path / "fake-model.npz").is_file()
    assert (tmp_path / "fake-model.provenance.json").is_file()


def test_pipeline_file_input(fake_runtime, tmp_path):
    from obrian.pipeline import BrainPipeline

    arr = np.random.randn(2, 50).astype("float32")
    p = tmp_path / "rec.npy"
    np.save(p, arr)
    (tmp_path / "rec.npy.json").write_text(json.dumps({"sampling_rate": 100}))
    pipe = BrainPipeline(fake_runtime, model="fake-model", device="cpu")
    result = pipe.run(p)
    assert result.model == "fake-model"


def test_pipeline_dataset(fake_runtime, tmp_path):
    from obrian.pipeline import BrainPipeline

    for i in range(2):
        np.save(tmp_path / f"d{i}.npy", np.zeros((2, 50), dtype="float32"))
        (tmp_path / f"d{i}.npy.json").write_text(json.dumps({"sampling_rate": 100}))
    ds = BrainDataset.from_directory(tmp_path)
    out = tmp_path / "out"
    pipe = BrainPipeline(fake_runtime, model="fake-model", device="cpu", output_dir=out)
    batch = pipe.run(ds)
    assert isinstance(batch, BatchResult)
    assert batch.succeeded == 2
    assert (out / "d0.npy.npz").is_file() or (out / "d0.npz").is_file()
    saved = list(out.glob("*.npz"))
    assert len(saved) == 2


def test_pipeline_errors(fake_runtime):
    from obrian.core.exceptions import PipelineError
    from obrian.pipeline import BrainPipeline

    pipe = BrainPipeline(fake_runtime)
    with pytest.raises(PipelineError):
        pipe.run(_rec())  # no model configured
    with pytest.raises(PipelineError):
        pipe.run(object())
    empty = BrainDataset([])
    pipe2 = BrainPipeline(fake_runtime, model="fake-model", device="cpu")
    with pytest.raises(PipelineError):
        pipe2.run(empty)


# -- BrainComparator ------------------------------------------------------------------


def test_comparator_runs_models(fake_runtime):
    from obrian.compare import BrainComparator

    comp = BrainComparator(fake_runtime)
    result = comp.run(["fake-model", "flaky-model"], _rec(), device="cpu")
    assert len(result.runs) == 2
    assert result.succeeded[0].model == "fake-model"
    s = result.summary()
    assert s["n_models"] == 2 and s["n_succeeded"] == 2
    row = s["models"][0]
    assert row["output_shape"] == [1, 4]
    assert row["status"] == "ok"
    d = result.to_dict()
    assert d["recording"]["modality"] == "eeg"
    out = result.save(fake_runtime.config.models_dir.parent / "cmp")
    assert (out / "comparison.json").is_file()


def test_comparator_isolates_failures(fake_runtime):
    from obrian.compare import BrainComparator

    comp = BrainComparator(fake_runtime)
    result = comp.run(["fake-model", "no-such-model"], _rec(), device="cpu")
    assert result.runs[0].status == "ok"
    assert result.runs[1].status == "error"
    assert result.runs[1].error_type == "ModelNotFoundError"


def test_comparator_rejects_wrong_modality(fake_runtime):
    from obrian.compare import BrainComparator

    rec = _rec().model_copy(update={"modality": "meg"})
    # fake-model supports eeg+fnirs only
    result = BrainComparator(fake_runtime).run(["fake-model"], rec, device="cpu")
    assert result.runs[0].status == "error"


# -- remote client ----------------------------------------------------------------------


def test_client_response_checking():
    pytest.importorskip("httpx")
    import httpx

    from obrian.sdk.client import _check, _Endpoints

    resp = httpx.Response(
        500, json={"error": "boom", "request_id": "r1"}, request=httpx.Request("GET", "http://x")
    )
    with pytest.raises(RemoteAPIError) as ei:
        _check(resp)
    assert ei.value.status_code == 500
    assert ei.value.request_id == "r1"

    resp_ok = httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", "http://x"))
    assert _check(resp_ok).json()["status"] == "ok"

    method, path, _ = _Endpoints.encode("m", "/tmp/r.npy", "eeg", {"a": 1})
    assert method == "POST" and path == "/api/encode"


def test_client_connection_error():
    pytest.importorskip("httpx")
    from obrian.sdk.client import BrainClient

    # point at a closed port
    client = BrainClient("http://127.0.0.1:1", timeout=0.5)
    with pytest.raises(RemoteConnectionError):
        client.health()
    client.close()


def test_async_client():
    pytest.importorskip("httpx")
    import asyncio

    import httpx

    from obrian.sdk import AsyncBrainClient

    def handler(request):
        return httpx.Response(200, json={"status": "ok", "loaded": []})

    async def _run():
        client = AsyncBrainClient("http://test")
        client._client = httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        )
        assert (await client.health())["status"] == "ok"
        await client.close()

    asyncio.run(_run())


# -- coverage: result edge paths -------------------------------------------------


def test_result_tensor_output_and_fallbacks(fake_runtime):
    torch = pytest.importorskip("torch")
    result = BrainResult(
        model="m",
        model_version="1",
        task="encode",
        output={"embeddings": torch.arange(8, dtype=torch.float32).reshape(2, 4)},
        metadata={},
        provenance={"model_id": "m"},
    )
    assert result.output_shape == [2, 4]
    assert result.output_dtype == "torch.float32"
    assert result.embeddings is not None
    js = result.to_json()
    assert "__array__" in js
    out = result.save("/tmp/x.bin")  # suffix gets .npz appended
    assert out.name == "x.bin.npz"
    import numpy as np

    assert np.load(out)["embeddings"].shape == (2, 4)


def test_result_nonserializable_metadata():
    result = BrainResult(
        model="m",
        model_version="1",
        task="encode",
        output={},
        metadata={},
        provenance={"bad": object()},
    )
    from obrian.core.exceptions import ResultSerializationError

    with pytest.raises(ResultSerializationError):
        result.save_metadata("/tmp/p.json")


def test_batch_result_dict():
    batch = BatchResult(results=[], failures=[], duration_seconds=0.1)
    d = batch.to_dict()
    assert d["total"] == 0 and d["succeeded"] == 0 and d["failed"] == 0


# -- coverage: recording edge paths -------------------------------------------------


def test_from_array_channel_metadata_mismatch():
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(
            np.zeros((2, 10)),
            modality="eeg",
            sampling_rate=100,
            channel_types=["eeg"],
        )
    with pytest.raises(RecordingValidationError):
        BrainRecording.from_array(
            np.zeros((2, 10)),
            modality="eeg",
            sampling_rate=100,
            channel_units=["V"],
        )


def test_unknown_properties_are_none():
    rec = BrainRecording(data="/tmp/x.fif", modality="eeg")
    assert rec.n_channels is None
    assert rec.n_samples is None
    assert rec.duration is None
    info = rec.info()
    assert info["n_channels"] is None


def test_crop_edges_and_select_subset_guard():
    rec = _rec(n_ch=4, n_times=100, sr=100.0)
    # crop whole file
    whole = rec.crop(0, 1.0)
    assert whole.n_samples == 100
    # mismatched channel_types length is dropped, not crashed
    rec2 = rec.model_copy(update={"channel_types": ["eeg"]})
    sub = rec2.select_channels(["C0"])
    assert sub.channel_types == []


# -- coverage: dataset edge paths ---------------------------------------------------


def test_dataset_from_files_missing_and_pattern(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.zeros((2, 50), dtype="float32"))
    ds = BrainDataset.from_files([p])
    assert len(ds) == 1
    # from_directory with pattern
    (tmp_path / "b.edf").write_bytes(b"x")
    (tmp_path / "c.txt").write_text("x")
    ds2 = BrainDataset.from_directory(tmp_path, pattern="*.npy")
    assert len(ds2) == 1
    # recursive=False
    sub = tmp_path / "sub"
    sub.mkdir()
    np.save(sub / "d.npy", np.zeros((2, 50), dtype="float32"))
    flat = BrainDataset.from_directory(tmp_path, recursive=False)
    assert all("sub" not in e.path.parts[-2] for e in flat.entries)


def test_dataset_sidecar_invalid(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.zeros((2, 50), dtype="float32"))
    (tmp_path / "a.npy.json").write_text("{bad json")
    from obrian.core.exceptions import RecordingFormatError

    with pytest.raises(RecordingFormatError):
        BrainDataset.from_files([p])
    (tmp_path / "a.npy.json").write_text("[1,2]")
    with pytest.raises(RecordingFormatError):
        BrainDataset.from_files([p])


def test_dataset_validate_all_ok_and_iter(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.zeros((2, 50), dtype="float32"))
    (tmp_path / "a.npy.json").write_text(json.dumps({"sampling_rate": 100}))
    ds = BrainDataset.from_files([p])
    recs = list(ds)
    assert len(recs) == 1
    report = ds.validate()
    assert report["ok"] == 1 and report["errors"] == []
    sliced = ds[0:1]
    assert isinstance(sliced, list) and len(sliced) == 1


# -- coverage: pipeline error paths ---------------------------------------------------


def test_pipeline_bad_input_type(fake_runtime):
    from obrian.core.exceptions import PipelineError
    from obrian.pipeline import BrainPipeline

    pipe = BrainPipeline(fake_runtime, model="fake-model", device="cpu")
    with pytest.raises(PipelineError):
        pipe.run(12345)
    with pytest.raises(PipelineError):
        pipe.run("/nonexistent/file.xyz")


def test_pipeline_modality_mismatch(fake_runtime, tmp_path):
    from obrian.core.exceptions import PipelineError
    from obrian.pipeline import BrainPipeline

    np.save(tmp_path / "m.npy", np.zeros((2, 50), dtype="float32"))
    (tmp_path / "m.npy.json").write_text(json.dumps({"sampling_rate": 100, "modality": "fnirs"}))
    ds = BrainDataset.from_directory(tmp_path)
    # fnirs IS supported by fake-model; force mismatch via explicit modality
    with pytest.raises(PipelineError):
        BrainPipeline(fake_runtime, model="fake-model", device="cpu", modality="meg").run(ds)


# -- coverage: comparator paths ---------------------------------------------------------


def test_comparator_bad_inputs(fake_runtime):
    from obrian.compare import BrainComparator
    from obrian.core.exceptions import ComparatorError

    comp = BrainComparator(fake_runtime)
    with pytest.raises(ComparatorError):
        comp.run(["fake-model"], object())
    with pytest.raises(ComparatorError):
        comp.run(["fake-model"], "/nonexistent/x.xyz")


def test_comparator_save_with_failures(fake_runtime, tmp_path):
    from obrian.compare import BrainComparator

    result = BrainComparator(fake_runtime).run(
        ["fake-model", "no-such-model"], _rec(), device="cpu"
    )
    out = result.save(tmp_path / "cmp")
    payload = json.loads((out / "comparison.json").read_text())
    assert payload["runs"][1]["status"] == "error"
    assert (out / "fake-model.npz").is_file()
    assert (out / "fake-model.provenance.json").is_file()


# -- coverage: runtime + client paths ----------------------------------------------------


def test_handle_introspection(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    info = handle.info()
    assert info["id"] == "fake-model"
    assert info["is_loaded"] is True
    assert handle.capabilities() == ["encode"]
    assert handle.supported_modalities() == ["eeg", "fnirs"]
    assert handle.device_info().resolved == "cpu"
    assert handle.manifest.id == "fake-model"
    fake_runtime.unload("fake-model")
    assert handle.is_loaded is False


def test_encode_unsupported_capability(fake_runtime):
    from obrian.core.exceptions import UnsupportedCapabilityError

    handle = fake_runtime.load("fake-model", device="cpu")
    handle.manifest.capabilities = []
    with pytest.raises(UnsupportedCapabilityError):
        handle.encode(_rec())


def test_async_client_all_methods():
    pytest.importorskip("httpx")
    import asyncio

    import httpx

    from obrian.sdk import AsyncBrainClient

    def handler(request):
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.0.1"})
        if path == "/api/health":
            return httpx.Response(200, json={"status": "ok", "loaded": []})
        if path == "/api/models":
            return httpx.Response(200, json=[{"id": "m"}])
        if path.endswith("/load"):
            return httpx.Response(200, json={"model": "m", "device": "cpu"})
        if path.endswith("/unload"):
            return httpx.Response(200, json={"model": "m", "status": "unloaded"})
        if path == "/api/models/m":
            return httpx.Response(200, json={"id": "m"})
        if path == "/api/encode":
            return httpx.Response(200, json={"status": "completed"})
        return httpx.Response(404, json={"error": "nope"})

    async def _run():
        client = AsyncBrainClient("http://test", api_key="k")
        client._client = httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        )
        assert (await client.version())["version"] == "0.0.1"
        assert (await client.health())["status"] == "ok"
        assert (await client.list_models())[0]["id"] == "m"
        assert (await client.get_model("m"))["id"] == "m"
        assert (await client.load("m"))["device"] == "cpu"
        assert (await client.unload("m"))["status"] == "unloaded"
        assert (await client.encode("m", "/tmp/r.npy"))["status"] == "completed"
        from obrian.core.exceptions import RemoteAPIError

        with pytest.raises(RemoteAPIError):
            await client.get_model("missing")
        await client.close()

    asyncio.run(_run())


# -- regression: lifecycle ownership --------------------------------------------------


def test_handle_unload_updates_runtime_registry(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    handle.unload()
    assert fake_runtime.loaded_ids() == []
    assert not handle.adapter.loaded
    assert not handle.is_loaded
    with pytest.raises(NotLoadedError):
        fake_runtime.get_loaded("fake-model")
    # repeated unload is a no-op
    handle.unload()
    # a fresh load returns a new, live handle
    handle2 = fake_runtime.load("fake-model", device="cpu")
    assert handle2 is not handle and handle2.is_loaded


def test_runtime_unload_then_handle_unload(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    fake_runtime.unload("fake-model")
    handle.unload()  # already inactive — must not error or corrupt state
    assert fake_runtime.loaded_ids() == []


def test_handle_unload_inside_context_manager(fake_runtime):
    with fake_runtime.load("fake-model", device="cpu") as handle:
        handle.unload()
        assert "fake-model" not in fake_runtime.loaded_ids()
    # context exit must not crash or resurrect the model
    assert fake_runtime.loaded_ids() == []


def test_load_device_conflict(fake_runtime, monkeypatch):
    import obrian.core.runtime as runtime_mod

    handle = fake_runtime.load("fake-model", device="cpu")

    def fake_detect(device):
        return types.SimpleNamespace(resolved="tpu", requested=device, backend="tpu")

    monkeypatch.setattr(runtime_mod, "detect_device", fake_detect)
    with pytest.raises(ValidationError):
        fake_runtime.load("fake-model", device="tpu")

    def fake_detect_cpu(device):
        return types.SimpleNamespace(resolved="cpu", requested=device, backend="cpu")

    monkeypatch.setattr(runtime_mod, "detect_device", fake_detect_cpu)
    assert fake_runtime.load("fake-model", device="auto") is handle


# -- regression: encode_batch streams iterables ----------------------------------------


def test_encode_batch_generator_reports_unknown_total(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    gen = (_rec(n_ch=i + 1) for i in range(3))
    seen = []
    batch = handle.encode_batch(gen, on_progress=lambda c, t, r: seen.append((c, t)))
    assert batch.total == 3 and batch.succeeded == 3
    assert seen == [(1, None), (2, None), (3, None)]


def test_encode_batch_does_not_materialize(fake_runtime, monkeypatch):
    handle = fake_runtime.load("fake-model", device="cpu")
    loads = []

    def gen():
        for i in range(3):
            loads.append(i)
            yield _rec(n_ch=i + 1)

    batch = handle.encode_batch(gen(), continue_on_error=True)
    assert batch.succeeded == 3
    # generator was consumed lazily — all three produced, in order
    assert loads == [0, 1, 2]


# -- regression: dataset compound extensions ---------------------------------------------


def test_dataset_reports_compound_suffix_skipped(tmp_path):
    np.save(tmp_path / "a.npy", np.zeros((2, 50), dtype="float32"))
    (tmp_path / "vol.nii.gz").write_bytes(b"x")
    (tmp_path / "vol2.nii").write_bytes(b"x")
    (tmp_path / "series.dtseries.nii").write_bytes(b"x")
    (tmp_path / "surf.gii").write_bytes(b"x")
    ds = BrainDataset.from_directory(tmp_path)
    # NIfTI volumes and CIFTI dense series are supported now — scanned as
    # entries alongside the .npy; only the GIFTI surface stays skipped.
    assert len(ds) == 4
    assert sorted(ds.metadata["skipped"]) == ["surf.gii"]
    fmri_entries = [e for e in ds.entries if e.modality == "fmri"]
    assert len(fmri_entries) == 3


# -- regression: pipeline dataset laziness -------------------------------------------------


def test_pipeline_dataset_loads_lazily(fake_runtime, tmp_path, monkeypatch):
    """A corrupt file mid-dataset must not trigger eager loading of all files:
    inference of earlier recordings already happened when the failure hits."""
    for i in range(3):
        np.save(tmp_path / f"r{i}.npy", np.zeros((2, 50), dtype="float32"))
    ds = BrainDataset.from_directory(tmp_path)

    orig_load = BrainDataset._load
    load_calls = {"n": 0}

    def flaky_load(entry):
        load_calls["n"] += 1
        if load_calls["n"] == 2:
            raise RuntimeError("corrupt file")
        return orig_load(entry)

    encode_calls = {"n": 0}
    orig_encode = FakeAdapter.encode

    def counting_encode(self, data, **kwargs):
        encode_calls["n"] += 1
        return orig_encode(self, data, **kwargs)

    monkeypatch.setattr(BrainDataset, "_load", staticmethod(flaky_load))
    monkeypatch.setattr(FakeAdapter, "encode", counting_encode)

    from obrian.pipeline import BrainPipeline

    with pytest.raises(RuntimeError, match="corrupt file"):
        BrainPipeline(fake_runtime, model="fake-model", device="cpu").run(ds)
    # interleaved load→encode: one encode completed before the 2nd load failed.
    # Eager loading would have raised before any encode ran.
    assert load_calls["n"] == 2
    assert encode_calls["n"] == 1


# -- regression: client invalid JSON --------------------------------------------------------


def test_client_invalid_json_raises_remote_api_error():
    pytest.importorskip("httpx")
    import httpx

    from obrian.sdk import BrainClient

    def handler(request):
        return httpx.Response(200, content=b"this is not json")

    client = BrainClient("http://test")
    client._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    with pytest.raises(RemoteAPIError):
        client.version()


def test_encode_after_unload_raises(fake_runtime):
    handle = fake_runtime.load("fake-model", device="cpu")
    handle.unload()
    with pytest.raises(NotLoadedError):
        handle.encode(_rec())
    with pytest.raises(NotLoadedError):
        handle.encode_batch([_rec()])
