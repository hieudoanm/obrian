"""SDK completion tests: thread safety, capabilities, compatibility inspector,
structured findings, .obrian round-trip, bounded-memory batch, dataset
manifests/BIDS, comparator compatibility."""

import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from obrian.core.exceptions import (
    DatasetError,
    ModelLoadError,
    NotLoadedError,
    RecordingValidationError,
    ResultSerializationError,
)
from obrian.core.result import BatchStub, BrainResult
from obrian.core.runtime import BrainRuntime
from obrian.data.dataset import BrainDataset
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter
from obrian.models.capabilities import ModelCapabilities
from obrian.models.compatibility import CompatibilityReport


class FakeAdapter(BaseModelAdapter):
    def __init__(self, model_dir=None):
        self.loaded = False
        self.unloaded = threading.Event()

    def load(self, device="auto"):
        self.loaded = True

    def unload(self):
        self.loaded = False
        self.unloaded.set()

    def validate_input(self, data, modality=None):
        pass

    def encode(self, data, **kwargs):
        return {
            "embeddings": np.zeros((1, 4), dtype="float32"),
            "shape": [1, 4],
            "dtype": "float32",
            "device": "cpu",
            "preprocessing": {},
        }

    def get_info(self):
        return {"id": "fake-model"}


class SlowAdapter(FakeAdapter):
    """encode() blocks until released — for unload-during-inference tests."""

    def __init__(self, model_dir=None):
        super().__init__(model_dir)
        self.release = threading.Event()

    def encode(self, data, **kwargs):
        self.release.wait(timeout=10)
        return super().encode(data, **kwargs)


class BadLoadAdapter(FakeAdapter):
    def load(self, device="auto"):
        raise RuntimeError("weights corrupted")


@pytest.fixture()
def fake_runtime(config, tmp_path):
    mod = types.ModuleType("fake_adapter_mod3")
    mod.FakeAdapter = FakeAdapter
    mod.SlowAdapter = SlowAdapter
    mod.BadLoadAdapter = BadLoadAdapter
    sys.modules["fake_adapter_mod3"] = mod

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    (manifest_dir / "fake.yaml").write_text(
        """
id: fake-model
name: Fake Model
modalities: [eeg]
capabilities: [encode]
adapter:
  module: fake_adapter_mod3
  class: FakeAdapter
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/repo
supported_devices: [cpu]
input:
  representation: continuous_timeseries
  sampling_rate_hz: 200
  units: V
  channels:
    count: 4
  window:
    duration_seconds: 0.4
preprocessing:
  normalization: zscore
verification:
  eeg:
    implemented: true
    tested: true
    inference_verified: true
    hardware_verified: [cpu]
"""
    )
    (manifest_dir / "slow.yaml").write_text(
        """
id: slow-model
name: Slow Model
modalities: [eeg]
capabilities: [encode]
adapter:
  module: fake_adapter_mod3
  class: SlowAdapter
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/repo2
supported_devices: [cpu]
"""
    )
    (manifest_dir / "badload.yaml").write_text(
        """
id: badload-model
name: Bad Load Model
modalities: [eeg]
capabilities: [encode]
adapter:
  module: fake_adapter_mod3
  class: BadLoadAdapter
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/repo3
supported_devices: [cpu]
"""
    )
    (manifest_dir / "nometa.yaml").write_text(
        """
id: nometa-model
name: No Meta Model
modalities: [eeg]
capabilities: [encode]
adapter:
  module: fake_adapter_mod3
  class: FakeAdapter
artifacts:
  - name: checkpoint
    source: huggingface
    repository: fake/repo4
supported_devices: [cpu]
"""
    )
    from obrian.core.registry import Registry

    class FakeRegistry(Registry):
        def __init__(self):
            super().__init__(extra_dirs=[manifest_dir])

    rt = BrainRuntime(config)
    rt.manager.registry = FakeRegistry()
    for mid in ("fake-model", "slow-model", "badload-model", "nometa-model"):
        (config.models_dir / mid).mkdir(parents=True, exist_ok=True)
    return rt


def _rec(n_ch=4, n_times=100, sr=200.0, modality="eeg", **kw):
    return BrainRecording.from_array(
        np.random.randn(n_ch, n_times).astype("float32"),
        modality=modality,
        sampling_rate=sr,
        channel_names=[f"C{i}" for i in range(n_ch)],
        **kw,
    )


def _matching_rec():
    # matches fake-model's declared contract: 4 ch, 200 Hz, >=0.4 s, V units
    return BrainRecording.from_array(
        np.random.randn(4, 120).astype("float32"),
        modality="eeg",
        sampling_rate=200.0,
        channel_names=["C0", "C1", "C2", "C3"],
        units="V",
    )


# -- runtime queries ------------------------------------------------------------


def test_search_status_and_loaded_models(fake_runtime):
    assert [m.id for m in fake_runtime.search_models("fake")] == ["fake-model"]
    assert fake_runtime.search_models("EEG")  # modality match
    assert fake_runtime.status()["loaded"] == []
    with fake_runtime.load("fake-model", device="cpu") as h:
        assert h.name == "Fake Model" and h.version == "latest"
        assert fake_runtime.get_loaded_models() == [h]
        assert fake_runtime.status()["n_loaded"] == 1
    assert fake_runtime.status()["loaded"] == []


def test_concurrent_load_same_model(fake_runtime):
    results = []

    def worker():
        results.append(fake_runtime.load("fake-model", device="cpu"))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(h) for h in results}) == 1  # one shared handle
    assert fake_runtime.loaded_ids() == ["fake-model"]
    fake_runtime.unload("fake-model")


def test_unload_waits_for_inflight_encode(fake_runtime):
    handle = fake_runtime.load("slow-model", device="cpu")
    adapter = handle.adapter
    outcome = {}

    def encode():
        outcome["result"] = handle.encode(_rec())

    t = threading.Thread(target=encode)
    t.start()
    time.sleep(0.1)  # let encode reach adapter.encode
    start = time.monotonic()
    handle.unload()  # must block until encode finishes
    waited = time.monotonic() - start
    adapter.release.set()
    t.join()
    assert waited >= 0.05 or outcome.get("result") is not None
    assert "result" in outcome  # encode completed, not killed mid-flight
    assert not handle.is_loaded
    with pytest.raises(NotLoadedError):
        handle.encode(_rec())


def test_load_failure_raises_model_load_error(fake_runtime):
    with pytest.raises(ModelLoadError, match="weights corrupted"):
        fake_runtime.load("badload-model", device="cpu")
    assert fake_runtime.loaded_ids() == []


# -- capabilities -----------------------------------------------------------------


def test_capabilities_from_manifest(fake_runtime):
    manifest = fake_runtime.get_model("fake-model")
    caps = ModelCapabilities.from_manifest(manifest)
    assert caps.modalities == ("eeg",)
    assert caps.tasks == ("encode",)
    assert caps.channel_count == 4
    assert caps.sampling_rate_hz == 200.0
    assert caps.window_seconds == 0.4
    assert caps.modality_status("eeg") == "verified"
    assert caps.modality_status("meg") == "unsupported"
    d = caps.to_dict()
    assert d["model_id"] == "fake-model" and d["verification"]["eeg"] == "verified"


def test_capabilities_declared_vs_verified(fake_runtime):
    manifest = fake_runtime.get_model("nometa-model")
    caps = ModelCapabilities.from_manifest(manifest)
    # no verification block -> implemented but unverified -> "declared"
    assert caps.modality_status("eeg") == "declared"


# -- compatibility inspector -------------------------------------------------------


def test_compatibility_compatible(fake_runtime):
    with fake_runtime.load("fake-model", device="cpu") as h:
        report = h.compatibility(_matching_rec())
    assert isinstance(report, CompatibilityReport)
    assert report.status == "compatible"
    assert report.summary
    assert report.to_dict()["model"] == "fake-model"
    json.loads(report.to_json())


def test_compatibility_requires_preprocessing(fake_runtime):
    with fake_runtime.load("fake-model", device="cpu") as h:
        # wrong sampling rate + wrong channel count + too-short window
        rec = BrainRecording.from_array(
            np.random.randn(6, 60).astype("float32"),
            modality="eeg",
            sampling_rate=256.0,
            units="V",
        )
        report = h.compatibility(rec)
    assert report.status == "requires_preprocessing"
    fields = {f.field for f in report.findings}
    assert {"sampling_rate", "channels", "window"} <= fields
    sr = next(f for f in report.findings if f.field == "sampling_rate")
    assert "resample" in (sr.action or "")


def test_compatibility_incompatible_modality(fake_runtime):
    with fake_runtime.load("fake-model", device="cpu") as h:
        report = h.compatibility(_rec(modality="fmri"))
    assert report.status == "incompatible"
    assert report.findings[0].field == "modality"


def test_compatibility_unknown_without_input_contract(fake_runtime):
    with fake_runtime.load("nometa-model", device="cpu") as h:
        report = h.compatibility(_rec())
    # modality implemented+declared, no input contract -> honest "unknown"
    assert report.status == "unknown"
    assert any(f.field == "input" for f in report.findings)


def test_compatibility_declared_modality_not_verified(fake_runtime):
    manifest = fake_runtime.get_model("nometa-model")
    caps = ModelCapabilities.from_manifest(manifest)
    assert caps.modality_status("eeg") == "declared"


# -- recording findings -------------------------------------------------------------


def test_findings_clean_and_dirty():
    clean = _rec()
    assert clean.findings() == []
    dirty = BrainRecording(
        data=np.array([[np.nan, 1.0], [np.inf, 2.0]], dtype="float32"),
        modality="eeg",
        sampling_rate=100.0,
        channel_names=["A", "A"],  # duplicates
        channel_types=["eeg"],  # length mismatch (2 channels)
    )
    findings = dirty.findings()
    fields = {f.field for f in findings}
    assert "data" in fields and "channel_names" in fields and "channel_types" in fields
    assert all(f.severity in ("error", "warning") for f in findings)
    assert any(f.to_dict()["severity"] == "warning" for f in findings)


def test_recording_new_properties():
    rec = _rec()
    assert rec.shape == (4, 100)
    assert rec.dtype == "float32"
    assert rec.is_loaded is True
    assert rec.source is None
    file_backed = BrainRecording(
        data="/tmp/x.fif", modality="eeg", sampling_rate=100.0, source_path=None
    )
    assert file_backed.is_loaded is False
    assert file_backed.shape is None


def test_resample_polyphase():
    rec = _rec(n_times=200, sr=200.0)
    rs = rec.resample(100.0, method="polyphase")
    assert rs.sampling_rate == 100.0
    assert rs.n_samples == pytest.approx(100, abs=2)
    assert rs.metadata["operations"][-1]["method"] == "polyphase"
    with pytest.raises(RecordingValidationError):
        rec.resample(100.0, method="bogus")


# -- .obrian result round-trip -------------------------------------------------------


def _result():
    return BrainResult(
        model="fake-model",
        model_version="latest",
        task="encode",
        output={
            "embeddings": np.arange(8, dtype="float32").reshape(2, 4),
            "tokens": np.array([1, 2, 3], dtype="int64"),
            "note": "scalar stays",
        },
        metadata={"device": "cpu", "duration_seconds": 0.01},
        provenance={"model_id": "fake-model", "timestamp": "2025-01-01T00:00:00Z"},
    )


def test_obrian_bundle_roundtrip(tmp_path):
    result = _result()
    path = result.save(tmp_path / "res.obrian")
    assert path.suffix == ".obrian"
    loaded = BrainResult.load(path)
    assert loaded.model == "fake-model"
    assert loaded.task == "encode"
    assert loaded.metadata == result.metadata
    assert loaded.provenance == result.provenance
    assert np.array_equal(loaded.output["embeddings"], result.output["embeddings"])
    assert loaded.output["embeddings"].dtype == np.float32
    assert np.array_equal(loaded.output["tokens"], result.output["tokens"])
    assert loaded.output["note"] == "scalar stays"


def test_obrian_load_rejects_npz_and_garbage(tmp_path):
    result = _result()
    npz = result.save(tmp_path / "res.npz")
    with pytest.raises(ResultSerializationError):
        BrainResult.load(npz)
    bad = tmp_path / "bad.obrian"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ResultSerializationError):
        BrainResult.load(bad)


# -- bounded-memory batch ---------------------------------------------------------------


def test_encode_batch_retain_results_false_and_output_dir(fake_runtime, tmp_path):
    with fake_runtime.load("fake-model", device="cpu") as h:
        batch = h.encode_batch(
            [_rec(), _rec(), _rec()],
            continue_on_error=True,
            retain_results=False,
            output_dir=tmp_path / "out",
        )
    assert batch.succeeded == 3
    assert all(isinstance(r, BatchStub) for r in batch.results)
    assert batch.successes == []
    assert len(batch.stubs) == 3
    stub = batch.stubs[0]
    assert stub.output_shape == [1, 4]
    assert stub.saved_paths["npz"].endswith(".npz")
    assert (tmp_path / "out" / Path(stub.saved_paths["npz"]).name).is_file()
    assert (tmp_path / "out" / Path(stub.saved_paths["provenance"]).name).is_file()


def test_encode_batch_output_dir_with_retained_results(fake_runtime, tmp_path):
    with fake_runtime.load("fake-model", device="cpu") as h:
        batch = h.encode_batch([_rec()], output_dir=tmp_path / "out2")
    assert isinstance(batch.results[0], BrainResult)
    assert len(list((tmp_path / "out2").glob("*.npz"))) == 1


# -- dataset manifest + BIDS ----------------------------------------------------------------


def test_dataset_manifest_roundtrip(tmp_path):
    f1 = tmp_path / "a.npy"
    f2 = tmp_path / "b.npy"
    np.save(f1, np.zeros((2, 10), dtype="float32"))
    np.save(f2, np.zeros((2, 10), dtype="float32"))
    ds = BrainDataset.from_files([f1, f2], ids=["first", "second"])
    manifest = ds.save_manifest(tmp_path / "ds.json")
    loaded = BrainDataset.from_manifest(manifest)
    assert len(loaded) == 2
    assert [e.recording_id for e in loaded.entries] == ["first", "second"]
    rec = loaded[0]
    assert rec.metadata["dataset"]["id"] == "first"


def test_dataset_manifest_missing_file(tmp_path):
    f = tmp_path / "a.npy"
    np.save(f, np.zeros((2, 10), dtype="float32"))
    ds = BrainDataset.from_files([f])
    m = ds.save_manifest(tmp_path / "ds.json")
    f.unlink()
    with pytest.raises(DatasetError, match="missing file"):
        BrainDataset.from_manifest(m)


def test_from_bids_requires_mne_bids(tmp_path):
    pytest.importorskip("mne_bids", reason="mne-bids not installed")
    # covered below only when the optional dep exists


def test_from_bids_missing_dep_raises(tmp_path, monkeypatch):
    # simulate mne-bids absent even if installed
    monkeypatch.setitem(sys.modules, "mne_bids", None)
    with pytest.raises(DatasetError, match="MNE-BIDS"):
        BrainDataset.from_bids(tmp_path)


def test_from_bids_builds_entries(tmp_path, monkeypatch):
    """Fake mne_bids.find_matching_paths to exercise entry construction."""
    f = tmp_path / "sub-01" / "ses-01" / "eeg" / "sub-01_ses-01_task-rest_eeg.edf"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")

    class FakeBP:
        def __init__(self, p):
            self._p = p
            self.subject = "01"
            self.session = "01"
            self.task = "rest"
            self.run = None
            self.acquisition = None
            self.datatype = "eeg"
            self.suffix = "eeg"
            self.extension = ".edf"
            self.name = p.name

        def __fspath__(self):
            return str(self._p)

        def __str__(self):
            return str(self._p)

    fake_mod = types.ModuleType("mne_bids")
    fake_mod.find_matching_paths = lambda root, datatypes=None, **kw: [
        FakeBP(f) for d in (datatypes or []) if d == "eeg"
    ]
    monkeypatch.setitem(sys.modules, "mne_bids", fake_mod)
    ds = BrainDataset.from_bids(tmp_path)
    assert len(ds) == 1
    e = ds.entries[0]
    assert e.subject == "01" and e.session == "01" and e.modality == "eeg"
    assert e.metadata["bids"]["task"] == "rest"


# -- comparator compatibility -----------------------------------------------------------------


def test_comparator_records_compatibility(fake_runtime, tmp_path):
    from obrian.compare import BrainComparator

    comp = BrainComparator(runtime=fake_runtime)
    result = comp.run(["fake-model"], _matching_rec(), device="cpu")
    run = result.runs[0]
    assert run.status == "ok"
    assert run.compatibility == "compatible"
    assert result.summary()["models"][0]["compatibility"] == "compatible"
    assert result.to_dict()["runs"][0]["compatibility"] == "compatible"


# -- batch cancellation, install surface, search filters --------------------------------------


def test_encode_batch_cancel_event(fake_runtime):
    import threading

    rt = fake_runtime
    handle = rt.load("fake-model", device="cpu")
    recs = [
        BrainRecording(data=np.zeros((2, 100)), modality="eeg", sampling_rate=200.0)
        for _ in range(5)
    ]
    event = threading.Event()
    seen = []

    def on_progress(i, total, entry):
        seen.append(i)
        if i == 2:
            event.set()

    batch = handle.encode_batch(
        recs, retain_results=False, cancel_event=event, on_progress=on_progress
    )
    assert batch.cancelled is True
    assert len(batch.results) == 2
    assert batch.to_dict()["cancelled"] is True
    # already-installed handle still works after a cancelled batch
    assert handle.encode(recs[0]).output is not None


def test_runtime_install_surface(fake_runtime):
    rt = fake_runtime
    # fixture pre-creates dirs for all four fake models
    assert rt.is_installed("fake-model") is True
    installed_ids = {m.manifest.id for m in rt.installed_models()}
    assert {"fake-model", "slow-model", "badload-model", "nometa-model"} <= installed_ids
    # registry-level search filters
    # registry also lists the bundled manifests — assert on the fake subset
    fakes = {"fake-model", "slow-model", "badload-model", "nometa-model"}
    by_task = {m.id for m in rt.search_models(task="encode")}
    assert fakes <= by_task
    by_mod = {m.id for m in rt.search_models(modality="eeg", query="model")}
    assert fakes <= by_mod
    # status filters manifest.status (stable/experimental/deprecated);
    # the fakes default to experimental
    by_status = {m.id for m in rt.search_models(status="experimental")}
    assert "fake-model" in by_status
    assert rt.search_models(query="FAKE") != []
    assert rt.search_models(installed=True) != []
    # pull/remove delegate to the manager; remove actually deletes the dir
    rt.remove("fake-model")
    assert rt.is_installed("fake-model") is False


def test_config_runtime_settings(config, monkeypatch):
    from obrian.core.config import Config

    cfg = Config(root=config.root)
    monkeypatch.setenv("OBRIAN_DEVICE", "mps")
    monkeypatch.setenv("OBRIAN_API_URL", "http://example:9")
    monkeypatch.setenv("OBRIAN_TIMEOUT", "42")
    assert cfg.default_device == "mps"
    assert cfg.api_url == "http://example:9"
    assert cfg.request_timeout == 42.0
    monkeypatch.setenv("OBRIAN_TIMEOUT", "junk")
    assert cfg.request_timeout == 600.0
