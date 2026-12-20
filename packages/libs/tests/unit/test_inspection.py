"""Metadata-only inspection and opt-in runtime diagnostics.

These tests are the regression guard for the core promise of ``obrian
inspect``: describing a model must never download a checkpoint, create a
runtime, load weights or mutate installed state. Runtime diagnostics are the
only path allowed to load, and must always unload afterwards.
"""

import json

import pytest

from obrian.core.exceptions import (
    AdapterImportError,
    AdapterMetadataError,
    ModelDependencyError,
)
from obrian.core.inspection import inspect_model, runtime_diagnostics
from obrian.core.model_manager import ModelManager

MODEL = "universal-brain-base"


@pytest.fixture()
def manager(config):
    return ModelManager(config)


class _Adapter:
    def __init__(self, info=None, error=None):
        self._info = info or {"id": MODEL, "layers": 12}
        self._error = error

    def get_info(self):
        if self._error is not None:
            raise self._error
        return self._info


def _install(manager, *, metadata=None):
    model_dir = manager.model_dir(MODEL)
    model_dir.mkdir(parents=True)
    if metadata is not None:
        (model_dir / "metadata.json").write_text(json.dumps(metadata))
    return model_dir


# -- metadata-only inspection ----------------------------------------------


def test_uninstalled_inspect_never_downloads_loads_or_creates_model_dir(manager, monkeypatch):
    def fail_download(*args, **kwargs):
        pytest.fail("inspect must not download a checkpoint")

    monkeypatch.setattr("obrian.core.model_manager.download_model", fail_download, raising=False)
    monkeypatch.setattr(
        "obrian.models.loader.load_adapter",
        lambda manifest, model_dir=None: _Adapter(),
    )

    data = inspect_model(manager, MODEL)

    assert data["id"] == MODEL
    assert data["installed"] is False
    assert "integrity" not in data
    assert "checkpoint_sha256" not in data
    assert data["adapter"]["status"] == "ok"
    assert data["adapter"]["info"]["id"] == MODEL
    assert not manager.model_dir(MODEL).exists()


def test_installed_inspect_reads_metadata_without_loading_weights(manager, monkeypatch):
    metadata = {
        "integrity": "verified",
        "checkpoint_sha256": {"checkpoint/model.safetensors": "abc"},
        "artifact_revisions": {"checkpoint": "deadbeef"},
    }
    model_dir = _install(manager, metadata=metadata)
    before = sorted(p.name for p in model_dir.rglob("*"))
    constructed = []

    def build(manifest, model_dir=None):
        constructed.append(model_dir)
        adapter = _Adapter()
        adapter.load = lambda *a, **k: pytest.fail("metadata-only inspect must not load weights")
        return adapter

    monkeypatch.setattr("obrian.models.loader.load_adapter", build)

    data = inspect_model(manager, MODEL)

    assert data["installed"] is True
    assert data["integrity"] == "verified"
    assert data["checkpoint_sha256"] == {"checkpoint/model.safetensors": "abc"}
    assert data["artifact_revisions"] == {"checkpoint": "deadbeef"}
    assert constructed == [model_dir]
    assert sorted(p.name for p in model_dir.rglob("*")) == before


def test_missing_optional_dependency_is_structured(manager, monkeypatch):
    def boom(manifest, model_dir=None):
        raise AdapterImportError(
            "Could not import adapter module: no module named 'torch'",
            missing_module="torch",
        )

    monkeypatch.setattr("obrian.models.loader.load_adapter", boom)

    data = inspect_model(manager, MODEL)

    assert data["adapter"]["status"] == "missing_dependency"
    error = data["adapter"]["error"]
    assert error["category"] == "missing_dependency"
    assert error["missing_module"] == "torch"
    assert error["stage"] == "adapter_import"
    # No path or environment leakage.
    assert "/Users/" not in error["message"]
    assert "/home/" not in error["message"]


def test_missing_internal_module_is_an_import_failure(manager, monkeypatch):
    def boom(manifest, model_dir=None):
        raise AdapterImportError(
            "Could not import adapter module: no module named 'internal_typo'",
            missing_module="internal_typo",
        )

    monkeypatch.setattr("obrian.models.loader.load_adapter", boom)

    data = inspect_model(manager, MODEL)

    assert data["adapter"]["status"] == "import_failure"
    assert data["adapter"]["error"]["category"] == "import_failure"
    assert data["adapter"]["error"]["missing_module"] == "internal_typo"


def test_unavailable_adapter_metadata_is_structured(manager, monkeypatch):
    def boom(manifest, model_dir=None):
        raise AdapterMetadataError(f"Manifest '{manifest.id}' has no adapter configured.")

    monkeypatch.setattr("obrian.models.loader.load_adapter", boom)

    data = inspect_model(manager, MODEL)

    assert data["adapter"]["status"] == "metadata_unavailable"
    error = data["adapter"]["error"]
    assert error["category"] == "metadata_unavailable"
    assert error["stage"] == "adapter_metadata"
    assert "no adapter configured" in error["message"]


def test_adapter_construction_failure_is_structured(manager, monkeypatch):
    def boom(manifest, model_dir=None):
        raise RuntimeError("constructor received an unexpected argument")

    monkeypatch.setattr("obrian.models.loader.load_adapter", boom)

    data = inspect_model(manager, MODEL)

    assert data["adapter"]["status"] == "implementation_error"
    error = data["adapter"]["error"]
    assert error["category"] == "implementation_error"
    assert error["stage"] == "adapter_get_info"
    assert error["type"] == "RuntimeError"


def test_dependency_raised_by_get_info_is_categorised(manager, monkeypatch):
    monkeypatch.setattr(
        "obrian.models.loader.load_adapter",
        lambda manifest, model_dir=None: _Adapter(error=ModelDependencyError("mne missing")),
    )

    data = inspect_model(manager, MODEL)

    assert data["adapter"]["status"] == "missing_dependency"
    assert data["adapter"]["error"]["category"] == "missing_dependency"


def test_inspection_json_is_serialisable(manager, monkeypatch):
    monkeypatch.setattr(
        "obrian.models.loader.load_adapter",
        lambda manifest, model_dir=None: _Adapter(),
    )

    payload = json.dumps(inspect_model(manager, MODEL))

    restored = json.loads(payload)
    assert restored["verification"]["eeg"]["inference_verified"] is True
    assert restored["verification"]["meg"]["inference_verified"] is False


# -- runtime diagnostics ----------------------------------------------------


class _Device:
    requested = "auto"
    resolved = "cpu"
    backend = "cpu"


class _Handle:
    device = _Device()
    checkpoint_hashes = {"checkpoint/model.safetensors": "abc"}
    checkpoint_revisions = {"checkpoint": "deadbeef"}

    def __init__(self, adapter):
        self.adapter = adapter


class _Runtime:
    def __init__(self, adapter=None, load_error=None):
        self.adapter = adapter or _Adapter()
        self.load_error = load_error
        self.loaded = []
        self.unloaded = []

    def load(self, model, device="auto"):
        if self.load_error is not None:
            raise self.load_error
        self.loaded.append((model, device))
        return _Handle(self.adapter)

    def unload(self, model):
        self.unloaded.append(model)


def test_runtime_diagnostics_success_unloads():
    runtime = _Runtime()

    diag = runtime_diagnostics(runtime, MODEL)

    assert diag["loaded"] is True
    assert diag["unloaded"] is True
    assert diag["device"]["resolved"] == "cpu"
    assert diag["adapter_info"]["id"] == MODEL
    assert diag["checkpoint_sha256"] == {"checkpoint/model.safetensors": "abc"}
    assert "error" not in diag
    assert runtime.loaded == [(MODEL, "auto")]
    assert runtime.unloaded == [MODEL]


def test_runtime_diagnostics_load_failure_reports_and_does_not_unload():
    runtime = _Runtime(load_error=ModelDependencyError("torch missing"))

    diag = runtime_diagnostics(runtime, MODEL, device="cpu")

    assert diag["loaded"] is False
    assert diag["unloaded"] is False
    assert diag["error"]["stage"] == "load"
    assert diag["error"]["category"] == "missing_dependency"
    assert runtime.unloaded == []


def test_runtime_diagnostics_get_info_failure_still_unloads():
    runtime = _Runtime(adapter=_Adapter(error=RuntimeError("get_info exploded")))

    diag = runtime_diagnostics(runtime, MODEL)

    assert diag["loaded"] is True
    assert diag["unloaded"] is True
    assert diag["adapter_info"] is None
    assert diag["error"]["stage"] == "get_info"
    assert diag["error"]["category"] == "implementation_error"
    assert diag["error"]["type"] == "RuntimeError"
    assert runtime.unloaded == [MODEL]


def test_runtime_diagnostics_unload_failure_is_a_warning():
    class _BadUnload(_Runtime):
        def unload(self, model):
            self.unloaded.append(model)
            raise RuntimeError("unload exploded")

    runtime = _BadUnload()

    diag = runtime_diagnostics(runtime, MODEL)

    assert diag["loaded"] is True
    assert diag["unloaded"] is False
    assert diag["warnings"][0]["stage"] == "unload"
    assert runtime.unloaded == [MODEL]
