"""Adapter contract conformance — runs without weights or heavy deps.

Every manifest must resolve to an importable adapter class that honours the
BaseModelAdapter contract: instantiate without arguments, report info, and
reject a modality it does not support. Real-checkpoint inference stays in the
manual Tier-3 suite (see docs/development.md).
"""

import importlib

import numpy as np
import pytest

from obrian.core.exceptions import ModelDependencyError, NotLoadedError, ValidationError
from obrian.core.registry import Registry
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter
from obrian.models.manifest import ModelManifest

# A modality each adapter is guaranteed NOT to support.
_WRONG_MODALITY = {
    "brainlm": "eeg",  # fmri-only
    "cortexmae": "eeg",  # fmri-only
    "cortexmae-a424": "eeg",  # fmri-only
    "cortexmae-schaefer1000": "eeg",  # fmri-only
    "cortexmae-schaefer400-seed2": "eeg",  # fmri-only
    "barista-coords": "eeg",  # ieeg-only
    "fmri-lm": "eeg",  # fmri-only
    "spera-eeg": "fmri",  # eeg-only
    "neuralace-eeg": "fmri",  # eeg-only
    "spotr": "fmri",  # eeg/ieeg-only
    "brainof-large": "fnirs",  # eeg/meg/fmri-only
    "mendr": "fmri",  # eeg/ieeg-only
    "meggpt": "eeg",  # meg-only (source-space parcels)
    "popt": "eeg",  # ieeg-only
    "eeg-vjepa-vit-m": "fmri",  # eeg-only
    "eeg-vjepa-vit-b": "fmri",  # eeg-only
    "neuro-gpt": "fmri",  # eeg-only
    "neurolm-b": "fmri",  # eeg-only
    "neurolm-l": "fmri",  # eeg-only
    "neurolm-xl": "fmri",  # eeg-only
    "fbert-1m": "eeg",  # fmri-only
    "fbert-8m": "eeg",  # fmri-only
    "brainof": "ieeg",  # eeg/meg/fmri
    "universal-brain-base": "not_a_modality",
}


def _adapter_for(manifest: ModelManifest) -> BaseModelAdapter:
    module = importlib.import_module(manifest.adapter["module"])
    cls = getattr(module, manifest.adapter["class"])
    adapter = cls(model_dir=None)
    adapter.manifest = manifest
    return adapter


def _manifests():
    return list(Registry().list())


@pytest.mark.parametrize("manifest", _manifests(), ids=lambda m: m.id)
def test_adapter_instantiates_and_reports_info(manifest):
    info = _adapter_for(manifest).get_info()
    assert info["id"] == manifest.id
    assert info["modalities"] == manifest.modalities


@pytest.mark.parametrize("manifest", _manifests(), ids=lambda m: m.id)
def test_adapter_rejects_unsupported_modality(manifest):
    adapter = _adapter_for(manifest)
    bad = _WRONG_MODALITY.get(manifest.id, "fmri")
    recording = BrainRecording(
        data=np.zeros((4, 1000), dtype="float32"),
        modality=bad,
        sampling_rate=100.0,
    )
    with pytest.raises(ValidationError):
        adapter.validate_input(recording)


@pytest.mark.parametrize("manifest", _manifests(), ids=lambda m: m.id)
def test_encode_before_load_raises(manifest):
    adapter = _adapter_for(manifest)
    recording = BrainRecording(
        data=np.zeros((4, 1000), dtype="float32"),
        modality=manifest.modalities[0],
        sampling_rate=100.0,
    )
    with pytest.raises((NotLoadedError, ModelDependencyError)):
        adapter.encode(recording)


def test_universal_brain_encoder_placed_on_requested_device():
    """Upstream `device=` arg is a modality; hardware placement is .to()."""
    manifest = next(m for m in Registry().list() if m.id == "universal-brain-base")
    adapter = _adapter_for(manifest)

    moved = {}

    class _FakeEncoder:
        def to(self, device):
            moved["device"] = device
            return self

        def parameters(self):
            return iter(())

    class _FakeUB:
        @staticmethod
        def load_processor(ref, device):
            assert device == "eeg"  # modality selector, not hardware
            return object()

        @staticmethod
        def load_encoder(ref, device):
            assert device == "eeg"
            return _FakeEncoder()

    adapter._ub = _FakeUB()
    adapter._ref = "fake"
    adapter._device = "mps"
    _, encoder = adapter._get("eeg")
    assert moved["device"] == "mps"
    assert isinstance(encoder, _FakeEncoder)
