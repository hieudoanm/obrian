"""Regression tests for recently added adapters (weight-free)."""

import numpy as np
import pytest

from obrian.models.adapters.leaf.adapter import LeafAdapter, _leaf_scale
from obrian.models.adapters.lingsante_pulse.adapter import _N_TIMES, LingSantePulseAdapter
from obrian.models.adapters.omnieeg.adapter import OmniEEGAdapter


def test_omnieeg_assembles_split_artifacts_into_flat_checkpoint_dir(tmp_path):
    files = {
        "config/config.json": b"{}",
        "weights/model.safetensors": b"weights",
        "brain-atlas-weights/brain_atlas_forward.safetensors": b"atlas",
        "brain-atlas-meta/brain_atlas_meta.json": b"{}",
    }
    for rel, content in files.items():
        path = tmp_path / "checkpoints" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    flat = OmniEEGAdapter(model_dir=tmp_path)._assembled_model_dir()

    assert flat == tmp_path / "checkpoints" / "omnieeg-assembled"
    for name in (
        "config.json",
        "model.safetensors",
        "brain_atlas_forward.safetensors",
        "brain_atlas_meta.json",
    ):
        assert (flat / name).is_file()


def test_leaf_robust_scaling_is_whole_recording_not_per_window():
    x = np.array([[[0.0, 1.0, 2.0, 100.0]]], dtype=np.float32)

    whole = _leaf_scale(x)
    per_window = np.concatenate([_leaf_scale(x[:, :, :2]), _leaf_scale(x[:, :, 2:])], axis=-1)

    assert LeafAdapter.scale_scope == "global"
    assert LeafAdapter.scale_method == "global_clip_median_iqr"
    assert LeafAdapter.window_fn is None
    assert not np.allclose(whole, per_window)


def test_lingsante_uses_upstream_30s_window_and_patch_mean_readout():
    torch = pytest.importorskip("torch")

    class DummyEncoder:
        num_prefix_tokens = 5

        def __call__(self, x, observed, sample_present, channel_vectors):
            assert x.shape[-1] == _N_TIMES
            assert observed.shape == x.shape
            assert sample_present.shape == x.shape
            assert channel_vectors.shape == (x.shape[0], 384)
            # Flattened rows are window-major; each window repeats the same
            # primary/secondary channel-condition sequence.
            assert channel_vectors[:, 0].tolist() == [10.0, 20.0, 10.0, 20.0]
            patches = x.shape[-1] // 32
            cls_and_registers = torch.full((x.shape[0], 5, 256), 999.0)
            patch = (torch.arange(x.shape[0], dtype=torch.float32)[:, None, None] + 1.0).expand(
                -1, patches, 256
            )
            return torch.cat([cls_and_registers, patch], dim=1)

    adapter = LingSantePulseAdapter()
    adapter._torch = torch
    adapter._device = "cpu"
    vectors = np.zeros((3, 384), dtype=np.float32)
    vectors[0, 0] = 10.0
    vectors[1, 0] = 20.0
    vectors[2, 0] = 30.0
    adapter._channel_vectors = {
        "eeg_primary": vectors[0],
        "eeg_secondary": vectors[1],
        "eeg_tertiary": vectors[2],
    }

    batch = torch.zeros((2, 2, _N_TIMES), dtype=torch.float32)
    out = adapter._forward(DummyEncoder(), batch, ["Fp1", "Fp2"])

    assert _N_TIMES == 3840  # 30 s at 128 Hz, matching upstream waveform windows
    assert LingSantePulseAdapter.scale_method == "per_channel_window_zscore"
    assert LingSantePulseAdapter.scale_scope == "per_channel_window"
    assert torch.allclose(out["embedding"], torch.tensor([[1.5], [3.5]]).expand(-1, 256))


def test_omnieeg_mps_normalization_matches_upstream_fp64_contract():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")

    from obrian.vendor.omnieeg.modeling import normalize_eeg

    class Config:
        patch_size = 100
        clamp_std = 15.0

    class Model:
        config = Config()

    x = torch.randn((2, 3, 800), dtype=torch.float32, device="mps")

    normalized, normalize, channel_mask = OmniEEGAdapter()._normalize_for_device(Model(), x)
    tokens, channel_valid, time_valid, _ = normalize_eeg(x.cpu(), patch_size=100, clamp=15.0)
    expected = tokens.view(2, 3, time_valid.shape[1], 100).reshape(2, 3, 800)

    assert normalize is False
    assert normalized.device.type == "mps"
    assert torch.equal(channel_mask.cpu(), channel_valid)
    assert torch.equal(normalized.cpu(), expected)
