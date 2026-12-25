"""SingLEM adapter (ttlabtuat/SingLEM, MIT).

Single-channel EEG foundation model: per-token band-specific CNN features ->
sliding-window feature embedding (local transformer) -> 12-layer transformer
over up to 16 one-second tokens. Pretrained on 68 public EEG datasets
(~10k h); the released ``singlem_downstream_excluded.pt`` is the primary
leakage-controlled checkpoint.

Input contract (upstream feature extraction + checkpoint metadata):
128 Hz, 50 Hz notch + 0.5-50 Hz band-pass, microvolts scaled by 0.01
(``input_scale=0.01``, ``input_unit=microvolt``), windows of up to 16 tokens
x 128 samples = 16 s. Every channel is encoded independently, so any channel
count/montage is accepted; per-window channel embeddings are mean-pooled.
Code vendored under ``obrian/vendor/singlem/`` (pure PyTorch, unmodified).

Output: mean-pooled token embeddings ``(windows, 16)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian.core.exceptions import ModelDependencyError
from obrian.core.release import install_hint
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_GITHUB_URL = (
    "https://github.com/ttlabtuat/SingLEM/raw/"
    "6db5b5af95f12b6180ffa762723a71ef06c92a4b/"
    "SingLEM/checkpoints/singlem_downstream_excluded.pt"
)
_WEIGHT_NAME = "singlem_downstream_excluded.pt"
_TOKEN = 128  # samples per 1 s token @ 128 Hz
_MAX_TOKENS = 16  # max_seq_len -> 16 s windows


def _scale_uv001(x: np.ndarray) -> np.ndarray:
    """Volts -> microvolts x 0.01 (upstream input_scale=0.01, unit=microvolt)."""
    return (x * 1e4).astype(np.float32)


class SingLEMAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    bandpass_hz = (0.5, 50.0)
    notches_hz = [50.0]
    scale_fn = staticmethod(_scale_uv001)
    scale_name = "volts -> uV x 0.01 (upstream input_scale=0.01 microvolt)"
    scale_method = "uv_x0p01"
    upstream_name = "ttlabtuat/singlem"
    modality = "eeg"

    def load(self, device: str = "auto") -> None:
        try:
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch. {install_hint('singlem')}"
            ) from e
        from obrian.vendor.singlem.model import Config, EEGEncoder

        ckpt_path = self._checkpoint_path()
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config = Config()
        for key, value in payload["model_config"].items():
            setattr(config, key, value)
        config.mask_prob = 0.0  # masking is pretraining-only
        model = EEGEncoder(config)
        model.load_state_dict(payload["encoder_state_dict"], strict=True)
        model.to(device).eval()
        model.sfreq = 128.0
        model.n_times = _TOKEN * _MAX_TOKENS
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device

    def _forward(self, model, batch, ch_names, locs=None):
        # batch (W, C, 2048) -> per-channel sequences (W*C, 16, 128)
        w, c, t = batch.shape
        x = batch.reshape(w * c, _MAX_TOKENS, _TOKEN)
        reps, _, _ = model(x)  # (W*C, 16, rep_dim=16)
        reps = reps.mean(dim=1).reshape(w, c, -1).mean(dim=1)
        return reps

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(_WEIGHT_NAME))
            if hits:
                return hits[0]
            hits = [p for p in sorted(self._model_dir.rglob("*.pt")) if p.is_file()]
            if hits:
                return hits[0]
        raise ModelDependencyError(
            f"SingLEM weights '{_WEIGHT_NAME}' not found in model_dir. "
            f"Download {_GITHUB_URL} via `obrian pull {self.manifest.id}`."
        )
