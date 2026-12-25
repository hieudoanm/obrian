"""LingSante-Pulse adapter (inclusionAI/LingSante-Pulse-1.0, MIT).

Channel-conditioned physiological waveform encoder: 12 pre-norm transformer
blocks with per-channel FiLM conditioning over a 384-d channel-condition
embedding, 32-sample (0.25 s) patches, CLS + 4 register tokens. Pretrained on
~1M h of PSG/clinical waveforms; the checkpoint ships a 57-entry channel
vocabulary (``channels.npz``) of learned 384-d conditions.

Input contract (upstream ``waveform/preprocessing.py``):
128 Hz, per-channel-window population z-score, windows of 3840 samples
(30 s, 120 patches), matching the waveform-window length reported for
pretraining and sleep downstream evaluation. Every physical channel is
encoded independently against one of the three generic EEG conditions
(``eeg_primary`` / ``eeg_secondary`` / ``eeg_tertiary``, assigned round-robin
by channel index — the vocabulary has no per-electrode EEG entries) and
channel embeddings are mean-pooled. Code vendored under
``obrian/vendor/lingsante/`` (pure PyTorch, unmodified).

Output: per-window valid-patch-mean embeddings ``(windows, 256)``, the
primary upstream readout, averaged across channels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian.core.exceptions import ModelDependencyError
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_REPO = "inclusionAI/LingSante-Pulse-1.0"
_WEIGHT_NAME = "model.safetensors"
_CHANNELS_NAME = "channels.npz"
_EEG_CONDITIONS = ("eeg_primary", "eeg_secondary", "eeg_tertiary")
_N_TIMES = 3840  # 30 s @ 128 Hz = 120 patches of 32 samples


class LingSantePulseAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "per-channel population z-score of each 30 s window"
    scale_method = "per_channel_window_zscore"
    scale_scope = "per_channel_window"
    upstream_name = "inclusionAI/lingsante-pulse"
    modality = "eeg"

    def __init__(self, model_dir: Path | None = None) -> None:
        super().__init__(model_dir)
        self._channel_vectors: dict[str, np.ndarray] | None = None

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch + safetensors."
            ) from e
        from obrian.vendor.lingsante.model import LingSantePulseEncoder

        model = LingSantePulseEncoder()
        weights = load_file(str(self._weight_path(_WEIGHT_NAME)))
        model.load_state_dict(weights, strict=True)
        model.to(device).eval()
        model.sfreq = 128.0
        model.n_times = _N_TIMES
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device
        self._channel_vectors = self._load_channel_vectors()

    def unload(self) -> None:
        self._model = None
        self._torch = None
        self._channel_vectors = None

    def _forward(self, model, batch, ch_names, locs=None):
        torch = self._torch
        vectors = self._channel_vectors
        if vectors is None:
            raise ModelDependencyError("LingSante channel vectors not loaded.")
        w, c, _ = batch.shape
        cond = np.stack(
            [vectors[_EEG_CONDITIONS[i % len(_EEG_CONDITIONS)]] for i in range(c)]
        ).astype(np.float32)
        cond_t = torch.as_tensor(np.tile(cond, (w, 1)), device=self._device)
        x = batch.reshape(w * c, batch.shape[-1])
        ones = torch.ones_like(x, dtype=torch.bool)
        with torch.no_grad():
            tokens = model(x, ones, ones, cond_t)
        patch = tokens[:, model.num_prefix_tokens :]  # (W*C, 120, 256)
        emb = patch.mean(dim=1).reshape(w, c, -1).mean(dim=1)
        return {"embedding": emb}

    def window_fn(self, w: np.ndarray) -> np.ndarray:
        """Upstream normalizes each resampled channel-window independently."""
        return sh.scale_zscore(w)

    def _load_channel_vectors(self) -> dict[str, np.ndarray]:
        path = self._weight_path(_CHANNELS_NAME)
        data = np.load(path, allow_pickle=False)
        names = [str(n) for n in data["names"]]
        vectors = data["vectors"].astype(np.float32)
        return dict(zip(names, vectors, strict=True))

    def _weight_path(self, name: str) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(name))
            if hits:
                return hits[0]
        raise ModelDependencyError(
            f"LingSante weights '{name}' not found in model_dir. "
            f"Download {_REPO} via `obrian pull {self.manifest.id}`."
        )
