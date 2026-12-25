"""LEGEND adapter (5GYYYYY/LEGEND, MICCAI 2026, MIT).

EEG foundation model: channel-adaptive STFT encoder -> Mamba2 sequence
blocks -> signal-language aligned backbone with flow-matching denoising.
The upstream ``LEGEND.py`` is vendored under ``obrian/vendor/legend/`` and
its ``Mamba2Simple`` dependency is the pure-PyTorch port in
``obrian/vendor/mamba2_torch/`` (mamba_ssm needs CUDA/triton).

Input contract (README): ``[batch, channels, samples]`` at 200 Hz after
0.1-70 Hz band-pass and 50/60 Hz notch; the model applies channel-wise
z-score internally, so the adapter passes the signal through unscaled.
Variable channel counts are supported (channel attention pooling). Signal
tokens are capped at 256; a 10 s window yields ~55.

Output: mean-pooled signal tokens ``(windows, 256)``.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ModelDependencyError
from obrian.core.release import install_hint
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_HF_REPO = "5gyyyyy/LEGEND"
_WEIGHT_FILE = "LEGEND.pt"
_WINDOW = 2000  # 10 s at 200 Hz -> ~55 signal tokens (< 256 cap)


class LegendAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    bandpass_hz = (0.1, 70.0)
    notches_hz = [50.0, 60.0]
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (model z-scores per channel per window internally)"
    scale_method = "none"
    upstream_name = "5gyyyyy/legend"
    modality = "eeg"

    def load(self, device: str = "auto") -> None:
        try:
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch and einops. "
                f"{install_hint('legend')}"
            ) from e
        from obrian.vendor.legend.LEGEND import LEGEND

        ckpt_path = self._resolve_weight()
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = LEGEND()
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        model.sfreq = 200.0
        model.n_times = _WINDOW
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device

    def _forward(self, model, batch, ch_names, locs=None):
        out, _ = model(batch)
        return out.mean(dim=1)

    def _resolve_weight(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(_WEIGHT_FILE))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading weights requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE))
