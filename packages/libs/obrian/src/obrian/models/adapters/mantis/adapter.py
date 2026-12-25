"""Mantis-8M adapter (vfeofanov/mantis, Apache-2.0; weights paris-noah/Mantis-8M).

General-domain time-series foundation model (8.1M params): per-patch conv
token generator + scalar-statistic encoders -> 6-layer transformer with a
CLS token. Pretrained on multi-domain archives (UCR/UEA/SleepEEG incl. real
EEG); evaluated as a frozen EEG encoder by bci.report. Univariate — each
channel is an independent series, so any montage is accepted and per-window
channel CLS embeddings are mean-pooled.

Input contract (bci.report frozen-probe recipe): 250 Hz, microvolts, 512-
sample (~2 s) windows; the token generator z-scores internally per patch.
Code vendored under ``obrian/vendor/mantis/`` (``vit_unit`` checkpoint
layout). Output: ``(windows, 256)`` CLS embeddings.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ModelDependencyError
from obrian.core.release import install_hint
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_HF_REPO = "paris-noah/Mantis-8M"
_WEIGHT_FILE = "model.safetensors"
_SEQ_LEN = 512  # fixed input length (32 patches x 16 samples)


class MantisAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    bandpass_hz = (0.5, 75.0)
    notches_hz = [50.0, 60.0]
    scale_fn = staticmethod(sh.scale_uv)
    scale_name = "volts -> microvolts (bci.report frozen-probe recipe)"
    scale_method = "uv"
    upstream_name = "vfeofanov/mantis"
    modality = "eeg"

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops and "
                f"safetensors. {install_hint('mantis')}"
            ) from e
        from obrian.vendor.mantis.model import Mantis8M

        ckpt_path = self._resolve_weight()
        model = Mantis8M(device="cpu")
        state = load_file(str(ckpt_path))
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        model.sfreq = 250.0
        model.n_times = _SEQ_LEN
        model.n_chans = None
        self._model = model
        self._torch = torch
        self._device = device

    def _forward(self, model, batch, ch_names, locs=None):
        # batch (W, C, 512) -> per-channel univariate series (W*C, 1, 512)
        w, c, t = batch.shape
        assert t == _SEQ_LEN
        x = batch.reshape(w * c, 1, _SEQ_LEN)
        out = model(x)  # (W*C, 256) CLS token
        return out.reshape(w, c, -1).mean(dim=1)

    def _resolve_weight(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(_WEIGHT_FILE))
            if hits:
                return hits[0]
            hits = [p for p in sorted(self._model_dir.rglob("*.safetensors")) if p.is_file()]
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading weights requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE))
