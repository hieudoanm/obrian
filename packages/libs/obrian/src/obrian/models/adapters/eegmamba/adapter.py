"""EEGMamba adapter (wjq-learning/EEGMamba; weights weighting666/EEGMamba, MIT).

CBraMod-derived EEG foundation model: patch embedding (temporal conv + rfft
spectral projection + depthwise positional conv) -> 12 Mamba2 blocks ->
linear head. Pretrained on TUH EEG at 200 Hz.

Input contract (upstream TUH preprocessing): the fixed 19-channel 10-20 set
in the order FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ;
0.3-75 Hz band-pass + 60 Hz notch; 30 s windows reshaped to 30 patches of
200 samples; no amplitude scaling (upstream feeds raw MNE volts). Upstream
also drops the first 60 s of each recording — a corpus-level choice we do
not replicate; every full 30 s window is encoded.

``mamba_ssm`` needs CUDA/triton, so the model is vendored under
``obrian/vendor/eegmamba/`` on the pure-PyTorch ``mamba2_torch`` port.
Output: mean-pooled patch tokens ``(windows, 200)``.
"""

from __future__ import annotations

from pathlib import Path

from obrian.core.exceptions import ModelDependencyError
from obrian.core.release import install_hint
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_HF_REPO = "weighting666/EEGMamba"
_WEIGHT_FILE = "pretrained_EEGMamba.pth"
_PATCH = 200  # samples per patch @ 200 Hz
_SEQ_LEN = 30  # patches per window -> 30 s = 6000 samples

_EEGMAMBA_19 = ("Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz").split()


class EegMambaAdapter(BraindecodeEegAdapter):
    channel_vocab = list(_EEGMAMBA_19)
    # TUH-era 10-20 names <-> modern 10-10 names (same physical electrodes)
    channel_aliases = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
    bandpass_hz = (0.3, 75.0)
    notches_hz = [50.0, 60.0]
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (upstream feeds raw MNE volts; no normalization)"
    scale_method = "none"
    upstream_name = "wjq-learning/eegmamba"
    modality = "eeg"

    def load(self, device: str = "auto") -> None:
        try:
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch and einops. "
                f"{install_hint('eegmamba')}"
            ) from e
        from obrian.vendor.eegmamba.model import EEGMamba

        ckpt_path = self._resolve_weight()
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = EEGMamba()
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        model.sfreq = 200.0
        model.n_times = _PATCH * _SEQ_LEN
        model.n_chans = len(self.channel_vocab)
        self._model = model
        self._torch = torch
        self._device = device

    def _forward(self, model, batch, ch_names, locs=None):
        # (W, C, 6000) -> (W, C, 30, 200) -> (W, C, 30, 200) -> mean-pool
        w = batch.shape[0]
        x = batch.reshape(w, batch.shape[1], _SEQ_LEN, _PATCH)
        out = model(x)
        return out.mean(dim=(1, 2))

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
