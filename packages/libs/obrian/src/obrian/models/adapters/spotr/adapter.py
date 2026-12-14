"""SPOTR adapter (IJCAI 2026; universal SSL for EEG/iEEG/ECG/PPG).

Code vendored from github.com/5GYYYYY/SPOTR (MIT — see vendor/NOTICE);
weights huggingface.co/5gyyyyy/SPOTR ``SPOTREncoder.pt`` (SPOTR-Base,
62.5M params, encoder_dim=512, 12 layers).

Input contract (model card): physiological-signal tensors ``(C, T)`` with
arbitrary channel count C <= 128, evaluated at 200 Hz with a 50/60 Hz notch.
The encoder z-scores each channel internally, pads T to a multiple of 200
samples, and emits a 512-d CLS token embedding.

Token budget: temporal tokens = ceil(T_pad/100) <= 128, so we window the
time axis into chunks of <= 12000 samples (120 tokens) and drop remainders
shorter than one 200-sample pad quantum.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    NotLoadedError,
    ValidationError,
)
from obrian.core.preprocessing import (
    ChannelSelection,
    PreprocessingRecord,
    Resampling,
    Scaling,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter

_SFREQ = 200.0
_WIN = 12000  # <= 128 temporal tokens (12000 -> 120 tokens after /100 patch)
_MIN = 200  # encoder pads to a multiple of 200; shorter windows are degenerate
_MAX_CH = 128
_HF_REPO = "5gyyyyy/SPOTR"
_WEIGHT_FILE = "SPOTREncoder.pt"


class SpotrAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.spotr.spotr import SPOTREncoder
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'spotr' model requires torch and einops. {install_hint('spotr')}"
            ) from e
        ckpt = self._checkpoint_path()
        model = SPOTREncoder(encoder_dim=512, patch_size=100, num_heads=8, n_layers=12)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        self._model = model
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality not in ("eeg", "ieeg"):
            raise ValidationError(f"'spotr' supports eeg and ieeg, got '{modality}'.")
        arr = self._as_array(data, {})
        if arr.ndim != 2:
            raise ValidationError(
                f"SPOTR expects a (channels, time_points) array, got shape {arr.shape}."
            )
        if arr.shape[0] > _MAX_CH:
            raise ValidationError(f"SPOTR supports at most {_MAX_CH} channels, got {arr.shape[0]}.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._as_array(data, kwargs)
        sfreq = data.sampling_rate or kwargs.get("sampling_rate")
        n_ch, n_times = arr.shape

        applied_resample = bool(sfreq) and abs(float(sfreq) - _SFREQ) > 0.5
        if applied_resample:
            arr = sh.resample(arr, float(sfreq), _SFREQ)
            n_times = arr.shape[1]

        win = min(_WIN, n_times)
        n_win = n_times // win
        kept = n_times - n_win * win
        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=float(sfreq) if sfreq else None,
                to_hz=_SFREQ,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(method="zscore", scope="per_channel"),
            normalization="per-channel z-score inside SPOTREncoder.encode",
            channels=ChannelSelection(
                names=list(data.channel_names) or [f"ch{i}" for i in range(n_ch)],
                count=n_ch,
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=win,
                input_samples=n_times,
                n_windows=n_win,
                discarded_samples=kept,
                incomplete="drop",
            ),
            padding="T padded to multiple of 200 samples inside the encoder",
            notes=[
                "expects 200 Hz input; other rates are FFT-resampled",
                "upstream recommends notch 50/60 Hz; not enforced",
                "embedding is the CLS token (index 0) of the token sequence",
            ],
        ).to_dict()

        embeddings = []
        for i in range(n_win):
            sig = arr[:, i * win : (i + 1) * win]
            if sig.shape[1] < _MIN:
                continue
            x = torch.tensor(sig[None], dtype=torch.float32).to(self._device)
            with torch.inference_mode():
                out = model(x)  # (B, 1 + C + N, 512)
            embeddings.append(out[0, 0].float().cpu())

        if not embeddings:
            raise ValidationError(f"Recording too short: need >= {_MIN} samples at {_SFREQ:g} Hz.")
        emb = torch.stack(embeddings).numpy()
        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(next(model.parameters()).device),
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": _WEIGHT_FILE,
            "embedding_dim": 512,
            "upstream": "5gyyyyy/SPOTR",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            base = self._model_dir / "checkpoints"
            for p in base.rglob("*.pt"):
                return p
        raise ValidationError(f"Model '{self.manifest.id}' has no checkpoint installed.")

    def _as_array(self, data: BrainRecording, kwargs: dict[str, Any]) -> np.ndarray:
        if isinstance(data.data, np.ndarray):
            arr = data.data
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 1:
                arr = arr[None, :]
            return np.asarray(arr, dtype=np.float32)
        kind = "ieeg" if data.modality == "ieeg" else "eeg"
        arr, _, _ = sh.extract_eeg(data, kwargs, n_chans=None, kind=kind)
        return arr
