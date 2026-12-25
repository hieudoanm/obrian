"""DenoLEM adapter (SavorCode x NUDT 2025; ~101M params).

DenoLEM — a denoising large EEG model for heterogeneous montages — pools
electrodes into 20 functional scalp regions by 3D position, so any montage
with resolvable 10-05 electrode names works with one set of weights.
Pretrained on ~15,000 h of public scalp EEG to predict cleaned EEG from raw
EEG, so inputs need no artifact removal (e.g. no ICA). Code vendored under
``obrian/vendor/denolem/`` (PolyForm Noncommercial 1.0.0 — see
vendor/NOTICE); weights CC BY-NC 4.0 on Hugging Face
(``Savorcode/DenoLEM``, sha256-pinned in the upstream config).

Input contract (upstream ``denolem.preprocess.windows``):
  - continuous EEG in microvolts (``[channels, samples]``, converted here
    from BrainRecording volts x1e6);
  - channel names resolved against MNE's standard_1005 montage with legacy
    T3/T4/T5/T6 aliases and reference-lead stripping; unsupported channels
    are excluded with a warning;
  - resampled: input sfreq -> 200 Hz polyphase, then a fixed 4:5 polyphase
    conversion to the 160 Hz model rate, zero-padded final window;
  - non-overlapping 2 s (320-sample) windows, per-window mean-centering and
    division by the recording-wide std — computed in float64 exactly as
    upstream (on CPU, since MPS lacks fp64; outputs are float32).

Output: per-recording embeddings aggregated across windows — the upstream
``mean`` readout (768-d) as the primary embedding plus the ``region``
readout (20 regions x 768) as regional features.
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

_UV_PER_V = 1e6  # upstream expects microvolts; BrainRecording EEG is in volts
_WINDOW = 320  # 2 s at the 160 Hz model rate


class DenoLEMAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.denolem.model import DenoLEM
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, mne, scipy and "
                f"safetensors. {install_hint('denolem')}"
            ) from e
        from obrian.core.device import detect_device

        self._device = detect_device(device).resolved
        try:
            model = DenoLEM.from_pretrained(str(self._weights_dir()))
        except ImportError as e:  # hf pin path unused for local dirs; keep guard
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires safetensors. {install_hint('denolem')}"
            ) from e
        self._model = model.to(self._device)
        self._torch = torch

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'denolem' supports eeg only, got '{modality}'.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr, names, sfreq = sh.extract_eeg(data, kwargs, None, model_id=self.manifest.id)
        arr = arr * _UV_PER_V

        n_win = int(np.ceil(arr.shape[1] / sfreq / 2.0)) if sfreq else 0
        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="v_to_uv", scope="none", params={"factor": _UV_PER_V}),
            normalization=(
                "V -> uV; per-window mean-centering / recording-wide std (fp64, upstream)"
            ),
            channels=ChannelSelection(
                names=names,
                count=len(names),
                mode="all",
            ),
            windowing=Windowing(
                window_samples=_WINDOW,
                input_samples=arr.shape[1],
                n_windows=n_win,
                discarded_samples=0,
                incomplete="pad",
                duration_s=2.0,
            ),
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=160.0,
                method="polyphase input->200 Hz, then fixed 4:5 polyphase ->160 Hz",
                applied=True,
            ),
            geometry="electrodes pooled into 20 scalp regions by standard_1005 3D position",
            notes=["no artifact removal needed — pretrained as a denoising model"],
        ).to_dict()

        with torch.inference_mode():
            mean = model(arr, names, sfreq=sfreq, readout="mean")
            region = model(arr, names, sfreq=sfreq, readout="region")
        mean = mean.float().cpu()
        region = region.float().cpu().reshape(-1, 20, 768)
        return {
            "embeddings": mean,
            "mean_embeddings": mean,
            "region_embeddings": region,
            "shape": list(mean.shape),
            "dtype": str(mean.dtype),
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
            "window_seconds": 2.0,
            "model_rate_hz": 160,
            "n_regions": 20,
            "upstream": "savorcode/DenoLEM",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _weights_dir(self) -> Path:
        if self._model_dir is None:
            raise NotLoadedError(
                f"Model '{self.manifest.id}' is not pulled — run `obrian pull {self.manifest.id}`."
            )
        ckpt = self._model_dir / "checkpoints" / "checkpoint"
        if not (ckpt / "model.safetensors").is_file():
            raise NotLoadedError(
                f"DenoLEM weights missing under {ckpt} — run `obrian pull {self.manifest.id}`."
            )
        return ckpt
