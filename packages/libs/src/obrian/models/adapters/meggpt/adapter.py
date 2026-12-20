"""MEG-GPT adapter (braindecode port of the MEG foundation model).

Source-space MEG only: the input is a parcellated ``.npy``/``.npz`` array of
``(n_parcels <= 52, n_times)`` Glasser-52 parcel time series at 250 Hz,
z-scored per parcel over the recording — the released ``tokenize_session
(standardize=True)`` contract, minus the upstream sign-flip alignment vector
which is not part of the braindecode port (recorded deviation).

Upstream: OHBA-analysis/MEG-GPT + EphysTokenizer (MIT); weights converted by
braindecode: ``braindecode/meggpt-pretrained`` (Cam-CAN pretraining).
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

_N_PARCELS = 52  # Glasser-52, released order
_SFREQ = 250.0
_CHUNK = 7500  # 30 s at 250 Hz — bounds tokenizer memory on long recordings


class MeggptAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import braindecode.models as bd_models
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'meggpt' adapter requires braindecode>=2.1. {install_hint('braindecode')}"
            ) from e
        self._model = bd_models.MEGGPT.from_pretrained(self._checkpoint_ref())
        self._model.to(device).eval()
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "meg":
            raise ValidationError(f"'meggpt' supports meg only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2 or not (1 <= arr.shape[0] <= _N_PARCELS):
            raise ValidationError(
                f"MEG-GPT expects a (n_parcels <= {_N_PARCELS}, n_times) array of "
                f"Glasser-52 source-space parcel timeseries, got shape {arr.shape}."
            )
        if data.sampling_rate is None:
            raise ValidationError(
                "MEG-GPT requires the recording sampling rate; npy/npz inputs "
                "must set BrainRecording.sampling_rate (expected 250 Hz)."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        applied_resample = data.sampling_rate != _SFREQ
        if applied_resample:
            arr = sh.resample(arr, data.sampling_rate, _SFREQ)
        # upstream tokenize_session(standardize=True): per-parcel z-score
        arr = sh.scale_zscore(arr)

        feats = []
        n_chunks = max(1, int(np.ceil(arr.shape[1] / _CHUNK)))
        with torch.no_grad():
            for i in range(n_chunks):
                chunk = arr[:, i * _CHUNK : (i + 1) * _CHUNK]
                if chunk.shape[1] == 0:
                    continue
                x = torch.from_numpy(chunk[None]).to(self._device)
                out = model(x, return_features=True)
                feats.append(out["features"].float().cpu().numpy()[0])
        emb = np.mean(np.stack(feats), axis=0)  # (n_parcels, 256)
        emb_t = torch.from_numpy(emb).to(self._device)

        return {
            "embeddings": emb_t,
            "shape": list(emb_t.shape),
            "dtype": str(emb_t.dtype),
            "device": str(emb_t.device),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="zscore", scope="per_channel", params={}),
                normalization="per-parcel z-score over the recording",
                resampling=Resampling(
                    from_hz=float(data.sampling_rate),
                    to_hz=_SFREQ,
                    method="scipy fft resample",
                    applied=applied_resample,
                ),
                channels=ChannelSelection(
                    names=["Glasser-52 parcels (released order, <=52 supplied)"],
                    count=arr.shape[0],
                    mode="all",
                ),
                windowing=Windowing(
                    window_samples=_CHUNK,
                    input_samples=arr.shape[1],
                    n_windows=n_chunks,
                    discarded_samples=0,
                    incomplete="keep",
                    duration_s=_CHUNK / _SFREQ,
                ),
                geometry="Glasser-52 source-space parcels",
                padding="model on_non_divisible=pad",
                notes=[
                    "expects source-space MEG parcel timeseries, not sensor data",
                    "fewer than 52 parcels are treated as the first parcels "
                    "(upstream channel_embedding[:n_chans] semantics)",
                    "sign-flip alignment vector not reproduced — input must be "
                    "the released aligned parcel order",
                    "features mean-pooled over 30 s chunks",
                ],
            ).to_dict(),
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "n_parcels": _N_PARCELS,
            "sfreq": _SFREQ,
            "embed_dim": 256,
            "upstream": "OHBA-analysis/MEG-GPT + braindecode conversion",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_ref(self) -> str:
        if self._model_dir is not None:
            ckpt = self._model_dir / "checkpoints" / "checkpoint"
            if ckpt.is_dir():
                return str(ckpt)
        repo = next((a.repository for a in self.manifest.artifacts if a.repository), None)
        if repo is None:
            raise ValidationError(f"Model '{self.manifest.id}' has no checkpoint artifact.")
        return repo

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                d = z[z.files[0]]
            else:
                d = np.load(path)
        arr = np.asarray(d, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr
