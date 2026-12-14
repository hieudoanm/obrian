"""MENDR adapter (NeurIPS 2026; channel-agnostic EEG foundation model).

Code vendored from github.com/MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations
(MIT — see vendor/NOTICE); weights
huggingface.co/MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations
``pretrained.pth`` (TUH EEG Corpus, 30 epochs).

Input contract (preprocess_tuh.py): any channel count (the learned channel
projection is slot-based, not name-based), resampled to 200 Hz, 60 Hz notch
(Q=30), 0.1-75 Hz 5th-order Butterworth band-pass (sosfiltfilt), scaled
x1e4 (V -> uV/100), epochs of 1200 samples (6 s). Epochs whose max |x| exceeds
100 uV (1.0 in scaled units) are rejected upstream; we keep them and record it.

Output: the pre-classifier feature vector — spatial transformer embedding
(128-d) concatenated with the temporal-path embedding (64-d) = 192-d per 6 s
epoch.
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
_EPOCH = 1200  # 6 s at 200 Hz (pretraining crop)
_MAX_CH = 128
_WEIGHT_FILE = "pretrained.pth"


class MendrAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.mendr.model import MENDRClassifier, load_pretrained_encoder
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'mendr' model requires torch. {install_hint('mendr')}"
            ) from e
        # Pretraining-time configuration (pretrain.py / MENDRPretrainer defaults).
        model = MENDRClassifier(
            in_channels=_MAX_CH,
            num_classes=1,  # head unused; pretrained.pth has no classifier weights
            d_spatial=32,
            n_filters=4,
            sfreq=_SFREQ,
            window_samples=64,
            stride_samples=32,
            d_model=128,
            n_heads=4,
            n_transformer_layers=4,
            d_temporal=64,
            temporal_kernel=15,
            n_temporal_layers=2,
            dropout=0.1,
            ca_d_key=64,
            ca_n_heads=4,
            temporal_version=1,
        )
        load_pretrained_encoder(model, str(self._checkpoint_path()), device="cpu")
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
            raise ValidationError(f"'mendr' supports eeg and ieeg, got '{modality}'.")
        arr = self._as_array(data, {})
        if arr.ndim != 2:
            raise ValidationError(
                f"MENDR expects a (channels, time_points) array, got shape {arr.shape}."
            )
        if arr.shape[0] > _MAX_CH:
            raise ValidationError(f"MENDR supports at most {_MAX_CH} channels, got {arr.shape[0]}.")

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

        # Upstream order: notch -> bandpass -> resample -> scale. We resample
        # first for filter stability on arbitrary rates, then apply the same
        # 60 Hz notch and 0.1-75 Hz band-pass at 200 Hz.
        arr = sh.notches(arr, _SFREQ, [60.0])
        arr = sh.bandpass(arr, _SFREQ, 0.1, 75.0)
        arr = arr * self._scale_factor(data)  # -> upstream units (V x1e4)

        n_win = n_times // _EPOCH
        kept = n_times - n_win * _EPOCH
        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=float(sfreq) if sfreq else None,
                to_hz=_SFREQ,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(method="linear", scope="global", params={"factor": 1e4}),
            normalization="60 Hz notch (Q=30) + 0.1-75 Hz Butterworth-5 band-pass; x1e4 scale",
            filters=[
                {"type": "notch", "freqs": [60.0], "q": 30.0, "method": "iirnotch+filtfilt"},
                {
                    "type": "bandpass",
                    "low": 0.1,
                    "high": 75.0,
                    "order": 5,
                    "method": "scipy.signal.butter+sosfiltfilt",
                },
            ],
            channels=ChannelSelection(
                names=list(data.channel_names) or [f"ch{i}" for i in range(n_ch)],
                count=n_ch,
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=_EPOCH,
                input_samples=n_times,
                n_windows=n_win,
                discarded_samples=kept,
                incomplete="drop",
            ),
            notes=[
                "upstream rejects epochs with max|x|>100 uV; kept here (recorded)",
                "channel projection is slot-based (order), not name-based",
                "embedding = spatial(128) + temporal(64) pre-classifier features",
            ],
        ).to_dict()

        embeddings = []
        for i in range(n_win):
            sig = arr[:, i * _EPOCH : (i + 1) * _EPOCH]
            x = torch.tensor(sig[None], dtype=torch.float32).to(self._device)
            with torch.inference_mode():
                embeddings.append(self._features(model, x).float().cpu())

        if not embeddings:
            raise ValidationError(
                f"Recording too short: need >= {_EPOCH} samples at {_SFREQ:g} Hz (6 s epochs)."
            )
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
            "embedding_dim": 192,
            "upstream": "MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations",
        }

    # -- helpers ----------------------------------------------------------------

    @staticmethod
    def _scale_factor(data: BrainRecording) -> float:
        """Upstream scales volts x1e4 (-> units of 100 uV). OBrian EEG arrays
        are volts by convention; honour explicit uV metadata when present."""
        units = {str(u).lower() for u in (data.channel_units or []) if u}
        if data.units:
            units.add(str(data.units).lower())
        if any("uv" in u or "µv" in u or "microvolt" in u for u in units):
            return 1e-2  # uV -> V-equivalent x1e4
        return 1e4

    @staticmethod
    def _features(model, x):
        """MENDRClassifier.forward up to the classifier: 192-d feature vector."""
        import torch

        x_bands = model.filter_bank(model.spatial_proj(x))  # [B, K, d_spatial, T]
        K = x_bands.shape[1]
        tokens = torch.cat(
            [model.log_embed(model.windowed_cov(x_bands[:, k])) for k in range(K)], dim=1
        )
        spatial = model.spatial_transformer(tokens)
        temporal = torch.stack([model.temporal_path(x_bands[:, k]) for k in range(K)], dim=1).mean(
            dim=1
        )
        return torch.cat([spatial, temporal], dim=1)

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            base = self._model_dir / "checkpoints"
            for p in base.rglob("*.pth"):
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
