"""Brain-OF adapter (Guo et al., NeurIPS 2026; fMRI/EEG/MEG omnifunctional FM).

Code vendored unmodified from github.com/HanningGuo/BrainOF (Apache-2.0 —
see vendor/NOTICE) except import paths. Weights CC BY-NC 4.0
(huggingface.co/han-ning/Brain-OF-Base).

Input contract (from the HF model card): a ``(channels_or_ROIs, time_points)``
float array — any channel count (ARNESS sampler). ``DataTransform``
z-normalizes per channel, patches into 64-point tokens and pads to
``max_seq_length=2048`` tokens; the model returns one embedding per window.

Token budget: ``n_channels * ceil(T/64) <= 2048`` — we window the time axis
accordingly and drop any remainder shorter than one patch.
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
    Scaling,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter

_PATCH = 64
_MAX_TOKENS = 2048
_SUBDIR = "brainof_base_50M_A22M.pth"
_FACTORY = "brainof_base_50M_A22M"
_EMBED_DIM = 256


class BrainOFAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            import obrian.vendor.brainof.models.transformer as brainof_models
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'brainof' model requires torch, timm and einops. {install_hint('brainof')}"
            ) from e
        ckpt_path = self._checkpoint_path()
        factory = getattr(brainof_models, self._factory)
        model = factory(num_classes=0, layer_scale_type="per_channel")
        # weights_only=False is required: the upstream Brain-OF checkpoint is a
        # pickled dict, not a weights-only file. Trust boundary is the pinned
        # HF revision recorded in the manifest/artifact metadata at pull time.
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        weights = {
            k.removeprefix("encoder."): v
            for k, v in checkpoint["model"].items()
            if k.startswith("encoder.")
        }
        model.load_state_dict(weights)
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
        if modality not in ("eeg", "meg", "fmri"):
            raise ValidationError(f"'brainof' supports eeg, meg and fmri, got '{modality}'.")
        arr = self._as_array(data, {})
        if arr.ndim != 2:
            raise ValidationError(
                f"Brain-OF expects a (channels, time_points) array, got shape {arr.shape}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        from obrian.vendor.brainof.transform import DataTransform

        arr = self._as_array(data, kwargs)
        n_ch = arr.shape[0]
        # tokens = n_ch * ceil(T/64) must fit max_seq_length=2048
        win_len = min((_MAX_TOKENS // n_ch) * _PATCH, arr.shape[1])
        if win_len < _PATCH:
            raise ValidationError(
                f"{n_ch} channels exceed the 2048-token budget; max {_MAX_TOKENS} channels."
            )

        n_win = arr.shape[1] // win_len
        preprocessing = PreprocessingRecord(
            scaling=Scaling(method="zscore", scope="per_channel"),
            normalization="per-channel z-score (DataTransform)",
            channels=ChannelSelection(
                names=list(data.channel_names) or [f"ch{i}" for i in range(n_ch)],
                count=n_ch,
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=win_len,
                input_samples=arr.shape[1],
                n_windows=n_win,
                discarded_samples=arr.shape[1] - n_win * win_len,
                incomplete="drop",
            ),
            padding="attention mask to max_seq_length=2048 tokens",
            notes=[
                "patch_size=64 timepoints per token",
                "sampling rate is not used: windows are fixed 64-sample "
                "patches with no temporal resampling",
            ],
        ).to_dict()
        embeddings = []
        for i in range(n_win):
            sig = arr[:, i * win_len : (i + 1) * win_len]
            patches, mask, _ = DataTransform(
                signal_size=sig.shape, patch_size=_PATCH, max_seq_length=_MAX_TOKENS
            )(sig)
            x = torch.tensor(patches, dtype=torch.float32).unsqueeze(0).to(self._device)
            attn_mask = torch.tensor(mask, dtype=torch.bool).unsqueeze(0).to(self._device)
            with torch.inference_mode():
                embeddings.append(model(x, attn_mask)[0])

        emb = torch.stack(embeddings)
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
            "checkpoint": self._subdir,
            "embedding_dim": self._embed_dim,
            "upstream": "HanningGuo/BrainOF",
        }

    # -- helpers ----------------------------------------------------------------

    @property
    def _subdir(self) -> str:
        return _SUBDIR

    @property
    def _factory(self) -> str:
        return _FACTORY

    @property
    def _embed_dim(self) -> int:
        return _EMBED_DIM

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
        kind = "meg" if data.modality == "meg" else "eeg"
        arr, _, _ = sh.extract_eeg(data, kwargs, n_chans=None, kind=kind)
        return arr


class BrainOFLargeAdapter(BrainOFAdapter):
    """Brain-OF Large (331M params, embed_dim=512)."""

    @property
    def _subdir(self) -> str:
        return "brainof_large_331M_A150M.pth"

    @property
    def _factory(self) -> str:
        return "brainof_large_331M_A150M"

    @property
    def _embed_dim(self) -> int:
        return 512
