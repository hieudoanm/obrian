"""Base class for position-aware EEG foundation models.

Unlike the fixed-montage braindecode adapters, these models consume 3-D
electrode positions per recording: the adapter reads the MNE header, resolves
channel names + ``loc`` to model coordinates, resamples to the checkpoint
rate, z-scores per channel and feeds the whole (windowed) signal with an
explicit ``pos`` tensor.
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
    window_stats,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter


class PositionEegAdapter(BaseModelAdapter):
    """EEG encoder needing per-recording electrode positions (REVE, LUNA)."""

    # -- subclass contract ----------------------------------------------------
    model_class_name: str = ""
    hf_repo: str = ""
    hf_filename: str | None = None  # None -> repo's default weights file
    init_kwargs: dict[str, Any] = {}
    sfreq: float = 200.0
    window_s: float = 60.0  # max seconds per forward; features are per-patch
    clip_sigma: float | None = 15.0  # REVE pretraining norm; None = no clip
    upstream_name: str = "braindecode"
    modality: str = "eeg"

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import braindecode.models as bd_models
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires braindecode. "
                f"{install_hint('braindecode')}"
            ) from e
        cls = getattr(bd_models, self.model_class_name)
        kwargs = {
            "n_chans": 8,  # nominal; pos is passed per-forward
            "sfreq": self.sfreq,
            "input_window_seconds": 4.0,
            "n_outputs": None,
            **self.init_kwargs,
        }
        if self.hf_filename:
            kwargs["filename"] = self.hf_filename
        self._model = cls.from_pretrained(self._checkpoint_ref(), **kwargs)
        self._model.to(device).eval()
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != self.modality:
            raise ValidationError(
                f"'{self.manifest.id}' supports {self.modality} only, got '{modality}'."
            )
        if not (data.source_path is not None or isinstance(data.data, (str, Path))):
            raise ValidationError(
                f"'{self.manifest.id}' needs an MNE file: electrode positions "
                "come from the file header, .npy arrays have none."
            )
        sh.recording_info(data, "eeg")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        path = data.source_path or Path(data.data)
        raw = sh.read_raw(path, preload=True)
        raw.pick(sh.channel_picks(raw, "eeg"))
        names = list(raw.ch_names)
        if kwargs.get("channels") is not None:
            idx = sh.select_channels(names, kwargs["channels"])
            raw.pick(idx)
        sfreq = raw.info["sfreq"]
        arr = raw.get_data().astype(np.float32)
        locs = [np.asarray(c["loc"], dtype=np.float64) for c in raw.info["chs"]]
        names = list(raw.ch_names)

        if arr.shape[0] == 0:
            raise ValidationError("No EEG channels found in recording.")

        applied_resample = sfreq != self.sfreq
        if applied_resample:
            arr = sh.resample(arr, sfreq, self.sfreq)
        arr = self._scale(arr)

        chs_info = [{"ch_name": n, "loc": loc} for n, loc in zip(names, locs, strict=True)]
        pos = self._positions(chs_info)  # (n_chans, 3) float32 or None

        n_per = int(round(self.window_s * self.sfreq))
        full = sh.window(arr, n_per)
        windows = full or [arr]  # shorter than one window -> send whole signal
        wstats = (
            window_stats(arr.shape[1], n_per) if full else window_stats(arr.shape[1], arr.shape[1])
        )
        wstats.n_windows = len(windows)
        wstats.duration_s = self.window_s
        if not full:
            wstats.incomplete = "keep"
            wstats.discarded_samples = 0
        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=self.sfreq,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(
                method="zscore",
                scope="per_channel",
                params={
                    "clip_sigma": self.clip_sigma,
                },
            ),
            normalization="per-channel z-score"
            + (f", clip ±{self.clip_sigma}σ" if self.clip_sigma else ""),
            channels=ChannelSelection(
                names=names,
                count=len(names),
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=wstats,
            geometry="electrode loc -> model coordinates",
        ).to_dict()
        feats = []
        for w in windows:
            x = torch.from_numpy(w[None]).to(self._device)
            p = (
                None
                if pos is None
                else torch.as_tensor(pos[None], dtype=torch.float32).to(self._device)
            )
            with torch.no_grad():
                out = model(x, pos=p, return_features=True)
            f = out["features"] if isinstance(out, dict) else out
            feats.append(f.detach().cpu())
        patch_dim = self._patch_dim(feats[0])
        emb = torch.cat(feats, dim=patch_dim).numpy() if len(feats) > 1 else feats[0].numpy()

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
            "sfreq": self.sfreq,
            "window_s": self.window_s,
            "upstream": self.upstream_name,
        }

    # -- subclass hooks -------------------------------------------------------

    def _positions(self, chs_info: list[dict]) -> np.ndarray | None:
        """(n_chans, 3) model-frame coordinates, or None for model default."""
        raise NotImplementedError

    def _scale(self, x: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        y = ((x - mu) / sd).astype(np.float32)
        if self.clip_sigma is not None:
            y = np.clip(y, -self.clip_sigma, self.clip_sigma)
        return y

    @staticmethod
    def _patch_dim(f) -> int:
        # features: REVE (B, ch, patches, dim) -> patch axis 2; LUNA (B, patches, dim) -> 1
        return 2 if f.ndim == 4 else 1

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
