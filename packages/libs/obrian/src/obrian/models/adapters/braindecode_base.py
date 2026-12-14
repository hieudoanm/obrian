"""Base class for braindecode-family EEG foundation models.

Subclasses declare the model class, checkpoint repo, constructor kwargs and
preprocessing constants; the shared EEG pipeline lives in ``_shared``.
"""

from __future__ import annotations

from collections.abc import Callable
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


class BraindecodeEegAdapter(BaseModelAdapter):
    """EEG encoder via a braindecode model with ``return_features`` support."""

    # -- subclass contract ----------------------------------------------------
    model_class_name: str = ""  # e.g. "BIOT", "CBraMod", "BENDR"
    init_kwargs: dict[str, Any] = {}  # extra ctor args for from_pretrained
    scale_fn: Callable[[np.ndarray], np.ndarray] = staticmethod(sh.scale_p95)
    scale_name: str = "per-channel p95 absolute"
    scale_method: str = "p95"  # machine key for the provenance record
    upstream_name: str = "braindecode"
    modality: str = "eeg"  # manifest modality this adapter accepts
    channel_kind: str = "eeg"  # MNE pick kind: "eeg" or "ieeg"
    accept_any_channels: bool = False  # True -> n_chans not enforced
    channel_vocab: list[str] | None = None  # fixed montage; reordered by name
    channel_aliases: dict[str, str] | None = None  # upper(name) -> vocab name
    bandpass_hz: tuple[float, float] | None = None  # optional (lo, hi) Hz filter
    highpass_hz: float | None = None  # optional low-cut Hz (no high edge)
    notches_hz: list[float] | None = None  # optional line-noise notch freqs
    window_fn: Callable[[np.ndarray], np.ndarray] | None = None  # per-window op
    fnirs_pairs: bool = False  # extract via HbO/HbR pairing (fNIRS models)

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
        kwargs = dict(self.init_kwargs)
        artifact = next((a for a in self.manifest.artifacts if a.repository), None)
        if artifact is not None and artifact.filename and "filename" not in kwargs:
            kwargs["filename"] = artifact.filename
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
        sh.recording_info(data, self.channel_kind)

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        locs: list[np.ndarray] | None = None
        if self.fnirs_pairs:
            arr, ch_names, sfreq, locs = sh.extract_fnirs_locs(
                data,
                kwargs,
                None if self.accept_any_channels else (model.n_chans or None),
                model_id=self.manifest.id,
            )
        else:
            n_chans = (
                None
                if self.accept_any_channels or self.channel_vocab is not None
                else model.n_chans
            )
            arr, ch_names, sfreq, locs = sh.extract_eeg_locs(
                data, kwargs, n_chans, kind=self.channel_kind, model_id=self.manifest.id
            )
        if self.channel_vocab is not None:
            order_names = ch_names
            if self.channel_aliases:
                order_names = [
                    self.channel_aliases.get(str(n).strip().upper(), n) for n in ch_names
                ]
            arr, ch_names = sh.order_channels_to_vocab(
                arr, order_names, self.channel_vocab, self.manifest.id
            )
        applied_resample = sfreq != model.sfreq
        if applied_resample:
            arr = sh.resample(arr, sfreq, model.sfreq)
        filters: list[dict[str, Any]] = []
        if self.bandpass_hz is not None:
            arr = sh.bandpass(arr, model.sfreq, *self.bandpass_hz)
            filters.append(
                {
                    "type": "bandpass",
                    "low_hz": self.bandpass_hz[0],
                    "high_hz": self.bandpass_hz[1],
                    "method": "scipy.signal butter(4) sosfiltfilt",
                    "applied_at_hz": model.sfreq,
                }
            )
        if self.highpass_hz is not None:
            arr = sh.highpass(arr, model.sfreq, self.highpass_hz)
            filters.append(
                {
                    "type": "highpass",
                    "low_hz": self.highpass_hz,
                    "method": "scipy.signal butter(4) sosfiltfilt",
                    "applied_at_hz": model.sfreq,
                }
            )
        if self.notches_hz:
            arr = sh.notches(arr, model.sfreq, self.notches_hz)
            filters.append(
                {
                    "type": "notch",
                    "frequencies_hz": list(self.notches_hz),
                    "method": "scipy.signal iirnotch Q=30 sosfiltfilt",
                    "applied_at_hz": model.sfreq,
                }
            )
        scaled = self.scale_fn(arr)
        windows = sh.window(scaled, model.n_times)
        if self.window_fn is not None:
            windows = [self.window_fn(w) for w in windows]
        if not windows:
            raise ValidationError(
                f"Recording too short: need >= {model.n_times} samples "
                f"({model.n_times / model.sfreq:.1f} s at {model.sfreq} Hz)."
            )
        wstats = window_stats(scaled.shape[1], model.n_times)
        wstats.n_windows = len(windows)
        wstats.duration_s = model.n_times / model.sfreq
        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=model.sfreq,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(
                method=self.scale_method,
                scope=(
                    "none"
                    if self.scale_method == "none"
                    else getattr(self, "scale_scope", "per_channel")
                ),
            ),
            normalization=self.scale_name,
            channels=ChannelSelection(
                names=ch_names,
                count=len(ch_names),
                mode="explicit" if kwargs.get("channels") else "default",
            ),
            windowing=wstats,
            filters=filters,
        ).to_dict()

        batch = torch.from_numpy(np.stack(windows)).to(self._device)
        with torch.no_grad():
            out = self._forward(model, batch, ch_names, locs)
        emb = out["embedding"] if isinstance(out, dict) else out
        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(next(model.parameters()).device),
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        m = self._model
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "sfreq": getattr(m, "sfreq", None) if m else None,
            "n_chans": getattr(m, "n_chans", None) if m else None,
            "n_times": getattr(m, "n_times", None) if m else None,
            "upstream": self.upstream_name,
        }

    # -- helpers ----------------------------------------------------------------

    def _forward(self, model, batch, ch_names, locs=None):
        """Hook for models needing extra forward kwargs (e.g. ch_names, locs)."""
        return model(batch, return_features=True)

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
