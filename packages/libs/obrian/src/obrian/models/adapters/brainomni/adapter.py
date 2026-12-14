"""BrainOmni adapter (braindecode port of Xiao et al. 2025, NeurIPS,
arXiv:2505.18185; MIT).

EEG foundation model over a frozen BrainTokenizer + criss-cross attention.
256 Hz, 2 s windows (512 samples), ~variable channel count — the montage is
mapped onto the model's canonical EEG layout via ``model.adapt_input``.

Differences from the other braindecode adapters (why this isn't a
BraindecodeEegAdapter subclass):
  - requires a file path: ``adapt_input`` needs real sensor positions
    (``info["chs"]``), which in-memory arrays don't carry;
  - the model resamples internally when told the input ``sfreq`` — we
    resample ourselves to 256 Hz and declare ``sfreq=256`` to adapt_input.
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
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter


class BrainOmniAdapter(BaseModelAdapter):
    HF_REPO = "braindecode/brainomni-base-pretrained"

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._adapted_key: tuple | None = None

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from braindecode.models import BrainOmni
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires braindecode. "
                f"{install_hint('braindecode')}"
            ) from e
        self._model = BrainOmni.from_pretrained(self._checkpoint_ref())
        self._model.to(device).eval()
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None
        self._adapted_key = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")
        path = data.source_path or (data.data if isinstance(data.data, (str, Path)) else None)
        if path is None or not Path(path).exists():
            raise ValidationError(
                "BrainOmni requires a recording file readable by MNE with "
                "sensor positions (e.g. .fif). In-memory arrays are not "
                "supported: the montage is needed for adapt_input."
            )
        sh.recording_info(data)

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        path = data.source_path or Path(data.data)
        raw = sh.read_raw(path, preload=True)
        picks = sh.channel_picks(raw, "eeg")
        if len(picks) == 0:
            raise ValidationError("No EEG channels found in recording.")
        raw.pick(picks)
        ch_names = list(raw.ch_names)
        # raw.pick already subset info["chs"] to the selected channels.
        chs_info = [dict(c) for c in raw.info["chs"]]
        sfreq = raw.info["sfreq"]
        arr = raw.get_data().astype(np.float32)

        # Explicit channel subset selection happens before this via kwargs —
        # handled here by name on the picked channels.
        channels = kwargs.get("channels")
        if channels is not None:
            idx = sh.select_channels(ch_names, channels)
            arr = arr[idx]
            ch_names = [ch_names[i] for i in idx]
            chs_info = [chs_info[i] for i in idx]

        # Adapt montage once per unique (chs, sfreq) combo.
        key = (tuple(ch_names), round(sfreq, 3))
        if self._adapted_key != key:
            model.adapt_input(chs_info=chs_info, sfreq=float(model.sfreq))
            self._adapted_key = key

        preprocessing = {
            "resample_hz": float(model.sfreq),
            "resampled_from_hz": sfreq,
            "scale": "per-channel p95 absolute",
            "window_samples": model.n_times,
            "channels": ch_names,
            "montage_adapted": True,
        }
        if sfreq != model.sfreq:
            arr = sh.resample(arr, sfreq, float(model.sfreq))
        windows = sh.window(sh.scale_p95(arr), model.n_times)
        if not windows:
            raise ValidationError(
                f"Recording too short: need >= {model.n_times} samples "
                f"({model.n_times / model.sfreq:.1f} s at {model.sfreq} Hz)."
            )

        batch = torch.from_numpy(np.stack(windows)).to(self._device)
        with torch.no_grad():
            out = model(batch, return_features=True)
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
            "sfreq": getattr(m, "sfreq", None) if m else 256,
            "n_times": getattr(m, "n_times", None) if m else 512,
            "upstream": "OpenTSLab/BrainOmni (braindecode port)",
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
