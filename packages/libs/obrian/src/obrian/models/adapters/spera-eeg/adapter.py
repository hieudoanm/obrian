"""SPERA EEG adapter (Kim et al., NeurIPS 2026; JEPA EEG foundation model).

Code + weights: HF ``sees4321/SPERA_EEG`` (CC BY-NC 4.0). The upstream
``transformers`` custom-code files are vendored under
``obrian/vendor/spera/`` and loaded directly — no ``trust_remote_code``.

Input contract (from the model card):
  - EEG ``(C, T)`` at 200 Hz, preprocessed per upstream: per-channel
    z-score, clipped to ±15 SD. Notch 50/60 Hz and 0.5-75 Hz band-pass are
    recommended upstream but not enforced here (recorded in provenance).
  - Electrode coordinates ``(C, 3)`` resolved from channel names via the
    MNE ``standard_1005``/``colin27_1005`` montage — arbitrary montages are
    supported as long as names match the montage.
  - Non-overlapping 1 s patches (200 samples); ``C * P <= 4096`` tokens.

Output: ``last_hidden_state`` ``(B, C*P, 896)`` plus ``pooler_output``
``(B, 896)`` mean-pooled tokens. The adapter returns the pooled embedding
per whole recording (longer inputs are encoded in one forward when they
fit ``max_tokens``).
"""

from __future__ import annotations

import json
from dataclasses import fields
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
_PATCH = 200  # 1 s at 200 Hz
_MAX_TOKENS = 4096
_CLIP = 15.0
_HF_REPO = "sees4321/SPERA_EEG"
_WEIGHT_FILE = "model.safetensors"
_CONFIG_FILE = "config.json"


class SperaAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._encoder = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file

            from obrian.vendor.spera.config import EEGModelConfig
            from obrian.vendor.spera.encoder import EEGEncoder
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'spera-eeg' model requires torch, transformers, safetensors "
                f"and mne. {install_hint('spera-eeg')}"
            ) from e

        cfg_path = self._resolve_file("config.json", _CONFIG_FILE)
        raw_cfg = json.loads(cfg_path.read_text())
        known = {f.name for f in fields(EEGModelConfig)}
        cfg = EEGModelConfig(**{k: v for k, v in raw_cfg.items() if k in known})

        encoder = EEGEncoder(cfg)
        weight_path = self._resolve_file("*.safetensors", _WEIGHT_FILE)
        state = {
            k.removeprefix("encoder."): v
            for k, v in load_file(str(weight_path)).items()
            if k != "__metadata__"
        }
        encoder.load_state_dict(state, strict=True)
        encoder.to(device).eval()
        self._encoder = encoder
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._encoder = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'spera-eeg' supports eeg only, got '{modality}'.")
        arr, names, sfreq = self._eeg(data)
        if not names:
            raise ValidationError(
                "SPERA needs channel names to resolve electrode coordinates; "
                "the recording has none."
            )
        coords = self._coords(names)  # raises ValidationError on unknown names
        n_patch = int(arr.shape[1] * _SFREQ / sfreq) // _PATCH
        if n_patch < 1:
            raise ValidationError(
                f"SPERA needs at least {_PATCH} samples at {_SFREQ:.0f} Hz "
                f"(1 s); got {arr.shape[1]} samples at {sfreq} Hz."
            )
        if arr.shape[0] * n_patch > _MAX_TOKENS:
            raise ValidationError(
                f"SPERA is limited to {_MAX_TOKENS} tokens (channels x 1-s "
                f"patches); got {arr.shape[0]} x {n_patch}. Crop the recording."
            )
        del coords

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        enc = self._require_model()
        torch = self._torch
        arr, names, sfreq = self._eeg(data)

        applied_resample = sfreq != _SFREQ
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
        arr = sh.scale_zscore(arr)
        arr = np.clip(arr, -_CLIP, _CLIP).astype(np.float32)

        # whole 1-s patches only; drop the incomplete tail
        total = arr.shape[1]
        n_patch = total // _PATCH
        arr = arr[:, : n_patch * _PATCH]
        coords = self._coords(names)

        x = torch.from_numpy(arr[None]).to(self._device)
        c = torch.from_numpy(coords[None].astype(np.float32)).to(self._device)
        with torch.no_grad():
            hidden = enc(x, c)  # (1, C*P, 896)
            pooled = hidden.mean(dim=1)  # (1, 896)

        n_tokens = arr.shape[0] * n_patch
        return {
            "embeddings": pooled.cpu().numpy(),
            "tokens": hidden[0].cpu().numpy(),
            "shape": list(pooled.shape),
            "dtype": str(pooled.dtype),
            "device": str(pooled.device),
            "preprocessing": PreprocessingRecord(
                resampling=Resampling(
                    from_hz=sfreq,
                    to_hz=_SFREQ,
                    method="scipy.signal.resample" if applied_resample else None,
                    applied=applied_resample,
                ),
                scaling=Scaling(method="zscore", scope="per_channel", params={"clip": _CLIP}),
                normalization=f"per-channel z-score, clip ±{_CLIP:g} SD (upstream eval norm)",
                channels=ChannelSelection(names=names, count=len(names), mode="all"),
                windowing=Windowing(
                    window_samples=n_patch * _PATCH,
                    input_samples=total,
                    n_windows=1,
                    discarded_samples=total - n_patch * _PATCH,
                    incomplete="drop",
                    duration_s=float(n_patch),
                ),
                geometry=(
                    "electrode coords from MNE standard_1005/colin27_1005 "
                    "montage by channel name; unit-sphere normalised internally"
                ),
                notes=[
                    "expects 200 Hz input; other rates are FFT-resampled",
                    "upstream recommends notch 50/60 Hz + 0.5-75 Hz band-pass; not enforced",
                    "tokens = channels x 1-s patches; limit 4096",
                    f"n_tokens={n_tokens}, n_patches_per_channel={n_patch}",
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
            "checkpoint": _WEIGHT_FILE,
            "sfreq": _SFREQ,
            "patch_seconds": 1.0,
            "d_model": 896,
            "max_tokens": _MAX_TOKENS,
            "upstream": "sees4321/SPERA_EEG",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._encoder is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._encoder

    def _resolve_file(self, pattern: str, hf_filename: str) -> Path:
        """Local model_dir file first, else download from the HF repo."""
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(pattern))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{hf_filename}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, hf_filename))

    @staticmethod
    def _eeg(data: BrainRecording) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 array, channel names and sampling rate."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = SperaAdapter._as_array(data)
                names = list(data.channel_names)
                sfreq = sh.require_sfreq(data.sampling_rate, "spera-eeg")
                return arr, names, sfreq
            raw = sh.read_raw(path, preload=True)
            raw.pick(sh.channel_picks(raw, "eeg"))
            arr = raw.get_data().astype(np.float32)
            return arr, list(raw.ch_names), float(raw.info["sfreq"])
        arr = np.asarray(data.data, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValidationError(f"Expected (channels, samples) EEG, got {arr.shape}.")
        names = list(data.channel_names)
        sfreq = sh.require_sfreq(data.sampling_rate, "spera-eeg")
        if names and len(names) != arr.shape[0]:
            raise ValidationError(
                f"channel_names has {len(names)} entries but data has {arr.shape[0]} channels."
            )
        return arr, names, sfreq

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

    @staticmethod
    def _coords(names: list[str]) -> np.ndarray:
        """Resolve channel names to (C, 3) montage coordinates (metres)."""
        import mne

        pos = None
        for kind in ("colin27_1005", "standard_1005"):
            if kind in mne.channels.get_builtin_montages():
                pos = mne.channels.make_standard_montage(kind).get_positions()["ch_pos"]
                break
        if pos is None:
            raise ModelDependencyError("No standard_1005 montage available in MNE.")
        lookup = {k.strip().lower(): np.asarray(v, dtype=np.float64) for k, v in pos.items()}
        xyz, missing = [], []
        for n in names:
            key = n.strip().lower()
            if key in lookup:
                xyz.append(lookup[key])
            else:
                missing.append(n)
        if missing:
            raise ValidationError(
                "SPERA could not resolve electrode coordinates for channels "
                f"{missing} against the standard_1005 montage."
            )
        return np.stack(xyz)
