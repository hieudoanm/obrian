"""Neuralace EEG Encoder adapter (114M-param EEG foundation model).

Code + weights: HF ``Neuralace-AI/eeg-encoder-41ch-120hz`` (CC BY-NC 4.0).
The upstream ``trust_remote_code`` files are vendored under
``obrian/vendor/neuralace/`` and instantiated directly.

Input contract (from the model card):
  - any scalp EEG montage; the vendored ``EEGFeatureExtractor`` performs the
    full upstream signal chain — EEG-only channels, notch 50/60 Hz,
    0.1-75 Hz band-pass, resample to 120 Hz, map channel names onto the 41
    predefined sites (spherical-spline interpolation from 3-D positions
    when fewer than 5 names match), missing sites zeroed via ``site_mask``.
  - input must be in **microvolts**; OBrian recordings in volts are
    converted (recorded in provenance).
  - the frozen SEANet+RVQ codec turns ``(41, T)`` µV @120 Hz into a
    30-fps latent; the 16-layer transformer emits ``(B, frames, 768)``.

Output: mean-pooled frame embedding ``(1, 768)`` per recording plus the
full frame sequence in ``tokens``.
"""

from __future__ import annotations

import json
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
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter

_N_SITES = 41
_SFREQ = 120.0
_HF_REPO = "Neuralace-AI/eeg-encoder-41ch-120hz"
_WEIGHT_FILE = "model.safetensors"
_CONFIG_FILE = "config.json"
_MODELING_MODULE = "obrian.vendor.neuralace.modeling_eeg_encoder"
_MODEL_CLASS = "EEGEncoderModel"
_CONFIG_EXTRA = ("patch_size", "front_end")


class NeuralaceEegAdapter(BaseModelAdapter):
    _hf_repo = _HF_REPO
    _weight_file = _WEIGHT_FILE
    _config_file = _CONFIG_FILE
    _modeling_module = _MODELING_MODULE
    _model_class = _MODEL_CLASS
    _config_extra = _CONFIG_EXTRA

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._fe = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import importlib

            import torch
            from safetensors.torch import load_file

            from obrian.vendor.neuralace.configuration_eeg import EEGEncoderConfig
            from obrian.vendor.neuralace.feature_extraction_eeg import EEGFeatureExtractor
        except ImportError as e:
            raise ModelDependencyError(
                "The 'neuralace-eeg' model requires torch, transformers, mne and "
                f"safetensors. {install_hint('neuralace-eeg')}"
            ) from e

        cfg_path = self._resolve_file("config.json", self._config_file)
        raw_cfg = json.loads(cfg_path.read_text())
        keep = {
            "codec_config",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "max_frames",
            "causal",
            "chunk_seconds",
            "max_unchunked_seconds",
            "classifier_dropout",
            *self._config_extra,
        }
        cfg = EEGEncoderConfig(**{k: v for k, v in raw_cfg.items() if k in keep})

        modeling = importlib.import_module(self._modeling_module)
        model_cls = getattr(modeling, self._model_class)
        model = model_cls(cfg)
        weight_path = self._resolve_file("*.safetensors", self._weight_file)
        state = {k: v for k, v in load_file(str(weight_path)).items() if k != "__metadata__"}
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        self._model = model
        self._fe = EEGFeatureExtractor()
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._fe = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'neuralace-eeg' supports eeg only, got '{modality}'.")
        arr, names, sfreq = self._eeg(data)
        if not names:
            raise ValidationError(
                "The Neuralace feature extractor maps channels by name (or 3-D "
                "positions for MNE files); the recording has no channel names."
            )
        if arr.shape[1] < int(_SFREQ):
            raise ValidationError(
                f"Neuralace needs at least ~1 s of EEG; got {arr.shape[1]} samples at {sfreq} Hz."
            )
        del arr, sfreq

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr, names, sfreq = self._eeg(data)

        arr_uv, scale_note = self._to_microvolts(arr, data)
        values, mask = self._fe.process(
            arr_uv, ch_names=names, sampling_rate=sfreq
        )  # (41, T) float32 µV @120 Hz, (41,) bool

        x = torch.from_numpy(values[None]).to(self._device)
        with torch.no_grad():
            out = model(input_values=x, output_hidden_states=False)
        frames = out.last_hidden_state  # (1, F, 768)
        pooled = frames.mean(dim=1)  # (1, 768)

        return {
            "embeddings": pooled.cpu().numpy(),
            "tokens": frames[0].cpu().numpy(),
            "site_mask": mask.astype(bool),
            "shape": list(pooled.shape),
            "dtype": str(pooled.dtype),
            "device": str(pooled.device),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="upstream_pipeline", scope="per_channel", params={}),
                normalization=(
                    "upstream EEGFeatureExtractor: notch 50/60 Hz, 0.1-75 Hz "
                    "band-pass, resample to 120 Hz, 41-site mapping; "
                    "models scale internally" + scale_note
                ),
                channels=ChannelSelection(names=names, count=len(names), mode="all"),
                geometry=(
                    "channel names -> 41-site montage (spherical-spline from "
                    "positions when <5 names match); missing sites zeroed"
                ),
                notes=[
                    "input converted to microvolts for the upstream extractor",
                    "trained on 4-12 s crops; longer inputs chunked internally (~10 s)",
                    "site_mask marks which of the 41 sites were observed",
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
            "n_sites": _N_SITES,
            "sfreq": _SFREQ,
            "d_model": 768,
            "frame_rate_hz": 30.0,
            "upstream": self._hf_repo,
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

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
        return Path(hf_hub_download(self._hf_repo, hf_filename))

    @staticmethod
    def _eeg(data: BrainRecording) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) array, channel names and sampling rate."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = NeuralaceEegAdapter._as_array(data)
                return (
                    arr,
                    list(data.channel_names),
                    sh.require_sfreq(data.sampling_rate, "neuralace-eeg"),
                )
            raw = sh.read_raw(path, preload=True)
            raw.pick(sh.channel_picks(raw, "eeg"))
            return (
                raw.get_data().astype(np.float32),
                list(raw.ch_names),
                float(raw.info["sfreq"]),
            )
        arr = np.asarray(data.data, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValidationError(f"Expected (channels, samples) EEG, got {arr.shape}.")
        names = list(data.channel_names)
        if names and len(names) != arr.shape[0]:
            raise ValidationError(
                f"channel_names has {len(names)} entries but data has {arr.shape[0]} channels."
            )
        return arr, names, sh.require_sfreq(data.sampling_rate, "neuralace-eeg")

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
    def _to_microvolts(arr: np.ndarray, data: BrainRecording) -> tuple[np.ndarray, str]:
        """Convert to µV for the upstream extractor.

        MNE recordings are always volts. For array inputs, honour
        ``units``/``channel_units`` metadata when it says µV; otherwise
        assume volts (OBrian's EEG convention) and record the assumption.
        """
        units = {str(u).lower() for u in (data.channel_units or []) if u}
        if data.units:
            units.add(str(data.units).lower())
        if any("uv" in u or "µv" in u or "microvolt" in u for u in units):
            return arr.astype(np.float32), ""
        return (arr * 1e6).astype(np.float32), " (input assumed volts -> x1e6 µV)"


class NeuralaceEegRawAdapter(NeuralaceEegAdapter):
    """Raw-patch variant: same architecture, reads 4-sample patches of the
    41-site signal directly instead of the codec latent
    (Neuralace-AI/eeg-encoder-41ch-120hz-raw)."""

    _hf_repo = "Neuralace-AI/eeg-encoder-41ch-120hz-raw"
    _modeling_module = "obrian.vendor.neuralace.modeling_eeg_encoder_raw"


class NeuralaceCodecAdapter(NeuralaceEegAdapter):
    """Neural codec (SEANet + 16-level RVQ): 41-site EEG -> discrete codes and
    the continuous 256-d latent at 30 fps (Neuralace-AI/eeg-codec-41ch-120hz).

    ``encode`` returns the mean-pooled latent ``(1, 256)`` plus the residual
    codebook indices ``codes`` ``(16, frames)``.
    """

    _hf_repo = "Neuralace-AI/eeg-codec-41ch-120hz"

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file

            from obrian.vendor.neuralace.configuration_eeg import EEGCodecConfig
            from obrian.vendor.neuralace.feature_extraction_eeg import EEGFeatureExtractor
            from obrian.vendor.neuralace.modeling_eeg_codec import EEGCodecModel
        except ImportError as e:
            raise ModelDependencyError(
                "The 'neuralace-codec' model requires torch, transformers, mne and "
                f"safetensors. {install_hint('neuralace-eeg')}"
            ) from e

        cfg_path = self._resolve_file("config.json", _CONFIG_FILE)
        raw_cfg = json.loads(cfg_path.read_text())
        keep = {
            "channels",
            "dim",
            "n_filters",
            "ratios",
            "t_layers",
            "t_heads",
            "t_ff",
            "context",
            "n_q",
            "codebook_size",
            "codebook_dim",
            "sampling_rate",
            "scale_uv",
            "clip",
        }
        cfg = EEGCodecConfig(**{k: v for k, v in raw_cfg.items() if k in keep})

        model = EEGCodecModel(cfg)
        weight_path = self._resolve_file("*.safetensors", _WEIGHT_FILE)
        state = {k: v for k, v in load_file(str(weight_path)).items() if k != "__metadata__"}
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        self._model = model
        self._fe = EEGFeatureExtractor()
        self._torch = torch
        self._device = device

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr, names, sfreq = self._eeg(data)

        arr_uv, scale_note = self._to_microvolts(arr, data)
        values, mask = self._fe.process(arr_uv, ch_names=names, sampling_rate=sfreq)

        x = torch.from_numpy(values[None]).to(self._device)
        with torch.no_grad():
            out = model.encode(x)  # codes (1,16,F), latent (1,256,F)
        latent = out.latent
        pooled = latent.mean(dim=-1)  # (1, 256)

        return {
            "embeddings": pooled.cpu().numpy(),
            "codes": out.eeg_codes[0].cpu().numpy(),
            "site_mask": mask.astype(bool),
            "shape": list(pooled.shape),
            "dtype": str(pooled.dtype),
            "device": str(pooled.device),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="upstream_pipeline", scope="per_channel", params={}),
                normalization=(
                    "upstream EEGFeatureExtractor: notch 50/60 Hz, 0.1-75 Hz "
                    "band-pass, resample to 120 Hz, 41-site mapping; "
                    "codec divides by scale_uv and clips" + scale_note
                ),
                channels=ChannelSelection(names=names, count=len(names), mode="all"),
                notes=[
                    "input converted to microvolts for the upstream extractor",
                    "codes: 16 residual RVQ levels x 1024 entries at 30 fps",
                    "latent: continuous 256-d pre-quantizer features at 30 fps",
                ],
            ).to_dict(),
        }
