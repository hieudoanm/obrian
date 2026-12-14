"""LuMamba adapter (Broustail & Ingolfsson et al., pulp-bio/biofoundation).

Query-unified hybrid EEG foundation model: LUNA-style patch/frequency/
position embedding and learned-query cross-attention channel unification
(6 queries x 64-d), followed by a bidirectional Mamba stack instead of
transformer blocks. Two registered variants differ in the LeJEPA pretraining
slice length: 128 patches (20 s at 256 Hz) and 300 patches (~47 s). Code is a
clean encode-path port in ``obrian/vendor/lumamba/`` (Apache-2.0 upstream —
see vendor/NOTICE) with a pure-PyTorch Mamba-1 replacing the CUDA-only
``mamba_ssm``; weights huggingface.co/PulpBio/LuMamba (CC BY-ND 4.0).

Input contract (upstream pretraining recipe, same family as LUNA/PanLUNA):
  * ``x_signal`` ``(B, C, T)`` EEG in volts, per-channel z-scored over time
    (``ChannelWiseNormalize``), 256 Hz, windows of the variant's slice count
    x 40-sample patches;
  * ``channel_locations`` ``(B, C, 3)`` — 3-D electrode coordinates resolved
    from channel *names* via MNE ``standard_1005`` (bipolar names ``A-B``
    average the two positions), min-max normalised and NeRF-encoded inside
    the model itself;
  * recording length is cropped to a multiple of the window, incomplete
    trailing samples dropped.

Encoder output: latent ``(S, 384)`` per window (S = patches), mean-pooled
over the patch axis per window — the upstream ``encode()`` representation.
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

_SFREQ = 256.0
_PATCH = 40
_MIN_PATCHES = 4
_HF_REPO = "PulpBio/LuMamba"

# variant key -> (checkpoint filename, pretraining slice count = window patches)
_VARIANTS = {
    "lejepa-128": ("LuMamba_LeJEPAOnly_128slices.safetensors", 128),
    "lejepa-300": ("LuMamba_LeJEPA_reconstruction_300slices.safetensors", 300),
}


class LumambaAdapter(BaseModelAdapter):
    variant = "lejepa-128"

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.lumamba.model import LuMambaEncoder, load_encoder_weights
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops, mne and "
                f"safetensors. {install_hint('lumamba')}"
            ) from e
        weight_file, self._slices = _VARIANTS[self.variant]
        self._weight_file = weight_file
        model = LuMambaEncoder()
        try:
            load_encoder_weights(model, self._checkpoint_path())
        except Exception as e:
            raise ValidationError(f"LuMamba checkpoint mismatch: {e}") from e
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
        if modality != "eeg":
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")
        arr, names, _ = self._eeg(data, {})
        self._check_names(names)
        if arr.shape[1] < _MIN_PATCHES * _PATCH:
            raise ValidationError(
                f"Recording too short: need >= {_MIN_PATCHES * _PATCH} samples at "
                f"{_SFREQ:g} Hz, got {arr.shape[1]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch

        arr, names, sfreq = self._eeg(data, kwargs)
        n_ch, n_times = arr.shape
        locations = self._locations(names)  # (C, 3) float32

        applied_resample = abs(sfreq - _SFREQ) > 0.5
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
            n_times = arr.shape[1]

        win = self._slices * _PATCH  # variant's pretraining slice length
        if n_times < win:
            # shorter recordings still encode — mamba is length-flexible;
            # crop to the longest patch-multiple instead.
            win = (n_times // _PATCH) * _PATCH
        if win < _MIN_PATCHES * _PATCH:
            raise ValidationError(
                f"Recording too short: need >= {_MIN_PATCHES * _PATCH} samples "
                f"at {_SFREQ:g} Hz (after resampling), got {n_times}."
            )
        n_win = n_times // win
        kept = n_times - n_win * win

        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=_SFREQ,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            scaling=Scaling(method="zscore", scope="per_channel"),
            normalization="per-channel z-score over time (upstream ChannelWiseNormalize)",
            channels=ChannelSelection(
                names=names,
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
            notes=[
                "256 Hz is the upstream pretraining rate; other rates are FFT-resampled",
                "electrode positions resolved from channel names via MNE standard_1005; "
                "min-max normalisation and NeRF encoding happen inside the model",
                f"window = {self._slices} patches x 40 samples (the variant's LeJEPA "
                "pretraining slice length); shorter inputs encode at their longest "
                "patch multiple since the mamba stack is length-flexible",
                "embedding is the mean over the 384-d patch latents of each window "
                "(upstream encode() representation)",
                "reconstruction decoder not exercised (encoder-only port); mamba_ssm "
                "replaced by a pure-PyTorch Mamba-1 — bitwise equivalence with the "
                "CUDA kernels is not guaranteed",
            ],
        ).to_dict()

        # per-channel z-score over time (upstream ChannelWiseNormalize)
        arr = arr - arr.mean(axis=1, keepdims=True)
        arr = arr / (arr.std(axis=1, keepdims=True) + 1e-8)

        embeddings = []
        latents = []
        for i in range(n_win):
            sig = arr[:, i * win : (i + 1) * win]
            x = torch.tensor(sig[None], dtype=torch.float32).to(self._device)
            locs = torch.tensor(locations[None], dtype=torch.float32).to(self._device)
            with torch.inference_mode():
                lat = model(x, locs)  # (1, S, 384)
            embeddings.append(lat.mean(dim=1)[0].float().cpu())
            latents.append(lat[0].float().cpu())

        if not embeddings:
            raise ValidationError("No usable windows after cropping to patch multiples.")
        emb = torch.stack(embeddings).numpy()
        return {
            "embeddings": emb,
            "latents": torch.stack(latents).numpy(),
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
            "checkpoint": getattr(self, "_weight_file", _VARIANTS[self.variant][0]),
            "embedding_dim": 384,
            "pretraining_slices": getattr(self, "_slices", _VARIANTS[self.variant][1]),
            "upstream": "pulp-bio/biofoundation",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_path(self) -> Path:
        weight_file = _VARIANTS[self.variant][0]
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(weight_file))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{weight_file}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, weight_file))

    @staticmethod
    def _eeg(data: BrainRecording, kwargs: dict[str, Any]) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 array, channel names, sfreq."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = LumambaAdapter._as_array(data)
                names = list(data.channel_names)
                if names and len(names) != arr.shape[0]:
                    raise ValidationError(
                        f"channel_names has {len(names)} entries but data has "
                        f"{arr.shape[0]} channels."
                    )
                return arr, names, sh.require_sfreq(data.sampling_rate, "lumamba")
            raw = sh.read_raw(path, preload=True)
            raw.pick(sh.channel_picks(raw, "eeg"))
            if kwargs.get("channels") is not None:
                idx = sh.select_channels(list(raw.ch_names), kwargs["channels"])
                raw.pick(idx)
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
        return arr, names, sh.require_sfreq(data.sampling_rate, "lumamba")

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
        if arr.ndim != 2:
            raise ValidationError(f"Expected (channels, samples) EEG, got {arr.shape}.")
        return arr

    @staticmethod
    def _locations(names: list[str]) -> np.ndarray:
        """3-D electrode positions from channel names via MNE standard_1005."""
        try:
            from obrian.vendor.panluna.modules.lead_positions import (
                get_channel_locations,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"LuMamba electrode lookup requires mne. {install_hint('lumamba')}"
            ) from e
        if not names:
            raise ValidationError(
                "LuMamba needs channel names to resolve electrode positions "
                "(standard_1005 montage); the recording has none."
            )
        try:
            locs = np.stack(get_channel_locations(names), axis=0)
        except Exception as e:
            raise ValidationError(
                f"Could not resolve electrode positions for channels {names}: {e}. "
                "LuMamba supports standard_1005 names (e.g. FP1, F3, CZ) and "
                "bipolar pairs (e.g. FP1-F7)."
            ) from e
        return locs.astype(np.float32)

    @staticmethod
    def _check_names(names: list[str]) -> None:
        if not names:
            raise ValidationError(
                "LuMamba resolves electrode positions from channel names — provide "
                "an MNE file or pass channel_names with array input."
            )


class LumambaLejepa128Adapter(LumambaAdapter):
    variant = "lejepa-128"


class LumambaLejepa300Adapter(LumambaAdapter):
    variant = "lejepa-300"
