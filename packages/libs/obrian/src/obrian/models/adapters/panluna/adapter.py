"""PanLUNA adapter (Zelic et al. 2026, arXiv:2604.04297; pulp-bio/biofoundation).

Query-unified multimodal biosignal model (EEG/ECG/PPG) — OBrian exposes the
EEG path only. Code vendored from github.com/pulp-bio/biofoundation
(Apache-2.0 — see vendor/NOTICE); weights huggingface.co/PulpBio/PanLUNA
``PanLUNA.safetensors`` (5.4M params, CC BY-ND 4.0), pre-trained on ~40k h
of EEG/ECG/PPG with masked-patch reconstruction.

Input contract (upstream pretraining recipe):
  * ``x_signal`` ``(B, C, T)`` EEG in volts, per-channel z-scored over time
    (``ChannelWiseNormalize``), 256 Hz, 5-s pieces (1280 samples = 40
    patches of ``patch_size=32``).
  * ``channel_locations`` ``(B, C, 3)`` — 3-D electrode coordinates resolved
    from channel *names* via MNE ``standard_1005`` (``get_channel_locations``);
    bipolar names ``A-B`` average the two electrode positions. Positions come
    from the montage, not the recording header, so ``.npy``/``from_array``
    inputs work as long as channel names resolve.
  * ``sensor_type`` ``(B, C)`` long — 1 for EEG (0=ECG, 2=PPG upstream).

Encoder output: latent ``(B, T//32, num_queries*embed_dim = 4*64 = 256)`` —
mean-pooled over the patch axis per window. The reconstruction decoder is
not exercised (``num_classes=0`` checkpoint; ``channel_names`` indices are
only needed by the decoder path).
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
_PATCH = 32
_WIN = 1280  # 5 s at 256 Hz = 40 patches, the upstream pretraining piece length
_MIN_PATCHES = 4  # need >= 4 patches (128 samples) for a meaningful latent
_HF_REPO = "PulpBio/PanLUNA"
_WEIGHT_FILE = "PanLUNA.safetensors"
_INIT = {
    "patch_size": _PATCH,
    "embed_dim": 64,
    "num_heads": 2,
    "depth": 6,
    "num_queries": 4,
    "mlp_ratio": 4.0,
    "num_classes": 0,
}


class PanlunaAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file

            from obrian.vendor.panluna.panluna import PanLUNA
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'panluna' model requires torch, einops, timm, mne, "
                f"rotary-embedding-torch and safetensors. {install_hint('panluna')}"
            ) from e
        model = PanLUNA(**_INIT)
        state = load_file(str(self._checkpoint_path()))
        # Lightning checkpoint: strip the leading "model." prefix.
        state = {(k[len("model.") :] if k.startswith("model.") else k): v for k, v in state.items()}
        # Decoder-side params (decoder_head.*, channel_emb.*) are not used by
        # the encoder path and their vocab size drifted upstream — exempt them.
        decoder_prefixes = ("decoder_head.", "channel_emb.")
        enc_state = {k: v for k, v in state.items() if not k.startswith(decoder_prefixes)}
        missing, unexpected = model.load_state_dict(enc_state, strict=False)
        missing = [k for k in missing if not k.startswith(decoder_prefixes)]
        if missing or unexpected:
            raise ValidationError(
                f"PanLUNA checkpoint mismatch — missing: {missing[:5]}, "
                f"unexpected: {unexpected[:5]}."
            )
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
            raise ValidationError(f"'panluna' supports eeg only, got '{modality}'.")
        arr, names, _ = self._eeg(data, {})
        self._check_names(names)
        if arr.shape[1] == 0:
            raise ValidationError("Recording has no time points.")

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
        n_times = (n_times // _PATCH) * _PATCH
        if n_times < _MIN_PATCHES * _PATCH:
            raise ValidationError(
                f"Recording too short: need >= {_MIN_PATCHES * _PATCH} samples "
                f"at {_SFREQ:g} Hz (after resampling), got {n_times}."
            )

        win = min(_WIN, n_times)
        win -= win % _PATCH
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
                "electrode positions resolved from channel names via MNE standard_1005",
                "sensor_type=1 (EEG) for all channels",
                "embedding is the mean over the 256-d patch latents of each window",
                "reconstruction decoder not exercised (encoder-only use)",
            ],
        ).to_dict()

        # Per-channel z-score over time (upstream ChannelWiseNormalize).
        arr = arr - arr.mean(axis=1, keepdims=True)
        arr = arr / (arr.std(axis=1, keepdims=True) + 1e-8)

        embeddings = []
        for i in range(n_win):
            sig = arr[:, i * win : (i + 1) * win]
            if sig.shape[1] < _MIN_PATCHES * _PATCH:
                continue
            x = torch.tensor(sig[None], dtype=torch.float32).to(self._device)
            locs = torch.tensor(locations[None], dtype=torch.float32).to(self._device)
            sensors = torch.ones(1, n_ch, dtype=torch.long, device=self._device)
            with torch.inference_mode():
                lat = self._encode_latent(model, x, locs, sensors)
            embeddings.append(lat.mean(dim=1)[0].float().cpu())

        if not embeddings:
            raise ValidationError("No usable windows after cropping to patch multiples.")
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
            "embedding_dim": 256,
            "n_patches_per_5s": _WIN // _PATCH,
            "upstream": "pulp-bio/biofoundation",
        }

    # -- helpers ----------------------------------------------------------------

    @staticmethod
    def _encode_latent(model, x, channel_locations, sensor_type):
        """Encoder path only — mirrors PanLUNA.forward up to ``x_latent``."""
        from einops import rearrange

        B = x.shape[0]
        tokens, _, _ = model.prepare_tokens(x, channel_locations, sensor_type, mask=None)
        tokens, _ = model.cross_attn(tokens)
        tokens = rearrange(tokens, "(B t) Q D -> B t (Q D)", B=B)
        for blk in model.blocks:
            tokens = blk(tokens)
        return model.norm(tokens)  # (B, num_patches, num_queries*embed_dim)

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("*.safetensors"))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{_WEIGHT_FILE}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE))

    @staticmethod
    def _eeg(data: BrainRecording, kwargs: dict[str, Any]) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 volts/units array, channel names, sfreq."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = PanlunaAdapter._as_array(data)
                names = list(data.channel_names)
                if names and len(names) != arr.shape[0]:
                    raise ValidationError(
                        f"channel_names has {len(names)} entries but data has "
                        f"{arr.shape[0]} channels."
                    )
                return arr, names, sh.require_sfreq(data.sampling_rate, "panluna")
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
        return arr, names, sh.require_sfreq(data.sampling_rate, "panluna")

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
                f"PanLUNA electrode lookup requires mne. {install_hint('panluna')}"
            ) from e
        if not names:
            raise ValidationError(
                "PanLUNA needs channel names to resolve electrode positions "
                "(standard_1005 montage); the recording has none."
            )
        try:
            locs = np.stack(get_channel_locations(names), axis=0)
        except Exception as e:
            raise ValidationError(
                f"Could not resolve electrode positions for channels {names}: {e}. "
                "PanLUNA supports standard_1005 names (e.g. FP1, F3, CZ) and "
                "bipolar pairs (e.g. FP1-F7)."
            ) from e
        return locs.astype(np.float32)

    @staticmethod
    def _check_names(names: list[str]) -> None:
        if not names:
            raise ValidationError("PanLUNA needs channel names to resolve electrode positions.")
