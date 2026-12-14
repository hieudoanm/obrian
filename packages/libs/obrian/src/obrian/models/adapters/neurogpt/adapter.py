"""Neuro-GPT EEG encoder adapter (Wang et al., ISBI 2024; arXiv:2311.03764).

Code: https://github.com/wenhui0206/NeuroGPT (GPL-3.0); the braindecode-style
``EEGConformer`` encoder is vendored under ``obrian/vendor/neurogpt/``
(``encoder/base.py`` + ``encoder/conformer_braindecode.py``; only the
torchinfo import was made optional — it is used solely by an introspection
helper). Weights: HF ``wenhuic/Neuro-GPT`` ``pretrained_model/pytorch_model.bin``
(318 MB; contains encoder + embedder + GPT decoder — only ``encoder.*``
keys are loaded).

Input contract (from upstream ``src/batcher/base.py`` + ``scripts/train.sh``):
  - Exactly 22 channels in the upstream fixed order
    (FP1 FP2 F7 F3 FZ F4 F8 T1 T3 C3 CZ C4 T4 T2 T5 P3 PZ P4 T6 O1 OZ O2).
  - Resampled to 250 Hz; per-channel z-score over the segment.
  - Non-overlapping-ish 2-s chunks: 500 samples with 50-sample (0.2 s)
    overlap — the encoder is chunk-independent, so all chunks are encoded
    in one batched forward.

Output: per-patch tokens ``(B*chunks, 27, 40)`` mean-pooled to
``(B, 40)`` embeddings; raw tokens are also returned.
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

_HF_REPO = "wenhuic/Neuro-GPT"
_WEIGHT_FILE = "pretrained_model/pytorch_model.bin"
_SFREQ = 250.0
_CHUNK = 500  # 2 s at 250 Hz
_OVERLAP = 50  # 0.2 s
_HOP = _CHUNK - _OVERLAP
# upstream reorder_labels order (src/batcher/base.py)
_CHANNELS_22 = [
    "FP1",
    "FP2",
    "F7",
    "F3",
    "FZ",
    "F4",
    "F8",
    "T1",
    "T3",
    "C3",
    "CZ",
    "C4",
    "T4",
    "T2",
    "T5",
    "P3",
    "PZ",
    "P4",
    "T6",
    "O1",
    "OZ",
    "O2",
]
_ALIASES = {
    "fp1": "FP1",
    "fp2": "FP2",
    "f7": "F7",
    "f3": "F3",
    "fz": "FZ",
    "f4": "F4",
    "f8": "F8",
    "t1": "T1",
    "t3": "T3",
    "t4": "T4",
    "t2": "T2",
    "t5": "T5",
    "t6": "T6",
    "c3": "C3",
    "cz": "CZ",
    "c4": "C4",
    "p3": "P3",
    "pz": "PZ",
    "p4": "P4",
    "o1": "O1",
    "oz": "OZ",
    "o2": "O2",
}


class NeuroGptAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._encoder = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.neurogpt.encoder.conformer_braindecode import (
                EEGConformer,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'neuro-gpt' model requires torch, einops, mne, numpy "
                f"and scipy. {install_hint('neuro-gpt')}"
            ) from e

        encoder = EEGConformer(
            n_outputs=1,
            n_chans=22,
            n_times=_CHUNK,
            is_decoding_mode=False,
            add_log_softmax=False,
        )
        ckpt_path = self._resolve_checkpoint()
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        enc_state = {
            k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")
        }
        missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
        if unexpected:
            raise ModelDependencyError(
                f"'{_WEIGHT_FILE}' has unexpected encoder keys: {unexpected[:5]}"
            )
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
            raise ValidationError(f"'neuro-gpt' supports eeg only, got '{modality}'.")
        arr, names, sfreq = self._eeg(data)
        self._select22(arr, names)
        n_at_250 = int(round(arr.shape[1] * _SFREQ / sfreq))
        if n_at_250 < _CHUNK:
            raise ValidationError(
                f"'neuro-gpt' needs at least {_CHUNK / _SFREQ:.1f} s of EEG at "
                f"{_SFREQ:.0f} Hz (one 2-s chunk); got {arr.shape[1] / sfreq:.1f} s."
            )

    # -- inference ----------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        encoder = self._require_model()
        torch = self._torch
        arr, names, sfreq = self._eeg(data)

        applied_resample = sfreq != _SFREQ
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
        sel_names, idx = self._select22(arr, names)
        arr = arr[idx]
        arr = sh.scale_zscore(arr)
        arr = arr.astype(np.float32)

        total = arr.shape[1]
        starts = list(range(0, total - _CHUNK + 1, _HOP))
        chunks = np.stack([arr[:, s : s + _CHUNK] for s in starts])  # (C_hop windows, 22, 500)
        # encoder.forward expects (batch, chunks, chann, time)
        x = torch.from_numpy(chunks[None]).to(self._device)
        with torch.no_grad():
            tokens = encoder(x)  # (n_chunks, n_patches, 40)
            tokens = tokens.reshape(len(starts), -1, tokens.shape[-1])
            pooled = tokens.mean(dim=(0, 1))[None]  # (1, 40)

        emb = pooled.cpu().numpy()
        return {
            "embeddings": emb,
            "tokens": tokens.cpu().numpy(),
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(self._device),
            "preprocessing": PreprocessingRecord(
                resampling=Resampling(
                    from_hz=sfreq,
                    to_hz=_SFREQ,
                    method="scipy.signal.resample" if applied_resample else None,
                    applied=applied_resample,
                ),
                scaling=Scaling(method="zscore", scope="per_channel"),
                normalization="per-channel z-score over the segment (upstream)",
                channels=ChannelSelection(names=sel_names, count=len(sel_names), mode="explicit"),
                windowing=Windowing(
                    window_samples=_CHUNK,
                    overlap_samples=_OVERLAP,
                    input_samples=total,
                    n_windows=len(starts),
                    discarded_samples=(total - (starts[-1] + _CHUNK) if starts else total),
                    incomplete="drop",
                    duration_s=float(total) / _SFREQ,
                ),
                notes=[
                    "upstream fixed 22-channel order (FP1..O2); T1/T2/OZ required",
                    "encoder is chunk-independent; chunks of 500 samples @250 Hz",
                    f"n_chunks={len(starts)}, token_grid={tokens.shape[1]}",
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
            "channels": 22,
            "chunk_samples": _CHUNK,
            "chunk_overlap": _OVERLAP,
            "d_model": 40,
            "upstream": _HF_REPO,
        }

    # -- helpers --------------------------------------------------------------

    def _require_model(self):
        if self._encoder is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._encoder

    def _resolve_checkpoint(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("*.bin"))
            hits = [h for h in hits if "pytorch_model" in h.name]
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{_WEIGHT_FILE}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE))

    def _eeg(self, data: BrainRecording) -> tuple[np.ndarray, list[str], float]:
        """Return (C, T) float32 array, channel names and sampling rate."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                arr = self._as_array(data)
                names = list(data.channel_names)
                sfreq = sh.require_sfreq(data.sampling_rate, self.manifest.id)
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
        sfreq = sh.require_sfreq(data.sampling_rate, self.manifest.id)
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
    def _select22(arr: np.ndarray, names: list[str]) -> tuple[list[str], list[int]]:
        """Map recording channels onto the upstream fixed 22-channel order."""
        if not names or len(names) != arr.shape[0]:
            raise ValidationError(
                "Neuro-GPT requires named channels to select the fixed 22-channel montage."
            )
        lookup = {}
        for i, n in enumerate(names):
            key = _ALIASES.get(n.strip().lower(), n.strip().upper())
            lookup[key] = i
        idx, missing = [], []
        for canon in _CHANNELS_22:
            if canon in lookup:
                idx.append(lookup[canon])
            else:
                missing.append(canon)
        if missing:
            raise ValidationError(
                "Neuro-GPT needs its fixed 22-channel montage; missing "
                f"channels: {missing}. Found: {names}."
            )
        return _CHANNELS_22, idx
