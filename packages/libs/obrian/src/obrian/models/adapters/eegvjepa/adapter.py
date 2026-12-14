"""EEG-VJEPA adapters (Hojjati et al., arXiv:2507.03633; MIT).

Code: https://github.com/amir-hojjati/eeg-vjepa (vendored under
``obrian/vendor/eegvjepa/`` — only the inference surface:
``vision_transformer.py`` + ``models/utils`` + ``utils/tensors.py`` +
``masks/utils.py``; import lines rewritten to relative). Weights: HF
``amir-hlp/EEG-VJEPA`` — two checkpoints, exposed as separate model IDs:

  - ``eeg-vjepa-vit-m``: ViT-Medium d=384, L=12, NH=6 (21M params),
    ``eeg_vjepa_ViT-M_4×30×4.pth.tar`` — patch (4, 30), tubelet 4,
    num_frames 32 → 512 tokens.
  - ``eeg-vjepa-vit-b``: ViT-Base d=768, L=12, NH=12 (85M params),
    ``eeg_vjepa_ViT-B_4×30×2.pth.tar`` — patch (4, 30), tubelet 2,
    num_frames 16 → 512 tokens.

Input contract (paper preprocessing, arXiv:2507.03633 §datasets):
  - Exactly the 19-channel 10-20 subset (Fp1 Fp2 F7 F3 Fz F4 F8 T3 T5
    O1 O2 T4 T6 C3 Cz C4 P3 Pz P4), resampled to 100 Hz.
  - 1-40 Hz band-pass, then channel-wise z-score (zero mean, unit SD).
  - The signal is cut into overlapping 5-s windows (19 x 500); the model
    consumes ``num_frames`` consecutive windows as a (B, 1, T, 19, 500)
    tensor — i.e. 160 s (ViT-M) or 80 s (ViT-B) of EEG per sample at
    the default 2.5-s window hop. Longer recordings are encoded as
    multiple non-overlapping groups of ``num_frames`` windows.

Output: per-token features ``(B, 512, D)``; the adapter mean-pools over
tokens → ``(B, D)`` embeddings (D=384 for ViT-M, 768 for ViT-B).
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

_HF_REPO = "amir-hlp/EEG-VJEPA"
_SFREQ = 100.0
_WINDOW = 500  # 5 s at 100 Hz
_HOP = 250  # 2.5 s hop -> 50% overlapping windows (paper uses overlap)
_CHANNELS_19 = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T3",
    "T5",
    "O1",
    "O2",
    "T4",
    "T6",
    "C3",
    "Cz",
    "C4",
    "P3",
    "Pz",
    "P4",
]
# common 10-20 aliases -> canonical names above
_ALIASES = {
    "fp1": "Fp1",
    "fp2": "Fp2",
    "f7": "F7",
    "f3": "F3",
    "fz": "Fz",
    "f4": "F4",
    "f8": "F8",
    "t3": "T3",
    "t4": "T4",
    "t5": "T5",
    "t6": "T6",
    "o1": "O1",
    "o2": "O2",
    "c3": "C3",
    "cz": "Cz",
    "c4": "C4",
    "p3": "P3",
    "pz": "Pz",
    "p4": "P4",
    "t7": "T3",
    "t8": "T4",  # 10-10 names for T3/T4
}


class _EegVjepaAdapter(BaseModelAdapter):
    """Shared implementation; subclasses fix the checkpoint + factory."""

    VARIANT = ""
    CHECKPOINT = ""
    FACTORY = ""
    NUM_FRAMES = 0
    TUBELET = 0
    EMBED_DIM = 0
    PARAMS = 0

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.eegvjepa.vision_transformer import (
                vit_base,
                vit_small,
            )
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch and numpy. "
                f"{install_hint(self.manifest.id)}"
            ) from e

        factory = {"vit_small": vit_small, "vit_base": vit_base}[self.FACTORY]
        model = factory(
            patch_size=(4, 30),
            num_frames=self.NUM_FRAMES,
            tubelet_size=self.TUBELET,
            uniform_power=True,
            use_sdpa=True,
        )
        ckpt_path = self._resolve_checkpoint()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt.get("target_encoder", ckpt)
        state = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        unexpected = [k for k in unexpected if not k.startswith("pos_embed")]
        if unexpected:
            raise ModelDependencyError(
                f"'{self.CHECKPOINT}' has unexpected keys for {self.FACTORY}: {unexpected[:5]}"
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
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")
        arr, names, sfreq = self._eeg(data)
        self._select19(arr, names)  # raises on missing channels
        n_samples_needed = (self.NUM_FRAMES - 1) * _HOP + _WINDOW
        n_at_100 = int(round(arr.shape[1] * _SFREQ / sfreq))
        if n_at_100 < n_samples_needed:
            raise ValidationError(
                f"'{self.manifest.id}' ({self.VARIANT}) needs at least "
                f"{n_samples_needed / _SFREQ:.1f} s of EEG at {_SFREQ:.0f} Hz "
                f"({self.NUM_FRAMES} x 5-s windows, {_HOP / _SFREQ:g} s hop); "
                f"got {arr.shape[1] / sfreq:.1f} s."
            )

    # -- inference ----------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr, names, sfreq = self._eeg(data)

        applied_resample = sfreq != _SFREQ
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
        sel_names, idx = self._select19(arr, names)
        arr = arr[idx]
        arr = sh.bandpass(arr, _SFREQ, 1.0, 40.0)
        arr = sh.scale_zscore(arr)
        arr = arr.astype(np.float32)

        total = arr.shape[1]
        # all window start positions with _HOP hop, 500-sample windows
        starts = list(range(0, total - _WINDOW + 1, _HOP))
        windows = np.stack([arr[:, s : s + _WINDOW] for s in starts], axis=0)  # (n_win, 19, 500)
        n_groups = len(windows) // self.NUM_FRAMES
        used = windows[: n_groups * self.NUM_FRAMES]
        groups = used.reshape(n_groups, self.NUM_FRAMES, 19, _WINDOW)
        # groups: (B, T, 19, 500) -> model input (B, 1, T, 19, 500)
        x = torch.from_numpy(np.ascontiguousarray(groups[:, None])).to(self._device)
        with torch.no_grad():
            tokens = model(x)  # (B, 512, D)
            pooled = tokens.mean(dim=1)  # (B, D)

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
                filters=[
                    {
                        "type": "bandpass",
                        "low": 1.0,
                        "high": 40.0,
                        "order": 4,
                        "method": "scipy.signal.butter+sosfiltfilt",
                    }
                ],
                scaling=Scaling(method="zscore", scope="per_channel"),
                normalization="1-40 Hz band-pass then per-channel z-score (paper)",
                channels=ChannelSelection(names=sel_names, count=len(sel_names), mode="explicit"),
                windowing=Windowing(
                    window_samples=_WINDOW,
                    overlap_samples=_WINDOW - _HOP,
                    input_samples=total,
                    n_windows=len(starts),
                    discarded_samples=(total - (starts[-1] + _WINDOW) if starts else total),
                    incomplete="drop",
                    duration_s=float(total) / _SFREQ,
                ),
                notes=[
                    f"variant={self.VARIANT}: num_frames={self.NUM_FRAMES}, "
                    f"tubelet={self.TUBELET}, patch=(4,30), img=(19,500)@100Hz",
                    f"groups={n_groups} x {self.NUM_FRAMES} windows per sample",
                    "exactly the 19-channel 10-20 subset required",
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
            "checkpoint": self.CHECKPOINT,
            "sfreq": _SFREQ,
            "channels": 19,
            "num_frames": self.NUM_FRAMES,
            "tubelet": self.TUBELET,
            "patch": [4, 30],
            "d_model": self.EMBED_DIM,
            "params": self.PARAMS,
            "upstream": _HF_REPO,
        }

    # -- helpers --------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _resolve_checkpoint(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("*.pth.tar"))
            hits = [h for h in hits if self.VARIANT.lower() in h.name.lower()]
            if hits:
                return hits[0]
            if len(hits := sorted(self._model_dir.rglob("*.pth.tar"))) == 1:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{self.CHECKPOINT}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(_HF_REPO, self.CHECKPOINT))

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
    def _select19(arr: np.ndarray, names: list[str]) -> tuple[list[str], list[int]]:
        """Map recording channels onto the canonical 19-channel 10-20 set."""
        if not names or len(names) != arr.shape[0]:
            raise ValidationError(
                "EEG-VJEPA requires named channels to select the canonical 19-channel 10-20 subset."
            )
        lookup = {}
        for i, n in enumerate(names):
            key = _ALIASES.get(n.strip().lower(), n.strip())
            lookup[key] = i
        idx, missing = [], []
        for canon in _CHANNELS_19:
            if canon in lookup:
                idx.append(lookup[canon])
            else:
                missing.append(canon)
        if missing:
            raise ValidationError(
                "EEG-VJEPA needs exactly the 19-channel 10-20 subset; missing "
                f"channels: {missing}. Found: {names}."
            )
        return _CHANNELS_19, idx


class EegVjepaMAdapter(_EegVjepaAdapter):
    """EEG-VJEPA ViT-Medium (4x30x4): 21M params, 32 frames x 5 s."""

    VARIANT = "vit-m"
    CHECKPOINT = "eeg_vjepa_ViT-M_4×30×4.pth.tar"
    FACTORY = "vit_small"
    NUM_FRAMES = 32
    TUBELET = 4
    EMBED_DIM = 384
    PARAMS = 21_000_000


class EegVjepaBAdapter(_EegVjepaAdapter):
    """EEG-VJEPA ViT-Base (4x30x2): 85M params, 16 frames x 5 s."""

    VARIANT = "vit-b"
    CHECKPOINT = "eeg_vjepa_ViT-B_4×30×2.pth.tar"
    FACTORY = "vit_base"
    NUM_FRAMES = 16
    TUBELET = 2
    EMBED_DIM = 768
    PARAMS = 85_000_000
