"""LEAD adapter (DL4mHealth/LEAD, TMLR 2026, CC BY-NC-SA 4.0 — non-commercial).

LEAD is a channel-count-agnostic EEG foundation model pretrained for
Alzheimer's-disease detection on 2,238 subjects (427.81 h across 11 datasets):
50-sample non-overlapping patches are linearly embedded per channel, summed
with learnable temporal positions, dataset-aware 3D electrode-coordinate
embeddings and sampling-rate embeddings, then encoded by 12 gated
temporal+spatial attention layers (d_model 128). The upstream ``encode()``
representation — mean over channels of the last temporal patch token per
channel, GELU + dropout applied in eval mode (dropout is a no-op) — is the
canonical embedding: 128-d.

The vendored inference modules live under ``obrian/vendor/lead/``
(CC BY-NC-SA 4.0, license text included). Electrode-coordinate buffers are
non-persistent upstream by design, so the model is (re)built per distinct
channel set with the recording's own montage — construction is cheap
(3.3M params) and the backbone weights reload from the same state dict.

Input contract (upstream ``MultiDataset`` loaders):
  - continuous EEG, any length and channel count; channel names must resolve
    in MNE's standard_1005 montage (legacy T3/T4/T5/T6 aliases are remapped
    to T7/T8/P7/P8 and reference leads A1/A2/M1/M2 are dropped, matching the
    registry's other montage-aware adapters);
  - sampling rate must be one of the pretrained rates {200, 100, 50} Hz —
    input is resampled to the nearest supported rate (ratio-wise);
  - per-channel z-score over time (upstream ``normalize_batch_ts``; the
    bandpass call is commented out in every upstream dataset loader);
  - no windows: the whole recording is encoded in one pass (patches of 50
    samples, zero-padded tail upstream-style replicate padding).

Output: 128-d embedding per recording (upstream probe representation ``h``).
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
from obrian.models.base import BaseModelAdapter

from .. import _shared as sh

_RATES = (200, 100, 50)  # pretrained sampling-rate embeddings (Hz)
_PATCH = 50  # patch_len = stride upstream
# legacy 10-20 names -> modern standard_1005 equivalents (same positions)
_ALIASES = {"t3": "t7", "t4": "t8", "t5": "p7", "t6": "p8"}
_DROP = {"a1", "a2", "m1", "m2", "ref", "gnd", "cz ref"}


def _nearest_rate(sfreq: float) -> int:
    return min(_RATES, key=lambda r: abs(np.log(sfreq / r)))


class LeadAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._torch = None
        self._device = "cpu"
        self._state = None
        self._models: dict[tuple[str, ...], Any] = {}  # channel-set -> built model

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.lead.lead_model import Model  # noqa: F401
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, mne and einops. "
                f"{install_hint('lead')}"
            ) from e
        from obrian.core.device import detect_device

        self._device = detect_device(device).resolved
        state = torch.load(str(self._checkpoint_path()), map_location="cpu", weights_only=False)
        if (
            not isinstance(state, dict)
            or "encoder.attn_layers.0.attention.temporal_attention.query_projection.weight"
            not in state
        ):
            raise ValidationError(
                f"LEAD checkpoint at {self._checkpoint_path()} does not look like the "
                "pretrained backbone state dict."
            )
        self._state = {k: v for k, v in state.items()}
        self._torch = torch

    def unload(self) -> None:
        self._models = {}
        self._state = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        torch = self._require_torch()
        arr, names, sfreq = sh.extract_eeg(data, kwargs, None, model_id=self.manifest.id)
        sfreq = sh.require_sfreq(sfreq, self.manifest.id)
        arr = np.asarray(arr, dtype=np.float32)  # (channels, samples)

        names, arr = self._resolve_channels(names, arr)

        target_rate = _nearest_rate(sfreq)
        resampled = False
        if abs(sfreq - target_rate) > 1e-9:
            arr = sh.resample(arr, sfreq, float(target_rate))
            resampled = True

        # per-channel z-score over time (upstream normalize_batch_ts) — units cancel
        arr = sh.scale_zscore(arr)

        model = self._model_for(tuple(names))
        x = torch.from_numpy(arr.T[None].copy()).to(self._device)  # (1, T, C) upstream layout
        label_id = torch.tensor(
            [[0, 0, target_rate, 0]], device=x.device
        )  # [disease, subject, fs, dataset]

        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=float(sfreq),
                to_hz=float(target_rate),
                method="scipy.signal.resample" if resampled else None,
                applied=resampled,
            ),
            scaling=Scaling(method="zscore_per_channel", scope="per_channel", params={}),
            normalization=(
                "per-channel z-score over time (upstream normalize_batch_ts; upstream "
                "bandpass call is disabled in every dataset loader)"
            ),
            channels=ChannelSelection(names=list(names), count=len(names), mode="all"),
            windowing=Windowing(
                window_samples=int(arr.shape[1]),
                input_samples=int(arr.shape[1]),
                n_windows=1,
                discarded_samples=0,
                incomplete="pad",
                duration_s=float(arr.shape[1]) / target_rate,
                overlap_samples=0,
            ),
            geometry=(
                "per-recording 3D electrode coordinates from MNE standard_1005 "
                "(upstream dataset-aware montage contract)"
            ),
            notes=[
                f"sampling-rate embedding for {target_rate} Hz (pretrained rates: 200/100/50)",
                "embedding = mean over channels of last-patch token per channel "
                "(upstream encode() probe representation h)",
            ],
        ).to_dict()

        with torch.no_grad():
            emb = model.encode(x, label_id).float()
        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": self._device,
            "preprocessing": preprocessing,
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "embedding_dim": 128,
            "patch_len": _PATCH,
            "supported_rates": list(_RATES),
            "upstream": "DL4mHealth/LEAD",
        }

    # -- helpers ----------------------------------------------------------------

    def _model_for(self, names: tuple[str, ...]):
        """Build (or reuse) the backbone with this recording's montage registered."""
        if names in self._models:
            return self._models[names]
        from obrian.vendor.lead.lead_model import Model

        class _Cfg:
            task_name = "pretrain"  # encode() is standalone; no classifier needed
            output_attention = False
            patch_len = _PATCH
            stride = _PATCH
            enc_in = len(names)  # downstream-only constraint, unused here
            d_model = 128
            d_ff = 256
            n_heads = 8
            e_layers = 12
            dropout = 0.1
            activation = "gelu"
            num_class = 2
            augmentations = "none"
            channel_names_by_id = {0: list(names)}
            montage_by_id = {0: "standard_1005"}
            use_sampling_embedding = True
            sampling_rate_to_id = {200: 0, 100: 1, 50: 2}

        model = Model(_Cfg())
        missing, unexpected = model.load_state_dict(self._state, strict=False)
        allowed = {f"projection_head.{i}.{k}" for i in (0, 3) for k in ("weight", "bias")}
        if set(missing) - allowed or unexpected:
            raise ValidationError(
                f"LEAD checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        model.to(self._device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._models[names] = model
        return model

    @staticmethod
    def _resolve_channels(names: list[str], arr: np.ndarray):
        """Drop reference leads, remap legacy aliases, verify montage coverage."""
        import mne

        pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
        known = {n.lower() for n in pos}
        keep, out_names, dropped, remapped = [], [], [], []
        for i, n in enumerate(names):
            low = n.lower()
            if low in _DROP:
                dropped.append(n)
                continue
            mapped = _ALIASES.get(low, low)
            if mapped not in known:
                raise ValidationError(
                    f"Channel '{n}' is not in MNE standard_1005 — LEAD needs real "
                    "electrode names for its 3D coordinate embedding."
                )
            if mapped != low:
                remapped.append(f"{n}->{mapped}")
            keep.append(i)
            # canonical montage casing
            canon = next(k for k in pos if k.lower() == mapped)
            out_names.append(canon)
        if not keep:
            raise ValidationError("LEAD: no usable EEG channels after montage resolution.")
        return out_names, arr[keep]

    def _require_torch(self):
        if self._torch is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._torch

    def _checkpoint_path(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("checkpoint.pth"))
            if hits:
                return hits[0]
        raise NotLoadedError(
            f"LEAD checkpoint not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )
