"""S-CEReBrO adapter (Ingolfsson et al., pulp-bio/biofoundation PR #18).

Compact (2.4M-param) self-supervised masked-autoencoding EEG foundation model:
convolutional 1-second patch tokenizer, learned temporal position embeddings
plus geometry-derived channel embeddings (3-D electrode coordinates through an
MLP), and six transformer blocks with windowed alternating spatial/temporal
attention. Pretrained on TUEG + 16 public corpora. Code is an encode-path
vendoring in ``obrian/vendor/scerebro/`` (Apache-2.0 upstream — see
vendor/NOTICE) with timm replicated locally; weights
huggingface.co/PulpBio/S-CEReBrO (CC BY-ND 4.0).

Input contract (upstream pretraining recipe, make_datasets/make_tueg.py):
  * any montage up to 64 channels — the encoder is rebuilt per distinct
    channel count (all weights are channel-count-independent; strict load
    verified at every size);
  * 200 Hz — other rates are resampled; notch 60 Hz + bandpass 0.3-75 Hz,
    data converted to microvolts;
  * non-overlapping windows of up to 30 s (the pretraining slice length),
    each per-channel min-max normalised to [-1, 1]; a trailing partial window
    is encoded at its patch multiple when it holds >= 4 patches;
  * channel coordinates ``(C, 2, 3)`` — active electrode + reference. Monopolar
    montages use the upstream average-reference position AR = (0, 0, 0.2),
    matching the dominant TUEG convention; unknown electrode names fall back
    to the origin exactly as upstream's packing did.

Encoder output: contextualised tokens ``(C*P, 180)`` per window, mean-pooled
over tokens — the upstream fine-tuning pooling (``pooling_method="mean"``).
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

_SFREQ = 200.0
_PATCH = 200  # 1 s at 200 Hz — fixed by the conv tokenizer
_MAX_PATCHES = 30  # 30 s pretraining slices (positional table capacity)
_MIN_PATCHES = 4
_MAX_CHANNELS = 64
_HF_REPO = "PulpBio/S-CEReBrO"
_WEIGHT_FILE = "S_CEReBrO.safetensors"


def _electrode_coordinate(name: str) -> tuple[float, float, float]:
    """Upstream coordinate lookup: BESA angles, origin fallback for unknowns."""
    from obrian.vendor.scerebro import electrode_positions as ep

    upper = str(name).strip().upper()
    aliases = {"C4P": "CP4", "C3P": "CP3", "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    upper = aliases.get(upper, upper)
    if upper in ep.ELECTRODE_ANGLES:
        angles = ep.ELECTRODE_ANGLES[upper]
        return ep.get_electrode_3d_positions(angles["theta"], angles["phi"])
    return ep.SPECIAL_REFERENCE_POSITIONS.get(upper, (0.0, 0.0, 0.0))


class ScerebroAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._models: dict[int, Any] = {}  # channel count -> rebuilt encoder
        self._sd: dict[str, Any] | None = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, einops, mne and "
                f"safetensors. {install_hint('scerebro')}"
            ) from e
        sd = load_file(str(self._checkpoint_path()))
        self._sd = {k: v for k, v in sd.items() if not k.startswith("model_head.")}
        self._torch = torch
        self._device = device
        # smoke-build the pretrained 64-channel configuration
        self._encoder(64)

    def _encoder(self, n_channels: int):
        if n_channels in self._models:
            return self._models[n_channels]
        from obrian.vendor.scerebro import SCerebroEncoder

        model = SCerebroEncoder(
            patch_size=_PATCH,
            num_channels=n_channels,
            embed_dim=180,
            depth=6,
            num_heads=5,
            mlp_ratio=4.0,
            attention_type="windowed-alternating",
            drop_path=0.0,
            attn_drop=0.0,
            proj_drop=0.0,
            max_channels=_MAX_CHANNELS,
            max_timesteps=_MAX_PATCHES * _PATCH,
        )
        missing, unexpected = model.load_state_dict(self._sd, strict=False)
        if missing or unexpected:
            raise ValidationError(
                f"S-CEReBrO checkpoint mismatch at {n_channels} ch: "
                f"missing={missing[:3]} unexpected={unexpected[:3]}"
            )
        model.to(self._device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._models[n_channels] = model
        return model

    def unload(self) -> None:
        self._models = {}
        self._sd = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "eeg":
            raise ValidationError(f"'{self.manifest.id}' supports eeg only, got '{modality}'.")
        arr, names, sfreq = self._eeg(data, {})
        if len(names) > _MAX_CHANNELS:
            raise ValidationError(
                f"'{self.manifest.id}' supports at most {_MAX_CHANNELS} channels, got {len(names)}."
            )
        est = arr.shape[1] * (_SFREQ / sfreq)
        if est < _MIN_PATCHES * _PATCH:
            raise ValidationError(
                f"Recording too short: need >= {_MIN_PATCHES} s at {_SFREQ:g} Hz, "
                f"got ~{est / _SFREQ:.1f} s."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        torch = self._torch
        if torch is None or self._sd is None:
            raise NotLoadedError(f"Model '{self.manifest.id}' is not loaded.")

        arr, names, sfreq = self._eeg(data, kwargs)
        n_ch = arr.shape[0]

        preprocessing_filters: list[dict[str, Any]] = []
        arr = sh.notches(arr, sfreq, [60.0])
        preprocessing_filters.append({"type": "notch", "freq_hz": 60.0})
        arr = sh.bandpass(arr, sfreq, 0.3, 75.0)
        preprocessing_filters.append({"type": "bandpass", "low_hz": 0.3, "high_hz": 75.0})

        applied_resample = abs(sfreq - _SFREQ) > 0.5
        if applied_resample:
            arr = sh.resample(arr, sfreq, _SFREQ)
        n_times = arr.shape[1]

        # volts -> microvolts (upstream pretraining scaling)
        arr = arr * 1e6

        usable = (n_times // _PATCH) * _PATCH
        if usable < _MIN_PATCHES * _PATCH:
            raise ValidationError(
                f"Recording too short after resampling: need >= {_MIN_PATCHES} s, "
                f"got {n_times / _SFREQ:.1f} s."
            )
        discarded = n_times - usable

        # non-overlapping windows of up to 30 patches; trailing partial window kept
        starts = list(range(0, usable, _MAX_PATCHES * _PATCH))
        spans = []
        for s in starts:
            end = min(s + _MAX_PATCHES * _PATCH, usable)
            if (end - s) // _PATCH >= _MIN_PATCHES or not spans:
                spans.append((s, end))

        # channel coordinates: active electrode + AR reference (upstream TUEG
        # average-reference convention), BESA-angle coordinates, origin fallback
        ref = _electrode_coordinate("AR")
        coords = np.zeros((n_ch, 2, 3), dtype=np.float32)
        for i, name in enumerate(names):
            coords[i, 0, :] = _electrode_coordinate(name)
            coords[i, 1, :] = ref

        preprocessing = PreprocessingRecord(
            resampling=Resampling(
                from_hz=sfreq,
                to_hz=_SFREQ,
                method="scipy.signal.resample" if applied_resample else None,
                applied=applied_resample,
            ),
            filters=preprocessing_filters,
            scaling=Scaling(method="minmax_pm1", scope="per_channel"),
            normalization="microvolts, then per-channel min-max to [-1, 1] per window "
            "(upstream pretraining recipe)",
            channels=ChannelSelection(
                names=names,
                count=n_ch,
                mode="explicit" if kwargs.get("channels") else "all",
            ),
            windowing=Windowing(
                window_samples=_MAX_PATCHES * _PATCH,
                input_samples=n_times,
                n_windows=len(spans),
                discarded_samples=discarded,
                incomplete="encode-at-patch-multiple" if discarded else "drop",
            ),
            notes=[
                "200 Hz is the upstream pretraining rate; notch 60 Hz + bandpass "
                "0.3-75 Hz applied before resampling, matching make_tueg.py",
                "channel coordinates use upstream BESA-angle positions with the AR "
                "average-reference position for monopolar montages; unknown electrode "
                "names fall back to the origin exactly as upstream packing did",
                "encoder rebuilt per distinct channel count — all weights are "
                "channel-count-independent and strict-load at every size",
                "embedding is the mean over the 180-d tokens of each window "
                "(upstream fine-tuning pooling); MAE reconstruction head dropped",
            ],
        ).to_dict()

        encoder = self._encoder(n_ch)
        pos = torch.tensor(coords[None], dtype=torch.float32).to(self._device)

        embeddings = []
        latents = []
        for s, e in spans:
            win = arr[:, s:e]  # (C, T)
            # per-channel min-max to [-1, 1] within the window (upstream recipe)
            wmin = win.min(axis=1, keepdims=True)
            wmax = win.max(axis=1, keepdims=True)
            win = ((win - wmin) / (wmax - wmin + 1e-10) - 0.5) * 2.0
            n_patch = win.shape[1] // _PATCH
            patched = win[:, : n_patch * _PATCH].reshape(n_ch, n_patch, _PATCH)
            x = torch.tensor(patched[None], dtype=torch.float32).to(self._device)
            with torch.inference_mode():
                lat = encoder(x, pos[:, :n_ch])  # (1, C*P, 180)
            embeddings.append(lat.mean(dim=1)[0].float().cpu())
            latents.append(lat[0].float().cpu())

        emb = torch.stack(embeddings).numpy()
        # latents only stack when every window has the same token count —
        # a trailing partial window is encoded for the mean embedding but its
        # shorter token axis is reported in provenance instead.
        result_latents = None
        if len({t.shape[0] for t in latents}) == 1:
            result_latents = torch.stack(latents).numpy()
        out = {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "preprocessing": preprocessing,
            "provenance": {
                "windows": len(spans),
                "patches_per_window": [(e - s) // _PATCH for s, e in spans],
                "checkpoint": _WEIGHT_FILE,
                "reference_coordinate": "AR",
            },
        }
        if result_latents is not None:
            out["latents"] = result_latents
        return out

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": _WEIGHT_FILE,
            "embedding_dim": 180,
            "upstream": "pulp-bio/biofoundation",
        }

    # -- helpers --------------------------------------------------------------

    def _eeg(self, data: BrainRecording, kwargs: dict[str, Any]):
        return sh.extract_eeg(data, kwargs, None, model_id=self.manifest.id)

    def _checkpoint_path(self) -> Path:
        if self._model_dir is None:
            raise NotLoadedError("model directory not set")
        path = Path(self._model_dir) / _WEIGHT_FILE
        if not path.exists():
            matches = sorted(Path(self._model_dir).rglob(_WEIGHT_FILE))
            if matches:
                return matches[0]
            raise NotLoadedError(f"checkpoint {_WEIGHT_FILE} not found in {self._model_dir}")
        return path
