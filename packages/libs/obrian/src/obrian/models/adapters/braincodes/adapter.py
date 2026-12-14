"""BrainCodes adapter (Microsoft, MIT — compact EEG foundation model).

Upstream: github.com/microsoft/BrainCodes — a factorized time/channel
transformer over frozen BioCodec RVQ tokens, pretrained with a masked-code
objective on HBN-EEG (~820 h). The backbone is montage-agnostic: electrode
identity enters through rotary channel positional encoding of 3D coordinates,
so any layout within the 10-05 system works without retraining. Both the
``braincodes`` package and the minimal inference subset of the separately
distributed BioCodec tokenizer (github.com/klean2050/BioCodec-release, MIT)
are vendored under ``obrian/vendor/braincodes/``.

Input contract (MODEL_CARD.md, not invented):
  - multi-channel EEG at 250 Hz, channel names resolvable in the MNE
    standard_1005 montage;
  - pretraining parity preprocessing: 0.5-100 Hz band-pass, 60/120 Hz notch,
    per-channel median/MAD normalization clipped to ±20 *before*
    segmentation (so ``embed(normalize=False)`` — the API default z-score
    would apply a second, different normalization);
  - pretraining windows ranged 2-30 s; we use non-overlapping 10 s windows.

Output: ``pool="mean"`` bottleneck embedding — mean over time and channels
of the deepest hourglass tap, the representation every reported upstream
result is measured on — 128-d per window, montage-independent in shape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    ValidationError,
)
from obrian.core.release import install_hint
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_SFREQ = 250.0
_WINDOW_SECONDS = 10
_WINDOW = int(_SFREQ * _WINDOW_SECONDS)  # 2500 samples


def scale_median_mad_clip20(arr: np.ndarray) -> np.ndarray:
    """Per-channel median/MAD robust normalization clipped to +/-20.

    Matches the BrainCodes pretraining pipeline (median and median absolute
    deviation over the continuous signal, values limited to [-20, 20]).
    MAD is scaled by 1.4826 to be a consistent estimator of the standard
    deviation, with a floor against flat channels.
    """
    x = arr.astype(np.float32, copy=True)
    med = np.median(x, axis=-1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=-1, keepdims=True) * 1.4826
    x = (x - med) / np.maximum(mad, 1e-6)
    return np.clip(x, -20.0, 20.0)


class BrainCodesAdapter(BraindecodeEegAdapter):
    accept_any_channels = True
    scale_fn = staticmethod(scale_median_mad_clip20)
    scale_name = (
        "per-channel median/MAD robust normalization clipped to +/-20 "
        "(BrainCodes pretraining pipeline; embed normalize=False)"
    )
    scale_method = "median_mad_clip20"
    bandpass_hz = (0.5, 100.0)
    notches_hz = [60.0, 120.0]
    upstream_name = "microsoft/braincodes"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The '{self.manifest.id}' model requires torch, mne and einops. "
                f"{install_hint('braincodes')}"
            ) from e
        try:
            from obrian.vendor.braincodes.braincodes.api import BrainCodesModel
        except ImportError as e:
            raise ModelDependencyError(
                f"The vendored BrainCodes package failed to import ({e}). "
                f"{install_hint('braincodes')}"
            ) from e

        weights = self._resolve_weight("braincodes.pt")
        codec = self._resolve_weight("biocodec_ckpt.pt")
        # The wrapper binds one montage per instance, but the backbone is
        # channel-count agnostic (``set_coords`` re-addresses electrodes by
        # position); construct with a single placeholder channel and rebind
        # coordinates per encode.
        model = BrainCodesModel.from_pretrained(
            ["Fpz"],
            weights=weights,
            codec_ckpt=codec,
            device=device,
        )
        backbone = model.backbone
        # store the backbone (an nn.Module) rather than the wrapper: the
        # shared encode pipeline reads sfreq/n_times/n_chans and parameters
        # off self._model
        backbone.sfreq = _SFREQ
        backbone.n_times = _WINDOW
        backbone.n_chans = None
        self._model = backbone
        self._torch = torch
        self._device = device

    # -- inference ---------------------------------------------------------

    def _forward(self, model, batch, ch_names, locs=None):
        torch = self._torch
        coords = self._channel_coords(ch_names, locs)
        model.set_coords(coords)
        x = batch.to(torch.float32)
        with torch.no_grad():
            # tokenize inline (BrainCodesModel.tokenize with normalize=False):
            # the median/MAD normalization is already applied by scale_fn,
            # matching the pretraining pipeline — a second z-score here would
            # diverge from it
            codes = model.tokenizer.tokenize(x)
            out = model(codes, already_tokenized=True)
        return out["bottleneck_per_chan"].mean(dim=1)

    # -- helpers -----------------------------------------------------------

    def _channel_coords(self, ch_names, locs) -> np.ndarray:
        try:
            from obrian.vendor.braincodes.braincodes.channels import coords_from_names
        except ImportError as e:
            raise ModelDependencyError(
                f"Channel-name coordinate lookup requires mne. {install_hint('braincodes')}"
            ) from e
        try:
            return coords_from_names(list(ch_names))
        except Exception as name_error:
            # Fall back to digitized positions for names the montage does not know.
            if locs is None:
                raise ValidationError(
                    f"'{self.manifest.id}' could not resolve 3D coordinates for the "
                    f"channel names ({name_error}) — BrainCodes needs standard 10-05 "
                    "names or digitized electrode positions in the recording."
                ) from name_error
            coords = np.zeros((len(ch_names), 3), dtype=np.float64)
            for i, loc in enumerate(locs[: len(ch_names)]):
                arr = np.asarray(loc, dtype=np.float64)[:3]
                if np.isfinite(arr).all() and np.abs(arr).sum() > 1e-9:
                    coords[i] = arr
                else:
                    raise ValidationError(
                        f"'{self.manifest.id}' could not resolve 3D coordinates for "
                        f"channel '{ch_names[i]}' — BrainCodes needs standard 10-05 "
                        "names or digitized electrode positions in the recording."
                    ) from name_error
            return coords

    def _resolve_weight(self, name: str) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob(name))
            if hits:
                return hits[0]
        raise ValidationError(
            f"BrainCodes weight file '{name}' not found under {self._model_dir}. "
            f"Run `obrian pull {self.manifest.id}` first."
        )
