"""ZUNA adapter (braindecode port; EEG masked-autoencoder foundation model).

EEG only, 256 Hz, fixed 19-channel montage (colin27 positions, matched by
name). Window is 1.5 s (384 samples): ZUNA1.1 tokenizes each channel into
``n_times // 32`` patches and serializes all channels jointly, so the
sequence length is ``19 * 12 = 228`` — under the model's ``max_seqlen``
of 256. Longer windows would exceed it.

Preprocessing per the upstream inference pipeline (model card): high-pass
at 0.5 Hz, average reference per segment, then per-channel z-score. The
reference and z-score run per window (``window_fn``); the high-pass runs
on the resampled recording (``highpass_hz``).
"""

import numpy as np

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter
from obrian.models.adapters.signaljepa.adapter import _NOCHANS_19, _NOCHANS_CHS_INFO


def _car_zscore(w: np.ndarray) -> np.ndarray:
    """Average reference across channels, then per-channel z-score."""
    return sh.scale_zscore(w - w.mean(axis=0, keepdims=True))


class ZUNAAdapter(BraindecodeEegAdapter):
    model_class_name = "ZUNA"
    channel_vocab = list(_NOCHANS_19)
    highpass_hz = 0.5
    scale_fn = staticmethod(sh.scale_none)
    scale_method = "none"
    scale_name = (
        "0.5 Hz high-pass + per-window average reference and per-channel "
        "z-score (ZUNA upstream pipeline)"
    )
    window_fn = staticmethod(_car_zscore)
    init_kwargs = {"chs_info": _NOCHANS_CHS_INFO, "input_window_seconds": 1.5}
    upstream_name = "braindecode/zuna"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        return out["features"] if isinstance(out, dict) else out
