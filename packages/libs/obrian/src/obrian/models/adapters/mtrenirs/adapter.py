"""MtReNIRS adapter (braindecode port; fNIRS foundation model).

fNIRS only, 10 Hz, 10 s windows (100 samples = one token window per
chromophore channel). Any number of HbO/HbR pairs — channels are
interleaved ``[HbO_1, HbR_1, ...]`` and each channel's canonical
coordinate ``u_c = [x, y, z, chromophore]`` is passed per encode.

Preprocessing per the model docs: HbO/HbR band-passed to 0.01-0.5 Hz and
z-scored per channel. Upstream also converts optical density to
concentration via the modified Beer-Lambert law; OBrian consumes MNE
concentration channels, so that stage is assumed already applied.

Deviation: upstream aligns each S-D pair to its 10-05 slot
(``mtrenirs.alignment.align``) before reading ``loc[:3]``; OBrian passes
the channel position as recorded instead.
"""

import numpy as np

from obrian.core.exceptions import ValidationError
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

# Pretraining-corpus standardization constants (model config defaults).
_COORDINATE_CENTER = np.array(
    [0.00021245056996122003, -0.022675372660160065, 0.020025914534926414],
    dtype=np.float32,
)
_COORDINATE_SCALE = 0.09265176206827164


class MtReNIRSAdapter(BraindecodeEegAdapter):
    model_class_name = "MtReNIRS"
    modality = "fnirs"
    channel_kind = "fnirs"
    accept_any_channels = True
    fnirs_pairs = True
    bandpass_hz = (0.01, 0.5)
    scale_fn = staticmethod(sh.scale_zscore)
    scale_method = "zscore"
    scale_name = "per-channel z-score (MtReNIRS documented input norm)"
    upstream_name = "braindecode/mtrenirs"

    def _forward(self, model, batch, ch_names, locs=None):
        if locs is None or any(loc is None for loc in locs):
            raise ValidationError(
                f"'{self.manifest.id}' needs channel positions: pass an MNE "
                "file whose channels carry loc[:3] coordinates (metres)."
            )
        center = np.asarray(
            getattr(model, "coordinate_center", _COORDINATE_CENTER), dtype=np.float32
        )
        scale = float(getattr(model, "coordinate_scale", _COORDINATE_SCALE))
        coords = np.full((len(locs), 4), np.nan, dtype=np.float32)
        for i, loc in enumerate(locs):
            pos = np.asarray(loc[:3], dtype=np.float32)
            if np.any(pos):
                coords[i, :3] = (pos - center) / scale
            coords[i, 3] = 0.0 if i % 2 == 0 else 1.0  # interleaved HbO, HbR
        t = self._torch.as_tensor(coords).to(batch.device)
        out = model(batch, return_features=True, coordinates=t)
        return out["features"] if isinstance(out, dict) else out
