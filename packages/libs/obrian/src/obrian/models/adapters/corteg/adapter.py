"""CORTEG adapter (braindecode port; intracranial EEG foundation model).

Intracranial EEG only, 128 Hz, 1 s windows (128 samples), 8 channels.
Electrode positions are read per encode from the recording's ``loc[:3]``
(metres) and passed as ``pos`` — CORTEG has no fixed montage.

Preprocessing per the model docs: the low-frequency stream ``x`` is
z-scored per channel. The optional high-gamma stream ``x_hi`` (70-200 Hz
Hilbert envelope at 200 Hz) cannot be reproduced here because OBrian
resamples each recording to the model's single ``sfreq`` (128 Hz) before
forward; the model then runs its documented low-frequency-only ablation.
"""

import numpy as np

from obrian.core.exceptions import ValidationError
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class CORTEGAdapter(BraindecodeEegAdapter):
    model_class_name = "CORTEG"
    modality = "ieeg"
    channel_kind = "ieeg"
    scale_fn = staticmethod(sh.scale_zscore)
    scale_method = "zscore"
    scale_name = "per-channel z-score (CORTEG documented stream norm)"
    upstream_name = "braindecode/corteg"

    def _forward(self, model, batch, ch_names, locs=None):
        if locs is None or any(loc is None for loc in locs):
            raise ValidationError(
                f"'{self.manifest.id}' needs electrode positions: pass an MNE "
                "file whose channels carry loc[:3] coordinates (metres)."
            )
        pos = self._torch.as_tensor(
            np.stack([np.asarray(loc[:3], dtype=np.float32) for loc in locs])
        ).to(batch.device)
        out = model(batch, pos=pos, return_features=True)
        return out["features"] if isinstance(out, dict) else out
