"""DuIN adapter (braindecode port; sEEG speech-decoding model).

Intracranial EEG only, 1000 Hz, 3 s windows (3000 samples), 10 channels.
Input is z-scored per channel, matching the released checkpoints' documented
input. Caveat: the released weights are single-subject — each checkpoint was
trained on one subject's 10 bipolar channels in a fixed order, so features
from arbitrary montages are out-of-distribution.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class DuINAdapter(BraindecodeEegAdapter):
    model_class_name = "DuIN"
    modality = "ieeg"
    channel_kind = "ieeg"
    scale_fn = staticmethod(sh.scale_zscore)
    scale_name = "per-channel z-score (Du-IN documented input scale)"
    scale_method = "zscore"
    upstream_name = "braindecode/duin"
