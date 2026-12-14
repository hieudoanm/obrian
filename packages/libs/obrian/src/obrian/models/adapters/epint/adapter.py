"""EpiNT adapter (braindecode port of Zhang et al. 2025).

EEG only, 256 Hz, 12 s windows (3072 samples). Channel-independent: any
montage works — each channel is encoded alone and class tokens averaged
(internal ``instance_norm``). Scale: volts -> microvolts (authors' documented
preparation; the model does not rescale beyond instance norm).
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class EpiNTAdapter(BraindecodeEegAdapter):
    model_class_name = "EpiNT"
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_uv)
    scale_name = "volts -> microvolts (EpiNT author preparation)"
    scale_method = "uv"
    upstream_name = "braindecode/epint"
