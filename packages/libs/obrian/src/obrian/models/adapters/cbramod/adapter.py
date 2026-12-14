"""CBraMod adapter (braindecode port, arXiv:2412.07236).

EEG only. Checkpoint: 19 channels, 200 Hz, 30 s windows (6000 samples).
The released config.json lacks signal params, so the constructor kwargs below
are required — verified against braindecode/cbramod-pretrained.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class CBraModAdapter(BraindecodeEegAdapter):
    model_class_name = "CBraMod"
    init_kwargs = {"n_chans": 19, "n_times": 6000, "sfreq": 200}
    scale_fn = staticmethod(sh.scale_uv_div100)
    scale_name = "microvolts / 100 (OpenEEGBench CBraMod norm)"
    scale_method = "uv_div100"
    upstream_name = "braindecode/cbramod"
