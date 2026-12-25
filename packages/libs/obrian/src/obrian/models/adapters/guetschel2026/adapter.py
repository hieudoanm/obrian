"""Guetschel2026 adapter (EEG masking-geometry study checkpoints).

The 58 eeg-fm-masking checkpoints share one 12.7M-parameter encoder: 1 s
overlapping patch embedding plus a four-layer transformer over channel x patch
tokens, with fixed sinusoidal electrode-position/time encoding. The backbone
is position-aware, but positions are baked into the model at construction, so
this adapter uses a fixed standard 19-channel colin27/10-20 montage (the same
montage table as the other fixed-position braindecode adapters).

Input contract: EEG only, 200 Hz, volts, 5 s windows. No external scaling —
the model performs the upstream volts->microvolts conversion, median channel
standard-deviation division and +/-15 sigma clipping internally.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter
from obrian.models.adapters.signaljepa.adapter import _NOCHANS_19, _NOCHANS_CHS_INFO


class Guetschel2026Adapter(BraindecodeEegAdapter):
    model_class_name = "Guetschel2026"
    channel_vocab = list(_NOCHANS_19)
    scale_fn = staticmethod(sh.scale_none)
    scale_method = "none"
    scale_name = "none (model-internal volts -> microvolts + median-std clip ±15)"
    init_kwargs = {"chs_info": _NOCHANS_CHS_INFO, "n_times": 1000, "sfreq": 200.0}
    upstream_name = "PierreGtch/eeg-fm-masking"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        return out["features"] if isinstance(out, dict) else out
