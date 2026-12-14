"""BIOT adapter (braindecode port of Yang et al. 2023, arXiv:2305.10351).

EEG only, 200 Hz, 5 s windows, exactly ``n_chans`` channels per checkpoint.
Preprocessing (channel selection, resample, p95 scale, windowing) is the
shared pipeline in ``adapters/_shared.py`` and is recorded in provenance.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class BiotAdapter(BraindecodeEegAdapter):
    model_class_name = "BIOT"
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute"
    upstream_name = "braindecode/biot"
