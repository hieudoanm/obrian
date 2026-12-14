"""Pratibha2 adapter (braindecode port).

EEG only, 200 Hz, 5 s windows (1000 samples), fixed 19-channel 10-20 montage
(Fp1..O2 matched by name). The model z-scores each channel within each
window internally (``normalize_input=True``), so the adapter passes the
signal through unscaled. Channel positions are resolved by name from the
pretraining electrode table baked into the checkpoint.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_PRATIBHA2_19 = ("Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2").split()


class Pratibha2Adapter(BraindecodeEegAdapter):
    model_class_name = "Pratibha2"
    channel_vocab = list(_PRATIBHA2_19)
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (model z-scores per channel per window internally)"
    scale_method = "none"
    upstream_name = "braindecode/pratibha2"
