"""EEG-DINO adapter (braindecode port of Wang et al. 2025, MICCAI).

EEG only, 200 Hz, 5 s windows (1000 samples), fixed 19-channel 10-20 montage
(Fp1..O2). Channels are matched by name (case-insensitive) and reordered to
the model's channel order; extra channels are dropped, missing ones are
rejected. Scale: microvolts / 100 — the released weights were pretrained on
CBraMod-preprocessed TUEG (>9,000 h) and do not rescale input.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_EEGDINO_19 = ("Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2").split()


class EEGDINOAdapter(BraindecodeEegAdapter):
    model_class_name = "EEGDINO"
    init_kwargs = {"sfreq": 200, "n_times": 1000, "n_chans": 19}
    channel_vocab = list(_EEGDINO_19)
    scale_fn = staticmethod(sh.scale_uv_div100)
    scale_name = "microvolts / 100 (released checkpoint's documented input scale)"
    scale_method = "uv_div100"
    upstream_name = "braindecode/eegdino"
