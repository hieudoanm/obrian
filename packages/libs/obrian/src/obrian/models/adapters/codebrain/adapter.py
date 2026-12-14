"""CodeBrain adapter (braindecode port of Ma et al. 2026, ICLR 2026).

EEG only, 200 Hz, 30 s windows (6000 samples), fixed 19-channel 10-10 montage
(C3..T6). Channels are matched by name (case-insensitive) and reordered to
the checkpoint's ``chs_info`` order; extra channels are dropped, missing ones
are rejected. Scale: microvolts / 100 (CBraMod/LaBraM-family TUEG norm).
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_CODEBRAIN_19 = ("C3 C4 Cz F3 F4 Fp1 Fp2 F7 F8 Fz O1 O2 P3 P4 Pz T3 T4 T5 T6").split()


class CodeBrainAdapter(BraindecodeEegAdapter):
    model_class_name = "CodeBrain"
    channel_vocab = list(_CODEBRAIN_19)
    scale_fn = staticmethod(sh.scale_uv_div100)
    scale_name = "microvolts / 100 (CBraMod-family TUEG norm)"
    scale_method = "uv_div100"
    upstream_name = "braindecode/codebrain"
