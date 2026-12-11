"""NeuroRVQ adapter (braindecode port of Barmpas et al. 2026).

EEG only, 200 Hz, 4 s windows (800 samples), fixed 19-channel 10-20 montage
(Fp1..O2). Channels are matched by name (case-insensitive) and reordered to
the checkpoint's ``chs_info`` order; extra channels are dropped, missing ones
are rejected. Scale: per-channel p95 absolute (authors' exact norm is not
published; p95 is the runtime's robust default). Weights are CC BY-NC 4.0.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_NEURORVQ_19 = ("Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2").split()


class NeuroRVQAdapter(BraindecodeEegAdapter):
    model_class_name = "NeuroRVQ"
    channel_vocab = list(_NEURORVQ_19)
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream norm undocumented)"
    scale_method = "p95"
    upstream_name = "braindecode/neurorvq"
