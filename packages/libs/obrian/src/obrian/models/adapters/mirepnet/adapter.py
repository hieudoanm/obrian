"""MIRepNet adapter (braindecode port of Liu et al., motor-imagery FM).

EEG only, 250 Hz, 4 s windows (1000 samples), fixed 45-channel motor-area
montage (F7..P8, matched by name). The released checkpoint does NOT apply
the paper's preprocessing, so this adapter applies the documented 8-30 Hz
band-pass after resampling; per-channel p95 scaling follows. Euclidean
alignment (a per-subject multi-trial covariance step) is not applied — it
is undefined for single recordings and is recorded as a deviation.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_MIREPNET_45 = (
    "F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 "
    "C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 "
    "PZ P2 P4 P6 P8"
).split()


class MIRepNetAdapter(BraindecodeEegAdapter):
    model_class_name = "MIRepNet"
    channel_vocab = list(_MIREPNET_45)
    bandpass_hz = (8.0, 30.0)
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream norm undocumented)"
    scale_method = "p95"
    upstream_name = "braindecode/mirepnet"
