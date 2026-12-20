"""SleepFM adapter (braindecode port of Thapa et al. 2026, Nature Medicine;
encoder weights re-hosted by braindecode, CC BY-NC 4.0).

EEG input only (the upstream model is multimodal PSG; this port exposes the
EEG path), 128 Hz, 30 s windows (3840 samples). The released encoder is
contrastive and carries no classification head — ``final_layer`` is
randomly initialised, so outputs are encoder features for downstream
fine-tuning/probing. Scale: per-channel p95 absolute (adapter-chosen; the
upstream preprocessing is not published as a fixed recipe).
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class SleepFMAdapter(BraindecodeEegAdapter):
    model_class_name = "SleepFM"
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream recipe unpublished)"
    upstream_name = "braindecode/SleepFM"
