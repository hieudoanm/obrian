"""SleepFMStager adapter — SleepFM encoder + trained sleep-staging head.

EEG path only, same geometry as SleepFM: 128 Hz, 30 s windows, 4 channels.
Unlike the bare SleepFM encoder this checkpoint includes the staging head
(5 sleep stages); outputs are class logits, not encoder features.
``channel_modalities`` is left unset (null in config) — every channel is
encoded as a single modality.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class SleepFMStagerAdapter(BraindecodeEegAdapter):
    model_class_name = "SleepFMStager"
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream recipe unpublished)"
    upstream_name = "braindecode/SleepFMStager"
