"""BrainBERT adapter (braindecode port of Wang et al. 2023, arXiv:2302.14367).

iEEG (sEEG/ECoG) only. The model computes its own STFT internally, so input is
raw volts with no extra scaling. 2048 Hz, 1 s windows; channel count is
variable — each channel becomes independent spectrogram tokens.
"""

import numpy as np

from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class BrainBERTAdapter(BraindecodeEegAdapter):
    model_class_name = "BrainBERT"
    modality = "ieeg"
    channel_kind = "ieeg"
    accept_any_channels = True
    scale_fn = staticmethod(lambda x: x.astype(np.float32))
    scale_name = "none (STFT z-score computed inside the model)"
    scale_method = "none"
    upstream_name = "braindecode/brainbert"
