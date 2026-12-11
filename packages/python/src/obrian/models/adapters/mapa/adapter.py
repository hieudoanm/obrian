"""MAPA adapter (braindecode port; iEEG foundation model, Brain Treebank).

Intracranial EEG only, 2048 Hz, 1 s windows (2048 samples), 4 channels.
The model's spectrogram frontend does its own robust z-scoring and clipping
(``normalization="window"`` default), so the adapter passes the signal
through unscaled. Channel names are read as clinical contact labels —
contact-region encoding degrades gracefully for unrecognized labels.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class MAPAAdapter(BraindecodeEegAdapter):
    model_class_name = "MAPA"
    modality = "ieeg"
    channel_kind = "ieeg"
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (MAPA frontend robust z-scores spectrograms internally)"
    scale_method = "none"
    upstream_name = "braindecode/mapa"
