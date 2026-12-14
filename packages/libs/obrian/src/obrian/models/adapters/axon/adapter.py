"""AXON adapter (braindecode port of Jain et al. 2026, arXiv:2609.08788).

EEG only, 200 Hz, 10 s windows (2000 samples). The checkpoint's montage is
the fixed 19-channel 10-20 set (Fp1..O2), matched by name and reordered into
the checkpoint's channel order — the encoder's electrode positions are baked
from that montage, so channel order matters. The model z-scores each channel
within each window internally (``normalize_input=True``), so the adapter
passes the signal through unscaled.

Weights: ``MannasAI/pratibha-axon`` (Apache-2.0), the repo the braindecode
docs reference as ``MannasAI/axon-eeg``.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_AXON_19 = ("Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2").split()


class AxonAdapter(BraindecodeEegAdapter):
    model_class_name = "AXON"
    channel_vocab = list(_AXON_19)
    scale_fn = staticmethod(sh.scale_none)
    scale_name = "none (model z-scores per channel per window internally)"
    scale_method = "none"
    upstream_name = "braindecode/axon"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        return out["features"] if isinstance(out, dict) else out
