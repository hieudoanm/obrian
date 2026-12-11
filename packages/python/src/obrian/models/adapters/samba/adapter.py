"""SAMBA adapter (braindecode port; authors' SAMBA-2s / SAMBA-100s encoders).

EEG only, 128 Hz. SAMBA-2s: 2 s windows (256 samples); SAMBA-100s: 100 s
windows (12800 samples) — ``model.n_times`` comes from each checkpoint.
Fixed 94-channel montage matched by name (the checkpoint's ``chs_info``
order, colin27 positions are read by the model itself).
Preprocessing per the model docs: each channel of each window is divided
by the 95th percentile of its absolute value (``window_fn``), no other
scaling.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

SAMBA_94 = (
    "Fp1",
    "Fpz",
    "Fp2",
    "AF9",
    "AF7",
    "AF5",
    "AF3",
    "AF1",
    "AFz",
    "AF2",
    "AF4",
    "AF6",
    "AF8",
    "AF10",
    "F9",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "F10",
    "FT9",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "FT10",
    "T9",
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "T10",
    "TP9",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "TP10",
    "P9",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO9",
    "PO7",
    "PO5",
    "PO3",
    "PO1",
    "POz",
    "PO2",
    "PO4",
    "PO6",
    "PO8",
    "PO10",
    "O1",
    "Oz",
    "O2",
    "O9",
    "Iz",
    "O10",
    "T3",
    "T5",
    "T4",
    "T6",
    "M1",
    "M2",
    "A1",
    "A2",
)


class SAMBAAdapter(BraindecodeEegAdapter):
    model_class_name = "SAMBA"
    channel_vocab = list(SAMBA_94)
    scale_fn = staticmethod(sh.scale_none)
    scale_method = "none"
    window_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 of each window (SAMBA documented input scale)"
    upstream_name = "braindecode/samba"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        return out["features"] if isinstance(out, dict) else out
