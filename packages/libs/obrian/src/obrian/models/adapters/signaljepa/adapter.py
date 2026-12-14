"""Signal-JEPA adapter (braindecode port of the S-JEPA EEG model).

EEG only, 128 Hz, 2 s windows (256 samples), fixed 19-channel montage
(Fp1..Pz matched by name, case-insensitive). The released config embeds the
19-channel ``chs_info``; the ``pretrain_aligned`` variants also carry the
62-channel Lee2019 embedding table for subset montages.
Preprocessing per the model docs: 0.5-40 Hz band-pass + volts -> microvolts.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_SIGNALJEPA_19 = ("Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz").split()


class SignalJEPAAdapter(BraindecodeEegAdapter):
    model_class_name = "SignalJEPA"
    channel_vocab = list(_SIGNALJEPA_19)
    bandpass_hz = (0.5, 40.0)
    scale_fn = staticmethod(sh.scale_uv)
    scale_name = "volts -> microvolts (Signal-JEPA documented input scale)"
    scale_method = "uv"
    upstream_name = "braindecode/signal-jepa"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        return out["features"] if isinstance(out, dict) else out


class SignalJEPAContextualAdapter(SignalJEPAAdapter):
    """``braindecode/SignalJEPA-Contextual-pretrained`` — contextual arch.

    Same 19-channel montage (the checkpoint config embeds the matching
    ``chs_info``) and the same 0.5-40 Hz / volts->microvolts preprocessing.
    """

    model_class_name = "SignalJEPA_Contextual"


class SignalJEPAPostLocalAdapter(SignalJEPAAdapter):
    """``braindecode/SignalJEPA-PostLocal-pretrained`` — post-local arch.

    Feature encoder only (no channel embedding, no transformer), so any
    channel count is accepted; ``strict=False`` skips the SSL checkpoint's
    unused keys. Same 0.5-40 Hz / volts->microvolts preprocessing.
    """

    model_class_name = "SignalJEPA_PostLocal"
    accept_any_channels = True
    channel_vocab = None
    init_kwargs = {"strict": False}


class SignalJEPA_PreLocalAdapter(SignalJEPAAdapter):
    """Signal-JEPA PreLocal variant — same 19-ch montage and preprocessing."""

    model_class_name = "SignalJEPA_PreLocal"


# 62-channel pretraining montage, in the checkpoint's chs_info order.
_SIGNALJEPA_62 = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "FC5",
    "FC1",
    "FC2",
    "FC6",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "TP9",
    "CP5",
    "CP1",
    "CP2",
    "CP6",
    "TP10",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "PO9",
    "O1",
    "Oz",
    "O2",
    "PO10",
    "FC3",
    "FC4",
    "C5",
    "C1",
    "C2",
    "C6",
    "CP3",
    "CPz",
    "CP4",
    "P1",
    "P2",
    "POz",
    "FT9",
    "FTT9h",
    "TTP7h",
    "TP7",
    "TPP9h",
    "FT10",
    "FTT10h",
    "TPP8h",
    "TP8",
    "TPP10h",
    "F9",
    "F10",
    "AF7",
    "AF3",
    "AF4",
    "AF8",
    "PO3",
    "PO4",
)


class SignalJEPAAlignedAdapter(SignalJEPAAdapter):
    """``braindecode/signal-jepa`` — 62-channel pretrain-aligned montage.

    The checkpoint config carries ``channel_embedding="pretrain_aligned"``
    and the 62-channel ``chs_info``; input is reordered to that montage by
    name. Requires all 62 channels. 2 s windows (``input_window_seconds``
    is passed because the config leaves ``n_times`` unset).
    """

    model_class_name = "SignalJEPA"
    channel_vocab = list(_SIGNALJEPA_62)
    init_kwargs = {"input_window_seconds": 2.0}


# Fixed 19-channel montage for the channel-agnostic checkpoint: colin27_1020
# positions (same frame as the pretrain table), names in this order.
_NOCHANS_19 = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
)
_NOCHANS_CHS_INFO = [
    {"ch_name": "Fp1", "loc": [-0.029437, 0.083917, -0.00699]},
    {"ch_name": "Fp2", "loc": [0.029872, 0.084896, -0.00708]},
    {"ch_name": "F7", "loc": [-0.070263, 0.042474, -0.01142]},
    {"ch_name": "F3", "loc": [-0.050244, 0.053111, 0.042192]},
    {"ch_name": "Fz", "loc": [0.000312, 0.058512, 0.066462]},
    {"ch_name": "F4", "loc": [0.051836, 0.054305, 0.040814]},
    {"ch_name": "F8", "loc": [0.073043, 0.044422, -0.012]},
    {"ch_name": "T7", "loc": [-0.084161, -0.016019, -0.009346]},
    {"ch_name": "C3", "loc": [-0.065358, -0.011632, 0.064358]},
    {"ch_name": "Cz", "loc": [0.000401, -0.009167, 0.100244]},
    {"ch_name": "C4", "loc": [0.067118, -0.0109, 0.06358]},
    {"ch_name": "T8", "loc": [0.08508, -0.01502, -0.00949]},
    {"ch_name": "P7", "loc": [-0.072434, -0.073453, -0.002487]},
    {"ch_name": "P3", "loc": [-0.053007, -0.078788, 0.05594]},
    {"ch_name": "Pz", "loc": [0.000325, -0.081115, 0.082615]},
    {"ch_name": "P4", "loc": [0.055667, -0.07856, 0.056561]},
    {"ch_name": "P8", "loc": [0.073056, -0.073068, -0.00254]},
    {"ch_name": "O1", "loc": [-0.029413, -0.112449, 0.008839]},
    {"ch_name": "O2", "loc": [0.029843, -0.112156, 0.0088]},
]


class SignalJEPANoChansAdapter(SignalJEPAAdapter):
    """``braindecode/signal-jepa_without-chans`` — channel-agnostic variant.

    ``channel_embedding="scratch"`` re-initializes the embedding table from
    user channel locations, so the model is built on a fixed 19-channel
    colin27_1020 montage supplied here (``strict=False`` because the table
    has no pretrained weights). Input is reordered to that montage by name.
    """

    model_class_name = "SignalJEPA"
    channel_vocab = list(_NOCHANS_19)
    init_kwargs = {
        "chs_info": _NOCHANS_CHS_INFO,
        "input_window_seconds": 2.0,
        "strict": False,
    }
