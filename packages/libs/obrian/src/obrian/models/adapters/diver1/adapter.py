"""DIVER-1 adapter (braindecode port; intracranial/scalp EEG foundation model).

500 Hz; the checkpoint's ``n_times`` sets the window (0.1s-tiny: 500
samples = 1 s; 1s-small: 1000 samples = 2 s). Any channel count and
montage: per encode, channel metadata (xyz in mm + EEG/intracranial
modality + subtype) is built from the recording's ``loc[:3]`` and passed
as ``chan_metadata``. All channels are labelled ``seeg`` (depth
contacts): OBrian's loc passthrough does not carry MNE channel types, so
the grid/strip distinction is unavailable — documented limitation.

Preprocessing is not published upstream; per-channel p95 absolute scaling
is adapter-chosen (same recipe as the other iEEG adapters).
"""

import numpy as np

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class DIVER1Adapter(BraindecodeEegAdapter):
    model_class_name = "DIVER1"
    modality = "ieeg"
    channel_kind = "ieeg"
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_p95)
    scale_method = "p95"
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream recipe unpublished)"
    init_kwargs = {"pooling": "mean"}  # flatten head is tied to the 6-ch saved montage
    upstream_name = "braindecode/diver-1"

    def _forward(self, model, batch, ch_names, locs=None):
        from braindecode.models.diver1 import channel_metadata_from_chs_info

        chs_info = []
        for i, name in enumerate(ch_names):
            loc = locs[i] if locs is not None else None
            chs_info.append(
                {
                    "ch_name": name,
                    "kind": "seeg",
                    "loc": list(loc) if loc is not None else [np.nan] * 12,
                }
            )
        meta = channel_metadata_from_chs_info(chs_info).to(batch.device)
        out = model(batch, chan_metadata=meta, return_features=True)
        return out["features"] if isinstance(out, dict) else out
