"""MVPFormer adapter (braindecode port; generatively pretrained on SWEC iEEG).

Intracranial EEG only, 512 Hz, 20 s windows (10240 samples), 32 channels.
Channel count is fixed by the checkpoint; channel identities are handled by
the model's channel-relative token terms, so any 32 contacts work.
Scale: per-channel p95 absolute (adapter-chosen; the upstream preprocessing
is not published as a fixed recipe — the frontend is a learned wavelet
decomposition).
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class MVPFormerAdapter(BraindecodeEegAdapter):
    model_class_name = "MVPFormer"
    modality = "ieeg"
    channel_kind = "ieeg"
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream recipe unpublished)"
    upstream_name = "braindecode/mvpformer"
