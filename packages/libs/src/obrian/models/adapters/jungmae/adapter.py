"""JungMAE adapter (braindecode port of Jung, Lee & An 2025, IEEE BCI;
weights from the GeoNIRS release, Li et al. 2026).

fNIRS only, 5 Hz, 12 s windows (60 samples), exactly 40 channels = 20
HbO/HbR source-detector pairs. Channels are paired by name (MNE hbo/hbr
channel types take precedence) and interleaved as ``[HbO_1, HbR_1, ...]``.
Scale: each chromophore z-scored per recording over all its valid channels
and time points — the GeoNIRS paper's documented preparation (App. B.1).
The model treats NaN as missing data; NaNs are preserved through scaling.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class JungMAEAdapter(BraindecodeEegAdapter):
    model_class_name = "JungMAE"
    modality = "fnirs"
    channel_kind = "fnirs"
    fnirs_pairs = True
    init_kwargs = {"channel_order": "interleaved"}
    scale_fn = staticmethod(sh.scale_fnirs_zscore)
    scale_name = (
        "z-score per chromophore pooled over channels and time (GeoNIRS JungMAE preparation)"
    )
    scale_method = "fnirs_zscore"
    upstream_name = "braindecode/jungmae-pretrained"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        return out["features"] if isinstance(out, dict) else out
