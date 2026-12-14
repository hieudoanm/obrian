"""GeoNIRS adapter (braindecode port; fNIRS foundation model).

fNIRS only, 5 Hz, 30 s windows (150 samples; must stay a multiple of
``patch_size=10``). Any even number of HbO/HbR channels — pairs are
extracted in interleaved order and the optode geometry is computed per
encode from the recording's ``chs_info`` ``loc[3:9]`` (source/detector),
so channel sets are not fixed by the checkpoint. Scaling: per-chromophore
z-score pooled over channels+time (adapter-chosen, NaN-aware — same recipe
as the JungMAE adapter; upstream GeoNIRS normalization is not published
as a fixed recipe).
"""

import numpy as np

from obrian.core.exceptions import ValidationError
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class GeoNIRSAdapter(BraindecodeEegAdapter):
    model_class_name = "GeoNIRS"
    modality = "fnirs"
    channel_kind = "fnirs"
    accept_any_channels = True
    fnirs_pairs = True
    scale_fn = staticmethod(sh.scale_fnirs_zscore)
    scale_method = "fnirs_zscore"
    scale_name = "per-chromophore z-score pooled over channels+time (adapter-chosen)"
    upstream_name = "braindecode/geonirs"

    def _forward(self, model, batch, ch_names, locs=None):
        if locs is None or any(loc is None for loc in locs):
            raise ValidationError(
                f"'{self.manifest.id}' needs fNIRS channel positions: "
                "chs_info loc[3:9] must carry source/detector coordinates."
            )
        from braindecode.models.geonirs import _optode_geometry

        chs_info = [{"loc": np.asarray(loc)} for loc in locs]
        scale = getattr(model, "geometry_scale", 0.02546058255683924)
        geom = _optode_geometry(chs_info, "interleaved", scale)
        geometry = self._torch.as_tensor(geom, dtype=self._torch.float32)
        out = model(batch, return_features=True, geometry=geometry.to(batch.device))
        return out["features"] if isinstance(out, dict) else out
