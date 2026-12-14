"""BBL adapter (braindecode port; BBL foundation model, MEG).

MEG only, 250 Hz, 0.5 s windows (125 samples), fixed 306-channel Elekta
Neuromag montage in FIF order (same vocab as MEGXL). Upstream preprocessing
(paper Sec. 4.1 / authors' data pipeline): 0.1-125 Hz band-pass with 50 and
100 Hz notches applied BEFORE downsampling to 250 Hz — reproduced here as
0.1-120 Hz post-resample (the 125 Hz edge is at the 125 Hz Nyquist and
cannot be represented; anti-aliasing at resample already removed it) plus
the two notches; per-channel median/IQR scaling clipped to [-5, 5]; and
per-window per-channel mean subtraction (the window IS the 0.5 s epoch).
``forward`` only zero-pads sensor slots; bad-channel interpolation from the
paper is not reproduced (not in the authors' code either).
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter
from obrian.models.adapters.megxl.adapter import _MEGXL_306


def _window_demean(w):
    return w - w.mean(axis=1, keepdims=True)


class BBLAdapter(BraindecodeEegAdapter):
    model_class_name = "BBL"
    modality = "meg"
    channel_kind = "meg"
    channel_vocab = list(_MEGXL_306)
    bandpass_hz = (0.1, 120.0)  # upstream 0.1-125 Hz pre-downsample; 120 Hz edge post-resample
    notches_hz = [50.0, 100.0]
    scale_fn = staticmethod(sh.scale_median_iqr_clip)
    scale_method = "median_iqr_clip"
    scale_name = "per-channel median/IQR clip [-5,5] + per-window mean subtraction (BBL pipeline)"
    window_fn = staticmethod(_window_demean)
    upstream_name = "braindecode/bbl"

    def _forward(self, model, batch, ch_names, locs=None):
        out = model(batch, return_features=True)
        if isinstance(out, dict):
            return out.get("temporal_features", out.get("features"))
        return out
