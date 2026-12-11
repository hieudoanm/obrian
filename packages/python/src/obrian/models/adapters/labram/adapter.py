"""LaBraM adapter (braindecode port of Jiang et al. 2024, arXiv:2405.18765).

EEG only, 200 Hz, 1 s patches, up to 128 canonical 10-10 channels. Any subset
of the canonical channel names works — names are forwarded to the model,
which selects matching position embeddings; non-canonical channels are
rejected by the model. Scale: V -> 100 uV units (x * 1e4).
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class LaBraMAdapter(BraindecodeEegAdapter):
    model_class_name = "Labram"
    init_kwargs = {"n_times": 3000, "sfreq": 200}
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_uv_div100)
    scale_name = "V -> 100 uV units (x1e4; neuralbench labram norm)"
    scale_method = "uv_div100"
    upstream_name = "braindecode/labram"

    def _forward(self, model, batch, ch_names, locs=None):
        # LaBraM maps channel names onto its canonical 128-position embedding.
        return model(batch, return_features=True, ch_names=ch_names)
