"""BrainTokenizer adapter (braindecode port; BrainOmni stage-1 tokenizer).

EEG only, 256 Hz, 2 s model windows (512 samples) which the model
sub-windows internally (``window_length=512`` -> one token window per
input window). Fixed 19-channel montage matched by name (the checkpoint's
``chs_info`` order; geometry conditions cross-attention but the weights do
not depend on it). Preprocessing per BrainOmni ``sensortype_wise_normalize``:
per-timepoint mean across channels subtracted (virtual reference), then
divided by the group std + 1e-5. ``tokenize`` returns VQ latents, not a
pooled embedding: output is ``(batch, n_neuro, n_windows*n_tokens,
emb_dim)`` = ``(B, 16, T, 256)``.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter

_BRAINTOKENIZER_19 = (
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


class BrainTokenizerAdapter(BraindecodeEegAdapter):
    model_class_name = "BrainTokenizer"
    channel_vocab = list(_BRAINTOKENIZER_19)
    scale_fn = staticmethod(sh.scale_group_reference)
    scale_method = "group_reference"
    scale_scope = "global"
    scale_name = "virtual reference + group std (BrainOmni sensortype_wise_normalize)"
    upstream_name = "braindecode/braintokenizer"

    def _forward(self, model, batch, ch_names, locs=None):
        feat, _indices = model.tokenize(batch)
        return feat
