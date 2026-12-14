"""STEEGFormer adapter (braindecode port; masked-autoencoder EEG model).

EEG only, 128 Hz (authors' pretraining rate — the released config leaves
``sfreq`` unset, so the adapter pins it), ``n_times`` samples per window.
Exactly 22 channels per window; names resolve into the checkpoint's
positional vocabulary (145 slots for small/base/large, 256 for largeV2),
unknown names fall back to head-frame positions.
Preprocessing per the paper's appendix: 0.1-64 Hz band-pass + per-channel
z-score.
"""

from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class STEEGFormerAdapter(BraindecodeEegAdapter):
    model_class_name = "STEEGFormer"
    init_kwargs = {"sfreq": 128.0}
    # n_chans is fixed at 22 by the checkpoint; adapt_input montage mapping
    # is not wired into the adapter — pass exactly 22 channels.
    bandpass_hz = (0.1, 60.0)  # 64 Hz edge == Nyquist at 128 Hz; 60 Hz used
    scale_fn = staticmethod(sh.scale_zscore)
    scale_name = "per-channel z-score (STEEGFormer pretraining recipe)"
    scale_method = "zscore"
    upstream_name = "braindecode/steegformer"

    def _forward(self, model, batch, ch_names, locs=None):
        # Resolve channel names into the published 145-slot position vocab
        # (small/base/large only; largeV2's 256-slot HBN vocab is unpublished,
        # so it keeps the identity mapping). Only override when every channel
        # name resolves — otherwise leave braindecode's init-time fallback.
        if getattr(model, "n_chans_pos", 0) == 145:
            from braindecode.models.steegformer import STEEGFORMER_CHANNEL_ORDER

            idx = {n.upper(): i for i, n in enumerate(STEEGFORMER_CHANNEL_ORDER)}
            if all(n.upper() in idx for n in ch_names):
                model.channel_indices = self._torch.as_tensor(
                    [idx[n.upper()] for n in ch_names],
                    dtype=self._torch.long,
                    device=batch.device,
                )
        return super()._forward(model, batch, ch_names, locs)
