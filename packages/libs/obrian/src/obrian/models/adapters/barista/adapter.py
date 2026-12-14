"""BaRISTA adapter (braindecode port of Oganesian et al. 2025, arXiv:2512.12135).

iEEG foundation model (Brain Treebank sEEG pretraining): shared temporal CNN +
joint space-time attention with learned spatial embeddings. This adapter
exposes the ``coords`` spatial scale — electrode positions are read from the
MNE header and binned into the released 200^3 coordinate grid, so any iEEG
montage works as long as the recording carries channel locations.

Pretraining geometry: 64 channels x 6144 samples at 2048 Hz (3 s windows);
mean pooling makes the encoder independent of both, so arbitrary channel
counts, window lengths and montages are accepted.

Preprocessing: resample to 2048 Hz + per-channel p95 scaling (upstream recipe
unpublished — adapter-chosen, same convention as the other iEEG ports).

Note: braindecode's own docs warn the MNE-derived coordinate fallback does not
recover Brain Treebank's exact training convention; embeddings are still
meaningful but may differ slightly from the released montage indices.
"""

from pathlib import Path

import numpy as np

from obrian.core.exceptions import ValidationError
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.adapters.braindecode_base import BraindecodeEegAdapter


class BaristaCoordsAdapter(BraindecodeEegAdapter):
    model_class_name = "BaRISTA"
    init_kwargs = {"sfreq": 2048.0}
    modality = "ieeg"
    channel_kind = "ieeg"
    accept_any_channels = True
    scale_fn = staticmethod(sh.scale_p95)
    scale_name = "per-channel p95 absolute (adapter-chosen; upstream recipe unpublished)"
    scale_method = "p95"
    upstream_name = "braindecode/barista"

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        super().validate_input(data, modality)
        if not (data.source_path is not None or isinstance(data.data, (str, Path))):
            raise ValidationError(
                f"'{self.manifest.id}' needs an MNE file: electrode positions "
                "come from the file header, .npy arrays have none."
            )

    def _forward(self, model, batch, ch_names, locs=None):
        if locs is None or len(locs) != batch.shape[1]:
            raise ValidationError(
                f"'{self.manifest.id}' needs electrode positions: pass an MNE "
                "file (.fif/.edf/.bids etc.) — .npy arrays carry no channel "
                "locations for the spatial embedding."
            )
        # MNE loc[3:6] is the position in metres (RAS head coords). Mirrors
        # braindecode's chs_info fallback: reorder to (left, inferior,
        # posterior) and bin at 1 mm into the coord_bins grid.
        pos = np.asarray([loc[3:6] for loc in locs], dtype=np.float32)
        pos = pos[:, [0, 2, 1]]
        bins = getattr(model, "coord_bins", 200)
        idx = (-1000.0 * pos).round() + bins // 2
        idx = np.clip(idx, 0, bins - 1).astype(np.int64)
        spatial = self._torch.as_tensor(idx, device=batch.device)
        out = model(batch, spatial_indices=spatial, return_features=True)
        # BaRISTA names its pooled output "features"; the shared base expects
        # "embedding".
        return {"embedding": out["features"]}
