"""REVE adapter (braindecode port of El Ouahidi et al. 2025, arXiv:2510.21585).

EEG foundation model with 4-D positional encoding over electrode (x, y, z)
+ time — arbitrary montages and lengths. 200 Hz fixed (pretraining rate).
Weights: brain-bzh/reve-base, REVE Responsible Use License v1.0.
"""

from __future__ import annotations

import numpy as np

from obrian.core.release import install_hint
from obrian.models.adapters.position_base import PositionEegAdapter


class ReveAdapter(PositionEegAdapter):
    model_class_name = "REVE"
    hf_repo = "brain-bzh/reve-base"
    sfreq = 200.0
    clip_sigma = 15.0  # REVE pretraining norm: z-score + clip at 15 std
    upstream_name = "brain-bzh/reve"

    def _positions(self, chs_info: list[dict]) -> np.ndarray | None:
        try:
            from braindecode.modules.channels import (
                _reve_position_bank,
                resolve_channel_positions,
            )
        except ImportError as e:
            from obrian.core.exceptions import ModelDependencyError

            raise ModelDependencyError(
                f"REVE positions require braindecode. {install_hint('braindecode')}"
            ) from e
        pos, _kept = resolve_channel_positions(
            chs_info, _reve_position_bank(), montage=None, on_missing="nearest"
        )
        return np.asarray(pos, dtype=np.float32)
