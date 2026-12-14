"""LUNA adapter (braindecode port of Döner et al., NeurIPS 2025,
arXiv:2510.22257).

Topology-agnostic EEG model: learned queries cross-attend channel-wise patch
features into a fixed latent, so compute scales linearly with channels.
256 Hz (TUEG+Siena pretraining rate), patch_size 40. Base checkpoint 7M
params; weights PulpBio/LUNA, CC BY-ND 4.0.
"""

from __future__ import annotations

import numpy as np

from obrian.core.release import install_hint
from obrian.models.adapters.position_base import PositionEegAdapter


class LunaAdapter(PositionEegAdapter):
    model_class_name = "LUNA"
    hf_repo = "PulpBio/LUNA"
    hf_filename = "LUNA_base.safetensors"
    init_kwargs = {
        "embed_dim": 64,
        "num_queries": 4,
        "depth": 8,
        "num_heads": 2,
        "patch_size": 40,
    }
    sfreq = 256.0
    clip_sigma = None
    upstream_name = "pulp-bio/biofoundation"

    def _positions(self, chs_info: list[dict]) -> np.ndarray | None:
        try:
            from braindecode.models.util import chs_info_positions
        except ImportError as e:
            from obrian.core.exceptions import ModelDependencyError

            raise ModelDependencyError(
                f"LUNA positions require braindecode. {install_hint('braindecode')}"
            ) from e
        pos = chs_info_positions(chs_info, "LUNA")
        if pos is None:
            return None  # model falls back to its default location template
        return np.asarray(pos, dtype=np.float32)


class LunaLargeAdapter(LunaAdapter):
    """LUNA-Large (43M params; config/model/LUNA_large.yaml)."""

    hf_filename = "LUNA_large.safetensors"
    init_kwargs = {
        "embed_dim": 96,
        "num_queries": 6,
        "depth": 10,
        "num_heads": 2,
        "patch_size": 40,
    }


class LunaHugeAdapter(LunaAdapter):
    """LUNA-Huge (311M params; config/model/LUNA_huge.yaml)."""

    hf_filename = "LUNA_huge.safetensors"
    init_kwargs = {
        "embed_dim": 128,
        "num_queries": 8,
        "depth": 24,
        "num_heads": 2,
        "patch_size": 40,
    }
