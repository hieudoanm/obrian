"""BrainMass adapter (Yang et al., IEEE TMI 2024 — connectome foundation model).

Upstream: github.com/podismine/BrainMass — BYOL-masked pretraining of a
Brain Network Transformer over functional-connectivity rows. The upstream
repository carries no LICENSE file, so no upstream code is vendored: the
encoder below is a from-scratch reconstruction of the documented
architecture (a stack of standard ``nn.TransformerEncoderLayer`` over ROI
tokens plus the per-node dim-reduction readout), matching the released
checkpoint ``checkpoints/checkpoints_test/test.pth`` tensor-for-tensor.

Input contract (from the authors' ``02-eval_byot_svm_alldata.py`` +
``network_dataset.py``, not invented):
  - Schaefer-100 parcellated BOLD time series ``(100, n_time)`` as a float
    array (.npy / in-memory);
  - Pearson-correlation FC matrix computed over the whole scan
    (``nilearn ConnectivityMeasure(kind='correlation')``; NaN -> 0);
  - each token is one ROI, its features the FC row (d_model = 100).

Output: frozen-connectome embedding — transformer output passed through the
per-node ``dim_reduction`` (100 -> 8) and flattened: 800-d, matching the
authors' SVM feature extraction (the BYOL projection head ``g`` is not part
of the eval embedding path).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from obrian.core.exceptions import (
    ModelDependencyError,
    NotLoadedError,
    ValidationError,
)
from obrian.core.preprocessing import (
    ChannelSelection,
    PreprocessingRecord,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

_N_ROIS = 100  # Schaefer-100 parcellation
_DEPTH = 16
_HEADS = 10
_DIM_FF = 2048
_CKPT_URL = "https://github.com/podismine/BrainMass/raw/main/checkpoints/checkpoints_test/test.pth"


def _build_encoder(torch):
    """BNTF encoder reconstruction: standard PyTorch transformer over ROI tokens."""
    import torch.nn as nn

    class MLPHead(nn.Module):
        def __init__(self, in_channels, hidden, projection):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_channels, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, projection),
            )

        def forward(self, x):
            return self.net(x)

    class BNTF(nn.Module):
        def __init__(self, feature_dim=1024, depth=_DEPTH, heads=_HEADS, dim_feedforward=_DIM_FF):
            super().__init__()
            self.node_num = _N_ROIS
            self.attention_list = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    d_model=self.node_num,
                    nhead=heads,
                    dim_feedforward=dim_feedforward,
                    batch_first=True,
                )
                for _ in range(depth)
            )
            self.dim_reduction = nn.Sequential(nn.Linear(self.node_num, 8), nn.LeakyReLU())
            self.g = MLPHead(8 * self.node_num, 8 * self.node_num * 2, feature_dim)

        def forward_features(self, x):
            for atten in self.attention_list:
                x = atten(x)
            node_feature = self.dim_reduction(x)
            return node_feature.reshape((x.shape[0], -1))

    return BNTF()


class BrainMassAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'brainmass' model requires torch. {install_hint('brainmass')}"
            ) from e
        model = _build_encoder(torch)
        state = self._load_state(torch)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValidationError(f"BrainMass checkpoint mismatch, unexpected: {unexpected[:6]}")
        if missing:
            raise ValidationError(f"BrainMass checkpoint mismatch, missing: {missing[:6]}")
        model.to(device).eval()
        self._model = model
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'brainmass' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2:
            raise ValidationError(
                f"BrainMass expects a (100, n_time) parcellated time series, got shape {arr.shape}."
            )
        if arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"BrainMass expects {_N_ROIS} Schaefer-100 ROIs on axis 0, got {arr.shape[0]}."
            )
        if arr.shape[1] < 10:
            raise ValidationError(
                f"BrainMass needs enough timepoints for a stable correlation, got {arr.shape[1]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        # upstream: nilearn ConnectivityMeasure(kind='correlation') == row-wise
        # Pearson correlation of the (ROIs, time) series; NaN -> 0.
        fc = np.corrcoef(arr).astype(np.float32)
        fc[~np.isfinite(fc)] = 0.0

        x = torch.from_numpy(fc)[None].to(self._device)  # [1, 100, 100]
        with torch.no_grad():
            emb = model.forward_features(x)
        return {
            "embeddings": emb,
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "device": str(emb.device),
            "preprocessing": PreprocessingRecord(
                channels=ChannelSelection(
                    names=[f"Schaefer-100 ROI {i}" for i in range(_N_ROIS)],
                    count=_N_ROIS,
                    mode="all",
                ),
                geometry="Schaefer-100 parcellated time series",
                notes=[
                    "Pearson-correlation FC computed over the whole scan (NaN -> 0)",
                    "embedding = transformer + per-node dim_reduction flatten (800-d); "
                    "the BYOL projection head is excluded, matching the authors' eval path",
                ],
            ).to_dict(),
        }

    def get_info(self) -> dict[str, Any]:
        return {
            "id": self.manifest.id,
            "version": self.manifest.version,
            "modalities": self.manifest.modalities,
            "capabilities": self.manifest.capabilities,
            "license": self.manifest.license.model_dump(),
            "checkpoint": "checkpoints_test/test.pth",
            "n_rois": _N_ROIS,
            "upstream": "podismine/BrainMass",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _load_state(self, torch):
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("test.pth"))
            if hits:
                ckpt = torch.load(hits[0], map_location="cpu", weights_only=True)
            else:
                ckpt = None
        else:
            ckpt = None
        if ckpt is None:
            ckpt = torch.hub.load_state_dict_from_url(
                _CKPT_URL, map_location="cpu", weights_only=True
            )
        return ckpt["online_network_state_dict"]

    @staticmethod
    def _as_array(data: BrainRecording) -> np.ndarray:
        d = data.data
        if data.source_path is not None or isinstance(d, (str, Path)):
            path = data.source_path or Path(d)
            if path.suffix == ".npz":
                z = np.load(path)
                d = z[z.files[0]]
            else:
                d = np.load(path)
        arr = np.asarray(d, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr
