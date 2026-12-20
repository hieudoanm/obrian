"""BrainGFM adapter (Wei et al., ICLR 2026 — brain graph foundation model).

Code: github.com/weixinxu666/BrainGFM (encoder modules vendored unmodified
under ``obrian.vendor.braingfm`` — see vendor/NOTICE); checkpoint:
``checkpoint/BrainGFM_pretrained.pth`` on the same repo (CC BY-NC-SA 4.0).

Input contract (from the authors' ``main_finetune.py``, not invented):
  - a functional-connectivity matrix per subject as an ``(N, N)`` float
    array (.npy or sidecar .npz); each node's feature is its matrix row;
  - adjacency is thresholded upstream-style: ``adj = (FC > 0.3)``;
  - this adapter exposes the ``schaefer`` parcellation token (100 nodes),
    so N must be 100 — matching the pretrained node-id embedding table.

Output: graph-level embedding ``g`` ([1, 512] for the released config —
``readout='meanmax_ln'`` → ``2 * hidden_dim``).

Limitations: FC matrices must be supplied already computed — OBrian has no
connectivity-estimation step yet (a parcellated time series -> FC helper is
a planned Tier-B addition). Disease/prompt tokens are fixed to ``'none'``
(self-supervised checkpoint usage, as in the authors' eval path).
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

_N_NODES = 100  # 'schaefer' parcellation token
_ADJ_THRESHOLD = 0.3  # upstream: adj = (node_feat > 0.3).int()
_CKPT_URL = "https://github.com/weixinxu666/BrainGFM/raw/main/checkpoint/BrainGFM_pretrained.pth"

# Encoder hyper-parameters copied verbatim from the authors'
# main_finetune.py model construction.
_ENCODER_KWARGS = dict(
    ff_hidden_size=512,
    num_classes=2,
    num_self_att_layers=4,
    dropout=0.2,
    num_GNN_layers=4,
    nhead=8,
    hidden_dim=256,
    max_feature_dim=512,
    rwse_steps=5,
    moe_num_experts=1,
    gcn_residual=True,
    gcn_norm=True,
    gcn_layer_norm=True,
    prenorm=True,
    attn_bias=True,
    readout="meanmax_ln",
    rwse_fixed=True,
    token_init=0.02,
    node_id_emb=True,
)


class BrainGFMAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._encoder = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch

            from obrian.vendor.braingfm import BrainGFM_Gprompt as gmod
        except ImportError as e:
            raise ModelDependencyError(
                f"The 'braingfm' model requires torch. {install_hint('braingfm')}"
            ) from e

        # upstream get_disease_embeddings() downloads ClinicalBERT when
        # transformers is installed; the released checkpoint overwrites every
        # disease_embedding_* parameter anyway, so use the deterministic
        # fallback path unconditionally (same seed/values as upstream).
        gmod.get_disease_embeddings = _disease_embedding_fallback

        encoder = gmod.BrainGFM(**_ENCODER_KWARGS)
        model = gmod.DiseaseGraphClassifier(
            encoder=encoder, hidden_dim=encoder.out_dim, num_classes=2
        )
        state = self._load_state_dict(torch)
        model.load_state_dict(state, strict=False)
        model.to(device).eval()
        self._encoder = model.encoder
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._encoder = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'braingfm' supports fmri only, got '{modality}'.")
        arr = self._as_array(data)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValidationError(
                f"BrainGFM expects a square (N, N) connectivity matrix, got shape {arr.shape}."
            )
        if arr.shape[0] != _N_NODES:
            raise ValidationError(
                f"BrainGFM 'schaefer' parcellation expects N={_N_NODES} nodes, got {arr.shape[0]}."
            )

    # -- inference ------------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        encoder = self._require_encoder()
        torch = self._torch
        arr = self._as_array(data).astype(np.float32)

        x = torch.from_numpy(arr)[None]  # [1, N, N] -> [B, N, F]
        adj = (x > _ADJ_THRESHOLD).to(x.dtype)  # upstream thresholding
        x = x.to(self._device)
        adj = adj.to(self._device)
        with torch.no_grad():
            g = encoder(x, adj, "schaefer", "none")
        return {
            "embeddings": g,
            "graph_embeddings": g,
            "shape": list(g.shape),
            "dtype": str(g.dtype),
            "device": str(g.device),
            "preprocessing": PreprocessingRecord(
                channels=ChannelSelection(
                    names=[f"Schaefer-100 node {i}" for i in range(_N_NODES)],
                    count=_N_NODES,
                    mode="all",
                ),
                geometry="Schaefer-100 functional connectivity matrix",
                padding="none — rows are node features, adj = FC > 0.3",
                notes=[
                    "input must already be a Pearson-correlation FC matrix",
                    "disease_type fixed to 'none' (self-supervised usage)",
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
            "checkpoint": "BrainGFM_pretrained.pth",
            "n_nodes": _N_NODES,
            "parc_type": "schaefer",
            "adj_threshold": _ADJ_THRESHOLD,
            "upstream": "weixinxu666/BrainGFM",
        }

    # -- helpers ----------------------------------------------------------------

    def _require_encoder(self):
        if self._encoder is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._encoder

    def _local_checkpoint(self) -> Path | None:
        if self._model_dir is None:
            return None
        hits = sorted(self._model_dir.rglob("*.pth"))
        return hits[0] if hits else None

    def _load_state_dict(self, torch):
        local = self._local_checkpoint()
        if local is not None:
            return torch.load(local, map_location="cpu", weights_only=True)
        # no `obrian pull` yet — fetch the upstream checkpoint once via
        # torch.hub's cache (~40 MB)
        return torch.hub.load_state_dict_from_url(_CKPT_URL, map_location="cpu")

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


def _disease_embedding_fallback(embed_dim: int = 768, seed: int = 42):
    """Mirror of upstream's deterministic fallback (no ClinicalBERT download)."""
    import torch

    from obrian.vendor.braingfm.disease_names import disease_names

    g = torch.Generator().manual_seed(seed)
    return {
        disease.lower(): torch.randn(embed_dim, generator=g) for disease in disease_names.keys()
    }
