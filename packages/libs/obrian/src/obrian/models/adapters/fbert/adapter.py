"""F-BERT adapters (Marraffini et al.; arXiv preprint, weights on HF).

Weights: HF ``Marraffini-Giovanni/fbert-{1m,8m}`` — the upstream code repo
(``github.com/GioMarraffini/fc-power``) is not public, so this adapter is a
clean-room reimplementation of the architecture described in the model
cards, validated against the released state dicts:

  - ``token_proj``: Linear(450 -> D) applied per timepoint
    (``(B, 450, T) -> (B, T, 450) -> (B, T, D)``)
  - one learnable ``summary_token`` prepended to the sequence
  - sinusoidal positional encoding over time (any recording length)
  - ``layers`` x pre-standard TransformerEncoderLayer
    (d_model=D, nhead=H, dim_feedforward=512, bias=True)
  - ``final_norm`` LayerNorm; the summary token's output is the embedding

Variants (separate model IDs per OBrian convention):
  - ``fbert-1m``: D=128, L=4, H=4 (~0.85M params)
  - ``fbert-8m``: D=384, L=8, H=8 (~8.07M params)

Input contract (model card):
  - Parcellated fMRI ``(450, T)`` — Schaefer-400 cortex + Tian-S3
    subcortical, the same 450-ROI layout family as fMRI-LM.
  - Band-passed 0.01-0.08 Hz, z-scored per ROI.
  - The card states windows of 80 timepoints were used in pretraining but
    sinusoidal PE allows arbitrary lengths; the adapter feeds the whole
    recording as one sequence.

Output: ``(1, D)`` embedding from the summary token.

Reimplementation assumptions (upstream code unavailable): GELU FFN
activation, post-norm TransformerEncoderLayer, sinusoidal PE added to all
positions including the summary token. Flagged in the manifest notes.
"""

from __future__ import annotations

import math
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
    Scaling,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.adapters import _shared as sh
from obrian.models.base import BaseModelAdapter

_HF_REPO_1M = "Marraffini-Giovanni/fbert-1m"
_HF_REPO_8M = "Marraffini-Giovanni/fbert-8m"
_N_ROIS = 450
_MIN_TRS = 8


def _build_model(embed_dim: int, layers: int, heads: int):
    """Reimplemented F-BERT encoder (see module docstring for assumptions)."""
    import torch
    import torch.nn as nn

    class FbertEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_proj = nn.Linear(_N_ROIS, embed_dim)
            self.summary_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=heads,
                dim_feedforward=512,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=layers)
            self.final_norm = nn.LayerNorm(embed_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, 450, T) -> tokens (B, T, D)
            tok = self.token_proj(x.transpose(1, 2))
            b, t, d = tok.shape
            pos = self._sinusoidal(t + 1, d, tok.device)
            summary = self.summary_token.expand(b, -1, -1) + pos[:, :1]
            tok = tok + pos[:, 1:]
            seq = torch.cat([summary, tok], dim=1)
            seq = self.final_norm(self.blocks(seq))
            return seq[:, 0]  # summary token -> (B, D)

        @staticmethod
        def _sinusoidal(t: int, d: int, device) -> torch.Tensor:
            pos = torch.arange(t, device=device, dtype=torch.float32)[:, None]
            div = torch.exp(
                torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d)
            )
            pe = torch.zeros(t, d, device=device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
            return pe[None]

    return FbertEncoder()


class _FbertAdapter(BaseModelAdapter):
    VARIANT = ""
    CHECKPOINT = ""
    HF_REPO = ""
    EMBED_DIM = 0
    LAYERS = 0
    HEADS = 0
    PARAMS = 0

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
                f"The '{self.manifest.id}' model requires torch, mne, numpy "
                f"and scipy. {install_hint(self.manifest.id)}"
            ) from e

        model = _build_model(self.EMBED_DIM, self.LAYERS, self.HEADS)
        ckpt_path = self._resolve_checkpoint()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        state = ckpt.get("state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=True)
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
            raise ValidationError(f"'{self.manifest.id}' supports fmri only, got '{modality}'.")
        arr = self._fmri(data)
        if arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"F-BERT expects {_N_ROIS} ROIs (Schaefer-400 + Tian-S3), got {arr.shape[0]}."
            )
        if arr.shape[1] < _MIN_TRS:
            raise ValidationError(
                f"F-BERT needs at least {_MIN_TRS} timepoints; got {arr.shape[1]}."
            )

    # -- inference ----------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._fmri(data)

        arr = sh.bandpass(arr, 1.0 / self._tr(data), 0.01, 0.08)
        arr = sh.scale_zscore(arr)
        arr = arr.astype(np.float32)

        total = arr.shape[1]
        x = torch.from_numpy(arr[None]).to(self._device)  # (1, 450, T)
        with torch.no_grad():
            emb = model(x)  # (1, D)

        emb_np = emb.cpu().numpy()
        return {
            "embeddings": emb_np,
            "shape": list(emb_np.shape),
            "dtype": str(emb_np.dtype),
            "device": str(self._device),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="zscore", scope="per_channel"),
                normalization="0.01-0.08 Hz band-pass then per-ROI z-score (model card)",
                filters=[{"type": "bandpass", "low": 0.01, "high": 0.08, "order": 4}],
                channels=ChannelSelection(
                    names=[f"roi{i}" for i in range(_N_ROIS)],
                    count=_N_ROIS,
                    mode="all",
                ),
                windowing=Windowing(
                    input_samples=total,
                    n_windows=1,
                    discarded_samples=0,
                    incomplete="keep",
                    duration_s=float(total) * self._tr(data),
                ),
                notes=[
                    f"variant={self.VARIANT}: D={self.EMBED_DIM}, "
                    f"layers={self.LAYERS}, heads={self.HEADS}",
                    "clean-room reimplementation (upstream code repo private); "
                    "assumes GELU FFN, post-norm blocks, sinusoidal PE on all positions",
                    "450 ROIs = Schaefer-400 + Tian-S3 canonical order",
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
            "checkpoint": self.CHECKPOINT,
            "n_rois": _N_ROIS,
            "d_model": self.EMBED_DIM,
            "layers": self.LAYERS,
            "heads": self.HEADS,
            "params": self.PARAMS,
            "upstream": self.HF_REPO,
        }

    # -- helpers --------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _resolve_checkpoint(self) -> Path:
        if self._model_dir is not None:
            hits = sorted(self._model_dir.rglob("*.pth"))
            if hits:
                return hits[0]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{self.CHECKPOINT}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return Path(hf_hub_download(self.HF_REPO, self.CHECKPOINT))

    def _tr(self, data: BrainRecording) -> float:
        sfreq = sh.require_sfreq(data.sampling_rate, self.manifest.id)
        return 1.0 / sfreq

    def _fmri(self, data: BrainRecording) -> np.ndarray:
        """Return (450, T) float32 ROI time series."""
        if data.source_path is not None or isinstance(data.data, (str, Path)):
            path = data.source_path or Path(data.data)
            if path.suffix in (".npy", ".npz"):
                d = data.data
                if path.suffix == ".npz":
                    z = np.load(path)
                    d = z[z.files[0]]
                else:
                    d = np.load(path)
                arr = np.asarray(d, dtype=np.float32)
            else:
                raise ValidationError(
                    f"F-BERT accepts parcellated .npy/.npz ROI series, got {path.suffix}."
                )
        else:
            arr = np.asarray(data.data, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] == _N_ROIS:
            return arr
        if arr.ndim == 2 and arr.shape[1] == _N_ROIS:
            return arr.T
        raise ValidationError(f"Expected (450, T) or (T, 450) fMRI ROI series, got {arr.shape}.")


class Fbert1MAdapter(_FbertAdapter):
    """F-BERT-1M: D=128, 4 layers, 4 heads (~0.85M params)."""

    VARIANT = "1m"
    CHECKPOINT = "fbert_1m.pth"
    HF_REPO = _HF_REPO_1M
    EMBED_DIM = 128
    LAYERS = 4
    HEADS = 4
    PARAMS = 851_000


class Fbert8MAdapter(_FbertAdapter):
    """F-BERT-8M: D=384, 8 layers, 8 heads (~8.07M params)."""

    VARIANT = "8m"
    CHECKPOINT = "fbert_8m.pth"
    HF_REPO = _HF_REPO_8M
    EMBED_DIM = 384
    LAYERS = 8
    HEADS = 8
    PARAMS = 8_070_000
