"""Brain-JEPA adapter (Eric-LRL/Brain-JEPA, NeurIPS 2024 Spotlight).

Weights: HF ``eugenehp/brainjepa`` — safetensors converted from the official
checkpoint for the Rust ``brainjepa-rs`` inference port. The official repo is
Python training code; no public Python *inference* module exists, so this
adapter is a clean-room PyTorch reimplementation of the encoder, validated
against the released safetensors and mirroring ``brainjepa-rs`` semantics:

  - input ``(450, T)`` ROI series (Tian-S3 50 subcortical + Schaefer-400
    cortical, canonical order); temporally downsampled to 160 frames by
    index selection when ``T != 160`` (upstream requires ``T >= 160``),
    then **globally** z-scored over all ROI x time elements.
  - patch embed: Conv2d(1 -> 768, kernel=(1,16), stride=(1,16)) over
    ``(1, 450, 160)`` -> 450 x 10 = 4500 tokens of 768-d.
  - positional embedding ``[1, 4500, 768]`` built once at load:
      * first half: sincos over the ROI index (position = ROI row, repeated
        across the 10 temporal patches);
      * second half: learned projection of the 30-d brain-gradient
        coordinates (``gradient_mapping_450.csv``) via
        ``encoder.pos_embed_proj.predictor_pos_embed_proj``, repeated over
        time and min/max normalised to [-1, 1] (upstream "mapping" mode).
  - 12 pre-LN transformer blocks (LN -> MHA 12 heads -> LN -> MLP GELU,
    residual adds), final LayerNorm. Predictor and target_encoder weights
    are unused for feature extraction.

Output: ``embeddings`` ``(1, 768)`` mean-pooled token embedding plus
``tokens`` ``(4500, 768)`` raw encoder tokens (the JEPA representation is
per-token; downstream heads consume the full set).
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
    Scaling,
    Windowing,
)
from obrian.core.release import install_hint
from obrian.data.recording import BrainRecording
from obrian.models.base import BaseModelAdapter

_HF_REPO = "eugenehp/brainjepa"
_WEIGHT_FILE = "brainjepa.safetensors"
_GRAD_FILE = "gradient_mapping_450.csv"
_N_ROIS = 450
_N_TIME = 160
_PATCH = 16
_N_TPATCH = _N_TIME // _PATCH  # 10
_N_TOKENS = _N_ROIS * _N_TPATCH  # 4500
_EMB = 768
_DEPTH = 12
_HEADS = 12
_HEAD_DIM = _EMB // _HEADS  # 64
_MLP = 3072
_GRAD_DIM = 30
_HALF = _EMB // 2  # 384


def _build_model():
    """ViT-B encoder whose state_dict keys match ``encoder.*`` upstream names."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(_EMB, 3 * _EMB)
            self.proj = nn.Linear(_EMB, _EMB)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, n, _ = x.shape
            qkv = self.qkv(x).view(b, n, 3, _HEADS, _HEAD_DIM)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v)
            return self.proj(a.transpose(1, 2).reshape(b, n, _EMB))

    class Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(_EMB, _MLP)
            self.fc2 = nn.Linear(_MLP, _EMB)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(_EMB, eps=1e-6)
            self.attn = Attention()
            self.norm2 = nn.LayerNorm(_EMB, eps=1e-6)
            self.mlp = Mlp()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class PatchEmbed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Conv2d(1, _EMB, kernel_size=(1, _PATCH), stride=(1, _PATCH))

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = PatchEmbed()
            self.blocks = nn.ModuleList(Block() for _ in range(_DEPTH))
            self.norm = nn.LayerNorm(_EMB, eps=1e-6)

        def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            # x: (B, 1, 450, 160) -> tokens (B, 4500, 768)
            t = self.patch_embed.proj(x)  # (B, 768, 450, 10)
            t = t.permute(0, 2, 3, 1).reshape(x.shape[0], _N_TOKENS, _EMB)
            t = t + pos
            for blk in self.blocks:
                t = blk(t)
            return self.norm(t)

    class BrainJepa(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Encoder()

        def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            return self.encoder(x, pos)

    return BrainJepa()


class BrainJepaAdapter(BaseModelAdapter):
    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir
        self._model = None
        self._pos = None
        self._torch = None
        self._device = "cpu"

    # -- lifecycle ---------------------------------------------------------

    def load(self, device: str = "auto") -> None:
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelDependencyError(
                "The 'brain-jepa' model requires torch and safetensors. "
                f"{install_hint('brainjepa')}"
            ) from e

        model = _build_model()
        ckpt_path, grad_path = self._resolve_files()
        raw = load_file(str(ckpt_path))
        grad = np.loadtxt(grad_path, delimiter=",")
        if grad.shape != (_N_ROIS, _GRAD_DIM):
            raise ModelDependencyError(
                f"gradient_mapping_450.csv has shape {grad.shape}, "
                f"expected ({_N_ROIS}, {_GRAD_DIM})."
            )

        encoder_sd = {
            k: v for k, v in raw.items() if k.startswith("encoder.") and "pos_embed_proj" not in k
        }
        missing, unexpected = model.load_state_dict(encoder_sd, strict=False)
        encoder_missing = [k for k in missing if k.startswith("encoder.")]
        if encoder_missing or unexpected:
            raise ModelDependencyError(
                f"Encoder state dict mismatch: missing={encoder_missing[:5]} "
                f"unexpected={unexpected[:5]}"
            )

        pos = _build_pos_embed(
            torch,
            grad.astype(np.float32),
            raw["encoder.pos_embed_proj.predictor_pos_embed_proj.weight"].numpy(),
            raw["encoder.pos_embed_proj.predictor_pos_embed_proj.bias"].numpy(),
        )
        model.to(device).eval()
        self._model = model
        self._pos = pos.to(device)
        self._torch = torch
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._pos = None
        self._torch = None

    # -- validation ---------------------------------------------------------

    def validate_input(self, data: BrainRecording, modality: str | None = None) -> None:
        modality = modality or data.modality
        if modality != "fmri":
            raise ValidationError(f"'brain-jepa' supports fmri only, got '{modality}'.")
        arr = self._fmri(data)
        if arr.shape[0] != _N_ROIS:
            raise ValidationError(
                f"Brain-JEPA expects {_N_ROIS} ROIs (Tian-S3 50 + Schaefer-400), "
                f"got {arr.shape[0]}."
            )
        if arr.shape[1] < _N_TIME:
            raise ValidationError(
                f"Brain-JEPA needs >= {_N_TIME} timepoints (upscaling unsupported), "
                f"got {arr.shape[1]}."
            )

    # -- inference ----------------------------------------------------------

    def encode(self, data: BrainRecording, **kwargs: Any) -> dict[str, Any]:
        model = self._require_model()
        torch = self._torch
        arr = self._fmri(data)
        n_times = arr.shape[1]

        # upstream: temporal index downsample to 160 frames, then global z-score
        if n_times != _N_TIME:
            idx = np.minimum(
                (np.arange(_N_TIME) * (n_times / _N_TIME)).astype(np.int64), n_times - 1
            )
            arr = arr[:, idx]
        arr = arr.astype(np.float32)
        arr = (arr - arr.mean()) / (arr.std() + 1e-8)

        x = torch.from_numpy(arr[None, None]).to(self._device)  # (1,1,450,160)
        with torch.no_grad():
            tokens = model(x, self._pos)  # (1, 4500, 768)
        tokens_np = tokens[0].float().cpu().numpy()
        emb = tokens_np.mean(axis=0, keepdims=True)

        return {
            "embeddings": emb.astype(np.float32),
            "shape": list(emb.shape),
            "dtype": "float32",
            "device": str(self._device),
            "tokens": tokens_np.astype(np.float32),
            "preprocessing": PreprocessingRecord(
                scaling=Scaling(method="zscore", scope="global"),
                normalization="global z-score over all ROI x time elements "
                "(upstream standardise_f32_inplace)",
                channels=ChannelSelection(
                    names=[f"roi{i}" for i in range(_N_ROIS)],
                    count=_N_ROIS,
                    mode="all",
                ),
                windowing=Windowing(
                    input_samples=n_times,
                    n_windows=1,
                    discarded_samples=0,
                    incomplete="keep",
                ),
                notes=[
                    "450 ROIs = Tian-S3 50 subcortical + Schaefer-400 cortical (canonical order)",
                    (
                        f"temporal downsample to {_N_TIME} frames by index selection"
                        if n_times != _N_TIME
                        else f"{_N_TIME} frames as pretrained"
                    ),
                    "patch 16 TRs -> 4500 tokens; pos embed = sincos(ROI idx) + "
                    "min/max-normalised brain-gradient projection (mapping mode)",
                    "embeddings = mean-pooled tokens; 'tokens' key holds all 4500 x 768",
                    "clean-room PyTorch reimplementation mirroring brainjepa-rs",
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
            "checkpoint": _WEIGHT_FILE,
            "n_rois": _N_ROIS,
            "n_time": _N_TIME,
            "n_tokens": _N_TOKENS,
            "d_model": _EMB,
            "depth": _DEPTH,
            "upstream": _HF_REPO,
        }

    # -- helpers --------------------------------------------------------------

    def _require_model(self):
        if self._model is None:
            raise NotLoadedError("Adapter is not loaded. Call load() first.")
        return self._model

    def _resolve_files(self) -> tuple[Path, Path]:
        if self._model_dir is not None:
            files = {p.name: p for p in self._model_dir.rglob("*") if p.is_file()}
            w = files.get(_WEIGHT_FILE) or next(
                (p for n, p in files.items() if n.endswith((".safetensors", ".pt", ".pth"))), None
            )
            g = files.get(_GRAD_FILE) or next(
                (p for n, p in files.items() if n.endswith(".csv")), None
            )
            if w is not None and g is not None:
                return w, g
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ModelDependencyError(
                f"Downloading '{_WEIGHT_FILE}' requires the 'hf' extra. {install_hint('hf')}"
            ) from e
        return (
            Path(hf_hub_download(_HF_REPO, _WEIGHT_FILE)),
            Path(hf_hub_download(_HF_REPO, _GRAD_FILE)),
        )

    @staticmethod
    def _fmri(data: BrainRecording) -> np.ndarray:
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
                    f"brain-jepa accepts parcellated .npy/.npz ROI series, got {path.suffix}."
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


def _build_pos_embed(torch, grad: np.ndarray, grad_w: np.ndarray, grad_b: np.ndarray):
    """Build [1, 4500, 768] pos embed: sincos(ROI idx) || norm(grad projection)."""
    quarter = _HALF // 2  # 192
    omegas = torch.pow(
        torch.tensor(10000.0, dtype=torch.float32),
        -torch.arange(quarter, dtype=torch.float32) / quarter,
    )
    roi = torch.arange(_N_ROIS, dtype=torch.float32)[:, None]  # (450,1)
    ang = roi * omegas[None, :]  # (450,192)
    emb_h_roi = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)  # (450,384)
    emb_h = emb_h_roi.repeat_interleave(_N_TPATCH, dim=0)  # (4500,384)

    # gradient projection: grad (450,30) @ W.t (30,384) + b -> (450,384)
    g = torch.from_numpy(grad)
    w = torch.from_numpy(np.ascontiguousarray(grad_w.T))  # ckpt [384,30] -> [30,384]
    b = torch.from_numpy(grad_b)
    proj = g @ w + b  # (450,384)
    emb_w_roi = proj.repeat_interleave(_N_TPATCH, dim=0)  # (4500,384)
    flat = emb_w_roi.reshape(-1)
    emb_w = (emb_w_roi - flat.min()) / (flat.max() - flat.min()).clamp_min(1e-12) * 2.0 - 1.0

    pos = torch.cat([emb_h, emb_w], dim=1)  # (4500,768)
    return pos.unsqueeze(0)
