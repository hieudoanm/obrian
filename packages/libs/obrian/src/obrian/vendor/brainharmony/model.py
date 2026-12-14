"""PyTorch port of the Brain-Harmony harmonix-f fMRI encoder.

Architecture and inference contract reproduced from hzlab/Brain-Harmony
(NeurIPS 2025) and the benchmark-validated Rust port eugenehp/brainharmony-rs:

  - input ``[B, 1, 400, T]`` (Schaefer-400 ROI time series, T multiple of 48),
    z-scored per ROI over time before encoding;
  - patch embedding is a linear projection of each non-overlapping
    48-timepoint patch (checkpoint stores it conv-shaped ``[768,1,1,48]``);
  - tokens are ROI-major: token index ``roi * n_time_patches + t_patch``;
  - positional embedding per token is ``cat[emb_h, emb_w]`` (768-d) where
    ``emb_h`` is a 384-d sincos function of the ROI index only and ``emb_w``
    is the mean of the brain-gradient projection (30-d) and geometric-harmonics
    projection (200-d), repeated across time patches and min-max normalised
    to [-1, 1] globally — positional information is purely spatial;
  - 12 pre-norm transformer blocks (fused qkv, 12 heads, GELU MLP 4x),
    final LayerNorm; no CLS token in the released checkpoint.

Only the encoder is ported — the JEPA predictor/decoder in the checkpoint is
pretraining machinery and is not needed for embeddings.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

N_ROIS = 400
PATCH_SIZE = 48
EMBED_DIM = 768
DEPTH = 12
NUM_HEADS = 12
GRAD_DIM = 30
GEOH_DIM = 200
_HALF = EMBED_DIM // 2  # 384


def sincos_roi_table(n_rois: int = N_ROIS) -> np.ndarray:
    """384-d sincos positional embedding per ROI index (float32 [n_rois, 384])."""
    quarter = _HALF // 2  # 192
    out = np.zeros((n_rois, _HALF), dtype=np.float64)
    for h in range(n_rois):
        for k in range(quarter):
            omega = 1.0 / (10000.0 ** (k / quarter))
            angle = h * omega
            out[h, k] = math.sin(angle)
            out[h, quarter + k] = math.cos(angle)
    return out.astype(np.float32)


def load_gradient_csv(path: str | Path) -> np.ndarray:
    """gradient_mapping_400.csv — no header, 400 rows x 30 cols."""
    arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if arr.shape != (N_ROIS, GRAD_DIM):
        raise ValueError(f"gradient csv shape {arr.shape}, expected {(N_ROIS, GRAD_DIM)}")
    return arr


def load_geoh_csv(path: str | Path) -> np.ndarray:
    """schaefer400_roi_eigenmodes.csv — header row, ROI_* index column, 400x200."""
    arr = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float32)[:, 1:]
    if arr.shape != (N_ROIS, GEOH_DIM):
        raise ValueError(f"geoh csv shape {arr.shape}, expected {(N_ROIS, GEOH_DIM)}")
    return arr.astype(np.float32)


def build_encoder(torch):
    """Construct the encoder module tree (uninitialised)."""
    nn = torch.nn

    class PatchEmbed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(PATCH_SIZE, EMBED_DIM, bias=True)

        def forward(self, x):  # x: [B, 1, 400, T]
            b, _c, h, w = x.shape
            n_t = w // PATCH_SIZE
            x = x.reshape(b, h, n_t, PATCH_SIZE).reshape(b, h * n_t, PATCH_SIZE)
            return self.proj(x)  # [B, h*n_t, 768]

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(EMBED_DIM, 3 * EMBED_DIM, bias=True)
            self.proj = nn.Linear(EMBED_DIM, EMBED_DIM, bias=True)
            self.num_heads = NUM_HEADS
            self.head_dim = EMBED_DIM // NUM_HEADS
            self.scale = self.head_dim**-0.5

        def forward(self, x):
            b, n, c = x.shape
            qkv = (
                self.qkv(x)
                .reshape(b, n, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            x = (attn @ v).transpose(1, 2).reshape(b, n, c)
            return self.proj(x)

    class Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(EMBED_DIM, 4 * EMBED_DIM, bias=True)
            self.fc2 = nn.Linear(4 * EMBED_DIM, EMBED_DIM, bias=True)
            self.act = nn.GELU()

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(EMBED_DIM)
            self.attn = Attention()
            self.norm2 = nn.LayerNorm(EMBED_DIM)
            self.mlp = Mlp()

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class PosEmbed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.grad_proj = nn.Linear(GRAD_DIM, _HALF, bias=True)
            self.geo_harm_proj = nn.Linear(GEOH_DIM, _HALF, bias=True)
            self.register_buffer(
                "emb_h_table", torch.from_numpy(sincos_roi_table()), persistent=False
            )

        def forward(self, gradient, geoh, n_time_patches: int):
            # gradient/geoh: [400, 30] / [400, 200] on the module device
            per_roi = (self.grad_proj(gradient) + self.geo_harm_proj(geoh)) * 0.5  # [400, 384]
            emb_w = per_roi.repeat_interleave(n_time_patches, dim=0)  # [400*n_t, 384]
            w_min, w_max = emb_w.min(), emb_w.max()
            emb_w = (emb_w - w_min) / (w_max - w_min).clamp(min=1e-8) * 2.0 - 1.0
            emb_h = self.emb_h_table.repeat_interleave(n_time_patches, dim=0)  # [400*n_t, 384]
            return torch.cat([emb_h, emb_w], dim=1).unsqueeze(0)  # [1, n_tokens, 768]

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = PatchEmbed()
            self.pos_embed = PosEmbed()
            self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            self.norm = nn.LayerNorm(EMBED_DIM)

        def forward(self, x, gradient, geoh):
            n_t = x.shape[-1] // PATCH_SIZE
            x = self.patch_embed(x)
            x = x + self.pos_embed(gradient, geoh, n_t)
            for block in self.blocks:
                x = block(x)
            return self.norm(x)  # [B, n_tokens, 768]

    return Encoder()


def load_encoder_weights(model, safetensors_path: str | Path, torch) -> None:
    """Load the ``encoder.*`` tensors from harmonix-f.safetensors (strict)."""
    from safetensors import safe_open

    state = {}
    with safe_open(str(safetensors_path), framework="pt") as f:
        for key in f.keys():
            if not key.startswith("encoder."):
                continue
            short = key[len("encoder.") :]
            if short.startswith("pos_embed.emb_h") or "decoder" in short:
                continue  # sincos tables are recomputed; decoder pos proj unused
            tensor = f.get_tensor(key)
            if short == "patch_embed.proj.weight":
                tensor = tensor.reshape(EMBED_DIM, PATCH_SIZE)  # [768,1,1,48] -> linear
            state[short] = tensor
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k != "pos_embed.emb_h_table"]
    if missing or unexpected:
        raise ValueError(f"brainharmony weight load mismatch: missing={missing} unexpected={unexpected}")
