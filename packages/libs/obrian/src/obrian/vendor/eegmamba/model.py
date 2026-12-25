"""Vendored EEGMamba model code (wjq-learning/EEGMamba, MIT).

Pure-PyTorch port of ``models/eegmamba.py`` + ``modules/mixer_seq_simple.py``:
the patch embedding (temporal depthwise-ish conv + rfft spectral projection +
7x7 depthwise positional conv) and the 12-block Mamba2 encoder are rebuilt on
``obrian.vendor.mamba2_torch.Mamba2Simple`` because ``mamba_ssm`` requires
CUDA/triton kernels. The mamba_ssm ``Block`` fused add+RMSNorm is reproduced
eagerly: ``residual = h + residual; y = rmsnorm(residual); h = mixer(y)``,
with a sequence flip after every block and a final RMSNorm — matching
``MixerModel.forward`` exactly.

Parameter names/shapes are identical to upstream so
``pretrained_EEGMamba.pth`` loads with ``load_state_dict(strict=True)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from obrian.vendor.mamba2_torch.mamba2_simple import Mamba2Simple


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """mamba_ssm RMSNorm (no bias): x * rsqrt(mean(x^2) + eps) * weight, fp32."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


class _RMSNormWeight(nn.Module):
    """Weight-only RMSNorm matching mamba_ssm's RMSNorm parameters."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps


class _MixerBlock(nn.Module):
    """mamba_ssm ``Block`` (fused_add_norm, rms_norm, no MLP) — eager form."""

    def __init__(self, d_model: int, ssm_cfg: dict):
        super().__init__()
        self.norm = _RMSNormWeight(d_model, eps=1e-5)
        self.mixer = Mamba2Simple(d_model=d_model, **ssm_cfg)

    def forward(self, hidden_states, residual=None):
        s = hidden_states if residual is None else hidden_states + residual
        y = _rms_norm(s, self.norm.weight, self.norm.eps)
        return self.mixer(y), s


class MixerModel(nn.Module):
    """12 x Block + final RMSNorm; flips the sequence after each block."""

    def __init__(self, d_model=200, n_layer=12, d_intermediate=0, ssm_cfg=None):
        super().__init__()
        assert d_intermediate == 0, "GatedMLP branch not vendored"
        cfg = dict(ssm_cfg or {})
        cfg.pop("layer", None)
        self.layers = nn.ModuleList(
            [_MixerBlock(d_model, cfg) for _ in range(n_layer)]
        )
        self.norm_f = _RMSNormWeight(d_model, eps=1e-5)

    def forward(self, hidden_states):
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual)
            hidden_states = hidden_states.flip(1)
            residual = residual.flip(1)
        return _rms_norm(hidden_states + residual, self.norm_f.weight, self.norm_f.eps)


class PatchEmbedding(nn.Module):
    """Temporal conv branch + rfft magnitude spectral branch + positional conv."""

    def __init__(self, in_dim=200, out_dim=200, d_model=200, seq_len=30):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(7, 7), stride=(1, 1),
                      padding=(3, 3), groups=d_model, bias=False),
        )
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 49), stride=(1, 25),
                      padding=(0, 24), bias=False),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(101, d_model, bias=False),
            nn.Dropout(0.1),
        )

    def forward(self, x, mask=None):
        bz, ch_num, patch_num, patch_size = x.shape
        if mask is None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding
        # (B, C, L, P) -> (B, C*L, P): 'b c l d -> b d c l -> b (c l) d'
        time_x = mask_x.reshape(bz, ch_num * patch_num, patch_size).unsqueeze(1)
        time_emb = self.proj_in(time_x)
        time_emb = time_emb.permute(0, 2, 1, 3).reshape(bz, ch_num, patch_num, self.d_model)
        freq_x = mask_x  # already (B, C, L, P)
        spectral = torch.abs(torch.fft.rfft(freq_x, dim=-1, norm="forward"))
        spectral_emb = self.spectral_proj(spectral)
        patch_emb = time_emb + spectral_emb
        pos = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))
        patch_emb = patch_emb + pos.permute(0, 2, 3, 1)
        return patch_emb


class EEGMamba(nn.Module):
    """Upstream EEGMamba: PatchEmbedding -> 12x Mamba2 -> Linear(200, 200)."""

    def __init__(self, in_dim=200, out_dim=200, d_model=200, seq_len=30,
                 n_layer=12, headdim=50, d_state=64, ngroups=1):
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)
        ssm_cfg = {
            "headdim": headdim,
            "d_state": d_state,
            "ngroups": ngroups,
            "expand": 2,
            "d_conv": 4,
            "chunk_size": 256,
        }
        self.encoder = MixerModel(d_model=d_model, n_layer=n_layer,
                                  d_intermediate=0, ssm_cfg=ssm_cfg)
        self.proj_out = nn.Sequential(nn.Linear(d_model, out_dim))

    def forward(self, x):
        bz, ch_num, seq_len, patch_size = x.shape
        hidden = self.patch_embedding(x)
        hidden = hidden.reshape(bz, ch_num * seq_len, -1)
        hidden = self.encoder(hidden)
        hidden = hidden.reshape(bz, ch_num, seq_len, -1)
        return self.proj_out(hidden)
