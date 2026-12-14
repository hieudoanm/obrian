"""Vendored Mantis-8M model code (vfeofanov/mantis, Apache-2.0).

Consolidated from ``src/mantis/architecture/version1.py`` (``Mantis8M``,
``TokenGeneratorUnit``, ``ViTUnit``) plus ``tokgen_utils`` and
``transformer_v1_utils``. Only the legacy ``vit_unit`` checkpoint path is
kept — ``paris-noah/Mantis-8M`` ``model.safetensors`` uses ``vit_unit.*``
keys and loads with ``load_state_dict(strict=True)``. ``MantisV1`` /
``TransformerUnit`` (the ``transf_unit`` naming used by newer checkpoints)
are not vendored.
"""

from __future__ import annotations

import math

import torch
from einops import pack, rearrange, repeat, unpack
from torch import nn


class Convolution(nn.Module):
    def __init__(self, kernel_size, out_channels, dilation):
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels=1, out_channels=out_channels,
            kernel_size=kernel_size, dilation=1, padding=padding,
        )

    def forward(self, x):
        return self.conv(x).transpose(1, 2)


class LinearEncoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.layer_norm = nn.LayerNorm(normalized_shape=output_dim, eps=1e-15)

    def forward(self, x):
        return self.layer_norm(self.linear(x))


class ScalarEncoder(nn.Module):
    def __init__(self, k, hidden_dim):
        super().__init__()
        self.w = nn.Parameter(torch.rand((1, hidden_dim), dtype=torch.float))
        self.b = nn.Parameter(torch.rand((1, hidden_dim), dtype=torch.float))
        self.k = k
        self.layer_norm = nn.LayerNorm(normalized_shape=hidden_dim, eps=1e-15)

    def forward(self, x):
        return self.layer_norm(x * self.w + self.k * self.b)


class MultiScaledScalarEncoder(nn.Module):
    def __init__(self, scales, hidden_dim, epsilon):
        super().__init__()
        # non-persistent: paris-noah/Mantis-8M safetensors omits these buffers
        self.register_buffer("scales", torch.tensor(scales), persistent=False)
        self.epsilon = epsilon
        self.encoders = nn.ModuleList(
            [ScalarEncoder(k, hidden_dim) for k in scales]
        )

    def forward(self, x):
        alpha = abs(
            1
            / torch.log(
                torch.matmul(abs(x), 1 / self.scales.reshape(1, -1))
                + self.epsilon
            )
        )
        alpha = alpha / torch.sum(alpha, dim=-1, keepdim=True)
        alpha = torch.unsqueeze(alpha, dim=-1)
        y = [encoder(x) for encoder in self.encoders]
        y = torch.stack(y, dim=-2)
        return torch.sum(y * alpha, dim=-2)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoder (seq_len, batch, d_model -> +pe)."""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(0)])


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv
        )
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x, return_layer=-1):
        for i, (attn, ff) in enumerate(self.layers):
            x = attn(x) + x
            x = ff(x) + x
            if return_layer == i:
                return x
        return x


class TokenGeneratorUnit(nn.Module):
    def __init__(
        self, hidden_dim, num_patches, patch_window_size, scalar_scales,
        hidden_dim_scalar_enc, epsilon_scalar_enc,
    ):
        super().__init__()
        self.num_patches = num_patches
        num_ts_feats = 2  # original ts + its diff
        kernel_size = patch_window_size + 1 if patch_window_size % 2 == 0 else patch_window_size
        self.convs = nn.ModuleList(
            [Convolution(kernel_size=kernel_size, out_channels=hidden_dim, dilation=1)
             for _ in range(num_ts_feats)]
        )
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(normalized_shape=hidden_dim, eps=1e-5) for _ in range(num_ts_feats)]
        )
        if scalar_scales is None:
            scalar_scales = [1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4]
        num_scalar_stats = 2  # mean + std
        self.scalar_encoders = nn.ModuleList(
            [
                MultiScaledScalarEncoder(scalar_scales, hidden_dim_scalar_enc, epsilon_scalar_enc)
                for _ in range(num_scalar_stats)
            ]
        )
        self.linear_encoder = LinearEncoder(
            hidden_dim_scalar_enc * num_scalar_stats + hidden_dim * num_ts_feats,
            hidden_dim,
        )
        self.ts_scaler = lambda x: (
            x - torch.mean(x, axis=2, keepdim=True)
        ) / (torch.std(x, axis=2, keepdim=True) + 1e-5)

    def forward(self, x):
        with torch.no_grad():
            x_patched = x.reshape(x.shape[0], self.num_patches, -1)
            statistics = [
                torch.mean(x_patched, axis=-1, keepdim=True),
                torch.std(x_patched, axis=-1, keepdim=True),
            ]
        scalar_embeddings = [
            self.scalar_encoders[i](statistics[i]) for i in range(len(statistics))
        ]
        ts_var_embeddings = []
        with torch.no_grad():
            diff_x = torch.diff(x, n=1, axis=2)
            diff_x = torch.nn.functional.pad(diff_x, (0, 1))
        embedding = self.convs[0](self.ts_scaler(diff_x))
        ts_var_embeddings.append(embedding)
        embedding = self.convs[1](self.ts_scaler(x))
        ts_var_embeddings.append(embedding)
        patched_ts_var_embeddings = []
        for i, embedding in enumerate(ts_var_embeddings):
            embedding = self.layer_norms[i](embedding)
            embedding = embedding.reshape(
                embedding.shape[0], self.num_patches, -1, embedding.shape[2]
            )
            embedding = torch.mean(embedding, dim=2)
            patched_ts_var_embeddings.append(embedding)
        x_embeddings = torch.cat(
            [
                torch.cat(patched_ts_var_embeddings, dim=-1),
                torch.cat(scalar_embeddings, dim=-1),
            ],
            dim=-1,
        )
        return self.linear_encoder(x_embeddings)


class ViTUnit(nn.Module):
    def __init__(self, hidden_dim, num_patches, depth, heads, mlp_dim, dim_head, dropout, device):
        super().__init__()
        self.pos_encoder = PositionalEncoding(
            d_model=hidden_dim, dropout=dropout, max_len=num_patches + 1
        )
        self.cls_token = nn.Parameter(torch.randn(hidden_dim).to(device))
        self.transformer = Transformer(
            hidden_dim, depth, heads, dim_head, mlp_dim, dropout
        )

    def forward(self, x):
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, "d -> b d", b=b)
        x_embeddings, ps = pack([cls_tokens, x], "b * d")
        x_embeddings = self.pos_encoder(x_embeddings.transpose(0, 1)).transpose(0, 1)
        x_embeddings = self.transformer(x_embeddings)
        cls_tokens, _ = unpack(x_embeddings, ps, "b * d")
        return cls_tokens.reshape(cls_tokens.shape[0], -1)


class Mantis8M(nn.Module):
    """Legacy Mantis-8M checkpoint layout (``vit_unit.*`` state-dict keys)."""

    def __init__(
        self, seq_len=512, hidden_dim=256, num_patches=32, scalar_scales=None,
        hidden_dim_scalar_enc=32, epsilon_scalar_enc=1.1, transf_depth=6,
        transf_num_heads=8, transf_mlp_dim=512, transf_dim_head=128,
        transf_dropout=0.1, device="cpu", pre_training=False,
    ):
        super().__init__()
        assert (seq_len % num_patches) == 0
        patch_window_size = int(seq_len / num_patches)
        self.hidden_dim = hidden_dim
        self.num_patches = num_patches
        self.scalar_scales = scalar_scales
        self.hidden_dim_scalar_enc = hidden_dim_scalar_enc
        self.epsilon_scalar_enc = epsilon_scalar_enc
        self.seq_len = seq_len
        self.pre_training = pre_training
        self.tokgen_unit = TokenGeneratorUnit(
            hidden_dim=hidden_dim, num_patches=num_patches,
            patch_window_size=patch_window_size, scalar_scales=scalar_scales,
            hidden_dim_scalar_enc=hidden_dim_scalar_enc,
            epsilon_scalar_enc=epsilon_scalar_enc,
        )
        self.vit_unit = ViTUnit(
            hidden_dim=hidden_dim, num_patches=num_patches, depth=transf_depth,
            heads=transf_num_heads, mlp_dim=transf_mlp_dim, dim_head=transf_dim_head,
            dropout=transf_dropout, device=device,
        )
        self.prj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, self.hidden_dim)
        )

    def forward(self, x):
        x_embeddings = self.tokgen_unit(x)
        vit_out = self.vit_unit(x_embeddings)
        if self.pre_training:
            return self.prj(vit_out)
        return vit_out
