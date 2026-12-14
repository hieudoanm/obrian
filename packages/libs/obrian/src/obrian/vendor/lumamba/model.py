"""LuMamba encode-path port (pulp-bio/biofoundation, Apache-2.0).

LuMamba (Broustail & Ingolfsson et al., ETH Zurich / PulpBio) is a
query-unified hybrid: LUNA's patch+position/frequency embedding and learned-
query cross-attention channel unification, followed by a bidirectional
Mamba stack instead of LUNA's transformer blocks. This module reproduces
the upstream ``encode()`` path only — the reconstruction decoder, channel
embedding table and classification heads are pretraining/finetuning
machinery and are not needed for embeddings. Module tree mirrors the
upstream ``models.LuMamba.LuMamba`` naming so checkpoint keys load after
stripping the lightning ``model.`` prefix.

Upstream references: github.com/pulp-bio/biofoundation ``models/LuMamba.py``,
``models/LUNA.py``, ``models/FEMBA.py`` (Apache-2.0). The CUDA-only
``mamba_ssm`` dependency is replaced by the pure-PyTorch Mamba-1 port in
``mamba1.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from obrian.vendor.lumamba.mamba1 import Mamba


class Mlp(nn.Module):
    """timm ``layers.Mlp`` replica: fc1 -> act -> drop1 -> norm -> fc2 -> drop2.

    Parameter names (fc1/fc2/norm) match timm exactly so upstream checkpoints
    load unchanged.
    """

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, norm_layer=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        return self.drop2(x)

PATCH_SIZE = 40
NUM_QUERIES = 6
EMBED_DIM = 64
NUM_HEADS = 2
NUM_BLOCKS = 2
D_MODEL = NUM_QUERIES * EMBED_DIM  # 384


def nerf_positional_encoding(coords: torch.Tensor, embed_size: int) -> torch.Tensor:
    """coords: (N, C, 3) -> (N, C, embed_size) — verbatim upstream math."""
    N, C, dim = coords.shape
    device = coords.device
    freqs = embed_size // (2 * dim)
    leftover = embed_size - freqs * 2 * dim
    freq_bands = 2.0 ** torch.arange(freqs, device=device).float()
    scaled_coords = coords.unsqueeze(-1) * freq_bands.view(1, 1, 1, -1)
    sin_enc = torch.sin(scaled_coords)
    cos_enc = torch.cos(scaled_coords)
    encoded = torch.stack([sin_enc, cos_enc], dim=-1).permute(0, 1, 3, 2, 4).reshape(N, C, freqs * dim * 2)
    if leftover > 0:
        pad = torch.zeros(N, C, leftover, device=device, dtype=coords.dtype)
        encoded = torch.cat([encoded, pad], dim=-1)
    return encoded


class PatchEmbedNetwork(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, patch_size=PATCH_SIZE):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.in_channels = 1
        self.out_channels = int(embed_dim // 4)
        self.groups = 4
        self.kernel_size = int(patch_size // 2)
        self.proj_in = nn.Sequential(
            nn.Conv2d(self.in_channels, self.out_channels, kernel_size=(1, self.kernel_size - 1), stride=(1, self.kernel_size // 2), padding=(0, self.kernel_size // 2 - 1)),
            nn.GroupNorm(self.groups, self.out_channels),
            nn.GELU(),
            nn.Conv2d(self.out_channels, self.out_channels, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(self.groups, self.out_channels),
            nn.GELU(),
            nn.Conv2d(self.out_channels, self.out_channels, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(self.groups, self.out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        x = rearrange(x, "B C (S P) -> B (C S) P", P=self.patch_size)
        x = x.unsqueeze(1)
        x = self.proj_in(x)
        return rearrange(x, "B E CS D -> B CS (D E)")


class FrequencyFeatureEmbedder(nn.Module):
    def __init__(self, patch_size=PATCH_SIZE, embed_dim=EMBED_DIM):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        in_features = 2 * (patch_size // 2 + 1)
        self.frequency_to_embed = Mlp(in_features=in_features, hidden_features=int(4 * in_features), out_features=embed_dim)

    def forward(self, x):
        B, C, T = x.size()
        S = T // self.patch_size
        x = x.view(B, C, S, self.patch_size)
        freq_representation = torch.fft.rfft(x, dim=-1)
        magnitude = torch.abs(freq_representation)
        phase = torch.angle(freq_representation)
        freq_features = torch.cat((magnitude, phase), dim=-1)
        embedded = self.frequency_to_embed(freq_features)
        return rearrange(embedded, "B C t D -> B (C t) D")


class CrossAttentionBlock(nn.Module):
    def __init__(self, num_queries=NUM_QUERIES, input_embed_dim=EMBED_DIM, num_heads=NUM_HEADS, ff_dim=int(4.0 * EMBED_DIM), dropout_p=0.1):
        super().__init__()
        self.num_queries = num_queries
        self.query_embed = nn.Parameter(torch.zeros(1, num_queries, input_embed_dim))
        self.cross_attention = nn.MultiheadAttention(embed_dim=input_embed_dim, num_heads=num_heads, dropout=dropout_p, batch_first=True)
        self.temparature = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.ffn = Mlp(input_embed_dim, ff_dim, input_embed_dim, act_layer=nn.GELU, drop=dropout_p, norm_layer=nn.LayerNorm)
        self.keys_norm = nn.LayerNorm(input_embed_dim)
        self.values_norm = nn.LayerNorm(input_embed_dim)
        self.queries_norm = nn.LayerNorm(input_embed_dim)
        self.query_self_attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(input_embed_dim, nhead=num_heads, activation="gelu", dim_feedforward=ff_dim, batch_first=True, norm_first=True),
            num_layers=3,
        )

    def forward(self, x):
        batch_size, num_channels, _ = x.size()
        queries = self.query_embed.repeat(batch_size, 1, 1)
        queries = self.queries_norm(queries)
        keys = self.keys_norm(x)
        values = self.values_norm(x)
        attention_out, attention_scores = self.cross_attention(query=queries, key=keys, value=values)
        attention_out = self.ffn(attention_out) + attention_out
        attention_out = self.query_self_attn(attention_out)
        return attention_out, attention_scores


class MambaWrapper(nn.Module):
    def __init__(self, d_model=D_MODEL, expand=2):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, expand=expand)
        self.mamba_rev = Mamba(d_model=d_model, expand=expand)

    def forward(self, hidden_states):
        out = self.mamba_fwd(hidden_states)
        out_rev = self.mamba_rev(hidden_states.flip(dims=(1,))).flip(dims=(1,))
        return out + out_rev  # checkpoint trains bidirectional_strategy="add"


class LuMambaEncoder(nn.Module):
    """Encode-path subset of upstream LuMamba: embed + unify + mamba stack."""

    def __init__(self):
        super().__init__()
        self.embed_dim = EMBED_DIM
        self.num_queries = NUM_QUERIES
        self.patch_size = PATCH_SIZE
        self.patch_embed_size = EMBED_DIM
        self.patch_embed = PatchEmbedNetwork(embed_dim=EMBED_DIM, patch_size=PATCH_SIZE)
        self.freq_embed = FrequencyFeatureEmbedder(embed_dim=EMBED_DIM, patch_size=PATCH_SIZE)
        self.channel_location_embedder = nn.Sequential(
            Mlp(in_features=EMBED_DIM, out_features=EMBED_DIM, hidden_features=int(EMBED_DIM * 2), act_layer=nn.GELU, drop=0.0, norm_layer=nn.LayerNorm),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.cross_attn = CrossAttentionBlock()
        self.d_model = D_MODEL
        self.mamba_blocks = nn.ModuleList(MambaWrapper(d_model=D_MODEL) for _ in range(NUM_BLOCKS))
        self.norm_layers = nn.ModuleList(nn.LayerNorm(D_MODEL) for _ in range(NUM_BLOCKS))

    def prepare_tokens(self, x_signal, channel_locations):
        num_channels = channel_locations.shape[1]
        num_patches_per_channel = x_signal.shape[-1] // self.patch_size
        x_patched = self.patch_embed(x_signal)
        freq_embed = self.freq_embed(x_signal)
        x_patched = x_patched + freq_embed
        x_masked = x_patched.clone()
        channel_min = torch.min(channel_locations, dim=1, keepdim=True)[0]
        channel_max = torch.max(channel_locations, dim=1, keepdim=True)[0]
        channel_locations = (channel_locations - channel_min) / (channel_max - channel_min + 1e-8)
        channel_locations = nerf_positional_encoding(channel_locations, self.patch_embed_size)
        channel_locations_emb = self.channel_location_embedder(channel_locations)
        x_tokenized = rearrange(x_masked, "B (C t) D -> (B t) C D", C=num_channels)
        channel_locations_emb = channel_locations_emb.repeat(num_patches_per_channel, 1, 1)
        return x_tokenized + channel_locations_emb

    def forward(self, x_signal, channel_locations):
        """Upstream ``encode()``: (B, C, T) + (B, C, 3) -> (B, S, 384)."""
        B, C, T = x_signal.shape
        x = self.prepare_tokens(x_signal, channel_locations)
        x, _ = self.cross_attn(x)
        x = rearrange(x, "(B t) Q D -> B t (Q D)", B=B)
        for mamba_block, norm_layer in zip(self.mamba_blocks, self.norm_layers):
            res = x
            x = norm_layer(x)
            x = mamba_block(x)
            x = x + res
        return x


def load_encoder_weights(model: LuMambaEncoder, safetensors_path: str) -> None:
    """Strict-load the encode-path keys from an upstream LuMamba checkpoint.

    Checkpoint keys carry the lightning ``model.`` prefix; decoder/classifier
    tensors are ignored by design (encode-only port).
    """
    from safetensors import safe_open

    keep_prefixes = (
        "model.patch_embed.",
        "model.freq_embed.",
        "model.channel_location_embedder.",
        "model.mask_token",
        "model.cross_attn.",
        "model.mamba_blocks.",
        "model.norm_layers.",
    )
    state = {}
    with safe_open(str(safetensors_path), framework="pt") as f:
        for key in f.keys():
            if key.startswith(keep_prefixes):
                state[key[len("model.") :]] = f.get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "mask_token" not in k]
    if missing or unexpected:
        raise ValueError(f"lumamba weight load mismatch: missing={missing} unexpected={unexpected}")
