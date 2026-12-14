"""Pure-PyTorch ``Mamba2Simple`` — inference-equivalent port for CPU/MPS.

``mamba_ssm`` requires triton/CUDA kernels. This module re-implements the
reference (``*_ref``) math of ``mamba_ssm.modules.mamba2_simple.Mamba2Simple``
— the non-fused ``use_mem_eff_path=False`` branch — in plain PyTorch:
the chunked SSD scan of ``ssd_chunk_scan_combined_ref`` (state passing +
within-chunk scan), a causal depthwise conv1d, and the gated RMSNorm.

Parameter names and shapes are identical to ``mamba_ssm`` so upstream
checkpoints load with ``load_state_dict``. Only inference is supported.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def _chunk_state_ref(B, x, dt, dA_cumsum):
    batch, seqlen, nheads, headdim = x.shape
    _, _, nchunks, chunk_size = dt.shape
    B = repeat(B, "b l g d -> b l (g h) d", h=nheads // B.shape[2])
    if seqlen < nchunks * chunk_size:
        x = F.pad(x, (0, 0, 0, 0, 0, nchunks * chunk_size - seqlen))
        B = F.pad(B, (0, 0, 0, 0, 0, nchunks * chunk_size - seqlen))
    x = rearrange(x, "b (c l) h p -> b c l h p", l=chunk_size)
    B = rearrange(B, "b (c l) ... -> b c l ...", l=chunk_size)
    decay_states = torch.exp(dA_cumsum[:, :, :, -1:] - dA_cumsum)
    return torch.einsum(
        "bclhn,bhcl,bhcl,bclhp->bchpn",
        B.to(x.dtype),
        decay_states.to(x.dtype),
        dt.to(x.dtype),
        x,
    )


def _state_passing_ref(states, dA_chunk_cumsum):
    states = torch.cat(
        [rearrange(torch.zeros_like(states[:, 0]), "b h d -> b 1 h d"), states], dim=1
    )
    dA = F.pad(dA_chunk_cumsum, (1, 0)).cumsum(-1)
    n = dA.shape[-1]
    seg = dA[:, :, :, None] - dA[:, :, None, :]
    decay = torch.exp(seg).masked_fill(
        ~torch.tril(torch.ones(n, n, device=states.device, dtype=bool)), 0
    )
    out = torch.einsum("bhzc,bchd->bzhd", decay.to(states.dtype), states)
    return out[:, :-1]


def _chunk_scan_ref(B, C, x, dt, dA_cumsum, prev_states, D):
    batch, seqlen, nheads, headdim = x.shape
    _, _, ngroups, _ = B.shape
    _, _, nchunks, chunk_size = dt.shape
    B = repeat(B, "b l g d -> b l (g h) d", h=nheads // ngroups)
    C = repeat(C, "b l g d -> b l (g h) d", h=nheads // ngroups)
    CB = torch.einsum(
        "bclhn,bcshn->bchls",
        rearrange(C, "b (c l) h n -> b c l h n", c=nchunks),
        rearrange(B, "b (c s) h n -> b c s h n", c=nchunks),
    )
    seg = dA_cumsum[:, :, :, :, None] - dA_cumsum[:, :, :, None, :]
    decay = torch.exp(seg).masked_fill(
        ~torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=bool)), 0
    )
    scores = CB * rearrange(decay, "b h c l s -> b c h l s")
    out = torch.einsum(
        "bchls,bhcs,bcshp->bclhp",
        scores.to(x.dtype),
        dt.to(x.dtype),
        rearrange(x, "b (c s) h p -> b c s h p", c=nchunks),
    )
    state_decay = torch.exp(rearrange(dA_cumsum, "b h c l -> b c l h 1"))
    out_prev = torch.einsum(
        "bclhn,bchpn->bclhp",
        rearrange(C, "b (c l) h n -> b c l h n", c=nchunks),
        prev_states.to(C.dtype),
    ) * state_decay
    out = (out + out_prev).flatten(1, 2)
    if D.dim() == 1:
        D = rearrange(D, "h -> h 1")
    return out + x * D


def _ssd_chunk_scan(x, dt, A, B, C, chunk_size, D):
    """x (B,L,H,P); dt (B,L,H); A (H); B/C (B,L,G,N); D (H,) or (H,P)."""
    seqlen = x.shape[1]
    pad = (-seqlen) % chunk_size
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
    dt = rearrange(dt, "b (c l) h -> b h c l", l=chunk_size).float()
    dA = dt * rearrange(A, "h -> h 1 1")
    dA_cumsum = dA.cumsum(-1)
    states = _chunk_state_ref(B, x, dt, dA_cumsum)
    states_dtype = states.dtype
    if states.dtype not in (torch.float32, torch.float64):
        states = states.float()
    states = _state_passing_ref(
        rearrange(states, "... p n -> ... (p n)"), dA_cumsum[:, :, :, -1]
    )
    states = rearrange(states, "... (p n) -> ... p n", n=B.shape[-1]).to(states_dtype)
    out = _chunk_scan_ref(B, C, x, dt, dA_cumsum, states, D=D)
    return out[:, :seqlen]


def _rms_norm_gated(x, weight, z, eps, norm_before_gate=False):
    """mamba_ssm rmsnorm_fn equivalent: norm(x * silu(z)) when
    norm_before_gate=False (the Mamba2Simple convention)."""
    dtype = x.dtype
    x = x.float()
    z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    rstd = 1 / torch.sqrt(x.square().mean(-1, keepdim=True) + eps)
    out = x * rstd * weight.float()
    if z is not None and norm_before_gate:
        out = out * F.silu(z)
    return out.to(dtype)


class _RMSNormGate(nn.Module):
    """Weight-only RMSNorm holder matching mamba_ssm's RMSNormGated params."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps


class Mamba2Simple(nn.Module):
    """mamba_ssm Mamba2Simple-compatible module (eager SSD scan)."""

    def __init__(
        self,
        d_model,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=128,
        ngroups=1,
        A_init_range=(1, 16),
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        chunk_size=256,
        activation="swish",
        bias=False,
        conv_bias=True,
        learnable_init_states=False,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        self.headdim = headdim
        self.ngroups = ngroups
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.chunk_size = chunk_size
        self.learnable_init_states = learnable_init_states
        self.activation = activation

        d_in_proj = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=bias)
        conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, bias=conv_bias,
            kernel_size=d_conv, groups=conv_dim, padding=d_conv - 1,
        )
        if learnable_init_states:
            self.init_states = nn.Parameter(
                torch.zeros(self.nheads, self.headdim, d_state)
            )
        self.act = nn.SiLU()
        dt = torch.exp(
            torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        A = torch.empty(self.nheads).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = _RMSNormGate(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, u, seq_idx=None):
        del seq_idx  # varlen indexing unsupported in the eager port
        zxbcdt = self.in_proj(u)
        d_inner, ngroups, d_state = (
            self.d_inner,
            self.ngroups,
            self.d_state,
        )
        z, xBC, dt = torch.split(
            zxbcdt,
            [d_inner, d_inner + 2 * ngroups * d_state, self.nheads],
            dim=-1,
        )
        dt = F.softplus(dt + self.dt_bias)
        # causal depthwise conv1d: left pad d_conv-1, no right context
        conv_in = F.pad(xBC.transpose(1, 2), (self.d_conv - 1, 0))
        xBC = F.conv1d(
            conv_in,
            self.conv1d.weight,
            self.conv1d.bias,
            padding=0,
            groups=self.conv1d.groups,
        )
        xBC = self.act(xBC.transpose(1, 2))
        x, B, C = torch.split(
            xBC, [d_inner, ngroups * d_state, ngroups * d_state], dim=-1
        )
        x = rearrange(x, "b l (h p) -> b l h p", h=self.nheads)
        B = rearrange(B, "b l (g n) -> b l g n", g=ngroups)
        C = rearrange(C, "b l (g n) -> b l g n", g=ngroups)
        y = _ssd_chunk_scan(
            x,
            dt,
            -torch.exp(self.A_log),
            B,
            C,
            self.chunk_size,
            D=self.D,
        )
        y = rearrange(y, "b l h p -> b l (h p)")
        z = rearrange(z, "b l (h p) -> b l h p", h=self.nheads)
        y = _rms_norm_gated(
            y, self.norm.weight, z.flatten(2), self.norm.eps
        )
        return self.out_proj(y)
