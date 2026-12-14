"""Pure-PyTorch drop-in for the ``mamba_ssm.Mamba`` module used by NeuroSTORM.

``mamba_ssm`` requires triton/CUDA kernels and cannot run on CPU/MPS. This
module re-implements the inference math of ``mamba_ssm.modules.mamba_simple.Mamba``
(exact ``selective_scan_ref`` semantics from ``mamba_ssm/ops/selective_scan_interface.py``)
in plain PyTorch so the vendored NeuroSTORM encoder runs anywhere torch does.

Parameter names/shapes are identical to ``mamba_ssm`` so upstream checkpoints
load with ``load_state_dict(strict=True)``. ``Mamba2`` is provided only for
import compatibility — NeuroSTORM never instantiates it.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mamba(nn.Module):
    """mamba_ssm.Mamba-compatible module (S4-style selective scan, eager path)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | str = "auto",
        bias: bool = False,
        conv_bias: bool = True,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        **kwargs,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = (
            math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        )

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.activation = "silu"
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(
            self.d_inner, 1
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        inference_params=None,
        **kwargs,
    ) -> torch.Tensor:
        """hidden_states: (B, L, D) -> (B, L, D)."""
        if inference_params is not None:
            raise NotImplementedError("Cached decoding is not supported.")
        batch, seqlen, _ = hidden_states.shape
        dtype = hidden_states.dtype

        xz = self.in_proj(hidden_states).transpose(1, 2)  # (B, 2*di, L)
        x, z = xz.chunk(2, dim=1)

        x = self.act(self.conv1d(x)[..., :seqlen])  # (B, di, L)

        x_dbl = self.x_proj(x.transpose(1, 2))  # (B, L, dt_rank + 2*ds)
        dt, B, C = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        # mamba_ssm applies dt_proj.weight only here; the bias enters the
        # selective scan as delta_bias (added before softplus).
        dt = F.linear(dt, self.dt_proj.weight).transpose(1, 2)  # (B, di, L)
        B = B.transpose(1, 2)  # (B, ds, L)
        C = C.transpose(1, 2)  # (B, ds, L)
        u = x  # (B, di, L)

        A = -torch.exp(self.A_log.float())  # (di, ds)
        D = self.D.float()
        delta = F.softplus(
            dt.float() + self.dt_proj.bias.float()[None, :, None]
        )  # (B, di, L)

        di, ds = self.d_inner, self.d_state
        h = u.new_zeros(batch, di, ds, dtype=torch.float32)
        ys = []
        for i in range(seqlen):
            dA = torch.exp(delta[:, :, i, None] * A[None, :, :])
            dB = (
                delta[:, :, i, None]
                * B[:, None, :, i]
                * u[:, :, i, None]
            )
            h = dA * h + dB
            ys.append((h * C[:, None, :, i]).sum(dim=-1))
        y = torch.stack(ys, dim=2)  # (B, di, L)

        out = y + u * D[None, :, None]
        out = out * F.silu(z)
        out = self.out_proj(out.transpose(1, 2).to(dtype))
        return out


class Mamba2(Mamba):
    """Import-compatibility stub — NeuroSTORM never instantiates Mamba2."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "Mamba2 is not implemented in obrian's pure-PyTorch fallback; "
            "NeuroSTORM only uses Mamba."
        )
