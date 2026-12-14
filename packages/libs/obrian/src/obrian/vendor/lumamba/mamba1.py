"""Pure-PyTorch Mamba-1 (selective scan) — inference port for CPU/MPS.

``mamba_ssm`` requires triton/CUDA kernels. This module re-implements the
reference math of ``mamba_ssm.modules.mamba_simple.Mamba`` (the
``use_fast_path=False`` branch) in plain PyTorch: causal depthwise conv1d,
input-dependent discretised selective scan implemented as a sequential
recurrence, gated output projection.

Parameter names and shapes are identical to ``mamba_ssm``'s Mamba so upstream
checkpoints load with ``load_state_dict``. Only inference is supported.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mamba(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str | int = "auto",
        **kwargs,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = int(dt_rank) if isinstance(dt_rank, int) else (d_model + 15) // 16

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # dt_proj bias is initialised upstream as softplus-inverse of a
        # log-uniform draw; values come from the checkpoint either way.
        self.A_log = nn.Parameter(torch.zeros(self.d_inner, self.d_state))
        self.D = nn.Parameter(torch.zeros(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, hidden_states, inference_params=None):
        # hidden_states: (B, L, D)
        b, l, d = hidden_states.shape
        xz = self.in_proj(hidden_states)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        x = x.transpose(1, 2)  # (B, d_inner, L)
        x = self.conv1d(x)[:, :, :l]  # causal trim
        x = F.silu(x)
        x = x.transpose(1, 2)  # (B, L, d_inner)

        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)
        dt, Bmat, Cmat = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = self.dt_proj(dt)  # (B, L, d_inner)
        dt = F.softplus(dt)

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        # selective scan, sequential recurrence over L:
        #   h_t = exp(dt_t * A) * h_{t-1} + (dt_t * x_t)[:,None] * B_t
        #   y_t = C_t . h_t + D * x_t
        x_f = x.float()
        dt_f = dt.float()
        Bf = Bmat.float()  # (B, L, d_state)
        Cf = Cmat.float()
        h = torch.zeros(b, self.d_inner, self.d_state, dtype=torch.float32, device=x.device)
        dA = torch.exp(dt_f.unsqueeze(-1) * A)  # (B, L, d_inner, d_state)
        dBx = (dt_f * x_f).unsqueeze(-1) * Bf.unsqueeze(2)  # (B, L, d_inner, d_state)
        ys = []
        for t in range(l):
            h = dA[:, t] * h + dBx[:, t]  # (B, d_inner, d_state)
            ys.append(torch.einsum("bds,bs->bd", h, Cf[:, t]))
        y = torch.stack(ys, dim=1)  # (B, L, d_inner)
        y = y + self.D.float() * x_f
        y = y.to(hidden_states.dtype) * F.silu(z)
        return self.out_proj(y)
