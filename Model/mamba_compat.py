"""Portable, PyTorch-only Mamba-1 inference implementation.

This module implements the reference (non-fused) path from Mamba-1 using only
standard PyTorch operators.  It deliberately has the same parameter names and
tensor layout as ``mamba_ssm.Mamba`` for the configuration used by MMFL, so the
published checkpoint can be loaded without conversion.  It is slower than the
CUDA selective-scan kernel but works on CPU and Apple Silicon/MPS.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class Mamba(nn.Module):
    """Mamba-1 block compatible with the project's saved d_model=32 weights."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dt_rank: int | str = "auto", **_: object) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)

        # These defaults reproduce the parameter names/shapes of Mamba-1.
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.empty(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    @staticmethod
    def _selective_scan(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor,
                        B: torch.Tensor, C: torch.Tensor, D: torch.Tensor,
                        z: torch.Tensor, delta_bias: torch.Tensor) -> torch.Tensor:
        """Reference recurrence used by Mamba's selective_scan_ref.

        Shapes are (batch, channels, sequence) for u/delta and
        (batch, state, sequence) for B/C.  Float32 accumulation mirrors the
        upstream reference implementation and avoids CPU/MPS kernel reliance.
        """
        input_dtype = u.dtype
        u, delta = u.float(), delta.float()
        delta = F.softplus(delta + delta_bias.float().view(1, -1, 1))
        A, B, C, D = A.float(), B.float(), C.float(), D.float()
        batch, channels, length = u.shape
        state_size = A.shape[1]
        state = torch.zeros(batch, channels, state_size, device=u.device, dtype=torch.float32)
        outputs = []
        for index in range(length):
            # exp(delta_t A) and delta_t B_t u_t, evaluated independently for
            # every patient/channel/state exactly as in the reference scan.
            dt = delta[:, :, index]
            state = (torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0)) * state
                     + dt.unsqueeze(-1) * B[:, :, index].unsqueeze(1) * u[:, :, index].unsqueeze(-1))
            outputs.append((state * C[:, :, index].unsqueeze(1)).sum(dim=-1))
        y = torch.stack(outputs, dim=-1) + u * D.view(1, -1, 1)
        return (y * F.silu(z.float())).to(input_dtype)

    def forward(self, hidden_states: torch.Tensor, inference_params: object = None) -> torch.Tensor:
        del inference_params
        batch, length, _ = hidden_states.shape
        xz = self.in_proj(hidden_states).transpose(1, 2)
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :length])

        x_dbl = self.x_proj(x.transpose(1, 2).reshape(batch * length, self.d_inner))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt, self.dt_proj.weight, bias=None).reshape(batch, length, self.d_inner).transpose(1, 2)
        B = B.reshape(batch, length, self.d_state).transpose(1, 2).contiguous()
        C = C.reshape(batch, length, self.d_state).transpose(1, 2).contiguous()
        y = self._selective_scan(x, dt, -torch.exp(self.A_log.float()), B, C, self.D, z, self.dt_proj.bias)
        return self.out_proj(y.transpose(1, 2))
