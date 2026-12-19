import torch
from torch import nn

from .atomic import atomic_norm
from .sglang import sgl_rmsnorm


torch.fx.wrap("atomic_norm")
torch.fx.wrap("sgl_rmsnorm")


class VariantRMSNorm(nn.Module):
    """RMS normalization with either unit scale or a learned offset from one."""

    def __init__(self, width, *, centered=False, eps=1e-5, backend="torch"):
        super().__init__()
        self.eps = eps
        self.backend = backend
        self.weight = nn.Parameter(torch.zeros(width)) if centered else None

    def forward(self, hidden):
        scale = None if self.weight is None else self.weight.float() + 1.0
        if self.backend == "atomic":
            return atomic_norm(hidden, scale, None, self.eps)
        if self.backend == "sgl":
            return sgl_rmsnorm(hidden, scale, self.eps)
        x = hidden.float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        if scale is not None:
            x = x * scale
        return x.type_as(hidden)


class SGLRMSNorm(nn.RMSNorm):
    def forward(self, hidden):
        return sgl_rmsnorm(hidden, self.weight, self.eps)


class AtomicRMSNorm(nn.RMSNorm):
    def forward(self, hidden):
        return atomic_norm(hidden, self.weight, None, self.eps)


class AtomicLayerNorm(nn.LayerNorm):
    def forward(self, hidden):
        return atomic_norm(hidden, self.weight, self.bias, self.eps)
