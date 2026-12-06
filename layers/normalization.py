import torch
from torch import nn

from .sglang import sgl_rmsnorm


torch.fx.wrap("sgl_rmsnorm")


class SGLRMSNorm(nn.RMSNorm):
    def forward(self, hidden):
        return sgl_rmsnorm(hidden, self.weight, self.eps)
