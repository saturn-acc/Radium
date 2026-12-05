import torch
from torch import nn
from torch.nn import functional as F

from .sglang import sgl_attention


torch.fx.wrap("sgl_attention")


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, backend: str = "torch"):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.backend = backend
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, hidden):
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.backend == "sgl":
            attended = sgl_attention(query, key, value)
        else:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return hidden + self.output(attended.transpose(1, 2).reshape(batch, length, width))
