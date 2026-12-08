import torch
from torch import nn
from torch.nn import functional as F

from .sglang import sgl_attention
from .rotary import apply_rotary


torch.fx.wrap("sgl_attention")
torch.fx.wrap("apply_rotary")


class Attention(nn.Module):
    def __init__(
        self, width: int, heads: int, backend: str = "torch",
        *, bias: bool = False, kv_heads: int = None, head_dim: int = None,
        rotary_frequencies=(), rotary_interleaved=False,
    ):
        super().__init__()
        self.heads = heads
        self.kv_heads = heads if kv_heads is None else kv_heads
        self.head_width = width // heads if head_dim is None else head_dim
        self.query_width = self.heads * self.head_width
        self.kv_width = self.kv_heads * self.head_width
        self.backend = backend
        self.rotary_frequencies = rotary_frequencies
        self.rotary_interleaved = rotary_interleaved
        self.qkv = nn.Linear(width, self.query_width + 2 * self.kv_width, bias=bias)
        self.output = nn.Linear(self.query_width, width, bias=bias)

    def forward(self, hidden):
        return hidden + self.residual_update(hidden)

    def residual_update(self, hidden):
        batch, length, _ = hidden.shape
        query, key, value = self.qkv(hidden).split((self.query_width, self.kv_width, self.kv_width), dim=-1)
        query = query.reshape(batch, length, self.heads, self.head_width)
        key = key.reshape(batch, length, self.kv_heads, self.head_width)
        if self.rotary_frequencies:
            query, key = apply_rotary(query, key, self.rotary_frequencies, self.rotary_interleaved, self.backend)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.reshape(batch, length, self.kv_heads, self.head_width).transpose(1, 2)
        if self.backend == "sgl":
            attended = sgl_attention(query, key, value)
        else:
            if self.kv_heads != self.heads:
                copies = self.heads // self.kv_heads
                key = key.repeat_interleave(copies, dim=1)
                value = value.repeat_interleave(copies, dim=1)
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.output(attended.transpose(1, 2).reshape(batch, length, self.query_width))
