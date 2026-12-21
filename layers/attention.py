import torch
from torch import nn
from torch.nn import functional as F

from .atomic import atomic_attention
from .normalization import VariantRMSNorm
from .sglang import sgl_attention
from .rotary import apply_rotary


torch.fx.wrap("atomic_attention")
torch.fx.wrap("sgl_attention")
torch.fx.wrap("apply_rotary")
torch.fx.wrap("windowed_attention")


def windowed_attention(query, key, value, window):
    """Bound mask storage by processing adjacent causal windows together."""
    length = query.size(-2)
    if length <= window:
        return F.scaled_dot_product_attention(query, key, value, is_causal=True)
    chunks = []
    positions = torch.arange(length, device=query.device)
    for start in range(0, length, 256):
        end = min(start + 256, length)
        left = max(0, start - window + 1)
        distance = positions[start:end, None] - positions[None, left:end]
        mask = (distance >= 0) & (distance < window)
        chunks.append(F.scaled_dot_product_attention(
            query[:, :, start:end], key[:, :, left:end], value[:, :, left:end], attn_mask=mask
        ))
    return torch.cat(chunks, dim=-2)


class Attention(nn.Module):
    def __init__(
        self, width: int, heads: int, backend: str = "torch",
        *, bias: bool = False, kv_heads: int = None, head_dim: int = None,
        qkv_bias: bool = None, rotary_frequencies=(), rotary_interleaved=False,
        rotary_axes=(), packed_gate=False, centered_qk_norm=False, learned_qk_norm=False,
        sliding_window=None, gated=False, qk_norm=False, qk_norm_eps=1e-5, query_scale=1.0,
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
        self.rotary_axes = rotary_axes
        self.packed_gate = packed_gate
        self.query_rows = self.query_width * (2 if packed_gate else 1)
        self.qkv = nn.Linear(width, self.query_rows + 2 * self.kv_width,
                             bias=bias if qkv_bias is None else qkv_bias)
        self.output = nn.Linear(self.query_width, width, bias=bias)
        self.sliding_window = sliding_window
        self.gate = nn.Linear(width, self.query_width, bias=False) if gated and not packed_gate else None
        self.q_norm = self.k_norm = None
        if learned_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_width, eps=qk_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_width, eps=qk_norm_eps)
        elif qk_norm:
            norm = dict(eps=qk_norm_eps, centered=centered_qk_norm, backend=backend)
            self.q_norm = VariantRMSNorm(self.head_width, **norm)
            self.k_norm = VariantRMSNorm(self.head_width, **norm)
        self.query_scale = query_scale

    def forward(self, hidden, position_ids=None):
        return hidden + self.residual_update(hidden, position_ids)

    def residual_update(self, hidden, position_ids=None):
        batch, length, _ = hidden.shape
        query, key, value = self.qkv(hidden).split((self.query_rows, self.kv_width, self.kv_width), dim=-1)
        query = query.reshape(batch, length, self.heads, -1)
        gate = None
        if self.packed_gate:
            # Each query head is followed by its own gate in the projection.
            query, gate = query.chunk(2, dim=-1)
            gate = gate.reshape(batch, length, self.query_width)
        elif self.gate is not None:
            gate = self.gate(hidden)
        key = key.reshape(batch, length, self.kv_heads, self.head_width)
        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        if self.query_scale != 1.0:
            query = query * self.query_scale
        if self.rotary_frequencies:
            query, key = apply_rotary(query, key, self.rotary_frequencies, self.rotary_interleaved,
                                      self.backend, self.rotary_axes, position_ids)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.reshape(batch, length, self.kv_heads, self.head_width).transpose(1, 2)
        if self.backend == "sgl":
            attended = sgl_attention(query, key, value, self.sliding_window)
        elif self.backend == "atomic":
            attended = atomic_attention(query, key, value, self.sliding_window)
        else:
            if self.kv_heads != self.heads:
                copies = self.heads // self.kv_heads
                key = key.repeat_interleave(copies, dim=1)
                value = value.repeat_interleave(copies, dim=1)
            if self.sliding_window is None:
                attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            else:
                attended = windowed_attention(query, key, value, self.sliding_window)
        attended = attended.transpose(1, 2).reshape(batch, length, self.query_width)
        if gate is not None:
            attended = attended * torch.sigmoid(gate)
        return self.output(attended)
