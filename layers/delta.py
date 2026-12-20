"""Causal sequence mixers for batch-first, unpadded inference."""

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    """Depthwise convolution over [batch, time, channels], with left padding only."""

    def __init__(self, width, *, kernel_size=4, bias=False):
        super().__init__()
        self.left = kernel_size - 1
        self.conv = nn.Conv1d(width, width, kernel_size, groups=width, bias=bias)

    def forward(self, hidden):
        padded = F.pad(hidden.transpose(1, 2), (self.left, 0))
        return self.conv(padded).transpose(1, 2)


def gated_delta_rule(query, key, value, decay, beta):
    """Scan a fresh per-head key/value memory for each unpadded sequence."""
    def unit(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    q = unit(query) * (query.size(-1) ** -0.5)
    k = unit(key)
    v = value.float()
    batch, length, heads, channels = v.shape
    state = v.new_zeros(batch, heads, k.size(-1), channels)
    output = torch.empty_like(v)
    for t in range(length):
        state = state * decay[:, t, :, None, None]
        address = k[:, t].unsqueeze(-2)
        # Only write the part of the new value missing from this address.
        error = v[:, t] - (address @ state).squeeze(-2)
        correction = error * beta[:, t, :, None]
        state = state + address.transpose(-1, -2) * correction.unsqueeze(-2)
        output[:, t] = (q[:, t].unsqueeze(-2) @ state).squeeze(-2)
    return output.type_as(value)


torch.fx.wrap("gated_delta_rule")


class GatedDeltaNet(nn.Module):
    """Mix tokens with a causal convolution and a decaying delta-rule memory."""

    def __init__(self, width, *, key_heads, value_heads, key_dim, value_dim, kernel_size, eps):
        super().__init__()
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.copies = value_heads // key_heads
        keys, values = key_heads * key_dim, value_heads * value_dim
        self.splits = (keys, keys, values)
        self.in_proj_qkv = nn.Linear(width, sum(self.splits), bias=False)
        self.conv1d = CausalConv1d(sum(self.splits), kernel_size=kernel_size)
        self.in_proj_z = nn.Linear(width, values, bias=False)
        self.in_proj_a = nn.Linear(width, value_heads, bias=False)
        self.in_proj_b = nn.Linear(width, value_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(value_heads))
        self.norm = nn.RMSNorm(value_dim, eps=eps)
        self.out_proj = nn.Linear(values, width, bias=False)

    def forward(self, hidden):
        return hidden + self.residual_update(hidden)

    def residual_update(self, hidden):
        projected = F.silu(self.conv1d(self.in_proj_qkv(hidden)))
        q, k, v = projected.split(self.splits, dim=-1)
        q = q.unflatten(-1, (-1, self.key_dim))
        k = k.unflatten(-1, (-1, self.key_dim))
        if self.copies > 1:
            q = q.repeat_interleave(self.copies, dim=2)
            k = k.repeat_interleave(self.copies, dim=2)
        v = v.unflatten(-1, (-1, self.value_dim))
        step = F.softplus(self.in_proj_a(hidden).float() + self.dt_bias.float())
        decay = torch.exp(-self.A_log.float().exp() * step)
        beta = self.in_proj_b(hidden).sigmoid().float()
        mixed = gated_delta_rule(q, k, v, decay, beta)
        x = mixed.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm.eps)
        scaled = x.type_as(mixed) * self.norm.weight
        gate = F.silu(self.in_proj_z(hidden).float())
        return self.out_proj((scaled.flatten(-2) * gate).type_as(hidden))
