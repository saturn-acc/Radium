"""Adapt standalone SGLang kernels to Radium tensor layouts."""

import torch

from .kernels.sglang import load_kernel_family, load_sgl_kernels


def sgl_rotary(query, key, positions, cos, sin, interleaved):
    # The kernel writes in place. Give it private token-major buffers.
    batch, length, _, head_dim = query.shape
    q = query.reshape(batch * length, -1).clone(memory_format=torch.contiguous_format)
    k = key.reshape(batch * length, -1).clone(memory_format=torch.contiguous_format)
    cache = torch.cat((cos, sin), dim=-1).to(query.dtype)
    load_kernel_family("elementwise").rotary_embedding(
        positions.repeat(batch), q, k, head_dim, cache, not interleaved,
    )
    return q.reshape_as(query), k.reshape_as(key)


def sgl_attention(query, key, value, sliding_window=None):
    # The entire prefix is already present in K and V.
    # FlashAttention uses an inclusive left radius, Radium counts the current token.
    options = {} if sliding_window is None else {"window_size": (sliding_window - 1, 0)}
    return load_kernel_family("flash_attn").flash_attn_with_kvcache(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        causal=True,
        **options,
    ).transpose(1, 2)


def sgl_rmsnorm(hidden, weight, eps=None):
    weight = hidden.new_ones(hidden.size(-1)) if weight is None else weight.to(hidden.dtype)
    flat = hidden.reshape(-1, weight.numel()).contiguous()
    eps = torch.finfo(hidden.dtype).eps if eps is None else eps
    normalized = load_sgl_kernels().rmsnorm(flat, weight, eps)
    return normalized.reshape_as(hidden)


def sgl_gated_activation(projected, activation):
    kernels = {"swiglu": "silu_and_mul", "geglu": "gelu_and_mul", "geglu_tanh": "gelu_tanh_and_mul"}
    kernel = getattr(load_sgl_kernels(), kernels[activation])
    flat = projected.flatten(0, -2).contiguous()
    return kernel(flat).reshape(*projected.shape[:-1], projected.shape[-1] // 2)


def sgl_moe_route(logits, top_k):
    flat = logits.flatten(0, -2).contiguous()
    weights = flat.new_empty((flat.shape[0], top_k), dtype=torch.float32)
    indices = flat.new_empty(weights.shape, dtype=torch.int32)
    load_sgl_kernels().topk_softmax(weights, indices, flat, renormalize=True)
    shape = (*logits.shape[:-1], top_k)
    return weights.to(logits.dtype).reshape(shape), indices.long().reshape(shape)


def sgl_sample_top_p(probabilities, top_p):
    return load_sgl_kernels().top_p_sampling_from_probs(probabilities, top_p)
