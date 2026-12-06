"""Adapt standalone SGLang kernels to Radium tensor layouts."""

import torch

from .kernels.sglang import load_kernel_family, load_sgl_kernels


def sgl_attention(query, key, value):
    # The entire prefix is already present in K and V.
    return load_kernel_family("flash_attn").flash_attn_with_kvcache(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        causal=True,
    ).transpose(1, 2)


def sgl_rmsnorm(hidden, weight, eps=None):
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
