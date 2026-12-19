"""Atomic Engine Metal adapters for Radium's float32 inference graphs."""

from functools import lru_cache

import torch

from .kernels.atomic import atomic_source


def require_atomic():
    if not torch.backends.mps.is_built() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("Atomic requires a Metal-enabled PyTorch build with torch.mps.compile_shader")
    if not torch.backends.mps.is_available():
        raise RuntimeError("No Metal GPU is visible to this process. Try a local Mac Terminal session.")


@lru_cache(maxsize=1)
def atomic_library():
    require_atomic()
    return torch.mps.compile_shader(atomic_source())


def atomic_buffer(tensor):
    # Metal sees raw bytes. A strided projection or mismatched dtype would read
    # unrelated elements, even when its shape matches the graph.
    if tensor.device.type != "mps" or tensor.dtype != torch.float32:
        raise ValueError("Atomic kernels require float32 MPS tensors")
    return tensor.contiguous()


def atomic_norm(hidden, weight, bias, eps):
    x = atomic_buffer(hidden)
    w = x.new_ones(x.size(-1)) if weight is None else atomic_buffer(weight)
    out = torch.empty_like(x)
    if eps is None:
        eps = torch.finfo(x.dtype).eps
    rows = x.numel() // x.size(-1)
    atomic_library().poly_norm(x, w, w if bias is None else atomic_buffer(bias), out,
                               x.size(-1), float(eps), int(bias is not None),
                               threads=rows * 256, group_size=256)
    return out


def atomic_gate(projected, activation):
    x = atomic_buffer(projected)
    width = x.size(-1) // 2
    out = x.new_empty((*x.shape[:-1], width))
    atomic_library().poly_gate(x, out, width, int(activation == "geglu_tanh"), threads=out.numel())
    return out


def atomic_rotary(query, key, frequencies, interleaved):
    freq = torch.tensor(frequencies, device=query.device, dtype=torch.float32)

    def rotate(tensor):
        x = atomic_buffer(tensor)
        out = torch.empty_like(x)
        _, length, heads, width = x.shape
        atomic_library().poly_rope(x, freq, out, width, heads, length, len(frequencies), int(interleaved),
                                   threads=x.numel() // width * 32, group_size=32)
        return out

    return rotate(query), rotate(key)


def atomic_attention(query, key, value, sliding_window=None):
    q, k, v = map(atomic_buffer, (query, key, value))
    batch, heads, length, dim = q.shape
    if dim > 256:
        raise ValueError("Atomic attention supports head dimensions up to 256")
    out = torch.empty_like(q)
    atomic_library().poly_attention(q, k, v, out, heads, k.size(1), length, dim,
                                    min(sliding_window or length, length),
                                    threads=batch * heads * length * 32, group_size=32)
    return out


def atomic_route(logits, top_k):
    x = atomic_buffer(logits)
    experts = x.size(-1)
    if not 1 <= top_k <= min(32, experts) or experts > 512:
        raise ValueError("Atomic routing supports at most 512 experts and top_k up to 32")
    weights = x.new_empty((*x.shape[:-1], top_k))
    ids = torch.empty_like(weights, dtype=torch.int32)
    atomic_library().poly_route(x, weights, ids, experts, top_k,
                                threads=x.numel() // experts * 32, group_size=32)
    return weights, ids


def atomic_moe_sum(outputs, weights, ids):
    x = atomic_buffer(outputs)
    count, width = x.shape[-2:]
    out = x.new_empty((*x.shape[:-2], width))
    atomic_library().poly_moe_sum(x, weights, ids, out, count, weights.size(-1), width,
                                  threads=out.numel())
    return out


def atomic_argmax(logits):
    x = atomic_buffer(logits)
    ids = x.new_empty(x.shape[:-1], dtype=torch.int32)
    atomic_library().poly_likeliest(x, ids, x.size(-1), threads=ids.numel() * 32, group_size=32)
    return ids.long()
