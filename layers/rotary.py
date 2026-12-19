import torch

from .atomic import atomic_rotary
from .sglang import sgl_rotary


def apply_rotary(query, key, frequencies, interleaved, backend):
    """Rotate projected Q and K with shape [batch, sequence, heads, head_dim]."""
    if backend == "atomic":
        return atomic_rotary(query, key, frequencies, interleaved)
    positions = torch.arange(query.size(1), device=query.device)
    inverse = torch.tensor(frequencies, device=query.device, dtype=torch.float32)
    angles = torch.outer(positions.float(), inverse)
    cos, sin = angles.cos(), angles.sin()
    if backend == "sgl":
        return sgl_rotary(query, key, positions, cos, sin, interleaved)

    # Compute angles in float32, then rotate at the projection precision.
    # Rounding only after the multiply-add changes bfloat16 attention scores.
    cos = cos[None, :, None, :].to(query.dtype)
    sin = sin[None, :, None, :].to(query.dtype)
    dim = 2 * len(frequencies)

    def rotate(tensor):
        prefix = tensor[..., :dim]
        if interleaved:
            first, second = prefix[..., ::2], prefix[..., 1::2]
        else:
            first, second = prefix.chunk(2, dim=-1)
        left = first * cos - second * sin
        right = second * cos + first * sin
        if interleaved:
            rotated = torch.stack((left, right), -1).flatten(-2)
        else:
            rotated = torch.cat((left, right), -1)
        return torch.cat((rotated.to(tensor.dtype), tensor[..., dim:]), -1)

    return rotate(query), rotate(key)
