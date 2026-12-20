import torch

from .atomic import atomic_rotary
from .sglang import sgl_rotary


def apply_rotary(query, key, frequencies, interleaved, backend, axes=(), position_ids=None):
    """Rotate Q/K heads, optionally with explicit [3, batch, time] T/H/W positions."""
    if position_ids is None and backend == "atomic":
        return atomic_rotary(query, key, frequencies, interleaved)
    inverse = torch.tensor(frequencies, device=query.device, dtype=torch.float32)
    if position_ids is None:
        # Text positions advance equally along all three axes.
        positions = torch.arange(query.size(1), device=query.device)
        angles = torch.outer(positions.float(), inverse)
        if backend == "sgl":
            return sgl_rotary(query, key, positions, angles.cos(), angles.sin(), interleaved)
        angles = angles.unsqueeze(0)
    else:
        if not axes or position_ids.shape != (3, query.size(0), query.size(1)):
            raise ValueError("Multimodal RoPE requires rotary axes and position_ids shaped [3, batch, time]")
        indices = torch.tensor(axes, device=query.device, dtype=torch.long)
        positions = position_ids.to(device=query.device, dtype=torch.float32)
        angles = positions.index_select(0, indices).permute(1, 2, 0) * inverse
    cos, sin = angles.cos(), angles.sin()

    # Compute angles in float32, then rotate at the projection precision.
    # Rounding only after the multiply-add changes bfloat16 attention scores.
    cos = cos.unsqueeze(2).to(query.dtype)
    sin = sin.unsqueeze(2).to(query.dtype)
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
