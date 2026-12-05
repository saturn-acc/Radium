import torch

from .sglang import sgl_sample_top_p


def sample_token(logits, top_p, backend):
    if top_p is None:
        return logits.argmax(dim=-1)
    probabilities = logits.float().softmax(dim=-1)
    if top_p == 1:
        return torch.multinomial(probabilities, 1).squeeze(-1)
    if backend == "sgl":
        return sgl_sample_top_p(probabilities, top_p)
    sorted_probs, indices = probabilities.sort(dim=-1, descending=True)
    removed = sorted_probs.cumsum(dim=-1) - sorted_probs >= top_p
    selected = torch.multinomial(sorted_probs.masked_fill(removed, 0), 1)
    return indices.gather(-1, selected).squeeze(-1)
