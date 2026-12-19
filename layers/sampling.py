import torch
from torch import nn

from .atomic import atomic_argmax
from .sglang import sgl_sample_top_p


class LogitHead(nn.Linear):
    """Project to vocabulary scores, then scale and optionally softcap them."""

    def __init__(self, width, vocab, *, bias=False, output_multiplier=1.0, softcap=None):
        super().__init__(width, vocab, bias=bias)
        self.output_multiplier = output_multiplier
        self.softcap = softcap

    def forward(self, hidden):
        logits = super().forward(hidden) * self.output_multiplier
        if self.softcap is not None:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits


def sample_token(logits, top_p, backend):
    if top_p is None:
        if backend == "atomic":
            return atomic_argmax(logits)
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
