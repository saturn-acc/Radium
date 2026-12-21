import torch
from torch import nn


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
