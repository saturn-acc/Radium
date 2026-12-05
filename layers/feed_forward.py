import torch
from torch import nn
from torch.nn import functional as F

from .sglang import sgl_gated_activation


torch.fx.wrap("sgl_gated_activation")


class GatedFeedForward(nn.Module):
    def __init__(self, width: int, inner_width: int, activation: str, backend: str):
        super().__init__()
        self.gate_and_value = nn.Linear(width, 2 * inner_width, bias=False)
        self.output = nn.Linear(inner_width, width, bias=False)
        self.activation = activation
        self.backend = backend

    def forward(self, hidden):
        projected = self.gate_and_value(hidden)
        if self.backend == "sgl":
            activated = sgl_gated_activation(projected, self.activation)
        else:
            gate, value = projected.chunk(2, dim=-1)
            if self.activation == "swiglu":
                gate = F.silu(gate)
            else:
                gate = F.gelu(gate, approximate="tanh" if self.activation == "geglu_tanh" else "none")
            activated = gate * value
        return hidden + self.output(activated)
