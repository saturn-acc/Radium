import torch
from torch import nn
from torch.nn import functional as F

from .atomic import atomic_gate
from .sglang import sgl_gated_activation


torch.fx.wrap("atomic_gate")
torch.fx.wrap("sgl_gated_activation")


class DenseFeedForward(nn.Module):
    def __init__(self, width: int, inner_width: int, activation: str, *, bias: bool):
        super().__init__()
        activations = {
            "silu": nn.SiLU,
            "gelu": nn.GELU,
            "gelu_new": lambda: nn.GELU(approximate="tanh"),
            "relu": nn.ReLU,
        }
        self.up = nn.Linear(width, inner_width, bias=bias)
        self.activation = activations[activation]()
        self.down = nn.Linear(inner_width, width, bias=bias)

    def forward(self, hidden):
        return hidden + self.residual_update(hidden)

    def residual_update(self, hidden):
        return self.down(self.activation(self.up(hidden)))


class GatedFeedForward(nn.Module):
    def __init__(self, width: int, inner_width: int, activation: str, backend: str, *, bias: bool = False):
        super().__init__()
        self.gate_and_value = nn.Linear(width, 2 * inner_width, bias=bias)
        self.output = nn.Linear(inner_width, width, bias=bias)
        self.activation = activation
        self.backend = backend

    def forward(self, hidden):
        return hidden + self.residual_update(hidden)

    def residual_update(self, hidden):
        projected = self.gate_and_value(hidden)
        if self.backend == "sgl":
            activated = sgl_gated_activation(projected, self.activation)
        elif self.backend == "atomic" and self.activation in ("swiglu", "geglu_tanh"):
            activated = atomic_gate(projected, self.activation)
        else:
            gate, value = projected.chunk(2, dim=-1)
            if self.activation == "swiglu":
                gate = F.silu(gate)
            else:
                gate = F.gelu(gate, approximate="tanh" if self.activation == "geglu_tanh" else "none")
            activated = gate * value
        return self.output(activated)
