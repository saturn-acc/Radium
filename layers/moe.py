import torch
from torch import nn

from .atomic import atomic_moe_sum, atomic_route
from .sglang import sgl_moe_route


torch.fx.wrap("atomic_route")
torch.fx.wrap("atomic_moe_sum")
torch.fx.wrap("sgl_moe_route")


class MixtureOfExperts(nn.Module):
    def __init__(
        self, width: int, experts: int, top_k: int, backend: str = "torch",
        *, inner_width=None, expert_bias: bool = True, router_bias: bool = False,
    ):
        super().__init__()
        inner_width = 4 * width if inner_width is None else inner_width
        self.router = nn.Linear(width, experts, bias=router_bias)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, inner_width, bias=expert_bias),
                nn.SiLU(),
                nn.Linear(inner_width, width, bias=expert_bias),
            )
            for _ in range(experts)
        )
        self.top_k = top_k
        self.backend = backend

    def forward(self, hidden):
        return hidden + self.residual_update(hidden)

    def residual_update(self, hidden):
        router_logits = self.router(hidden)
        if self.backend == "sgl":
            route_weights, indices = sgl_moe_route(router_logits, self.top_k)
        elif self.backend == "atomic":
            route_weights, indices = atomic_route(router_logits, self.top_k)
        else:
            scores, indices = router_logits.topk(self.top_k, dim=-1)
            route_weights = scores.softmax(dim=-1)
        outputs = torch.stack([expert(hidden) for expert in self.experts], dim=-2)
        if self.backend == "atomic":
            return atomic_moe_sum(outputs, route_weights, indices)
        weights = torch.zeros_like(router_logits).scatter(-1, indices, route_weights)
        return (outputs * weights.unsqueeze(-1)).sum(dim=-2)
