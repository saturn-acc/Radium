import torch
from torch import nn

from .sglang import sgl_moe_route


torch.fx.wrap("sgl_moe_route")


class MixtureOfExperts(nn.Module):
    def __init__(self, width: int, experts: int, top_k: int, backend: str = "torch"):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))
            for _ in range(experts)
        )
        self.top_k = top_k
        self.backend = backend

    def forward(self, hidden):
        router_logits = self.router(hidden)
        if self.backend == "sgl":
            route_weights, indices = sgl_moe_route(router_logits, self.top_k)
        else:
            scores, indices = router_logits.topk(self.top_k, dim=-1)
            route_weights = scores.softmax(dim=-1)
        weights = torch.zeros_like(router_logits).scatter(-1, indices, route_weights)
        outputs = torch.stack([expert(hidden) for expert in self.experts], dim=-2)
        return hidden + (outputs * weights.unsqueeze(-1)).sum(dim=-2)
