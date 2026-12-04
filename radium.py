"""Assemble a small causal inference graph from a Radium spec."""

import argparse
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, hidden):
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return hidden + self.output(attended.transpose(1, 2).reshape(batch, length, width))


def compile_spec(source: str) -> tuple[torch.fx.GraphModule, int]:
    lines = [line.partition("#")[0].strip() for line in source.splitlines()]
    lines = [line for line in lines if line]
    header = re.fullmatch(r"model vocab=([0-9]+) width=([0-9]+) heads=([0-9]+)", lines[0] if lines else "")
    if header is None:
        raise ValueError("Expected a header like 'model vocab=32 width=16 heads=4'")
    vocab, width, heads = map(int, header.groups())
    if min(vocab, width, heads) < 1 or width % heads:
        raise ValueError("Dimensions must be positive and width must be divisible by heads")

    ops = lines[1:]
    if ops[:1] != ["embedding"] or ops[-1:] != ["lm_head"]:
        raise ValueError("The graph must start with embedding and end with lm_head")

    layers = [nn.Embedding(vocab, width)]
    for op in ops[1:-1]:
        if op == "rmsnorm":
            layers.append(nn.RMSNorm(width))
        elif op == "attention":
            layers.append(Attention(width, heads))
        else:
            raise ValueError(f"Unsupported block: {op}")
    layers.append(nn.Linear(width, vocab, bias=False))
    return torch.fx.symbolic_trace(nn.Sequential(*layers).eval()), vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("tokens", nargs="+", type=int)
    args = parser.parse_args()
    torch.manual_seed(0)
    try:
        graph, vocab = compile_spec(args.spec.read_text(encoding="utf-8"))
        if any(token < 0 or token >= vocab for token in args.tokens):
            raise ValueError(f"Token IDs must be between 0 and {vocab - 1}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with torch.inference_mode():
        logits = graph(torch.tensor([args.tokens]))[0, -1]
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Greedy next token ID: {logits.argmax().item()}")


if __name__ == "__main__":
    main()
