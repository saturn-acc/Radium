"""Assemble a small causal inference graph from a Radium spec."""

import argparse
import re
from pathlib import Path

import torch
from torch import nn

from layers.attention import Attention
from layers.feed_forward import GatedFeedForward
from layers.moe import MixtureOfExperts
from layers.normalization import SGLRMSNorm
from layers.sampling import sample_token


def spec_lines(source: str) -> list[str]:
    lines = [line.partition("#")[0].strip() for line in source.splitlines()]
    return [line for line in lines if line]


def compile_spec(source: str, *, backend: str = "torch") -> tuple[torch.fx.GraphModule, int]:
    if backend not in {"torch", "sgl"}:
        raise ValueError(f"Unknown kernel backend: {backend}")
    lines = spec_lines(source)
    if not lines:
        raise ValueError("Expected a model specification")
    header = re.fullmatch(r"model vocab=([0-9]+) width=([0-9]+) heads=([0-9]+)", lines[0])
    if header is None and lines[0].split()[0] == "model":
        raise ValueError("Expected a header like 'model vocab=256 width=128 heads=4'")
    vocab, width, heads = map(int, header.groups()) if header else (256, 128, 4)
    if min(vocab, width, heads) < 1 or width % heads:
        raise ValueError("Dimensions must be positive and width must be divisible by heads")

    ops = " ".join(lines[1:] if header else lines).split()
    if ops[:1] == ["tokenizer"]:
        if vocab != 256:
            raise ValueError("The byte tokenizer requires vocab=256")
        ops = ops[1:]
        if ops[:1] != ["embedding"]:
            ops.insert(0, "embedding")
        if ops[-1:] != ["lm_head"]:
            ops.append("lm_head")
    if ops[:1] != ["embedding"] or ops[-1:] != ["lm_head"]:
        raise ValueError("The graph must start with embedding and end with lm_head")

    layers = [nn.Embedding(vocab, width)]
    for op in ops[1:-1]:
        if op == "rmsnorm":
            norm = SGLRMSNorm if backend == "sgl" else nn.RMSNorm
            layers.append(norm(width))
        elif op == "layernorm":
            layers.append(nn.LayerNorm(width))
        elif op == "attention":
            if backend == "sgl" and (width // heads % 8 or width // heads > 256):
                raise ValueError("SGL attention requires head width divisible by 8 and at most 256")
            layers.append(Attention(width, heads, backend))
        elif op == "moe" or (moe := re.fullmatch(r"moe:([0-9]+):([0-9]+)", op)):
            experts, top_k = (4, 2) if op == "moe" else map(int, moe.groups())
            if not 1 <= top_k <= experts:
                raise ValueError("MoE requires 1 <= top_k <= experts")
            layers.append(MixtureOfExperts(width, experts, top_k, backend))
        elif gated := re.fullmatch(r"(swiglu|geglu|geglu_tanh)(?::([0-9]+))?", op):
            activation, inner = gated.groups()
            inner_width = int(inner) if inner else 4 * width
            if inner_width < 1 or (backend == "sgl" and inner_width % 8):
                raise ValueError("Gated FFN width must be positive and divisible by eight for SGL")
            layers.append(GatedFeedForward(width, inner_width, activation, backend))
        else:
            raise ValueError(f"Unsupported block: {op}")
    layers.append(nn.Linear(width, vocab, bias=False))
    return torch.fx.symbolic_trace(nn.Sequential(*layers).eval()), vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("tokens", nargs="*", type=int)
    parser.add_argument("--text", help="UTF-8 prompt for a spec starting with tokenizer")
    parser.add_argument("--checkpoint", type=Path, help="PyTorch state dict for the compiled graph")
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--backend", choices=("torch", "sgl"), default="torch")
    parser.add_argument("--top-p", type=float, help="Enable nucleus sampling with 0 < p <= 1")
    args = parser.parse_args()
    torch.manual_seed(0)
    try:
        source = args.spec.read_text(encoding="utf-8")
        graph, vocab = compile_spec(source, backend=args.backend)
        if args.text is not None:
            lines = spec_lines(source)
            if lines[0].split()[0] == "model":
                lines = lines[1:]
            if args.tokens or " ".join(lines).split()[:1] != ["tokenizer"]:
                raise ValueError("--text requires a tokenizer directive and no positional token IDs")
            tokens = list(args.text.encode("utf-8"))
        else:
            tokens = args.tokens
        if not tokens or args.max_new_tokens < 1:
            raise ValueError("Provide a nonempty prompt and a positive --max-new-tokens")
        if args.top_p is not None and not 0 < args.top_p <= 1:
            raise ValueError("--top-p must be greater than zero and at most one")
        if any(token < 0 or token >= vocab for token in tokens):
            raise ValueError(f"Token IDs must be between 0 and {vocab - 1}")
        if args.checkpoint:
            graph.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        device = torch.device("cpu")
        if args.backend == "sgl":
            if not torch.version.cuda or not torch.cuda.is_available():
                raise ValueError("The sgl backend requires NVIDIA CUDA")
            if torch.cuda.get_device_capability()[0] not in (8, 9):
                raise ValueError("The sgl backend requires an NVIDIA SM 8.x or 9.x GPU")
            device = torch.device("cuda")
            graph.to(device=device, dtype=torch.float16)

        with torch.inference_mode():
            generated = []
            for _ in range(args.max_new_tokens):
                logits = graph(torch.tensor([tokens + generated], device=device))[:, -1]
                generated.append(sample_token(logits, args.top_p, args.backend).item())
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))
    if args.text is not None:
        print(bytes(generated).decode("utf-8", errors="replace"))
    elif args.max_new_tokens == 1:
        print(f"Logits shape: {tuple(logits.shape[1:])}")
        label = "Greedy" if args.top_p is None else "Sampled"
        print(f"{label} next token ID: {generated[0]}")
    else:
        print(f"Generated token IDs: {generated}")


if __name__ == "__main__":
    main()
