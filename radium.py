"""Assemble a small causal inference graph from a Radium spec."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from checkpoint import load_checkpoint
from layers.attention import Attention
from layers.feed_forward import DenseFeedForward, GatedFeedForward
from layers.moe import MixtureOfExperts
from layers.normalization import SGLRMSNorm
from layers.sampling import sample_token
from model_config import ModelConfig
from model_export import write_model


class ModelGraph(nn.Sequential):
    def __init__(self, layers, steps):
        super().__init__(*layers)
        self.steps = tuple(steps)

    def forward(self, token_ids):
        hidden = token_ids
        saved = []
        for action, group in self.steps:
            if action == "save":
                saved.append(hidden)
            elif action == "add":
                hidden = saved.pop() + hidden
            elif action == "update":
                hidden = self[group[0]].residual_update(hidden)
            elif action == "layer":
                hidden = self[group[0]](hidden)
            else:
                first, second = group
                first_update = self[first].residual_update(hidden)
                second_update = self[second].residual_update(hidden)
                hidden = hidden + (first_update + second_update)
        return hidden


def layer_constructors(config: ModelConfig, backend: str):
    if backend not in {"torch", "sgl"}:
        raise ValueError(f"Unknown kernel backend: {backend}")

    width, vocab = config.width, config.vocab
    for kind, settings in config.layers:
        if kind == "embedding":
            yield nn.Embedding, (vocab, width), {}
        elif kind == "lm_head":
            yield nn.Linear, (width, vocab), settings
        elif kind == "rmsnorm":
            norm = SGLRMSNorm if backend == "sgl" else nn.RMSNorm
            yield norm, (width,), settings
        elif kind == "layernorm":
            yield nn.LayerNorm, (width,), settings
        elif kind == "attention":
            head_width = settings["head_dim"]
            if backend == "sgl" and (head_width % 8 or head_width > 256):
                raise ValueError("SGL attention requires head width divisible by 8 and at most 256")
            yield Attention, (width,), dict(settings, backend=backend)
        elif kind == "moe":
            yield MixtureOfExperts, (width,), dict(settings, backend=backend)
        elif kind == "mlp":
            yield DenseFeedForward, (width,), settings
        else:
            if backend == "sgl" and settings["inner_width"] % 8:
                raise ValueError("Gated FFN width must be divisible by eight for SGL")
            yield GatedFeedForward, (width,), dict(settings, activation=kind, backend=backend)


def compile_model(config: ModelConfig, *, backend: str = "torch") -> tuple[torch.fx.GraphModule, int]:
    layers = [constructor(*args, **kwargs) for constructor, args, kwargs in layer_constructors(config, backend)]
    return torch.fx.symbolic_trace(ModelGraph(layers, config.execution_steps()).eval()), config.vocab


def compile_spec(source: str, *, backend: str = "torch", checkpoint_config=None) -> tuple[torch.fx.GraphModule, int]:
    return compile_model(ModelConfig.from_spec(source, checkpoint_config=checkpoint_config), backend=backend)


def compile_recipe(source: str, *, backend: str = "torch", checkpoint_config=None) -> tuple[torch.fx.GraphModule, int]:
    config = ModelConfig.from_spec(source, checkpoint_config=checkpoint_config, recipe=True)
    return compile_model(config, backend=backend)


def launch_prompt(config, backend, checkpoint, weight_map, *, max_new_tokens=None, top_p=None):
    with TemporaryDirectory(prefix="radium-") as build:
        engine = Path(build) / "model.py"
        write_model(engine, config, backend, layer_constructors(config, backend))
        command = [sys.executable, str(engine), "--checkpoint", str(checkpoint)]
        for flag, value in (("--weight-map", weight_map), ("--max-new-tokens", max_new_tokens), ("--top-p", top_p)):
            if value is not None:
                command.extend([flag, str(value)])
        print(f"Loading weights from {checkpoint} …", flush=True)
        return subprocess.run(command).returncode


def recipe_weight_map(recipe):
    path = recipe.with_name("weight-map.json")
    return path if path.is_file() else None


def run_recipe(arguments):
    parser = argparse.ArgumentParser(prog="radium run", description="Compile a recipe and open its text prompt.")
    parser.add_argument("folder", nargs="?", type=Path, default=Path.cwd(), help="Folder containing architecture.txt")
    parser.add_argument("--checkpoint", type=Path, help="Override the checkpoint directory")
    parser.add_argument("--backend", choices=("torch", "sgl"), default="torch")
    args = parser.parse_args(arguments)
    folder = args.folder.resolve()
    recipe = folder / "architecture.txt"
    if not recipe.is_file():
        parser.error(f"Could not find {recipe}. Pass the folder containing architecture.txt.")
    checkpoint = args.checkpoint
    if checkpoint is None:
        candidates = (folder, folder / "models", folder.parent / "models")
        weight_files = ("model.safetensors", "model.safetensors.index.json")
        checkpoint = next((path for path in candidates if (path / "config.json").is_file()
                           and any((path / name).is_file() for name in weight_files)), None)
    if checkpoint is None or not (checkpoint / "config.json").is_file():
        parser.error("Could not find a checkpoint. Pass --checkpoint PATH to the folder containing config.json and its weights.")
    try:
        metadata = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        config = ModelConfig.from_spec(recipe.read_text(encoding="utf-8"), checkpoint_config=metadata, recipe=True)
        return launch_prompt(config, args.backend, checkpoint, recipe_weight_map(recipe))
    except (OSError, ValueError) as error:
        parser.error(str(error))


def main():
    if sys.argv[1:2] == ["run"]:
        return run_recipe(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, epilog="To compile and open a prompt: radium run MODEL_FOLDER")
    parser.add_argument("spec", type=Path, help="Radium .txt recipe, .json model config, or .rad spec")
    parser.add_argument("tokens", nargs="*", type=int)
    parser.add_argument("--text", help="UTF-8 prompt for a spec starting with tokenizer")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights", type=Path, help="Compile and run with a weights file, shard index, or checkpoint folder")
    weights.add_argument("--checkpoint", type=Path, help="PyTorch or safetensors checkpoint")
    parser.add_argument("--weight-map", type=Path, help="JSON mapping from Radium names to checkpoint names")
    parser.add_argument("--model-config", type=Path, help="Checkpoint config.json for layer dimensions")
    parser.add_argument("--compile-only", action="store_true", help="Generate a standalone model.py without allocating weights")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--backend", choices=("torch", "sgl"), default="torch")
    parser.add_argument("--top-p", type=float, help="Enable nucleus sampling with 0 < p <= 1")
    args = parser.parse_intermixed_args()
    torch.manual_seed(0)
    try:
        if args.weights is not None:
            if not args.weights.exists():
                raise ValueError(f"Weights not found: {args.weights}")
            args.checkpoint = args.weights
            directory = args.weights if args.weights.is_dir() else args.weights.parent
            adjacent_config = directory / "config.json"
            if args.model_config is None and adjacent_config.is_file():
                args.model_config = adjacent_config
            if args.weight_map is None:
                args.weight_map = recipe_weight_map(args.spec)
        if args.weight_map is not None and args.checkpoint is None:
            raise ValueError("--weight-map requires --weights or --checkpoint")
        source = args.spec.read_text(encoding="utf-8")
        checkpoint_config = None
        if args.model_config is not None:
            checkpoint_config = json.loads(args.model_config.read_text(encoding="utf-8"))
            if not isinstance(checkpoint_config, dict):
                raise ValueError("Checkpoint config must be a JSON object")
        config = (
            ModelConfig.from_mapping(json.loads(source), checkpoint_config=checkpoint_config)
            if args.spec.suffix.lower() == ".json"
            else ModelConfig.from_spec(
                source, checkpoint_config=checkpoint_config, recipe=args.spec.suffix.lower() == ".txt"
            )
        )
        if args.compile_only or (
            args.spec.suffix.lower() == ".txt" and args.text is None and not args.tokens and args.checkpoint is None
        ):
            if args.text is not None or args.tokens or args.checkpoint is not None:
                raise ValueError("--compile-only expects a recipe or config without a prompt or weights")
            output = Path("model.py")
            inputs = (args.spec, args.model_config)
            if any(path is not None and path.resolve() == output.resolve() for path in inputs):
                raise ValueError("The generated model.py would overwrite an input file")
            write_model(output, config, args.backend, layer_constructors(config, args.backend))
            return
        if args.weights is not None and args.text is None and not args.tokens:
            return launch_prompt(config, args.backend, args.weights, args.weight_map,
                                 max_new_tokens=args.max_new_tokens, top_p=args.top_p)
        if args.max_new_tokens is None:
            args.max_new_tokens = 1
        graph, vocab = compile_model(config, backend=args.backend)
        if args.text is not None:
            if args.tokens or config.tokenizer != "byte":
                raise ValueError("--text requires the byte tokenizer and no positional token IDs")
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
            load_checkpoint(graph, args.checkpoint, args.weight_map)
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
    sys.exit(main())
