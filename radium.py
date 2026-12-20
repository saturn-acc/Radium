"""Compile a model recipe into a standalone inference engine."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

from checkpoint import load_checkpoint
from layers.attention import Attention
from layers.delta import CausalConv1d, GatedDeltaNet
from layers.feed_forward import DenseFeedForward, GatedFeedForward
from layers.moe import MixtureOfExperts
from layers.atomic import require_atomic
from layers.normalization import AtomicLayerNorm, AtomicRMSNorm, SGLRMSNorm, VariantRMSNorm
from layers.sampling import LogitHead, sample_token
from model_config import ModelConfig
from model_cache import cache_root, decoder_recipe, find_cached_model, list_models
from model_export import print_run_command, write_model
from radium_ui import CompilerTerminal, compilation, compiled, welcome


BACKENDS = ("torch", "sgl", "atomic", "mps")
PROJECT = Path(__file__).resolve().parent
CHECKPOINT_FILES = ("model.safetensors", "model.safetensors.index.json")


class ModelGraph(nn.Sequential):
    def __init__(self, layers, steps):
        super().__init__(*layers)
        self.steps = tuple(steps)

    def forward(self, token_ids, position_ids=None):
        hidden = token_ids
        saved = []

        def apply(index, update=True):
            layer = self[index]
            fn = layer.residual_update if update else layer
            if isinstance(layer, Attention) and layer.rotary_axes:
                return fn(hidden, position_ids=position_ids)
            return fn(hidden)

        for action, group in self.steps:
            if action == "save":
                saved.append(hidden)
            elif action == "add":
                hidden = saved.pop() + hidden
            elif action == "update":
                hidden = apply(group[0])
            elif action == "layer":
                hidden = apply(group[0], update=False)
            else:
                first, second = group
                first_update = apply(first)
                second_update = apply(second)
                hidden = hidden + (first_update + second_update)
        return hidden


def layer_constructors(config: ModelConfig, backend: str):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown kernel backend: {backend}")

    width, vocab = config.width, config.vocab
    for kind, settings in config.layers:
        if kind == "embedding":
            yield nn.Embedding, (vocab, width), {}
        elif kind == "lm_head":
            if settings["output_multiplier"] == 1.0 and settings["softcap"] is None:
                yield nn.Linear, (width, vocab), {"bias": settings["bias"]}
            else:
                yield LogitHead, (width, vocab), settings
        elif kind in ("centered_rmsnorm", "scaleless_rmsnorm"):
            yield VariantRMSNorm, (width,), dict(settings, centered=kind == "centered_rmsnorm", backend=backend)
        elif kind == "rmsnorm":
            norm = {"sgl": SGLRMSNorm, "atomic": AtomicRMSNorm}.get(backend, nn.RMSNorm)
            yield norm, (width,), settings
        elif kind == "layernorm":
            norm = AtomicLayerNorm if backend == "atomic" else nn.LayerNorm
            yield norm, (width,), settings
        elif kind == "attention":
            head_width = settings["head_dim"]
            if backend == "sgl" and (head_width % 8 or head_width > 256):
                raise ValueError("SGL attention requires head width divisible by 8 and at most 256")
            if backend == "atomic" and head_width > 256:
                raise ValueError("Atomic attention supports head dimensions up to 256")
            yield Attention, (width,), dict(settings, backend=backend)
        elif kind == "causal_conv1d":
            yield CausalConv1d, (width,), settings
        elif kind == "gated_deltanet":
            yield GatedDeltaNet, (width,), settings
        elif kind == "moe":
            if backend == "atomic" and (settings["experts"] > 512 or settings["top_k"] > 32):
                raise ValueError("Atomic routing supports at most 512 experts and top_k up to 32")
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


def export_engine(output, config, backend, checkpoint, weight_map, *, chat, recipe, source, inputs=(),
                  max_new_tokens=None, top_p=None, native_weights=False):
    if any(isinstance(path, Path) and path.resolve() == output.resolve()
           for path in (*inputs, checkpoint, weight_map)):
        raise ValueError("The generated engine would overwrite an input file")
    if output.exists():
        with output.open("rb") as existing:
            if not existing.read(64).startswith(b'"""Generated by Radium.'):
                raise ValueError(f"Refusing to overwrite an unrelated file: {output}")
    ui = CompilerTerminal()
    compilation(ui, config, recipe, source, backend, output)
    try:
        write_model(output, config, backend, layer_constructors(config, backend),
                    checkpoint=checkpoint, weight_map=weight_map)
    finally:
        ui.stage()
    compiled(ui, recipe, output, backend)
    chat_args = ["--native-weights"] if native_weights else []
    for flag, value in (("--max-new-tokens", max_new_tokens), ("--top-p", top_p)):
        if value is not None:
            chat_args.extend([flag, str(value)])
    if not chat:
        print_run_command(output, chat_args)
        return 0
    return subprocess.run([sys.executable, str(output), *chat_args]).returncode


def recipe_weight_map(recipe):
    path = recipe.with_name("weight-map.json")
    return path if path.is_file() else None


def has_weights(folder):
    return any((folder / filename).is_file() for filename in CHECKPOINT_FILES)


def model_folders(name, recipe_folder):
    """Prefer the recipe's local model store, then the source checkout's store."""
    for root in dict.fromkeys((recipe_folder, recipe_folder.parent, Path.cwd(), PROJECT)):
        yield root / "models" / name


def resolve_weights(value, recipe):
    path = Path(value)
    if path.is_file() or has_weights(path):
        return path
    cached = find_cached_model(value)
    if cached:
        return cached
    if path.name == value and value != "..":
        for folder in model_folders(value, recipe.resolve().parent):
            if has_weights(folder):
                return folder
        raise ValueError(f"No weights for {value!r}. Expected models/{value}/model.safetensors or its shard index.")
    raise ValueError(f"Weights not found: {value}")


def engine_path(name):
    """Keep a full Hub ID in one filename using the Hub cache separator."""
    return Path.cwd() / f"{name.replace('/', '--')}-engine.py"


def find_recipe(model):
    folder = model.resolve()
    if model.name == str(model) and model.name != "..":
        candidates = (folder, PROJECT / model.name, *model_folders(model.name, Path.cwd()))
        folder = next((p for p in candidates if (p / "architecture.txt").is_file()), folder)
    recipe = folder / "architecture.txt"
    if not recipe.is_file():
        raise ValueError(f"Could not find {model} in {cache_root()} or a local recipe. See radium --list.")
    return recipe


def find_checkpoint(folder, *, chat):
    candidates = (folder, folder / "models", *model_folders(folder.name, folder), folder.parent / "models")
    configs = [path for path in candidates if (path / "config.json").is_file()]
    return next((path for path in configs if has_weights(path)),
                configs[0] if configs and not chat else None)


def compiler_version():
    # Editable installs can point at a newer checkout than their package metadata.
    if (PROJECT / "packaging" / "build_release.py").is_file():
        from configparser import ConfigParser
        config = ConfigParser()
        config.read(PROJECT / "setup.cfg")
        return config["metadata"]["version"]
    from importlib.metadata import version
    return version("radium-compiler")


def main():
    arguments = sys.argv[1:]
    if arguments == ["--list"]:
        list_models()
        return 0

    parser = argparse.ArgumentParser(description=__doc__, epilog="Example: radium llama3.2-1b --backend atomic --chat")
    parser.add_argument("--version", action="version", version=f"Radium v{compiler_version()}")
    parser.add_argument("spec", metavar="MODEL",
                        help="Cached Hugging Face ID or name (radium --list), recipe folder or spec file")
    parser.add_argument("tokens", nargs="*", type=int)
    parser.add_argument("--text", help="UTF-8 prompt for a spec starting with tokenizer")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights", help="Cached model ID, local name, weights file, shard index or checkpoint folder")
    weights.add_argument("--checkpoint", type=Path, help="PyTorch or safetensors checkpoint")
    parser.add_argument("--weight-map", type=Path, help="JSON mapping from Radium names to checkpoint names")
    parser.add_argument("--model-config", type=Path, help="Checkpoint config.json for layer dimensions")
    parser.add_argument("--native-weights", action="store_true",
                        help="Keep the checkpoint dtype on CPU to reduce memory use")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chat", action="store_true", help="Run inference or open the interactive prompt")
    mode.add_argument("--compile-only", action="store_true", help="Save the engine without running it (default)")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--backend", choices=BACKENDS, default="torch")
    parser.add_argument("--top-p", type=float, help="Enable nucleus sampling with 0 < p <= 1")
    if not arguments:
        welcome(CompilerTerminal())
        return 0
    if "--help" in arguments or "-h" in arguments:
        welcome(CompilerTerminal())
    # Accept the previous spelling for existing scripts.
    if arguments[:1] == ["run"]:
        arguments = arguments[1:]
        if not arguments or arguments[0].startswith("-"):
            arguments.insert(0, ".")
    args = parser.parse_intermixed_args(arguments)
    requested = args.spec
    args.spec = Path(requested)
    if not args.chat and (args.text is not None or args.tokens):
        parser.error("Add --chat to run inference with --text or token IDs")
    torch.manual_seed(0)
    try:
        output = Path("model.py")
        named = args.spec.is_dir() or (
            not args.spec.is_file() and args.spec.suffix.lower() not in {".txt", ".json", ".rad"}
        )
        snapshot = None
        if named and args.checkpoint is None and args.weights is None:
            # Keep ./folder an explicit local choice even if a cached model shares its name.
            if requested == args.spec.name or not args.spec.exists():
                snapshot = find_cached_model(requested)
                if snapshot:
                    output = engine_path(requested)
            if snapshot is None and args.spec.is_dir() and (args.spec / "config.json").is_file() and has_weights(args.spec):
                if not (args.spec / "architecture.txt").exists():
                    snapshot = args.spec.resolve()
                    output = engine_path(args.spec.name or snapshot.name)
        if snapshot:
            args.checkpoint = snapshot
            args.spec = snapshot / "config.json"
        elif named:
            args.spec = find_recipe(args.spec)
            folder = args.spec.parent
            output = engine_path(folder.name)
        if args.weights is not None:
            args.checkpoint = resolve_weights(args.weights, args.spec)
            # A full Hub ID resolves to a different path in the cache.
            full_id = "/" in args.weights and args.checkpoint != Path(args.weights)
            short_name = not named and Path(args.weights).name == args.weights
            if args.checkpoint.is_dir() and (full_id or short_name):
                output = engine_path(args.weights)
        if named or args.weights is not None:
            if args.checkpoint is None:
                args.checkpoint = find_checkpoint(folder, chat=args.chat)
            if args.checkpoint is None:
                raise ValueError(f"Could not find a checkpoint. Put config.json and weights in models/{folder.name}/ "
                                 "or pass --checkpoint PATH.")
            directory = args.checkpoint if args.checkpoint.is_dir() else args.checkpoint.parent
            adjacent_config = directory / "config.json"
            if args.model_config is None and adjacent_config.is_file():
                args.model_config = adjacent_config
            if named and args.model_config is None:
                raise ValueError(f"Missing {adjacent_config}. Pass --model-config PATH.")
            if named and args.checkpoint.is_dir() and not has_weights(args.checkpoint):
                if args.chat or args.weights is not None:
                    raise ValueError(f"No weights in {args.checkpoint}")
                args.checkpoint = None
            if not snapshot and args.weight_map is None and args.checkpoint is not None:
                args.weight_map = recipe_weight_map(args.spec)
        if args.weight_map is not None and args.checkpoint is None:
            raise ValueError("--weight-map requires --weights or --checkpoint")
        if args.native_weights and (args.checkpoint is None or args.backend != "torch"):
            raise ValueError("--native-weights requires a checkpoint and the torch backend")
        checkpoint_config = None
        if args.model_config is not None:
            checkpoint_config = json.loads(args.model_config.read_text(encoding="utf-8"))
            if not isinstance(checkpoint_config, dict):
                raise ValueError("Checkpoint config must be a JSON object")
        if snapshot:
            source, mapping = decoder_recipe(checkpoint_config)
            if args.weight_map is None:
                args.weight_map = mapping
            config = ModelConfig.from_spec(source, recipe=True, checkpoint_config=checkpoint_config)
        else:
            source = args.spec.read_text(encoding="utf-8")
            if args.spec.suffix.lower() == ".json":
                config = ModelConfig.from_mapping(json.loads(source), checkpoint_config=checkpoint_config)
            else:
                config = ModelConfig.from_spec(source, checkpoint_config=checkpoint_config,
                                               recipe=args.spec.suffix.lower() == ".txt")
        if args.text is None and not args.tokens:
            return export_engine(output, config, args.backend, args.checkpoint, args.weight_map,
                                 chat=args.chat, recipe=args.spec, source=source, inputs=(args.spec, args.model_config),
                                 max_new_tokens=args.max_new_tokens, top_p=args.top_p, native_weights=args.native_weights)
        if args.max_new_tokens is None:
            args.max_new_tokens = 1
        if args.backend == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but no Apple GPU is available to PyTorch")
        ui = CompilerTerminal()
        compilation(ui, config, args.spec, source, args.backend, output=None)
        try:
            with torch.device("meta" if args.native_weights else "cpu"):
                graph, vocab = compile_model(config, backend=args.backend)
        finally:
            ui.stage()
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
        if args.backend in ("atomic", "mps"):
            if args.backend == "atomic":
                require_atomic()
            device = torch.device("mps")
            graph.to(device=device, dtype=torch.float32)
            if not ui.active:
                print(f"Inference device: {next(graph.parameters()).device} ({args.backend})", file=sys.stderr)
        elif args.backend == "sgl":
            if not torch.version.cuda or not torch.cuda.is_available():
                raise ValueError("The sgl backend requires NVIDIA CUDA")
            if torch.cuda.get_device_capability()[0] not in (8, 9):
                raise ValueError("The sgl backend requires an NVIDIA SM 8.x or 9.x GPU")
            device = torch.device("cuda")
            graph.to(device=device, dtype=torch.float16)

        if ui.active:
            ui.facts([("Device", next(graph.parameters()).device), ("Input", len(tokens)), ("Generate", args.max_new_tokens)])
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
