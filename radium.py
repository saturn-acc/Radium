"""Compile a Hugging Face model or recipe into a model adapter."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

from layers.attention import Attention
from layers.delta import CausalConv1d, GatedDeltaNet
from layers.feed_forward import DenseFeedForward, GatedFeedForward
from layers.moe import MixtureOfExperts
from layers.normalization import AtomicLayerNorm, AtomicRMSNorm, SGLRMSNorm, VariantRMSNorm
from layers.sampling import LogitHead
from model_config import ModelConfig, SGLANG_BLOCKS, from_layers
from model_cache import (cache_root, decoder_recipe, find_cached_model,
                         gguf_in_folder, list_models, resolve_definition, resolve_gguf)
from model_export import write_model, write_source
from radium_ui import engine_suffix, saved, show_logo, style, welcome


KERNEL_BACKENDS = ("torch", "sgl", "atomic", "mps")
ADAPTER_BACKENDS = ("sglang", "llama.cpp")
BACKENDS = (*KERNEL_BACKENDS, *ADAPTER_BACKENDS)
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
    if backend == "llama.cpp":
        raise ValueError("llama.cpp adapters require C++ file export")
    if backend == "sglang":
        raise ValueError("SGLang adapters require file export. Use --backend sglang to generate Python instead of an FX graph")
    if backend not in KERNEL_BACKENDS:
        raise ValueError(f"Unknown kernel backend: {backend}")

    width, vocab = config.width, config.vocab
    for kind, settings in config.layers:
        if kind in SGLANG_BLOCKS or "logit_cap" in settings or "gemma3_qk_norm" in settings:
            raise ValueError(f"This {kind} block requires --backend sglang")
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


def check_output(output, *inputs):
    if any(isinstance(path, Path) and path.resolve() == output.resolve()
           for path in inputs):
        raise ValueError("The generated adapter would overwrite an input file")
    if output.exists():
        with output.open("rb") as existing:
            if output.suffix == ".cpp":
                from llamacpp_export import is_export
                if not is_export(existing):
                    raise ValueError(f"Refusing to overwrite an unrelated file: {output}")
            elif not existing.read(64).startswith(b'"""Generated by Radium.'):
                from sglang_export import is_native_export
                if not is_native_export(output):
                    raise ValueError(f"Refusing to overwrite an unrelated file: {output}")


def export_sglang_gguf(args, requested, *, name=None):
    """Export SRT source for the GGUF architecture. SRT loads the original file at runtime."""
    from llamacpp_gguf import gguf_architecture
    from sglang_catalog import gguf_adapter, read_adapter

    if any(value is not None for value in (args.weights, args.checkpoint, args.weight_map, args.model_config)):
        raise ValueError("SGLang GGUF input already supplies weights and metadata. "
                         "Omit --weights, --checkpoint, --weight-map and --model-config.")
    path = resolve_gguf(requested, offline=args.offline)
    if path is None:
        raise ValueError(f"Missing input: {requested}")
    output = args.output or engine_path(name or path.stem, "sglang")
    check_output(output, path)
    architecture = gguf_architecture(path, require_weights=True)
    filename = gguf_adapter(architecture)
    write_source(output, read_adapter(filename))
    saved(output, "sglang")
    print("\nGGUF weights (unchanged)")
    print(style(path.absolute(), "muted"))
    return 0


def export_adapter(output, config, backend, checkpoint, weight_map, *, inputs=(), automatic=False, metadata=None):
    check_output(output, *inputs, checkpoint, weight_map)
    if backend == "sglang":
        from sglang_export import write_adapter
        write_adapter(output, config, checkpoint, weight_map, automatic=automatic, metadata=metadata)
    else:
        write_model(output, config, backend, layer_constructors(config, backend),
                    checkpoint=checkpoint, weight_map=weight_map)
    saved(output, backend)
    return 0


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


def engine_path(name, backend=None):
    """Keep a full Hub ID in one filename using the Hub cache separator."""
    suffix = engine_suffix(backend)
    return Path.cwd() / (name.replace("/", "--") + suffix)


def find_recipe(model):
    folder = model.resolve()
    if model.name == str(model) and model.name != "..":
        candidates = (folder, PROJECT / model.name, *model_folders(model.name, Path.cwd()))
        folder = next((p for p in candidates if (p / "architecture.txt").is_file()), folder)
    recipe = folder / "architecture.txt"
    if not recipe.is_file():
        raise ValueError(f"Could not find {model} in {cache_root()} or a local recipe. See radium --list.")
    return recipe


def find_checkpoint(folder, *, require_weights=False):
    candidates = (folder, folder / "models", *model_folders(folder.name, folder), folder.parent / "models")
    configs = [path for path in candidates if (path / "config.json").is_file()]
    return next((path for path in configs if has_weights(path)),
                configs[0] if configs and not require_weights else None)


def compiler_version():
    # Editable installs can point at a newer checkout than their package metadata.
    if (PROJECT / "setup.cfg").is_file():
        from configparser import ConfigParser
        config = ConfigParser()
        config.read(PROJECT / "setup.cfg")
        return config["metadata"]["version"]
    from importlib.metadata import version
    return version("radium-compiler")


def main():
    arguments = sys.argv[1:]
    if arguments == ["--logo"]:
        show_logo()
        return 0
    if arguments == ["--list"]:
        list_models()
        return 0
    if arguments == ["--llamacpp-blocks"]:
        from llamacpp_recipe import BLOCKS
        print("llama.cpp recipe blocks")
        print("  " + "  ".join(BLOCKS))
        print("  save input  ·  add input")
        return 0
    if arguments[:1] == ["--llamacpp-adapters"]:
        from llamacpp_export import list_adapters
        if len(arguments) > 2:
            raise SystemExit("Usage: radium --llamacpp-adapters [NAME]")
        list_adapters(arguments[1] if len(arguments) == 2 else "")
        return 0
    if arguments == ["--sglang-blocks"]:
        from sglang_blocks import BLOCKS
        from sglang_catalog import catalog
        print("SGLang recipe blocks")
        print("  " + "  ".join([*BLOCKS, "gated_attention"]))
        print("  save input  ·  add input")
        print(f"Search {len(catalog()['blocks'])} signatures with radium --sglang-blocks NAME  (? means optional)")
        print(f"Search {len(catalog()['adapters'])} entry classes with radium --sglang-adapters NAME")
        return 0
    if arguments and arguments[0] in ("--sglang-blocks", "--sglang-adapters"):
        from sglang_catalog import list_catalog
        if len(arguments) > 2:
            raise SystemExit(f"Usage: radium {arguments[0]} [NAME]")
        try:
            list_catalog(arguments[0] == "--sglang-adapters", arguments[1] if len(arguments) == 2 else "")
        except ValueError as exc:
            raise SystemExit(str(exc))
        return 0

    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Run radium --logo to preview the logo. Example: radium HuggingFaceTB/SmolLM2-135M-Instruct --backend sglang")
    parser.add_argument("--version", action="version", version=f"Radium v{compiler_version()}")
    parser.add_argument("spec", metavar="MODEL",
                        help="Hugging Face owner/model, cached name, local folder, config.json, recipe or GGUF. "
                             "Use hf://owner/repo/file.gguf to fetch a specific file for llama.cpp or SGLang.")
    parser.add_argument("--offline", action="store_true", help="Use only local files and cached Hugging Face models")
    parser.add_argument("-o", "--output", type=Path, metavar="FILE",
                        help="Save the adapter here (.cpp for llama.cpp, .py for other backends). "
                             "Defaults to the current directory.")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights", help="Cached model ID, local name, weights file, shard index or checkpoint folder")
    weights.add_argument("--checkpoint", type=Path, help="PyTorch or safetensors checkpoint")
    parser.add_argument("--weight-map", type=Path, help="JSON mapping from Radium names to checkpoint names")
    parser.add_argument("--model-config", type=Path, help="Checkpoint config.json for layer dimensions")
    # Compatibility for scripts that explicitly requested the only remaining mode.
    parser.add_argument("--compile-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=BACKENDS, default="torch",
                        type=lambda name: "llama.cpp" if name in ("llamacpp", "llama-cpp") else name,
                        help="sglang and llama.cpp export native architectures. See --sglang-blocks and --llamacpp-blocks")
    parser.add_argument("--llamacpp-reference", action="store_true",
                        help="Copy an existing llama.cpp adapter for reference only")
    if not arguments:
        welcome()
        return 0
    if arguments[:2] == ["hf", "download"]:
        if len(arguments) < 3 or not arguments[2].lower().endswith(".gguf"):
            parser.error("Use hf://owner/repo/file.gguf with --backend llama.cpp or --backend sglang")
        uri = arguments[2].removeprefix("hf://")
        arguments = ["hf://" + uri, *arguments[3:]]
    args = parser.parse_args(arguments)
    requested = args.spec
    explicit_gguf = requested.startswith("hf://") or requested.lower().endswith(".gguf")
    if explicit_gguf and args.backend not in ADAPTER_BACKENDS:
        parser.error("GGUF input requires --backend llama.cpp or --backend sglang")
    args.spec = Path(requested).expanduser()
    if args.output is not None:
        suffix = ".cpp" if args.backend == "llama.cpp" else ".py"
        if args.output.suffix != suffix or args.llamacpp_reference:
            parser.error("--output requires an adapter target and its matching .py or .cpp extension")
    if args.llamacpp_reference and args.backend != "llama.cpp":
        parser.error("--llamacpp-reference requires --backend llama.cpp")
    if args.backend == "llama.cpp" and any(v is not None for v in (args.weights, args.checkpoint, args.weight_map)):
        parser.error("llama.cpp exports adapter source only. Pass a model definition or GGUF without separate weights.")
    try:
        if args.backend == "llama.cpp":
            from llamacpp_export import resolve_model, export_adapter as export_cpp
            name, spec = resolve_model(requested, find_recipe, reference=args.llamacpp_reference, offline=args.offline)
            output = args.output or engine_path(name, args.backend)
            if args.llamacpp_reference:
                output = output.with_name(output.name.removesuffix("-engine.cpp") + "-reference.cpp")
            check_output(output, spec, args.model_config)
            export_cpp(args, spec, output)
            return 0
        if explicit_gguf:
            return export_sglang_gguf(args, requested)
        model_name = args.spec.stem if args.backend == "sglang" else None
        named = args.spec.is_dir() or (
            not args.spec.is_file() and args.spec.suffix.lower() not in {".txt", ".json", ".rad"}
        )
        snapshot = None
        explicit_config = args.spec.is_file() and args.spec.name == "config.json"
        if explicit_config:
            named = True
            snapshot = args.spec.absolute().parent
            model_name = snapshot.name
        elif named:
            hub = resolve_definition(requested, offline=args.offline, allow_gguf=args.backend == "sglang")
            folder = hub or args.spec
            model_name = requested if hub else folder.name or folder.resolve().name
            if (folder / "architecture.txt").is_file():
                args.spec = folder / "architecture.txt"
                if hub and args.checkpoint is None and args.weights is None:
                    args.checkpoint = hub
            elif (folder / "config.json").is_file():
                snapshot = folder.resolve()
            else:
                if args.backend == "sglang":
                    gguf = gguf_in_folder(folder)
                    if gguf is not None:
                        return export_sglang_gguf(args, str(gguf), name=model_name)
                args.spec = find_recipe(args.spec)
                folder = args.spec.parent
                model_name = folder.name
        if snapshot:
            args.spec = snapshot / "config.json"
            if args.model_config is None:
                args.model_config = args.spec
            if args.checkpoint is None and args.weights is None:
                args.checkpoint = snapshot
        if args.weights is not None:
            args.checkpoint = resolve_weights(args.weights, args.spec)
            # A full Hub ID resolves to a different path in the cache.
            full_id = "/" in args.weights and args.checkpoint != Path(args.weights)
            short_name = not named and Path(args.weights).name == args.weights
            if args.checkpoint.is_dir() and (full_id or short_name):
                model_name = args.weights
        custom = args.backend == "sglang" and not snapshot
        if custom and named and args.checkpoint is None:
            args.checkpoint = folder if has_weights(folder) else find_checkpoint(folder, require_weights=True)
        if custom and named and args.checkpoint is None:
            if args.model_config is None and (folder / "config.json").is_file():
                args.model_config = folder / "config.json"
            if args.weight_map is None:
                args.weight_map = recipe_weight_map(args.spec)
        elif named or args.weights is not None:
            if args.checkpoint is None:
                args.checkpoint = find_checkpoint(folder)
            if args.checkpoint is None:
                raise ValueError(f"Could not find a checkpoint. Put config.json and weights in models/{folder.name}/ "
                                 "or pass --checkpoint PATH.")
            directory = args.checkpoint if args.checkpoint.is_dir() else args.checkpoint.parent
            adjacent_config = directory / "config.json"
            if args.model_config is None and adjacent_config.is_file():
                args.model_config = adjacent_config
            if named and args.model_config is None and not custom:
                raise ValueError(f"Missing {adjacent_config}. Pass --model-config PATH.")
            if named and args.checkpoint.is_dir() and not has_weights(args.checkpoint):
                if args.weights is not None:
                    raise ValueError(f"No weights in {args.checkpoint}")
                if not snapshot or args.backend == "sglang":
                    args.checkpoint = None
            if not snapshot and args.weight_map is None and (args.checkpoint is not None or custom):
                args.weight_map = recipe_weight_map(args.spec)
        if args.weight_map is not None and args.checkpoint is None and args.backend != "sglang":
            raise ValueError("--weight-map requires --weights or --checkpoint")
        checkpoint_config = None
        if args.model_config is not None:
            checkpoint_config = json.loads(args.model_config.read_text(encoding="utf-8"))
            if not isinstance(checkpoint_config, dict):
                raise ValueError("Checkpoint config must be a JSON object")
        if snapshot and ("radium_recipe" in checkpoint_config or "layers" in checkpoint_config):
            custom = True
            if "layers" in checkpoint_config:
                source = args.spec.read_text(encoding="utf-8")
                config = from_layers(checkpoint_config)
            else:
                source = checkpoint_config["radium_recipe"]
                if not isinstance(source, str):
                    raise ValueError("radium_recipe must be a text recipe")
                config = ModelConfig.from_spec(source, recipe=True, checkpoint_config=checkpoint_config)
            if args.weight_map is None:
                args.weight_map = recipe_weight_map(args.spec)
        elif snapshot:
            make_recipe = decoder_recipe
            if args.backend == "sglang":
                from sglang_export import NATIVE_STACKS, check_metadata
                from sglang_recipes import COMPOSED, composed_recipe
                from sglang_catalog import adapter_for, read_adapter
                family = checkpoint_config.get("model_type")
                filename = adapter_for(checkpoint_config)
                # Preserve the existing graph and binding checks on supported
                # recipes. Other registered classes own their complete loader.
                if (filename and isinstance(family, str) and family not in NATIVE_STACKS
                        and family not in COMPOSED):
                    if args.weight_map is not None:
                        raise ValueError("An upstream adapter has its own weight loader. Supply a recipe for a custom weight map.")
                    output = args.output or engine_path(model_name, args.backend)
                    check_output(output, args.spec, args.model_config)
                    write_source(output, read_adapter(filename))
                    saved(output, "sglang")
                    if filename in {"dots_vlm.py", "granitemoehybrid.py"}:
                        print("This upstream adapter uses relative imports. Load it inside sglang.srt.models.")
                    return 0
                if not isinstance(family, str):
                    raise ValueError("SGLang requires a model_type or an explicit recipe")
                custom = family not in NATIVE_STACKS
                if family in COMPOSED:
                    make_recipe = composed_recipe
                if not custom:
                    check_metadata(checkpoint_config)
            try:
                source, mapping = make_recipe(checkpoint_config)
            except ValueError as exc:
                if args.backend == "sglang":
                    raise ValueError(f"{exc}. Supply architecture.txt or radium_recipe for a custom SGLang graph.") from exc
                raise
            if args.weight_map is None:
                args.weight_map = mapping
            config = ModelConfig.from_spec(source, recipe=True, checkpoint_config=checkpoint_config)
        else:
            source = args.spec.read_text(encoding="utf-8")
            if args.spec.suffix.lower() == ".json":
                config = from_layers(json.loads(source), checkpoint_config)
            else:
                config = ModelConfig.from_spec(source, checkpoint_config=checkpoint_config,
                                               recipe=args.spec.suffix.lower() == ".txt")
        output = args.output or (engine_path(model_name, args.backend) if model_name else Path("model.py"))
        return export_adapter(output, config, args.backend, args.checkpoint, args.weight_map,
                              inputs=(args.spec, args.model_config), automatic=not custom, metadata=checkpoint_config)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
