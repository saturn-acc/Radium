"""Emit a standalone Python inference model from a resolved Radium recipe."""

from inspect import getsource
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import indent

from torch import nn

from radium_ui import Terminal
from checkpoint import check_checkpoint_keys, load_checkpoint, read_checkpoint_tensors, read_safetensors
from layers import atomic, sglang
from layers.attention import Attention, windowed_attention
from layers.normalization import VariantRMSNorm
from layers.delta import CausalConv1d, GatedDeltaNet, gated_delta_rule
from layers.rotary import apply_rotary
from layers.kernels.sglang import KERNEL_FAMILIES, load_kernel_family, load_sgl_kernels
from layers.sampling import sample_token


def generate(model, token_ids, max_new_tokens=1, *, top_p=None):
    """Generate token IDs from a single prompt."""
    tokens = list(token_ids)
    if not tokens or any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in tokens):
        raise ValueError(f"Provide token IDs between 0 and {VOCAB_SIZE - 1}")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than zero and at most one")
    device = next(model.parameters()).device
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits = model(torch.tensor([tokens], device=device))[:, -1]
            tokens.append(sample_token(logits, top_p, BACKEND).item())
    return tokens[-max_new_tokens:]


def load_tokenizer(checkpoint, tokenizer_path, vocab_size):
    if tokenizer_path is None:
        if checkpoint is None:
            directory = Path(__file__).resolve().parent
        else:
            directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
        tokenizer_path = directory / "tokenizer.json"
        if not tokenizer_path.is_file():
            return None
    elif tokenizer_path.is_dir():
        tokenizer_path = tokenizer_path / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise ValueError(f"Tokenizer file not found: {tokenizer_path}")
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ValueError("Install tokenizers to use tokenizer.json") from error
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        # Tokenizers 1.x separates the editable specification from the runtime.
        if hasattr(tokenizer, "compile"):
            tokenizer = tokenizer.compile()
    except Exception as error:
        raise ValueError(f"Cannot load tokenizer {tokenizer_path}: {error}") from error
    if any(not 0 <= token < vocab_size for token in tokenizer.get_vocab().values()):
        raise ValueError(f"Tokenizer IDs exceed the model's vocabulary of {vocab_size} tokens")
    return tokenizer


def installed_python():
    """Locate the curl installation without embedding the compiler host's paths."""
    import os

    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    tools = Path(os.environ.get("UV_TOOL_DIR") or data / "uv" / "tools")
    return tools / "radium-compiler" / "bin" / "python3"


def use_installed_runtime():
    """Keep a working Python, otherwise retry the script with Radium's libraries."""
    import os
    import sys
    from importlib.util import find_spec

    required = ("torch", "numpy", "safetensors", "tokenizers")
    if BACKEND == "sgl":
        required += ("sgl_kernel",)
    missing = [name for name in required if find_spec(name) is None]
    if not missing:
        return
    python = installed_python()
    # Do not resolve the binary symlink. Different environments can use the
    # same underlying Python executable and still have different packages.
    if (python.is_absolute() and python.is_file() and os.access(python, os.X_OK)
            and Path(sys.executable) != python and Path(sys.prefix) != python.parent.parent):
        os.execv(python, [str(python), "-I", *sys.argv])
    # Standalone token-ID inference can work without a tokenizer or a checkpoint.
    if "torch" in missing:
        raise SystemExit(f"Missing torch in {sys.executable}. "
                         "Activate Radium's environment or rerun the Radium installer.")


def print_run_command(engine, arguments):
    import shlex
    import shutil
    import sys

    path = Path(engine).absolute()
    filename = path.name if path.parent == Path.cwd() else str(path)
    if filename.startswith("-"):
        filename = "./" + filename
    ui = Terminal()
    if ui.active:
        ui.line(("─" * ui.width, "edge"))
        ui.line(("  Run the saved engine with", "muted"))
    else:
        print("\nRun the saved engine with")
    activate = Path(sys.prefix) / "bin" / "activate"
    python = shutil.which("python3")
    can_retry = (python and activate.parent == installed_python().parent
                 and not (sys.platform == "darwin" and python == "/usr/bin/python3"))
    if (sys.prefix != sys.base_prefix and not can_retry and activate.is_file()
            and Path(python or "").parent != activate.parent):
        if activate.is_relative_to(Path.cwd()):
            activate = activate.relative_to(Path.cwd())
        print(ui.ink(shlex.join(["source", str(activate)])))
    print(ui.ink(shlex.join(["python3", filename, *arguments])))


def run_model():
    from time import perf_counter

    parser = argparse.ArgumentParser(description="Run the generated Radium inference model.")
    parser.add_argument("--chat", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("tokens", type=int, nargs="*")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight-map", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Tokenizer JSON file or directory")
    parser.add_argument("--native-weights", action="store_true", help="Keep the checkpoint dtype on CPU")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--top-p", type=float)
    args = parser.parse_args()
    if args.checkpoint is None and DEFAULT_CHECKPOINT is not None:
        directory = Path(__file__).resolve().parent
        args.checkpoint = directory / DEFAULT_CHECKPOINT
        if args.weight_map is None and DEFAULT_WEIGHT_MAP is not None:
            args.weight_map = (DEFAULT_WEIGHT_MAP if isinstance(DEFAULT_WEIGHT_MAP, dict)
                               else directory / DEFAULT_WEIGHT_MAP)
    if args.weight_map is not None and args.checkpoint is None:
        parser.error("--weight-map requires --checkpoint")
    if args.native_weights and (args.checkpoint is None or BACKEND != "torch"):
        parser.error("--native-weights requires a checkpoint and the torch backend")
    ui = Terminal()
    if ui.active:
        ui.header("Inference", Path(__file__).name.removesuffix("-engine.py"))
        if not args.tokens or args.tokenizer is not None:
            ui.stage("Reading tokenizer")
    elif not args.tokens and args.checkpoint is not None:
        print(f"Loading weights from {args.checkpoint} …", flush=True)
    tokenizer = None
    if not args.tokens or args.tokenizer is not None:
        try:
            tokenizer = load_tokenizer(args.checkpoint, args.tokenizer, VOCAB_SIZE)
        except ValueError as error:
            ui.stage()
            parser.error(str(error))
        ui.stage()
    if not args.tokens and tokenizer is None and VOCAB_SIZE != 256:
        parser.error("Interactive text requires tokenizer.json. Place it beside the checkpoint or pass --tokenizer.")
    max_new_tokens = args.max_new_tokens
    if max_new_tokens is None:
        max_new_tokens = 1 if args.tokens else 16
    if max_new_tokens < 1:
        parser.error("--max-new-tokens must be a positive integer")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than zero and at most one")
    if BACKEND == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS requested but no Apple GPU is available to PyTorch")
    if BACKEND == "atomic":
        try:
            require_atomic()
        except RuntimeError as error:
            ui.stage()
            parser.error(str(error))
    if ui.active:
        ui.stage("Building model")
    torch.manual_seed(0)
    with torch.device("meta" if args.native_weights else "cpu"):
        model = Model().eval()
    if args.checkpoint is not None:
        if ui.active:
            ui.stage("Loading weights · " + args.checkpoint.name)
        try:
            load_checkpoint(model, args.checkpoint, args.weight_map)
        except (OSError, ValueError, RuntimeError) as error:
            ui.stage()
            parser.error(str(error))
    ui.stage()
    if ui.active and BACKEND != "torch":
        ui.stage("Preparing " + BACKEND)
    if BACKEND in ("atomic", "mps"):
        model.to(device="mps", dtype=torch.float32)
        if not ui.active:
            print(f"Inference device: {next(model.parameters()).device} ({BACKEND})", file=sys.stderr)
    elif BACKEND == "sgl":
        ui.stage()
        if not torch.version.cuda or not torch.cuda.is_available():
            parser.error("The sgl backend requires NVIDIA CUDA")
        if torch.cuda.get_device_capability()[0] not in (8, 9):
            parser.error("The sgl backend requires an NVIDIA SM 8.x or 9.x GPU")
        model.to(device="cuda", dtype=torch.float16)
    ui.stage()
    if ui.active:
        ui.facts([("Backend", BACKEND), ("Device", next(model.parameters()).device),
                  ("Limit", f"{max_new_tokens} tokens"),
                  ("Sampling", "greedy" if args.top_p is None else f"top-p {args.top_p}")])
        ui.facts([("Weights", args.checkpoint.name if args.checkpoint else "Random · test only")])
        ui.line(("─" * ui.width, "edge"))
    if args.tokens:
        print(generate(model, args.tokens, max_new_tokens, top_p=args.top_p))
        return

    if ui.active:
        ui.line(("  Enter a prompt", "muted"), ("   /exit", "text"), (" to quit", "muted"))
    else:
        if args.checkpoint is None:
            print("Using random weights. Output is for testing.")
        print("Enter a prompt, or type /exit to quit.")
    while True:
        try:
            if ui.active:
                print()
                print(ui.ink("  You  ", "title") + ui.ink("› ", "lime"), end="", flush=True)
                prompt = input()
            else:
                prompt = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip() == "/exit":
            break
        if not prompt.strip():
            continue
        tokens = list(prompt.encode("utf-8")) if tokenizer is None else tokenizer.encode(prompt).ids
        if not tokens:
            print("The tokenizer produced no tokens. Try another prompt.")
            continue
        if ui.active:
            ui.stage("Generating")
        start = perf_counter()
        try:
            reply = generate(model, tokens, max_new_tokens, top_p=args.top_p)
        except KeyboardInterrupt:
            print()
            break
        finally:
            ui.stage()
        seconds = perf_counter() - start
        decoded = bytes(reply).decode("utf-8", errors="replace") if tokenizer is None else tokenizer.decode(reply)
        display = "".join(char if char.isprintable() or char in "\n\t" else "�" for char in decoded)
        if ui.active:
            ui.response(display, len(reply), seconds)
        else:
            print(f"Model: {display}")
    print_run_command(__file__, [arg for arg in sys.argv[1:] if arg != "--chat"])


def write_model(path, config, backend, constructors, *, checkpoint=None, weight_map=None):
    def relative(value):
        return relpath(value.resolve(), path.parent.resolve()) if value is not None else None

    definitions = [
        '"""Generated by Radium. Recompile the recipe to update this file."""',
        "import argparse\nimport json\nimport sys\nfrom pathlib import Path",
        f"VOCAB_SIZE = {config.vocab!r}\nBACKEND = {backend!r}",
        getsource(installed_python),
        getsource(use_installed_runtime),
        'if __name__ == "__main__":\n    use_installed_runtime()',
        "import torch\nfrom torch import nn\nfrom torch.nn import functional as F",
        f"DEFAULT_CHECKPOINT = {relative(checkpoint)!r}\n"
        f"DEFAULT_WEIGHT_MAP = {weight_map if isinstance(weight_map, dict) else relative(weight_map)!r}",
    ]
    if backend == "atomic":
        definitions += [
            "from functools import lru_cache",
            f"def atomic_source():\n    return {atomic.atomic_source()!r}",
            *(getsource(helper) for helper in (
                atomic.require_atomic, atomic.atomic_library, atomic.atomic_buffer, atomic.atomic_norm,
                atomic.atomic_gate, atomic.atomic_rotary, atomic.atomic_attention,
                atomic.atomic_route, atomic.atomic_moe_sum, atomic.atomic_argmax,
            )),
        ]
    elif backend == "sgl":
        definitions += [
            "from importlib import import_module\nfrom types import ModuleType",
            f"KERNEL_FAMILIES = {KERNEL_FAMILIES!r}",
            *(getsource(helper) for helper in (
                load_sgl_kernels, load_kernel_family, sglang.sgl_rotary, sglang.sgl_attention, sglang.sgl_rmsnorm,
                sglang.sgl_gated_activation, sglang.sgl_moe_route, sglang.sgl_sample_top_p,
            )),
        ]

    layer_calls = []
    included = set()
    for constructor, args, kwargs in constructors:
        name = constructor.__name__
        if getattr(nn, name, None) is constructor:
            name = f"nn.{name}"
        elif constructor not in included:
            if constructor is GatedDeltaNet:
                if CausalConv1d not in included:
                    definitions.append(getsource(CausalConv1d))
                    included.add(CausalConv1d)
                definitions.append(getsource(gated_delta_rule))
            if constructor is Attention:
                definitions.append(getsource(apply_rotary))
                definitions.append(getsource(windowed_attention))
                if VariantRMSNorm not in included:
                    definitions.append(getsource(VariantRMSNorm))
                    included.add(VariantRMSNorm)
            definitions.append(getsource(constructor))
            included.add(constructor)
        parameters = [repr(value) for value in args]
        parameters.extend(f"{key}={value!r}" for key, value in kwargs.items())
        layer_calls.append(f"{name}({', '.join(parameters)}),")

    def call(index, update=True):
        method = ".residual_update" if update else ""
        positions = ", position_ids=position_ids" if config.layers[index][1].get("rotary_axes") else ""
        return f"self[{index}]{method}(hidden{positions})"

    forward = ["hidden = token_ids"]
    if config.residual_markers:
        forward.append("saved = []")
    for action, group in config.execution_steps():
        if action == "save":
            forward.append("saved.append(hidden)")
        elif action == "add":
            forward.append("hidden = saved.pop() + hidden")
        elif action == "update":
            forward.append(f"hidden = {call(group[0])}")
        elif action == "layer":
            forward.append(f"hidden = {call(group[0], update=False)}")
        else:
            first, second = group
            forward.extend([
                f"first = {call(first)}",
                f"second = {call(second)}",
                "hidden = hidden + (first + second)",
            ])
    forward.append("return hidden")
    definitions.append(
        "class Model(nn.Sequential):\n"
        "    def __init__(self):\n"
        "        super().__init__(\n"
        + indent("\n".join(layer_calls), " " * 12)
        + "\n        )\n\n"
        "    def forward(self, token_ids, position_ids=None):\n"
        + indent("\n".join(forward), " " * 8)
    )
    definitions += [
        *(getsource(helper) for helper in (
            check_checkpoint_keys, read_safetensors, read_checkpoint_tensors, load_checkpoint,
        )),
        getsource(sample_token),
        getsource(generate),
        getsource(load_tokenizer),
        getsource(Terminal),
        getsource(print_run_command),
        getsource(run_model),
        'if __name__ == "__main__":\n    run_model()',
    ]
    source = "\n\n\n".join(part.rstrip() for part in definitions) + "\n"
    compile(source, str(path), "exec")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(source)
            temp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
