"""Emit a standalone Python inference model from a resolved Radium recipe."""

from inspect import getsource
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import indent

from torch import nn

from checkpoint import check_checkpoint_keys, load_checkpoint, read_checkpoint_tensors, read_safetensors
from layers import sglang
from layers.attention import Attention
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
    except Exception as error:
        raise ValueError(f"Cannot load tokenizer {tokenizer_path}: {error}") from error
    if any(not 0 <= token < vocab_size for token in tokenizer.get_vocab().values()):
        raise ValueError(f"Tokenizer IDs exceed the model's vocabulary of {vocab_size} tokens")
    return tokenizer


def run_model():
    parser = argparse.ArgumentParser(description="Run the generated Radium inference model.")
    parser.add_argument("tokens", type=int, nargs="*")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight-map", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Tokenizer JSON file or directory")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--top-p", type=float)
    args = parser.parse_args()
    if args.weight_map is not None and args.checkpoint is None:
        parser.error("--weight-map requires --checkpoint")
    tokenizer = None
    if not args.tokens or args.tokenizer is not None:
        try:
            tokenizer = load_tokenizer(args.checkpoint, args.tokenizer, VOCAB_SIZE)
        except ValueError as error:
            parser.error(str(error))
    if not args.tokens and tokenizer is None and VOCAB_SIZE != 256:
        parser.error("Interactive text requires tokenizer.json. Place it beside the checkpoint or pass --tokenizer.")
    max_new_tokens = args.max_new_tokens
    if max_new_tokens is None:
        max_new_tokens = 1 if args.tokens else 16
    if max_new_tokens < 1:
        parser.error("--max-new-tokens must be a positive integer")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than zero and at most one")
    torch.manual_seed(0)
    model = Model().eval()
    if args.checkpoint is not None:
        try:
            load_checkpoint(model, args.checkpoint, args.weight_map)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
    if BACKEND == "sgl":
        if not torch.version.cuda or not torch.cuda.is_available():
            parser.error("The sgl backend requires NVIDIA CUDA")
        if torch.cuda.get_device_capability()[0] not in (8, 9):
            parser.error("The sgl backend requires an NVIDIA SM 8.x or 9.x GPU")
        model.to(device="cuda", dtype=torch.float16)
    if args.tokens:
        print(generate(model, args.tokens, max_new_tokens, top_p=args.top_p))
        return

    if args.checkpoint is None:
        print("Using random weights. Output is for testing.")
    print("Enter a prompt, or type /exit to quit.")
    while True:
        try:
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
        reply = generate(model, tokens, max_new_tokens, top_p=args.top_p)
        decoded = bytes(reply).decode("utf-8", errors="replace") if tokenizer is None else tokenizer.decode(reply)
        display = "".join(char if char.isprintable() or char in "\n\t" else "�" for char in decoded)
        print(f"Model: {display}")


def write_model(path, config, backend, constructors):
    definitions = [
        '"""Generated by Radium. Recompile the recipe to update this file."""',
        "import argparse\nimport json\nfrom pathlib import Path\n\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F",
        f"VOCAB_SIZE = {config.vocab!r}\nBACKEND = {backend!r}",
    ]
    if backend == "sgl":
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
            if constructor is Attention:
                definitions.append(getsource(apply_rotary))
            definitions.append(getsource(constructor))
            included.add(constructor)
        parameters = [repr(value) for value in args]
        parameters.extend(f"{key}={value!r}" for key, value in kwargs.items())
        layer_calls.append(f"{name}({', '.join(parameters)}),")

    forward = ["hidden = token_ids"]
    if config.residual_markers:
        forward.append("saved = []")
    for action, group in config.execution_steps():
        if action == "save":
            forward.append("saved.append(hidden)")
        elif action == "add":
            forward.append("hidden = saved.pop() + hidden")
        elif action == "update":
            forward.append(f"hidden = self[{group[0]}].residual_update(hidden)")
        elif action == "layer":
            forward.append(f"hidden = self[{group[0]}](hidden)")
        else:
            first, second = group
            forward.extend([
                f"first = self[{first}].residual_update(hidden)",
                f"second = self[{second}].residual_update(hidden)",
                "hidden = hidden + (first + second)",
            ])
    forward.append("return hidden")
    definitions.append(
        "class Model(nn.Sequential):\n"
        "    def __init__(self):\n"
        "        super().__init__(\n"
        + indent("\n".join(layer_calls), " " * 12)
        + "\n        )\n\n"
        "    def forward(self, token_ids):\n"
        + indent("\n".join(forward), " " * 8)
    )
    definitions += [
        *(getsource(helper) for helper in (
            check_checkpoint_keys, read_safetensors, read_checkpoint_tensors, load_checkpoint,
        )),
        getsource(sample_token),
        getsource(generate),
        getsource(load_tokenizer),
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
