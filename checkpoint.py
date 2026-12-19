"""Load named tensors into a compiled Radium model."""

import json
from pathlib import Path

import torch


def load_checkpoint(model, checkpoint, weight_map=None):
    """Load a matching state dict or map source tensors to Radium names."""
    expected = model.state_dict()
    mapping = {key: key for key in expected}
    if weight_map is not None:
        mapping = weight_map if isinstance(weight_map, dict) else json.loads(weight_map.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict) or mapping.keys() != expected.keys():
            raise ValueError("Weight-map keys must match the model's state dict exactly")

    required = set()
    for name, entry in mapping.items():
        sources = [entry] if isinstance(entry, str) else entry
        if not isinstance(sources, list) or not sources or not all(
            isinstance(source, str) and source for source in sources
        ):
            raise ValueError(f"Invalid weight mapping for {name}")
        required.update(sources)

    tensors = read_checkpoint_tensors(checkpoint, required, exact=weight_map is None)
    state = {}
    for name, entry in mapping.items():
        sources = [entry] if isinstance(entry, str) else entry
        parts = [tensors[source] for source in sources]
        target = expected[name]
        if any(not isinstance(tensor, torch.Tensor) for tensor in parts):
            raise ValueError(f"Checkpoint entry for {name} must contain tensors")
        floating_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if target.is_floating_point() and any(tensor.dtype not in floating_dtypes for tensor in parts):
            raise ValueError(f"Weight {name} uses an unsupported dtype. Load dequantized floating-point weights.")
        tensor = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if tensor.shape != target.shape:
            raise ValueError(f"Weight {name}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}")
        state[name] = tensor
    # A model built on meta has no parameter storage. Bind the checkpoint
    # tensors directly to retain their dtype and memory-mapped storage.
    model.load_state_dict(state, strict=True, assign=all(t.is_meta for t in expected.values()))


def read_checkpoint_tensors(checkpoint, required, *, exact):
    if checkpoint.is_dir():
        index = checkpoint / "model.safetensors.index.json"
        checkpoint = index if index.is_file() else checkpoint / "model.safetensors"
    if checkpoint.name.endswith(".safetensors.index.json"):
        index = json.loads(checkpoint.read_text(encoding="utf-8"))
        files = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(files, dict):
            raise ValueError("Safetensors index must contain a weight_map object")
        check_checkpoint_keys(files, required, exact)
        shards = {}
        for name in sorted(required):
            filename = files[name]
            if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"Invalid checkpoint shard name for {name}")
            shards.setdefault(filename, set()).add(name)
        tensors = {}
        for filename, names in shards.items():
            tensors.update(read_safetensors(checkpoint.parent / filename, names, exact=False))
        return tensors
    if checkpoint.suffix == ".safetensors":
        return read_safetensors(checkpoint, required, exact=exact)
    tensors = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(tensors, dict):
        raise ValueError("Expected a PyTorch state dict")
    check_checkpoint_keys(tensors, required, exact)
    return {name: tensors[name] for name in required}


def read_safetensors(checkpoint, required, *, exact):
    try:
        from safetensors import SafetensorError, safe_open
    except ImportError as error:
        raise ValueError("Install safetensors to load this checkpoint") from error
    try:
        with safe_open(str(checkpoint), framework="pt", device="cpu") as reader:
            check_checkpoint_keys(reader.keys(), required, exact)
            return {name: reader.get_tensor(name) for name in required}
    except SafetensorError as error:
        raise ValueError(f"Invalid safetensors checkpoint {checkpoint}: {error}") from error


def check_checkpoint_keys(keys, required, exact):
    keys = set(keys)
    missing = required - keys
    extra = keys - required if exact else set()
    if missing or extra:
        raise ValueError(
            f"Checkpoint tensor names do not match. Missing: {sorted(missing)[:5]}. "
            f"Unexpected: {sorted(extra)[:5]}. Supply --weight-map for different tensor names."
        )
