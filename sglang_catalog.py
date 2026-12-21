"""Static SRT registry. Reading the catalog never imports SGLang or checkpoint code."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

UPSTREAM = Path(__file__).with_name("layers") / "sglang_v1"
REVISION = "168f85b3a1d85935da845cef2dd7fdd777329db1"


@lru_cache(maxsize=1)
def catalog():
    data = json.loads((UPSTREAM / "catalog.json").read_text(encoding="utf-8"))
    if data["commit"] != REVISION:
        raise ValueError("Wrong SGLang catalog revision")
    return data


def read_adapter(filename):
    expected = catalog()["sha256"].get(filename)
    if not expected or Path(filename).name != filename:
        raise ValueError(f"Unknown SGLang adapter {filename!r}")
    file = UPSTREAM / filename
    if file.is_file():
        source = file.read_bytes()
    else:
        try:
            with ZipFile(UPSTREAM / "adapters.zip") as archive:
                source = archive.read(filename)
        except (KeyError, BadZipFile) as exc:
            raise ValueError(f"Missing or corrupt SGLang adapter {filename}") from exc
    if sha256(source).hexdigest() != expected:
        raise ValueError(f"Bundled SGLang v1.0.0 file failed verification: {filename}")
    return source.decode("utf-8")


def adapter_for(data):
    names = data.get("architectures")
    # Never guess between alternative architectures or use a Transformers fallback.
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], str):
        return catalog()["adapters"].get(names[0])
    return None


# Some GGUF architecture IDs cover several HF classes. For a standalone
# decoder use its native text entry, never an unrelated vision or audio wrapper.
_GGUF_TEXT_CLASSES = {
    "llama": "LlamaForCausalLM",
    "llama4": "Llama4ForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen35": "Qwen3_5ForCausalLM",
    "qwen35moe": "Qwen3_5MoeForCausalLM",
    "gemma3": "Gemma3ForCausalLM",
    "gemma3n": "Gemma3nForCausalLM",
    "gemma4": "Gemma4ForCausalLM",
    "glm4": "Glm4ForCausalLM",
    "glm4moe": "Glm4MoeForCausalLM",
    "deepseek2": "DeepseekV2ForCausalLM",
    "mamba": "MambaForCausalLM",
    "lfm3": "Lfm3ForCausalLM",
    "minimax-m3": "MiniMaxM3SparseForCausalLM",
}


def gguf_adapter(architecture):
    """Join the bundled GGUF conversion registry to SRT by HF class, never by filename."""
    from llamacpp_gguf import gguf_catalog

    classes = gguf_catalog()["hf"]
    adapters = catalog()["adapters"]
    decoder = _GGUF_TEXT_CLASSES.get(architecture)
    if decoder and classes.get(decoder) == architecture and decoder in adapters:
        return adapters[decoder]
    matches = {adapters[name] for name, arch in classes.items() if arch == architecture and name in adapters}
    if len(matches) == 1:
        return matches.pop()
    reason = "Ambiguous" if matches else "Unsupported"
    raise ValueError(f"{reason} SGLang GGUF architecture {architecture!r}. "
                     "Pass the original Hugging Face config.json or an explicit SGLang recipe.")


def list_catalog(adapters, query):
    entries = catalog()["adapters" if adapters else "blocks"]
    matches = [name for name in entries if query.casefold() in name.casefold()]
    if not matches:
        raise ValueError(f"No SGLang matches for {query!r}")
    for name in matches:
        if adapters:
            print(f"{name}  {entries[name]}")
        else:
            init, call = entries[name]
            print(f"{name}({', '.join(init)})  forward({', '.join(call)})")


def checked_call(signature, values, available, label):
    """Only emit named parameters recorded in SRT. JSON values are data, never Python expressions."""
    if not isinstance(values, dict):
        raise ValueError(f"{label} arguments must be an object")
    names = {arg.rstrip("?") for arg in signature}
    if unknown := values.keys() - names:
        raise ValueError(f"Unknown {label} arguments: {sorted(unknown)}")
    if missing := {arg for arg in signature if not arg.endswith("?")} - values.keys():
        raise ValueError(f"Missing {label} arguments: {sorted(missing)}")
    try:
        json.dumps(values, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} requires finite JSON values") from exc
    args = []
    for key, value in values.items():
        if isinstance(value, str) and value.startswith("$"):
            if value not in available:
                raise ValueError(f"Unknown {label} reference {value!r}")
            expression = available[value]
        else:
            expression = repr(value)
        args.append(f"{key}={expression}")
    return ", ".join(args)


def lower_native(b, settings):
    """Wire an indexed SRT class to the current hidden stream with explicit tensor bindings."""
    symbol = settings.get("block")
    signatures = catalog()["blocks"].get(symbol) if isinstance(symbol, str) else None
    if not signatures:
        raise ValueError(f"Unknown SGLang block {symbol!r}. Search with radium --sglang-blocks NAME")
    init, forward = signatures
    refs = {"$config": "config", "$width": str(b.width), "$vocab": str(b.config.vocab),
            "$prefix": f'add_prefix("block_{b.index}", prefix)', "$index": str(b.index)}
    if settings.get("cache") is not None:
        cache = settings["cache"]
        if not isinstance(cache, dict) or set(cache) != {"heads", "kv_heads", "head_dim"} or any(
                type(n) is not int or n < 1 for n in cache.values()) or cache["heads"] % cache["kv_heads"]:
            raise ValueError("Expected cache with compatible positive heads, kv_heads and head_dim")
        refs["$slot"] = str(b.attention_slot(cache["heads"], cache["kv_heads"], cache["head_dim"]))
    args = checked_call(init, settings.get("init", {}), refs, "constructor")
    refs.update({"$hidden": "hidden", "$batch": "forward_batch", "$positions": "positions",
                 "$input_ids": "input_ids"})
    inputs = settings.get("inputs", {})
    call = checked_call(forward, inputs, refs, "forward")
    if "$hidden" not in inputs.values():
        raise ValueError("A native block must consume $hidden")
    module, cls = symbol.rsplit(".", 1)
    alias = f"NativeBlock{b.index}"
    b.imports.add(f"from sglang.srt.{module} import {cls} as {alias}")
    target = b.module("", alias, args)
    bindings = settings.get("weights")
    if not isinstance(bindings, dict):
        raise ValueError("Declare native weights, or weights={} for a parameter-free block")
    b.native_targets.append(target.removeprefix("self.") + ".")
    for key, binding in bindings.items():
        if isinstance(binding, list):
            binding = {"shape": binding}
        if not isinstance(binding, dict) or binding.keys() - {"shape", "target", "shard", "expert"}:
            raise ValueError(f"Invalid native binding for {key}")
        dims, param = binding.get("shape"), binding.get("target", key)
        shard, expert = binding.get("shard"), binding.get("expert")
        if (not key or not isinstance(param, str) or not param or not isinstance(dims, list)
                or any(type(d) is not int or d < 1 for d in dims)
                or (shard is not None and type(shard) not in (int, str))
                or (expert is not None and (type(expert) is not int or expert < 0 or shard is None))):
            raise ValueError(f"Invalid native tensor {key}")
        b.weight(key, target + "." + param, tuple(dims), shard=shard, expert=expert)
    result = settings.get("result")
    if result is not None and (type(result) is not int or result < 0):
        raise ValueError("Native tuple result must be a nonnegative index")
    select = "" if result is None else f"[{result}]"
    b.forward.append(f"hidden = {target}({call}){select}")
