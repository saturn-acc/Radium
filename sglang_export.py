"""Compile a verified decoder graph into a native SGLang model adapter."""

import hashlib
import json
from pathlib import Path

from model_cache import decoder_recipe
from model_config import ModelConfig
from model_export import write_source
from sglang_catalog import catalog, read_adapter

NATIVE_STACKS = {
    "llama": "LlamaForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_5": "Qwen3_5ForConditionalGeneration",
}


def check_metadata(data):
    if not isinstance(data, dict):
        raise ValueError("SGLang requires a JSON checkpoint configuration object")
    kind = data.get("model_type")
    if not isinstance(kind, str) or kind not in NATIVE_STACKS:
        raise ValueError(f"No fused stack for {kind!r}. Supply architecture.txt to compose SGLang blocks.")
    if data.get("architectures") not in (None, [NATIVE_STACKS[kind]]):
        raise ValueError(f"SGLang adapter requires {NATIVE_STACKS[kind]}, got {data['architectures']!r}")
    text = data.get("text_config", data)
    if not isinstance(text, dict) or (kind == "qwen3_5") != ("text_config" in data):
        raise ValueError(f"SGLang adapter cannot use this text_config layout with {kind}")
    if data.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("SGLang adapter has no quantized weight mapping")
    if text.get("num_experts") or text.get("num_local_experts") or text.get("n_routed_experts"):
        raise ValueError("SGLang adapter has no native MoE mapping for this decoder")
    if text.get("hidden_act", "silu") != "silu" or text.get("mlp_bias"):
        raise ValueError("SGLang adapter requires unbiased SwiGLU blocks")
    if kind == "qwen3_5":
        # SRT builds both cache partitions from the interval, even for HF
        # checkpoints that also specify an explicit per-layer pattern.
        interval = text.get("full_attention_interval")
        if type(interval) is not int or interval < 1:
            raise ValueError("SGLang's Qwen3.5 cache requires full_attention_interval")
        pattern = text.get("layer_types")
        if isinstance(pattern, list):
            for i, op in enumerate(pattern):
                expected = "linear_attention" if (i + 1) % interval else "full_attention"
                if op != expected:
                    raise ValueError(f"SGLang Qwen3.5 block {i}: {op} conflicts with the {expected} cache slot")
    else:
        pattern = text.get("layer_types")
        if text.get("use_sliding_window") or (pattern is not None and (
                not isinstance(pattern, list) or len(pattern) != text.get("num_hidden_layers")
                or any(op != "full_attention" for op in pattern))):
            raise ValueError("SGLang adapter cannot lower this sliding or hybrid attention pattern")
        if (text.get("attention_bias") or text.get("bias") or text.get("rope_interleaved")
                or text.get("rope_is_neox_style") is False or text.get("qk_norm", kind == "qwen3") != (kind == "qwen3")
                or text.get("attn_output_gate")):
            raise ValueError("SGLang adapter cannot lower these attention bias, gating, norm or RoPE settings")
    return kind


def check_graph(config, data, weight_map):
    for index, (kind, _) in enumerate(config.layers):
        if kind not in {"embedding", "rmsnorm", "centered_rmsnorm", "attention",
                        "gated_deltanet", "swiglu", "lm_head"}:
            raise ValueError(f"SGLang has no adapter mapping for block {index} ({kind})")
    kind = check_metadata(data)
    recipe, expected_weights = decoder_recipe(data)
    expected = ModelConfig.from_spec(recipe, recipe=True, checkpoint_config=data)
    # Matching names alone would silently lose residual order, bias, RoPE,
    # windowing, activation variants or projection dimensions.
    if config != expected:
        for i, (actual, target) in enumerate(zip(config.layers, expected.layers)):
            if actual != target:
                name, settings = actual
                wanted, defaults = target
                if name != wanted:
                    raise ValueError(f"SGLang block {i}: cannot replace {wanted} with {name}")
                diff = sorted(k for k in settings.keys() | defaults.keys() if settings.get(k) != defaults.get(k))
                raise ValueError(f"SGLang block {i} ({name}): unsupported overrides {', '.join(diff)}")
        raise ValueError("SGLang requires the checkpoint's exact block count, dimensions and residual layout")
    if weight_map is not None and weight_map != expected_weights:
        raise ValueError("SGLang's native loader does not support a custom weight map")
    return kind


def is_native_export(path):
    # Upstream files have no Radium header. Only recognize unmodified sources.
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest() in catalog()["sha256"].values()


def native_stack(config, data, weight_map, automatic):
    if automatic:
        return check_graph(config, data, weight_map)
    # A recipe may describe a stock decoder. Only use the upstream loader
    # when both the graph and the tensor bindings match.
    if data.get("model_type") in NATIVE_STACKS and weight_map is not None:
        try:
            return check_graph(config, data, weight_map)
        except ValueError:
            # The block builder independently validates custom graphs.
            pass
    return None


def write_adapter(path, config, checkpoint, weight_map, *, automatic=False, metadata=None):
    from sglang_blocks import Builder, validate_weights

    metadata = metadata or {}
    if isinstance(weight_map, Path):
        weight_map = json.loads(weight_map.read_text(encoding="utf-8"))
    if weight_map is not None and not isinstance(weight_map, dict):
        raise ValueError("SGLang weight map must be a JSON object")
    kind = native_stack(config, metadata, weight_map, automatic)
    if kind:
        write_source(path, read_adapter(kind + ".py"))
        return

    text = metadata.get("text_config", metadata)
    if metadata.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("SGLang recipes require unquantized weights")
    builder = Builder(config, text, weight_map)
    adapter = builder.build(metadata.get("architectures"))
    if checkpoint is not None:
        if checkpoint.is_file():
            if checkpoint.name not in {"model.safetensors", "model.safetensors.index.json"}:
                raise ValueError("SGLang requires model.safetensors or model.safetensors.index.json")
            checkpoint = checkpoint.parent
        validate_weights(checkpoint, builder.weights, exact=weight_map is None)
    write_source(path, adapter)
