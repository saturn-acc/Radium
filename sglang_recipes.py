"""Compose single-device text layers following SGLang v1.0.0 model adapters."""

import math


COMPOSED = {"mixtral": "MixtralForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM",
            "gemma3_text": "Gemma3ForCausalLM"}


def positive(data, key, default=None, *, integer=False):
    value = data.get(key, default)
    if type(value) not in ((int,) if integer else (int, float)) or not 0 < value < math.inf:
        raise ValueError(f"SGLang requires a positive {key}")
    return value


def rope_base(params, default):
    if not isinstance(params, dict) or params.get("rope_type", params.get("type", "default")) != "default":
        raise ValueError("This adapter requires default RoPE")
    if params.keys() - {"type", "rope_type", "rope_theta"}:
        raise ValueError("Unsupported RoPE options for this adapter")
    return positive(params, "rope_theta", default)


def composed_recipe(data):
    """Produce a regular recipe and source bindings, then use the common block builder."""
    kind = data["model_type"]
    if data.get("architectures") not in (None, [COMPOSED[kind]]):
        raise ValueError(f"Expected {COMPOSED[kind]} for {kind}")
    if any(data.get(key) for key in ("quantization_config", "text_config", "attention_bias", "mlp_bias",
                                     "rope_interleaved", "use_bidirectional_attention", "attn_output_gate",
                                     "attention_logits_soft_cap", "attn_logit_softcapping", "final_logit_softcapping")):
        raise ValueError(f"Unsupported SGLang decoder settings for {kind}")
    if data.get("partial_rotary_factor", 1) != 1:
        raise ValueError("Partial RoPE requires an explicit recipe")
    count = positive(data, "num_hidden_layers", integer=True)
    positive(data, "rms_norm_eps")
    positive(data, "num_key_value_heads", integer=True)
    if kind == "gemma3_text":
        return gemma_recipe(data, count)
    return expert_recipe(data, count)


def attention_weights(mapping, index, layer, *, normalized):
    prefix = layer + "self_attn."
    mapping[f"{index}.qkv.weight"] = [prefix + p + "_proj.weight" for p in "qkv"]
    mapping[f"{index}.output.weight"] = prefix + "o_proj.weight"
    if normalized:
        for norm in ("q_norm.weight", "k_norm.weight"):
            mapping[f"{index}.{norm}"] = prefix + norm


def finish(recipe, mapping, index, norm, tied):
    recipe.extend((norm, "lm_head"))
    mapping[f"{index}.weight"] = "model.norm.weight"
    mapping[f"{index+1}.weight"] = mapping["0.weight"] if tied else "lm_head.weight"
    return "\n".join(recipe) + "\n", mapping


def expert_recipe(data, count):
    # SRT models/mixtral.py and models/qwen3_moe.py, one sparse FFN per layer.
    mixtral = data["model_type"] == "mixtral"
    if (data.get("hidden_act", "silu") != "silu" or data.get("use_sliding_window")
            or data.get("sliding_window") or data.get("decoder_sparse_step", 1) != 1
            or data.get("mlp_only_layers") or data.get("n_shared_experts")
            or data.get("shared_expert_intermediate_size") or data.get("router_bias")
            or data.get("expert_bias") or data.get("layer_types", ["full_attention"] * count) != ["full_attention"] * count):
        raise ValueError("Expected full attention and one unbiased sparse SwiGLU block per layer")
    experts = positive(data, "num_local_experts" if mixtral else "num_experts", integer=True)
    top_k = positive(data, "num_experts_per_tok", integer=True)
    if top_k > experts:
        raise ValueError("num_experts_per_tok exceeds expert count")
    inner = positive(data, "intermediate_size" if mixtral else "moe_intermediate_size", integer=True)
    theta = rope_base(data.get("rope_parameters") or data.get("rope_scaling") or {}, data.get("rope_theta"))
    if mixtral:
        width = positive(data, "hidden_size", integer=True)
        heads = positive(data, "num_attention_heads", integer=True)
        if data.get("head_dim", width // heads) != width // heads or data.get("tie_word_embeddings"):
            raise ValueError("Mixtral requires standard head width and an independent LM head")
        attention, moe = "mixtral_attention", "mixtral_moe"
        prefix, parts = "block_sparse_moe.", ("w1", "w2", "w3")
    else:
        attention, moe = "attention qk_norm=true learned_qk_norm=true", "qwen3_moe"
        prefix, parts = "mlp.", ("gate_proj", "down_proj", "up_proj")
    recipe = ["embedding"]
    mapping = {"0.weight": "model.embed_tokens.weight"}
    for i in range(count):
        layer = f"model.layers.{i}."
        j = 1 + 4*i
        recipe.extend(["save input", "rmsnorm", f"{attention} rope_theta={theta}", "add input",
                       "save input", "rmsnorm", f"{moe} experts={experts} top_k={top_k} inner_width={inner}", "add input"])
        mapping[f"{j}.weight"] = layer + "input_layernorm.weight"
        attention_weights(mapping, j+1, layer, normalized=not mixtral)
        mapping[f"{j+2}.weight"] = layer + "post_attention_layernorm.weight"
        mapping[f"{j+3}.gate.weight"] = layer + prefix + "gate.weight"
        for expert in range(experts):
            for part in parts:
                key = f"experts.{expert}.{part}.weight"
                mapping[f"{j+3}.{key}"] = layer + prefix + key
    return finish(recipe, mapping, 1 + 4*count, "rmsnorm", data.get("tie_word_embeddings", False))


def gemma_recipe(data, count):
    # SRT models/gemma3_causal.py, text only. The checkpoint supplies the layer order.
    pattern = data.get("layer_types")
    if (not isinstance(pattern, list) or len(pattern) != count
            or any(op not in ("sliding_attention", "full_attention") for op in pattern)):
        raise ValueError("Gemma3 text requires explicit full/sliding layer_types")
    if data.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh" or data.get("rope_scaling"):
        raise ValueError("Gemma3 text requires gelu_pytorch_tanh and default RoPE")
    dim = positive(data, "head_dim", integer=True)
    scale = math.sqrt(dim / positive(data, "query_pre_attn_scalar"))
    params = data.get("rope_parameters") or {}
    if not isinstance(params, dict):
        raise ValueError("Expected Gemma3 RoPE parameters")
    global_base = rope_base(params.get("full_attention", params), data.get("rope_theta", 1000000))
    local_base = rope_base(params.get("sliding_attention", {}), data.get("rope_local_base_freq", 10000))
    norm = "gemma3_rmsnorm"
    recipe = ["gemma3_embedding"]
    mapping = {"0.weight": "model.embed_tokens.weight"}
    for i, op in enumerate(pattern):
        layer = f"model.layers.{i}."
        j = 1 + 6*i
        local = op == "sliding_attention"
        attn = f"attention qk_norm=true gemma3_qk_norm=true query_scale={scale} rope_theta={local_base if local else global_base}"
        if local:
            attn += f" sliding_window={positive(data, 'sliding_window', integer=True)}"
        recipe.extend(["save input", norm, attn, norm, "add input", "save input", norm, "gemma3_mlp", norm, "add input"])
        for offset, key in ((0, "input_layernorm"), (2, "post_attention_layernorm"),
                            (3, "pre_feedforward_layernorm"), (5, "post_feedforward_layernorm")):
            mapping[f"{j+offset}.weight"] = layer + key + ".weight"
        attention_weights(mapping, j+1, layer, normalized=True)
        mapping[f"{j+4}.gate_and_value.weight"] = [layer + "mlp." + p + "_proj.weight" for p in ("gate", "up")]
        mapping[f"{j+4}.output.weight"] = layer + "mlp.down_proj.weight"
    return finish(recipe, mapping, 1 + 6*count, norm, data.get("tie_word_embeddings", True))
