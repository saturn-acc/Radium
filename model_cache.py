"""Read locally cached Hugging Face checkpoints without modifying their snapshots."""

import json
import math
from pathlib import Path
import re

from huggingface_hub import constants


def cache_root():
    return Path(constants.HF_HUB_CACHE).expanduser()


def repositories():
    for entry in sorted(cache_root().glob("models--*")):
        parts = entry.name.split("--")[1:]
        if len(parts) in (1, 2) and all(parts) and (entry / "snapshots").is_dir():
            yield "/".join(parts), entry


def snapshot(entry):
    snapshots = entry / "snapshots"
    ref = entry / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text(encoding="utf-8").strip()
        if not revision or revision in (".", "..") or Path(revision).name != revision:
            raise ValueError(f"Invalid Hugging Face ref in {ref}")
        folder = snapshots / revision
    else:
        revisions = [p for p in snapshots.iterdir() if p.is_dir()]
        if len(revisions) != 1:
            raise ValueError(f"No unique default revision. Pass a snapshot directory from {snapshots}")
        folder = revisions[0]
    files = ["config.json"]
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Missing weight_map in {index}")
        for name in mapping.values():
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name in {index}")
        files.extend(sorted(set(mapping.values())))
    else:
        if not (folder / "model.safetensors").is_file() and any(folder.glob("*.gguf")):
            raise ValueError("This snapshot contains GGUF weights. Radium requires floating-point safetensors.")
        files.append("model.safetensors")
    for name in files:
        if not (folder / name).is_file():
            raise ValueError(f"Incomplete Hugging Face snapshot. Missing {folder / name}")
    return folder


def find_cached_model(value):
    """Prefer full IDs, then exact repo names, then unambiguous short names."""
    key = str(value).casefold()
    matches = []
    for repo, entry in repositories():
        name = repo.split("/")[-1].casefold()
        base = name.removesuffix("-instruct")
        short = re.sub(r"^llama-(?=[0-9])", "llama", base)
        if key == repo.casefold():
            return snapshot(entry)
        if key in (name, base, short):
            matches.append((key != name, repo, entry))
    if not matches:
        return None
    best = min(rank for rank, _, _ in matches)
    choices = [(repo, entry) for rank, repo, entry in matches if rank == best]
    if len(choices) > 1:
        raise ValueError("Ambiguous cached model. Use a full ID: " + ", ".join(r for r, _ in choices))
    return snapshot(choices[0][1])


def list_models():
    print(f"Hugging Face cache · {cache_root()}")
    for repo, entry in repositories():
        try:
            snapshot(entry)
        except ValueError as error:
            print(f"  {repo}  ({error})")
        else:
            print(f"  {repo}")


def muse_glimmer_recipe(config):
    """Compose the text decoder only. The vision tower has a separate input path."""
    text = config.get("text_config", config)
    if (not isinstance(text, dict) or text.get("hidden_activation", "silu") != "silu"
            or text.get("attention_bias") or text.get("quantization_config") or config.get("quantization_config")):
        raise ValueError("Expected a floating-point Muse Glimmer text decoder with unbiased attention and SwiGLU")

    def positive(name, value):
        if type(value) not in (float, int) or not 0 < value < math.inf:
            raise ValueError(f"Invalid Muse Glimmer {name}: {value!r}")
        return value

    count = text.get("num_hidden_layers")
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive num_hidden_layers in text_config")
    pattern = text.get("layer_types")
    thetas = text.get("layer_rope_theta")
    for name, values in (("layer_types", pattern), ("layer_rope_theta", thetas)):
        if values is not None and (not isinstance(values, list) or len(values) != count):
            raise ValueError(f"Expected {count} entries in {name}")
    rope = text.get("rope_parameters") or {}
    if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
        raise ValueError("Muse Glimmer requires standard per-layer rotary frequencies")
    base = rope.get("rope_theta", text.get("rope_theta", 500000))
    window = text.get("sliding_window", 2048)
    eps = positive("rms_norm_eps", text.get("rms_norm_eps", 1e-5))
    post = positive("post_norm_eps", text.get("post_norm_eps", 1e-8))
    scale = positive("qk_scale_factor", text.get("qk_scale_factor", 3.87))
    multiplier = positive("output_multiplier", text.get("output_multiplier", 0.19611613513818404))
    cap = positive("final_logit_softcapping", text.get("final_logit_softcapping", 20.0))
    prefix = "model.language_model." if "text_config" in config else "model."
    recipe = ["tokenizer", "embedding", f"scaleless_rmsnorm eps={eps}"]
    mapping = {"0.weight": prefix + "embed_tokens.weight"}
    for i in range(count):
        # The default pattern is anchored to the final (global) layer.
        local = (count - 1 - i) % 4 != 0
        if pattern is not None:
            if pattern[i] not in ("sliding_attention", "full_attention"):
                raise ValueError(f"Unsupported attention type at layer {i}: {pattern[i]!r}")
            local = pattern[i] == "sliding_attention"
        theta = thetas[i] if thetas is not None else (base if local else 0)
        attention = f"gated_attention qk_norm=true qk_norm_eps={eps} query_scale={scale}"
        if local:
            if type(window) is not int or window < 1:
                raise ValueError("Expected a positive sliding_window")
            attention += f" sliding_window={window}"
        if theta == 0:
            attention += " rope_parameters=null"
        else:
            attention += f" rope_theta={positive('layer_rope_theta', theta)}"
        recipe.extend([
            "save input", f"centered_rmsnorm eps={eps}", attention, f"centered_rmsnorm eps={post}", "add input",
            "save input", f"centered_rmsnorm eps={eps}", "swiglu", f"centered_rmsnorm eps={post}", "add input",
        ])
        layer = f"{prefix}layers.{i}."
        j = 2 + 6 * i
        mapping[f"{j}.weight"] = layer + "input_layernorm.weight"
        mapping[f"{j+1}.qkv.weight"] = [layer + f"self_attn.{p}_proj.weight" for p in "qkv"]
        mapping[f"{j+1}.gate.weight"] = layer + "self_attn.gate_proj.weight"
        mapping[f"{j+1}.output.weight"] = layer + "self_attn.o_proj.weight"
        mapping[f"{j+2}.weight"] = layer + "post_attention_layernorm.weight"
        mapping[f"{j+3}.weight"] = layer + "pre_feedforward_layernorm.weight"
        mapping[f"{j+4}.gate_and_value.weight"] = [layer + f"mlp.{p}_proj.weight" for p in ("gate", "up")]
        mapping[f"{j+4}.output.weight"] = layer + "mlp.down_proj.weight"
        mapping[f"{j+5}.weight"] = layer + "post_feedforward_layernorm.weight"
    recipe.extend([f"rmsnorm eps={eps}", f"lm_head output_multiplier={multiplier} softcap={cap}"])
    mapping[f"{2+6*count}.weight"] = prefix + "norm.weight"
    mapping[f"{3+6*count}.weight"] = mapping["0.weight"] if text.get("tie_word_embeddings") else "lm_head.weight"
    return "\n".join(recipe) + "\n", mapping


def decoder_recipe(config):
    if isinstance(config, dict) and config.get("model_type") in ("muse_glimmer", "muse_glimmer_text"):
        return muse_glimmer_recipe(config)
    if (not isinstance(config, dict) or config.get("model_type") not in ("llama", "qwen2")
            or config.get("quantization_config") or config.get("use_sliding_window")
            or config.get("hidden_act", "silu") != "silu" or config.get("mlp_bias")
            or config.get("attention_bias") or config.get("rope_interleaved")):
        raise ValueError("Expected a dense Llama, Qwen2 or Muse Glimmer decoder with floating-point weights")
    count = config.get("num_hidden_layers")
    if type(count) is not int or count <= 0:
        raise ValueError("Expected a positive num_hidden_layers in config.json")
    block = "save input\nrmsnorm\nattention\nadd input\nsave input\nrmsnorm\nswiglu\nadd input\n"
    recipe = "tokenizer\nembedding\n" + block * count + "rmsnorm\nlm_head\n"

    mapping = {"0.weight": "model.embed_tokens.weight"}
    for i in range(count):
        j = 4 * i + 1
        layer = f"model.layers.{i}."
        mapping[f"{j}.weight"] = layer + "input_layernorm.weight"
        parts = ("weight", "bias") if config["model_type"] == "qwen2" else ("weight",)
        for part in parts:
            mapping[f"{j+1}.qkv.{part}"] = [layer + f"self_attn.{p}_proj.{part}" for p in "qkv"]
        mapping[f"{j+1}.output.weight"] = layer + "self_attn.o_proj.weight"
        mapping[f"{j+2}.weight"] = layer + "post_attention_layernorm.weight"
        mapping[f"{j+3}.gate_and_value.weight"] = [layer + f"mlp.{p}_proj.weight" for p in ("gate", "up")]
        mapping[f"{j+3}.output.weight"] = layer + "mlp.down_proj.weight"
    mapping[f"{4*count+1}.weight"] = "model.norm.weight"
    mapping[f"{4*count+2}.weight"] = mapping["0.weight"] if config.get("tie_word_embeddings") else "lm_head.weight"
    return recipe, mapping
