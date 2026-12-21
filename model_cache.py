"""Resolve Hugging Face model definitions independently of inference weights."""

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


class MissingDefinition(ValueError):
    """The selected snapshot exists but contains no model definition."""


def snapshot(entry, *, config_only=False, allow_gguf=False, allow_recipe=False):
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
    if allow_recipe and (folder / "architecture.txt").is_file():
        return folder
    if allow_gguf and any(folder.glob("*.gguf")):
        return folder
    if config_only:
        if not (folder / "config.json").is_file():
            raise MissingDefinition(f"Incomplete Hugging Face snapshot. Missing {folder / 'config.json'}")
        return folder
    files = ["config.json", *weight_files(folder)]
    for name in files:
        if not (folder / name).is_file():
            raise ValueError(f"Incomplete Hugging Face snapshot. Missing {folder / name}")
    return folder


def weight_files(folder):
    """Validate the index before using any shard names as paths."""
    files = []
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
            raise ValueError("GGUF weights detected. Pass a GGUF file with --backend llama.cpp or --backend sglang.")
        files.append("model.safetensors")
    return files


def gguf_in_folder(folder):
    """Never pick a quantization or a shard by directory order."""
    files = [file for file in folder.glob("*.gguf") if file.is_file()]
    if len(files) > 1:
        raise ValueError("Multiple GGUF files. Pass one file explicitly (the first shard for a split model).")
    return files[0] if files else None


def resolve_gguf(value, *, offline=False):
    """Prefer a local GGUF, then the exact cached file. Only hf:// can fetch weights."""
    path = Path(value).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path

    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.utils import validate_repo_id
    from httpx import HTTPError

    remote = value.startswith("hf://")
    parts = value.removeprefix("hf://").split("/")
    if (len(parts) < 3 or any(piece in ("", ".", "..") or "\\" in piece for piece in parts)
            or not parts[-1].lower().endswith(".gguf")):
        if remote:
            raise ValueError("Expected hf://owner/repo/filename.gguf")
        return None
    repo = "/".join(parts[:2])
    name = "/".join(parts[2:])
    validate_repo_id(repo)
    cached = try_to_load_from_cache(repo, name, cache_dir=cache_root())
    if isinstance(cached, str) and Path(cached).is_file():
        return Path(cached)
    # Some manually populated caches have a single snapshot without refs/main.
    entry = cache_root() / ("models--" + repo.replace("/", "--"))
    snapshots = entry / "snapshots"
    if snapshots.is_dir() and not (entry / "refs/main").exists():
        revisions = [folder for folder in snapshots.iterdir() if folder.is_dir()]
        if len(revisions) == 1 and (revisions[0] / name).is_file():
            return revisions[0] / name
    if offline or constants.HF_HUB_OFFLINE:
        raise ValueError(f"{repo}/{name} is not cached and Hugging Face lookup is offline")
    if not remote:
        raise ValueError(f"Missing input: {value}. To download this GGUF, use hf://{repo}/{name}")
    try:
        return Path(hf_hub_download(repo, name, cache_dir=cache_root()))
    except (OSError, HTTPError) as exc:
        raise ValueError(f"Cannot fetch GGUF {repo}/{name}: {exc}") from exc


def resolve_definition(value, *, offline=False, allow_gguf=False):
    """Only a full owner/repo ID can trigger a download. Never run repository code."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import validate_repo_id
    from httpx import HTTPError

    path = Path(value).expanduser()
    if path.is_file() or (path.is_dir() and (value != path.name or (path / "architecture.txt").is_file())):
        return None
    try:
        cached = find_cached_model(value, config_only=True, allow_gguf=allow_gguf, allow_recipe=True)
    except MissingDefinition:
        if value.count("/") != 1 or offline or constants.HF_HUB_OFFLINE:
            raise
        cached = None
    if cached or path.exists() or value.count("/") != 1 or path.suffix.lower() in {".gguf", ".txt", ".json", ".rad"}:
        return cached
    try:
        validate_repo_id(value)
    except ValueError:
        return None
    if offline or constants.HF_HUB_OFFLINE:
        raise ValueError(f"{value} is not cached and Hugging Face lookup is offline")
    try:
        folder = Path(snapshot_download(value, cache_dir=cache_root(),
                                        allow_patterns=["config.json", "architecture.txt", "weight-map.json"]))
    except (OSError, HTTPError) as exc:
        raise ValueError(f"Cannot fetch Hugging Face model {value}: {exc}") from exc
    if not any((folder / name).is_file() for name in ("config.json", "architecture.txt")):
        raise ValueError(f"{value} has no config.json or architecture.txt. For GGUF pass a local file.")
    return folder


def find_cached_model(value, *, config_only=False, allow_gguf=False, allow_recipe=False):
    """Prefer full IDs, then exact repo names, then unambiguous short names."""
    options = dict(config_only=config_only, allow_gguf=allow_gguf, allow_recipe=allow_recipe)
    key = str(value).casefold()
    matches = []
    for repo, entry in repositories():
        name = repo.split("/")[-1].casefold()
        base = name.removesuffix("-instruct")
        short = re.sub(r"^llama-(?=[0-9])", "llama", base)
        if key == repo.casefold():
            return snapshot(entry, **options)
        if key in (name, base, short):
            matches.append((key != name, repo, entry))
    if not matches:
        return None
    best = min(rank for rank, _, _ in matches)
    choices = [(repo, entry) for rank, repo, entry in matches if rank == best]
    if len(choices) > 1:
        raise ValueError("Ambiguous cached model. Use a full ID: " + ", ".join(r for r, _ in choices))
    return snapshot(choices[0][1], **options)


def list_models():
    print(f"Hugging Face cache · {cache_root()}")
    for repo, entry in repositories():
        try:
            folder = snapshot(entry, config_only=True, allow_recipe=True, allow_gguf=True)
            if any(folder.glob("*.gguf")) and not (folder / "config.json").is_file():
                for file in sorted(folder.glob("*.gguf")):
                    if file.is_file():
                        print(f"  {repo}/{file.name}  (GGUF)")
            elif all((folder / name).is_file() for name in weight_files(folder)):
                print(f"  {repo}")
            else:
                print(f"  {repo}  (definition cached, weights incomplete)")
        except ValueError as error:
            print(f"  {repo}  ({error})")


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


def qwen35_recipe(config):
    """Lower the dense Qwen3.5 language decoder, excluding vision and MTP weights."""
    text = config.get("text_config", config)
    if (not isinstance(text, dict) or text.get("model_type") != "qwen3_5_text"
            or config.get("quantization_config") or text.get("quantization_config")
            or text.get("hidden_act", "silu") != "silu" or text.get("mlp_bias")
            or text.get("attention_bias") or text.get("attn_output_gate", True) is not True
            or text.get("num_experts")):
        raise ValueError("Expected a dense floating-point Qwen3.5 decoder with gated attention and SwiGLU")
    count = text.get("num_hidden_layers")
    if type(count) is not int or count <= 0:
        raise ValueError("Expected a positive num_hidden_layers for Qwen3.5")
    pattern = text.get("layer_types")
    if pattern is None:
        interval = text.get("full_attention_interval", 4)
        if type(interval) is not int or interval < 1:
            raise ValueError("Expected a positive full_attention_interval")
        pattern = ["full_attention" if i % interval == 0 else "linear_attention" for i in range(1, count + 1)]
    if (not isinstance(pattern, list) or len(pattern) != count
            or any(op not in ("linear_attention", "full_attention") for op in pattern)):
        raise ValueError(f"Expected {count} linear_attention or full_attention entries in layer_types")

    required = ["rms_norm_eps", "intermediate_size"]
    if "linear_attention" in pattern:
        required += ["linear_conv_kernel_dim", "linear_num_key_heads", "linear_num_value_heads",
                     "linear_key_head_dim", "linear_value_head_dim"]
    if "full_attention" in pattern:
        required += ["head_dim", "num_key_value_heads"]
        if not (text.get("rope_parameters") or text.get("rope_theta")):
            raise ValueError("Qwen3.5 full attention requires RoPE settings")
    for name in required:
        if text.get(name) is None:
            raise ValueError(f"Missing Qwen3.5 setting {name}")

    prefix = "model.language_model." if "text_config" in config else "model."
    recipe = ["tokenizer", "embedding"]
    mapping = {"0.weight": prefix + "embed_tokens.weight"}
    for i, kind in enumerate(pattern):
        layer = f"{prefix}layers.{i}."
        j = 4 * i + 1
        mapping[f"{j}.weight"] = layer + "input_layernorm.weight"
        if kind == "linear_attention":
            mixer = "gated_deltanet"
            for part in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
                         "dt_bias", "A_log", "norm.weight", "out_proj.weight"):
                mapping[f"{j+1}.{part}"] = layer + "linear_attn." + part
            mapping[f"{j+1}.conv1d.conv.weight"] = layer + "linear_attn.conv1d.weight"
        else:
            mixer = "gated_attention packed_gate=true qk_norm=true centered_qk_norm=true"
            mapping[f"{j+1}.qkv.weight"] = [layer + f"self_attn.{p}_proj.weight" for p in "qkv"]
            mapping[f"{j+1}.output.weight"] = layer + "self_attn.o_proj.weight"
            for part in ("q_norm", "k_norm"):
                mapping[f"{j+1}.{part}.weight"] = layer + f"self_attn.{part}.weight"
        recipe.extend(["save input", "centered_rmsnorm", mixer, "add input",
                       "save input", "centered_rmsnorm", "swiglu", "add input"])
        mapping[f"{j+2}.weight"] = layer + "post_attention_layernorm.weight"
        mapping[f"{j+3}.gate_and_value.weight"] = [layer + f"mlp.{p}_proj.weight" for p in ("gate", "up")]
        mapping[f"{j+3}.output.weight"] = layer + "mlp.down_proj.weight"
    recipe.extend(["centered_rmsnorm", "lm_head"])
    mapping[f"{4*count+1}.weight"] = prefix + "norm.weight"
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    mapping[f"{4*count+2}.weight"] = mapping["0.weight"] if tied else "lm_head.weight"
    return "\n".join(recipe) + "\n", mapping


def decoder_recipe(config):
    if isinstance(config, dict) and config.get("model_type") in ("qwen3_5", "qwen3_5_text"):
        return qwen35_recipe(config)
    if isinstance(config, dict) and config.get("model_type") in ("muse_glimmer", "muse_glimmer_text"):
        return muse_glimmer_recipe(config)
    if (not isinstance(config, dict) or config.get("model_type") not in ("llama", "qwen2", "qwen3")
            or config.get("quantization_config") or config.get("use_sliding_window")
            or config.get("hidden_act", "silu") != "silu" or config.get("mlp_bias")
            or config.get("attention_bias") or config.get("rope_interleaved")):
        raise ValueError("Expected a dense Llama, Qwen2, Qwen3, Qwen3.5 or Muse Glimmer decoder with floating-point weights")
    count = config.get("num_hidden_layers")
    if type(count) is not int or count <= 0:
        raise ValueError("Expected a positive num_hidden_layers in config.json")
    qk_norm = config["model_type"] == "qwen3"
    if qk_norm and (config.get("num_experts") or config.get("sliding_window")
                    or any(t != "full_attention" for t in config.get("layer_types") or [])):
        raise ValueError("The automatic Qwen3 recipe requires dense full-attention blocks")
    attention = "attention qk_norm=true learned_qk_norm=true" if qk_norm else "attention"
    block = f"save input\nrmsnorm\n{attention}\nadd input\nsave input\nrmsnorm\nswiglu\nadd input\n"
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
        if qk_norm:
            for part in ("q_norm", "k_norm"):
                mapping[f"{j+1}.{part}.weight"] = layer + f"self_attn.{part}.weight"
        mapping[f"{j+2}.weight"] = layer + "post_attention_layernorm.weight"
        mapping[f"{j+3}.gate_and_value.weight"] = [layer + f"mlp.{p}_proj.weight" for p in ("gate", "up")]
        mapping[f"{j+3}.output.weight"] = layer + "mlp.down_proj.weight"
    mapping[f"{4*count+1}.weight"] = "model.norm.weight"
    mapping[f"{4*count+2}.weight"] = mapping["0.weight"] if config.get("tie_word_embeddings") else "lm_head.weight"
    return recipe, mapping
