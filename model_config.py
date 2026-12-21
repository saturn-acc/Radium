"""Validate model settings and resolve layer defaults before graph construction."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from difflib import get_close_matches


SGLANG_MLPS = {"gemma3_mlp", "deepseek_mlp", "relu2_mlp"}
SGLANG_EXPERTS = {"mixtral_moe", "qwen3_moe"}
SGLANG_NORMS = {"gemma3_rmsnorm", "gemma4_rmsnorm"}
SGLANG_STATE = {"mamba1", "falcon_mamba", "mamba2", "lfm2_short_conv"}
SGLANG_BLOCKS = SGLANG_STATE | SGLANG_MLPS | SGLANG_EXPERTS | SGLANG_NORMS | {"mixtral_attention", "gemma3_embedding", "native", "deepseek_mla"}
ATTENTION_BLOCKS = {"attention", "mixtral_attention", "deepseek_mla"}
FEED_FORWARD = {"mlp", "swiglu", "geglu", "geglu_tanh"} | SGLANG_MLPS
RESIDUAL_BLOCKS = SGLANG_STATE | FEED_FORWARD | ATTENTION_BLOCKS | SGLANG_EXPERTS | {"moe", "gated_deltanet"}


def resolve_rope(parameters, head_dim):
    """Compile fixed-frequency RoPE settings into model-independent rotations."""
    if parameters is None:
        return {}
    if not isinstance(parameters, dict):
        raise ValueError("rope_parameters must be an object or null")
    mode = parameters.get("rope_type", parameters.get("type", "default"))
    allowed = {"type", "rope_type", "rope_theta", "partial_rotary_factor", "interleaved",
               "mrope_section", "mrope_interleaved"}
    if mode in ("linear", "llama3"):
        allowed.add("factor")
    elif mode != "default":
        raise ValueError(f"Unsupported RoPE scaling type: {mode!r}")
    if mode == "llama3":
        allowed.update(("low_freq_factor", "high_freq_factor", "original_max_position_embeddings"))
    if unknown := parameters.keys() - allowed:
        raise ValueError(f"Unsupported RoPE settings: {sorted(unknown)}")

    def positive(name, default=None):
        value = parameters.get(name, default)
        if type(value) not in (float, int) or not 0 < value < math.inf:
            raise ValueError(f"RoPE {name} must be a positive finite number")
        return value

    base = positive("rope_theta")
    fraction = positive("partial_rotary_factor", 1.0)
    if fraction > 1:
        raise ValueError("partial_rotary_factor must be at most one")
    dim = int(head_dim * fraction)
    if dim < 2 or dim % 2:
        raise ValueError("RoPE requires a positive even rotary dimension")
    interleaved = parameters.get("interleaved", False)
    if type(interleaved) is not bool:
        raise ValueError("RoPE interleaved must be a boolean")
    frequencies = [base ** (-i / dim) for i in range(0, dim, 2)]
    if mode == "linear":
        factor = positive("factor")
        frequencies = [freq / factor for freq in frequencies]
    elif mode == "llama3":
        factor = positive("factor")
        low, high = positive("low_freq_factor"), positive("high_freq_factor")
        context = positive("original_max_position_embeddings")
        if high <= low:
            raise ValueError("high_freq_factor must exceed low_freq_factor")
        for i, freq in enumerate(frequencies):
            blend = min(1.0, max(0.0, (context * freq / math.tau - low) / (high - low)))
            frequencies[i] = freq * (blend + (1 - blend) / factor)
    settings = {"rotary_frequencies": tuple(frequencies), "rotary_interleaved": interleaved}
    if "mrope_section" in parameters or "mrope_interleaved" in parameters:
        sections = parameters.get("mrope_section")
        weave = parameters.get("mrope_interleaved", False)
        if (not isinstance(sections, (list, tuple)) or len(sections) != 3
                or any(type(n) is not int or n < 0 for n in sections)
                or sum(sections) != len(frequencies) or type(weave) is not bool):
            raise ValueError("Expected three mrope_section counts covering all rotary pairs and a boolean mrope_interleaved")
        # Compile the T/H/W selection once. This is independent of the layout
        # of the real and imaginary components within a rotary pair.
        if weave:
            axes = [0] * len(frequencies)
            for axis in (1, 2):
                indices = range(axis, 3 * sections[axis], 3)
                if indices and indices[-1] >= len(axes):
                    raise ValueError("Interleaved mrope_section exceeds the rotary width")
                for i in indices:
                    axes[i] = axis
        else:
            axes = [axis for axis, count in enumerate(sections) for _ in range(count)]
        settings["rotary_axes"] = tuple(axes)
    return settings


@dataclass
class ModelConfig:
    vocab: int
    width: int
    tokenizer: str | None
    layers: list[tuple[str, dict]]
    parallel_attention_mlp: bool = False
    residual_markers: dict[int, list[str]] = field(default_factory=dict)
    # Native runtimes construct their own RoPE caches from the original parameters.
    rope_by_layer: dict[int, dict] = field(default_factory=dict)

    def execution_steps(self):
        """Resolve explicit residual scopes and legacy parallel pairs in recipe order."""
        depth = 0
        index = 0
        while index < len(self.layers):
            for marker in self.residual_markers.get(index, ()):
                yield marker, ()
                depth += 1 if marker == "save" else -1
            kind = self.layers[index][0]
            following = self.layers[index + 1][0] if index + 1 < len(self.layers) else None
            if self.parallel_attention_mlp and not depth and index + 1 not in self.residual_markers and (
                (kind in ATTENTION_BLOCKS and following in FEED_FORWARD)
                or (kind in FEED_FORWARD and following in ATTENTION_BLOCKS)
            ):
                yield "parallel", (index, index + 1)
                index += 2
            else:
                yield ("update" if depth and kind in RESIDUAL_BLOCKS else "layer"), (index,)
                index += 1

    def layer_groups(self):
        for _, indices in self.execution_steps():
            if indices:
                yield indices

    @classmethod
    def from_mapping(cls, config, *, checkpoint_config=None):
        if not isinstance(config, dict) or config.keys() - {"vocab", "width", "heads", "tokenizer", "layers", "rope_parameters"}:
            raise ValueError("Expected a model config with vocab, width, heads, tokenizer, and layers")
        metadata = {}
        if checkpoint_config is not None:
            if not isinstance(checkpoint_config, dict):
                raise ValueError("Checkpoint config must be a JSON object")
            metadata = checkpoint_config.get("text_config", checkpoint_config)
            if not isinstance(metadata, dict):
                raise ValueError("Checkpoint text_config must be a JSON object")
            required = {"vocab_size", "hidden_size", "num_attention_heads"}
            missing = required - metadata.keys()
            if missing:
                raise ValueError(f"Missing checkpoint config fields: {', '.join(sorted(missing))}")
            duplicates = config.keys() & {"vocab", "width", "heads"}
            if duplicates:
                raise ValueError("Specify model dimensions in the checkpoint config when using --model-config")
        vocab = config.get("vocab", metadata.get("vocab_size", 256))
        width = config.get("width", metadata.get("hidden_size", 128))
        heads = config.get("heads", metadata.get("num_attention_heads", 4))
        for name, value in (("vocab", vocab), ("width", width), ("heads", heads)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        tokenizer = config.get("tokenizer")
        if tokenizer not in (None, "byte") or (tokenizer == "byte" and vocab != 256):
            raise ValueError("The supported tokenizer is byte, which requires vocab=256")

        defaults = {
            "embedding": {},
            "lm_head": {"bias": False, "output_multiplier": 1.0, "softcap": None},
            "attention": {"heads": heads, "kv_heads": None, "head_dim": None, "bias": False,
                          "sliding_window": None, "gated": False, "qk_norm": False,
                          "qk_norm_eps": metadata.get("rms_norm_eps", 1e-5), "query_scale": 1.0,
                          "packed_gate": False, "centered_qk_norm": False, "learned_qk_norm": False},
            "causal_conv1d": {"kernel_size": 4, "bias": False},
            "gated_deltanet": {
                "key_heads": metadata.get("linear_num_key_heads", heads),
                "value_heads": metadata.get("linear_num_value_heads", heads),
                "key_dim": metadata.get("linear_key_head_dim", width // heads),
                "value_dim": metadata.get("linear_value_head_dim", width // heads),
                "kernel_size": metadata.get("linear_conv_kernel_dim", 4),
                "eps": metadata.get("rms_norm_eps", 1e-6),
            },
            "rmsnorm": {"eps": metadata.get("rms_norm_eps")},
            "centered_rmsnorm": {"eps": metadata.get("rms_norm_eps", 1e-5)},
            "scaleless_rmsnorm": {"eps": metadata.get("rms_norm_eps", 1e-5)},
            "layernorm": {"eps": metadata.get("layer_norm_eps", 1e-5)},
            "moe": {"experts": 4, "top_k": 2, "inner_width": 4 * width, "expert_bias": True, "router_bias": False},
        }
        feed_forward = ("mlp", "swiglu", "geglu", "geglu_tanh")
        for kind in feed_forward:
            defaults[kind] = {
                "inner_width": metadata.get("intermediate_size", 4 * width),
                "bias": metadata.get("mlp_bias", False),
            }
        defaults["mlp"]["activation"] = metadata.get("hidden_act", "silu")
        defaults["attention"].update(
            kv_heads=metadata.get("num_key_value_heads"),
            head_dim=metadata.get("head_dim"),
            bias=metadata.get("attention_bias", False),
        )
        if metadata.get("model_type") == "qwen2":
            # Qwen2 has biases on Q, K and V, but no output projection bias.
            defaults["attention"]["qkv_bias"] = True
        rope = metadata.get("rope_parameters", metadata.get("rope_scaling"))
        if rope is not None and not isinstance(rope, dict):
            raise ValueError("Checkpoint RoPE settings must be an object")
        if rope is not None or "rope_theta" in metadata:
            rope = {k: metadata[k] for k in ("rope_theta", "partial_rotary_factor") if k in metadata} | (rope or {})
        defaults["attention"]["rope_parameters"] = config.get("rope_parameters", rope)
        if metadata:
            defaults["moe"].update(
                experts=metadata.get("n_routed_experts", metadata.get("num_local_experts", metadata.get("num_experts"))),
                top_k=metadata.get("num_experts_per_tok"),
                inner_width=metadata.get("moe_intermediate_size", metadata.get("intermediate_size")),
            )

        for kind in SGLANG_NORMS:
            defaults[kind] = {"eps": metadata.get("rms_norm_eps", 1e-6)}
        for kind in SGLANG_MLPS:
            defaults[kind] = {"inner_width": metadata.get("intermediate_size", 4 * width)}
        for kind in SGLANG_EXPERTS:
            defaults[kind] = {key: defaults["moe"][key] for key in ("experts", "top_k", "inner_width")}
        defaults["qwen3_moe"]["norm_topk_prob"] = metadata.get("norm_topk_prob", True)
        defaults["gemma3_embedding"] = {}
        defaults["mixtral_attention"] = dict(heads=heads, kv_heads=metadata.get("num_key_value_heads", heads),
                                              rope_theta=(rope or {}).get("rope_theta", 10000))
        defaults["lfm2_short_conv"] = dict(kernel_size=metadata.get("conv_L_cache", 3),
                                           bias=metadata.get("conv_bias", False))
        for kind in ("mamba1", "falcon_mamba", "mamba2"):
            values = dict(inner_width=metadata.get("intermediate_size", width * 2),
                          state_size=metadata.get("state_size", 128 if kind == "mamba2" else 16),
                          kernel_size=metadata.get("conv_kernel", 4), bias=metadata.get("use_bias", False),
                          conv_bias=metadata.get("use_conv_bias", True), eps=metadata.get("layer_norm_epsilon", 1e-5))
            if kind == "mamba2":
                values.update(head_dim=metadata.get("head_dim", 64), groups=metadata.get("n_groups", 1))
            else:
                values.update(time_step_rank=metadata.get("time_step_rank", (width + 15)//16))
            defaults[kind] = values
        defaults["deepseek_mla"] = dict(heads=heads, q_lora_rank=metadata.get("q_lora_rank"),
                                        kv_lora_rank=metadata.get("kv_lora_rank", 512),
                                        qk_nope_head_dim=metadata.get("qk_nope_head_dim", 128),
                                        qk_rope_head_dim=metadata.get("qk_rope_head_dim", 64),
                                        v_head_dim=metadata.get("v_head_dim", 128),
                                        eps=metadata.get("rms_norm_eps", 1e-6),
                                        rope_theta=(rope or {}).get("rope_theta", 10000))
        defaults["native"] = {}
        entries = config.get("layers")
        if not isinstance(entries, list):
            raise ValueError("layers must be an ordered list")
        layers = []
        rope_by_layer = {}
        for index, entry in enumerate(entries):
            entry = {"type": entry} if isinstance(entry, str) else entry
            kind = entry.get("type") if isinstance(entry, dict) else None
            if kind == "gated_attention":
                if "gated" in entry:
                    raise ValueError("gated_attention already implies gated=true")
                kind = "attention"
                entry = dict(entry, gated=True)
            if not isinstance(kind, str) or kind not in defaults:
                raise ValueError(f"Unsupported block at layer {index + 1}: {kind}")
            overrides = {key: value for key, value in entry.items() if key != "type"}
            if kind == "native":
                unknown = overrides.keys() - {"block", "init", "inputs", "weights", "result", "cache"}
                if unknown:
                    raise ValueError(f"Unknown native settings: {sorted(unknown)}")
                layers.append((kind, overrides))
                continue
            if kind == "attention" and "rope_theta" in overrides:
                if "rope_parameters" in overrides:
                    raise ValueError("Specify only one of rope_theta and rope_parameters")
                overrides["rope_parameters"] = {"rope_theta": overrides.pop("rope_theta")}
            unknown = overrides.keys() - defaults[kind].keys()
            if kind == "attention":
                unknown.difference_update(("qkv_bias", "logit_cap", "gemma3_qk_norm"))
            if unknown:
                raise ValueError(f"Unknown settings for {kind}: {', '.join(sorted(unknown))}")
            settings = defaults[kind] | overrides
            rope_parameters = settings.pop("rope_parameters", None)
            if metadata and kind in FEED_FORWARD:
                if "intermediate_size" not in metadata and "inner_width" not in overrides:
                    raise ValueError(f"{kind} requires intermediate_size in the checkpoint config")
            if kind == "attention":
                if settings["kv_heads"] is None:
                    settings["kv_heads"] = settings["heads"]
                if settings["head_dim"] is None:
                    query_heads = settings["heads"]
                    if type(query_heads) is not int or query_heads < 1 or width % query_heads:
                        raise ValueError("Width must be divisible by attention heads when head_dim is omitted")
                    settings["head_dim"] = width // query_heads
            for name, value in settings.items():
                if name in ("sliding_window", "softcap", "q_lora_rank") and value is None:
                    continue
                if name in ("eps", "qk_norm_eps", "query_scale", "output_multiplier", "softcap", "logit_cap", "rope_theta"):
                    if kind == "rmsnorm" and value is None:
                        continue
                    valid = type(value) in (int, float) and 0 < value < math.inf
                elif name.endswith("bias") or name in ("norm_topk_prob", "gemma3_qk_norm", "gated", "qk_norm", "packed_gate", "centered_qk_norm", "learned_qk_norm"):
                    valid = type(value) is bool
                elif name == "activation":
                    valid = value in ("silu", "gelu", "gelu_new", "relu")
                else:
                    valid = type(value) is int and value > 0
                if not valid:
                    raise ValueError(f"Invalid {kind}.{name}: {value!r}")
            if kind in ("attention", "mixtral_attention") and settings["heads"] % settings["kv_heads"]:
                raise ValueError("Query heads must be divisible by key/value heads")
            if kind == "attention":
                if settings.get("gemma3_qk_norm") and (not settings["qk_norm"] or settings["centered_qk_norm"]
                                                       or settings["learned_qk_norm"]):
                    raise ValueError("gemma3_qk_norm requires qk_norm alone")
                if settings["packed_gate"] and not settings["gated"]:
                    raise ValueError("packed_gate requires gated attention")
                if settings["centered_qk_norm"] and not settings["qk_norm"]:
                    raise ValueError("centered_qk_norm requires qk_norm")
                if settings["learned_qk_norm"] and (not settings["qk_norm"] or settings["centered_qk_norm"]):
                    raise ValueError("learned_qk_norm requires qk_norm without centered_qk_norm")
                settings.update(resolve_rope(rope_parameters, settings["head_dim"]))
                if rope_parameters is not None:
                    rope_by_layer[index] = dict(rope_parameters)
            if kind == "gated_deltanet" and settings["value_heads"] % settings["key_heads"]:
                raise ValueError("DeltaNet value_heads must be divisible by key_heads")
            if (kind == "moe" or kind in SGLANG_EXPERTS) and settings["top_k"] > settings["experts"]:
                raise ValueError("MoE requires 1 <= top_k <= experts")
            layers.append((kind, settings))

        kinds = [kind for kind, _ in layers]
        if tokenizer == "byte":
            if kinds[:1] not in (["embedding"], ["gemma3_embedding"]):
                layers.insert(0, ("embedding", defaults["embedding"]))
                rope_by_layer = {i+1: params for i, params in rope_by_layer.items()}
            if kinds[-1:] != ["lm_head"]:
                layers.append(("lm_head", defaults["lm_head"]))
        kinds = [kind for kind, _ in layers]
        if (
            kinds[:1] not in (["embedding"], ["gemma3_embedding"]) or kinds[-1:] != ["lm_head"]
            or "embedding" in kinds[1:] or "gemma3_embedding" in kinds[1:] or "lm_head" in kinds[:-1]
        ):
            raise ValueError("The graph must start with embedding and end with lm_head")
        return cls(vocab, width, tokenizer, layers, rope_by_layer=rope_by_layer)

    @classmethod
    def from_spec(cls, source, *, checkpoint_config=None, recipe=False):
        lines = [line.partition("#")[0].strip() for line in source.splitlines()]
        lines = [line for line in lines if line]
        if not lines:
            raise ValueError("Expected a model specification")
        config = {}
        if lines[0].split()[0] == "model":
            header = re.fullmatch(r"model vocab=([0-9]+) width=([0-9]+) heads=([0-9]+)", lines.pop(0))
            if header is None:
                raise ValueError("Expected a header like 'model vocab=256 width=128 heads=4'")
            vocab, width, heads = map(int, header.groups())
            if min(vocab, width, heads) < 1 or width % heads:
                raise ValueError("Dimensions must be positive and width must be divisible by heads")
            config.update(vocab=vocab, width=width, heads=heads)
        ops = " ".join(lines).split()
        options = []
        if recipe:
            aliases = {
                "rms_norm": "rmsnorm",
                "rmsnomr": "rmsnorm",
                "layer_norm": "layernorm",
                "attentuon": "attention",
            }
            words, ops = ops, []
            for word in words:
                key, sep, value = word.partition("=")
                if not sep:
                    ops.append(aliases.get(word.lower(), word.lower()))
                    options.append({})
                    continue
                if not ops or ops[-1] in ("tokenizer", "save", "add", "input"):
                    raise ValueError(f"Expected a block before {word!r}")
                settings = options[-1]
                if key in settings or key == "type":
                    raise ValueError(f"Invalid or repeated block setting: {key}")
                try:
                    settings[key] = json.loads(value)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Expected a JSON value in {word!r}") from error
        if ops[:1] == ["tokenizer"]:
            if not recipe:
                config["tokenizer"] = "byte"
            ops = ops[1:]
            options = options[1:]
        if recipe:
            if not ops or ops[0] not in ("embedding", "gemma3_embedding"):
                ops.insert(0, "embedding")
                options.insert(0, {})
            if ops[-1:] != ["lm_head"]:
                ops.append("lm_head")
                options.append({})
        layers = []
        markers = {}
        depth = 0
        for index, op in enumerate(ops):
            if recipe and op == "input" and index > 0 and ops[index - 1] in ("save", "add"):
                continue  # The operand in "save input" or "add input".
            if recipe and op in ("save", "add"):
                if op == "add" and depth == 0:
                    raise ValueError("'add input' requires a matching 'save input' earlier in the recipe")
                markers.setdefault(len(layers), []).append(op)
                depth += 1 if op == "save" else -1
            elif match := re.fullmatch(r"moe:([0-9]+):([0-9]+)", op):
                experts, top_k = map(int, match.groups())
                layers.append({"type": "moe", "experts": experts, "top_k": top_k})
            elif match := re.fullmatch(r"(mlp|swiglu|geglu|geglu_tanh):([0-9]+)", op):
                layers.append({"type": match[1], "inner_width": int(match[2])})
            else:
                names = ("embedding", "rmsnorm", "centered_rmsnorm", "scaleless_rmsnorm",
                         "layernorm", "attention", "gated_attention", "gated_deltanet", "causal_conv1d", "moe", "mlp",
                         "swiglu", "geglu", "geglu_tanh", "lm_head", *sorted(SGLANG_BLOCKS))
                if recipe and op not in names:
                    if op == "tokenizer":
                        raise ValueError("tokenizer must appear at the start of the recipe")
                    matches = get_close_matches(op, names, n=1)
                    hint = f" Did you mean {matches[0]!r}?" if matches else ""
                    raise ValueError(f"Unknown recipe block {op!r}.{hint}")
                layers.append(op)
            if recipe and options[index]:
                layer = layers[-1]
                if isinstance(layer, str):
                    layer = {"type": layer}
                settings = options[index]
                if settings.keys() & layer.keys():
                    raise ValueError(f"Repeated block setting on {op}")
                layers[-1] = layer | settings
        if depth:
            raise ValueError("Each 'save input' requires a matching 'add input'")
        model = cls.from_mapping(dict(config, layers=layers), checkpoint_config=checkpoint_config)
        return replace(model, parallel_attention_mlp=True, residual_markers=markers) if recipe else model


def from_layers(data, metadata=None):
    """Resolve a JSON graph with optional Hugging Face dimensions and residual scopes."""
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON model object")
    if "radium_recipe" in data:
        raise ValueError("Provide only one of layers and radium_recipe")
    if "hidden_size" in data or "text_config" in data:
        if metadata is not None:
            raise ValueError("Choose embedded dimensions or --model-config")
        metadata = data
        data = {"layers": data.get("layers")}
    else:
        data = {k: v for k, v in data.items() if k not in ("architectures", "model_type")}
    entries = data.get("layers")
    if not isinstance(entries, list):
        raise ValueError("layers must be an ordered list")
    layers, markers, depth = [], {}, 0
    for entry in entries:
        if entry in ("save input", "add input"):
            action = entry.split()[0]
            markers.setdefault(len(layers), []).append(action)
            depth += 1 if action == "save" else -1
            if depth < 0:
                raise ValueError("add input requires an earlier save input")
        else:
            layers.append(entry)
    if depth or len(layers) in markers:
        raise ValueError("Close all save input scopes before lm_head")
    config = ModelConfig.from_mapping(dict(data, layers=layers), checkpoint_config=metadata)
    config.residual_markers = markers
    return config
