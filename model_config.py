"""Validate model settings and resolve layer defaults before graph construction."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from difflib import get_close_matches


@dataclass
class ModelConfig:
    vocab: int
    width: int
    tokenizer: str | None
    layers: list[tuple[str, dict]]
    parallel_attention_mlp: bool = False

    def layer_groups(self):
        """Group adjacent attention and feed-forward layers without overlapping pairs."""
        feed_forward = {"mlp", "swiglu", "geglu", "geglu_tanh"}
        index = 0
        while index < len(self.layers):
            kind = self.layers[index][0]
            following = self.layers[index + 1][0] if index + 1 < len(self.layers) else None
            if self.parallel_attention_mlp and (
                (kind == "attention" and following in feed_forward)
                or (kind in feed_forward and following == "attention")
            ):
                yield (index, index + 1)
                index += 2
            else:
                yield (index,)
                index += 1

    @classmethod
    def from_mapping(cls, config, *, checkpoint_config=None):
        if not isinstance(config, dict) or config.keys() - {"vocab", "width", "heads", "tokenizer", "layers"}:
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
            "lm_head": {"bias": False},
            "attention": {"heads": heads, "kv_heads": None, "head_dim": None, "bias": False},
            "rmsnorm": {"eps": metadata.get("rms_norm_eps")},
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
        if metadata:
            defaults["moe"].update(
                experts=metadata.get("n_routed_experts", metadata.get("num_local_experts", metadata.get("num_experts"))),
                top_k=metadata.get("num_experts_per_tok"),
                inner_width=metadata.get("moe_intermediate_size", metadata.get("intermediate_size")),
            )

        entries = config.get("layers")
        if not isinstance(entries, list):
            raise ValueError("layers must be an ordered list")
        layers = []
        for index, entry in enumerate(entries):
            entry = {"type": entry} if isinstance(entry, str) else entry
            kind = entry.get("type") if isinstance(entry, dict) else None
            if not isinstance(kind, str) or kind not in defaults:
                raise ValueError(f"Unsupported block at layer {index + 1}: {kind}")
            overrides = {key: value for key, value in entry.items() if key != "type"}
            unknown = overrides.keys() - defaults[kind].keys()
            if unknown:
                raise ValueError(f"Unknown settings for {kind}: {', '.join(sorted(unknown))}")
            settings = defaults[kind] | overrides
            if metadata and kind in feed_forward:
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
                if name == "eps":
                    if kind == "rmsnorm" and value is None:
                        continue
                    valid = type(value) in (int, float) and 0 < value < math.inf
                elif name.endswith("bias"):
                    valid = type(value) is bool
                elif name == "activation":
                    valid = value in ("silu", "gelu", "gelu_new", "relu")
                else:
                    valid = type(value) is int and value > 0
                if not valid:
                    raise ValueError(f"Invalid {kind}.{name}: {value!r}")
            if kind == "attention" and settings["heads"] % settings["kv_heads"]:
                raise ValueError("Query heads must be divisible by key/value heads")
            if kind == "moe" and settings["top_k"] > settings["experts"]:
                raise ValueError("MoE requires 1 <= top_k <= experts")
            layers.append((kind, settings))

        kinds = [kind for kind, _ in layers]
        if tokenizer == "byte":
            if kinds[:1] != ["embedding"]:
                layers.insert(0, ("embedding", defaults["embedding"]))
            if kinds[-1:] != ["lm_head"]:
                layers.append(("lm_head", defaults["lm_head"]))
        kinds = [kind for kind, _ in layers]
        if (
            kinds[:1] != ["embedding"] or kinds[-1:] != ["lm_head"]
            or "embedding" in kinds[1:] or "lm_head" in kinds[:-1]
        ):
            raise ValueError("The graph must start with embedding and end with lm_head")
        return cls(vocab, width, tokenizer, layers)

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
        if recipe:
            aliases = {
                "rms_norm": "rmsnorm",
                "rmsnomr": "rmsnorm",
                "layer_norm": "layernorm",
                "attentuon": "attention",
            }
            ops = [aliases.get(op.lower(), op.lower()) for op in ops]
        if ops[:1] == ["tokenizer"]:
            if not recipe:
                config["tokenizer"] = "byte"
            ops = ops[1:]
        if recipe:
            if not ops or ops[:1] != ["embedding"]:
                ops.insert(0, "embedding")
            if ops[-1:] != ["lm_head"]:
                ops.append("lm_head")
        layers = []
        for op in ops:
            if match := re.fullmatch(r"moe:([0-9]+):([0-9]+)", op):
                experts, top_k = map(int, match.groups())
                layers.append({"type": "moe", "experts": experts, "top_k": top_k})
            elif match := re.fullmatch(r"(mlp|swiglu|geglu|geglu_tanh):([0-9]+)", op):
                layers.append({"type": match[1], "inner_width": int(match[2])})
            else:
                names = ("embedding", "rmsnorm", "layernorm", "attention", "moe", "mlp",
                         "swiglu", "geglu", "geglu_tanh", "lm_head")
                if recipe and op not in names:
                    if op == "tokenizer":
                        raise ValueError("tokenizer must appear at the start of the recipe")
                    matches = get_close_matches(op, names, n=1)
                    hint = f" Did you mean {matches[0]!r}?" if matches else ""
                    raise ValueError(f"Unknown recipe block {op!r}.{hint}")
                layers.append(op)
        model = cls.from_mapping(dict(config, layers=layers), checkpoint_config=checkpoint_config)
        return replace(model, parallel_attention_mlp=True) if recipe else model
