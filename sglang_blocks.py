"""Lower user-defined Radium graphs to SGLang SRT primitives, without a family lookup."""

import builtins
import json
import keyword
import re
from pathlib import Path
from pprint import pformat
from textwrap import indent


BLOCKS = {}


def block(*names, residual=False):
    def register(lower):
        for name in names:
            BLOCKS[name] = (lower, residual)
        return lower
    return register


class Builder:
    """Emit straight-line calls. Cache slots count attention ops, not recipe lines."""

    def __init__(self, config, metadata, mapping):
        self.config = config
        self.width = config.width
        self.mapping = mapping
        self.keys = set()
        self.weights = {}
        self.imports = set()
        self.init = []
        self.forward = []
        self.metadata = metadata
        self.mla = None
        self.recurrent = None
        self.post_load = []
        self.native_targets = []
        self.cache = None
        self.layer_types = []
        self.window = None
        self.delta = None
        self.expert_layers = 0
        self.context = metadata.get("max_position_embeddings", 4096)
        if type(self.context) is not int or self.context < 1:
            raise ValueError("SGLang requires a positive max_position_embeddings")
        self.model_config = dict(architectures=["RadiumForCausalLM"],
                            vocab_size=config.vocab, hidden_size=config.width,
                            max_position_embeddings=self.context, tie_word_embeddings=False)

    def use(self, module, name):
        self.imports.add(f"from sglang.srt.layers.{module} import {name}")
        return name

    def use_model(self, module, name):
        self.imports.add(f"from sglang.srt.models.{module} import {name}")
        return name

    def recurrent_slot(self, name, settings, kind):
        if self.mla or self.delta or (self.recurrent and self.recurrent != (name, settings)):
            raise ValueError("Recurrent layers must share one SGLang state layout")
        self.recurrent = name, settings
        self.layer_types.append(kind)
        return len(self.layer_types) - 1

    def attention_slot(self, heads, kv, dim, window=None):
        if self.mla:
            raise ValueError("Cannot mix latent and standard KV cache layouts")
        if self.cache and self.cache != (heads, kv, dim):
            raise ValueError(f"KV cache requires heads, kv_heads and head_dim = {self.cache}")
        self.cache = heads, kv, dim
        self.model_config.update(num_attention_heads=heads, num_key_value_heads=kv, head_dim=dim)
        if window:
            if window < 2 or self.window not in (None, window):
                raise ValueError("SGLang requires a single sliding_window of at least 2")
            self.window = window
            self.model_config["sliding_window"] = window
        self.layer_types.append("sliding_attention" if window else "full_attention")
        return len(self.layer_types) - 1

    def module(self, suffix, cls, args, *, prefix=False):
        name = f"block_{self.index}{suffix}"
        if prefix:
            args += f', prefix=add_prefix("{name}", prefix)'
        self.init.append(f"self.{name} = {cls}({args})")
        return "self." + name

    def weight(self, key, target, shape, *, parts=(), expert=None, shard=None):
        key = f"{self.index}.{key}"
        self.keys.add(key)
        source = self.mapping.get(key) if self.mapping is not None else key
        if isinstance(source, list) and parts and len(source) == len(parts):
            entries = [(name, (rows, *shape[1:]), part) for name, (part, rows) in zip(source, parts)]
        elif isinstance(source, str):
            entries = [(source, shape, shard)]
        else:
            raise ValueError(f"missing or invalid weight map entry {key}")
        for name, dims, part in entries:
            if not isinstance(name, str) or not name:
                raise ValueError(f"invalid tensor name for {key}")
            if name in self.weights and self.weights[name][1] != dims:
                raise ValueError(f"incompatible shapes for shared tensor {name}")
            binding = (target.removeprefix("self."), part, expert)
            self.weights.setdefault(name, ([], dims))[0].append(binding)

    def linear(self, label, cls, args, rows, cols, bias, parts=()):
        target = self.module("_" + label, self.use("linear", cls), f"{args}, bias={bias}", prefix=True)
        self.weight(label + ".weight", target + ".weight", (rows, cols), parts=parts)
        if bias:
            self.weight(label + ".bias", target + ".bias", (rows,), parts=parts)
        return target

    def emit(self, index, implicit):
        self.index = index
        name, settings = self.config.layers[index]
        try:
            if name not in BLOCKS:
                raise ValueError("no native block mapping for this operation")
            lower, residual = BLOCKS[name]
            self.forward.append(f"# {index} · {name}")
            if implicit and residual:
                self.forward.append("skip = hidden")
            lower(self, name, settings)
            if implicit and residual:
                self.forward.append("hidden = skip + hidden")
        except ValueError as error:
            raise ValueError(f"SGLang block {index} ({name}): {error}") from error

    def build(self, architectures=None):
        # SRT registers EntryClass.__name__ and looks it up using HF architectures.
        if architectures is not None:
            if (not isinstance(architectures, list) or len(architectures) != 1
                    or not isinstance(architectures[0], str) or not architectures[0].isascii()
                    or not architectures[0].isidentifier() or keyword.iskeyword(architectures[0])):
                raise ValueError("SGLang requires one valid Python class name in architectures")
            self.model_config["architectures"] = architectures
        entry = self.model_config["architectures"][0]
        depth = 0
        for action, indices in self.config.execution_steps():
            if action == "save":
                self.forward.append(f"residual_{depth} = hidden")
                depth += 1
            elif action == "add":
                depth -= 1
                self.forward.append(f"hidden = residual_{depth} + hidden")
            elif action == "parallel":
                self.forward.append("branch = hidden")
                self.emit(indices[0], False)
                self.forward.extend(["left = hidden", "hidden = branch"])
                self.emit(indices[1], False)
                self.forward.append("hidden = branch + (left + hidden)")
            else:
                self.emit(indices[0], action == "layer")
        if not self.cache and not self.recurrent:
            raise ValueError("SGLang requires at least one attention block for its KV cache")
        if self.mapping is not None and self.mapping.keys() != self.keys:
            raise ValueError(f"Unused SGLang weight-map keys: {sorted(self.mapping.keys() - self.keys)[:4]}")
        self.model_config.update(num_hidden_layers=len(self.layer_types), layer_types=self.layer_types)
        if self.delta:
            if self.window:
                raise ValueError("SGLang hybrid DeltaNet requires full attention cache slots")
            interval = self.layer_types.index("full_attention") + 1
            if any((op == "full_attention") != (i % interval == 0)
                   for i, op in enumerate(self.layer_types, 1)):
                raise ValueError("SGLang hybrid cache requires a regular full_attention_interval")
            self.model_config["full_attention_interval"] = interval
        window_method = ""
        if self.window:
            window_method = f"    def get_attention_sliding_window_size(self):\n        return {self.window - 1}\n"

        template = Path(__file__).with_name("layers") / "sglang_blocks.py.in"
        checks = ""
        if self.native_targets:
            checks = f"""        native = {{key for key in params if key.startswith({tuple(self.native_targets)!r})}}
        declared = {{target for bindings, _ in WEIGHTS.values() for target, _, _ in bindings
                    if target.startswith({tuple(self.native_targets)!r})}}
        if native != declared:
            raise ValueError(f"Native parameter mismatch: {{sorted(native ^ declared)[:5]}}")"""
        reserved = {"torch", "nn", "MODEL_CONFIG", "WEIGHTS", "EntryClass", "ForwardBatch",
                    "add_prefix", "get_parallel", "default_weight_loader"}
        if entry in reserved or hasattr(builtins, entry) or any(line.split()[-1] == entry for line in self.imports):
            raise ValueError(f"SGLang architecture name conflicts with an adapter symbol: {entry}")
        parts = {"entry": entry, "checks": checks, "imports": "\n".join(sorted(self.imports)),
                 "init": indent("\n".join(self.init), "        "),
                 "forward": indent("\n".join(self.forward), "        "),
                 "post_load": indent("\n".join(self.post_load), "        "),
                 "window_method": window_method, "config": pformat(self.model_config),
                 "weights": pformat(self.weights)}
        return re.sub(r"@(\w+)@", lambda m: parts[m[1]], template.read_text(encoding="utf-8"))


@block("native")
def native(b, name, s):
    from sglang_catalog import lower_native
    lower_native(b, s)


@block("lfm2_short_conv", residual=True)
def short_conv(b, name, s):
    slot = b.recurrent_slot(name, s, "conv")
    kernel, bias = s["kernel_size"], s["bias"]
    fields = dict(hidden_size=b.width, conv_L_cache=kernel, conv_bias=bias)
    b.model_config.update(fields)
    b.imports.add("from types import SimpleNamespace")
    cls = b.use_model("lfm2", "Lfm2ShortConv")
    target = b.module("", cls, f"SimpleNamespace(**{fields!r}), layer_idx={slot}", prefix=True)
    for part, out, inp in (("in_proj", 3*b.width, b.width), ("out_proj", b.width, b.width)):
        b.weight(part + ".weight", f"{target}.{part}.weight", (out, inp))
        if bias:
            b.weight(part + ".bias", f"{target}.{part}.bias", (out,))
    # Lfm2ForCausalLM squeezes the checkpoint's singleton input channel.
    b.weight("conv.weight", target + ".conv_weight", (b.width, 1, kernel), shard=("squeeze", 1))
    if bias:
        b.weight("conv.bias", target + ".conv_bias", (b.width,))
    b.forward.append(f"hidden = {target}(hidden, forward_batch)")


@block("mamba1", "falcon_mamba", "mamba2", residual=True)
def mamba(b, name, s):
    """Use the complete upstream pre-norm decoder layer and its state backend."""
    slot = b.recurrent_slot(name, s, "mamba")
    n, k, state = s["inner_width"], s["kernel_size"], s["state_size"]
    fields = dict(hidden_size=b.width, intermediate_size=n, state_size=state, conv_kernel=k,
                  use_bias=s["bias"], use_conv_bias=s["conv_bias"], layer_norm_epsilon=s["eps"], hidden_act="silu")
    args = ""
    if name == "mamba2":
        cls = b.use_model("mamba2", "Mamba2DecoderLayer")
        d, groups = s["head_dim"], s["groups"]
        if n % d or (n // d) % groups:
            raise ValueError("Mamba2 needs inner_width divisible by head_dim and head count divisible by groups")
        heads = n // d
        fields.update(num_heads=heads, head_dim=d, n_groups=groups, rms_norm=True)
        conv = n + 2*groups*state
        projection = n + conv + heads
        params = {"A_log": (heads,), "D": (heads,), "dt_bias": (heads,), "norm.weight": (n,)}
    else:
        cls = b.use_model("falcon_mamba", "FalconMambaDecoderLayer")
        rank = s["time_step_rank"]
        fields.update(time_step_rank=rank, mixer_rms_eps=s["eps"])
        args = f", use_bc_dt_rms={name == 'falcon_mamba'}"
        conv, projection = n, 2*n
        params = {"A_log": (n, state), "D": (n,), "x_proj.weight": (rank + 2*state, n),
                  "dt_proj.weight": (n, rank), "dt_proj.bias": (n,)}
    b.model_config.update(fields)
    b.imports.add("from types import SimpleNamespace")
    target = b.module("", cls, f"SimpleNamespace(**MODEL_CONFIG), layer_id={slot}{args}", prefix=True)
    b.weight("norm.weight", target + ".norm.weight", (b.width,))
    params.update({"in_proj.weight": (projection, b.width), "conv1d.weight": (conv, 1, k),
                   "out_proj.weight": (b.width, n)})
    if s["conv_bias"]:
        params["conv1d.bias"] = (conv,)
    if s["bias"]:
        params.update({"in_proj.bias": (projection,), "out_proj.bias": (b.width,)})
    for key, shape in params.items():
        dest = "A" if key == "A_log" and name == "mamba2" else key
        b.weight("mixer." + key, target + ".mixer." + dest, shape)
    # Both decoder layers return (update, original residual). Radium handles the skip.
    b.forward.append(f"hidden, _ = {target}(hidden, forward_batch)")


@block("deepseek_mla", residual=True)
def mla(b, name, s):
    """Unquantized DeepSeek V2/V3 MLA. SRT owns both MHA and absorbed MLA execution."""
    h, q, kv = s["heads"], s["q_lora_rank"], s["kv_lora_rank"]
    nope, rope, v = s["qk_nope_head_dim"], s["qk_rope_head_dim"], s["v_head_dim"]
    if rope % 2:
        raise ValueError("MLA rotary head dimension must be even")
    if b.layer_types and b.mla != s:
        raise ValueError("All MLA layers must share a single latent cache layout")
    if b.metadata.get("index_topk") or b.metadata.get("rope_scaling") or (
            b.metadata.get("rope_parameters") or {}).get("rope_type", "default") != "default":
        raise ValueError("Custom MLA requires default RoPE and no sparse indexer")
    slot = len(b.layer_types)
    b.layer_types.append("full_attention")
    b.mla = s
    b.cache = (h, 1, nope+rope)
    fields = dict(hidden_size=b.width, num_attention_heads=h, num_key_value_heads=1,
                  head_dim=nope+rope, qk_nope_head_dim=nope, qk_rope_head_dim=rope, v_head_dim=v,
                  kv_lora_rank=kv, q_lora_rank=q, rms_norm_eps=s["eps"], rope_theta=s["rope_theta"])
    b.model_config.update(fields)
    cls = b.use_model("deepseek_v2", "DeepseekV2AttentionMLA")
    b.imports.add("from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context")
    b.imports.add("from sglang.srt.utils import BumpAllocator")
    b.imports.add("from types import SimpleNamespace")
    if not slot:
        b.init.append(f"get_attn_tp_context().init_context({q}, False)")
        b.forward.append("allocator = BumpAllocator(buffer_size=MODEL_CONFIG['num_hidden_layers'] * "
                         "(4 if forward_batch.can_run_tbo else 2), dtype=torch.float32, device=positions.device)")
    target = b.module("", cls, f"config=SimpleNamespace(**MODEL_CONFIG), hidden_size={b.width}, num_heads={h}, "
                      f"qk_nope_head_dim={nope}, qk_rope_head_dim={rope}, v_head_dim={v}, q_lora_rank={q}, "
                      f"kv_lora_rank={kv}, rope_theta={s['rope_theta']}, max_position_embeddings={b.context}, "
                      f"layer_id={slot}", prefix=True)
    if q is None:
        b.weight("q_proj.weight", target + ".q_proj.weight", (h*(nope+rope), b.width))
        b.weight("kv_a_proj_with_mqa.weight", target + ".kv_a_proj_with_mqa.weight", (kv+rope, b.width))
    else:
        fused = target + ".fused_qkv_a_proj_with_mqa.weight"
        b.weight("q_a_proj.weight", fused, (q, b.width), shard=("rows", 0))
        b.weight("kv_a_proj_with_mqa.weight", fused, (kv+rope, b.width), shard=("rows", q))
        b.weight("q_a_layernorm.weight", target + ".q_a_layernorm.weight", (q,))
        b.weight("q_b_proj.weight", target + ".q_b_proj.weight", (h*(nope+rope), q))
    b.weight("kv_a_layernorm.weight", target + ".kv_a_layernorm.weight", (kv,))
    b.weight("kv_b_proj.weight", target + ".kv_b_proj.weight", (h*(nope+v), kv))
    b.weight("o_proj.weight", target + ".o_proj.weight", (b.width, h*v))
    # Unquantized single-device layout in deepseek_common/deepseek_weight_loader.py.
    b.post_load.extend([
        f"kc, vc = {target}.kv_b_proj.weight.detach().unflatten(0, ({h}, {nope+v})).split(({nope}, {v}), dim=1)",
        f"{target}.w_kc = kc.transpose(1, 2).contiguous().transpose(1, 2)",
        f"{target}.w_vc = vc.contiguous().transpose(1, 2)",
    ])
    b.forward.extend([
        "ctx = get_attn_tp_context()",
        f"ctx.set_attn_inputs(AttentionInputs(hidden, forward_batch, {target}.prepare_qkv_latent))",
        "try:",
        f"    with {target}.maybe_use_decode_attn_tp(forward_batch):",
        f"        hidden = {target}(positions, hidden, forward_batch, allocator)",
        "finally:",
        "    ctx.clear_attn_inputs()",
    ])


@block("embedding", "gemma3_embedding")
def embedding(b, name, s):
    if name == "gemma3_embedding":
        cls = b.use_model("gemma3_causal", "Gemma3TextScaledWordEmbedding")
        embed = b.module("", cls, f"{b.config.vocab}, {b.width}, padding_idx=None, embed_scale={b.width}**0.5")
    else:
        cls = b.use("vocab_parallel_embedding", "VocabParallelEmbedding")
        embed = b.module("", cls, f"{b.config.vocab}, {b.width}", prefix=True)
    b.weight("weight", embed + ".weight", (b.config.vocab, b.width))
    b.forward.append(f"hidden = {embed}(input_ids) if input_embeds is None else input_embeds")


@block("rmsnorm", "centered_rmsnorm", "scaleless_rmsnorm", "layernorm", "gemma3_rmsnorm", "gemma4_rmsnorm")
def norm(b, name, s):
    cls = {"centered_rmsnorm": "GemmaRMSNorm", "layernorm": "LayerNorm",
           "gemma3_rmsnorm": "Gemma3RMSNorm", "gemma4_rmsnorm": "Gemma4RMSNorm"}.get(name, "RMSNorm")
    eps = s["eps"] if s["eps"] is not None else "torch.finfo(torch.get_default_dtype()).eps"
    extra = ", has_weight=False" if name == "scaleless_rmsnorm" else ""
    target = b.module("", b.use("layernorm", cls), f"{b.width}, eps={eps}{extra}")
    if name != "scaleless_rmsnorm":
        b.weight("weight", target + ".weight", (b.width,))
    if name == "layernorm":
        b.weight("bias", target + ".bias", (b.width,))
    b.forward.append(f"hidden = {target}(hidden)")


@block("swiglu", "geglu", "geglu_tanh", residual=True)
def gated_ffn(b, name, s):
    n = s["inner_width"]
    up = b.linear("gate_and_value", "MergedColumnParallelLinear", f"{b.width}, [{n}, {n}]",
                  2*n, b.width, s["bias"], ((0, n), (1, n)))
    cls = "SiluAndMul" if name == "swiglu" else "GeluAndMul"
    args = "" if name == "swiglu" else ('approximate="tanh"' if name == "geglu_tanh" else 'approximate="none"')
    activation = b.module("_act", b.use("activation", cls), args)
    down = b.linear("output", "RowParallelLinear", f"{n}, {b.width}", b.width, n, s["bias"])
    b.forward.extend([f"gate_up, _ = {up}(hidden)", f"hidden, _ = {down}({activation}(gate_up))"])


@block("gemma3_mlp", "deepseek_mlp", residual=True)
def adapter_mlp(b, name, s):
    n = s["inner_width"]
    if name == "gemma3_mlp":
        cls, act = b.use_model("gemma3_causal", "Gemma3MLP"), "gelu_pytorch_tanh"
    else:
        cls, act = b.use_model("deepseek_v2", "DeepseekV2MLP"), "silu"
    target = b.module("", cls, f"{b.width}, {n}, {act!r}", prefix=True)
    b.weight("gate_and_value.weight", target + ".gate_up_proj.weight", (2*n, b.width), parts=((0, n), (1, n)))
    b.weight("output.weight", target + ".down_proj.weight", (b.width, n))
    b.forward.append(f"hidden = {target}(hidden)")


@block("mlp", "relu2_mlp", residual=True)
def mlp(b, name, s):
    activation = "relu2" if name == "relu2_mlp" else {
        "gelu": "gelu", "gelu_new": "gelu_pytorch_tanh"
    }.get(s["activation"])
    if not activation:
        raise ValueError("native dense MLP requires activation=\"gelu\" or \"gelu_new\"")
    n = s["inner_width"]
    up = b.linear("up", "ColumnParallelLinear", f"{b.width}, {n}", n, b.width, s.get("bias", False))
    act = b.module("_act", b.use("activation", "get_act_fn"), repr(activation))
    down = b.linear("down", "RowParallelLinear", f"{n}, {b.width}", b.width, n, s.get("bias", False))
    b.forward.extend([f"up, _ = {up}(hidden)", f"hidden, _ = {down}({act}(up))"])


@block("mixtral_attention", residual=True)
def mixtral_attention(b, name, s):
    h, kv = s["heads"], s["kv_heads"]
    if b.width % h or (b.width // h) % 2 or int(s["rope_theta"]) != s["rope_theta"]:
        raise ValueError("MixtralAttention requires even head width and integer rope_theta")
    d = b.width // h
    slot = b.attention_slot(h, kv, d)
    cls = b.use_model("mixtral", "MixtralAttention")
    target = b.module("", cls, f"{b.width}, {h}, {kv}, layer_id={slot}, max_position={b.context}, "
                              f"rope_theta={s['rope_theta']}", prefix=True)
    b.weight("qkv.weight", target + ".qkv_proj.weight", (b.width+2*kv*d, b.width),
             parts=(("q", b.width), ("k", kv*d), ("v", kv*d)))
    b.weight("output.weight", target + ".o_proj.weight", (b.width, b.width))
    b.forward.append(f"hidden = {target}(positions, hidden, forward_batch)")


@block("attention", residual=True)
def attention(b, name, s):
    h, kv, d = s["heads"], s["kv_heads"], s["head_dim"]
    slot = b.attention_slot(h, kv, d, s["sliding_window"])
    q, k = h*d, kv*d
    # SGLang Qwen3_5AttentionDecoderLayer interleaves Q and gate per head.
    q_heads = 2*h if s["packed_gate"] else h
    rows = q_heads*d
    proj = b.linear("qkv", "QKVParallelLinear", f"{b.width}, {d}, {q_heads}, {kv}", rows+2*k, b.width,
                    s.get("qkv_bias", s["bias"]), (("q", rows), ("k", k), ("v", k)))
    b.forward.extend([f"qkv, _ = {proj}(hidden)", f"q, k, v = qkv.split(({rows}, {k}, {k}), dim=-1)"])
    if s["packed_gate"]:
        b.forward.extend([f"q, gate = q.reshape(q.shape[0], {h}, {2*d}).chunk(2, dim=-1)",
                          f"q = q.reshape(q.shape[0], {q})"])
    elif s["gated"]:
        gate = b.linear("gate", "ColumnParallelLinear", f"{b.width}, {q}", q, b.width, False)
        b.forward.append(f"gate, _ = {gate}(hidden)")
    if s["qk_norm"]:
        centered = s["centered_qk_norm"]
        for prefix in ("q", "k"):
            norm_name = "GemmaRMSNorm" if centered else "RMSNorm"
            cls = b.use("layernorm", "Gemma3RMSNorm" if s.get("gemma3_qk_norm") else norm_name)
            learned = centered or s["learned_qk_norm"] or s.get("gemma3_qk_norm")
            extra = "" if learned else ", has_weight=False"
            target = b.module(f"_{prefix}_norm", cls, f"{d}, eps={s['qk_norm_eps']}{extra}")
            if learned:
                b.weight(prefix + "_norm.weight", target + ".weight", (d,))
            b.forward.append(f"{prefix} = {target}({prefix}.reshape(-1, {d})).view_as({prefix})")
    if s.get("rotary_frequencies"):
        params = b.config.rope_by_layer.get(b.index)
        if not params:
            raise ValueError("missing source RoPE parameters")
        mode = params.get("rope_type", params.get("type", "default"))
        if s.get("rotary_axes") and mode != "default":
            raise ValueError("SGLang M-RoPE requires default scaling")
        scaling = dict(params, rope_type=mode) if mode != "default" or s.get("rotary_axes") else None
        rope = b.module("_rope", b.use("rotary_embedding", "get_rope"),
                        f"{d}, rotary_dim={2*len(s['rotary_frequencies'])}, max_position={b.context}, "
                        f"base={params['rope_theta']}, is_neox_style={not s['rotary_interleaved']}, rope_scaling={scaling!r}")
        b.forward.append(f"q, k = {rope}(positions, q, k)")
    options = ""
    if s["sliding_window"]:
        # SRT counts tokens to the left, excluding the current token.
        options += f", sliding_window_size={s['sliding_window'] - 1}"
    if "logit_cap" in s:
        options += f", logit_cap={s['logit_cap']}"
    attn = b.module("_attn", b.use("radix_attention", "RadixAttention"),
                    f"{h}, {d}, {s['query_scale'] * d**-0.5}, num_kv_heads={kv}, layer_id={slot}{options}", prefix=True)
    out = b.linear("output", "RowParallelLinear", f"{q}, {b.width}", b.width, q, s["bias"])
    b.forward.append(f"context = {attn}(q, k, v, forward_batch)")
    if s["gated"]:
        b.imports.add("from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul")
        b.forward.append("context = fused_sigmoid_mul(context, gate, inplace=True)")
    b.forward.append(f"hidden, _ = {out}(context)")


@block("gated_deltanet", residual=True)
def gated_deltanet(b, name, s):
    """Qwen3.5's complete mixer owns convolution, recurrent state and gating."""
    if b.recurrent or b.mla:
        raise ValueError("Cannot mix DeltaNet with another recurrent or latent cache")
    if b.delta and b.delta != s:
        raise ValueError("SGLang DeltaNet cache requires matching mixer dimensions and epsilon")
    b.delta = s
    kh, vh = s["key_heads"], s["value_heads"]
    k, v = kh * s["key_dim"], vh * s["value_dim"]
    conv = 2*k + v
    slot = len(b.layer_types)
    b.layer_types.append("linear_attention")
    fields = dict(linear_num_key_heads=kh, linear_num_value_heads=vh, linear_key_head_dim=s["key_dim"],
                  linear_value_head_dim=s["value_dim"], linear_conv_kernel_dim=s["kernel_size"],
                  rms_norm_eps=s["eps"], hidden_act="silu", output_gate_type=None)
    b.model_config.update(fields)
    fields.update(hidden_size=b.width, model_type="qwen3_5_text",
                  linear_num_key_heads_cpu=kh, linear_num_value_heads_cpu=vh)
    b.imports.add("from types import SimpleNamespace")
    cls = b.use_model("qwen3_5", "Qwen3_5GatedDeltaNet")
    target = b.module("", cls, f"SimpleNamespace(**{fields!r}), layer_id={slot}", prefix=True)
    # Follow Qwen3_5ForCausalLM.load_weights, including the tuple shard ID for QKV.
    for key, dest, size, shard in (
        ("in_proj_qkv", "in_proj_qkvz", conv, (0, 1, 2)), ("in_proj_z", "in_proj_qkvz", v, 3),
        ("in_proj_b", "in_proj_ba", vh, 0), ("in_proj_a", "in_proj_ba", vh, 1),
    ):
        b.weight(key + ".weight", target + "." + dest + ".weight", (size, b.width), shard=shard)
    b.weight("conv1d.conv.weight", target + ".conv1d.weight", (conv, 1, s["kernel_size"]))
    for field in ("dt_bias", "A_log"):
        b.weight(field, target + "." + field, (vh,))
    b.weight("norm.weight", target + ".norm.weight", (s["value_dim"],))
    b.weight("out_proj.weight", target + ".out_proj.weight", (b.width, v))
    b.forward.append(f"hidden = {target}(hidden, forward_batch)")


@block("mixtral_moe", "qwen3_moe", residual=True)
def gated_experts(b, name, s):
    n, k, inner = s["experts"], s["top_k"], s["inner_width"]
    slot = b.expert_layers
    b.expert_layers += 1
    if name == "mixtral_moe":
        cls = b.use_model("mixtral", "MixtralMoE")
        target = b.module("", cls, f"{n}, {k}, {b.width}, {inner}, layer_id={slot}", prefix=True)
        b.forward.append(f"hidden = {target}(hidden)")
        names = ("w1", "w2", "w3")
    else:
        cls = b.use_model("qwen3_moe", "Qwen3MoeSparseMoeBlock")
        b.imports.add("from types import SimpleNamespace")
        args = dict(hidden_size=b.width, num_experts=n, num_experts_per_tok=k,
                    moe_intermediate_size=inner, norm_topk_prob=s["norm_topk_prob"])
        target = b.module("", cls, f"layer_id={slot}, config=SimpleNamespace(**{args!r})", prefix=True)
        b.forward.append(f"hidden = {target}(hidden, forward_batch)")
        names = ("gate_proj", "down_proj", "up_proj")
    b.weight("gate.weight", target + ".gate.weight", (n, b.width))
    # FusedMoE.make_expert_params_mapping packs the gate and up shards together.
    for i in range(n):
        for shard, projection in zip(("w1", "w2", "w3"), names):
            suffix = "w2_weight" if shard == "w2" else "w13_weight"
            shape = (b.width, inner) if shard == "w2" else (inner, b.width)
            b.weight(f"experts.{i}.{projection}.weight", target + ".experts." + suffix,
                     shape, shard=shard, expert=i)


@block("moe", residual=True)
def moe(b, name, s):
    if s["expert_bias"]:
        raise ValueError("native ungated FusedMoE requires expert_bias=false")
    n, k, inner = s["experts"], s["top_k"], s["inner_width"]
    router = b.linear("router", "ReplicatedLinear", f"{b.width}, {n}", n, b.width, s["router_bias"])
    top = b.module("_topk", b.use("moe.topk", "TopK"),
                   f"top_k={k}, layer_id={b.expert_layers}, renormalize=True")
    experts = b.module("_experts", b.use("moe.fused_moe_triton", "FusedMoE"),
                       f"num_experts={n}, hidden_size={b.width}, intermediate_size={inner}, "
                       f"top_k={k}, layer_id={b.expert_layers}, is_gated=False, inplace=False", prefix=True)
    b.expert_layers += 1
    b.init.append(f"{top}.bind_runner_backend({experts}.runner_backend)")
    for i in range(n):
        b.weight(f"experts.{i}.0.weight", experts + ".w13_weight", (inner, b.width), expert=i, shard="w1")
        b.weight(f"experts.{i}.2.weight", experts + ".w2_weight", (b.width, inner), expert=i, shard="w2")
    b.forward.extend([f"scores, _ = {router}(hidden)", f"routing = {top}(hidden, scores)",
                      f"hidden = {experts}(hidden, routing)"])


@block("lm_head")
def head(b, name, s):
    if s["bias"]:
        raise ValueError("ParallelLMHead does not support this output bias")
    b.model_config["final_logit_softcapping"] = s["softcap"]
    b.use("logits_processor", "LogitsProcessor")
    key = f"{b.index}.weight"
    if b.mapping and b.mapping.get(key) == b.mapping["0.weight"]:
        b.model_config["tie_word_embeddings"] = True
        b.init.append("self.lm_head = self.block_0")
        b.keys.add(key)
    else:
        b.use("vocab_parallel_embedding", "ParallelLMHead")
        b.init.append(f'self.lm_head = ParallelLMHead({b.config.vocab}, {b.width}, prefix=add_prefix("lm_head", prefix))')
        b.weight("weight", "lm_head.weight", (b.config.vocab, b.width))
    b.init.append(f"self.logits_processor = LogitsProcessor(config, logit_scale={s['output_multiplier']})")
    b.forward.append("return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)")


def check_checkpoint_keys(keys, required, exact):
    keys = set(keys)
    required = set(required)
    missing = required - keys
    extra = keys - required if exact else set()
    if missing or extra:
        raise ValueError(
            f"Checkpoint tensor names do not match. Missing: {sorted(missing)[:5]}. "
            f"Unexpected: {sorted(extra)[:5]}. Supply --weight-map for different tensor names."
        )


def validate_weights(checkpoint, weights, *, exact):
    """Check safetensors metadata without materializing any model tensors."""
    from safetensors import SafetensorError, safe_open
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict):
            raise ValueError("Invalid safetensors index")
        check_checkpoint_keys(mapping, weights, exact)
        shards = {}
        for key in weights:
            file = mapping[key]
            if not isinstance(file, str) or Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"Invalid checkpoint shard for {key}")
            shards.setdefault(file, set()).add(key)
    else:
        shards = {"model.safetensors": set(weights)}
    for file, keys in shards.items():
        try:
            with safe_open(str(checkpoint / file), framework="np") as tensors:
                check_checkpoint_keys(tensors.keys(), keys, exact and not index.is_file())
                for key in sorted(keys):
                    tensor = tensors.get_slice(key)
                    shape = tuple(tensor.get_shape())
                    expected = weights[key][1]
                    if shape != expected or tensor.get_dtype() not in ("F32", "BF16", "F16"):
                        raise ValueError(f"SGLang weight {key}: expected floating-point {expected}, got {tensor.get_dtype()} {shape}")
        except SafetensorError as exc:
            raise ValueError(f"Invalid SGLang weights in {file}: {exc}") from exc
