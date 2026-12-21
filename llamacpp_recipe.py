"""Compile Radium operations to a new llama.cpp model, loader and graph."""
import hashlib
import json
import math
from textwrap import indent

from model_config import RESIDUAL_BLOCKS

GATES = {"swiglu": "SILU", "geglu": "GELU_ERF", "geglu_tanh": "GELU"}
DENSE = {"silu": "SILU", "gelu": "GELU_ERF", "gelu_new": "GELU", "relu": "RELU"}
NORMS = {"rmsnorm", "layernorm", "centered_rmsnorm", "scaleless_rmsnorm"}
BLOCKS = ("embedding", *sorted(NORMS), "attention", "gated_attention", *GATES, "mlp", "moe", "lm_head")
TENSOR_NAMES = {"ATTN_OUT": "attn_output"}


def literal(value):
    if not 1.18e-38 <= value <= 3.4e38:
        raise ValueError(f"Value outside the llama.cpp float range: {value}")
    return f"{float(value)!r}f"


class Program:
    """Each attention owns a KV slot. The number and order of other ops is independent."""

    def __init__(self, config):
        self.config = config
        self.width = config.width
        self.steps = list(config.execution_steps())
        self.attn = [s for k, s in config.layers if k == "attention"]
        self.moe = [s for k, s in config.layers if k == "moe"]
        self.validate()
        self.slot = 0
        self.fields = []
        self.loader = []
        self.body = []
        self.tensors = {}
        self.lower()
        first = self.attn[0]
        self.metadata = {
            "block_count": len(self.attn), "embedding_length": self.width,
            "attention.head_count": first["heads"], "attention.head_count_kv": first["kv_heads"],
            "attention.key_length": first["head_dim"], "attention.value_length": first["head_dim"],
            "feed_forward_length": max((s.get("inner_width", 0) for _, s in config.layers), default=0),
        }
        if self.moe:
            self.metadata.update(expert_count=self.moe[0]["experts"], expert_used_count=self.moe[0]["top_k"])
        # Identity follows the resolved graph, including edges and tensor shapes.
        signature = json.dumps([self.metadata, self.tensors, self.body], sort_keys=True).encode()
        self.arch = "radium-" + hashlib.sha256(signature).hexdigest()[:16]
        self.symbol = self.arch.replace("-", "_")

    def validate(self):
        for i, (kind, settings) in enumerate(self.config.layers):
            if kind not in BLOCKS:
                raise ValueError(f"Unsupported llama.cpp recipe block at layer {i}: {kind}")
            if any(type(n) is int and n > 2**31 - 1 for n in settings.values()):
                raise ValueError(f"Layer {i} exceeds llama.cpp dimension limits")
        if self.config.tokenizer or max(self.width, self.config.vocab) > 2**31 - 1:
            raise ValueError("Expected a text decoder with GGUF tokenizer and 32-bit dimensions")
        if not 1 <= len(self.attn) <= 512:
            raise ValueError("A llama.cpp decoder requires 1 to 512 attention cache slots")
        if self.steps[0] != ("layer", (0,)) or self.steps[-1] != ("layer", (len(self.config.layers)-1,)):
            raise ValueError("Keep embedding and lm_head outside residual scopes")
        for attn in self.attn:
            for name in ("sliding_window", "rotary_axes", "logit_cap", "gemma3_qk_norm", "packed_gate"):
                if attn.get(name):
                    raise ValueError(f"Unsupported llama.cpp recipe attention setting: {name}")
            if any(attn[key] != self.attn[0][key] for key in ("heads", "kv_heads", "head_dim")):
                raise ValueError("All attention blocks must share heads, kv_heads and head_dim for the KV cache")
        for moe in self.moe:
            if not 2 <= moe["experts"] <= 1024 or any(moe[k] != self.moe[0][k] for k in ("experts", "top_k")):
                raise ValueError("MoE blocks require 2 to 1024 experts and shared experts and top_k")

    def tensor(self, role, shape, param, *, bias=False, field=None, constant=None, rows=None):
        """Emit both sides of one tensor binding, in GGML dimension order."""
        suffix = "bias" if bias else "weight"
        name = TENSOR_NAMES.get(role, role.lower())
        args = f'LLM_TENSOR_{role}, "{suffix}"'
        if role not in ("TOKEN_EMBD", "OUTPUT"):
            # xid disambiguates multiple FFNs or norms within one KV slot.
            args += f", {self.slot}, {self.index}"
            if role != "ROPE_FREQS":
                name = f"blk.{self.slot}.{name}"
            name += f".op{self.index}"
        name += "." + suffix
        if name in self.tensors:
            raise ValueError(f"Duplicate llama.cpp tensor {name}")
        binding = {"shape": list(shape)}
        if constant is not None:
            binding["values"] = constant
        else:
            keys = param if isinstance(param, list) else [param]
            binding["parameters"] = [f"{self.index}.{key}" for key in keys]
        if rows is not None:
            binding["rows"] = rows
        self.tensors[name] = binding
        if field is None:
            field = f"op{self.index}_{role.lower()}_{suffix}"
            self.fields.append(f"ggml_tensor * {field} = nullptr;")
        dims = ", ".join(map(str, shape))
        self.loader.append(f"{field} = create_tensor(names({args}), {{{dims}}}, 0);")
        return "net." + field

    def norm(self, kind, s):
        eps = literal(s.get("eps") or 1.1920928955078125e-7)
        op = "ggml_norm" if kind == "layernorm" else "ggml_rms_norm"
        self.emit(f"cur = {op}(ctx0, cur, {eps});")
        if kind == "scaleless_rmsnorm":
            return
        weight = self.tensor("ATTN_NORM", (self.width,), "weight")
        if kind == "centered_rmsnorm":
            weight = f"ggml_scale_bias(ctx0, {weight}, 1.0f, 1.0f)"
        self.emit(f"cur = ggml_mul(ctx0, cur, {weight});")
        if kind == "layernorm":
            bias = self.tensor("ATTN_NORM", (self.width,), "bias", bias=True)
            self.emit(f"cur = ggml_add(ctx0, cur, {bias});")

    def attention(self, s):
        il = self.slot
        d, heads, kv = s["head_dim"], s["heads"], s["kv_heads"]
        q, qkv = heads * d, (heads + 2 * kv) * d
        layer = f"layers[{il}]"
        self.tensor("ATTN_QKV", (self.width, qkv), "qkv.weight", field=layer + ".wqkv")
        if s.get("qkv_bias", s["bias"]):
            self.tensor("ATTN_QKV", (qkv,), "qkv.bias", bias=True, field=layer + ".wqkv_b")
        out = self.tensor("ATTN_OUT", (q, self.width), "output.weight", field=layer + ".wo")
        bias = self.tensor("ATTN_OUT", (self.width,), "output.bias", bias=True) if s["bias"] else "nullptr"
        self.emit(f"res->t_layer_inp[{il}] = cur;")
        self.emit(f"auto [Q, K, V] = build_qkv(net.{layer}, cur, {d}, {heads}, {kv}, {il});")
        if s["qk_norm"]:
            for part in ("Q", "K"):
                self.emit(f'{part} = ggml_rms_norm(ctx0, {part}, {literal(s["qk_norm_eps"])});')
                if s["learned_qk_norm"] or s["centered_qk_norm"]:
                    w = self.tensor(f"ATTN_{part}_NORM", (d,), f"{part.lower()}_norm.weight")
                    if s["centered_qk_norm"]:
                        w = f"ggml_scale_bias(ctx0, {w}, 1.0f, 1.0f)"
                    self.emit(f"{part} = ggml_mul(ctx0, {part}, {w});")
        if s["query_scale"] != 1:
            self.emit(f'Q = ggml_scale(ctx0, Q, {literal(s["query_scale"])});')
        if s.get("rotary_frequencies"):
            freqs = s["rotary_frequencies"]
            theta = self.config.rope_by_layer[self.index]["rope_theta"]
            mode = "LLAMA_ROPE_TYPE_NORM" if s["rotary_interleaved"] else "LLAMA_ROPE_TYPE_NEOX"
            factors = [theta ** (-j / len(freqs)) / f for j, f in enumerate(freqs)]
            scale = "nullptr"
            if any(not math.isclose(x, 1.0) for x in factors):
                scale = self.tensor("ROPE_FREQS", (len(freqs),), None, constant=factors)
            for part in ("Q", "K"):
                self.emit(f"{part} = ggml_rope_ext(ctx0, {part}, pos, {scale}, {2*len(freqs)}, {mode}, "
                          f"n_ctx_orig, {literal(theta)}, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);")
        if s["gated"]:
            gate = self.tensor("ATTN_GATE", (self.width, q), "gate.weight")
            self.emit(f"auto * gate = ggml_sigmoid(ctx0, build_lora_mm({gate}, cur));")
        self.emit(f"cur = build_attn(cache, nullptr, nullptr, Q, K, V, nullptr, nullptr, nullptr, "
                  f"1.0f/sqrtf({d}.0f), {il});")
        if s["gated"]:
            self.emit("cur = ggml_mul(ctx0, cur, gate);")
        self.emit(f"cur = build_lora_mm({out}, cur);")
        if s["bias"]:
            self.emit(f"cur = ggml_add(ctx0, cur, {bias});")

    def ffn(self, kind, s):
        width, inner = self.width, s["inner_width"]
        gated = kind in GATES
        activation = GATES[kind] if gated else DENSE[s["activation"]]
        args = []
        for role in ("UP", "GATE", "DOWN"):
            if role == "GATE" and not gated:
                args.extend(["nullptr", "nullptr"])
                continue
            dims = (inner, width) if role == "DOWN" else (width, inner)
            param = role.lower() if not gated else ("output" if role == "DOWN" else "gate_and_value")
            for bias in (False, True):
                if bias and not s["bias"]:
                    args.append("nullptr")
                    continue
                key = param + (".bias" if bias else ".weight")
                rows = [0 if role == "GATE" else inner, inner] if param == "gate_and_value" else None
                args.append(self.tensor("FFN_" + role, dims[1:] if bias else dims, key, bias=bias, rows=rows))
        mode = "PAR" if gated else "SEQ"
        self.emit(f'cur = build_ffn(cur, {", ".join(args)}, nullptr, LLM_FFN_{activation}, LLM_FFN_{mode}, {self.slot});')

    def experts(self, s):
        count, top, inner = s["experts"], s["top_k"], s["inner_width"]
        args = [self.tensor("FFN_GATE_INP", (self.width, count), "router.weight"),
                self.tensor("FFN_GATE_INP", (count,), "router.bias", bias=True) if s["router_bias"] else "nullptr"]
        for role, n, dims in (("UP", 0, (self.width, inner)), ("DOWN", 2, (inner, self.width))):
            if role == "DOWN":
                args.extend(["nullptr", "nullptr"])  # ungated SiLU experts
            keys = [f"experts.{e}.{n}" for e in range(count)]
            tag = "FFN_" + role + "_EXPS"
            args.append(self.tensor(tag, (*dims, count), [k + ".weight" for k in keys]))
            args.append(self.tensor(tag, (dims[1], count), [k + ".bias" for k in keys], bias=True)
                        if s["expert_bias"] else "nullptr")
        self.emit(f'cur = build_moe_ffn(cur, {", ".join(args)}, nullptr, {count}, {top}, '
                  f'LLM_FFN_SILU, true, 1.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, {self.slot});')

    def emit(self, line):
        self.body.append("    " + line)

    def operation(self, index):
        self.index = index
        kind, s = self.config.layers[index]
        self.body.append(f"{{ // {index} {kind}")
        if kind == "embedding":
            self.tensor("TOKEN_EMBD", (self.width, self.config.vocab), "weight", field="tok_embd")
            self.emit("cur = build_inp_embd(net.tok_embd);")
        elif kind == "lm_head":
            self.tensor("OUTPUT", (self.width, self.config.vocab), "weight", field="output")
            self.emit("if (out_ids) { cur = ggml_get_rows(ctx0, cur, out_ids); }")
            self.emit("res->t_embd = cur;")
            self.emit("cur = build_lora_mm(net.output, cur);")
            if s["bias"]:
                bias = self.tensor("OUTPUT", (self.config.vocab,), "bias", bias=True)
                self.emit(f"cur = ggml_add(ctx0, cur, {bias});")
            if s["output_multiplier"] != 1:
                self.emit(f'cur = ggml_scale(ctx0, cur, {literal(s["output_multiplier"])});')
            if s["softcap"]:
                cap = literal(s["softcap"])
                self.emit(f"cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/{cap})), {cap});")
            self.emit('cb(cur, "result_output", -1);')
            self.emit("res->t_logits = cur;")
        elif kind == "attention":
            self.attention(s)
        elif kind in NORMS:
            self.norm(kind, s)
        elif kind == "moe":
            self.experts(s)
        else:
            self.ffn(kind, s)
        self.body.append("}")

    def lower(self):
        skips = []
        seen = 0
        for i, (action, group) in enumerate(self.steps):
            if action == "save":
                skips.append(f"skip_{i}")
                self.body.append(f"auto * {skips[-1]} = cur;")
            elif action == "add":
                self.body.append(f"cur = ggml_add(ctx0, {skips.pop()}, cur);")
            else:
                parallel = action == "parallel"
                residual = action == "layer" and self.config.layers[group[0]][0] in RESIDUAL_BLOCKS
                if parallel or residual:
                    self.body.append(f"auto * input_{i} = cur;")
                for j, index in enumerate(group):
                    if j:
                        self.body.extend([f"auto * first_{i} = cur;", f"cur = input_{i};"])
                    if self.config.layers[index][0] == "attention":
                        self.slot = seen
                        seen += 1
                    self.operation(index)
                if parallel:
                    self.body.append(f"cur = ggml_add(ctx0, input_{i}, ggml_add(ctx0, first_{i}, cur));")
                elif residual:
                    self.body.append(f"cur = ggml_add(ctx0, input_{i}, cur);")

    def source(self):
        name = "llama_model_" + self.symbol
        a = self.attn[0]
        checks = {"n_layer": len(self.attn), "n_vocab": self.config.vocab, "n_embd": self.width,
                  "n_head": a["heads"], "n_head_kv": a["kv_heads"], "n_embd_head_k": a["head_dim"],
                  "n_embd_head_v": a["head_dim"], "n_expert": self.metadata.get("expert_count", 0)}
        condition = " ||\n            ".join(f"{k} != {v}" for k, v in checks.items())
        top = self.metadata.get("expert_used_count", 0)
        metadata = json.dumps({"general.architecture": self.arch, **self.metadata}, sort_keys=True)
        tensors = "\n".join(f"// {key} {json.dumps(value)}" for key, value in self.tensors.items())
        pos = "auto * pos = build_inp_pos();" if self.config.rope_by_layer else ""
        return f"""// Generated by Radium. llama.cpp recipe
// GGUF metadata (prefix model keys with {self.arch}.)
// {metadata}
// Tensor names, GGML dimensions and Radium parameter bindings
{tensors}
#include "models.h"
#include <stdexcept>

struct {name} final : llama_model_base {{
    using llama_model_base::llama_model_base;
{indent(chr(10).join(self.fields), '    ')}

    void load_arch_hparams(llama_model_loader &) override {{
        type = LLM_TYPE_UNKNOWN;
    }}

    void load_arch_tensors(llama_model_loader &) override {{
        LLAMA_LOAD_LOCALS;
        if ({condition}) {{
            throw std::runtime_error("GGUF dimensions do not match {self.arch}");
        }}
        for (int i = 0; i < n_layer; ++i) {{
            if (hparams.n_head(i) != n_head || hparams.n_head_kv(i) != n_head_kv ||
                hparams.n_expert_used(i) != {top}) {{
                throw std::runtime_error("Invalid attention or expert layout for {self.arch}");
            }}
        }}
        const LLM_TN names(arch);
{indent(chr(10).join(self.loader), '        ')}
    }}

    struct graph : llm_graph_context {{
        explicit graph(const llm_graph_params & params) : llm_graph_context(params) {{
            const auto & net = static_cast<const {name} &>(model);
            auto * cache = build_attn_inp_kv();
            {pos}
            auto * out_ids = build_inp_out_ids();
            ggml_tensor * cur = nullptr;
{indent(chr(10).join(self.body), '            ')}
        }}
    }};

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {{
        return std::make_unique<graph>(params);
    }}
}};

llama_model * create_{self.symbol}(const llama_model_params & params) {{
    return new {name}(params);
}}
"""
