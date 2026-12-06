# Radium

Radium is a prototype for assembling inference graphs from short, declarative
model descriptions. A `.rad` file is plain UTF-8 text with a small grammar.
Python builds the graph and PyTorch supplies reusable operations.

## Compile a text recipe

Install the `radium` command once in your active Python environment:

```sh
python3 -m pip install .
```

Write layer names in order, separated by spaces or newlines. For example,
[`architecture.txt`](architecture.txt) contains:

```text
tokenizer rmsnorm attention moe rmsnorm
```

```sh
radium architecture.txt
radium architecture.txt --model-config /path/to/config.json
```

With a `.txt` recipe and no prompt, Radium writes one file, `model.py`, in
the current directory. The generated Python model has the resolved layer
settings and execution order built in. You can run it without the Radium repo:

```sh
python3 model.py
python3 model.py 1 2 3 --max-new-tokens 4
```

Running without token IDs opens an interactive prompt. Radium reads
`tokenizer.json` from the checkpoint directory or beside the checkpoint file.
Without a checkpoint, it looks beside `model.py`. Use `--tokenizer` to point to
a different file or directory. JSON tokenizers require the `tokenizers`
package. A 256-token demo can fall back to UTF-8 bytes. Prompts are encoded
independently as plain text. Type `/exit` to quit.

The file requires PyTorch and, for a build made with `--backend sgl`, the
standalone SGLang kernel package. Pass `--checkpoint` to load a matching
Radium state dict. Without one, it runs with seeded random weights.
You can also import `Model` and call it with a tensor of token IDs.

### Load checkpoint weights

`--checkpoint` accepts a PyTorch state dict, a `.safetensors` file, a
safetensors shard index, or a directory containing `model.safetensors` or
`model.safetensors.index.json`. Install `safetensors` for those formats.

```sh
python3 model.py 1 2 3 --checkpoint ./checkpoint --weight-map weights.json
```

If names already match, omit `--weight-map`. Otherwise, provide a JSON
object with every Radium state-dict key mapped to its source tensor name.
An array of source names concatenates the tensors along dimension zero,
in order, for packed projections such as Q/K/V. Use
`list(Model().state_dict())` to see the generated model's keys.
This loader expects matching architecture and floating-point weights.

It inserts `embedding` and `lm_head` when omitted. A leading `tokenizer` marks
the input boundary. The compiled graph accepts token IDs. Pass token IDs on
the command line to try it with randomly initialized weights.

Use `mlp` for a dense feed-forward block, `swiglu` or `geglu` for a gated block,
and `moe` for a mixture of experts. Each occurrence creates a separate layer.
Use `#` for comments. This recipe syntax accepts block names in execution order.

In `.txt` recipes, adjacent attention and feed-forward blocks form a parallel
residual stage. For example, `rmsnorm attention mlp rmsnorm` makes attention
and MLP read the same normalized input `x`, then emits
`x + (attention_update + mlp_update)`. This also works in reversed order and with gated
feed-forward blocks. Adjacent pairs are grouped from left to right.
The generated graph expresses independent branches. The current runtime uses
the default execution stream.

## Model config

Pass a Radium JSON model config as the first CLI argument. The config defines
layer order, shared dimensions, and any per-layer overrides. For example,
save this as `model.json` and run `python3 radium.py model.json --text "Hello"`.

```json
{
  "vocab": 256,
  "width": 128,
  "heads": 4,
  "tokenizer": "byte",
  "layers": [
    {"type": "rmsnorm", "eps": 0.000001},
    {"type": "attention", "heads": 4, "bias": false},
    {"type": "swiglu", "inner_width": 384},
    {"type": "moe", "experts": 4, "top_k": 2, "inner_width": 256},
    "lm_head"
  ]
}
```

Layers can be names or objects. Attention can override `heads` and `bias`.
RMSNorm and LayerNorm accept `eps`. Gated feed-forward layers accept
`inner_width` and `bias`. MoE also accepts `expert_bias` and `router_bias`.
The output projection accepts `bias`. Existing `.rad` files resolve to the
same model config internally.

### Read dimensions from a checkpoint config

Pass `--model-config /path/to/config.json` alongside a block recipe. For
example, put `embedding rmsnorm attention swiglu lm_head` in `decoder.rad`
and run:

```sh
python3 radium.py decoder.rad --model-config /path/to/config.json 1 2 3
```

Radium reads `vocab_size`, `hidden_size`, and `num_attention_heads` from the
checkpoint config, including configs with a nested `text_config`. Attention
also reads `num_key_value_heads`, `head_dim`, and `attention_bias` when present.
Normalization reads `rms_norm_eps` or `layer_norm_eps`; gated feed-forward
blocks read `intermediate_size` and `mlp_bias`; MoE reads the expert count,
`num_experts_per_tok`, and the expert intermediate size. A Radium layer object
can override individual layer settings.

The recipe supplies layer order and repetitions. This option imports dimensions
for the blocks in the recipe. Tokenization, checkpoint weight mapping, and other
architecture behavior require their own implementation.

`--backend` selects how the graph executes. Prompts and checkpoints are supplied
at runtime.

```text
tokenizer rmsnorm attention moe
```

Run the included `text-demo.rad` with Python 3.10+ and PyTorch 2.5+.

```sh
python3 radium.py text-demo.rad --text "Hello" --max-new-tokens 8
```

`tokenizer` uses UTF-8 bytes as token IDs and supplies an embedding and an
output projection if omitted. The shorthand defaults to a vocabulary of 256,
a model width of 128, and four attention heads. `moe` routes to two of four
experts by default. Use `moe:8:2` to select two of eight experts.

Pass `--checkpoint weights.pt` to load a PyTorch state dict matching the compiled
graph. With no checkpoint, Radium uses seeded random weights, so generated bytes
are a smoke test. Invalid UTF-8 in the generated bytes displays as replacement
characters.

## SGLang CUDA kernels

On Linux with an NVIDIA SM 8.x or 9.x GPU and a compatible CUDA-enabled
PyTorch 2.9.1 installation, install the standalone SGLang v0.5.8 kernel wheel
and select the backend:

```sh
python -m pip install sgl-kernel==0.3.21
python radium.py text-demo.rad --backend sgl --text "Hello" --max-new-tokens 8 --top-p 0.9
```

This uses the wheel's CUDA RMSNorm and causal FlashAttention-3 in FP16.
The PyTorch backend remains the default. Both backends accept the same Radium
checkpoints. The SGLang backend uses the current prefix's K and V tensors on
each step and requires head widths divisible by eight, up to 256.

The compiler uses SGLang's fused top-k routing for `moe` and fused gated
activations for `swiglu`, `geglu`, and `geglu_tanh`. Append an inner width,
for example `swiglu:512`, or leave it at four times the model width. `layernorm`
uses PyTorch. `--top-p` enables nucleus sampling during generation.

Extensions can import `load_kernel_family` from `layers.kernels.sglang`
and call `load_kernel_family("kvcacheio")` to access the standalone modules
with their upstream signatures. `KERNEL_FAMILIES` in the same module
lists the exposed families, including RoPE under `elementwise`, KV-cache I/O,
quantized matrix multiplication, speculative decoding, grammar masks, and
collectives. Individual operators require their documented tensor layouts,
devices, and runtime state.

`layers/` contains the inference blocks and sampling logic.
`layers/sglang.py` adapts Radium tensor layouts to the backend APIs.
`layers/kernels/` loads the native kernels supplied by the installed SGLang wheel.

Radium's generation loop still needs a paged KV allocator, scheduler, and
batching to use those serving components end to end.

## Explicit graph

```text
model vocab=32 width=16 heads=4
embedding
rmsnorm
attention
rmsnorm
lm_head
```

```sh
python3 radium.py demo.rad 1 2 3
```

The prototype traces the graph with PyTorch FX and returns next-token logits.
The attention block uses PyTorch's causal scaled dot-product attention and adds
a residual connection. The example uses randomly initialized weights and token
IDs so it can run without downloads. These logits serve as a smoke test.

This prototype recomputes the full prefix at each decoding step and evaluates
every expert before masking to the selected experts. Production inference still
needs model-specific checkpoint and tokenizer integration, position handling,
KV caching, sparse expert dispatch, and a serving runtime.
