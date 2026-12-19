# Radium

Radium is a prototype for assembling inference graphs from short, declarative
model descriptions. A `.rad` file is plain UTF-8 text with a small grammar.
Python builds the graph and PyTorch supplies reusable operations.

## Terminal interface

Run `radium` for the welcome screen or `radium --help` for all options.
The compiler shows the recipe beside the resolved graph. At fewer than
74 columns the panels stack. A branch ending in `⊕` adds a residual.
`Repeat ×N` represents identical consecutive groups. The exported engine
still executes every group.

The chat header shows the selected backend, actual device, token limit and
sampling mode. The rate below a reply measures the generation call, including
prompt processing. Set `NO_COLOR=1` for monochrome output. Redirecting output
or using `TERM=dumb` keeps the interface in plain text.

## Quick setup

Install Radium on Apple silicon macOS or x86-64 / ARM64 Linux:

```sh
curl -fsSL https://github.com/saturn-acc/Radium/releases/latest/download/install.sh | sh
```

The release installer verifies the wheel, sets up Python 3.12, and installs
Radium, PyTorch, safetensors, and tokenizers in an isolated environment.
Type `radium --help` to check the install. Open a new terminal if the installer
updates your shell path.

To work on Radium from a source checkout instead:

```sh
git clone https://github.com/saturn-acc/Radium.git
cd Radium
./setup
```

Setup creates a local Python environment, installs PyTorch, safetensors,
tokenizers, and the `radium` command, and fetches Python 3.12 when needed.
It uses prebuilt libraries on macOS. The first install downloads the libraries,
and later runs reuse the environment. If setup updates your shell path, open
a new terminal. You can also use `.venv/bin/radium` immediately from the checkout.

```sh
radium --help
radium architecture.txt --weights /path/to/model.safetensors
```

Use a recipe that matches your own checkpoint. Model weights are a separate download.

## Compile from the Hugging Face cache

Use `radium --list` to see the local Hugging Face repository IDs. Pass a
full ID or a unique repository name directly to the compiler.

```sh
radium --list
radium Qwen/Qwen2.5-0.5B-Instruct --backend atomic
radium Qwen2.5-0.5B-Instruct --backend atomic --chat
```

A full model ID produces `OWNER--MODEL-engine.py` in the current directory.
Radium replaces the slash with `--` to keep models from different owners
separate. This also works with `--weights OWNER/MODEL`. Run the first
example's saved engine with

```sh
python3 Qwen--Qwen2.5-0.5B-Instruct-engine.py
```

Radium reads Hugging Face's default Hub cache at
`~/.cache/huggingface/hub`. The Hub settings `HF_HOME` and `HF_HUB_CACHE`
also work. Lookup is offline. If a checkpoint is missing, use the Hugging
Face CLI to cache its config, tokenizer, and safetensors, for example

```sh
hf download Qwen/Qwen2.5-0.5B-Instruct --include config.json tokenizer.json 'model*.safetensors' model.safetensors.index.json
```

Radium uses the revision in `refs/main` or the sole local snapshot if there
is no main ref. Pass a snapshot directory to select a specific revision.
For standard dense Llama, Qwen2 and Muse Glimmer text decoders, the compiler reads
`config.json`, generates the recipe in memory and embeds the tensor mapping
in the exported engine. Single-file and indexed floating-point safetensors
are supported. Keep the snapshot in place while using the engine.

Names are case insensitive. For example, `llama3.2-3b` can select
`unsloth/Llama-3.2-3B-Instruct`. Use the full ID when two owners have the
same model. Explicit local recipes and the previous `models/` layout
remain supported.

## Compile by model name

Radium saves an engine by default. Add `--chat` to run it. This also applies
to one-shot requests with `--text` or token IDs.

```sh
radium llama3.2-1b --backend atomic
radium llama3.2-1b --backend atomic --chat
```

Both commands write `llama3.2-1b-engine.py` in the current directory.
The first exits after compilation. The second loads the weights and opens
the prompt. To start the saved engine again in the same directory, run

```sh
python3 llama3.2-1b-engine.py
```

The engine opens chat directly. Radium prints this command after compilation
and on chat exit. If needed, it also prints the command to activate the Python
environment for your current shell.

For larger, uniform-precision CPU checkpoints, `--native-weights` retains
the stored floating-point precision and avoids creating a full random model
before loading the weights. For example, to run Llama 3.2 3B in bfloat16
after caching it, use

```sh
radium llama3.2-3b --backend torch --native-weights --chat
```

Pass `--native-weights` again when starting the saved engine directly.
Lower precision can change generated tokens and may be slower on some CPUs.

For manual recipes, keep each checkpoint in its own directory under `models/` in the Radium
checkout. For example, use `models/llama3.2-1b/` for `config.json`,
`tokenizer.json` and either `model.safetensors` or its shard index and shards.
Keep `architecture.txt` and the optional `weight-map.json` together in
`llama3.2-1b/` or in the checkpoint directory itself.

```sh
radium llama3.2-1b --backend mps
radium llama3.2-1b/architecture.txt --weights llama3.2-1b --backend atomic
```

The first command finds a matching recipe by name from an editable checkout.
The second lets you select a recipe separately. An explicit file or checkpoint
directory still works. Name lookup uses local files only.

## Run a local model

To start a prompt after compilation, pass the recipe and trained weights.

```sh
radium architecture.txt --weights /path/to/model.safetensors --chat
```

Radium reads `config.json` and `tokenizer.json` beside the weights, uses
`weight-map.json` beside the recipe when present, and opens the text prompt.
For sharded safetensors, pass the index file or checkpoint folder to `--weights`.
Install the command once in your Python environment with `python3 -m pip install .`.

You can also start the prompt from the checkout using the model folder:

```sh
./run /path/to/recipe-folder --chat
```

Type a prompt and press Enter. Type `/exit` to quit. The launcher uses the
model folder’s `.venv`, the project’s `.venv`, or your current Python.
On a fresh Python environment, install the dependencies once with
`python3 -m pip install .`. The installed command is `radium /path/to/recipe-folder --chat`.

Pass any folder containing `architecture.txt` and an optional `weight-map.json`.
Radium looks for the checkpoint’s `config.json` and safetensors weights in that folder, its `models/`
subfolder, then the adjacent `../models/` folder. To use a different checkpoint,
add `--checkpoint PATH`. The engine stores paths to the checkpoint and weight map relative to its location. The weights stay in their original files.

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

Direct recipe builds write `model.py` in the current directory by default.
Using `--weights NAME` for a named model writes `NAME-engine.py` there instead. The generated Python model has the resolved layer
settings and execution order built in. You can run it without the Radium repo:

```sh
python3 model.py
python3 model.py 1 2 3 --max-new-tokens 4
```

Running the generated file without token IDs opens an interactive prompt. Radium reads
`tokenizer.json` from the checkpoint directory or beside the checkpoint file.
Without a checkpoint, it looks beside `model.py`. Use `--tokenizer` to point to
a different file or directory. JSON tokenizers require the `tokenizers`
package. A 256-token demo can fall back to UTF-8 bytes. Prompts are encoded
independently as plain text. Type `/exit` to quit.

The file requires PyTorch and, for a build made with `--backend sgl`, the
standalone SGLang kernel package. Pass `--checkpoint` to load a matching
Radium state dict. An engine with no saved or supplied checkpoint uses seeded random weights.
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

Use `save input` and `add input` in a `.txt` recipe to write an explicit residual connection.

```text
tokenizer
save input
rmsnorm
attention
add input
save input
rmsnorm
moe
add input
rmsnorm
```

`save input` remembers the current hidden state. The layers that follow run in
the order written. Attention, feed-forward, and MoE blocks inside the pair
produce only their update. `add input` adds the most recently saved state to the
current result and closes the pair. Pairs may repeat or nest. The first pair
above computes `x + attention_update(rmsnorm(x))`. Use `swiglu` in place of
`moe` for a Llama-style feed-forward stage.

### Compose gated and sliding-window decoders

In a `.txt` recipe, place `key=value` settings immediately after a block.
Use JSON literals without spaces. The settings apply to that occurrence only.
The same keys work on JSON layer objects. This example shows one local layer.

```text
tokenizer
embedding
scaleless_rmsnorm
save input
centered_rmsnorm
gated_attention kv_heads=2 sliding_window=8 qk_norm=true query_scale=3.87 rope_theta=500000
centered_rmsnorm eps=1e-8
add input
save input
centered_rmsnorm
swiglu
centered_rmsnorm eps=1e-8
add input
rmsnorm eps=1e-5
lm_head output_multiplier=0.5 softcap=20
```

| Setting or block | Computation |
|---|---|
| `sliding_window=W` | Attend to the current token and up to W−1 preceding tokens. Omit for full causal attention. |
| `qk_norm=true` | Apply scaleless RMSNorm per query and key head, with `qk_norm_eps` controlling the epsilon. |
| `query_scale=S` | Multiply queries by S after normalization and before rotary embeddings. The usual attention scaling still applies. |
| `gated_attention` or `attention gated=true` | Multiply attended values by a sigmoid projection of the input before the output projection. |
| `rope_parameters=null` | Disable rotation for this layer, independently of the attention window. |
| `centered_rmsnorm` | Use a learned scale of `1 + weight`, initialized to one. |
| `scaleless_rmsnorm` | Normalize without any learned weight. |
| `lm_head output_multiplier=S softcap=T` | Return `T * tanh(S * logits / T)`. The default multiplier is one and the cap is optional. |

Try [the four-layer example](examples/muse-text.txt) with random weights.
It alternates three local layers and one global layer. The input crosses
the eight-token window so the mask affects the result.

```sh
radium examples/muse-text.txt --backend torch --chat 1 2 3 4 5 6 7 8 9 10 --max-new-tokens 4
```

For cached floating-point Muse Glimmer checkpoints, Radium builds the text
path from `text_config`, including the per-layer `layer_types` and
`layer_rope_theta` schedules and the gate and norm weights. The compiler
ignores the vision tower. Image/video input, GGUF files and quantized
weights require additional support. The full model needs substantially
more memory than this example. The example checks computation only.

Run `python3 -m unittest discover -s tests -p test_decoder_ops.py -v`
to check the operations. With Transformers installed, the suite also
compares a small model against its Muse Glimmer implementation. The Metal
comparison runs when MPS is available.

## Model config

Pass a Radium JSON model config as the first CLI argument. The config defines
layer order, shared dimensions, and any per-layer overrides. For example,
save this as `model.json` and run `python3 radium.py model.json --chat --text "Hello"`.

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
python3 radium.py decoder.rad --chat --model-config /path/to/config.json 1 2 3
```

Radium reads `vocab_size`, `hidden_size`, and `num_attention_heads` from the
checkpoint config, including configs with a nested `text_config`. Attention
also reads `num_key_value_heads`, `head_dim`, and `attention_bias` when present.
Each attention occurrence applies RoPE to its own projected queries and keys
when the config supplies `rope_parameters` or the older `rope_theta` and
`rope_scaling` fields. A Radium JSON config can set `rope_parameters` once
for all attention layers, replace it on individual layers, or set it to
`null` to disable rotation there. For example:

```json
{
  "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
  "layers": ["embedding", "attention", "attention", "lm_head"]
}
```

The compiler resolves `default`, `linear`, and `llama3` scaling into rotation
frequencies. The same engine operation uses those frequencies on every call.
`partial_rotary_factor` controls how much of each head rotates, and
`interleaved` selects adjacent pairs (the default pairs the two halves).
The PyTorch backend applies the rotations directly. The SGLang backend calls
the standalone `elementwise.rotary_embedding` kernel.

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
python3 radium.py text-demo.rad --chat --text "Hello" --max-new-tokens 8
```

`tokenizer` uses UTF-8 bytes as token IDs and supplies an embedding and an
output projection if omitted. The shorthand defaults to a vocabulary of 256,
a model width of 128, and four attention heads. `moe` routes to two of four
experts by default. Use `moe:8:2` to select two of eight experts.

Pass `--checkpoint weights.pt` to load a PyTorch state dict matching the compiled
graph. With no checkpoint, Radium uses seeded random weights, so generated bytes
are a smoke test. Invalid UTF-8 in the generated bytes displays as replacement
characters.

## PyTorch MPS on Apple silicon

Use `--backend mps` to run standard PyTorch operations on the Apple GPU.
Export is possible on any machine. Execution requires an available MPS device
and prints the model's device after moving the parameters.

```sh
radium demo.rad --chat 1 2 --backend mps
radium architecture.txt --backend mps --compile-only
python model.py 1 2
```

## Atomic Engine on Apple silicon

Select `--backend atomic` for experimental Metal inference. Radium compiles
the recipe as usual, then loads adapted [Atomic Engine](https://github.com/AtomicBot-ai/atomic-engine)
kernels on the first GPU call. It works in-process without Atomic Chat, a
server, CUDA, or a separate model download for the smoke test. Use an Apple
silicon Mac with an MPS-enabled PyTorch build that provides
`torch.mps.compile_shader` (for example 2.9.1).

```sh
radium demo.rad --chat 1 2 --backend atomic
radium architecture.txt --backend atomic --compile-only
python model.py 1 2 --max-new-tokens 4
radium /path/to/recipe-folder --backend atomic
```

The first two commands use the same Radium inputs as the default backend.
The exported file embeds the shader code and license. Export works on a CPU
machine. Running the result requires Metal. For Python callers, move the graph
returned by `compile_model(config, backend="atomic")` and the token IDs to
`"mps"` and run under `torch.inference_mode()`.

The adapters in `layers/atomic.py` use float32 tensors. Metal handles RMSNorm,
LayerNorm, rotary embeddings, causal MHA/GQA (head width up to 256), SwiGLU,
tanh GeGLU, MoE routing and weighted reduction (up to 512 experts and top 32),
and greedy decoding. PyTorch MPS handles projections, embeddings, exact GeGLU,
expert networks and nucleus sampling. Each step recomputes the full prefix
and evaluates every expert. The [upstream Metal sources](third_party/atomic-engine)
also contain specialized kernels for quantized weights, KV caches and speculative
decoding. Those require runtime state and formats outside this backend.

Run `python -m unittest discover -s tests -p test_atomic.py -v` to compare
exported and FX logits against PyTorch. The numerical test skips without MPS.

## SGLang CUDA kernels

On Linux with an NVIDIA SM 8.x or 9.x GPU and a compatible CUDA-enabled
PyTorch 2.9.1 installation, install the standalone SGLang v0.5.8 kernel wheel
and select the backend:

```sh
python -m pip install sgl-kernel==0.3.21
python radium.py text-demo.rad --chat --backend sgl --text "Hello" --max-new-tokens 8 --top-p 0.9
```

This uses the wheel's CUDA RMSNorm and causal FlashAttention-3 in FP16.
The PyTorch backend remains the default. All four backends accept the same Radium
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
python3 radium.py demo.rad --chat 1 2 3
```

The prototype traces the graph with PyTorch FX and returns next-token logits.
The attention block uses PyTorch's causal scaled dot-product attention and adds
a residual connection. The example uses randomly initialized weights and token
IDs so it can run without downloads. These logits serve as a smoke test.

This prototype recomputes the full prefix at each decoding step and evaluates
every expert before masking to the selected experts. Production inference still
needs model-specific checkpoint and tokenizer integration, position handling,
KV caching, sparse expert dispatch, and a serving runtime.
