# Radium

**Don’t write an inference engine. Compile it.**

Radium compiles a model folder or a cached Hugging Face model ID into a
standalone Python inference engine. It reads the model configuration, assembles
the decoder from reusable layers, and writes the code for your chosen backend.

```sh
radium unsloth/Llama-3.2-1B-Instruct --backend atomic
```

```text
Compiled config.json → unsloth--Llama-3.2-1B-Instruct-engine.py (atomic)
```

The generated file runs without the Radium repository. It uses PyTorch and
loads the original weights and tokenizer when you start it. Keep the model
files in place.

## Quickstart with Llama 3.2 1B

### 1. Install Radium

Use the `atomic-chat` branch for the model-folder compiler. On an Apple
silicon Mac or a Linux machine, run these commands in a terminal.

```sh
git clone --branch atomic-chat https://github.com/saturn-acc/Radium.git
cd Radium
./setup
source .venv/bin/activate
```

Setup installs the compiler and its dependencies in `.venv`. In a new terminal,
run `source .venv/bin/activate` from the checkout to use the same Python,
`radium`, and `hf` commands.

### 2. Download the model once

Download the [Llama 3.2 1B Instruct checkpoint](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/tree/main)
to the Hugging Face cache. The three files take about 2.5 GB on disk.
If you already have a model folder, [use it directly](#compile-a-local-folder).

```sh
hf download unsloth/Llama-3.2-1B-Instruct config.json tokenizer.json model.safetensors
radium --list
```

### 3. Compile the engine

On an Apple silicon Mac, select the Atomic Metal backend.

```sh
radium unsloth/Llama-3.2-1B-Instruct --backend atomic
```

For CPU inference on macOS or Linux, use this command instead.

```sh
radium unsloth/Llama-3.2-1B-Instruct --backend torch
```

Both commands write `unsloth--Llama-3.2-1B-Instruct-engine.py` in the current
directory and exit. The slash in the model ID becomes `--`. Recompiling the
same ID in the same directory replaces the previous engine, even if you
change backends.

### 4. Run the saved engine

```sh
python3 unsloth--Llama-3.2-1B-Instruct-engine.py
```

Try a prompt, then enter `/exit` to quit. The terminal prints the command to
run the engine again.

```text
You: What is the capital of France?
```

To compile and open the prompt in one step, add `--chat`.

```sh
radium unsloth/Llama-3.2-1B-Instruct --backend atomic --chat
```

Each line starts a fresh plain-text prompt. The engine generates 16 tokens
by default, even if it encounters an end token. It does not apply a chat
template. Use `--max-new-tokens 32` for longer replies.

## Compile a local folder

For a supported text decoder, the model folder can be as simple as this.

```text
models/
└── llama3.2-1b/
    ├── config.json
    ├── model.safetensors
    └── tokenizer.json
```

```sh
radium ./models/llama3.2-1b --backend torch
python3 llama3.2-1b-engine.py
```

Radium also accepts `model.safetensors.index.json` with all its referenced
shards. A folder containing `architecture.txt` selects a manual recipe.
Use an explicit path such as `./models/llama3.2-1b` to select local files
when a cached model has the same name.

## Common commands

| Task | Command |
|---|---|
| List locally cached Hugging Face IDs | `radium --list` |
| Compile using a unique short name | `radium llama3.2-1b --backend atomic` |
| Run that short-name export | `python3 llama3.2-1b-engine.py` |
| Keep the checkpoint’s original precision on CPU | `radium llama3.2-1b --backend torch --native-weights --chat` |
| Sample with a longer reply limit | `python3 llama3.2-1b-engine.py --top-p 0.9 --max-new-tokens 64` |
| Show all compiler options | `radium --help` |

Short names are case insensitive. Use the full ID if the name is ambiguous.
Lookup is offline and uses `~/.cache/huggingface/hub` by default. Radium
respects `HF_HOME` and `HF_HUB_CACHE` and selects the revision in `refs/main`
or the only available snapshot. Pass a snapshot directory to pin a revision.

Runtime flags such as `--native-weights` and `--max-new-tokens` belong on the
saved engine command too. Radium prints the full command for you.

## Backends

| Flag | Execution device | Requirements |
|---|---|---|
| `--backend torch` | CPU, default | PyTorch. Use `--native-weights` with uniform floating-point weights to reduce loading memory. |
| `--backend atomic` | Apple GPU | Experimental Metal kernels and PyTorch MPS with `torch.mps.compile_shader`. |
| `--backend mps` | Apple GPU | Standard PyTorch operations with MPS available. |
| `--backend sgl` | NVIDIA GPU | Linux, CUDA-enabled PyTorch, an SM 8.x or 9.x GPU and compatible SGLang kernels. |

You can generate a GPU engine on a CPU machine. Running it requires the
selected device. Check the device in the chat header. Set `NO_COLOR=1`
for monochrome output.

<details>
<summary>Metal and CUDA kernel details</summary>

Atomic embeds adapted [Atomic Engine](https://github.com/AtomicBot-ai/atomic-engine)
shaders and their license in the generated file. It compiles them on the first
GPU call. No Atomic Chat installation is needed. Radium uses float32 MPS
tensors for this backend. The Metal kernels handle normalization, rotary
embeddings, causal attention, SwiGLU, tanh GeGLU, expert routing and reduction,
and greedy decoding. PyTorch handles the projections and other operations.
Attention supports head widths up to 256. Routing supports up to 512 experts
and a top-k of 32. See the [upstream sources](third_party/atomic-engine).

The `sgl` backend calls the standalone SGLang kernels for FP16 attention,
normalization, rotary embeddings, gated activations and routing. Attention
head widths must be divisible by eight and at most 256. For the PyTorch 2.9.1
CUDA setup, install the matching kernel package in the active environment.

```sh
python3 -m pip install sgl-kernel==0.3.21
radium unsloth/Llama-3.2-1B-Instruct --backend sgl
```

See [the SGLang adapters](layers/sglang.py) and [kernel loader](layers/kernels/sglang.py)
for the operations used by the generated engines.

</details>

## How Llama becomes an engine

For this checkpoint, Radium reads the dimensions, attention heads, rotary
settings and layer count from `config.json`. It builds a recipe with 16
decoder blocks and maps the checkpoint tensors to the generated layers.

```text
Token IDs
  ↓
Embedding
  ↓
  ├─────────────────┐
  RMSNorm           │
  ↓                 │
  Causal attention  │
  ↓                 │
  ⊕ ←───────────────┘
  ↓
  ├─────────────────┐
  RMSNorm           │
  ↓                 │
  SwiGLU            │
  ↓                 │
  ⊕ ←───────────────┘
  ↓
Final RMSNorm → LM head → Next-token logits
```

Each `⊕` adds the input of that stage back to its output. The attention and
SwiGLU stages repeat together for each decoder block. The compiler shows the
recipe next to the graph in wide terminals and stacks them in narrow ones.

### Write a recipe by hand

A single Llama-style decoder block can be expressed in a text recipe.
The full model repeats both residual pairs before the final normalization.

```text
tokenizer
embedding
save input
rmsnorm
attention
add input
save input
rmsnorm
swiglu
add input
rmsnorm
lm_head
```

For a small download-free smoke test, compile the included
[`architecture.txt`](architecture.txt). This is a separate MoE demo with
random weights.

```sh
radium architecture.txt
python3 model.py 1 2 3 --max-new-tokens 4
```

<details>
<summary>Recipe syntax, dimensions and checkpoint mapping</summary>

In a `.txt` recipe, list operations in execution order. Use `#` for comments.
A leading `tokenizer` marks the input boundary. The compiler adds `embedding`
and `lm_head` when omitted. Each occurrence of a block creates a separate layer.

- `save input` stores the current hidden state. `add input` adds the latest
  saved state to the result. Pairs can repeat or nest.
- Adjacent attention and feed-forward operations outside explicit pairs form
  parallel residual branches. Both read the same input and their updates
  are added back to it.
- `mlp`, `swiglu`, `geglu`, `geglu_tanh` and `moe` select feed-forward blocks.
  Use `moe:8:2` to route to two of eight experts.

Use a matching recipe and weight map for custom checkpoints.

```sh
radium ./my-model/architecture.txt --weights ./my-model --weight-map ./my-model/weight-map.json
```

`--weights` accepts a checkpoint folder, a safetensors file or index, or a
cached name or ID. Radium reads `config.json` beside the weights. The optional
`weight-map.json` beside the recipe maps every generated state-dict key to
its source tensor name. A list of names concatenates tensors along dimension
zero in the specified order, as for packed Q/K/V projections. Omit the map
if the keys already match. Use `--checkpoint` for a matching PyTorch state dict.

Use `--model-config PATH` to supply dimensions separately. This reads
`vocab_size`, `hidden_size`, `num_attention_heads` and other layer settings
from the checkpoint or its nested `text_config`. A manual recipe determines
the layer order and number of repetitions. RoPE supports `default`, `linear`
and `llama3` scaling. Supply explicit rotary settings for models that need
them. Missing settings can leave rotary embeddings disabled.

</details>

<details>
<summary>Gated attention, sliding windows and Muse Glimmer</summary>

In a text recipe, put `key=value` settings directly after a layer. Use JSON
literals without spaces. Settings apply to that occurrence of the layer.

```text
gated_attention kv_heads=2 sliding_window=8 qk_norm=true query_scale=3.87 rope_theta=500000
```

| Setting or block | Computation |
|---|---|
| `sliding_window=W` | Attend to the current token and up to W−1 preceding tokens. |
| `qk_norm=true` | Apply scaleless RMSNorm to each query and key head. |
| `query_scale=S` | Scale normalized queries before rotary embeddings. |
| `gated_attention` | Multiply attended values by a sigmoid gate before output projection. |
| `rope_parameters=null` | Disable rotation for this layer. |
| `centered_rmsnorm` | Use a learned scale of `1 + weight`. |
| `scaleless_rmsnorm` | Normalize without a learned weight. |
| `lm_head output_multiplier=S softcap=T` | Return `T * tanh(S * logits / T)`. |

The [four-layer example](examples/muse-text.txt) runs three local layers
and one global layer with random weights. The input crosses the eight-token
window so the mask affects the result.

```sh
radium examples/muse-text.txt --backend torch --chat 1 2 3 4 5 6 7 8 9 10 --max-new-tokens 4
```

For a Muse Glimmer checkpoint, Radium reads the text decoder’s `layer_types`
and `layer_rope_theta` schedules and maps the gate and normalization weights.
The vision tower is omitted.

</details>

<details>
<summary>JSON models and .rad files</summary>

Radium also accepts a JSON graph as the first argument. Save this example as
`model.json` and run `radium model.json --chat --text "Hello"`.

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
    "lm_head"
  ]
}
```

The [byte-tokenizer demo](text-demo.rad) uses UTF-8 bytes. The
[explicit graph](demo.rad) accepts token IDs. Both use seeded random
weights. These one-shot commands run the graph directly.

```sh
radium text-demo.rad --chat --text "Hello" --max-new-tokens 8
radium demo.rad --chat 1 2 3
```

</details>

## Current scope

- Automatic recipes cover supported dense Llama and Qwen2-family decoders,
  including Qwen2.5, plus experimental Muse Glimmer text support.
- Use floating-point safetensors for folder builds. GGUF, quantized weights,
  image input and video input are unsupported.
- Compilation writes Python code. Weight contents and device availability
  are checked when the engine runs. Run a prompt to verify a new checkpoint.
- Generation recomputes the full prefix for each token. There is no KV cache,
  request batching or serving scheduler.

## Tests

Run the unit tests from the repository root. Hardware-specific tests skip
when the required device is unavailable.

```sh
python3 -m unittest discover -s tests
```

To compile a fresh engine and run eight formatted questions against the
cached Llama checkpoint, use the model checker. It formats the prompts
for the instruction model and stops at the end token, so its replies can
differ from the plain-text interactive prompt.

```sh
python3 tests/check_models.py unsloth/Llama-3.2-1B-Instruct --backend torch
```

Use `--backend atomic` for the Apple GPU check. With a compatible Transformers
installation, add `--reference` to compare generated tokens.
