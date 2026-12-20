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

**Compile** with `radium MODEL --backend BACKEND`. **Compile and run** by
adding `--chat`. **Run again** with `python3` and the generated filename.

The engine uses PyTorch and loads the original weights and tokenizer at
startup. Keep the model files in place. You can run the saved engine
without the Radium repository.

## Quickstart with Llama 3.2 1B

### 1. Install Radium

On Apple silicon macOS or Linux, the installer sets up Python 3.12, PyTorch,
NumPy, safetensors, tokenizers and Hugging Face Hub in Radium's own environment.
You don't need to install these packages with pip. Model weights are separate.

```sh
curl -fsSL https://github.com/saturn-acc/Radium/releases/latest/download/install.sh | sh
```

Open a new terminal if the installer added a directory to your PATH. Check
the installed version with

```sh
radium --version
```

To upgrade an existing curl installation, rerun the same commands. The installer
checks the wheel checksum and the installed version. Your Hugging Face cache
stays in place.

Starting with v0.3.1, the installer tests the libraries and exposes `hf` if
you don't already have it. Newly compiled engines can use the installed
environment automatically when your `python3` is missing libraries.

For v0.3.0, older engines, or a Mac where `python3` opens the Xcode installer,
activate Radium's Python in each new Bash or Zsh session. This also lets you
use its libraries from your own Python scripts.

```sh
source "$HOME/.local/share/uv/tools/radium-compiler/bin/activate"
```

With a custom uv tool directory, use
`source "$(uv tool dir)/radium-compiler/bin/activate"`.

<details>
<summary>Install from source or use an existing checkout</summary>

Choose this option for the repository examples and tests. If you already
have an up-to-date checkout, start with `sh setup` in the repository root.

```sh
git clone https://github.com/saturn-acc/Radium.git
cd Radium
sh setup
source .venv/bin/activate
radium --help
```

For later sessions, run `source .venv/bin/activate` from the repository root.

</details>

If help lists only `torch` and `sgl`, run `type -a radium` to locate older
installations. Activate the environment for your chosen install and check
`radium --help` again. The model-folder compiler lists `torch`, `sgl`,
`atomic` and `mps`.

### 2. Download the model once

Download the [Llama 3.2 1B Instruct checkpoint](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/tree/main)
to the Hugging Face cache. The three files take about 2.5 GB on disk.
If you already have a model folder, [use it directly](#compile-a-local-folder).

```sh
hf download unsloth/Llama-3.2-1B-Instruct config.json tokenizer.json model.safetensors
radium --list
```

### 3. Compile the engine

Choose one backend. For the Apple GPU, use Atomic.

```sh
radium unsloth/Llama-3.2-1B-Instruct --backend atomic
```

For CPU inference on macOS or Linux, use Torch.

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

These commands use the full Llama ID from the quickstart. Run the saved
file with the filename Radium prints when it finishes compiling.

| Task | Command |
|---|---|
| List cached models | `radium --list` |
| Compile for Apple Metal | `radium unsloth/Llama-3.2-1B-Instruct --backend atomic` |
| Compile and chat on Apple MPS | `radium unsloth/Llama-3.2-1B-Instruct --backend mps --chat` |
| Compile and chat on CPU at checkpoint precision | `radium unsloth/Llama-3.2-1B-Instruct --backend torch --native-weights --chat` |
| Restart that CPU engine at checkpoint precision | `python3 unsloth--Llama-3.2-1B-Instruct-engine.py --native-weights` |
| Sample a longer reply from the saved engine | `python3 unsloth--Llama-3.2-1B-Instruct-engine.py --top-p 0.9 --max-new-tokens 64` |
| Show compiler options | `radium --help` |
| Show engine options after compilation | `python3 unsloth--Llama-3.2-1B-Instruct-engine.py --help` |

The generated file keeps the backend. Repeat runtime flags such as
`--native-weights`, `--top-p` and `--max-new-tokens` when restarting.
Radium prints the restart command after compilation or when you exit chat.

### Short names

A unique short name produces a shorter filename. This pair uses the same
cached checkpoint as the quickstart.

```sh
radium llama3.2-1b --backend atomic
python3 llama3.2-1b-engine.py
```

Short names are case insensitive. Use the full ID if the name is ambiguous.
Lookup is offline and uses `~/.cache/huggingface/hub` by default. Radium
respects `HF_HOME` and `HF_HUB_CACHE` and selects the revision in `refs/main`
or the only available snapshot. Pass a snapshot directory to pin a revision.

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
head widths must be divisible by eight and at most 256. On a compatible
Linux x86-64 CUDA setup, opt into the SGL bundle with the v0.3.1 or later
installer. Include the same option when upgrading.

```sh
curl -fsSL https://github.com/saturn-acc/Radium/releases/latest/download/install.sh | RADIUM_SGL=1 sh
```

For a source install with PyTorch 2.9.1 and `uv` on your PATH, run this
in your activated environment.

```sh
uv pip install --python "$(command -v python3)" sgl-kernel==0.3.21
radium unsloth/Llama-3.2-1B-Instruct --backend sgl
python3 unsloth--Llama-3.2-1B-Instruct-engine.py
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

For a quick test without downloading weights, run the included
[small graph](demo.rad) from the source checkout. With explicit token IDs,
`--chat` runs one inference pass with random weights and prints the result.

```sh
radium demo.rad --backend torch --chat 1 2 3 --max-new-tokens 4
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

To use a custom recipe, put `architecture.txt`, `config.json`, the weights
and an optional `weight-map.json` together in a folder. Include
`tokenizer.json` for interactive text. Compile the folder by name.

```sh
radium ./my-model --backend torch
python3 my-model-engine.py
```

Radium finds the recipe and weight map automatically. The map must cover
every generated state-dict key. Each value is a source tensor name or a list
of names to concatenate along dimension zero, as for packed Q/K/V projections.
Omit the map if the keys already match.

For a separate recipe file, `--weights` accepts a checkpoint folder, a
safetensors file or index, or a cached model ID. Use `--weight-map PATH` for
a separate mapping file and `--checkpoint PATH` for a matching PyTorch state dict.

Use `--model-config PATH` to supply dimensions separately. This reads
`vocab_size`, `hidden_size`, `num_attention_heads` and other layer settings
from the checkpoint or its nested `text_config`. A manual recipe determines
the layer order and number of repetitions. RoPE supports `default`, `linear`
and `llama3` scaling. Supply explicit rotary settings for models that need
them. Missing settings can leave rotary embeddings disabled.

</details>

<details>
<summary>Qwen3.5 text decoding and reusable sequence blocks</summary>

Qwen3.5 text support requires Radium v0.3.0 or later. After activating
the environment from the quickstart, check your version and compile the cached
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) text decoder.

```sh
radium --version
radium Qwen/Qwen3.5-9B --backend atomic
```

This creates `Qwen--Qwen3.5-9B-engine.py` without loading the tensors.
Atomic and MPS use float32, so the 9B decoder needs about 36 GB for
parameters alone, plus working memory. To run on CPU at checkpoint
precision, compile for Torch and start the new engine.

```sh
radium Qwen/Qwen3.5-9B --backend torch
python3 Qwen--Qwen3.5-9B-engine.py --native-weights
```

Radium follows `text_config.layer_types` and reads the matching language weights.
It skips the vision encoder and multi-token prediction head. DeltaNet runs
a PyTorch recurrence on the selected device and rebuilds its state for each
prompt prefix. Long generations can be slow.

These building blocks also work in custom recipes.

```text
model vocab=256 width=32 heads=2
embedding
save input
centered_rmsnorm
gated_deltanet key_heads=2 value_heads=4 key_dim=4 value_dim=8 kernel_size=4
add input
save input
centered_rmsnorm
gated_attention packed_gate=true qk_norm=true centered_qk_norm=true rope_parameters={"rope_theta":10000,"partial_rotary_factor":0.5,"mrope_section":[2,1,1],"mrope_interleaved":true}
add input
lm_head
```

- `causal_conv1d kernel_size=4` applies a depthwise convolution with left padding.
  DeltaNet already includes this operation on its projected Q/K/V channels.
- `gated_deltanet` uses one recurrent memory per value head. The number of
  value heads must be a multiple of the number of key heads.
- `packed_gate=true` reads a gate beside each query head. With `qk_norm=true`,
  `centered_qk_norm=true` learns separate query and key scales.
- Multimodal RoPE divides rotary pairs among time, height and width. The three
  `mrope_section` counts must sum to the number of pairs. Text uses the same
  position on all axes. Python callers can supply distinct coordinates through
  `model(token_ids, position_ids=positions)` with shape `[3, batch, sequence]`.
  This does not add image or video input to the CLI.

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

The [four-layer example](examples/muse-text.txt) in the source checkout runs
three local layers and one global layer with random weights. The input crosses the eight-token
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
`model.json` and run `radium model.json --backend torch --chat --text "Hello"`.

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

The [byte-tokenizer demo](text-demo.rad) in the source checkout accepts
UTF-8 text. These one-shot commands use seeded random weights and run
directly without saving an engine.

```sh
radium text-demo.rad --backend torch --chat --text "Hello" --max-new-tokens 8
radium demo.rad --backend torch --chat 1 2 3
```

</details>

## Current scope

- Automatic recipes cover supported dense Llama and Qwen2-family decoders,
  including Qwen2.5, plus experimental dense Qwen3.5 and Muse Glimmer text decoders.
- Use floating-point safetensors for folder builds. GGUF, quantized weights,
  image input and video input are unsupported.
- Compilation writes Python code. Weight contents and device availability
  are checked when the engine runs. Run a prompt to verify a new checkpoint.
- Generation recomputes the full prefix for each token. There is no KV cache,
  request batching or serving scheduler.

## Tests

Run the tests from the source checkout after setup. Hardware-specific
tests skip when the required device is unavailable.

```sh
source .venv/bin/activate
python3 -m unittest discover -s tests
```

To compile a fresh engine and run eight formatted questions against the
cached Llama checkpoint, use the model checker. It formats the prompts
for the instruction model and stops at the end token, so its replies can
differ from the plain-text interactive prompt.

```sh
python3 tests/check_models.py unsloth/Llama-3.2-1B-Instruct --backend torch
```

On Apple silicon, run the same check on the GPU with Atomic.

```sh
python3 tests/check_models.py unsloth/Llama-3.2-1B-Instruct --backend atomic
```

With a compatible Transformers installation, add `--reference` to compare
the generated tokens with the reference model.
