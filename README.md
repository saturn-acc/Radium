# Radium

Radium compiles a Hugging Face model definition, a GGUF file, or a custom layer recipe into **model adapter source code**. Choose `sglang` for a native Python adapter or `llama.cpp` for a native C++ adapter. You can also export an importable PyTorch model.

Each export writes one source file and prints its full path. The inference runtime handles loading weights, tokenization, sampling, and chat.

[Install](#install) · [Quick start](#quick-start) · [Backends](#backends) · [GGUF](#gguf) · [Custom recipes](#custom-recipes) · [Commands](#commands) · [Using the adapter](#using-the-adapter) · [Troubleshooting](#troubleshooting)

## Install

```sh
git clone https://github.com/saturn-acc/Radium.git
cd Radium
./setup
radium --version
```

`./setup` uses `uv` to create a Python 3.12 environment outside the repository. It downloads `uv` with `curl` if needed, installs Radium in editable mode, and links the CLI into the uv tool directory. Keep the checkout in place. If setup updates your shell path, open a new terminal before running `radium`.

On macOS, run setup on Apple silicon in a native arm64 terminal. If you already manage a Python environment, you can install from the checkout with `python -m pip install -e .`. You can export source without installing SGLang or building llama.cpp.

## Quick start

Export the same Hugging Face model for two runtimes. Run these commands from any directory after installation.

```sh
mkdir -p ~/radium-exports
cd ~/radium-exports
radium HuggingFaceTB/SmolLM2-135M-Instruct --backend sglang -o smollm.py
radium HuggingFaceTB/SmolLM2-135M-Instruct --backend llama.cpp -o smollm.cpp
```

The two adapters are now in `~/radium-exports`. For a Hub model ID, Radium looks for a cached definition first. When it needs a download, it requests only definition files such as `config.json`, `architecture.txt`, and `weight-map.json`. To download a specific weights file, use the [GGUF commands](#gguf).

Without `-o`, Radium writes to the current directory. For example, the second command would produce `HuggingFaceTB--SmolLM2-135M-Instruct-llamacpp-engine.cpp`. The `-engine` suffix is part of the filename. The file contains source code.

## Backends

| `--backend` | What you get | Default suffix for a Hub model |
| --- | --- | --- |
| `sglang` | Native SGLang runtime adapter with an `EntryClass` registration | `-sglang-engine.py` |
| `llama.cpp` | Native llama.cpp model loader and graph in C++ | `-llamacpp-engine.cpp` |
| `torch` (default) | PyTorch module with a `Model` class | `-engine.py` |
| `sgl` | PyTorch module that calls standalone SGL kernels for supported operations | `-engine.py` |
| `atomic` | PyTorch module with bundled Metal kernels | `-engine.py` |
| `mps` | PyTorch module targeting Apple MPS | `-engine.py` |

Use **`sglang`** to integrate with SGLang's model registry. **`sgl`** is a separate PyTorch target. Kernel targets can still use standard PyTorch operations. The native runtimes choose kernels according to their build, hardware, and model support. vLLM is currently unsupported.

### How Radium selects an adapter

- **Hugging Face definition** — Radium reads the configuration to identify the architecture. For supported standard models, llama.cpp export selects a bundled implementation. SGLang export can use a bundled implementation or assemble a graph from supported blocks.
- **GGUF** — Radium reads `general.architecture` and selects a matching bundled adapter for the chosen runtime. Different quantizations of one architecture can produce identical source.
- **Custom recipe** — Radium compiles your ordered layers and residual connections into a graph for the selected backend. Each backend supports its own set of blocks.

You can pass a local model directory, a direct path to `config.json`, a recipe, or an exact GGUF path. In a model directory, `architecture.txt` takes precedence over `config.json`. If you want a specific GGUF, pass its filename directly.

## GGUF

GGUF input works with `--backend llama.cpp` and `--backend sglang`. **The original weights stay unchanged.** Radium does not convert or requantize them.

For Muse Glimmer, the first command can download the full IQ2_M file into the Hugging Face cache. The second reuses it offline.

```sh
gguf='AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf'
radium "hf://$gguf" --backend llama.cpp -o muse-glimmer.cpp
radium "$gguf" --backend sglang --offline -o muse_glimmer.py
```

| Input | Where Radium looks |
| --- | --- |
| `./models/model.gguf` | Local file |
| `owner/repo/file.gguf` | Local path or exact file in the Hugging Face cache |
| `hf://owner/repo/file.gguf` | Cache first, then download if needed and permitted |

The compatibility command `radium hf download owner/repo/file.gguf --backend llama.cpp` also exports an adapter. Add `--offline` to prevent downloads. Use `radium --list` to inspect cached models. A cached configuration alone does not include weights.

## Custom recipes

This example works offline without a checkpoint. It defines a 256-token vocabulary, a hidden width of 128, and four attention heads.

```sh
cat > tiny.txt <<'EOF'
model vocab=256 width=128 heads=4
embedding
save input rmsnorm attention add input
save input rmsnorm swiglu add input
rmsnorm lm_head
EOF

radium tiny.txt --offline --backend sglang -o tiny_sglang.py
radium tiny.txt --offline --backend llama.cpp -o tiny.cpp
radium tiny.txt --offline --backend torch -o tiny_torch.py
radium tiny.txt --offline --backend sgl -o tiny_sgl.py
radium tiny.txt --offline --backend atomic -o tiny_atomic.py
radium tiny.txt --offline --backend mps -o tiny_mps.py
```

Read each line from left to right. `save input` stores the hidden state and `add input` adds it back after the intervening operations. Here, attention and the SwiGLU feed-forward layer each have a residual connection. The final normalization and `lm_head` produce vocabulary logits.

You can also place a recipe in `architecture.txt` beside a model's `config.json`, or put a `radium_recipe` string or an ordered `layers` array inside the configuration. Use the block commands below to check backend support.

## Commands

```text
radium MODEL [--backend BACKEND] [-o FILE] [--offline]
             [--weights VALUE | --checkpoint PATH] [--weight-map FILE]
             [--model-config FILE] [--llamacpp-reference]
```

### Inspect the compiler and model catalogs

```sh
radium                              # Show the welcome screen and output directory
radium --help                       # Show usage and options
radium --version                    # Print the installed version
radium --logo                       # Preview the terminal logo
radium --list                       # List locally cached Hugging Face models

radium --sglang-adapters            # List SGLang entry classes
radium --sglang-adapters MuseGlimmer
radium --sglang-blocks              # List supported recipe blocks
radium --sglang-blocks GPT2MLP      # Inspect a block's arguments
radium --llamacpp-adapters          # List llama.cpp architectures
radium --llamacpp-adapters muse-glimmer
radium --llamacpp-blocks            # List supported recipe blocks
```

Run inspection commands on their own. `radium -h` is shorthand for `radium --help`. A `?` in a block signature marks an optional argument. Set `NO_COLOR=1` to disable terminal colors.

### Export options

| Option | Purpose |
| --- | --- |
| `--backend NAME` | Choose a [backend](#backends). `llamacpp` and `llama-cpp` are aliases for `llama.cpp`. |
| `-o FILE`, `--output FILE` | Choose a filename ending in `.cpp` for llama.cpp or `.py` for other targets. Create the parent directory first. |
| `--offline` | Use local files and cached Hub snapshots only. |
| `--weights VALUE` | Resolve weights by cached model ID, local name, file, shard index, or directory. |
| `--checkpoint PATH` | Supply a local PyTorch or safetensors checkpoint. Choose either this or `--weights`. |
| `--weight-map FILE` | Map Radium parameter names to checkpoint tensor names in JSON. For the PyTorch loader, a list of source names joins tensors along dimension 0. |
| `--model-config FILE` | Read model dimensions from a separate `config.json` when compiling a recipe. |
| `--llamacpp-reference` | Copy the bundled llama.cpp source for a supported configuration or GGUF to `*-llamacpp-reference.cpp`. Requires `--backend llama.cpp` and chooses its own filename. |

Use checkpoint options for Python targets with compatible loaders. llama.cpp rejects separate weights, checkpoints, and weight maps. GGUF exports use the metadata and weights in the file itself. Omit all four checkpoint and configuration options for GGUF.

Older scripts can keep `--compile-only`. All exports already work in this mode.

## Using the adapter

**SGLang** — Integrate the Python file into a compatible SGLang model package. Check that the model's architecture name resolves to the exported `EntryClass`. Some adapters use relative imports and must live inside `sglang.srt.models`. Supply the matching weights, model configuration, and tokenizer to the runtime.

**llama.cpp** — For an existing architecture, compare the export with the matching file under `src/models/` in a compatible llama.cpp checkout. If you change the implementation, replace the corresponding source and rebuild. Adding a second copy can create duplicate definitions. For a custom recipe, register the generated `radium-…` architecture and factory, rebuild llama.cpp, and load a GGUF that matches the metadata and tensor layout documented at the top of the C++ file. The runtime's `-m` option takes the GGUF file.

**PyTorch targets** — Import `Model` from the exported file in an environment with the required dependencies. For example, after the recipe above, `from tiny_torch import Model` gives you the model class. Instantiate it and load matching trained weights with the module's `load_checkpoint` helper before inference.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `Missing input` for a Hub GGUF | Use the full `hf://owner/repo/file.gguf` URI on the first download. Check the filename and quantization. |
| Multiple GGUF files in a directory | Pass the exact file you want. |
| Unsupported architecture or missing graph | Search the adapter catalog. For a custom graph, supply an explicit recipe using supported blocks. |
| Output refused or replaced | Use a unique `-o` path for each target. Radium protects unrelated files and can overwrite recognized exports. |
| The command prints a path and exits | Compilation finished. Open the printed file to inspect the adapter. Radium has no chat mode. |
| Export succeeds but inference fails | Check the runtime version, architecture registration, weight format, quantization support, and available memory. Export alone does not test inference. |

## Source guide

| Area | Files |
| --- | --- |
| CLI and terminal output | [radium.py](radium.py), [radium_ui.py](radium_ui.py) |
| Model lookup, recipes, and checkpoints | [model_cache.py](model_cache.py), [model_config.py](model_config.py), [checkpoint.py](checkpoint.py) |
| PyTorch export and kernels | [model_export.py](model_export.py), [layers/](layers/), [layers/kernels/](layers/kernels/) |
| SGLang export | [sglang_export.py](sglang_export.py), [sglang_blocks.py](sglang_blocks.py), [sglang_recipes.py](sglang_recipes.py), [bundled adapters and license](layers/sglang_v1/) |
| llama.cpp export | [llamacpp_export.py](llamacpp_export.py), [llamacpp_gguf.py](llamacpp_gguf.py), [llamacpp_recipe.py](llamacpp_recipe.py), [bundled adapters and license](layers/llamacpp_v1/) |
