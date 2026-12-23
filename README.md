# Radium

Radium is a compiler that turns a Hugging Face model definition or a custom layer recipe into a **model adapter**. An adapter is the source code that tells an inference engine how to build the model's layers and connect them to its weights.

Radium exports one Python file for SGLang or one C++ file for llama.cpp. It reuses an existing adapter when one matches or builds one from supported layers. The inference engine runs the model and handles chat.

## Install

Install with `curl` from a directory where you want to keep the new `Radium` folder.

```sh
mkdir Radium &&
  curl -fsSL https://github.com/saturn-acc/Radium/archive/refs/heads/main.tar.gz |
  tar -xz -C Radium --strip-components=1 &&
  ./Radium/setup
```

Or clone with Git.

```sh
git clone https://github.com/saturn-acc/Radium.git
cd Radium
./setup
```

Keep the `Radium` folder in place. If setup updates your shell path, open a new terminal. Run `radium --version` to verify the installation.

## Compile a model

```sh
# Export a Python adapter for SGLang
radium HuggingFaceTB/SmolLM2-135M-Instruct --backend sglang -o smollm.py

# Export a C++ adapter for llama.cpp
radium HuggingFaceTB/SmolLM2-135M-Instruct --backend llama.cpp -o smollm.cpp
```

Radium prints the full path to the adapter when it finishes. Without `-o`, it chooses a filename in the current directory.

## Command reference

```text
radium MODEL [--backend BACKEND] [-o FILE] [--offline]
```

`MODEL` can be a Hugging Face ID, cached model name, local directory, `config.json`, or recipe file. SGLang and llama.cpp also accept GGUF files.

### Backends

| `--backend` | Output |
| --- | --- |
| `sglang` (default) | Native SGLang model adapter in Python |
| `llama.cpp` | Native llama.cpp model adapter in C++ |

### Export options

| Option | What it does |
| --- | --- |
| `-o FILE`, `--output FILE` | Set the output path. Use `.cpp` for llama.cpp and `.py` for SGLang. |
| `--offline` | Use only local files and cached models. |
| `--weights VALUE` | Find weights by cached model ID, local name, file, shard index, or folder. |
| `--checkpoint PATH` | Use a local safetensors checkpoint instead of `--weights`. |
| `--weight-map FILE` | Map Radium parameter names to checkpoint tensor names with a JSON file. |
| `--model-config FILE` | Read layer dimensions from a separate configuration file for a recipe. |
| `--llamacpp-reference` | Copy an existing llama.cpp adapter for reference. Use with `--backend llama.cpp` and omit `-o`. |

Use separate weights, checkpoints, and weight maps only with SGLang recipes.

### Explore models and commands

| Command | What it shows |
| --- | --- |
| `radium` | Welcome screen and default output folder |
| `radium --help` or `radium -h` | Command syntax and options |
| `radium --version` | Installed version |
| `radium --logo` | Terminal logo |
| `radium --list` | Cached Hugging Face models |
| `radium --sglang-adapters [NAME]` | SGLang adapters, optionally filtered by name |
| `radium --llamacpp-adapters [NAME]` | llama.cpp adapters, optionally filtered by name |
| `radium --sglang-blocks [NAME]` | Available SGLang layers or the arguments for a named layer |
| `radium --llamacpp-blocks` | Available llama.cpp layers for custom recipes |
