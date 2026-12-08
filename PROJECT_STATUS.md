# Radium project status

Radium compiles a short model architecture recipe into a single runnable Python
file, `model.py`. The generated engine can load a compatible checkpoint, use
its tokenizer, and take questions at a terminal prompt. The prototype runs on
CPU. The end goal is to compile and run Inkling 2 Mini from its released
checkpoint.

## Run the prototype

```sh
python3 -m pip install .
radium architecture.txt
python3 model.py
```

Type at the `You:` prompt and enter `/exit` to quit. Each prompt starts a fresh
generation. The demo uses a byte tokenizer and randomly initialized weights,
so its output checks the pipeline and may be unreadable. With token IDs,
`python3 model.py 1 2 3 --max-new-tokens 4` prints four generated IDs.

For a supported architecture with matching trained weights, compile its recipe
and then give the generated engine the checkpoint directory:

```sh
radium architecture.txt --model-config ./checkpoint/config.json
python3 model.py --checkpoint ./checkpoint
```

The sample recipe must be replaced with one that matches the training
architecture for a real checkpoint. Install `safetensors` for safetensors
weights and `tokenizers` for `tokenizer.json`.

## How compilation and inference work

1. **Parse the recipe.** A `.txt` recipe names supported blocks in execution
   order. For example, `tokenizer rmsnorm attention mlp rmsnorm` describes
   normalization, an attention and MLP stage, and a final normalization.
   `tokenizer` marks the input boundary. Radium inserts an embedding and an
   output projection when omitted.
2. **Resolve model settings.** The model config supplies dimensions and
   settings such as vocabulary size, hidden size, query and KV head counts,
   head dimension, normalization epsilon, feed-forward width, and expert
   counts. Radium can read Hugging Face-style fields from a checkpoint
   `config.json`, including a nested `text_config`. The recipe still supplies
   the order and number of block occurrences.
3. **Build the execution plan.** A `.txt` recipe can use `save input rmsnorm attention add input`
   to preserve the input across normalization and add it to the attention update.
   Inside a `save input`/`add input` pair, blocks execute in order. Outside a pair, adjacent attention and
   dense or gated feed-forward blocks receive the same input. Radium adds
   their updates to the residual once. These are independent branches in the
   model. The runtime currently uses the default device stream.
4. **Generate `model.py`.** The command embeds the configured layer
   constructors, forward pass, checkpoint loader, and token generation loop
   in one file. This is source-to-source compilation. Python runs the Radium
   compiler and later runs the generated engine. The generated file uses
   PyTorch, with optional SGLang kernels, independently of the compiler repo.
5. **Run inference.** The generated engine tokenizes a prompt, computes
   logits, picks a token, and repeats up to `--max-new-tokens`. The current
   engine recomputes the full token prefix at each step.

## Implemented

| Area | Current implementation |
|---|---|
| Compiler inputs | Block recipes in `.txt`, legacy `.rad` specs, and Radium JSON configs. Free-form English translation is a future frontend. |
| Model blocks | Embedding, output projection, RMSNorm, LayerNorm, causal multi-head and grouped-query attention with optional config-driven RoPE, dense MLP, gated SwiGLU and GeGLU variants, and softmax top-k MoE. MoE currently evaluates every expert before weighting the results. |
| Compiler outputs | A standalone Python source file on disk. The internal compile API can also produce a PyTorch FX graph for inspection and testing. |
| Checkpoints | PyTorch state dicts, single safetensors files, and sharded safetensors. `--weight-map` maps names and can concatenate tensors such as separate Q, K, and V projections. The tensors must match the compiled architecture and use a supported floating-point dtype. |
| Tokenizer | Automatic lookup of `tokenizer.json` beside the checkpoint, with an explicit `--tokenizer` override and a byte-mode demo fallback. Prompts use plain text. |
| Generation | Interactive terminal prompts or direct token IDs, with greedy or top-p sampling. |
| CUDA backend | Adapters for SGLang FlashAttention, RMSNorm, fused gated activations, MoE routing, and top-p sampling. The compiled CUDA binaries come from the installed `sgl-kernel` wheel. Other kernel families are accessible to extensions through the loader. |

The CPU tests exercised the installed `radium` command, generated model
execution, parallel residual math, checkpoint loading and mapping, and
tokenizer discovery. Some SGLang call paths were exercised with CPU stand-ins.
The standalone SGLang RoPE kernel matched PyTorch on an RTX 4080 SUPER for
both split-half and interleaved rotation. Full-engine CUDA inference still
needs verification.

## Inkling 2 Mini end test

The target is to compile Mini's text decoder from a Radium recipe, load its
checkpoint and tokenizer, and generate text. These pieces are still pending:

- Shared-weight layer loops with state tracked for each pass.
- Mini's local and global attention variants, learned relative-position
  bias, attention sinks, causal convolution, and sigmoid expert routing.
- Loading the released mixed NVFP4 and MXFP8 weights and mapping them to the
  compiled graph.
- Matching reference logits on a tiny Inkling checkpoint before generating
  with the full checkpoint. The RTX 4080 is the planned CUDA development
  machine. The full checkpoint needs a separate memory and hardware plan.

Production serving also needs incremental decoding with KV and convolution
caches, sparse expert execution, request scheduling, and continuous batching.

## Source files

| File | Role |
|---|---|
| [architecture.txt](architecture.txt) | Example compiler input. |
| [radium.py](radium.py) | CLI, layer construction, and internal FX compile path. |
| [model_config.py](model_config.py) | Recipe parsing, config validation, and parallel grouping. |
| [model_export.py](model_export.py) | Python source emission and generated inference CLI. |
| [checkpoint.py](checkpoint.py) | Weight discovery, mapping, and validation. |
| [layers](layers/) | Model blocks and sampling. |
| [layers/sglang.py](layers/sglang.py) and [layers/kernels](layers/kernels/) | Kernel call adapters and the standalone kernel loader. |
| [pyproject.toml](pyproject.toml) and [setup.cfg](setup.cfg) | Python packaging and the `radium` command. |
| [model.py](model.py) | Generated engine for the current example. Recompiling the recipe replaces this file in the working directory. |
