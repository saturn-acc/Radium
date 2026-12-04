# Radium

Radium is a prototype for assembling inference graphs from short, declarative
model descriptions. A `.rad` file is plain UTF-8 text with a small grammar.
Python builds the graph and PyTorch supplies reusable operations.

```text
model vocab=32 width=16 heads=4
embedding
rmsnorm
attention
rmsnorm
lm_head
```

## Run the example

Use Python 3.10+ with PyTorch 2.5+ installed.

```sh
python3 radium.py demo.rad 1 2 3
```

The prototype traces the graph with PyTorch FX and returns next-token logits.
The attention block uses PyTorch's causal scaled dot-product attention and adds
a residual connection. The example uses randomly initialized weights and token
IDs so it can run without downloads. These logits serve as a smoke test.

Checkpoint loading, tokenization, MoE, KV caching, and production serving are
outside the current prototype.
