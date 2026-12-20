#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
unset PYTORCH_ENABLE_MPS_FALLBACK
export PYTHONUNBUFFERED=1
mkdir -p build
{
    .venv/bin/python - <<'PY'
import ctypes
import platform
import torch
print("macOS", platform.mac_ver()[0], platform.machine(), "PyTorch", torch.__version__)
metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
available = bool(metal.MTLCreateSystemDefaultDevice())
print("Metal device:", available, "MPS built:", torch.backends.mps.is_built(), "MPS available:", torch.backends.mps.is_available())
if not available:
    raise SystemExit("macOS did not expose a Metal device to this process. Launch from a local Mac Terminal.")
if not torch.backends.mps.is_available():
    raise SystemExit("Metal is visible but this Python process cannot use PyTorch MPS.")
x = torch.tensor([[1., 4., 3.]], device="mps")
if (x * 2).sum().item() != 16:
    raise SystemExit("MPS arithmetic failed")
print("MPS arithmetic passed on", x.device)
from layers.atomic import atomic_argmax
ids = atomic_argmax(x)
torch.mps.synchronize()
if ids.device.type != "mps" or ids.item() != 1:
    raise SystemExit("Atomic argmax failed")
print("Atomic shader compiled and executed on", ids.device)
PY
    .venv/bin/python -m unittest discover -s tests -p test_atomic.py -v
    if [[ -x llama3.2-1b/check ]]; then
        ./llama3.2-1b/check --gpu-only "$@"
    fi
    echo 'GPU checks passed.'
} 2>&1 | tee build/gpu-check.log
