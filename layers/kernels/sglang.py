"""Lazy access to reusable SGLang kernel modules for Radium extensions."""

from importlib import import_module
from types import ModuleType


KERNEL_FAMILIES = (
    "allreduce",
    "attention",
    "cutlass_moe",
    "elementwise",
    "expert_specialization",
    "flash_attn",
    "fused_moe",
    "gemm",
    "grammar",
    "hadamard",
    "kvcacheio",
    "mamba",
    "marlin",
    "memory",
    "moe",
    "quantization",
    "sampling",
    "spatial",
    "speculative",
    "top_k",
)


def load_kernel_family(name: str) -> ModuleType:
    """Load a standalone kernel module with its original upstream API."""
    if name not in KERNEL_FAMILIES:
        raise ValueError(f"Unknown SGL kernel family {name!r}. Choose from {', '.join(KERNEL_FAMILIES)}")
    return import_module(f"sgl_kernel.{name}")


def load_sgl_kernels() -> ModuleType:
    """Load the standalone package's public kernel exports."""
    return import_module("sgl_kernel")
