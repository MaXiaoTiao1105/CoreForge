"""Helpers for stable one-workload GEMM task definitions."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def base_task():
    path = Path(__file__).with_name("GEMM_01.py")
    spec = importlib.util.spec_from_file_location("coreforge_gemm_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load base GEMM task: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(task_name: str, label: str):
    base = base_task()
    variant = next(item for item in base.VARIANTS if item["label"] == label)
    return {
        "TASK_NAME": task_name,
        "KERNEL_ENTRY": base.KERNEL_ENTRY,
        "PROTOTYPE": base.PROTOTYPE,
        "ARGS": base.ARGS,
        "TENSOR_SHAPES": base.TENSOR_SHAPES,
        "VARIANTS": [dict(variant)],
        "SHAPES": dict(variant),
        "TOLERANCE": base.TOLERANCE,
        "REFERENCE_BACKEND": base.REFERENCE_BACKEND,
        "get_inputs": base.get_inputs,
        "get_reference": base.get_reference,
        "FLOPS": base.FLOPS,
        "BYTES": base.BYTES,
    }
