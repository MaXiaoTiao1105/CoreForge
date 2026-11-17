"""Shared contract for the four fixed FP32 row-wise Softmax tasks."""
from __future__ import annotations

import numpy as np

KERNEL_ENTRY = "softmax_f32"
PROTOTYPE = "void softmax_f32(const float* X, float* Y, int rows, int cols)"
TENSOR_SHAPES = {"X": ("rows", "cols"), "Y": ("rows", "cols")}
ARGS = [("X", "in"), ("Y", "out"), ("rows", "scalar"), ("cols", "scalar")]
SHAPE_KEYS = ("rows", "cols")
DRIVER_SOURCE = "softmax_driver.cpp"
OPERATOR = "softmax"
SEMANTICS = "Y = softmax(X, dim=1); FP32 contiguous row-major; output disjoint from input"
TOLERANCE = {"rtol": 2e-5, "atol": 2e-6}
REFERENCE_BACKEND = "pytorch_cpu_softmax_dim1_with_stable_numpy_smoke_fallback"
BASELINE_ENTRY = "at::softmax_out(dim=1)"


def _shape(s):
    return int(s["rows"]), int(s["cols"])


def get_inputs(rng, s):
    rows, cols = _shape(s)
    return {"X": (rng.standard_normal((rows, cols)) * 3.0).astype(np.float32)}


def _stable(x):
    x = np.asarray(x, dtype=np.float32)
    shifted = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(shifted, dtype=np.float32)
    return (e / np.sum(e, axis=1, keepdims=True, dtype=np.float32)).astype(np.float32)


def get_reference(inp, s):
    try:
        import torch
        torch.set_num_threads(1)
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(inp["X"], dtype=np.float32))
            return {"Y": torch.softmax(x, dim=1).numpy().copy()}
    except ImportError:
        return {"Y": _stable(inp["X"])}


def get_correctness_inputs(index, variant, base_seed, count):
    rows, cols = _shape(variant)
    cases = []
    for group in range(count):
        seed = base_seed + index * 100 + group * 7
        rng = np.random.default_rng(seed)
        if group == 0:
            x = (rng.standard_normal((rows, cols)) * 3.0).astype(np.float32)
        elif group == 1:
            x = np.full((rows, cols), 0.25, dtype=np.float32)
        elif group == 2:
            signs = np.where(np.arange(cols) % 2 == 0, 1.0, -1.0)
            x = np.broadcast_to(signs * 1000.0, (rows, cols)).copy().astype(np.float32)
        elif group == 3:
            x = np.full((rows, cols), -1000.0, dtype=np.float32)
            x[:, np.arange(rows) % cols] = 1000.0
        else:
            x = rng.uniform(-1000.0, 1000.0, (rows, cols)).astype(np.float32)
        cases.append(({"X": x}, seed))
    return cases


def validate_output(output, reference, variant):
    rows, cols = _shape(variant)
    values = np.asarray(output, dtype=np.float32).reshape(rows, cols)
    if not np.isfinite(values).all() or (values < -TOLERANCE["atol"]).any():
        return False, "softmax output is non-finite or negative"
    sums = values.sum(axis=1)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=5e-5):
        return False, "softmax rows do not sum to one"
    return True, ""


def FLOPS(s):
    rows, cols = _shape(s)
    return 5 * rows * cols


def BYTES(s):
    rows, cols = _shape(s)
    return 8 * rows * cols


def export(task_name, label, rows, cols):
    return {"TASK_NAME": task_name, "KERNEL_ENTRY": KERNEL_ENTRY,
            "PROTOTYPE": PROTOTYPE, "ARGS": ARGS, "TENSOR_SHAPES": TENSOR_SHAPES, "SHAPE_KEYS": SHAPE_KEYS,
            "DRIVER_SOURCE": DRIVER_SOURCE, "OPERATOR": OPERATOR,
            "SEMANTICS": SEMANTICS, "REDUCTION_DIM": 1, "LAYOUT": "row_major", "VARIANTS": [{"label": label, "rows": rows, "cols": cols}],
            "SHAPES": {"label": label, "rows": rows, "cols": cols},
            "TOLERANCE": TOLERANCE, "REFERENCE_BACKEND": REFERENCE_BACKEND,
            "BASELINE_ENTRY": BASELINE_ENTRY, "get_inputs": get_inputs,
            "get_correctness_inputs": get_correctness_inputs, "get_reference": get_reference,
            "validate_output": validate_output, "FLOPS": FLOPS, "BYTES": BYTES}
