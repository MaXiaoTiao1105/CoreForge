"""固定、可复现的首批 GEMM workload。

任务语义：C[M, N] = A[M, K] @ B[K, N]，FP32、连续 row-major、无转置。
正确性参考优先使用 PyTorch CPU；本机没有 PyTorch 时使用 NumPy 仅供
编译烟测，正式基线脚本会明确要求 PyTorch。
"""
from __future__ import annotations

import numpy as np

KERNEL_ENTRY = "gemm_f32"
PROTOTYPE = (
    "void gemm_f32(const float* A, const float* B, float* C, "
    "int M, int N, int K)"
)
TENSOR_SHAPES = {"A": ("M", "K"), "B": ("K", "N"), "C": ("M", "N")}
ARGS = [("A", "in"), ("B", "in"), ("C", "out"),
        ("M", "scalar"), ("N", "scalar"), ("K", "scalar")]

VARIANTS = [
    {"label": "square_256", "M": 256, "N": 256, "K": 256},
    {"label": "decode_1x4096", "M": 1, "N": 4096, "K": 4096},
    {"label": "tall_1024x256", "M": 1024, "N": 256, "K": 256},
    {"label": "tail_257x319x127", "M": 257, "N": 319, "K": 127},
]
SHAPES = VARIANTS[0]
TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}
REFERENCE_BACKEND = "pytorch_cpu_with_numpy_smoke_fallback"


def _shape(s):
    return int(s["M"]), int(s["N"]), int(s["K"])


def get_inputs(rng, s):
    m, n, k = _shape(s)
    # 保持数值范围稳定，避免不同 FP32 累加顺序产生不必要的误差放大。
    a = (rng.standard_normal((m, k)) * 0.1).astype(np.float32)
    b = (rng.standard_normal((k, n)) * 0.1).astype(np.float32)
    return {"A": a, "B": b}


def get_reference(inp, s):
    try:
        import torch

        torch.set_num_threads(1)
        with torch.inference_mode():
            a = torch.from_numpy(np.ascontiguousarray(inp["A"]))
            b = torch.from_numpy(np.ascontiguousarray(inp["B"]))
            out = torch.matmul(a, b).numpy().copy()
        return {"C": out}
    except ImportError:
        # 仅允许本机做候选编译/接口烟测；正式运行需由 baseline runner
        # 使用 PyTorch，并在结果中记录 backend。
        return {"C": np.matmul(inp["A"], inp["B"]).astype(np.float32)}


def FLOPS(s):
    m, n, k = _shape(s)
    return 2 * m * n * k


def BYTES(s):
    m, n, k = _shape(s)
    return 4 * (m * k + k * n + m * n)
