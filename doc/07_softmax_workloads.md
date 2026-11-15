# Softmax workload provenance

This stage migrates public CPU benchmark cases into four independent CoreForge
tasks. The shapes are public CPU benchmark examples; they are not claimed to be
the original KernelBench shape.

| CoreForge task | Shape | Public source | Source path / reference |
|---|---:|---|---|
| `SOFTMAX_01` | `[128, 128]` | PyTorch operator benchmark | `benchmarks/operator_benchmark/pt/softmax_test.py`, `softmax_two_dims_configs`, `dim=1` |
| `SOFTMAX_02` | `[32, 1024]` | PyTorch operator benchmark | same file and configuration list, `dim=1` |
| `SOFTMAX_03` | `[256, 1000]` | oneDNN benchdnn | `tests/benchdnn/doc/driver_softmax.md`, `FWD_D`, `f32`, `axis=1` example |
| `SOFTMAX_04` | `[700, 23258]` | PyTorch operator benchmark | `benchmarks/operator_benchmark/pt/softmax_test.py`, `softmax_two_dims_configs`, `dim=1` |

Verified upstream references:

- PyTorch: <https://github.com/pytorch/pytorch/blob/main/benchmarks/operator_benchmark/pt/softmax_test.py>, retrieved 2026-11-15; the file contains `[700,23258,1]`, `[128,128,1]`, and `[32,1024,1]` entries.
- oneDNN: <https://github.com/uxlfoundation/oneDNN/blob/main/tests/benchdnn/doc/driver_softmax.md>, retrieved 2026-11-15; the driver documents FP32 forward Softmax on axis 1 and the `256x1000` example.
- KernelBench: <https://github.com/ScalingIntelligence/KernelBench/blob/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level1/23_Softmax.py>, pinned at `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`; its semantic reference is `torch.softmax(x, dim=1)`, while its original shape is intentionally not run here.

The task contract is FP32, two-dimensional, contiguous row-major input, a
separate output buffer, and row-wise Softmax. Correctness uses fixed cases for
ordinary random values, equal values, large positive/negative values, a clear
peak, and a wide random range. In addition to elementwise tolerance, the
Harness checks finite nonnegative outputs and per-row normalization.

The implementation keeps the existing C11 candidate route and native driver
boundary. No GPU toolchain or oneDNN library is added to CoreForge.
