"""KernelBench L1/12: frozen original-size FP32 CPU reference task."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _kernelbench_task import export

globals().update(export("ROW_SCALE_01", 12, "row_scale"))

# Candidate ABI bridge; retain the official input generator and reference forward.
REFERENCE_ONLY = False
OPEN_ALGORITHM_ROUTES = True
SHAPES.update(N=4096, M=4096)
KERNEL_ENTRY = "row_scale_f32"
PROTOTYPE = "void row_scale_f32(const float* A, const float* B, float* output, int N, int M)"
ARGS = [("A", "in"), ("B", "in"), ("output", "out"), ("N", "scalar"), ("M", "scalar")]
SHAPE_KEYS = ("N", "M")
TENSOR_SHAPES = {"A": ("N",), "B": ("N", "M"), "output": ("N", "M")}
BROADCAST_BUFFERS = ("A",)
DRIVER_SOURCE = "row_scale_driver.cpp"
DRIVER_HEADERS = ("allocated_output_driver.h",)
BASELINE_ENTRY = "at::mul(A.unsqueeze(1), B)"
CONTRACT_SOURCE = str(Path(__file__).with_name("_kernelbench_task.py"))
ALLOCATES_OUTPUT = True
START_PREFLIGHT = True
FLOPS = lambda s: s["N"] * s["M"]
BYTES = lambda s: 4 * (s["N"] + 2 * s["N"] * s["M"])
