"""KernelBench L1/82: frozen original-size FP32 CPU reference task."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _kernelbench_task import export

globals().update(export("CONV2D_06", 82, "conv2d"))
