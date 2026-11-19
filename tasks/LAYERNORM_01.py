"""KernelBench L1/40: frozen original-size FP32 CPU reference task."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _kernelbench_task import export

globals().update(export("LAYERNORM_01", 40, "layernorm"))
