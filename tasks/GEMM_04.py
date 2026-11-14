"""Independent GEMM task: tall_1024x256."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_gemm_task import export
globals().update(export("GEMM_04", "tall_1024x256"))
