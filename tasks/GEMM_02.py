"""Independent GEMM task: square_256."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_gemm_task import export
globals().update(export("GEMM_02", "square_256"))
