"""Independent GEMM task: decode_1x4096."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_gemm_task import export
globals().update(export("GEMM_03", "decode_1x4096"))
