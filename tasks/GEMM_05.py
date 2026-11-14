"""Independent GEMM task: tail_257x319x127."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_gemm_task import export
globals().update(export("GEMM_05", "tail_257x319x127"))
