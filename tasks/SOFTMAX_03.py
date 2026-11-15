"""Public CPU benchmark shape [256, 1000], row-wise FP32 Softmax."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_softmax_task import export
globals().update(export("SOFTMAX_03", "rows256_cols1000", 256, 1000))
