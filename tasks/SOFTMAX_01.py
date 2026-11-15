"""Public CPU benchmark shape [128, 128], row-wise FP32 Softmax."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_softmax_task import export
globals().update(export("SOFTMAX_01", "rows128_cols128", 128, 128))
