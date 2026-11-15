"""Public CPU benchmark shape [32, 1024], row-wise FP32 Softmax."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_softmax_task import export
globals().update(export("SOFTMAX_02", "rows32_cols1024", 32, 1024))
