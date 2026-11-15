"""Public CPU benchmark shape [700, 23258], row-wise FP32 Softmax."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _single_softmax_task import export
globals().update(export("SOFTMAX_04", "rows700_cols23258", 700, 23258))
