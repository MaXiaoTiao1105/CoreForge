"""PyTorch v2.8.0 short CPU pointwise Conv2D."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _conv2d_task import export

globals().update(export("CONV2D_02", "pointwise", (1, 256, 16, 16), 256, 1, 1, 0, 1, 1, True))
