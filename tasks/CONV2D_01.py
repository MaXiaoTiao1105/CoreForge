"""PyTorch v2.8.0 short CPU Conv2D, biased 3x3."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _conv2d_task import export

globals().update(export("CONV2D_01", "conv3x3", (1, 256, 16, 16), 256, 3, 1, 0, 1, 1, True))
