"""PyTorch v2.8.0 long CPU Conv2D with batch and stride 2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _conv2d_task import export

globals().update(export("CONV2D_03", "batch_stride2", (4, 128, 32, 32), 256, 3, 2, 0, 1, 1, True))
