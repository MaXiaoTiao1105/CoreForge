"""oneDNN dilated_conv:23 geometry, with PyTorch dilation 3 and no bias."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _conv2d_task import export

globals().update(export("CONV2D_05", "grouped_dilated", (2, 192, 11, 11), 128, 3, 1, 1, 3, 2, False))
