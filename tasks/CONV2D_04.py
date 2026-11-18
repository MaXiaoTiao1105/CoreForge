"""MobileNet conv2_1/dw geometry from oneDNN, FP32 NCHW without bias."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _conv2d_task import export

globals().update(export("CONV2D_04", "mobilenet_depthwise", (1, 32, 112, 112), 32, 3, 1, 1, 1, 32, False))
