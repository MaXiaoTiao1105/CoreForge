"""Encoder-style SDPA shape from oneDNN, ported to FP32 CPU BHLD."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _attention_task import export

globals().update(export("ATTENTION_01", "encoder_noncausal", (1, 12, 12, 384, 384, 64)))
