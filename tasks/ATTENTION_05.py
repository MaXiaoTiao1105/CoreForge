"""oneDNN non-square SDPA geometry with a CoreForge additive padding mask."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _attention_task import export

globals().update(export("ATTENTION_05", "padding_mask", (1, 2, 2, 64, 513, 64), masked_keys=16))
