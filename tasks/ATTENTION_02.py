"""oneDNN LLaMA-2-7B-style prefill shape, causal CPU SDPA."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _attention_task import export

globals().update(export("ATTENTION_02", "causal_prefill", (1, 32, 32, 512, 512, 128), causal=True))
