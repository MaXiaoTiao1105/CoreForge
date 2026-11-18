"""oneDNN LLaMA-2-7B-style MHA decode, all KV positions visible."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _attention_task import export

globals().update(export("ATTENTION_03", "mha_decode", (1, 32, 32, 1, 513, 128)))
