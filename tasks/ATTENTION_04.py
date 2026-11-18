"""oneDNN LLaMA-3-8B-style GQA decode with four query heads per KV head."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _attention_task import export

globals().update(export("ATTENTION_04", "gqa_decode", (1, 32, 8, 1, 385, 128)))
