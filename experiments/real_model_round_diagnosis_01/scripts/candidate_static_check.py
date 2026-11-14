#!/usr/bin/env python3
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "artifacts/Coder.source.c").read_text()
svmla = re.findall(r"\bsvmla_f32\s*\(", source)
svmla_x = re.findall(r"\bsvmla_f32_x\s*\(", source)
macros = sorted(set(re.findall(r"\bCF_[A-Z][A-Z0-9_]*\b", source)))
print({"svmla_f32_calls": len(svmla), "svmla_f32_x_calls": len(svmla_x), "macros": macros,
       "has_sve_guard": "__ARM_FEATURE_SVE" in source, "source_bytes": len(source)})
assert svmla and not svmla_x
assert all(name in source for name in ("CF_BLOCK_K", "CF_BLOCK_M", "CF_BLOCK_N", "CF_M1_BLOCK_N"))
