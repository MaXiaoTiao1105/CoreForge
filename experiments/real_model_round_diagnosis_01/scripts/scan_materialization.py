#!/usr/bin/env python3
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bench"))
import sweep

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "artifacts/Coder.source.c").read_text()
card = sweep.Strategy(
    schema_version=1, task="GEMM_01", planner="P1", parent="best", status="propose",
    algorithm="diagnostic", layout="row_major", changes=["diagnostic"],
    parameter_grid={"CF_BLOCK_K": [64, 128], "CF_BLOCK_M": [4, 8]},
    expected_impact="diagnostic", risks=["diagnostic"], validation="diagnostic")
rows = []
for params in sweep.expand_grid(card):
    materialized = sweep.materialize(source, params)
    rows.append((params, hashlib.sha256(materialized.encode()).hexdigest(), materialized.count("#define")))
print({"configurations": len(rows), "unique_sources": len({row[1] for row in rows}),
       "macro_prefixes": sorted({row[2] for row in rows})})
assert len(rows) == 4 and len({row[1] for row in rows}) == 4
assert all(row[2] == len(card.parameter_grid) + 4 for row in rows)
