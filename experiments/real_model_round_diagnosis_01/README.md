# Real model round diagnosis 01

Purpose: isolate the surprising all-failed ARM round and determine whether the failure came from the generated C source, the sweep/materialization path, or role-request token growth.

Each experiment command is intentionally bounded below 10 seconds. The experiments use saved model artifacts and synthetic role state; they do not call the model service or mutate formal `runs/` state.

- `scripts/token_growth.py`: measures request estimates across synthetic round histories and checks recent/older bounds.
- `scripts/candidate_static_check.py`: checks the saved Coder source for SVE API misuse and parameter-grid macro coverage.
- `scripts/scan_materialization.py`: verifies that every grid point materializes the same candidate template with only the expected macro prefix.

The ARM replay evidence remains in the formal run directory; this directory contains only diagnosis inputs and derived results.

旧诊断脚本与原始诊断产物现统一归档到 Git 忽略的 `experiments/local/archive/`，本目录只保留历史说明与结果摘要；历史命令对应当时提交。
