# Softmax migration results

The four Softmax tasks were initialized and evaluated on `armv8_sve_codex`
with one thread, CPU `0`, PyTorch `2.8.0+cpu`, and an explicit three-round
budget per task. Formal run artifacts remain under the target machine's
`runs/armv8_sve_codex/SOFTMAX_0X/` directories.

| Task | Shape | Valid start | Round outcomes | Final best vs PyTorch |
|---|---:|---|---|---:|
| `SOFTMAX_01` | `[128,128]` | yes | confirmed, confirmed, confirmed | `1.892x` |
| `SOFTMAX_02` | `[32,1024]` | yes | confirmed, confirmed, not faster | `1.766x` |
| `SOFTMAX_03` | `[256,1000]` | yes | not faster, confirmed, unconfirmed | `1.634x` |
| `SOFTMAX_04` | `[700,23258]` | yes | not faster, not faster, invalid candidate | `0.586x` |

The final best is updated only after the existing two-pass confirmation. The
invalid SOFTMAX_04 candidate was retained as a failed attempt and did not
replace its best source. SOFTMAX_03 used one preflight repair; SOFTMAX_04 used
preflight repair in rounds 1 and 3. No runtime repair was needed.

The model-call totals recorded in `calls.jsonl` are:

| Task | Calls | Provider input tokens | Provider output tokens | Model-call seconds |
|---|---:|---:|---:|---:|
| `SOFTMAX_01` | 9 | 33,871 | 47,175 | 956.7 |
| `SOFTMAX_02` | 11 | 40,024 | 54,318 | 1,021.3 |
| `SOFTMAX_03` | 12 | 43,930 | 52,844 | 1,000.9 |
| `SOFTMAX_04` | 11 | 38,016 | 66,998 | 1,271.1 |

The sum of per-round process wall times was approximately 1,158.0 s,
1,188.8 s, 1,078.2 s, and 1,441.0 s for SOFTMAX_01–04 respectively. These
walls include model waiting, orchestration, and serial ARM evaluation; model
call seconds are cumulative and must not be added as a batch wall time. The
round loop now preserves the first batch start across resumed invocations and
stores monotonic and epoch timestamps separately.

The ARM regression suite passed 103 tests after the migration. The first
SOFTMAX_04 start exposed FP32 sum error at this width; the baseline candidate
was corrected to accumulate the normalization sum in `double`, then passed
with maximum absolute error below `7e-6`. The model API key is never stored in
the repository or run artifacts.
