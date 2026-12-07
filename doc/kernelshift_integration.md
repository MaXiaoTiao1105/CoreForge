# KernelShift evaluator bridge

The `codex/kernelshift-integration` branch adds a small bridge around the
released KernelShift evaluator. CoreForge writes a candidate in KernelShift's
solution format, invokes the official `bench.cli`, and normalizes the
per-workload correctness and expert-relative timing results. Existing
KernelBench L1 entry points and run records are unchanged.

## Prerequisites

Keep the KernelShift checkout and dataset outside the CoreForge source tree.
Follow the upstream installation instructions for Python dependencies and the
dataset. The evaluator needs a target machine whose ISA matches the requested
`--isa` value.

## One-task entry point

The entry point is `bench/run_kernelshift.py`. It accepts an existing solution
or replaces `kernel.cpp` in a reference-scalar solution with a CoreForge
candidate.

```sh
python3 bench/run_kernelshift.py \
  --repo-root /path/to/kernel-shift \
  --dataset-root /path/to/bench-trace \
  --dataset kleidiai \
  --definition gemm_fp32_n512_k512 \
  --seed-solution reference-scalar_gemm_fp32_n512_k512 \
  --source /path/to/kernel.cpp \
  --isa sve \
  --baseline-author baseline-kleidiai \
  --collect-baseline \
  --run-root /path/to/run/kernelshift-trace \
  --output-dir /path/to/run/kernelshift-result
```

`--run-root` creates an isolated trace-root snapshot. KernelShift's baseline
traces and candidate solution records stay inside that run. The snapshot uses
hard links for immutable files when the source and run roots share a filesystem.

`--workload-axes M=1` is available for a quick local smoke test. A filtered run
is diagnostic and must not be reported as the official task score. The official
score requires every workload in the definition and the expert baseline for the
selected ISA.

The normalized result is written to `result.json` when `--output-dir` is set.
It records the task, solution source identity, workload counts, per-workload
statuses, timing values, and the geometric mean of parsed speedups.

## Local bridge test

The unit tests use a fake evaluator command and do not require ARM hardware.
An end-to-end smoke test can use the public `gemm_fp32_n512_k512` definition on
an Apple Silicon development machine with the reference-scalar solution as the
temporary denominator. This checks the CoreForge-to-KernelShift handoff and
correctness path. It does not measure the official SVE expert baseline.

```sh
python3 -m unittest tests.test_kernelshift_adapter -v
```
