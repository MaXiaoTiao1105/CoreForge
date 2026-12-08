# ARM hardware world-model probes and binary audit

This component is an independent diagnostic boundary. It does not change the
KernelBench search loop, candidate admission, timing decision, round budget, or
KernelShift entry point.

The probe runner compiles
`bench/harness/native/hardware_world_model_probes.cpp` with the candidate shared
library context:

```text
-O3 -march=native -std=c++17 -fPIC -shared
```

It exposes the SVE FMA peak, candidate-context microkernel geometries with
predicates and outer pointer variables, cache bandwidth, multi-row stride, B-strip
stride, and cold B-matrix traversal. Every child command has a timeout no greater
than 10 seconds. The runner binds CPU 80 by default when `taskset` is available,
sets the single-thread environment, records three raw samples per metric, and
returns `ok`, `partial`, or `unknown`. A `single` request selects one parameterized
probe without changing the source or the model.

```sh
python3 -m bench.harness.hardware_world_model_probes \
  --mode single --cpu 80 \
  --request-json probe.json --output probe-result.json
```

The snapshot includes the target fingerprint, CPU, SVE VL, GCC version, compiler
flags, probe-source SHA, shared-library SHA, runner SHA, raw samples, medians and
standard deviations. `world_model_compat` projects the grouped result into the
calibration shape accepted by `b070a75` without modifying historical files.

`bench.workflow.binary_audit.inspect_binary()` is a safe independent audit API and
CLI. It binds the shared-library SHA, objdump version and optional raw assembly.
It finds backward branch ranges that contain vector computation and reports hot
loop FMLA/LD1RW/DUP counts, hot-loop Z/P stack accesses, ABI Z/P saves and unknown
stack accesses separately. It tracks simple stack-pointer aliases such as
`add x2, sp, #...`, which is required for the U1 spill pattern. If objdump is
missing, disassembly fails, or no loop can be located, it returns `unknown` or
`partial` and never blocks normal evaluation.

```sh
python3 -m bench.workflow.binary_audit candidate.so \
  --output-dir audit --output audit.json
```

The static audit is intentionally not wired into `kernelbench_cpu.py` in this
increment. The later workflow integration can consume its structured evidence and
use the existing single Coder repair allowance for confirmed hot-loop spills.
