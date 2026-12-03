# P1/P2 context completion validation

Base: f305607 (includes accepted 6e96457). Branch: codex/planner-context-completion. Target: armv8_sve_codex. Date: 2026-11-17.

Purpose: supply complete relevant local kernel logic and external tensor contracts, preserving scheduling/admission rules; execute a fresh three-round real-model run from repository naive source.

Inputs: plain loops, separate microkernels, macros/pointers/SVE/workspace, conditional macros, GEMM_01-05 and SOFTMAX_01-04. Criteria: traceable necessary logic, explicit unknown/degradation, correct external shape/element strides, isolated role input and source SHA.

## Implementation and automated validation

Tree-sitter follows lexical dependencies from the ABI entry, retaining complete local functions, macros, file-scope declarations, headers, original lines and enclosing conditional headers. Multiple definitions of a required macro remain visible. It does not evaluate preprocessing, indirect calls or aliasing. Parse errors retain recoverable complete functions as partial; a missing entry yields unknown. Calls without local definitions and internal layout uncertainty are explicit. Access expression summaries show at most eight expressions; complete accesses remain in local_context. Unrelated helpers are excluded.

Task-owned TENSOR_SHAPES supplies external shapes; task_view expands actual per-workload dimensions and contiguous element strides, dtype/item size, layout, access and broadcast/transpose. Packed buffers and runtime internal strides must be understood from code, not invented from external shapes.

130 ARM tests passed. Tests run per module with `timeout 10s python3 -m unittest discover -s tests -p test_<module>.py -v`; four native driver tests run individually as `timeout 10s python3 -m unittest test_native_driver.NativeDriverTests.<method> -v` from tests/. After the final conditional-macro change, the five context, sixteen role-context and eight single-candidate tests passed again. Full logs remain under ARM artifacts/; compact results are in test_results.json. Existing stage order, fixed plans, budget/failure accounting, repairs, double confirmation, best protection and source integrity regressions pass.

## Request comparison

Three original run_04 Planner requests were rebuilt with the same parent sources and new context/task contract. Derived requests do not modify historical metadata. All original requests were partial and included some computation; no causal claim about old candidate regression follows. New requests remain partial but contain complete relevant helpers and entry logic.

| Request | Old offline estimate | New offline estimate | Old provider input |
|---|---:|---:|---:|
| round 1 / P1 | 4690 | 10754 | 4061 |
| round 2 / P2 | 4387 | 10456 | 3779 |
| round 3 / P1 | 5492 | 9801 | 4667 |

New numbers are offline estimates, not actual provider usage. The required complete helpers and multiple reachable paths increase input. The 2k reference remains soft and overages are marked; required computation is not truncated. Compact comparison is in context_comparison.json; derived requests remain in ARM artifacts/.

## Fresh naive run

GEMM_02/run_05: CPU 0, one thread, explicit three rounds, gpt-5.6-sol/high. Command:

```sh
python3 -u bench/run_task.py --task tasks/GEMM_02.py --start-source tests/fixtures/candidates/gemm_naive.c --round-budget 3 --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0 --timeout 8
```

Naive source SHA-256: 0c9ec49f823f5d8cb9fbceaf24c1e3f9b7005f6e1e784eb0086edc62d936f826. Fresh start validation passed; independent start/admission/loop do not reuse old optimized best/start.

The first three Supervisor requests failed before any optimization round because the ARM proxy had no working tunnel. A bounded 3s direct connection check also timed out. An endpoint-restricted local CONNECT relay and temporary SSH reverse forward restored HTTPS connectivity without disabling TLS verification. Connectivity checks use outer timeout 10s / curl max-time 8s and are saved under artifacts/network_*.log. The same run is resumed, preserving failed attempts and original start; no candidate budget was consumed. Credentials are injected only into process memory. The relay script contains no credential and is outside the repository.

## Completed real-model results

All three rounds completed (3/3). All final candidates passed preflight and five correctness seeds (1000/1007/1014/1021/1028), with maximum absolute error 0; naive start maximum absolute error was 1.7881393432617188e-7, within atol=1e-5 / rtol=1e-4. Timing used native_operator_v1, nine samples, matched CPU 0 / one thread and the existing Harness protocol.

| Round | Route / Planner | Implemented plan | First measurement ms | Outcome |
|---|---|---|---:|---|
| 1 | blocked_ikj / P1 | 4-row x 4-vector SVE tile, KC=256, KU=2, no packing | 0.915017 | confirmed_improvement |
| 2 | blocked_ikj / P1 | 6-row x 4-vector tile, dedicated final 4-row path, KU=2 | 0.928970 | confirmed_improvement |
| 3 | blocked_ikj / P1 | 256-cube / VL=8 guarded fast path, increasing pointers and KU=4, generic fallback | 0.965940 | improvement_unconfirmed; preserve round-2 best |

First round call sequence after connection recovery: Supervisor -> P3 -> Supervisor -> P1 -> Coder -> Coder repair. The first Coder used enum names conflicting with materialized CF_* macros; one compile-preflight repair fixed it without changing the plan. Rounds 2 and 3: Supervisor -> P1 -> Coder, no repeated P3/after_route Supervisor. No runtime repair. Coder calls per round, across all attempts: 2 / 1 / 1, below the unchanged maximum of three. No P4, parameter grids, route-template substitution or old-run optimized start.

Both accepted rounds used two confirmations in opposite orders (best / candidate ms):

- Round 1: 13.623831 / 0.917294; 13.671054 / 0.919041.
- Round 2: 0.933963 / 0.928108; 0.949893 / 0.926136.
- Round 3: 0.989665 / 0.949714; 2.031584 / 2.047795. The second comparison failed, so it was not accepted. Both sides slowed markedly in that comparison; the cause was not diagnosed here.

Round-2 stored time exceeds round-1's earlier stored time (0.919041 ms); acceptance compares same-condition remeasurements, not stale historical times. This experiment does not establish monotonic timing across sessions or a causal speedup from the context change.

Final best: d4c224558636c60c789975d205952c61c1d1c579da437b7946d8e7e8a7258c90, 0.926136 ms; naive start 13.143299 ms, 14.191550x; contemporaneous PyTorch 0.703074 ms, 0.759148x. The final candidate does not outperform PyTorch. Start remains its original immutable SHA; round 3 did not overwrite best. Source/plan correspondence was checked for tile dimensions, K unroll, condition guards, no packing/workspace and retained fallback; no instruction-level spill or PMU-cause claim is made.

## Actual context and cost

| Round | Planner | Parse status | Offline input estimate | Actual provider input | Actual provider output |
|---|---|---|---:|---:|---:|
| 1 | P1 | parsed | 3426 | 2834 | 4027 |
| 2 | P1 | parsed | 8289 | 7691 | 3717 |
| 3 | P1 | parsed | 12241 | 11480 | 5877 |

Actual requests were checked against selected parent SHA and local source excerpts. Planner input excludes facts, global workloads/version table, round budget, correctness adjudication and route-failure counters. Every request loads its own role prompt; only Coder has sources full text. Necessary helpers grow input as candidates become larger. All three Planner inputs exceed the 2k soft reference; this is recorded rather than hidden by truncation. P2 was verified by automated microkernel/macro/pointer/SVE/workspace/task-contract examples and the historical derived request; Supervisor selected P1 in all real rounds, so this run does not exercise a real P2 response. Existing route switching/forced switching regressions pass; this live run only exercised initial route selection and continuation.

15 recorded call attempts: 12 successful real responses and 3 connection failures. Known actual usage: 69,754 input + 50,681 output = 120,435 tokens. Usage for the three connection failures is unknown, not zero. Cumulative role time 939.709s; summed round-inclusive wall time 1153.762s, excluding initial start/admission and failed pre-recovery startup intervals. Inclusive and child-stage times are not added together. No monetary estimate is made without provider billing rates.

Compact per-round decisions, measurements, confirmations, source references and cost are in results.jsonl; live_summary.json contains aggregate facts. Full original requests/responses, candidate snapshots, preflight and measurement logs remain in ARM run_05, with an unchanged Mac viewing copy under runs/. Historical runs are retained. Temporary network relay has been stopped. Credentials were not written to project artifacts. Formal runs are not diagnostic experiments; candidate subprocesses retain Harness timeout limits.
