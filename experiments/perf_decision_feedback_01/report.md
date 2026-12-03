# Region perf and decision feedback validation

Base: 6997a69. Branch: codex/perf-decision-feedback. Target: armv8_sve_codex. Date: 2026-11-17.

Purpose: collect comparable diagnostic evidence, deliver it to isolated roles, and trace how public decisions use it. Preserve one fixed plan / one candidate per round, stage order, repair limits, timing/admission and best protection.

## Minimal implementation

Native GEMM and Softmax drivers gain an independent profile mode. After loading, allocation, setup and three warmups, perf stat control acknowledgement enables counters around exactly eight full operator calls; disable completes before output/checks. Three independent batches produce per-call medians and ranges. Loop/call/control-boundary overhead remains included; these are warmed end-to-end operator counters, including internal packing/allocation, not instruction-exact microkernel attribution. The three batches and eight calls are diagnostic protocol constants, not the explicitly supplied optimization-round budget. Official timing modes and nine-sample timing protocol are unchanged. Diagnostics execute separately after official timing.

On this target, generic cache-misses and L1-dcache-load-misses produced identical values in observed runs; they must not be counted as independent corroboration.

The target perf supports --control and --delay=-1. Actual cycles, instructions, cache-misses and L1-dcache-load-misses were collected. Per-event scheduling percentage is retained; unavailable events or scheduling below 99% are unknown for comparison. This is a diagnostic quality filter, not an acceptance threshold. Generic cache-misses is PMU-defined; cache counts do not prove bandwidth pressure, stalls or register spills. No Top-down or roofline model is introduced.

Region protocol, CPU/thread/workload, compiler/flags, PyTorch, host and driver/region source hashes must match for comparisons. Candidate/parent SHA binding is checked. Legacy process totals and mismatched or missing evidence do not generate comparable changes. Original batch counters stay on disk; model views contain compact derived data and limitations. Missing perf or control failures degrade to unknown and cannot change correctness/timing/admission.

Supervisor receives both confirmation comparisons, magnitude, sample count/range and median absolute deviation. It must distinguish acceptance from effect size and treat no forced switch as permission, not an optimization argument. P1/P2/P3 receive role-safe hypothesis/counter feedback, not global times, correctness adjudication or route-failure counters. Each real successful Supervisor/P3/Planner response contains a concise public basis: observation, hypothesis, predicted observation, strongest alternative, comparative reason, prior-attempt assessment and unknowns. Evidence references are JSON pointers validated against that exact request. Valid references establish existence, not causal correctness. Missing evidence permits labelled exploration. Historical mock formats remain supported; no extra model reflection call is added.

Planner basis is carried to Coder and saved with the round; actual measurements and diagnostic differences are linked to parent/candidate SHA in existing state/results records. Mechanism support is not automatically declared from faster timing or counter changes; subsequent public basis must assess the prediction. No generic compiler-analysis framework or database.

## Automated and bounded experimental checks

142 ARM tests passed: modules run individually with `timeout 10s python3 -m unittest discover -s tests -p test_<module>.py -v`; five native-driver cases run separately from tests/ with `timeout 10s python3 -m unittest test_native_driver.NativeDriverTests.<case> -v`. Maximum recorded automated-test command duration was 9.632s. After the final SHA-binding change, feedback, role-context, single-candidate and Supervisor-stage suites passed again.

New tests cover unsupported/multiplexed events, missing perf/timeouts, legacy and mismatched contexts, compact evidence, large versus small confirmation magnitudes, reference validation, actual role-input isolation, mandatory real-provider basis and native region/output correctness. Existing budget, stage, repair, source integrity and admission regressions remain valid.

Short experiment: compile a standalone probe with the same region header using `timeout 10s g++ -O2 -I bench .../gating_probe.cpp -o .../gating_probe`. Run with outer timeout 10s; collect() has timeout 2s per batch. Input differs only in zero versus ten million setup-loop iterations before the warmup/enable boundary. Expected criterion: setup work must not scale counted instructions. Observed per-call instruction medians 604672.125 versus 604801.75 (about 0.021% difference); all instruction counters scheduled 100%. This supports exclusion of the setup region, not zero boundary overhead. Probe sources/raw output remain in target artifacts/. An initial control-format mismatch was diagnosed and corrected before formal execution; no existing run was modified.

The shared Softmax driver was also compiled under a separate timeout 10s command, then its PyTorch profile mode was checked on a 3x7 input under timeout 10s: valid region counters and output matching a stable NumPy reference. This is a driver regression, not a new Softmax real-model run.

A validation batch wrapper initially hit its own 10s bound after completed modules; it was rerun with the bound on each independent test command. No over-limit experiment result was used as completed evidence.

## Real run

GEMM_02/run_06, CPU 0, one thread, explicit three rounds, gpt-5.6-sol/high, identical naive source SHA 0c9ec49f823f5d8cb9fbceaf24c1e3f9b7005f6e1e784eb0086edc62d936f826. Separate start/admission/loop, old runs preserved.

```sh
python3 -u bench/run_task.py --task tasks/GEMM_02.py --start-source tests/fixtures/candidates/gemm_naive.c --round-budget 3 --hw-profile profiles/armv8_sve_codex/hw_profile.json --cores 0 --timeout 8
```

Credentials injected only in process memory. Temporary endpoint-restricted SSH CONNECT relay preserves TLS verification and is outside the repository. Before the first candidate, attempt 1 was rejected for invalid P3 evidence pointers; attempt 2 exposed a missing nested DecisionBasis definition in the provider root-union schema adapter. Attempt 3 was interrupted before a candidate while fixing that adapter. The fix retains referenced schema definitions and has a new reference-closure regression. Same run/start/budget resumed; all original artifacts retained. Usage for interrupted/incomplete calls is unknown. Round 3 also rejected a Planner reference and a Supervisor numeric representation (0 versus 0.0). Evidence paths are now enumerated from actual request fields (bounded to 96), while existing existence checks remain. Numeric facts compare exact numeric values, retaining a strict boolean-versus-number distinction; wrong numeric values still fail. Regression and original-response replay passed without changing old artifacts or authoritative state. Two interrupted in-flight calls were recorded as connection failures with unknown usage. These delivery corrections occurred during validation; this run is not a controlled before/after policy benchmark.

## Completed three-round results

GEMM_02/run_06 completed 3/3 rounds from the exact repository naive source, independent start/admission/loop. All final candidates passed compile, ABI, symbols and minimum preflight, then all five correctness seeds; max absolute error was 0. No Coder repair was needed, one Coder response per completed round, no runtime repair. Both orders of confirmation were measured before each acceptance. No P4, parameter grid, parent-template replacement, cross-run optimized source retrieval or change to official timing/admission.

| Round | Route / role | Actual implementation | First measurement ms | Stored confirmed best ms |
|---|---|---|---:|---:|
| 1 | blocked_ikj / P1 | 32x32x32 tiles, SVE contiguous N, C load/store per K step | 2.586601 | 2.612581 |
| 2 | blocked_ikj / P2 | K-unroll=4, retain C vector across four K steps; same tile sizes | 1.379972 | 1.377233 |
| 3 | packed_gemm / P1 | in-call B packing, four-row SVE microkernel across K tile, workspace allocation/free included | 1.151837 | 1.149038 |

Confirmation pairs (parent / candidate ms), first best->candidate then candidate->best:

- Round 1: 13.732880 / 2.610314; 13.740038 / 2.612581.
- Round 2: 2.564743 / 1.390013; 2.563331 / 1.377233.
- Round 3: 1.426439 / 1.151668; 1.431995 / 1.149038.

Final SHA: 43185a7833d8fcff122961ea4ca1a7df79fa95b5a369578b33f3d95630c4d310. Final 1.149038 ms versus initial 13.104861 ms (11.405068x), contemporaneous PyTorch 0.776984 ms (0.676204x). This does not beat PyTorch or the prior run_05 stored best of 0.926136 ms. The measured best is about 24.1% slower than that historical result; different generated plans and measurement sessions prevent attributing the difference to the instrumentation or policy change alone.

## Did the evidence get used?

| Decision | Observed use | Assessment |
|---|---|---|
| Initial P3 / dispatch | References structure and bound per-call evidence, acknowledges unmeasured packing cost | Traceable, but after-route dispatch largely compares routes rather than demonstrating why P1 is preferable to P2 |
| Round-1 P1 | Predicts reduced cycles/instructions/L1 events from contiguous N, blocking and SVE | Predictions move in the observed direction; 32-sized tiles fitting cache do not establish an optimal microkernel |
| Round-2 Supervisor | Reads both approximately 80.99% confirmation gains and matching diagnostic changes; chooses P2 | Clearer result feedback, but the reason to select P2 over P1 remains incomplete |
| Round-2 P2 | Identifies C load/store inside each K step in actual source; tests four-step register retention against merely enlarging N tile | Concrete mechanism and within-route alternative; instructions/cycles improve, L1 events rise instead of fully matching the prediction |
| Round-3 Supervisor | Explicitly notices +5.29% L1 event change, distinguishes it from timing success and switches despite two accepted rounds | Demonstrates updating a public assessment using contrary evidence and preserving an alternative-route comparison; does not prove switching is generally optimal |
| Round-3 P3 / P1 | P3 labels packing as exploration; P1 compares packing alone with packing plus four-row register reuse | Benefits/costs are explicit; candidate tests a combination, so packing's individual causal benefit is not isolated |

Per-call diagnostic changes relative to the selected parent:

| Round | cycles | instructions | L1-dcache-load-misses |
|---|---:|---:|---:|
| 1 | -80.97% | -82.10% | -99.67% |
| 2 | -46.83% | -53.29% | +5.29% |
| 3 | -16.01% | -35.83% | -57.11% |

All compare records bind exact parent/candidate SHA and matching region context. Third-round role input includes prior hypotheses and counter changes but no global best time/correctness/route-counter adjudication. Supervisor additionally receives both confirmation magnitudes, ranges and MAD. Accepted public basis references were checked against original requests. Full original requests/responses are unchanged; source/plan correspondence was checked against saved candidate code. Counter direction supports predictions descriptively; no generated-assembly spill verification or causal decomposition was performed.

The final candidate and decision sequence show that evidence can reach the decision and inform a change of direction. They do not demonstrate a general improvement in optimizer performance. Role selection still sometimes lacks a direct P1-versus-P2 comparison. The independent choices of 32-sized tiles and later coupled packing/microkernel changes remain exploratory. No additional optimization was performed to force a positive benchmark outcome.

## Cost and reproducibility

28 recorded call attempts produced 25 responses with known usage; 3 error calls have unknown usage. Known actual tokens: 159712 input + 82546 output = 242258. The total includes partial/rejected attempts and the numeric-representation rejection, not only completed candidates. Cumulative role-call time 2912.988s; elapsed from first role start to final round end 3386.245s including pauses/restarts. Summed stored successful-attempt round-inclusive time 1947.395s excludes earlier rejected attempts, so it is not full-run wall time. Inclusive intervals must not be added to their child times. No billing estimate without provider rates.

Same first/third stage order: Supervisor -> P3 -> same Supervisor -> Planner -> Coder. Continuation round 2: Supervisor -> Planner -> Coder. First-round rejected P3 references, provider nested-schema correction, third-round reference enum and exact-numeric correction are preserved in original attempts. Candidate budget remains three; Coder calls per round are 1/1/1 across attempts. Output schema refinements changed request constraints during this validation run, while the driver/measurement protocol and task remained fixed; conclusions are limited accordingly.

Compact source-bound decisions, rationale, requests summaries, diagnostic changes and confirmations are in results.jsonl; live_summary.json contains aggregate usage/performance. Raw batches, probe sources, compiler outputs and logs stay in target artifacts/ or run_06; raw batch details are removed from model inputs. Full run_06 has an unchanged Mac viewing copy. The temporary endpoint relay has been stopped. No credentials are stored in project artifacts. Older runs and development branches are retained.
