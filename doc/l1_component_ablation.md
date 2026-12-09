# L1 component ablations

The existing selected 100-task results remain control A. B disables only the
Opening Book cold-start prior. C withholds hardware-counter feedback from every
model request while retaining raw collection, timing, correctness, and errors.
D replaces both Supervisor stages with a fixed policy: best parent, P1/P2
alternation, and P3 switching when the unchanged Harness stagnation rule fires.
The fixed policy uses computation and memory-access focuses for P1 and P2.

All three variants use the same frozen experiment commit. New module development
uses a separate checkout. Source snapshots and run directories must stay separate
on the coordinator and evaluator; an executing snapshot does not follow branch
updates.

## Configuration

`bench/controller.py` preserves the full workflow by default. Its experiment
options are also available through `bench/run_task.py --kernelbench-problem N
--stage workflow`, except that the single-task Opening Book option remains opt-in.

| Variant | Batch options | Starting source |
| --- | --- | --- |
| B | `--no-opening-book` | Fresh Architector construction |
| C | `--no-perf-feedback --frozen-starts starts.json` | A's corresponding frozen start |
| D | `--supervisor-policy fixed --frozen-starts starts.json` | A's corresponding frozen start |

Every formal batch explicitly supplies `--round-budget 4 --role-repair-limit 1`,
the model `gpt-6.1-terra`, reasoning effort `high`, and matching target resources.
The stage repair limit permits one extra call per role stage. Coder response
validation and evaluated-candidate repair share its quota; successful prior
stages are not called again. Architector retains its existing one-repair limit.
Repairs, failed candidates, and declined plans do not add search rounds.

`starts.json` contains `inventory_sha256` and a `tasks` mapping keyed by problem
number. Each row records `problem`, `task`, `task_source_sha256`, relative `source`,
`source_sha256`, `language`, `algorithm`, `workspace_bytes`, and `baseline_run`.
Sources must be exported from each selected run's `start/candidate`, never its
final best. Import validates identities, evaluates the source in a fresh run,
and imports no prior search history, mutable admission state, or best candidate.

The batch records experiment settings and source/input hashes. Each run records
the same settings and the starting-source SHA. Resume rejects changed settings
or source identity. A changed experiment uses a new batch directory, retaining
all prior records. Repetitions use new run numbers and independent state.

## Comparison

Use official original-size inputs, fixed tolerances/seeds, CPU80 with one thread,
and three paired timing samples. Preserve source/route, model, compiler, profile,
repair, failure, and token/call records. A retains its historical resource
configuration; any resource differences in the new runs must be reported.

Report starting and final-best paired PyTorch speedups, the number faster than
PyTorch out of all 100 tasks, and trajectories through rounds 1–4. Show valid
paired task counts for geometric means and retain invalid/blocked outcomes.
For C, record actual improvement rates and usable counter coverage. For D,
record repeated plans/sources and stagnation. A nondecreasing best curve is a
property of best retention, not evidence of feedback quality. Hypotheses remain
distinct from results.
