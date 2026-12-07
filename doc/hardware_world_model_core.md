# Hardware world model: offline prediction and residual core

This first component accepts JSON-compatible records and returns predictions,
shortlists, residual events, probe requests and candidate model snapshots. It does
not invoke a provider, run probes, inspect binaries, or change workflow budgets.

```python
from bench.workflow import hardware_world_model as wm

model = wm.snapshot(environment, {
    "gemm": {"probes": measured_probe_tables, "cold_probes": measured_cold_tables}
})
prediction = wm.predict(model, task, design)
selected = wm.shortlist(predictions, remaining_rounds=4)
report = wm.audit(predictions, observations, bindings, probe_budget_seconds=1.0)
```

`environment` identifies the target, CPU/affinity, vector length and compiler
configuration. `task` contains `op_family`, `dtype` and a family-specific
`workload`. `design` contains `op_family`, `kind`, `route_id`,
`base_source_sha256` and a family-specific `implementation`. The complete synthetic
GEMM example is in `tests/test_hardware_world_model.py`.

The GEMM adapter currently models FP32 SVE FMLA with supported A layouts and
ordinary B layout. It accepts different microkernels, packing methods/scopes,
loop orders and tiles under the same algorithm route. An implementation label
such as `unpacked_8x2` does not constrain those fields. Other access modes and
unmeasured geometries return `pred_s: null` with missing relations, retaining an
exploration opportunity. Their presence does not imply that the online P1/P2
request has already been changed.

`FAMILY_ADAPTERS`, `PROBE_REGISTRY` and `FAMILY_UPDATERS` dispatch by `op_family`;
callers can supply alternate registries. Family fields stay inside adapters and
updaters. The generic audit emits `unknown_mechanism` when an observation lacks
a registered explanation, preserving an extension point for future hypothesis
generation and independent validation.

`reusable()` distinguishes independent designs based on an immutable baseline
from incremental edits based on current best. Updating best invalidates the latter
only; a route/task/environment change invalidates either kind. Every actual
candidate will still use its declared base source when workflow integration lands.

Predictions and snapshots carry SHA-256 identities. A valid observation names its
prediction, task and environment, supplies confirmed original-size timing and
uncertainty, and matches the separately supplied source/binary/design binding.
Failed, nonoriginal, mismatched and unconfirmed measurements cannot calibrate the
model. Ratios beyond reciprocal 1.30 bounds and confirmed pairwise rank reversals
produce audit events. Probe requests are bounded by the supplied budget and include
a hypothesis and distinguishable expected outcomes. The caller still executes and
accounts for any probe.

`update_from_probe()` checks request/result identity, environment, metric, scope,
elapsed budget and at least three raw samples. It proposes one scoped relationship
update and requires a distinct, bound holdout whose prediction error improves
on average. The old snapshot and its predictions remain unchanged. Probe failure,
absent holdouts or unsupported updates cannot silently promote a model.

The explicit `replay_mvp()` path preserves Batch 4 V0/V1/V2 equations, including
their original fallback and overlap assumptions. Live predictions label these
assumptions, require a measured microkernel, and keep input layout separate from
packing method. Replay strips historical actual timing before prediction; replay
results are not new blind experiments or evidence of workflow speedup.

```sh
python3 -m unittest discover -s tests -p 'test_hardware_world_model.py' -v
```

The offline component adds no dependency. Full existing workflow regressions use
the dependencies in `requirements.txt`. Online integration will handle confirmed
hot-loop spills through the existing single Coder repair allowance, shared with
other repairs; no `static_screened` round termination is introduced here.
