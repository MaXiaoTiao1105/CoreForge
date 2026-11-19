#!/usr/bin/env python3
"""One original-size ARM CPU reference check; wrap EACH invocation in timeout 10s.

No candidates, model service, search or formal runs. Results live in experiments/local.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_kernelbench_tasks import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ROW_SCALE_01", "CONV2D_06", "LAYERNORM_01"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--core", type=int, required=True)
    parser.add_argument("--memory-limit-mib", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.memory_limit_mib <= 0:
        parser.error("positive memory limit required")
    output_dir = args.output_dir.resolve()
    if ROOT / "experiments/local" not in output_dir.parents:
        parser.error("output must be a new directory inside experiments/local")
    output_dir.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, {args.core})
    limit = args.memory_limit_mib * 2**20
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    task = load(args.task)
    r = task.RESOURCES
    workspace = sum(x["bytes"] for x in r["workspace_scenarios"])
    envelope = 3 * r["single_case_tensor_payload_bytes"] + workspace
    if envelope > limit:
        raise ValueError("conservative payload/copy/workspace scenario exceeds address-space limit")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    rng_before = torch.get_rng_state().clone()
    inputs = task.make_case(args.seed)
    assert torch.equal(rng_before, torch.get_rng_state())
    hashes = {key: hashlib.sha256(memoryview(value)).hexdigest() for key, value in inputs.items()}
    forward = task.prepare_reference(inputs, task.SHAPES)
    assert torch.equal(rng_before, torch.get_rng_state())
    prepared = time.monotonic()
    result = forward()
    finished = time.monotonic()
    actual = result.numpy()
    assert list(actual.shape) == task.OUTPUT_SPEC["shape"]
    assert actual.dtype == np.float32 and actual.flags.c_contiguous and np.isfinite(actual).all()
    for key, value in inputs.items():
        assert hashlib.sha256(memoryview(value)).hexdigest() == hashes[key], key
    checks = []
    if args.task == "ROW_SCALE_01":
        for row in (0, 2048, 4095):
            np.testing.assert_array_equal(actual[row], inputs["A"][row] * inputs["B"][row])
        checks.append("exact broadcast rows: 0,2048,4095")
    elif args.task == "CONV2D_06":
        x, weights = inputs["x"], inputs["conv2d.weight"]
        for n, c, h, w in ((0, 0, 0, 0), (15, 63, 509, 509), (7, 31, 256, 123)):
            expected = np.sum(x[n, c, h:h+3, w:w+3].astype(np.float64) * weights[c, 0])
            np.testing.assert_allclose(actual[n, c, h, w], expected, **task.TOLERANCE)
        checks.append("independent float64 depthwise windows across batches/channels/borders")
    else:
        x = inputs["x"]
        row = x[0].astype(np.float64)
        mean, variance = row.mean(), row.var()
        for index in ((0, 0, 0), (63, 255, 255)):
            expected = (float(x[(0,) + index]) - mean) / np.sqrt(variance + 1e-5)
            np.testing.assert_allclose(actual[(0,) + index], expected, **task.TOLERANCE)
        # Extra state-binding check; keep the original-case hashes/output separate.
        inputs["ln.weight"][0, 0, 0] = 2
        inputs["ln.bias"][0, 0, 0] = 3
        affine = task.get_reference(inputs, task.SHAPES)["output"]
        np.testing.assert_allclose(affine[0, 0, 0, 0], actual[0, 0, 0, 0] * 2 + 3, **task.TOLERANCE)
        checks.append("float64 full three-axis mean/biased variance and extra nonidentity affine binding")
    row = dict(status="passed", task=args.task, seed=args.seed, source=task.UPSTREAM,
               upstream_commit=task.UPSTREAM_COMMIT, torch_version=torch.__version__,
               threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
               affinity=sorted(os.sched_getaffinity(0)), memory_limit_bytes=limit,
               static_payload_bytes=r["single_case_tensor_payload_bytes"],
               six_case_payload_bytes=r["six_unshared_case_payload_scenario_bytes"],
               six_case_input_disk_bytes=r["six_case_input_serialization_scenario_bytes"],
               workspace_scenario_bytes=workspace, conservative_envelope_bytes=envelope,
               peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               preparation_seconds=prepared-started, one_forward_seconds=finished-prepared,
               checks=checks, input_state_sha256=hashes, output_shape=list(actual.shape),
               tolerance=task.TOLERANCE, candidate_created=False, paid_calls=0)
    (output_dir / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    (output_dir / "report.md").write_text(
        f"# {args.task} ARM reference check\n\n"
        f"Passed original-size CPU forward, output and unchanged input/state checks. Seed {args.seed}; CPU {args.core}; one thread.\n\n"
        f"Command: `timeout 10s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 tests/verify_kernelbench_reference.py --task {args.task} --seed {args.seed} --core {args.core} --memory-limit-mib {args.memory_limit_mib} --output-dir {args.output_dir}`\n\n"
        "Purpose: original input/model/forward feasibility. Expected: finite contiguous FP32 output, frozen shape, independent sampled numerical checks, no input/state mutation or caller RNG changes.\n\n"
        "One Python-dispatched forward latency is diagnostic only; not a formal native timing or speedup. See result.json for measured RSS, limits, estimates and checks.\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
