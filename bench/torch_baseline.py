#!/usr/bin/env python3
"""Measure the PyTorch CPU GEMM baseline using the candidate timing protocol."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import time

import numpy as np

N_CORRECT = 5
N_REPS = 9
TARGET_SEC = 0.05
BASE_SEED = 1000
TIMING_SEED = 42


def load_task(path):
    spec = importlib.util.spec_from_file_location("gemm_task", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(torch, a, b):
    def once():
        with torch.inference_mode():
            return torch.matmul(a, b)

    once()
    t0 = time.perf_counter()
    once()
    single = time.perf_counter() - t0
    iters = max(1, min(1_000_000, int(TARGET_SEC / max(single, 1e-12)) + 1))
    for _ in range(2):
        for _ in range(iters):
            once()
    samples = []
    for _ in range(N_REPS):
        t0 = time.perf_counter()
        for _ in range(iters):
            once()
        samples.append((time.perf_counter() - t0) / iters)
    return statistics.median(samples) * 1e9, iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required for the formal baseline") from exc

    torch.set_num_threads(1)
    task = load_task(args.task)
    variants = list(task.VARIANTS)
    result = {"backend": "pytorch_cpu", "threads": 1, "variants": []}
    for vi, variant in enumerate(variants):
        for group in range(N_CORRECT):
            rng = np.random.default_rng(BASE_SEED + vi * 100 + group * 7)
            inp = task.get_inputs(rng, variant)
            ref = task.get_reference(inp, variant)["C"]
            if not np.isfinite(ref).all():
                raise SystemExit(f"non-finite PyTorch reference: {variant['label']}")
        rng = np.random.default_rng(TIMING_SEED)
        inp = task.get_inputs(rng, variant)
        a = torch.from_numpy(np.ascontiguousarray(inp["A"]))
        b = torch.from_numpy(np.ascontiguousarray(inp["B"]))
        ns, iters = measure(torch, a, b)
        result["variants"].append({
            "label": variant["label"],
            "M": variant["M"], "N": variant["N"], "K": variant["K"],
            "ns_per_iter": ns,
            "iters": iters,
            "gflops": task.FLOPS(variant) / ns,
        })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
