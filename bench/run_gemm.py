#!/usr/bin/env python3
"""Run the minimal GEMM candidate plus PyTorch baseline and write report.md."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=os.path.join(ROOT, "tasks", "GEMM_01.py"))
    ap.add_argument("--candidate", default=os.path.join(ROOT, "candidates", "gemm_naive.c"))
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "GEMM_01", "run_01"))
    ap.add_argument("--cores", default=None)
    args = ap.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    candidate_json = os.path.join(args.run_dir, "candidate.json")
    baseline_json = os.path.join(args.run_dir, "baseline.json")
    bench_cmd = [sys.executable, os.path.join(ROOT, "bench", "bench.py"),
                 "--task", args.task, "--candidate", args.candidate,
                 "--out", candidate_json,
                 "--work-dir", os.path.join(args.run_dir, "candidate_work")]
    if args.cores:
        bench_cmd += ["--cores", args.cores]
    subprocess.run(bench_cmd, check=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "bench", "torch_baseline.py"),
                    "--task", args.task, "--out", baseline_json], check=True)

    candidate = json.load(open(candidate_json))
    baseline = json.load(open(baseline_json))
    base_by_label = {v["label"]: v for v in baseline["variants"]}
    lines = [
        "# GEMM_01 baseline run", "",
        "任务：GEMM_01；算子：FP32 row-major GEMM；线程数：1",
        "参考基线：PyTorch CPU；起点版本：candidates/gemm_naive.c", "",
        "| workload | PyTorch (ms) | C++ candidate (ms) | speedup | correctness |",
        "|---|---:|---:|---:|---|",
    ]
    for v in candidate["variants"]:
        b = base_by_label[v["label"]]
        candidate_ns = v.get("ns_per_iter")
        speedup = b["ns_per_iter"] / candidate_ns if candidate_ns else None
        speedup_text = f"{speedup:.3f}x" if speedup is not None else "n/a"
        candidate_text = f"{candidate_ns/1e6:.4f}" if candidate_ns else "n/a"
        lines.append(
            f"| {v['label']} | {b['ns_per_iter']/1e6:.4f} | "
            f"{candidate_text} | {speedup_text} | "
            f"{'pass' if v.get('correct') and v.get('anticheat_ok') else 'fail'} |"
        )
    lines += ["", f"candidate_all_ok: {candidate.get('all_ok', False)}"]
    with open(os.path.join(args.run_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(os.path.join(args.run_dir, "report.md"))


if __name__ == "__main__":
    main()
