#!/usr/bin/env python3
"""Run one GEMM candidate through the unified single-candidate harness.

Example on the target::

    python3 bench/run_gemm.py --hw-profile profiles/armv8_sve_codex/hw_profile.json \
      --run-dir runs/armv8_sve_codex/GEMM_01/run_01 --cores 0
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as candidate_bench  # noqa: E402

N_CORRECT = 5
N_SAMPLES = 9
BASE_SEED = 1000
TIMING_SEED = 42
DEFAULT_TIMEOUT = 30.0


class StageError(RuntimeError):
    def __init__(self, stage: str, reason: str):
        super().__init__(reason)
        self.stage = stage
        self.reason = reason


def load_task(path: Path):
    spec = importlib.util.spec_from_file_location("coreforge_task", path)
    if spec is None or spec.loader is None:
        raise StageError("setup", f"cannot load task: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_process(argv: list[str], *, timeout: float, env: dict[str, str] | None = None,
                stage: str = "runtime"):
    merged = os.environ.copy()
    merged["LC_ALL"] = "C"
    if env:
        merged.update(env)
    try:
        return subprocess.run(argv, capture_output=True, text=True,
                              timeout=timeout, env=merged)
    except subprocess.TimeoutExpired as exc:
        raise StageError(stage, f"command timed out after {timeout:g}s: {argv[0]}") from exc
    except OSError as exc:
        raise StageError(stage, str(exc)) from exc


def load_profile(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "status": "missing", "profile_id": None}
    try:
        profile = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise StageError("setup", f"invalid hardware profile {path}: {exc}") from exc
    return {"path": str(path), "status": "loaded",
            "profile_id": profile.get("profile_id"),
            "target": profile.get("target"), "profile": profile}


def git_value(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def evaluation_context(task_path, profile, cores, compiler, flags, torch):
    return {
        "task_sha256": hashlib.sha256(Path(task_path).read_bytes()).hexdigest(),
        "profile_id": profile.get("profile_id"),
        "target": profile.get("target"), "threads": 1,
        "cpus": sorted(parse_cores(cores)),
        "compiler": compiler, "flags": [*flags, "-std=c11"],
        "torch_version": str(torch.__version__),
        "protocol_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).with_name("bench.py").read_bytes()).hexdigest(),
    }


def source_record(candidate: Path, run_dir: Path) -> dict[str, Any]:
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    saved = run_dir / "candidates" / candidate.name
    saved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, saved)
    return {"path": str(saved.relative_to(run_dir)),
            "original_path": str(candidate), "sha256": digest}


def prepare_variant(task, variant: dict[str, Any], directory: Path, index: int):
    in_specs: list[tuple[str, int]] | None = None
    out_specs: list[tuple[str, int]] | None = None
    groups: list[tuple[Path, dict[str, np.ndarray]]] = []
    vdir = directory / f"variant_{variant.get('label', f'v{index}') }"
    vdir.mkdir(parents=True, exist_ok=True)
    for group in range(N_CORRECT):
        rng = np.random.default_rng(BASE_SEED + index * 100 + group * 7)
        inputs = task.get_inputs(rng, variant)
        reference = task.get_reference(inputs, variant)
        if in_specs is None:
            in_specs = [(name, np.asarray(inputs[name]).size)
                        for name, kind in task.ARGS if kind == "in"]
            out_specs = [(name, np.asarray(reference[name]).size)
                         for name, kind in task.ARGS if kind == "out"]
        group_dir = vdir / f"correct_g{group}"
        group_dir.mkdir(exist_ok=True)
        for name, _ in in_specs:
            np.ascontiguousarray(inputs[name], dtype=np.float32).tofile(group_dir / f"{name}.bin")
        groups.append((group_dir, reference))

    rng = np.random.default_rng(TIMING_SEED)
    timing_inputs = task.get_inputs(rng, variant)
    timing_reference = task.get_reference(timing_inputs, variant)
    timing_dir = vdir / "timing"
    timing_dir.mkdir(exist_ok=True)
    for name, _ in in_specs:
        np.ascontiguousarray(timing_inputs[name], dtype=np.float32).tofile(timing_dir / f"{name}.bin")
    return in_specs, out_specs, groups, timing_dir, timing_reference, timing_inputs


def compiler_for(profile: dict[str, Any]) -> tuple[str, list[str]]:
    compiler = profile.get("profile", {}).get("toolchain", {}).get("c", {}).get("path")
    compiler = compiler or shutil.which("gcc")
    if not compiler:
        raise StageError("compile", "gcc was not found")
    flags = list(candidate_bench.FLAGS)
    if profile.get("profile", {}).get("toolchain", {}).get("march_native_ok") is False:
        flags = [flag for flag in flags if flag != "-march=native"]
    return compiler, flags


def command_with_cores(binary: Path, mode: str, input_dir: Path,
                       output_dir: Path, cores: str | None) -> list[str]:
    command = [str(binary), mode, str(input_dir), str(output_dir)]
    return (["taskset", "-c", cores, *command] if cores else command)


def parse_cores(value: str) -> set[int]:
    cpus: set[int] = set()
    for part in value.split(","):
        first, separator, last = part.partition("-")
        if not first.isdigit() or (separator and not last.isdigit()):
            raise StageError("setup", f"invalid CPU list: {value}")
        start = int(first)
        end = int(last) if separator else start
        if end < start:
            raise StageError("setup", f"invalid CPU range: {value}")
        cpus.update(range(start, end + 1))
    if not cpus:
        raise StageError("setup", "CPU list is empty")
    return cpus


def apply_affinity(cores: str | None):
    if not cores or not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, parse_cores(cores))
    except OSError as exc:
        raise StageError("setup", f"cannot set CPU affinity to {cores}: {exc}") from exc


def parse_sample(stdout: str) -> tuple[float, int]:
    match = re.search(r"BENCH_SAMPLE ns_per_iter=([0-9.]+) iters=(\d+)", stdout)
    if not match:
        raise StageError("candidate_timing", "candidate did not emit BENCH_SAMPLE")
    return float(match.group(1)), int(match.group(2))


def read_output(path: Path, expected_size: int) -> np.ndarray:
    if not path.exists():
        raise StageError("correctness", f"missing candidate output: {path.name}")
    output = np.fromfile(path, dtype=np.float32)
    if output.size != expected_size:
        raise StageError("correctness", f"output size {output.size}, expected {expected_size}")
    if not np.isfinite(output).all():
        raise StageError("correctness", "candidate output contains NaN or Inf")
    return output


def check_outputs(task, output_dir: Path, refs: dict[str, np.ndarray], out_specs,
                  *, stage: str) -> float:
    max_error = 0.0
    for name, size in out_specs:
        try:
            output = read_output(output_dir / f"{name}.bin", size)
        except StageError as exc:
            raise StageError(stage, exc.reason) from exc
        reference = np.asarray(refs[name], dtype=np.float32).ravel()
        max_error = max(max_error, float(np.max(np.abs(output - reference))))
        if not candidate_bench.compare(output, reference, task.TOLERANCE):
            raise StageError(stage, f"{name} exceeds tolerance (max_abs_err={max_error:g})")
    return max_error


def baseline_sample(torch, timing_inputs: dict[str, np.ndarray], variant: dict[str, Any]):
    import time
    a = torch.from_numpy(np.ascontiguousarray(timing_inputs["A"]))
    b = torch.from_numpy(np.ascontiguousarray(timing_inputs["B"]))
    out = torch.empty((int(variant["M"]), int(variant["N"])), dtype=torch.float32)

    def once():
        with torch.inference_mode():
            torch.mm(a, b, out=out)

    once()
    t0 = time.perf_counter()
    once()
    single = time.perf_counter() - t0
    iters = max(1, min(1_000_000, int(candidate_bench.MEASURE_TARGET_SEC /
                                       max(single, 1e-12)) + 1))
    for _ in range(2):
        for _ in range(iters):
            once()
    t0 = time.perf_counter()
    for _ in range(iters):
        once()
    ns = (time.perf_counter() - t0) * 1e9 / iters
    return float(ns), iters, out.detach().cpu().numpy().ravel().copy()


def evaluate_variant(task, variant, index, *, work_dir: Path, candidate: Path,
                     compiler: str, flags: list[str], cores: str | None,
                     timeout: float, torch) -> dict[str, Any]:
    label = variant.get("label", f"v{index}")
    record: dict[str, Any] = {
        "label": label,
        "shape": {k: variant[k] for k in ("M", "N", "K")},
        "seeds": {"correctness": [BASE_SEED + index * 100 + group * 7
                                    for group in range(N_CORRECT)],
                  "timing": TIMING_SEED},
        "correct": False,
        "baseline_correct": False,
        "timing": {"candidate_ns": [], "pytorch_ns": [], "order": []},
    }
    in_specs, out_specs, groups, timing_dir, timing_ref, timing_inputs = prepare_variant(
        task, variant, work_dir, index)
    driver_path = work_dir / f"driver_{label}.c"
    driver_path.write_text(candidate_bench.build_driver(task, variant, in_specs, out_specs))
    binary = work_dir / f"kernel_{label}"
    built = run_process([compiler, *flags, "-std=c11", str(candidate), str(driver_path),
                         "-o", str(binary), "-lm"], timeout=timeout, stage="compile")
    if built.returncode != 0:
        raise StageError("compile", (built.stderr or built.stdout or "compiler failed")[-2000:])
    record["compile"] = {"ok": True, "flags": [*flags, "-std=c11"]}

    max_error = 0.0
    for group_dir, reference in groups:
        result = run_process(command_with_cores(binary, "correct", group_dir, group_dir, cores),
                             timeout=timeout, env={"OMP_NUM_THREADS": "1"}, stage="correctness")
        if result.returncode != 0:
            raise StageError("correctness", (result.stderr or result.stdout or
                                               f"candidate exited {result.returncode}")[-2000:])
        max_error = max(max_error, check_outputs(task, group_dir, reference, out_specs,
                                                  stage="correctness"))
    record.update({"correct": True, "max_abs_err": max_error})

    with torch.inference_mode():
        a = torch.from_numpy(np.ascontiguousarray(timing_inputs["A"]))
        b = torch.from_numpy(np.ascontiguousarray(timing_inputs["B"]))
        baseline_out = torch.mm(a, b).cpu().numpy().ravel()
    reference_out = np.asarray(timing_ref["C"], dtype=np.float32).ravel()
    if not np.isfinite(baseline_out).all() or not candidate_bench.compare(
            baseline_out, reference_out, task.TOLERANCE):
        raise StageError("baseline_correctness", "PyTorch output disagrees with task reference")
    record.update({"baseline_correct": True, "baseline_max_abs_err": 0.0})

    for sample in range(N_SAMPLES):
        order = "candidate_then_pytorch" if sample % 2 == 0 else "pytorch_then_candidate"
        if sample % 2 == 1:
            pytorch_ns, pytorch_iters, _ = baseline_sample(torch, timing_inputs, variant)
            record["timing"]["pytorch_ns"].append(pytorch_ns)
            record["timing"].setdefault("pytorch_iters", []).append(pytorch_iters)
        result = run_process(command_with_cores(binary, "sample", timing_dir, timing_dir, cores),
                             timeout=timeout, env={"OMP_NUM_THREADS": "1"}, stage="candidate_timing")
        if result.returncode != 0:
            raise StageError("candidate_timing", (result.stderr or result.stdout or
                                                    f"candidate exited {result.returncode}")[-2000:])
        ns, candidate_iters = parse_sample(result.stdout)
        check_outputs(task, timing_dir, timing_ref, out_specs, stage="candidate_timing")
        record["timing"]["candidate_ns"].append(ns)
        record["timing"].setdefault("candidate_iters", []).append(candidate_iters)
        if sample % 2 == 0:
            pytorch_ns, pytorch_iters, _ = baseline_sample(torch, timing_inputs, variant)
            record["timing"]["pytorch_ns"].append(pytorch_ns)
            record["timing"].setdefault("pytorch_iters", []).append(pytorch_iters)
        record["timing"]["order"].append(order)

    candidate_median = statistics.median(record["timing"]["candidate_ns"])
    pytorch_median = statistics.median(record["timing"]["pytorch_ns"])
    record["timing"].update({
        "candidate_median_ns": candidate_median,
        "pytorch_median_ns": pytorch_median,
        "speedup": pytorch_median / candidate_median,
        "candidate_gflops": task.FLOPS(variant) / candidate_median,
        "pytorch_gflops": task.FLOPS(variant) / pytorch_median,
    })
    return record


def write_report(path: Path, run: dict[str, Any], variants: list[dict[str, Any]],
                 failure: dict[str, str] | None):
    lines = ["# GEMM_01 unified single-candidate run", "",
             f"任务：{run['task']}；算子：FP32 row-major GEMM；线程数：1",
             f"环境：{run.get('target', 'unknown')}；画像：{run['profile_id'] or 'unknown'}",
             f"候选源码：[{run['source']['path']}]({run['source']['path']})",
             f"容差：rtol={run['tolerance'].get('rtol', 'unknown')}，atol={run['tolerance'].get('atol', 'unknown')}", "",
             "| workload | PyTorch (ms) | candidate (ms) | speedup | correctness |",
             "|---|---:|---:|---:|---|"]
    for item in variants:
        timing = item.get("timing", {})
        candidate_ns = timing.get("candidate_median_ns")
        pytorch_ns = timing.get("pytorch_median_ns")
        if candidate_ns and pytorch_ns:
            row = (f"| {item['label']} | {pytorch_ns / 1e6:.4f} | "
                   f"{candidate_ns / 1e6:.4f} | {timing.get('speedup', 0):.3f}x | "
                   f"{'pass' if item.get('correct') and item.get('baseline_correct') else 'fail'} |")
        else:
            row = f"| {item['label']} | n/a | n/a | n/a | fail |"
        lines.append(row)
    lines += ["", f"结果：{'pass' if run['all_ok'] else 'fail'}"]
    if failure:
        lines += [f"失败阶段：{failure['stage']}", f"失败原因：{failure['reason']}"]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified single-candidate GEMM harness")
    parser.add_argument("--task", default=str(ROOT / "tasks/GEMM_01.py"))
    parser.add_argument("--candidate", default=str(ROOT / "candidates/gemm_naive.c"))
    parser.add_argument("--hw-profile", default=str(ROOT / "profiles/armv8_sve_codex/hw_profile.json"))
    parser.add_argument("--run-dir", default=str(ROOT / "runs/armv8_sve_codex/GEMM_01/run_01"))
    parser.add_argument("--cores", default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    if run_dir.exists():
        print(f"run directory already exists; refusing to overwrite: {run_dir}", file=sys.stderr)
        return 2
    candidate = Path(args.candidate).resolve()
    task_path = Path(args.task).resolve()
    run_dir.mkdir(parents=True)
    source = source_record(candidate, run_dir)
    profile = load_profile(Path(args.hw_profile).resolve())
    run = {"schema_version": 2, "record_type": "run", "task": task_path.stem,
           "candidate": candidate.stem, "source": source,
           "profile_id": profile.get("profile_id"), "profile_path": profile["path"],
           "target": profile.get("target") or "unknown", "profile_status": profile["status"],
           "tolerance": {}, "threads": 1, "cores": args.cores,
           "git_commit": git_value("rev-parse", "HEAD"),
           "git_branch": git_value("branch", "--show-current"), "all_ok": False}
    variants: list[dict[str, Any]] = []
    failure: dict[str, str] | None = None
    try:
        task = load_task(task_path)
        run["tolerance"] = task.TOLERANCE
        compiler, flags = compiler_for(profile)
        try:
            import torch
        except ImportError as exc:
            raise StageError("baseline_correctness", "PyTorch is required for the formal baseline") from exc
        torch.set_num_threads(1)
        apply_affinity(args.cores)
        if args.cores:
            run["evaluation_context"] = evaluation_context(
                task_path, profile, args.cores, compiler, flags, torch)
        with tempfile.TemporaryDirectory(prefix="coreforge-gemm-", dir=run_dir) as temp:
            work_dir = Path(temp)
            for index, variant in enumerate(task.VARIANTS):
                try:
                    variants.append(evaluate_variant(task, variant, index, work_dir=work_dir,
                                                    candidate=candidate, compiler=compiler,
                                                    flags=flags, cores=args.cores,
                                                    timeout=args.timeout, torch=torch))
                except StageError as exc:
                    variants.append({"label": variant.get("label", f"v{index}"),
                                     "shape": {k: variant[k] for k in ("M", "N", "K")},
                                     "correct": False, "baseline_correct": False,
                                     "failure": {"stage": exc.stage, "reason": exc.reason},
                                     "timing": {"candidate_ns": [], "pytorch_ns": [], "order": []}})
                    failure = {"stage": exc.stage, "reason": exc.reason}
                    break
        run["all_ok"] = len(variants) == len(task.VARIANTS) and all(
            item.get("correct") and item.get("baseline_correct") and
            item.get("timing", {}).get("candidate_median_ns") for item in variants)
    except StageError as exc:
        failure = {"stage": exc.stage, "reason": exc.reason}
    except Exception as exc:
        failure = {"stage": "setup", "reason": f"{type(exc).__name__}: {exc}"}

    run["failure"] = failure
    jsonl = run_dir / "results.jsonl"
    with jsonl.open("w") as stream:
        stream.write(json.dumps(run, ensure_ascii=False) + "\n")
        for item in variants:
            stream.write(json.dumps({"record_type": "variant", "run": run["task"],
                                     "candidate": run["candidate"], **item},
                                    ensure_ascii=False) + "\n")
    write_report(run_dir / "report.md", run, variants, failure)
    print(json.dumps({"run_dir": str(run_dir), "all_ok": run["all_ok"],
                      "failure": failure}, ensure_ascii=False))
    return 0 if run["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
