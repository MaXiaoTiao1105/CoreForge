#!/usr/bin/env python3
"""Admit GEMM_01 results; remeasure candidates against the saved best on ARM.

state.json is authoritative. results.jsonl/report.md are regenerated views.
No route selection, iteration budget, model calls, or parameter search lives here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

from bench.harness import run_gemm as harness


class AdmissionError(ValueError):
    pass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_result(row, variant, index, flags, task=None):
    """Reject incomplete/invalid timing even if an imported record says correct."""
    if not isinstance(row, dict):
        return False
    timing = row.get("timing", {})
    if not isinstance(timing, dict):
        return False
    if timing.get("protocol") != harness.TIMING_PROTOCOL:
        return False
    expected_seeds = {"correctness": [harness.BASE_SEED + index * 100 + g * 7
                                     for g in range(harness.N_CORRECT)],
                      "timing": harness.TIMING_SEED}
    expected_shape = (harness.shape_of(task, variant) if task is not None else
                      {k: variant[k] for k in ("M", "N", "K")})
    if (row.get("failure") or row.get("correct") is not True
            or row.get("baseline_correct") is not True
            or row.get("label") != variant["label"]
            or row.get("shape") != expected_shape
            or row.get("seeds") != expected_seeds
            or row.get("compile") != {"ok": True, "flags": flags}):
        return False
    for key in ("max_abs_err", "baseline_max_abs_err"):
        value = row.get(key)
        if not number(value) or value < 0:
            return False
    for name in ("candidate", "pytorch"):
        runtimes = timing.get(name + "_runtime", [])
        if (not isinstance(runtimes, list) or len(runtimes) != harness.N_SAMPLES
                or not all(isinstance(r, dict) and r.get("threads") == 1 and
                           r.get("interop_threads") == 1 and r.get("openblas_threads") in (None, 1)
                           for r in runtimes)):
            return False
        samples = timing.get(name + "_ns", [])
        iters = timing.get(name + "_iters", [])
        if (not isinstance(samples, list) or not isinstance(iters, list)
                or len(samples) != harness.N_SAMPLES or len(iters) != harness.N_SAMPLES
                or not all(number(v) and v > 0 for v in samples)
                or not all(type(v) is int and v > 0 for v in iters)
                or not number(timing.get(name + "_median_ns"))
                or timing.get(name + "_median_ns") != statistics.median(samples)):
            return False
    return timing.get("order") == [
        "candidate_then_pytorch" if i % 2 == 0 else "pytorch_then_candidate"
        for i in range(harness.N_SAMPLES)]


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_results(path, task, current_context):
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise AdmissionError(f"cannot read results: {exc}") from exc
    if not rows or not all(isinstance(row, dict) for row in rows) or rows[0].get("record_type") != "run":
        raise AdmissionError("results must start with one run record")
    run = rows[0]
    task_name = getattr(task, "TASK_NAME", "GEMM_01")
    if (run.get("task") != task_name or run.get("tolerance") != task.TOLERANCE
            or run.get("threads") != 1 or run.get("target") != current_context["target"]
            or run.get("profile_id") != current_context["profile_id"]
            or not run.get("cores")
            or sorted(harness.parse_cores(run["cores"])) != current_context["cpus"]):
        raise AdmissionError("task, tolerance, profile, target, or CPU resources differ")
    if run.get("evaluation_context") != current_context:
        raise AdmissionError("evaluation context differs; rerun with the current harness")
    source = run.get("source", {})
    if not isinstance(source, dict) or not isinstance(source.get("path"), str):
        raise AdmissionError("source record is incomplete")
    source_path = (path.parent / source.get("path", "")).resolve()
    if not source_path.is_relative_to(path.parent.resolve()) or not source_path.is_file():
        raise AdmissionError("saved candidate source is missing or outside its run directory")
    if source_path.suffix not in (".c", ".cpp"):
        raise AdmissionError("this CPU harness accepts .c and .cpp sources")
    if source_path.suffix != harness.source_suffix(current_context["flags"]):
        raise AdmissionError("source language differs from evaluation context")
    if digest(source_path) != source.get("sha256"):
        raise AdmissionError("saved candidate source hash differs")
    variants = {}
    labels = {v["label"] for v in task.VARIANTS}
    for row in rows[1:]:
        label = row.get("label")
        if (row.get("record_type") != "variant" or label not in labels or label in variants
                or row.get("run") != run["task"] or row.get("candidate") != run["candidate"]):
            raise AdmissionError("unexpected or duplicate variant record")
        variants[label] = row
    return run, variants, source_path


def measure(task, variant, index, source, profile, compiler, flags, cores, timeout, torch,
            native_binary=None, collect_perf=True):
    with tempfile.TemporaryDirectory(prefix="coreforge-accept-") as directory:
        try:
            return harness.evaluate_variant(task, variant, index, work_dir=Path(directory),
                                            candidate=source, compiler=compiler, flags=flags,
                                            cores=cores, timeout=timeout, torch=torch,
                                            native_binary=native_binary,
                                            collect_perf=collect_perf)
        except harness.StageError as exc:
            return {"label": variant["label"], "failure": {
                "stage": exc.stage, "reason": exc.reason,
                "invalid_type": harness.invalid_type(exc.stage, exc.reason)}}


def decide(evaluate, valid):
    """Both comparisons are fresh; reverse execution order on confirmation."""
    comparisons = []
    for attempt in range(2):
        order = ("best", "candidate") if attempt == 0 else ("candidate", "best")
        pair = {name: evaluate(name) for name in order}
        comparisons.append({"order": list(order), **pair})
        if not all(valid(row) for row in pair.values()):
            return "measurement_failed", comparisons
        if pair["candidate"]["timing"]["candidate_median_ns"] >= pair["best"]["timing"]["candidate_median_ns"]:
            return ("not_faster" if attempt == 0 else "improvement_unconfirmed"), comparisons
    return "confirmed_improvement", comparisons


def admit(state, run, rows, source, directory, task, evaluate):
    """Pure transition except for immutable source snapshots; commit happens later."""
    updated = deepcopy(state)
    cid = digest(source)
    saved = directory / "candidates" / f"{cid}{source.suffix}"
    saved.parent.mkdir(exist_ok=True)
    if saved.exists() and digest(saved) != cid:
        raise AdmissionError("stored source snapshot is corrupt")
    if not saved.exists():
        saved.write_bytes(source.read_bytes())
    updated["versions"].setdefault(cid, {"source": str(saved.relative_to(directory)),
                                         "sha256": cid})
    event = {"sequence": len(updated["history"]) + 1,
             "candidate": cid, "input_run": run,
             "evaluator": {"git_commit": harness.git_value("rev-parse", "HEAD"),
                           "git_branch": harness.git_value("branch", "--show-current"),
                           "source_sha256": digest(__file__)}, "outcomes": {}}
    initializing = not updated["workloads"]
    for index, variant in enumerate(task.VARIANTS):
        label = variant["label"]
        row = rows.get(label)
        valid = lambda r: valid_result(r, variant, index, updated["context"]["flags"], task)
        previous = updated["workloads"].get(label)
        outcome = {"previous_exploration": previous["exploration"] if previous else None,
                   "previous_best": previous["best"] if previous else None,
                   "imported_result": row, "comparisons": []}
        if row and row.get("status") == "not_evaluated":
            outcome.update(status="not_evaluated", failure={"stage": "not_evaluated",
                           "reason": row.get("reason", "no evaluation result")})
        elif not valid(row):
            outcome.update(status="invalid_candidate", failure=(row or {}).get("failure")
                           or run.get("failure") or {"stage": "record", "reason": "missing or incomplete result"})
        elif initializing:
            fresh = evaluate(cid, variant, index)
            outcome["initial_measurement"] = fresh
            if not valid(fresh):
                raise AdmissionError(f"starting version failed revalidation: {label}")
            updated["workloads"][label] = {"start": cid, "best": cid,
                                           "exploration": cid, "best_result": fresh}
            outcome["status"] = "initialized"
        else:
            best = previous["best"]
            for version in (best, cid):
                record = updated["versions"][version]
                if digest(directory / record["source"]) != record["sha256"]:
                    raise AdmissionError("stored source snapshot is corrupt")
            status, pairs = ("same_as_best", []) if cid == best else decide(
                                   lambda name: evaluate(cid if name == "candidate" else best,
                                                         variant, index), valid)
            outcome.update(status=status, comparisons=pairs)
            if status != "measurement_failed":
                previous["exploration"] = cid
            if status == "confirmed_improvement":
                previous.update(best=cid, best_result=pairs[-1]["candidate"])
        outcome["state"] = deepcopy(updated["workloads"].get(label))
        event["outcomes"][label] = outcome
    if initializing and len(updated["workloads"]) != len(task.VARIANTS):
            raise AdmissionError("initialization requires valid results for all task workloads")
    updated["history"].append(event)
    return updated


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save(directory, state):
    atomic_write(directory / "state.json", json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_write(directory / "results.jsonl", "".join(
        json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n" for e in state["history"]))
    task_name = state.get('task', 'GEMM_01')
    lines = [f"# {task_name} candidate admission", "",
             f"环境：{state['context']['target']}；画像：{state['context']['profile_id']}",
             f"线程：1；CPU：{state['context']['cpus']}",
             f"容差：{state['history'][0]['input_run'].get('tolerance', 'unknown')}",
             f"评测代码：{state['history'][-1]['evaluator']['git_branch']} / "
             f"{state['history'][-1]['evaluator']['git_commit']}", "",
             f"计时协议：{state['context'].get('timing_protocol', 'unknown')}；基线/候选入口由任务契约定义。",
             ("双方在原生循环计时；输出分配/释放计入完整调用，包含内部 packing，排除 Python、文件读写与进程启动。"
              if state['context'].get('output_allocation') else
              "双方在原生循环计时、预分配输出；包含内部 packing，排除 Python、文件读写与进程启动。"), "",
             "| workload | start | exploration | best source | PyTorch ms | best ms | speedup |",
             "|---|---|---|---|---:|---:|---:|"]
    for label, row in state["workloads"].items():
        timing = row["best_result"]["timing"]
        source = state["versions"][row["best"]]["source"]
        lines.append(f"| {label} | {row['start'][:12]} | {row['exploration'][:12]} | "
                     f"[{row['best'][:12]}]({source}) | {timing['pytorch_median_ns']/1e6:.4f} | "
                     f"{timing['candidate_median_ns']/1e6:.4f} | "
                     f"{timing['pytorch_median_ns']/timing['candidate_median_ns']:.3f}x |")
    lines += ["", "起点经重新验证后初始化最优；后续仅两次同条件确认提升才替换最优。", ""]
    for event in state["history"]:
        for label, outcome in event["outcomes"].items():
            failures = [r.get("failure") for pair in outcome["comparisons"]
                        for r in (pair["candidate"], pair["best"]) if r.get("failure")]
            reason = outcome.get("failure") or (failures[0] if failures else None)
            lines.append(f"- {event['sequence']} / {label}：{outcome['status']}" +
                         (f"；{reason['stage']}：{reason['reason'].splitlines()[0][:300]}" if reason else ""))
    atomic_write(directory / "report.md", "\n".join(lines) + "\n")


@contextmanager
def state_lock(directory):
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AdmissionError("another admission is updating this state") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def prepare_environment(profile_path, cores, task_path=None, language="c"):
    """Shared ARM/profile/resource checks for admission and strategy scans."""
    import torch
    if sys.platform != "linux" or os.uname().machine not in ("aarch64", "arm64"):
        raise AdmissionError("formal admission must run on the configured ARM server")
    task_path = Path(task_path or harness.ROOT / "tasks/GEMM_01.py").resolve()
    task = harness.load_task(task_path)
    profile = harness.load_profile(profile_path.resolve())
    if not profile.get("profile_id") or profile.get("target") != "armv8_sve_codex":
        raise AdmissionError("a measured armv8_sve_codex hardware profile is required")
    snapshot = dict(profile["profile"])
    profile_id = snapshot.pop("profile_id", None)
    actual_id = hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if actual_id != profile_id or snapshot.get("hostname") != os.uname().nodename:
        raise AdmissionError("profile snapshot hash or target host differs")
    allowed = set(profile["profile"]["cpu"]["available_cpus"])
    if not harness.parse_cores(cores).issubset(allowed):
        raise AdmissionError("CPU resources exceed the hardware profile")
    compiler, flags = harness.compiler_for(profile, language)
    torch.set_num_threads(1)
    harness.apply_affinity(cores)
    if set(os.sched_getaffinity(0)) != harness.parse_cores(cores):
        raise AdmissionError("actual CPU affinity differs from requested resources")
    current = harness.evaluation_context(task_path, profile, cores, compiler, flags, torch, task)
    return task, profile, compiler, flags, torch, current


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=harness.ROOT / "tasks/GEMM_01.py")
    parser.add_argument("--hw-profile", type=Path, required=True)
    parser.add_argument("--cores", required=True)
    parser.add_argument("--timeout", type=float, default=harness.DEFAULT_TIMEOUT)
    args = parser.parse_args(argv)
    try:
        task, profile, compiler, flags, torch, current = prepare_environment(
            args.hw_profile, args.cores, args.task,
            language=harness.source_language(Path(json.loads(args.results.read_text().splitlines()[0])["source"]["path"])))
        run, rows, source = load_results(args.results.resolve(), task, current)
        directory = args.state_dir.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with state_lock(directory), tempfile.TemporaryDirectory(prefix="coreforge-driver-") as driver_tmp:
            state_path = directory / "state.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else {
                "schema_version": 1, "task": getattr(task, "TASK_NAME", args.task.stem),
                "context": current, "hardware_profile": profile["profile"], "workloads": {},
                "versions": {}, "history": []}
            expected_task = getattr(task, "TASK_NAME", args.task.stem)
            if state.get("task", expected_task) != expected_task:
                raise AdmissionError("state belongs to another task")
            if state["context"] != current:
                raise AdmissionError("state belongs to another task, environment, or evaluation protocol")
            def evaluate(cid, variant, index):
                path = directory / "candidates" / f"{cid}{harness.source_suffix(flags)}"
                return measure(task, variant, index, path, profile, compiler, flags,
                               args.cores, args.timeout, torch,
                               harness.build_native_driver(Path(driver_tmp), profile, torch, task))
            updated = admit(state, run, rows, source, directory, task, evaluate)
            save(directory, updated)
            print(json.dumps({k: v["status"] for k, v in updated["history"][-1]["outcomes"].items()}))
        return 0
    except (AdmissionError, harness.StageError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"admission failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
