#!/usr/bin/env python3
"""Run one GEMM candidate through the unified single-candidate harness.

Example on the target::

    python3 -m bench.harness.run_gemm --hw-profile profiles/armv8_sve_codex/hw_profile.json \
      --run-dir runs/armv8_sve_codex/GEMM_01/run_01 --cores 0
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from bench.harness import perf_harness
from bench.harness import candidate_policy
from bench.harness.diagnostics import compact_error
from bench.harness import bench as candidate_bench  # noqa: E402

N_CORRECT = 5
N_SAMPLES = 9
BASE_SEED = 1000
TIMING_SEED = 42
DEFAULT_TIMEOUT = 30.0
TIMING_PROTOCOL = "native_operator_v1"
NATIVE_DIR = Path(__file__).resolve().parent / "native"
NATIVE_DRIVER = NATIVE_DIR / "gemm_driver.cpp"
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE"}


PROCESS_RECORDS = []


def invalid_type(stage, reason=""):
    if stage == "compile": return "compile_invalid"
    if stage in ("abi", "symbol") or "no gemm_f32 entry" in reason: return "abi_invalid"
    if stage.startswith("baseline") or stage in ("setup", "driver_compile"): return "harness_error"
    if stage == "runtime" or "timed out" in reason or "process_exit=" in reason: return "runtime_invalid"
    if stage == "correctness" or (stage == "candidate_timing" and any(
            marker in reason for marker in ("exceeds tolerance", "NaN", "output size", "missing candidate output"))):
        return "correctness_invalid"
    if stage == "candidate_timing": return "runtime_invalid"
    return "harness_error"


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


def shape_keys(task):
    return tuple(getattr(task, "SHAPE_KEYS", ("M", "N", "K")))


def shape_of(task, variant):
    return {key: int(variant[key]) for key in shape_keys(task)}


def output_specs(task, inputs, reference):
    return ([(name, np.asarray(inputs[name]).size)
             for name, kind in task.ARGS if kind == "in"],
            [(name, np.asarray(reference[name]).size)
             for name, kind in task.ARGS if kind == "out"])


def correctness_inputs(task, variant, index):
    provider = getattr(task, "get_correctness_inputs", None)
    if provider is not None:
        return provider(index, variant, BASE_SEED, N_CORRECT)
    return [(task.get_inputs(np.random.default_rng(BASE_SEED + index * 100 + group * 7), variant), None)
            for group in range(N_CORRECT)]


def run_process(argv: list[str], *, timeout: float, env: dict[str, str] | None = None,
                stage: str = "runtime"):
    merged = os.environ.copy()
    merged["LC_ALL"] = "C"
    if env:
        merged.update(env)
    started = time.monotonic()
    record = {"stage": stage, "command": argv}
    try:
        result = subprocess.run(argv, capture_output=True, text=True,
                                timeout=timeout, env=merged)
        record["returncode"] = result.returncode
        return result
    except subprocess.TimeoutExpired as exc:
        raise StageError(stage, f"command timed out after {timeout:g}s: {argv[0]}") from exc
    except OSError as exc:
        raise StageError(stage, str(exc)) from exc
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        PROCESS_RECORDS.append(record)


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


def check_candidate_source(source, *, allow_openmp=False):
    try:
        candidate_policy.check_source(source, allow_openmp=allow_openmp)
    except ValueError as exc:
        raise StageError("compile", str(exc)) from exc


def check_candidate_symbols(library, timeout):
    result = run_process(["nm", "-D", "--undefined-only", str(library)],
                         timeout=timeout, stage="compile")
    Path(library).with_suffix(".external_symbols.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise StageError("compile", "candidate external-symbol inspection failed: " + compact_error(result.stderr))
    try:
        candidate_policy.check_symbols(result.stdout)
    except ValueError as exc:
        raise StageError("compile", str(exc)) from exc
    return result.stdout


def candidate_flags(flags: list[str]) -> list[str]:
    standard = "-std=c++17" if source_suffix(flags) == ".cpp" else "-std=c11"
    return [*[f for f in flags if not f.startswith("-std=")], standard, "-fPIC", "-shared"]


def source_suffix(flags):
    return ".cpp" if "-std=c++17" in flags else ".c"


def source_language(path):
    suffix = Path(path).suffix
    if suffix not in (".c", ".cpp"):
        raise ValueError("candidate source must be .c or .cpp")
    return "cpp" if suffix == ".cpp" else "c"


def native_build_config(profile: dict, torch) -> dict:
    root = Path(torch.__file__).resolve().parent
    compiler = profile.get("profile", {}).get("toolchain", {}).get("c++", {}).get("path")
    compiler = compiler or shutil.which("g++")
    if not compiler or not (root / "include/ATen/ATen.h").exists():
        raise StageError("driver_compile", "g++ and the installed PyTorch C++ headers are required")
    return {"compiler": compiler, "torch_root": str(root),
            "flags": ["-O3", "-std=c++17",
                      f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
                      f"-DCOREFORGE_TARGET_SEC={candidate_bench.MEASURE_TARGET_SEC}"],
            "libraries": ["torch_cpu", "c10", "dl"],
            "library_dirs": [str(root / "lib"), str(root.parent / "torch.libs")]}


def evaluation_context(task_path, profile, cores, compiler, flags, torch, task=None):
    driver = NATIVE_DRIVER if task is None else NATIVE_DIR.joinpath(
        getattr(task, "DRIVER_SOURCE", "gemm_driver.cpp"))
    contract_source = getattr(task, "CONTRACT_SOURCE", None)
    driver_headers = getattr(task, "DRIVER_HEADERS", ())
    return {
        "task_sha256": hashlib.sha256(Path(task_path).read_bytes()).hexdigest(),
        **({"upstream_source_sha256": task.UPSTREAM["sha256"],
            "task_inventory_sha256": hashlib.sha256((ROOT / "doc/kernelbench_l1_inventory.json").read_bytes()).hexdigest()}
           if task is not None and hasattr(task, "UPSTREAM") else {}),
        **({"task_contract_sha256": hashlib.sha256(Path(contract_source).read_bytes()).hexdigest()}
           if contract_source else {}),
        **({"driver_header_sha256": {name: hashlib.sha256(driver.with_name(name).read_bytes()).hexdigest()
                                      for name in driver_headers}} if driver_headers else {}),
        **({"output_allocation": "inside both native calls; output release within each timed iteration"}
           if getattr(task, "ALLOCATES_OUTPUT", False) else {}),
        "profile_id": profile.get("profile_id"),
        "target": profile.get("target"), "threads": 1,
        "cpus": sorted(parse_cores(cores)),
        "compiler": compiler, "flags": candidate_flags(flags),
        "torch_version": str(torch.__version__),
        "torch_build": torch.__config__.show(),
        "native_build": native_build_config(profile, torch),
        "timing_protocol": TIMING_PROTOCOL, "thread_env": THREAD_ENV,
        "protocol_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
        "perf_region_sha256": hashlib.sha256((NATIVE_DIR / "perf_region.h").read_bytes()).hexdigest(),
    }


def backend_info(torch, task=None) -> dict:
    library = Path(torch.__file__).resolve().parent / "lib/libtorch_cpu.so"
    result = run_process(["ldd", str(library)], timeout=DEFAULT_TIMEOUT, stage="setup")
    if result.returncode:
        raise StageError("setup", "cannot inspect the installed libtorch_cpu dependencies")
    linked = [re.sub(r"\s+\(0x[0-9a-fA-F]+\)", "", line.strip())
              for line in result.stdout.splitlines()
              if any(name in line.lower() for name in ("blas", "mkl", "dnnl", "gomp", "armpl"))]
    return {"entry": getattr(task, "BASELINE_ENTRY", "at::mm_out") if task is not None else "at::mm_out",
            "torch_version": str(torch.__version__),
            "linked_libraries": linked, "build": torch.__config__.show(),
            "kernel_dispatch": "PyTorch selects its CPU kernel; linked libraries do not prove a specific microkernel"}


def build_native_driver(directory: Path, profile: dict, torch, task=None, timeout=120.0) -> Path:
    """Compile once per run/admission call in a caller-owned temporary directory."""
    driver_source = NATIVE_DRIVER if task is None else NATIVE_DIR.joinpath(
        getattr(task, "DRIVER_SOURCE", "gemm_driver.cpp"))
    binary = directory / (driver_source.stem)
    if binary.exists():
        return binary
    config = native_build_config(profile, torch)
    root = Path(config["torch_root"])
    command = [config["compiler"], *config["flags"], "-I", str(root / "include"),
               str(driver_source), "-L", str(root / "lib"),
               *[f"-Wl,-rpath,{path}" for path in config["library_dirs"]],
               *[f"-Wl,-rpath-link,{path}" for path in config["library_dirs"]],
               *["-l" + name for name in config["libraries"]],
               "-o", str(binary)]
    built = run_process(command, timeout=timeout, stage="driver_compile")
    (directory / "driver_compile.stderr.log").write_text(built.stderr)
    (directory / "driver_compile.command.json").write_text(json.dumps(command))
    if built.returncode:
        raise StageError("driver_compile", compact_error(built.stderr or built.stdout or "driver build failed"))
    return binary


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
    cases = correctness_inputs(task, variant, index)
    for group, (inputs, case_seed) in enumerate(cases):
        reference = task.get_reference(inputs, variant)
        if in_specs is None:
            in_specs, out_specs = output_specs(task, inputs, reference)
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


def compiler_for(profile: dict[str, Any], language="c") -> tuple[str, list[str]]:
    compiler = profile.get("profile", {}).get("toolchain", {}).get("c++" if language == "cpp" else "c", {}).get("path")
    compiler = compiler or shutil.which("g++" if language == "cpp" else "gcc")
    if not compiler:
        raise StageError("compile", "gcc was not found")
    flags = list(candidate_bench.FLAGS)
    if language == "cpp":
        flags = [f for f in flags if not f.startswith("-std=")] + ["-std=c++17"]
    if profile.get("profile", {}).get("toolchain", {}).get("march_native_ok") is False:
        flags = [flag for flag in flags if flag != "-march=native"]
    return compiler, flags


def native_command(binary: Path, side: str, mode: str, input_dir: Path,
                   output_dir: Path, variant: dict, library: Path,
                   cores: str | None, task=None) -> list[str]:
    keys = shape_keys(task) if task is not None else ("M", "N", "K")
    command = [str(binary), side, mode, str(input_dir), str(output_dir),
               *[str(variant[k]) for k in keys], str(library)]
    return ["taskset", "-c", cores, *command] if cores else command


def native_run(binary: Path, side: str, mode: str, input_dir: Path, output_dir: Path,
               variant: dict, library: Path, cores: str | None,
               timeout: float, stage: str, task=None) -> str:
    for name, kind in task.ARGS if task is not None else (("C", "out"),):
        if kind == "out":
            (output_dir / f"{name}.bin").unlink(missing_ok=True)
    result = run_process(native_command(binary, side, mode, input_dir, output_dir,
                                        variant, library, cores, task),
                         timeout=timeout, env=THREAD_ENV, stage=stage)
    if result.returncode:
        raise StageError(stage, f"process_exit={result.returncode}: " +
                         compact_error(result.stderr or result.stdout or "native process failed"))
    parse_runtime(result.stdout, stage=stage)
    return result.stdout


def parse_runtime(stdout: str, *, stage: str) -> dict[str, int | None]:
    match = re.search(r"NATIVE_RUNTIME threads=(\d+) interop_threads=(\d+) openblas_threads=(-?\d+)", stdout)
    if not match:
        raise StageError(stage, "native driver did not emit runtime thread counts")
    intra, inter, blas = map(int, match.groups())
    if intra != 1 or inter != 1 or blas not in (-1, 1):
        raise StageError(stage, "native runtime thread counts do not match single-thread configuration")
    return {"threads": intra, "interop_threads": inter,
            "openblas_threads": None if blas == -1 else blas}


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


def parse_sample(stdout: str, *, stage: str = "candidate_timing") -> tuple[float, int]:
    match = re.search(r"BENCH_SAMPLE ns_per_iter=([0-9.eE+-]+) iters=(\d+)", stdout)
    if not match:
        raise StageError(stage, "native driver did not emit BENCH_SAMPLE")
    ns, iters = float(match.group(1)), int(match.group(2))
    if not math.isfinite(ns) or ns <= 0 or iters <= 0:
        raise StageError(stage, "invalid native timing sample")
    return ns, iters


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
                  *, stage: str, variant=None) -> float:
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
        validate = getattr(task, "validate_output", None)
        if validate is not None:
            valid, reason = validate(output, reference, variant or getattr(task, "SHAPES", {}))
            if not valid:
                raise StageError(stage, reason)
    return max_error


def evaluate_variant(task, variant, index, *, work_dir: Path, candidate: Path,
                     compiler: str, flags: list[str], cores: str | None,
                     timeout: float, torch, native_binary: Path | None = None,
                     collect_perf: bool = True, timeout_for=None) -> dict[str, Any]:
    limit = lambda stage: timeout_for(stage) if timeout_for else timeout
    label = variant.get("label", f"v{index}")
    record: dict[str, Any] = {
        "label": label, "shape": shape_of(task, variant),
        "seeds": {"correctness": [BASE_SEED + index * 100 + group * 7
                                    for group in range(N_CORRECT)], "timing": TIMING_SEED},
        "correct": False, "baseline_correct": False,
        "timing": {"protocol": TIMING_PROTOCOL, "candidate_ns": [], "pytorch_ns": [],
                   "order": [], "candidate_runtime": [], "pytorch_runtime": []},
    }
    check_candidate_source(candidate.read_text())
    _, out_specs, groups, timing_dir, timing_ref, _ = prepare_variant(task, variant, work_dir, index)
    library = work_dir / f"kernel_{label}.so"
    fixed_flags = candidate_flags(flags)
    built = run_process([compiler, *fixed_flags, str(candidate), "-o", str(library), "-lm"],
                        timeout=limit("compile"), stage="compile")
    (work_dir / "compile.stderr.log").write_text(built.stderr)
    (work_dir / "compile.stdout.log").write_text(built.stdout)
    if built.returncode:
        raise StageError("compile", compact_error(built.stderr or built.stdout or "compiler failed"))
    symbols = check_candidate_symbols(library, limit("compile"))
    record["compile"] = {"ok": True, "flags": fixed_flags}
    record["implementation"] = {"policy": "handwritten", "external_symbols": symbols}
    binary = native_binary or build_native_driver(work_dir, {}, torch, task)
    errors = {"candidate": 0.0, "pytorch": 0.0}
    for group_dir, reference in groups:
        for side, stage in (("candidate", "correctness"), ("pytorch", "baseline_correctness")):
            native_run(binary, side, "correct", group_dir, group_dir, variant,
                       library, cores, limit(stage), stage, task)
            errors[side] = max(errors[side], check_outputs(task, group_dir, reference,
                                                         out_specs, stage=stage, variant=variant))
    record.update(correct=True, baseline_correct=True, max_abs_err=errors["candidate"],
                  baseline_max_abs_err=errors["pytorch"])
    for sample in range(N_SAMPLES):
        order = ("candidate", "pytorch") if sample % 2 == 0 else ("pytorch", "candidate")
        for side in order:
            stage = "candidate_timing" if side == "candidate" else "baseline_timing"
            stdout = native_run(binary, side, "sample", timing_dir, timing_dir,
                                variant, library, cores, limit(stage), stage, task)
            ns, iters = parse_sample(stdout, stage=stage)
            check_outputs(task, timing_dir, timing_ref, out_specs, stage=stage, variant=variant)
            record["timing"][side + "_ns"].append(ns)
            record["timing"].setdefault(side + "_iters", []).append(iters)
            record["timing"][side + "_runtime"].append(parse_runtime(stdout, stage=stage))
        record["timing"]["order"].append("_then_".join(order))
    candidate_median = statistics.median(record["timing"]["candidate_ns"])
    pytorch_median = statistics.median(record["timing"]["pytorch_ns"])
    record["timing"].update({
        "candidate_median_ns": candidate_median, "pytorch_median_ns": pytorch_median,
        "speedup": pytorch_median / candidate_median,
        "candidate_gflops": task.FLOPS(variant) / candidate_median,
        "pytorch_gflops": task.FLOPS(variant) / pytorch_median,
    })
    if collect_perf:
        record["perf"] = {
                "candidate": perf_harness.collect(
                native_command(binary, "candidate", "profile", timing_dir, timing_dir,
                               variant, library, cores, task), timeout=timeout, env=THREAD_ENV,
                    context={"shape": shape_of(task, variant), "cores": cores, "threads": 1,
                             "compiler": compiler, "flags": fixed_flags, "torch": str(torch.__version__),
                             "host": os.uname().nodename,
                             "region_sha256": hashlib.sha256((NATIVE_DIR / "perf_region.h").read_bytes()).hexdigest(),
                             "driver_sha256": hashlib.sha256((NATIVE_DIR / getattr(task, "DRIVER_SOURCE", "gemm_driver.cpp")).read_bytes()).hexdigest()},
                    source_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest()),
            "pytorch": perf_harness.collect(
                native_command(binary, "pytorch", "profile", timing_dir, timing_dir,
                               variant, library, cores, task), timeout=timeout, env=THREAD_ENV,
                    context={"shape": shape_of(task, variant), "cores": cores, "threads": 1,
                             "compiler": compiler, "flags": fixed_flags, "torch": str(torch.__version__),
                             "host": os.uname().nodename,
                             "region_sha256": hashlib.sha256((NATIVE_DIR / "perf_region.h").read_bytes()).hexdigest(),
                             "driver_sha256": hashlib.sha256((NATIVE_DIR / getattr(task, "DRIVER_SOURCE", "gemm_driver.cpp")).read_bytes()).hexdigest()},
                    source_sha256="pytorch"),
        }
    else:
        record["perf"] = {"status": "not_collected", "reason": "scan diagnostics are deferred to admission"}
    return record


def write_report(path: Path, run: dict[str, Any], variants: list[dict[str, Any]],
                 failure: dict[str, str] | None):
    operator = run.get("operator", "gemm")
    lines = [f"# {run['task']} unified single-candidate run", "",
             f"任务：{run['task']}；算子：FP32 row-major {operator}；线程数：1",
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
            status = "未评测（前序失败后停止）" if item.get("status") == "not_evaluated" else "fail"
            row = f"| {item['label']} | n/a | n/a | n/a | {status} |"
        lines.append(row)
    lines += ["", f"结果：{'pass' if run['all_ok'] else 'fail'}"]
    lines += ["", f"计时协议：{run.get('timing_protocol', 'not_started')}；同一 C++ 驱动，CLOCK_MONOTONIC，50ms 自适应样本，2 轮预热，9 组交替取中位数。",
              "基线和候选使用同一原生驱动。"]
    if run.get("allocates_output"):
        lines += ["双方在完整调用中分配输出，每次迭代结束释放输出。"]
    else:
        lines += ["双方在计时前预分配输出。"]
    lines += ["计时包含算子调用和内部 packing、布局转换及工作空间。输入准备、文件读写和 InferenceMode 设置在计时前后完成。",
              "加速比 = PyTorch / candidate，大于 1 表示超过 PyTorch。"]
    backend = run.get("baseline_backend", {})
    lines += [f"PyTorch：{backend.get('torch_version', 'unknown')}；链接后端：" +
              "; ".join(backend.get("linked_libraries", [])),
              "链接库是构建证据，不代表已追踪到具体微内核。"]
    if failure:
        lines += [f"失败阶段：{failure['stage']}", f"失败原因：{failure['reason'].splitlines()[0][:300]}"]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified single-candidate GEMM harness")
    parser.add_argument("--task", default=str(ROOT / "tasks/GEMM_01.py"))
    parser.add_argument("--candidate", default=str(EXAMPLES_DIR / "gemm_naive.c"))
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
    started_monotonic = time.monotonic()
    started_ns = time.monotonic_ns()
    started_at = time.time()
    run = {"schema_version": 4, "record_type": "run", "task": task_path.stem,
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
        run["operator"] = getattr(task, "OPERATOR", "gemm")
        if getattr(task, "ALLOCATES_OUTPUT", False):
            run["allocates_output"] = True
        compiler, flags = compiler_for(profile, source_language(candidate))
        try:
            import torch
        except ImportError as exc:
            raise StageError("baseline_correctness", "PyTorch is required for the formal baseline") from exc
        torch.set_num_threads(1)
        run["baseline_backend"] = backend_info(torch, task)
        run["timing_protocol"] = TIMING_PROTOCOL
        apply_affinity(args.cores)
        if args.cores:
            run["evaluation_context"] = evaluation_context(
                task_path, profile, args.cores, compiler, flags, torch, task)
        with tempfile.TemporaryDirectory(prefix="coreforge-gemm-", dir=run_dir) as temp:
            work_dir = Path(temp)
            if getattr(task, "START_PREFLIGHT", False):
                from bench.harness import operator_preflight
                failure = operator_preflight.check(
                    candidate.read_text(), (task, profile, compiler, flags, torch, {}),
                    run_dir / "preflight", args.timeout)
                if failure is not None:
                    raise StageError(failure["stage"], failure["reason"])
            native_binary = build_native_driver(work_dir, profile, torch, task)
            for index, variant in enumerate(task.VARIANTS):
                try:
                    variants.append(evaluate_variant(task, variant, index, work_dir=work_dir,
                                                    candidate=candidate, compiler=compiler,
                                                    flags=flags, cores=args.cores,
                                                    timeout=args.timeout, torch=torch,
                                                    native_binary=native_binary))
                except StageError as exc:
                    variants.append({"label": variant.get("label", f"v{index}"),
                                     "shape": shape_of(task, variant),
                                     "correct": False, "baseline_correct": False,
                                     "failure": {"stage": exc.stage, "reason": exc.reason},
                                     "timing": {"candidate_ns": [], "pytorch_ns": [], "order": []}})
                    failure = {"stage": exc.stage, "reason": exc.reason}
                    for skipped in task.VARIANTS[index + 1:]:
                        variants.append({"label": skipped["label"],
                                         "shape": shape_of(task, skipped),
                                         "status": "not_evaluated", "reason": "stopped after previous workload failed"})
                    break
        run["all_ok"] = len(variants) == len(task.VARIANTS) and all(
            item.get("correct") and item.get("baseline_correct") and
            item.get("timing", {}).get("candidate_median_ns") for item in variants)
    except StageError as exc:
        failure = {"stage": exc.stage, "reason": exc.reason}
    except KeyboardInterrupt:
        failure = {"stage": "interrupted", "reason": "run interrupted by user"}
    except Exception as exc:
        failure = {"stage": "setup", "reason": f"{type(exc).__name__}: {exc}"}

    run["failure"] = failure
    run["wall_clock"] = {"started_at_epoch_seconds": started_at,
                          "ended_at_epoch_seconds": time.time(),
                          "elapsed_seconds": time.monotonic() - started_monotonic,
                          "started_monotonic_ns": started_ns,
                          "ended_monotonic_ns": time.monotonic_ns(),
                          "clock": "CLOCK_MONOTONIC + UTC epoch timestamps",
                          "status": "completed" if failure is None else
                                   ("interrupted" if failure.get("stage") == "interrupted" else "failed")}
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
