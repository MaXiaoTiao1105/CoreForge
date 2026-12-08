"""Bounded ARM runner for the hardware world-model calibration shared object.

The C++ source is compiled with the same PIC/shared context used for candidates.
Each native call is a separately bounded child command, so a bad probe cannot
hang the caller or silently turn a partial calibration into a complete one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "bench/harness/native/hardware_world_model_probes.cpp"
DEFAULT_CPU = "80"
DEFAULT_TIMEOUT = 10.0
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "OMP_DYNAMIC": "FALSE", "LC_ALL": "C"}
MICROKERNELS = (
    (4, 2, 1), (4, 2, 4), (4, 4, 1), (6, 3, 1), (6, 4, 1),
    (8, 2, 1), (8, 3, 1), (8, 3, 2), (8, 3, 4),
)
CACHE_SIZES_KIB = (8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512,
                   768, 1024, 2048, 4096, 8192, 16384, 65536)
FMA_ACCUMULATORS = (4, 8, 12, 16, 24, 28, 30)
B_STRIDES = (("96B_packed", 96), ("256B", 256), ("1KiB", 1024), ("4KiB", 4096),
             ("8KiB", 8192), ("16KiB", 16384), ("16KiB_plus_256B", 16384 + 256), ("32KiB", 32768))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive(value: Any, name: str, *, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    if integer and type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def validate_snapshot(value: dict[str, Any]) -> dict[str, Any]:
    """Validate the public JSON contract without requiring an ARM host."""
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("unsupported probe snapshot schema")
    if value.get("status") not in {"ok", "partial", "unknown"}:
        raise ValueError("snapshot status must be ok, partial or unknown")
    environment = value.get("environment")
    required_environment = ("target", "cpu", "sve_vl", "gcc_version", "compiler_flags", "source_sha256")
    if not isinstance(environment, dict) or any(key not in environment for key in required_environment):
        raise ValueError("snapshot environment fingerprint is incomplete")
    _positive(environment["cpu"], "environment.cpu", integer=True)
    _positive(environment["sve_vl"], "environment.sve_vl", integer=True)
    if not isinstance(environment["compiler_flags"], list) or not environment["source_sha256"]:
        raise ValueError("snapshot compiler flags or source hash is missing")
    if not isinstance(value.get("probes"), dict):
        raise ValueError("snapshot probes must be an object")
    for name, probe in value["probes"].items():
        if not isinstance(probe, dict) or probe.get("status") not in {"ok", "partial", "unknown"}:
            raise ValueError(f"probe {name} has an invalid status")
        if "runs" not in probe or not isinstance(probe["runs"], list):
            raise ValueError(f"probe {name} must retain raw runs")
        if probe["status"] == "ok" and "median" not in probe and not isinstance(probe.get("metrics"), dict):
            raise ValueError(f"probe {name} is ok without a median or metric summaries")
        if isinstance(probe.get("metrics"), dict):
            for label, metric in probe["metrics"].items():
                if metric.get("status") == "ok" and "median" not in metric:
                    raise ValueError(f"probe {name}/{label} is ok without a median")
    return value


def _compiler_version(compiler: str, timeout: float) -> tuple[str | None, dict[str, Any]]:
    try:
        result = subprocess.run([compiler, "--version"], capture_output=True, text=True,
                                timeout=min(timeout, 2.0), env={**os.environ, **THREAD_ENV}, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, {"status": "unknown", "reason": type(exc).__name__}
    line = next((line.strip() for line in result.stdout.splitlines() if line.strip()), None)
    return line, {"status": "ok" if result.returncode == 0 else "unknown",
                  "returncode": result.returncode, "stdout_tail": result.stdout[-1000:],
                  "stderr_tail": result.stderr[-1000:]}


def _compile(build_dir: Path, compiler: str, timeout: float) -> dict[str, Any]:
    build_dir.mkdir(parents=True, exist_ok=True)
    library = build_dir / "libhardware_world_model_probes.so"
    flags = ["-O3", "-march=native", "-std=c++17", "-fPIC", "-shared"]
    command = [compiler, *flags, str(SOURCE), "-o", str(library), "-lm"]
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                timeout=timeout, env={**os.environ, **THREAD_ENV}, check=False)
    except subprocess.TimeoutExpired as exc:
        return {"status": "unknown", "reason": "compile_timeout", "timeout_seconds": timeout,
                "command": command, "elapsed_seconds": time.monotonic() - start,
                "stderr_tail": str(exc)}
    except OSError as exc:
        return {"status": "unknown", "reason": f"compile_error:{type(exc).__name__}",
                "command": command, "elapsed_seconds": time.monotonic() - start,
                "stderr_tail": str(exc)}
    record = {"status": "ok" if result.returncode == 0 and library.is_file() else "unknown",
              "command": command, "returncode": result.returncode,
              "elapsed_seconds": time.monotonic() - start,
              "stdout_tail": result.stdout[-1000:], "stderr_tail": result.stderr[-2000:],
              "library": str(library)}
    if library.is_file():
        record["library_sha256"] = sha256_file(library)
    return record


def _call_command(library: Path, request: dict[str, Any], cpu: str | None) -> list[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "--invoke",
               "--library", str(library), "--call-json", json.dumps(request, separators=(",", ":"))]
    if cpu and shutil.which("taskset"):
        command = ["taskset", "-c", cpu, *command]
    return command


def _invoke(library: Path, request: dict[str, Any]) -> float | int:
    import ctypes

    lib = ctypes.CDLL(str(library))
    name = request["function"]
    function = getattr(lib, name)
    integer_result = name == "cfwm_sve_vl"
    function.restype = ctypes.c_int64 if integer_result else ctypes.c_double
    function.argtypes = [ctypes.c_int64] * len(request.get("args", []))
    result = function(*[ctypes.c_int64(int(value)) for value in request.get("args", [])])
    if not math.isfinite(float(result)) or float(result) <= 0:
        raise ValueError(f"probe returned invalid value: {result!r}")
    return int(result) if integer_result else float(result)


def _run_call(library: Path, request: dict[str, Any], *, cpu: str | None,
              timeout: float) -> dict[str, Any]:
    command = _call_command(library, request, cpu)
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                timeout=timeout, env={**os.environ, **THREAD_ENV}, check=False)
    except subprocess.TimeoutExpired:
        return {"status": "unknown", "reason": "run_timeout", "request": request,
                "command": command, "elapsed_seconds": time.monotonic() - start}
    except OSError as exc:
        return {"status": "unknown", "reason": f"run_error:{type(exc).__name__}",
                "request": request, "command": command, "elapsed_seconds": time.monotonic() - start}
    record = {"status": "unknown" if result.returncode else "ok", "request": request,
              "command": command, "returncode": result.returncode,
              "elapsed_seconds": time.monotonic() - start,
              "stdout_tail": result.stdout[-1000:], "stderr_tail": result.stderr[-1000:]}
    if result.returncode:
        record["reason"] = "probe_process_failed"
        return record
    try:
        payload = json.loads(result.stdout)
        record["value"] = payload["value"]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        record["status"] = "unknown"
        record["reason"] = f"invalid_probe_output:{type(exc).__name__}"
    return record


def _request(function: str, args: list[int], label: str, **metadata: Any) -> dict[str, Any]:
    return {"function": function, "args": args, "label": label, **metadata}


def _probe_requests(mode: str, request: dict[str, Any] | None = None) -> dict[str, list[dict[str, Any]]]:
    if mode == "single":
        if not request or request.get("probe") not in {"sve_fma", "microkernel_l1", "cache_bw", "stride_alias", "b_strip", "cold_b"}:
            raise ValueError("single mode requires a supported probe request")
        return {request["probe"]: [_request_for_public_request(request)]}
    requests: dict[str, list[dict[str, Any]]] = {}
    if mode in {"all", "sve_fma"}:
        requests["sve_fma"] = [_request("cfwm_fma_gflops", [acc, 100000], f"acc_{acc}", accumulators=acc)
                                for acc in FMA_ACCUMULATORS]
    if mode in {"all", "microkernel_l1"}:
        requests["microkernel_l1"] = [
            _request("cfwm_microkernel_gflops", [mr, nr, unroll, 512, 128, nr * 8],
                     f"{mr}x{nr}VL_u{unroll}", MR=mr, NR_VL=nr, unroll_k=unroll,
                     reps=512, kc=128, tail=nr * 8)
            for mr, nr, unroll in MICROKERNELS]
    if mode in {"all", "cache_bw"}:
        requests["cache_bw"] = [_request("cfwm_cache_read_gbps", [size * 1024, max(1, (128 * 1024 * 1024) // (size * 1024))],
                                          f"{size}KiB", size_kib=size)
                                for size in CACHE_SIZES_KIB]
    if mode in {"all", "stride_alias"}:
        requests["stride_alias"] = [_request("cfwm_stride_ns_per_k", [mr, stride, 512],
                                              f"MR{mr}_{stride}B", MR=mr, stride_bytes=stride)
                                     for mr in (4, 6, 8) for stride in (256, 1024, 4096, 8192, 8192 + 256,
                                                                          16384, 16384 + 256, 32768, 32768 + 256, 65536)]
    if mode in {"all", "b_strip"}:
        requests["b_strip"] = [_request("cfwm_b_strip_gbps", [stride, kc, 3, max(1, 10000 // (kc // 128))],
                                         f"{label}_kc{kc}", stride_bytes=stride, kc=kc,
                                         nr_vl=3, stride_label=label)
                                for label, stride in B_STRIDES for kc in (128, 256)]
    if mode in {"all", "cold_b"}:
        requests["cold_b"] = [_request("cfwm_cold_b_gbps", [n, kc, nr, max(1, (32 * 1024 * 1024) // max(1, n * (2048 if n < 4096 else 4096) * 4))],
                                        f"N{n}_kc{kc}_{nr}vl", N=n, kc=kc, nr_vl=nr)
                                for n in (64, 256, 1024, 4096) for kc in (128, 256) for nr in (2, 3)]
    return requests


def _request_for_public_request(request: dict[str, Any]) -> dict[str, Any]:
    probe = request["probe"]
    if probe == "sve_fma":
        acc = _positive(request["accumulators"], "accumulators", integer=True)
        return _request("cfwm_fma_gflops", [acc, int(request.get("iters", 100000))], f"acc_{acc}", accumulators=acc)
    if probe == "microkernel_l1":
        mr = _positive(request["MR"], "MR", integer=True); nr = _positive(request["NR_VL"], "NR_VL", integer=True)
        unroll = _positive(request["unroll_k"], "unroll_k", integer=True)
        kc = _positive(request.get("kc", 128), "kc", integer=True)
        return _request("cfwm_microkernel_gflops", [mr, nr, unroll, int(request.get("reps", 512)), kc, nr * 8],
                        f"{mr}x{nr}VL_u{unroll}", MR=mr, NR_VL=nr, unroll_k=unroll, reps=request.get("reps", 512), kc=kc, tail=nr*8)
    if probe == "cache_bw":
        size = _positive(request["size_kib"], "size_kib", integer=True)
        return _request("cfwm_cache_read_gbps", [size * 1024, int(request.get("reps", 1))], f"{size}KiB", size_kib=size)
    if probe == "stride_alias":
        mr = _positive(request["MR"], "MR", integer=True); stride = _positive(request["stride_bytes"], "stride_bytes", integer=True)
        return _request("cfwm_stride_ns_per_k", [mr, stride, int(request.get("reps", 512))], f"MR{mr}_{stride}B", MR=mr, stride_bytes=stride)
    if probe == "b_strip":
        stride = _positive(request["stride_bytes"], "stride_bytes", integer=True)
        kc = _positive(request["kc"], "kc", integer=True)
        nr = _positive(request.get("nr_vl", 3), "nr_vl", integer=True)
        return _request("cfwm_b_strip_gbps", [stride, kc, nr, int(request.get("reps", 10000))],
                        f"stride{stride}_kc{kc}", stride_bytes=stride, kc=kc, nr_vl=nr)
    n = _positive(request["N"], "N", integer=True); kc = _positive(request["kc"], "kc", integer=True); nr = _positive(request["nr_vl"], "nr_vl", integer=True)
    return _request("cfwm_cold_b_gbps", [n, kc, nr, int(request.get("sweeps", 1))], f"N{n}_kc{kc}_{nr}vl", N=n, kc=kc, nr_vl=nr)


def _summarize(label: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(run["value"]) for run in runs if run.get("status") == "ok" and isinstance(run.get("value"), (int, float))]
    statuses = {run.get("status") for run in runs}
    status = "ok" if len(values) == len(runs) and values else ("partial" if values else "unknown")
    record: dict[str, Any] = {"label": label, "status": status, "runs": runs,
                               "sample_count": len(values)}
    if values:
        record["median"] = statistics.median(values)
        record["mean"] = statistics.fmean(values)
        record["stdev"] = statistics.stdev(values) if len(values) > 1 else 0.0
        record["min"] = min(values); record["max"] = max(values)
    if status != "ok":
        record["failure_statuses"] = sorted(statuses)
    return record


def _median_metric(metrics: dict[str, Any], label: str) -> float | None:
    value = metrics.get(label, {}).get("median")
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _world_model_compatibility(result: dict[str, Any]) -> dict[str, Any]:
    """Project the new grouped snapshot into b070a75's GEMM calibration shape."""
    groups = result.get("probes", {})
    metrics = {name: row.get("metrics", {}) for name, row in groups.items()}
    probes: dict[str, Any] = {
        "svcntw": result.get("environment", {}).get("sve_vl"),
        "probe1_sve_fma_gflops": {}, "probe2_microkernel_l1_gflops": {},
        "probe3_cache_bw_gbps": {}, "probe4a_multirow_a_ns_per_k": {},
        "probe4b_bstrip_gbps": {},
    }
    for label, metric in metrics.get("sve_fma", {}).items():
        value = _median_metric(metrics["sve_fma"], label)
        if value is not None:
            probes["probe1_sve_fma_gflops"][label] = value
    for label, metric in metrics.get("microkernel_l1", {}).items():
        value = _median_metric(metrics["microkernel_l1"], label)
        if value is not None:
            probes["probe2_microkernel_l1_gflops"][label] = value
    for label in metrics.get("cache_bw", {}):
        value = _median_metric(metrics["cache_bw"], label)
        if value is not None:
            probes["probe3_cache_bw_gbps"][label] = value
    for label in metrics.get("stride_alias", {}):
        value = _median_metric(metrics["stride_alias"], label)
        if value is None:
            continue
        prefix, raw_stride = label.split("_", 1)
        stride_names = {"256B": "256B", "1KiB": "1KiB", "4KiB": "4KiB", "8KiB": "8KiB",
                        "8KiB_plus_256B": "8KiB_plus_256B", "16KiB": "16KiB", "16KiB_plus_256B": "16KiB_plus_256B",
                        "32KiB": "32KiB", "32KiB_plus_256B": "32KiB_plus_256B", "64KiB": "64KiB"}
        stride_name = stride_names.get(raw_stride, raw_stride)
        probes["probe4a_multirow_a_ns_per_k"].setdefault(stride_name, {})[prefix] = value
    for label in metrics.get("b_strip", {}):
        value = _median_metric(metrics["b_strip"], label)
        if value is None:
            continue
        stride, kc = label.rsplit("_", 1)
        kc_value = kc[2:] if kc.startswith("kc") else kc
        probes["probe4b_bstrip_gbps"].setdefault(stride, {})[f"kc{kc_value}"] = value
    cold: dict[str, Any] = {"probe4b_cold_matrix_gbps": {}}
    for label in metrics.get("cold_b", {}):
        value = _median_metric(metrics["cold_b"], label)
        if value is None:
            continue
        shape, kc, nr = label.split("_")
        kc_value = kc[2:] if kc.startswith("kc") else kc
        cold["probe4b_cold_matrix_gbps"].setdefault(shape, {})[f"{nr}_kc{kc_value}"] = value
    return {"median_probes": probes, "median_cold_probe": cold,
            "model": {"gemm": {"probes": probes, "cold_probes": cold}}}


def run(mode: str = "all", *, cpu: str | None = DEFAULT_CPU, output: str | Path | None = None,
        build_dir: str | Path | None = None, compiler: str | None = None,
        timeout: float = DEFAULT_TIMEOUT, request: dict[str, Any] | None = None) -> dict[str, Any]:
    if timeout <= 0 or timeout > 10:
        raise ValueError("every probe timeout must be in (0, 10]")
    compiler = compiler or ("/usr/bin/g++" if Path("/usr/bin/g++").exists() else shutil.which("g++"))
    if not compiler:
        raise ValueError("g++ is required to compile the ARM probe shared object")
    build_path = Path(build_dir) if build_dir else (ROOT / "experiments/local/world_model_core/probes_build")
    compile_record = _compile(build_path, compiler, timeout)
    source_sha = sha256_file(SOURCE)
    compiler_line, compiler_record = _compiler_version(compiler, timeout)
    environment: dict[str, Any] = {
        "target": "armv8_sve_codex" if platform.machine() == "aarch64" else platform.machine(),
        "hostname": platform.node(), "cpu": int(cpu) if cpu and cpu.isdigit() else cpu,
        "sve_vl": None, "gcc_version": compiler_line, "compiler": compiler,
        "compiler_flags": ["-O3", "-march=native", "-std=c++17", "-fPIC", "-shared"],
        "source_sha256": source_sha, "thread_env": THREAD_ENV,
        "probe_source": str(SOURCE), "compiler_status": compiler_record,
        "library_sha256": compile_record.get("library_sha256"),
    }
    result: dict[str, Any] = {"schema_version": 1, "status": "unknown", "mode": mode,
                              "environment": environment, "compile": compile_record,
                              "probes": {}, "requests": request}
    if compile_record.get("status") != "ok":
        if output:
            _write(result, output)
        return result
    library = Path(compile_record["library"])
    vl_record = _run_call(library, _request("cfwm_sve_vl", [], "sve_vl"), cpu=cpu, timeout=timeout)
    if vl_record.get("status") == "ok":
        environment["sve_vl"] = int(vl_record["value"])
    try:
        groups = _probe_requests(mode, request)
    except ValueError as exc:
        result["reason"] = str(exc)
        if output: _write(result, output)
        return result
    for label, calls in groups.items():
        summaries: dict[str, Any] = {}
        for call in calls:
            runs = [_run_call(library, call, cpu=cpu, timeout=timeout) for _ in range(3)]
            summaries[call["label"]] = _summarize(call["label"], runs)
        raw_runs = [run for summary in summaries.values() for run in summary["runs"]]
        result["probes"][label] = {"status": "ok" if summaries and all(item["status"] == "ok" for item in summaries.values()) else
                                   ("partial" if any(item["status"] != "unknown" for item in summaries.values()) else "unknown"),
                                   "runs": raw_runs, "metrics": summaries}
    statuses = [probe["status"] for probe in result["probes"].values()]
    result["status"] = "ok" if statuses and all(status == "ok" for status in statuses) and environment["sve_vl"] else (
        "partial" if any(status in {"ok", "partial"} for status in statuses) else "unknown")
    result["environment"]["runner_sha256"] = sha256_file(Path(__file__).resolve())
    result["world_model_compat"] = _world_model_compatibility(result)
    validate_snapshot(result)
    if output:
        _write(result, output)
    return result


def _write(value: dict[str, Any], output: str | Path) -> None:
    destination = Path(output); destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "sve_fma", "microkernel_l1", "cache_bw", "stride_alias", "b_strip", "cold_b", "single"), default="all")
    parser.add_argument("--request-json", type=Path)
    parser.add_argument("--cpu", default=DEFAULT_CPU)
    parser.add_argument("--compiler", default=None)
    parser.add_argument("--build-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--invoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--library", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--call-json", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.invoke:
        if args.library is None or args.call_json is None:
            raise SystemExit("--invoke requires --library and --call-json")
        try:
            value = _invoke(args.library, json.loads(args.call_json))
            print(json.dumps({"status": "ok", "value": value}, allow_nan=False))
            return 0
        except Exception as exc:  # child errors are normalized by the parent
            print(json.dumps({"status": "unknown", "reason": str(exc)}))
            return 1
    request = json.loads(args.request_json.read_text(encoding="utf-8")) if args.request_json else None
    result = run(args.mode, cpu=args.cpu, output=args.output, build_dir=args.build_dir,
                 compiler=args.compiler, timeout=args.timeout, request=request)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] in {"ok", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
