#!/usr/bin/env python3
"""Execute one KernelBench candidate evaluation on the ARM target.

The coordinator sends one JSON request on stdin. The worker is the only process
that imports PyTorch or runs the native Harness, and emits one JSON response.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.kernelbench import kernelbench_cpu
from bench.kernelbench import kernelbench_tasks as tasks


def reserve_run(root, task_name):
    task_dir = Path(root) / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name[4:]) for path in task_dir.iterdir()
               if path.name.startswith("run_") and path.name[4:].isdigit()]
    base = task_dir / f"run_{max(numbers, default=0) + 1:02d}"
    base.mkdir()
    return base


def driver_for(problem, hardware, cache_root):
    cache_root = Path(cache_root)
    driver = cache_root / "kernelbench_driver"
    if driver.is_file() and (cache_root / "driver.json").is_file():
        try:
            kernelbench_cpu.verify_driver(driver)
            return driver
        except Exception:
            pass
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.parent.mkdir(parents=True, exist_ok=True)
    plan = kernelbench_cpu.build_plan(cache_root, hardware)
    for part in ("reference", "driver", "link"):
        kernelbench_cpu.build_part(cache_root, part, 30.0, 8 * 1024**3)
    return Path(plan["binary"])


def evaluate(request):
    problem = int(request["problem"])
    profile = Path(request["profile"])
    cores = str(request["cores"])
    threads = int(request.get("threads", 1))
    hardware = kernelbench_cpu.profile(profile, cores, threads, bool(request.get("allow_smt", False)))
    driver = driver_for(problem, hardware, request["driver_cache"])
    with tempfile.TemporaryDirectory(prefix="coreforge-remote-candidate-") as directory:
        candidate = Path(directory) / ("candidate.cpp" if request["language"] == "cpp" else "candidate.c")
        candidate.write_text(request["source"])
        args = SimpleNamespace(
            kernelbench_problem=problem, candidate=candidate,
            evaluation_seconds=float(request["evaluation_seconds"]),
            memory_limit_mib=int(request["memory_limit_mib"]),
            timeout=float(request["timeout"]), samples=int(request["samples"]),
            target_seconds=float(request["target_seconds"]),
            slowdown_allowance=float(request["slowdown_allowance"]),
            execution_floor_seconds=float(request["execution_floor_seconds"]),
            process_overhead_seconds=float(request["process_overhead_seconds"]),
            driver=driver, cores=cores, runs_root=Path(request["runs_root"]),
            threads=threads, numa_placement=request.get("numa_placement", "local"),
            allow_smt=bool(request.get("allow_smt", False)),
            check_env_hygiene=request.get("check_env_hygiene", None),
            min_core_idle=float(request.get("min_core_idle", .80)),
            min_node_free_mib=int(request.get("min_node_free_mib", 4096)),
            clean_outputs=bool(request.get("clean_outputs", False)),
        )
        evaluation_dir = Path(request["evaluation_dir"])
        if evaluation_dir.exists():
            raise ValueError(f"evaluation directory already exists: {evaluation_dir}")
        created = []

        def reserve(root, name):
            evaluation_dir.parent.mkdir(parents=True, exist_ok=True)
            evaluation_dir.mkdir()
            base = evaluation_dir
            created.append(base)
            return base

        try:
            base = kernelbench_cpu.execute(args, hardware, reserve,
                allow_slow_candidate=bool(request.get("allow_slow_candidate", False)))
            status = "passed"
        except Exception as exc:
            base = created[-1] if created else None
            status = "failed"
            error = {"type": type(exc).__name__, "reason": str(exc)[:4000],
                     "stage": getattr(exc, "stage", "remote_harness")}
        result = {}
        if base is not None and (base / "results.json").is_file():
            result = json.loads((base / "results.json").read_text())
        response = {"status": status, "remote_run_dir": request["run_dir"],
                    "evaluation_dir": str(base) if base else str(evaluation_dir),
                    "results": result}
        if status == "failed":
            response["error"] = error
        elif base is not None and request.get("clean_outputs"):
            try:
                for output in base.glob("start/perf_*/output.bin"):
                    output.unlink(missing_ok=True)
            except OSError as exc:
                response["cleanup_error"] = str(exc)
        return response


def preflight(request):
    """Validate deployment/profile/driver and the full contract without model calls or tensor allocation."""
    problem = int(request["problem"])
    hardware = kernelbench_cpu.profile(Path(request["profile"]), str(request["cores"]),
                                       int(request.get("threads", 1)), bool(request.get("allow_smt", False)))
    if hardware["profile_id"] != request["expected_profile_id"]:
        raise ValueError("coordinator and evaluator hardware profile IDs differ")
    contract = tasks.contract(problem)
    if contract != request["expected_contract"]:
        raise ValueError("coordinator and evaluator task contracts differ")
    driver = Path(request["driver_cache"]) / "kernelbench_driver"
    identity = kernelbench_cpu.verify_driver(driver)
    runs_root = Path(request.get("runs_root", tasks.ROOT))
    existing = next(path for path in (runs_root, *runs_root.parents) if path.exists())
    free = shutil.disk_usage(existing).free
    if free < contract["resources"]["single_case_tensor_payload_bytes"] * 2:
        raise ValueError("insufficient evaluator disk for original-size inputs")
    return {"status": "passed", "profile_id": hardware["profile_id"],
            "problem": problem, "source_sha256": contract["source"]["sha256"],
            "driver_sha256": identity["binary_sha256"], "disk_free_bytes": free,
            "paid_calls": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", action="store_true")
    parser.parse_args()
    request = None
    try:
        request = json.load(__import__("sys").stdin)
        response = (preflight(request) if request.get("operation") == "preflight"
                    else evaluate(request))
    except Exception as exc:
        # Keep coordinator-side repair and infrastructure classification alive
        # even when profile/driver setup fails before evaluate() can construct
        # its normal response. Never let an ARM traceback become an empty SSH
        # stderr and an unclassifiable RemoteHarnessError.
        response = {
            "status": "failed",
            "remote_run_dir": request.get("run_dir") if isinstance(request, dict) else None,
            "evaluation_dir": request.get("evaluation_dir") if isinstance(request, dict) else None,
            "results": {},
            "error": {
                "type": type(exc).__name__,
                "stage": getattr(exc, "stage", "remote_harness"),
                "reason": str(exc)[:4000],
            },
        }
    print(json.dumps(response, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
