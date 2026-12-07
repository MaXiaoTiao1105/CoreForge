#!/usr/bin/env python3
"""Coordinator-side SSH client for the ARM KernelBench Harness."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess


class RemoteHarnessError(RuntimeError):
    pass


class RemoteHarness:
    def __init__(self, *, ssh_host="lab317_cnndev@172.16.42.4", remote_root,
                 driver_cache=None, runs_root=None):
        self.ssh_host = ssh_host
        self.remote_root = Path(remote_root)
        target_root = self.remote_root / "runs" / "armv8_sve_codex"
        self.driver_cache = driver_cache or str(target_root / "kernelbench_driver_cache")
        self.runs_root = Path(runs_root) if runs_root is not None else target_root

    def _invoke(self, problem, args, source, language, run_dir, evaluation_dir,
                allow_slow_candidate=False, preflight=False, experiment=False):
        task_name = f"KERNELBENCH_L1_{problem:03d}"
        request = {
            "problem": problem, "source": source, "language": language,
            "profile": str(self.remote_root / "profiles" / "armv8_sve_codex" / "hw_profile.json"),
            "cores": str(args.cores), "driver_cache": self.driver_cache,
            "evaluation_seconds": args.evaluation_seconds,
            "memory_limit_mib": args.memory_limit_mib, "timeout": args.timeout,
            "samples": args.samples, "target_seconds": args.target_seconds,
            "slowdown_allowance": args.slowdown_allowance,
            "execution_floor_seconds": args.execution_floor_seconds,
            "process_overhead_seconds": args.process_overhead_seconds,
            "runs_root": str(self.runs_root),
            "run_dir": str(run_dir), "evaluation_dir": str(evaluation_dir),
            "allow_slow_candidate": allow_slow_candidate,
            "task": task_name,
        }
        if getattr(args, "clean_outputs", False):
            request["clean_outputs"] = True
        if experiment or getattr(args, "experiment_probe", False):
            request["experiment_probe"] = True
        if preflight:
            from bench.kernelbench import kernelbench_tasks as tasks
            request.update(operation="preflight",
                expected_profile_id=json.loads(Path(args.hw_profile).read_text())["profile_id"],
                expected_contract=tasks.contract(problem))
        command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                   self.ssh_host, "python3",
                   str(self.remote_root / "bench" / "remote_harness_worker.py"),
                   "--request"]
        outer_timeout = 10.0 if preflight else max(60.0, float(args.evaluation_seconds) + 90.0)
        try:
            completed = subprocess.run(command, input=json.dumps(request), text=True,
                                       capture_output=True, timeout=outer_timeout)
        except subprocess.TimeoutExpired as exc:
            raise RemoteHarnessError(
                f"remote worker exceeded coordinator timeout {outer_timeout:g}s") from exc
        if completed.returncode:
            raise RemoteHarnessError(f"remote worker failed: {completed.stderr[-2000:]}")
        try:
            response = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise RemoteHarnessError("remote worker returned invalid JSON") from exc
        if response.get("status") not in ("passed", "failed"):
            raise RemoteHarnessError("remote worker returned an unknown status")
        return response

    def preflight(self, problem, args):
        """Check the actual evaluator before spending a model call; never build/run a candidate."""
        response = self._invoke(problem, args, "", "cpp", self.remote_root,
                                self.remote_root, preflight=True)
        if response["status"] != "passed":
            raise RemoteHarnessError(response.get("error", {}).get("reason", "remote preflight failed"))
        return response

    def _write_start(self, base, source, language, response):
        candidate_dir = base / "start" / "candidate"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate = candidate_dir / ("candidate.cpp" if language == "cpp" else "candidate.c")
        candidate.write_text(source)
        (base / "start" / "results.json").write_text(json.dumps(response, indent=2) + "\n")
        (base / "start" / "report.md").write_text(
            f"# Remote ARM start evaluation\n\nStatus: {response['status']}.\n")
        (base / "admission").mkdir(exist_ok=True)
        result = response.get("results", {})
        state = {"kind": "remote_kernelbench_candidate_evaluation",
                 "task": result.get("task"),
                 "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                 "result": "valid" if response["status"] == "passed" else "invalid",
                 "remote_run_dir": response.get("remote_run_dir")}
        (base / "admission" / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        if response["status"] != "passed":
            error = response.get("error", {})
            failure = RemoteHarnessError(error.get("reason", "remote start evaluation failed"))
            failure.stage = error.get("stage", "remote_harness")
            raise failure
        (base / "start" / "frozen.json").write_text(json.dumps(state, indent=2) + "\n")
        return base

    def start(self, problem, args, reserve_run, source, language):
        task_name = f"KERNELBENCH_L1_{problem:03d}"
        base = reserve_run(args.runs_root.resolve(), task_name)
        for name in ("start", "loop"):
            (base / name).mkdir()
        remote_base = self.runs_root / task_name / base.name
        response = self._invoke(problem, args, source, language, remote_base,
                                remote_base / "start" / "harness",
                                allow_slow_candidate=True)
        return self._write_start(base, source, language, response)

    def evaluate(self, problem, args, base, source, language, round_number, attempt=0,
                 *, experiment=False):
        task_name = f"KERNELBENCH_L1_{problem:03d}"
        runs_root = self.runs_root
        if experiment:
            experiment_dir = getattr(args, "experiment_remote_dir", None)
            if experiment_dir is None:
                experiment_dir = self.remote_root / "experiments/local" / args.experiment_dir.name
            runs_root = experiment_dir / "runs"
        remote_base = runs_root / task_name / base.name
        suffix = f"_repair_{attempt:02d}" if attempt else ""
        round_name = f"round_{round_number:02d}{suffix}"
        round_dir = base / "loop" / round_name
        response = self._invoke(problem, args, source, language, remote_base,
                                remote_base / "loop" / round_name / "harness",
                                allow_slow_candidate=experiment, experiment=experiment)
        output = round_dir / "remote_evaluation.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(response, indent=2) + "\n")
        return response.get("results", {}) if response["status"] == "passed" else {
            "status": "failed", "failure": response.get("error", {})}
