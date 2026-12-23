#!/usr/bin/env python3
"""Run the frozen KernelBench L1 suite sequentially from the coordinator."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from bench.kernelbench import kernelbench_tasks as tasks, kernelbench_workflow, single_agent_baseline, v1_ablation
from bench.kernelbench.remote_harness import RemoteHarness, RemoteHarnessError
from bench.run_task import reserve_run
from bench.workflow.role_context import OpenAIResponses, ProviderCallError

DEFAULT_ARM_ROOT = "/mnt/data_nvme4n1/lab317_cnndev/fzy/CoreForge"
DEFAULT_ARM_HOST = "lab317_cnndev@172.16.42.4"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--hw-profile", type=Path, required=True)
    parser.add_argument("--round-budget", type=int, required=True)
    parser.add_argument("--cores", required=True)
    parser.add_argument("--memory-limit-mib", type=int, required=True)
    parser.add_argument("--evaluation-seconds", type=float, required=True)
    parser.add_argument("--timeout", type=float, required=True, help="time limit for an ARM evaluation subprocess")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--problems", nargs="+", type=int, help="selected L1 IDs (default: the full frozen inventory)")
    parser.add_argument("--remote-root", type=Path, default=Path(DEFAULT_ARM_ROOT))
    parser.add_argument("--ssh-host", default=DEFAULT_ARM_HOST)
    parser.add_argument("--arm-runs-root", type=Path, help="ARM runs directory for this batch")
    parser.add_argument("--model", default=os.environ.get("CORE_FORGE_OPENAI_MODEL", "gpt-6.1-terra"))
    parser.add_argument("--reasoning-effort", default=os.environ.get("CORE_FORGE_OPENAI_REASONING_EFFORT", "high"))
    parser.add_argument("--max-calls", type=int, help="maximum provider requests across this batch")
    parser.add_argument("--credentials-stdin", action="store_true",
                        help="read the existing api_key/base_url/actor/proxy JSON configuration from stdin")
    v1_ablation.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.round_budget < 1 or args.memory_limit_mib < 1:
        parser.error("round budget and memory limit must be positive")
    if not all(math.isfinite(n) and n > 0 for n in (args.evaluation_seconds, args.timeout)):
        parser.error("evaluation seconds and timeout must be positive and finite")
    if args.samples < 3 or args.samples % 2 == 0:
        parser.error("samples must be odd and at least 3")
    if args.max_calls is not None and args.max_calls < 1:
        parser.error("max calls must be positive")
    problem_ids = [row["id"] for row in json.loads(tasks.INVENTORY.read_text())["tasks"]]
    args.problems = args.problems or problem_ids
    if len(args.problems) != len(set(args.problems)) or any(
            problem not in problem_ids for problem in args.problems):
        parser.error("problem IDs must be distinct and present in the frozen L1 inventory")
    args.batch_dir = args.batch_dir.resolve()
    args.hw_profile = args.hw_profile.resolve()
    if args.arm_runs_root is None:
        args.arm_runs_root = (args.remote_root / "experiments" / "local"
                              / args.batch_dir.name / "runs" / "armv8_sve_codex")
    if not args.remote_root.is_absolute() or not args.arm_runs_root.is_absolute():
        parser.error("ARM source and runs paths must be absolute on the ARM host")
    return args


def make_provider(args):
    config = json.loads(sys.stdin.readline()) if args.credentials_stdin else {}
    options = dict(model=args.model, reasoning_effort=args.reasoning_effort,
                   api_key=config.get("api_key"), base_url=config.get("base_url"),
                   actor_authorization=config.get("actor"),
                   timeout=os.environ.get("CORE_FORGE_OPENAI_TIMEOUT", "900"))
    if config.get("proxy"):
        import ssl

        import httpx
        from openai import OpenAI

        tls = ssl.create_default_context()
        tls.minimum_version = tls.maximum_version = ssl.TLSVersion.TLSv1_2
        if os.environ.get("CORE_FORGE_OPENAI_VERIFY_SSL", "true").lower() in {"0", "false", "no"}:
            tls.check_hostname = False
            tls.verify_mode = ssl.CERT_NONE
        timeout = httpx.Timeout(float(options["timeout"]), connect=5, write=10, pool=5)
        headers = ({"x-openai-actor-authorization": config["actor"]} if config.get("actor") else None)
        options["client"] = OpenAI(api_key=config["api_key"], base_url=config["base_url"],
                                   default_headers=headers, max_retries=0, timeout=timeout,
                                   http_client=httpx.Client(verify=tls, trust_env=False,
                                                            timeout=timeout, proxy=config["proxy"]))
    return OpenAIResponses(**options)


def run_batch(args, provider):
    """Schedule tasks in order and persist each task result before advancing."""
    source = hashlib.sha256()
    for path in sorted((ROOT / "bench").rglob("*")):
        if path.suffix in {".py", ".cpp", ".h", ".json"}:
            source.update(f"{path.relative_to(ROOT)} {tasks.digest(path)}\n".encode())
    config = {key: getattr(args, key) for key in (
        "problems", "round_budget", "cores", "memory_limit_mib", "evaluation_seconds",
        "timeout", "samples", "ssh_host", "model", "reasoning_effort",
    )}
    config.update(v1_ablation.config(args))
    config.update(source_sha256=source.hexdigest(),
                  inventory_sha256=tasks.digest(tasks.INVENTORY), profile_sha256=tasks.digest(args.hw_profile),
                  task_sha256={str(problem): tasks.entry(problem)["source"]["sha256"] for problem in args.problems},
                  remote_root=str(args.remote_root), arm_runs_root=str(args.arm_runs_root))

    args.batch_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.batch_dir / "status.json"
    with (args.batch_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"batch is already running in {args.batch_dir}") from exc
        state = (json.loads(status_path.read_text()) if status_path.exists()
                 else {"config": config, "api_calls": 0, "tasks": {}})
        if state.get("config") != config:
            raise ValueError("batch configuration or source changed; choose a new batch directory")

        def save():
            pending = status_path.with_suffix(".tmp")
            pending.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
            pending.replace(status_path)

        def call(request):
            nonlocal provider_failed
            if args.max_calls is not None and state["api_calls"] >= args.max_calls:
                provider_failed = True
                error = ProviderCallError("batch provider call limit reached")
                error.retryable = False
                raise error
            state["api_calls"] += 1
            save()
            try:
                result = provider(request)
            except ProviderCallError:
                provider_failed = True
                raise
            provider_failed = False
            return result

        evaluator = RemoteHarness(ssh_host=args.ssh_host, remote_root=args.remote_root,
                                  driver_cache=args.driver_cache, runs_root=args.arm_runs_root)
        args.runs_root = args.batch_dir / "runs" / "global_out"
        args.remote_evaluator, args.remote_harness = evaluator, True
        args.candidate = None
        args.clean_outputs = True
        args.target_seconds, args.slowdown_allowance = .05, 50.
        args.execution_floor_seconds, args.process_overhead_seconds = .25, 2.

        for problem in args.problems:
            key = str(problem)
            if state["tasks"].get(key, {}).get("status") == "passed":
                continue
            args.kernelbench_problem = problem
            state.update(status="running", active=problem)
            save()
            provider_failed = False
            try:
                run_dir = (single_agent_baseline.run(problem, args, call, reserve_run)
                           if args.workflow_mode == "single-agent"
                           else kernelbench_workflow.run(problem, args, call, reserve_run))
                checkpoint = json.loads((run_dir / "loop" / "state.json").read_text())
                if checkpoint["round"] != args.round_budget:
                    raise ValueError("workflow stopped before its round budget")
                row = {"status": "passed", "rounds": checkpoint["round"], "run_dir": str(run_dir)}
            except (OSError, RuntimeError, ValueError) as exc:
                stage = getattr(exc, "stage", None)
                if (provider_failed or stage in {"remote_harness", "driver_failure"}
                        or (isinstance(exc, RemoteHarnessError) and stage is None)):
                    state["status"] = "blocked"
                row = {"status": "failed", "stage": stage, "error_type": type(exc).__name__,
                       "reason": str(exc)[:2000]}
            state["tasks"][key] = row
            state.pop("active", None)
            save()
            print(f"L1/{problem:03d} {row['status']}", flush=True)
            if state["status"] == "blocked":
                return 1
        complete = all(state["tasks"][str(problem)]["status"] == "passed" for problem in args.problems)
        state.update(status="complete" if complete else "incomplete")
        state.pop("active", None)
        save()
        return 0 if complete else 1


def main(argv=None):
    args = parse_args(argv)
    return run_batch(args, make_provider(args))


if __name__ == "__main__":
    raise SystemExit(main())
