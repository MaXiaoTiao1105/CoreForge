#!/usr/bin/env python3
"""Execute GEMM rounds from hand-written JSON or isolated local role mocks.

A JSON object executes one round; an array executes consecutive rounds until the
explicit run budget is reached. No model service or supplied performance outcome
is used. The local mock entry executes one round through the same execution path.
Admission remains the authority for measured versions and improvements.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from bench.workflow import route_state
from bench.workflow import sweep

accept = sweep.accept


class Supervisor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    route_id: sweep.Text
    planner: Literal["P1", "P2"]
    parent: Literal["start", "best", "exploration"]
    action: Literal["continue", "switch"]
    focus: sweep.Text


class RoundInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    supervisor: Supervisor
    strategy: dict
    template: Optional[str] = None


def load_inputs(path):
    """Snapshot and validate inputs before any round can affect saved state."""
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else [data]
    if not rows:
        raise ValueError("round input must contain at least one round")
    prepared = []
    for row in rows:
        spec = RoundInput.model_validate(row)
        card = sweep.CARD.validate_python(spec.strategy)
        if (spec.supervisor.parent != card.parent or spec.supervisor.planner != card.planner):
            raise ValueError("Supervisor and strategy must use the same parent and Planner")
        template = ""
        if isinstance(card, sweep.Strategy):
            if not spec.template:
                raise ValueError("a proposed strategy requires a C candidate template")
            source = (path.parent / spec.template).resolve()
            template = source.read_text()
            sweep.validate_template(card, template, source.suffix)
        elif spec.template is not None:
            raise ValueError("a declined strategy must not supply a template")
        prepared.append((spec.supervisor.model_dump(), card, template))
    return prepared


def validate_decision(state, supervisor):
    """Check routing before compiling, measuring, or incrementing the budget."""
    if state["round"] >= state["budget"]:
        raise ValueError(f"iteration budget exhausted ({state['budget']}); no further round is allowed")
    decisions = {}
    for label, row in state["workloads"].items():
        if supervisor["action"] == "continue" and row["route_id"] not in (None, supervisor["route_id"]):
            raise ValueError(f"{label}: continue must retain the current route_id")
        if supervisor["action"] == "switch":
            if row["route_id"] == supervisor["route_id"]:
                raise ValueError(f"{label}: switch requires a different route_id")
            if supervisor["parent"] not in ("start", "best"):
                raise ValueError("switch must restart from start or best")
        decisions[label] = {"route_id": supervisor["route_id"], "parent": supervisor["parent"],
                            "outcome": "not_evaluated"}
    # Pure transition validates forced switches, parent versions and budget.
    route_state.apply_round(state, decisions)


def finish_round(state, supervisor, execution, admission):
    """Derive outcomes from real sweep/admission results, never from JSON input."""
    summary = execution["summary"]
    decisions = {}
    for label in state["workloads"]:
        if summary.get("candidate_failure"):
            outcome = "invalid_candidate"
        elif summary.get("coder_blocked"):
            outcome = "coder_blocked"
        elif summary["status"] == "declined":
            outcome = "declined"
        elif label in summary["admission"]:
            outcome = summary["admission"][label]
        else:
            failures = [c["results"][label].get("failure", {}).get("stage")
                        for c in execution["configurations"]]
            outcome = ("measurement_failed" if failures and all(
                stage in ("candidate_timing", "baseline_timing") for stage in failures)
                       else "invalid_candidate")
        decisions[label] = {"route_id": supervisor["route_id"], "parent": supervisor["parent"],
                            "outcome": outcome}
    updated = route_state.apply_round(state, decisions)
    for label, row in updated["workloads"].items():
        row["versions"] = route_state._versions(admission["workloads"][label], label)
        if supervisor.get("algorithm_route"):
            row["algorithm_route"] = deepcopy(supervisor["algorithm_route"])
    return updated


def read_admission(directory, environment):
    admission = json.loads((directory / "state.json").read_text())
    task, _, _, _, _, current = environment
    task_name = getattr(task, "TASK_NAME", "GEMM_01")
    if (admission.get("task", task_name) != task_name or admission["context"] != current or
            set(admission["workloads"]) != {v["label"] for v in task.VARIANTS}):
        raise ValueError("admission context or initialized workloads differ")
    for label, row in admission["workloads"].items():
        for cid in route_state._versions(row, label).values():
            version = admission["versions"][cid]
            source = (directory / version["source"]).resolve()
            if (not source.is_relative_to(directory) or version["sha256"] != cid or
                    accept.digest(source) != cid):
                raise ValueError("admission source snapshot is corrupt")
    return admission


def check_saved(state, directory, admission, budget):
    if state["budget"] != budget:
        raise ValueError("round budget differs from this run; use a new run for another budget")
    if state.get("admission_directory") != str(directory) or state.get("context") != admission["context"]:
        raise ValueError("run belongs to another admission directory or evaluation context")
    if state.get("pending") is not None:
        raise ValueError("interrupted round is pending; inspect its artifacts before continuing")
    if state.get("admission_sha256") != accept.digest(directory / "state.json"):
        raise ValueError("admission changed outside this run; refusing stale route/version state")
    if set(state["workloads"]) != set(admission["workloads"]):
        raise ValueError("saved workloads differ")
    for label, row in state["workloads"].items():
        if row["versions"] != route_state._versions(admission["workloads"][label], label):
            raise ValueError("saved version references differ from admission")


def save(directory, state):
    # Commit the full state first. JSONL and Markdown are reproducible views.
    accept.atomic_write(directory / "state.json", json.dumps(state, ensure_ascii=False,
                        indent=2, allow_nan=False) + "\n")
    accept.atomic_write(directory / "results.jsonl", "".join(
        json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n" for event in state["history"]))
    lines = [f"# {state.get('task', 'GEMM_01')} round loop", "",
             f"轮次：{state['round']} / {state['budget']}；线程：1", "",
             f"批次墙钟：{state.get('wall_clock', {}).get('elapsed_seconds', 'pending')} 秒（单调时钟）", "",
             f"接纳目录：[{state['admission_directory']}/report.md]({state['admission_directory']}/report.md)",
             f"未完成轮次：{state.get('pending') or '无'}", "",
             "| round | workload | route | parent | outcome | streak |",
             "|---:|---|---|---|---|---:|"]
    for event in state["history"]:
        for label, row in event["workloads"].items():
            lines.append(f"| {event['round']} | {label} | {row['route_id']} | {row['parent']} | "
                         f"{row['outcome']} | {row['no_improvement_streak']} |")
    for event in state["history"]:
        lines += ["", f"第 {event['round']} 轮扫描：[{event['sweep_directory']}/report.md]({event['sweep_directory']}/report.md)", ""]
        if event.get("route_decision"):
            route = event["route_decision"]
            lines += ["任务结构：" + json.dumps(route["structure"], ensure_ascii=False),
                      "候选算法家族：" + ", ".join(sorted({r["family"] for r in route["candidates"]})),
                      f"选择：{route['selected']['family']} / {route['selected']['route_id']}",
                      "理由：" + route["selected"]["reason"],
                      "父版本：" + json.dumps(route["parent_versions"], ensure_ascii=False),
                      "选路前决定：" + json.dumps(route.get("before_route"), ensure_ascii=False),
                      "P3 调用：" + str(route.get("p3_called", "legacy")),
                      "选路后调度：" + json.dumps(route.get("after_route"), ensure_ascii=False), ""]
        if event.get("role_requests"):
            path = event["role_requests"]
            lines += [f"角色请求与响应：[{path}]({path}/status.json)；调用记录：[{path}/calls.jsonl]({path}/calls.jsonl)", ""]
    lines += ["", "## 历史最优", ""]
    for label, row in state["workloads"].items():
        cid = row["versions"]["best"]
        lines.append(f"- {label}: [{cid[:12]}]({state['admission_directory']}/candidates/{cid}{accept.harness.source_suffix(state['context']['flags'])})")
    accept.atomic_write(directory / "report.md", "\n".join(lines) + "\n")


def execute(args, *, provider=None):
    if type(args.round_budget) is not int or args.round_budget <= 0:
        raise ValueError("round budget must be a positive integer")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    batch_started = time.monotonic()
    batch_started_epoch = time.time()
    batch_started_ns = time.monotonic_ns()
    inputs = load_inputs(args.round_input.resolve()) if provider is None else [None]
    saved_context = json.loads((args.state_dir / "state.json").read_text())["context"]
    language_options = {"language": "cpp"} if "-std=c++17" in saved_context["flags"] else {}
    environment = accept.prepare_environment(
        args.hw_profile, args.cores,
        getattr(args, "task", accept.harness.ROOT / "tasks/GEMM_01.py"), **language_options)
    admission_directory = args.state_dir.resolve()
    directory = args.run_dir.resolve()
    if directory == admission_directory:
        raise ValueError("run directory must differ from admission directory")
    with accept.state_lock(admission_directory):
        admission = read_admission(admission_directory, environment)
        if (directory / "state.json").exists():
            state = route_state.load(directory / "state.json")
            check_saved(state, admission_directory, admission, args.round_budget)
        else:
            if directory.exists() and (provider is None or any(
                    p.name != ".lock" and not p.name.startswith("requests_round_")
                    for p in directory.iterdir())):
                raise ValueError("existing run directory has no authoritative state")
            state = route_state.initialize(admission, round_budget=args.round_budget)
            state.update(admission_directory=str(admission_directory), context=admission["context"],
                         admission_sha256=accept.digest(admission_directory / "state.json"), pending=None)
        previous_wall = state.get("wall_clock")
        if isinstance(previous_wall, dict) and previous_wall.get("started_at_epoch_seconds") is not None:
            batch_started_epoch = previous_wall["started_at_epoch_seconds"]
            batch_started_ns = previous_wall.get("started_monotonic_ns", batch_started_ns)
            elapsed_ns = time.monotonic_ns() - batch_started_ns
            if elapsed_ns >= 0:
                batch_started = time.monotonic() - elapsed_ns / 1e9
        # Single-step calls after exhaustion are rejected; a sequence stops at budget.
        if state["round"] >= state["budget"]:
            raise ValueError(f"iteration budget exhausted ({state['budget']}); no further round is allowed")
        if provider is None:
            validate_decision(state, inputs[0][0])
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=False)
        with accept.state_lock(directory):
            for prepared in inputs:
                if state["round"] >= state["budget"]:
                    break
                started = time.monotonic()
                started_epoch = time.time()
                started_ns = time.monotonic_ns()
                process_start = len(accept.harness.PROCESS_RECORDS)
                request_path = None
                preflight_index = 0
                preflight_seconds = 0.0
                def preflight(selected_card, selected_template):
                    nonlocal preflight_index, preflight_seconds
                    preflight_index += 1
                    start = time.monotonic()
                    try:
                        return sweep.preflight_compile(selected_card, selected_template, environment,
                            timeout=min(args.timeout, 5.0),
                            artifact_dir=provider.target / f"preflight_{preflight_index:02d}")
                    finally:
                        preflight_seconds += time.monotonic() - start
                if provider is None:
                    supervisor, card, template = prepared
                else:
                    supervisor, card, template, request_path = provider.prepare(
                        deepcopy(state), deepcopy(admission), admission_directory, environment, directory,
                        preflight=(preflight if getattr(provider, "enable_preflight", False) else None))
                validate_decision(state, supervisor)
                n = state["round"] + 1
                round_directory = directory / f"round_{n:02d}"
                if round_directory.exists():
                    raise ValueError(f"round output already exists: {round_directory}")
                pending = deepcopy(state)
                pending["pending"] = {"round": n, "supervisor": supervisor,
                                      "strategy": card.model_dump(), "template_sha256": sweep.sha256(template),
                                      "wall_clock": {"started_at_epoch_seconds": started_epoch,
                                                     "started_monotonic_ns": started_ns,
                                                     "status": "pending"}}
                save(directory, pending)
                sweep_args = SimpleNamespace(state_dir=admission_directory, run_dir=round_directory,
                    hw_profile=args.hw_profile, cores=args.cores, timeout=args.timeout,
                    candidate_failure=getattr(provider, "final_failure", None),
                    coder_blocked=getattr(provider, "coder_blocked", False))
                formal_started = time.monotonic()
                execution = sweep.execute(sweep_args, environment=environment,
                                          inputs=(card, template), already_locked=True)
                initial_failures = [row["failure"] for config in execution["configurations"]
                    for row in config["results"].values() if row.get("failure")]
                # A candidate may fail only during admission confirmation. Best/base failures
                # remain infrastructure/measurement failures and must not request new code.
                measured_admission = read_admission(admission_directory, environment)
                confirmation_failures = []
                if len(environment[0].VARIANTS) == 1:
                    for attempt in measured_admission["history"][len(admission["history"]):]:
                        for outcome in attempt["outcomes"].values():
                            if outcome["status"] != "measurement_failed":
                                continue
                            for pair in outcome["comparisons"]:
                                candidate_failure = pair.get("candidate", {}).get("failure")
                                if candidate_failure and accept.valid_result(
                                        pair.get("best"), environment[0].VARIANTS[0], 0,
                                        admission["context"]["flags"], environment[0]):
                                    confirmation_failures.append({**candidate_failure, "phase": "confirmation"})
                initial_failures += confirmation_failures
                if (provider is not None and getattr(provider, "enable_preflight", False)
                        and initial_failures and (not execution["summary"]["selected"] or confirmation_failures)
                        and all(accept.harness.invalid_type(f["stage"], f.get("reason", "")) != "harness_error"
                                for f in initial_failures)):
                    diagnostic = {**initial_failures[0], "invalid_type": accept.harness.invalid_type(
                        initial_failures[0]["stage"], initial_failures[0].get("reason", ""))}
                    repaired = provider.runtime_repair(template, diagnostic)
                    if repaired is not None:
                        template = repaired
                        round_directory = directory / f"round_{n:02d}_runtime_repair"
                        sweep_args.run_dir = round_directory
                        execution = sweep.execute(sweep_args, environment=environment,
                                                  inputs=(card, template), already_locked=True)
                formal_seconds = time.monotonic() - formal_started
                if provider is not None:
                    execution["summary"]["candidate_failure"] = getattr(provider, "final_failure", None)
                    execution["summary"]["coder_blocked"] = getattr(provider, "coder_blocked", False)
                admission = read_admission(admission_directory, environment)
                updated = finish_round(state, supervisor, execution, admission)
                event = updated["history"][-1]
                if supervisor.get("route_decision"):
                    event["route_decision"] = deepcopy(supervisor["route_decision"])
                event.update(supervisor=supervisor, strategy=card.model_dump(),
                             template_sha256=sweep.sha256(template),
                             parent_versions=execution["run"]["parent_versions"],
                             versions_after={label: row["versions"] for label, row in updated["workloads"].items()},
                             sweep_directory=round_directory.name,
                             git_branch=accept.harness.git_value("branch", "--show-current"),
                             git_commit=accept.harness.git_value("rev-parse", "HEAD"))
                if request_path is not None:
                    event["role_requests"] = request_path
                event["runtime_initial_failures"] = initial_failures
                event["preflight_failure"] = execution["summary"].get("candidate_failure")
                event["repair_counts"] = {"preflight": getattr(provider, "preflight_repair_count", 0),
                                           "runtime": getattr(provider, "runtime_repair_count", 0)}
                event["attempt_count"] = getattr(provider, "attempt_count", 0)
                event["invalid_types"] = sorted({
                    accept.harness.invalid_type(f["stage"], f.get("reason", ""))
                    for f in ([event["preflight_failure"]] if event["preflight_failure"] else []) +
                        [row["failure"] for config in execution["configurations"]
                         for row in config["results"].values() if row.get("failure")]})
                # Inclusive intervals: formal includes a possible runtime model repair.
                processes = accept.harness.PROCESS_RECORDS[process_start:]
                (directory / f"harness_round_{n:02d}.json").write_text(json.dumps(processes, indent=2) + "\n")
                event["elapsed_seconds"] = {"preflight": preflight_seconds,
                    "formal_inclusive": formal_seconds, "round_inclusive": time.monotonic() - started,
                    "harness_processes": sum(p["elapsed_seconds"] for p in processes),
                    "started_at_epoch_seconds": started_epoch,
                    "ended_at_epoch_seconds": time.time(),
                    "started_monotonic_ns": started_ns,
                    "ended_monotonic_ns": time.monotonic_ns()}
                if request_path:
                    all_calls = [json.loads(line) for path in
                        (directory / request_path).parent.glob("attempt_*/calls.jsonl")
                        for line in path.read_text().splitlines()]
                    current_calls = [json.loads(line) for line in
                        (directory / request_path / "calls.jsonl").read_text().splitlines()]
                    event["cost"] = {"calls": sum(not c.get("reused", False) for c in all_calls),
                        "reused_stages": sum(c.get("reused", False) for c in all_calls),
                        "role_elapsed_seconds": sum(c["elapsed_seconds"] for c in all_calls),
                        "input_tokens_estimate": sum(c["input"]["input_tokens_estimate"] for c in all_calls),
                        "output_tokens_estimate": sum(c.get("output_tokens_estimate", 0) for c in all_calls),
                        "provider_input_tokens_known": sum(c["input"].get("provider_input_tokens") or 0 for c in all_calls),
                        "provider_output_tokens_known": sum(c.get("provider_output_tokens") or 0 for c in all_calls),
                        "unknown_usage_calls": sum(c.get("provider_total_tokens") is None for c in all_calls)}
                    event["elapsed_seconds"]["harness_total"] = max(0.0,
                        event["elapsed_seconds"]["round_inclusive"] - sum(c["elapsed_seconds"] for c in current_calls))
                event["failure_summaries"] = {
                    label: sorted({(row.get("failure", {}).get("stage", "unknown"),
                                  row.get("failure", {}).get("reason", "")[:500])
                                 for config in execution["configurations"]
                                 for row in [config["results"][label]] if row.get("failure")})
                    for label in state["workloads"]}
                if event["preflight_failure"]:
                    failure = event["preflight_failure"]
                    for label in event["failure_summaries"]:
                        event["failure_summaries"][label].append((failure["stage"], failure.get("reason", "")[:500]))
                event["measurements"] = {
                    label: [{"configuration": config["id"],
                             "correct": row["correct"], "max_abs_err": row["max_abs_err"],
                             "candidate_ns": row["timing"]["candidate_median_ns"],
                             "pytorch_ns": row["timing"]["pytorch_median_ns"],
                             "source_sha256": config["source_sha256"],
                             "perf": row.get("perf", {"status": "unknown"})}
                            for config in execution["configurations"]
                            for row in [config["results"][label]]
                            if accept.valid_result(row, variant, index, admission["context"]["flags"], environment[0])]
                    for index, variant in enumerate(environment[0].VARIANTS)
                    for label in [variant["label"]]}
                if provider is not None:
                    from bench.workflow import role_context
                    event["diagnostic_feedback"] = role_context.diagnostic_feedback(updated, admission)[-1:]
                    event["confirmation_feedback"] = role_context.confirmation_feedback(admission)
                updated.update(admission_sha256=accept.digest(admission_directory / "state.json"), pending=None)
                save(directory, updated)
                state = updated
            ended_epoch = time.time()
            ended_ns = time.monotonic_ns()
            elapsed_ns = ended_ns - batch_started_ns
            elapsed_seconds = (elapsed_ns / 1e9 if elapsed_ns >= 0 else
                               max(0.0, ended_epoch - batch_started_epoch))
            state["wall_clock"] = {"started_at_epoch_seconds": batch_started_epoch,
                                   "ended_at_epoch_seconds": ended_epoch,
                                   "elapsed_seconds": elapsed_seconds,
                                   "started_monotonic_ns": batch_started_ns,
                                   "ended_monotonic_ns": ended_ns,
                                   "clock": "CLOCK_MONOTONIC + UTC epoch timestamps",
                                   "status": "completed" if state["round"] == state["budget"] else "in_progress"}
            save(directory, state)
    print(json.dumps({"round": state["round"], "budget": state["budget"],
                      "budget_exhausted": state["round"] == state["budget"], "run_dir": str(directory)}))
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--round-input", type=Path)
    source.add_argument("--mock-responses", type=Path,
                        help="local role output fixture; execute one model-boundary round")
    source.add_argument("--provider", choices=("openai",),
                        help="use a real provider; credentials and endpoint come from environment")
    parser.add_argument("--round-budget", type=int, required=True)
    parser.add_argument("--task", type=Path, default=accept.harness.ROOT / "tasks/GEMM_01.py")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--hw-profile", type=Path, required=True)
    parser.add_argument("--cores", required=True)
    parser.add_argument("--timeout", type=float, default=accept.harness.DEFAULT_TIMEOUT)
    args = parser.parse_args(argv)
    try:
        provider = None
        if args.mock_responses is not None:
            from bench.workflow import role_context
            provider = role_context.RoleRound(role_context.load_mock(args.mock_responses.resolve()), single_candidate=False)
        elif args.provider == "openai":
            from bench.workflow import role_context
            provider = role_context.RoleRound(role_context.OpenAIResponses(), enable_preflight=True)
        elif args.round_input is None:
            raise ValueError("one of --round-input, --mock-responses or --provider is required")
        execute(args, provider=provider)
        return 0
    except (ValueError, OSError, KeyError, TypeError, accept.harness.StageError) as exc:
        print(f"round loop failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
