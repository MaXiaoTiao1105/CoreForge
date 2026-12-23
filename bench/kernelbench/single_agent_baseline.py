"""Fair single-agent KernelBench baseline using the same evaluator and budget."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bench.kernelbench import kernelbench_architector as architector
from bench.kernelbench import kernelbench_tasks as tasks
from bench.kernelbench import kernelbench_workflow as workflow
from bench.kernelbench import v1_ablation
from bench.workflow import role_context


class SingleAgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task: str = Field(min_length=1)
    status: Literal["propose", "blocked"]
    language: Literal["c", "cpp"]
    source: Optional[str] = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_source_for_proposal(self):
        if self.status == "propose" and not isinstance(self.source, str):
            raise ValueError("SingleAgent propose output requires a non-empty source string")
        if self.status == "propose" and not self.source.strip():
            raise ValueError("SingleAgent propose output requires a non-empty source string")
        return self


def request(contract, hardware, state, args):
    schema = SingleAgentOutput.model_json_schema()
    schema["properties"]["task"]["enum"] = [contract["task"]]
    return {"role": "SingleAgent", "system": """You are the single-agent KernelBench optimizer. Return one complete handwritten C11 or C++17 source for the exact typed ABI task. Preserve every input, state buffer, output, dtype, shape and tolerance. Use the current best source and compact prior diagnostics to make one concrete optimization. Do not use external optimized libraries, PyTorch, dynamic loading or subprocesses. Return JSON only and keep task exactly equal to the supplied task identifier.""", "input": {
        "task": contract, "hardware": hardware, "workflow_state": workflow.workflow_state_view(state, "SingleAgent"),
        "round": state["round"] + 1, "round_budget": state["budget"], "parent_source": state["best_source_text"],
        "diagnostic_feedback": workflow.diagnostic_feedback(state), "candidate_constraints": "handwritten C11/C++17 only",
    }, "output_schema": schema}


def repair_request(contract, hardware, state, failed_source, failure):
    req = request(contract, hardware, state, None)
    req["role"] = "SingleAgentRepair"
    req["system"] = """You are the one allowed SingleAgent repair. Repair the failed candidate while preserving the exact task, ABI, route intent, shapes, dtypes, tolerance and state semantics. Return one complete handwritten source or blocked JSON. Do not change the task contract."""
    req["input"]["failed_source"] = failed_source
    req["input"]["failure"] = failure
    req["input"]["repair_attempt"] = 1
    return req


def _initial_state(problem, args, contract, base, construction, source_path, start_result):
    start_timing = start_result.get("timing", {}) if isinstance(start_result, dict) else {}
    start_candidate, start_reference, start_speedup = workflow._timing_values(start_timing)
    source_sha = tasks.digest(source_path)
    return {"schema_version": 1, "workflow_mode": "single-agent", "task": contract["task"], "problem": problem,
            "round": 0, "budget": args.round_budget, "start_source_sha256": source_sha,
            "best_source_sha256": source_sha, "best_source_text": source_path.read_text(),
            "start_construction": construction, "route": construction["algorithm"], "must_switch_route": False,
            "no_improvement_streak": 0, "history": [], "performance_history": [],
            "best_candidate_ns": start_candidate, "best_absolute_candidate_ns": start_candidate,
            "best_absolute_source_sha256": source_sha, "best_relative_speedup": start_speedup,
            "best_relative_candidate_ns": start_candidate, "best_relative_reference_ns": start_reference,
            "best_relative_source_sha256": source_sha, "selection_metric": "paired_reference_speedup",
            "ablation_config": {**v1_ablation.config(args), "workflow_mode": "single-agent"},
            "diagnostics": {"start": workflow._diagnostic_record(start_result, parent_source_sha256=source_sha), "recent": []}}


def run(problem, args, provider, reserve_run):
    environment = (architector.remote_environment(problem, args.hw_profile, args.cores)
                   if getattr(args, "remote_harness", False)
                   else architector.environment(problem, args.hw_profile, args.cores))
    contract = tasks.contract(problem)
    evaluator = getattr(args, "remote_evaluator", None)
    if getattr(args, "remote_harness", False):
        evaluator.preflight(problem, args)
    if getattr(args, "frozen_starts", None):
        base = workflow._frozen_start(problem, args, contract, evaluator, reserve_run)
    else:
        base = architector.construct(problem, environment, provider, args, reserve_run, evaluator=evaluator)
    construction = json.loads((base / "start/construction.json").read_text())
    source_path = next((base / "start/candidate").glob("candidate.*"))
    start_result = workflow._load_result(base / "start" / "results.json")
    state = _initial_state(problem, args, contract, base, construction, source_path, start_result)
    (base / "loop").mkdir(exist_ok=True)
    _run_loop(problem, args, provider, reserve_run, environment, contract, base, state, base / "loop")
    return base


def _run_loop(problem, args, provider, reserve_run, environment, contract, base, state, journal):
    evaluator = getattr(args, "remote_evaluator", None)
    while state["round"] < state["budget"]:
        session = workflow.KernelBenchProviderSession(provider, journal, state["round"] + 1, controls=args)
        value, metadata, raw = session.call("SingleAgent", request(contract, architector._hardware(environment), state, args), SingleAgentOutput,
                                            check=lambda item: (_ for _ in ()).throw(ValueError("SingleAgent task differs from contract"))
                                            if item.task != contract["task"] else None)
        repair_meta = None
        outcome = "declined"
        result = None
        candidate_source = None
        failure = None
        repaired = False
        if value.status == "blocked":
            outcome = "coder_blocked"
        else:
            candidate_source = value.source
            result, _ = workflow._evaluate_candidate(problem, args, base, evaluator, value.source, value.language,
                                                     state["round"] + 1, reserve_run, environment[1], attempt=0)
            failure = workflow._failure_record(result)
            if result.get("status") != "passed" and workflow._repairable_failure(failure):
                repair_value, repair_meta, _ = session.call(
                    "SingleAgentRepair", repair_request(contract, architector._hardware(environment), state, value.source, failure),
                    SingleAgentOutput, artifact_role="SingleAgentRepair",
                    check=lambda item: (_ for _ in ()).throw(ValueError("SingleAgent repair task differs from contract"))
                    if item.task != contract["task"] else None)
                repaired = True
                if repair_value.status != "blocked" and repair_value.language == value.language:
                    candidate_source = repair_value.source
                    result, _ = workflow._evaluate_candidate(problem, args, base, evaluator, repair_value.source, repair_value.language,
                                                             state["round"] + 1, reserve_run, environment[1], attempt=1)
                    failure = workflow._failure_record(result)
                else:
                    failure = {**(failure or {}), "repair": "blocked_or_language_changed"}
            outcome = "confirmed_candidate" if result and result.get("status") == "passed" else "invalid_candidate"
        measured = reference = relative_speedup = None
        if outcome == "confirmed_candidate":
            measured, reference, relative_speedup = workflow._timing_values(result.get("timing", {}))
            previous = state.get("best_relative_speedup")
            if relative_speedup is not None and (previous is None or relative_speedup > previous):
                state["best_relative_speedup"] = relative_speedup
                state["best_relative_candidate_ns"] = measured
                state["best_relative_reference_ns"] = reference
                state["best_relative_source_sha256"] = result["candidate"]["source_sha256"]
                state["best_source_sha256"] = result["candidate"]["source_sha256"]
                state["best_source_text"] = candidate_source
            performance = "confirmed_improvement" if relative_speedup is not None and (previous is None or relative_speedup > previous) else "not_faster"
        else:
            performance = outcome
        state["performance_history"].append({"round": state["round"] + 1, "outcome": outcome,
            "candidate_median_ns": result.get("timing", {}).get("candidate_median_ns") if result else None,
            "reference_median_ns": result.get("timing", {}).get("reference_median_ns") if result else None,
            "relative_speedup": relative_speedup, "repair": repaired,
            "best_relative_speedup": state.get("best_relative_speedup")})
        diagnostic = workflow._diagnostic_record(result, parent_source_sha256=state.get("best_source_sha256")) if result and outcome == "confirmed_candidate" else {
            "status": "unknown", "failure": failure, "perf": {"status": "unknown", "reason": "candidate not confirmed"}}
        state["diagnostics"]["recent"].append(diagnostic)
        state["history"].append({"round": state["round"] + 1, "workflow_mode": "single-agent", "outcome": outcome,
            "performance": performance, "repair": repaired, "diagnostic": diagnostic,
            "calls": {"SingleAgent": metadata, "SingleAgentRepair": repair_meta, "ProviderSession": session.summary()}})
        state["round"] += 1
        (base / "loop" / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    (base / "loop" / "report.md").write_text(json.dumps(state, indent=2) + "\n")
    return base
