"""Continuous KernelBench workflow: Architector -> Supervisor -> Coder -> Harness."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

import kernelbench_architector as architector
import kernelbench_cpu
import kernelbench_tasks as tasks
import perf_harness
import role_context
import run_gemm as harness


class SupervisorDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    parent: Literal["start", "best"]
    action: Literal["continue", "switch"]
    planner: Optional[Literal["P1", "P2"]] = None
    focus: Optional[str] = None
    route: Optional[architector.Route] = None
    diagnosis: str = Field(min_length=1)


class SupervisorDispatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    planner: Literal["P1", "P2"]
    focus: str = Field(min_length=1)
    diagnosis: str = Field(min_length=1)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["propose", "decline"]
    task: str = Field(min_length=1)
    planner: Literal["P1", "P2"]
    route: architector.Route
    focus: str = Field(min_length=1)
    changes: list[str]
    reason: str = Field(min_length=1)


class CoderOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["propose", "blocked"]
    task: str = Field(min_length=1)
    language: Literal["c", "cpp"]
    source: Optional[str] = None
    reason: str = Field(min_length=1)


def _text(response):
    if isinstance(response, role_context.ProviderResult):
        return response.output, response.metadata
    return response, {"mode": "mock", "usage": None}


def _call(provider, request, model):
    raw, metadata = _text(provider(request))
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    return model.model_validate(parsed), metadata, raw


def _request(role, system, payload, model):
    return {"role": role, "system": system, "input": payload,
            "output_schema": model.model_json_schema()}


def _load_result(path):
    path = Path(path)
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    nested = value.get("results") if isinstance(value, dict) else None
    return nested if isinstance(nested, dict) else value


def _diagnostic_record(result, *, parent_source_sha256=None):
    result = result if isinstance(result, dict) else {}
    candidate = result.get("candidate") if isinstance(result.get("candidate"), dict) else {}
    raw_perf = result.get("perf")
    if isinstance(raw_perf, dict) and "candidate" in raw_perf:
        perf = {side: perf_harness.compact(value) for side, value in raw_perf.items()}
    else:
        perf = {"status": "unknown", "reason": "no KernelBench PMU record"}
    return {
        "parent_source_sha256": parent_source_sha256,
        "candidate_source_sha256": candidate.get("source_sha256"),
        "perf": perf,
        "comparison": result.get("perf_comparison", {"status": "unknown", "reason": "no PMU comparison"}),
    }


def diagnostic_feedback(state):
    diagnostics = state.get("diagnostics", {})
    return {
        "start": deepcopy(diagnostics.get("start", {"status": "unknown", "reason": "start diagnostics unavailable"})),
        "recent": deepcopy(diagnostics.get("recent", [])[-3:]),
        "usage": "Use matching source SHA, context and event quality. PMU differences are diagnostic evidence, not causal proof; unknown means unavailable.",
    }


def supervisor_request(contract, hardware, state):
    return _request("Supervisor", """You are Supervisor in the first decision stage for
a fixed KernelBench CPU task. Choose the parent and whether to continue the bound
route or switch. When continuing, also select P1/P2 and focus; when switching, leave
planner/focus/route empty so the separate P3 can choose a new open route. Do not write
code. Keep task, dtype, state and evaluation conditions fixed. The objective is to
strictly exceed PyTorch CPU within the finite round budget while using available
vector, register, cache, bandwidth and applicable NUMA resources efficiently. Use
matching PMU feedback as diagnostic evidence, not as causal proof.""", {
        "task": contract, "hardware": hardware, "workflow_state": state,
        "bound_start": state["start_construction"],
        "diagnostic_feedback": diagnostic_feedback(state),
    }, SupervisorDecision)


def p3_request(contract, hardware, state, decision):
    return _request("P3", """You are P3, the independent algorithm-route selector.
Choose one suitable route for this fixed KernelBench task from your own knowledge and
the supplied hardware/evidence. There is no route allow-list. Return a route name,
applicability and reason; do not write code or change the task contract. Prefer a
route that can exceed PyTorch CPU within the finite budget and use the supplied
hardware effectively; preserve uncertainty in PMU interpretation.""", {
        "task": contract, "hardware": hardware, "workflow_state": state,
        "supervisor_decision": decision.model_dump(), "excluded_route": state.get("route"),
        "diagnostic_feedback": diagnostic_feedback(state),
    }, architector.Route)


def dispatch_request(contract, hardware, state, decision, route):
    return _request("Supervisor", """You are Supervisor in the post-route stage.
The Harness has bound the route selected by P3. Select P1 or P2 and one optimization
focus for this round. Keep the bound route fixed and cite the supplied evidence; do
not write code. The objective remains to exceed PyTorch CPU while improving effective
use of the available hardware; use PMU only when source and context match.""", {
        "task": contract, "hardware": hardware, "workflow_state": state,
        "supervisor_decision": decision.model_dump(), "bound_route": route.model_dump(),
        "diagnostic_feedback": diagnostic_feedback(state),
    }, SupervisorDispatch)


def planner_request(contract, hardware, state, decision):
    request = _request(decision.planner, """You are a route-local planner. Propose one
specific implementation direction for the selected task and route. Use fixed values,
one plan, and explain expected effect and risks. Do not emit source code or a search
grid; Coder will implement the plan. Seek a confirmed speedup over PyTorch CPU and
improve effective vector, register, cache, bandwidth and applicable NUMA use. Use
matching PMU evidence to refine the hypothesis without claiming causality.""", {
        "task": contract, "hardware": hardware, "workflow_state": state,
        "decision": decision.model_dump(), "parent_source": state["best_source_text"],
        "diagnostic_feedback": diagnostic_feedback(state),
    }, Plan)
    route_schema = request["output_schema"]["$defs"]["Route"]["properties"]
    route_schema["family"]["enum"] = [decision.route.family]
    route_schema["route_id"]["enum"] = [decision.route.route_id]
    return request


def coder_request(contract, hardware, state, decision, plan):
    return _request("Coder", """You are Coder. Implement exactly one complete
candidate for the supplied typed KernelBench ABI and selected plan. Preserve every
input, state buffer, output, dtype, shape, tolerance and state update. Handwrite the
operator; no external optimized libraries, PyTorch, dynamic loading or subprocesses.
Implement the fixed task specialization correctly and pursue the selected hardware
utilization hypothesis. Return one source file or blocked. The full parent source is
supplied only here.""", {
        "task": contract, "hardware": hardware, "workflow_state": state,
        "decision": decision.model_dump(), "plan": plan.model_dump(),
        "parent_source": state["best_source_text"],
        "diagnostic_feedback": diagnostic_feedback(state),
    }, CoderOutput)


def _reserve(root, name):
    root = Path(root); directory = root / name; directory.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[4:]) for p in directory.iterdir()
               if p.name.startswith("run_") and p.name[4:].isdigit()]
    out = directory / f"run_{max(numbers, default=0) + 1:02d}"; out.mkdir()
    return out


def run(problem, args, provider, reserve_run):
    environment = (architector.remote_environment(problem, args.hw_profile, args.cores)
                   if getattr(args, "remote_harness", False)
                   else architector.environment(problem, args.hw_profile, args.cores))
    contract = tasks.contract(problem)
    evaluator = getattr(args, "remote_evaluator", None)
    base = architector.construct(problem, environment, provider, args, reserve_run,
                                 evaluator=evaluator)
    construction = json.loads((base / "start/construction.json").read_text())
    candidate_dir = base / "start/candidate"
    source_path = next(candidate_dir.glob("candidate.*"))
    state = {
        "schema_version": 1, "task": contract["task"], "problem": problem,
        "round": 0, "budget": args.round_budget,
        "start_source_sha256": tasks.digest(source_path), "best_source_sha256": tasks.digest(source_path),
        "best_source_text": source_path.read_text(), "start_construction": construction,
        "route": construction["algorithm"], "history": [],
        "diagnostics": {"start": _diagnostic_record(
            _load_result(base / "start" / "results.json"),
            parent_source_sha256=tasks.digest(source_path)), "recent": []},
    }
    (base / "loop").mkdir(exist_ok=True)
    while state["round"] < state["budget"]:
        parent_source_sha256 = state.get("best_source_sha256")
        decision, dmeta, draw = _call(provider, supervisor_request(contract, architector._hardware(environment), state), SupervisorDecision)
        if decision.parent not in ("start", "best"):
            raise ValueError("Supervisor parent must be start or best")
        route = decision.route or architector.Route.model_validate(state["route"])
        route_meta = None
        if decision.action == "switch":
            if decision.planner is not None or decision.focus is not None or decision.route is not None:
                raise ValueError("switch Supervisor decision must defer planner and route to P3")
            route, route_meta, _ = _call(provider, p3_request(contract, architector._hardware(environment), state, decision), architector.Route)
            if route.route_id == state["route"]["route_id"]:
                raise ValueError("P3 switch must select a different route")
            dispatch, dispatch_meta, _ = _call(provider, dispatch_request(contract, architector._hardware(environment), state, decision, route), SupervisorDispatch)
            planner, focus = dispatch.planner, dispatch.focus
        else:
            if decision.planner is None or not decision.focus or decision.route is None:
                raise ValueError("continue Supervisor decision must include planner, focus and route")
            planner, focus = decision.planner, decision.focus
            dispatch_meta = None
        round_decision = decision.model_copy(update={"planner": planner, "focus": focus, "route": route})
        plan, pmeta, praw = _call(provider, planner_request(contract, architector._hardware(environment), state, round_decision), Plan)
        if plan.task != contract["task"] or plan.planner != planner:
            raise ValueError("Planner task or role differs from Supervisor")
        if plan.route.route_id != route.route_id:
            raise ValueError("Planner changed Supervisor route")
        if plan.status == "decline":
            outcome = "declined"
            coder = None; cmeta = None; craw = None
        else:
            coder, cmeta, craw = _call(provider, coder_request(contract, architector._hardware(environment), state, decision, plan), CoderOutput)
            if coder.task != contract["task"] or coder.status == "blocked":
                outcome = "coder_blocked"
            else:
                if evaluator is None:
                    with tempfile.TemporaryDirectory(prefix="coreforge-kb-round-") as directory:
                        candidate = Path(directory) / ("candidate.cpp" if coder.language == "cpp" else "candidate.c")
                        candidate.write_text(coder.source)
                        child_args = deepcopy(args); child_args.candidate = candidate; child_args.runs_root = base / "candidate_runs"
                        child_base = kernelbench_cpu.execute(child_args, environment[1], reserve_run)
                    result = json.loads((child_base / "results.json").read_text())
                else:
                    result = evaluator.evaluate(problem, args, base, coder.source,
                                                coder.language, state["round"] + 1)
                outcome = "confirmed_candidate" if result.get("status") == "passed" else "invalid_candidate"
                if outcome == "confirmed_candidate" and result["timing"].get("candidate_median_ns") is not None:
                    current = state.get("best_candidate_ns")
                    measured = result["timing"]["candidate_median_ns"]
                    if current is None or measured < current:
                        state["best_candidate_ns"] = measured
                        state["best_source_sha256"] = result["candidate"]["source_sha256"]
                        state["best_source_text"] = coder.source
        if outcome == "confirmed_candidate":
            round_diagnostic = _diagnostic_record(
                result, parent_source_sha256=parent_source_sha256)
        else:
            round_diagnostic = {
                "parent_source_sha256": parent_source_sha256,
                "candidate_source_sha256": None,
                "perf": {"status": "unknown", "reason": f"round outcome: {outcome}"},
                "comparison": {"status": "unknown", "reason": "no evaluated candidate"},
            }
        state["diagnostics"]["recent"].append(round_diagnostic)
        state["history"].append({"round": state["round"] + 1,
                                 "supervisor": round_decision.model_dump(), "planner": plan.model_dump(),
                                 "outcome": outcome,
                                 "diagnostic": round_diagnostic,
                                 "calls": {"Supervisor": dmeta, "P3": route_meta, "SupervisorDispatch": dispatch_meta,
                                           "Planner": pmeta, "Coder": cmeta}})
        state["round"] += 1
        (base / "loop/state.json").write_text(json.dumps(state, indent=2) + "\n")
    (base / "loop/report.md").write_text(json.dumps(state, indent=2) + "\n")
    return base
