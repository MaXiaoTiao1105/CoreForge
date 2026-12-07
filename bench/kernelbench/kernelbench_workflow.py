"""Continuous KernelBench workflow: Architector -> Supervisor -> Coder -> Harness."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from bench.kernelbench import kernelbench_architector as architector
from bench.kernelbench import kernelbench_cpu
from bench.kernelbench import kernelbench_tasks as tasks
from bench.harness import perf_harness
from bench.workflow import experiment_agent, role_context
from bench.harness import run_gemm as harness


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


class PlanSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    planner: Literal["P1", "P2"]
    reason: str = Field(min_length=1)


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


class KernelBenchProviderSession:
    """Persist role calls and retry one failed stage without repeating its prefix."""

    def __init__(self, provider, loop_dir, round_number, *, max_attempts=3):
        self.provider = provider
        self.base = Path(loop_dir) / f"requests_round_{round_number:02d}"
        self.base.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max_attempts
        self.attempt = 0
        self.target = None
        self.records = []
        self.prefix = []
        self.calls = 0
        self.reused = 0
        self.provider_input_tokens = 0
        self.provider_output_tokens = 0
        self.usage_unknown = 0
        self._open_attempt()

    def _open_attempt(self):
        self.attempt += 1
        if self.attempt > self.max_attempts:
            raise role_context.ProviderCallError("KernelBench provider attempt budget exhausted")
        self.target = self.base / f"attempt_{self.attempt:02d}"
        self.target.mkdir(parents=True, exist_ok=False)
        self.records = []
        (self.target / "prefix_reuse.json").write_text(json.dumps([
            {"role": row["role"], "artifact_role": row["artifact_role"],
             "request_sha256": row["request_sha256"], "response_sha256": row["response_sha256"]}
            for row in self.prefix], indent=2) + "\n")

    def _write(self):
        (self.target / "calls.jsonl").write_text("".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in self.records))

    @staticmethod
    def _digest(value):
        import hashlib
        return hashlib.sha256(value.encode()).hexdigest()

    def _reuse_prefix(self):
        for row in self.prefix:
            self.records.append({"role": row["role"], "artifact_role": row["artifact_role"],
                                 "status": "ok", "reused": True,
                                 "request_sha256": row["request_sha256"],
                                 "response_sha256": row["response_sha256"],
                                 "provider": row.get("provider"), "model": row.get("model")})
            self.reused += 1

    def call(self, role, request, model, *, artifact_role=None, check=None):
        artifact_role = artifact_role or role
        while True:
            if self.attempt > 1 and not self.records:
                self._reuse_prefix()
            request_text = json.dumps(request, ensure_ascii=False, sort_keys=True)
            request_sha256 = self._digest(request_text)
            request_path = self.target / f"{artifact_role}.request.json"
            request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            started = time.monotonic()
            try:
                response = self.provider(request)
                output, metadata = _text(response)
                parsed = json.loads(output) if isinstance(output, str) else output
                value = model.model_validate(parsed)
            except Exception as exc:
                record = {"role": role, "artifact_role": artifact_role, "status": "error",
                          "reused": False, "elapsed_seconds": time.monotonic() - started,
                          "request_sha256": request_sha256, "error_type": type(exc).__name__,
                          "error": str(exc)[:1000]}
                self.records.append(record); self._write()
                if self.attempt >= self.max_attempts or not getattr(exc, "retryable", True):
                    failure = role_context.ProviderCallError(
                        f"{role} provider/validation failed: {str(exc)[:500]}")
                    failure.retryable = getattr(exc, "retryable", True)
                    raise failure from exc
                self._open_attempt()
                continue
            response_text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, sort_keys=True)
            response_sha256 = self._digest(response_text)
            (self.target / f"{artifact_role}.response.json").write_text(response_text + "\n")
            usage = metadata.get("usage") if isinstance(metadata, dict) else None
            record = {"role": role, "artifact_role": artifact_role, "status": "ok",
                      "reused": False, "elapsed_seconds": time.monotonic() - started,
                      "request_sha256": request_sha256, "response_sha256": response_sha256,
                      "provider": metadata.get("provider", "local") if isinstance(metadata, dict) else "local",
                      "model": metadata.get("model") if isinstance(metadata, dict) else None,
                      "response_id": metadata.get("response_id") if isinstance(metadata, dict) else None,
                      "provider_input_tokens": usage.get("input_tokens") if usage else None,
                      "provider_output_tokens": usage.get("output_tokens") if usage else None,
                      "provider_total_tokens": usage.get("total_tokens") if usage else None}
            self.records.append(record); self._write(); self.calls += 1
            if usage:
                self.provider_input_tokens += usage.get("input_tokens") or 0
                self.provider_output_tokens += usage.get("output_tokens") or 0
            else:
                self.usage_unknown += 1
            if check is not None:
                try:
                    check(value)
                except Exception as exc:
                    record["status"] = "rejected"
                    record["error_type"] = type(exc).__name__
                    record["error"] = str(exc)[:1000]
                    self._write()
                    if self.attempt >= self.max_attempts:
                        failure = role_context.ProviderCallError(
                            f"{role} contract validation failed: {str(exc)[:500]}")
                        failure.retryable = True
                        raise failure from exc
                    self._open_attempt()
                    continue
            if role != "Coder" and not artifact_role.startswith("Coder."):
                self.prefix.append({"role": role, "artifact_role": artifact_role,
                                    "request_sha256": request_sha256,
                                    "response_sha256": response_sha256,
                                    "provider": record["provider"], "model": record["model"]})
            return value, metadata, output

    def summary(self):
        return {"attempt_count": self.attempt, "request_path": str(self.target.parent),
                "provider_calls": self.calls, "prefix_reused": self.reused,
                "provider_input_tokens": self.provider_input_tokens,
                "provider_output_tokens": self.provider_output_tokens,
                "usage_unknown_calls": self.usage_unknown}


def _request(role, system, payload, model):
    if role in ("Supervisor", "P3", "P1", "P2"):
        payload = {**payload, "implementation_constraints": dict(harness.candidate_policy.POLICY)}
        system += ("\nAll routes, plans and dispatch decisions must obey implementation_constraints. "
                   "Handwrite the candidate; do not propose external optimized libraries or "
                   "delegate computation to the PyTorch reference. Open route selection remains "
                   "unrestricted within these implementation constraints.")
    return {"role": role, "system": system, "input": payload,
            "output_schema": model.model_json_schema()}


def _load_result(path):
    path = Path(path)
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    nested = value.get("results") if isinstance(value, dict) else None
    return nested if isinstance(nested, dict) else value


def start_result(base):
    """Load the frozen evaluation from the coordinator or the local Harness."""
    return _load_result(base / "start/results.json") or _load_result(base / "results.json")


def start_source(base):
    directory = base / "start/candidate"
    sources = [path for path in (directory / "candidate.c", directory / "candidate.cpp")
               if path.is_file()]
    if len(sources) != 1:
        raise ValueError("a frozen start requires exactly one C or C++ source")
    return sources[0]


def _timing_values(timing):
    """Return candidate time, reference time and reference/candidate speedup."""
    timing = timing if isinstance(timing, dict) else {}
    candidate = timing.get("candidate_median_ns")
    reference = timing.get("reference_median_ns")
    if candidate is None or reference is None or candidate <= 0:
        return candidate, reference, None
    return candidate, reference, reference / candidate


def _diagnostic_record(result, *, parent_source_sha256=None):
    result = result if isinstance(result, dict) else {}
    candidate = result.get("candidate") if isinstance(result.get("candidate"), dict) else {}
    raw_perf = result.get("perf")
    if isinstance(raw_perf, dict) and "candidate" in raw_perf:
        perf = {side: perf_harness.compact(value) for side, value in raw_perf.items()}
    else:
        perf = {"status": "unknown", "reason": "no KernelBench PMU record"}
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
    candidate_ns, reference_ns, measured_speedup = _timing_values(timing)
    speedup = timing.get("speedup")
    if candidate_ns is not None and reference_ns is not None:
        measured_speedup = reference_ns / candidate_ns
        timing_comparison = {
            "status": "comparable",
            "candidate_median_ns": candidate_ns,
            "reference_median_ns": reference_ns,
            "speedup": measured_speedup,
            "candidate_over_reference": candidate_ns / reference_ns,
            "interpretation": (
                "Timing medians are the only evidence for confirmed improvement or a faster claim; "
                "speedup above 1.0 (equivalently candidate_over_reference below 1.0) means the candidate is faster."
            ),
        }
    else:
        timing_comparison = {
            "status": "unknown",
            "candidate_median_ns": candidate_ns,
            "reference_median_ns": reference_ns,
            "speedup": speedup,
            "candidate_over_reference": None,
            "interpretation": "Missing timing medians cannot support a faster or slower claim.",
        }
    return {
        "parent_source_sha256": parent_source_sha256,
        "candidate_source_sha256": candidate.get("source_sha256"),
        "timing_comparison": timing_comparison,
        "perf": perf,
        "comparison": result.get("perf_comparison", {"status": "unknown", "reason": "no PMU comparison"}),
    }


def diagnostic_feedback(state):
    diagnostics = state.get("diagnostics", {})
    return {
        "start": deepcopy(diagnostics.get("start", {"status": "unknown", "reason": "start diagnostics unavailable"})),
        "recent": deepcopy(diagnostics.get("recent", [])[-3:]),
        "usage": (
            "Use timing_comparison for all faster/slower and confirmed-improvement claims. "
            "PMU differences are diagnostic evidence about hardware behavior only, not wall-clock "
            "time, acceptance, or causal proof; never infer that a candidate is faster from PMU cycles. "
            "Unknown means unavailable."
        ),
    }


def route_control(state):
    return {
        "route_id": state.get("route", {}).get("route_id"),
        "no_improvement_streak": state.get("no_improvement_streak", 0),
        "must_switch_route": bool(state.get("must_switch_route", False)),
        "rule": "After two consecutive rounds without a confirmed improvement, the next round must switch route.",
    }


def optimization_history(state, role):
    """Expose the proven GEMM-style attempt history without replaying old sources."""
    rows = []
    signatures = []
    for event in state.get("history", []):
        supervisor = event.get("supervisor", {})
        planner = event.get("planner", {})
        route = supervisor.get("route") or planner.get("route") or {}
        changes = planner.get("changes", [])
        signature = {
            "route_id": route.get("route_id"), "planner": planner.get("planner"),
            "focus": supervisor.get("focus"), "changes": changes,
        }
        signatures.append(signature)
        diagnostic = event.get("diagnostic", {})
        comparison = diagnostic.get("comparison", {})
        rows.append({
            "round": event.get("round"), "route_id": route.get("route_id"),
            "planner": planner.get("planner"), "focus": supervisor.get("focus"),
            "changes": changes, "plan_reason": planner.get("reason"),
            "supervisor_diagnosis": supervisor.get("diagnosis"),
            "outcome": event.get("outcome"), "performance": event.get("performance"),
            "route_control": event.get("route_control"),
            "pmu_comparison": comparison.get("events", {}),
            "timing_comparison": diagnostic.get("timing_comparison", {"status": "unknown"}),
            "failure": diagnostic.get("failure"),
            "calls": event.get("calls", {}).get("ProviderSession"),
        })
    recent = rows[-3:]
    older = rows[:-3]
    groups = []
    for row in older:
        key = json.dumps({"route_id": row["route_id"], "planner": row["planner"],
                          "focus": row["focus"], "changes": row["changes"]}, sort_keys=True)
        found = next((item for item in groups if item["signature"] == key), None)
        if found is None:
            found = {"signature": key, "rounds": [], "outcomes": [],
                     "performances": [], "last_reason": row["plan_reason"]}
            groups.append(found)
        found["rounds"].append(row["round"])
        found["outcomes"].append(row["outcome"])
        found["performances"].append(row["performance"])
    return {
        "older": groups,
        "recent": recent,
        "attempted_signatures": signatures,
        "instruction": "Do not repeat an attempted route/focus/change signature unless the new evidence and intended difference are explicit.",
    }


def bound_start_view(state):
    """Expose frozen binding metadata, keeping raw start prompts on disk."""
    construction = state.get("start_construction", {})
    return {key: deepcopy(construction[key]) for key in (
        "task", "problem", "algorithm", "source_sha256", "workspace_bytes",
        "search_rounds_consumed") if key in construction}


def workflow_state_view(state, role):
    """Keep live control state in role input while replacing bulky raw history/source."""
    view = deepcopy(state)
    view.pop("history", None)
    view.pop("performance_history", None)
    view.pop("best_source_text", None)
    view["start_construction"] = bound_start_view(state)
    view["history_available"] = True
    view["history_role"] = role
    return view


def _include_experiment_feedback(request, feedback, task, parent_sha256, *, selected_parent=None):
    if feedback is None or feedback.task != task or feedback.parent_source_sha256 != parent_sha256:
        return
    summary = feedback.model_dump(exclude_none=True)
    if selected_parent is not None:
        summary["cases"] = [case for case in summary["cases"] if
                            case["case"].get("parent_source_sha256", parent_sha256) == selected_parent]
        if not summary["cases"]:
            return
    request["input"]["experiment_feedback"] = summary
    request["system"] += (
        "\nUse experiment feedback as advice for the next decision. Each case has its own "
        "source, workload and tested variants; refer to the case parent SHA when present. "
        "An empty overrides list denotes the original workload. "
        "A result applies to the tested case and variants. Only the official Harness evaluation "
        "can confirm an improvement on the original task."
    )


def supervisor_request(contract, hardware, state, *,
                       experiment_feedback: Optional[experiment_agent.ExperimentFeedback] = None):
    request = _request("Supervisor", """You are Supervisor in the first decision stage for
a fixed KernelBench CPU task. Choose the parent and whether to continue the bound
route or switch. When continuing, also select P1/P2 and focus; when switching, leave
planner/focus/route empty so the separate P3 can choose a new open route. Do not write
code. Keep task, dtype, state and evaluation conditions fixed. The objective is to
strictly exceed PyTorch CPU within the finite round budget while using available
vector, register, cache, bandwidth and applicable NUMA resources efficiently. Use
timing medians as the only evidence for a faster or confirmed-improvement claim.
PMU cycles are not wall-clock time and must never be used to claim that a candidate
is faster; use matching PMU feedback only as diagnostic evidence, not as causal proof.
Use the attempt
history to avoid repeating an earlier plan without a new reason.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "Supervisor"),
        "bound_start": bound_start_view(state),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "Supervisor"),
        "route_control": route_control(state),
    }, SupervisorDecision)
    _include_experiment_feedback(request, experiment_feedback, contract["task"], state.get("best_source_sha256"))
    return request


def p3_request(contract, hardware, state, decision, *, experiment_feedback=None):
    request = _request("P3", """You are P3, the independent algorithm-route selector.
Choose one suitable route for this fixed KernelBench task from your own knowledge and
the supplied hardware/evidence. There is no route allow-list. Return a route name,
applicability and reason; do not write code or change the task contract. Prefer a
route that can exceed PyTorch CPU within the finite budget and use the supplied
hardware effectively; use timing medians for performance claims and preserve
uncertainty in PMU interpretation. Avoid previously
attempted route signatures unless the new evidence justifies a materially different
route.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "P3"),
        "supervisor_decision": decision.model_dump(), "excluded_route": state.get("route"),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "P3"),
        "route_control": route_control(state),
    }, architector.Route)
    _include_experiment_feedback(request, experiment_feedback, contract["task"], state.get("best_source_sha256"))
    return request


def dispatch_request(contract, hardware, state, decision, route, *, experiment_feedback=None):
    request = _request("Supervisor", """You are Supervisor in the post-route stage.
The Harness has bound the route selected by P3. Select P1 or P2 and one optimization
focus for this round. Keep the bound route fixed and cite the supplied evidence; do
not write code. The objective remains to exceed PyTorch CPU while improving effective
use of the available hardware; use timing medians for performance claims and PMU
only when source and context match as diagnostic evidence. Never call a candidate
faster from PMU cycles alone.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "Supervisor"),
        "supervisor_decision": decision.model_dump(), "bound_route": route.model_dump(),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "Supervisor"),
        "route_control": route_control(state),
    }, SupervisorDispatch)
    _include_experiment_feedback(request, experiment_feedback, contract["task"], state.get("best_source_sha256"))
    return request


def planner_request(contract, hardware, state, decision, *,
                    experiment_feedback: Optional[experiment_agent.ExperimentFeedback] = None):
    request = _request(decision.planner, """You are a route-local planner. Propose one
specific implementation direction for the selected task and route. Use fixed values,
one plan, and explain expected effect and risks. Do not emit source code or a search
grid; Coder will implement the plan. Seek a confirmed speedup over PyTorch CPU based
on timing medians and improve effective vector, register, cache, bandwidth and
applicable NUMA use. Use matching PMU evidence to refine the hardware hypothesis
without claiming causality or a speed result. Do not
repeat a prior focus or change signature without explaining the new evidence.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, decision.planner),
        "decision": decision.model_dump(), "parent_source": state["best_source_text"],
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, decision.planner),
        "route_control": route_control(state),
    }, Plan)
    route_schema = request["output_schema"]["$defs"]["Route"]["properties"]
    route_schema["family"]["enum"] = [decision.route.family]
    route_schema["route_id"]["enum"] = [decision.route.route_id]
    source_sha256 = state.get("best_source_sha256")
    selected = state.get("start_source_sha256") if decision.parent == "start" else None
    _include_experiment_feedback(request, experiment_feedback, contract["task"], source_sha256,
                                 selected_parent=selected)
    return request


def coder_request(contract, hardware, state, decision, plan):
    return _request("Coder", """You are Coder. Implement exactly one complete
candidate for the supplied typed KernelBench ABI and selected plan. Preserve every
input, state buffer, output, dtype, shape, tolerance and state update. Handwrite the
operator; no external optimized libraries, PyTorch, dynamic loading or subprocesses.
Implement the fixed task specialization correctly and pursue the selected hardware
utilization hypothesis. Timing medians, not PMU cycles, determine whether the result
is faster. Use the attempt history to avoid repeating failed organizations. Return
one source file or blocked. The full parent source is supplied only here.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "Coder"),
        "decision": decision.model_dump(), "plan": plan.model_dump(),
        "parent_source": state["best_source_text"],
        "candidate_constraints": harness.candidate_policy.model_contract(),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "Coder"),
        "route_control": route_control(state),
    }, CoderOutput)


def coder_repair_request(contract, hardware, state, decision, plan, failed_source, failure):
    return _request("Coder", """You are Coder performing the one allowed repair for
this KernelBench round. Repair the failed candidate below while preserving the exact
task specialization, selected route, plan, ABI, shapes, dtype, tolerance and numerical
semantics. The failure may be compilation, ABI/symbol, correctness, timeout or other
candidate runtime failure. Do not change route or invent a new optimization plan.
Return one complete source file or blocked. This is the only repair attempt for this
round. The output task field must be exactly the literal task identifier supplied
below; copy it without any prefix, suffix, explanation, or repair wording.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "Coder"),
        "decision": decision.model_dump(), "plan": plan.model_dump(),
        "parent_source": state["best_source_text"],
        "failed_source": failed_source,
        "candidate_constraints": harness.candidate_policy.model_contract(),
        "failure": failure,
        "repair_attempt": 1,
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "Coder"),
        "route_control": route_control(state),
        "task_field_rule": f"exactly {contract['task']}",
    }, CoderOutput)


def _failure_record(value):
    if isinstance(value, dict):
        failure = value.get("failure")
        if isinstance(failure, dict):
            return {"stage": failure.get("stage", "unknown"),
                    "reason": str(failure.get("reason", "unknown"))[:4000]}
        error = value.get("error")
        if isinstance(error, dict):
            return {"stage": error.get("stage", "remote_harness"),
                    "reason": str(error.get("reason", "unknown"))[:4000]}
    return None


def _repairable_failure(failure):
    if not failure:
        return False
    return failure.get("stage") not in {
        "remote_harness", "reference_failure", "driver_failure", "evaluation_budget",
        "resource_blocked",
    }


def _evaluate_candidate(problem, args, base, evaluator, source, language, round_number,
                        reserve_run, hardware, attempt=0, *, experiment=False):
    """Evaluate one candidate and normalize failures for the bounded repair path."""
    if evaluator is not None:
        try:
            options = {"experiment": True} if experiment else {}
            result = evaluator.evaluate(problem, args, base, source, language, round_number,
                                        attempt=attempt, **options)
        except Exception as exc:
            raise harness.StageError("remote_harness", str(exc)[:4000]) from exc
        failure = _failure_record(result)
        if failure and failure["stage"] in ("remote_harness", "driver_failure"):
            raise harness.StageError("remote_harness", failure["reason"])
        return result, None
    captured = {}
    with tempfile.TemporaryDirectory(prefix="coreforge-kb-round-") as directory:
        candidate = Path(directory) / ("candidate.cpp" if language == "cpp" else "candidate.c")
        candidate.write_text(source)
        child_args = deepcopy(args)
        child_args.candidate = candidate
        child_args.runs_root = base / "candidate_runs"
        if experiment:
            child_args.experiment_probe = True

        def reserve_candidate(root, name):
            path = reserve_run(root, name)
            captured["base"] = path
            return path

        try:
            options = {"allow_slow_candidate": True} if experiment else {}
            child_base = kernelbench_cpu.execute(child_args, hardware, reserve_candidate, **options)
            result = _load_result(Path(child_base) / "results.json")
            return result, child_base
        except Exception as exc:
            child_base = captured.get("base")
            result = _load_result(Path(child_base) / "results.json") if child_base else {}
            if not result or result.get("status") != "failed":
                result = {"status": "failed", "failure": {
                    "stage": getattr(exc, "stage", type(exc).__name__),
                    "reason": str(exc)[:4000]}}
            return result, child_base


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
    if getattr(args, "remote_harness", False):
        evaluator.preflight(problem, args)
    base = architector.construct(problem, environment, provider, args, reserve_run,
                                 evaluator=evaluator)
    state = initial_state(problem, args, base, environment, contract)
    (base / "loop").mkdir(exist_ok=True)
    return _run_loop(problem, args, provider, reserve_run, environment, contract,
                     base, state, base / "loop")


def initial_state(problem, args, base, environment, contract):
    """Initialize search from a frozen and validated original-size start."""
    construction = json.loads((base / "start/construction.json").read_text())
    source_path = start_source(base)
    result = start_result(base)
    start_timing = result.get("timing", {})
    start_candidate_ns, start_reference_ns, start_speedup = _timing_values(start_timing)
    start_source_sha256 = tasks.digest(source_path)
    if (result.get("status") != "passed"
            or result.get("task") != contract["task"]
            or result.get("profile_id") != environment[-1]["profile_id"]
            or result.get("cpus") != environment[-1]["cpus"]
            or result.get("candidate", {}).get("source_sha256") != start_source_sha256
            or start_candidate_ns is None or start_speedup is None):
        raise ValueError("the frozen start must match the task, candidate and evaluation context")
    return {
        "schema_version": 1, "task": contract["task"], "problem": problem,
        "round": 0, "budget": args.round_budget,
        "start_source_sha256": start_source_sha256, "best_source_sha256": start_source_sha256,
        "best_source_text": source_path.read_text(), "start_construction": construction,
        "route": construction["algorithm"], "no_improvement_streak": 0,
        "must_switch_route": False, "history": [],
        "performance_history": [], "best_candidate_ns": start_candidate_ns,
        "best_absolute_source_sha256": start_source_sha256,
        "best_absolute_candidate_ns": start_candidate_ns,
        "best_relative_speedup": start_speedup,
        "best_relative_candidate_ns": start_candidate_ns,
        "best_relative_reference_ns": start_reference_ns,
        "best_relative_source_sha256": start_source_sha256,
        "selection_metric": "paired_reference_speedup",
        "diagnostics": {"start": _diagnostic_record(
            result,
            parent_source_sha256=tasks.digest(source_path)), "recent": []},
    }


def resume(problem, args, provider, reserve_run, base):
    """Resume a provider failure before evaluation, preserving completed rounds."""
    base = Path(base)
    environment = (architector.remote_environment(problem, args.hw_profile, args.cores)
                   if getattr(args, "remote_harness", False)
                   else architector.environment(problem, args.hw_profile, args.cores))
    contract = tasks.contract(problem)
    checkpoint = base / "loop/state.json"
    state = json.loads(checkpoint.read_text())
    start = start_result(base)
    if (state["task"] != contract["task"] or state["problem"] != problem or
            state["budget"] != args.round_budget or
            not 0 <= state["round"] <= state["budget"] or
            len(state["history"]) != state["round"] or
            len(state["performance_history"]) != state["round"]):
        raise ValueError("resume task, budget or completed history differs")
    if (start.get("status") != "passed" or
            start.get("profile_id") != environment[-1]["profile_id"] or
            start.get("cpus") != environment[-1]["cpus"]):
        raise ValueError("resume requires the original admitted hardware context")
    for key in ("samples", "target_seconds"):
        if key in start.get("budget", {}) and getattr(args, key, None) != start["budget"][key]:
            raise ValueError("resume timing policy differs from admitted run")
    source = start_source(base)
    if (tasks.digest(source) != state["start_source_sha256"] or
            KernelBenchProviderSession._digest(state["best_source_text"]) != state["best_source_sha256"]):
        raise ValueError("resume source identity differs from checkpoint")
    if state["round"] == state["budget"]:
        return base
    next_round = state["round"] + 1
    if any((base / "loop").glob(f"round_{next_round:02d}*/remote_evaluation.json")):
        raise ValueError("resume after an existing evaluation requires explicit reconciliation")
    if getattr(args, "remote_harness", False):
        args.remote_evaluator.preflight(problem, args)
    # Failed role requests stay immutable; recovery uses a separate call journal.
    number = 1
    while (base / "loop" / f"resume_{number:02d}").exists():
        number += 1
    journal = base / "loop" / f"resume_{number:02d}"
    journal.mkdir()
    (journal / "checkpoint.json").write_text(json.dumps({
        "checkpoint_sha256": tasks.digest(checkpoint), "completed_rounds": state["round"],
        "next_round": next_round, "budget": state["budget"],
        "profile_id": start["profile_id"], "cpus": start["cpus"],
    }, indent=2) + "\n")
    return _run_loop(problem, args, provider, reserve_run, environment, contract,
                     base, state, journal)


def _run_loop(problem, args, provider, reserve_run, environment, contract, base, state, journal):
    evaluator = getattr(args, "remote_evaluator", None)
    start_timing = start_result(base).get("timing", {})
    start_candidate_ns, _, start_speedup = _timing_values(start_timing)
    config = getattr(args, "workflow_config", None)
    while state["round"] < state["budget"]:
        session = KernelBenchProviderSession(provider, journal, state["round"] + 1)
        experiment_record = {}
        feedback_options = {}
        experiment_enabled = (config.should_experiment(state) if config is not None
                              else bool(getattr(args, "experiment_dir", None)))
        if experiment_enabled:
            from bench.kernelbench import operator_experiment

            feedback, directory = operator_experiment.run(
                problem, args, provider, reserve_run, environment, contract, base, state)
            experiment_record = {"experiment": str(directory)}
            if feedback is not None:
                feedback_options["experiment_feedback"] = feedback
        hardware = architector._hardware(environment)
        def check_supervisor(value):
            if value.parent not in ("start", "best"):
                raise ValueError("Supervisor parent must be start or best")
            if state.get("must_switch_route") and value.action != "switch":
                raise ValueError("Supervisor must switch route after two rounds without improvement")
            if value.action == "switch":
                if value.planner is not None or value.focus is not None or value.route is not None:
                    raise ValueError("switch Supervisor decision must defer planner and route to P3")
            else:
                if value.planner is None or not value.focus:
                    raise ValueError("continue Supervisor decision must include planner and focus")
                if value.route is not None and any(
                    getattr(value.route, key) != state["route"][key] for key in ("family", "route_id")
                ):
                    raise ValueError("continue must retain the bound route; use switch and P3 to change it")
        decision, dmeta, draw = session.call(
            "Supervisor", supervisor_request(contract, hardware, state, **feedback_options),
            SupervisorDecision, check=check_supervisor)
        route = decision.route or architector.Route.model_validate(state["route"])
        route_meta = None
        if decision.action == "switch":
            route, route_meta, _ = session.call(
                "P3", p3_request(contract, hardware, state, decision, **feedback_options),
                architector.Route,
                check=lambda value: (_ for _ in ()).throw(ValueError("P3 switch must select a different route"))
                if value.route_id == state["route"]["route_id"] else None)
            dispatch, dispatch_meta, _ = session.call(
                "Supervisor", dispatch_request(contract, hardware, state, decision, route, **feedback_options),
                SupervisorDispatch, artifact_role="SupervisorDispatch")
            planner, focus = dispatch.planner, dispatch.focus
        else:
            planner, focus = decision.planner, decision.focus
            dispatch_meta = None
        round_decision = decision.model_copy(update={"planner": planner, "focus": focus, "route": route})
        parent_source_sha256 = state["best_source_sha256"]
        parent_source = state["best_source_text"]
        if decision.parent == "start":
            parent_source_sha256 = state["start_source_sha256"]
            source_path = start_source(base)
            parent_source = source_path.read_bytes().decode()
            if KernelBenchProviderSession._digest(parent_source) != parent_source_sha256:
                raise ValueError("selected start source SHA-256 differs from the frozen snapshot")

        def bind_parent(request):
            request["input"]["parent_source"] = parent_source
            return request

        planners = [planner]
        if config is not None and config.compare_planners:
            planners.append("P2" if planner == "P1" else "P1")
        plans = {}
        for role in planners:
            assignment = round_decision.model_copy(update={"planner": role})
            request = bind_parent(planner_request(contract, hardware, state, assignment, **feedback_options))

            def check_plan(value):
                if value.task != contract["task"] or value.planner != role:
                    raise ValueError("Planner task or role differs from the assignment")
                if value.route.route_id != route.route_id or value.route.family != route.family:
                    raise ValueError("Planner changed the bound route")

            plans[role] = session.call(role, request, Plan, check=check_plan)
        viable = [role for role, (result, _, _) in plans.items() if result.status == "propose"]
        if len(viable) == 2:
            request = _request("Supervisor",
                "Compare the two plans on this same task and route. Choose exactly one plan "
                "to implement. Name the more promising choice and explain why using the "
                "supplied measurements and plans. Do not create a third plan.",
                {"task": contract, "plans": [plans[role][0].model_dump() for role in viable],
                 "diagnostic_feedback": diagnostic_feedback(state)}, PlanSelection)
            _include_experiment_feedback(request, feedback_options.get("experiment_feedback"),
                                         contract["task"], state["best_source_sha256"])
            choice, _, _ = session.call("Supervisor", request, PlanSelection,
                                        artifact_role="SupervisorPlanChoice")
            planner = choice.planner
            experiment_record["plan_selection"] = choice.model_dump()
        elif viable:
            planner = viable[0]
        round_decision = round_decision.model_copy(update={"planner": planner})
        plan, pmeta, praw = plans[planner]
        repair_meta = None
        result = None
        failure = None
        candidate_source = None
        absolute_better = None
        relative_better = None
        if plan.status == "decline":
            outcome = "declined"
            coder = None; cmeta = None; craw = None
        else:
            coder, cmeta, craw = session.call(
                "Coder", bind_parent(coder_request(contract, hardware, state, round_decision, plan)),
                CoderOutput, check=lambda value: (_ for _ in ()).throw(ValueError("Coder task differs from contract"))
                if value.task != contract["task"] else None)
            if coder.status == "blocked":
                outcome = "coder_blocked"
            else:
                candidate_source = coder.source
                result, _ = _evaluate_candidate(
                    problem, args, base, evaluator, coder.source, coder.language,
                    state["round"] + 1, reserve_run, environment[1], attempt=0)
                failure = _failure_record(result)
                if result.get("status") != "passed" and _repairable_failure(failure):
                    repair_request = bind_parent(coder_repair_request(
                        contract, hardware, state, round_decision, plan, coder.source, failure))
                    repaired, repair_meta, _ = session.call(
                        "Coder", repair_request, CoderOutput, artifact_role="Coder.repair_01",
                        check=lambda value: (_ for _ in ()).throw(ValueError("Coder repair task differs from contract"))
                        if value.task != contract["task"] else None)
                    if repaired.status == "blocked":
                        outcome = "invalid_candidate"
                        failure = {**failure, "repair": "blocked"}
                    elif repaired.language != coder.language:
                        outcome = "invalid_candidate"
                        failure = {**failure, "repair": "language_changed"}
                    else:
                        candidate_source = repaired.source
                        result, _ = _evaluate_candidate(
                            problem, args, base, evaluator, repaired.source, repaired.language,
                            state["round"] + 1, reserve_run, environment[1], attempt=1)
                        failure = _failure_record(result)
                outcome = "confirmed_candidate" if result.get("status") == "passed" else "invalid_candidate"
                if outcome == "confirmed_candidate":
                    measured, reference, relative_speedup = _timing_values(result.get("timing", {}))
                    absolute_better = (
                        measured is not None and
                        (state.get("best_absolute_candidate_ns") is None or
                         measured < state.get("best_absolute_candidate_ns"))
                    )
                    relative_better = (
                        relative_speedup is not None and
                        (state.get("best_relative_speedup") is None or
                         relative_speedup > state.get("best_relative_speedup"))
                    )
                    if absolute_better:
                        state["best_candidate_ns"] = measured
                        state["best_absolute_candidate_ns"] = measured
                        state["best_absolute_source_sha256"] = result["candidate"]["source_sha256"]
                    if relative_better:
                        # The workflow parent follows the paired PyTorch-relative winner;
                        # absolute candidate latency remains tracked separately.
                        state["best_relative_speedup"] = relative_speedup
                        state["best_relative_candidate_ns"] = measured
                        state["best_relative_reference_ns"] = reference
                        state["best_relative_source_sha256"] = result["candidate"]["source_sha256"]
                        state["best_source_sha256"] = result["candidate"]["source_sha256"]
                        state["best_source_text"] = candidate_source
        if outcome == "confirmed_candidate":
            measured, reference, relative_speedup = _timing_values(result.get("timing", {}))
            previous_best = (state.get("performance_history", [])[-1].get("best_relative_speedup")
                             if state.get("performance_history") else start_speedup)
            if relative_speedup is not None and (previous_best is None or relative_speedup > previous_best):
                performance = "confirmed_improvement"
            elif relative_speedup is None and measured is not None:
                # Legacy or degraded evaluators may omit the reference; retain an
                # absolute-time fallback while marking the missing paired evidence.
                previous_absolute = (state.get("performance_history", [])[-1].get("best_absolute_candidate_ns")
                                     if state.get("performance_history") else start_candidate_ns)
                performance = ("confirmed_improvement" if previous_absolute is None or measured < previous_absolute
                               else "not_faster")
            else:
                performance = "measurement_failed" if measured is None else "not_faster"
        else:
            performance = outcome
        route_changed = route.route_id != state["route"].get("route_id")
        if performance == "confirmed_improvement":
            streak = 0
        elif route_changed:
            streak = 1
        else:
            streak = int(state.get("no_improvement_streak", 0)) + 1
        state["route"] = route.model_dump()
        state["no_improvement_streak"] = streak
        state["must_switch_route"] = streak >= 2
        state["performance_history"].append({
            "round": state["round"] + 1, "route_id": route.route_id,
            "outcome": outcome, "performance": performance,
            "candidate_median_ns": result.get("timing", {}).get("candidate_median_ns") if result else None,
            "reference_median_ns": result.get("timing", {}).get("reference_median_ns") if result else None,
            "relative_speedup": _timing_values(result.get("timing", {}))[2] if result else None,
            "best_relative_speedup": state.get("best_relative_speedup"),
            "best_relative_candidate_ns": state.get("best_relative_candidate_ns"),
            "best_absolute_candidate_ns": state.get("best_absolute_candidate_ns"),
            "absolute_better": absolute_better,
            "relative_better": relative_better,
            "route_changed": route_changed, "no_improvement_streak": streak,
        })
        if outcome == "confirmed_candidate":
            round_diagnostic = _diagnostic_record(
                result, parent_source_sha256=parent_source_sha256)
        else:
            round_diagnostic = {
                "parent_source_sha256": parent_source_sha256,
                "candidate_source_sha256": None,
                "perf": {"status": "unknown", "reason": f"round outcome: {outcome}"},
                "comparison": {"status": "unknown", "reason": "no evaluated candidate"},
                "failure": failure,
            }
        state["diagnostics"]["recent"].append(round_diagnostic)
        state["history"].append({"round": state["round"] + 1,
                                 **experiment_record,
                                 "supervisor": round_decision.model_dump(), "planner": plan.model_dump(),
                                 "outcome": outcome, "performance": performance,
                                 "route_control": {"route_changed": route_changed,
                                                    "no_improvement_streak": streak,
                                                    "must_switch_route": state["must_switch_route"]},
                                 "diagnostic": round_diagnostic,
                                 "calls": {"Supervisor": dmeta, "P3": route_meta, "SupervisorDispatch": dispatch_meta,
                                           "Planner": pmeta, "Coder": cmeta,
                                           "CoderRepair": repair_meta,
                                           "ProviderSession": session.summary()}})
        state["round"] += 1
        (base / "loop/state.json").write_text(json.dumps(state, indent=2) + "\n")
    (base / "loop/report.md").write_text(json.dumps(state, indent=2) + "\n")
    return base
