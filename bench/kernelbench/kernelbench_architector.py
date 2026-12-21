"""Generic Architector boundary for every frozen KernelBench L1 task.

This module owns the model-facing start request and hands one validated source to
the typed KernelBench evaluator. It deliberately has no algorithm allow-list: the
model describes the route, while the evaluator checks the ABI and measurements.
"""
from __future__ import annotations

from copy import deepcopy
import json
import hashlib
from pathlib import Path
import tempfile
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bench.kernelbench import kernelbench_cpu
from bench.kernelbench import kernelbench_tasks as tasks
from bench.kernelbench import opening_book
from bench.kernelbench import topo_xray
from bench.workflow import role_context
from bench.harness import run_gemm as harness


SYSTEM = """You are Architector, constructing the first CPU kernel for one frozen
KernelBench L1 task. You have no parent source. Use the exact task contract, original
input distribution, model state, PyTorch CPU reference evidence, and target hardware.
Choose an appropriate algorithm and implementation organization yourself; no algorithm
menu or route allow-list is provided. Explain the route, access pattern, scratch space,
and numerical risks. Aim to approach or exceed the PyTorch CPU reference, but that is
not an admission threshold. Emit one complete C11 or C++17 candidate for the supplied
typed ABI. Handwrite the operator and math; no BLAS, oneDNN, ACL, PyTorch/ATen,
dynamic loading or external execution. Preserve every input, parameter, buffer, output,
dtype, shape, tolerance and state update. Return blocked with a reason when the task
or hardware cannot be implemented within the supplied resource budget. A repair must
keep the same task and may change the route only when it explains the replacement.
"""

SYSTEM += """
If an advisory_route_prior is supplied, use it as evidence about similar
workloads and hardware only. It is not a route allow-list: preserve the option
to propose a directory-outside route and explain why. A high entry cost means
the first slow or failed implementation receives limited grace before the
route is judged; Harness timing and correctness remain authoritative.

If a prior route contains verification_obligations, treat every obligation as a
preflight checklist for the candidate and for any repair. Before returning the
source, state how the implementation satisfies the obligations, especially
tile/panel base offsets, tails, reduction precision, and online rescaling. Do
not infer an index or numerical invariant from the route name or summary.
These obligations guide implementation and do not restrict directory-outside
routes.

SVE ACLE vector types such as svfloat32_t are sizeless types and cannot be
array elements, struct members, or dynamically allocated arrays in standard
AArch64 GCC. Never emit declarations such as svfloat32_t acc[N]. Use separate
named accumulators, scalar arrays of ordinary float values, or a scalar fallback;
keep every vector value in a standalone variable. The candidate must compile
with the supplied compiler before it can be accepted.
"""


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    family: str = Field(min_length=1)
    route_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    applicability: str = Field(min_length=1)


class ExecutionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    active_threads: int
    numa_placement: Literal["local", "interleave", "auto"]
    schedule_hint: Literal["static", "guided", "dynamic", "custom"]


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["propose", "blocked"]
    task: str = Field(min_length=1)
    language: Literal["c", "cpp"]
    algorithm: Optional[Route] = None
    source: Optional[str] = None
    workspace_bytes: int = Field(ge=0)
    reason: str = Field(min_length=1)
    execution_policy: Optional[ExecutionPolicy] = None

    @model_validator(mode="after")
    def coherent(self):
        if self.status == "propose" and (not self.source or self.algorithm is None):
            raise ValueError("a proposal requires source and algorithm")
        if self.status == "blocked" and (self.source is not None or self.algorithm is not None):
            raise ValueError("blocked output cannot carry a candidate")
        return self


def _hardware(environment, role="Architector"):
    task, profile, compiler, flags, _, context = environment
    coder = role_context.hw_probe.role_view(profile["profile"], "Coder", threads=1,
                                             available_cpus=context["cpus"])
    memory = role_context.hw_probe.role_view(profile["profile"], "P3", threads=1,
                                             available_cpus=context["cpus"])
    coder["role"] = role
    coder["memory"] = memory["memory"]
    coder["toolchain"] = {"compiler": compiler, "fixed_flags": flags,
                           "language": "c++17"}
    return coder


def environment(problem, profile_path, cores):
    profile = kernelbench_cpu.profile(profile_path, cores)
    compiler, flags = harness.compiler_for(profile, "cpp")
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    raw = profile["profile"]
    context = {"target": raw["target"], "profile_id": raw["profile_id"],
               "cpus": sorted(harness.parse_cores(cores)), "flags": flags}
    return (tasks.contract(problem), profile, compiler, flags, torch, context)


def remote_environment(problem, profile_path, cores):
    """Build model context from a measured ARM profile on a coordinator host."""
    profile = harness.load_profile(Path(profile_path).resolve())
    raw = profile.get("profile", {})
    if profile.get("status") != "loaded" or raw.get("target") != "armv8_sve_codex":
        raise ValueError("a measured armv8_sve_codex hardware profile is required")
    compiler, flags = harness.compiler_for(profile, "cpp")
    context = {"target": raw["target"], "profile_id": raw["profile_id"],
               "cpus": sorted(harness.parse_cores(cores)), "flags": flags}
    return (tasks.contract(problem), profile, compiler, flags, None, context)


def request(problem: int, environment, *, baseline=None, evaluation_seconds=None,
            memory_limit_bytes=None, cores=None, opening_book_enabled=False, topo_mode="off",
            execution_tiers=None, topology_anchor=None, topo_xray_data=None):
    contract = tasks.contract(problem)
    task, _, compiler, flags, _, context = environment
    payload = {
        "task": contract,
        "hardware": _hardware(environment),
        "interface": {"header": tasks.ABI_PATH,
                       "header_delivery": "Harness force-includes this ABI header; do not include it in candidate source.",
                       "entry": "coreforge_kernel",
                       "compiler": compiler, "flags": flags,
                       "language_options": ["c11", "c++17"]},
        "reference": {"backend": "official CPU Model/get_inputs",
                      "tolerance": contract["tolerance"],
                      "timing": "same native driver; output allocation and scratch included",
                      "baseline": baseline},
        "budget": {"evaluation_seconds": evaluation_seconds,
                    "memory_limit_bytes": memory_limit_bytes,
                    "cores": cores, "threads": 1},
        "algorithm_policy": "open description; no finite route enumeration",
        "candidate_policy": contract["implementation_policy"],
        "candidate_constraints": harness.candidate_policy.model_contract(),
    }
    # The book is intentionally injected only for Architector cold starts.
    # P3 remains an independent open route selector in later rounds.
    if opening_book_enabled:
        prior = opening_book.prior_for(contract, _hardware(environment))
        if prior is not None:
            payload["advisory_route_prior"] = prior
    output_schema = Output.model_json_schema()
    output_schema["properties"]["task"]["enum"] = [contract["task"]]
    if topo_mode == "full":
        policy_obj = {
            "type": "object", "additionalProperties": False,
            "properties": {"active_threads": {"type": "integer", "enum": execution_tiers or []},
                           "numa_placement": {"type": "string", "enum": ["local", "interleave", "auto"]},
                           "schedule_hint": {"type": "string", "enum": ["static", "guided", "dynamic", "custom"]}},
            "required": ["active_threads", "numa_placement", "schedule_hint"]}
        output_schema["properties"]["execution_policy"] = {"anyOf": [policy_obj, {"type": "null"}]}
    else:
        output_schema.get("properties", {}).pop("execution_policy", None)
        output_schema.get("$defs", {}).pop("ExecutionPolicy", None)
    system = SYSTEM
    if topo_mode in {"anchor_only", "diag_only", "full"}:
        payload["topology_anchor"] = topology_anchor
    if topo_mode in {"diag_only", "full"} and topo_xray_data is not None:
        payload["diagnostic_feedback"] = {"topo_xray": topo_xray_data}
    if topo_mode != "off":
        system += "\nOpenMP is permitted, including #include <omp.h> and OpenMP pragmas. External optimized libraries remain forbidden."
        payload["topo_mode"] = topo_mode
        payload["candidate_constraints"]["allowed_system_headers"] = sorted(
            set(payload["candidate_constraints"].get("allowed_system_headers", [])) | {"omp.h"})
    if topo_mode == "full":
        payload["execution_policy_required"] = True
    return role_context.fit_budget({"role": "Architector", "system": system,
                                    "input": payload,
                                    "output_schema": output_schema}, 6000)


def validate(value, problem: int) -> Output:
    output = Output.model_validate(json.loads(value) if isinstance(value, str) else value)
    expected = f"KERNELBENCH_L1_{problem:03d}"
    if output.task != expected:
        raise ValueError(f"Architector task mismatch: expected {expected}, got {output.task}")
    return output


def recommended_start_budget(contract, requested_seconds, requested_timeout):
    """Scale start budgets for original-size tasks without resizing workloads."""
    if requested_seconds is None or requested_seconds <= 0:
        raise ValueError("positive start evaluation seconds required")
    resources = contract.get("resources", {})
    payload = float(resources.get("single_case_tensor_payload_bytes", 0))
    gib = payload / 2**30
    if gib >= 6:
        minimum_total, minimum_command = 900.0, 90.0
    elif gib >= 1.5:
        minimum_total, minimum_command = 600.0, 60.0
    elif gib >= .5:
        minimum_total, minimum_command = 300.0, 45.0
    else:
        minimum_total, minimum_command = 180.0, 30.0
    return {"total_seconds": max(float(requested_seconds), minimum_total),
            "command_seconds": max(float(requested_timeout), minimum_command),
            "payload_gib": gib, "adaptive": True}


def _repairable_start_failure(failure):
    stage = str(failure.get("stage", "unknown"))
    return stage in {"response", "compile", "abi", "correctness", "runtime", "timeout", "candidate"}


def _failure(exc):
    stage = getattr(exc, "stage", None) or type(exc).__name__
    return {"stage": str(stage), "reason": str(exc)[:4000]}


def _repair_request(base_request, failure, attempt, failed_output, raw=None):
    request = deepcopy(base_request)
    request["system"] += """
This is a bounded Architector start repair. The previous response or candidate
failed before a valid frozen start. Preserve the exact task identifier (without
appending any explanation),
typed ABI, shapes, dtypes, tolerance and state semantics. Repair the concrete
failure below; you may change the implementation organization or route only
when needed to make this start valid. Return one complete candidate.
If the compiler reports that an SVE type is sizeless or cannot be an array
element, remove every array/struct/container of svfloat32_t or another SVE
vector type. Use standalone named vector variables or an ordinary scalar
array/fallback; do not repeat the invalid declaration in the repair.
"""
    request["input"] = deepcopy(request["input"])
    request["input"]["start_repair"] = {"attempt": attempt, "failure": failure,
                                         "rule": "one repair only; do not resize or omit the original workload"}
    if failed_output is None:
        request["input"]["start_repair"]["failed_response"] = raw
    else:
        request["input"]["start_repair"].update({"failed_source": failed_output.source,
                                         "source_sha256": hashlib.sha256(failed_output.source.encode()).hexdigest(),
                                         "language": failed_output.language,
                                         "algorithm": failed_output.algorithm.model_dump()})
    request["output_schema"]["properties"]["task"]["enum"] = [request["input"]["task"]["task"]]
    return role_context.fit_budget(request, 6000)


def construct(problem: int, environment, provider, args, reserve_run, evaluator=None):
    """Construct a start with one bounded repair opportunity.

    Provider failures, candidate failures and repair attempts are preserved. Reference,
    driver, resource and total-budget failures are not handed to the repair model.
    """
    contract = tasks.contract(problem)
    budget = recommended_start_budget(contract, args.evaluation_seconds,
                                      getattr(args, "timeout", 8.0))
    effective_args = deepcopy(args)
    effective_args.evaluation_seconds = budget["total_seconds"]
    effective_args.timeout = budget["command_seconds"]
    request_value = request(problem, environment,
                            evaluation_seconds=effective_args.evaluation_seconds,
                            memory_limit_bytes=effective_args.memory_limit_mib * 2**20,
                            cores=effective_args.cores,
                            opening_book_enabled=getattr(args, "opening_book", False),
                            topo_mode=getattr(args, "topo_mode", "off"),
                            execution_tiers=topo_xray.allowed_thread_tiers(getattr(args, "cores", "")),
                            topology_anchor=topo_xray.topology_anchor(
                                environment[1], sorted(harness.parse_cores(args.cores)),
                                ceilings=None))
    # Reserve a durable journal before the provider is called. Evaluation creates
    # its normal start/admission/loop below this first run; a repair gets a new run.
    journal_base = reserve_run(getattr(args, "runs_root", tasks.ROOT / "runs"), contract["task"])
    journal = journal_base / "architector_attempts"
    journal.mkdir()
    reserved_first = False
    attempts = []
    current_request = request_value
    with tempfile.TemporaryDirectory(prefix="coreforge-kb-architector-") as directory:
        for attempt in (1, 2):
            captured = {}
            output = None
            raw = None
            response_received = False
            attempt_dir = journal / f"attempt_{attempt:02d}"
            attempt_dir.mkdir()
            (attempt_dir / "request.json").write_text(json.dumps(current_request, indent=2) + "\n")
            try:
                response = provider(current_request)
                response_received = True
                raw = response.output if isinstance(response, role_context.ProviderResult) else response
                metadata = response.metadata if isinstance(response, role_context.ProviderResult) else {"mode": "mock", "usage": None}
                (attempt_dir / "response.json").write_text(json.dumps(
                    {"output": raw, "metadata": metadata}, indent=2) + "\n")
                try:
                    output = validate(raw, problem)
                except (ValueError, TypeError) as exc:
                    raise harness.StageError("response", str(exc)) from exc
                if output.execution_policy is not None:
                    resolved_policy = topo_xray.resolve_execution_policy(
                        output.execution_policy.model_dump(),
                        sorted(harness.parse_cores(effective_args.cores)),
                        hardware=environment[1])
                    eval_args = deepcopy(effective_args)
                    eval_args.threads = resolved_policy["active_threads"]
                    eval_args.cores = ",".join(str(core.get("cpu", core)) if isinstance(core, dict) else str(core)
                                                for core in resolved_policy["active_cores"])
                    eval_args.numa_placement = resolved_policy["numa_placement"]
                else:
                    resolved_policy = None
                if output.status == "blocked":
                    raise ValueError(f"Architector blocked KERNELBENCH_L1_{problem:03d}: {output.reason}")
                source = Path(directory) / ("candidate.cpp" if output.language == "cpp" else "candidate.c")
                source.write_text(output.source)
                (attempt_dir / source.name).write_text(output.source)
                kernelbench_cpu.kernelbench_tasks = tasks

                def reserve_attempt(root, name):
                    nonlocal reserved_first
                    path = reserve_run(root, name) if reserved_first else journal_base
                    reserved_first = True
                    captured["base"] = path
                    return path

                if evaluator is None:
                    base = kernelbench_cpu.execute(eval_args if output.execution_policy is not None else effective_args,
                                                   environment[1], reserve_attempt,
                                                   candidate_override=source, allow_slow_candidate=True)
                else:
                    base = evaluator.start(problem, eval_args if output.execution_policy is not None else effective_args, reserve_attempt,
                                           output.source, output.language)
                attempts.append({"attempt": attempt, "status": "passed",
                                 "run_dir": str(base), "algorithm": output.algorithm.model_dump(),
                                 "execution_policy": resolved_policy})
                (journal / "state.json").write_text(json.dumps(attempts, indent=2) + "\n")
                break
            except Exception as exc:
                failure = _failure(exc)
                attempt_row = {"attempt": attempt, "status": "failed", "failure": failure}
                (attempt_dir / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
                if captured.get("base"):
                    failed_base = Path(captured["base"])
                    attempt_row["run_dir"] = str(failed_base)

                attempts.append(attempt_row)
                (journal / "state.json").write_text(json.dumps(attempts, indent=2) + "\n")
                if attempt == 2 or not response_received or not _repairable_start_failure(failure):
                    raise
                current_request = _repair_request(request_value, failure, attempt, output, raw)
        else:
            raise RuntimeError("start attempt loop exhausted")
    construction = {
        "role": "Architector", "problem": problem, "task": output.task,
        "algorithm": output.algorithm.model_dump(), "workspace_bytes": output.workspace_bytes,
        "execution_policy": resolved_policy,
        "source_sha256": tasks.digest(base / "start/candidate" / ("candidate.cpp" if output.language == "cpp" else "candidate.c")),
        "request": current_request, "response_metadata": metadata,
        "search_rounds_consumed": 0,
        "start_budget": budget,
        "start_attempts": attempts,
        "attempt_journal": str(journal),
        "opening_book": {
            "enabled": bool(getattr(args, "opening_book", False)),
            "catalog_id": request_value.get("input", {}).get("advisory_route_prior", {}).get("catalog_id"),
            "family": request_value.get("input", {}).get("advisory_route_prior", {}).get("family"),
        },
    }
    (base / "start" / "Architector.request.json").write_text(json.dumps(current_request, indent=2) + "\n")
    (base / "start" / "Architector.response.json").write_text(
        json.dumps({"output": raw, "metadata": metadata}, indent=2) + "\n")
    (base / "start" / "construction.json").write_text(json.dumps(construction, indent=2) + "\n")
    admission = json.loads((base / "admission" / "state.json").read_text())
    admission["start_construction"] = construction
    admission["initial_algorithm_route"] = output.algorithm.model_dump()
    (base / "admission" / "state.json").write_text(json.dumps(admission, indent=2) + "\n")
    return base
