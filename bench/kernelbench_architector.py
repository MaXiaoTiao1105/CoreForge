"""Generic Architector boundary for every frozen KernelBench L1 task.

This module owns the model-facing start request and hands one validated source to
the typed KernelBench evaluator. It deliberately has no algorithm allow-list: the
model describes the route, while the evaluator checks the ABI and measurements.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

import kernelbench_cpu
import kernelbench_tasks as tasks
import opening_book
import role_context
import run_gemm as harness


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
"""


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    family: str = Field(min_length=1)
    route_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    applicability: str = Field(min_length=1)


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["propose", "blocked"]
    task: str = Field(min_length=1)
    language: Literal["c", "cpp"]
    algorithm: Optional[Route] = None
    source: Optional[str] = None
    workspace_bytes: int = Field(ge=0)
    reason: str = Field(min_length=1)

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
            memory_limit_bytes=None, cores=None, opening_book_enabled=False):
    contract = tasks.contract(problem)
    task, _, compiler, flags, _, context = environment
    payload = {
        "task": contract,
        "hardware": _hardware(environment),
        "interface": {"header": "bench/kernelbench_abi.h",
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
    }
    # The book is intentionally injected only for Architector cold starts.
    # P3 remains an independent open route selector in later rounds.
    if opening_book_enabled:
        prior = opening_book.prior_for(contract, _hardware(environment))
        if prior is not None:
            payload["advisory_route_prior"] = prior
    return role_context.fit_budget({"role": "Architector", "system": SYSTEM,
                                    "input": payload,
                                    "output_schema": Output.model_json_schema()}, 6000)


def validate(value, problem: int) -> Output:
    output = Output.model_validate(json.loads(value) if isinstance(value, str) else value)
    expected = f"KERNELBENCH_L1_{problem:03d}"
    if output.task != expected:
        raise ValueError(f"Architector task mismatch: expected {expected}, got {output.task}")
    return output


def construct(problem: int, environment, provider, args, reserve_run, evaluator=None):
    """Call Architector once, validate its source, and hand it to the evaluator.

    Provider failures are preserved in the run directory. The evaluator alone decides
    whether the source becomes a valid frozen start; no model text can force admission.
    """
    request_value = request(problem, environment,
                            evaluation_seconds=args.evaluation_seconds,
                            memory_limit_bytes=args.memory_limit_mib * 2**20,
                            cores=args.cores,
                            opening_book_enabled=getattr(args, "opening_book", False))
    with tempfile.TemporaryDirectory(prefix="coreforge-kb-architector-") as directory:
        response = provider(request_value)
        raw = response.output if isinstance(response, role_context.ProviderResult) else response
        metadata = response.metadata if isinstance(response, role_context.ProviderResult) else {"mode": "mock", "usage": None}
        output = validate(raw, problem)
        if output.status == "blocked":
            raise ValueError(f"Architector blocked KERNELBENCH_L1_{problem:03d}: {output.reason}")
        source = Path(directory) / ("candidate.cpp" if output.language == "cpp" else "candidate.c")
        source.write_text(output.source)
        kernelbench_cpu.kernelbench_tasks = tasks
        if evaluator is None:
            base = kernelbench_cpu.execute(args, environment[1], reserve_run, candidate_override=source)
        else:
            base = evaluator.start(problem, args, reserve_run, output.source, output.language)
    construction = {
        "role": "Architector", "problem": problem, "task": output.task,
        "algorithm": output.algorithm.model_dump(), "workspace_bytes": output.workspace_bytes,
        "source_sha256": tasks.digest(base / "start/candidate" / ("candidate.cpp" if output.language == "cpp" else "candidate.c")),
        "request": request_value, "response_metadata": metadata,
        "search_rounds_consumed": 0,
        "opening_book": {
            "enabled": bool(getattr(args, "opening_book", False)),
            "catalog_id": request_value.get("input", {}).get("advisory_route_prior", {}).get("catalog_id"),
            "family": request_value.get("input", {}).get("advisory_route_prior", {}).get("family"),
        },
    }
    (base / "start" / "Architector.request.json").write_text(json.dumps(request_value, indent=2) + "\n")
    (base / "start" / "Architector.response.json").write_text(
        json.dumps({"output": raw, "metadata": metadata}, indent=2) + "\n")
    (base / "start" / "construction.json").write_text(json.dumps(construction, indent=2) + "\n")
    admission = json.loads((base / "admission" / "state.json").read_text())
    admission["start_construction"] = construction
    admission["initial_algorithm_route"] = output.algorithm.model_dump()
    (base / "admission" / "state.json").write_text(json.dumps(admission, indent=2) + "\n")
    return base
