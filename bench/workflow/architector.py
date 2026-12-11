"""Construct a measured ROW_SCALE_01 start before entering the search loop.

No provider is constructed here. Callers supply a provider explicitly; tests supply
mock providers/evaluators and never claim a real kernel was generated or verified.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import resource
import shutil
import statistics
import tempfile
import time
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator
from bench.harness import accept
from bench.workflow import algorithm_routes
from bench.harness import operator_preflight
from bench.harness.diagnostics import compact_error
from bench.workflow import role_context

harness = accept.harness

SYSTEM = """You are Architector, constructing the first CPU kernel without parent source.
Use the exact task semantics, workload, numerical tolerance, measured target hardware
and PyTorch CPU reference performance. Independently choose a suitable algorithm and
computational organization, then implement one complete C++17 source. Explain why
the design suits this workload, including access patterns, scratch space and numerical
risks. No algorithm menu is supplied. Aim to approach or exceed PyTorch CPU and avoid
an unnecessarily slow starting implementation; beating PyTorch is not an admission
requirement. Export the exact ABI with extern "C". Hand-write the kernel and vector
math; no external optimized libraries, PyTorch calls, dynamic loading or execution.
Standard memory utilities, scalar math and confirmed target intrinsics are allowed.
Do not change inputs, reference, tolerance, compiler flags, thread count or timing.
All packing, scratch and conversion costs are inside the kernel call. Output a single
source and design, or blocked with a reason. A repair must preserve the chosen route.
"""


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["propose", "blocked"]
    language: Literal["cpp"]
    algorithm: Optional[algorithm_routes.Selection] = None
    source: Optional[str] = None
    workspace_bytes: int = Field(ge=0)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def coherent(self):
        if not self.reason.strip():
            raise ValueError("empty design reason")
        if self.status == "propose" and (not self.source or not self.source.strip() or self.algorithm is None):
            raise ValueError("a proposal needs one source and algorithm")
        if self.status == "blocked" and (self.source is not None or self.algorithm is not None):
            raise ValueError("blocked output must not carry a candidate")
        return self


class Budget:
    """A wall-clock allowance for evaluator phases; model latency is separate."""
    def __init__(self, total_seconds, command_seconds, slowdown=50., floor_seconds=.25, overhead_seconds=2.):
        values = (total_seconds, command_seconds, slowdown, floor_seconds, overhead_seconds)
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("evaluation budget values must be positive and finite")
        self.total = total_seconds
        self.command = command_seconds
        self.slowdown, self.floor, self.overhead = slowdown, floor_seconds, overhead_seconds
        self.spent = 0.
        self.started = None
        self.reference_ns = self.candidate_ns = None

    @contextmanager
    def phase(self):
        self.started = time.monotonic()
        try:
            self.timeout("compile")
            yield
            self.timeout("compile")
        finally:
            self.spent += time.monotonic() - self.started
            self.started = None

    def timeout(self, stage):
        remaining = self.total - self.spent - (time.monotonic() - self.started if self.started else 0)
        if remaining <= 0:
            raise harness.StageError("evaluation_budget", "total evaluation time budget exhausted")
        bound = self.command
        if self.reference_ns and stage not in ("compile", "abi", "symbol", "driver_compile"):
            execution = max(self.floor, self.slowdown * self.reference_ns / 1e9)
            if stage.endswith("timing") and self.candidate_ns:
                execution = max(execution, 4 * harness.candidate_bench.MEASURE_TARGET_SEC + 3 * self.candidate_ns / 1e9)
            bound = min(bound, self.overhead + execution)
        return min(bound, remaining)

    def record(self):
        return dict(total_seconds=self.total, command_seconds=self.command, slowdown_allowance=self.slowdown,
                    execution_floor_seconds=self.floor, process_overhead_seconds=self.overhead,
                    reference_ns=self.reference_ns, candidate_probe_ns=self.candidate_ns,
                    evaluator_seconds=self.spent)


def request(environment, baseline, budget, memory_bytes, error=None, previous=None):
    task, profile, _, flags, _, context = environment
    hardware = role_context.hw_probe.role_view(profile["profile"], "Coder", threads=1, available_cpus=context["cpus"])
    hardware["role"] = "Architector"
    hardware["memory"] = role_context.hw_probe.role_view(
        profile["profile"], "P3", threads=1, available_cpus=context["cpus"])["memory"]
    hardware["toolchain"] = {"fixed_flags": flags, "language": "c++17",
                              "compiler": environment[2]}
    payload = dict(task=role_context.task_view(task), hardware=hardware,
                   candidate_constraints=harness.candidate_policy.model_contract(),
                   interface=dict(entry=task.KERNEL_ENTRY, prototype=task.PROTOTYPE),
                   pytorch_cpu=baseline, evaluation_budget=budget.record(), memory_limit_bytes=memory_bytes)
    if error is not None:
        payload["repair"] = dict(failure=error, source=previous.source,
                                 fixed_algorithm_route=previous.algorithm.model_dump())
    payload["acle_intrinsics"] = role_context.acle_knowledge.role_view("Coder")
    payload["source_identity"] = {"commit": task.UPSTREAM_COMMIT, **task.UPSTREAM}
    payload["input_distribution"] = "Official CPU torch.rand: contiguous float32 U[0,1); no model parameters."
    return role_context.fit_budget(dict(role="Architector", system=SYSTEM, input=payload,
                                       output_schema=Output.model_json_schema()), 6000)


class NativeEvaluator:
    """Use existing preflight, full correctness and native measurement machinery."""
    def __init__(self, environment, cores, directory, budget, memory_bytes):
        self.environment, self.cores = environment, cores
        self.directory, self.budget = Path(directory), budget
        self.memory_bytes = memory_bytes

    def baseline(self):
        task, profile, _, _, torch, _ = self.environment
        with self.budget.phase():
            required_disk = task.RESOURCES["six_case_input_serialization_scenario_bytes"] + 6 * task.RESOURCES["output_bytes"]
            if shutil.disk_usage(self.directory).free < required_disk:
                raise harness.StageError("baseline_resource", "insufficient temporary disk for full evaluation")
            self.binary = harness.build_native_driver(self.directory, profile, torch, task, timeout=self.budget.timeout("driver_compile"))
            data = self.directory / "baseline_data"
            data.mkdir()
            variant = task.VARIANTS[0]
            inputs = task.make_case(harness.TIMING_SEED)
            reference = task.get_reference(inputs, variant)
            for name, value in inputs.items():
                value.tofile(data / f"{name}.bin")
            specs = harness.output_specs(task, inputs, reference)[1]
            samples = []
            for _ in range(3):
                stdout = harness.native_run(self.binary, "pytorch", "sample", data, data, variant,
                    Path("unused"), self.cores, self.budget.timeout("baseline_timing"), "baseline_timing", task)
                harness.check_outputs(task, data, reference, specs, stage="baseline_correctness", variant=variant)
                samples.append(harness.parse_sample(stdout, stage="baseline_timing")[0])
            self.data, self.reference, self.specs = data, reference, specs
            self.budget.reference_ns = statistics.median(samples)
            return dict(median_ns=self.budget.reference_ns, samples_ns=samples, threads=1,
                        input_cpu_seed=harness.TIMING_SEED, entry=task.BASELINE_ENTRY, timing_scope="native full call including output allocation/release")

    def preflight(self, source, directory):
        with self.budget.phase():
            return operator_preflight.check(source.read_text(), self.environment, directory,
                                             self.budget.timeout("smoke"), timeout_for=self.budget.timeout)

    def measure(self, source, directory):
        task, _, compiler, flags, torch, _ = self.environment
        directory.mkdir()
        try:
            with self.budget.phase():
                # A single full-size probe precedes adaptive repeated measurement.
                library = directory / "probe.so"
                built = harness.run_process([compiler, *harness.candidate_flags(flags), str(source), "-o", str(library), "-lm"],
                    timeout=self.budget.timeout("compile"), stage="compile")
                (directory / "compile.stderr.log").write_text(built.stderr)
                (directory / "compile.stdout.log").write_text(built.stdout)
                if built.returncode:
                    raise harness.StageError("compile", compact_error(built.stderr or built.stdout))
                harness.check_candidate_symbols(library, self.budget.timeout("compile"))
                stdout = harness.native_run(self.binary, "candidate", "probe", self.data, self.data, task.SHAPES,
                    library, self.cores, self.budget.timeout("runtime"), "runtime", task)
                harness.check_outputs(task, self.data, self.reference, self.specs, stage="correctness", variant=task.SHAPES)
                self.budget.candidate_ns = harness.parse_sample(stdout)[0]
                return harness.evaluate_variant(task, task.SHAPES, 0, work_dir=directory,
                    candidate=source, compiler=compiler, flags=flags, cores=self.cores,
                    timeout=self.budget.command, torch=torch, native_binary=self.binary,
                    collect_perf=False, timeout_for=self.budget.timeout)
        finally:
            for pattern in ("*.bin", "*.so"):
                for file in directory.rglob(pattern):
                    file.unlink()


def construct(base, environment, provider, evaluator, budget, memory_bytes):
    """Freeze once after preflight and complete/fresh measurement; never retry a run."""
    task, profile, _, flags, _, context = environment
    if task.TASK_NAME != "ROW_SCALE_01":
        raise ValueError("Architector pilot supports ROW_SCALE_01 only")
    if type(memory_bytes) is not int or memory_bytes <= 0:
        raise ValueError("positive memory byte limit required")
    # Include six unshared cases plus evaluator/driver copies; workspace is added per proposal.
    payload_bytes = task.RESOURCES["single_case_tensor_payload_bytes"]
    envelope = 8 * payload_bytes
    if envelope > memory_bytes:
        raise ValueError("reference/evaluator resource scenario exceeds memory limit")
    base = Path(base)
    start = base / "start"
    start.mkdir(parents=True, exist_ok=False)
    if (base / "admission").exists():
        raise ValueError("existing admission cannot be replaced")
    calls, attempts = [], []
    previous = error = None
    preflight_repair = full_repair = False
    outcome = "failed"
    terminal_failure = None
    try:
        baseline = evaluator.baseline()
        for attempt in range(1, 4):
            folder = start / f"attempt_{attempt:02d}"
            folder.mkdir()
            req = request(environment, baseline, budget, memory_bytes, error, previous)
            accept.atomic_write(folder / "Architector.request.json", json.dumps(req, indent=2))
            call = dict(attempt=attempt, role="Architector", phase="start", status="pending")
            calls.append(call)
            then = time.monotonic()
            try:
                response = provider(req)
                output = response.output if isinstance(response, role_context.ProviderResult) else response
                metadata = response.metadata if isinstance(response, role_context.ProviderResult) else {"mode": "unknown", "usage": None}
                accept.atomic_write(folder / "Architector.response.json", json.dumps(dict(output=output, metadata=metadata), indent=2))
                call.update(status="returned", metadata=metadata)
                proposal = Output.model_validate(json.loads(output) if isinstance(output, str) else output)
            except Exception as exc:
                call.update(status="failed", reason=f"{type(exc).__name__}: {str(exc)[:500]}")
                raise
            finally:
                call["seconds"] = time.monotonic() - then
            if proposal.status == "blocked":
                outcome = "blocked"
                break
            algorithm = algorithm_routes.validate(task, proposal.algorithm)
            if previous and (proposal.algorithm.family, proposal.algorithm.route_id) != (previous.algorithm.family, previous.algorithm.route_id):
                raise ValueError("a repair cannot change the chosen algorithm route")
            source = folder / "candidate.cpp"
            source.write_text(proposal.source)
            attempts.append(dict(attempt=attempt, source_sha256=accept.digest(source), algorithm=algorithm))
            failure = None
            phase = "preflight"
            try:
                if envelope + proposal.workspace_bytes > memory_bytes:
                    raise harness.StageError("resource", "declared workspace exceeds memory allowance")
                failure = evaluator.preflight(source, folder / "preflight")
                if failure is None:
                    phase = "full"
                    measured = evaluator.measure(source, folder / "evaluation")
                    if not accept.valid_result(measured, task.SHAPES, 0, context["flags"], task):
                        raise harness.StageError("measurement", "incomplete or invalid candidate measurement")
                    run = dict(record_type="run", task=task.TASK_NAME, candidate=f"Architector_{attempt:02d}",
                        tolerance=task.TOLERANCE, threads=1, target=context["target"], profile_id=context["profile_id"],
                        cores=evaluator.cores, evaluation_context=context,
                        source=dict(path=str(source.relative_to(start)), sha256=accept.digest(source)))
                    pending = base / ".admission_pending"
                    pending.mkdir(exist_ok=False)
                    initial = dict(schema_version=1, task=task.TASK_NAME, context=context, hardware_profile=profile["profile"],
                                   workloads={}, versions={}, history=[])
                    try:
                        updated = accept.admit(initial, run, {task.SHAPES["label"]: measured}, source, pending, task,
                            lambda cid, variant, index: evaluator.measure(source, folder / "revalidation"))
                    except accept.AdmissionError as exc:
                        pending.rename(folder / "failed_admission")
                        raise harness.StageError("revalidation", str(exc)) from exc
                    except harness.StageError:
                        pending.rename(folder / "failed_admission")
                        raise
                    updated["initial_algorithm_route"] = algorithm
                    updated["start_construction"] = dict(role="Architector", calls=deepcopy(calls),
                        source_sha256=accept.digest(source), algorithm=algorithm, evaluation_budget=budget.record())
                    accept.save(pending, updated)
                    pending.rename(base / "admission")
                    accept.atomic_write(start / "results.jsonl", json.dumps(run) + "\n" + json.dumps(
                        dict(measured, record_type="variant", run=task.TASK_NAME, candidate=run["candidate"])) + "\n")
                    # Marker is last: absence means no completed start, even after a crash.
                    accept.atomic_write(start / "frozen.json", json.dumps(dict(source_sha256=accept.digest(source),
                        algorithm=algorithm, context=context, admission_sha256=accept.digest(base / "admission/state.json")), indent=2))
                    outcome = "frozen"
                    return updated
            except harness.StageError as exc:
                failure = dict(stage=exc.stage, reason=exc.reason, source_sha256=accept.digest(source))
            if failure is None:
                raise ValueError("candidate evaluation returned no result")
            attempts[-1]["failure"] = failure
            if failure["stage"].startswith("baseline") or failure["stage"] in ("evaluation_budget", "setup", "driver_compile"):
                raise ValueError("evaluation infrastructure/budget stopped start construction: " + failure["reason"])
            # Preflight once, then full evaluation once; at most three paid attempts.
            if (base / ".admission_pending").exists():
                raise ValueError("admission interrupted; inspect retained evidence before a new run")
            if phase == "preflight":
                if preflight_repair:
                    break
                preflight_repair = True
            else:
                if full_repair:
                    break
                full_repair = True
            previous, error = proposal, failure
        raise ValueError(f"Architector start {outcome}; no frozen start")
    except Exception as exc:
        terminal_failure = dict(type=type(exc).__name__, stage=getattr(exc, "stage", None), reason=str(exc)[:2000])
        raise
    finally:
        if hasattr(evaluator, "directory"):
            for log in Path(evaluator.directory).glob("driver_compile.*"):
                (start / log.name).write_bytes(log.read_bytes())
        record = dict(status=outcome, failure=terminal_failure, phase="start", search_rounds_consumed=0, calls=calls,
                      attempts=attempts, evaluation_budget=budget.record(), resource_envelope_bytes=envelope,
                      memory_limit_bytes=memory_bytes)
        accept.atomic_write(start / "construction.json", json.dumps(record, indent=2))
        accept.atomic_write(start / "report.md", f"# Architector start\n\nStatus: {outcome}; calls: {len(calls)}; search rounds consumed: 0.\n\n"
            "Source/design, failures, token metadata and evaluator budget: construction.json and attempt directories.\n")


def run(base, task_path, profile_path, cores, provider, *, total_seconds, command_seconds, memory_bytes,
        slowdown=50., floor_seconds=.25, overhead_seconds=2.):
    environment = accept.prepare_environment(profile_path, cores, task_path, language="cpp")
    budget = Budget(total_seconds, command_seconds, slowdown, floor_seconds, overhead_seconds)
    previous_limit = resource.getrlimit(resource.RLIMIT_AS)
    if previous_limit[1] != resource.RLIM_INFINITY and memory_bytes > previous_limit[1]:
        raise ValueError("requested memory exceeds existing hard address-space limit")
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, previous_limit[1]))
    try:
        with tempfile.TemporaryDirectory(prefix="coreforge-architector-") as directory:
            evaluator = NativeEvaluator(environment, cores, directory, budget, memory_bytes)
            return construct(base, environment, provider, evaluator, budget, memory_bytes)
    finally:
        resource.setrlimit(resource.RLIMIT_AS, previous_limit)


def verify_frozen(base):
    base = Path(base)
    marker = json.loads((base / "start/frozen.json").read_text())
    admission = json.loads((base / "admission/state.json").read_text())
    cid = marker["source_sha256"]
    source = (base / "admission" / admission["versions"][cid]["source"]).resolve()
    if (not source.is_relative_to((base / "admission").resolve()) or accept.digest(source) != cid
            or marker["context"] != admission["context"]
            or marker["algorithm"] != admission["initial_algorithm_route"]):
        raise ValueError("frozen start context/source/route differs")
    if not (base / "loop/state.json").exists() and marker["admission_sha256"] != accept.digest(base / "admission/state.json"):
        raise ValueError("admission changed before first search round")
    return admission
