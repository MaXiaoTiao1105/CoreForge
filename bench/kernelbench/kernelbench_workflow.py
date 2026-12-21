"""Continuous KernelBench workflow: Architector -> Supervisor -> Coder -> Harness."""
from __future__ import annotations

from copy import deepcopy
import difflib
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from bench.kernelbench import kernelbench_architector as architector
from bench.kernelbench import kernelbench_cpu
from bench.kernelbench import kernelbench_tasks as tasks
from bench.kernelbench import ablation
from bench.kernelbench import topo_xray
from bench.harness import perf_harness
from bench.workflow import role_context
from bench.harness import run_gemm as harness


class ExecutionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    active_threads: int
    numa_placement: Literal["local", "interleave", "auto"]
    schedule_hint: Literal["static", "guided", "dynamic", "custom"]


class SupervisorDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    parent: Literal["start", "best"]
    action: Literal["continue", "switch"]
    planner: Optional[Literal["P1", "P2"]] = None
    focus: Optional[str] = None
    route: Optional[architector.Route] = None
    diagnosis: str = Field(min_length=1)
    execution_policy: Optional[ExecutionPolicy] = None


class SupervisorDispatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    planner: Literal["P1", "P2"]
    focus: str = Field(min_length=1)
    diagnosis: str = Field(min_length=1)
    execution_policy: Optional[ExecutionPolicy] = None


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["propose", "decline"]
    task: str = Field(min_length=1)
    planner: Literal["P1", "P2"]
    route: architector.Route
    focus: str = Field(min_length=1)
    changes: list[str]
    reason: str = Field(min_length=1)
    execution_policy: Optional[ExecutionPolicy] = None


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

    def __init__(self, provider, loop_dir, round_number, *, max_attempts=3,
                 perf_feedback=True, repair_limit=None):
        self.provider = provider
        self.base = Path(loop_dir) / f"requests_round_{round_number:02d}"
        self.base.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max_attempts if repair_limit is None else 1 + 5 * repair_limit
        self.perf_feedback = perf_feedback
        self.repair_limit = repair_limit
        self.stage_calls = {}
        self.attempt = 0
        self.target = None
        self.records = []
        self.prefix = []
        self.calls = 0
        self.reused = 0
        self.provider_input_tokens = 0
        self.provider_output_tokens = 0
        self.usage_unknown = 0
        self.model_wall_clock_s = 0.0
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
        stage = "Coder" if role == "Coder" else artifact_role
        if not self.perf_feedback:
            request = ablation.without_perf(request)
        while True:
            if not self.can_call(stage):
                failure = role_context.ProviderCallError(f"{stage} repair quota exhausted")
                failure.retryable = False
                raise failure
            if self.attempt > 1 and not self.records:
                self._reuse_prefix()
            request_text = json.dumps(request, ensure_ascii=False, sort_keys=True)
            request_sha256 = self._digest(request_text)
            request_path = self.target / f"{artifact_role}.request.json"
            request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n")
            started = time.monotonic()
            try:
                self.stage_calls[stage] = self.stage_calls.get(stage, 0) + 1
                response = self.provider(request)
                output, metadata = _text(response)
                response_text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, sort_keys=True)
                (self.target / f"{artifact_role}.response.json").write_text(response_text + "\n")
                parsed = json.loads(output) if isinstance(output, str) else output
                value = model.model_validate(parsed)
            except Exception as exc:
                self.model_wall_clock_s += time.monotonic() - started
                record = {"role": role, "artifact_role": artifact_role, "status": "error",
                          "reused": False, "elapsed_seconds": time.monotonic() - started,
                          "request_sha256": request_sha256, "error_type": type(exc).__name__,
                          "error": str(exc)[:1000]}
                self.records.append(record); self._write()
                if self.attempt >= self.max_attempts or not self.can_call(stage):
                    failure = role_context.ProviderCallError(
                        f"{role} provider/validation failed: {str(exc)[:500]}")
                    failure.retryable = getattr(exc, "retryable", True)
                    raise failure from exc
                self._open_attempt()
                continue
            response_sha256 = self._digest(response_text)
            self.model_wall_clock_s += time.monotonic() - started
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
                    if self.attempt >= self.max_attempts or not self.can_call(stage):
                        failure = role_context.ProviderCallError(
                            f"{role} contract validation failed: {str(exc)[:500]}")
                        failure.retryable = True
                        raise failure from exc
                    if isinstance(exc, harness.candidate_policy.ExternalLibraryPlanError):
                        request = {**request, "input": {**request["input"],
                                   "contract_rejection": str(exc)}}
                    self._open_attempt()
                    continue
            if role != "Coder" and not artifact_role.startswith("Coder."):
                self.prefix.append({"role": role, "artifact_role": artifact_role,
                                    "request_sha256": request_sha256,
                                    "response_sha256": response_sha256,
                                    "provider": record["provider"], "model": record["model"]})
            return value, metadata, output

    def can_call(self, stage):
        return (self.repair_limit is None or
                self.stage_calls.get(stage, 0) < 1 + self.repair_limit)

    def summary(self):
        return {"attempt_count": self.attempt, "request_path": str(self.target.parent),
                "provider_calls": self.calls, "prefix_reused": self.reused,
                "provider_input_tokens": self.provider_input_tokens,
                "provider_output_tokens": self.provider_output_tokens,
                "usage_unknown_calls": self.usage_unknown,
                "model_wall_clock_s": self.model_wall_clock_s,
                "stage_calls": self.stage_calls}


def _request(role, system, payload, model):
    if role in ("Supervisor", "P3", "P1", "P2"):
        payload = {**payload, "implementation_constraints": dict(harness.candidate_policy.POLICY)}
        system += ("\nAll routes, plans and dispatch decisions must obey implementation_constraints. "
                   "Handwrite the candidate; do not propose external optimized libraries or "
                   "delegate computation to the PyTorch reference. Open route selection remains "
                   "unrestricted within these implementation constraints.")
    return {"role": role, "system": system, "input": payload,
            "output_schema": model.model_json_schema()}


def _validate_execution_policy(value, state, hardware=None):
    policy = getattr(value, "execution_policy", None)
    if policy is None:
        return
    mode = state.get("execution_config", {}).get("topo_mode", "off")
    if mode != "full":
        raise ValueError("execution_policy is only allowed in topo_mode=full")
    policy_data = policy.model_dump() if hasattr(policy, "model_dump") else policy
    raw_cores = state.get("budget_cores") or state.get("execution_config", {}).get("cores", "")
    cores = sorted(raw_cores) if isinstance(raw_cores, list) else sorted(harness.parse_cores(raw_cores))
    topo_xray.resolve_execution_policy(policy_data, cores, hardware=hardware)


def _project_topo_request(request, state, role):
    mode = state.get("execution_config", {}).get("topo_mode", "off")
    config = state.get("execution_config", {})
    anchor = state.get("topology_anchor")
    request_input = request["input"]
    feedback = request_input.get("diagnostic_feedback")
    if isinstance(feedback, dict):
        feedback = deepcopy(feedback)
        if mode == "timing_only":
            feedback = {**feedback, "start": {k: v for k, v in feedback.get("start", {}).items()
                                               if k not in {"topo_xray", "roofline_gap"}},
                        "recent": [{k: v for k, v in row.items()
                                    if k not in {"topo_xray", "roofline_gap"}}
                                   for row in feedback.get("recent", [])]}
        elif mode == "anchor_only":
            feedback = {**feedback, "start": {k: v for k, v in feedback.get("start", {}).items()
                                               if k != "topo_xray"},
                        "recent": [{k: v for k, v in row.items() if k != "topo_xray"}
                                   for row in feedback.get("recent", [])]}
        request_input["diagnostic_feedback"] = feedback
    request_input.pop("topo_xray", None)
    request_input.pop("topology_anchor", None)
    if mode in {"anchor_only", "diag_only", "full"}:
        request_input["topology_anchor"] = anchor
    if mode in {"diag_only", "full"} and isinstance(request_input.get("diagnostic_feedback"), dict):
        request_input["diagnostic_feedback"].setdefault("topo_xray", state.get("topo_xray"))
    if mode == "full" and role in {"Supervisor", "P1", "P2"}:
        tiers = topo_xray.allowed_thread_tiers(config.get("cores", ""))
        ablation.add_execution_policy_schema(request["output_schema"], tiers)
    else:
        ablation.remove_execution_policy_schema(request["output_schema"])
    if mode == "full":
        if state.get("execution_policy"):
            request_input["execution_policy"] = deepcopy(state["execution_policy"])
    if mode != "off" or int(config.get("threads", 1)) > 1:
        request["system"] += ("\nOpenMP is permitted, including #include <omp.h> and OpenMP pragmas. "
                               "External optimized libraries remain forbidden.")
        if state.get("execution_policy") and role in {"Coder", "Architector"}:
            request_input["bound_execution_policy"] = deepcopy(state["execution_policy"])
    return request


def _load_result(path):
    path = Path(path)
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    nested = value.get("results") if isinstance(value, dict) else None
    return nested if isinstance(nested, dict) else value


def _timing_values(timing):
    """Return candidate time, reference time and reference/candidate speedup."""
    timing = timing if isinstance(timing, dict) else {}
    candidate = timing.get("candidate_median_ns")
    reference = timing.get("reference_median_ns")
    if candidate is None or reference is None or candidate <= 0:
        return candidate, reference, None
    return candidate, reference, reference / candidate


def _roofline_gap(contract, timing, binary_xray, hw_ceilings=None):
    """Use the task's logical payload and dense-work estimate as throughput proxies."""
    timing = timing or {}
    candidate_ns = timing.get("candidate_median_ns")
    if candidate_ns is None or not 0 < candidate_ns < float("inf"):
        return {"status": "unknown", "reason": "missing_timing"}
    reference_ns = timing.get("reference_median_ns") or 0
    resources = contract.get("resources") or {}
    flops = resources.get("dense_product_flops") or 0
    payload_bytes = resources.get("single_case_tensor_payload_bytes") or 0
    gap = {"status": "throughput_only"}
    for units, work in (("gbps", payload_bytes), ("gflops", flops)):
        if work > 0:
            gap[f"achieved_{units}"] = round(work / candidate_ns, 2)
            if 0 < reference_ns < float("inf"):
                gap[f"reference_{units}"] = round(work / reference_ns, 2)
    if flops > 0 and payload_bytes > 0:
        gap["arithmetic_intensity"] = round(flops / payload_bytes, 2)
    if hw_ceilings is None:
        return gap

    peak = hw_ceilings["peak_fp32_gflops"]
    bandwidth = hw_ceilings["dram_bandwidth_gbps"]
    ridge = peak / bandwidth
    compute_bound = flops > 0 and gap.get("arithmetic_intensity", -1) >= ridge
    units, ceiling = ("gflops", peak) if compute_bound else ("gbps", bandwidth)
    gap.update(status="calibrated", regime="compute_bound" if compute_bound else "memory_bound")
    if f"achieved_{units}" not in gap:
        return gap

    utilization = round(100.0 * gap[f"achieved_{units}"] / ceiling, 1)
    gap["peak_utilization_pct"] = utilization
    if (reference_rate := gap.get(f"reference_{units}")) is not None:
        gap["reference_utilization_pct"] = round(100.0 * reference_rate / ceiling, 1)
    binary_xray = binary_xray or {}
    structural_bottleneck = binary_xray.get("status") == "ok" and (
        binary_xray.get("hot_loop_gather_scatter", 0) > 0
        or binary_xray.get("hot_loop_scalar_calls", 0) > 0)
    if utilization < 35.0 or (utilization < 50.0 and structural_bottleneck):
        gap["headroom_signal"] = "high_algorithmic_headroom"
    elif utilization < 70.0:
        gap["headroom_signal"] = "moderate_headroom"
    else:
        gap["headroom_signal"] = "near_hardware_ceiling"
    return gap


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
    if measured_speedup is not None and reference_ns > 0:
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
    binary_xray = candidate.get("binary_xray", {"status": "unknown", "reason": "not available"})
    return {
        "parent_source_sha256": parent_source_sha256,
        "candidate_source_sha256": candidate.get("source_sha256"),
        "timing_comparison": timing_comparison,
        "perf": perf,
        "comparison": result.get("perf_comparison", {"status": "unknown", "reason": "no PMU comparison"}),
        "binary_xray": binary_xray,
    }


def _hardware_limits_anchor(hardware):
    memory = hardware.get("memory") or {}
    levels = {}
    for cache in memory.get("caches") or []:
        if not isinstance(cache, dict) or cache.get("type") not in {"Data", "Unified"}:
            continue
        level, size = str(cache.get("level")), cache.get("size")
        if size is not None and level in {"1", "2"}:
            levels["L1D" if level == "1" else "L2"] = size
    isa = hardware.get("isa") or {}
    peak = isa.get("vector_peak")
    anchor = {"cache_capacity": levels,
              "vector_peak": peak if type(peak) in (int, float) and peak > 0 else "unknown"}
    for feature in ("sve", "neon"):
        info = isa.get(feature)
        if isinstance(info, dict) and isinstance(info.get("os_supported"), bool):
            anchor[f"{feature}_supported"] = info["os_supported"]
    sve = isa.get("sve")
    if isinstance(sve, dict) and type(sve.get("vector_length_bytes")) is int:
        anchor["sve_vector_bytes"] = sve["vector_length_bytes"]
    return anchor


def _best_source_view(source, limit=10000):
    if not isinstance(source, str):
        return {"status": "unknown"}
    if len(source) <= limit:
        return {"status": "complete", "source": source}
    marker = "\n/* ... source omitted ... */\n"
    budget = limit - len(marker)
    if budget < 2:
        return {"status": "truncated", "source": source[:limit], "truncated": True}
    entry = re.search(r'(?m)^[ \t]*(?:extern "C"\s+)?int\s+coreforge_kernel\s*\([^;{}]*\)[^;{}]*\{', source)
    if entry and entry.start() > budget // 2:
        entry_tail = source[entry.start():]
        if len(entry_tail) > budget // 2:
            entry_chars = budget // 2 - len(marker)
            if entry_chars >= 2:
                front = entry_chars * 2 // 3
                entry_tail = entry_tail[:front] + marker + entry_tail[-(entry_chars - front):]
            else:
                entry_tail = entry_tail[:budget // 2]
        excerpt = source[:budget - len(entry_tail)] + marker + entry_tail
    else:
        head_chars = budget * 2 // 3
        excerpt = source[:head_chars] + marker + source[-(budget - head_chars):]
    return {"status": "truncated", "source": excerpt, "truncated": True}


def _attempt_delta(parent_source, candidate_source, *, outcome, performance, failure=None):
    if not candidate_source or candidate_source == parent_source:
        diff = ""
    else:
        diff = "".join(difflib.unified_diff(parent_source.splitlines(True), candidate_source.splitlines(True),
                                             fromfile="parent_source", tofile="last_attempt"))[:2500]
    return {"outcome": outcome, "performance": performance, "diff": diff,
            "failure": deepcopy(failure) if failure else None}


def _last_attempt_delta_view(state):
    delta = deepcopy(state.get("last_attempt_delta"))
    if delta and delta.get("failure"):
        failure = delta["failure"]
        reason = str(failure.get("reason", "")).lstrip().splitlines()
        delta["failure"] = {"stage": failure.get("stage", "unknown"),
                            "reason": reason[0][:300] if reason else ""}
    return delta


DIAGNOSTIC_RULES = {
    "scope": "PMU covers warmed full-operator calls; startup, loading and warmup are excluded; loop/call/control overhead remains included.",
    "limitation": "PMU events are hardware-defined diagnostics, not bandwidth, stall-cause or spill proof; small kernels may be overhead dominated.",
    "comparison_rule": "Compare matching protocol/context and usable event quality; PMU differences are descriptive associations, not causal proof.",
    "interpretation": "Timing medians determine faster or confirmed-improvement claims; speedup above 1.0 means candidate faster.",
    "usage": "Use PMU to refine hardware hypotheses only. Unknown means unavailable; never infer speed from cycles or counters.",
}


def _source_aliases(state):
    """Assign stable short labels to source versions for model-facing views only."""
    aliases = {}

    def add(value, label):
        if isinstance(value, str) and len(value) == 64 and value not in aliases:
            aliases[value] = f"{label}:{value[:8]}"

    add(state.get("start_source_sha256"), "v0_start")
    add(state.get("start_construction", {}).get("source_sha256"), "v0_start")
    for event in state.get("history", []):
        round_number = event.get("round")
        diagnostic = event.get("diagnostic", {})
        add(diagnostic.get("parent_source_sha256"), f"v{round_number}_r{round_number}")
        add(diagnostic.get("candidate_source_sha256"), f"v{round_number}_r{round_number}")
    for key in ("best_source_sha256", "best_absolute_source_sha256", "best_relative_source_sha256"):
        add(state.get(key), f"v{len(aliases)}_state")
    return aliases


def _project_source_aliases(value, aliases, key=""):
    if isinstance(value, dict):
        return {name: _project_source_aliases(item, aliases, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_project_source_aliases(item, aliases, key) for item in value]
    if key.endswith("source_sha256") and value in aliases:
        return aliases[value]
    return value


def _source_version_view(aliases):
    return {alias: source[:8] for source, alias in aliases.items()}


def _model_hardware(environment):
    hardware = architector._hardware(environment)
    hardware.pop("profile_id", None)
    return hardware


def _compact_timing(timing):
    if not isinstance(timing, dict):
        return {"status": "unknown"}
    return {key: timing.get(key) for key in (
        "status", "candidate_median_ns", "reference_median_ns", "speedup",
        "candidate_over_reference") if key in timing}


def _compact_perf(perf):
    if not isinstance(perf, dict):
        return {"status": "unknown"}
    if ("candidate" not in perf and "reference" not in perf and
            not any(key in perf for key in ("per_call", "per_call_range", "quality", "ipc_ratio_of_medians"))):
        return {key: deepcopy(perf[key]) for key in ("status", "reason") if key in perf}
    result = {key: deepcopy(perf[key]) for key in (
        "status", "per_call", "per_call_range", "ipc_ratio_of_medians") if key in perf}
    quality = perf.get("quality")
    if isinstance(quality, dict):
        unusable = {event: deepcopy(value) for event, value in quality.items()
                    if isinstance(value, dict) and value.get("status") != "usable"}
        result["quality"] = unusable if unusable else {"status": "all_usable"}
    return result


def _compact_pmu_comparison(comparison):
    if not isinstance(comparison, dict):
        return {"status": "unknown"}
    result = {key: deepcopy(comparison[key]) for key in ("status", "reason") if key in comparison}
    events = comparison.get("events")
    if isinstance(events, dict):
        result["events"] = {}
        for name, value in events.items():
            if not isinstance(value, dict):
                result["events"][name] = deepcopy(value)
                continue
            compact = {}
            for key in ("parent", "candidate", "change_percent"):
                if key in value:
                    number = value[key]
                    compact[key] = round(number, 6) if isinstance(number, float) else number
            result["events"][name] = compact
    return result


def _compact_binary_xray(xray):
    if not isinstance(xray, dict):
        return {"status": "unknown"}
    keys = ["status", "reason"]
    if xray.get("status") == "ok":
        keys += ["hot_loop_fmla", "hot_loop_spills", "hot_loop_z_spills", "hot_loop_p_spills",
                 "hot_loop_v_spills", "hot_loop_instructions", "hot_loop_fmla_ratio",
                 "hot_loop_gather_scatter", "hot_loop_scalar_calls", "hot_loop_call_targets"]
    return {key: xray[key] for key in keys if key in xray} or {"status": "unknown"}


def _compact_diagnostic(record, aliases):
    if not isinstance(record, dict):
        return record
    if set(record).issubset({"status", "reason"}):
        return deepcopy(record)
    raw_perf = record.get("perf", {})
    if isinstance(raw_perf, dict) and not ({"candidate", "reference"} & set(raw_perf)):
        compact_perf = _compact_perf(raw_perf)
    else:
        compact_perf = {side: _compact_perf(value) for side, value in raw_perf.items()}
    result = {
        "parent_source": aliases.get(record.get("parent_source_sha256")),
        "candidate_source": aliases.get(record.get("candidate_source_sha256")),
        "timing_comparison": _compact_timing(record.get("timing_comparison")),
        "perf": compact_perf,
        "pmu_comparison": _compact_pmu_comparison(record.get("comparison", {"status": "unknown"})),
        "binary_xray": _compact_binary_xray(record.get("binary_xray")),
    }
    if record.get("failure") is not None:
        result["failure"] = deepcopy(record["failure"])
    if "roofline_gap" in record:
        result["roofline_gap"] = deepcopy(record["roofline_gap"])
    if "topo_xray" in record:
        result["topo_xray"] = deepcopy(record["topo_xray"])
    return result


def _roofline_guidance_enabled(state):
    config = state.get("execution_config", {})
    return config.get("roofline_guidance", True) and config.get("topo_mode", "off") != "timing_only"


def diagnostic_feedback(state):
    diagnostics = state.get("diagnostics", {})
    aliases = _source_aliases(state)
    feedback = {
        "rules": deepcopy(DIAGNOSTIC_RULES),
        "source_versions": _source_version_view(aliases),
        "hardware_limits_anchor": deepcopy(state.get("hardware_limits_anchor", {})),
        "start": _compact_diagnostic(diagnostics.get("start", {
            "status": "unknown", "reason": "start diagnostics unavailable"}), aliases),
        "recent": [_compact_diagnostic(item, aliases) for item in diagnostics.get("recent", [])[-3:]],
    }
    return feedback if _roofline_guidance_enabled(state) else ablation.without_roofline_guidance(feedback)


MEASURED_STALL_LIMIT = 2
NO_IMPROVEMENT_LIMIT = 4


def route_control(state):
    consecutive_switches = 0
    for event in reversed(state.get("history", [])):
        if not event.get("route_control", {}).get("route_changed"):
            break
        consecutive_switches += 1
    return {
        "route_id": state.get("route", {}).get("route_id"),
        "consecutive_switches": consecutive_switches,
        "no_improvement_streak": state.get("no_improvement_streak", 0),
        "measured_stall_count": state.get("measured_stall_count", 0),
        "last_round_diagnosis": state.get("last_round_diagnosis"),
        "switch_trigger": state.get("switch_trigger"),
        "must_switch_route": bool(state.get("must_switch_route", False)),
        "rule": (
            f"Switch route ID after {MEASURED_STALL_LIMIT} measured stalls or "
            f"{NO_IMPROVEMENT_LIMIT} unimproved rounds. "
            "Repair compile failures and confirmed spills within the cap."
        ),
    }


def _route_progress(state, *, route_changed, performance, diagnostic):
    """Count measurements that speak to the route separately from the hard cap."""
    if performance == "confirmed_improvement":
        return dict(no_improvement_streak=0, measured_stall_count=0,
                    last_round_diagnosis="confirmed_improvement", switch_trigger=None,
                    must_switch_route=False)

    streak = (0 if route_changed else state.get("no_improvement_streak", 0)) + 1
    measured_stalls = 0 if route_changed else state.get("measured_stall_count", 0)
    failure = diagnostic.get("failure") or {}
    xray = diagnostic.get("binary_xray") or {}
    topo = diagnostic.get("topo_xray") or {}
    timing = diagnostic.get("timing_comparison") or {}
    topo_mode = state.get("execution_config", {}).get("topo_mode", "off")
    topo_diagnosis = topo.get("bottleneck_diagnosis")
    if topo_mode in {"diag_only", "full"} and topo_diagnosis in {
            "concurrency_race", "hot_loop_spills", "atomic_contention", "oversubscribed_bandwidth",
            "sync_or_scaling_collapse"}:
        diagnosis = topo_diagnosis
    elif failure.get("stage") == "compile":
        diagnosis = "compile_failed"
    elif xray.get("status") == "ok" and (xray.get("hot_loop_spills") or 0) > 0:
        diagnosis = "hot_loop_spills"
    elif performance == "not_faster" and timing.get("status") == "comparable":
        diagnosis = "measured_stall"
        measured_stalls += 1
    else:
        diagnosis = "no_comparable_measurement"

    trigger = None
    if measured_stalls >= MEASURED_STALL_LIMIT:
        trigger = "measured_stall_limit"
    elif streak >= NO_IMPROVEMENT_LIMIT:
        trigger = "no_improvement_limit"
    return dict(no_improvement_streak=streak, measured_stall_count=measured_stalls,
                last_round_diagnosis=diagnosis, switch_trigger=trigger,
                must_switch_route=trigger is not None)


def optimization_history(state, role):
    """Expose the proven GEMM-style attempt history without replaying old sources."""
    rows = []
    signatures = []
    for event in state.get("history", []):
        supervisor = event.get("supervisor", {})
        planner = event.get("planner", {})
        route = supervisor.get("route") or planner.get("route") or {}
        changes = planner.get("changes", [])
        signature = {"round": event.get("round"), "route_id": route.get("route_id"),
                     "planner": planner.get("planner"), "change_count": len(changes)}
        signatures.append(signature)
        diagnostic = event.get("diagnostic", {})
        timing = diagnostic.get("timing_comparison", {})
        rows.append({
            "round": event.get("round"), "route_id": route.get("route_id"),
            "planner": planner.get("planner"), "focus": supervisor.get("focus"),
            "changes": changes, "outcome": event.get("outcome"),
            "performance": event.get("performance"),
            "cand_ms": (timing.get("candidate_median_ns") / 1e6
                        if timing.get("candidate_median_ns") is not None else None),
            "ref_ms": (timing.get("reference_median_ns") / 1e6
                        if timing.get("reference_median_ns") is not None else None),
            "speedup": timing.get("speedup"),
        })
    recent = rows[-3:]
    older = rows[:-3]
    groups = []
    for row in older:
        key = json.dumps({"route_id": row["route_id"], "planner": row["planner"],
                          "change_count": len(row["changes"])}, sort_keys=True)
        found = next((item for item in groups if item["signature"] == key), None)
        if found is None:
            found = {"signature": key, "rounds": [], "outcomes": [],
                     "performances": [], "last_focus": row["focus"][:160]}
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
    result = {key: deepcopy(construction[key]) for key in (
        "task", "problem", "algorithm", "source_sha256", "workspace_bytes",
        "search_rounds_consumed") if key in construction}
    return _project_source_aliases(result, _source_aliases(state))


def workflow_state_view(state, role):
    """Keep live control state in role input while replacing bulky raw history/source."""
    view = deepcopy(state)
    view.pop("history", None)
    view.pop("diagnostics", None)
    view.pop("performance_history", None)
    view.pop("best_source_text", None)
    view.pop("execution_config", None)
    view.pop("last_attempt_delta", None)
    view.pop("hardware_limits_anchor", None)
    view.pop("topology_anchor", None)
    view.pop("topo_xray", None)
    view.pop("execution_policy", None)
    view["start_construction"] = bound_start_view(state)
    view["history_available"] = True
    view["history_role"] = role
    view["source_versions"] = _source_version_view(_source_aliases(state))
    return _project_source_aliases(view, _source_aliases(state))


def supervisor_request(contract, hardware, state):
    system = """You are Supervisor in the first decision stage for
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
history to avoid repeating an earlier plan without a new reason."""
    if _roofline_guidance_enabled(state):
        system += (
            '\nWith high_algorithmic_headroom in roofline_gap and gather/scatter, scalar calls or low FMA '
            'share in binary_xray, consider action="switch". Use consecutive_switches to avoid repeated '
            'switches: unless must_switch_route, prefer action="continue" for 1–2 microkernel tuning '
            'rounds if the last switch produced confirmed_improvement in the previous round, or if the '
            'bound best route has fixable hot_loop_spills and its innermost loops have no blocking '
            'gather/scatter or scalar math calls. '
            'Rates use estimated dense work and logical tensor bytes.'
        )
    return _project_topo_request(_request("Supervisor", system, {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "Supervisor"),
        "bound_start": bound_start_view(state),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "Supervisor"),
        "route_control": route_control(state),
        "best_source_view": _best_source_view(state.get("best_source_text")),
        "last_attempt_delta": _last_attempt_delta_view(state),
    }, SupervisorDecision), state, "Supervisor")


def p3_request(contract, hardware, state, decision):
    system = """You are P3, the independent algorithm-route selector.
Choose one suitable route for this fixed KernelBench task from your own knowledge and
the supplied hardware/evidence. There is no route allow-list. Return a route name,
applicability and reason; do not write code or change the task contract. Prefer a
route that can exceed PyTorch CPU within the finite budget and use the supplied
hardware effectively; use timing medians for performance claims and preserve
uncertainty in PMU interpretation. Avoid previously
attempted route signatures unless the new evidence justifies a materially different
route. excluded_route applies to the current route ID for this switch. You may
retain its algorithm family with a materially different implementation route."""
    if _roofline_guidance_enabled(state):
        system += (
            "\nWhen roofline_gap shows low utilization and binary_xray shows structural bottlenecks, "
            "favor algorithm changes over unrolling: phase decomposition or reordering for gathers, "
            "handwritten vector math for scalar calls, or tiling and online fusion for low FMA share."
        )
    return _project_topo_request(_request("P3", system, {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "P3"),
        "supervisor_decision": decision.model_dump(), "excluded_route": state.get("route"),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "P3"),
        "route_control": route_control(state),
        "best_source_view": _best_source_view(state.get("best_source_text")),
        "last_attempt_delta": _last_attempt_delta_view(state),
    }, architector.Route), state, "P3")


def dispatch_request(contract, hardware, state, decision, route):
    return _project_topo_request(_request("Supervisor", """You are Supervisor in the post-route stage.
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
        "best_source_view": _best_source_view(state.get("best_source_text")),
        "last_attempt_delta": _last_attempt_delta_view(state),
    }, SupervisorDispatch), state, "Supervisor")


def planner_request(contract, hardware, state, decision):
    request = _project_topo_request(_request(decision.planner, """You are a route-local planner. Propose one
specific implementation direction for the selected task and route. Use fixed values,
one plan, and explain expected effect and risks. Do not emit source code or a search
grid; Coder will implement the plan. Seek a confirmed speedup over PyTorch CPU based
on timing medians and improve effective vector, register, cache, bandwidth and
applicable NUMA use. Use matching PMU evidence to refine the hardware hypothesis
without claiming causality or a speed result. Do not
repeat a prior focus or change signature without explaining the new evidence.
Specify tests for Harness to execute. Harness owns correctness, numerical
tolerances, edge cases and performance timing. Ask Coder for complete compilable
handwritten source and never require Coder to run validation before delivery.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, decision.planner),
        "decision": decision.model_dump(), "parent_source": state["best_source_text"],
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, decision.planner),
        "route_control": route_control(state),
        "last_attempt_delta": _last_attempt_delta_view(state),
    }, Plan), state, decision.planner)
    route_schema = request["output_schema"]["$defs"]["Route"]["properties"]
    route_schema["family"]["enum"] = [decision.route.family]
    route_schema["route_id"]["enum"] = [decision.route.route_id]
    request["output_schema"]["properties"]["task"]["enum"] = [contract["task"]]
    request["output_schema"]["properties"]["planner"]["enum"] = [decision.planner]
    return request


def coder_request(contract, hardware, state, decision, plan):
    request = _project_topo_request(_request("Coder", """You are Coder. Implement exactly one complete
candidate for the supplied typed KernelBench ABI and selected plan. Preserve every
input, state buffer, output, dtype, shape, tolerance and state update. Handwrite the
operator; no external optimized libraries, PyTorch, dynamic loading or subprocesses.
Implement the fixed task specialization correctly and pursue the selected hardware
utilization hypothesis. Timing medians, not PMU cycles, determine whether the result
is faster. Use the attempt history to avoid repeating failed organizations. Return
one complete compilable handwritten source file. Harness runs correctness,
numerical tolerance and edge-case checks and measures performance. Lack of a local
test environment is not a reason to return blocked.""", {
        "task": contract, "hardware": hardware, "workflow_state": workflow_state_view(state, "Coder"),
        "decision": decision.model_dump(), "plan": plan.model_dump(),
        "parent_source": state["best_source_text"],
        "candidate_constraints": harness.candidate_policy.model_contract(),
        "diagnostic_feedback": diagnostic_feedback(state),
        "optimization_history": optimization_history(state, "Coder"),
        "route_control": route_control(state),
        "last_attempt_delta": _last_attempt_delta_view(state),
    }, CoderOutput), state, "Coder")
    request["output_schema"]["properties"]["task"]["enum"] = [contract["task"]]
    if state.get("execution_config", {}).get("topo_mode", "off") != "off" or state.get("execution_config", {}).get("threads", 1) > 1:
        request["input"]["candidate_constraints"]["allowed_system_headers"] = sorted(
            set(request["input"]["candidate_constraints"].get("allowed_system_headers", [])) | {"omp.h"})
    return request


def coder_repair_request(contract, hardware, state, decision, plan, failed_source, failure):
    request = _project_topo_request(_request("Coder", """You are Coder performing the one allowed repair for
this KernelBench round. Repair the failed candidate below while preserving the exact
task specialization, selected route, plan, ABI, shapes, dtype, tolerance and numerical
semantics. The failure may be compilation, ABI/symbol, correctness, timeout or other
candidate runtime failure. Do not change route or invent a new optimization plan.
Deliver complete compilable handwritten source. Harness verifies correctness,
numerical tolerances and edge cases and measures performance. Lack of a local
test environment is not a reason to return blocked.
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
    }, CoderOutput), state, "Coder")
    request["output_schema"]["properties"]["task"]["enum"] = [contract["task"]]
    if state.get("execution_config", {}).get("topo_mode", "off") != "off" or state.get("execution_config", {}).get("threads", 1) > 1:
        request["input"]["candidate_constraints"]["allowed_system_headers"] = sorted(
            set(request["input"]["candidate_constraints"].get("allowed_system_headers", [])) | {"omp.h"})
    return request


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
                        reserve_run, hardware, attempt=0):
    """Evaluate one candidate and normalize failures for the bounded repair path."""
    if evaluator is not None:
        try:
            result = evaluator.evaluate(problem, args, base, source, language, round_number, attempt=attempt)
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

        def reserve_candidate(root, name):
            path = reserve_run(root, name)
            captured["base"] = path
            return path

        try:
            child_base = kernelbench_cpu.execute(child_args, hardware, reserve_candidate)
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


def _import_start(problem, args, environment, reserve_run, evaluator):
    row, source = ablation.frozen_start(problem, args.frozen_starts)
    route = architector.Route.model_validate(row["algorithm"])
    if evaluator is None:
        base = kernelbench_cpu.execute(args, environment[1], reserve_run,
                                       candidate_override=source, allow_slow_candidate=True)
    else:
        base = evaluator.start(problem, args, reserve_run, source.read_text(), row["language"])
    construction = {
        "role": "FrozenStart", "task": row["task"], "problem": problem,
        "algorithm": route.model_dump(), "source_sha256": row["source_sha256"],
        "workspace_bytes": row["workspace_bytes"], "search_rounds_consumed": 0,
        "provenance": {"baseline_run": row["baseline_run"],
                       "manifest_sha256": tasks.digest(args.frozen_starts)},
    }
    (base / "start/construction.json").write_text(json.dumps(construction, indent=2) + "\n")
    admission_path = base / "admission/state.json"
    admission = json.loads(admission_path.read_text())
    admission.update(start_construction=construction, initial_algorithm_route=route.model_dump())
    admission_path.write_text(json.dumps(admission, indent=2) + "\n")
    return base


def run(problem, args, provider, reserve_run):
    environment = (architector.remote_environment(problem, args.hw_profile, args.cores)
                   if getattr(args, "remote_harness", False)
                   else architector.environment(problem, args.hw_profile, args.cores))
    contract = tasks.contract(problem)
    evaluator = getattr(args, "remote_evaluator", None)
    if getattr(args, "remote_harness", False):
        evaluator.preflight(problem, args)
    execution_config = ablation.settings(args)
    budget_cores = sorted(harness.parse_cores(args.cores))
    budget_threads = int(getattr(args, "threads", len(budget_cores)))
    hw_ceilings = ablation.load_hw_ceilings(getattr(args, "hw_ceilings", None),
                                          expected_sha256=execution_config["hw_ceilings_sha256"])
    if getattr(args, "frozen_starts", None):
        base = _import_start(problem, args, environment, reserve_run, evaluator)
    else:
        base = architector.construct(problem, environment, provider, args, reserve_run,
                                     evaluator=evaluator)
    construction = json.loads((base / "start/construction.json").read_text())
    candidate_dir = base / "start/candidate"
    source_path = next(candidate_dir.glob("candidate.*"))
    start_result = _load_result(base / "start" / "results.json")
    start_timing = start_result.get("timing", {}) if isinstance(start_result, dict) else {}
    start_candidate_ns, start_reference_ns, start_speedup = _timing_values(start_timing)
    start_source_sha256 = tasks.digest(source_path)
    start_diagnostic = _diagnostic_record(start_result, parent_source_sha256=start_source_sha256)
    start_diagnostic["roofline_gap"] = _roofline_gap(
        contract, start_timing, start_diagnostic["binary_xray"], hw_ceilings)
    topo_mode = execution_config.get("topo_mode", "off")
    budget_cores = sorted(harness.parse_cores(args.cores))
    topo_anchor = topo_xray.topology_anchor(environment[1], budget_cores, ceilings=hw_ceilings) if topo_mode != "off" else None
    start_policy = construction.get("execution_policy")
    state = {
        "schema_version": 1, "task": contract["task"], "problem": problem,
        "execution_config": execution_config,
        "budget_cores": budget_cores,
        "budget_threads": budget_threads,
        "execution_policy": start_policy,
        "topology_anchor": topo_anchor,
        "topo_xray": None,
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
        "selection_metric": "candidate_median_ns" if topo_mode != "off" else "paired_reference_speedup",
        "economics": {"total_wall_clock_s": 0.0, "model_wall_clock_s": 0.0,
                      "eval_wall_clock_s": 0.0, "model_calls": 0,
                      "provider_input_tokens": 0, "provider_output_tokens": 0,
                      "candidates_compiled": 0, "candidates_evaluated": 0,
                      "concurrency_failures": 0, "env_noisy_retries": 0,
                      "first_beat_oracle_round": None, "first_beat_budget_round": None,
                      "diagnosis_counts": {}},
        "hardware_limits_anchor": _hardware_limits_anchor(_model_hardware(environment)),
        "last_attempt_delta": None,
        "diagnostics": {"start": start_diagnostic, "recent": []},
    }
    oracle_path = execution_config.get("oracle_baseline")
    if oracle_path:
        try:
            state["oracle_baseline"] = json.loads(Path(oracle_path).read_text())
        except (OSError, json.JSONDecodeError):
            state["oracle_baseline"] = None
    (base / "loop").mkdir(exist_ok=True)
    (base / "run_config.json").write_text(json.dumps({
        "execution": execution_config, "round_budget": args.round_budget,
        "start_source_sha256": start_source_sha256,
    }, indent=2) + "\n")
    (base / "loop/state.json").write_text(json.dumps(state, indent=2) + "\n")
    return _run_loop(problem, args, provider, reserve_run, environment, contract,
                     base, state, base / "loop", hw_ceilings)


def resume(problem, args, provider, reserve_run, base):
    """Resume a provider failure before evaluation, preserving completed rounds."""
    base = Path(base)
    environment = (architector.remote_environment(problem, args.hw_profile, args.cores)
                   if getattr(args, "remote_harness", False)
                   else architector.environment(problem, args.hw_profile, args.cores))
    contract = tasks.contract(problem)
    checkpoint = base / "loop/state.json"
    state = json.loads(checkpoint.read_text())
    execution_config = ablation.settings(args)
    if state.get("execution_config", execution_config) != execution_config:
        raise ValueError("resume code or experiment configuration differs")
    hw_ceilings = ablation.load_hw_ceilings(getattr(args, "hw_ceilings", None),
                                          expected_sha256=execution_config["hw_ceilings_sha256"])
    start = _load_result(base / "start/results.json")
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
    source = next((base / "start/candidate").glob("candidate.*"))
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
                     base, state, journal, hw_ceilings)


def _run_loop(problem, args, provider, reserve_run, environment, contract, base, state, journal, hw_ceilings):
    evaluator = getattr(args, "remote_evaluator", None)
    start_timing = _load_result(base / "start/results.json").get("timing", {})
    start_candidate_ns, _, start_speedup = _timing_values(start_timing)
    while state["round"] < state["budget"]:
        round_started = time.monotonic()
        budget_cores = list(state.get("budget_cores") or sorted(harness.parse_cores(args.cores)))
        budget_threads = int(state.get("budget_threads", getattr(args, "threads", len(budget_cores))))
        round_args = deepcopy(args)
        round_args.cores = ",".join(map(str, budget_cores))
        round_args.threads = budget_threads
        session = KernelBenchProviderSession(
            provider, journal, state["round"] + 1,
            perf_feedback=getattr(args, "perf_feedback", True),
            repair_limit=getattr(args, "role_repair_limit", None))
        parent_source_sha256 = state.get("best_source_sha256")
        parent_source_text = state.get("best_source_text", "")
        def check_supervisor(value):
            _validate_execution_policy(value, state)
            if value.parent not in ("start", "best"):
                raise ValueError("Supervisor parent must be start or best")
            if state.get("must_switch_route") and value.action != "switch":
                trigger = state.get("switch_trigger") or "recorded route limit"
                raise ValueError(f"Supervisor must switch route: {trigger}")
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
                harness.candidate_policy.check_plan_dependencies(None, value.focus)
        fixed = getattr(args, "supervisor_policy", "adaptive") == "fixed"
        if fixed:
            dispatch_value = ablation.fixed_dispatch(state["round"] + 1)
            switching = bool(state.get("must_switch_route"))
            decision = SupervisorDecision(
                parent="best", action="switch" if switching else "continue",
                planner=None if switching else dispatch_value["planner"],
                focus=None if switching else dispatch_value["focus"],
                diagnosis=dispatch_value["diagnosis"])
            dmeta = {"mode": "fixed", "policy": "alternate_p1_p2_v1"}
            check_supervisor(decision)
        else:
            decision, dmeta, _ = session.call(
                "Supervisor", supervisor_request(contract, _model_hardware(environment), state),
                SupervisorDecision, check=check_supervisor)
        route = decision.route or architector.Route.model_validate(state["route"])
        route_meta = None
        if decision.action == "switch":
            def check_route(value):
                if value.route_id == state["route"]["route_id"]:
                    raise ValueError("P3 switch must select a different route ID")
                harness.candidate_policy.check_plan_dependencies(
                    value.route_id, value.reason, value.applicability, family=value.family)

            route, route_meta, _ = session.call(
                "P3", p3_request(contract, _model_hardware(environment), state, decision),
                architector.Route, check=check_route)
            if fixed:
                dispatch = SupervisorDispatch.model_validate(dispatch_value)
                dispatch_meta = dmeta
            else:
                dispatch, dispatch_meta, _ = session.call(
                    "Supervisor", dispatch_request(contract, _model_hardware(environment), state, decision, route),
                    SupervisorDispatch, artifact_role="SupervisorDispatch",
                    check=lambda value: (harness.candidate_policy.check_plan_dependencies(None, value.focus),
                                         _validate_execution_policy(value, state)))
            planner, focus = dispatch.planner, dispatch.focus
        else:
            planner, focus = decision.planner, decision.focus
            dispatch_meta = None
        round_decision = decision.model_copy(update={"planner": planner, "focus": focus, "route": route})
        def check_plan(value):
            _validate_execution_policy(value, state)
            if value.task != contract["task"] or value.planner != planner:
                raise ValueError("Planner task or role differs from Supervisor")
            if (value.route.route_id, value.route.family) != (route.route_id, route.family):
                raise ValueError("Planner changed Supervisor route")
            if value.status == "propose":
                harness.candidate_policy.check_plan_dependencies(
                    value.route.route_id, value.route.reason, value.route.applicability,
                    value.focus, value.reason, *value.changes, family=value.route.family)
        plan, pmeta, praw = session.call(
            planner, planner_request(contract, _model_hardware(environment), state, round_decision),
            Plan, check=check_plan)
        if state.get("execution_config", {}).get("topo_mode") == "full":
            policy = plan.execution_policy or decision.execution_policy
            if policy:
                policy_data = policy.model_dump() if hasattr(policy, "model_dump") else policy
                resolved = topo_xray.resolve_execution_policy(policy_data, budget_cores, hardware=environment[1])
                round_args.threads = resolved["active_threads"]
                round_args.numa_placement = resolved["numa_placement"]
                round_args.cores = ",".join(str(core.get("cpu", core)) if isinstance(core, dict) else str(core)
                                             for core in resolved["active_cores"])
                state["execution_policy"] = resolved
        repair_meta = None
        result = None
        eval_wall_clock = 0.0
        eval_count = 0
        compiled_count = 0
        failure = None
        candidate_source = None
        measured = None
        reference = None
        relative_speedup = None
        absolute_better = None
        relative_better = None
        if plan.status == "decline":
            outcome = "declined"
            coder = None; cmeta = None; craw = None
        else:
            coder, cmeta, craw = session.call(
                "Coder", coder_request(contract, _model_hardware(environment), state, round_decision, plan),
                CoderOutput, check=lambda value: (_ for _ in ()).throw(ValueError("Coder task differs from contract"))
                if value.task != contract["task"] else None)
            if coder.status == "blocked":
                outcome = "coder_blocked"
            else:
                candidate_source = coder.source
                eval_started = time.monotonic()
                result, _ = _evaluate_candidate(
                    problem, round_args, base, evaluator, coder.source, coder.language,
                    state["round"] + 1, reserve_run, environment[1], attempt=0)
                eval_count += 1
                compiled_count += 1 if result.get("candidate") else 0
                eval_wall_clock = time.monotonic() - eval_started
                failure = _failure_record(result)
                if (result.get("status") != "passed" and _repairable_failure(failure)
                        and session.can_call("Coder")):
                    repair_request = coder_repair_request(
                        contract, _model_hardware(environment), state,
                        round_decision, plan, coder.source, failure)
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
                        eval_started = time.monotonic()
                        result, _ = _evaluate_candidate(
                            problem, round_args, base, evaluator, repaired.source, repaired.language,
                            state["round"] + 1, reserve_run, environment[1], attempt=1)
                        eval_count += 1
                        compiled_count += 1 if result.get("candidate") else 0
                        eval_wall_clock += time.monotonic() - eval_started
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
                    use_absolute = state.get("execution_config", {}).get("topo_mode", "off") != "off"
                    if (absolute_better if use_absolute else relative_better):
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
            use_absolute = state.get("execution_config", {}).get("topo_mode", "off") != "off"
            if use_absolute and measured is not None:
                previous_absolute = (state.get("performance_history", [])[-1].get("best_absolute_candidate_ns")
                                     if state.get("performance_history") else start_candidate_ns)
                performance = "confirmed_improvement" if previous_absolute is None or measured < previous_absolute else "not_faster"
            elif relative_speedup is not None and (previous_best is None or relative_speedup > previous_best):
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
        if outcome == "confirmed_candidate":
            round_diagnostic = _diagnostic_record(
                result, parent_source_sha256=parent_source_sha256)
        else:
            round_diagnostic = {
                "parent_source_sha256": parent_source_sha256,
                "candidate_source_sha256": None,
                "perf": {"status": "unknown", "reason": f"round outcome: {outcome}"},
                "comparison": {"status": "unknown", "reason": "no evaluated candidate"},
                "binary_xray": (result or {}).get("candidate", {}).get("binary_xray",
                               {"status": "unknown", "reason": "candidate not compiled"}),
                "failure": failure,
            }
        round_diagnostic["roofline_gap"] = _roofline_gap(
            contract, (result or {}).get("timing"), round_diagnostic["binary_xray"], hw_ceilings)
        if state.get("execution_config", {}).get("topo_mode", "off") != "off":
            topo_record = topo_xray.summarize_topo_xray(
                result or {}, candidate_source or parent_source_text,
                budget_threads=int(state.get("budget_threads", len(harness.parse_cores(args.cores)))),
                active_threads=int(getattr(round_args, "threads", 1)),
                anchor=state.get("topology_anchor"),
                task_metrics={"family": contract.get("family", ""),
                              "roofline_gap": round_diagnostic.get("roofline_gap", {})})
            round_diagnostic["topo_xray"] = topo_record
            state["topo_xray"] = topo_record
            diagnosis = topo_record.get("bottleneck_diagnosis")
            if diagnosis:
                counts = state.setdefault("economics", {}).setdefault("diagnosis_counts", {})
                counts[diagnosis] = counts.get(diagnosis, 0) + 1
        progress = _route_progress(state, route_changed=route_changed,
                                   performance=performance, diagnostic=round_diagnostic)
        state.update(route=route.model_dump(), **progress)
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
            "active_threads": int(getattr(round_args, "threads", budget_threads)),
            "speedup_vs_budget": ((state.get("oracle_baseline", {}) or {}).get("PyTorch@Budget_ns") / measured
                                  if measured and (state.get("oracle_baseline", {}) or {}).get("PyTorch@Budget_ns") else None),
            "speedup_vs_oracle": ((state.get("oracle_baseline", {}) or {}).get("PyTorch@Oracle_ns") / measured
                                  if measured and (state.get("oracle_baseline", {}) or {}).get("PyTorch@Oracle_ns") else None),
            "route_changed": route_changed, **progress,
        })
        if performance == "confirmed_improvement":
            state["last_attempt_delta"] = None
        else:
            state["last_attempt_delta"] = _attempt_delta(
                parent_source_text, candidate_source, outcome=outcome,
                performance=performance, failure=failure)
        state["diagnostics"]["recent"].append(round_diagnostic)
        state["history"].append({"round": state["round"] + 1,
                                 "supervisor": round_decision.model_dump(), "planner": plan.model_dump(),
                                 "outcome": outcome, "performance": performance,
                                 "route_control": {"route_changed": route_changed, **progress},
                                 "diagnostic": round_diagnostic,
                                 "calls": {"Supervisor": dmeta, "P3": route_meta, "SupervisorDispatch": dispatch_meta,
                                           "Planner": pmeta, "Coder": cmeta,
                                           "CoderRepair": repair_meta,
                                           "ProviderSession": session.summary()}})
        economics = state.setdefault("economics", {})
        summary = session.summary()
        economics["model_wall_clock_s"] = economics.get("model_wall_clock_s", 0.0) + summary.get("model_wall_clock_s", 0.0)
        economics["eval_wall_clock_s"] = economics.get("eval_wall_clock_s", 0.0) + eval_wall_clock
        economics["total_wall_clock_s"] = economics.get("total_wall_clock_s", 0.0) + (time.monotonic() - round_started)
        economics["model_calls"] = economics.get("model_calls", 0) + summary.get("provider_calls", 0)
        economics["provider_input_tokens"] = economics.get("provider_input_tokens", 0) + summary.get("provider_input_tokens", 0)
        economics["provider_output_tokens"] = economics.get("provider_output_tokens", 0) + summary.get("provider_output_tokens", 0)
        economics["candidates_evaluated"] = economics.get("candidates_evaluated", 0) + eval_count
        economics["candidates_compiled"] = economics.get("candidates_compiled", 0) + compiled_count
        if failure and failure.get("stage") == "env_noisy":
            economics["env_noisy_retries"] = economics.get("env_noisy_retries", 0) + 1
        if failure and failure.get("stage") == "concurrency_race":
            economics["concurrency_failures"] = economics.get("concurrency_failures", 0) + 1
        oracle = state.get("oracle_baseline") or {}
        budget_ns = oracle.get("PyTorch@Budget_ns") or oracle.get("pytorch_budget_ns")
        oracle_ns = oracle.get("PyTorch@Oracle_ns") or oracle.get("pytorch_oracle_ns") or oracle.get("oracle_ns")
        if performance == "confirmed_improvement" and budget_ns is not None and measured is not None \
                and measured < budget_ns and economics.get("first_beat_budget_round") is None:
            economics["first_beat_budget_round"] = state["round"] + 1
        if performance == "confirmed_improvement" and oracle_ns is not None and measured is not None \
                and measured < oracle_ns and economics.get("first_beat_oracle_round") is None:
            economics["first_beat_oracle_round"] = state["round"] + 1
        state["round"] += 1
        (base / "loop/state.json").write_text(json.dumps(state, indent=2) + "\n")
    (base / "loop/report.md").write_text(json.dumps(state, indent=2) + "\n")
    return base
