"""Compact, deterministic topology and parallelism diagnostics."""
from __future__ import annotations

import re


def _profile(hardware):
    return hardware.get("profile", hardware) if isinstance(hardware, dict) else {}


def _nodes(cpus):
    nodes = set()
    for cpu in cpus or []:
        if isinstance(cpu, dict):
            node = cpu.get("node")
        else:
            node = None
        if node is not None:
            nodes.add(int(node))
    return nodes


def _cpu_node_map(hardware):
    profile = _profile(hardware)
    cpu = profile.get("cpu", profile.get("memory", {}))
    numa = cpu.get("numa", {})
    mapping = {}
    if isinstance(numa, dict):
        for raw_node, raw_range in numa.items():
            match = re.search(r"(\d+)$", str(raw_node))
            if not match:
                continue
            node = int(match.group(1))
            for part in str(raw_range).split(','):
                first, sep, last = part.strip().partition('-')
                if first.isdigit():
                    end = int(last) if sep and last.isdigit() else int(first)
                    mapping.update({cpu_id: node for cpu_id in range(int(first), end + 1)})
    elif isinstance(numa, list):
        for item in numa:
            if isinstance(item, dict) and "cpu" in item and "node" in item:
                mapping[int(item["cpu"])] = int(item["node"])
    return mapping


def topology_anchor(hardware, budget_cores, *, ceilings=None):
    profile = _profile(hardware)
    cpu = profile.get("cpu", profile.get("memory", {}))
    cores = list(budget_cores) if not isinstance(budget_cores, int) else list(range(budget_cores))
    node_map = _cpu_node_map(hardware)
    nodes = {node_map[core] for core in cores if isinstance(core, int) and core in node_map}
    nodes |= _nodes(cores)
    nodes |= _nodes(cpu.get("available_cpus_detail", []))
    if not nodes:
        nodes = {0} if len(cores) <= 40 else {0, 1}
    distance = "single_numa_dist10" if len(nodes) == 1 else "dual_die_dist15" if len(nodes) == 2 else "multi_socket_dist20"
    caches = {}
    for item in cpu.get("caches", []) or []:
        if not isinstance(item, dict):
            continue
        level = str(item.get("level"))
        if level == "1" and str(item.get("type", "")).lower() != "data":
            continue
        caches[level] = item.get("size")
    constants = {"peak_fp32_gflops": 95.7, "dram_bandwidth_gbps": 40.6,
                 "numa_bandwidth_saturation_gbps": "~110–130",
                 "distance_bandwidth_coefficients": {"10": 1.0, "15": .97, "20": .33},
                 "fmmla_vs_fmla": "0.45x"}
    if ceilings:
        constants.update({k: v for k, v in ceilings.items() if k in constants})
    return {"budget_threads": len(cores), "numa_nodes": sorted(nodes), "topology": distance,
            "physical_cores_only": True, "l1d_bytes": caches.get("1"), "l2_bytes": caches.get("2"),
            "l3_bytes": caches.get("3"), "l3_line_bytes": 128, "constants": constants}


def audit_parallel_source(source, *, active_threads):
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    schedules = re.findall(r"\bschedule\s*\(\s*([a-zA-Z_]+)", clean)
    return {"active_threads": active_threads,
            "has_omp_parallel": bool(re.search(r"#\s*pragma\s+omp\s+parallel|omp_set_num_threads", clean)),
            "schedule_types": sorted(set(schedules)),
            "atomic_or_critical_count": len(re.findall(r"#\s*pragma\s+omp\s+(?:atomic|critical)", clean)),
            "barrier_count": len(re.findall(r"#\s*pragma\s+omp\s+barrier", clean)),
            "has_128b_alignment": bool(re.search(r"alignas\s*\(\s*128\s*\)|128\s*[-+*/]?\s*padding|padding[^\n]{0,30}128", clean))}


def allowed_thread_tiers(budget_cores):
    if isinstance(budget_cores, str):
        count = 0
        for part in budget_cores.split(','):
            first, sep, last = part.partition('-')
            if first.isdigit():
                count += (int(last) - int(first) + 1) if sep and last.isdigit() else 1
    else:
        count = len(budget_cores) if not isinstance(budget_cores, int) else budget_cores
    return sorted({tier for tier in (1, 8, 16, 32, 40, count) if tier <= count})


def resolve_execution_policy(policy, budget_cores, *, hardware=None):
    policy = policy or {}
    tiers = allowed_thread_tiers(budget_cores)
    threads = policy.get("active_threads")
    if threads not in tiers:
        raise ValueError(f"active_threads must be one of {tiers}")
    placement = policy.get("numa_placement", "local")
    if placement not in {"local", "interleave", "auto"}:
        raise ValueError("invalid numa_placement")
    cores = list(budget_cores) if not isinstance(budget_cores, str) else list(range(_count_cores(budget_cores)))
    node_map = _cpu_node_map(hardware) if hardware is not None else {}
    if threads <= 40 and node_map and all(isinstance(core, int) for core in cores):
        grouped = {}
        for core in cores:
            grouped.setdefault(node_map.get(core), []).append(core)
        candidates = [group for node, group in grouped.items() if node is not None and len(group) >= threads]
        if candidates:
            cores = candidates[0]
    selected = cores[:threads]
    return {"active_threads": threads, "numa_placement": placement,
            "schedule_hint": policy.get("schedule_hint", "static"),
            "active_cores": selected}


def _count_cores(value):
    total = 0
    for part in value.split(','):
        first, sep, last = part.partition('-')
        if first.isdigit():
            total += int(last) - int(first) + 1 if sep and last.isdigit() else 1
    return total


def summarize_topo_xray(result, source, *, budget_threads, active_threads, anchor, task_metrics=None):
    result = result or {}
    audit = audit_parallel_source(source, active_threads=active_threads)
    gate = result.get("concurrency_gate") or {}
    failure = result.get("failure") or {}
    failure_stage = failure.get("stage")
    binary = (result.get("candidate", {}) or {}).get("binary_xray") or result.get("binary_xray") or {}
    candidate_ns = result.get("candidate_median_ns") or result.get("timing", {}).get("candidate_median_ns")
    alt_ns = gate.get("alt_probe_ns") or result.get("alt_probe_ns")
    half_speedup = alt_ns / candidate_ns if alt_ns and candidate_ns else None
    alt_threads = max(1, active_threads // 2)
    efficiency = half_speedup / (active_threads / alt_threads) if half_speedup else None
    metrics = task_metrics or {}
    family = metrics.get("family", "")
    roofline = metrics.get("roofline_gap", {}) or {}
    bandwidth_bound = family in {"activation", "elementwise", "normalization", "memory"} \
        or roofline.get("limiting_regime") == "memory" or roofline.get("regime") == "memory"
    if gate and gate.get("repeat_consistent") is False or failure_stage == "concurrency_race":
        diagnosis = "concurrency_race"
    elif result.get("status") == "failed" or failure:
        diagnosis = {"compile": "compile_failed", "correctness": "correctness_failed"}.get(
            failure_stage, "eval_failed")
    elif not audit["has_omp_parallel"] and active_threads > 1:
        diagnosis = "missing_parallelism"
    elif (binary.get("status") == "ok" or ("candidate" not in result and "binary_xray" in result)) \
            and (binary.get("hot_loop_spills") or 0) > 0:
        diagnosis = "hot_loop_spills"
    elif audit["atomic_or_critical_count"]:
        diagnosis = "atomic_contention"
    elif bandwidth_bound and active_threads > 16 and half_speedup is not None and half_speedup < 1.05:
        diagnosis = "oversubscribed_bandwidth"
    elif half_speedup is not None and half_speedup < 1.05:
        diagnosis = "sync_or_scaling_collapse"
    elif binary.get("hot_loop_fmla_ratio", 0) and binary.get("hot_loop_fmla_ratio", 0) > .25:
        diagnosis = "compute_microkernel_bound"
    else:
        diagnosis = "ok"
    return {"source_audit": audit, "concurrency_gate": gate,
            "half_thread_speedup": half_speedup, "marginal_scaling_efficiency": efficiency,
            "bottleneck_diagnosis": diagnosis}
