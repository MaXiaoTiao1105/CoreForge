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


def topology_anchor(hardware, budget_cores, *, ceilings=None):
    profile = _profile(hardware)
    cpu = profile.get("cpu", profile.get("memory", {}))
    cores = list(budget_cores) if not isinstance(budget_cores, int) else list(range(budget_cores))
    nodes = _nodes(cpu.get("available_cpus_detail", [])) or set(cpu.get("numa", []) or [])
    if not nodes:
        nodes = {0} if len(cores) <= 40 else {0, 1}
    distance = "single_numa_dist10" if len(nodes) == 1 else "dual_die_dist15" if len(nodes) == 2 else "multi_socket_dist20"
    caches = {str(item.get("level")): item.get("size") for item in cpu.get("caches", []) if isinstance(item, dict)}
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


def resolve_execution_policy(policy, budget_cores):
    policy = policy or {}
    tiers = allowed_thread_tiers(budget_cores)
    threads = policy.get("active_threads")
    if threads not in tiers:
        raise ValueError(f"active_threads must be one of {tiers}")
    placement = policy.get("numa_placement", "local")
    if placement not in {"local", "interleave", "auto"}:
        raise ValueError("invalid numa_placement")
    cores = list(budget_cores)
    if threads <= 40:
        first_node = None
        for core in cores:
            node = core.get("node") if isinstance(core, dict) else None
            if first_node is None and node is not None:
                first_node = node
            if first_node is None or node == first_node:
                continue
        if any(isinstance(c, dict) and c.get("node") is not None for c in cores):
            node = next(c.get("node") for c in cores if isinstance(c, dict) and c.get("node") is not None)
            cores = [c for c in cores if not isinstance(c, dict) or c.get("node") == node]
    selected = cores[:threads]
    return {"active_threads": threads, "numa_placement": placement,
            "schedule_hint": policy.get("schedule_hint", "static"),
            "active_cores": selected}


def summarize_topo_xray(result, source, *, budget_threads, active_threads, anchor, task_metrics=None):
    result = result or {}
    audit = audit_parallel_source(source, active_threads=active_threads)
    gate = result.get("concurrency_gate", {})
    binary = result.get("binary_xray", {})
    candidate_ns = result.get("candidate_median_ns") or result.get("timing", {}).get("candidate_median_ns")
    alt_ns = result.get("alt_probe_ns")
    half_speedup = alt_ns / candidate_ns if alt_ns and candidate_ns else None
    alt_threads = max(1, active_threads // 2)
    efficiency = half_speedup / (active_threads / alt_threads) if half_speedup else None
    family = (task_metrics or {}).get("family", "")
    if gate and gate.get("repeat_consistent") is False:
        diagnosis = "concurrency_race"
    elif not audit["has_omp_parallel"] and active_threads > 1:
        diagnosis = "missing_parallelism"
    elif binary.get("hot_loop_spills", 0):
        diagnosis = "hot_loop_spills"
    elif audit["atomic_or_critical_count"]:
        diagnosis = "atomic_contention"
    elif family in {"activation", "normalization", "memory"} and active_threads > 16 and half_speedup is not None and half_speedup < 1.05:
        diagnosis = "oversubscribed_bandwidth"
    elif half_speedup is not None and half_speedup < 1.05:
        diagnosis = "sync_or_scaling_collapse"
    elif binary.get("hot_loop_fmla_ratio", 0) and binary.get("hot_loop_fmla_ratio", 0) > .25:
        diagnosis = "compute_microkernel_bound"
    else:
        diagnosis = "ok"
    return {"anchor": anchor, "source_audit": audit, "concurrency_gate": gate,
            "half_thread_speedup": half_speedup, "marginal_scaling_efficiency": efficiency,
            "bottleneck_diagnosis": diagnosis}
