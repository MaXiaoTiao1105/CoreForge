#!/usr/bin/env python3
"""Collect Linux ARM hardware/toolchain facts and project role-specific JSON views.

Run on the target: python3 scripts/hw_probe.py --target armv8_sve_codex
  -o profiles/armv8_sve_codex/hw_profile.json --roles-out /tmp/role_views.json
No bandwidth/peak calibration is performed. Unknown facts carry explicit reasons.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

# Match the existing Harness; OpenMP is probed separately, not silently enabled.
FIXED_FLAGS = ["-O3", "-march=native", "-D_POSIX_C_SOURCE=200809L"]
ROLES = ("Supervisor", "P1", "P2", "P3", "P4", "Coder")


def command(argv, timeout=30):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                                env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "reason": str(exc)[:500]}
    if result.returncode:
        return {"ok": False, "returncode": result.returncode,
                "reason": (result.stderr or result.stdout or
                           f"exit {result.returncode}")[-500:].strip()}
    return {"ok": True, "stdout": result.stdout.strip()}


def read_text(path, unknown):
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        unknown[str(path)] = str(exc)
        return None


def cpu_list(value):
    cpus = set()
    for part in value.split(","):
        first, sep, last = part.partition("-")
        cpus.update(range(int(first), int(last) + 1) if sep else [int(first)])
    return sorted(cpus)


def format_cpu_list(cpus):
    """Keep role inputs small on targets with hundreds of logical CPUs."""
    ranges = []
    start = end = cpus[0]
    for cpu in cpus[1:]:
        if cpu == end + 1:
            end = cpu
        else:
            ranges.append(str(start) if start == end else f"{start}-{end}")
            start = end = cpu
    ranges.append(str(start) if start == end else f"{start}-{end}")
    return ",".join(ranges)


def linux_cpu(unknown):
    affinity = sorted(os.sched_getaffinity(0))
    root = Path("/sys/devices/system/cpu")
    online_text = read_text(root / "online", unknown)
    online = cpu_list(online_text) if online_text else None
    core_ids = set()
    for cpu in online or []:
        base = root / f"cpu{cpu}" / "topology"
        package = read_text(base / "physical_package_id", unknown)
        core = read_text(base / "core_id", unknown)
        if package is not None and core is not None:
            core_ids.add((package, core))
    caches = []
    # Describe caches of one usable CPU, not misleading socket-wide sums.
    representative = affinity[0] if affinity else None
    for base in sorted((root / f"cpu{representative}" / "cache").glob("index*")):
        caches.append({key: read_text(base / name, unknown) for key, name in (
            ("level", "level"), ("type", "type"), ("size", "size"),
            ("line_bytes", "coherency_line_size"), ("shared_cpu_list", "shared_cpu_list"))})
    if not caches:
        unknown["cpu.caches"] = "No readable sysfs caches for a usable CPU"
    nodes = {}
    for base in sorted(Path("/sys/devices/system/node").glob("node[0-9]*")):
        nodes[base.name] = read_text(base / "cpulist", unknown)
    if not nodes:
        unknown["cpu.numa"] = "No readable sysfs NUMA nodes"
    info = read_text("/proc/cpuinfo", unknown)
    feature_sets = []
    models = set()
    for line in (info or "").splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in ("Features", "flags"):
            feature_sets.append(set(value.split()))
        if sep and key.strip() in ("model name", "CPU part", "CPU implementer", "Hardware"):
            models.add(f"{key.strip()}: {value.strip()}")
    features = sorted(set.intersection(*feature_sets)) if feature_sets else None
    if features is None:
        unknown["isa.os_features"] = "No Features/flags entries in /proc/cpuinfo"
    lscpu = command(["lscpu", "--json"])
    model = None
    fields = {}
    if lscpu["ok"]:
        fields = {item["field"].rstrip(":"): item["data"]
                  for item in json.loads(lscpu["stdout"])["lscpu"]}
        model = fields.get("Model name")
    if not fields.get("Thread(s) per core"):
        unknown["cpu.threads_per_core"] = "lscpu has no threads-per-core information"
    if not model:
        unknown["cpu.model"] = "lscpu has no model name; see identification fields"
    return {"model": model, "identification": sorted(models),
            "logical_cpus_online": online, "logical_cpu_count": len(online) if online else None,
            "threads_per_core": fields.get("Thread(s) per core"),
            "physical_core_count": len(core_ids) if online and len(core_ids) and
            all(str(root / f"cpu{c}" / "topology" / f) not in unknown
                for c in online for f in ("physical_package_id", "core_id")) else None,
            "available_cpus": affinity, "numa": nodes or None,
            "cache_cpu": representative, "caches": caches or None}, features


def compile_run(compiler, language, source, extra_flags=()):
    flags = [*FIXED_FLAGS, "-std=c11" if language == "c" else "-std=c++17", *extra_flags]
    if compiler is None:
        return {"ok": None, "flags": flags, "reason": "Compiler executable not found"}
    with tempfile.TemporaryDirectory(prefix="coreforge-probe-") as directory:
        path = Path(directory) / ("probe.c" if language == "c" else "probe.cpp")
        binary = Path(directory) / "probe"
        path.write_text(source)
        built = command([compiler, *flags, str(path), "-o", str(binary)])
        if not built["ok"]:
            return {**built, "flags": flags, "stage": "compile"}
        ran = command([str(binary)])
        return {**ran, "flags": flags, "stage": "run"}


def toolchain():
    result = {"fixed_flags": FIXED_FLAGS.copy()}
    for language, name in (("c", "gcc"), ("c++", "g++")):
        compiler = shutil.which(name)
        version = command([compiler, "--version"]) if compiler else {
            "ok": False, "reason": f"{name} not found"}
        basic = compile_run(compiler, language, "int main(void) { return 0; }\n")
        omp = compile_run(compiler, language, '''#include <omp.h>
int main(void) {
    int count = 0;
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    #pragma omp parallel reduction(+:count)
    count += 1;
    return count == 2 ? 0 : 1;
}
''', ["-fopenmp"])
        result[language] = {"path": compiler, "version": version, "compile_run": basic,
                            "openmp": omp}
    # Compatibility with bench.py; false is based on failed compilation/execution.
    result["march_native_ok"] = result["c"]["compile_run"]["ok"]
    return result


def arm_isa(architecture, features, compiler):
    arm = architecture in ("aarch64", "arm64")
    result = {"os_features": features, "feature_scope": "intersection of /proc/cpuinfo entries"}
    for name, flag in (("neon", "asimd"), ("sve", "sve"), ("sve2", "sve2")):
        result[name] = {"os_supported": (flag in features) if arm and features is not None else None}
        if not arm or features is None:
            result[name]["reason"] = "ARM Linux feature detection unavailable"
    sources = {
        "neon": '''#include <arm_neon.h>
int main(void) { volatile float x = 2; float32x4_t v = vdupq_n_f32(x);
return vgetq_lane_f32(vaddq_f32(v, v), 0) == 4 ? 0 : 1; }
''',
        "sve": '''#include <arm_sve.h>
#include <sys/prctl.h>
#include <linux/prctl.h>
#include <stdio.h>
int main(void) {
    int vl = prctl(PR_SVE_GET_VL);
    if (vl < 0) return 1;
    unsigned long bytes = svcntb();
    if (bytes != (unsigned long)(vl & PR_SVE_VL_LEN_MASK)) return 2;
    printf("%lu", bytes);
    return 0;
}
'''}
    for name, source in sources.items():
        if result[name]["os_supported"] is True:
            result[name]["compile_run"] = compile_run(compiler, "c", source)
        else:
            result[name]["compile_run"] = {"ok": None, "reason": "Not probed: OS support unconfirmed"}
    test = result["sve"]["compile_run"]
    result["sve"]["vector_length_bytes"] = int(test["stdout"]) if test["ok"] else None
    result["sve"]["vector_length_context"] = (
        "PR_SVE_GET_VL and svcntb in child process inheriting collector settings; "
        "not the hardware maximum or a guarantee for other threads/processes")
    return result


def reference_environment():
    # Isolate import and backend inspection with a timeout; no benchmark is run.
    source = '''import json, torch
print(json.dumps({"version": torch.__version__, "build": torch.__config__.show(),
                  "mkldnn_available": torch.backends.mkldnn.is_available(),
                  "mkl_available": torch.backends.mkl.is_available()}))'''
    result = command([sys.executable, "-c", source], timeout=60)
    if not result["ok"]:
        return {"available": None, "reason": result["reason"]}
    return {"available": True, **json.loads(result["stdout"])}


def collect_profile(target):
    if platform.system() != "Linux":
        raise RuntimeError("Collect on the Linux target; the Mac cannot represent its hardware")
    unknown = {}
    cpu, features = linux_cpu(unknown)
    if cpu["physical_core_count"] is None:
        unknown["cpu.physical_core_count"] = "Incomplete sysfs core topology"
    tools = toolchain()
    profile = {
        "schema_version": 1,
        "target": target, "hostname": platform.node(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "system": {"os": platform.system(), "release": platform.release(),
                   "architecture": platform.machine()},
        "cpu": cpu, "isa": arm_isa(platform.machine(), features, tools["c"]["path"]),
        "toolchain": tools, "reference": reference_environment(),
        "alignment": {"required_bytes": None, "reason": "Kernel ABI has no declared extra alignment"},
        "unknown": unknown,
    }
    # Identifier of this exact snapshot (including time); never use as a task name.
    encoded = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()
    profile["profile_id"] = hashlib.sha256(encoded).hexdigest()
    return profile


def role_view(profile, role, *, threads, available_cpus):
    """Project hardware facts only; prompts/tasks/dynamic history are assembled later.

    Runtime CPUs/threads must be supplied on every call, not taken from old snapshots.
    For a combination card, the caller may request the other needed role's view too.
    """
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    cpus = sorted(set(available_cpus))
    if (isinstance(threads, bool) or not isinstance(threads, int) or threads < 1
            or not cpus or threads > len(cpus) or
            not set(cpus).issubset(profile["cpu"]["available_cpus"])):
        raise ValueError("Invalid threads/CPU set for the collected target resources")
    cpu = profile["cpu"]
    view = {"role": role, "profile_id": profile["profile_id"], "target": profile["target"],
            "system": profile["system"],
            "runtime": {"threads": threads, "cpu_list": format_cpu_list(cpus), "cpu_count": len(cpus)}}
    if role in ("Supervisor", "P1", "P3", "Coder"):
        view["isa"] = {key: value for key, value in profile["isa"].items()
                       if key != "os_features"}
    if role in ("Supervisor", "P4"):
        view["cpu"] = {key: cpu[key] for key in ("logical_cpu_count", "physical_core_count", "threads_per_core", "numa")}
    if role in ("P1", "P2", "P3"):
        view["memory"] = {key: cpu[key] for key in ("cache_cpu", "caches", "numa")}
        view["memory"]["measurements"] = {"value": None, "reason": "Bandwidth/peak calibration deferred"}
    if role in ("P1", "P3", "Coder"):
        view["toolchain"] = profile["toolchain"]
    if role == "Coder":
        view["alignment"] = profile["alignment"]
    # Keep reasons next to unknown hardware fields; no raw lscpu/perf dump.
    view["unknown"] = profile["unknown"]
    return copy.deepcopy(view)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Stable target name, e.g. armv8_sve_codex")
    parser.add_argument("-o", "--out", required=True)
    parser.add_argument("--roles-out", help="Optional role hardware views for inspection")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cores", help="Current runtime CPU set; defaults to collector affinity")
    parser.add_argument("--skip-calibration", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.roles_out and Path(args.roles_out).resolve() == Path(args.out).resolve():
        parser.error("Profile and role views must use different paths")
    profile = collect_profile(args.target)
    cpus = cpu_list(args.cores) if args.cores else sorted(os.sched_getaffinity(0))
    views = {role: role_view(profile, role, threads=args.threads, available_cpus=cpus) for role in ROLES}
    write_json(args.out, profile)
    if args.roles_out:
        write_json(args.roles_out, views)
    print(f"Profile: {args.out}\nID: {profile['profile_id']}")


if __name__ == "__main__":
    main()
