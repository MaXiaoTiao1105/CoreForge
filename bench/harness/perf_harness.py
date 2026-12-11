#!/usr/bin/env python3
"""Optional region-controlled perf-stat diagnostics; never admission evidence."""
from __future__ import annotations
import math
import os
import re
import signal
import shutil
import statistics
import subprocess
from bench.harness.diagnostics import compact_error
from typing import Any

# Small portable set, verified individually on the target. Generic cache-misses
# remains PMU-defined; it is not a byte count or proof of memory bandwidth limits.
EVENTS = ("cycles", "instructions", "cache-misses", "L1-dcache-load-misses", "l2d_cache_refill")
PROTOCOL = "perf_region_v1"

def _number(value):
    try:
        number = float(value.strip())
        return number if math.isfinite(number) else None
    except ValueError:
        return None

def parse_stat(stderr):
    events, quality = {}, {}
    for line in stderr.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 3 or fields[2] not in EVENTS + ("task-clock",):
            continue
        value, _, event = fields[:3]
        events[event] = _number(value)
        running = _number(fields[4]) if len(fields) > 4 else None
        quality[event] = {"running_percent": running,
                          "status": "usable" if events[event] is not None and running is not None and running >= 99.0 else "unknown"}
    if not events:
        return {"status": "unknown", "reason": compact_error(stderr.strip()) or "perf emitted no counters"}
    return {"status": "ok", "events": events, "quality": quality}

def collect(command, *, timeout, env=None, context=None, source_sha256=None):
    """Three fixed-size batches; enable/disable handshakes exclude startup/warmup.

    The gated region includes loop/call and control-boundary overhead. This is
    warmed end-to-end operator work (including internal allocation/packing), not
    an isolated assembly microkernel. Small kernels can be overhead dominated.
    """
    executable = shutil.which("perf")
    base = {"protocol": PROTOCOL, "context": context or {}, "source_sha256": source_sha256,
            "scope": "3 warmed batches of 8 full operator calls; startup/loading/warmup/output excluded; loop/call/control-boundary overhead included",
            "limitation": "PMU-defined cache events; no bandwidth, stall-cause or spill proof. Small kernels may be overhead dominated.",
            "comparison_rule": "Compare per-call medians only with matching protocol/context, all batches and usable event quality; differences are diagnostic associations, not causal proof."}
    if not executable:
        return {**base, "status": "unknown", "reason": "perf executable not found"}
    samples = []
    for _ in range(3):
        ctl_r, ctl_w = os.pipe(); ack_r, ack_w = os.pipe()
        merged = os.environ.copy(); merged.update(env or {})
        merged.update(CF_PERF_CTL=str(ctl_w), CF_PERF_ACK=str(ack_r), LC_ALL="C")
        try:
            with subprocess.Popen([executable, "stat", "--delay=-1", "--control", f"fd:{ctl_r},{ack_w}",
                "-x,", "-e", ",".join(EVENTS), "--", *command],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=merged,
                pass_fds=(ctl_r, ctl_w, ack_r, ack_w), start_new_session=True) as process:
                try:
                    stdout, stderr = process.communicate(timeout=timeout)
                except BaseException:
                    # perf's operator child must not survive a diagnostic timeout
                    # and compete with subsequent reference/candidate measurements.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.communicate()
                    raise
                completed = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
            parsed = parse_stat(completed.stderr)
            marker = re.search(r"PERF_REGION iterations=(\d+) warmups=3", completed.stdout)
            if completed.returncode or marker is None or int(marker[1]) != 8:
                return {**base, "status": "unknown", "reason": "region collection failed", "returncode": completed.returncode,
                        "detail": compact_error(completed.stderr + completed.stdout)}
            samples.append(parsed)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {**base, "status": "unknown", "reason": f"region collection failed: {type(exc).__name__}"}
        finally:
            for fd in (ctl_r, ctl_w, ack_r, ack_w): os.close(fd)
    per_call, quality, spread = {}, {}, {}
    for event in EVENTS:
        values = [s.get("events", {}).get(event) for s in samples]
        usable = all(s.get("quality", {}).get(event, {}).get("status") == "usable" for s in samples)
        quality[event] = {"status": "usable" if usable else "unknown",
                          "running_percent": [s.get("quality", {}).get(event, {}).get("running_percent") for s in samples]}
        per_call[event] = statistics.median(values) / 8 if usable else None
        spread[event] = ([min(values)/8, max(values)/8] if usable else None)
    if all(quality[e]["status"] == "usable" for e in ("cycles", "instructions")) and per_call['cycles']:
        ipc = per_call['instructions']/per_call['cycles']
    else: ipc = None
    return {**base, "status": "ok" if any(v is not None for v in per_call.values()) else "unknown",
            "iterations_per_batch": 8, "batches": samples, "per_call": per_call,
            "per_call_range": spread, "quality": quality, "ipc_ratio_of_medians": ipc}

def compare(parent, candidate):
    """Only compare matching gated workloads. Legacy process totals stay unknown."""
    if (parent.get("protocol") != PROTOCOL or candidate.get("protocol") != PROTOCOL
            or not parent.get("context") or parent.get("context") != candidate.get("context")
            or parent.get("status") != "ok" or candidate.get("status") != "ok"):
        return {"status": "unknown", "reason": "missing, legacy or mismatched region/context/quality"}
    changes = {}
    for event in EVENTS:
        a, b = parent.get('per_call', {}).get(event), candidate.get('per_call', {}).get(event)
        if (a and b is not None and parent.get('quality', {}).get(event, {}).get('status') == 'usable'
                and candidate.get('quality', {}).get(event, {}).get('status') == 'usable'):
            changes[event] = {"parent": a, "candidate": b, "change_percent": 100*(b/a-1)}
    return {"status": "comparable" if changes else "unknown", "events": changes,
            "interpretation": "Descriptive diagnostic differences; timing acceptance and causal hypothesis support are separate."}


def compact(record):
    """Keep raw per-batch counters on disk; role inputs get derived evidence."""
    if not isinstance(record, dict):
        return record
    return {k: compact(v) if isinstance(v, dict) else v for k, v in record.items() if k != "batches"}
