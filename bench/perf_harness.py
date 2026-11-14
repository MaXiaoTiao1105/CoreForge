#!/usr/bin/env python3
"""Small, optional Linux perf wrapper used by the GEMM harness.

Perf is diagnostic evidence only: permissions, unavailable counters, and an
absent executable become an explicit ``unknown`` record and never invalidate a
correctness or timing result.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from typing import Any


EVENTS = ("cycles", "instructions", "cache-misses", "branches", "branch-misses", "task-clock")


def _number(value: str) -> int | float | None:
    value = value.strip().replace(",", "")
    if value in {"", "<not counted>", "<not supported>", "<not available>"}:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def parse_stat(stderr: str) -> dict[str, Any]:
    """Parse ``perf stat -x,`` output without depending on locale text."""
    events: dict[str, int | float | None] = {}
    for line in stderr.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3:
            continue
        value, unit, event = fields[:3]
        if event in EVENTS:
            events[event] = _number(value)
    if not events:
        return {"status": "unknown", "reason": stderr.strip()[-500:] or "perf emitted no counters"}
    return {"status": "ok", "events": events}


def collect(command: list[str], *, timeout: float, env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run one command under perf, returning a bounded diagnostic record."""
    executable = shutil.which("perf")
    if not executable:
        return {"status": "unknown", "reason": "perf executable not found"}
    merged = os.environ.copy()
    if env:
        merged.update(env)
    try:
        completed = subprocess.run(
            [executable, "stat", "-x,", "-e", ",".join(EVENTS), "--", *command],
            capture_output=True, text=True, timeout=timeout, env=merged)
    except subprocess.TimeoutExpired:
        return {"status": "unknown", "reason": f"perf command timed out after {timeout:g}s"}
    except OSError as exc:
        return {"status": "unknown", "reason": str(exc)[:500]}
    parsed = parse_stat(completed.stderr)
    parsed["returncode"] = completed.returncode
    parsed["scope"] = "whole driver process: includes startup, loading, warmup and measured calls; not kernel-only"
    match = re.search(r"BENCH_SAMPLE ns_per_iter=([0-9.eE+-]+) iters=(\d+)", completed.stdout)
    if match:
        parsed["measured_iterations"] = int(match.group(2))
        parsed["total_kernel_calls"] = 3 * int(match.group(2)) + 3
    parsed["comparison_rule"] = "Raw totals from adaptive samples cannot be directly compared as per-call work or prove a kernel bottleneck."
    if completed.returncode and parsed.get("status") == "ok":
        parsed["status"] = "unknown"
        parsed["reason"] = (completed.stderr or completed.stdout or
                             f"wrapped command exited {completed.returncode}")[-500:]
    return parsed
