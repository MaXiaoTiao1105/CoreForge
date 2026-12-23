"""Small, explicit V1 causal-ablation controls.

The default values preserve the V1 path.  This module only changes model-facing
views or the selected start source when an explicit ablation flag is supplied.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

_PERF_KEYS = {"perf", "perf_comparison", "pmu_comparison", "comparison"}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--opening-book", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--perf-feedback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--route-switch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--supervisor-policy", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--frozen-starts", type=Path)
    parser.add_argument("--driver-cache", type=Path)
    parser.add_argument("--workflow-mode", choices=("coreforge", "single-agent"), default="coreforge")


def config(args) -> dict:
    frozen = getattr(args, "frozen_starts", None)
    frozen_hash = None
    if frozen is not None:
        frozen_hash = hashlib.sha256(Path(frozen).read_bytes()).hexdigest()
    return {
        "opening_book": bool(getattr(args, "opening_book", True)),
        "perf_feedback": bool(getattr(args, "perf_feedback", True)),
        "route_switch": bool(getattr(args, "route_switch", True)),
        "supervisor_policy": getattr(args, "supervisor_policy", "adaptive"),
        "frozen_starts_sha256": frozen_hash,
        "driver_cache": str(getattr(args, "driver_cache", None)) if getattr(args, "driver_cache", None) else None,
        "workflow_mode": getattr(args, "workflow_mode", "coreforge"),
    }


def _strip_perf(value):
    if isinstance(value, dict):
        return {key: _strip_perf(item) for key, item in value.items() if key not in _PERF_KEYS}
    if isinstance(value, list):
        return [_strip_perf(item) for item in value]
    return value


def model_request(request: dict, args) -> dict:
    """Return the model-facing request view, leaving the caller's request untouched."""
    result = copy.deepcopy(request)
    if not bool(getattr(args, "perf_feedback", True)):
        result["input"] = _strip_perf(result.get("input", {}))
        result["system"] = result.get("system", "") + (
            "\nThis ablation does not provide hardware performance counters. "
            "Do not invent PMU values or comparisons."
        )
    if (not bool(getattr(args, "route_switch", True))
            and result.get("role") == "Supervisor"):
        result["system"] = result.get("system", "") + (
            "\nThis ablation forbids route switching. Keep the bound start route and choose action=continue."
        )
        schema = result.get("output_schema")
        if isinstance(schema, dict):
            properties = schema.get("properties", {})
            action = properties.get("action")
            if isinstance(action, dict):
                action["enum"] = ["continue"]
    return result


def fixed_planner(round_number: int) -> str:
    return "P1" if round_number % 2 == 1 else "P2"


def fixed_focus(planner: str) -> str:
    return ("Optimize computation within the bound route." if planner == "P1"
            else "Optimize memory access and layout within the bound route.")


def _items(manifest):
    if isinstance(manifest, dict):
        return manifest.get("items") or manifest.get("tasks") or []
    return manifest


def load_frozen_start(manifest_path, problem: int, contract: dict):
    """Load and verify one Step 1A-style frozen start entry."""
    path = Path(manifest_path).resolve()
    data = json.loads(path.read_text())
    item = next((row for row in _items(data) if int(row.get("problem")) == problem), None)
    if item is None:
        raise ValueError(f"frozen start manifest has no problem {problem}")
    expected_task = contract["task"]
    if item.get("task") not in (None, expected_task, f"L1/{problem:02d}", f"L1/{problem:03d}"):
        raise ValueError(f"frozen start task mismatch for {problem}: {item.get('task')}")
    source_ref = item.get("start_file") or item.get("source_file")
    if not source_ref:
        raise ValueError(f"frozen start source is missing for {problem}")
    source = Path(source_ref)
    if not source.is_absolute():
        source = (path.parent / source).resolve()
    if not source.is_file():
        # Step 1A manifests may name frozen_sources/... while being copied beside it.
        candidates = [path.parent / "frozen_sources" / source.name,
                     path.parent.parent / "v1_paper_rebench_prep_01" / "frozen_sources" / source.name]
        candidate = next((item.resolve() for item in candidates if item.is_file()), source)
        source = candidate
    if not source.is_file():
        raise ValueError(f"frozen start source is missing for {problem}: {source}")
    expected_sha = item.get("start_sha256") or item.get("source_sha256")
    actual_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(f"frozen start SHA mismatch for {problem}: expected {expected_sha}, got {actual_sha}")
    language = item.get("start_language") or ("c" if source.suffix == ".c" else "cpp")
    if language not in ("c", "cpp"):
        raise ValueError(f"unsupported frozen start language: {language}")
    route = item.get("start_route") or item.get("route") or item.get("algorithm")
    return {"source": source, "source_sha256": actual_sha, "language": language,
            "route": copy.deepcopy(route), "task": expected_task, "problem": problem}
