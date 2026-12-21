"""Explicit experiment settings and immutable inputs for L1 component ablations."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from bench.kernelbench import kernelbench_tasks as tasks


def add_arguments(parser):
    import argparse

    parser.add_argument("--perf-feedback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--roofline-guidance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hw-ceilings", type=Path,
                        help="JSON with measured single-core FP32 and DRAM ceilings")
    parser.add_argument("--supervisor-policy", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--frozen-starts", type=Path,
                        help="manifest of historical starting sources and routes; no search history is imported")
    parser.add_argument("--role-repair-limit", type=int, choices=(0, 1),
                        help="maximum additional calls per role stage; Coder repair shares its stage quota")
    def add(option, *args, **kwargs):
        if option not in parser._option_string_actions:
            parser.add_argument(option, *args, **kwargs)
    add("--topo-mode", choices=("off", "timing_only", "anchor_only", "diag_only", "full"), default="off")
    add("--threads", type=int, default=1)
    add("--numa-placement", choices=("local", "interleave", "auto"), default="local")
    add("--allow-smt", action="store_true", default=False)
    add("--oracle-baseline", type=Path)


def source_identity():
    digest = hashlib.sha256()
    paths = [p for p in (tasks.ROOT / "bench").rglob("*")
             if p.suffix in {".py", ".cpp", ".h", ".json"}]
    paths += list((tasks.ROOT / "tasks").glob("*.py"))
    paths += [tasks.INVENTORY, tasks.ROOT / "doc/01_architecture_and_prompts.md",
              tasks.ROOT / "scripts/hw_probe.py"]
    for path in sorted(set(paths)):
        digest.update(f"{path.relative_to(tasks.ROOT)} {tasks.digest(path)}\n".encode())
    return digest.hexdigest()


def settings(args):
    manifest = getattr(args, "frozen_starts", None)
    ceilings = getattr(args, "hw_ceilings", None)
    return {
        "opening_book": bool(getattr(args, "opening_book", False)),
        "perf_feedback": bool(getattr(args, "perf_feedback", True)),
        "roofline_guidance": bool(getattr(args, "roofline_guidance", True)),
        "hw_ceilings_sha256": tasks.digest(ceilings) if ceilings else None,
        "supervisor_policy": getattr(args, "supervisor_policy", "adaptive"),
        "role_repair_limit": getattr(args, "role_repair_limit", None),
        "frozen_starts_sha256": tasks.digest(manifest) if manifest else None,
        "topo_mode": getattr(args, "topo_mode", "off"),
        "threads": getattr(args, "threads", 1),
        "cores": getattr(args, "cores", ""),
        "numa_placement": getattr(args, "numa_placement", "local"),
        "allow_smt": bool(getattr(args, "allow_smt", False)),
        "oracle_baseline": str(getattr(args, "oracle_baseline", None)) if getattr(args, "oracle_baseline", None) else None,
        "source_sha256": source_identity(),
    }


def topo_projection(request, mode, *, anchor=None, xray=None):
    """Apply the deterministic visibility projection for the four topo conditions."""
    if mode in (None, "off", "timing_only"):
        request["input"].pop("topology_anchor", None)
        request["input"].pop("topo_xray", None)
    elif mode == "anchor_only":
        request["input"]["topology_anchor"] = anchor
        request["input"].pop("topo_xray", None)
    elif mode in ("diag_only", "full"):
        request["input"]["topology_anchor"] = anchor
        request["input"]["topo_xray"] = xray
    else:
        raise ValueError(f"unknown topo mode {mode}")
    return request


def add_execution_policy_schema(schema, tiers):
    if not isinstance(schema, dict) or not tiers:
        return schema
    definitions = schema.get("$defs")
    if isinstance(definitions, dict):
        definitions.pop("ExecutionPolicy", None)
        if not definitions:
            schema.pop("$defs", None)
    properties = schema.setdefault("properties", {})
    policy_obj = {
        "type": "object", "additionalProperties": False,
        "properties": {"active_threads": {"type": "integer", "enum": list(tiers)},
                       "numa_placement": {"type": "string", "enum": ["local", "interleave", "auto"]},
                       "schedule_hint": {"type": "string", "enum": ["static", "guided", "dynamic", "custom"]}},
        "required": ["active_threads", "numa_placement", "schedule_hint"]}
    properties["execution_policy"] = {"anyOf": [policy_obj, {"type": "null"}]}
    return schema


def remove_execution_policy_schema(schema):
    if not isinstance(schema, dict):
        return schema
    schema.get("properties", {}).pop("execution_policy", None)
    if isinstance(schema.get("required"), list):
        schema["required"] = [item for item in schema["required"] if item != "execution_policy"]
    definitions = schema.get("$defs")
    if isinstance(definitions, dict):
        definitions.pop("ExecutionPolicy", None)
        if not definitions:
            schema.pop("$defs", None)
    return schema


def load_hw_ceilings(path, *, expected_sha256=None):
    if path is None:
        return None
    payload = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("hardware ceilings changed after recording experiment settings")
    data = json.loads(payload)
    ceilings = {}
    for key in ("peak_fp32_gflops", "dram_bandwidth_gbps"):
        value = data.get(key) if isinstance(data, dict) else None
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError(f"hardware ceiling {key} must be a finite positive number")
        ceilings[key] = value
    return ceilings


def without_roofline_guidance(diagnostics):
    """Project compact model diagnostics without changing recorded evidence."""
    def project(record):
        if not isinstance(record, dict):
            return record
        return {key: value for key, value in record.items() if key != "roofline_gap"}

    return {**diagnostics, "start": project(diagnostics["start"]),
            "recent": [project(record) for record in diagnostics["recent"]]}


def without_perf(request):
    """Project model inputs only; the Harness and raw diagnostics remain intact."""
    def project(value):
        if isinstance(value, dict):
            if value.get("rules") and isinstance(value["rules"], dict):
                return {key: project(item) for key, item in value.items()
                        if key != "rules"} | {"rules": {"interpretation": value["rules"].get("interpretation")}}
            return {key: project(item) for key, item in value.items()
                    if key not in {"perf", "perf_comparison", "pmu_comparison", "comparison"}}
        if isinstance(value, list):
            return [project(item) for item in value]
        return value

    result = deepcopy(request)
    result["input"] = project(result["input"])
    result["system"] += (
        "\nHardware-counter feedback is withheld in this run. Use the supplied timing, "
        "correctness and failure evidence; do not invent counter measurements."
    )
    return result


def fixed_dispatch(round_number):
    planner = "P1" if round_number % 2 else "P2"
    focus = ("Optimize computation within the bound route." if planner == "P1"
             else "Optimize memory access and layout within the bound route.")
    return {"planner": planner, "focus": focus,
            "diagnosis": "Fixed P1/P2 alternation; Harness route-switch rule remains active."}


def frozen_start(problem, manifest_path):
    """Validate a copied source against the selected baseline, never its final best."""
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest["inventory_sha256"] != tasks.digest(tasks.INVENTORY):
        raise ValueError("frozen start inventory differs")
    row = manifest["tasks"][str(problem)]
    if (row["problem"] != problem or row["task"] != tasks.contract(problem)["task"] or
            row["task_source_sha256"] != tasks.entry(problem)["source"]["sha256"]):
        raise ValueError("frozen start task differs")
    source = (manifest_path.parent / row["source"]).resolve()
    if tasks.digest(source) != row["source_sha256"]:
        raise ValueError("frozen start source differs")
    language = {".cpp": "cpp", ".c": "c"}.get(source.suffix)
    if language != row["language"]:
        raise ValueError("frozen start language differs")
    return row, source
