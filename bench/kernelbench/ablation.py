"""Explicit experiment settings and immutable inputs for L1 component ablations."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from bench.kernelbench import kernelbench_tasks as tasks


def add_arguments(parser):
    import argparse

    parser.add_argument("--perf-feedback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--supervisor-policy", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--frozen-starts", type=Path,
                        help="manifest of historical starting sources and routes; no search history is imported")
    parser.add_argument("--role-repair-limit", type=int, choices=(0, 1),
                        help="maximum additional calls per role stage; Coder repair shares its stage quota")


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
    return {
        "opening_book": bool(getattr(args, "opening_book", False)),
        "perf_feedback": bool(getattr(args, "perf_feedback", True)),
        "supervisor_policy": getattr(args, "supervisor_policy", "adaptive"),
        "role_repair_limit": getattr(args, "role_repair_limit", None),
        "frozen_starts_sha256": tasks.digest(manifest) if manifest else None,
        "source_sha256": source_identity(),
    }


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
