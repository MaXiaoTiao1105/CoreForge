#!/usr/bin/env python3
"""Run one public KernelShift definition through the official evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.kernelshift import KernelShiftAdapter, KernelShiftConfig, KernelShiftError


def _axes(value: Optional[str]) -> Optional[Dict[str, int]]:
    if value is None:
        return None
    result: Dict[str, int] = {}
    for item in value.split(","):
        name, separator, raw = item.partition("=")
        if not separator or not name.strip():
            raise ValueError("--workload-axes must use name=value pairs")
        result[name.strip()] = int(raw.strip())
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--definition", required=True)
    parser.add_argument("--solution")
    parser.add_argument("--seed-solution")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--author", default="coreforge")
    parser.add_argument("--isa")
    parser.add_argument("--baseline-author")
    parser.add_argument("--collect-baseline", action="store_true")
    parser.add_argument("--workload-axes")
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--timeout-seconds", type=float, default=1200.0)
    args = parser.parse_args(argv)

    if args.source is not None and (args.solution or not args.seed_solution):
        parser.error("--source requires --seed-solution and cannot be combined with --solution")
    if args.source is None and not args.solution:
        parser.error("provide --solution or --source with --seed-solution")

    adapter = KernelShiftAdapter(
        KernelShiftConfig(
            repo_root=args.repo_root.resolve(),
            dataset_root=args.dataset_root.resolve(),
            dataset=args.dataset,
            isa=args.isa,
            baseline_author=args.baseline_author,
            python_executable=args.python_executable,
            timeout_seconds=args.timeout_seconds,
        ),
        run_root=args.run_root.resolve() if args.run_root else None,
        output_dir=args.output_dir.resolve() if args.output_dir else None,
    )
    solution = args.solution
    if args.source is not None:
        solution = adapter.materialize_candidate(
            definition=args.definition,
            seed_solution=args.seed_solution,
            source=args.source.read_text(encoding="utf-8"),
            author=args.author,
        )["name"]
    result = adapter.benchmark(
        definition=args.definition,
        solution=solution,
        workload_axes=_axes(args.workload_axes),
        collect_baseline=args.collect_baseline,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KernelShiftError, OSError, ValueError) as exc:
        print(f"KernelShift evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
