#!/usr/bin/env python3
"""Run the fixed route-switch sequence against a real admission state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import route_state


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission-state", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--round-budget", type=int, required=True)
    args = parser.parse_args(argv)
    admission = json.loads(args.admission_state.read_text())
    rounds = json.loads((ROOT / "tasks/GEMM_01_route_sequence.json").read_text())
    state = route_state.initialize(admission, round_budget=args.round_budget)
    for decisions in rounds:
        state = route_state.apply_round(state, decisions)
    assert state["round"] == 4
    assert state["workloads"]["square_256"]["no_improvement_streak"] == 0
    assert state["workloads"]["decode_1x4096"]["must_switch_route"]
    assert state["workloads"]["tall_1024x256"]["must_switch_route"]
    assert state["workloads"]["tail_257x319x127"]["must_switch_route"]
    route_state.save(args.output_dir, state)
    print(json.dumps({"round": state["round"], "output": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
