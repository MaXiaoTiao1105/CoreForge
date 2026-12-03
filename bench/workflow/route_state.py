#!/usr/bin/env python3
"""Maintain per-workload route state for the hand-written search loop.

This module is deliberately independent from candidate admission. Admission owns
correctness, timing, and the start/exploration/best source snapshots; this module
only records which route was tried, which admitted version was used as its parent,
and whether the next round must switch routes.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


SCHEMA_VERSION = 1
NO_IMPROVEMENT_LIMIT = 2
PARENT_SELECTORS = ("start", "best", "exploration")
OUTCOMES = frozenset({
    "confirmed_improvement",
    "declined",
    "coder_blocked",
    "invalid_candidate",
    "measurement_failed",
    "not_faster",
    "improvement_unconfirmed",
    "same_as_best",
    "not_evaluated",
})


class RouteStateError(ValueError):
    """Raised when a hand-written route decision violates the state contract."""


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise RouteStateError(f"{field} must be a nonempty string")
    return value.strip()


def _versions(row, label):
    if not isinstance(row, dict):
        raise RouteStateError(f"workload {label} state must be an object")
    versions = {key: row.get(key) for key in PARENT_SELECTORS}
    if any(not isinstance(value, str) or not value for value in versions.values()):
        raise RouteStateError(f"workload {label} has incomplete version state")
    return versions


def initialize(admission_state, *, round_budget):
    """Create route state from an existing admission state.

    The three version selectors are copied per workload. Later route transitions
    never mutate them, so a slow exploration candidate cannot replace the best.
    """
    if type(round_budget) is not int or round_budget <= 0:
        raise RouteStateError("round budget must be a positive integer")
    if not isinstance(admission_state, dict) or not isinstance(admission_state.get("workloads"), dict):
        raise RouteStateError("admission state must contain workloads")
    if not admission_state["workloads"]:
        raise RouteStateError("admission state has no workloads")
    workloads = {}
    for label, row in admission_state["workloads"].items():
        label = _text(label, "workload")
        versions = _versions(row, label)
        workloads[label] = {
            "versions": versions,
            "route_id": admission_state.get("initial_algorithm_route", {}).get("route_id"),
            "parent": None,
            "parent_version": None,
            "no_improvement_streak": 0,
            "must_switch_route": False,
            "history": [],
        }
    if admission_state.get("initial_algorithm_route"):
        for row in workloads.values():
            row["algorithm_route"] = deepcopy(admission_state["initial_algorithm_route"])
    return {
        "schema_version": SCHEMA_VERSION,
        "task": admission_state.get("task", "GEMM_01"),
        "round": 0,
        "budget": round_budget,
        "workloads": workloads,
        "history": [],
    }


def _validate_decision(label, decision):
    if not isinstance(decision, dict):
        raise RouteStateError(f"decision for {label} must be an object")
    route_id = _text(decision.get("route_id"), f"{label}.route_id")
    parent = decision.get("parent")
    if parent not in PARENT_SELECTORS:
        raise RouteStateError(f"{label}.parent must be one of {PARENT_SELECTORS}")
    outcome = decision.get("outcome")
    if outcome not in OUTCOMES:
        raise RouteStateError(f"{label}.outcome is unsupported: {outcome!r}")
    display_name = decision.get("display_name", route_id)
    _text(display_name, f"{label}.display_name")
    return route_id, parent, outcome, display_name


def apply_round(state, decisions):
    """Apply one complete round of per-workload hand-written decisions.

    A forced switch is evaluated before any workload state is changed. Therefore
    a malformed or illegal decision leaves the supplied state untouched.
    """
    if not isinstance(state, dict) or state.get("schema_version") != SCHEMA_VERSION:
        raise RouteStateError("unsupported route state")
    current_round = state.get("round")
    budget = state.get("budget")
    if type(current_round) is not int or type(budget) is not int or current_round < 0 or budget <= 0:
        raise RouteStateError("invalid round state")
    if current_round >= budget:
        raise RouteStateError(f"iteration budget exhausted ({budget}); no further round is allowed")
    if not isinstance(decisions, dict) or set(decisions) != set(state.get("workloads", {})):
        raise RouteStateError("one decision is required for every workload")

    checked = {}
    for label, decision in decisions.items():
        row = state["workloads"].get(label)
        if row is None:
            raise RouteStateError(f"unknown workload: {label}")
        route_id, parent, outcome, display_name = _validate_decision(label, decision)
        versions = _versions(row.get("versions"), label)
        parent_version = versions[parent]
        forced = bool(row.get("must_switch_route"))
        previous_route = row.get("route_id")
        if forced:
            if route_id == previous_route:
                raise RouteStateError(f"{label} must switch route after two rounds without improvement")
            if parent not in ("start", "best"):
                raise RouteStateError(f"{label} forced switch must restart from start or best")
            if parent_version == row.get("parent_version") and row.get("parent") not in ("start", "best"):
                raise RouteStateError(f"{label} forced switch must use a prior correct version")
        checked[label] = {
            "route_id": route_id,
            "parent": parent,
            "parent_version": parent_version,
            "outcome": outcome,
            "display_name": display_name,
            "forced_before": forced,
            "route_changed": previous_route is not None and route_id != previous_route,
        }

    updated = deepcopy(state)
    round_record = {"round": current_round + 1, "workloads": {}}
    for label, decision in checked.items():
        row = updated["workloads"][label]
        if decision["outcome"] == "confirmed_improvement":
            streak = 0
        elif decision["route_changed"]:
            streak = 1
        else:
            streak = int(row["no_improvement_streak"]) + 1
        row.update({
            "route_id": decision["route_id"],
            "parent": decision["parent"],
            "parent_version": decision["parent_version"],
            "no_improvement_streak": streak,
            "must_switch_route": streak >= NO_IMPROVEMENT_LIMIT,
        })
        entry = {
            "round": current_round + 1,
            "route_id": decision["route_id"],
            "display_name": decision["display_name"],
            "parent": decision["parent"],
            "parent_version": decision["parent_version"],
            "outcome": decision["outcome"],
            "route_changed": decision["route_changed"],
            "no_improvement_streak": streak,
            "must_switch_route": row["must_switch_route"],
        }
        row["history"].append(entry)
        round_record["workloads"][label] = entry
    updated["round"] = current_round + 1
    updated["history"].append(round_record)
    return updated


def save(directory, state):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = directory / "state.json.tmp"
    temporary.write_text(text)
    temporary.replace(directory / "state.json")
    with (directory / "results.jsonl").open("w") as stream:
        for row in state["history"]:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    lines = [f"# {state['task']} route state", "", f"轮次：{state['round']} / {state['budget']}", "",
             "| workload | route | parent | streak | next action |", "|---|---|---|---:|---|"]
    for label, row in state["workloads"].items():
        action = "必须换路" if row["must_switch_route"] else "可继续当前路线"
        lines.append(f"| {label} | {row['route_id'] or '-'} | {row['parent'] or '-'} | "
                     f"{row['no_improvement_streak']} | {action} |")
    lines += ["", "## 每轮记录", ""]
    for event in state["history"]:
        if "workloads" not in event:
            continue
        for label, row in event["workloads"].items():
            lines.append(f"- round {event['round']} / {label}: {row['outcome']}; "
                         f"route={row['route_id']}; parent={row['parent']}; streak={row['no_improvement_streak']}")
    (directory / "report.md").write_text("\n".join(lines) + "\n")


def load(path):
    """Reload a saved state before continuing a later hand-written round."""
    state = json.loads(Path(path).read_text())
    if (not isinstance(state, dict) or state.get("schema_version") != SCHEMA_VERSION
            or not isinstance(state.get("workloads"), dict)
            or type(state.get("round")) is not int):
        raise RouteStateError("saved route state is malformed")
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission-state", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True,
                        help="JSON array; each item is a per-round workload decision mapping")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--round-budget", type=int, required=True)
    args = parser.parse_args(argv)
    admission = json.loads(args.admission_state.read_text())
    rounds = json.loads(args.decisions.read_text())
    if not isinstance(rounds, list):
        raise RouteStateError("decisions must be a JSON array")
    state = initialize(admission, round_budget=args.round_budget)
    for decisions in rounds:
        state = apply_round(state, decisions)
    save(args.output_dir, state)
    print(json.dumps({"round": state["round"], "workloads": len(state["workloads"])}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RouteStateError) as exc:
        raise SystemExit(f"route state failed: {exc}")
