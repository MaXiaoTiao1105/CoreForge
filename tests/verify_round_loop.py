#!/usr/bin/env python3
"""Real ARM round-loop acceptance with fixed candidates and failure fixtures."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cores", default="0")
    parser.add_argument("--hw-profile", default="profiles/armv8_sve_codex/hw_profile.json")
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    common = ["--hw-profile", args.hw_profile, "--cores", args.cores]
    admission = directory / "admission"
    loop = directory / "loop"
    def command(script, extra, expected=0):
        result = subprocess.run([sys.executable, str(ROOT / script), *common, *map(str, extra)],
                                cwd=ROOT, text=True, capture_output=True, timeout=900)
        with (directory / "commands.log").open("a") as log:
            log.write(f"{script} {extra}\n{result.stdout}\n{result.stderr}\n")
        assert result.returncode == expected, f"{script}: {result.returncode}: {result.stderr}"
    def state():
        return json.loads((loop / "state.json").read_text())
    def invoke(name, rows, budget=8, expected=0, target=loop):
        path = directory / f"{name}.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        command("bench/round_loop.py", ["--round-input", path, "--round-budget", budget,
                    "--state-dir", admission, "--run-dir", target], expected)
    example = json.loads((ROOT / "tasks/GEMM_01_round.json").read_text())
    def row(route="blocked_ikj", action="continue", parent="best", template=None, decline=False):
        data = deepcopy(example)
        data["supervisor"].update(route_id=route, action=action, parent=parent)
        data["strategy"]["parent"] = parent
        data["template"] = str(template or ROOT / "candidates/gemm_blocked.c")
        if template:
            data["strategy"]["parameter_grid"] = {}
        if route == "direct_ijk":
            data["strategy"]["changes"] = ["从起点重新尝试直接 i-j-k GEMM"]
        if decline:
            data["strategy"] = {k: data["strategy"][k] for k in
                                ("schema_version", "task", "planner", "parent")}
            data["strategy"].update(status="decline", reason="固定验收序列退卡，验证计数与回退")
            data.pop("template")
        return data
    command("bench/run_gemm.py", ["--candidate", ROOT / "candidates/gemm_naive.c",
                                 "--run-dir", directory / "start"])
    command("bench/accept.py", ["--results", directory / "start/results.jsonl", "--state-dir", admission])
    invoke("one_round", row(parent="start"))
    first = state()
    assert first["round"] == 1 and first["pending"] is None
    for label, workload in first["workloads"].items():
        event = first["history"][0]["workloads"][label]
        assert event["outcome"] in ("confirmed_improvement", "not_faster", "improvement_unconfirmed")
        assert workload["versions"]["start"] == event["parent_version"]
    admission_state = json.loads((admission / "state.json").read_text())
    for event in admission_state["history"][1:]:
        for outcome in event["outcomes"].values():
            if outcome["status"] == "confirmed_improvement":
                assert len(outcome["comparisons"]) == 2
    print("PASS single round, real scan/admission and measured version refresh", flush=True)
    bad = directory / "compile_failure.c"
    bad.write_text("#error fixed acceptance failure\n")
    wrong = directory / "numeric_failure.c"
    wrong.write_text("void gemm_f32(const float*A,const float*B,float*C,int M,int N,int K)"
                     "{for(int i=0;i<M*N;++i)C[i]=0;}\n")
    invoke("rounds_2_to_4", [row(template=bad),
        row("direct_ijk", "switch", "start", ROOT / "candidates/gemm_naive.c"),
        row("direct_ijk", template=wrong)])
    fourth = state()
    assert fourth["round"] == 4
    assert all(w["must_switch_route"] for w in fourth["workloads"].values())
    assert all(w["outcome"] == "invalid_candidate" for w in fourth["history"][1]["workloads"].values())
    assert all(w["outcome"] == "invalid_candidate" for w in fourth["history"][3]["workloads"].values())
    snapshot = (loop / "state.json").read_bytes(), (admission / "state.json").read_bytes()
    invoke("illegal_continue", row("direct_ijk", decline=True), expected=1)
    invoke("illegal_parent", row("packed_gemm", "switch", "exploration", decline=True), expected=1)
    invoke("changed_budget", row("packed_gemm", "switch", decline=True), budget=3, expected=1)
    assert snapshot == ((loop / "state.json").read_bytes(), (admission / "state.json").read_bytes())
    print("PASS compile/numeric failure counting and forced-switch/immutable-budget rejection", flush=True)
    invoke("rounds_5_to_9", [row("packed_gemm", "switch", decline=True), row("packed_gemm", decline=True),
        row("blocked_ikj", "switch", decline=True), row("blocked_ikj", decline=True),
        row("unused", "switch", decline=True)])
    final = state()
    assert final["round"] == final["budget"] == 8 and len(final["history"]) == 8
    assert not (loop / "round_09").exists()
    assert (admission / "state.json").read_bytes() == snapshot[1]
    invoke("ninth_round", row("unused", "switch", decline=True), expected=1)
    for label, workload in final["workloads"].items():
        assert workload["versions"]["best"] == fourth["workloads"][label]["versions"]["best"]
        assert all(h["workloads"][label]["outcome"] == "declined" for h in final["history"][4:])
    # Alternate budgets require independent runs; decline-only fixtures do not
    # modify the shared measured admission state.
    for budget in (1, 3):
        target = directory / f"budget_{budget}"
        invoke(f"budget_{budget}", [row("a", decline=True), row("a", decline=True),
            row("b", "switch", decline=True), row("b", decline=True)], budget=budget, target=target)
        saved = json.loads((target / "state.json").read_text())
        assert saved["round"] == budget and saved["pending"] is None
    assert not list(directory.rglob("*.so")) and not list(directory.rglob("gemm_driver"))
    print(f"PASS declines, budgets 1/3/8, stop/reject extra round and cleanup; report: {loop / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
