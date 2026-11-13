#!/usr/bin/env python3
"""Real ARM strategy-sweep acceptance; failure kernels are test fixtures only."""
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
    state_directory = directory / "admission"
    def command(script, extra, expected=0):
        result = subprocess.run([sys.executable, str(ROOT / script), *common, *map(str, extra)],
                                cwd=ROOT, text=True, capture_output=True, timeout=900)
        with (directory / "commands.log").open("a") as log:
            log.write(f"{script} {extra}\n{result.stdout}\n{result.stderr}\n")
        assert result.returncode == expected, f"{script}: {result.returncode}: {result.stderr}"
    def state():
        return json.loads((state_directory / "state.json").read_text())
    command("bench/run_gemm.py", ["--candidate", ROOT / "candidates/gemm_naive.c",
                                 "--run-dir", directory / "start"])
    command("bench/accept.py", ["--results", directory / "start/results.jsonl",
                               "--state-dir", state_directory])
    print("PASS initialized all four workloads", flush=True)
    def sweep(name, strategy, template=None, expected=0):
        card = directory / f"{name}.json"
        card.write_text(json.dumps(strategy))
        extra = ["--strategy", card, "--state-dir", state_directory, "--run-dir", directory / name]
        if template is not None:
            extra += ["--template", template]
        command("bench/sweep.py", extra, expected)
        return [json.loads(line) for line in (directory / name / "results.jsonl").read_text().splitlines()] if expected == 0 else []
    example = json.loads((ROOT / "tasks/GEMM_01_strategy.json").read_text())
    before = state()
    rows = sweep("normal", example)
    assert len(rows) == 5 and rows[-1]["status"] == "evaluated"
    assert len(rows[-1]["selected"]) == 4
    assert rows[0]["parent_versions"] == {label: w["start"] for label, w in before["workloads"].items()}
    for config in rows[1:-1]:
        assert len(config["results"]) == 4
        for result in config["results"].values():
            assert result["correct"] and result["baseline_correct"]
            assert len(result["timing"]["candidate_ns"]) == 9
            assert result["timing"]["protocol"] == "native_mm_out_v1"
    after = state()
    for event in after["history"][len(before["history"]):]:
        assert event["input_run"]["template_sha256"] == rows[0]["template_sha256"]
        for outcome in event["outcomes"].values():
            if outcome["status"] == "confirmed_improvement":
                assert len(outcome["comparisons"]) == 2
    assert len(list((directory / "normal/candidates").glob("*.c"))) == 1
    print("PASS three-configuration scan, native measurements, per-shape selection and confirmation", flush=True)
    mixed = directory / "mixed.c"
    # Test-only fault injection: first config fails compilation, second gives wrong
    # numbers, third uses the unmodified kernel. Each shape must still be visited.
    mixed.write_text('#if CF_BLOCK_N == 32\n#error injected compilation failure\n#endif\n' +
                     (ROOT / "candidates/gemm_blocked.c").read_text().replace(
                         '    for (int i = 0;', '    if (CF_BLOCK_N == 64) { for (int x=0;x<M*N;++x) C[x]=0; return; }\n    for (int i = 0;', 1))
    rows = sweep("mixed", example, mixed)
    assert all(r["failure"]["stage"] == "compile" for r in rows[1]["results"].values())
    assert all(r["failure"]["stage"] == "correctness" for r in rows[2]["results"].values())
    assert all(r["correct"] for r in rows[3]["results"].values())
    assert all(w["parameters"] == {"CF_BLOCK_N": 128} for w in rows[-1]["selected"].values())
    print("PASS compile/numeric failures do not stop later configurations or shapes", flush=True)
    snapshot = (state_directory / "state.json").read_bytes()
    bad = directory / "bad.c"
    bad.write_text('/* CF_BLOCK_N */\n#error all configurations fail\n')
    rows = sweep("all_failed", example, bad)
    assert rows[-1]["status"] == "no_valid_configuration" and not rows[-1]["selected"]
    assert (state_directory / "state.json").read_bytes() == snapshot
    decline = {key: example[key] for key in ("schema_version", "task", "planner", "parent")}
    decline.update(status="decline", reason="test decline")
    rows = sweep("declined", decline)
    assert rows[-1]["status"] == "declined"
    assert (state_directory / "state.json").read_bytes() == snapshot
    for name, grid in (("bad_zero", {"CF_BLOCK_N": [0]}), ("bad_macro", {"CFLAGS": [1]}),
                       ("bad_large", {"CF_BLOCK_N": list(range(1, 18))})):
        sweep(name, {**example, "parameter_grid": grid}, expected=1)
        assert not (directory / name).exists()
    command("bench/sweep.py", ["--strategy", directory / "normal.json", "--state-dir", state_directory,
                               "--run-dir", directory / "normal"], 1)
    assert (state_directory / "state.json").read_bytes() == snapshot
    print("PASS all-failed/declined/invalid cards and existing-output protection preserve state", flush=True)
    damaged = deepcopy(example)
    damaged["parent"] = "start"
    cid = next(iter(state()["workloads"].values()))["start"]
    path = state_directory / "candidates" / f"{cid}.c"
    original = path.read_bytes()
    try:
        path.write_bytes(original + b'\n/* altered */\n')
        sweep("bad_parent", damaged, expected=1)
        assert not (directory / "bad_parent").exists()
    finally:
        path.write_bytes(original)
    assert (state_directory / "state.json").read_bytes() == snapshot
    assert not list(directory.rglob('*.so')) and not list(directory.rglob('gemm_driver'))
    print(f"PASS source integrity and temporary cleanup; report: {directory / 'normal/report.md'}", flush=True)


if __name__ == "__main__":
    main()
