#!/usr/bin/env python3
"""Real ARM acceptance: no mocked compiler, correctness, timings, or CLI state.

Run from the project root with --run-dir runs/.../GEMM_01/run_05.
Generated failure-injection kernels are test fixtures, never optimization results.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

FAST = '''#include <stddef.h>
void gemm_f32(const float* A,const float* B,float* C,int M,int N,int K){
 for(int i=0;i<M;i++){
  for(int j=0;j<N;j++) C[(size_t)i*N+j]=0;
  for(int k=0;k<K;k++){
   float a=A[(size_t)i*K+k];
   for(int j=0;j<N;j++) C[(size_t)i*N+j]+=a*B[(size_t)k*N+j];
  }
 }
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--cores", default="0")
    p.add_argument("--hw-profile", default="profiles/armv8_sve_codex/hw_profile.json")
    args = p.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    fixtures = directory / "fixtures"
    fixtures.mkdir()
    common = ["--hw-profile", args.hw_profile, "--cores", args.cores]
    state_dir = directory / "admission"
    def command(script, arguments, expected=0):
        r = subprocess.run([sys.executable, str(ROOT / script), *arguments], cwd=ROOT,
                           text=True, capture_output=True, timeout=600)
        (directory / "commands.log").open("a").write(
            f"{script} {arguments}\n{r.stdout}\n{r.stderr}\n")
        if r.returncode != expected:
            raise AssertionError(f"{script}: exit {r.returncode}, expected {expected}: {r.stderr}")
    def evaluate(name, source, expected=0):
        run = directory / name
        command("bench/run_gemm.py", [*common, "--candidate", str(source), "--run-dir", str(run)], expected)
        return run / "results.jsonl"
    def admit(results):
        command("bench/accept.py", [*common, "--results", str(results), "--state-dir", str(state_dir)])
        return json.loads((state_dir / "state.json").read_text())
    naive = ROOT / "candidates/gemm_naive.c"
    state = admit(evaluate("start", naive))
    print("PASS initialized four workloads", flush=True)
    start = {k: v["best"] for k, v in state["workloads"].items()}
    fast = fixtures / "fast.c"
    fast.write_text(FAST)
    state = admit(evaluate("faster", fast))
    assert all(v["best"] != start[k] for k, v in state["workloads"].items())
    assert all(o["status"] == "confirmed_improvement" and len(o["comparisons"]) == 2
               for o in state["history"][-1]["outcomes"].values())
    print("PASS improvement confirmed twice for all four workloads", flush=True)
    best = {k: v["best"] for k, v in state["workloads"].items()}
    slow = fixtures / "slow.c"
    slow.write_text('#include <time.h>\n' + naive.read_text().replace(
        '  for (int i', '  struct timespec delay={0,1000000}; nanosleep(&delay,0);\n  for (int i', 1))
    state = admit(evaluate("slower", slow))
    assert all(v["best"] == best[k] and v["exploration"] != v["best"]
               for k, v in state["workloads"].items())
    print("PASS slower candidate retained only as exploration", flush=True)
    before = state["workloads"]
    failures = {
        "compile_failure": "invalid C source",
        "correctness_failure": FAST.replace('float a=A[(size_t)i*K+k];', 'float a=0;'),
        "timing_failure": '#include <stdlib.h>\n' + FAST.replace(
            ' for(int i=0;i<M;i++){', ' static int calls=0; if(++calls>1) exit(7);\n for(int i=0;i<M;i++){', 1),
        "timeout_failure": FAST.replace(' for(int i=0;i<M;i++){', ' for(;;){}\n for(int i=0;i<M;i++){', 1),
    }
    for name, code in failures.items():
        source = fixtures / f"{name}.c"
        source.write_text(code)
        run = directory / name
        extra = ["--timeout", "0.5"] if name == "timeout_failure" else []
        command("bench/run_gemm.py", [*common, "--candidate", str(source), "--run-dir", str(run), *extra], 1)
        state = admit(run / "results.jsonl")
        assert state["workloads"] == before, name
        print(f"PASS {name}: versions preserved", flush=True)
    command("bench/accept.py", [*common, "--results", str(directory / "faster/results.jsonl"),
                                "--state-dir", str(state_dir), "--cores", "1"], 1)
    assert json.loads((state_dir / "state.json").read_text())["workloads"] == before
    original_state = (state_dir / "state.json").read_bytes()
    bad_profile = directory / "changed_profile.json"
    profile = json.loads(Path(args.hw_profile).read_text())
    profile["hostname"] = "different-host"
    bad_profile.write_text(json.dumps(profile))
    command("bench/accept.py", [*common, "--results", str(directory / "faster/results.jsonl"),
                                "--state-dir", str(state_dir), "--hw-profile", str(bad_profile)], 1)
    bad_state_dir = directory / "different_context"
    bad_state_dir.mkdir()
    altered = json.loads(original_state)
    altered["context"]["torch_version"] = "different"
    altered_path = bad_state_dir / "state.json"
    altered_path.write_text(json.dumps(altered))
    command("bench/accept.py", [*common, "--results", str(directory / "faster/results.jsonl"),
                                "--state-dir", str(bad_state_dir)], 1)
    assert json.loads(altered_path.read_text()) == altered
    run_source = directory / "faster/candidates/fast.c"
    original_source = run_source.read_bytes()
    try:
        run_source.write_bytes(original_source + b"\n/* tampered */\n")
        command("bench/accept.py", [*common, "--results", str(directory / "faster/results.jsonl"),
                                    "--state-dir", str(state_dir)], 1)
    finally:
        run_source.write_bytes(original_source)
    assert (state_dir / "state.json").read_bytes() == original_state
    print("PASS snapshot/source/state-context integrity guards", flush=True)
    print(f"PASS start/faster/slower/failures/resources; report: {state_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
