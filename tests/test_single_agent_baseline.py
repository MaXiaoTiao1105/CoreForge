"""Offline tests for the fair single-agent baseline."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench import controller
from bench.kernelbench import single_agent_baseline, v1_ablation


class SingleAgentBaselineTests(unittest.TestCase):
    def make_args(self, root, manifest, budget=4):
        return SimpleNamespace(
            frozen_starts=manifest, remote_harness=False, remote_evaluator=None,
            hw_profile=root / "profile.json", cores="80", round_budget=budget,
            route_switch=True, supervisor_policy="adaptive", opening_book=True,
            perf_feedback=True, workflow_mode="single-agent", runs_root=root / "runs",
            timeout=1, memory_limit_mib=1, evaluation_seconds=1, samples=3,
            target_seconds=.05, slowdown_allowance=1, execution_floor_seconds=.1,
            process_overhead_seconds=.1, clean_outputs=True,
        )

    def fixture(self, root):
        source = root / "start.cpp"
        source.write_text("int coreforge_kernel() { return 0; }\n")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"items": [{"problem": 1, "task": "KERNELBENCH_L1_001",
            "start_file": source.name, "start_sha256": digest, "start_language": "cpp"}]}))
        profile = root / "profile.json"
        profile.write_text("{}")
        base = root / "run"
        (base / "start" / "candidate").mkdir(parents=True)
        (base / "start" / "candidate" / "candidate.cpp").write_text(source.read_text())
        (base / "start" / "results.json").write_text(json.dumps({
            "status": "passed", "timing": {"candidate_median_ns": 150, "reference_median_ns": 100}}))
        (base / "start" / "construction.json").write_text(json.dumps({
            "algorithm": {"family": "fixture", "route_id": "fixture", "reason": "fixture", "applicability": "fixture"}}))
        return source, manifest, base

    def test_task_schema_locked_and_empty_source_rejected(self):
        state = {"round": 0, "budget": 1, "best_source_text": "source", "history": [], "diagnostics": {}}
        request = single_agent_baseline.request({"task": "KERNELBENCH_L1_001", "problem": 1}, {"target": "fixture"}, state, SimpleNamespace())
        self.assertEqual(request["output_schema"]["properties"]["task"]["enum"], ["KERNELBENCH_L1_001"])
        with self.assertRaises(ValueError):
            single_agent_baseline.SingleAgentOutput(task="KERNELBENCH_L1_001", status="propose", language="cpp", source=None, rationale="bad")
        with self.assertRaises(ValueError):
            single_agent_baseline.SingleAgentOutput(task="KERNELBENCH_L1_001", status="propose", language="cpp", source="  ", rationale="bad")

    def test_controller_workflow_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); profile = root / "profile.json"; profile.write_text(json.dumps({"target": "armv8_sve_codex", "profile_id": "x", "cpu": {"available_cpus": [80]}}))
            argv = ["--batch-dir", str(root / "batch"), "--hw-profile", str(profile), "--round-budget", "1", "--cores", "80", "--memory-limit-mib", "1", "--evaluation-seconds", "1", "--timeout", "1"]
            self.assertEqual(controller.parse_args(argv).workflow_mode, "coreforge")
            self.assertEqual(controller.parse_args(argv + ["--workflow-mode", "single-agent"]).workflow_mode, "single-agent")

    def test_no_perf_feedback_removes_pmu_from_single_agent_request(self):
        args = SimpleNamespace(perf_feedback=False)
        state = {"round": 0, "budget": 1, "best_source_text": "source", "history": [], "diagnostics": {"start": {"perf": {"cycles": 1}}}}
        request = single_agent_baseline.request({"task": "KERNELBENCH_L1_001", "problem": 1}, {"target": "fixture"}, state, args)
        filtered = v1_ablation.model_request(request, args)
        self.assertNotIn("perf", filtered["input"]["diagnostic_feedback"]["start"])

    def test_four_round_frozen_loop_only_calls_single_agent_and_updates_best(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); _, manifest, base = self.fixture(root)
            args = self.make_args(root, manifest, 4)
            calls = []
            speeds = iter([90, 110, 80, 100])
            def provider(request):
                calls.append(request["role"])
                return {"task": "KERNELBENCH_L1_001", "status": "propose", "language": "cpp",
                        "source": "int coreforge_kernel() { return 0; }\n", "rationale": "fixture"}
            def evaluate(*ignored, **kwargs):
                candidate = next(speeds)
                return ({"status": "passed", "candidate": {"source_sha256": hashlib.sha256(b"int coreforge_kernel() { return 0; }\\n").hexdigest()},
                         "timing": {"candidate_median_ns": candidate, "reference_median_ns": 100}}, None)
            with patch.object(single_agent_baseline.architector, "environment", return_value=({}, {"profile": {}}, "g++", [], None, {"cpus": [80]})), \
                 patch.object(single_agent_baseline.architector, "_hardware", return_value={"target": "fixture"}), \
                 patch.object(single_agent_baseline.workflow, "_frozen_start", return_value=base), \
                 patch.object(single_agent_baseline.workflow, "_evaluate_candidate", side_effect=evaluate):
                result = single_agent_baseline.run(1, args, provider, lambda root, name: base)
            state = json.loads((result / "loop" / "state.json").read_text())
            self.assertEqual(state["workflow_mode"], "single-agent")
            self.assertEqual(state["round"], 4)
            self.assertEqual(calls, ["SingleAgent"] * 4)
            self.assertEqual(len(state["performance_history"]), 4)
            self.assertEqual(state["best_relative_speedup"], 1.25)
            self.assertTrue(all((result / "loop" / f"requests_round_{i:02d}" / "attempt_01" / "calls.jsonl").is_file() for i in range(1, 5)))

    def test_single_agent_repair_is_one_bounded_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); _, manifest, base = self.fixture(root)
            args = self.make_args(root, manifest, 1); calls = []
            def provider(request):
                calls.append(request["role"])
                return {"task": "KERNELBENCH_L1_001", "status": "propose", "language": "cpp",
                        "source": "int coreforge_kernel() { return 0; }\n", "rationale": "fixture"}
            attempts = iter([{"status": "failed", "failure": {"stage": "candidate", "reason": "bad"}},
                             {"status": "passed", "candidate": {"source_sha256": hashlib.sha256(b"int coreforge_kernel() { return 0; }\\n").hexdigest()}, "timing": {"candidate_median_ns": 90, "reference_median_ns": 100}}])
            def evaluate(*ignored, **kwargs): return next(attempts), None
            with patch.object(single_agent_baseline.architector, "environment", return_value=({}, {"profile": {}}, "g++", [], None, {"cpus": [80]})), \
                 patch.object(single_agent_baseline.architector, "_hardware", return_value={"target": "fixture"}), \
                 patch.object(single_agent_baseline.workflow, "_frozen_start", return_value=base), \
                 patch.object(single_agent_baseline.workflow, "_evaluate_candidate", side_effect=evaluate):
                result = single_agent_baseline.run(1, args, provider, lambda root, name: base)
            state = json.loads((result / "loop" / "state.json").read_text())
            self.assertEqual(calls, ["SingleAgent", "SingleAgentRepair"])
            self.assertEqual(state["history"][0]["repair"], True)
            self.assertEqual(state["performance_history"][0]["outcome"], "confirmed_candidate")


if __name__ == "__main__":
    unittest.main()
