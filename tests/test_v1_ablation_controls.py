"""Offline unit coverage for the V1 causal-ablation controls."""
import argparse
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench.kernelbench import v1_ablation
from bench import controller
from bench.kernelbench import kernelbench_workflow as workflow
from bench.kernelbench.remote_harness import RemoteHarness
from bench.workflow.role_context import OpenAIResponses


class V1AblationControlTests(unittest.TestCase):
    def args(self, **changes):
        values = dict(opening_book=True, perf_feedback=True, route_switch=True,
                      supervisor_policy="adaptive", frozen_starts=None, driver_cache=None)
        values.update(changes)
        return SimpleNamespace(**values)

    def test_controller_defaults_and_explicit_switches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            argv = ["--batch-dir", str(root / "batch"), "--hw-profile", str(root / "profile.json"),
                    "--round-budget", "1", "--cores", "80", "--memory-limit-mib", "1",
                    "--evaluation-seconds", "1", "--timeout", "1"]
            profile = {"target": "armv8_sve_codex", "profile_id": "fixture", "cpu": {"available_cpus": [80]}}
            (root / "profile.json").write_text(json.dumps(profile))
            defaults = controller.parse_args(argv)
            self.assertTrue(defaults.opening_book)
            self.assertTrue(defaults.perf_feedback)
            self.assertTrue(defaults.route_switch)
            self.assertEqual(defaults.supervisor_policy, "adaptive")
            explicit = controller.parse_args(argv + ["--no-opening-book", "--no-perf-feedback", "--no-route-switch", "--supervisor-policy", "fixed"])
            self.assertFalse(explicit.opening_book)
            self.assertFalse(explicit.perf_feedback)
            self.assertFalse(explicit.route_switch)
            self.assertEqual(explicit.supervisor_policy, "fixed")

    def test_frozen_start_workflow_metadata_skips_architector(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / "start.cpp"; source.write_text("int x;\n")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"items": [{"problem": 1, "task": "KERNELBENCH_L1_001", "start_file": source.name, "start_sha256": digest, "start_language": "cpp"}]}))
            base = root / "run"
            class Evaluator:
                def start(self, problem, args, reserve, text, language):
                    base.mkdir(); (base / "start" / "candidate").mkdir(parents=True); (base / "admission").mkdir()
                    (base / "start" / "candidate" / "candidate.cpp").write_text(text)
                    (base / "start" / "results.json").write_text(json.dumps({"status": "passed", "timing": {}}))
                    return base
            args = SimpleNamespace(frozen_starts=manifest, cores="80", hw_profile=root / "profile.json")
            contract = {"task": "KERNELBENCH_L1_001"}
            result = workflow._frozen_start(1, args, contract, Evaluator(), lambda root, name: base)
            construction = json.loads((result / "start" / "construction.json").read_text())
            admission = json.loads((result / "admission" / "state.json").read_text())
            self.assertEqual(construction["role"], "FrozenStart")
            self.assertEqual(admission["architector_calls"], 0)

    def test_defaults_and_model_request_are_v1_compatible(self):
        args = self.args()
        self.assertEqual(v1_ablation.config(args)["opening_book"], True)
        request = {"role": "Supervisor", "system": "base", "input": {
            "diagnostic_feedback": {"perf": {"status": "ok"}, "comparison": {"x": 1}},
        }, "output_schema": {"type": "object", "properties": {"action": {"enum": ["continue", "switch"]}}}}
        self.assertEqual(v1_ablation.model_request(request, args), request)
        self.assertEqual(v1_ablation.fixed_planner(1), "P1")
        self.assertEqual(v1_ablation.fixed_planner(2), "P2")

    def test_no_opening_book_and_no_perf_feedback(self):
        request = {"role": "Supervisor", "system": "base", "input": {
            "perf": {"cycles": 1}, "nested": {"pmu_comparison": {"x": 1}, "keep": 2},
        }, "output_schema": {"type": "object", "properties": {"action": {"enum": ["continue", "switch"]}}}}
        result = v1_ablation.model_request(request, self.args(perf_feedback=False, opening_book=False))
        self.assertNotIn("perf", result["input"])
        self.assertNotIn("pmu_comparison", result["input"]["nested"])
        self.assertEqual(result["input"]["nested"]["keep"], 2)
        self.assertIn("hardware performance counters", result["system"])

    def test_no_route_switch_forces_continue_schema(self):
        request = {"role": "Supervisor", "system": "base", "input": {},
                   "output_schema": {"type": "object", "properties": {"action": {"enum": ["continue", "switch"]}}}}
        result = v1_ablation.model_request(request, self.args(route_switch=False))
        self.assertEqual(result["output_schema"]["properties"]["action"]["enum"], ["continue"])
        self.assertIn("forbids route switching", result["system"])

    def test_frozen_start_sha_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "frozen.cpp"
            source.write_text("int coreforge_kernel() { return 0; }\n")
            manifest = root / "manifest.json"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            manifest.write_text(json.dumps({"items": [{"problem": 1, "task": "KERNELBENCH_L1_001",
                "start_file": source.name, "start_sha256": digest, "start_language": "cpp"}]}))
            contract = {"task": "KERNELBENCH_L1_001"}
            loaded = v1_ablation.load_frozen_start(manifest, 1, contract)
            self.assertEqual(loaded["source_sha256"], digest)
            source.write_text("tampered")
            with self.assertRaises(ValueError):
                v1_ablation.load_frozen_start(manifest, 1, contract)

    def test_remote_driver_cache_is_json_string(self):
        harness = RemoteHarness(remote_root=Path('/arm/CoreForge'), driver_cache=Path('/arm/cache'))
        args = SimpleNamespace(cores='80', evaluation_seconds=1, memory_limit_mib=1, timeout=1,
                               samples=3, target_seconds=.05, slowdown_allowance=1,
                               execution_floor_seconds=.25, process_overhead_seconds=1,
                               clean_outputs=False)
        captured = {}
        class Completed:
            returncode = 0
            stderr = ''
            stdout = '{"status":"passed"}'
        def fake(command, **kwargs):
            captured.update(json.loads(kwargs['input']))
            return Completed()
        with patch('bench.kernelbench.remote_harness.subprocess.run', side_effect=fake):
            harness._invoke(1, args, '', 'cpp', Path('/arm/run'), Path('/arm/eval'))
        self.assertEqual(captured['driver_cache'], '/arm/cache')

    def test_openai_transient_retry(self):
        class Error(Exception):
            def __init__(self, status):
                self.status_code = status
        class Response:
            output_text = '{"ok": true}'
            model = 'fixture'; id = 'fixture'; usage = None
        class Client:
            def __init__(self): self.calls = 0
            def create(self, **kwargs):
                self.calls += 1
                if self.calls < 3: raise Error(429 if self.calls == 1 else 503)
                return Response()
        client = Client()
        request = {"role": "Supervisor", "system": "base", "input": {},
                   "output_schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}
        with patch.dict(os.environ, {"CORE_FORGE_OPENAI_TRANSIENT_RETRIES": "3", "CORE_FORGE_OPENAI_RETRY_BASE_SECONDS": "0"}):
            result = OpenAIResponses(client=SimpleNamespace(responses=SimpleNamespace(create=client.create)))
            output = result(request)
        self.assertEqual(client.calls, 3)
        self.assertIn('ok', json.loads(output.output))


if __name__ == '__main__':
    unittest.main()
