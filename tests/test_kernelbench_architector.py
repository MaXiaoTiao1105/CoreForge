"""All-task Architector boundary tests; model calls and candidate execution are mocked."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import kernelbench_architector as arch
import kernelbench_tasks as tasks
import role_context


class KernelBenchArchitectorTests(unittest.TestCase):
    def setUp(self):
        self.task = tasks.contract(12)
        self.environment = (self.task, {"profile": {}}, "g++", ["-O3", "-std=c++17"], None,
                            {"target": "fixture", "profile_id": "fixture", "cpus": [0], "flags": []})

    def response(self, problem, status="propose"):
        return {"status": status, "task": f"KERNELBENCH_L1_{problem:03d}", "language": "cpp",
                "algorithm": {"family": "unregistered_family", "route_id": "shape_specific",
                               "reason": "fixture route", "applicability": "fixture workload"}
                if status == "propose" else None,
                "source": "extern \"C\" int coreforge_kernel() { return 0; }"
                if status == "propose" else None,
                "workspace_bytes": 0, "reason": "fixture"}

    def test_all_100_requests_are_task_bound_and_open_route(self):
        with patch.object(arch, "_hardware", return_value={"role": "Architector"}):
            for problem in range(1, 101):
                environment = (tasks.contract(problem), *self.environment[1:])
                request = arch.request(problem, environment, baseline={"median_ns": None},
                                       evaluation_seconds=30, memory_limit_bytes=2**30, cores="0")
                self.assertEqual(request["role"], "Architector")
                self.assertEqual(request["input"]["task"]["task"], f"KERNELBENCH_L1_{problem:03d}")
                self.assertEqual(request["input"]["task"]["route_policy"], "open")
                self.assertNotIn("candidates", request["input"]["task"])
                self.assertIn("kernelbench_abi.h", request["input"]["interface"]["header"])

    def test_opening_book_is_architector_only_and_directory_route_remains_valid(self):
        with patch.object(arch, "_hardware", return_value={"role": "Architector", "target": "fixture"}):
            request = arch.request(1, self.environment, evaluation_seconds=30,
                                   memory_limit_bytes=2**30, cores="0",
                                   opening_book_enabled=True)
        prior = request["input"]["advisory_route_prior"]
        self.assertTrue(prior["advisory_only"])
        self.assertNotIn("candidates", request["input"]["task"])
        # The existing open output contract accepts a route absent from the book.
        value = self.response(1)
        value["algorithm"]["route_id"] = "directory_outside_route"
        self.assertEqual(arch.validate(value, 1).algorithm.route_id, "directory_outside_route")

    def test_output_validation_preserves_custom_route_and_rejects_cross_task(self):
        value = self.response(82)
        parsed = arch.validate(value, 82)
        self.assertEqual(parsed.algorithm.family, "unregistered_family")
        with self.assertRaisesRegex(ValueError, "task mismatch"):
            arch.validate(self.response(81), 82)
        blocked = self.response(82, "blocked")
        self.assertEqual(arch.validate(blocked, 82).status, "blocked")
        blocked["source"] = "bad"
        with self.assertRaises(ValueError):
            arch.validate(blocked, 82)

    def test_construct_hands_one_validated_source_to_evaluator_and_records_route(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "run_01"
            response = role_context.ProviderResult(output=self.response(82), metadata={"mode": "mock", "usage": {"total_tokens": 1}})
            calls = []
            def provider(request):
                calls.append(request)
                return response
            def execute(args, environment, reserve_run, candidate_override=None):
                run = reserve_run(Path(directory) / "runs", "KERNELBENCH_L1_082")
                (run / "start" / "candidate").mkdir(parents=True)
                (run / "start" / "candidate" / "candidate.cpp").write_text("fixture")
                admission = {"context": {}, "workloads": {}}
                (run / "admission").mkdir()
                (run / "admission/state.json").write_text(json.dumps(admission))
                return run
            def reserve(root, name):
                path = Path(root) / name / "run_01"
                path.mkdir(parents=True)
                return path
            args = SimpleNamespace(evaluation_seconds=30, memory_limit_mib=1024, cores="0")
            with patch.object(arch, "_hardware", return_value={"role": "Architector"}), \
                 patch.object(arch.kernelbench_cpu, "execute", side_effect=execute):
                result = arch.construct(82, self.environment, provider, args, reserve)
            self.assertEqual(result.name, "run_01")
            self.assertEqual(calls[0]["input"]["task"]["task"], "KERNELBENCH_L1_082")
            construction = json.loads((result / "start/construction.json").read_text())
            self.assertEqual(construction["algorithm"]["route_id"], "shape_specific")
            saved = json.loads((result / "admission/state.json").read_text())
            self.assertEqual(saved["initial_algorithm_route"]["family"], "unregistered_family")


if __name__ == "__main__":
    unittest.main()
