"""Exercise the full batch entry point with model and SSH responses simulated."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import controller
from bench.kernelbench import remote_harness


class ControllerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.batch = self.root / "batch"
        self.profile = self.root / "profile.json"
        self.profile.write_text(json.dumps({
            "target": "armv8_sve_codex", "profile_id": "fixture", "system": {}, "isa": {},
            "cpu": {"available_cpus": [80], "cache_cpu": 80, "caches": {}, "numa": {}},
            "toolchain": {"c++": {"path": "g++"}}, "alignment": {}, "unknown": [],
        }))
        self.argv = [
            "--batch-dir", str(self.batch), "--hw-profile", str(self.profile),
            "--round-budget", "1", "--cores", "80", "--memory-limit-mib", "262144",
            "--evaluation-seconds", "1800", "--timeout", "60",
            "--remote-root", "/arm/CoreForge", "--ssh-host", "arm-fixture",
        ]
        self.preflights = []
        self.evaluations = []
        self.driver_caches = []
        self.roles = []
        self.book_priors = []
        self.blocked_tasks = set()

    def provider(self, request):
        role = request["role"]
        payload = request["input"]
        task = payload["task"]
        problem = task["problem"]
        self.roles.append((problem, role))
        route = dict(family="fixture", route_id="fixture", reason="fixture", applicability="fixture")
        if role == "Architector":
            if payload.get("advisory_route_prior"):
                self.book_priors.append(problem)
            if problem in self.blocked_tasks:
                return dict(status="blocked", task=task["task"], language="cpp",
                            workspace_bytes=0, reason="simulated start failure")
            return dict(status="propose", task=task["task"], language="cpp",
                        algorithm=route, source="start", workspace_bytes=0, reason="fixture")
        if role == "Supervisor":
            return dict(parent="best", action="continue", planner="P2", focus="fixture",
                        route=route, diagnosis="fixture")
        if role == "P2":
            return dict(status="propose", task=task["task"], planner="P2",
                        route=route, focus="fixture", changes=["fixture"], reason="fixture")
        self.assertEqual(role, "Coder")
        return dict(status="propose", task=task["task"], language="cpp", source="candidate", reason="fixture")

    def ssh(self, command, *, input, **kwargs):
        self.assertEqual(command[-4:], [
            "arm-fixture", "python3", "/arm/CoreForge/bench/remote_harness_worker.py", "--request",
        ])
        request = json.loads(input)
        problem = request["problem"]
        self.driver_caches.append(request["driver_cache"])
        if request.get("operation") == "preflight":
            self.preflights.append(problem)
            self.assertEqual(request["expected_contract"]["problem"], problem)
            self.assertEqual(request["expected_profile_id"], "fixture")
            return subprocess.CompletedProcess(command, 0, stdout='{"status":"passed"}\n', stderr="")

        self.assertTrue(request["clean_outputs"])
        candidate = request["source"] == "candidate"
        self.assertEqual(request["source"], "candidate" if candidate else "start")
        remote = Path(request["run_dir"])
        self.assertEqual(remote.parent, Path(request["runs_root"]) / f"KERNELBENCH_L1_{problem:03d}")
        self.assertEqual(Path(request["runs_root"]), Path("/arm/CoreForge/experiments/local/batch/runs/armv8_sve_codex"))
        self.assertEqual(request["allow_slow_candidate"], not candidate)
        self.evaluations.append((problem, request["source"], remote.name))
        result = {"status": "passed", "task": request["task"], "profile_id": "fixture", "cpus": [80],
                  "candidate": {"source_sha256": sha256(request["source"].encode()).hexdigest()},
                  "timing": {"candidate_median_ns": 60 if candidate else 120, "reference_median_ns": 100}}
        response = {"status": "passed", "results": result, "remote_run_dir": str(remote)}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(response), stderr="")

    def run_controller(self, *extra):
        with patch.object(controller, "make_provider", return_value=self.provider), \
                patch.object(remote_harness.subprocess, "run", side_effect=self.ssh), redirect_stdout(io.StringIO()):
            return controller.main([*self.argv, *extra])

    def state(self):
        return json.loads((self.batch / "status.json").read_text())

    def test_all_100_tasks_use_the_existing_workflow_and_arm_entrypoint(self):
        problems = list(range(1, 101))
        self.assertEqual(self.run_controller(), 0)
        state = self.state()
        self.assertEqual(state["status"], "complete")
        self.assertEqual(len(state["tasks"]), 100)
        self.assertEqual(state["config"]["problems"], problems)
        self.assertEqual(state["api_calls"], 400)
        self.assertEqual(self.preflights, problems)
        self.assertEqual(self.roles, [(n, role) for n in problems
                                      for role in ("Architector", "Supervisor", "P2", "Coder")])
        self.assertEqual(self.evaluations, [(n, phase, "run_01") for n in problems
                                           for phase in ("start", "candidate")])
        self.assertTrue(self.book_priors)
        for row in state["tasks"].values():
            self.assertEqual(row["rounds"], 1)
            run = Path(row["run_dir"])
            self.assertTrue((run / "start/frozen.json").is_file())
            self.assertTrue((run / "admission/state.json").is_file())
            checkpoint = json.loads((run / "loop/state.json").read_text())
            self.assertEqual(checkpoint["history"][0]["outcome"], "confirmed_candidate")

    def test_retry_keeps_completed_tasks_and_prior_attempts(self):
        self.blocked_tasks.add(1)
        self.assertEqual(self.run_controller("--problems", "1", "2"), 1)
        self.assertEqual(self.state()["status"], "incomplete")
        self.assertEqual(self.state()["tasks"]["2"]["status"], "passed")
        self.blocked_tasks.clear()
        self.assertEqual(self.run_controller("--problems", "1", "2"), 0)
        self.assertEqual(self.preflights, [1, 2, 1])
        self.assertEqual(Path(self.state()["tasks"]["1"]["run_dir"]).name, "run_02")
        self.assertTrue((self.batch / "runs/global_out/KERNELBENCH_L1_001/run_01/architector_attempts").is_dir())

    def test_driver_cache_path_is_serialized_for_preflight_start_and_round(self):
        cache = "/arm/native driver cache"
        self.assertEqual(self.run_controller("--problems", "1", "--driver-cache", cache), 0)
        self.assertEqual(self.preflights, [1])
        self.assertEqual(self.evaluations, [(1, "start", "run_01"), (1, "candidate", "run_01")])
        self.assertEqual(self.driver_caches, [cache, cache, cache])

    def test_provider_cap_stops_the_batch_after_the_first_task(self):
        self.assertEqual(self.run_controller("--problems", "1", "2", "--max-calls", "1"), 1)
        self.assertEqual(self.state()["status"], "blocked")
        self.assertEqual(self.state()["api_calls"], 1)
        self.assertEqual(self.preflights, [1])
        self.assertEqual(self.roles, [(1, "Architector")])


if __name__ == "__main__":
    unittest.main()
