"""Run ablation paths through the real workflow with simulated model/ARM calls."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_kernelbench_controller as fixtures
from bench import controller
from bench.kernelbench import ablation, kernelbench_tasks as tasks, kernelbench_workflow as workflow


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ControllerTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.requests = []
        self.original_ssh = self.fixture.ssh
        self.fixture.ssh = self.ssh
        self.fixture.provider = self.provider

    def ssh(self, command, **kwargs):
        response = self.original_ssh(command, **kwargs)
        value = json.loads(response.stdout)
        if "results" in value:
            value["results"].update(
                perf={"candidate": {"status": "ok", "per_call": {"cycles": 7777777}},
                      "reference": {"status": "ok", "per_call": {"cycles": 8888888}}},
                perf_comparison={"status": "comparable", "events": {"cycles": {"change_percent": 13.37}}})
            response.stdout = json.dumps(value)
        return response

    def provider(self, request):
        self.requests.append(request)
        role, payload = request["role"], request["input"]
        task = payload["task"]["task"]
        self.fixture.roles.append((payload["task"]["problem"], role))
        route = dict(family="fixture", route_id="fixture", reason="fixture", applicability="fixture")
        if role == "Architector":
            return dict(status="propose", task=task, language="cpp", algorithm=route,
                        source="start", workspace_bytes=0, reason="fixture")
        state = payload["workflow_state"]
        if role == "Supervisor":
            if "bound_route" in payload:
                return dict(planner="P2", focus="fixture", diagnosis="fixture")
            if state["must_switch_route"]:
                return dict(parent="best", action="switch", diagnosis="stalled")
            return dict(parent="best", action="continue", planner="P2", focus="fixture",
                        route=state["route"], diagnosis="fixture")
        if role == "P3":
            return {**route, "route_id": state["route"]["route_id"] + "_next"}
        if role in ("P1", "P2"):
            return dict(status="propose", task=task, planner=role, route=payload["decision"]["route"],
                        focus="fixture", changes=["fixture"], reason="fixture")
        return dict(status="propose", task=task, language="cpp", source="candidate", reason="fixture")

    def manifest(self):
        source = self.fixture.root / "candidate.cpp"
        source.write_text("start")
        manifest = self.fixture.root / "starts.json"
        manifest.write_text(json.dumps({
            "inventory_sha256": tasks.digest(tasks.INVENTORY),
            "tasks": {"6": {"problem": 6, "task": tasks.contract(6)["task"],
                            "task_source_sha256": tasks.entry(6)["source"]["sha256"],
                            "source": source.name, "source_sha256": sha256(b"start").hexdigest(),
                            "language": "cpp", "workspace_bytes": 0,
                            "algorithm": dict(family="fixture", route_id="fixture", reason="fixture",
                                              applicability="fixture"),
                            "baseline_run": "/immutable/baseline/run_01",
                            "history": "MUST_NOT_IMPORT_FINAL_HISTORY"}},
        }))
        return manifest

    def test_book_switch_removes_only_the_cold_start_prior(self):
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--no-opening-book"), 0)
        self.assertNotIn("advisory_route_prior", self.requests[0]["input"])
        self.assertEqual([r["role"] for r in self.requests], ["Architector", "Supervisor", "P2", "Coder"])
        self.assertFalse(self.fixture.state()["config"]["opening_book"])

    def test_no_perf_hides_all_feedback_but_preserves_raw_evidence_and_timing(self):
        manifest = self.manifest()
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--round-budget", "4",
            "--frozen-starts", str(manifest), "--no-perf-feedback", "--role-repair-limit", "1"), 0)
        self.assertNotIn("Architector", [r["role"] for r in self.requests])
        for request in self.requests:
            payload = json.dumps(request["input"])
            for forbidden in ('"perf"', '"comparison"', '"pmu_comparison"', "7777777", "8888888", "13.37",
                              "MUST_NOT_IMPORT_FINAL_HISTORY"):
                self.assertNotIn(forbidden, payload)
            self.assertIn("timing_comparison", payload)
        run = Path(self.fixture.state()["tasks"]["6"]["run_dir"])
        state = json.loads((run / "loop/state.json").read_text())
        self.assertEqual(state["diagnostics"]["start"]["perf"]["candidate"]["per_call"]["cycles"], 7777777)
        self.assertEqual(state["round"], 4)
        self.assertEqual(state["start_source_sha256"], sha256(b"start").hexdigest())
        self.assertNotIn("MUST_NOT_IMPORT_FINAL_HISTORY", json.dumps(state))

    def test_fixed_supervisor_keeps_perf_alternation_and_forced_route_switch(self):
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--round-budget", "4",
            "--frozen-starts", str(self.manifest()), "--supervisor-policy", "fixed"), 0)
        roles = [r["role"] for r in self.requests]
        self.assertEqual(roles, ["P1", "Coder", "P2", "Coder", "P1", "Coder", "P3", "P2", "Coder"])
        self.assertIn("7777777", json.dumps(self.requests[0]))
        run = Path(self.fixture.state()["tasks"]["6"]["run_dir"])
        state = json.loads((run / "loop/state.json").read_text())
        self.assertTrue(state["performance_history"][3]["route_changed"])
        self.assertEqual([r["supervisor"]["parent"] for r in state["history"]], ["best"] * 4)

    def test_candidate_repair_keeps_the_plan_and_uses_the_same_feedback_mask(self):
        normal = self.fixture.ssh
        failed = []
        def ssh(command, **kwargs):
            response = normal(command, **kwargs)
            request = json.loads(kwargs["input"])
            if request.get("source") == "candidate" and not failed:
                failed.append(True)
                response.stdout = json.dumps({"status": "failed", "error": {
                    "stage": "compile", "reason": "simulated compiler failure"}})
            return response
        self.fixture.ssh = ssh
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--frozen-starts", str(self.manifest()),
            "--no-perf-feedback", "--role-repair-limit", "1"), 0)
        self.assertEqual([r["role"] for r in self.requests], ["Supervisor", "P2", "Coder", "Coder"])
        self.assertEqual(self.requests[-2]["input"]["plan"], self.requests[-1]["input"]["plan"])
        self.assertIn("failed_source", self.requests[-1]["input"])
        self.assertNotIn("7777777", json.dumps(self.requests[-1]["input"]))
        run = Path(self.fixture.state()["tasks"]["6"]["run_dir"])
        state = json.loads((run / "loop/state.json").read_text())
        self.assertEqual(state["round"], 1)
        self.assertEqual(state["history"][0]["calls"]["ProviderSession"]["stage_calls"]["Coder"], 2)

    def test_changed_configuration_and_tampered_start_cannot_resume_or_spend_calls(self):
        manifest = self.manifest()
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--frozen-starts", str(manifest)), 0)
        count = len(self.requests)
        with self.assertRaisesRegex(ValueError, "configuration or source changed"):
            self.fixture.run_controller("--problems", "6", "--frozen-starts", str(manifest), "--no-perf-feedback")
        self.assertEqual(len(self.requests), count)
        (manifest.parent / "candidate.cpp").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "source differs"):
            ablation.frozen_start(6, manifest)

    def test_each_stage_has_one_repair_and_coder_shares_generation_repair_quota(self):
        calls = []
        def provider(request):
            calls.append(request["role"])
            if calls.count(request["role"]) == 1:
                return {}
            return dict(planner="P1", focus="fixed", diagnosis="fixture")
        session = workflow.KernelBenchProviderSession(provider, self.fixture.root / "journal", 1, repair_limit=1)
        for role in ("Supervisor", "P3", "Coder"):
            session.call(role, {"role": role, "input": {}, "system": ""}, workflow.SupervisorDispatch)
        self.assertEqual(calls, ["Supervisor", "Supervisor", "P3", "P3", "Coder", "Coder"])
        self.assertFalse(session.can_call("Coder"))
        with self.assertRaisesRegex(workflow.role_context.ProviderCallError, "quota exhausted"):
            session.call("Coder", {"role": "Coder", "input": {}, "system": ""},
                         workflow.SupervisorDispatch, artifact_role="Coder.repair_01")


if __name__ == "__main__":
    unittest.main()
