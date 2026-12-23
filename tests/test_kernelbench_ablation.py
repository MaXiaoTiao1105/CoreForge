"""Run ablation paths through the real workflow with simulated model/ARM calls."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_kernelbench_controller as fixtures
from bench import controller
from bench.harness import candidate_policy
from bench.kernelbench import ablation, kernelbench_tasks as tasks, kernelbench_workflow as workflow


L1_16_P3 = "invoke an available SVE-tuned BLAS/BLIS/ARM performance-library SGEMM"
L1_16_P2 = "Use one direct vendor SVE-tuned BLAS/BLIS SGEMM call"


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
        self.assertIsNone(self.fixture.state()["config"]["hw_ceilings_sha256"])

    def test_roofline_throughput_without_calibration(self):
        contract = tasks.contract(72)
        resources = contract["resources"]
        timing = {"candidate_median_ns": 200_000_000, "reference_median_ns": 300_000_000}
        gap = workflow._roofline_gap(contract, timing, {})
        self.assertEqual(gap, {
            "status": "throughput_only",
            "achieved_gbps": round(resources["single_case_tensor_payload_bytes"] / 200_000_000, 2),
            "reference_gbps": round(resources["single_case_tensor_payload_bytes"] / 300_000_000, 2),
            "achieved_gflops": round(resources["dense_product_flops"] / 200_000_000, 2),
            "reference_gflops": round(resources["dense_product_flops"] / 300_000_000, 2),
            "arithmetic_intensity": 46.63,
        })
        for candidate_ns in (None, 0, -1):
            self.assertEqual(workflow._roofline_gap(contract, {"candidate_median_ns": candidate_ns}, {}),
                             {"status": "unknown", "reason": "missing_timing"})

    def test_hw_ceilings_calibrate_l1_72_compute_and_l1_32_memory(self):
        path = self.fixture.root / "ceilings.json"
        path.write_text('{"peak_fp32_gflops":100,"dram_bandwidth_gbps":40,"unused":"extra"}')
        args = controller.parse_args([*self.fixture.argv, "--hw-ceilings", str(path)])
        settings = ablation.settings(args)
        self.assertTrue(settings["roofline_guidance"])
        self.assertEqual(settings["hw_ceilings_sha256"], tasks.digest(path))
        ceilings = ablation.load_hw_ceilings(args.hw_ceilings,
                                             expected_sha256=settings["hw_ceilings_sha256"])
        self.assertEqual(ceilings, {"peak_fp32_gflops": 100, "dram_bandwidth_gbps": 40})
        contract = tasks.contract(72)
        timing = {"candidate_median_ns": 132_000_000, "reference_median_ns": 200_000_000}
        gap = workflow._roofline_gap(contract, timing, {"status": "ok", "hot_loop_gather_scatter": 1}, ceilings)
        self.assertEqual(gap["status"], "calibrated")
        self.assertEqual(gap["regime"], "compute_bound")
        self.assertEqual(gap["peak_utilization_pct"], 45.0)
        self.assertEqual(gap["reference_utilization_pct"], 29.7)
        self.assertEqual(gap["headroom_signal"], "high_algorithmic_headroom")
        self.assertEqual(workflow._roofline_gap(contract, timing, {}, ceilings)["headroom_signal"],
                         "moderate_headroom")
        gap = workflow._roofline_gap(tasks.contract(32), {"candidate_median_ns": 400_000_000}, {}, ceilings)
        self.assertEqual(gap["regime"], "memory_bound")
        self.assertEqual(gap["peak_utilization_pct"], 80.5)
        self.assertEqual(gap["headroom_signal"], "near_hardware_ceiling")
        self.assertNotIn("achieved_gflops", gap)
        self.assertNotIn("reference_utilization_pct", gap)
        for invalid in (0, -1, float("inf"), float("nan"), True, "100", None):
            path.write_text(json.dumps({"peak_fp32_gflops": invalid, "dram_bandwidth_gbps": 40}))
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite positive"):
                ablation.load_hw_ceilings(path)
        with self.assertRaisesRegex(ValueError, "changed"):
            ablation.load_hw_ceilings(path, expected_sha256=settings["hw_ceilings_sha256"])

    def test_no_roofline_guidance_hides_diagnostics_and_prompts_but_keeps_state(self):
        path = self.fixture.root / "ceilings.json"
        path.write_text('{"peak_fp32_gflops":100,"dram_bandwidth_gbps":40}')
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--round-budget", "4",
            "--hw-ceilings", str(path), "--no-roofline-guidance"), 0)
        config = self.fixture.state()
        self.assertFalse(config["config"]["roofline_guidance"])
        self.assertIn("P3", [request["role"] for request in self.requests])
        for request in self.requests:
            self.assertNotIn("roofline_gap", json.dumps(request))
        run = Path(config["tasks"]["6"]["run_dir"])
        state = json.loads((run / "loop/state.json").read_text())
        diagnostics = state["diagnostics"]
        self.assertEqual(diagnostics["start"]["roofline_gap"]["status"], "calibrated")
        self.assertEqual(len(diagnostics["recent"]), 4)
        self.assertTrue(all(row["roofline_gap"]["status"] == "calibrated" for row in diagnostics["recent"]))
        self.assertIn("roofline_gap", state["history"][-1]["diagnostic"])

        contract = tasks.contract(6)
        decision = workflow.SupervisorDecision(parent="best", action="switch", diagnosis="fixture")
        encoding = workflow.role_context.token_encoding()
        for build in (lambda: workflow.supervisor_request(contract, {}, state),
                      lambda: workflow.p3_request(contract, {}, state, decision)):
            state["execution_config"]["roofline_guidance"] = False
            disabled = json.dumps(build(), separators=(",", ":"))
            state["execution_config"]["roofline_guidance"] = True
            enabled = build()
            self.assertEqual(enabled["system"].count("roofline_gap"), 1)
            self.assertEqual(json.dumps(enabled["input"]).count('"roofline_gap"'), 4)
            enabled_text = json.dumps(enabled, separators=(",", ":"))
            self.assertLess(len(encoding.encode(enabled_text)) - len(encoding.encode(disabled)), 550)
            if enabled["role"] == "Supervisor":
                self.assertNotIn("consecutive_switches", json.loads(disabled)["system"])
                for phrase in ('action="continue"', "consecutive_switches", "confirmed_improvement",
                               "hot_loop_spills", "scalar math calls", "must_switch_route"):
                    self.assertIn(phrase, enabled["system"])
                self.assertEqual(enabled["input"]["route_control"]["consecutive_switches"], 1)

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

    def test_external_library_proposals_are_retried_before_coder(self):
        def provider(request):
            response = self.provider(request)
            payload = request["input"]
            if request["role"] == "Supervisor" and "bound_route" not in payload:
                return dict(parent="best", action="switch", diagnosis="try another packed kernel")
            if request["role"] == "P3" and "contract_rejection" not in payload:
                return {**response, "family": "vendor_sve_blas_gemm"}
            if request["role"] == "Supervisor" and "contract_rejection" not in payload:
                return {**response, "focus": L1_16_P2}
            if request["role"] == "P2":
                if "contract_rejection" not in payload:
                    return {**response, "changes": [L1_16_P2]}
                return {**response, "changes": ["Use BLAS-style blocking with handwritten SVE loops"],
                        "reason": "PyTorch uses oneDNN/BLAS internally. Do not call BLAS."}
            if request["role"] == "Coder":
                self.assertEqual(payload["decision"]["focus"], "fixture")
                self.assertIn("handwritten SVE loops", payload["plan"]["changes"][0])
                self.assertIn("Harness runs correctness", request["system"])
            return response

        self.fixture.provider = provider
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--frozen-starts", str(self.manifest()),
                                                     "--role-repair-limit", "1"), 0)
        self.assertEqual([r["role"] for r in self.requests],
                         ["Supervisor", "P3", "P3", "Supervisor", "Supervisor", "P2", "P2", "Coder"])
        self.assertIn("blas", self.requests[2]["input"]["contract_rejection"])
        self.assertIn("BLAS", self.requests[4]["input"]["contract_rejection"])
        self.assertIn("BLAS", self.requests[6]["input"]["contract_rejection"])

    def test_supervisor_continue_focus_is_retried_before_planner(self):
        def provider(request):
            response = self.provider(request)
            payload = request["input"]
            if request["role"] == "Supervisor" and "contract_rejection" not in payload:
                return {**response, "focus": L1_16_P3}
            if request["role"] == "P2":
                self.assertEqual(payload["decision"]["focus"], "fixture")
            return response

        self.fixture.provider = provider
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--frozen-starts", str(self.manifest()),
                                                     "--role-repair-limit", "1"), 0)
        self.assertEqual([r["role"] for r in self.requests], ["Supervisor", "Supervisor", "P2", "Coder"])
        self.assertIn("BLAS", self.requests[1]["input"]["contract_rejection"])

    def test_l1_16_library_dependencies_and_reference_mentions(self):
        for route_id, family in (("direct_transa_sve_vendor_blas", "gemm"),
                                 ("packed_gemm", "vendor_sve_blas_gemm"),
                                 ("direct-transa-sve-vendor-blas", "gemm")):
            with self.subTest(route_id=route_id, family=family):
                with self.assertRaises(candidate_policy.ExternalLibraryPlanError):
                    candidate_policy.check_plan_dependencies(route_id, family=family)

        forbidden = (
            L1_16_P3,
            L1_16_P2,
            "Direct row-major BLAS/BLIS SGEMM call",
            "Replace the handwritten tile with a vendor SVE SGEMM backend",
            "Delegate packing and GEMM to BLIS",
            "Invoke Eigen::Matrix",
            "PyTorch uses oneDNN/BLAS internally, but use an available vendor BLAS for the candidate.",
        )
        for sentence in forbidden:
            with self.subTest(sentence=sentence):
                with self.assertRaises(candidate_policy.ExternalLibraryPlanError):
                    candidate_policy.check_plan_dependencies("packed_gemm", sentence)

        for sentence in ("PyTorch uses oneDNN/BLAS internally",
                         "Use 4x4VL microkernel to exceed PyTorch CPU; PyTorch uses oneDNN/BLAS internally.",
                         "PyTorch may already use oneDNN or OpenBLAS as its backend.",
                         "the PyTorch reference calls oneDNN",
                         "the PyTorch reference calls cblas_sgemm",
                         "Use BLAS-style blocking with handwritten SVE loops",
                         "Do not call BLAS. Compare with cblas_sgemm as a baseline."):
            with self.subTest(sentence=sentence):
                candidate_policy.check_plan_dependencies("sve_blis_style_gemm", sentence,
                                                         family="sve-blis-style-gemm")

    def test_full_call_reference_timing_does_not_require_pytorch(self):
        reference_timing = (
            "Harness: measure paired warmed full-call timing medians against PyTorch and the best prior candidate "
            "under matching conditions, including allocation, all packing, interleaving, stores, and cleanup.",
            "Measure per-call timing against PyTorch.",
            "Report single-call timing for the PyTorch reference.",
            "Use paired timing against PyTorch.",
            "Measure tensor re-use against PyTorch.",
        )
        for sentence in reference_timing:
            with self.subTest(sentence=sentence):
                candidate_policy.check_plan_dependencies(None, sentence)

        for sentence in ("call PyTorch", "delegate to PyTorch", "use OpenBLAS", "invoke vendor SVE BLAS",
                         "call helpers from PyTorch", "re-use PyTorch"):
            with self.subTest(sentence=sentence):
                with self.assertRaises(candidate_policy.ExternalLibraryPlanError):
                    candidate_policy.check_plan_dependencies(None, sentence)

    def test_route_control_counts_consecutive_switches(self):
        state = {"history": []}
        self.assertEqual(workflow.route_control(state)["consecutive_switches"], 0)
        for changed, expected in ((True, 1), (True, 2), (False, 0), (True, 1)):
            state["history"].append({"route_control": {"route_changed": changed}})
            self.assertEqual(workflow.route_control(state)["consecutive_switches"], expected)
        state["history"].append({})
        self.assertEqual(workflow.route_control(state)["consecutive_switches"], 0)

    def test_route_limits_distinguish_compile_failure_spills_and_measured_stall(self):
        normal = self.fixture.ssh
        rounds = ["compile", "spills", "measured", "measured", "compile", "compile", "compile", "compile", "measured"]
        candidate_round = 0

        def ssh(command, **kwargs):
            nonlocal candidate_round
            response = normal(command, **kwargs)
            if json.loads(kwargs["input"]).get("source") != "candidate":
                return response
            profile, candidate_round = rounds[candidate_round], candidate_round + 1
            if profile == "compile":
                response.stdout = json.dumps({"status": "failed", "error": {
                    "stage": "compile", "reason": "fixture compiler error"}})
            else:
                value = json.loads(response.stdout)
                value["results"]["timing"]["candidate_median_ns"] = 150
                value["results"]["candidate"]["binary_xray"] = {
                    "status": "ok", "hot_loop_spills": 2 if profile == "spills" else 0}
                response.stdout = json.dumps(value)
            return response

        self.fixture.ssh = ssh
        self.assertEqual(self.fixture.run_controller("--problems", "6", "--round-budget", str(len(rounds)),
            "--frozen-starts", str(self.manifest()), "--supervisor-policy", "fixed",
            "--role-repair-limit", "0"), 0)
        run = Path(self.fixture.state()["tasks"]["6"]["run_dir"])
        history = json.loads((run / "loop/state.json").read_text())["history"]
        route = [event["route_control"] for event in history]
        self.assertEqual([row["last_round_diagnosis"] for row in route[:4]],
                         ["compile_failed", "hot_loop_spills", "measured_stall", "measured_stall"])
        self.assertEqual([row["measured_stall_count"] for row in route], [0, 0, 1, 2, 0, 0, 0, 0, 1])
        self.assertEqual([row["switch_trigger"] for row in route],
                         [None, None, None, "measured_stall_limit",
                          None, None, None, "no_improvement_limit", None])
        self.assertEqual([event["round"] for event, row in zip(history, route) if row["route_changed"]],
                         [5, 9])
        self.assertEqual({event["supervisor"]["route"]["family"] for event in history}, {"fixture"})
        self.assertEqual([r["role"] for r in self.requests if r["role"] in ("P1", "P2")],
                         ["P1", "P2"] * 4 + ["P1"])
        planner_inputs = [r["input"] for r in self.requests if r["role"] in ("P1", "P2")]
        self.assertEqual(planner_inputs[1]["route_control"]["last_round_diagnosis"], "compile_failed")
        self.assertEqual(planner_inputs[2]["route_control"]["last_round_diagnosis"], "hot_loop_spills")

    def test_repeated_spills_trigger_measured_stall_route_switch(self):
        diagnostic = {"binary_xray": {"status": "ok", "hot_loop_spills": 2},
                      "timing_comparison": {"status": "comparable"}}
        state = {"no_improvement_streak": 0, "measured_stall_count": 0,
                 "last_round_diagnosis": None}
        first = workflow._route_progress(state, route_changed=False,
                                         performance="not_faster", diagnostic=diagnostic)
        self.assertEqual(first["last_round_diagnosis"], "hot_loop_spills")
        self.assertEqual(first["measured_stall_count"], 0)
        self.assertFalse(first["must_switch_route"])
        second_state = {**state, **first}
        second = workflow._route_progress(second_state, route_changed=False,
                                          performance="not_faster", diagnostic=diagnostic)
        self.assertEqual(second["last_round_diagnosis"], "measured_stall")
        self.assertEqual(second["measured_stall_count"], workflow.MEASURED_STALL_LIMIT)
        self.assertEqual(second["switch_trigger"], "measured_stall_limit")
        self.assertTrue(second["must_switch_route"])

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
        quirks = candidate_policy.model_contract()["aarch64_compiler_quirks"]
        for request in self.requests[-2:]:
            self.assertEqual(request["input"]["candidate_constraints"]["aarch64_compiler_quirks"], quirks)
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

    def test_openai_responses_retries_transient_failures_then_returns(self):
        class Error429(Exception):
            status_code = 429

        class APIConnectionError(Exception):
            pass

        class Response:
            output_text = '{"ok": true}'
            model = "fixture"
            id = "response"
            usage = None

        class Responses:
            def __init__(self):
                self.calls = 0

            def create(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise Error429("busy")
                if self.calls == 2:
                    raise APIConnectionError("disconnected")
                return Response()

        class Client:
            def __init__(self):
                self.responses = Responses()

        request = {"role": "Coder", "system": "system", "input": {},
                   "output_schema": {"type": "object", "properties": {
                       "ok": {"type": "boolean"}}, "required": ["ok"],
                       "additionalProperties": False}}
        client = Client()
        with patch.dict(os.environ, {"CORE_FORGE_OPENAI_TRANSIENT_RETRIES": "5",
                                     "CORE_FORGE_OPENAI_RETRY_BASE_SECONDS": "0"}), \
                patch.object(workflow.role_context.time, "sleep") as sleep:
            result = workflow.role_context.OpenAIResponses(client=client)(request)
        self.assertEqual(result.output, '{"ok": true}')
        self.assertEqual(client.responses.calls, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_openai_responses_does_not_retry_bad_request(self):
        class BadRequest(Exception):
            status_code = 400

        class Responses:
            calls = 0

            def create(self, **kwargs):
                self.calls += 1
                raise BadRequest("invalid schema")

        class Client:
            def __init__(self):
                self.responses = Responses()

        request = {"role": "Coder", "system": "system", "input": {},
                   "output_schema": {"type": "object", "properties": {},
                                     "required": [], "additionalProperties": False}}
        client = Client()
        with patch.object(workflow.role_context.time, "sleep") as sleep:
            with self.assertRaises(workflow.role_context.ProviderCallError) as raised:
                workflow.role_context.OpenAIResponses(client=client)(request)
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(client.responses.calls, 1)
        sleep.assert_not_called()

    def test_openai_responses_marks_exhausted_transient_retries_retryable(self):
        class ServiceUnavailable(Exception):
            status_code = 503

        class Responses:
            calls = 0

            def create(self, **kwargs):
                self.calls += 1
                raise ServiceUnavailable("unavailable")

        class Client:
            def __init__(self):
                self.responses = Responses()

        request = {"role": "Coder", "system": "system", "input": {},
                   "output_schema": {"type": "object", "properties": {},
                                     "required": [], "additionalProperties": False}}
        client = Client()
        with patch.dict(os.environ, {"CORE_FORGE_OPENAI_TRANSIENT_RETRIES": "2",
                                     "CORE_FORGE_OPENAI_RETRY_BASE_SECONDS": "0"}), \
                patch.object(workflow.role_context.time, "sleep") as sleep:
            with self.assertRaises(workflow.role_context.ProviderCallError) as raised:
                workflow.role_context.OpenAIResponses(client=client)(request)
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(client.responses.calls, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_request_context_deduplicates_two_round_diagnostics_without_loss(self):
        source0, source1, source2 = "0" * 64, "1" * 64, "2" * 64
        pmu = {"cycles": 100, "instructions": 200, "cache-misses": 3,
               "L1-dcache-load-misses": 4, "l2d_cache_refill": 5}
        timing = {"status": "comparable", "candidate_median_ns": 2_000_000,
                  "reference_median_ns": 3_000_000, "speedup": 1.5,
                  "candidate_over_reference": 2 / 3}
        repeated_rules = {"scope": "warmed full operator scope with loop and call overhead included",
                          "limitation": "PMU diagnostics do not establish bandwidth, stalls, spills or causality",
                          "comparison_rule": "matching protocol context and usable event quality are required",
                          "interpretation": "timing medians determine speed; counters refine hardware hypotheses",
                          "usage": "unknown measurements remain unknown and must not support speed claims"}
        long_focus = "focus " + ("vector/cache/register hypothesis " * 30)
        long_changes = ["change " + ("detail " * 24) for _ in range(4)]
        quality = {name: {"status": "usable", "running_percent": 100.0} for name in pmu}
        diagnostic = {"parent_source_sha256": source0, "candidate_source_sha256": source1,
                      "timing_comparison": timing,
                      "perf": {"candidate": {"status": "ok", "per_call": pmu,
                                                "per_call_range": {name: [value * .9, value * 1.1] for name, value in pmu.items()},
                                                "quality": quality, **repeated_rules},
                               "reference": {"status": "ok", "per_call": pmu,
                                               "per_call_range": {name: [value * .9, value * 1.1] for name, value in pmu.items()},
                                               "quality": quality, **repeated_rules}},
                      "comparison": {"status": "comparable", "events": {
                          name: {"parent": value, "candidate": value * 0.9,
                                 "change_percent": -10.0} for name, value in pmu.items()},
                                     "interpretation": repeated_rules["interpretation"]}}
        route_data = {"family": "fixture", "route_id": "route-2", "reason": "r", "applicability": "a"}
        state = {"task": "KERNELBENCH_L1_006", "problem": 6, "round": 2, "budget": 4,
                 "route": route_data, "no_improvement_streak": 0, "must_switch_route": False,
                 "start_source_sha256": source0, "best_source_sha256": source2,
                 "best_source_text": "float kernel() { return 0; }",
                 "best_absolute_source_sha256": source2, "best_relative_source_sha256": source2,
                 "start_construction": {"task": "KERNELBENCH_L1_006", "problem": 6,
                                         "algorithm": route_data, "source_sha256": source0,
                                         "workspace_bytes": 0, "search_rounds_consumed": 0},
                 "history": [], "diagnostics": {"start": diagnostic, "recent": [diagnostic, diagnostic]}}
        for number, source in ((1, source1), (2, source2)):
            state["history"].append({"round": number, "supervisor": {"route": route_data, "focus": long_focus},
                                     "planner": {"planner": "P1", "route": route_data, "changes": long_changes},
                                     "outcome": "confirmed_candidate", "performance": "confirmed_improvement",
                                     "diagnostic": {**diagnostic, "candidate_source_sha256": source}})
        contract = {"task": state["task"], "problem": state["problem"]}
        hardware = {"role": "Supervisor", "target": "armv8_sve_codex", "runtime": {"threads": 1},
                    "isa": {"sve": True}, "cpu": {"physical_core_count": 1}}
        route = workflow.architector.Route.model_validate(route_data)
        decision = workflow.SupervisorDecision(parent="best", action="continue", planner="P1",
                                               focus="focus", route=route, diagnosis="d")
        plan = workflow.Plan(status="propose", task=state["task"], planner="P1", route=route,
                             focus="focus", changes=["tile"], reason="r")
        requests = [workflow.supervisor_request(contract, hardware, state),
                    workflow.p3_request(contract, hardware, state, decision),
                    workflow.dispatch_request(contract, hardware, state, decision, route),
                    workflow.planner_request(contract, hardware, state, decision),
                    workflow.coder_request(contract, hardware, state, decision, plan)]
        encoded = [json.dumps(request["input"], sort_keys=True).encode() for request in requests]
        legacy = []
        for request in requests:
            old = deepcopy(request)
            old["input"]["workflow_state"]["diagnostics"] = deepcopy(state["diagnostics"])
            old["input"]["diagnostic_feedback"] = {"start": deepcopy(state["diagnostics"]["start"]),
                                                     "recent": deepcopy(state["diagnostics"]["recent"]),
                                                     **repeated_rules}
            old["input"]["optimization_history"]["recent"] = [
                {**row, "pmu_comparison": deepcopy(diagnostic["comparison"]),
                 "timing_comparison": deepcopy(diagnostic["timing_comparison"]),
                 "failure": None, "calls": {"ProviderSession": {"stage_calls": {"Coder": 1}}},
                 "plan_reason": "repeated plan explanation", "supervisor_diagnosis": "diagnosis",
                 "route_control": {"route_changed": False}}
                for row in old["input"]["optimization_history"]["recent"]]
            legacy.append(json.dumps(old["input"], sort_keys=True).encode())
        self.assertLessEqual(len(encoded[0]), 29000)
        self.assertLess(sum(map(len, encoded)), sum(map(len, legacy)) * 0.45)
        supervisor = requests[0]["input"]
        self.assertNotIn("diagnostics", supervisor["workflow_state"])
        self.assertIn("armv8_sve_codex", json.dumps(supervisor["hardware"]))
        self.assertNotIn('"profile_id"', json.dumps(supervisor["hardware"]))
        self.assertIn("v1_r1:11111111", json.dumps(supervisor))
        self.assertIn("cand_ms", json.dumps(supervisor["optimization_history"]))
        self.assertIn("speedup", json.dumps(supervisor["diagnostic_feedback"]))
        self.assertIn("cycles", json.dumps(supervisor["diagnostic_feedback"]))
        masked_text = json.dumps(ablation.without_perf(requests[0])["input"])
        self.assertNotIn('"cycles"', masked_text)
        self.assertNotIn('"pmu_comparison"', masked_text)
        self.assertIn('"timing_comparison"', masked_text)
        masked_rules = ablation.without_perf(requests[0])["input"]["diagnostic_feedback"]["rules"]
        self.assertEqual(set(masked_rules), {"interpretation"})
        failed_state = deepcopy(state)
        failed_state["diagnostics"] = {"start": {"status": "unknown", "reason": "PMU not executed"},
                                        "recent": [{"perf": {"status": "unknown", "reason": "candidate blocked"},
                                                    "comparison": {"status": "unknown", "reason": "no candidate"},
                                                    "failure": {"stage": "compile", "reason": "blocked"}}]}
        failed = workflow.diagnostic_feedback(failed_state)
        self.assertEqual(failed["start"], {"status": "unknown", "reason": "PMU not executed"})
        self.assertEqual(failed["recent"][0]["perf"], {"status": "unknown", "reason": "candidate blocked"})
        self.assertEqual(failed["recent"][0]["pmu_comparison"], {"status": "unknown", "reason": "no candidate"})

    def test_failed_attempt_delta_and_binary_xray_are_visible(self):
        route = {"family": "fixture", "route_id": "fixture", "reason": "r", "applicability": "a"}
        failure = {"stage": "runtime", "reason": "slower " + "x" * 350 + "\nlast error detail"}
        state = {"task": "KERNELBENCH_L1_006", "problem": 6, "round": 1, "budget": 4,
                 "route": route, "no_improvement_streak": 1, "must_switch_route": False,
                 "start_source_sha256": "0" * 64, "best_source_sha256": "0" * 64,
                 "best_source_text": "int coreforge_kernel() { return 1; }",
                 "start_construction": {"source_sha256": "0" * 64}, "history": [],
                 "diagnostics": {"start": {"status": "unknown", "reason": "missing"},
                                 "recent": [{"failure": failure, "binary_xray": {
                                     "status": "partial", "reason": "hot_loop_not_located",
                                     "hot_loop_spills": 0}}]},
                 "last_attempt_delta": {"outcome": "invalid_candidate", "performance": "not_faster",
                                        "diff": "@@ -1 +1 @@\n-int coreforge_kernel() { return 1; }\n+int coreforge_kernel() { return 2; }\n",
                                        "failure": failure},
                 "hardware_limits_anchor": {"cache_capacity": {"L1": "64K"}, "vector_peak": "unknown"}}
        contract = {"task": state["task"], "problem": state["problem"]}
        hardware = {"role": "Supervisor", "target": "armv8_sve_codex", "runtime": {"threads": 1}}
        route_model = workflow.architector.Route.model_validate(route)
        decision = workflow.SupervisorDecision(parent="best", action="continue", planner="P1",
                                               focus="focus", route=route_model, diagnosis="d")
        plan = workflow.Plan(status="propose", task=state["task"], planner="P1", route=route_model,
                             focus="focus", changes=["tile"], reason="r")
        supervisor = workflow.supervisor_request(contract, hardware, state)["input"]
        planner = workflow.planner_request(contract, hardware, state, decision)["input"]
        self.assertIn("return 1", supervisor["best_source_view"]["source"])
        self.assertIn("return 1", planner["parent_source"])
        self.assertIn("return 2", supervisor["last_attempt_delta"]["diff"])
        for request in (supervisor, planner):
            self.assertNotIn("last_attempt_delta", request["workflow_state"])
            self.assertNotIn("hardware_limits_anchor", request["workflow_state"])
            self.assertEqual(request["last_attempt_delta"]["failure"],
                             {"stage": "runtime", "reason": failure["reason"][:300]})
            diagnostics = request["diagnostic_feedback"]
            self.assertEqual(diagnostics["hardware_limits_anchor"], state["hardware_limits_anchor"])
            self.assertEqual(diagnostics["recent"][-1]["failure"], failure)
            self.assertEqual(diagnostics["recent"][-1]["binary_xray"],
                             {"status": "partial", "reason": "hot_loop_not_located"})
        record = workflow._diagnostic_record({"candidate": {"source_sha256": "1" * 64,
            "binary_xray": {"status": "ok", "hot_loop_fmla": 12, "hot_loop_spills": 3}},
            "timing": {}, "perf": {"status": "unknown", "reason": "not run"}},
            parent_source_sha256="0" * 64)
        self.assertEqual(record["binary_xray"]["hot_loop_spills"], 3)

    def test_arm_hardware_anchor_uses_data_cache_and_compact_isa_fields(self):
        hardware = {"memory": {"caches": [
            {"level": "1", "type": "Data", "size": "64K"},
            {"level": "1", "type": "Instruction", "size": "32K"},
            {"level": "2", "type": "Unified", "size": "1280K"},
            {"level": "3", "type": "Unified", "size": "71680K"},
        ]}, "isa": {
            "sve": {"os_supported": True, "vector_length_bytes": 32,
                    "compile_run": {"ok": True, "stdout": "32"}},
            "neon": {"os_supported": True, "compile_run": {"ok": True}},
        }}
        self.assertEqual(workflow._hardware_limits_anchor(hardware), {
            "cache_capacity": {"L1D": "64K", "L2": "1280K"}, "vector_peak": "unknown",
            "sve_supported": True, "sve_vector_bytes": 32, "neon_supported": True,
        })

    def test_binary_xray_reports_counts_only_for_located_hot_loops(self):
        cpu = workflow.kernelbench_cpu
        source = self.fixture.root / "audit.c"
        source.write_text("int coreforge_kernel(void) { return 0; }\n")

        def spawn(argv, directory, *_args):
            if directory.name == "compile":
                Path(argv[argv.index("-o") + 1]).write_bytes(b"test binary")
            return ("0000 T coreforge_kernel\n" if directory.name == "entry_symbol" else "", {})

        cases = (
            ({"status": "unknown", "reason": "objdump_unavailable"},
             {"status": "unknown", "reason": "objdump_unavailable"}),
            ({"status": "partial", "reason": "hot_loop_not_located",
              "aggregate": {"hot_loop_z_spills": [], "hot_loop_p_spills": []}},
             {"status": "partial", "reason": "hot_loop_not_located"}),
            ({"status": "ok", "aggregate": {"hot_loop_z_spills": []}},
             {"status": "unknown", "reason": "hot_loop_statistics_unavailable"}),
            ({"status": "ok", "aggregate": {"hot_loop_z_spills": [], "hot_loop_p_spills": [],
                                           "hot_loop_fmla": 4, "hot_loop_instructions": 11,
                                           "hot_loop_gather_scatter": 2, "hot_loop_scalar_calls": 5,
                                           "hot_loop_call_targets": ["expf", "tanhf", "sqrtf", "logf", "cosf"]}},
             {"status": "ok", "hot_loop_spills": 0, "hot_loop_z_spills": 0,
              "hot_loop_p_spills": 0, "hot_loop_v_spills": 0, "hot_loop_fmla": 4,
              "hot_loop_instructions": 11, "hot_loop_fmla_ratio": 0.364,
              "hot_loop_gather_scatter": 2, "hot_loop_scalar_calls": 5,
              "hot_loop_call_targets": ["expf", "tanhf", "sqrtf", "logf"]}),
            ({"status": "ok", "aggregate": {"hot_loop_z_spills": [{}], "hot_loop_p_spills": [{}],
                                           "hot_loop_v_spills": [{}, {}, {}], "hot_loop_fmla": 4}},
             {"status": "ok", "hot_loop_spills": 5, "hot_loop_z_spills": 1,
              "hot_loop_p_spills": 1, "hot_loop_v_spills": 3, "hot_loop_fmla": 4,
              "hot_loop_instructions": 0, "hot_loop_fmla_ratio": None,
              "hot_loop_gather_scatter": 0, "hot_loop_scalar_calls": 0}),
            ({"status": "ok", "aggregate": {"hot_loop_z_spills": [], "hot_loop_p_spills": [],
                                           "hot_loop_v_spills": None}},
             {"status": "unknown", "reason": "hot_loop_statistics_unavailable"}),
        )
        for index, (audit, expected) in enumerate(cases):
            with self.subTest(audit=audit), patch.object(cpu, "spawn", side_effect=spawn), \
                    patch.object(cpu.binary_audit, "inspect_binary", return_value=audit) as inspect:
                directory = self.fixture.root / f"audit_{index}"
                library = cpu.compile_candidate(1, source, directory, {}, 10, 0,
                                                timeout_for=lambda: 0.25)
                inspect.assert_called_once_with(library, timeout=0.25)
                record = json.loads((directory / "candidate.json").read_text())
                self.assertEqual(record["binary_xray"], expected)
                self.assertEqual(workflow._compact_binary_xray(record["binary_xray"]), expected)

    def test_architector_sve_compiler_guidance_fits_request_budget(self):
        profile = self.fixture.profile
        prior = json.loads(profile.read_text())
        prior["isa"]["sve"] = {"os_supported": True, "vector_length_bytes": 32}
        profile.write_text(json.dumps(prior))
        environment = workflow.architector.remote_environment(97, profile, "80")
        request = workflow.architector.request(97, environment, opening_book_enabled=True)
        quirks = candidate_policy.model_contract()["aarch64_compiler_quirks"]
        self.assertEqual(request["input"]["candidate_constraints"]["aarch64_compiler_quirks"], quirks)
        self.assertEqual(len(quirks), 2)
        self.assertIn("sizeless SVE types", quirks[0])
        self.assertIn("volatile size_t vl_raw = svcntw(); size_t vl = vl_raw;", quirks[1])
        self.assertIn("__builtin_mul_overflow", quirks[1])
        self.assertEqual(request["budget"]["reference"], 6000)
        self.assertFalse(request["budget"]["over_reference"])

    def test_model_requests_lock_task_and_planner_enums_in_strict_schemas(self):
        contract = tasks.contract(6)
        hardware = {"role": "Supervisor", "target": "armv8_sve_codex",
                    "runtime": {"threads": 1}}
        route_data = {"family": "fixture", "route_id": "fixture", "reason": "r",
                      "applicability": "a"}
        route = workflow.architector.Route.model_validate(route_data)
        decision = workflow.SupervisorDecision(parent="best", action="continue", planner="P2",
                                               focus="focus", route=route, diagnosis="d")
        state = {"task": contract["task"], "problem": 6, "round": 1, "budget": 4,
                 "route": route_data, "no_improvement_streak": 0, "must_switch_route": False,
                 "start_source_sha256": "0" * 64, "best_source_sha256": "0" * 64,
                 "best_source_text": "int coreforge_kernel() { return 0; }",
                 "best_absolute_source_sha256": "0" * 64, "best_relative_source_sha256": "0" * 64,
                 "history": [], "diagnostics": {"start": {}, "recent": []}}
        plan = workflow.Plan(status="propose", task=contract["task"], planner="P2",
                             route=route, focus="focus", changes=["tile"], reason="r")
        planner = workflow.planner_request(contract, hardware, state, decision)
        coder = workflow.coder_request(contract, hardware, state, decision, plan)
        repair = workflow.coder_repair_request(contract, hardware, state, decision, plan,
                                               "candidate", {"stage": "compile", "reason": "failed"})
        profile = self.fixture.profile
        arch_environment = workflow.architector.remote_environment(6, profile, "80")
        arch = workflow.architector.request(6, arch_environment)
        arch_repair = workflow.architector._repair_request(
            arch, {"stage": "compile", "reason": "failed"}, 1, None, {"raw": "bad"})
        requests = {"Architector": arch, "ArchitectorRepair": arch_repair,
                    "Planner": planner, "Coder": coder, "CoderRepair": repair}
        for name, request in requests.items():
            schema = request["output_schema"]
            self.assertEqual(schema["properties"]["task"]["enum"], [contract["task"]], name)
            strict = workflow.role_context._responses_schema(schema)
            self.assertEqual(strict["properties"]["task"]["enum"], [contract["task"]], name)
        for name in ("Planner",):
            self.assertEqual(requests[name]["output_schema"]["properties"]["planner"]["enum"], ["P2"])
            strict = workflow.role_context._responses_schema(requests[name]["output_schema"])
            self.assertEqual(strict["properties"]["planner"]["enum"], ["P2"])

    def test_best_source_view_preserves_leading_microkernel_and_entry(self):
        helper = ("static void microkernel(float *a) {\n"
                  "    for (int i = 0; i < 32; ++i) a[i] *= 2;\n}\n")
        entry = 'extern "C" int coreforge_kernel(float *a) { microkernel(a); return 0; }\n'
        medium = helper + "/* spacer */\n" * 600 + entry
        self.assertEqual(workflow._best_source_view(medium), {"status": "complete", "source": medium})
        long_source = helper + "/* spacer */\n" * 1000 + entry
        view = workflow._best_source_view(long_source)
        self.assertTrue(view["truncated"])
        self.assertLessEqual(len(view["source"]), 10000)
        self.assertIn(helper, view["source"])
        self.assertIn(entry, view["source"])


if __name__ == "__main__":
    unittest.main()
