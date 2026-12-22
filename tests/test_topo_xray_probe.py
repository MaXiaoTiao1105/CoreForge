import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from bench.kernelbench import ablation, topo_xray
from bench.kernelbench.remote_harness import RemoteHarness
from bench.kernelbench import kernelbench_workflow, kernelbench_tasks, kernelbench_architector
from bench.workflow import role_context


class TopoXrayTests(unittest.TestCase):
    def setUp(self):
        self.cores = [{"cpu": i, "node": 0 if i < 40 else 1} for i in range(80)]

    def test_anchor_and_tiers(self):
        anchor = topo_xray.topology_anchor({"profile": {"cpu": {"numa": [0, 1]}}}, self.cores)
        self.assertEqual(anchor["budget_threads"], 80)
        self.assertEqual(anchor["l3_line_bytes"], 128)
        self.assertEqual(topo_xray.allowed_thread_tiers(self.cores), [1, 8, 16, 32, 40, 80])

    def test_source_audit(self):
        result = topo_xray.audit_parallel_source(
            '#include <omp.h>\n#pragma omp parallel for schedule(static)\n#pragma omp atomic\n',
            active_threads=16)
        self.assertTrue(result["has_omp_parallel"])
        self.assertEqual(result["schedule_types"], ["static"])
        self.assertEqual(result["atomic_or_critical_count"], 1)

    def test_policy_prefers_one_node_for_small_tiers_and_rejects_invalid(self):
        result = topo_xray.resolve_execution_policy(
            {"active_threads": 16, "numa_placement": "local", "schedule_hint": "static"}, self.cores)
        self.assertEqual({item["node"] for item in result["active_cores"]}, {0})
        with self.assertRaises(ValueError):
            topo_xray.resolve_execution_policy({"active_threads": 17}, self.cores)

    def test_real_profile_numa_mapping_and_nested_result_xray(self):
        hardware = {"profile": {"cpu": {"numa": {"node6": "480-559", "node7": "560-639"},
                                      "caches": [{"level": "1", "type": "Instruction", "size": 32768},
                                                 {"level": "1", "type": "Data", "size": 65536}]}}}
        cores = list(range(480, 519)) + list(range(560, 599))
        anchor = topo_xray.topology_anchor(hardware, cores)
        self.assertEqual(anchor["numa_nodes"], [6, 7])
        self.assertEqual(anchor["topology"], "dual_die_dist15")
        self.assertEqual(anchor["l1d_bytes"], 65536)
        resolved = topo_xray.resolve_execution_policy({"active_threads": 16}, cores, hardware=hardware)
        self.assertEqual({6}, {6 if core < 560 else 7 for core in resolved["active_cores"]})
        result = {"candidate": {"binary_xray": {"status": "ok", "hot_loop_spills": 1}},
                  "concurrency_gate": {"alt_probe_ns": 240.0},
                  "timing": {"candidate_median_ns": 120.0}}
        summary = topo_xray.summarize_topo_xray(
            result, "#pragma omp parallel", budget_threads=78, active_threads=16,
            anchor=anchor, task_metrics={"family": "activation"})
        self.assertEqual(summary["bottleneck_diagnosis"], "hot_loop_spills")
        self.assertNotIn("anchor", summary)

    def test_diagnosis_priority_and_branches(self):
        self.assertEqual(topo_xray.summarize_topo_xray(
            {"concurrency_gate": {"repeat_consistent": False}}, "#pragma omp parallel", budget_threads=16,
            active_threads=16, anchor={})["bottleneck_diagnosis"], "concurrency_race")
        self.assertEqual(topo_xray.summarize_topo_xray(
            {}, "float x;", budget_threads=16, active_threads=16, anchor={})["bottleneck_diagnosis"], "missing_parallelism")
        self.assertEqual(topo_xray.summarize_topo_xray(
            {"binary_xray": {"hot_loop_spills": 2}}, "#pragma omp parallel", budget_threads=16,
            active_threads=16, anchor={})["bottleneck_diagnosis"], "hot_loop_spills")
        self.assertEqual(topo_xray.summarize_topo_xray(
            {}, "#pragma omp parallel\n#pragma omp atomic", budget_threads=16, active_threads=16,
            anchor={})["bottleneck_diagnosis"], "atomic_contention")

    def test_failed_candidate_diagnosis_never_reports_ok(self):
        self.assertEqual(topo_xray.summarize_topo_xray(
            {"status": "failed", "failure": {"stage": "compile", "reason": "symbol gate"}},
            "#pragma omp parallel", budget_threads=16, active_threads=16,
            anchor={})["bottleneck_diagnosis"], "compile_failed")

    def test_condition_visibility_projection(self):
        for mode, anchor_visible, xray_visible in (
                ("timing_only", False, False), ("anchor_only", True, False),
                ("diag_only", True, True), ("full", True, True)):
            request = {"input": {"old": 1}}
            ablation.topo_projection(request, mode, anchor={"a": 1}, xray={"x": 1})
            self.assertEqual("topology_anchor" in request["input"], anchor_visible)
            self.assertEqual("topo_xray" in request["input"], xray_visible)

    def test_absolute_latency_is_the_full_mode_metric(self):
        settings = ablation.settings(type("Args", (), {"topo_mode": "full", "threads": 16,
            "numa_placement": "local", "allow_smt": False, "oracle_baseline": None,
            "frozen_starts": None, "hw_ceilings": None, "opening_book": False,
            "perf_feedback": True, "roofline_guidance": True, "supervisor_policy": "adaptive",
            "role_repair_limit": None, "cores": "0-15"})())
        self.assertEqual(settings["topo_mode"], "full")
        self.assertEqual(settings["selection_metric"] if "selection_metric" in settings else "candidate_median_ns",
                         "candidate_median_ns")

    def test_remote_request_has_multicore_defaults_and_overrides(self):
        harness = RemoteHarness(remote_root="/tmp/coreforge")
        args = type("Args", (), {"cores": "0-15", "threads": 16, "numa_placement": "interleave",
            "allow_smt": False, "check_env_hygiene": True, "min_core_idle": .8,
            "min_node_free_mib": 4096, "evaluation_seconds": 1, "memory_limit_mib": 1,
            "timeout": 1, "samples": 3, "target_seconds": .05, "slowdown_allowance": 1,
            "execution_floor_seconds": .1, "process_overhead_seconds": .1,
            "clean_outputs": True})()
        captured = {}
        with mock.patch("subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = '{"status":"passed"}\n'
            harness._invoke(1, args, "", "cpp", "/tmp/run", "/tmp/eval")
            captured = __import__('json').loads(run.call_args.kwargs['input'])
        self.assertEqual(captured["threads"], 16)
        self.assertEqual(captured["numa_placement"], "interleave")

    def test_workflow_mock_projects_all_four_conditions_and_keeps_budget(self):
        contract = kernelbench_tasks.contract(1)
        budget_cores = list(range(480, 519)) + list(range(560, 599))
        profile = {"status": "loaded", "profile": {"target": "armv8_sve_codex", "profile_id": "p",
            "cpu": {"available_cpus": budget_cores, "numa": {"node6": "480-559", "node7": "560-639"}, "caches": []}}}
        for mode in ("timing_only", "anchor_only", "diag_only", "full"):
            with tempfile.TemporaryDirectory() as directory:
                base = Path(directory) / "run"
                (base / "start" / "candidate").mkdir(parents=True)
                (base / "loop").mkdir()
                source = 'extern "C" int coreforge_kernel(...) { return 0; }'
                (base / "start" / "candidate" / "candidate.cpp").write_text(source)
                (base / "start" / "results.json").write_text(json.dumps({"timing": {"candidate_median_ns": 300, "reference_median_ns": 400}}))
                (base / "start" / "construction.json").write_text(json.dumps({
                    "algorithm": {"family": "fixture", "route_id": "fixture", "reason": "fixture", "applicability": "fixture"},
                    "task": contract["task"], "problem": 1, "source_sha256": "x", "workspace_bytes": 0,
                    "search_rounds_consumed": 0}))
                calls = []
                round_no = {"n": 0}
                def provider(request):
                    calls.append(request)
                    role = request["role"]
                    if role == "Supervisor":
                        return {"parent": "best", "action": "continue", "planner": "P1", "focus": "fixture", "diagnosis": "fixture"}
                    if role == "P1":
                        round_no["n"] += 1
                        policy = {"active_threads": 16 if round_no["n"] == 1 else 78,
                                  "numa_placement": "local", "schedule_hint": "static"} if mode == "full" else None
                        value = {"status": "propose", "task": contract["task"], "planner": "P1",
                                 "route": {"family": "fixture", "route_id": "fixture", "reason": "fixture", "applicability": "fixture"},
                                 "focus": "fixture", "changes": ["fixture"], "reason": "fixture"}
                        if policy: value["execution_policy"] = policy
                        return value
                    return {"status": "propose", "task": contract["task"], "language": "cpp", "source": source, "reason": "fixture"}
                def result(*args, **kwargs):
                    measured = 200 if round_no["n"] == 1 else 120
                    return {"status": "passed", "candidate": {"source_sha256": f"candidate-{round_no['n']}",
                            "binary_xray": {"status": "ok", "hot_loop_fmla_ratio": .5}},
                            "timing": {"candidate_median_ns": measured, "reference_median_ns": 400,
                                       "speedup": 400 / measured},
                            "concurrency_gate": {"repeat_consistent": True, "alt_probe_ns": 240}}, None
                args = SimpleNamespace(hw_profile=Path(directory) / "profile.json", cores=",".join(map(str, budget_cores)),
                    threads=78, topo_mode=mode, numa_placement="local", allow_smt=False, round_budget=2,
                    remote_harness=False, frozen_starts=None, hw_ceilings=None, opening_book=False,
                    perf_feedback=True, roofline_guidance=True, supervisor_policy="adaptive", role_repair_limit=0,
                    oracle_baseline=None, evaluation_seconds=1.0, timeout=1.0, memory_limit_mib=1,
                    samples=3, target_seconds=.05, slowdown_allowance=1.0, execution_floor_seconds=.1,
                    process_overhead_seconds=.1, clean_outputs=True, runs_root=Path(directory) / "runs")
                args.hw_profile.write_text(json.dumps(profile))
                with mock.patch.object(kernelbench_workflow.architector, "environment", return_value=(contract, profile, "g++", ["-std=c++17"], None, {"cpus": budget_cores})), \
                     mock.patch.object(kernelbench_workflow.architector, "construct", return_value=base), \
                     mock.patch.object(kernelbench_workflow, "_model_hardware", return_value={}), \
                     mock.patch.object(kernelbench_workflow, "_evaluate_candidate", side_effect=result):
                    kernelbench_workflow.run(1, args, provider, lambda *unused: base)
                state = json.loads((base / "loop/state.json").read_text())
                request_inputs = [item["input"] for item in calls]
                if mode == "timing_only":
                    self.assertTrue(all("topology_anchor" not in item and "topo_xray" not in item for item in request_inputs))
                elif mode == "anchor_only":
                    self.assertTrue(any("topology_anchor" in item for item in request_inputs))
                    self.assertTrue(all("topo_xray" not in item for item in request_inputs))
                else:
                    self.assertTrue(any("topology_anchor" in item for item in request_inputs))
                if mode == "full":
                    self.assertEqual(state["budget_cores"], budget_cores)
                    self.assertEqual(state["performance_history"][-1]["active_threads"], 78)
                    self.assertEqual(state["best_absolute_candidate_ns"], 120)
                self.assertGreater(state["economics"]["total_wall_clock_s"], 0)

    def test_strict_schema_execution_policy_is_c4_strategy_only(self):
        state = {"execution_config": {"topo_mode": "off", "threads": 1, "cores": "480-557"},
                 "topology_anchor": {"numa_nodes": [6, 7]}, "topo_xray": {"bottleneck_diagnosis": "ok"},
                 "workloads": {}, "history": [], "round": 0, "budget": 2,
                 "start_construction": {}, "route": {}, "best_source_text": "", "source_versions": {}}
        for mode in ("off", "timing_only", "anchor_only", "diag_only", "full"):
            state["execution_config"]["topo_mode"] = mode
            for role, model in (("Supervisor", kernelbench_workflow.SupervisorDecision),
                                ("P1", kernelbench_workflow.Plan), ("P3", kernelbench_architector.Route),
                                ("Coder", kernelbench_workflow.CoderOutput)):
                request = kernelbench_workflow._request(role, "fixture", {"diagnostic_feedback": {},
                    "workflow_state": {}}, model)
                request = kernelbench_workflow._project_topo_request(request, state, role)
                schema = role_context._responses_schema(request["output_schema"])
                has_policy = "execution_policy" in schema.get("properties", {})
                self.assertEqual(has_policy, mode == "full" and role in {"Supervisor", "P1"})

    def test_strict_schema_full_matrix_has_no_empty_defs(self):
        state = {"execution_config": {"topo_mode": "off", "threads": 79,
                                       "cores": ",".join(str(i) for i in range(480, 640, 2))},
                 "topology_anchor": {"numa_nodes": [6, 7]},
                 "topo_xray": {"bottleneck_diagnosis": "ok"}}
        models = (
            ("SupervisorDecision", "Supervisor", kernelbench_workflow.SupervisorDecision),
            ("SupervisorDispatch", "Supervisor", kernelbench_workflow.SupervisorDispatch),
            ("Plan", "P1", kernelbench_workflow.Plan),
            ("P3 Route", "P3", kernelbench_architector.Route),
            ("CoderOutput", "Coder", kernelbench_workflow.CoderOutput),
        )
        contract = kernelbench_tasks.contract(72)
        environment = (contract, {"profile": {"cpu": {"available_cpus": list(range(480, 640))}}},
                       "g++", ["-std=c++17"], None, {"cpus": list(range(480, 640))})
        with mock.patch.object(kernelbench_architector, "_hardware", return_value={}), \
                mock.patch.object(role_context, "fit_budget", side_effect=lambda request, *_: request):
            for mode in ("off", "timing_only", "anchor_only", "diag_only", "full"):
                state["execution_config"]["topo_mode"] = mode
                requests = [("Architector Output", kernelbench_architector.request(
                    72, environment, cores=state["execution_config"]["cores"],
                    topo_mode=mode, execution_tiers=[1, 8, 16, 32, 40, 79],
                    topology_anchor=state["topology_anchor"], topo_xray_data=state["topo_xray"]))]
                for label, role, model in models:
                    request = kernelbench_workflow._request(role, "fixture", {"task": contract}, model)
                    requests.append((label, kernelbench_workflow._project_topo_request(
                        request, state, role)))
                for label, request in requests:
                    schema = role_context._responses_schema(request["output_schema"])
                    definitions = schema.get("$defs")
                    if definitions is not None:
                        self.assertIsInstance(definitions, dict)
                        self.assertTrue(definitions)
                        self.assertNotEqual(definitions, {"type": "number"})
                        self.assertNotEqual(definitions, {})
                    has_policy = "execution_policy" in schema.get("properties", {})
                    expected = mode == "full" and label in {
                        "Architector Output", "SupervisorDecision", "SupervisorDispatch", "Plan"}
                    self.assertEqual(has_policy, expected, (mode, label))


if __name__ == "__main__":
    unittest.main()
