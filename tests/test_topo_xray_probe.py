import unittest
from unittest import mock

from bench.kernelbench import ablation, topo_xray
from bench.kernelbench.remote_harness import RemoteHarness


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


if __name__ == "__main__":
    unittest.main()
