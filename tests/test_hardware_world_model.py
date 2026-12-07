"""Behavioral checks for the offline model; fixtures are synthetic measurements."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workflow import hardware_world_model as wm


def fixture_model():
    probes = {
        "svcntw": 8, "probe1_sve_fma_gflops": {"acc12": 96.},
        "probe2_microkernel_l1_gflops": {
            "4x2VL_u1": 45., "4x4VL_u1": 55., "6x3VL_u1": 56.,
            "6x4VL_u1": 56., "8x2VL_u1": 53., "8x3VL_u1": 44.,
        },
        "probe3_cache_bw_gbps": {"8KiB": 100., "64KiB": 110., "256KiB": 90.,
                                 "1024KiB": 80., "65536KiB": 36.},
        "probe4a_multirow_a_ns_per_k": {
            "256B": {"MR4": .7, "MR6": 1., "MR8": 1.4},
            "32KiB": {"MR4": .7, "MR6": 3., "MR8": 6.},
            "16KiB_plus_256B": {"MR4": .7, "MR6": 1., "MR8": 1.4},
        },
        "probe4b_bstrip_gbps": {name: {"kc128": 50., "kc256": 35.}
                                for name in ("96B_packed", "256B", "1KiB", "4KiB", "8KiB",
                                             "16KiB", "16KiB_plus_256B", "32KiB")},
    }
    cold = {"probe4b_cold_matrix_gbps": {
        f"N{n}": {f"{nr}vl_kc{kc}": bw for nr in (2, 3) for kc in (128, 256)}
        for n, bw in ((64, 70.), (256, 30.), (1024, 15.), (4096, 10.))}}
    return wm.snapshot({"target": "synthetic", "cpu": 80, "sve_vl": 8,
                        "compiler": "fixture", "flags": ["-fPIC"]},
                       {"gemm": {"probes": probes, "cold_probes": cold}})


def fixture_task():
    return {"op_family": "gemm", "dtype": "float32",
            "workload": {"M": 192, "K": 256, "N": 256, "A_layout": "mk", "B_layout": "kn"}}


def fixture_design(mr=4, nr=4):
    return {"op_family": "gemm", "kind": "independent", "route_id": "original_unpacked_8x2_description",
            "base_source_sha256": wm.digest("frozen-baseline"), "implementation": {
                "isa_path": "sve_fp32_fmla", "microkernel": {"MR": mr, "NR_VL": nr, "unroll_k": 1},
                "tiling": {"MC": 96, "KC": 128, "NC": 128}, "loop_order": ["k0", "m0", "n0"],
                "packing": {"A": {"enabled": True, "method": "scalar_interleave", "scope": ["k0", "m0"]},
                            "B": {"enabled": True, "method": "vector_copy", "scope": ["k0", "m0", "n0"]}}}}


def bound_observation(prediction, actual, **changes):
    binding = {"source_sha256": wm.digest([prediction["design_sha256"], "source"]),
               "binary_sha256": wm.digest([prediction["design_sha256"], "binary"]),
               "design_sha256": prediction["design_sha256"]}
    observation = {"prediction_sha256": prediction["sha256"], "status": "passed", "variant": "original",
                   "measurement_confirmed": True, "implementation_matches": True,
                   "actual_s": actual, "uncertainty_s": 0., **binding,
                   "task_sha256": prediction["task_sha256"], "environment_sha256": prediction["environment_sha256"]}
    observation.update(changes)
    return observation, binding


class WorldModelTests(unittest.TestCase):
    def setUp(self):
        self.model, self.task = fixture_model(), fixture_task()

    def test_route_name_does_not_lock_microkernel_packing_or_loop_order(self):
        first = fixture_design(6, 3)
        second = fixture_design(4, 4)
        second["implementation"]["loop_order"] = ["k0", "n0", "m0"]
        second["implementation"]["packing"]["B"]["scope"] = ["k0", "n0"]
        second["implementation"]["packing"]["A"]["scope"] = ["k0", "n0", "m0"]
        for design in (first, second):
            self.assertGreater(wm.predict(self.model, self.task, design)["pred_s"], 0)
        unpacked = fixture_design(6, 3)
        unpacked["implementation"]["packing"]["B"]["enabled"] = False
        self.assertGreater(wm.predict(self.model, self.task, unpacked)["pred_s"], 0)

    def test_packing_scope_accounts_for_repeated_conversion(self):
        inner = fixture_design(6, 3)
        outer = deepcopy(inner)
        outer["implementation"]["loop_order"] = ["k0", "n0", "m0"]
        outer["implementation"]["packing"]["B"]["scope"] = ["k0", "n0"]
        outer["implementation"]["packing"]["A"]["scope"] = ["k0", "n0", "m0"]
        a, b = [wm.predict(self.model, self.task, d) for d in (inner, outer)]
        self.assertAlmostEqual(a["t_pack_b"], 2*b["t_pack_b"])
        self.assertAlmostEqual(b["t_pack_a"], 2*a["t_pack_a"])

    def test_packing_method_is_separate_from_input_layout(self):
        data = deepcopy(self.model["families"])
        data["gemm"]["packing_gbps"] = {"A": {"vector_interleave": 5.}}
        model = wm.snapshot(self.model["environment"], data)
        design = fixture_design()
        original = wm.predict(model, self.task, design)
        design["implementation"]["packing"]["A"]["method"] = "vector_interleave"
        alternate = wm.predict(model, self.task, design)
        self.assertEqual(original["task_sha256"], alternate["task_sha256"])
        self.assertNotEqual(original["t_pack_a"], alternate["t_pack_a"])

    def test_unknown_geometry_retains_exploration_slot(self):
        known = wm.predict(self.model, self.task, fixture_design())
        unknown = wm.predict(self.model, self.task, fixture_design(10, 3))
        self.assertIsNone(unknown["pred_s"])
        self.assertEqual(unknown["unknown_mechanism"][0]["mechanism"], "microkernel_l1")
        selected = wm.shortlist([known, unknown], remaining_rounds=2)
        self.assertEqual(selected[1]["sha256"], unknown["sha256"])
        self.assertEqual(wm.shortlist([known], remaining_rounds=0), [])

    def test_shortlist_rejects_context_mixing_and_deduplicates_names(self):
        first = fixture_design()
        renamed = {**first, "design_id": "new-name", "reason": "another explanation"}
        values = [wm.predict(self.model, self.task, d) for d in (first, renamed)]
        self.assertEqual(len(wm.shortlist(values, remaining_rounds=3)), 1)
        values.append(wm.predict(self.model, self.task, first, version="V1"))
        with self.assertRaises(ValueError):
            wm.shortlist(values, remaining_rounds=3)

    def test_independent_design_survives_best_change_but_incremental_does_not(self):
        independent = fixture_design()
        context = dict(task_matches=True, environment_matches=True, route_id=independent["route_id"],
                       baseline_source_sha256=independent["base_source_sha256"], best_source_sha256="new-best")
        self.assertTrue(wm.reusable(independent, **context))
        self.assertFalse(wm.reusable({**independent, "kind": "incremental"}, **context))
        self.assertFalse(wm.reusable(independent, **{**context, "route_id": "changed-algorithm"}))

    def test_rank_reversal_triggers_below_ratio_threshold(self):
        values = sorted([wm.predict(self.model, self.task, fixture_design(*shape))
                         for shape in ((4, 4), (6, 4))], key=lambda p: p["pred_s"])
        first, a = bound_observation(values[0], values[1]["pred_s"]*1.05)
        second, b = bound_observation(values[1], values[0]["pred_s"])
        report = wm.audit(values, [first, second], {values[0]["sha256"]: a, values[1]["sha256"]: b},
                          probe_budget_seconds=.5)
        self.assertEqual([e["trigger"] for e in report["events"]], ["rank_reversal"])
        self.assertEqual(len(report["probe_requests"]), 1)
        self.assertEqual(report["probe_requests"][0]["max_seconds"], .5)

    def test_invalid_or_mismatched_measurements_never_calibrate(self):
        prediction = wm.predict(self.model, self.task, fixture_design())
        for changes in ({"status": "failed"}, {"status": "timeout"}, {"source_sha256": "wrong"},
                        {"variant": "smoke"}, {"measurement_confirmed": False},
                        {"implementation_matches": False}, {"actual_s": float("inf")}):
            with self.subTest(changes=changes):
                observation, binding = bound_observation(prediction, prediction["pred_s"]*4, **changes)
                report = wm.audit([prediction], [observation], {prediction["sha256"]: binding}, probe_budget_seconds=1)
                self.assertFalse(report["residuals"])
                self.assertFalse(report["probe_requests"])
                self.assertTrue(report["excluded"])

    def test_noise_overlapping_rank_reversal_is_not_a_trigger(self):
        values = sorted([wm.predict(self.model, self.task, fixture_design(*shape))
                         for shape in ((4, 4), (6, 4))], key=lambda p: p["pred_s"])
        a, ba = bound_observation(values[0], values[1]["pred_s"], uncertainty_s=1.)
        b, bb = bound_observation(values[1], values[0]["pred_s"], uncertainty_s=1.)
        self.assertFalse(wm.audit(values, [a, b], {values[0]["sha256"]: ba, values[1]["sha256"]: bb})["events"])

    def test_other_op_family_uses_generic_contract_and_unknown_exit(self):
        task = {"op_family": "reduction", "workload": {"length": 1024}}
        design = {"op_family": "reduction", "kind": "independent", "route_id": "tree",
                  "base_source_sha256": "baseline", "implementation": {"fanout": 8}}
        unknown = wm.predict(self.model, task, design)
        self.assertEqual(wm.audit([unknown], [], {})["unknown_mechanism"][0]["op_family"], "reduction")
        adapter = lambda *args: {"pred_s": .1, "mechanisms": []}
        prediction = wm.predict(self.model, task, design, version="tree_cost", adapters={"reduction": adapter})
        observation, binding = bound_observation(prediction, 1.)
        report = wm.audit([prediction], [observation], {prediction["sha256"]: binding}, probe_budget_seconds=1)
        self.assertEqual(report["unknown_mechanism"][0]["mechanism"], "unknown_mechanism")

    def test_probe_update_needs_distinct_bound_holdout_and_preserves_old_model(self):
        first = fixture_design()
        held = deepcopy(first)
        held["implementation"]["tiling"]["KC"] = 64
        old, hold = [wm.predict(self.model, self.task, d) for d in (first, held)]
        target_data = deepcopy(self.model["families"])
        target_data["gemm"]["probes"]["probe2_microkernel_l1_gflops"]["4x4VL_u1"] = 27.5
        target = wm.snapshot(self.model["environment"], target_data)
        actual, held_actual = [wm.predict(target, self.task, d)["pred_s"] for d in (first, held)]
        observation, binding = bound_observation(old, actual)
        request = wm.audit([old], [observation], {old["sha256"]: binding}, probe_budget_seconds=1)["probe_requests"][0]
        result = {"request_sha256": request["sha256"], "environment_sha256": request["environment_sha256"],
                  "scope": request["scope"], "metric": "gflops", "status": "passed",
                  "elapsed_seconds": .1, "samples": [27.5, 27.5, 27.5]}
        held_observation, held_binding = bound_observation(hold, held_actual)
        holdouts = [{"prediction": hold, "observation": held_observation, "binding": held_binding, "task": self.task}]
        original = deepcopy(self.model)
        update = wm.update_from_probe(self.model, request, result, holdouts)
        self.assertEqual(update["status"], "accepted")
        self.assertEqual(update["model"]["parent_sha256"], original["sha256"])
        self.assertEqual(self.model, original)
        self.assertEqual(old, wm.predict(self.model, self.task, first))
        self.assertEqual(wm.update_from_probe(self.model, request, result, [])["status"], "rejected")
        wrong_result = {**result, "environment_sha256": "other-machine"}
        with self.assertRaises(ValueError):
            wm.update_from_probe(self.model, request, wrong_result, holdouts)
        with self.assertRaises(ValueError):
            wm.update_from_probe(self.model, request, {**result, "elapsed_seconds": 2.}, holdouts)
        with self.assertRaises(ValueError):
            wm.update_from_probe(self.model, request, result, [{**holdouts[0], "prediction": old}])

    def test_replay_has_no_access_to_historical_actual(self):
        spec = dict(M=192, K=256, N=256, MR=4, NR_VL=4, unroll_k=1,
                    MC=96, KC=128, NC=128, pack_a=1, pack_b=1, layout="ab", loop_order="kij")
        self.assertEqual(wm.replay_mvp(self.model, {**spec, "actual_s": 1.}),
                         wm.replay_mvp(self.model, {**spec, "actual_s": 100.}))

    def test_mutated_snapshots_and_noninteger_parameters_are_rejected(self):
        broken = deepcopy(self.model)
        broken["environment"]["cpu"] = 0
        with self.assertRaises(ValueError):
            wm.predict(broken, self.task, fixture_design())
        design = fixture_design()
        design["implementation"]["tiling"]["KC"] = [64, 128]
        with self.assertRaises(ValueError):
            wm.predict(self.model, self.task, design)


if __name__ == "__main__":
    unittest.main()
