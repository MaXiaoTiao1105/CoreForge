"""Strategy boundaries, per-workload grid selection, and admission integration."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workflow import sweep
from test_accept import FLAGS, TASK, result

EXAMPLE = json.loads((ROOT / "tasks/GEMM_01_strategy.json").read_text())
TEMPLATE = (ROOT / "tests/fixtures/candidates/gemm_blocked.c").read_text()


def card(data=None):
    return sweep.CARD.validate_json(json.dumps(EXAMPLE if data is None else data))


class StrategyTests(unittest.TestCase):
    def test_joint_grid_is_deterministic_and_empty_grid_means_one_configuration(self):
        data = deepcopy(EXAMPLE)
        data["parameter_grid"] = {"CF_Z": [1, 2], "CF_A": [3, 4]}
        self.assertEqual(sweep.expand_grid(card(data)), [
            {"CF_A": 3, "CF_Z": 1}, {"CF_A": 3, "CF_Z": 2},
            {"CF_A": 4, "CF_Z": 1}, {"CF_A": 4, "CF_Z": 2}])
        data["parameter_grid"] = {}
        self.assertEqual(sweep.expand_grid(card(data)), [{}])

    def test_reject_invalid_grid_and_harness_overrides(self):
        for grid in ({"CF_BLOCK_N": []}, {"CF_BLOCK_N": [1, 1]},
                     {"CF_BLOCK_N": [True]}, {"CF_BLOCK_N": ["32"]},
                     {"CF_BLOCK_N": [0]}, {"CF_BLOCK_N": [-1]},
                     {"CF_BLOCK_N": [1.5]}, {"CF_BLOCK_N": [2147483648]},
                     {"CF_BLOCK_N;exit": [1]}, {"OMP_NUM_THREADS": [1]},
                     {"CF_A": list(range(1, 18))}):
            data = deepcopy(EXAMPLE)
            data["parameter_grid"] = grid
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                card(data)
        for field in ("flags", "tolerance", "workload", "threads"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                card({**EXAMPLE, field: "override"})
        with self.assertRaises(ValueError):
            card({**EXAMPLE, "planner": "P4"})
        with self.assertRaises(ValueError):
            card({**EXAMPLE, "algorithm": "   "})

    def test_combined_changes_require_reason_and_decline_has_no_grid(self):
        data = {**EXAMPLE, "changes": ["blocking", "packing"]}
        with self.assertRaises(ValueError):
            card(data)
        self.assertEqual(len(card({**data, "coupling_reason": "measure packing with its consumer"}).changes), 2)
        decline = {k: EXAMPLE[k] for k in ("schema_version", "task", "planner", "parent")}
        decline.update(status="decline", reason="no supported change")
        self.assertIsInstance(card(decline), sweep.Decline)
        with self.assertRaises(ValueError):
            card({**decline, "parameter_grid": {}})

    def test_failed_points_do_not_block_scan_and_shapes_choose_separately(self):
        calls, records = [], []
        def evaluate(source, variant, index):
            block = int(source.splitlines()[0].split()[-1])
            calls.append((block, index))
            if block == 32:
                return {"failure": {"stage": "compile", "reason": "injected"}}
            return result(variant, index, 10 if block == (64 if index % 2 == 0 else 128) else 20)
        configs, winners = sweep.scan(card(), TEMPLATE, TASK, FLAGS, evaluate, records.append)
        self.assertEqual(len(calls), 12)
        self.assertEqual(records, configs)
        self.assertEqual([winners[v["label"]]["parameters"]["CF_BLOCK_N"] for v in TASK.VARIANTS], [64, 128, 64, 128])
        self.assertTrue(all("source" not in config for config in configs))

    def test_incomplete_or_nonfinite_measurement_cannot_win_and_ties_keep_first(self):
        def evaluate(source, variant, index):
            row = result(variant, index, 100)
            if source.startswith("#define CF_BLOCK_N 32\n"):
                row["timing"]["candidate_ns"] = [float("nan")] * 9
            return row
        _, winners = sweep.scan(card(), TEMPLATE, TASK, FLAGS, evaluate, lambda _: None)
        self.assertTrue(all(w["parameters"] == {"CF_BLOCK_N": 64} for w in winners.values()))

    def test_shape_with_no_valid_configuration_keeps_its_previous_versions(self):
        def evaluate(text, variant, index):
            return ({"failure": {"stage": "correctness", "reason": "one shape unsupported"}}
                    if index == 1 else result(variant, index, 80))
        _, winners = sweep.scan(card(), TEMPLATE, TASK, FLAGS, evaluate, lambda _: None)
        self.assertEqual(len(winners), 3)
        self.assertNotIn(TASK.VARIANTS[1]["label"], winners)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "start.c"
            source.write_text("start")
            rows = {v["label"]: result(v, i) for i, v in enumerate(TASK.VARIANTS)}
            state = sweep.accept.admit({"context": {"flags": FLAGS}, "workloads": {},
                                       "versions": {}, "history": []}, {}, rows, source,
                                      directory, TASK, lambda cid, v, i: result(v, i))
            updated = sweep.admit_winners(state, winners, TEMPLATE, {}, directory, TASK,
                                         lambda cid, v, i: result(v, i, 120), directory)
            label = TASK.VARIANTS[1]["label"]
            self.assertEqual(state["workloads"][label], updated["workloads"][label])

    def test_all_failures_leave_no_winner(self):
        configs, winners = sweep.scan(card(), TEMPLATE, TASK, FLAGS,
            lambda *args: {"failure": {"stage": "correctness", "reason": "injected"}}, lambda _: None)
        self.assertEqual(len(configs), 3)
        self.assertEqual(winners, {})

    def test_selected_configurations_remeasure_and_preserve_per_shape_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "start.c"
            source.write_text("start")
            rows = {v["label"]: result(v, i) for i, v in enumerate(TASK.VARIANTS)}
            state = sweep.accept.admit({"context": {"flags": FLAGS}, "workloads": {},
                                        "versions": {}, "history": []}, {}, rows, source,
                                       directory, TASK, lambda cid, v, i: result(v, i))
            start = sweep.accept.digest(source)
            def grid_evaluate(text, variant, index):
                block = int(text.splitlines()[0].split()[-1])
                return result(variant, index, 50 if block == (64 if index % 2 == 0 else 128) else 200)
            _, winners = sweep.scan(card(), TEMPLATE, TASK, FLAGS, grid_evaluate, lambda _: None)
            run = {"strategy": EXAMPLE, "parent_versions": {v["label"]: start for v in TASK.VARIANTS}}
            calls = {}
            def confirm(cid, variant, index):
                key = cid, index
                calls[key] = calls.get(key, 0) + 1
                # First workload improves; second is slower; third loses confirmation;
                # fourth fails measurement. Fast grid results alone never promote.
                if cid == start:
                    return result(variant, index, 100)
                if index == 3:
                    return {"failure": {"stage": "candidate_timing", "reason": "injected"}}
                ns = 80 if index == 0 or (index == 2 and calls[key] == 1) else 120
                return result(variant, index, ns)
            updated = sweep.admit_winners(state, winners, TEMPLATE, run, directory, TASK, confirm, directory)
            workloads = list(updated["workloads"].values())
            self.assertEqual(workloads[0]["best"], winners[TASK.VARIANTS[0]["label"]]["source_sha256"])
            self.assertTrue(all(w["best"] == start for w in workloads[1:]))
            self.assertNotEqual(workloads[1]["exploration"], start)
            self.assertNotEqual(workloads[2]["exploration"], start)
            self.assertEqual(workloads[3]["exploration"], start)
            outcomes = {label: outcome for event in updated["history"][1:]
                        for label, outcome in event["outcomes"].items() if outcome["status"] != "not_evaluated"}
            self.assertEqual([outcomes[v["label"]]["status"] for v in TASK.VARIANTS],
                             ["confirmed_improvement", "not_faster", "improvement_unconfirmed", "measurement_failed"])
            self.assertTrue(all(event["input_run"]["parent_versions"] == run["parent_versions"]
                                for event in updated["history"][1:]))
            self.assertEqual(len(list((directory / "candidates").glob("*.c"))), 3)
            self.assertTrue(all(row["best"] == start for row in state["workloads"].values()))
            untouched = sweep.admit_winners(state, {}, TEMPLATE, run, directory, TASK,
                                            lambda *args: self.fail("unexpected measurement"), directory)
            self.assertEqual(state, untouched)


if __name__ == "__main__":
    unittest.main()
