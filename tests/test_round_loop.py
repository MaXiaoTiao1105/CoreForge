"""Round execution uses the actual sweep/admission logic with controlled measurements."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workflow import round_loop
from test_accept import TASK, FLAGS, result

accept = round_loop.accept
EXAMPLE = json.loads((ROOT / "tasks/GEMM_01_strategy.json").read_text())


def spec(route="blocked", action="continue", parent="best", decline=False, template="candidate.c"):
    strategy = {**deepcopy(EXAMPLE), "parent": parent, "parameter_grid": {}}
    if decline:
        strategy = {k: strategy[k] for k in ("schema_version", "task", "parent", "planner")}
        strategy.update(status="decline", reason="no supported change")
    row = {"supervisor": {"route_id": route, "planner": "P2", "parent": parent,
                          "action": action, "focus": "test measured transition"}, "strategy": strategy}
    if not decline:
        row["template"] = template
    return row


class RoundLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.admission_dir = self.root / "admission"
        self.admission_dir.mkdir()
        source = self.root / "start.c"
        source.write_text("starting source")
        self.start = accept.digest(source)
        self.context = {"flags": FLAGS, "target": "armv8_sve_codex", "profile_id": "test", "cpus": [0]}
        state = accept.admit({"context": self.context, "workloads": {}, "versions": {}, "history": []}, {},
            {v["label"]: result(v, i) for i, v in enumerate(TASK.VARIANTS)}, source,
            self.admission_dir, TASK, lambda cid, v, i: result(v, i))
        accept.save(self.admission_dir, state)
        self.args = SimpleNamespace(round_input=self.root / "round.json", round_budget=8,
            state_dir=self.admission_dir, run_dir=self.root / "loop", hw_profile=self.root / "profile.json",
            cores="0", timeout=10.0)
        (self.root / "candidate.c").write_text("new candidate")
        self.environment = (TASK, {"profile": {}}, "gcc", FLAGS, None, self.context)
        self.measurements = []
        def measure(task, variant, index, source, *args, **kwargs):
            text = source.read_text()
            self.measurements.append(text)
            if text == "invalid":
                return {"failure": {"stage": "compile", "reason": "test compile failure"}}
            if text == "wrong":
                return {"failure": {"stage": "correctness", "reason": "test numeric failure"}}
            if text == "timeout":
                return {"failure": {"stage": "candidate_timing", "reason": "test timeout"}}
            return result(variant, index, 100 if text == "starting source" else 80)
        for target, value in (("prepare_environment", lambda *args: self.environment),
                              ("measure", measure)):
            mock = patch.object(accept, target, side_effect=value)
            mock.start()
            self.addCleanup(mock.stop)
        driver = patch.object(accept.harness, "build_native_driver", return_value=self.root / "driver")
        driver.start()
        self.addCleanup(driver.stop)

    def execute(self, data):
        self.args.round_input.write_text(json.dumps(data))
        return round_loop.execute(self.args)

    def saved(self):
        return json.loads((self.args.run_dir / "state.json").read_text())

    def test_real_scan_and_admission_confirm_improvement_and_refresh_parent_on_resume(self):
        state = self.execute(spec())
        self.assertEqual(state["round"], 1)
        best = accept.digest(self.root / "candidate.c")
        for label, row in state["workloads"].items():
            self.assertEqual(row["versions"]["best"], best)
            self.assertEqual(row["parent_version"], self.start)
            self.assertEqual(row["no_improvement_streak"], 0)
            self.assertEqual(state["history"][0]["workloads"][label]["outcome"], "confirmed_improvement")
        self.measurements.clear()
        state = self.execute(spec(decline=True))
        self.assertEqual(self.measurements, [])
        self.assertEqual(state["round"], 2)
        self.assertTrue(all(r["parent_version"] == best for r in state["workloads"].values()))
        self.assertEqual(len((self.args.run_dir / "results.jsonl").read_text().splitlines()), 2)

    def test_decline_and_candidate_failures_count_once_and_preserve_best(self):
        for contents, outcome in (("invalid", "invalid_candidate"), ("wrong", "invalid_candidate"),
                                  ("timeout", "measurement_failed")):
            with self.subTest(contents=contents):
                self.args.run_dir = self.root / contents
                (self.root / "candidate.c").write_text(contents)
                state = self.execute([spec(), spec(decline=True)])
                self.assertEqual(state["round"], 2)
                for label, row in state["workloads"].items():
                    self.assertEqual(row["versions"]["best"], self.start)
                    self.assertTrue(row["must_switch_route"])
                    self.assertEqual(state["history"][0]["workloads"][label]["outcome"], outcome)
                    self.assertEqual(state["history"][1]["workloads"][label]["outcome"], "declined")

    def test_forced_switch_rejected_before_sweep_and_budget_change(self):
        self.execute([spec(decline=True), spec(decline=True)])
        before = self.saved()
        for data in (spec(), spec(route="direct", action="switch", parent="exploration")):
            with self.assertRaises(ValueError):
                self.execute(data)
            self.assertEqual(self.saved(), before)
            self.assertFalse((self.args.run_dir / "round_03").exists())
        state = self.execute(spec(route="direct", action="switch", decline=True))
        self.assertEqual(state["round"], 3)
        self.assertTrue(all(r["no_improvement_streak"] == 1 for r in state["workloads"].values()))

    def test_configurable_budgets_stop_sequence_and_reject_next_call(self):
        rows = [spec(route=f"route_{n // 2}", action="switch" if n and n % 2 == 0 else "continue",
                     decline=True) for n in range(10)]
        for budget in (1, 3, 8):
            self.args.round_budget = budget
            self.args.run_dir = self.root / f"budget_{budget}"
            state = self.execute(rows)
            self.assertEqual(state["round"], budget)
            self.assertEqual(len(state["history"]), budget)
            self.assertFalse((self.args.run_dir / f"round_{budget+1:02d}").exists())
            with self.assertRaisesRegex(ValueError, "budget exhausted"):
                self.execute(rows[0])
            self.assertEqual(self.saved(), state)

    def test_budget_must_be_positive_and_immutable_for_a_run(self):
        for budget in (0, -1, True, 1.5):
            self.args.round_budget = budget
            with self.assertRaises(ValueError):
                self.execute(spec())
            self.assertFalse(self.args.run_dir.exists())
        self.args.round_budget = 3
        self.execute(spec(decline=True))
        before = self.saved()
        self.args.round_budget = 8
        with self.assertRaisesRegex(ValueError, "budget differs"):
            self.execute(spec(decline=True))
        self.assertEqual(self.saved(), before)

    def test_illegal_inputs_and_supervisor_card_mismatch_do_not_change_admission(self):
        before = (self.admission_dir / "state.json").read_bytes()
        bad = spec()
        bad["supervisor"]["planner"] = "P1"
        outcome = spec()
        outcome["outcome"] = "confirmed_improvement"
        for data in (bad, outcome, {**spec(), "template": "missing.c"}, []):
            with self.assertRaises((ValueError, OSError)):
                self.execute(data)
            self.assertFalse(self.args.run_dir.exists())
            self.assertEqual((self.admission_dir / "state.json").read_bytes(), before)

    def test_external_admission_update_and_corrupt_parent_are_rejected(self):
        self.execute(spec(decline=True))
        before = self.saved()
        path = self.admission_dir / "state.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "changed outside"):
            self.execute(spec(decline=True))
        self.assertEqual(self.saved(), before)
        source = self.admission_dir / "candidates" / f"{self.start}.c"
        source.write_text("corrupted")
        with self.assertRaisesRegex(ValueError, "source snapshot"):
            self.execute(spec())

    def test_pending_round_blocks_reexecution_after_infrastructure_failure(self):
        with patch.object(accept.harness, "build_native_driver", side_effect=OSError("driver build failed")):
            with self.assertRaises(OSError):
                self.execute(spec())
        state = self.saved()
        self.assertEqual(state["round"], 0)
        self.assertEqual(state["pending"]["round"], 1)
        with self.assertRaisesRegex(ValueError, "pending"):
            self.execute(spec())
        self.assertEqual(self.saved(), state)

    def test_pending_blocks_if_admission_committed_but_loop_finalization_failed(self):
        with patch.object(round_loop, "finish_round", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.execute(spec())
        state = self.saved()
        admission = json.loads((self.admission_dir / "state.json").read_text())
        self.assertNotEqual(admission["workloads"][TASK.VARIANTS[0]["label"]]["best"], self.start)
        self.assertIsNotNone(state["pending"])
        with self.assertRaisesRegex(ValueError, "pending"):
            self.execute(spec())

    def test_shared_admission_lock_covers_entire_round(self):
        self.args.round_input.write_text(json.dumps(spec()))
        with accept.state_lock(self.admission_dir):
            with self.assertRaisesRegex(ValueError, "another admission"):
                round_loop.execute(self.args)
        self.assertFalse(self.args.run_dir.exists())

    def test_workload_failure_keeps_versions_and_independent_streak(self):
        def measure(task, variant, index, source, *args, **kwargs):
            if index == 1:
                return {"failure": {"stage": "correctness", "reason": "unsupported shape"}}
            return result(variant, index, 100 if source.read_text() == "starting source" else 80)
        with patch.object(accept, "measure", side_effect=measure):
            state = self.execute(spec())
        failed = TASK.VARIANTS[1]["label"]
        self.assertEqual(state["workloads"][failed]["versions"]["best"], self.start)
        self.assertEqual(state["workloads"][failed]["no_improvement_streak"], 1)
        self.assertEqual(state["workloads"][TASK.VARIANTS[0]["label"]]["no_improvement_streak"], 0)
        state = self.execute(spec(decline=True))
        self.assertTrue(state["workloads"][failed]["must_switch_route"])
        self.assertFalse(state["workloads"][TASK.VARIANTS[0]["label"]]["must_switch_route"])
        with self.assertRaises(ValueError):
            self.execute(spec())


if __name__ == "__main__":
    unittest.main()
