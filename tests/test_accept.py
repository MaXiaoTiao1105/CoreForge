"""Deterministic admission transitions, provenance, and persistence boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.harness import accept

TASK = accept.harness.load_task(ROOT / "tasks/GEMM_01.py")
FLAGS = accept.harness.candidate_flags(accept.harness.candidate_bench.FLAGS)


def result(variant, index, ns=100):
    return {"label": variant["label"], "shape": {k: variant[k] for k in ("M", "N", "K")},
            "correct": True, "baseline_correct": True, "max_abs_err": 0.0,
            "baseline_max_abs_err": 0.0, "compile": {"ok": True, "flags": FLAGS},
            "seeds": {"correctness": [1000 + index * 100 + g * 7 for g in range(5)], "timing": 42},
            "timing": {"protocol": accept.harness.TIMING_PROTOCOL,
                       "candidate_runtime": [{"threads": 1, "interop_threads": 1, "openblas_threads": 1}]*9,
                       "pytorch_runtime": [{"threads": 1, "interop_threads": 1, "openblas_threads": 1}]*9,
                       "candidate_ns": [ns] * 9, "candidate_iters": [1] * 9,
                       "candidate_median_ns": ns, "pytorch_ns": [200] * 9,
                       "pytorch_iters": [1] * 9, "pytorch_median_ns": 200,
                       "order": ["candidate_then_pytorch" if n % 2 == 0 else
                                 "pytorch_then_candidate" for n in range(9)]}}


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.source = self.directory / "start.c"
        self.source.write_text("starting source")
        self.context = {"flags": FLAGS, "target": "armv8_sve_codex", "profile_id": "test",
                        "cpus": [0]}
        self.empty = {"context": self.context, "workloads": {}, "versions": {}, "history": []}
        self.rows = {v["label"]: result(v, i) for i, v in enumerate(TASK.VARIANTS)}
        self.state = accept.admit(self.empty, {}, self.rows, self.source, self.directory, TASK,
                                  lambda cid, v, i: result(v, i))
        self.start_id = accept.digest(self.source)
        self.source.write_text("new source")
        self.cid = accept.digest(self.source)

    def transition(self, evaluate, rows=None):
        return accept.admit(self.state, {}, self.rows if rows is None else rows,
                            self.source, self.directory, TASK, evaluate)

    def test_context_metadata_preserves_runner_missing_profile_behavior(self):
        import torch
        context = accept.harness.evaluation_context(
            ROOT / "tasks/GEMM_01.py", {"profile_id": None}, "0", "gcc", accept.harness.candidate_bench.FLAGS, torch)
        self.assertIsNone(context["profile_id"])
        self.assertIsNone(context["target"])

    def test_initialized_start_best_and_exploration_are_independent_per_shape(self):
        self.assertEqual(len(self.state["workloads"]), 4)
        self.assertEqual(self.empty["workloads"], {})
        for row in self.state["workloads"].values():
            self.assertEqual([row[k] for k in ("start", "best", "exploration")], [self.start_id]*3)

    def test_slower_or_equal_only_updates_exploration(self):
        for ns in (100, 120):
            calls = []
            def evaluate(cid, v, i):
                calls.append(cid)
                return result(v, i, ns if cid == self.cid else 100)
            state = self.transition(evaluate)
            self.assertEqual(len(calls), 8)  # no unnecessary confirmation
            for row in state["workloads"].values():
                self.assertEqual(row["best"], self.start_id)
                self.assertEqual(row["exploration"], self.cid)

    def test_twice_faster_updates_best_and_records_reversed_confirmation(self):
        state = self.transition(lambda cid, v, i: result(v, i, 80 if cid == self.cid else 100))
        for label, row in state["workloads"].items():
            self.assertEqual(row["start"], self.start_id)
            self.assertEqual(row["best"], self.cid)
            pairs = state["history"][-1]["outcomes"][label]["comparisons"]
            self.assertEqual([p["order"] for p in pairs], [["best", "candidate"], ["candidate", "best"]])
            self.assertEqual(len(pairs), 2)
        self.assertEqual(self.state["workloads"][TASK.VARIANTS[0]["label"]]["best"], self.start_id)

    def test_same_source_cannot_promote_itself_due_to_noise(self):
        self.source.write_text("starting source")
        state = self.transition(lambda *args: self.fail("same version needs no comparison"))
        self.assertEqual(state["workloads"], self.state["workloads"])
        self.assertTrue(all(o["status"] == "same_as_best"
                            for o in state["history"][-1]["outcomes"].values()))

    def test_second_comparison_unconfirmed_keeps_best(self):
        counts = {}
        def evaluate(cid, v, i):
            key = cid, i
            counts[key] = counts.get(key, 0) + 1
            return result(v, i, (80 if counts[key] == 1 else 110) if cid == self.cid else 100)
        state = self.transition(evaluate)
        for row in state["workloads"].values():
            self.assertEqual(row["best"], self.start_id)
            self.assertEqual(row["exploration"], self.cid)
        self.assertTrue(all(o["status"] == "improvement_unconfirmed"
                            for o in state["history"][-1]["outcomes"].values()))

    def test_invalid_compile_correctness_timing_and_missing_rows_never_admitted(self):
        for stage in ("compile", "correctness", "candidate_timing", "baseline_timing"):
            rows = deepcopy(self.rows)
            for row in rows.values():
                row["failure"] = {"stage": stage, "reason": "injected failure"}
            state = self.transition(lambda *args: self.fail("invalid candidate was measured"), rows)
            self.assertEqual(state["workloads"], self.state["workloads"])
        state = self.transition(lambda *args: self.fail("missing candidate was measured"), {})
        self.assertEqual(state["workloads"], self.state["workloads"])

    def test_remeasurement_failure_on_either_side_and_either_pass_keeps_all_versions(self):
        for fail_cid in (self.start_id, self.cid):
            for fail_pass in (1, 2):
                counts = {}
                def evaluate(cid, v, i):
                    key = cid, i
                    counts[key] = counts.get(key, 0) + 1
                    if cid == fail_cid and counts[key] == fail_pass:
                        return {"failure": {"stage": "candidate_timing", "reason": "timeout"}}
                    return result(v, i, 80 if cid == self.cid else 100)
                state = self.transition(evaluate)
                self.assertEqual(state["workloads"], self.state["workloads"])

    def test_valid_workload_can_advance_while_failed_workload_is_preserved(self):
        rows = deepcopy(self.rows)
        failed_label = TASK.VARIANTS[1]["label"]
        rows[failed_label]["failure"] = {"stage": "correctness", "reason": "wrong output"}
        state = self.transition(lambda cid, v, i: result(v, i, 80 if cid == self.cid else 100), rows)
        self.assertEqual(state["workloads"][failed_label], self.state["workloads"][failed_label])
        self.assertEqual(state["workloads"][TASK.VARIANTS[0]["label"]]["best"], self.cid)

    def test_different_workloads_can_choose_different_best(self):
        state = self.transition(lambda cid, v, i: result(v, i, 80 if cid == self.cid and i % 2 == 0 else 100))
        self.assertEqual([r["best"] for r in state["workloads"].values()],
                         [self.cid, self.start_id, self.cid, self.start_id])

    def test_initialization_failure_never_commits_partial_state(self):
        rows = deepcopy(self.rows)
        rows.pop(TASK.VARIANTS[-1]["label"])
        with self.assertRaises(accept.AdmissionError):
            accept.admit(self.empty, {}, rows, self.source, self.directory, TASK,
                         lambda cid, v, i: result(v, i))
        self.assertEqual(self.empty["workloads"], {})

    def test_nan_zero_negative_incomplete_and_forged_median_are_invalid(self):
        v = TASK.VARIANTS[0]
        for value in (float("nan"), float("inf"), 0, -1, True):
            row = result(v, 0, value)
            self.assertFalse(accept.valid_result(row, v, 0, FLAGS))
        for key, value in (("candidate_ns", [1]), ("candidate_median_ns", 50),
                           ("pytorch_ns", []), ("candidate_ns", None), ("order", []), ("candidate_iters", [0]*9),
                           ("protocol", "python_legacy"), ("pytorch_runtime", []),
                           ("candidate_runtime", [{"threads": 2, "interop_threads": 1, "openblas_threads": 1}]*9)):
            row = result(v, 0)
            row["timing"][key] = value
            self.assertFalse(accept.valid_result(row, v, 0, FLAGS))

    def test_unmeasured_workload_keeps_versions_and_has_explicit_status(self):
        rows = {v["label"]: {"status": "not_evaluated", "reason": "prior failure"} for v in TASK.VARIANTS}
        state = self.transition(lambda *args: self.fail("unmeasured workload was executed"), rows)
        self.assertEqual(state["workloads"], self.state["workloads"])
        self.assertTrue(all(o["status"] == "not_evaluated"
                            for o in state["history"][-1]["outcomes"].values()))

    def test_corrupt_best_source_is_rejected(self):
        saved = self.directory / self.state["versions"][self.start_id]["source"]
        saved.write_text("changed")
        with self.assertRaises(accept.AdmissionError):
            self.transition(lambda cid, v, i: result(v, i))

    def test_state_restart_report_and_exclusive_lock(self):
        accept.save(self.directory, self.state)
        loaded = json.loads((self.directory / "state.json").read_text())
        self.assertEqual(loaded, self.state)
        self.assertEqual(len((self.directory / "results.jsonl").read_text().splitlines()), 1)
        self.assertIn("best source", (self.directory / "report.md").read_text())
        with accept.state_lock(self.directory):
            with self.assertRaises(accept.AdmissionError):
                with accept.state_lock(self.directory):
                    self.fail("lock should exclude another writer")

    def test_interrupted_atomic_write_preserves_committed_state(self):
        accept.save(self.directory, self.state)
        path = self.directory / "state.json"
        original = path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("injected rename failure")):
            with self.assertRaises(OSError):
                accept.atomic_write(path, "incomplete replacement")
        self.assertEqual(path.read_bytes(), original)

    def test_initial_remeasurement_failure_preserves_empty_state(self):
        with self.assertRaises(accept.AdmissionError):
            accept.admit(self.empty, {}, self.rows, self.source, self.directory, TASK,
                         lambda *args: {"failure": {"stage": "compile", "reason": "failed"}})
        self.assertEqual(self.empty["workloads"], {})

    def test_import_provenance_context_source_and_duplicate_validation(self):
        path = self.directory / "results.jsonl"
        run = {"record_type": "run", "task": "GEMM_01", "candidate": "start",
               "tolerance": TASK.TOLERANCE, "threads": 1, "cores": "0",
               "target": self.context["target"], "profile_id": "test",
               "evaluation_context": self.context,
               "source": {"path": "start.c", "sha256": accept.digest(self.source)}}
        row = {"record_type": "variant", "run": "GEMM_01", "candidate": "start", **self.rows[TASK.VARIANTS[0]["label"]]}
        def write(r, extra=()):
            path.write_text("\n".join(json.dumps(x) for x in (r, row, *extra)))
        write(run)
        accept.load_results(path, TASK, self.context)  # current context matches
        for field, value in (("profile_id", "other"), ("threads", 2), ("cores", "1"),
                             ("tolerance", {}), ("evaluation_context", {}), ("evaluation_context", None)):
            bad = {**run, field: value}
            write(bad)
            with self.assertRaises(accept.AdmissionError):
                accept.load_results(path, TASK, self.context)
        write(run, [row])
        with self.assertRaises(accept.AdmissionError):
            accept.load_results(path, TASK, self.context)
        write(run)
        self.source.write_text("tampered")
        with self.assertRaises(accept.AdmissionError):
            accept.load_results(path, TASK, self.context)


if __name__ == "__main__":
    unittest.main()
