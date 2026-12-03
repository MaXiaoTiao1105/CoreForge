"""Route counters and forced-switch transitions."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workflow import route_state


LABELS = ("square_256", "decode_1x4096", "tall_1024x256", "tail_257x319x127")


def admission_state():
    return {"task": "GEMM_01", "workloads": {
        label: {"start": f"start-{i}", "best": f"best-{i}", "exploration": f"exploration-{i}"}
        for i, label in enumerate(LABELS)
    }}


def decisions(route="direct", outcome="not_faster", parent="best", display="Direct"):
    return {label: {"route_id": route, "display_name": display, "parent": parent, "outcome": outcome}
            for label in LABELS}


class RouteStateTests(unittest.TestCase):
    def setUp(self):
        self.state = route_state.initialize(admission_state(), round_budget=8)

    def test_workloads_have_independent_route_counters(self):
        one = decisions()
        one[LABELS[1]] = {"route_id": "alternative", "parent": "best", "outcome": "confirmed_improvement"}
        state = route_state.apply_round(self.state, one)
        self.assertEqual(state["workloads"][LABELS[0]]["no_improvement_streak"], 1)
        self.assertEqual(state["workloads"][LABELS[1]]["no_improvement_streak"], 0)
        self.assertFalse(state["workloads"][LABELS[0]]["must_switch_route"])

    def test_first_failure_continues_and_second_requires_switch(self):
        state = route_state.apply_round(self.state, decisions())
        self.assertFalse(state["workloads"][LABELS[0]]["must_switch_route"])
        # A changed display name and an ignored parameter payload do not change route identity.
        second = decisions(display="Direct renamed")
        for decision in second.values():
            decision["parameters"] = {"CF_BLOCK_N": 128}
        state = route_state.apply_round(state, second)
        self.assertEqual(state["workloads"][LABELS[0]]["no_improvement_streak"], 2)
        self.assertTrue(state["workloads"][LABELS[0]]["must_switch_route"])

    def test_forced_switch_requires_new_route_and_prior_correct_version(self):
        state = route_state.apply_round(self.state, decisions())
        state = route_state.apply_round(state, decisions())
        before = deepcopy(state)
        with self.assertRaises(route_state.RouteStateError):
            route_state.apply_round(state, decisions(parent="exploration"))
        self.assertEqual(state, before)
        with self.assertRaises(route_state.RouteStateError):
            route_state.apply_round(state, decisions(route="direct", parent="best"))
        switched = route_state.apply_round(state, decisions(route="packed", parent="best"))
        self.assertEqual(switched["workloads"][LABELS[0]]["route_id"], "packed")
        self.assertEqual(switched["workloads"][LABELS[0]]["no_improvement_streak"], 1)
        self.assertFalse(switched["workloads"][LABELS[0]]["must_switch_route"])

    def test_confirmed_improvement_clears_streak(self):
        state = route_state.apply_round(self.state, decisions())
        state = route_state.apply_round(state, decisions(outcome="confirmed_improvement"))
        for row in state["workloads"].values():
            self.assertEqual(row["no_improvement_streak"], 0)
            self.assertFalse(row["must_switch_route"])

    def test_route_state_never_changes_admission_versions(self):
        state = route_state.apply_round(self.state, decisions(parent="exploration"))
        self.assertEqual(state["workloads"][LABELS[0]]["versions"], {
            "start": "start-0", "best": "best-0", "exploration": "exploration-0"})
        self.assertEqual(state["workloads"][LABELS[0]]["parent_version"], "exploration-0")

    def test_invalid_parent_and_unknown_outcome_are_rejected_atomically(self):
        before = deepcopy(self.state)
        bad = decisions(parent="missing")
        with self.assertRaises(route_state.RouteStateError):
            route_state.apply_round(self.state, bad)
        self.assertEqual(self.state, before)
        bad = decisions(outcome="made_up")
        with self.assertRaises(route_state.RouteStateError):
            route_state.apply_round(self.state, bad)
        self.assertEqual(self.state, before)

    def test_round_eight_is_terminal(self):
        state = self.state
        for n in range(8):
            state = route_state.apply_round(state, decisions(route=f"route_{n}"))
        self.assertEqual(state["round"], 8)
        with self.assertRaises(route_state.RouteStateError):
            route_state.apply_round(state, decisions(route="route_9"))

    def test_budget_is_supplied_and_can_exceed_eight(self):
        for budget in (1, 3, 10):
            state = route_state.initialize(admission_state(), round_budget=budget)
            for n in range(budget):
                state = route_state.apply_round(state, decisions(route=f"route_{n}"))
            self.assertEqual(state["round"], budget)
            with self.assertRaises(route_state.RouteStateError):
                route_state.apply_round(state, decisions(route="extra"))
        for budget in (0, -1, True, 1.5):
            with self.assertRaises(route_state.RouteStateError):
                route_state.initialize(admission_state(), round_budget=budget)

    def test_save_writes_state_results_and_report(self):
        state = route_state.apply_round(self.state, decisions())
        with tempfile.TemporaryDirectory() as directory:
            route_state.save(directory, state)
            reloaded = route_state.load(Path(directory) / "state.json")
            self.assertEqual(reloaded, state)
            reloaded = route_state.apply_round(reloaded, decisions(outcome="confirmed_improvement"))
            self.assertEqual(reloaded["round"], 2)
            self.assertEqual(len((Path(directory) / "results.jsonl").read_text().splitlines()), 1)
            report = (Path(directory) / "report.md").read_text()
            self.assertIn("可继续当前路线", report)


if __name__ == "__main__":
    unittest.main()
