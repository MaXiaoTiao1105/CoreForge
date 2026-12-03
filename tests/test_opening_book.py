"""Offline contract and search-control tests for the advisory Opening Book."""
from datetime import date
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.kernelbench import kernelbench_tasks as tasks
from bench.kernelbench import opening_book


class OpeningBookTests(unittest.TestCase):
    def test_catalog_has_required_evidence_and_unique_routes(self):
        catalog = opening_book.load()
        self.assertEqual(catalog["schema_version"], 2)
        ids = []
        for entry in catalog["entries"]:
            ids.extend((entry["entry_id"], entry["route_id"]))
            self.assertIn("structure", entry)
            self.assertEqual(set(opening_book.REQUIRED_EVIDENCE_FIELDS), set(entry["evidence"]))
            self.assertIn(entry["evidence"]["kind"], opening_book.EVIDENCE_FACTORS)
        self.assertEqual(len(ids), len(set(ids)))

    def test_family_mapping_is_conservative_and_generic(self):
        self.assertEqual(opening_book.family_for(tasks.contract(1)), "gemm")
        self.assertEqual(opening_book.family_for(tasks.contract(63)), "conv2d")
        self.assertEqual(opening_book.family_for(tasks.contract(41)), "pooling")
        self.assertEqual(opening_book.family_for(tasks.contract(97)), "sdpa_attention")
        self.assertEqual(opening_book.family_for(tasks.contract(94)), "loss")
        self.assertEqual(opening_book.family_for(tasks.contract(23)), "softmax")
        self.assertEqual(opening_book.family_for(tasks.contract(40)), "normalization")
        self.assertEqual(opening_book.family_for(tasks.contract(57)), "conv2d")
        self.assertEqual(opening_book.family_for(tasks.contract(89)), "scan")
        self.assertEqual(opening_book.family_for(tasks.contract(99)), "loss")
        self.assertEqual(opening_book.family_for(tasks.contract(5)), "elementwise_activation")
        self.assertEqual(opening_book.family_for(tasks.contract(12)), "elementwise_activation")
        unknown = dict(tasks.contract(1), semantics={"forward_body": "return custom_kernel(x)"})
        self.assertIsNone(opening_book.family_for(unknown))

    def test_all_l1_tasks_have_a_complete_taxonomy_mapping(self):
        expected = {
            "gemm": set(range(1, 19)) - {5, 12},
            "elementwise_activation": {5, 12, *range(19, 23), *range(25, 33), 88},
            "normalization": set(range(33, 41)),
            "softmax": {23, 24},
            "pooling": set(range(41, 47)),
            "reduction": {47, 48, 49, 51, 52, 53},
            "conv2d": {50, *range(54, 88)},
            "scan": set(range(89, 94)),
            "loss": {94, 95, 96, 98, 99, 100},
            "sdpa_attention": {97},
        }
        actual = {family: set() for family in expected}
        for problem in range(1, 101):
            family = opening_book.family_for(tasks.contract(problem))
            self.assertIn(family, actual, f"L1/{problem:02d} has no taxonomy family")
            actual[family].add(problem)
        self.assertEqual(actual, expected)

    def test_catalog_has_typical_route_variants_from_v2(self):
        routes = {(row["family"], row["route_id"]) for row in opening_book.load()["entries"]}
        for family, route_ids in {
            "gemm": {"packed_panel", "blocked_ikj", "split_k_partial"},
            "conv2d": {"conv2d_direct", "conv2d_im2col", "conv2d_winograd", "conv2d_transpose_direct"},
            "sdpa_attention": {"sdpa_standard", "sdpa_online", "sdpa_gqa_compact", "sdpa_split_kv"},
            "normalization": {"norm_fused_two_pass", "norm_single_pass_fused", "norm_transposed_layout"},
            "scan": {"scan_serial_per_row", "scan_blocked_two_level"},
            "loss": {"loss_fused_single_pass", "loss_ce_fused_logsumexp"},
        }.items():
            self.assertTrue({(family, route_id) for route_id in route_ids} <= routes)

    def test_prior_contains_gemm_structure_and_open_route_boundary(self):
        prior = opening_book.prior_for(
            tasks.contract(1),
            {"target": "armv8_sve_codex", "profile_id": "fixture", "isa": {"sve": True}},
            today=date(2026, 11, 23),
        )
        self.assertEqual(prior["family"], "gemm")
        self.assertTrue(prior["advisory_only"])
        self.assertIn("directory_free_route", prior["search_control"])
        panel = next(row for row in prior["routes"] if row["route_id"] == "packed_panel")
        for field in ("b_panel_reuse", "loop_order", "l2_tile", "packing_cost", "register_vector"):
            self.assertIn(field, panel["structure"])
        self.assertGreaterEqual(len(panel["verification_obligations"]), 2)
        self.assertTrue(any("base offset" in item for item in panel["verification_obligations"]))
        self.assertIn("grace_rounds", panel["entry_cost"])

    def test_online_attention_prior_exposes_rescaling_obligation(self):
        prior = opening_book.prior_for(
            tasks.contract(97),
            {"target": "armv8_sve_codex", "profile_id": "fixture", "isa": {"sve": True}},
            today=date(2026, 11, 23),
        )
        online = next(row for row in prior["routes"] if row["route_id"] == "sdpa_online")
        self.assertTrue(any("running output accumulator" in item for item in online["verification_obligations"]))

    def test_stale_mismatched_and_synthetic_evidence_is_downweighted(self):
        catalog = opening_book.load()
        # Use a temporary in-memory-like JSON file to exercise the pure scorer
        # without changing the repository catalog.
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "book.json"
            custom = {"schema_version": 2, "catalog_id": "fixture", "policy": "advisory",
                      "families": ["gemm"], "entries": []}
            base = catalog["entries"][0]
            for name, kind, observed, target in (
                ("fresh", "real_arm", "2026-11-23", "armv8_sve_codex"),
                ("stale", "real_arm", "2020-01-01", "armv8_sve_codex"),
                ("synthetic", "synthetic_landscape", "2026-11-23", "other_target"),
            ):
                row = json.loads(json.dumps(base))
                row["entry_id"] = name
                row["route_id"] = name
                row["evidence"]["kind"] = kind
                row["evidence"]["observed_at"] = observed
                row["evidence"]["repetitions"] = 4
                row["evidence"]["confidence"] = 1.0
                row["hardware"]["target"] = target
                custom["entries"].append(row)
            path.write_text(json.dumps(custom))
            prior = opening_book.prior_for(tasks.contract(1), {"target": "armv8_sve_codex"},
                                           today=date(2026, 11, 23), path=path)
        weights = {row["route_id"]: row["advisory_weight"] for row in prior["routes"]}
        self.assertGreater(weights["fresh"], weights["stale"])
        self.assertGreater(weights["fresh"], weights["synthetic"])
        self.assertEqual(next(row for row in prior["routes"] if row["route_id"] == "stale")["exploration_hint"], "probe_or_reopen")

    def test_catalog_does_not_turn_synthetic_landscape_into_arm_claim(self):
        prior = opening_book.prior_for(tasks.contract(41), {"target": "armv8_sve_codex"})
        for route in prior["routes"]:
            if route["evidence"]["kind"] == "synthetic_landscape":
                self.assertIn("synthetic", route["evidence"]["pmu_summary"]["reason"])
                self.assertIsNone(route["evidence"]["paired_speedup"])


if __name__ == "__main__":
    unittest.main()
