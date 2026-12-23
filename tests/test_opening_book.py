import hashlib
import json
from json import JSONDecoder
from pathlib import Path
import unittest

from bench.kernelbench import (kernelbench_architector, kernelbench_tasks,
                               kernelbench_workflow, opening_book)
from bench.workflow import role_context


ROOT = Path(__file__).resolve().parents[1]
OPENING_BOOK = ROOT / "bench/kernelbench/opening_book.json"

# Raw entry hashes from the 5fe62e3 baseline.  Hashing the source slices keeps
# the six out-of-scope families byte-for-byte stable, including their spelling
# and formatting, rather than only checking parsed JSON equality.
UNCHANGED_FAMILY_ENTRY_HASHES = {
    "gemm": {
        "gemm-blocked_ikj": "be26babdf5db06d5276333f0925fb7bd66556808775c53c1ef5f55babd4c53ef",
        "gemm-packed_panel": "fb1a83d7625793d754839a1783c0c3906cad9a4c506060f120f92ef9398d4f86",
        "gemm-split_k_partial": "e4d19fd41036b1a5dc313634ace2ae74cffaf28b5fbf85d728f8014411d4d144",
    },
    "elementwise_activation": {
        "elementwise_activation-activation_fused_chain": "362634d7039637b311a987d94c19d5ba169cf99a16f86610c0a7eba381dff77e",
        "elementwise_activation-activation_fused_vector": "7de859d5ffa516bb14d6be5ded91141fcaf25e0fd5000cb4ef2b8d421e2cea60",
        "elementwise_activation-activation_polynomial_vector": "7ae3026fcc71eabbb11729b7fd6188f669dbf2e0198bd074d30f33cadb73864d",
        "elementwise_activation-fused_row_stream": "e05af1ed14c2735ecc32ef4ec2f9d1b9a9345d518c9d2550ddab1183bab9b04b",
    },
    "softmax": {
        "softmax-softmax_cross_rows": "6592180001df59a66768bd5192d9de1083278e06e1e383aa3713dce7ca1b2f0f",
        "softmax-softmax_rows": "28fa038a4f6d8e968479da38bff4feaf74cbc9a0df44b19eb647643862ae34ca",
    },
    "normalization": {
        "normalization-norm_fused_two_pass": "62305d7b7b7d387f364b03d6d271d84546dfda0ddad1c49cc671063852d53454",
        "normalization-norm_single_pass_fused": "d12f723567a612f372c6199131fa3fc2b78c0480fb120c94881ba8835529e113",
        "normalization-norm_transposed_layout": "b7dcf67d215500945ca7dac22eef83c06f9d8dd22733cf114133713e7271e185",
    },
    "pooling": {
        "pooling-pool_direct_window": "5aebf54bfff8442e558a820a6250d3a30bb8e2897b26d01fe731c0d78e4c602e",
        "pooling-pool_running_window": "75fb498e58e561d2d542c7a66d0818b16fd3163ed3b48478ef1e45919d61d8ce",
    },
    "reduction": {
        "reduction-reduce_contiguous_stream": "0b94ceec99ed72025ba650937c2514bb8becfc6ab47e679ee3a4f04c608aaaec",
        "reduction-reduce_strided_blocked": "c81ea92e0902c3e285757231a31b0fb24583b86ca19001f260e56bfabe3c4a53",
    },
}


def _raw_entries(text):
    decoder = JSONDecoder()
    pos = text.index("[", text.index('"entries"')) + 1
    while True:
        while text[pos].isspace():
            pos += 1
        if text[pos] == "]":
            return
        begin = pos
        entry, pos = decoder.raw_decode(text, pos)
        yield entry, text[begin:pos].encode()
        while text[pos].isspace():
            pos += 1
        if text[pos] == ",":
            pos += 1


class OpeningBookTests(unittest.TestCase):
    def test_json_and_out_of_scope_families_are_unchanged(self):
        text = OPENING_BOOK.read_text()
        catalog = json.loads(text)
        self.assertEqual(opening_book.validate_catalog(catalog), catalog)
        entries = list(_raw_entries(text))
        by_family = {}
        for entry, raw in entries:
            by_family.setdefault(entry["family"], {})[entry["entry_id"]] = hashlib.sha256(raw).hexdigest()
        for family, expected in UNCHANGED_FAMILY_ENTRY_HASHES.items():
            self.assertEqual(by_family.get(family), expected, family)

    def test_targeted_text_fixes_are_present(self):
        entries = {entry["entry_id"]: entry for entry, _ in _raw_entries(OPENING_BOOK.read_text())}
        im2col = entries["conv2d-conv2d_im2col"]
        self.assertIn("Large-workload dense multi-channel Conv1D/2D/3D", im2col["workload"]["wins_when"])
        self.assertIn("large kernels, strided or dilated", im2col["applicability"]["when"])
        self.assertIn("L2-resident packed SVE/NEON GEMM", im2col["structure"]["algorithm_summary"])
        self.assertIn("multi-GB full-im2col", im2col["structure"]["workspace"])
        self.assertIn("pointwise 1x1", im2col["structure"]["algorithm_summary"])

        direct = entries["conv2d-conv2d_direct"]
        self.assertNotIn("1x1 kernels", direct["workload"]["wins_when"])
        self.assertIn("depthwise-separable", direct["applicability"]["when"])
        self.assertIn("small-channel grouped", direct["applicability"]["when"])

        transpose = entries["conv2d-conv2d_transpose_direct"]
        self.assertNotIn("ConvTranspose as gather", transpose["structure"]["algorithm_summary"])
        self.assertIn("polyphase", transpose["structure"]["algorithm_summary"])
        self.assertIn("col2im-panel", transpose["structure"]["algorithm_summary"])
        self.assertIn("index-boundary checks", transpose["applicability"]["avoid_when"])

        ce = entries["loss-loss_ce_fused_logsumexp"]["structure"]["algorithm_summary"]
        self.assertIn("then divide the sum by B", ce)
        self.assertIn("never subtract log(B)", ce)
        self.assertNotIn("- log(B)", ce)

        fused = entries["loss-loss_fused_single_pass"]
        self.assertIn("single-pass fused reduction is typically optimal from the first round", fused["workload"]["wins_when"])
        self.assertNotIn("免搜", json.dumps(fused, ensure_ascii=False))

        for entry_id in ("scan-scan_serial_per_row", "scan-scan_blocked_two_level"):
            entry = entries[entry_id]
            self.assertNotIn("[32768,32768]", json.dumps(entry))
            self.assertIn("scan axis of 2D/ND tensors", json.dumps(entry))
            self.assertIn("cumprod", json.dumps(entry))
            self.assertIn("multiplicative carry", json.dumps(entry))
            self.assertIn("masked_cumsum", json.dumps(entry))
        self.assertIn("packed QK^T and PV vector microkernels",
                      entries["sdpa_attention-sdpa_online"]["structure"]["algorithm_summary"])

    def test_supervisor_route_schema_is_null_and_bound_route_is_retained(self):
        contract = kernelbench_tasks.contract(55)
        route = {"family": "fixture", "route_id": "fixture", "reason": "r", "applicability": "a"}
        state = {
            "task": contract["task"], "problem": 55, "round": 1, "budget": 4,
            "route": route, "no_improvement_streak": 0, "must_switch_route": False,
            "history": [], "diagnostics": {"start": {}, "recent": []},
            "best_source_text": "int coreforge_kernel() { return 0; }",
            "start_source_sha256": "0" * 64, "best_source_sha256": "0" * 64,
        }
        request = kernelbench_workflow.supervisor_request(contract, {}, state)
        self.assertEqual(request["output_schema"]["properties"]["route"], {"type": "null"})
        self.assertIn("Always leave route as null in Supervisor", request["system"])
        strict = role_context._responses_schema(request["output_schema"])
        self.assertEqual(strict["properties"]["route"], {"type": "null"})
        self.assertIn("route", strict["required"])

        decision = kernelbench_workflow.SupervisorDecision(
            parent="best", action="continue", planner="P2", focus="fixture",
            route=None, diagnosis="retain bound route")
        kernelbench_workflow.check_supervisor(decision, state)
        retained = decision.route or kernelbench_architector.Route.model_validate(state["route"])
        self.assertEqual(retained.model_dump(), state["route"])


if __name__ == "__main__":
    unittest.main()
