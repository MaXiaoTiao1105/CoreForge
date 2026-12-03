"""ARM semantic, layout and ABI regression tests for the fixed SDPA workloads."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.harness import operator_preflight
from bench.workflow import role_context
from bench.harness import run_gemm as harness


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.task = harness.load_task(ROOT / "tasks/ATTENTION_01.py")
        self.source = (ROOT / "tests/fixtures/candidates/attention_naive.cpp").read_text()

    def check_candidate(self, shape, inputs, expected):
        reference = self.task.get_reference(inputs, shape)["O"]
        np.testing.assert_allclose(reference, expected, rtol=1e-6, atol=1e-6)
        self.task.VARIANTS = [shape]
        self.task.get_inputs = lambda rng, variant: inputs
        compiler, flags = harness.compiler_for({}, "cpp")
        with tempfile.TemporaryDirectory() as directory:
            result = operator_preflight.check(self.source, (self.task, {}, compiler, flags, None, {}),
                                              Path(directory) / "preflight", 4)
        self.assertIsNone(result)

    def test_encoder_contract_and_fp64_reference(self):
        from _attention_task import workload

        view = role_context.task_view(self.task)
        self.assertEqual(view["buffers"]["Q"]["workloads"]["encoder_noncausal"],
                         {"shape": [1, 12, 384, 64], "stride": [294912, 24576, 64, 1]})
        shape = workload("edge", (1, 1, 1, 3, 3, 4))
        inputs = self.task.get_inputs(np.random.default_rng(17), shape)
        q, k, v = (inputs[name].astype(np.float64) for name in ("Q", "K", "V"))
        scores = q @ k.swapaxes(-2, -1) / math.sqrt(shape["D"])
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        self.check_candidate(shape, inputs, (weights / weights.sum(axis=-1, keepdims=True)) @ v)

    def test_large_logits_and_zero_values(self):
        from _attention_task import workload

        shape = workload("edge", (1, 1, 1, 2, 2, 1))
        inputs = {"Q": np.array([[[[1000], [-1000]]]], dtype=np.float32),
                  "K": np.array([[[[2], [-2]]]], dtype=np.float32),
                  "V": np.array([[[[3], [7]]]], dtype=np.float32),
                  "Mask": np.empty((1, 1, 1, 0), dtype=np.float32)}
        self.check_candidate(shape, inputs, [[[[3], [7]]]])
        inputs["V"].fill(0)
        self.check_candidate(shape, inputs, [[[[0], [0]]]])

    def test_causal_prefill_does_not_read_future_positions(self):
        from _attention_task import workload

        task = harness.load_task(ROOT / "tasks/ATTENTION_02.py")
        self.assertEqual((task.SHAPES["Lq"], task.SHAPES["Lkv"], task.SHAPES["D"], task.SHAPES["causal"]),
                         (512, 512, 128, 1))
        shape = workload("edge", (1, 1, 1, 3, 3, 1), causal=True)
        inputs = self.task.get_inputs(np.random.default_rng(17), shape)
        inputs["Q"].fill(0)
        inputs["V"][0, 0, :, 0] = [4, 8, 120]
        self.check_candidate(shape, inputs, [[[[4], [6], [44]]]])

    def test_mha_decode_reads_odd_kv_tail(self):
        from _attention_task import workload

        task = harness.load_task(ROOT / "tasks/ATTENTION_03.py")
        self.assertEqual((task.SHAPES["Lq"], task.SHAPES["Lkv"], task.SHAPES["causal"]), (1, 513, 0))
        shape = workload("edge", (1, 1, 1, 1, 3, 1))
        inputs = self.task.get_inputs(np.random.default_rng(17), shape)
        inputs["Q"].fill(0)
        inputs["V"][0, 0, :, 0] = [0, 0, 9]
        self.check_candidate(shape, inputs, [[[[3]]]])

    def test_gqa_maps_consecutive_query_heads_to_one_kv_head(self):
        from _attention_task import workload

        task = harness.load_task(ROOT / "tasks/ATTENTION_04.py")
        self.assertEqual((task.SHAPES["Hq"], task.SHAPES["Hkv"], task.SHAPES["Lkv"]), (32, 8, 385))
        self.assertTrue(task.SHAPES["enable_gqa"])
        shape = workload("edge", (1, 8, 2, 1, 3, 1))
        inputs = self.task.get_inputs(np.random.default_rng(17), shape)
        inputs["Q"].fill(0)
        inputs["V"][0, :, :, 0] = [[0, 0, 9], [0, 0, 45]]
        self.check_candidate(shape, inputs, np.array([3] * 4 + [15] * 4).reshape(1, 8, 1, 1))

    def test_padding_mask_hides_last_keys_for_all_heads_and_queries(self):
        from _attention_task import workload

        task = harness.load_task(ROOT / "tasks/ATTENTION_05.py")
        shape = task.SHAPES
        self.assertEqual((shape["Lq"], shape["Lkv"], shape["masked_keys"]), (64, 513, 16))
        mask = task.get_inputs(np.random.default_rng(17), shape)["Mask"]
        np.testing.assert_array_equal(mask[..., :497], np.zeros((1, 1, 1, 497)))
        self.assertTrue(np.isneginf(mask[..., 497:]).all())
        self.assertTrue(role_context.task_view(task)["buffers"]["Mask"]["broadcast"])

        shape = workload("edge", (1, 2, 2, 2, 5, 1), masked_keys=2)
        inputs = self.task.get_inputs(np.random.default_rng(17), shape)
        inputs["Q"].fill(1)
        inputs["K"].fill(0)
        inputs["K"][..., -2:, :].fill(1000)
        inputs["V"][0, 0, :, 0] = [1, 2, 6, 100, 100]
        inputs["V"][0, 1, :, 0] = [2, 4, 12, -100, -100]
        self.check_candidate(shape, inputs, [[[[3], [3]], [[6], [6]]]])


if __name__ == "__main__":
    unittest.main()
