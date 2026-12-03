"""Contract and numerical property tests for the fixed Softmax tasks."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.harness import run_gemm as harness


class SoftmaxTaskTests(unittest.TestCase):
    def load(self, name):
        path = ROOT / "tasks" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    def test_four_public_shapes_are_independent(self):
        expected = {
            "SOFTMAX_01": (128, 128), "SOFTMAX_02": (32, 1024),
            "SOFTMAX_03": (256, 1000), "SOFTMAX_04": (700, 23258)}
        for name, shape in expected.items():
            task = self.load(name); variant = task.VARIANTS[0]
            self.assertEqual(task.TASK_NAME, name)
            self.assertEqual(tuple(variant[key] for key in task.SHAPE_KEYS), shape)
            self.assertEqual(task.KERNEL_ENTRY, "softmax_f32")
            self.assertEqual(task.PROTOTYPE, "void softmax_f32(const float* X, float* Y, int rows, int cols)")

    def test_fixed_cases_cover_properties_and_nontrivial_values(self):
        task = self.load("SOFTMAX_01"); variant = task.VARIANTS[0]
        cases = harness.correctness_inputs(task, variant, 0)
        self.assertEqual([seed for _, seed in cases], [1000, 1007, 1014, 1021, 1028])
        for inputs, _ in cases:
            reference = task.get_reference(inputs, variant)["Y"]
            valid, reason = task.validate_output(reference, reference, variant)
            self.assertTrue(valid, reason)
            self.assertTrue(np.isfinite(reference).all())
            self.assertTrue(np.allclose(reference.sum(axis=1), 1.0, atol=5e-5, rtol=0))
        self.assertGreater(float(np.max(cases[4][0]["X"])), 100.0)
        self.assertLess(float(np.min(cases[4][0]["X"])), -100.0)

    def test_zero_output_is_rejected_by_row_normalization(self):
        task = self.load("SOFTMAX_02"); variant = task.VARIANTS[0]
        reference = task.get_reference({"X": np.zeros((32, 1024), dtype=np.float32)}, variant)["Y"]
        valid, reason = task.validate_output(np.zeros_like(reference), reference, variant)
        self.assertFalse(valid)
        self.assertIn("sum", reason)


if __name__ == "__main__":
    unittest.main()
