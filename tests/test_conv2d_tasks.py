"""ARM contract and semantic edge checks for Conv2D benchmark tasks."""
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


class Conv2DTests(unittest.TestCase):
    def setUp(self):
        self.task = harness.load_task(ROOT / "tasks/CONV2D_01.py")
        self.source = (ROOT / "tests/fixtures/candidates/conv2d_naive.cpp").read_text()

    def check_candidate(self, shape, inputs, expected, source=None):
        reference = self.task.get_reference(inputs, shape)["Y"]
        np.testing.assert_array_equal(reference, expected)
        self.task.VARIANTS = [shape]
        self.task.get_inputs = lambda rng, variant: inputs
        compiler, flags = harness.compiler_for({}, "cpp")
        with tempfile.TemporaryDirectory() as directory:
            return operator_preflight.check(
                self.source if source is None else source,
                (self.task, {}, compiler, flags, None, {}),
                Path(directory) / "preflight", 4)

    def test_registered_conv3x3_contract(self):
        view = role_context.task_view(self.task)
        expected = {"X": ([1, 256, 16, 16], [65536, 256, 16, 1]),
                    "W": ([256, 256, 3, 3], [2304, 9, 3, 1]),
                    "Bias": ([256], [1]),
                    "Y": ([1, 256, 14, 14], [50176, 196, 14, 1])}
        for name, (shape, stride) in expected.items():
            self.assertEqual(view["buffers"][name]["workloads"]["conv3x3"], {"shape": shape, "stride": stride})
        self.assertEqual(self.task.TOLERANCE, {"rtol": 1e-4, "atol": 1e-5})

    def test_bias_and_unflipped_kernel(self):
        from _conv2d_task import workload

        shape = workload("edge", (1, 1, 2, 3), 1, 2, 1, 0, 1, 1, True)
        inputs = {"X": np.array([[[[1, 2, 3], [4, 5, 6]]]], dtype=np.float32),
                  "W": np.array([[[[1, 2], [3, 4]]]], dtype=np.float32),
                  "Bias": np.array([2], dtype=np.float32)}
        self.assertIsNone(self.check_candidate(shape, inputs, [[[[39, 49]]]]))

    def test_zero_input_and_wrong_abi_rejection(self):
        from _conv2d_task import workload

        shape = workload("edge", (1, 1, 2, 2), 2, 2, 1, 0, 1, 1, True)
        inputs = {"X": np.zeros((1, 1, 2, 2), dtype=np.float32),
                  "W": np.ones((2, 1, 2, 2), dtype=np.float32),
                  "Bias": np.array([-2, 3], dtype=np.float32)}
        expected = [[[[-2]], [[3]]]]
        self.assertIsNone(self.check_candidate(shape, inputs, expected))
        wrong = self.source.replace("int bias_count)", "long bias_count)")
        self.assertIn(self.check_candidate(shape, inputs, expected, wrong)["stage"], {"abi", "symbol"})

    def test_pointwise_channel_mixing(self):
        from _conv2d_task import workload

        task = harness.load_task(ROOT / "tasks/CONV2D_02.py")
        self.assertEqual((task.SHAPES["K"], task.SHAPES["H_out"], task.SHAPES["W_out"]), (1, 16, 16))
        shape = workload("edge", (1, 2, 1, 2), 1, 1, 1, 0, 1, 1, True)
        inputs = {"X": np.array([[[[1, 2]], [[3, 4]]]], dtype=np.float32),
                  "W": np.array([[[[2]], [[-1]]]], dtype=np.float32),
                  "Bias": np.array([5], dtype=np.float32)}
        self.assertIsNone(self.check_candidate(shape, inputs, [[[[4, 5]]]]))

    def test_stride_and_batch_boundaries(self):
        from _conv2d_task import workload

        task = harness.load_task(ROOT / "tasks/CONV2D_03.py")
        self.assertEqual((task.SHAPES["N"], task.SHAPES["stride"], task.SHAPES["H_out"]), (4, 2, 15))
        shape = workload("edge", (2, 1, 1, 4), 1, 1, 2, 0, 1, 1, True)
        inputs = {"X": np.array([[[[1, 2, 3, 4]]], [[[5, 6, 7, 8]]]], dtype=np.float32),
                  "W": np.ones((1, 1, 1, 1), dtype=np.float32),
                  "Bias": np.array([-1], dtype=np.float32)}
        self.assertIsNone(self.check_candidate(shape, inputs, [[[[0, 2]]], [[[4, 6]]]]))

    def test_depthwise_channel_isolation_and_zero_padding(self):
        from _conv2d_task import workload

        task = harness.load_task(ROOT / "tasks/CONV2D_04.py")
        self.assertEqual((task.SHAPES["groups"], task.SHAPES["padding"], task.SHAPES["bias_count"]), (32, 1, 0))
        shape = workload("edge", (1, 2, 1, 2), 2, 3, 1, 1, 1, 2, False)
        inputs = {"X": np.array([[[[1, 2]], [[5, 7]]]], dtype=np.float32),
                  "W": np.ones((2, 1, 3, 3), dtype=np.float32),
                  "Bias": np.empty(0, dtype=np.float32)}
        self.assertIsNone(self.check_candidate(shape, inputs, [[[[3, 3]], [[12, 12]]]]))

    def test_groups_dilation_and_padded_border(self):
        from _conv2d_task import workload

        task = harness.load_task(ROOT / "tasks/CONV2D_05.py")
        self.assertEqual((task.SHAPES["groups"], task.SHAPES["dilation"], task.SHAPES["H_out"]), (2, 3, 7))
        shape = workload("edge", (1, 4, 3, 4), 2, 2, 1, 1, 3, 2, False)
        inputs = {"X": np.broadcast_to(np.arange(1, 5, dtype=np.float32), (1, 4, 3, 4)).copy(),
                  "W": np.ones((2, 2, 2, 2), dtype=np.float32),
                  "Bias": np.empty(0, dtype=np.float32)}
        inputs["X"][:, 2:] *= 2
        self.assertIsNone(self.check_candidate(shape, inputs,
                                              [[[[6, 10, 4], [6, 10, 4]],
                                                [[12, 20, 8], [12, 20, 8]]]]))


if __name__ == "__main__":
    unittest.main()
