"""Frozen pilot contracts; reference checks run separately per original-size task."""
import hashlib
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tasks" / f"{name}.py")
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    return task


class KernelBenchTasks(unittest.TestCase):
    def test_frozen_contracts(self):
        cases = [("ROW_SCALE_01", 12, [4096, 4096], 134234112),
                 ("CONV2D_06", 82, [16, 64, 510, 510], 2139113728),
                 ("LAYERNORM_01", 40, [16, 64, 256, 256], 570425344)]
        for name, number, shape, payload in cases:
            task = load(name)
            self.assertEqual(task.REFERENCE_ONLY, number != 12)
            self.assertFalse(task.STATE_MUTATES)
            self.assertEqual(task.OUTPUT_SPEC["shape"], shape)
            self.assertEqual(task.TOLERANCE, {"rtol": 1e-4, "atol": 1e-4})
            self.assertEqual(task.RESOURCES["single_case_tensor_payload_bytes"], payload)
            self.assertEqual(task.RESOURCES["six_unshared_case_payload_scenario_bytes"], 6 * payload)
            source = ROOT / "tasks/kernelbench" / Path(task.UPSTREAM["path"]).name
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), task.UPSTREAM["sha256"])
            with self.assertRaisesRegex(ValueError, "frozen"):
                task.get_inputs(None, {})

    def test_reference_rejects_malformed_tensors(self):
        import numpy as np
        task = load("ROW_SCALE_01")
        with self.assertRaisesRegex(ValueError, "keys"):
            task.prepare_reference({}, task.SHAPES)
        for dtype in (np.float32, np.float64):
            # Full declared shapes without allocating a large buffer: reject stride/dtype.
            inputs = {row["name"]: np.broadcast_to(np.array(1, dtype=dtype), row["shape"])
                      for row in task.INPUT_SPECS}
            with self.assertRaisesRegex(ValueError, "contiguous"):
                task.prepare_reference(inputs, task.SHAPES)

    def test_parameter_and_input_semantics(self):
        row = load("ROW_SCALE_01")
        self.assertEqual([x["shape"] for x in row.INPUT_SPECS], [[4096], [4096, 4096]])
        self.assertEqual(row.MODEL_STATE, [])
        conv = load("CONV2D_06")
        self.assertEqual([(x["name"], x["shape"]) for x in conv.MODEL_STATE],
                         [("conv2d.weight", [64, 1, 3, 3])])
        layer = load("LAYERNORM_01")
        self.assertEqual([x["shape"] for x in layer.MODEL_STATE], [[64, 256, 256]] * 2)
        self.assertEqual([x["distribution"]["value"] for x in layer.MODEL_STATE], [1, 0])


if __name__ == "__main__":
    unittest.main()
