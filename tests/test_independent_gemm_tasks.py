"""Stable task definitions for independent GEMM workload runs."""
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / "tasks" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IndependentGemmTaskTests(unittest.TestCase):
    def test_legacy_task_remains_four_shape_definition(self):
        task = load("GEMM_01")
        self.assertEqual([row["label"] for row in task.VARIANTS], [
            "square_256", "decode_1x4096", "tall_1024x256", "tail_257x319x127"
        ])

    def test_new_tasks_have_stable_ids_and_one_workload_each(self):
        expected = {
            "GEMM_02": "square_256",
            "GEMM_03": "decode_1x4096",
            "GEMM_04": "tall_1024x256",
            "GEMM_05": "tail_257x319x127",
        }
        for name, label in expected.items():
            with self.subTest(task=name):
                task = load(name)
                self.assertEqual(task.TASK_NAME, name)
                self.assertEqual(len(task.VARIANTS), 1)
                self.assertEqual(task.VARIANTS[0]["label"], label)
                self.assertEqual(task.SHAPES, task.VARIANTS[0])


if __name__ == "__main__":
    unittest.main()
