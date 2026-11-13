"""Deterministic boundary checks for the unified single-candidate harness."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_gemm", ROOT / "bench/run_gemm.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


class GemmHarnessTests(unittest.TestCase):
    def test_four_shapes_and_five_correctness_groups(self):
        task = harness.load_task(ROOT / "tasks/GEMM_01.py")
        self.assertEqual(len(task.VARIANTS), 4)
        self.assertEqual(harness.N_CORRECT, 5)
        self.assertEqual([v["label"] for v in task.VARIANTS], [
            "square_256", "decode_1x4096", "tall_1024x256", "tail_257x319x127"])

    def test_timeout_is_recorded_as_timeout_stage(self):
        with self.assertRaises(harness.StageError) as caught:
            harness.run_process([sys.executable, "-c", "import time; time.sleep(1)"],
                                timeout=0.01, stage="candidate_timing")
        self.assertEqual(caught.exception.stage, "candidate_timing")

    def test_runtime_rejects_missing_or_mismatched_threads(self):
        for text in ("", "NATIVE_RUNTIME threads=2 interop_threads=1 openblas_threads=1",
                     "NATIVE_RUNTIME threads=1 interop_threads=1 openblas_threads=4"):
            with self.assertRaises(harness.StageError) as caught:
                harness.parse_runtime(text, stage="baseline_timing")
            self.assertEqual(caught.exception.stage, "baseline_timing")
        self.assertIsNone(harness.parse_runtime(
            "NATIVE_RUNTIME threads=1 interop_threads=1 openblas_threads=-1",
            stage="baseline_timing")["openblas_threads"])

    def test_invalid_samples_keep_baseline_failure_stage(self):
        for text in ("BENCH_SAMPLE ns_per_iter=0 iters=1",
                     "BENCH_SAMPLE ns_per_iter=1e999 iters=1",
                     "BENCH_SAMPLE ns_per_iter=5 iters=0", "no sample"):
            with self.assertRaises(harness.StageError) as caught:
                harness.parse_sample(text, stage="baseline_timing")
            self.assertEqual(caught.exception.stage, "baseline_timing")

    def test_wrong_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "C.bin"
            output.write_bytes(b"\x00" * 4)
            task = harness.load_task(ROOT / "tasks/GEMM_01.py")
            with self.assertRaises(harness.StageError) as caught:
                harness.check_outputs(task, Path(directory), {"C": [1.0]}, [("C", 1)],
                                      stage="correctness")
        self.assertEqual(caught.exception.stage, "correctness")

    def test_existing_run_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run_01"
            run_dir.mkdir()
            marker = run_dir / "marker"
            marker.write_text("keep")
            result = harness.main(["--run-dir", str(run_dir)])
            self.assertEqual(result, 2)
            self.assertEqual(marker.read_text(), "keep")

    def test_sample_parser_requires_harness_marker(self):
        self.assertEqual(harness.parse_sample("BENCH_SAMPLE ns_per_iter=12.5 iters=4"),
                         (12.5, 4))
        with self.assertRaises(harness.StageError) as caught:
            harness.parse_sample("compiler output only")
        self.assertEqual(caught.exception.stage, "candidate_timing")


if __name__ == "__main__":
    unittest.main()
