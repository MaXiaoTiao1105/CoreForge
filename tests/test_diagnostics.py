import tempfile
import unittest
from pathlib import Path
import sys
import shutil
from unittest.mock import patch

import numpy as np

from bench.harness.diagnostics import compact_error
from bench.kernelbench import kernelbench_cpu
from bench.kernelbench.kernelbench_cpu import compare_arrays, spawn
from bench.harness.run_gemm import StageError


class DiagnosticsTests(unittest.TestCase):
    def test_long_compiler_error_keeps_root_and_tail(self):
        root = "error: SVE type has sizeless type and cannot be declared"
        cascade = "\n".join(f"candidate.cpp:{line}: error: undeclared variable v{line}; " + ("detail " * 8)
                               for line in range(1, 31))
        text = root + "\n" + cascade
        compact = compact_error(text)
        self.assertIn(root, compact)
        self.assertIn("candidate.cpp:30: error: undeclared variable v30", compact)
        self.assertIn("[stderr middle truncated]", compact)

    def test_long_traceback_keeps_final_exception(self):
        text = "Traceback (most recent call last):\n" + ("  frame\n" * 800) + "ValueError: final failure"
        compact = compact_error(text)
        self.assertIn("Traceback (most recent call last):", compact)
        self.assertIn("ValueError: final failure", compact)

    def test_spawn_error_keeps_compiler_root_and_traceback_tail(self):
        root = "error: SVE type has sizeless type and cannot be declared"
        tail = "ValueError: final failure"
        stderr = root + "\n" + ("cascade\n" * 500) + tail
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, True)
        command = [sys.executable, "-c", "import sys;sys.stderr.write(sys.argv[1]);sys.exit(1)", stderr]
        with self.assertRaises(StageError) as raised:
            spawn(command, directory / "process", 5, 0)
        self.assertIn(root, raised.exception.reason)
        self.assertIn(tail, raised.exception.reason)
        self.assertTrue((directory / "process/stderr.log").read_text().endswith(tail))

    def test_compile_ice_hint_preserves_stage_and_original_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.c"
            source.write_text("int coreforge_kernel(void) { return 0; }\n")
            cases = (("compile", "source: Internal Compiler Error: Segmentation fault"),
                     ("compile", "source: error: syntax error"),
                     ("undefined_symbols", "Internal Compiler Error fixture"))
            for index, (stage, reason) in enumerate(cases):
                with self.subTest(stage=stage, reason=reason):
                    original = StageError(stage, reason)
                    outputs = [original] if stage == "compile" else [("", {}), original]
                    with patch.object(kernelbench_cpu, "spawn", side_effect=outputs), \
                            self.assertRaises(StageError) as raised:
                        kernelbench_cpu.compile_candidate(97, source, root / f"case_{index}", {}, 5, 0)
                    self.assertEqual(raised.exception.stage, stage)
                    if stage == "compile" and "Internal Compiler Error" in reason:
                        self.assertTrue(raised.exception.reason.startswith(reason + "\n"))
                        self.assertIn("GCC 10.3.1 SVE ICE hint", raised.exception.reason)
                        self.assertIn("volatile size_t", raised.exception.reason)
                        self.assertIn("avoid __builtin_mul_overflow", raised.exception.reason)
                        self.assertIs(raised.exception.__cause__, original)
                    else:
                        self.assertIs(raised.exception, original)

    def write_pair(self, actual, expected, shape, dtype="float32"):
        directory = Path(tempfile.mkdtemp())
        left = directory / "actual.bin"
        right = directory / "expected.bin"
        np.asarray(actual, dtype=dtype).reshape(shape).tofile(left)
        np.asarray(expected, dtype=dtype).reshape(shape).tofile(right)
        spec = {"name": "output", "dtype": dtype, "shape": list(shape),
                "nbytes": np.asarray(expected, dtype=dtype).nbytes}
        self.addCleanup(lambda: [p.unlink(missing_ok=True) for p in directory.iterdir()])
        return left, right, spec

    def test_border_only_2d_summary(self):
        left, right, spec = self.write_pair(np.zeros(9), [1, 0, 0, 0, 0, 0, 0, 0, 2], (3, 3))
        with self.assertRaisesRegex(ValueError, r"mismatch_count=2/9 .*first_bad_coord=\(0, 0\).*border-only"):
            compare_arrays(left, right, spec)

    def test_3d_nonfinite_summary(self):
        left, right, spec = self.write_pair([np.nan, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0], (2, 2, 2))
        with self.assertRaisesRegex(ValueError, r"nonfinite_count=1; first_bad_coord=\(0, 0, 0\)"):
            compare_arrays(left, right, spec)

    def test_interior_global_summary_and_success(self):
        left, right, spec = self.write_pair(np.zeros(27), np.ones(27), (3, 3, 3))
        with self.assertRaisesRegex(ValueError, r"mismatch_count=27/27 .*interior"):
            compare_arrays(left, right, spec)
        ok_left, ok_right, ok_spec = self.write_pair(np.zeros(27), np.zeros(27), (3, 3, 3))
        self.assertEqual(compare_arrays(ok_left, ok_right, ok_spec), 0.0)

    def test_degenerate_batch_dimension_does_not_hide_interior(self):
        actual = np.zeros((1, 4, 5, 5), dtype=np.float32)
        expected = actual.copy()
        expected[0, 2, 2, 2] = 1
        left, right, spec = self.write_pair(actual, expected, actual.shape)
        with self.assertRaisesRegex(ValueError, r"first_bad_coord=\(0, 2, 2, 2\).*interior"):
            compare_arrays(left, right, spec)

    def test_degenerate_batch_dimension_with_spatial_edges_is_border_only(self):
        actual = np.zeros((1, 4, 5, 5), dtype=np.float32)
        expected = actual.copy()
        expected[0, 2, 0, 2] = 1
        expected[0, 1, 4, 3] = 1
        left, right, spec = self.write_pair(actual, expected, actual.shape)
        with self.assertRaisesRegex(ValueError, r"mismatch_count=2/100 .*border-only"):
            compare_arrays(left, right, spec)

    def test_all_short_dimensions_are_no_interior(self):
        actual = np.zeros((1, 2, 2, 2), dtype=np.float32)
        expected = actual.copy()
        expected[0, 1, 1, 1] = 1
        left, right, spec = self.write_pair(actual, expected, actual.shape)
        with self.assertRaisesRegex(ValueError, r"first_bad_coord=\(0, 1, 1, 1\).*no-interior"):
            compare_arrays(left, right, spec)

    def test_all_nonfinite_mismatch_reports_nan_max_error(self):
        actual = np.full((2, 2), np.nan, dtype=np.float32)
        expected = np.zeros_like(actual)
        left, right, spec = self.write_pair(actual, expected, actual.shape)
        with self.assertRaisesRegex(ValueError, r"max_abs_err=nan"):
            compare_arrays(left, right, spec)


if __name__ == "__main__":
    unittest.main()
