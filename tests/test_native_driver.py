"""Compile and execute the shared native timer on ARM; compare ATen to Python PyTorch."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.harness import run_gemm as harness


class NativeDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix="coreforge-native-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.binary = harness.build_native_driver(cls.work, {}, torch)
        cls.library = cls.work / "candidate.so"
        source = cls.work / "candidate.c"
        source.write_text('''#include <time.h>
void gemm_f32(const float* A,const float* B,float* C,int M,int N,int K){
 struct timespec delay={0,1000000}; nanosleep(&delay,0);
 for(int i=0;i<M;i++) for(int j=0;j<N;j++){
  float sum=0; for(int k=0;k<K;k++) sum+=A[i*K+k]*B[k*N+j];
  C[i*N+j]=sum;
 }
}
''')
        compiler, flags = harness.compiler_for({})
        built = harness.run_process([compiler, *harness.candidate_flags(flags), str(source),
                                     "-o", str(cls.library)], timeout=30, stage="compile")
        if built.returncode:
            raise AssertionError(built.stderr)

    def inputs(self, shape):
        variant = dict(zip(("M", "N", "K"), shape))
        m, n, k = shape
        rng = np.random.default_rng(1000)
        a = (rng.standard_normal((m, k))*.1).astype(np.float32)
        b = (rng.standard_normal((k, n))*.1).astype(np.float32)
        a.tofile(self.work / "A.bin")
        b.tofile(self.work / "B.bin")
        with self.torch.inference_mode():
            reference = self.torch.mm(self.torch.from_numpy(a), self.torch.from_numpy(b)).numpy()
        return variant, reference

    def test_both_native_entries_match_python_reference_on_scalar_and_tails(self):
        for shape in ((1, 1, 1), (3, 7, 5)):
            variant, reference = self.inputs(shape)
            for side in ("candidate", "pytorch"):
                stdout = harness.native_run(self.binary, side, "correct", self.work, self.work,
                                             variant, self.library, None, 30, "correctness")
                runtime = harness.parse_runtime(stdout, stage="correctness")
                self.assertEqual(runtime["threads"], 1)
                output = harness.read_output(self.work / "C.bin", reference.size)
                np.testing.assert_allclose(output, reference.ravel(), rtol=1e-4, atol=1e-5)

    def test_candidate_work_is_inside_native_timer_and_thread_env_is_enforced(self):
        from unittest.mock import patch
        variant, reference = self.inputs((3, 7, 5))
        with patch.dict("os.environ", {"OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4"}):
            stdout = harness.native_run(self.binary, "candidate", "sample", self.work, self.work,
                                         variant, self.library, None, 30, "candidate_timing")
        ns, iters = harness.parse_sample(stdout)
        self.assertGreater(ns, 500_000)  # Deliberate 1 ms work must be included.
        self.assertGreater(iters, 0)
        runtime = harness.parse_runtime(stdout, stage="candidate_timing")
        self.assertIn(runtime["openblas_threads"], (None, 1))
        np.testing.assert_allclose(harness.read_output(self.work / "C.bin", reference.size),
                                   reference.ravel(), rtol=1e-4, atol=1e-5)

    def test_pytorch_native_sample_produces_valid_measurement_and_output(self):
        variant, reference = self.inputs((3, 7, 5))
        stdout = harness.native_run(self.binary, "pytorch", "sample", self.work, self.work,
                                     variant, self.library, None, 30, "baseline_timing")
        ns, iters = harness.parse_sample(stdout, stage="baseline_timing")
        self.assertGreater(ns, 0)
        self.assertGreater(iters, 0)
        np.testing.assert_allclose(harness.read_output(self.work / "C.bin", reference.size),
                                   reference.ravel(), rtol=1e-4, atol=1e-5)

    def test_missing_candidate_library_is_a_failure_and_stale_output_is_removed(self):
        variant, _ = self.inputs((1, 1, 1))
        (self.work / "C.bin").write_bytes(b"stale")
        with self.assertRaises(harness.StageError) as caught:
            harness.native_run(self.binary, "candidate", "correct", self.work, self.work,
                               variant, self.work / "absent.so", None, 30, "correctness")
        self.assertEqual(caught.exception.stage, "correctness")
        self.assertFalse((self.work / "C.bin").exists())

    def test_region_profile_matches_reference_and_has_valid_counters(self):
        variant,reference=self.inputs((3,7,5))
        diagnostic=harness.perf_harness.collect(
            harness.native_command(self.binary,'candidate','profile',self.work,self.work,variant,self.library,'0'),
            timeout=2,env=harness.THREAD_ENV,context={'cpu':0,'shape':[3,7,5]},source_sha256='fixture')
        self.assertEqual(diagnostic['status'],'ok',diagnostic)
        self.assertEqual(len(diagnostic['batches']),3)
        self.assertEqual(diagnostic['iterations_per_batch'],8)
        self.assertGreater(diagnostic['per_call']['instructions'],0)
        np.testing.assert_allclose(harness.read_output(self.work/'C.bin',reference.size),reference.ravel(),rtol=1e-4,atol=1e-5)


if __name__ == "__main__":
    unittest.main()
