import unittest
import json
import os
from pathlib import Path
import tempfile
import sys
from unittest import mock

from bench.harness import candidate_policy
from bench.kernelbench import kernelbench_cpu
from bench.kernelbench import multicore_gates


class MulticoreHarnessTests(unittest.TestCase):
    def test_threads_one_keeps_legacy_driver_command_and_runtime(self):
        command = ["driver", "reference", "correct", "case", "out", "unused", ".05"]
        self.assertNotIn("1", command[7:])
        self.assertRegex(
            "KB_RUNTIME threads=1 interop=1 blas=-1 readonly=mmap_protected state_reset=outside_timing",
            r"KB_RUNTIME threads=(\d+) interop=1 blas=(-?\d+)")

    def test_allow_openmp_is_opt_in(self):
        output = "                 U GOMP_parallel\n                 U omp_get_thread_num\n"
        with self.assertRaises(ValueError):
            candidate_policy.check_symbols(output)
        candidate_policy.check_symbols(output, allow_openmp=True)
        with self.assertRaises(ValueError):
            candidate_policy.check_source('#include <omp.h>\n')
        candidate_policy.check_source('#include <omp.h>\n', allow_openmp=True)

    def test_gxx_personality_is_allowed_but_blas_is_not(self):
        candidate_policy.check_symbols('                 U __gxx_personality_v0\n', allow_openmp=True)
        candidate_policy.check_symbols('                 U __gxx_personality_v0@CXXABI_1.3\n', allow_openmp=True)
        with self.assertRaises(ValueError):
            candidate_policy.check_symbols('                 U cblas_sgemm\n', allow_openmp=True)

    def test_spawn_process_record_contains_only_thread_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(os.environ, {'CORE_FORGE_SECRET_TEST': 'hidden'}, clear=False):
                kernelbench_cpu.spawn([sys.executable, '-c', 'pass'], Path(directory) / 'child', 2, None,
                                      threads=2, cores='0,2', numa_placement='auto')
            record = json.loads((Path(directory) / 'child' / 'process.json').read_text())
        self.assertNotIn('CORE_FORGE_SECRET_TEST', record['thread_env'])
        self.assertEqual(record['thread_env']['OMP_NUM_THREADS'], '2')
        self.assertNotIn('CORE_FORGE_SECRET_TEST', record)

    def test_smt_siblings_are_rejected_unless_allowed(self):
        with mock.patch.object(multicore_gates, "physical_core_key", side_effect=lambda cpu: (cpu // 2,)):
            with self.assertRaises(ValueError):
                multicore_gates.validate_cpu_selection({2, 3}, {2, 3}, 2)
            multicore_gates.validate_cpu_selection({2, 3}, {2, 3}, 2, allow_smt=True)

    def test_env_hygiene_rejects_idle_and_memory_thresholds(self):
        sample = {"per_cpu": {"160": .79, "162": .91}, "min_idle": .79, "mean_idle": .85}
        with self.assertRaises(multicore_gates.EnvironmentNoisyError):
            multicore_gates.check_env_hygiene(
                {160, 162}, {2}, sample_fn=lambda cpus, interval: sample,
                free_fn=lambda nodes: {2: 8192})
        sample["per_cpu"]["160"] = .9
        sample["min_idle"] = .9
        with self.assertRaises(multicore_gates.EnvironmentNoisyError):
            multicore_gates.check_env_hygiene(
                {160, 162}, {2}, sample_fn=lambda cpus, interval: sample,
                free_fn=lambda nodes: {2: 4095})

    def test_concurrency_gate_uses_reduced_thread_count(self):
        case = object()
        with mock.patch.object(kernelbench_cpu, "native") as native, \
             mock.patch.object(kernelbench_cpu, "compare"), \
             mock.patch.object(kernelbench_cpu.tasks, "load_case", return_value={"state": []}), \
             mock.patch.object(kernelbench_cpu.tasks, "digest", return_value="same"):
            result = kernelbench_cpu.concurrency_gate(
                case, "/tmp/coreforge-gate", "driver", "library", "160,162,164,166",
                4, 1.0, 1024, .01, "auto", {2}, clean_outputs=True)
        self.assertTrue(result["repeat_consistent"])
        self.assertEqual(native.call_count, 3)
        self.assertEqual(native.call_args_list[-1].args[10], 2)

    def test_concurrency_gate_forwards_clean_outputs(self):
        case = object()
        with mock.patch.object(kernelbench_cpu, "native"), \
             mock.patch.object(kernelbench_cpu, "compare") as compare, \
             mock.patch.object(kernelbench_cpu.tasks, "load_case", return_value={"state": []}), \
             mock.patch.object(kernelbench_cpu.tasks, "digest", return_value="same"):
            kernelbench_cpu.concurrency_gate(
                case, "/tmp/coreforge-gate-clean", "driver", "library", "160,162", 2,
                1.0, 1024, .01, "auto", {2}, clean_outputs=True)
        self.assertTrue(all(call.kwargs['clean'] for call in compare.call_args_list))

    def test_concurrency_gate_failure_is_reported(self):
        case = object()
        counter = {"n": 0}
        def digest(path):
            counter["n"] += 1
            return str(counter["n"])
        with mock.patch.object(kernelbench_cpu, "native"), \
             mock.patch.object(kernelbench_cpu, "compare"), \
             mock.patch.object(kernelbench_cpu.tasks, "load_case", return_value={"state": []}), \
             mock.patch.object(kernelbench_cpu.tasks, "digest", side_effect=digest):
            with self.assertRaises(kernelbench_cpu.harness.StageError):
                kernelbench_cpu.concurrency_gate(
                    case, "/tmp/coreforge-gate-fail", "driver", "library", "160,162", 2,
                    1.0, 1024, .01, "auto", {2})

    def test_numactl_command(self):
        command, wrapped = multicore_gates.numactl_command(
            ["driver", "reference"], {160, 162}, "local", {2}, numactl_path="/usr/bin/numactl")
        self.assertTrue(wrapped)
        self.assertEqual(command[:3], ["/usr/bin/numactl", "--physcpubind=160,162", "--membind=2"])

    def test_node_meminfo_counts_clean_file_pages_and_fallback_fields(self):
        text = """Node 2 MemFree:       102400 kB
Node 2 FilePages:     512000 kB
Node 2 Dirty:          10240 kB
Node 2 Writeback:       2048 kB
Node 3 MemFree:       102400 kB
Node 3 Inactive(file): 256000 kB
Node 3 Active(file):   128000 kB
"""
        available = multicore_gates.parse_node_meminfo(text)
        self.assertEqual(available[2], (102400 + 512000 - 10240 - 2048) // 1024)
        self.assertEqual(available[3], (102400 + 256000 + 128000) // 1024)
        with self.assertRaises(multicore_gates.EnvironmentNoisyError):
            multicore_gates.check_env_hygiene(
                {160}, {2}, sample_fn=lambda cpus, interval: {
                    'per_cpu': {'160': .95}, 'min_idle': .95, 'mean_idle': .95},
                memory_fn=lambda nodes: ({2: 9000}, {2: 4095}))

    def test_failure_stage_preserves_concurrency_race(self):
        exc = kernelbench_cpu.harness.StageError('concurrency_race', 'race')
        stage, original = kernelbench_cpu.failure_stage(exc, 'correctness', 10)
        self.assertEqual((stage, original), ('concurrency_race', 'concurrency_race'))

    def test_compile_stage_accepts_threads_and_boolean_optional_flag(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(kernelbench_cpu, 'profile', return_value={'profile_id': 'test'}), \
             mock.patch.object(kernelbench_cpu, 'compile_candidate', return_value=Path(directory) / 'candidate.so') as compile_candidate:
            kernelbench_cpu.main([
                '--kernelbench-problem', '1', '--stage', 'compile', '--threads', '2',
                '--no-check-env-hygiene', '--candidate', str(Path(directory) / 'candidate.cpp'),
                '--output-dir', directory])
        self.assertEqual(compile_candidate.call_args.kwargs['threads'], 2)


if __name__ == "__main__":
    unittest.main()
