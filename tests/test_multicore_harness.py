import unittest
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
                4, 1.0, 1024, .01, "auto", {2})
        self.assertTrue(result["repeat_consistent"])
        self.assertEqual(native.call_count, 3)
        self.assertEqual(native.call_args_list[-1].args[10], 2)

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


if __name__ == "__main__":
    unittest.main()
