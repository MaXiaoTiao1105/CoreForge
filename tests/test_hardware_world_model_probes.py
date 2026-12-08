import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench.harness import hardware_world_model_probes as probes


class ProbeContractTests(unittest.TestCase):
    def snapshot(self, **changes):
        value = {
            "schema_version": 1,
            "status": "ok",
            "environment": {
                "target": "armv8_sve_codex", "cpu": 80, "sve_vl": 8,
                "gcc_version": "g++ fixture", "compiler_flags": ["-O3", "-fPIC", "-shared"],
                "source_sha256": "a" * 64,
            },
            "probes": {"microkernel_l1": {"status": "ok", "runs": [], "median": 50.0}},
        }
        value.update(changes)
        return value

    def test_snapshot_requires_environment_and_raw_runs(self):
        value = self.snapshot()
        self.assertIs(probes.validate_snapshot(value), value)
        broken = self.snapshot()
        del broken["environment"]["sve_vl"]
        with self.assertRaises(ValueError):
            probes.validate_snapshot(broken)
        broken = self.snapshot()
        del broken["probes"]["microkernel_l1"]["runs"]
        with self.assertRaises(ValueError):
            probes.validate_snapshot(broken)

    def test_partial_and_unknown_are_valid_statuses(self):
        partial = self.snapshot(status="partial")
        partial["probes"]["microkernel_l1"] = {"status": "partial", "runs": [{"status": "unknown"}]}
        self.assertIs(probes.validate_snapshot(partial), partial)
        unknown = self.snapshot(status="unknown")
        unknown["probes"]["microkernel_l1"] = {"status": "unknown", "runs": []}
        self.assertIs(probes.validate_snapshot(unknown), unknown)

    def test_single_request_is_parameterized_and_fixed_integer_validated(self):
        request = {"probe": "microkernel_l1", "MR": 6, "NR_VL": 4, "unroll_k": 1, "kc": 128}
        calls = probes._probe_requests("single", request)
        call = calls["microkernel_l1"][0]
        self.assertEqual(call["function"], "cfwm_microkernel_gflops")
        self.assertEqual(call["MR"], 6)
        self.assertEqual(call["NR_VL"], 4)
        with self.assertRaises(ValueError):
            probes._probe_requests("single", {**request, "MR": 6.0})

    def test_compile_context_contains_candidate_pic_shared_flags(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        build = Path(temporary.name)
        library = build / "libhardware_world_model_probes.so"
        library.write_bytes(b"fixture")
        captured = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with patch.object(probes.subprocess, "run", side_effect=fake_run):
            result = probes._compile(build, "g++", 1.0)
        self.assertEqual(result["status"], "ok")
        for flag in ("-O3", "-march=native", "-std=c++17", "-fPIC", "-shared"):
            self.assertIn(flag, captured["command"])

    def test_compile_failure_is_unknown_and_does_not_fake_probe_values(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        with patch.object(probes, "_compile", return_value={"status": "unknown", "reason": "fixture"}), \
             patch.object(probes, "_compiler_version", return_value=("fixture", {"status": "ok"})):
            result = probes.run("all", cpu=None, build_dir=Path(temporary.name), timeout=1.0)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["probes"], {})

    def test_json_output_is_utf8_and_round_trips(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "snapshot.json"
        value = self.snapshot()
        probes._write(value, path)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), value)

    def test_world_model_compatibility_projection_keeps_cold_and_microkernel_tables(self):
        result = {
            "environment": {"sve_vl": 8},
            "probes": {
                "microkernel_l1": {"metrics": {"6x4VL_u1": {"median": 50.0}}},
                "stride_alias": {"metrics": {"MR6_16KiB": {"median": 3.0}}},
                "b_strip": {"metrics": {"16KiB_kc128": {"median": 12.0}}},
                "cold_b": {"metrics": {"N4096_kc128_3vl": {"median": 8.0}}},
            },
        }
        compat = probes._world_model_compatibility(result)
        self.assertEqual(compat["median_probes"]["svcntw"], 8)
        self.assertEqual(compat["median_probes"]["probe2_microkernel_l1_gflops"]["6x4VL_u1"], 50.0)
        self.assertEqual(compat["median_probes"]["probe4a_multirow_a_ns_per_k"]["16KiB"]["MR6"], 3.0)
        self.assertEqual(compat["median_probes"]["probe4b_bstrip_gbps"]["16KiB"]["kc128"], 12.0)
        self.assertEqual(compat["median_cold_probe"]["probe4b_cold_matrix_gbps"]["N4096"]["3vl_kc128"], 8.0)


if __name__ == "__main__":
    unittest.main()
