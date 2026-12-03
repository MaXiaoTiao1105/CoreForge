"""Hardware probe boundary checks; compiler/runtime checks run on the ARM target."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hw_probe", ROOT / "scripts/hw_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeTests(unittest.TestCase):
    def test_harness_flags_match(self):
        tree = ast.parse((ROOT / "bench/harness/bench.py").read_text())
        flags = next(ast.literal_eval(n.value) for n in tree.body
                     if isinstance(n, ast.Assign) and
                     any(isinstance(t, ast.Name) and t.id == "FLAGS" for t in n.targets))
        self.assertEqual(flags, probe.FIXED_FLAGS)

    def test_missing_compiler_is_unknown(self):
        result = probe.compile_run(None, "c", "int main(void){return 0;}")
        self.assertIsNone(result["ok"])
        self.assertIn("not found", result["reason"])

    def test_command_failure_and_timeout(self):
        self.assertFalse(probe.command(["/nonexistent/coreforge-compiler"])["ok"])
        result = probe.command([sys.executable, "-c", "import time; time.sleep(1)"], timeout=.02)
        self.assertFalse(result["ok"])
        self.assertIn("timed out", result["reason"])

    def test_real_compiler_boundaries(self):
        for language, executable in (("c", "gcc"), ("c++", "g++")):
            with self.subTest(language=language):
                compiler = shutil.which(executable)
                self.assertIsNotNone(compiler, "Run this suite on the configured ARM target")
                self.assertTrue(probe.compile_run(compiler, language, "int main(void){return 0;}")["ok"])
                bad = probe.compile_run(compiler, language, "this is invalid source")
                self.assertFalse(bad["ok"])
                self.assertEqual(bad["stage"], "compile")
                self.assertTrue(bad["reason"])
                bad = probe.compile_run(compiler, language, "int main(void){return 7;}")
                self.assertFalse(bad["ok"])
                self.assertEqual(bad["stage"], "run")
                self.assertEqual(bad["returncode"], 7)

    def test_unsupported_or_unknown_isa_is_not_executed(self):
        for architecture, features in (("aarch64", []), ("aarch64", None), ("x86_64", ["sve"])):
            with self.subTest(architecture=architecture, features=features):
                with patch.object(probe, "compile_run") as compile_run:
                    result = probe.arm_isa(architecture, features, "gcc")
                    compile_run.assert_not_called()
                    self.assertIsNone(result["sve"]["vector_length_bytes"])
                    self.assertIsNone(result["sve"]["compile_run"]["ok"])
        with patch.object(probe, "compile_run", return_value={"ok": False, "reason": "compile failed"}):
            result = probe.arm_isa("aarch64", ["sve"], "gcc")
            self.assertTrue(result["sve"]["os_supported"])
            self.assertFalse(result["sve"]["compile_run"]["ok"])
            self.assertIsNone(result["sve"]["vector_length_bytes"])

    def test_role_boundaries_and_runtime_validation(self):
        profile = {"profile_id": "test-id", "target": "test-target", "system": {"architecture": "aarch64"},
                   "cpu": {"available_cpus": [2, 3], "logical_cpu_count": 8,
                           "physical_core_count": 4, "threads_per_core": "2", "numa": None, "cache_cpu": 2, "caches": None},
                   "isa": {"os_features": ["asimd"], "neon": {"os_supported": True}},
                   "toolchain": {"fixed_flags": probe.FIXED_FLAGS},
                   "alignment": {"required_bytes": None, "reason": "Unknown"},
                   "unknown": {"cpu.numa": "Unavailable"}, "reference": {"build": "large raw text"}}
        before = copy.deepcopy(profile)
        for role in probe.ROLES:
            view = probe.role_view(profile, role, threads=1, available_cpus=[2])
            self.assertEqual(view["profile_id"], "test-id")
            self.assertEqual(view["runtime"], {"threads": 1, "cpu_list": "2", "cpu_count": 1})
            self.assertNotIn("reference", view)
            self.assertNotIn("os_features", view.get("isa", {}))
            self.assertEqual("toolchain" in view, role in ("P1", "P3", "Coder"))
            self.assertEqual("memory" in view, role in ("P1", "P2", "P3"))
            self.assertEqual("alignment" in view, role == "Coder")
            self.assertIn("cpu.numa", view["unknown"])
            view["unknown"].clear()
        self.assertEqual(profile, before)
        for role, threads, cpus in (("bad", 1, [2]), ("Coder", 0, [2]), ("P4", 3, [2, 3]),
                                    ("P1", 1, []), ("P2", 1, [4]), ("P3", True, [2])):
            with self.assertRaises(ValueError):
                probe.role_view(profile, role, threads=threads, available_cpus=cpus)
        self.assertEqual(probe.format_cpu_list([0, 1, 2, 5, 8, 9]), "0-2,5,8-9")
        self.assertEqual(probe.cpu_list(probe.format_cpu_list(list(range(640)))), list(range(640)))
        json.dumps(profile)


if __name__ == "__main__":
    unittest.main()
