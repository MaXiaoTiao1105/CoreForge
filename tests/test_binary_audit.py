import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench.workflow import binary_audit


DISASSEMBLY = """
0000000000001000 <coreforge_kernel>:
    1000: stp x29, x30, [sp, #-64]!
    1004: str z8, [sp, #32]
    1008: str p4, [sp, #48]
    100c: fmla z0.s, p0/m, z1.s, z2.s
    1010: ld1rw z3.s, p0/z, [x0]
    1014: dup z4.s, w1
    1018: str z0, [sp, #16]
    101c: str p0, [sp, #56]
    1020: b.ne 100c <coreforge_kernel+0xc>
    1024: ldr z8, [sp, #32]
    1028: ldr p4, [sp, #48]
    102c: ret
"""


class BinaryAuditTests(unittest.TestCase):
    def _audit(self, *, objdump_available=True, text=DISASSEMBLY):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        binary = Path(temporary.name) / "candidate.so"
        binary.write_bytes(b"synthetic shared object")

        def fake_run(command, **kwargs):
            if command[1:] == ["--version"]:
                return type("Completed", (), {"returncode": 0, "stdout": "GNU objdump fixture\n", "stderr": ""})()
            return type("Completed", (), {"returncode": 0, "stdout": text, "stderr": ""})()

        with patch.object(binary_audit.shutil, "which", return_value="/usr/bin/objdump" if objdump_available else None), \
             patch.object(binary_audit.subprocess, "run", side_effect=fake_run):
            return binary_audit.inspect_binary(binary, output_dir=Path(temporary.name) / "audit", timeout=1.0)

    def test_hot_loop_and_abi_saves_are_separate_and_z_p_are_not_mixed(self):
        result = self._audit()
        self.assertEqual(result["status"], "ok")
        aggregate = result["aggregate"]
        self.assertEqual(len(aggregate["hot_loop_z_spills"]), 1)
        self.assertEqual(len(aggregate["hot_loop_p_spills"]), 1)
        self.assertEqual(len(aggregate["abi_z_saves"]), 2)
        self.assertEqual(len(aggregate["abi_p_saves"]), 2)
        self.assertEqual(aggregate["hot_loop_fmla"], 1)
        self.assertEqual(aggregate["hot_loop_ld1rw"], 1)
        self.assertEqual(aggregate["hot_loop_dup"], 1)
        self.assertTrue(result["raw_assembly_path"])
        self.assertTrue(Path(result["raw_assembly_path"]).is_file())

    def test_missing_objdump_degrades_to_unknown(self):
        result = self._audit(objdump_available=False)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "objdump_unavailable")
        self.assertEqual(result["aggregate"], {})

    def test_unlocalized_loop_degrades_to_partial_without_spill_claim(self):
        text = DISASSEMBLY.replace("b.ne 100c <coreforge_kernel+0xc>", "ret")
        result = self._audit(text=text)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["reason"], "hot_loop_not_located")
        self.assertEqual(result["aggregate"]["hot_loop_z_spills"], [])

    def test_stack_pointer_alias_inside_hot_loop_is_classified_as_spill(self):
        text = DISASSEMBLY.replace(
            "1018: str z0, [sp, #16]",
            "1018: add x2, sp, #256\n    101c: str z0, [x2, #16]",
        ).replace("1020: b.ne 100c <coreforge_kernel+0xc>",
                   "1024: b.ne 100c <coreforge_kernel+0xc>")
        result = self._audit(text=text)
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(len(result["aggregate"]["hot_loop_z_spills"]), 1)

    def test_parser_rejects_no_functions_as_unknown(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        binary = Path(temporary.name) / "candidate.so"
        binary.write_bytes(b"x")
        with patch.object(binary_audit.shutil, "which", return_value="/usr/bin/objdump"), \
             patch.object(binary_audit.subprocess, "run", side_effect=[
                 type("Completed", (), {"returncode": 0, "stdout": "GNU objdump fixture\n", "stderr": ""})(),
                 type("Completed", (), {"returncode": 0, "stdout": "not disassembly\n", "stderr": ""})(),
             ]):
            result = binary_audit.inspect_binary(binary)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "no_disassemblable_functions")

    def test_saved_record_is_json(self):
        result = self._audit()
        temporary_path = Path(result["raw_assembly_path"]).parent / "audit.json"
        binary_audit.save_audit(result, temporary_path)
        loaded = json.loads(temporary_path.read_text())
        self.assertEqual(loaded["binary_sha256"], result["binary_sha256"])


if __name__ == "__main__":
    unittest.main()
