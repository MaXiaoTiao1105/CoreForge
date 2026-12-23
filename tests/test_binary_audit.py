import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench.kernelbench import kernelbench_cpu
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

NEON_DISASSEMBLY = """
0000000000001000 <coreforge_kernel>:
    1000: stp d8, d9, [sp, #-64]!
    1004: ldr q1, [x0]
    1008: str q8, [sp, #16]
    100c: add x2, sp, #16
    1010: fmla v0.4s, v1.4s, v2.4s
    1014: str q0, [sp, #16]
    1018: stp q0, q1, [x29, #32]
    101c: ld1 {v2.4s-v5.4s}, [x2]
    1020: cbnz x4, 1010 <coreforge_kernel+0x10>
    1024: mov v4.16b, v0.16b
    1028: ldp d8, d9, [sp], #64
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

    def test_neon_register_branches_find_hot_loop_and_classify_stack_accesses(self):
        for branch in ("cbz x4,", "cbnz x4,", "tbz w4, #0,", "tbnz w4, #0,"):
            with self.subTest(branch=branch):
                result = self._audit(text=NEON_DISASSEMBLY.replace("cbnz x4,", branch))
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["functions"][0]["hot_loop_ranges"], [["0x1010", "0x1020"]])
                aggregate = result["aggregate"]
                self.assertEqual(aggregate["hot_loop_fmla"], 1)
                self.assertEqual([(entry["mnemonic"], entry["register"])
                                  for entry in aggregate["hot_loop_v_spills"]],
                                 [("str", "v0"), ("stp", "v0"), ("stp", "v1"),
                                  ("ld1", "v2"), ("ld1", "v3"), ("ld1", "v4"), ("ld1", "v5")])
                self.assertEqual([(entry["mnemonic"], entry["register"])
                                  for entry in aggregate["abi_v_saves"]],
                                 [("stp", "v8"), ("stp", "v9"), ("ldp", "v8"), ("ldp", "v9")])
                self.assertEqual([entry["address"] for entry in aggregate["unknown_v_stack_accesses"]],
                                 ["0x1008"])

    def test_backward_calls_and_nonbranch_mnemonics_do_not_create_hot_loops(self):
        for mnemonic in ("bl", "blr", "br", "ret", "bic", "bsl", "bfm"):
            with self.subTest(mnemonic=mnemonic):
                target = "100c <coreforge_kernel+0xc>"
                text = DISASSEMBLY.replace(f"b.ne {target}", f"{mnemonic} {target}")
                result = self._audit(text=text)
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["aggregate"]["hot_loop_fmla"], 0)
                self.assertEqual(result["aggregate"]["hot_loop_instructions"], 0)
                self.assertEqual(result["aggregate"]["hot_loop_scalar_calls"], 0)

    def test_hot_loop_instruction_mix_counts_indexed_memory_and_calls(self):
        result = self._audit(text="""
1000 <coreforge_kernel>:
    1000: bl 900 <malloc@plt>
    1004: str z8, [sp, #32]
    1008: bl 904 <sqrtf@plt>
    100c: fmla z0.s, p0/m, z1.s, z2.s
    1010: ld1w {z0.s}, p0/z, [x0, z1.s, uxtw #2]
    1014: st1w {z0.s}, p0, [x0, z1.d, lsl #2]
    1018: ld1w {z0.s}, p0/z, [x0, x1, lsl #2]
    101c: ld1rw {z0.s}, p0/z, [x0]
    1020: str z0, [sp, #16]
    1024: cbnz x4, 100c <coreforge_kernel+0xc>
    1028: str z8, [sp, #32]
    102c: bl 980 <expf@plt>
    1030: blr x8
    1034: bl 980 <expf@plt>
    1038: ld1rw {z0.s}, p0/z, [x0]
    103c: cbnz x5, 102c <coreforge_kernel+0x2c>
    1040: bl 908 <free@plt>
    1044: ldr z8, [sp, #32]
    1048: b.ne 1000 <coreforge_kernel>
    104c: ret
""")
        self.assertEqual(result["status"], "ok")
        function = result["functions"][0]
        self.assertEqual(function["hot_loop_ranges"], [["0x100c", "0x1024"], ["0x102c", "0x103c"]])
        for counts in (function, result["aggregate"]):
            self.assertEqual(counts["hot_loop_instructions"], 12)
            self.assertEqual(counts["hot_loop_gather_scatter"], 2)
            self.assertEqual(counts["hot_loop_scalar_calls"], 3)
            self.assertEqual(counts["hot_loop_call_targets"], ["expf"])
            self.assertEqual(counts["hot_loop_ld1rw"], 2)
            self.assertEqual(counts["hot_loop_fmla"], 1)
            self.assertEqual([e["address"] for e in counts["hot_loop_z_spills"]], ["0x1020"])
            self.assertEqual([e["address"] for e in counts["abi_z_saves"]], ["0x1004", "0x1044"])
            self.assertEqual([e["address"] for e in counts["unknown_z_stack_accesses"]], ["0x1028"])

    def test_runtime_calls_are_excluded_and_compute_loop_ratio_uses_fma_loop(self):
        result = self._audit(text="""
1000 <coreforge_kernel>:
    1000: bl 900 <memcpy@plt>
    1004: bl 904 <free@plt>
    1008: add x1, x1, #16
    100c: b.ne 1000 <coreforge_kernel>
    1010: fmla z0.s, p0/m, z1.s, z2.s
    1014: add x2, x2, #16
    1018: b.ne 1010 <coreforge_kernel+0x10>
    101c: ret
""")
        self.assertEqual(result["status"], "ok")
        aggregate = result["aggregate"]
        self.assertEqual(aggregate["hot_loop_scalar_calls"], 0)
        self.assertEqual(aggregate["hot_loop_call_targets"], [])
        self.assertEqual(aggregate["hot_loop_fmla"], 1)
        self.assertEqual(aggregate["hot_loop_instructions"], 7)
        self.assertEqual(aggregate["compute_loop_instructions"], 3)
        self.assertEqual(kernelbench_cpu._hot_loop_fmla_ratio(aggregate), 0.333)

    def test_innermost_ranges_deduplicate_and_keep_partially_overlapping_loops(self):
        ranges = [(4, 20), (4, 12), (4, 12), (8, 16), (24, 36), (28, 36)]
        self.assertEqual(binary_audit._innermost_ranges(ranges), [(4, 12), (8, 16), (28, 36)])

    def test_call_targets_are_unique_and_capped_across_functions(self):
        result = self._audit(text="""
1000 <coreforge_kernel>:
    1000: bl 980 <expf@plt>
    1004: bl 984 <tanhf@plt>
    1008: b.ne 1000 <coreforge_kernel>
1030 <helper>:
    1030: bl 984 <tanhf@plt>
    1034: bl 988 <logf>
    1038: bl 98c <sqrtf>
    103c: bl 990 <cosf>
    1040: bl 994 <sinf>
    1044: b.ne 1030 <helper>
""")
        self.assertEqual(result["functions"][1]["hot_loop_call_targets"], ["tanhf", "logf", "sqrtf", "cosf"])
        self.assertEqual(result["aggregate"]["hot_loop_call_targets"], ["expf", "tanhf", "logf", "sqrtf"])
        self.assertEqual(result["aggregate"]["hot_loop_scalar_calls"], 7)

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
