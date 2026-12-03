"""Offline parity checks between model constraints and actual candidate gates."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.harness import candidate_policy as policy
from bench.workflow import role_context


class CandidatePolicyContextTests(unittest.TestCase):
    def test_every_published_header_and_symbol_passes_actual_gate(self):
        contract = policy.model_contract()
        self.assertEqual(set(contract["allowed_system_headers"]), policy.HEADERS)
        self.assertEqual(set(contract["allowed_undefined_symbols"]), policy.SYMBOLS)
        for header in contract["allowed_system_headers"]:
            with self.subTest(header=header):
                policy.check_source(f"#include <{header}>\n")
        for symbol in contract["allowed_undefined_symbols"]:
            with self.subTest(symbol=symbol):
                policy.check_symbols(f" U {symbol}@GLIBC_2.17")
        for prefix in contract["allowed_cpp_runtime_symbol_prefixes"]:
            policy.check_symbols(f" U {prefix}fixture")

    def test_header_permission_does_not_allow_string_library_calls(self):
        policy.check_source("#include <cstring>\n#include <string.h>\n")
        for symbol in ("strcmp", "strncmp", "strlen", "strstr", "cblas_sgemm",
                       "Sleef_expf4_u10", "_ZGVsMxv_expf", "printf", "fixture"):
            with self.subTest(symbol=symbol), self.assertRaisesRegex(ValueError, symbol):
                policy.check_symbols(f" U {symbol}")
        policy.check_symbols(" U memcmp\n U memcpy\n U expf")
        self.assertIn("strcmp", policy.model_contract()["guidance"])

    def test_published_source_restrictions_are_enforced(self):
        for name in policy.model_contract()["forbidden_source_calls"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                policy.check_source(f"void f() {{ {name}(0); }}")
        for include in ('#include "local.h"', '#include HEADER', '#include <cblas.h>',
                        '#include_next <cmath>', '#import <cmath>'):
            with self.subTest(include=include), self.assertRaises(ValueError):
                policy.check_source(include)
        policy.check_source("// system(0);\n/* #include <cblas.h> */\n#include <cmath>")

    def test_contract_cannot_mutate_gate_or_other_requests(self):
        first = policy.model_contract()
        first["allowed_system_headers"].append("cblas.h")
        first["allowed_undefined_symbols"].append("strcmp")
        first["implementation"]["forbidden"] = "anything"
        fresh = policy.model_contract()
        self.assertNotIn("cblas.h", fresh["allowed_system_headers"])
        self.assertNotIn("strcmp", fresh["allowed_undefined_symbols"])
        self.assertEqual(fresh["implementation"], policy.POLICY)

    def test_soft_budget_never_drops_required_constraints(self):
        contract = policy.model_contract()
        request = {"input": {"candidate_constraints": contract}}
        fitted = role_context.fit_budget(request, 1)
        self.assertEqual(fitted["input"]["candidate_constraints"], contract)
        self.assertTrue(fitted["budget"]["over_reference"])
