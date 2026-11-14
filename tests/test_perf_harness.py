"""Bounded parser and graceful fallback tests for perf diagnostics."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import perf_harness


class PerfHarnessTests(unittest.TestCase):
    def test_parse_stat_keeps_supported_events_and_unknown_values(self):
        text = "100,cycles,cycles\n<not counted>,,instructions\n1.5,msec,task-clock\n"
        parsed = perf_harness.parse_stat(text)
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["events"]["cycles"], 100)
        self.assertIsNone(parsed["events"]["instructions"])
        self.assertEqual(parsed["events"]["task-clock"], 1.5)

    def test_missing_perf_is_explicit_unknown(self):
        with patch.object(perf_harness.shutil, "which", return_value=None):
            self.assertEqual(perf_harness.collect(["true"], timeout=0.1)["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
