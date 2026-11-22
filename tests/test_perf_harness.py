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

class RegionQualityTests(unittest.TestCase):
    def record(self, value=100):
        return {'protocol':perf_harness.PROTOCOL,'status':'ok','context':{'cpu':0,'shape':[256,256,256]},
                'per_call':{'cycles':value},'quality':{'cycles':{'status':'usable'}}}

    def test_supported_scaled_and_unavailable_counters(self):
        parsed=perf_harness.parse_stat('100,,cycles,1000,100.00,,\n200,,instructions,1000,50.00,,\n<not supported>,,cache-misses,0,0.00,,\n50,,l2d_cache_refill,1000,100.00,,')
        self.assertEqual(parsed['quality']['cycles']['status'],'usable')
        self.assertEqual(parsed['quality']['instructions']['status'],'unknown')
        self.assertIsNone(parsed['events']['cache-misses'])
        self.assertEqual(parsed['quality']['l2d_cache_refill']['status'],'usable')

    def test_legacy_mismatched_and_unknown_are_not_compared(self):
        old=self.record();new=self.record(90)
        self.assertAlmostEqual(perf_harness.compare(old,new)['events']['cycles']['change_percent'],-10)
        for field,value in [('protocol','legacy'),('context',{'cpu':1}),('status','unknown')]:
            self.assertEqual(perf_harness.compare(old,{**new,field:value})['status'],'unknown')
        new['quality']['cycles']['status']='unknown'
        self.assertEqual(perf_harness.compare(old,new)['status'],'unknown')

    def test_timeout_degrades_and_raw_batches_are_not_model_input(self):
        import subprocess
        with patch.object(perf_harness.shutil,'which',return_value='/usr/bin/perf'), patch.object(perf_harness.subprocess,'run',side_effect=subprocess.TimeoutExpired('perf',1)):
            self.assertEqual(perf_harness.collect(['false'],timeout=1)['status'],'unknown')
        self.assertEqual(perf_harness.compact({'candidate':{'batches':[{'raw':1}],'per_call':{'cycles':1}}}),{'candidate':{'per_call':{'cycles':1}}})
