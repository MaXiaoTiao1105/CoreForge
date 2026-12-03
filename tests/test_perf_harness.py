"""Bounded parser and graceful fallback tests for perf diagnostics."""
import sys
import os
import signal
import tempfile
import time
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.harness import perf_harness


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
        with patch.object(perf_harness.shutil,'which',return_value='/usr/bin/perf'), patch.object(perf_harness.subprocess,'Popen',side_effect=subprocess.TimeoutExpired('perf',1)):
            self.assertEqual(perf_harness.collect(['false'],timeout=1)['status'],'unknown')
        self.assertEqual(perf_harness.compact({'candidate':{'batches':[{'raw':1}],'per_call':{'cycles':1}}}),{'candidate':{'per_call':{'cycles':1}}})

    @unittest.skipUnless(os.name == 'posix', 'perf process groups require POSIX')
    def test_timeout_stops_operator_child_and_preserves_other_processes(self):
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            heartbeat = root / 'heartbeat'
            child_pid = root / 'child.pid'
            fake_perf = root / 'perf'
            child_code = (
                "import os,time;from pathlib import Path;"
                "Path(os.environ['TEST_CHILD_PID']).write_text(str(os.getpid()));"
                "p=Path(os.environ['TEST_HEARTBEAT']);"
                "exec('while True:\\n p.write_text(str(time.monotonic_ns()))\\n time.sleep(.02)')"
            )
            fake_perf.write_text(
                f'#!{sys.executable}\nimport subprocess,sys\n'
                f'subprocess.Popen([sys.executable,"-c",{child_code!r}]).wait()\n'
            )
            fake_perf.chmod(0o755)
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'])
            try:
                with patch.object(perf_harness.shutil, 'which', return_value=str(fake_perf)):
                    result = perf_harness.collect(['unused'], timeout=.8, env={
                        'TEST_CHILD_PID': str(child_pid), 'TEST_HEARTBEAT': str(heartbeat)})
                self.assertEqual(result['status'], 'unknown')
                self.assertIn('TimeoutExpired', result['reason'])
                self.assertTrue(child_pid.exists(), 'operator child must actually start')
                first = heartbeat.read_text()
                time.sleep(.15)
                self.assertEqual(first, heartbeat.read_text(), 'timed-out child kept running')
                self.assertIsNone(unrelated.poll(), 'unrelated process was terminated')
            finally:
                unrelated.kill()
                unrelated.wait()
                if child_pid.exists():
                    try:
                        os.kill(int(child_pid.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    @unittest.skipUnless(os.name == 'posix', 'perf process groups require POSIX')
    def test_successful_collection_keeps_three_batches_and_per_call_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fake_perf = root / 'perf'
            invocations = root / 'invocations'
            fake_perf.write_text(
                f'#!{sys.executable}\nimport os,sys\n'
                'with open(os.environ["TEST_INVOCATIONS"],"a") as f: f.write("batch\\n")\n'
                'print("PERF_REGION iterations=8 warmups=3")\n'
                'print("800,,cycles,1000,100.00,,\\n1600,,instructions,1000,100.00,,",file=sys.stderr)\n'
            )
            fake_perf.chmod(0o755)
            with patch.object(perf_harness.shutil, 'which', return_value=str(fake_perf)):
                result = perf_harness.collect(['unused'], timeout=1,
                    env={'TEST_INVOCATIONS': str(invocations)},
                    context={'task': 'test', 'cpu': 0}, source_sha256='frozen-source')
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(invocations.read_text().splitlines(), ['batch'] * 3)
            self.assertEqual(result['per_call']['cycles'], 100)
            self.assertEqual(result['per_call']['instructions'], 200)
            self.assertEqual(result['ipc_ratio_of_medians'], 2)
            self.assertEqual(result['context'], {'task': 'test', 'cpu': 0})
            self.assertEqual(result['source_sha256'], 'frozen-source')


if __name__ == "__main__":
    unittest.main()
