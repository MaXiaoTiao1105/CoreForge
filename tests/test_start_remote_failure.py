"""Regression for remote failure transport and source-bearing start repair."""
import json
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'bench'))
import kernelbench_architector as arch
import remote_harness as client
import remote_harness_worker as worker


class RemoteFailureTests(unittest.TestCase):
    def test_worker_main_serializes_unexpected_setup_failure(self):
        request = {"run_dir": "/remote/run", "evaluation_dir": "/remote/eval"}
        output = io.StringIO()
        with patch('sys.stdin', io.StringIO(json.dumps(request))), \
             patch('sys.stdout', output), \
             patch('sys.argv', ['remote_harness_worker', '--request']), \
             patch.object(worker, 'evaluate', side_effect=RuntimeError('setup exploded')):
            worker.main()
        response = json.loads(output.getvalue())
        self.assertEqual(response['status'], 'failed')
        self.assertEqual(response['error']['stage'], 'remote_harness')
        self.assertIn('setup exploded', response['error']['reason'])
        self.assertEqual(response['remote_run_dir'], '/remote/run')

    def test_worker_failure_survives_exception_scope_and_round_trips(self):
        for stage in ('compile','correctness','reference_failure','resource_blocked','evaluation_budget'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                request = dict(problem=50,source='bad',language='cpp',profile='unused',cores='0',
                    driver_cache='unused',evaluation_seconds=600,memory_limit_mib=65536,
                    timeout=60,samples=9,target_seconds=.05,slowdown_allowance=50,
                    execution_floor_seconds=.25,process_overhead_seconds=2,runs_root=tmp,
                    run_dir=tmp,evaluation_dir=str(Path(tmp)/'harness'))
                def fail(*args, **kwargs):
                    exc = RuntimeError('diagnostic')
                    exc.stage = stage
                    raise exc
                with patch.object(worker.kernelbench_cpu,'profile',return_value={}), \
                     patch.object(worker,'driver_for',return_value=Path('unused')), \
                     patch.object(worker.kernelbench_cpu,'execute',side_effect=fail):
                    response = json.loads(json.dumps(worker.evaluate(request)))
                self.assertEqual(response['error']['stage'],stage)
                base = Path(tmp)/'client'; (base/'start').mkdir(parents=True)
                with self.assertRaises(client.RemoteHarnessError) as raised:
                    client.RemoteHarness(remote_root=tmp)._write_start(base,'bad','cpp',response)
                self.assertEqual(raised.exception.stage,stage)
                self.assertFalse((base/'start/frozen.json').exists())
                self.assertEqual(arch._repairable_start_failure(arch._failure(raised.exception)),
                                 stage in ('compile','correctness'))

    def test_budget_never_weakens_explicit_larger_limit(self):
        budget = arch.recommended_start_budget({'resources':{'single_case_tensor_payload_bytes':0}},1200,180)
        self.assertEqual(budget['total_seconds'],1200)
        self.assertEqual(budget['command_seconds'],180)


class StartAttemptJournalTests(unittest.TestCase):
    def exercise_failure(self, provider_failure=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls=[]
            value=dict(status='propose',task='KERNELBENCH_L1_050',language='cpp',
                algorithm=dict(family='conv',route_id='custom',reason='fixture',applicability='fixture'),
                source='fixture source',workspace_bytes=0,reason='fixture')
            def provider(request):
                calls.append(request)
                if provider_failure:
                    raise RuntimeError('provider unavailable')
                return value
            def reserve(directory,name):
                task=Path(directory)/name;task.mkdir(parents=True,exist_ok=True)
                out=task/f'run_{len(list(task.iterdir()))+1:02d}';out.mkdir();return out
            def fail(problem,args,reserve,source,language):
                base=reserve(root/'runs','KERNELBENCH_L1_050')
                (base/'start').mkdir()
                error=RuntimeError('compile failure');error.stage='compile';raise error
            args=SimpleNamespace(evaluation_seconds=300,timeout=60,memory_limit_mib=65536,
                                 cores='0',runs_root=root/'runs')
            env=(None,{},None,[],None,{})
            with patch.object(arch,'_hardware',return_value={}), self.assertRaises(RuntimeError):
                arch.construct(50,env,provider,args,reserve,evaluator=SimpleNamespace(start=fail))
            self.assertEqual(len(calls),1 if provider_failure else 2)
            journal=next((root/'runs/KERNELBENCH_L1_050').glob('run_*/architector_attempts'))
            self.assertEqual(len(json.loads((journal/'state.json').read_text())),len(calls))
            self.assertFalse(list(root.rglob('frozen.json')))
            if not provider_failure:
                self.assertTrue((journal/'attempt_02/response.json').is_file())
                self.assertEqual(json.loads((journal/'attempt_02/request.json').read_text())
                                 ['input']['start_repair']['failed_source'],'fixture source')

    def test_two_failures_stop_without_freezing_or_losing_responses(self):
        self.exercise_failure()

    def test_provider_failure_still_saves_request_and_failure(self):
        self.exercise_failure(provider_failure=True)
