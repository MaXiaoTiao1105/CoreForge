"""Regression for remote failure transport and source-bearing start repair."""
import json
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kernelbench import kernelbench_architector as arch
from bench.kernelbench import remote_harness as client
from bench import remote_harness_worker as worker
from bench.kernelbench import kernelbench_workflow as workflow


class RemoteFailureTests(unittest.TestCase):
    def test_midrun_remote_setup_failure_stops_instead_of_becoming_an_invalid_kernel(self):
        for result in ({'status': 'failed', 'failure': {'stage': 'remote_harness', 'reason': 'profile missing'}},
                       {'status': 'failed', 'failure': {'stage': 'driver_failure', 'reason': 'driver changed'}}):
            evaluator = SimpleNamespace(evaluate=lambda *args, **kwargs: result)
            with self.assertRaisesRegex(worker.kernelbench_cpu.harness.StageError, result['failure']['reason']):
                workflow._evaluate_candidate(36, None, None, evaluator, 'source', 'cpp', 1, None, None)

    def test_workflow_rejects_unready_evaluator_before_any_paid_call(self):
        args = SimpleNamespace(remote_harness=True, hw_profile=Path('unused'), cores='0',
            remote_evaluator=client.RemoteHarness(remote_root='/remote/source'))
        with patch.object(workflow.architector, 'remote_environment', return_value=()), \
             patch.object(args.remote_evaluator, 'preflight',
                          side_effect=client.RemoteHarnessError('missing profile')) as check, \
             patch.object(workflow.architector, 'construct') as construct:
            with self.assertRaisesRegex(client.RemoteHarnessError, 'missing profile'):
                workflow.run(36, args, lambda request: self.fail('paid call'), None)
        check.assert_called_once_with(36, args)
        construct.assert_not_called()

    def test_preflight_checks_local_profile_contract_and_existing_driver_without_building(self):
        contract = worker.tasks.contract(36)
        request = dict(problem=36, profile='unused', cores='0', driver_cache='/unused',
                       expected_profile_id='measured', expected_contract=contract)
        with patch.object(worker.kernelbench_cpu, 'profile',
                          return_value={'profile_id': 'measured'}), \
             patch.object(worker.kernelbench_cpu, 'verify_driver',
                          return_value={'binary_sha256': 'driver'}) as verify, \
             patch.object(worker.shutil, 'disk_usage',
                          return_value=SimpleNamespace(free=10**15)), \
             patch.object(worker, 'driver_for') as build:
            response = worker.preflight(request)
            self.assertEqual(response['paid_calls'], 0)
            verify.assert_called_once()
            build.assert_not_called()
            request['expected_profile_id'] = 'wrong-host-profile'
            with self.assertRaisesRegex(ValueError, 'profile IDs differ'):
                worker.preflight(request)
            request['expected_profile_id'] = 'measured'
            request['expected_contract'] = dict(contract, model_constructor_bound_arguments={})
            with self.assertRaisesRegex(ValueError, 'contracts differ'):
                worker.preflight(request)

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

    def test_batch_worker_cleans_only_intermediate_profile_output_after_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            past_output = root / 'output.bin'
            past_output.write_bytes(b'past')
            request = dict(problem=50, source='source', language='cpp', profile='unused', cores='0',
                driver_cache='unused', evaluation_seconds=600, memory_limit_mib=65536, timeout=60,
                samples=3, target_seconds=.05, slowdown_allowance=50, execution_floor_seconds=.25,
                process_overhead_seconds=2, runs_root=tmp, run_dir=tmp,
                evaluation_dir=str(root / 'harness'), clean_outputs=True)

            def execute(args, hardware, reserve, **kwargs):
                base = reserve(args.runs_root, 'fixture')
                profile = base / 'start/perf_candidate'
                profile.mkdir(parents=True)
                (profile / 'output.bin').write_bytes(b'intermediate')
                (profile / 'counters.json').write_text('{}')
                (base / 'results.json').write_text('{"status":"passed"}')
                return base

            with patch.object(worker.kernelbench_cpu,'profile',return_value={}), \
                 patch.object(worker,'driver_for',return_value=Path('unused')), \
                 patch.object(worker.kernelbench_cpu,'execute',side_effect=execute):
                response = worker.evaluate(request)
            profile = root / 'harness/start/perf_candidate'
            self.assertEqual(response['results'], {'status': 'passed'})
            self.assertFalse((profile / 'output.bin').exists())
            self.assertTrue((profile / 'counters.json').is_file())
            self.assertEqual(past_output.read_bytes(), b'past')


class StartAttemptJournalTests(unittest.TestCase):
    def test_response_failure_shares_one_repair_budget_and_keeps_raw_evidence(self):
        valid=dict(status='propose',task='KERNELBENCH_L1_050',language='cpp',
            algorithm=dict(family='conv',route_id='custom',reason='fixture',applicability='fixture'),
            source='fixture source',workspace_bytes=0,reason='fixture')
        malformed=[{**valid,'task':'KERNELBENCH_L1_050: explanation'},'{not JSON}',
                   {**valid,'source':None}]
        for bad in malformed:
            for second_failure in (None,'response','compile'):
                with self.subTest(bad=bad,second_failure=second_failure), tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp);calls=[];evaluations=[]
                    def provider(request):
                        calls.append(request)
                        return bad if len(calls)==1 or second_failure=='response' else valid
                    def reserve(directory,name):
                        out=Path(directory)/name/f'run_{len(list(root.glob("runs/*/run_*")))+1:02d}'
                        out.mkdir(parents=True);return out
                    def evaluate(problem,args,reserve_run,source,language):
                        evaluations.append(source)
                        if second_failure=='compile':raise arch.harness.StageError('compile','fixture failure')
                        base=reserve_run(root/'runs','KERNELBENCH_L1_050')
                        (base/'start/candidate').mkdir(parents=True)
                        (base/'start/candidate/candidate.cpp').write_text(source)
                        (base/'admission').mkdir();(base/'admission/state.json').write_text('{}')
                        return base
                    args=SimpleNamespace(evaluation_seconds=300,timeout=60,memory_limit_mib=65536,
                        cores='0',runs_root=root/'runs')
                    with patch.object(arch,'_hardware',return_value={}):
                        if second_failure:
                            with self.assertRaises(arch.harness.StageError):
                                arch.construct(50,(None,{},None,[],None,{}),provider,args,reserve,
                                    evaluator=SimpleNamespace(start=evaluate))
                        else:
                            base=arch.construct(50,(None,{},None,[],None,{}),provider,args,reserve,
                                evaluator=SimpleNamespace(start=evaluate))
                            self.assertEqual(json.loads((base/'start/construction.json').read_text())['task'],valid['task'])
                    self.assertEqual(len(calls),2)
                    self.assertEqual(evaluations,[] if second_failure=='response' else [valid['source']])
                    repair=calls[1]['input']['start_repair']
                    self.assertEqual(repair['failure']['stage'],'response')
                    self.assertEqual(repair['failed_response'],bad)
                    journal=next(root.glob('runs/*/run_*/architector_attempts'))
                    self.assertEqual(json.loads((journal/'attempt_01/response.json').read_text())['output'],bad)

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
