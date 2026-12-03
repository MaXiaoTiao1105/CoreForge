"""ARM gate regressions and two distinct, bounded repair opportunities."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.harness import gemm_preflight
from bench.workflow import role_context as roles
from bench.workflow import round_loop
import test_role_context as fixtures


class GateTests(unittest.TestCase):
    def test_actual_compiler_gate_and_isolated_failures(self):
        h = round_loop.accept.harness
        task = h.load_task(h.ROOT / 'tasks/GEMM_01.py')
        task.VARIANTS = [{'label': 'smoke', 'M': 2, 'N': 3, 'K': 4}]
        prototype = task.PROTOTYPE
        good = (h.ROOT / 'tests/fixtures/candidates/gemm_naive.c').read_text()
        cases = [('#error fail', 'compile_invalid'),
                 ('void other(void){}', 'abi_invalid'),
                 ('void gemm_f32(void){}', 'abi_invalid'),
                 (prototype + '{for(int i=0;i<M*N;i++) C[i]=0;}', 'correctness_invalid'),
                 (prototype + '{for(;;){}}', 'runtime_invalid'),
                 ('#include <signal.h>\n' + prototype + '{raise(SIGSEGV);}', 'runtime_invalid'),
                 (good, None)]
        with tempfile.TemporaryDirectory() as tmp:
            for index, (source, expected) in enumerate(cases):
                with self.subTest(expected=expected, index=index):
                    result = gemm_preflight.check(source, (task, {}, 'gcc', [], None, {}),
                                                 Path(tmp) / str(index), 0.5)
                    self.assertEqual(result['invalid_type'] if result else None, expected)
                    self.assertTrue((Path(tmp) / str(index) / 'result.json').exists())


class RepairTests(unittest.TestCase):
    setUp = fixtures.RoleContextTests.setUp
    admission = fixtures.RoleContextTests.admission
    state = fixtures.RoleContextTests.state
    def responses(self, *args, **kwargs):
        result = fixtures.RoleContextTests.responses(self, *args, **kwargs)
        result['P2'].update(algorithm_family='classical_gemm', route_id='blocked_ikj')
        return result

    def run_case(self, runtime_source):
        responses = self.responses()
        responses['P2'].pop('parameter_grid')
        responses['P2']['parameters'] = {}
        requests = []
        def call(request):
            requests.append(request)
            if request['role'] == 'Coder':
                count = sum(r['role'] == 'Coder' for r in requests)
                return {'status': 'ok', 'language': 'c', 'changes': ['fixed plan'],
                        'source': 'wrong' if count < 3 else runtime_source}
            return fixtures.fixture_response(request, responses)
        diagnostic = {'stage': 'compile', 'reason': 'bad', 'command': ['gcc']}
        with patch.object(round_loop.sweep, 'preflight_compile', side_effect=[diagnostic, None, None]):
            state = round_loop.execute(self.args, provider=roles.RoleRound(
                call, enable_preflight=True))
        self.assertEqual(sum(r['role'] == 'Coder' for r in requests), 3)
        self.assertEqual(state['round'], 1)
        event = state['history'][0]
        self.assertEqual(event['repair_counts'], {'preflight': 1, 'runtime': 1})
        repair = requests[-1]['input']
        self.assertEqual(list(repair['sources'].values()), ['wrong'])
        self.assertNotIn('failed_source', repair['errors'])
        return state

    def test_preflight_and_runtime_each_get_one_repair(self):
        state = self.run_case(self.blocked)
        self.assertTrue(all(row['outcome'] == 'confirmed_improvement'
                            for row in state['history'][0]['workloads'].values()))

    def test_runtime_repair_failure_never_calls_a_fourth_coder(self):
        state = self.run_case('wrong')
        self.assertTrue(all(row['outcome'] == 'invalid_candidate'
                            for row in state['history'][0]['workloads'].values()))
        self.assertTrue(all(row['versions']['best'] == self.start for row in state['workloads'].values()))

    def confirmation_case(self, fail_best):
        from test_accept import result
        task = self.environment[0]
        task.VARIANTS = task.VARIANTS[:1]
        label = task.VARIANTS[0]['label']
        admission = self.admission()
        admission['workloads'] = {label: admission['workloads'][label]}
        round_loop.accept.save(self.admission_dir, admission)
        responses = self.responses()
        responses['P2'].pop('parameter_grid')
        responses['P2']['parameters'] = {}
        requests = []
        def call(request):
            requests.append(request)
            value = fixtures.fixture_response(request, responses)
            if request['role'] == 'Coder' and sum(r['role'] == 'Coder' for r in requests) == 2:
                value['source'] += '\n// confirmation repaired'
            return value
        counts = {}
        def measure(task, variant, index, source, *args, **kwargs):
            text = source.read_text()
            counts[text] = counts.get(text, 0) + 1
            if ((fail_best and text == self.naive) or
                    (not fail_best and text == self.blocked and counts[text] == 2)):
                return {'failure': {'stage': 'correctness', 'reason': 'process_exit=-11'}}
            return result(variant, index, 100 if text == self.naive else 80)
        with patch.object(round_loop.sweep, 'preflight_compile', return_value=None), \
                patch.object(round_loop.accept, 'measure', side_effect=measure):
            state = round_loop.execute(self.args, provider=roles.RoleRound(call, enable_preflight=True))
        self.assertEqual(sum(r['role'] == 'Coder' for r in requests), 1 if fail_best else 2)
        self.assertEqual(state['history'][0]['repair_counts']['runtime'], 0 if fail_best else 1)
        return state, requests

    def test_confirmation_candidate_failure_gets_runtime_repair(self):
        state, requests = self.confirmation_case(False)
        self.assertEqual(requests[-1]['input']['errors']['phase'], 'confirmation')
        self.assertEqual(next(iter(state['history'][0]['workloads'].values()))['outcome'],
                         'confirmed_improvement')

    def test_confirmation_best_failure_does_not_repair_candidate(self):
        state, _ = self.confirmation_case(True)
        self.assertEqual(next(iter(state['history'][0]['workloads'].values()))['outcome'],
                         'measurement_failed')
        self.assertEqual(next(iter(state['workloads'].values()))['versions']['best'], self.start)

    def test_planner_history_excludes_correctness_and_failure_messages(self):
        state = self.state()
        state['history'] = [{'round': 1, 'strategy': self.responses()['P2'],
            'supervisor': self.responses()['Supervisor'],
            'workloads': {label: {'outcome': 'invalid_candidate'} for label in state['workloads']},
            'failure_summaries': {'secret': [('correctness', 'wrong answer')]}}]
        req = roles.build_request('P2', state, self.admission(), self.admission_dir,
                                  self.environment, decision=self.responses()['Supervisor'])
        text = json.dumps(req['input']['history'])
        for forbidden in ('invalid_candidate', 'correctness', 'wrong answer', 'failures'):
            self.assertNotIn(forbidden, text)


if __name__ == '__main__':
    unittest.main()
