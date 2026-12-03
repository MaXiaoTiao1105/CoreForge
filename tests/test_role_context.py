"""Reviewed R1-R9 cases: actual state/scan/admission, controlled timing only."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workflow import role_context as roles
from bench.workflow import round_loop
import test_round_loop as fixtures
from test_accept import TASK, FLAGS, result


def fixture_response(request, responses):
    """Adapt historical combined decision fixtures to explicit stage outputs."""
    value = deepcopy(responses[request['role']])
    as_text = isinstance(value, str)
    if as_text:
        value = json.loads(value)
    if request['role'] == 'Supervisor':
        if request['input'].get('stage') == 'after_route':
            value = {key: value[key] for key in ('planner', 'focus', 'diagnosis', 'evidence')}
            return roles.dumps(value) if as_text else value
        if request['input'].get('route_selection_required') or value['action'] == 'switch':
            value.update(route_id=None, planner=None, focus=None)
    return roles.dumps(value) if as_text else value


class FixtureMock:
    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.calls = []

    def __call__(self, request):
        self.calls.append(request['role'])
        return fixture_response(request, self.responses)


class RoleContextTests(unittest.TestCase):
    saved = fixtures.RoundLoopTests.saved
    execute = fixtures.RoundLoopTests.execute

    def setUp(self):
        fixtures.RoundLoopTests.setUp(self)
        self.naive = (ROOT / 'tests/fixtures/candidates/gemm_naive.c').read_text()
        self.blocked = (ROOT / 'tests/fixtures/candidates/gemm_blocked.c').read_text()
        profile = {'profile_id': 'test', 'target': 'armv8_sve_codex',
            'system': {'architecture': 'aarch64'},
            'cpu': {'available_cpus': [0], 'logical_cpu_count': 4, 'physical_core_count': 4,
                    'threads_per_core': '1', 'numa': None, 'cache_cpu': 0, 'caches': None},
            'isa': {'neon': {'os_supported': True}, 'sve': {'os_supported': None}, 'os_features': []},
            'toolchain': {'fixed_flags': FLAGS, 'c': {'path': 'gcc', 'compile_run': {'ok': True}}},
            'alignment': {'required_bytes': None}, 'unknown': {'cpu.numa': 'not measured'}}
        # Use the real GEMM task for its ABI/shape metadata.
        task = round_loop.accept.harness.load_task(ROOT / 'tasks/GEMM_01.py')
        self.environment = (task, {'profile': profile}, 'gcc', FLAGS, None, self.context)
        start = self.root / 'naive.c'
        start.write_text(self.naive)
        self.start = round_loop.accept.digest(start)
        admission = round_loop.accept.admit({'context': self.context, 'workloads': {}, 'versions': {}, 'history': []},
            {}, {v['label']: result(v, i) for i, v in enumerate(TASK.VARIANTS)}, start,
            self.admission_dir, TASK, lambda cid, v, i: result(v, i))
        round_loop.accept.save(self.admission_dir, admission)
        def measure(task, variant, index, source, *args, **kwargs):
            text = source.read_text()
            self.measurements.append(text)
            if '#error' in text:
                return {'failure': {'stage': 'compile', 'reason': 'fixture compile failure'}}
            if text == 'wrong':
                return {'failure': {'stage': 'correctness', 'reason': 'fixture wrong numbers'}}
            return result(variant, index, 100 if text == self.naive else 80)
        mock = patch.object(round_loop.accept, 'measure', side_effect=measure)
        mock.start()
        self.addCleanup(mock.stop)
        self.args.round_budget = 8

    def admission(self):
        return json.loads((self.admission_dir / 'state.json').read_text())

    def state(self):
        return round_loop.route_state.initialize(self.admission(), round_budget=8)

    def responses(self, role='P2', decline=False):
        row = fixtures.spec(route='blocked_ikj', parent='best', decline=decline)
        row['strategy']['planner'] = role
        row['strategy']['parameter_grid'] = {'CF_BLOCK_N': [32, 128]} if not decline else None
        if decline:
            row['strategy'].pop('parameter_grid')
        return {'Supervisor': {**row['supervisor'], 'planner': role,
            'diagnosis': 'compare measured loop changes', 'evidence': [{'fact': 'remaining_rounds', 'value': 8}]},
            role: row['strategy'],
            'P3': {'task': 'GEMM_01', 'family': 'classical_gemm', 'route_id': 'blocked_ikj',
                   'reason': 'contiguous B/C', 'applicability': 'row-major FP32', 'cross_row_reason': None},
            'Coder': {'status': 'ok', 'language': 'c', 'source': self.blocked, 'changes': ['blocked N']}}

    def run_roles(self, responses):
        call = FixtureMock(responses)
        state = round_loop.execute(self.args, provider=roles.RoleRound(call, single_candidate=False))
        return state, call

    def test_coder_gets_one_compile_feedback_repair(self):
        responses = self.responses()
        bad = self.blocked + "\n#error intentional preflight failure\n"
        requests = []
        def call(request):
            requests.append(request)
            if request['role'] == 'Coder':
                return {'status': 'ok', 'language': 'c',
                        'source': bad if sum(r['role'] == 'Coder' for r in requests) == 1 else self.blocked,
                        'changes': ['repair compiler error']}
            return fixture_response(request, responses)
        with patch.object(round_loop.sweep, 'preflight_compile', side_effect=[
                {'status': 'failed', 'stage': 'compile', 'command': ['gcc', 'candidate.c'],
                 'reason': 'svmla_f32: incompatible types'}, None]):
            state = round_loop.execute(self.args, provider=roles.RoleRound(call, enable_preflight=True, single_candidate=False))
        self.assertEqual(state['round'], 1)
        self.assertEqual([r['role'] for r in requests], ['Supervisor', 'P3', 'Supervisor', 'P2', 'Coder', 'Coder'])
        repair = requests[-1]['input']['errors']
        self.assertEqual(repair['stage'], 'compile')
        for request in requests:
            if request['role'] == 'Coder':
                self.assertEqual(request['input']['candidate_constraints'],
                                 round_loop.accept.harness.candidate_policy.model_contract())
        self.assertNotIn('failed_source', repair)
        self.assertEqual(list(requests[-1]['input']['sources'].values()), [bad])
        self.assertEqual(repair['source_sha256'], round_loop.sweep.sha256(bad))
        self.assertIn('svmla_f32', repair['reason'])
        self.assertEqual((self.args.run_dir / 'round_01').exists(), True)

    def test_coder_repair_failure_declines_without_third_call(self):
        responses = self.responses()
        requests = []
        def call(request):
            requests.append(request)
            if request['role'] == 'Coder':
                return deepcopy(responses['Coder'])
            return fixture_response(request, responses)
        diagnostic = {'status': 'failed', 'stage': 'compile', 'command': ['gcc'],
                      'reason': 'compiler rejected intrinsic'}
        with patch.object(round_loop.sweep, 'preflight_compile', side_effect=[diagnostic, diagnostic]):
            state = round_loop.execute(self.args, provider=roles.RoleRound(call, enable_preflight=True, single_candidate=False))
        self.assertEqual(state['round'], 1)
        self.assertEqual([r['role'] for r in requests], ['Supervisor', 'P3', 'Supervisor', 'P2', 'Coder', 'Coder'])
        self.assertEqual(state['history'][0]['workloads'][TASK.VARIANTS[0]['label']]['outcome'], 'invalid_candidate')
        self.assertEqual(state['history'][0]['invalid_types'], ['compile_invalid'])
        self.assertEqual(self.measurements, [])

    def request(self, role, **kwargs):
        decision = self.responses()['Supervisor']
        if role in ('P1', 'P2', 'P3'):
            decision['planner'] = role
        if role == 'P3': decision['route_selection_required'] = True
        return roles.build_request(role, kwargs.pop('state', self.state()), self.admission(),
            self.admission_dir, self.environment, decision=decision,
            card=round_loop.sweep.CARD.validate_python(self.responses()['P2']), single_candidate=False, **kwargs)

    def test_r1_role_prompts_schemas_and_code_isolation(self):
        for role in roles.BUDGETS:
            request = self.request(role)
            self.assertEqual(request['system'], roles.prompt(role))
            self.assertEqual('sources' in request['input'], role == 'Coder')
            self.assertEqual('candidate_constraints' in request['input'], role == 'Coder')
            if role == 'Coder':
                self.assertEqual(request['input']['candidate_constraints'],
                                 round_loop.accept.harness.candidate_policy.model_contract())
            self.assertNotIn('candidate_ns', json.dumps(request['input'].get('history', {})))
            self.assertNotIn('candidate_ns"', json.dumps(request['input'].get('workloads', {})))
            self.assertNotIn(self.naive, roles.dumps(request) if role != 'Coder' else '')
            if role != 'Coder':
                self.assertNotIn('source', request['output_schema'].get('properties', {}))
        p1 = self.request('P1')['input']['code'][self.start]
        self.assertEqual(len(p1['loop_headers']), 3)
        self.assertIn('acc +=', roles.dumps(p1['local_context']))
        p2 = self.request('P2')['input']['code'][self.start]
        self.assertTrue(any('B[' in a for a in p2['array_accesses']))
        self.assertNotIn('inner_fragments', self.request('Supervisor')['input'])
        self.assertEqual(roles.code_view('this is not C', 'P3')['status'], 'unknown')
        with self.assertRaises(ValueError):
            self.request('P4')
        with self.assertRaisesRegex(ValueError, 'selected Planner'):
            roles.build_request('P1', self.state(), self.admission(), self.admission_dir,
                                self.environment, decision=self.responses()['Supervisor'])

    def test_r2_different_workload_parents_are_deduplicated_without_losing_sources(self):
        admission = self.admission()
        source = self.root / 'other.c'
        source.write_text(self.blocked)
        cid = round_loop.accept.digest(source)
        saved = self.admission_dir / 'candidates' / f'{cid}.c'
        saved.write_text(self.blocked)
        admission['versions'][cid] = {'sha256': cid, 'source': f'candidates/{cid}.c'}
        label = TASK.VARIANTS[1]['label']
        admission['workloads'][label]['best'] = cid
        round_loop.accept.save(self.admission_dir, admission)
        request = self.request('Coder')['input']
        self.assertEqual(set(request['sources']), {self.start, cid})
        self.assertEqual(request['sources'][self.start], self.naive)
        self.assertEqual(request['sources'][cid], self.blocked)
        self.assertEqual(request['parent_versions'][label], cid)
        saved.write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'source snapshot'):
            self.request('Coder')

    def test_r3_history_recent_cards_older_aggregation_and_no_mutation(self):
        state = self.state()
        card = self.responses()['P2']
        card['risks'] = ['raw diagnostic ' * 1000]
        state['history'] = [{'round': n, 'supervisor': self.responses()['Supervisor'], 'strategy': deepcopy(card),
            'workloads': {v['label']: {'outcome': 'invalid_candidate'} for v in TASK.VARIANTS}} for n in range(1, 11)]
        before = deepcopy(state)
        request = self.request('P2', state=state, budget=2000)
        history = request['input']['history']
        self.assertEqual(len(history['recent']), 3)
        self.assertEqual(history['older'][0]['count'], 7)
        self.assertEqual(history['older'][0]['rounds'], list(range(1, 8)))
        self.assertNotIn('raw diagnostic', roles.dumps(request))
        self.assertIn('invalid_candidate', roles.dumps(history))
        self.assertEqual(state, before)

    def test_older_history_groups_have_a_hard_bound(self):
        state = self.state()
        base = self.responses()['P2']
        state['history'] = []
        for number in range(1, 21):
            card = deepcopy(base)
            card['changes'] = [f'unique change {number}']
            state['history'].append({'round': number, 'supervisor': self.responses()['Supervisor'],
                'strategy': card,
                'workloads': {label: {'outcome': 'not_faster'} for label in state['workloads']}})
        request = self.request('P2', state=state)
        self.assertEqual(len(request['input']['history']['recent']), 3)
        self.assertLessEqual(len(request['input']['history']['older']), roles.MAX_OLDER_HISTORY)
        self.assertEqual(request['input']['history']['older'][0]['summary'],
                         'older history groups omitted after bounded compression')

    def test_r4_budget_keeps_required_source_semantics_and_state(self):
        request = self.request('Coder', budget=1)
        self.assertTrue(request['budget']['over_reference'])
        self.assertIsNone(request['budget']['provider_input_tokens'])
        self.assertEqual(request['input']['sources'][self.start], self.naive)
        self.assertEqual(request['input']['task']['tolerance'], self.environment[0].TOLERANCE)
        self.assertIn('must_switch_route', request['input']['workloads'][TASK.VARIANTS[0]['label']])
        self.assertIsNotNone(request['budget']['reason'])
        with self.assertRaises(ValueError):
            self.request('Coder', budget=0)

    def test_r2_resume_coder_gets_new_best_full_source_and_real_measurements(self):
        state, _ = self.run_roles(self.responses())
        responses = self.responses()
        responses['Supervisor']['evidence'][0]['value'] = 7
        state, _ = self.run_roles(responses)
        trace = self.args.run_dir / state['history'][-1]['role_requests']
        request = json.loads((trace / 'Coder.request.json').read_text())['input']
        for label, cid in request['parent_versions'].items():
            self.assertNotEqual(cid, self.start)
            self.assertEqual(cid, state['history'][0]['versions_after'][label]['best'])
            self.assertEqual(request['sources'][cid],
                (self.admission_dir / 'candidates' / f'{cid}.c').read_text())
        measurements = request['history']['recent'][0]['measurements']
        self.assertEqual(measurements[TASK.VARIANTS[0]['label']][0]['candidate_ns'], 80)
        self.assertNotIn('candidate_runtime', roles.dumps(request))

    def test_r5_invalid_contracts_and_evidence_do_not_mutate_authority(self):
        cases = []
        for key, value in [('action', 'invalid'), ('extra', 'unexpected'),
                           ('evidence', [{'fact': 'made_up', 'value': 100}]),
                           ('evidence', [{'fact': 'remaining_rounds', 'value': 7}])]:
            responses = self.responses()
            responses['Supervisor'][key] = value
            cases.append(responses)
        responses = self.responses()
        responses['P2']['parent'] = 'start'
        cases.append(responses)
        responses = self.responses()
        responses['Coder']['language'] = 'c++'
        cases.append(responses)
        responses = self.responses()
        responses['Coder']['parameter_grid'] = {}
        cases.append(responses)
        responses = self.responses()
        responses['Coder']['source'] = self.naive  # Missing CF_BLOCK_N is rejected before compilation.
        cases.append(responses)
        before = (self.admission_dir / 'state.json').read_bytes()
        for responses in cases:
            with self.subTest(responses=responses):
                with self.assertRaises(ValueError):
                    self.run_roles(responses)
                self.assertEqual((self.admission_dir / 'state.json').read_bytes(), before)
                self.assertFalse((self.args.run_dir / 'state.json').exists())
                self.assertFalse((self.args.run_dir / 'round_01').exists())
        self.assertEqual(self.measurements, [])
        self.assertEqual(len(list(self.args.run_dir.glob('requests_round_01/attempt_*/status.json'))), len(cases))

    def test_r6_decline_and_blocked_skip_coder_or_measurement(self):
        for blocked in (False, True):
            self.args.run_dir = self.root / f'decline_{blocked}'
            responses = self.responses(decline=not blocked)
            if blocked:
                responses['Coder'] = {'status': 'blocked', 'reason': 'requires unsupported ISA'}
            state, call = self.run_roles(responses)
            self.assertEqual(call.calls, ['Supervisor', 'P3', 'Supervisor', 'P2'] + (['Coder'] if blocked else []))
            self.assertEqual(state['round'], 1)
            self.assertTrue(all(w['versions']['best'] == self.start for w in state['workloads'].values()))
            self.assertTrue(all(w['no_improvement_streak'] == 1 for w in state['workloads'].values()))
        self.assertEqual(self.measurements, [])

    def test_r7_real_scan_admission_and_parent_refresh_with_all_planner_choices(self):
        for role in ('P1', 'P2'):
            self.args.run_dir = self.root / role
            # Separate runs must not externally modify a previous run's admission.
            state, call = self.run_roles(self.responses(role))
            self.assertEqual(call.calls, ['Supervisor', 'P3', 'Supervisor', role, 'Coder'])
            self.assertEqual(state['round'], 1)
            event = state['history'][0]
            self.assertTrue((self.args.run_dir / event['role_requests'] / 'Coder.request.json').is_file())
            for label in state['workloads']:
                self.assertEqual(state['workloads'][label]['versions'],
                    round_loop.route_state._versions(self.admission()['workloads'][label], label))
        response = self.responses('P2', decline=True)
        response['Supervisor']['evidence'][0]['value'] = 7
        state, call = self.run_roles(response)
        self.assertEqual(state['round'], 2)
        request = json.loads((self.args.run_dir / state['history'][-1]['role_requests'] / 'Supervisor.request.json').read_text())
        self.assertEqual(request['input']['facts']['remaining_rounds'], 7)
        for label, row in request['input']['workloads'].items():
            self.assertEqual(row['versions']['best'], self.admission()['workloads'][label]['best'])

    def test_r8_candidate_failures_count_and_forced_switch_checked_before_planner(self):
        for source in ('#error failure\n', 'wrong'):
            responses = self.responses()
            responses['P2']['parameter_grid'] = {}
            responses['Coder']['source'] = source
            responses['Supervisor']['evidence'][0]['value'] = 8 if not (self.args.run_dir / 'state.json').exists() else 7
            self.run_roles(responses)
        before = self.saved()
        self.assertTrue(before['history'][-1]['failure_summaries'][TASK.VARIANTS[0]['label']])
        response = self.responses(decline=True)
        response['Supervisor']['evidence'][0]['value'] = 6
        call = FixtureMock(response)
        with self.assertRaises(ValueError):
            round_loop.execute(self.args, provider=roles.RoleRound(call, single_candidate=False))
        self.assertEqual(call.calls, ['Supervisor'])
        self.assertEqual(self.saved(), before)
        response['Supervisor'].update(route_id='direct', action='switch', parent='start')
        response['P2']['parent'] = 'start'
        response['P3']['route_id'] = 'direct'
        state, call = self.run_roles(response)
        self.assertEqual(state['round'], 3)
        self.assertTrue(all(w['versions']['best'] == self.start for w in state['workloads'].values()))

    def test_r9_exhausted_budget_external_changes_and_pending_prevent_calls(self):
        self.args.round_budget = 1
        response = self.responses(decline=True)
        response['Supervisor']['evidence'][0]['value'] = 1
        self.run_roles(response)
        call = FixtureMock(response)
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            round_loop.execute(self.args, provider=roles.RoleRound(call, single_candidate=False))
        self.assertEqual(call.calls, [])
        # Same protections must run before a provider sees stale state.
        for field, value, message in [('pending', {'round': 2}, 'pending'),
                                      ('admission_sha256', 'stale', 'changed outside')]:
            saved = self.saved()
            saved['budget'] = self.args.round_budget = 8
            saved[field] = value
            round_loop.save(self.args.run_dir, saved)
            with self.assertRaisesRegex(ValueError, message):
                round_loop.execute(self.args, provider=roles.RoleRound(call, single_candidate=False))
            self.assertEqual(call.calls, [])
            saved[field] = None if field == 'pending' else round_loop.accept.digest(self.admission_dir / 'state.json')
            round_loop.save(self.args.run_dir, saved)

    def test_json_text_boundary_and_missing_mock_response(self):
        responses = self.responses(decline=True)
        call = FixtureMock({k: roles.dumps(v) for k, v in responses.items()})
        state = round_loop.execute(self.args, provider=roles.RoleRound(call, single_candidate=False))
        self.assertEqual(state['round'], 1)
        with self.assertRaisesRegex(ValueError, 'missing'):
            roles.LocalMock({})(self.request('Supervisor'))

    def test_real_provider_failure_is_traced_without_consuming_round(self):
        self.args.run_dir = self.root / 'provider_failure'

        def fail(_request):
            raise RuntimeError('upstream unavailable')

        with self.assertRaisesRegex(ValueError, 'provider call failed'):
            round_loop.execute(self.args, provider=roles.RoleRound(fail))
        self.assertFalse((self.args.run_dir / 'state.json').exists())
        status = self.args.run_dir / 'requests_round_01' / 'attempt_01' / 'status.json'
        self.assertEqual(json.loads(status.read_text())['status'], 'provider_failed')
        calls = (status.parent / 'calls.jsonl').read_text()
        self.assertIn('"status":"error"', calls)
        self.assertIn('upstream unavailable', calls)

    def test_fixture_resolves_source_and_output_schema_stays_strict(self):
        mock = roles.load_mock(ROOT / 'tasks/GEMM_01_mock.json')
        self.assertEqual(mock.responses['Coder']['source'], self.blocked)
        self.assertNotIn('source_file', mock.responses['Coder'])
        with self.assertRaises(ValueError):
            roles.CODER.validate_python({'status': 'blocked', 'reason': 'missing', 'source': 'extra'})


if __name__ == '__main__':
    unittest.main()
