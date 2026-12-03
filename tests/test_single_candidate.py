from copy import deepcopy
import unittest
import test_role_context as fixtures
from bench.workflow import role_context as roles
from bench.workflow import round_loop

class SingleCandidateTests(unittest.TestCase):
    setUp = fixtures.RoleContextTests.setUp
    admission = fixtures.RoleContextTests.admission
    state = fixtures.RoleContextTests.state
    def responses(self, *args, **kwargs):
        result = fixtures.RoleContextTests.responses(self, *args, **kwargs)
        result['P2'].update(algorithm_family='classical_gemm', route_id='blocked_ikj')
        return result
    # Reuse fixture helpers, not inherited legacy tests.
    def test_fixed_plan_rejects_arrays_and_expands_once(self):
        data = self.responses()['P2']
        data['parameters'] = {'CF_BLOCK_N': 128}
        data.pop('parameter_grid')
        plan = roles.PLANNER.validate_python(data)
        self.assertEqual(round_loop.sweep.expand_grid(plan.strategy()), [{'CF_BLOCK_N': 128}])
        data['parameters'] = {'CF_BLOCK_N': [64, 128]}
        with self.assertRaises(ValueError): roles.PLANNER.validate_python(data)

    def test_plan_rejects_strategy_contract_errors_before_conversion(self):
        data = self.responses()['P2']
        data['parameters'] = {'CF_BLOCK_N':128}
        data.pop('parameter_grid')
        data['changes'] = ['reuse B', 'increase row group']
        with self.assertRaisesRegex(ValueError, 'coupling_reason'):
            roles.PLANNER.validate_python(data)
        data['coupling_reason'] = 'the row group provides the B reuse'
        self.assertEqual(len(roles.PLANNER.validate_python(data).strategy().changes),2)
        data['parameters'] = {'not_local':128}
        with self.assertRaisesRegex(ValueError, 'candidate-local'):
            roles.PLANNER.validate_python(data)

    def test_real_boundary_one_candidate_and_planner_isolation(self):
        responses = self.responses()
        responses['P2']['parameters'] = {'CF_BLOCK_N': 128}
        responses['P2'].pop('parameter_grid')
        requests = []
        def call(request):
            requests.append(request)
            return fixtures.fixture_response(request, responses)
        state = round_loop.execute(self.args, provider=roles.RoleRound(call))
        planner = requests[3]['input']
        properties=requests[3]['output_schema']['$defs']['Plan']['properties']
        self.assertEqual(properties['task']['enum'],['GEMM_01'])
        self.assertEqual(properties['coupling_reason'], {'type':'string'})
        self.assertEqual(properties['route_id']['enum'],['blocked_ikj'])
        self.assertEqual(properties['algorithm_family']['enum'],['classical_gemm'])
        for key in ('facts', 'workloads', 'round_budget'):
            self.assertNotIn(key, planner)
        self.assertEqual([r['role'] for r in requests], ['Supervisor', 'P3', 'Supervisor', 'P2', 'Coder'])
        for label, diag in planner['perf'].items():
            self.assertEqual(diag['source_sha256'], planner['parent_versions'][label])
        self.assertNotIn('parameter_grid', requests[4]['input']['strategy'])
        import json
        rows = [json.loads(line) for line in (self.args.run_dir / 'round_01/results.jsonl').read_text().splitlines()]
        self.assertEqual(sum(row['record_type'] == 'configuration' for row in rows), 1)
        self.assertEqual(state['round'], 1)
        event=state['history'][0]
        self.assertEqual(event['route_decision']['parent_versions'],event['parent_versions'])
        self.assertEqual(event['route_decision']['selected']['route_id'],'blocked_ikj')
        self.assertIn('classical_gemm',(self.args.run_dir/'report.md').read_text())
        self.assertTrue(all('perf' in row for rows in state['history'][0]['measurements'].values() for row in rows))

    def test_exploration_perf_never_uses_best_perf(self):
        admission = self.admission()
        label = next(iter(admission['workloads']))
        admission['workloads'][label]['best_result']['perf'] = {'marker': 'best only'}
        row = roles.parent_perf(admission, 'another-source', label)
        self.assertEqual(row['source_sha256'], 'another-source')
        self.assertEqual(row['diagnostics']['status'], 'unknown')


    def test_three_rounds_reassemble_from_best_without_overwriting_start(self):
        requests = []
        def call(request):
            requests.append(request)
            response = self.responses()[request['role']]
            if request['role'] == 'Supervisor':
                response['evidence'][0]['value'] = request['input']['facts']['remaining_rounds']
            if request['role'] == 'P2':
                response.pop('parameter_grid')
                response['parameters'] = {'CF_BLOCK_N': 128}
            return fixtures.fixture_response(request, {request['role']: response})
        self.args.round_budget = 3
        for _ in range(3):
            state = round_loop.execute(self.args, provider=roles.RoleRound(call))
        self.assertEqual(state['round'], 3)
        self.assertEqual(sum(r['role']=='P3' for r in requests),1)
        coders = [r for r in requests if r['role'] == 'Coder']
        first = coders[0]['input']['parent_versions']
        second = coders[1]['input']['parent_versions']
        self.assertNotEqual(first, second)
        self.assertEqual(second, coders[2]['input']['parent_versions'])
        self.assertEqual((self.admission_dir / 'candidates' / (self.start + '.c')).read_text(), self.naive)
        self.assertTrue(all(row['versions']['best'] != self.start for row in state['workloads'].values()))

    def test_supervisor_evidence_schema_preserves_booleans_and_allowed_keys(self):
        request = roles.build_request('Supervisor', self.state(), self.admission(),
                                     self.admission_dir, self.environment)
        evidence = request['output_schema']['$defs']['Evidence']['properties']
        self.assertIn({'type': 'boolean'}, evidence['value']['anyOf'])
        self.assertIn('remaining_rounds', evidence['fact']['enum'])
        self.assertNotIn('hardware.runtime.cpu_count', evidence['fact']['enum'])

    def test_fixed_parameters_can_be_implemented_as_literal_constants(self):
        data=self.responses()['P2']
        data.pop('parameter_grid')
        data['parameters']={'CF_MR':4}
        card=roles.PLANNER.validate_python(data).strategy()
        round_loop.sweep.validate_template(card, self.naive, '.c')
        self.assertEqual(len(round_loop.sweep.expand_grid(card)),1)

    def test_fixed_plan_has_no_irrelevant_grid_dimension_limit(self):
        data=self.responses()['P2']
        data.pop('parameter_grid')
        data['parameters']={'CF_P'+str(i):i+1 for i in range(10)}
        card=roles.PLANNER.validate_python(data).strategy()
        self.assertEqual(len(round_loop.sweep.expand_grid(card)),1)

    def test_macro_parser_failure_retains_complete_recovered_context(self):
        source='#define BODY(x) x ## ??\n' + ('// retained padding\n'*300) + 'void gemm_f32() {for (@invalid) { svmla(); }}'
        view=roles.code_view(source,'P2')
        self.assertEqual(view['status'],'partial')
        self.assertTrue(view['local_context'])
        self.assertIn('svmla()',roles.dumps(view['local_context']))
        self.assertLess(sum(len(row['text']) for row in view['local_context']),len(source))
        self.assertTrue(view['missing'])
