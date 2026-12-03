"""Algorithm selection boundaries, feasibility, immutable parent/state contracts."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import test_role_context as fixtures
from bench.workflow import algorithm_routes as routes
from bench.workflow import role_context as roles
from bench.workflow import round_loop

ROOT = Path(__file__).resolve().parents[1]

class AlgorithmRouteTests(unittest.TestCase):
    setUp = fixtures.RoleContextTests.setUp
    admission = fixtures.RoleContextTests.admission
    state = fixtures.RoleContextTests.state
    responses = fixtures.RoleContextTests.responses

    def selection(self, task, route='softmax_rows'):
        return dict(task=task.TASK_NAME, family='standard_softmax', route_id=route,
                    reason='Reduce dim=1 with contiguous columns', applicability='FP32 row-major dim=1',
                    cross_row_reason=None)

    def test_four_softmax_contracts_mock_selection_and_route_state(self):
        for n in range(1,5):
            task = round_loop.accept.harness.load_task(ROOT / f'tasks/SOFTMAX_{n:02d}.py')
            view = roles.task_view(task)
            self.assertEqual(view['algorithm_routes']['structure']['reduction_axis'], 'cols')
            admission = self.admission()
            admission['task'] = task.TASK_NAME
            label = task.VARIANTS[0]['label']
            admission['workloads'] = {label: next(iter(admission['workloads'].values()))}
            state = round_loop.route_state.initialize(admission, round_budget=2)
            responses = self.responses(decline=True)
            responses['P2']['task'] = task.TASK_NAME
            responses['P3'] = self.selection(task)
            responses['Supervisor']['evidence'][0]['value'] = 2
            call = fixtures.FixtureMock(responses)
            output = self.root / task.TASK_NAME; output.mkdir()
            provider = roles.RoleRound(call)
            routing, card, source, _ = provider.prepare(state, admission, self.admission_dir,
                (task, *self.environment[1:]), output)
            self.assertEqual(call.calls, ['Supervisor', 'P3', 'Supervisor', 'P2'])
            self.assertEqual(source, '')
            updated = round_loop.finish_round(state, routing,
                {'summary': {'status': 'declined'}, 'configurations': []}, admission)
            self.assertEqual(updated['workloads'][label]['algorithm_route']['route_id'], 'softmax_rows')
            self.assertEqual(updated['workloads'][label]['parent_version'], admission['workloads'][label]['best'])
            self.assertEqual(updated['workloads'][label]['versions'], state['workloads'][label]['versions'])
            updated['history'][-1].update(supervisor=routing, strategy=card.model_dump())
            responses['Supervisor']['route_id'] = 'softmax_rows'
            responses['Supervisor']['evidence'][0]['value'] = 1
            call = fixtures.FixtureMock(responses)
            provider = roles.RoleRound(call)
            provider.prepare(updated, admission, self.admission_dir, (task,*self.environment[1:]),output)
            self.assertEqual(call.calls, ['Supervisor','P2'])
            self.assertEqual(state['round'],0)

    def test_feasibility_unknown_unavailable_family_and_cross_row_reason(self):
        task = round_loop.accept.harness.load_task(ROOT/'tasks/SOFTMAX_01.py')
        for patch in ({'route_id':'unknown'}, {'route_id':'softmax_online','family':'online_softmax'},
                      {'family':'classical_gemm'}, {'task':'SOFTMAX_02'}, {'reason':' '},
                      {'route_id':'softmax_cross_rows'}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                routes.validate(task,{**self.selection(task),**patch})
        selected = routes.validate(task,{**self.selection(task,'softmax_cross_rows'),
            'cross_row_reason':'128 short rows: reuse a vector of row accumulators; measure stride cost'})
        self.assertEqual(selected['access'],'cross_rows')

    def test_role_and_task_identity_cannot_be_silently_rebound(self):
        for wrong in ('GEMM_02','GEMM_01 or GEMM_02','GEMM_01 prose'):
            with self.assertRaises(ValueError): roles.bind_task_identity({'task':wrong},'GEMM_01')
        with self.assertRaises(ValueError):
            round_loop.Supervisor.model_validate({**self.responses()['Supervisor'], 'planner':'P3'})
        with self.assertRaises(ValueError):
            roles.build_request('P3',self.state(),self.admission(),self.admission_dir,self.environment,
                                decision=self.responses()['Supervisor'])
        decision = {**self.responses()['Supervisor'],'route_selection_required':True}
        request = roles.build_request('P3',self.state(),self.admission(),self.admission_dir,self.environment,decision=decision)
        self.assertNotIn('parameters',json.dumps(request['output_schema']))
        self.assertEqual(request['output_schema']['properties']['task']['enum'],['GEMM_01'])
        self.assertNotIn('unknown',request['output_schema']['properties']['route_id']['enum'])
        self.assertNotIn('facts',request['input'])
        self.assertNotIn('selection_context',request['input'])
        self.assertNotIn('diagnosis',request['input'])
        self.assertNotIn('sources',request['input'])
        for label, row in request['input']['perf'].items():
            self.assertEqual(row['source_sha256'],request['input']['parent_versions'][label])

    def test_fixed_planner_cannot_change_family_or_route(self):
        for patch in ({'route_id':'direct'},{'algorithm_family':'packed_gemm'}):
            responses=self.responses()
            responses['P2'].pop('parameter_grid')
            responses['P2'].update(parameters={},route_id='blocked_ikj',algorithm_family='classical_gemm')
            responses['P2'].update(patch)
            output=self.root/next(iter(patch));output.mkdir()
            with self.assertRaisesRegex(ValueError,'fixed algorithm route'):
                roles.RoleRound(fixtures.FixtureMock(responses)).prepare(self.state(),self.admission(),self.admission_dir,
                    self.environment,output)
            self.assertEqual(self.measurements,[])

    def test_forced_switch_uses_p3_and_keeps_harness_parent(self):
        responses=self.responses(decline=True)
        state=self.state()
        for row in state['workloads'].values():
            row.update(route_id='blocked_ikj', must_switch_route=True,
                       algorithm_route={'family':'classical_gemm','route_id':'blocked_ikj'})
        responses['Supervisor'].update(action='switch',parent='start')
        responses['P2']['parent']='start'
        responses['P3']['route_id']='direct'
        output=self.root/'switch';output.mkdir()
        call=fixtures.FixtureMock(responses)
        routing,_,_,_=roles.RoleRound(call).prepare(state,self.admission(),self.admission_dir,self.environment,output)
        self.assertEqual(call.calls,['Supervisor','P3','Supervisor','P2'])
        self.assertTrue(all(cid==self.start for cid in routing['route_decision']['parent_versions'].values()))
        responses['P3']['route_id']='blocked_ikj'
        with self.assertRaises(ValueError):
            roles.RoleRound(fixtures.FixtureMock(responses)).prepare(state,self.admission(),self.admission_dir,self.environment,output)

    def test_structurally_incompatible_task_contract_is_rejected(self):
        task=round_loop.accept.harness.load_task(ROOT/'tasks/SOFTMAX_01.py')
        task.REDUCTION_DIM=0
        with self.assertRaisesRegex(ValueError,'dim=1'):routes.contract(task)
        task.REDUCTION_DIM=1;task.LAYOUT='column_major'
        with self.assertRaisesRegex(ValueError,'row-major'):routes.contract(task)

    def test_coder_limit_counts_provider_failures_across_attempts(self):
        responses=self.responses()
        calls=[]
        def call(request):
            calls.append(request['role'])
            if request['role']=='Coder':raise RuntimeError('provider timed out')
            return fixtures.fixture_response(request, responses)
        output=self.root/'coder_cap';output.mkdir()
        for _ in range(3):
            with self.assertRaises(roles.ProviderCallError):
                roles.RoleRound(call,single_candidate=False).prepare(self.state(),self.admission(),
                    self.admission_dir,self.environment,output)
        with self.assertRaisesRegex(ValueError,'Coder call budget exhausted across attempts'):
            roles.RoleRound(call,single_candidate=False).prepare(self.state(),self.admission(),
                self.admission_dir,self.environment,output)
        self.assertEqual(calls.count('Coder'),3)
        self.assertEqual(self.measurements,[])
