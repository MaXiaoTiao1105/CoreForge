"""Two-stage Supervisor authority, request binding, recovery and cost contracts."""
from copy import deepcopy
import json
import unittest
import test_role_context as fixtures
from bench.workflow import role_context as roles
from bench.workflow import round_loop


class SupervisorStageTests(unittest.TestCase):
    setUp = fixtures.RoleContextTests.setUp
    admission = fixtures.RoleContextTests.admission
    state = fixtures.RoleContextTests.state
    responses = fixtures.RoleContextTests.responses

    def call(self, requests, patch=None):
        responses = self.responses(decline=True)
        def invoke(request):
            requests.append(deepcopy(request))
            value = fixtures.fixture_response(request, responses)
            if patch:
                value = patch(request, value)
            return roles.ProviderResult(value, {"usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}})
        return invoke

    def prepare(self, call, state=None, output=None):
        output = output or self.root / 'stages'
        output.mkdir(exist_ok=True)
        return roles.RoleRound(call).prepare(state or self.state(), self.admission(), self.admission_dir,
                                            self.environment, output)

    def test_dispatch_selects_different_planner_after_binding_and_records_both_costs(self):
        requests = []
        def patch(request, value):
            if request['role'] == 'Supervisor' and request['input']['stage'] == 'after_route':
                value.update(planner='P1', focus='vectorize K reduction')
            if request['role'] == 'P1':
                return {**self.responses(decline=True)['P2'], 'planner': 'P1'}
            return value
        # P1 is intentionally absent from the historical fixture: select it only after P3.
        responses = self.responses(decline=True)
        responses['P1'] = {**responses['P2'], 'planner': 'P1'}
        def invoke(request):
            requests.append(deepcopy(request))
            value = patch(request, fixtures.fixture_response(request, responses))
            return roles.ProviderResult(value, {'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15}})
        routing, card, _, path = self.prepare(invoke)
        self.assertEqual([r['role'] for r in requests], ['Supervisor','P3','Supervisor','P1'])
        self.assertEqual(card.planner, 'P1')
        post = requests[2]['input']
        self.assertEqual(post['selection']['reason'], 'contiguous B/C')
        self.assertEqual(post['fixed_algorithm_route']['route_id'], 'blocked_ikj')
        self.assertEqual(post['parent_versions'], routing['route_decision']['parent_versions'])
        self.assertIsNone(routing['route_decision']['before_route']['planner'])
        self.assertEqual(routing['route_decision']['after_route']['planner'], 'P1')
        status = json.loads((self.root/'stages'/path/'status.json').read_text())
        self.assertEqual(sum(v['total_tokens'] for v in status['provider_usage'].values()), 60)
        self.assertEqual(set(status['provider_usage']), {'Supervisor','P3','Supervisor.after_route','P1'})
        self.assertTrue((self.root/'stages'/path/'Supervisor.after_route.request.json').exists())
        self.assertEqual(self.state()['round'], 0)

    def test_post_route_rejects_parent_route_action_p4_and_bad_evidence(self):
        for extra in ({'parent':'start'}, {'route_id':'direct'}, {'action':'switch'},
                      {'planner':'P4'}, {'evidence':[{'fact':'remaining_rounds','value':999}]}):
            requests=[]
            def patch(request,value):
                if request['role']=='Supervisor' and request['input']['stage']=='after_route':
                    return {**value, **extra}
                return value
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.prepare(self.call(requests,patch))
            self.assertEqual([r['role'] for r in requests], ['Supervisor','P3','Supervisor'])
            self.assertEqual(self.measurements, [])

    def test_initial_decision_cannot_preselect_planner_or_route(self):
        for extra in ({'planner':'P2'}, {'route_id':'direct'}, {'focus':'optimize cache'}):
            requests=[]
            def patch(request,value):
                return {**value, **extra} if request['role']=='Supervisor' else value
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError,'must be null'):
                self.prepare(self.call(requests,patch))
            self.assertEqual([r['role'] for r in requests], ['Supervisor'])

    def test_continue_skips_p3_and_post_route_and_records_skips(self):
        state=self.state()
        for row in state['workloads'].values():
            row.update(route_id='blocked_ikj',algorithm_route={'route_id':'blocked_ikj','family':'classical_gemm'})
        requests=[]
        routing,_,_,_=self.prepare(self.call(requests),state)
        self.assertEqual([r['role'] for r in requests],['Supervisor','P2'])
        self.assertFalse(routing['route_decision']['p3_called'])
        self.assertFalse(routing['route_decision']['after_route_called'])
        self.assertIsNone(routing['route_decision']['after_route'])

    def test_failed_dispatch_restarts_fresh_without_committing_round(self):
        requests=[]
        def fail(request,value):
            if request['role']=='Supervisor' and request['input']['stage']=='after_route':
                raise RuntimeError('transport failure')
            return value
        before=(self.admission_dir/'state.json').read_bytes()
        with self.assertRaises(roles.ProviderCallError):
            self.prepare(self.call(requests,fail))
        self.assertEqual(before,(self.admission_dir/'state.json').read_bytes())
        self.assertFalse((self.root/'stages/state.json').exists())
        requests=[]
        _,_,_,path=self.prepare(self.call(requests))
        self.assertEqual(path,'requests_round_01/attempt_02')
        self.assertEqual([r['role'] for r in requests],['Supervisor','P3','Supervisor','P2'])

    def test_parent_snapshot_tamper_between_selection_and_dispatch_blocks_planning(self):
        requests=[]
        def patch(request,value):
            if request['role']=='P3':
                (self.admission_dir/self.admission()['versions'][self.start]['source']).write_text('tampered')
            return value
        with self.assertRaisesRegex(ValueError,'snapshot is corrupt'):
            self.prepare(self.call(requests,patch))
        self.assertEqual([r['role'] for r in requests],['Supervisor','P3'])

    def test_actual_local_mock_uses_phase_key_with_same_role(self):
        responses=self.responses(decline=True)
        responses['Supervisor.after_route']={k:responses['Supervisor'][k] for k in ('planner','focus','diagnosis','evidence')}
        responses['Supervisor'].update(planner=None,focus=None,route_id=None)
        call=roles.LocalMock(responses)
        self.prepare(call)
        self.assertEqual(call.calls,['Supervisor','P3','Supervisor','P2'])

    def test_extra_supervisor_is_counted_without_extra_candidate_round(self):
        requests=[]
        state=round_loop.execute(self.args, provider=roles.RoleRound(self.call(requests)))
        self.assertEqual(state['round'],1)
        self.assertEqual(state['budget'],8)
        event=state['history'][0]
        self.assertEqual(event['cost']['calls'],4)
        self.assertEqual(event['cost']['provider_input_tokens_known'],40)
        self.assertEqual(event['cost']['provider_output_tokens_known'],20)
        self.assertEqual(event['repair_counts'],{'preflight':0,'runtime':0})
        self.assertTrue(all(row['versions']['best']==self.start for row in state['workloads'].values()))
        self.assertTrue(all(row['no_improvement_streak']==1 for row in state['workloads'].values()))

    def test_source_tamper_during_dispatch_blocks_planner(self):
        requests=[]
        def patch(request,value):
            if request['role']=='Supervisor' and request['input']['stage']=='after_route':
                (self.admission_dir/self.admission()['versions'][self.start]['source']).write_text('tampered')
            return value
        with self.assertRaisesRegex(ValueError,'snapshot is corrupt'):
            self.prepare(self.call(requests,patch))
        self.assertEqual([r['role'] for r in requests],['Supervisor','P3','Supervisor'])
