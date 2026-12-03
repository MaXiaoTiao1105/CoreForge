"""Feedback magnitude, role isolation and public evidence reference contracts."""
import sys,json
from copy import deepcopy
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.workflow import role_context as roles
import test_role_context as fixtures

class FeedbackTests(unittest.TestCase):
    def basis(self,**extra):
        return roles.algorithm_routes.DecisionBasis(**{'mode':'exploration','evidence_refs':['/input/perf/source'],
            'observation':'source bound','hypothesis':'more reuse may help','expected_observation':'fewer loads without spills',
            'alternative':'packing','selection_reason':'bounded reuse experiment','previous_assessment':'not established',
            'unknowns':['spill evidence unavailable'],**extra})

    def test_references_are_resolved_not_accepted_as_free_text(self):
        roles.validate_basis(self.basis(),{'perf':{'source':'abc'}})
        with self.assertRaisesRegex(ValueError,'absent'):
            roles.validate_basis(self.basis(),{'perf':{}})
        with self.assertRaisesRegex(ValueError,'requires'):
            roles.validate_basis(self.basis(mode='evidence',evidence_refs=[]),{})

    def test_large_small_and_failed_confirmations_remain_distinct(self):
        def result(v):return {'timing':{'candidate_median_ns':v,'candidate_ns':[v-1,v,v+1]}}
        admission={'history':[{'candidate':'abc','outcomes':{'square':{'status':'confirmed_improvement',
             'comparisons':[{'order':['best','candidate'],'best':result(1000),'candidate':result(100)},
                            {'order':['candidate','best'],'best':result(100),'candidate':result(99)}]}}}]}
        feedback=roles.confirmation_feedback(admission)[0]
        self.assertEqual(feedback['comparisons'][0]['improvement_percent'],90)
        self.assertAlmostEqual(feedback['comparisons'][1]['improvement_percent'],1)
        self.assertEqual(feedback['comparisons'][1]['candidate']['sample_count'],3)
        self.assertGreater(feedback['comparisons'][1]['candidate']['mad_percent'],0)

    def test_diagnostic_comparison_rejects_wrong_source_binding(self):
        from unittest.mock import patch
        def counter(source,value):
            return {'source_sha256':source,'protocol':roles.round_loop.accept.harness.perf_harness.PROTOCOL,
                    'context':{'cpu':0},'status':'ok','per_call':{'cycles':value},'quality':{'cycles':{'status':'usable'}}}
        old=counter('parent',100);new=counter('new',90)
        state={'history':[{'round':1,'supervisor':{'route_id':'blocked_ikj'},'parent_versions':{'w':'parent'},
                          'measurements':{'w':[{'source_sha256':'new','perf':{'candidate':new}}]}}]}
        with patch.object(roles,'parent_perf',return_value={'diagnostics':{'candidate':old}}):
            self.assertEqual(roles.diagnostic_feedback(state,{})[0]['diagnostics']['w']['comparison']['status'],'comparable')
            new['source_sha256']='wrong'
            self.assertEqual(roles.diagnostic_feedback(state,{})[0]['diagnostics']['w']['comparison']['status'],'unknown')

    def test_catalog_contains_only_real_pointers_and_escapes_keys(self):
        payload={'perf':{'w':{'per_call':{'cycles':1}}},'a/b':{'x~y':{'text':'kernel'}}}
        refs=roles.evidence_catalog(payload)
        self.assertIn('/input/a~1b/x~0y/text',refs)
        for ref in refs:
            basis=self.basis(evidence_refs=[ref])
            roles.validate_basis(basis,payload)


    def test_numeric_evidence_preserves_values_and_boolean_distinction(self):
        from types import SimpleNamespace
        decision=SimpleNamespace(evidence=[roles.Evidence(fact='error',value=0)])
        roles.validate_evidence(decision,{'error':0.0})
        with self.assertRaisesRegex(ValueError,'match'):
            roles.validate_evidence(decision,{'error':0.001})
        decision.evidence=[roles.Evidence(fact='correct',value=1)]
        with self.assertRaisesRegex(ValueError,'match'):
            roles.validate_evidence(decision,{'correct':True})


class RequestFeedbackTests(unittest.TestCase):
    setUp=fixtures.RoleContextTests.setUp
    admission=fixtures.RoleContextTests.admission
    state=fixtures.RoleContextTests.state
    responses=fixtures.RoleContextTests.responses
    request=fixtures.RoleContextTests.request

    def test_feedback_reaches_supervisor_without_leaking_to_planners(self):
        req=self.request('Supervisor')['input']
        supervisor_request=self.request('Supervisor')
        enum=supervisor_request['output_schema']['$defs']['DecisionBasis']['properties']['evidence_refs']['items']['enum']
        self.assertIn('/input/confirmation_feedback',enum)
        self.assertIn('confirmation_feedback',req)
        self.assertIn('diagnostic_feedback',req)
        for role in ('P1','P2','P3'):
            decision={**self.responses()['Supervisor'],'planner':role,'route_selection_required':True}
            inp=roles.build_request(role,self.state(),self.admission(),self.admission_dir,self.environment,decision=decision)['input']
            self.assertNotIn('confirmation_feedback',inp)
            self.assertIn('diagnostic_feedback',inp)
            self.assertNotIn('candidate_ns',roles.dumps(inp['diagnostic_feedback']))
            self.assertNotIn('outcome',roles.dumps(inp['diagnostic_feedback']))

    def test_live_provider_must_supply_basis_before_dispatch(self):
        responses=self.responses(decline=True)
        def call(req):return roles.ProviderResult(fixtures.fixture_response(req,responses),{'mode':'openai_responses'})
        root=self.root/'basis';root.mkdir()
        with self.assertRaisesRegex(ValueError,'requires structured basis'):
            roles.RoleRound(call).prepare(self.state(),self.admission(),self.admission_dir,self.environment,root)
