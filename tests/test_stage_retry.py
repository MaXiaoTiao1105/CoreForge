"""Retry prefixes preserve live checks and count only actual provider cost."""
from copy import deepcopy
import json
import unittest
import test_supervisor_stages as stages
from bench.workflow import role_context as roles

class StageRetryTests(unittest.TestCase):
    setUp = stages.SupervisorStageTests.setUp
    admission = stages.SupervisorStageTests.admission
    state = stages.SupervisorStageTests.state
    responses = stages.SupervisorStageTests.responses
    call = stages.SupervisorStageTests.call

    def prepare(self, provider, environment=None):
        output = self.root / 'retry'; output.mkdir(exist_ok=True)
        return provider.prepare(self.state(), self.admission(), self.admission_dir,
                                environment or self.environment, output)

    def provider(self):
        requests = []
        failed = False
        def fail_once(request, value):
            nonlocal failed
            if request['input'].get('stage') == 'after_route' and not failed:
                failed = True
                raise RuntimeError('transport interrupted')
            return value
        return roles.RoleRound(self.call(requests, fail_once)), requests

    def test_retry_reuses_only_validated_prefix_and_zero_new_tokens(self):
        provider, requests = self.provider()
        with self.assertRaises(roles.ProviderCallError): self.prepare(provider)
        before = (self.admission_dir / 'state.json').read_bytes()
        self.prepare(provider)
        self.assertEqual([r['role'] for r in requests], ['Supervisor','P3','Supervisor','Supervisor','P2'])
        self.assertEqual(before, (self.admission_dir / 'state.json').read_bytes())
        ledger = self.root/'retry/requests_round_01/attempt_02/calls.jsonl'
        calls = [json.loads(s) for s in ledger.read_text().splitlines()]
        self.assertEqual([c['reused'] for c in calls], [True,True,False,False])
        self.assertTrue(all(c['validation_status']=='ok' for c in calls))
        self.assertEqual(sum(c.get('provider_total_tokens') or 0 for c in calls),30)
        self.assertTrue(all(c['reused_from'] for c in calls[:2]))

    def test_changed_provider_or_environment_invalidates_prefix(self):
        for change in ('provider', 'context'):
            provider, requests = self.provider()
            with self.assertRaises(roles.ProviderCallError): self.prepare(provider)
            environment = list(self.environment)
            environment[5] = deepcopy(environment[5])
            if change == 'provider': provider.retry_context = {'model':'different'}
            else: environment[5]['flags'] = [*environment[5]['flags'], '-DRETRY_CHECK=1']
            requests.clear()
            self.prepare(provider, environment)
            self.assertEqual([r['role'] for r in requests], ['Supervisor','P3','Supervisor','P2'])

    def test_semantically_rejected_decision_is_not_reused(self):
        requests=[]
        failed=False
        def invalid(request,value):
            nonlocal failed
            if request['role']=='Supervisor' and request['input'].get('stage')!='after_route' and not failed:
                failed=True
                value['evidence']=[{'fact':'remaining_rounds','value':999}]
            return value
        provider=roles.RoleRound(self.call(requests,invalid))
        with self.assertRaises(ValueError): self.prepare(provider)
        requests.clear();self.prepare(provider)
        self.assertEqual([r['role'] for r in requests],['Supervisor','P3','Supervisor','P2'])

    def test_snapshot_tamper_cannot_be_hidden_by_reuse(self):
        provider,_=self.provider()
        with self.assertRaises(roles.ProviderCallError): self.prepare(provider)
        (self.admission_dir/self.admission()['versions'][self.start]['source']).write_text('tampered')
        with self.assertRaisesRegex(ValueError,'snapshot is corrupt'): self.prepare(provider)

    def test_new_instance_does_not_trust_disk_transcripts(self):
        provider,_=self.provider()
        with self.assertRaises(roles.ProviderCallError): self.prepare(provider)
        requests=[];self.prepare(roles.RoleRound(self.call(requests)))
        self.assertEqual([r['role'] for r in requests],['Supervisor','P3','Supervisor','P2'])
