import unittest
from copy import deepcopy
import test_role_context as fixtures
from bench.workflow import role_context as roles

class BudgetObjectiveTests(unittest.TestCase):
 setUp=fixtures.RoleContextTests.setUp
 admission=fixtures.RoleContextTests.admission
 state=fixtures.RoleContextTests.state
 responses=fixtures.RoleContextTests.responses
 def test_all_actual_role_requests_receive_budget_and_exceed_target(self):
  values=self.responses();values['P2'].pop('parameter_grid');values['P2'].update(parameters={},algorithm_family='classical_gemm',route_id='blocked_ikj')
  seen=[]
  def call(request):seen.append(request);return fixtures.fixture_response(request,values)
  output=self.root/'goal';output.mkdir()
  roles.RoleRound(call).prepare(self.state(),self.admission(),self.admission_dir,self.environment,output)
  self.assertEqual([r['role'] for r in seen],['Supervisor','P3','Supervisor','P2','Coder'])
  for request in seen:
   contract=request['input']['optimization_contract']
   self.assertEqual(contract['budget'],{'total_rounds':8,'current_round':1,'remaining_rounds_including_current':8,'remaining_rounds_after_current':7})
   self.assertIn('Strictly exceed 1.0',contract['objective']['target'])
   policy=contract['objective']['implementation_policy']
   self.assertIn('by hand',policy['required']);self.assertIn('No BLAS/CBLAS',policy['forbidden'])
   self.assertIn('超越 PyTorch CPU',request['system'])
   if request['role'] in ('P1','P2','P3'):
    self.assertNotIn('facts',request['input']);self.assertNotIn('confirmation_feedback',request['input'])
 def test_four_round_contract_counts_down_without_attempt_based_reset(self):
  state={'budget':4,'round':0}
  for done in range(4):
   state['round']=done;c=roles.optimization_contract(state)
   self.assertEqual(c['budget']['current_round'],done+1);self.assertEqual(c['budget']['remaining_rounds_including_current'],4-done)
   self.assertEqual(roles.optimization_contract(deepcopy(state)),c)
  self.assertEqual(c['budget']['remaining_rounds_after_current'],0)
 def test_goal_does_not_include_measured_global_values(self):
  c=roles.optimization_contract({'budget':4,'round':2})
  self.assertEqual(set(c),{'budget','objective'})
  self.assertNotIn('facts',c);self.assertNotIn('correct',c)
