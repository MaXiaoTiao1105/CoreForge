from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.harness import run_gemm as h
from bench.workflow import role_context as roles
from bench.harness import gemm_preflight
from bench.harness import operator_preflight
import test_role_context as fixtures
from test_accept import result

CPP = r'''#include <cstddef>
namespace kernels {
constexpr int offset=0;
template<class T> T product(T a,T b){ return a*b; }
float dot(const float* A,const float* B,int N,int K,int i,int j){
 float x=0;for(int k=0;k<K;++k)x+=product(A[i*K+k],B[k*N+j]);return x+offset;
}
}
extern "C" void gemm_f32(const float* A,const float* B,float* C,int M,int N,int K){
 for(int i=0;i<M;++i)for(int j=0;j<N;++j)C[i*N+j]=kernels::dot(A,B,N,K,i,j);
}
'''

class CppContractTests(unittest.TestCase):
 def test_flags_and_cpp_dependency_context(self):
  compiler,flags=h.compiler_for({},'cpp')
  self.assertTrue(compiler.endswith('g++'))
  self.assertIn('-std=c++17',h.candidate_flags(flags));self.assertNotIn('-std=c11',h.candidate_flags(flags))
  view=roles.code_view(CPP,'P1',language='cpp')
  self.assertEqual(view['status'],'parsed')
  text='\n'.join(x['text'] for x in view['local_context'])
  for item in ['namespace kernels','template<class T>','offset=0','product(A','extern "C"']:
   self.assertIn(item,text)
  self.assertEqual(h.source_language(Path('x.cpp')),'cpp')
  with self.assertRaises(ValueError):h.source_language(Path('x.rs'))

class CppRoleTests(unittest.TestCase):
 setUp=fixtures.RoleContextTests.setUp
 responses=fixtures.RoleContextTests.responses
 admission=fixtures.RoleContextTests.admission
 state=fixtures.RoleContextTests.state
 def test_cpp_request_codegen_snapshot_and_resume(self):
  admission=self.admission();flags=[*self.environment[3],'-std=c++17'];context={**self.context,'flags':flags}
  source=self.root/'initial.cpp';source.write_text(CPP)
  task=self.environment[0]
  def measurement(v,i):
   row=result(v,i);row['compile']['flags']=flags;return row
  a=roles.round_loop.accept.admit({'context':context,'workloads':{},'versions':{},'history':[]},
      {},{v['label']:measurement(v,i) for i,v in enumerate(task.VARIANTS)},source,self.admission_dir,
      task,lambda cid,v,i:measurement(v,i))
  roles.round_loop.accept.save(self.admission_dir,a)
  environment=(task,self.environment[1],'g++',flags,None,context)
  responses=self.responses();responses['P2'].pop('parameter_grid');responses['P2'].update(parameters={},algorithm_family='classical_gemm',route_id='blocked_ikj')
  responses['Coder'].update(language='cpp',source=CPP+'\n//candidate\n')
  requests=[]
  def call(request):requests.append(request);return fixtures.fixture_response(request,responses)
  def measure(task,v,i,source,*args,**kwargs):return measurement(v,i)
  with patch.object(roles.round_loop.accept,'prepare_environment',return_value=environment),patch.object(roles.round_loop.accept,'measure',side_effect=measure):
   state=roles.round_loop.execute(self.args,provider=roles.RoleRound(call))
   self.assertEqual(state['round'],1)
   responses['Supervisor']['evidence'][0]['value']=7
   state=roles.round_loop.execute(self.args,provider=roles.RoleRound(call))
   self.assertEqual(state['round'],2)
  self.assertTrue((self.args.run_dir/'round_01/candidates/template.cpp').exists())
  stored=self.admission()
  self.assertTrue(all(x['source'].endswith('.cpp') for x in stored['versions'].values()))
  coder=next(r for r in requests if r['role']=='Coder')
  self.assertEqual(coder['output_schema']['$defs']['Code']['properties']['language']['enum'],['cpp'])
  self.assertEqual(coder['input']['interface']['language'],'c++17')
  self.assertIn('extern "C"',coder['system'])

class CppNativeTests(unittest.TestCase):
 def check(self,operator='gemm',source=CPP):
  root=Path(__file__).resolve().parents[1]
  task=h.load_task(root/('tasks/GEMM_02.py' if operator=='gemm' else 'tasks/SOFTMAX_01.py'))
  task.VARIANTS=[{'label':'tiny','M':3,'N':7,'K':5}] if operator=='gemm' else [{'label':'tiny','rows':3,'cols':7}]
  compiler,flags=h.compiler_for({},'cpp')
  with tempfile.TemporaryDirectory() as d:
   return (gemm_preflight if operator=='gemm' else operator_preflight).check(source,(task,{},compiler,flags,None,{}),Path(d)/'preflight',2)
 def test_gemm_cpp_templates_and_c_abi(self):self.assertIsNone(self.check())
 def test_mangled_entry_and_wrong_prototype_rejected(self):
  self.assertIsNotNone(self.check(source=CPP.replace('extern "C" ','')))
  self.assertIsNotNone(self.check(source=CPP.replace('const float* A,const float* B,float* C,int M','const float* A,const float* B,double* C,int M')))
 def test_unwritten_cpp_output_rejected(self):
  source='extern "C" void gemm_f32(const float*,const float*,float*,int,int,int){}'
  self.assertIsNotNone(self.check(source=source))
 def test_softmax_cpp_c_abi(self):
  source='''#include <cmath>
#include <algorithm>
extern "C" void softmax_f32(const float* X,float* Y,int rows,int cols){
 for(int i=0;i<rows;++i){float m=X[i*cols],s=0;for(int j=1;j<cols;++j)m=std::max(m,X[i*cols+j]);
 for(int j=0;j<cols;++j){Y[i*cols+j]=std::exp(X[i*cols+j]-m);s+=Y[i*cols+j];}
 for(int j=0;j<cols;++j)Y[i*cols+j]/=s;}}
'''
  self.assertIsNone(self.check('softmax',source))
