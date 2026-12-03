from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.harness import candidate_policy as policy
from bench.harness import run_gemm as harness
from bench.harness import gemm_preflight
from bench.harness import operator_preflight

ROOT=Path(__file__).resolve().parents[1]

class HandwrittenPolicyTests(unittest.TestCase):
 def test_headers_and_intrinsics_allow_basics_reject_external_includes(self):
  policy.check_source('#include <arm_sve.h>\n#include <cmath>\n#include <cstring>\n')
  for source in ('#include <Eigen/Dense>','#include <cblas.h>','#include "other.cpp"','#include HEADER','#include_next <arm_sve.h>\n#include </tmp/copy.h>'):
   with self.subTest(source=source),self.assertRaises(ValueError):policy.check_source(source)
 def test_dynamic_loading_and_vector_library_symbols_rejected(self):
  with self.assertRaises(ValueError):policy.check_source('void *p=dlsym(0,"cblas_sgemm");')
  for symbol in ('cblas_sgemm','Sleef_expf4_u10','_ZGVsMxv_expf','dlopen','system'):
   with self.subTest(symbol=symbol),self.assertRaises(ValueError):policy.check_symbols(' U '+symbol)
  policy.check_symbols(' U expf@GLIBC_2.17\n U memcpy@GLIBC_2.17\n w __gmon_start__\n U _ZSt20__throw_length_errorPKc')
 def test_exported_external_operator_call_fails_before_loading(self):
  task=harness.load_task(ROOT/'tasks/GEMM_02.py');task.VARIANTS=[{'label':'tiny','M':3,'N':7,'K':5}]
  compiler,flags=harness.compiler_for({},'cpp')
  source='extern "C" void cblas_sgemm(); extern "C" void gemm_f32(const float*,const float*,float*,int,int,int){cblas_sgemm();}'
  with tempfile.TemporaryDirectory() as d:
   failure=gemm_preflight.check(source,(task,{},compiler,flags,None,{}),Path(d)/'check',2)
   self.assertEqual(failure['stage'],'compile');self.assertIn('cblas_sgemm',failure['reason'])
   work=Path(d)/'formal';work.mkdir();candidate=work/'input.cpp';candidate.write_text(source)
   with self.assertRaises(harness.StageError) as caught:
    harness.evaluate_variant(task,task.VARIANTS[0],0,work_dir=work,candidate=candidate,compiler=compiler,flags=flags,cores=None,timeout=2,torch=None,native_binary=work/'not_needed')
   self.assertEqual(caught.exception.stage,'compile');self.assertIn('cblas_sgemm',caught.exception.reason)
   self.assertTrue((work/'kernel_tiny.external_symbols.log').exists())
 def test_naive_cpp_sources_are_only_linkage_conversion_of_naive_c(self):
  for name in ('gemm','softmax'):
   before=(ROOT/'tests/fixtures/candidates'/f'{name}_naive.c').read_text()
   after=(ROOT/'tests/fixtures/candidates'/f'{name}_naive.cpp').read_text()
   self.assertEqual(after,before.replace(f'void {name}_f32(',f'extern "C" void {name}_f32('))
   policy.check_source(after)
 def test_repository_naive_cpp_preflights(self):
  for name,file in (('gemm','GEMM_02'),('softmax','SOFTMAX_01')):
   task=harness.load_task(ROOT/'tasks'/f'{file}.py')
   task.VARIANTS=[{'label':'tiny','M':3,'N':7,'K':5}] if name=='gemm' else [{'label':'tiny','rows':3,'cols':7}]
   compiler,flags=harness.compiler_for({},'cpp')
   with tempfile.TemporaryDirectory() as d:
    failure=(gemm_preflight if name=='gemm' else operator_preflight).check((ROOT/'tests/fixtures/candidates'/f'{name}_naive.cpp').read_text(),(task,{},compiler,flags,None,{}),Path(d)/'check',2)
    self.assertIsNone(failure)

 def test_real_measurement_record_is_accepted_with_separate_policy_metadata(self):
  # Keep real source compilation and symbol inspection; replace only native
  # measurements so the admission-format regression stays under ten seconds.
  from bench.harness import accept
  task=harness.load_task(ROOT/'tasks/GEMM_02.py');variant={'label':'tiny','M':3,'N':7,'K':5};task.VARIANTS=[variant]
  compiler,flags=harness.compiler_for({},'cpp')
  with tempfile.TemporaryDirectory() as d:
   work=Path(d);source=ROOT/'tests/fixtures/candidates/gemm_naive.cpp'
   with patch.object(harness,'native_run',return_value='fixture'),patch.object(harness,'check_outputs',return_value=0.0),patch.object(harness,'parse_sample',return_value=(10.0,1)),patch.object(harness,'parse_runtime',return_value={'threads':1,'interop_threads':1,'openblas_threads':1}):
    row=harness.evaluate_variant(task,variant,0,work_dir=work,candidate=source,compiler=compiler,flags=flags,cores=None,timeout=2,torch=None,native_binary=work/'unused',collect_perf=False)
   self.assertEqual(row['compile'],{'ok':True,'flags':harness.candidate_flags(flags)})
   self.assertEqual(row['implementation']['policy'],'handwritten')
   self.assertTrue(accept.valid_result(row,variant,0,harness.candidate_flags(flags),task))
