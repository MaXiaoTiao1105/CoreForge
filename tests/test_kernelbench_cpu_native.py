"""ARM native ABI and safety tests with deliberately invalid candidate fixtures.

Set CORE_FORGE_KB_DRIVER to the attested shared driver built for this checkout.
No mathematical kernel, accepted start or performance candidate is supplied.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.kernelbench import kernelbench_cpu as cpu


@unittest.skipUnless(os.environ.get('CORE_FORGE_KB_DRIVER'),'shared native driver must be built separately')
class NativeKernelBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name);cls.driver=Path(os.environ['CORE_FORGE_KB_DRIVER']).resolve()
        cls.cases={}
        for problem,constants in [(12,dict(N=2,M=3)),(33,dict(batch_size=2,dim1=4,dim2=4)),
                                  (51,dict(batch_size=2,dim1=3,dim2=4)),
                                  (93,dict(batch_size=2,input_shape=(8,))),
                                  (95,dict(batch_size=2,num_classes=8,input_shape=(8,)))]:
            case=cls.root/f'case_{problem}'
            cpu.tasks.prepare(problem,case,1000,semantic_constants=constants);cls.cases[problem]=case

    def source(self,body,suffix='.c'):
        directory=self.root/self._testMethodName;directory.mkdir()
        source=directory/('fault'+suffix)
        source.write_text('int coreforge_kernel(const CFTensor* inputs,int64_t ni,const CFTensor* state,int64_t ns,const CFTensor* outputs,int64_t no,const CFScalar* scalars,int64_t nv){'+body+'}')
        return source,directory

    def run_fault(self,problem,body,suffix='.c'):
        source,root=self.source(body,suffix)
        library=cpu.compile_candidate(problem,source,root/'compile',{},2,2**31)
        out=root/'native'
        return cpu.native('candidate','correct',self.cases[problem],out,self.driver,library,'0',2,8*2**30),out

    def test_c11_tensor_descriptors_reach_entry(self):
        body='if(ni!=2||ns!=0||no!=1||inputs[0].dtype!=0||inputs[1].shape[1]!=3||outputs[0].strides[0]!=3)return 99;return 17;'
        with self.assertRaisesRegex(cpu.harness.StageError,'return code=17'):self.run_fault(12,body)

    def test_cpp17_entry_uses_the_same_abi(self):
        with self.assertRaisesRegex(cpu.harness.StageError,'return code=23'):self.run_fault(12,'return 23;','.cpp')

    def test_input_write_is_protected_by_readonly_mapping(self):
        with self.assertRaises(cpu.harness.StageError):self.run_fault(12,'((float*)inputs[0].data)[0]=0;return 17;')
        process=json.loads((self.root/self._testMethodName/'native/process.json').read_text())
        self.assertEqual(process['returncode'],-11)

    def test_parameter_write_is_protected(self):
        with self.assertRaises(cpu.harness.StageError):self.run_fault(33,'((float*)state[0].data)[0]=0;return 17;')
        process=json.loads((self.root/self._testMethodName/'native/process.json').read_text())
        self.assertEqual(process['returncode'],-11)

    def test_unwritten_float_outputs_fail_full_comparison(self):
        _,out=self.run_fault(12,'return 0;')
        with self.assertRaisesRegex(ValueError,'differs'):cpu.compare(self.cases[12],out)

    def test_unwritten_int64_indices_fail_exact_comparison(self):
        _,out=self.run_fault(51,'return 0;')
        with self.assertRaisesRegex(ValueError,'differs'):cpu.compare(self.cases[51],out)

    def test_batchnorm_state_is_reset_outside_every_timed_call(self):
        out=self.root/self._testMethodName
        result=cpu.native('reference','sample',self.cases[33],out,self.driver,None,'0',2,8*2**30,.005)
        check=cpu.compare(self.cases[33],out)
        self.assertGreater(result['ns'],0)
        self.assertIn('bn.num_batches_tracked',check['state_checked'])
        meta=cpu.tasks.load_case(self.cases[33]);index=next(i for i,t in enumerate(meta['state']) if t['name']=='bn.num_batches_tracked')
        self.assertEqual(np.fromfile(out/f'state_{index}.bin',np.int64).tolist(),[1])

    def test_bool_mask_and_integer_labels_reach_reference_with_original_types(self):
        for problem,expected_type in ((93,'bool'),(95,'int64')):
            case=self.cases[problem];meta=cpu.tasks.load_case(case)
            self.assertEqual(meta['inputs'][1]['dtype'],expected_type)
            out=self.root/f'{self._testMethodName}_{problem}'
            cpu.native('reference','correct',case,out,self.driver,None,'0',2,8*2**30)
            cpu.compare(case,out)

    def test_argmax_ties_return_first_index(self):
        case=self.cases[51];meta=cpu.tasks.load_case(case)
        np.ones(meta['inputs'][0]['shape'],np.float32).tofile(case/meta['inputs'][0]['file'])
        np.zeros(meta['output']['shape'],np.int64).tofile(case/'expected_output.bin')
        out=self.root/self._testMethodName
        cpu.native('reference','correct',case,out,self.driver,None,'0',2,8*2**30)
        cpu.compare(case,out)
