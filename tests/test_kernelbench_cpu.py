"""Typed CPU protocol, invalid-output rejection and measured result lifecycle.

All candidate sources below are deliberately nonfunctional fault fixtures;
no naive or optimized mathematical kernel is provided.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.kernelbench import kernelbench_cpu as cpu


class KernelBenchContractTests(unittest.TestCase):
    def test_all_100_sources_and_stable_contracts(self):
        for problem in range(1,101):
            contract=cpu.tasks.contract(problem)
            self.assertEqual(contract['problem'],problem)
            self.assertEqual(contract['task'],f'KERNELBENCH_L1_{problem:03d}')
            self.assertEqual(contract['tolerance'],dict(rtol=1e-4,atol=1e-4))
            self.assertEqual(contract['route_policy'],'open')
            for value in contract['inputs']+contract['state']+[contract['output']]:
                self.assertIn(value['dtype'],cpu.tasks.DTYPES)
                self.assertLessEqual(len(value['shape']),8)
        for value in (0,101,-1,True,'1'):
            with self.assertRaises(ValueError):cpu.tasks.entry(value)

    def test_bool_indices_and_stateful_contracts_remain_distinct(self):
        self.assertEqual(cpu.tasks.contract(93)['inputs'][1]['dtype'],'bool')
        self.assertEqual(cpu.tasks.contract(95)['inputs'][1]['dtype'],'int64')
        for problem in (51,52):self.assertEqual(cpu.tasks.contract(problem)['output']['dtype'],'int64')
        state=cpu.tasks.contract(33)['state']
        self.assertEqual(state[-1]['dtype'],'int64')
        self.assertEqual(state[-1]['shape'],[])
        self.assertEqual(cpu.tasks.contract(73)['modules'][0]['configuration']['groups'],1)

    def test_scalar_and_actual_model_configuration(self):
        self.assertEqual(cpu.tasks.contract(36)['model_constructor_bound_arguments'],
                         {'num_features': 64, 'eps': 1e-5})
        self.assertEqual(cpu.tasks.contract(99)['model_constructor_bound_arguments']['margin'], 1.0)
        self.assertEqual(cpu.tasks.contract(5)['scalar_inputs'],[dict(name='s',value=3.14)])
        values=cpu.tasks.flatten_config('config.conv.stride',(2,3))
        self.assertEqual([x['i64'] for x in values],[2,3])
        self.assertEqual(cpu.tasks.scalar('mode','zeros')['type'],3)
        self.assertEqual(cpu.tasks.scalar('enabled',False)['type'],2)
        with self.assertRaises(ValueError):cpu.tasks.scalar('bad',float('nan'))

    def test_formal_case_rejects_smoke_promotion_and_manifest_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);case=cpu.tasks.contract(12)
            spec=dict(name='A',dtype='float32',code=0,shape=[2],strides=[1],nbytes=8,flags=0,file='input_0.bin')
            output=dict(spec,name='output',shape=[2,2],strides=[2,1],nbytes=16,flags=3,file='expected_output.bin')
            case.update(kind='semantic_smoke',complete=True,inputs=[spec],state=[],output=output,scalars=[],arguments=[])
            (root/'model.pt').write_bytes(b'identity-only fixture; not executable')
            cpu.tasks.write_native(root/'native.txt',case)
            case.update(model_sha256=cpu.tasks.digest(root/'model.pt'),native_manifest_sha256=cpu.tasks.digest(root/'native.txt'))
            cpu.save(root/'case.json',case)
            with self.assertRaisesRegex(ValueError,'smoke'):cpu.tasks.load_case(root,formal=True)
            case['kind']='robustness';cpu.save(root/'case.json',case)
            with self.assertRaisesRegex(ValueError,'only original'):cpu.tasks.load_case(root,formal=True)
            case['kind']='original';cpu.save(root/'case.json',case)
            with self.assertRaisesRegex(ValueError,'counts|shape'):cpu.tasks.load_case(root,formal=True)
            case['kind']='semantic_smoke';case['inputs'][0]['shape']=[1,2];cpu.save(root/'case.json',case)
            with self.assertRaisesRegex(ValueError,'contracts differ'):cpu.tasks.load_case(root)

    def test_native_text_binds_scalars_and_zero_rank_output(self):
        case=dict(inputs=[],state=[],output=dict(name='output',code=0,shape=[],flags=3,file='expected_output.bin'),
                  scalars=[cpu.tasks.scalar('arg.s',3.14)],arguments=[dict(kind='f',index=0,value=3.14)])
        text=cpu.tasks.native_text(case)
        self.assertIn('output 0 0 3',text)
        self.assertIn('arg.s 1',text)


class KernelBenchComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def compare(self,a,b,dtype='float32',exact=False):
        np.asarray(a,dtype=dtype).tofile(self.root/'actual')
        np.asarray(b,dtype=dtype).tofile(self.root/'expected')
        return cpu.compare_arrays(self.root/'actual',self.root/'expected',
            dict(name='output',dtype=dtype,nbytes=(self.root/'expected').stat().st_size),exact=exact)

    def test_float_tolerance_and_nan_rejection(self):
        self.compare([1.00005,0.00005],[1.,0.])
        with self.assertRaises(ValueError):self.compare([1.01],[1.])
        with self.assertRaises(ValueError):self.compare([np.nan],[np.nan])
        with self.assertRaises(ValueError):self.compare([np.inf],[1.])

    def test_integer_ties_and_booleans_require_exact_values(self):
        self.compare([0,2],[0,2],'int64')
        with self.assertRaises(ValueError):self.compare([1,2],[0,2],'int64')
        self.compare([0,1],[0,1],'bool')
        with self.assertRaises(ValueError):self.compare([1,1],[0,1],'bool')
        np.array([2],np.uint8).tofile(self.root/'actual');np.array([1],np.uint8).tofile(self.root/'expected')
        with self.assertRaisesRegex(ValueError,'boolean'):cpu.compare_arrays(self.root/'actual',self.root/'expected',dict(name='mask',dtype='bool',nbytes=1))

    def test_parameter_exactness_and_output_size(self):
        with self.assertRaises(ValueError):self.compare([1.00005],[1.],exact=True)
        with self.assertRaises(ValueError):self.compare([1,2],[1])


class KernelBenchProcessTests(unittest.TestCase):
    def test_perf_region_is_attested_and_missing_perf_is_unknown(self):
        self.assertIn('perf_region.h', cpu.NATIVE_FILES)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            driver=root/'driver';library=root/'candidate.so'
            driver.write_bytes(b'driver');library.write_bytes(b'candidate')
            with patch.object(cpu.perf_harness.shutil,'which',return_value=None):
                record=cpu.profile_native('candidate',root,root/'profile',driver,library,'0',1.,
                    {'task':'KERNELBENCH_L1_012'},'candidate')
            self.assertEqual(record['status'],'unknown')
            self.assertTrue((root/'profile').is_dir())

    def test_timeout_does_not_leave_a_success_record(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'timeout'
            with self.assertRaises(cpu.harness.StageError):
                cpu.spawn([sys.executable,'-c','import time;time.sleep(2)'],out,.05,2**30)
            self.assertEqual(json.loads((out/'process.json').read_text())['status'],'timeout')
            with self.assertRaises(FileExistsError):cpu.spawn([sys.executable,'-c','pass'],out,1,2**30)

    def test_compile_rejects_wrong_abi_missing_symbol_and_external_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for i,text in enumerate(('int coreforge_kernel(void){return 0;}',
                                    'int unrelated(void){return 0;}', '#include <ATen/ATen.h>')):
                source=root/f'bad_{i}.c';source.write_text(text)
                with self.assertRaises((ValueError,cpu.harness.StageError)):
                    cpu.compile_candidate(12,source,root/f'compile_{i}',{},2,2**30)


class KernelBenchEvaluationLifecycleTests(unittest.TestCase):
    def run_controlled(self,fail_at=None):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);root=Path(self.tmp.name)
        args=SimpleNamespace(kernelbench_problem=12,candidate=root/'source.cpp',evaluation_seconds=30.,
            runs_root=root/'runs',cores='0',memory_limit_mib=4096,timeout=2.,driver=root/'driver',samples=3,
            target_seconds=.01,slowdown_allowance=50.,execution_floor_seconds=.25,process_overhead_seconds=2.,
            seed=1000,work_dir=None,output_dir=None,clean_outputs=False)
        args.candidate.write_text('/* non-executable lifecycle fixture */')
        def reserve(base,name):
            path=base/name/'run_01';path.mkdir(parents=True);return path
        case=cpu.tasks.contract(12);case.update(kind='original',model_sha256='fixture',native_manifest_sha256='fixture')
        def compile_source(problem,source,directory,*rest,**kwargs):
            directory.mkdir();cpu.save(directory/'candidate.json',dict(source_sha256='fixture'))
            return directory/'candidate.so'
        count=[0]
        def native(side,mode,case_dir,output_dir,*rest):
            output_dir.mkdir();count[0]+=1
            if count[0]==fail_at:raise cpu.harness.StageError('runtime','injected failure')
            return dict(ns=200. if side=='candidate' else 100.,process=dict(seconds=.01))
        def child(command,directory,*rest):
            directory.mkdir()
            if 'prepare' in command:
                Path(command[command.index('--work-dir')+1]).mkdir()
            return '',dict(status='passed')
        with patch.object(cpu,'verify_driver',return_value={}),patch.object(cpu,'compile_candidate',side_effect=compile_source), \
             patch.object(cpu,'native',side_effect=native),patch.object(cpu,'spawn',side_effect=child), \
             patch.object(cpu.tasks,'load_case',side_effect=lambda path,formal=False: dict(case,kind='original')) as load_case:
            if fail_at:
                with self.assertRaises(cpu.harness.StageError):cpu.execute(args,dict(profile_id='fixture'),reserve)
            else:cpu.execute(args,dict(profile_id='fixture'),reserve)
            self.assertTrue(all(call.kwargs.get('formal') is True for call in load_case.call_args_list))
        return root/'runs'/case['task']/'run_01'

    def test_all_seeds_alternating_samples_and_slower_candidate_are_valid(self):
        base=self.run_controlled();record=json.loads((base/'results.json').read_text())
        self.assertEqual(record['status'],'passed')
        self.assertEqual(record['perf']['status'],'unknown')
        self.assertEqual(record['correctness_policy'],'official_inputs_only')
        self.assertEqual([c['seed'] for c in record['cases']],[1000,1007,1014,1021,1028,42])
        self.assertTrue(all(c['kind']=='original' for c in record['cases']))
        self.assertEqual(record['timing']['order'],[['candidate','reference'],['reference','candidate'],['candidate','reference']])
        self.assertEqual(record['timing']['speedup'],.5)
        self.assertTrue((base/'start/frozen.json').exists())

    def test_failure_never_creates_frozen_or_admitted_result(self):
        base=self.run_controlled(fail_at=2)
        self.assertEqual(json.loads((base/'results.json').read_text())['status'],'failed')
        self.assertFalse((base/'start/frozen.json').exists())
        self.assertFalse((base/'admission/state.json').exists())

    def test_runtime_failure_is_bound_to_reference_or_candidate(self):
        for fail_at,stage in ((1,'reference_failure'),(2,'candidate')):
            with self.subTest(side=stage):
                base=self.run_controlled(fail_at=fail_at)
                record=json.loads((base/'results.json').read_text())
                self.assertEqual(record['failure']['stage'],stage)
                self.assertEqual(record['failure']['original_stage'],'runtime')
                self.assertFalse((base/'start/frozen.json').exists())
