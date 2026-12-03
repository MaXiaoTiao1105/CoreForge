"""Run bounded phases of an ARM-only route comparison (not a search run)."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from bench.harness import run_gemm as h
from bench.workflow import role_context as roles
from bench.workflow import algorithm_routes
from bench.workflow import route_state

EXP=Path(__file__).resolve().parent
ART=EXP/'artifacts'

def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=['GEMM_02','SOFTMAX_01'])
    p.add_argument('phase',choices=['setup','driver','compile','correct','sample','summary'])
    p.add_argument('--side',default='selected',choices=['selected','alternative','pytorch'])
    p.add_argument('--index',type=int,default=0);a=p.parse_args()
    work=ART/a.task;work.mkdir(parents=True,exist_ok=True)
    task=h.load_task(ROOT/'tasks'/f'{a.task}.py');v=task.VARIANTS[0]
    profile=h.load_profile(ROOT/'profiles/armv8_sve_codex/hw_profile.json')
    compiler,flags=h.compiler_for(profile)
    if a.phase=='setup':
        # Read immutable prior measurements/snapshots; never write old admission state.
        old=(ROOT/'runs/armv8_sve_codex'/a.task/('run_02/admission' if a.task=='GEMM_02' else 'run_01/admission'))
        admission=json.loads((old/'state.json').read_text())
        state=route_state.initialize(admission,round_budget=1)
        context=admission['context']
        env=(task,profile,compiler,flags,None,context)
        decision={'parent':'start','focus':'Prefer contiguous accesses; compare an explicit strided alternative',
                  'action':'continue','route_selection_required':True,'route_id':'pending','planner':'P2'}
        request=roles.build_request('P3',state,admission,old,env,decision=decision)
        gemm=a.task.startswith('GEMM')
        response={'task':a.task,'family':'classical_gemm' if gemm else 'standard_softmax',
                  'route_id':'blocked_ikj' if gemm else 'softmax_rows',
                  'reason':'Stream B/C along N without packing' if gemm else 'dim=1 is contiguous cols; avoid cross-row stride',
                  'applicability':'FP32 row-major no transpose' if gemm else 'FP32 row-major dim=1',
                  'cross_row_reason':None}
        selected=algorithm_routes.validate(task,roles.LocalMock({'P3':response})(request))
        chain={**algorithm_routes.contract(task),'selected':selected,
               'parent_versions':request['input']['parent_versions'],'mode':'mock selection + ARM measurement'}
        for name,data in [('P3.request',request),('P3.response',response),('decision',chain)]:
            (work/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
        source=ROOT/'tests/fixtures/candidates'/('gemm_blocked.c' if gemm else 'softmax_naive.c')
        (work/'selected.c').write_text(source.read_text())
        if gemm:
            (work/'alternative.c').write_text((ROOT/'tests/fixtures/candidates/gemm_naive.c').read_text())
        else:
            (work/'alternative.c').write_text('''#include <math.h>
#include <stdlib.h>
void softmax_f32(const float* X,float* Y,int rows,int cols){
 double *s=calloc(rows,sizeof(double)); float *m=malloc(rows*sizeof(float));
 for(int i=0;i<rows;i++)m[i]=-INFINITY;
 for(int j=0;j<cols;j++)for(int i=0;i<rows;i++)if(X[i*cols+j]>m[i])m[i]=X[i*cols+j];
 for(int j=0;j<cols;j++)for(int i=0;i<rows;i++){float e=expf(X[i*cols+j]-m[i]);Y[i*cols+j]=e;s[i]+=e;}
 for(int j=0;j<cols;j++)for(int i=0;i<rows;i++)Y[i*cols+j]/=s[i];
 free(s);free(m);
}
''')
        prepared=h.prepare_variant(task,v,work,0)
        with (work/'inputs.pkl').open('wb') as f:pickle.dump(prepared,f)
    elif a.phase=='driver':
        import torch
        h.build_native_driver(work,profile,torch,task)
    elif a.phase=='compile':
        r=h.run_process([compiler,*h.candidate_flags(flags),str(work/f'{a.side}.c'),'-o',str(work/f'{a.side}.so'),'-lm'],timeout=7,stage='compile')
        if r.returncode:raise RuntimeError(r.stderr)
    elif a.phase in ('correct','sample'):
        with (work/'inputs.pkl').open('rb') as f:_,out_specs,groups,timing_dir,timing_ref,_=pickle.load(f)
        binary=work/Path(task.DRIVER_SOURCE if hasattr(task,'DRIVER_SOURCE') else 'gemm_driver.cpp').stem
        lib=work/f'{a.side}.so'
        side='pytorch' if a.side=='pytorch' else 'candidate'
        directory,ref=groups[a.index] if a.phase=='correct' else (timing_dir,timing_ref)
        stdout=h.native_run(binary,side,'correct' if a.phase=='correct' else 'sample',directory,directory,v,lib,'0',7,a.phase,task)
        err=h.check_outputs(task,directory,ref,out_specs,stage=a.phase,variant=v)
        result={'max_abs_err':err,'correct':True,'runtime':h.parse_runtime(stdout,stage=a.phase)}
        if a.phase=='sample':result['ns']=h.parse_sample(stdout,stage=a.phase)[0]
        (work/f'{a.side}.{a.phase}.{a.index}.json').write_text(json.dumps(result)+'\n')
    else:
        result={}
        for side in ('selected','alternative','pytorch'):
            rows=[json.loads((work/f'{side}.sample.{i}.json').read_text()) for i in range(9)]
            checks=[json.loads((work/f'{side}.correct.{i}.json').read_text()) for i in range(5)]
            result[side]={'median_ns':statistics.median(row['ns'] for row in rows),
                          'max_abs_err':max(row['max_abs_err'] for row in rows+checks), 'correct':True}
        result['alternative_over_selected']=result['alternative']['median_ns']/result['selected']['median_ns']
        result['pytorch_over_selected']=result['pytorch']['median_ns']/result['selected']['median_ns']
        result['perf']={'status':'unknown','reason':'No counters collected in this bounded route probe'}
        (work/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
