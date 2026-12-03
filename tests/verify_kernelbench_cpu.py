#!/usr/bin/env python3
"""Reproducible staged ARM acceptance for all 100 frozen L1 tasks.

Wrap each invocation in timeout 10s. For semantic stages choose at most five
problems per invocation. Smoke cases never count as original-size results.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bench.kernelbench import kernelbench_cpu as cpu


def smoke_constants(problem):
    keep={'in_channels','out_channels','features','channels','num_groups','groups','kernel_size',
          'kernel_size_h','kernel_size_w','kernel_width','kernel_height','kernel_depth','stride',
          'stride_h','stride_w','padding','padding_h','padding_w','dilation','dilation_h','dilation_w',
          'output_padding','return_indices'}
    changes={}
    for key,value in cpu.tasks.entry(problem)['source_constants'].items():
        if key in keep:continue
        if key=='batch_size':changes[key]=2
        elif key=='num_heads':changes[key]=4
        elif key=='input_shape':changes[key]=tuple(min(v,32) for v in value)
        elif isinstance(value,int) and value>32:
            changes[key]=8 if key in {'N','M','K','m','n','k','b','i','j','l','L'} else 32
    if problem==100:changes['batch_size']=32 # Preserve the original last-axis target broadcasting relation.
    return changes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['catalog','script','semantic-prepare','semantic-reference','original-prepare','original-reference','original-compare'],required=True)
    p.add_argument('--first',type=int,required=True);p.add_argument('--last',type=int)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--driver',type=Path)
    p.add_argument('--timeout',type=float,default=7.);p.add_argument('--memory-limit-mib',type=int,default=65536)
    a=p.parse_args();last=a.last or a.first
    if a.first<1 or last>100 or a.first>last:p.error('invalid range')
    if a.stage.startswith('original') and last!=a.first:p.error('original stages run one problem per bounded command')
    root=a.output_dir.resolve()
    if ROOT/'experiments/local' not in root.parents:p.error('verification artifacts belong in experiments/local')
    root.mkdir(parents=True,exist_ok=True)
    report=root/f'{a.stage}_{a.first:03d}_{last:03d}.json'
    if report.exists():raise ValueError('verification report already exists; choose a new experiment directory')
    rows=[]
    for problem in range(a.first,last+1):
        case=root/(f'original_{problem:03d}' if a.stage.startswith('original') else f'smoke_{problem:03d}')
        out=root/(f'original_native_{problem:03d}' if a.stage.startswith('original') else f'smoke_native_{problem:03d}')
        result=dict(problem=problem,stage=a.stage,status='pending')
        try:
            if a.stage=='catalog':cpu.tasks.contract(problem)
            elif a.stage=='script':
                import torch
                official=cpu.tasks.module(problem)
                torch.jit.script(official.Model(*official.get_init_inputs())).save(str(root/f'model_{problem:03d}.pt'))
            elif a.stage=='semantic-prepare':cpu.tasks.prepare(problem,case,1000,semantic_constants=smoke_constants(problem))
            elif a.stage=='semantic-reference':
                cpu.native('reference','sample' if problem==33 else 'correct',case,out,a.driver,None,'0',a.timeout,a.memory_limit_mib*2**20,.01)
                cpu.compare(case,out,clean=True)
            elif a.stage=='original-prepare':
                command=[sys.executable,str(ROOT/'bench/run_task.py'),'--kernelbench-problem',str(problem),
                         '--worker','prepare','--work-dir',str(case),'--seed','1000']
                cpu.spawn(command,root/f'prepare_log_{problem:03d}',a.timeout,a.memory_limit_mib*2**20,'0')
            elif a.stage=='original-reference':cpu.native('reference','correct',case,out,a.driver,None,'0',a.timeout,a.memory_limit_mib*2**20)
            elif a.stage=='original-compare':
                command=[sys.executable,str(ROOT/'bench/run_task.py'),'--kernelbench-problem',str(problem),
                         '--worker','compare','--work-dir',str(case),'--output-dir',str(out),'--clean-outputs']
                cpu.spawn(command,root/f'compare_log_{problem:03d}',a.timeout,a.memory_limit_mib*2**20,'0')
            result['status']='passed'
        except Exception as exc:
            result.update(status='blocked' if getattr(exc,'stage',None)=='timeout' else 'failed',reason=str(exc))
        rows.append(result);cpu.save(report,rows)
    print(json.dumps(rows));return int(any(x['status']!='passed' for x in rows))


if __name__=='__main__':raise SystemExit(main())
