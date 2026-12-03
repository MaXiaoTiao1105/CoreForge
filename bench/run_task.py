#!/usr/bin/env python3
"""Run one task through fresh start, admission and explicitly budgeted live rounds."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

if not (__name__ == '__main__' and any(x=='--kernelbench-problem' or x.startswith('--kernelbench-problem=') for x in sys.argv)):
    from bench.harness import accept
    from bench.workflow import architector, role_context, round_loop


def reserve_run(root,task_name):
    task_dir=Path(root)/task_name;task_dir.mkdir(parents=True,exist_ok=True)
    numbers=[int(p.name[4:]) for p in task_dir.iterdir() if re.fullmatch(r'run_[0-9]+',p.name)]
    base=task_dir/f'run_{max(numbers,default=0)+1:02d}'
    base.mkdir(exist_ok=False)
    return base


def summarize(base,task_name,model,reasoning):
    state=json.loads((base/'loop/state.json').read_text())
    admission=json.loads((base/'admission/state.json').read_text())
    summary={'task':task_name,'rounds':state['round'],'budget':state['budget'],
             'model':model,'reasoning_effort':reasoning,'workloads':{}}
    for label,row in admission['workloads'].items():
        initial=admission['history'][0]['outcomes'][label]['initial_measurement']['timing']['candidate_median_ns']
        timing=row['best_result']['timing']
        summary['workloads'][label]={'initial_ns':initial,'best_ns':timing['candidate_median_ns'],
          'pytorch_ns':timing['pytorch_median_ns'],'versus_initial':initial/timing['candidate_median_ns'],
          'versus_pytorch':timing['pytorch_median_ns']/timing['candidate_median_ns'],
          'start_sha256':row['start'],'best_sha256':row['best']}
    (base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=[f'# {task_name} / {base.name}', '',f'Rounds: {state["round"]}/{state["budget"]}; {model} / {reasoning}',
      '', '[Start](start/report.md) | [Admission](admission/report.md) | [Rounds and calls](loop/report.md)', '',
      '| workload | initial ms | best ms | PyTorch ms | vs initial | vs PyTorch |', '|---|---:|---:|---:|---:|---:|']
    for label,row in summary['workloads'].items():
        lines.append(f'| {label} | {row["initial_ns"]/1e6:.6f} | {row["best_ns"]/1e6:.6f} | {row["pytorch_ns"]/1e6:.6f} | {row["versus_initial"]:.3f}x | {row["versus_pytorch"]:.3f}x |')
    for event in state['history']:
        lines+=['',f'Round {event["round"]}: '+event['supervisor']['route_id']+' / '+event['supervisor']['planner']+'; '+', '.join(row['outcome'] for row in event['workloads'].values())]
    (base/'report.md').write_text('\n'.join(lines)+'\n')
    return summary


def main(argv=None):
    import sys
    arguments=list(sys.argv[1:] if argv is None else argv)
    if any(x=='--kernelbench-problem' or x.startswith('--kernelbench-problem=') for x in arguments):
        from bench.kernelbench import kernelbench_cpu
        return kernelbench_cpu.main(arguments,reserve_run=reserve_run)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',type=Path,required=True)
    origin=p.add_mutually_exclusive_group(required=True)
    origin.add_argument('--start-source',type=Path)
    origin.add_argument('--architector',action='store_true')
    p.add_argument('--start-only',action='store_true')
    p.add_argument('--start-evaluation-seconds',type=float)
    p.add_argument('--start-memory-limit-mib',type=int)
    p.add_argument('--start-slowdown-allowance',type=float,default=50.)
    p.add_argument('--start-execution-floor-seconds',type=float,default=.25)
    p.add_argument('--start-process-overhead-seconds',type=float,default=2.)
    p.add_argument('--runs-root',type=Path,default=ROOT/'runs/armv8_sve_codex')
    p.add_argument('--round-budget',type=int,required=True);p.add_argument('--hw-profile',type=Path,required=True)
    p.add_argument('--cores',required=True);p.add_argument('--timeout',type=float,default=8)
    p.add_argument('--resume',type=Path);a=p.parse_args(argv)
    if a.round_budget<1:p.error('positive explicit round budget required')
    task=accept.harness.load_task(a.task.resolve());name=getattr(task,'TASK_NAME',a.task.stem)
    if a.architector:
        if name != 'ROW_SCALE_01':p.error('Architector pilot supports ROW_SCALE_01 only')
        if a.start_evaluation_seconds is None or a.start_memory_limit_mib is None:
            p.error('Architector requires explicit start evaluation seconds and memory limit')
        architector.Budget(a.start_evaluation_seconds,a.timeout,a.start_slowdown_allowance,
                          a.start_execution_floor_seconds,a.start_process_overhead_seconds)
        if a.start_memory_limit_mib <= 0:p.error('positive start memory limit required')
    provider=role_context.OpenAIResponses()
    if a.resume:
        base=a.resume.resolve()
        if a.architector:
            architector.verify_frozen(base)
            config=json.loads((base/'run_config.json').read_text())
            if config['task']!=name or config['round_budget']!=a.round_budget:
                raise ValueError('resume task/budget mismatch')
        if a.start_only:return base
        state_path=base/'loop/state.json'
        if state_path.exists():
            state=json.loads(state_path.read_text())
            if state['task']!=name or state['budget']!=a.round_budget:raise ValueError('resume task/budget mismatch')
        else:
            admission=json.loads((base/'admission/state.json').read_text())
            requests=list((base/'loop').glob('requests_round_01/attempt_*/Supervisor.request.json'))
            if admission['task']!=name or (not requests and not a.architector) or any(
                    json.loads(path.read_text())['input']['round_budget']!=a.round_budget for path in requests):
                raise ValueError('resume task/budget mismatch before first completed round')
    else:
        if not a.architector and not a.start_source.is_file():raise ValueError('start source missing')
        base=reserve_run(a.runs_root.resolve(),name)
        print('RUN_DIRECTORY',base,flush=True)
        if a.architector:
            accept.atomic_write(base/'run_config.json',json.dumps(dict(task=name,round_budget=a.round_budget,origin='Architector')))
            architector.run(base,a.task,a.hw_profile,a.cores,provider,
                total_seconds=a.start_evaluation_seconds,command_seconds=a.timeout,
                memory_bytes=a.start_memory_limit_mib*2**20,slowdown=a.start_slowdown_allowance,
                floor_seconds=a.start_execution_floor_seconds,overhead_seconds=a.start_process_overhead_seconds)
            architector.verify_frozen(base)
        else:
            common=['--task',str(a.task.resolve()),'--hw-profile',str(a.hw_profile.resolve()),'--cores',a.cores,'--timeout',str(a.timeout)]
            if accept.harness.main([*common,'--candidate',str(a.start_source.resolve()),'--run-dir',str(base/'start')]):
                raise ValueError('start evaluation failed')
            if accept.main([*common,'--results',str(base/'start/results.jsonl'),'--state-dir',str(base/'admission')]):
                raise ValueError('start admission failed')
    if a.start_only:return base
    print('BASELINE_READY',name,flush=True)
    def call(request):
        print('ROLE_START',name,request['role'],flush=True)
        response=provider(request)
        print('ROLE_END',name,request['role'],flush=True)
        return response
    args=SimpleNamespace(task=a.task,round_budget=a.round_budget,state_dir=base/'admission',run_dir=base/'loop',
                         hw_profile=a.hw_profile,cores=a.cores,timeout=a.timeout,round_input=None)
    for _ in range(a.round_budget):
        if (base/'loop/state.json').exists() and json.loads((base/'loop/state.json').read_text())['round']>=a.round_budget:break
        # Provider/contract failures are retained; they never silently extend candidate rounds.
        round_provider = role_context.RoleRound(call, enable_preflight=True,
            retry_context={"model": provider.model, "reasoning_effort": provider.reasoning_effort,
                           "base_url": getattr(provider, "base_url", None)})
        for attempt in range(3):
            try:
                state=round_loop.execute(args,provider=round_provider);break
            except (ValueError,role_context.ProviderCallError) as exc:
                print('ATTEMPT_REJECTED',name,type(exc).__name__,str(exc)[:300],flush=True)
                if attempt==2 or not getattr(exc, "retryable", True):raise
        summarize(base,name,provider.model,provider.reasoning_effort)
        print('ROUND_DONE',name,state['round'],{k:v['outcome'] for k,v in state['history'][-1]['workloads'].items()},flush=True)
    print('COMPLETE',name,str(base),flush=True)
    return base

if __name__=='__main__':main()
