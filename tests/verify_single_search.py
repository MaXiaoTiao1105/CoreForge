#!/usr/bin/env python3
"""Formal ARM acceptance: fresh baseline and explicitly budgeted live rounds.

Each provider call uses independently assembled requests. An optional loopback
relay lets ARM retain orchestration while the development host performs the
same official SDK call; no transcripts are replayed or manually altered.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import accept
import role_context
import round_loop

class Relay:
    def __init__(self, url, trace_root=None):
        self.url = url
        self.trace_root = trace_root
    def __call__(self, request):
        # Resume an interrupted round only when the entire role input, prompt,
        # and output schema are identical. Never edit or cross-reuse responses.
        if self.trace_root:
            for path in sorted(self.trace_root.glob('requests_round_*/attempt_*/'+request['role']+'.request.json')):
                saved=json.loads(path.read_text())
                if any(saved.get(k)!=request.get(k) for k in ('role','system','output_schema','input')):
                    continue
                response=path.with_name(request['role']+'.response.json')
                ledger=path.parent/'calls.jsonl'
                if not response.exists() or not ledger.exists(): continue
                records=[json.loads(line) for line in ledger.read_text().splitlines()]
                matches=[r for r in records if r['role']==request['role'] and r['status']=='ok' and r.get('response_id')]
                if not matches: continue
                record=matches[0]
                print('RESUME_IDENTICAL',request['role'],record['response_id'],flush=True)
                return role_context.ProviderResult(output=json.loads(response.read_text()), metadata={
                    'mode':'resumed_identical_request','provider':record['provider'],'model':record['model'],
                    'response_id':record['response_id'],'reused':True,
                    'provider_elapsed_seconds':record.get('provider_elapsed_seconds',record['elapsed_seconds']),
                    'usage':{'input_tokens':record['input']['provider_input_tokens'],
                             'output_tokens':record['provider_output_tokens'],'total_tokens':record['provider_total_tokens']}})
        req = urllib.request.Request(self.url, data=json.dumps(request).encode(),
            headers={'Content-Type':'application/json',
                     'Authorization':'Bearer '+os.environ['CF_RELAY_TOKEN']})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=250) as response:
            value = json.load(response)
        return role_context.ProviderResult(**value)

def write_summary(base):
    state=json.loads((base/'loop/state.json').read_text())
    admission=json.loads((base/'admission/state.json').read_text())
    initial=admission['history'][0]['outcomes']
    summary={'rounds':state['round'],'budget':state['budget'],'model':'gpt-5.6-sol',
             'reasoning_effort':'high','workloads':{},'calls':[],'round_history':state['history']}
    for label,row in admission['workloads'].items():
        before=initial[label]['initial_measurement']['timing']['candidate_median_ns']
        timing=row['best_result']['timing']
        summary['workloads'][label]={'initial_ns':before,'best_ns':timing['candidate_median_ns'],
            'pytorch_ns':timing['pytorch_median_ns'],'versus_initial':before/timing['candidate_median_ns'],
            'versus_pytorch':timing['pytorch_median_ns']/timing['candidate_median_ns'],
            'best_sha256':row['best'],'start_sha256':row['start']}
    for path in sorted((base/'loop').glob('requests_round_*/attempt_*/calls.jsonl')):
        for line in path.read_text().splitlines():
            record=json.loads(line)
            record['artifact_directory']=str(path.parent.relative_to(base))
            summary['calls'].append(record)
    unique = {}
    for record in summary['calls']:
        key = record.get('response_id') or record['artifact_directory'] + ':' + record['role']
        unique.setdefault(key, record)
    summary['calls'] = list(unique.values())
    summary['total_provider_tokens'] = sum(row.get('provider_total_tokens') or 0 for row in summary['calls'])
    (base/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    lines=['# GEMM_01 single-candidate live search','',
           f"Completed {state['round']}/{state['budget']} rounds; gpt-5.6-sol / high; CPU 0 / one thread.",'',
           '| workload | initial ms | final best ms | PyTorch ms | vs initial | vs PyTorch |',
           '|---|---:|---:|---:|---:|---:|']
    for label,row in summary['workloads'].items():
        lines.append(f"| {label} | {row['initial_ns']/1e6:.5f} | {row['best_ns']/1e6:.5f} | {row['pytorch_ns']/1e6:.5f} | {row['versus_initial']:.3f}x | {row['versus_pytorch']:.3f}x |")
    lines += ['', '## Per round', '']
    for event in state['history']:
        lines.append(f"Round {event['round']}: {event['supervisor']['planner']} / {event['supervisor']['parent']}: "+
                     ', '.join(k+'='+v['outcome'] for k,v in event['workloads'].items()))
    lines += ['', '## Provider calls', '', '| role | status | seconds | input | output | total |',
              '|---|---|---:|---:|---:|---:|']
    for row in summary['calls']:
        lines.append(f"| {row['role']} | {row['status']} | {row['elapsed_seconds']:.3f} | {row['input'].get('provider_input_tokens')} | {row.get('provider_output_tokens')} | {row.get('provider_total_tokens')} |")
    lines += ['', 'Perf scope: whole driver process including initialization and adaptive warmups; raw counters do not prove kernel-only bottlenecks.',
              'Historical best is immutable; improvements use two fresh confirmations. Failure attempts are retained and do not count as completed rounds.']
    (base/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--round-budget', type=int, required=True)
    p.add_argument('--hw-profile', type=Path, required=True)
    p.add_argument('--cores', required=True)
    p.add_argument('--relay-url')
    p.add_argument('--resume', action='store_true', help='Continue the same saved baseline and loop budget')
    args=p.parse_args()
    if args.round_budget < 1: p.error('positive explicit budget required')
    base=args.run_dir.resolve()
    directory=base/'admission'
    env=accept.prepare_environment(args.hw_profile,args.cores)
    task,profile,compiler,flags,torch,current=env
    if not args.resume:
        base.mkdir(parents=True, exist_ok=False)
        directory.mkdir()
        source=ROOT/'candidates/gemm_naive.c'
        with tempfile.TemporaryDirectory(prefix='coreforge-initialize-') as tmp:
            binary=accept.harness.build_native_driver(Path(tmp),profile,torch)
            def measured(variant,index):
                print('BASELINE',variant['label'],flush=True)
                result=accept.measure(task,variant,index,source,profile,compiler,flags,args.cores,8,torch,binary)
                if not accept.valid_result(result,variant,index,current['flags']):
                    raise ValueError('baseline invalid: '+str(result.get('failure')))
                return result
            rows={v['label']:measured(v,i) for i,v in enumerate(task.VARIANTS)}
            initial={'schema_version':1,'context':current,'hardware_profile':profile['profile'],
                     'workloads':{},'versions':{},'history':[]}
            state=accept.admit(initial,{'task':'GEMM_01','source_sha256':accept.digest(source)},rows,
                               source,directory,task,lambda cid,v,i:measured(v,i))
            accept.save(directory,state)
    print('BASELINE_READY',flush=True)
    provider=role_context.RoleRound(Relay(args.relay_url, base/'loop' if args.resume else None) if args.relay_url else role_context.OpenAIResponses(),
                                   enable_preflight=True)
    loop_args=SimpleNamespace(round_budget=args.round_budget,state_dir=directory,run_dir=base/'loop',
                             hw_profile=args.hw_profile,cores=args.cores,timeout=8,round_input=None)
    completed = 0
    if (base/'loop/state.json').exists():
        completed = json.loads((base/'loop/state.json').read_text())['round']
    for _ in range(completed, args.round_budget):
        started=time.monotonic()
        state=round_loop.execute(loop_args,provider=provider)
        print('ROUND_DONE',state['round'],round(time.monotonic()-started,3),
              {k:v['outcome'] for k,v in state['history'][-1]['workloads'].items()},flush=True)
    write_summary(base)
    print('COMPLETE',state['round'],flush=True)

if __name__=='__main__':main()
